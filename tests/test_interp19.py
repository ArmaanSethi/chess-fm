"""Deterministic unit tests for INTERP #19 (Recurrent Attention-Head & Circuit Localization)."""

from __future__ import annotations

import copy
import math

import chess
import numpy as np
import pytest
import torch

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.config import ChessTransformerConfig
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.interp.interp19 import (
    CHESS_SEMANTIC_ROUTING_METRICS,
    VALID_INTERVENTION_MODES,
    build_chess_semantic_masks,
    compute_gini_coefficient,
    compute_head_attention_routing_scores,
    decode_legal_top1_and_wdl,
    enumerate_core_heads,
    evaluate_interp19_head_localization,
    extract_core_head_outputs,
    format_head_id,
    get_head_output,
    parse_head_id,
    patch_heads_between_models,
    run_with_head_intervention,
    select_top_k_heads,
)

# Diverse legal chess FENs covering White/Black STM, captures, pins/rays, and king attacks.
_TEST_FENS: tuple[str, ...] = (
    # White to move: tactical Italian position with capture (Nxe5, Bxf7+) & sliding rays
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    # Black to move: pin on e4 / capture options on d4 & e5 (tests Black vertical flip)
    "r1bqkbnr/ppp2ppp/2np4/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 4",
    # White to move: Rook pin/x-ray on e-file (Re1 -> e5 Knight -> e8 King) + captures
    "4k3/ppp2ppp/8/4n3/8/8/PPP2PPP/4R1K1 w - - 0 1",
    # Black to move: Queen + Bishop battery aiming at White's castled king ring (g2/h2)
    "r4rk1/ppp2ppp/2n2q2/3p4/3P4/2PB1N2/PP3PPP/R2Q1RK1 b - - 0 12",
)


def _make_tiny_loop_config(
    *,
    n_core: int = 2,
    n_heads: int = 4,
    d_model: int = 32,
    default_loops: int = 4,
    bias_type: str = "smolgen",
) -> ChessTransformerConfig:
    return ChessTransformerConfig(
        name="tiny_loop_interp19",
        d_model=d_model,
        n_layers=n_core + 2,
        n_heads=n_heads,
        d_ff=d_model * 2,
        bias_type=bias_type,
        smolgen_c_h=8,
        smolgen_d_g=16,
        smolgen_d_p=16,
        n_prelude=1,
        n_core=n_core,
        n_coda=1,
        default_loops=default_loops,
        max_loops=8,
        loop_regime="ouro_halt",
    )


def _make_tiny_models(
    seed: int = 2026,
) -> tuple[ChessTransformerConfig, LoopChessTransformer, LoopChessTransformer]:
    cfg = _make_tiny_loop_config()
    torch.manual_seed(seed)
    base_model = LoopChessTransformer(cfg).eval()
    pln_model = copy.deepcopy(base_model).eval()
    with torch.no_grad():
        gen = torch.Generator().manual_seed(seed + 7)
        for p in pln_model.parameters():
            p.add_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.05)
    return cfg, base_model, pln_model


def _encode_batch(fens: tuple[str, ...] | list[str]) -> torch.Tensor:
    planes = np.stack([encode_fen_mode0(f, flip_if_black=True) for f in fens], axis=0)
    return torch.from_numpy(planes)


def _snapshot_weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _assert_weights_unchanged(model: torch.nn.Module, snap: dict[str, torch.Tensor]) -> None:
    cur = model.state_dict()
    assert set(cur.keys()) == set(snap.keys())
    for k, orig in snap.items():
        assert torch.equal(cur[k], orig), f"Parameter/buffer {k!r} was modified!"


def _assert_no_dangling_hooks(model: LoopChessTransformer) -> None:
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0
        assert len(mod._forward_pre_hooks) == 0


# ---------------------------------------------------------------------------
# 1. Head ID Helpers
# ---------------------------------------------------------------------------


def test_head_id_helpers_and_validation() -> None:
    assert VALID_INTERVENTION_MODES == frozenset({"zero", "mean", "patch"})
    assert len(CHESS_SEMANTIC_ROUTING_METRICS) == 5

    assert format_head_id(0, 0) == "L0H0"
    assert format_head_id(5, 7) == "L5H7"
    assert parse_head_id("L5H7") == (5, 7)
    assert parse_head_id("  L2H3 ") == (2, 3)

    heads_48 = enumerate_core_heads(6, 8)
    assert len(heads_48) == 48
    assert heads_48[0] == (0, 0)
    assert heads_48[-1] == (5, 7)

    with pytest.raises(ValueError, match="non-negative"):
        format_head_id(-1, 0)
    with pytest.raises(ValueError, match="Invalid head_id"):
        parse_head_id("layer0_head1")
    with pytest.raises(ValueError, match=">= 1"):
        enumerate_core_heads(0, 8)


# ---------------------------------------------------------------------------
# 2. Core Head Output & Attention Extraction
# ---------------------------------------------------------------------------


def test_extract_core_head_outputs_shapes_attention_and_minibatch_parity() -> None:
    cfg, base_model, _ = _make_tiny_models()
    x = _encode_batch(_TEST_FENS)
    snap = _snapshot_weights(base_model)

    full = extract_core_head_outputs(
        base_model,
        x,
        num_loops=4,
        return_attention_weights=True,
        return_outputs=True,
        return_loop_outputs=True,
    )
    _assert_weights_unchanged(base_model, snap)
    _assert_no_dangling_hooks(base_model)

    assert full["head_outputs"].shape == (
        4,
        cfg.n_core,
        cfg.n_heads,
        len(_TEST_FENS),
        64,
        cfg.d_head,
    )
    assert full["head_means"].shape == (4, cfg.n_core, cfg.n_heads, 64, cfg.d_head)
    assert full["attention_weights"] is not None
    assert full["attention_weights"].shape == (4, cfg.n_core, cfg.n_heads, len(_TEST_FENS), 64, 64)
    assert full["outputs"] is not None
    assert full["outputs"]["policy_logits"].shape == (len(_TEST_FENS), cfg.num_policy_moves)
    assert full["loop_outputs"] is not None
    assert len(full["loop_outputs"]) == 4

    # Accessor returns exact (N, 64, d_head)
    h_slice = get_head_output(full, loop=2, layer=1, head=3)
    assert h_slice.shape == (len(_TEST_FENS), 64, cfg.d_head)
    assert torch.equal(h_slice, full["head_outputs"][1, 1, 3])

    with pytest.raises(KeyError, match="Loop"):
        get_head_output(full, loop=99, layer=0, head=0)
    with pytest.raises(KeyError, match="Layer"):
        get_head_output(full, loop=1, layer=99, head=0)
    with pytest.raises(IndexError, match="Head"):
        get_head_output(full, loop=1, layer=0, head=99)

    # Attention probabilities are valid distributions summing to 1 along key axis.
    attn = full["attention_weights"]
    assert torch.all(attn >= 0.0)
    torch.testing.assert_close(
        attn.sum(dim=-1), torch.ones_like(attn.sum(dim=-1)), atol=1e-5, rtol=1e-5
    )

    # Verify extracted attention weights reproduce ChessBlock's exact value-weighted head output
    # on loop 1, layer 0 (using prelude output directly).
    with torch.no_grad():
        e = base_model.forward_prelude(x)
        blk0 = base_model.core_blocks[0]
        h0 = blk0.norm1(e)
        qkv = blk0.qkv_proj(h0).reshape(len(_TEST_FENS), 64, 3, cfg.n_heads, cfg.d_head)
        _, _, v0 = qkv.unbind(dim=2)
        v0 = v0.transpose(1, 2)  # (N, H, 64, d_head)
        probs0 = attn[0, 0].permute(1, 0, 2, 3)  # (N, H, 64, 64)
        manual_head_out = torch.matmul(probs0, v0).permute(1, 0, 2, 3)  # (H, N, 64, d_head)
        torch.testing.assert_close(
            manual_head_out, full["head_outputs"][0, 0], atol=1e-5, rtol=1e-5
        )

    # Mini-batch parity (batch_size=2 vs full batch=4)
    batched = extract_core_head_outputs(
        base_model,
        x,
        num_loops=4,
        batch_size=2,
        return_attention_weights=True,
        return_outputs=True,
        return_loop_outputs=True,
    )
    torch.testing.assert_close(batched["head_outputs"], full["head_outputs"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batched["head_means"], full["head_means"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        batched["attention_weights"], full["attention_weights"], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        batched["outputs"]["policy_logits"], full["outputs"]["policy_logits"], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        batched["outputs"]["max_attn_logit"],
        full["outputs"]["max_attn_logit"],
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        batched["outputs"]["layer_max_attn_logits"],
        full["outputs"]["layer_max_attn_logits"],
        atol=1e-5,
        rtol=1e-5,
    )

    # Subset layers & loops extraction with return_outputs=False
    sub = extract_core_head_outputs(
        base_model,
        x,
        num_loops=4,
        layers=[1],
        loops=[2, 4],
        return_outputs=False,
    )
    assert sub["outputs"] is None
    assert sub["attention_weights"] is None
    assert sub["head_outputs"].shape == (2, 1, cfg.n_heads, len(_TEST_FENS), 64, cfg.d_head)
    torch.testing.assert_close(
        sub["head_outputs"][0, 0], full["head_outputs"][1, 1], atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        sub["head_outputs"][1, 0], full["head_outputs"][3, 1], atol=1e-6, rtol=1e-6
    )


# ---------------------------------------------------------------------------
# 3. Causal Head Interventions (Zero, Mean, Patch) & Weight Immutability
# ---------------------------------------------------------------------------


def test_run_with_head_intervention_zero_mean_and_exact_equivalence() -> None:
    cfg, base_model, _ = _make_tiny_models()
    x = _encode_batch(_TEST_FENS)
    snap = _snapshot_weights(base_model)

    extracted = extract_core_head_outputs(
        base_model, x, num_loops=4, return_outputs=True, return_loop_outputs=True
    )
    base_logits = extracted["outputs"]["policy_logits"]

    # alpha=0.0 is strictly bit-identical to unperturbed forward pass
    id_res = run_with_head_intervention(
        base_model, x, heads=[(0, 2)], mode="zero", num_loops=4, alpha=0.0
    )
    assert torch.equal(id_res["outputs"]["policy_logits"], base_logits)

    # Zero-ablating (layer=1, head=2) across ALL loops MUST match zeroing columns [2*d_h : 3*d_h]
    # of core_blocks[1].o_proj.weight in a cloned model!
    zero_res = run_with_head_intervention(
        base_model, x, heads=[(1, 2)], mode="zero", num_loops=4, alpha=1.0
    )
    cloned = copy.deepcopy(base_model)
    with torch.no_grad():
        c0 = 2 * cfg.d_head
        c1 = 3 * cfg.d_head
        cloned.core_blocks[1].o_proj.weight[:, c0:c1].zero_()
        cloned_out = cloned(x, num_loops=4)
    torch.testing.assert_close(
        zero_res["outputs"]["policy_logits"], cloned_out["policy_logits"], atol=1e-5, rtol=1e-5
    )
    assert not torch.allclose(zero_res["outputs"]["policy_logits"], base_logits, atol=1e-5)

    # Partial alpha=0.5 zero scaling differs from both alpha=0 and alpha=1
    half_zero = run_with_head_intervention(
        base_model, x, heads=[(1, 2)], mode="zero", num_loops=4, alpha=0.5
    )
    assert not torch.allclose(
        half_zero["outputs"]["policy_logits"], zero_res["outputs"]["policy_logits"], atol=1e-5
    )

    # Loop-scoped ablation on loops=[3, 4] leaves loops 1 & 2 bit-identical!
    late_res = run_with_head_intervention(
        base_model,
        x,
        heads=[(0, 1)],
        mode="zero",
        loops=[3, 4],
        num_loops=4,
        return_loop_outputs=True,
    )
    assert late_res["loop_outputs"] is not None
    assert torch.equal(
        late_res["loop_outputs"][0]["policy_logits"],
        extracted["loop_outputs"][0]["policy_logits"],
    )
    assert torch.equal(
        late_res["loop_outputs"][1]["policy_logits"],
        extracted["loop_outputs"][1]["policy_logits"],
    )
    assert not torch.allclose(
        late_res["loop_outputs"][2]["policy_logits"],
        extracted["loop_outputs"][2]["policy_logits"],
        atol=1e-5,
    )

    # Mean ablation across all supported mean_head_outputs formats
    mean_cache = run_with_head_intervention(
        base_model,
        x,
        heads=[(0, 0), (1, 3)],
        mode="mean",
        num_loops=4,
        mean_head_outputs=extracted,
    )
    mean_tensor_5d = run_with_head_intervention(
        base_model,
        x,
        heads=[(0, 0), (1, 3)],
        mode="mean",
        num_loops=4,
        mean_head_outputs=extracted["head_means"],
        batch_size=2,
    )
    torch.testing.assert_close(
        mean_cache["outputs"]["policy_logits"],
        mean_tensor_5d["outputs"]["policy_logits"],
        atol=1e-5,
        rtol=1e-5,
    )

    # Loop-invariant 4D mean tensor and (loop, layer, head) mapping with (1, 64, d_head) squeeze
    loop_inv_mean = extracted["head_means"].mean(dim=0)  # (L, H, 64, d_head)
    res_4d = run_with_head_intervention(
        base_model,
        x,
        heads=[(0, 1)],
        mode="mean",
        num_loops=4,
        mean_head_outputs=loop_inv_mean,
        alpha=0.5,
    )
    mean_map = {
        (r, 0, 1): loop_inv_mean[0, 1].unsqueeze(0)  # (1, 64, d_head)
        for r in range(1, 5)
    }
    res_map = run_with_head_intervention(
        base_model,
        x,
        heads=[(0, 1)],
        mode="mean",
        num_loops=4,
        mean_head_outputs=mean_map,
        alpha=0.5,
    )
    torch.testing.assert_close(
        res_4d["outputs"]["policy_logits"],
        res_map["outputs"]["policy_logits"],
        atol=1e-6,
        rtol=1e-6,
    )

    _assert_weights_unchanged(base_model, snap)
    _assert_no_dangling_hooks(base_model)


def test_cross_model_base_pln_patching_and_hook_cleanup_on_error() -> None:
    cfg, base_model, pln_model = _make_tiny_models()
    x = _encode_batch(_TEST_FENS)
    snap_base = _snapshot_weights(base_model)
    snap_pln = _snapshot_weights(pln_model)

    base_cache = extract_core_head_outputs(base_model, x, num_loops=4, return_outputs=True)
    pln_cache = extract_core_head_outputs(pln_model, x, num_loops=4, return_outputs=True)

    # Self-patching ALL heads of base_model with base_model's own activations = exact identity!
    all_heads = enumerate_core_heads(cfg.n_core, cfg.n_heads)
    self_patch = run_with_head_intervention(
        base_model,
        x,
        heads=all_heads,
        mode="patch",
        num_loops=4,
        donor_head_outputs=base_cache,
    )
    torch.testing.assert_close(
        self_patch["outputs"]["policy_logits"],
        base_cache["outputs"]["policy_logits"],
        atol=1e-5,
        rtol=1e-5,
    )

    # Base <- PLN single-head & top-k patching (on-the-fly vs cached vs 6D tensor vs tuple dict)
    single_cached = patch_heads_between_models(
        base_model,
        pln_model,
        x,
        heads=[(0, 2)],
        num_loops=4,
        donor_cache=pln_cache,
    )
    single_fresh = patch_heads_between_models(
        base_model,
        pln_model,
        x,
        heads=[(0, 2)],
        num_loops=4,
        batch_size=2,
    )
    torch.testing.assert_close(
        single_cached["outputs"]["policy_logits"],
        single_fresh["outputs"]["policy_logits"],
        atol=1e-5,
        rtol=1e-5,
    )
    assert not torch.allclose(
        single_cached["outputs"]["policy_logits"],
        base_cache["outputs"]["policy_logits"],
        atol=1e-5,
    )

    # Top-k cross-model patching in BOTH directions (Base <- PLN and PLN <- Base)
    topk_b2p = patch_heads_between_models(
        base_model,
        pln_model,
        x,
        heads=[(0, 1), (1, 3)],
        loops=[2, 4],
        num_loops=4,
        alpha=0.75,
        donor_cache=pln_cache,
    )
    assert topk_b2p["intervention"]["head_ids"] == ["L0H1", "L1H3"]
    assert topk_b2p["intervention"]["loops"] == (2, 4)

    topk_p2b = run_with_head_intervention(
        pln_model,
        x,
        heads=[(1, 0)],
        mode="patch",
        num_loops=4,
        donor_head_outputs=base_cache["head_outputs"],
    )
    donor_map = {(r, 1, 0): base_cache["head_outputs"][r - 1, 1, 0] for r in range(1, 5)}
    topk_p2b_map = run_with_head_intervention(
        pln_model,
        x,
        heads=[(1, 0)],
        mode="patch",
        num_loops=4,
        donor_head_outputs=donor_map,
    )
    torch.testing.assert_close(
        topk_p2b["outputs"]["policy_logits"],
        topk_p2b_map["outputs"]["policy_logits"],
        atol=1e-6,
        rtol=1e-6,
    )

    # Exception inside hook MUST still clean up all hooks cleanly!
    bad_donor = torch.zeros((4, cfg.n_core, cfg.n_heads, len(_TEST_FENS), 64, cfg.d_head + 1))
    with pytest.raises(ValueError, match="Donor slice shape"):
        run_with_head_intervention(
            base_model,
            x,
            heads=[(0, 0)],
            mode="patch",
            num_loops=4,
            donor_head_outputs=bad_donor,
        )

    _assert_weights_unchanged(base_model, snap_base)
    _assert_weights_unchanged(pln_model, snap_pln)
    _assert_no_dangling_hooks(base_model)
    _assert_no_dangling_hooks(pln_model)


def test_decode_legal_top1_and_wdl() -> None:
    _, base_model, _ = _make_tiny_models()
    x = _encode_batch(_TEST_FENS)
    with torch.no_grad():
        out = base_model(x, num_loops=2)

    moves, wdl = decode_legal_top1_and_wdl(out["policy_logits"], out["wdl_logits"], _TEST_FENS)
    assert len(moves) == len(_TEST_FENS)
    assert wdl.shape == (len(_TEST_FENS), 3)
    np.testing.assert_allclose(wdl.sum(axis=-1), np.ones(len(_TEST_FENS)), atol=1e-6)
    for fen, uci in zip(_TEST_FENS, moves, strict=True):
        board = chess.Board(fen)
        assert chess.Move.from_uci(uci) in board.legal_moves

    # Validation errors
    with pytest.raises(ValueError, match="non-empty"):
        decode_legal_top1_and_wdl(out["policy_logits"], out["wdl_logits"], [])
    with pytest.raises(ValueError, match="policy_logits"):
        decode_legal_top1_and_wdl(np.zeros((2, 10)), np.zeros((4, 3)), _TEST_FENS)
    with pytest.raises(ValueError, match="wdl_logits"):
        decode_legal_top1_and_wdl(out["policy_logits"], np.zeros((4, 2)), _TEST_FENS)
    # Checkmate board -> zero legal moves
    mate_fen = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    with pytest.raises(ValueError, match="no legal moves"):
        decode_legal_top1_and_wdl(out["policy_logits"][:1], out["wdl_logits"][:1], [mate_fen])


# ---------------------------------------------------------------------------
# 4. Chess-Semantic Masks & Attention Routing Scores
# ---------------------------------------------------------------------------


def test_build_chess_semantic_masks_and_perspective_flip() -> None:
    masks_flip = build_chess_semantic_masks(_TEST_FENS, flip_if_black=True)
    masks_raw = build_chess_semantic_masks(_TEST_FENS, flip_if_black=False)

    for metric in CHESS_SEMANTIC_ROUTING_METRICS:
        assert masks_flip[metric].shape == (len(_TEST_FENS), 64, 64)
        assert masks_flip[metric].dtype == bool

    # Self-square is exact 64x64 diagonal on every board
    for i in range(len(_TEST_FENS)):
        np.testing.assert_array_equal(masks_flip["self_square"][i], np.eye(64, dtype=bool))

    # Board 0 (White to move): flip_if_black=True == flip_if_black=False
    for metric in CHESS_SEMANTIC_ROUTING_METRICS:
        np.testing.assert_array_equal(masks_flip[metric][0], masks_raw[metric][0])

    # Board 2 (Re1 -> e5 Knight -> e8 King): verify direct ray AND x-ray pin (e1 <-> e8)!
    e1, e5, e8 = chess.E1, chess.E5, chess.E8
    assert masks_flip["tactical_ray"][2, e1, e5]
    assert masks_flip["tactical_ray"][2, e1, e8]
    assert masks_flip["piece_capture"][2, e1, e5]
    assert masks_flip["attacker_defender"][2, e1, e5]

    # Board 1 (Black to move): legal capture exd4 (e5=36, d4=27) -> flipped squares (36^56=20, 27^56=35)
    assert masks_raw["piece_capture"][1, chess.E5, chess.D4]
    assert masks_flip["piece_capture"][1, chess.E5 ^ 56, chess.D4 ^ 56]

    # Board 3 (Black to move): Black Queen on f6 attacks g2/f3 near White's king on g1 -> king_safety
    assert masks_raw["king_safety"][3, chess.G1, chess.G2]
    assert masks_flip["king_safety"][3, chess.G1 ^ 56, chess.G2 ^ 56]

    with pytest.raises(ValueError, match="non-empty"):
        build_chess_semantic_masks([])


def test_compute_head_attention_routing_scores_analytical_and_model() -> None:
    fens = list(_TEST_FENS)
    n = len(fens)
    masks = build_chess_semantic_masks(fens, flip_if_black=True)

    # Build analytical 4-loop, 1-layer, 4-head attention tensor (4, 1, 4, N, 64, 64):
    # - L0H0: pure identity (self_square enrichment == 64.0, entropy == 0.0)
    # - L0H1: pure uniform 1/64 (all enrichments == 1.0, entropy == log(64))
    # - L0H2: routes strictly onto piece_capture squares where active (else uniform)
    # - L0H3: sharpens monotonically from uniform (loop 1) toward identity (loop 4) -> slope < 0
    attn = np.zeros((4, 1, 4, n, 64, 64), dtype=np.float64)
    eye = np.eye(64, dtype=np.float64)
    unif = np.full((64, 64), 1.0 / 64.0, dtype=np.float64)

    attn[:, 0, 0, :] = eye[None, :, :]
    attn[:, 0, 1, :] = unif[None, :, :]
    for i in range(n):
        cap = masks["piece_capture"][i].astype(np.float64)
        row_sums = cap.sum(axis=-1, keepdims=True)
        cap_attn = np.where(row_sums > 0, cap / np.maximum(row_sums, 1.0), unif)
        attn[:, 0, 2, i] = cap_attn
    for r_pos, blend in enumerate((0.0, 0.3, 0.6, 0.9)):
        attn[r_pos, 0, 3, :] = ((1.0 - blend) * unif + blend * eye)[None, :, :]

    report = compute_head_attention_routing_scores(attn, fens, top_k=2)
    assert report["n_total_heads"] == 4
    assert report["loops"] == [1, 2, 3, 4]

    h0 = report["per_head"]["L0H0"]
    assert h0["dominant_semantic_role"] == "self_square"
    assert h0["semantics"]["self_square"]["mean_mass"] == pytest.approx(1.0, abs=1e-6)
    assert h0["semantics"]["self_square"]["mean_enrichment"] == pytest.approx(64.0, abs=1e-5)
    assert h0["entropy_mean"] == pytest.approx(0.0, abs=1e-6)

    h1 = report["per_head"]["L0H1"]
    assert h1["entropy_mean"] == pytest.approx(math.log(64.0), abs=1e-6)
    for metric in CHESS_SEMANTIC_ROUTING_METRICS:
        assert h1["semantics"][metric]["mean_enrichment"] == pytest.approx(1.0, abs=1e-6)

    h2 = report["per_head"]["L0H2"]
    assert h2["dominant_semantic_role"] == "piece_capture"
    assert h2["semantics"]["piece_capture"]["mean_mass"] == pytest.approx(1.0, abs=1e-6)
    assert h2["semantics"]["piece_capture"]["mean_enrichment"] > 10.0

    h3 = report["per_head"]["L0H3"]
    assert h3["entropy_slope"] < -0.1
    assert h3["entropy_late_minus_early"] < -0.2
    assert report["top_heads_by_metric"]["sharpest_entropy"][0] == "L0H0"
    assert report["top_heads_by_metric"]["broadest_entropy"][0] == "L0H1"

    # Quiet starting position only -> 0 legal captures handled cleanly without NaN/div-by-zero
    start_only = compute_head_attention_routing_scores(attn[:1, :, :, :1], [chess.STARTING_FEN])
    assert start_only["per_head"]["L0H1"]["semantics"]["piece_capture"]["n_active_boards"] == 0
    assert start_only["per_head"]["L0H1"]["semantics"]["piece_capture"]["mean_enrichment"] == 0.0
    assert start_only["per_head"]["L0H1"]["entropy_slope"] == 0.0

    # End-to-end with real tiny LoopChessTransformer extracted attention weights
    _, base_model, _ = _make_tiny_models()
    x = _encode_batch(_TEST_FENS)
    ext = extract_core_head_outputs(
        base_model, x, num_loops=4, return_attention_weights=True, return_outputs=False
    )
    model_routing = compute_head_attention_routing_scores(
        ext["attention_weights"], _TEST_FENS, loops=ext["loops"], layers=ext["layers"]
    )
    assert model_routing["n_total_heads"] == 8
    assert set(model_routing["loop_entropy_profile"].keys()) == {"1", "2", "3", "4"}


# ---------------------------------------------------------------------------
# 5. Statistical 48-Head Localization, Holm-Bonferroni & Structure-Function Coupling
# ---------------------------------------------------------------------------


def test_evaluate_interp19_head_localization_48_heads_and_coupling() -> None:
    rng = np.random.default_rng(2026)
    n_pos = 24
    heads_48 = [format_head_id(li, hi) for li, hi in enumerate_core_heads(6, 8)]

    base_cp = rng.uniform(5.0, 25.0, size=n_pos)
    base_cp[:4] = 0.0
    sf_wdl = np.tile(np.array([0.6, 0.25, 0.15]), (n_pos, 1))
    base_wdl = np.clip(sf_wdl + rng.normal(0.0, 0.02, size=(n_pos, 3)), 0.01, 0.98)
    base_wdl /= base_wdl.sum(axis=-1, keepdims=True)
    base_moves = [f"e2e4_{i}" for i in range(n_pos)]

    specialist_deg = {"L2H3": 85.0, "L4H1": 65.0, "L5H7": 55.0}
    beneficial_imp = {"L1H2": -12.0}

    head_cp: dict[str, np.ndarray] = {}
    head_wdl: dict[str, np.ndarray] = {}
    head_moves: dict[str, list[str]] = {}
    head_sf_top1: dict[str, np.ndarray] = {}

    # Also build a matched synthetic routing_summary so specialist heads have high tactical_ray enrichment
    routing_per_head: dict[str, dict[str, object]] = {}

    for hid in heads_48:
        if hid in specialist_deg:
            delta = specialist_deg[hid]
            cp = base_cp + delta + rng.uniform(0.0, 10.0, size=n_pos)
            wdl = np.clip(sf_wdl + np.array([0.25, -0.15, -0.10]), 0.01, 0.98)
            wdl /= wdl.sum(axis=-1, keepdims=True)
            moves = [f"alt_{i}" if i < 18 else base_moves[i] for i in range(n_pos)]
            ray_enrich = 8.0 + delta / 20.0
        elif hid in beneficial_imp:
            cp = np.maximum(0.0, base_cp + beneficial_imp[hid])
            wdl = sf_wdl.copy()
            moves = [f"best_{i}" if i < 12 else base_moves[i] for i in range(n_pos)]
            ray_enrich = 6.0
        else:
            cp = np.maximum(0.0, base_cp + rng.normal(0.0, 0.4, size=n_pos))
            wdl = base_wdl.copy()
            moves = list(base_moves)
            ray_enrich = 1.0 + 2.0 * abs(float(np.mean(cp - base_cp)))

        head_cp[hid] = cp
        head_wdl[hid] = wdl
        head_moves[hid] = moves
        head_sf_top1[hid] = cp <= 0.0
        routing_per_head[hid] = {
            "semantics": {
                m: {"mean_enrichment": ray_enrich if m == "tactical_ray" else 1.0}
                for m in CHESS_SEMANTIC_ROUTING_METRICS
            },
            "entropy_mean": 1.2 if hid in specialist_deg else 2.8,
            "entropy_slope": -0.2 if hid in specialist_deg else 0.0,
        }

    report = evaluate_interp19_head_localization(
        baseline_cp_losses=base_cp,
        baseline_wdl_probs=base_wdl,
        baseline_top1_moves=base_moves,
        sf_wdl_probs=sf_wdl,
        head_cp_losses=head_cp,
        head_wdl_probs=head_wdl,
        head_top1_moves=head_moves,
        baseline_sf_top1=(base_cp <= 0.0),
        head_sf_top1=head_sf_top1,
        routing_summary={"per_head": routing_per_head},
        n_bootstrap=200,
        n_permutations=1000,
        seed=42,
        top_k=4,
    )

    assert report["n_positions"] == n_pos
    assert report["n_heads_evaluated"] == 48
    assert set(report["per_layer_summary"].keys()) == {"L0", "L1", "L2", "L3", "L4", "L5"}

    # All 3 planted specialist degradation heads survive 48-way Holm-Bonferroni!
    for hid in specialist_deg:
        assert hid in report["significant_heads_cp_holm"]
        assert hid in report["significant_heads_brier_holm"]
        st = report["per_head"][hid]["cp_loss"]
        assert st["p_two_holm"] >= st["p_two_sided"]
        assert st["ci95_low"] <= st["delta"] <= st["ci95_high"]
        fl = report["per_head"][hid]["top1_flip"]
        assert fl["n_flips"] == 18
        assert fl["wilson_ci95_low"] <= fl["flip_rate"] <= fl["wilson_ci95_high"]
        assert fl["n_degraded_flips"] == 18

    # Beneficial head L1H2 is ranked #1 by cp_improvement!
    assert report["rankings"]["by_cp_improvement"][0] == "L1H2"
    assert report["per_head"]["L1H2"]["top1_flip"]["n_improved_flips"] > 0

    # Sparse circuit concentration
    assert report["circuit_sparsity"]["gini_abs_cp_impact"] > 0.65
    assert report["circuit_sparsity"]["topk_share_abs_cp_impact"] > 0.80

    # Structure-function coupling detects strong positive Spearman correlation with tactical_ray
    coupling = report["structure_function_coupling"]
    assert coupling is not None
    assert coupling["abs_delta_cp_loss"]["tactical_ray"]["spearman_rho"] > 0.3

    # select_top_k_heads returns exact (layer, head) tuples
    top3_deg = select_top_k_heads(report, k=3, rank_by="cp_degradation")
    assert top3_deg == [(2, 3), (4, 1), (5, 7)]
    top1_imp = select_top_k_heads(report, k=1, rank_by="cp_improvement")
    assert top1_imp == [(1, 2)]

    # Gini edge cases
    assert compute_gini_coefficient([]) == 0.0
    assert compute_gini_coefficient([0.0, 0.0, 0.0]) == 0.0
    assert compute_gini_coefficient([1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.0, abs=1e-12)
    assert compute_gini_coefficient([0.0, 0.0, 0.0, 10.0]) == pytest.approx(0.75, abs=1e-12)


# ---------------------------------------------------------------------------
# 6. Validation & Error-Handling Coverage
# ---------------------------------------------------------------------------


def test_validation_error_paths() -> None:
    _, base_model, _ = _make_tiny_models()
    x = _encode_batch(_TEST_FENS[:2])

    with pytest.raises(ValueError, match="core_blocks"):
        extract_core_head_outputs(torch.nn.Linear(2, 2), x)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        extract_core_head_outputs(base_model, torch.zeros((2, 64)))
    with pytest.raises(ValueError, match="num_loops"):
        extract_core_head_outputs(base_model, x, num_loops=0)
    with pytest.raises(ValueError, match="layer_idx"):
        extract_core_head_outputs(base_model, x, layers=[99])
    with pytest.raises(ValueError, match="layers must be non-empty"):
        extract_core_head_outputs(base_model, x, layers=[])
    with pytest.raises(ValueError, match="1-indexed"):
        extract_core_head_outputs(base_model, x, loops=[0])
    with pytest.raises(ValueError, match="loops must be non-empty"):
        extract_core_head_outputs(base_model, x, loops=[])
    with pytest.raises(ValueError, match="batch_size"):
        extract_core_head_outputs(base_model, x, batch_size=0)

    with pytest.raises(ValueError, match="mode"):
        run_with_head_intervention(base_model, x, heads=[(0, 0)], mode="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alpha"):
        run_with_head_intervention(base_model, x, heads=[(0, 0)], alpha=1.5)
    with pytest.raises(ValueError, match="non-empty"):
        run_with_head_intervention(base_model, x, heads=[])
    with pytest.raises(ValueError, match="mean_head_outputs"):
        run_with_head_intervention(base_model, x, heads=[(0, 0)], mode="mean")
    with pytest.raises(ValueError, match="donor_head_outputs"):
        run_with_head_intervention(base_model, x, heads=[(0, 0)], mode="patch")
    with pytest.raises(ValueError, match="layer_idx"):
        run_with_head_intervention(base_model, x, heads=[(99, 0)])
    with pytest.raises(ValueError, match="head_idx"):
        run_with_head_intervention(base_model, x, heads=[(0, 99)])

    # Bad mean/donor target structures
    with pytest.raises(KeyError, match="missing"):
        run_with_head_intervention(base_model, x, heads=[(0, 0)], mode="mean", mean_head_outputs={})
    with pytest.raises(ValueError, match="4D or 5D"):
        run_with_head_intervention(
            base_model, x, heads=[(0, 0)], mode="mean", mean_head_outputs=torch.zeros((2, 2))
        )
    with pytest.raises(TypeError, match="Unsupported mean_head_outputs"):
        run_with_head_intervention(
            base_model,
            x,
            heads=[(0, 0)],
            mode="mean",
            mean_head_outputs=123,  # type: ignore[arg-type]
        )
    with pytest.raises(KeyError, match="missing"):
        run_with_head_intervention(
            base_model, x, heads=[(0, 0)], mode="patch", donor_head_outputs={}
        )
    with pytest.raises(ValueError, match="shape"):
        run_with_head_intervention(
            base_model, x, heads=[(0, 0)], mode="patch", donor_head_outputs=torch.zeros((2, 2))
        )
    with pytest.raises(TypeError, match="Unsupported donor_head_outputs"):
        run_with_head_intervention(
            base_model,
            x,
            heads=[(0, 0)],
            mode="patch",
            donor_head_outputs="bad",  # type: ignore[arg-type]
        )

    # Routing score validation errors
    with pytest.raises(ValueError, match="shape"):
        compute_head_attention_routing_scores(np.zeros((2, 2, 2)), _TEST_FENS[:2])
    with pytest.raises(ValueError, match="len\\(fens\\)"):
        compute_head_attention_routing_scores(np.zeros((1, 1, 1, 2, 64, 64)), _TEST_FENS[:1])
    with pytest.raises(ValueError, match="len\\(loops\\)"):
        compute_head_attention_routing_scores(
            np.zeros((1, 1, 1, 1, 64, 64)), _TEST_FENS[:1], loops=[1, 2]
        )
    with pytest.raises(ValueError, match="len\\(layers\\)"):
        compute_head_attention_routing_scores(
            np.zeros((1, 1, 1, 1, 64, 64)), _TEST_FENS[:1], layers=[0, 1]
        )

    # Localization validation & non-canonical head IDs
    sf = np.array([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2]])
    rep_custom = evaluate_interp19_head_localization(
        baseline_cp_losses=[10.0, 20.0],
        baseline_wdl_probs=sf,
        baseline_top1_moves=["e2e4", "d2d4"],
        sf_wdl_probs=sf,
        head_cp_losses={"custom_head": [10.0, 20.0]},
        head_wdl_probs={"custom_head": sf},
        head_top1_moves={"custom_head": ["e2e4", "d2d4"]},
        n_bootstrap=50,
        n_permutations=50,
    )
    assert rep_custom["per_head"]["custom_head"]["layer"] is None
    assert rep_custom["per_head"]["custom_head"]["top1_flip"]["n_flips"] == 0
    assert rep_custom["per_layer_summary"] == {}

    with pytest.raises(ValueError, match="k must be >= 1"):
        select_top_k_heads(rep_custom, k=0)
    with pytest.raises(ValueError, match="rank_by"):
        select_top_k_heads(rep_custom, k=1, rank_by="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-empty"):
        evaluate_interp19_head_localization(
            baseline_cp_losses=[],
            baseline_wdl_probs=np.zeros((0, 3)),
            baseline_top1_moves=[],
            sf_wdl_probs=np.zeros((0, 3)),
            head_cp_losses={"L0H0": []},
            head_wdl_probs={"L0H0": np.zeros((0, 3))},
            head_top1_moves={"L0H0": []},
        )
    with pytest.raises(ValueError, match="shape"):
        evaluate_interp19_head_localization(
            baseline_cp_losses=[1.0],
            baseline_wdl_probs=np.zeros((1, 2)),
            baseline_top1_moves=["e2e4"],
            sf_wdl_probs=np.zeros((1, 3)),
            head_cp_losses={"L0H0": [1.0]},
            head_wdl_probs={"L0H0": np.zeros((1, 3))},
            head_top1_moves={"L0H0": ["e2e4"]},
        )
    with pytest.raises(ValueError, match="keys must match"):
        evaluate_interp19_head_localization(
            baseline_cp_losses=[1.0],
            baseline_wdl_probs=np.zeros((1, 3)),
            baseline_top1_moves=["e2e4"],
            sf_wdl_probs=np.zeros((1, 3)),
            head_cp_losses={"L0H0": [1.0]},
            head_wdl_probs={"L0H1": np.zeros((1, 3))},
            head_top1_moves={"L0H0": ["e2e4"]},
        )
