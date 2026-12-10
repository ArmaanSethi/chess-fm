"""Deterministic unit tests for INTERP #17 causal weight surgery & linear weight soups."""

from __future__ import annotations

import chess
import numpy as np
import pytest
import torch

import chessfm.interp as interp_pkg
from chessfm.chess_transformer.config import ChessTransformerConfig
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.chess_transformer.move_vocab import VOCAB_SIZE
from chessfm.interp.interp15 import PyTorchRawLogitBackend, canonical_fen5
from chessfm.interp.interp17 import (
    CANONICAL_INTERP17_VARIANTS,
    CANONICAL_MODULE_GROUPS,
    INTERP17_VARIANT_SPECS,
    CachedTrunkBackend,
    TrunkSharedReadoutBackend,
    build_interp17_variant_state_dict,
    build_linear_soup_state_dict,
    build_surgical_graft_state_dict,
    classify_loop_param_key,
    classify_loop_submodule_key,
    compute_latent_geometry_from_deltas,
    compute_latent_geometry_metrics,
    compute_linear_cka,
    compute_pareto_frontier,
    compute_tensor_spectral_stats,
    compute_weight_diff_forensics,
    evaluate_interp17_mcts64_causal,
    evaluate_interp17_nodes1,
    evaluate_interp17_puzzles,
    validate_and_partition_state_dicts,
)


def _make_tiny_loop_config() -> ChessTransformerConfig:
    return ChessTransformerConfig(
        name="tiny_loop_interp17",
        d_model=32,
        n_layers=4,
        n_heads=4,
        d_ff=64,
        bias_type="smolgen",
        smolgen_c_h=8,
        smolgen_d_g=16,
        smolgen_d_p=16,
        n_prelude=1,
        n_core=2,
        n_coda=1,
        default_loops=4,
        max_loops=8,
        loop_regime="ouro_halt",
    )


def _make_base_and_pln_models(
    seed: int = 2026,
) -> tuple[ChessTransformerConfig, LoopChessTransformer, LoopChessTransformer]:
    cfg = _make_tiny_loop_config()
    torch.manual_seed(seed)
    base_model = LoopChessTransformer(cfg).eval()
    pln_model = LoopChessTransformer(cfg).eval()
    with torch.no_grad():
        gen = torch.Generator().manual_seed(seed + 1)
        for name, p_pln in pln_model.named_parameters():
            p_base = dict(base_model.named_parameters())[name]
            noise = torch.randn(p_base.shape, generator=gen, dtype=torch.float32) * 0.01
            p_pln.copy_(p_base + noise)
    return cfg, base_model, pln_model


# ---------------------------------------------------------------------------
# 1. Key Classification & State-Dict Partitioning
# ---------------------------------------------------------------------------


def test_exports_and_canonical_specs() -> None:
    assert len(CANONICAL_MODULE_GROUPS) == 5
    assert len(CANONICAL_INTERP17_VARIANTS) == 12
    assert tuple(INTERP17_VARIANT_SPECS.keys()) == CANONICAL_INTERP17_VARIANTS
    for name in (
        "CANONICAL_INTERP17_VARIANTS",
        "CANONICAL_MODULE_GROUPS",
        "CachedTrunkBackend",
        "TrunkSharedReadoutBackend",
        "compute_weight_diff_forensics",
        "compute_linear_cka",
        "evaluate_interp17_mcts64_causal",
    ):
        assert hasattr(interp_pkg, name)


def test_classify_keys_and_errors() -> None:
    assert classify_loop_param_key("embedder.proj.weight") == "prelude"
    assert classify_loop_param_key("prelude_blocks.0.qkv_proj.weight") == "prelude"
    assert classify_loop_param_key("core_blocks.3.ffn.w_up.weight") == "core"
    assert classify_loop_param_key("shared_smolgen_proj.weight") == "core"
    assert classify_loop_param_key("halting_gate.proj.bias") == "core"
    assert classify_loop_param_key("coda_blocks.1.o_proj.weight") == "coda"
    assert classify_loop_param_key("final_norm.weight") == "coda"
    assert classify_loop_param_key("heads.policy_head.weight") == "policy_head"
    assert classify_loop_param_key("heads.pv_head.proj.weight") == "policy_head"
    assert classify_loop_param_key("heads.value_head.wdl_proj.weight") == "value_head"
    assert classify_loop_param_key("heads.mlh_head.proj.bias") == "value_head"

    assert classify_loop_submodule_key("embedder.pos_emb.weight") == "embedder"
    assert classify_loop_submodule_key("prelude_blocks.1.norm1.weight") == "prelude_blocks.1"
    assert classify_loop_submodule_key("core_blocks.4.smolgen.fc1.weight") == "core_blocks.4"
    assert classify_loop_submodule_key("shared_smolgen_proj.weight") == "shared_smolgen_proj"
    assert classify_loop_submodule_key("halting_gate.norm.weight") == "halting_gate"
    assert classify_loop_submodule_key("coda_blocks.0.norm2.weight") == "coda_blocks.0"
    assert classify_loop_submodule_key("final_norm.weight") == "final_norm"
    assert classify_loop_submodule_key("heads.policy_head.bias") == "heads.policy_head"
    assert classify_loop_submodule_key("heads.pv_head.proj.bias") == "heads.pv_head"
    assert classify_loop_submodule_key("heads.value_head.norm.weight") == "heads.value_head"
    assert classify_loop_submodule_key("heads.mlh_head.proj.weight") == "heads.mlh_head"

    with pytest.raises(KeyError):
        classify_loop_param_key("unknown_module.weight")
    with pytest.raises(KeyError):
        classify_loop_submodule_key("heads.unknown_head.weight")


def test_validate_and_partition_state_dicts_exact_and_errors() -> None:
    _, base_model, pln_model = _make_base_and_pln_models()
    base_sd = base_model.state_dict()
    pln_sd = pln_model.state_dict()

    part = validate_and_partition_state_dicts(base_sd, pln_sd)
    assert part["n_leftover_keys"] == 0
    assert part["n_overlap_keys"] == 0
    assert part["total_tensors"] == len(base_sd)
    assert part["total_params"] == base_model.parameter_count()
    assert sum(g["n_params"] for g in part["groups"].values()) == part["total_params"]
    assert sum(g["n_tensors"] for g in part["groups"].values()) == part["total_tensors"]
    assert (
        pytest.approx(sum(g["param_fraction"] for g in part["groups"].values()), abs=1e-12) == 1.0
    )

    with pytest.raises(ValueError, match="non-empty"):
        validate_and_partition_state_dicts({}, pln_sd)

    bad_keys = dict(pln_sd)
    bad_keys.pop("final_norm.weight")
    with pytest.raises(ValueError, match="key mismatch"):
        validate_and_partition_state_dicts(base_sd, bad_keys)

    bad_shape = dict(pln_sd)
    bad_shape["final_norm.weight"] = torch.zeros(16)
    with pytest.raises(ValueError, match="Shape mismatch"):
        validate_and_partition_state_dicts(base_sd, bad_shape)

    bad_dtype = dict(pln_sd)
    bad_dtype["final_norm.weight"] = pln_sd["final_norm.weight"].to(torch.float64)
    with pytest.raises(ValueError, match="Dtype mismatch"):
        validate_and_partition_state_dicts(base_sd, bad_dtype)


# ---------------------------------------------------------------------------
# 2. Surgical Grafts & Linear Weight Soups
# ---------------------------------------------------------------------------


def test_surgical_graft_and_soup_identities_and_no_aliasing() -> None:
    _, base_model, pln_model = _make_base_and_pln_models()
    base_sd = base_model.state_dict()
    pln_sd = pln_model.state_dict()

    g_none = build_surgical_graft_state_dict(base_sd, pln_sd, ())
    g_all = build_surgical_graft_state_dict(base_sd, pln_sd, CANONICAL_MODULE_GROUPS)
    s0 = build_linear_soup_state_dict(base_sd, pln_sd, 0.0)
    s1 = build_linear_soup_state_dict(base_sd, pln_sd, 1.0)
    s5 = build_linear_soup_state_dict(base_sd, pln_sd, 0.5)

    for k in base_sd:
        assert torch.equal(g_none[k], base_sd[k])
        assert torch.equal(g_all[k], pln_sd[k])
        assert torch.equal(s0[k], base_sd[k])
        assert torch.equal(s1[k], pln_sd[k])
        expected_mid = (0.5 * base_sd[k].double() + 0.5 * pln_sd[k].double()).float()
        assert torch.allclose(s5[k], expected_mid, atol=1e-7)

    # Mutating returned tensor must not mutate original state_dict
    orig_val = float(base_sd["final_norm.weight"][0].item())
    s0["final_norm.weight"][0] = 999.0
    assert float(base_sd["final_norm.weight"][0].item()) == orig_val

    # Test canonical dispatcher across all 12 variants
    for v_name in CANONICAL_INTERP17_VARIANTS:
        sd = build_interp17_variant_state_dict(base_sd, pln_sd, v_name)
        assert len(sd) == len(base_sd)

    # Verify non-floating buffer handling in linear soup
    int_base = {"embedder.idx": torch.tensor([1, 2], dtype=torch.int64)}
    int_pln = {"embedder.idx": torch.tensor([3, 4], dtype=torch.int64)}
    mixed_int = build_linear_soup_state_dict(int_base, int_pln, 0.5)
    assert torch.equal(mixed_int["embedder.idx"], int_base["embedder.idx"])

    with pytest.raises(ValueError, match="Unknown graft_groups"):
        build_surgical_graft_state_dict(base_sd, pln_sd, ("nonexistent",))
    with pytest.raises(ValueError, match="lam must be finite"):
        build_linear_soup_state_dict(base_sd, pln_sd, 1.5)
    with pytest.raises(KeyError, match="Unknown INTERP #17 variant"):
        build_interp17_variant_state_dict(base_sd, pln_sd, "soup_099")


# ---------------------------------------------------------------------------
# 3. Part 17A: Spectral Stats & Weight-Diff Forensics
# ---------------------------------------------------------------------------


def test_compute_tensor_spectral_stats_exact_ranks() -> None:
    # Zero tensor
    z_stats = compute_tensor_spectral_stats(torch.zeros((4, 4)))
    assert z_stats["frobenius_norm"] == 0.0
    assert z_stats["effective_rank"] == 0.0
    assert z_stats["stable_rank"] == 0.0

    # 1D vector -> rank 1
    v_stats = compute_tensor_spectral_stats(torch.tensor([3.0, 4.0]))
    assert pytest.approx(v_stats["frobenius_norm"], abs=1e-9) == 5.0
    assert pytest.approx(v_stats["effective_rank"], abs=1e-9) == 1.0
    assert pytest.approx(v_stats["stable_rank"], abs=1e-9) == 1.0

    # 2D rank-1 outer product -> effective_rank == 1, stable_rank == 1
    u = torch.tensor([[1.0], [2.0], [3.0]])
    v = torch.tensor([[4.0, -1.0, 2.0, 0.5]])
    r1_stats = compute_tensor_spectral_stats(u @ v)
    assert pytest.approx(r1_stats["effective_rank"], abs=1e-6) == 1.0
    assert pytest.approx(r1_stats["stable_rank"], abs=1e-6) == 1.0
    assert pytest.approx(r1_stats["top1_energy_fraction"], abs=1e-6) == 1.0

    # 2D identity matrix I_6 -> effective_rank == 6, stable_rank == 6
    id_stats = compute_tensor_spectral_stats(torch.eye(6), top_k=5)
    assert pytest.approx(id_stats["effective_rank"], abs=1e-6) == 6.0
    assert pytest.approx(id_stats["stable_rank"], abs=1e-6) == 6.0
    assert len(id_stats["top_singular_values"]) == 5

    # 3D SpatialUnsharedPolicyHead (4, 8, 6) -> matricized (24, 8), max_rank == 8
    t3 = torch.randn((4, 8, 6))
    s3 = compute_tensor_spectral_stats(t3)
    assert s3["matricized_shape"] == [24, 8]
    assert s3["max_rank"] == 8
    assert 1.0 <= s3["effective_rank"] <= 8.0 + 1e-6

    # 4D tensor fallback
    s4 = compute_tensor_spectral_stats(torch.randn((2, 3, 4, 5)))
    assert s4["matricized_shape"] == [2, 60]
    assert s4["max_rank"] == 2

    with pytest.raises(ValueError, match="top_k"):
        compute_tensor_spectral_stats(torch.eye(3), top_k=0)


def test_compute_weight_diff_forensics_on_tiny_loop_model() -> None:
    _, base_model, pln_model = _make_base_and_pln_models()
    forensics = compute_weight_diff_forensics(base_model.state_dict(), pln_model.state_dict())

    assert forensics["partition_verification"]["n_leftover_keys"] == 0
    assert forensics["partition_verification"]["total_params"] == base_model.parameter_count()
    assert set(forensics["by_group"].keys()) == set(CANONICAL_MODULE_GROUPS)
    assert len(forensics["per_tensor"]) == len(base_model.state_dict())
    assert forensics["global"]["frobenius_diff"] > 0.0
    assert 0.0 < forensics["global"]["relative_drift"] < 1.0
    assert -1.0 <= forensics["global"]["cosine_similarity"] <= 1.0
    assert "shared_smolgen_proj" in forensics["by_submodule"]
    assert "heads.policy_head" in forensics["by_submodule"]
    assert len(forensics["ranked_groups_by_relative_drift"]) == 5


# ---------------------------------------------------------------------------
# 4. Part 17C-4: Exact Linear CKA & Latent Trajectory Geometry
# ---------------------------------------------------------------------------


def test_linear_cka_invariances_and_errors() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((24, 16))
    # Identity
    assert pytest.approx(compute_linear_cka(x, x), abs=1e-12) == 1.0
    # Orthogonal rotation + positive isotropic scaling + translation invariance
    q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    y = 3.7 * (x @ q) + rng.standard_normal((1, 16))
    assert pytest.approx(compute_linear_cka(x, y), abs=1e-10) == 1.0
    # 3D (N, 64, D) flattening support
    x3 = rng.standard_normal((12, 64, 8))
    assert pytest.approx(compute_linear_cka(x3, 2.0 * x3), abs=1e-10) == 1.0
    # Constant / zero matrix -> 0.0
    assert compute_linear_cka(x, np.ones_like(x)) == 0.0

    with pytest.raises(ValueError, match="ndim >= 2"):
        compute_linear_cka(np.zeros(5), np.zeros(5))
    with pytest.raises(ValueError, match="at least 2"):
        compute_linear_cka(np.zeros((1, 4)), np.zeros((1, 4)))
    with pytest.raises(ValueError, match="Sample count mismatch"):
        compute_linear_cka(np.zeros((4, 4)), np.zeros((5, 4)))
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        compute_linear_cka(bad, x)


def test_latent_geometry_metrics_exact_parity_with_deltas() -> None:
    rng = np.random.default_rng(11)
    n, seq, d, r = 10, 8, 16, 8
    # Construct exponentially contracting trajectory h_t = h_{t-1} + 0.5^t * step_dir
    h = rng.standard_normal((n, seq, d)).astype(np.float32)
    step_dir = rng.standard_normal((n, seq, d)).astype(np.float32)
    states = [h.copy()]
    for t in range(1, r + 1):
        h = h + (0.5**t) * step_dir
        states.append(h.copy())

    geom = compute_latent_geometry_metrics(states, states[-1])
    assert geom["n_samples"] == n
    assert geom["num_loops"] == r
    assert pytest.approx(geom["cka_vs_base_r8"], abs=1e-10) == 1.0
    assert pytest.approx(geom["mean_board_cosine_vs_base_r8"], abs=1e-6) == 1.0
    assert pytest.approx(geom["mean_square_cosine_vs_base_r8"], abs=1e-6) == 1.0
    assert pytest.approx(geom["relative_l2_vs_base_r8"], abs=1e-6) == 0.0
    # Exact 0.5^(8-1) = 1/128 contraction ratio
    assert pytest.approx(geom["contraction_ratio_r8_over_r1_mean"], rel=1e-5) == 0.5**7
    assert pytest.approx(geom["mean_step_contraction_factor"], rel=1e-5) == 0.5

    # Verify delta-only reconstruction path matches full state-norms path closely
    from chessfm.interp.loop_dynamics import compute_step_deltas

    d_res = compute_step_deltas([torch.from_numpy(s) for s in states])
    geom_recon = compute_latent_geometry_from_deltas(
        d_res["global_deltas"],
        d_res["relative_deltas"],
        states[-1],
        states[-1],
        state_norms=None,
    )
    assert (
        pytest.approx(geom_recon["norm_growth_ratio_mean"], rel=1e-4)
        == geom["norm_growth_ratio_mean"]
    )

    with pytest.raises(ValueError, match="R\\+1 >= 3"):
        compute_latent_geometry_metrics(states[:2], states[-1])
    with pytest.raises(ValueError, match="matching 2D"):
        compute_latent_geometry_from_deltas(np.ones((4,)), np.ones((4,)), states[-1], states[-1])


# ---------------------------------------------------------------------------
# 5. Exact FP32 Trunk-Sharing Acceleration (< 1e-6 Bit-Identity)
# ---------------------------------------------------------------------------


def test_trunk_sharing_bit_identity_for_base_and_core_families() -> None:
    cfg, base_model, pln_model = _make_base_and_pln_models(seed=99)
    base_sd = base_model.state_dict()
    pln_sd = pln_model.state_dict()

    boards = [
        chess.Board(),
        chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"),
        chess.Board("r2q1rk1/ppp2ppp/2npbn2/2b1p3/4P3/2NP1NP1/PPP2PBP/R1BQ1RK1 b - - 0 7"),
        chess.Board("8/5pk1/6p1/8/3P4/5K2/8/8 w - - 0 40"),
    ]

    # Family A: shared base trunk across base_r8, graft_coda, graft_policy_head, graft_value_head, graft_coda_pol
    base_trunk_cache = CachedTrunkBackend(base_model, num_loops=4)
    for var_name in (
        "base_r8",
        "graft_coda",
        "graft_policy_head",
        "graft_value_head",
        "graft_coda_pol",
    ):
        var_model = LoopChessTransformer(cfg).eval()
        var_model.load_state_dict(build_interp17_variant_state_dict(base_sd, pln_sd, var_name))

        full_backend = PyTorchRawLogitBackend(var_model, num_loops=4)
        shared_backend = TrunkSharedReadoutBackend(base_trunk_cache, var_model)

        f_pol, f_wdl, f_mlh = full_backend.evaluate_raw_batch(boards)
        s_pol, s_wdl, s_mlh = shared_backend.evaluate_raw_batch(boards)
        assert float(np.max(np.abs(f_pol - s_pol))) < 1e-6
        assert float(np.max(np.abs(f_wdl - s_wdl))) < 1e-6
        assert float(np.max(np.abs(f_mlh - s_mlh))) < 1e-6

        # Also check evaluate_batch (MCTS interface)
        fp, fw, fm = full_backend.evaluate_batch(boards)
        sp, sw, sm = shared_backend.evaluate_batch(boards)
        assert float(np.max(np.abs(fp - sp))) < 1e-6
        assert float(np.max(np.abs(fw - sw))) < 1e-6
        assert float(np.max(np.abs(fm - sm))) < 1e-6

    # All 5 models computed the trunk ONLY ONCE (4 unique boards)!
    assert base_trunk_cache.total_trunk_evals == len(boards)
    assert len(base_trunk_cache) == len(boards)
    assert base_trunk_cache.stats()["cache_hits"] > 0

    # Family B: shared base_pre_pln_core trunk across graft_core AND graft_core_coda_pol!
    core_model = LoopChessTransformer(cfg).eval()
    core_model.load_state_dict(build_interp17_variant_state_dict(base_sd, pln_sd, "graft_core"))
    core_coda_pol_model = LoopChessTransformer(cfg).eval()
    core_coda_pol_model.load_state_dict(
        build_interp17_variant_state_dict(base_sd, pln_sd, "graft_core_coda_pol")
    )

    core_trunk_cache = CachedTrunkBackend(core_model, num_loops=4)
    for var_model in (core_model, core_coda_pol_model):
        full_b = PyTorchRawLogitBackend(var_model, num_loops=4)
        shared_b = TrunkSharedReadoutBackend(core_trunk_cache, var_model)
        f_pol, f_wdl, f_mlh = full_b.evaluate_raw_batch(boards)
        s_pol, s_wdl, s_mlh = shared_b.evaluate_raw_batch(boards)
        assert float(np.max(np.abs(f_pol - s_pol))) < 1e-6
        assert float(np.max(np.abs(f_wdl - s_wdl))) < 1e-6
        assert float(np.max(np.abs(f_mlh - s_mlh))) < 1e-6

    assert core_trunk_cache.total_trunk_evals == len(boards)

    # Edge cases: empty batch, put_cached/get_cached, cache-miss with trunk_model=None
    empty_pol, empty_wdl, empty_mlh = TrunkSharedReadoutBackend(
        core_trunk_cache, core_model
    ).evaluate_raw_batch([])
    assert empty_pol.shape == (0, VOCAB_SIZE)
    assert empty_wdl.shape == (0, 3)
    assert empty_mlh.shape == (0,)
    assert core_trunk_cache.get_or_compute_trunk_states([]).shape[0] == 0

    f5 = canonical_fen5(boards[0].fen())
    cached_h = core_trunk_cache.get_cached(boards[0].fen())
    assert cached_h is not None
    ro_cache = CachedTrunkBackend(None, num_loops=4)
    ro_cache.put_cached(f5, cached_h)
    assert ro_cache.get_cached(f5) is not None
    assert ro_cache.get_cached("not-a-valid-fen") is None
    with pytest.raises(RuntimeError, match="trunk_model=None"):
        ro_cache.get_or_compute_trunk_states([boards[1]])


# ---------------------------------------------------------------------------
# 6. Part 17C-1/2/3: Multi-Regime Paired Evaluators & Pareto Frontier
# ---------------------------------------------------------------------------


def test_evaluate_interp17_nodes1_puzzles_mcts64_and_pareto() -> None:
    rng = np.random.default_rng(123)
    n_roots = 24
    vocab = 32
    variants = (
        "base_r8",
        "pln_r8",
        "graft_prelude",
        "graft_core",
        "graft_coda",
        "graft_policy_head",
        "graft_value_head",
        "graft_core_coda_pol",
        "soup_050",
    )

    legal_masks = np.ones((n_roots, vocab), dtype=bool)
    sf_best_idx = rng.integers(0, vocab, size=n_roots)
    sf_wdl = rng.dirichlet(np.ones(3), size=n_roots)
    sf_cp = rng.uniform(-300.0, 300.0, size=n_roots)

    pol_logits = {}
    wdl_logits = {}
    n1_cp = {}
    n1_match = {}
    for i, v in enumerate(variants):
        pol_logits[v] = rng.standard_normal((n_roots, vocab)).astype(np.float32)
        wdl_logits[v] = rng.standard_normal((n_roots, 3)).astype(np.float32)
        n1_cp[v] = np.abs(rng.normal(20.0 + 2.0 * i, 15.0, size=n_roots))
        n1_match[v] = rng.random(n_roots) > 0.5

    nodes1_res = evaluate_interp17_nodes1(
        pol_logits,
        wdl_logits,
        n1_cp,
        n1_match,
        sf_wdl_probs=sf_wdl,
        sf_cp=sf_cp,
        legal_masks=legal_masks,
        sf_best_idx=sf_best_idx,
        n_permutations=200,
        n_bootstrap=200,
        seed=42,
    )
    assert nodes1_res["n_variants"] == len(variants)
    assert "pln_r8_vs_base_r8" in nodes1_res["contrasts_vs_base_r8"]
    assert "base_r8_vs_pln_r8" in nodes1_res["contrasts_vs_pln_r8"]
    assert (
        "p_two_holm_across_contrasts"
        in nodes1_res["contrasts_vs_base_r8"]["pln_r8_vs_base_r8"]["metrics"]["cp_loss"]
    )

    # Disjoint puzzles evaluator
    n_puz = 40
    solved_full = {v: rng.random(n_puz) > (0.25 + 0.01 * i) for i, v in enumerate(variants)}
    solved_ply1 = {v: solved_full[v] | (rng.random(n_puz) > 0.8) for v in variants}
    puz_res = evaluate_interp17_puzzles(
        solved_full,
        solved_ply1,
        n_permutations=200,
        n_bootstrap=200,
        seed=42,
    )
    assert puz_res["n_puzzles"] == n_puz
    c_puz = puz_res["contrasts_vs_base_r8"]["pln_r8_vs_base_r8"]
    assert 0.0 <= c_puz["mcnemar"]["full"]["mcnemar_p_two_holm"] <= 1.0
    assert 0.0 <= c_puz["mcnemar"]["ply1"]["mcnemar_p_two_holm"] <= 1.0

    # MCTS-64 evaluator + localization + Pareto dominance
    mcts_cp = {
        "base_r8": np.full(16, 15.0),
        "pln_r8": np.full(16, 3.0),
        "graft_prelude": np.full(16, 14.0),
        "graft_core": np.full(16, 6.0),
        "graft_coda": np.full(16, 12.0),
        "graft_policy_head": np.full(16, 11.0),
        "graft_value_head": np.full(16, 15.0),
        "graft_core_coda_pol": np.full(16, 4.0),
        "soup_050": np.full(16, 5.0),
    }
    mcts_match = {v: np.ones(16, dtype=bool) for v in variants}
    mcts_res = evaluate_interp17_mcts64_causal(
        mcts_cp,
        mcts_match,
        nodes1_summary=nodes1_res["variants"],
        puzzles_summary=puz_res["variants"],
        blend50_reference_cp_loss=8.71875,
        n_permutations=200,
        n_bootstrap=200,
        seed=42,
    )
    assert mcts_res["ranked_by_mcts64_cp_loss"][0] == "pln_r8"
    assert (
        pytest.approx(
            mcts_res["single_module_attribution"]["core"]["mcts64_gap_recovery_fraction"], abs=1e-9
        )
        == 0.75
    )
    assert mcts_res["soup_vs_phase13_logit_blend50"]["soup_050"]["beats_phase13_logit_blend50"]
    assert "nodes1_cp_loss_vs_mcts64_cp_loss" in mcts_res["pareto_frontiers"]
    assert "nodes1_wdl_brier_vs_mcts64_cp_loss" in mcts_res["pareto_frontiers"]
    assert "puzzles_full_acc_vs_mcts64_cp_loss" in mcts_res["pareto_frontiers"]

    # Direct Pareto frontier check
    pf = compute_pareto_frontier(
        {"a": (1.0, 5.0), "b": (2.0, 2.0), "c": (3.0, 6.0), "d": (2.0, 4.0)},
        minimize_x=True,
        minimize_y=True,
    )
    assert pf["pareto_optimal"] == ["a", "b"]
    assert "b" in pf["dominated_by"]["c"]
    assert "b" in pf["dominated_by"]["d"]

    with pytest.raises(ValueError, match="non-empty"):
        compute_pareto_frontier({})
    with pytest.raises(KeyError, match="Missing required reference"):
        evaluate_interp17_nodes1(
            {"base_r8": pol_logits["base_r8"]},
            {"base_r8": wdl_logits["base_r8"]},
            {"base_r8": n1_cp["base_r8"]},
            {"base_r8": n1_match["base_r8"]},
            sf_wdl_probs=sf_wdl,
            sf_cp=sf_cp,
            legal_masks=legal_masks,
            sf_best_idx=sf_best_idx,
        )
    with pytest.raises(ValueError, match="keys must match"):
        evaluate_interp17_puzzles({"base_r8": [True]}, {"pln_r8": [True]})
    with pytest.raises(ValueError, match="keys must match"):
        evaluate_interp17_mcts64_causal({"base_r8": [1.0]}, {"pln_r8": [True]})
