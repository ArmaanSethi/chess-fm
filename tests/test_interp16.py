"""Deterministic CPU unit tests for INTERP #16 weight-vs-depth & policy-ranking primitives."""

from __future__ import annotations

import hashlib

import chess
import numpy as np
import pytest
import torch

from chessfm.chess_transformer.move_vocab import MOVE_TO_IDX, VOCAB_SIZE, flip_move_uci
from chessfm.engine.mcts import BatchedMCTSEngine, BatchInferenceBackend, MCTSConfig
from chessfm.interp.interp15 import canonical_fen5, policy_probs_from_raw_logits
from chessfm.interp.interp16 import (
    CANONICAL_BLEND_VARIANTS,
    CANONICAL_DECOMP_CELLS,
    BlendedPolicyValueBackend,
    classify_move_motif,
    collect_depth1_children_for_roots,
    compute_rank_shift_summary,
    compute_sf_best_move_ranks,
    evaluate_interp16a_weight_vs_depth,
    evaluate_interp16b_move_ranking_audit,
    evaluate_interp16b_policy_blend,
)


class _DeterministicSyntheticRawBackend:
    """Lightweight deterministic RawLogitBackend sensitive to exact FEN5 (no weights)."""

    def __init__(self, salt: str, *, wdl_bias: float = 0.0, mlh_base: float = 40.0) -> None:
        self.salt = salt
        self.wdl_bias = float(wdl_bias)
        self.mlh_base = float(mlh_base)
        self.eval_calls: int = 0
        self.total_boards: int = 0

    def evaluate_raw_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.eval_calls += 1
        self.total_boards += len(boards)
        b = len(boards)
        if b == 0:
            return (
                np.zeros((0, VOCAB_SIZE), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
        logits = np.empty((b, VOCAB_SIZE), dtype=np.float32)
        wdl = np.empty((b, 3), dtype=np.float32)
        mlh = np.empty((b,), dtype=np.float32)

        for i, board in enumerate(boards):
            key = f"{self.salt}|{canonical_fen5(board.fen())}".encode()
            seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
            rng = np.random.default_rng(seed)
            logits[i] = rng.standard_normal(VOCAB_SIZE).astype(np.float32) * 2.5
            w_raw = np.array(
                [self.wdl_bias + float(rng.normal(0.0, 0.5)), 0.1, -self.wdl_bias],
                dtype=np.float64,
            )
            w_raw -= np.max(w_raw)
            w_exp = np.exp(w_raw)
            wdl[i] = (w_exp / np.sum(w_exp)).astype(np.float32)
            mlh[i] = float(max(1.0, self.mlh_base + rng.uniform(-5.0, 5.0)))
        return logits, wdl, mlh


def _gumbel_cfg(nodes: int) -> MCTSConfig:
    return MCTSConfig(
        nodes=nodes,
        search_mode="auto",
        batch_size=16,
        c_puct_init=1.5,
        gumbel_m=16,
        gumbel_noise=False,
        seed=42,
        use_tt=True,
    )


def _move_vocab_idx(board: chess.Board, uci: str) -> int:
    canon = flip_move_uci(uci) if board.turn == chess.BLACK else uci
    return MOVE_TO_IDX[canon]


def _make_logits_with_ranking(board: chess.Board, ordered_top_ucis: list[str]) -> np.ndarray:
    """Create a 1D raw-logit vector that ranks ``ordered_top_ucis`` strictly highest."""
    vec = np.full(VOCAB_SIZE, -5.0, dtype=np.float32)
    base_score = 10.0
    for k, uci in enumerate(ordered_top_ucis):
        vec[_move_vocab_idx(board, uci)] = float(base_score - 1.5 * k)
    return vec


# ---------------------------------------------------------------------------
# 1. BlendedPolicyValueBackend
# ---------------------------------------------------------------------------


def test_blended_policy_value_backend_weights_value_sources_and_mcts():
    raw_a = _DeterministicSyntheticRawBackend("base_r8", wdl_bias=0.6, mlh_base=30.0)
    raw_b = _DeterministicSyntheticRawBackend("pln_r12", wdl_bias=-0.6, mlh_base=50.0)
    boards = [
        chess.Board(),
        chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"),
        chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"),
    ]
    la, wa, ma = raw_a.evaluate_raw_batch(boards)
    lb, wb, mb = raw_b.evaluate_raw_batch(boards)

    # Pure A (w_p=1.0, value_source="a") matches raw_a bit-for-bit and skips raw_b
    calls_b_before = raw_b.eval_calls
    be_a = BlendedPolicyValueBackend(raw_a, raw_b, policy_weight_a=1.0, value_source="a")
    assert isinstance(be_a, BatchInferenceBackend)
    pa, wda, mha = be_a.evaluate_batch(boards)
    assert raw_b.eval_calls == calls_b_before
    assert np.array_equal(pa, policy_probs_from_raw_logits(la, boards, temperature=1.0))
    assert np.array_equal(wda, wa)
    assert np.array_equal(mha, ma)

    # Pure B (w_p=0.0, value_source="b") matches raw_b bit-for-bit and skips raw_a
    calls_a_before = raw_a.eval_calls
    be_b = BlendedPolicyValueBackend(raw_a, raw_b, policy_weight_a=0.0, value_source="b")
    pb, wdb, mhb = be_b.evaluate_batch(boards)
    assert raw_a.eval_calls == calls_a_before
    assert np.array_equal(pb, policy_probs_from_raw_logits(lb, boards, temperature=1.0))
    assert np.array_equal(wdb, wb)
    assert np.array_equal(mhb, mb)

    # 50/50 policy blend with all 3 value sources ("a", "b", "blend")
    expected_blend_logits = (np.float32(0.5) * la) + (np.float32(0.5) * lb)
    expected_blend_probs = policy_probs_from_raw_logits(
        expected_blend_logits, boards, temperature=1.0
    )

    be_50_a = BlendedPolicyValueBackend(raw_a, raw_b, policy_weight_a=0.5, value_source="a")
    p50_a, wd50_a, mh50_a = be_50_a.evaluate_batch(boards)
    assert np.array_equal(p50_a, expected_blend_probs)
    assert np.array_equal(wd50_a, wa)
    assert np.array_equal(mh50_a, ma)

    be_50_b = BlendedPolicyValueBackend(raw_a, raw_b, policy_weight_a=0.5, value_source="b")
    p50_b, wd50_b, mh50_b = be_50_b.evaluate_batch(boards)
    assert np.array_equal(p50_b, expected_blend_probs)
    assert np.array_equal(wd50_b, wb)
    assert np.array_equal(mh50_b, mb)

    be_50_mix = BlendedPolicyValueBackend(
        raw_a, raw_b, policy_weight_a=0.5, value_source="blend", value_weight_a=0.25
    )
    p50_m, wd50_m, mh50_m = be_50_mix.evaluate_batch(boards)
    assert np.array_equal(p50_m, expected_blend_probs)
    assert np.allclose(np.sum(wd50_m, axis=-1), 1.0, atol=1e-6)
    expected_wdl = 0.25 * wa.astype(np.float64) + 0.75 * wb.astype(np.float64)
    expected_wdl /= np.sum(expected_wdl, axis=-1, keepdims=True)
    assert np.allclose(wd50_m, expected_wdl.astype(np.float32), atol=1e-6)
    assert np.allclose(mh50_m, (0.25 * ma + 0.75 * mb).astype(np.float32), atol=1e-5)

    # Empty batch and identical backend short-circuit (only 1 call)
    ep, ew, em = be_50_mix.evaluate_batch([])
    assert ep.shape == (0, VOCAB_SIZE) and ew.shape == (0, 3) and em.shape == (0,)

    calls_before = raw_a.eval_calls
    be_same = BlendedPolicyValueBackend(raw_a, raw_a, policy_weight_a=0.5, value_source="blend")
    ps, ws, ms = be_same.evaluate_batch(boards)
    assert raw_a.eval_calls == calls_before + 1
    assert np.array_equal(ps, pa) and np.array_equal(ws, wa) and np.array_equal(ms, ma)

    # Run inside canonical BatchedMCTSEngine (MCTS-16 & MCTS-64)
    for nodes in (16, 64):
        res = BatchedMCTSEngine(be_50_mix, _gumbel_cfg(nodes)).search(boards[0])
        assert res.best_move in boards[0].legal_moves
        assert res.nodes >= 1

    # Validation guards
    with pytest.raises(ValueError, match="policy_weight_a"):
        BlendedPolicyValueBackend(raw_a, raw_b, policy_weight_a=-0.1)
    with pytest.raises(ValueError, match="policy_weight_a"):
        BlendedPolicyValueBackend(raw_a, raw_b, policy_weight_a=1.2)
    with pytest.raises(ValueError, match="value_source"):
        BlendedPolicyValueBackend(raw_a, raw_b, value_source="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="value_weight_a"):
        BlendedPolicyValueBackend(raw_a, raw_b, value_weight_a=float("nan"))
    with pytest.raises(ValueError, match="temperature"):
        BlendedPolicyValueBackend(raw_a, raw_b, temperature=0.0)


# ---------------------------------------------------------------------------
# 2. classify_move_motif
# ---------------------------------------------------------------------------


def test_classify_move_motif_precedence_and_guards():
    # Quiet move
    b_start = chess.Board()
    assert classify_move_motif(b_start, "e2e4") == "quiet"

    # Non-checking capture
    b_cap = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2")
    assert classify_move_motif(b_cap, "e4d5") == "capture"

    # En passant capture (must classify as "capture")
    b_ep = chess.Board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
    assert classify_move_motif(b_ep, "e5f6") == "capture"

    # Checking capture (Qxf7+) MUST prioritize "check" over "capture"
    b_check_cap = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    assert classify_move_motif(b_check_cap, "h5f7") == "check"

    # Non-capturing check (Bb5+)
    b_check = chess.Board("rnbqkbnr/ppp2ppp/3p4/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3")
    assert classify_move_motif(b_check, "f1b5") == "check"

    # Guards: illegal move and malformed UCI
    with pytest.raises(ValueError, match="not legal"):
        classify_move_motif(b_start, "e2e5")
    with pytest.raises(ValueError, match="Invalid UCI"):
        classify_move_motif(b_start, "notamove")


# ---------------------------------------------------------------------------
# 3. compute_sf_best_move_ranks & compute_rank_shift_summary
# ---------------------------------------------------------------------------


def test_compute_sf_best_move_ranks_white_black_ties_and_guards():
    # White board (quiet), Black board (capture — tests vertical flip!), White checking capture
    b_w = chess.Board()
    b_b = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/3PP3/8/PPP2PPP/RNBQKBNR b KQkq - 0 2")
    b_chk = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")

    # Board 0: SF-best e2e4 ranked 1st
    l0 = _make_logits_with_ranking(b_w, ["e2e4", "d2d4", "g1f3"])
    # Board 1 (Black to move!): SF-best e5d4 ranked 2nd behind b8c6
    l1 = _make_logits_with_ranking(b_b, ["b8c6", "e5d4", "d7d6"])
    # Board 2: Exact tie between h5f7 and c4f7 (ascending UCI puts c4f7 #1, h5f7 #2!)
    l2 = np.full(VOCAB_SIZE, -5.0, dtype=np.float32)
    l2[_move_vocab_idx(b_chk, "c4f7")] = 8.0
    l2[_move_vocab_idx(b_chk, "h5f7")] = 8.0

    logits = np.stack([l0, l1, l2], axis=0)
    out = compute_sf_best_move_ranks(
        [b_w, b_b, b_chk],
        torch.from_numpy(logits),
        ["e2e4", "e5d4", "h5f7"],
    )

    assert out["n_positions"] == 3
    assert np.allclose(out["per_position"]["rank"], [1.0, 2.0, 2.0])
    assert pytest.approx(out["mrr"], abs=1e-9) == (1.0 + 0.5 + 0.5) / 3.0
    assert pytest.approx(out["top1_rate"], abs=1e-9) == 1.0 / 3.0
    assert pytest.approx(out["top3_rate"], abs=1e-9) == 1.0
    assert pytest.approx(out["top5_rate"], abs=1e-9) == 1.0
    assert out["motif_counts"] == {"check": 1, "capture": 1, "quiet": 1}
    # Board 0 and Board 2 (tied top-1) have logit_gap == 0.0; Board 1 has gap == 1.5
    assert np.allclose(out["per_position"]["logit_gap_to_top1"], [0.0, 1.5, 0.0], atol=1e-6)
    assert all(p > 0.0 for p in out["per_position"]["sf_best_prob"])

    # Guards
    with pytest.raises(ValueError, match="non-empty"):
        compute_sf_best_move_ranks([], np.zeros((0, VOCAB_SIZE), dtype=np.float32), [])
    with pytest.raises(ValueError, match="2D"):
        compute_sf_best_move_ranks([b_w], l0, ["e2e4"])
    with pytest.raises(ValueError, match="Batch size mismatch"):
        compute_sf_best_move_ranks([b_w], logits, ["e2e4"])
    with pytest.raises(ValueError, match="vocab size"):
        compute_sf_best_move_ranks([b_w], np.zeros((1, 64), dtype=np.float32), ["e2e4"])
    with pytest.raises(ValueError, match="non-finite"):
        bad = l0.copy()
        bad[0] = float("nan")
        compute_sf_best_move_ranks([b_w], bad[None, :], ["e2e4"])
    with pytest.raises(ValueError, match="not legal"):
        compute_sf_best_move_ranks([b_w], l0[None, :], ["e2e5"])


def test_compute_rank_shift_summary_exact_and_guards():
    ra = [1, 2, 4, 1, 6]
    rb = [2, 2, 1, 3, 5]
    s = compute_rank_shift_summary(ra, rb)
    assert s["n_positions"] == 5
    # A better: idx 0 (1<2), idx 3 (1<3) -> 2; B better: idx 2 (4>1), idx 4 (6>5) -> 2; tied: idx 1 -> 1
    assert s["n_a_better_rank"] == 2
    assert s["n_b_better_rank"] == 2
    assert s["n_tied_rank"] == 1
    assert pytest.approx(s["mean_rank_a"], abs=1e-9) == 2.8
    assert pytest.approx(s["mean_rank_b"], abs=1e-9) == 2.6
    assert pytest.approx(s["mean_rank_delta_a_minus_b"], abs=1e-9) == 0.2
    assert pytest.approx(s["top1_gain_a_minus_b"], abs=1e-9) == 0.2  # 2/5 - 1/5
    assert pytest.approx(s["top3_gain_a_minus_b"], abs=1e-9) == -0.2  # 3/5 - 4/5
    assert pytest.approx(s["top5_gain_a_minus_b"], abs=1e-9) == -0.2  # 4/5 - 5/5

    with pytest.raises(ValueError, match="non-empty"):
        compute_rank_shift_summary([], [])
    with pytest.raises(ValueError, match="length"):
        compute_rank_shift_summary([1, 2], [1])
    with pytest.raises(ValueError, match=">= 1"):
        compute_rank_shift_summary([0, 2], [1, 2])


# ---------------------------------------------------------------------------
# 4. collect_depth1_children_for_roots
# ---------------------------------------------------------------------------


def test_collect_depth1_children_for_roots_dedupe_and_symmetry():
    b_start = chess.Board()
    # Mate-in-1 board: h5f7 is checkmate (terminal child -> MUST be excluded!)
    b_mate1 = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")

    l_m1 = np.stack(
        [
            _make_logits_with_ranking(b_start, ["e2e4", "d2d4", "g1f3"]),
            _make_logits_with_ranking(b_mate1, ["h5f7", "h5e2", "c4f7"]),
        ],
        axis=0,
    )
    l_m2 = np.stack(
        [
            _make_logits_with_ranking(b_start, ["e2e4", "c2c4", "g1f3"]),
            _make_logits_with_ranking(b_mate1, ["h5f7", "h5f3", "c4f7"]),
        ],
        axis=0,
    )

    records = collect_depth1_children_for_roots(
        [b_start, b_mate1],
        [l_m1, l_m2],
        root_indices=[1, 15],
        model_names=["base_r8", "pln_r12"],
        gumbel_m=3,
        nodes_budget=4,  # remaining = 3 children per root
    )

    # Mate move h5f7 must be excluded (terminal)
    assert all(rec["move_uci"] != "h5f7" for rec in records)
    # Root 1: base={e2e4,d2d4,g1f3}, pln={e2e4,c2c4,g1f3} -> union = 4 unique children
    r1_recs = [r for r in records if r["root_idx"] == 1]
    assert [r["move_uci"] for r in r1_recs] == ["c2c4", "d2d4", "e2e4", "g1f3"]
    by_mv = {r["move_uci"]: r for r in r1_recs}
    assert by_mv["e2e4"]["source_models"] == ["base_r8", "pln_r12"]
    assert by_mv["d2d4"]["source_models"] == ["base_r8"]
    assert by_mv["c2c4"]["source_models"] == ["pln_r12"]
    assert all(r["depth"] == 1 for r in records)
    assert len({r["fen5"] for r in records}) == len(records)

    # Default model_names when omitted
    records_default = collect_depth1_children_for_roots(
        [b_start], [l_m1[:1]], root_indices=[0], gumbel_m=2, nodes_budget=3
    )
    assert len(records_default) == 2
    assert records_default[0]["source_models"] == ["model_0"]

    # Guards
    with pytest.raises(ValueError, match="non-empty"):
        collect_depth1_children_for_roots([], [l_m1], root_indices=[])
    with pytest.raises(ValueError, match="root_indices length"):
        collect_depth1_children_for_roots([b_start], [l_m1[:1]], root_indices=[0, 1])
    with pytest.raises(ValueError, match="raw_logits_list"):
        collect_depth1_children_for_roots([b_start], [], root_indices=[0])
    with pytest.raises(ValueError, match="gumbel_m"):
        collect_depth1_children_for_roots([b_start], [l_m1[:1]], root_indices=[0], gumbel_m=0)
    with pytest.raises(ValueError, match="nodes_budget"):
        collect_depth1_children_for_roots([b_start], [l_m1[:1]], root_indices=[0], nodes_budget=0)
    with pytest.raises(ValueError, match="model_names length"):
        collect_depth1_children_for_roots(
            [b_start], [l_m1[:1]], root_indices=[0], model_names=["a", "b"]
        )


# ---------------------------------------------------------------------------
# 5. Part 16A: evaluate_interp16a_weight_vs_depth
# ---------------------------------------------------------------------------


def test_evaluate_interp16a_weight_vs_depth_pure_weight_pure_depth_and_mixed():
    n = 12
    phases = ["opening"] * 4 + ["middlegame"] * 4 + ["endgame"] * 4
    base_mv = [f"m{i}a" for i in range(n)]
    pln_mv = [f"m{i}b" for i in range(n)]

    # Case A: Pure Weight effect (PLN R=8 == PLN R=12, Base R=8 worse by +30 cp on every pos)
    cp_pure_w = {
        "base_r8": [40.0] * n,
        "pln_r8": [10.0] * n,
        "pln_r12": [10.0] * n,
        "pln_r8_pol_base_r8_val": [12.0] * n,
        "pln_r12_pol_base_r8_val": [12.0] * n,
    }
    sf_pure_w = {
        "base_r8": [0.0] * n,
        "pln_r8": [1.0] * n,
        "pln_r12": [1.0] * n,
        "pln_r8_pol_base_r8_val": [1.0] * n,
        "pln_r12_pol_base_r8_val": [1.0] * n,
    }
    mv_pure_w = {
        "base_r8": base_mv,
        "pln_r8": pln_mv,
        "pln_r12": pln_mv,
        "pln_r8_pol_base_r8_val": pln_mv,
        "pln_r12_pol_base_r8_val": pln_mv,
    }
    res_w = evaluate_interp16a_weight_vs_depth(
        cp_pure_w,
        sf_pure_w,
        mv_pure_w,
        phases=phases,
        n_permutations=1_000,
        n_bootstrap=300,
        seed=2026,
    )
    full_w = res_w["overall"]["full_model_decomposition"]
    assert (
        pytest.approx(
            full_w["weight_effect_pln8_minus_base8"]["metrics"]["cp_loss"]["delta_a_minus_b"]
        )
        == -30.0
    )
    assert (
        pytest.approx(
            full_w["depth_effect_pln12_minus_pln8"]["metrics"]["cp_loss"]["delta_a_minus_b"]
        )
        == 0.0
    )
    assert pytest.approx(full_w["shares_of_total"]["cp_loss"]["weight_share_of_total"]) == 1.0
    assert pytest.approx(full_w["shares_of_total"]["cp_loss"]["depth_share_of_total"]) == 0.0
    assert full_w["weight_effect_pln8_minus_base8"]["metrics"]["cp_loss"]["exact_perm"] is True
    assert (
        full_w["weight_effect_pln8_minus_base8"]["metrics"]["cp_loss"][
            "p_two_holm_across_contrasts"
        ]
        >= full_w["weight_effect_pln8_minus_base8"]["metrics"]["cp_loss"]["p_two_sided"]
    )
    assert set(res_w["by_phase"].keys()) == {"endgame", "middlegame", "opening"}

    # Case B: Pure Depth effect (Base R=8 == PLN R=8, PLN R=12 better by -25 cp)
    cp_pure_d = {
        "base_r8": [35.0] * n,
        "pln_r8": [35.0] * n,
        "pln_r12": [10.0] * n,
        "pln_r8_pol_base_r8_val": [35.0] * n,
        "pln_r12_pol_base_r8_val": [15.0] * n,
    }
    res_d = evaluate_interp16a_weight_vs_depth(
        cp_pure_d,
        sf_pure_w,
        mv_pure_w,
        n_permutations=500,
        n_bootstrap=200,
        seed=2026,
    )
    full_d = res_d["overall"]["full_model_decomposition"]
    assert pytest.approx(full_d["shares_of_total"]["cp_loss"]["weight_share_of_total"]) == 0.0
    assert pytest.approx(full_d["shares_of_total"]["cp_loss"]["depth_share_of_total"]) == 1.0

    # Case C: Mixed Weight + Depth + nodes1 baselines + exact telescoping checks
    rng = np.random.default_rng(99)
    base_cp = rng.uniform(20.0, 120.0, size=n)
    pln8_cp = np.maximum(0.0, base_cp - rng.uniform(5.0, 20.0, size=n))
    pln12_cp = np.maximum(0.0, pln8_cp - rng.uniform(2.0, 15.0, size=n))
    pb8_cp = np.maximum(0.0, base_cp - rng.uniform(4.0, 18.0, size=n))
    pb12_cp = np.maximum(0.0, pb8_cp - rng.uniform(1.0, 12.0, size=n))

    cp_mix = {
        "base_r8": base_cp,
        "pln_r8": pln8_cp,
        "pln_r12": pln12_cp,
        "pln_r8_pol_base_r8_val": pb8_cp,
        "pln_r12_pol_base_r8_val": pb12_cp,
    }
    n1_cp = {
        "base_r8": base_cp + 15.0,
        "pln_r8": pln8_cp + 25.0,
        "pln_r12": pln12_cp + 30.0,
    }
    n1_sf = {"base_r8": [0.0] * n, "pln_r8": [0.0] * n, "pln_r12": [0.0] * n}
    res_m = evaluate_interp16a_weight_vs_depth(
        cp_mix,
        sf_pure_w,
        mv_pure_w,
        nodes1_cp_losses=n1_cp,
        nodes1_sf_match=n1_sf,
        n_permutations=1_000,
        n_bootstrap=300,
        seed=2026,
    )
    errs = res_m["overall"]["telescoping_identity_max_abs_err"]
    assert all(e < 1e-12 for e in errs["full_model"].values())
    assert all(e < 1e-12 for e in errs["policy_isolated"].values())
    assert len(res_m["overall"]["search_gains_vs_nodes1"]) == len(CANONICAL_DECOMP_CELLS)
    assert "pln_r8_pol_base_r8_val_vs_pln_r8" in res_m["overall"]["pairwise_contrasts"]
    assert "pln_r12_pol_base_r8_val_vs_pln_r12" in res_m["overall"]["pairwise_contrasts"]

    # Zero-total share guard (all identical -> share is None)
    cp_zero = {c: [10.0] * n for c in CANONICAL_DECOMP_CELLS}
    res_z = evaluate_interp16a_weight_vs_depth(
        cp_zero, sf_pure_w, mv_pure_w, n_permutations=200, n_bootstrap=100
    )
    assert (
        res_z["overall"]["full_model_decomposition"]["shares_of_total"]["cp_loss"][
            "weight_share_of_total"
        ]
        is None
    )

    # Validation guards
    with pytest.raises(ValueError, match="Missing canonical"):
        evaluate_interp16a_weight_vs_depth({"base_r8": [1.0]}, sf_pure_w, mv_pure_w)
    with pytest.raises(ValueError, match="phases length"):
        evaluate_interp16a_weight_vs_depth(cp_mix, sf_pure_w, mv_pure_w, phases=["opening"])
    with pytest.raises(ValueError, match="Provide both nodes1"):
        evaluate_interp16a_weight_vs_depth(cp_mix, sf_pure_w, mv_pure_w, nodes1_cp_losses=n1_cp)


# ---------------------------------------------------------------------------
# 6. Part 16B-i: evaluate_interp16b_move_ranking_audit
# ---------------------------------------------------------------------------


def test_evaluate_interp16b_move_ranking_audit_motifs_depths_strata():
    b_quiet = chess.Board()
    b_cap = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2")
    b_chk = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    b_blk = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/3PP3/8/PPP2PPP/RNBQKBNR b KQkq - 0 2")
    boards = [b_quiet, b_cap, b_chk, b_blk]
    sf_best = ["e2e4", "e4d5", "h5f7", "e5d4"]
    depths = [1, 2, 3, 4]
    strata = ["discordant", "discordant", "concordant", "concordant"]

    # Base ranks SF-best lower (3rd/2nd), PLN R=8 improves, PLN R=12 & Blend50 rank SF-best #1
    base_logits = np.stack(
        [
            _make_logits_with_ranking(b_quiet, ["d2d4", "g1f3", "e2e4"]),
            _make_logits_with_ranking(b_cap, ["b1c3", "e4d5", "e4e5"]),
            _make_logits_with_ranking(b_chk, ["c4f7", "h5f7", "h5e2"]),
            _make_logits_with_ranking(b_blk, ["b8c6", "g8f6", "e5d4"]),
        ],
        axis=0,
    )
    pln8_logits = np.stack(
        [
            _make_logits_with_ranking(b_quiet, ["d2d4", "e2e4", "g1f3"]),
            _make_logits_with_ranking(b_cap, ["e4d5", "b1c3", "e4e5"]),
            _make_logits_with_ranking(b_chk, ["h5f7", "c4f7", "h5e2"]),
            _make_logits_with_ranking(b_blk, ["b8c6", "e5d4", "g8f6"]),
        ],
        axis=0,
    )
    pln12_logits = np.stack(
        [
            _make_logits_with_ranking(b_quiet, ["e2e4", "d2d4", "g1f3"]),
            _make_logits_with_ranking(b_cap, ["e4d5", "b1c3", "e4e5"]),
            _make_logits_with_ranking(b_chk, ["h5f7", "c4f7", "h5e2"]),
            _make_logits_with_ranking(b_blk, ["e5d4", "b8c6", "g8f6"]),
        ],
        axis=0,
    )
    blend50_logits = 0.5 * base_logits + 0.5 * pln12_logits

    audit = evaluate_interp16b_move_ranking_audit(
        boards,
        {
            "base_r8": base_logits,
            "pln_r8": pln8_logits,
            "pln_r12": pln12_logits,
            "blend50": blend50_logits,
        },
        sf_best,
        depths=depths,
        strata=strata,
        n_permutations=500,
        n_bootstrap=200,
        seed=2026,
    )

    assert audit["n_positions"] == 4
    assert audit["models"] == ["base_r8", "pln_r8", "pln_r12", "blend50"]
    assert audit["contrast_pairs"] == [
        "pln_r8_vs_base_r8",
        "pln_r12_vs_pln_r8",
        "pln_r12_vs_base_r8",
        "blend50_vs_base_r8",
        "blend50_vs_pln_r12",
    ]
    assert pytest.approx(audit["overall"]["models"]["pln_r12"]["mrr"]) == 1.0
    assert (
        audit["overall"]["models"]["pln_r12"]["mrr"]
        > audit["overall"]["models"]["pln_r8"]["mrr"]
        > audit["overall"]["models"]["base_r8"]["mrr"]
    )
    c_tot = audit["overall"]["contrasts"]["pln_r12_vs_base_r8"]
    assert c_tot["rank_shift"]["n_a_better_rank"] == 4
    assert c_tot["metrics"]["reciprocal_rank"]["delta_a_minus_b"] > 0.0
    assert "p_two_holm_across_contrasts" in c_tot["metrics"]["reciprocal_rank"]
    assert set(audit["by_motif"].keys()) == {"check", "capture", "quiet"}
    assert set(audit["by_depth"].keys()) == {"depth_1", "depth_2", "depth_3", "depth_4"}
    assert set(audit["by_stratum"].keys()) == {"concordant", "discordant"}

    # Generic model names (non-canonical contrast fallback) + explicit contrasts
    audit_generic = evaluate_interp16b_move_ranking_audit(
        boards,
        {"m_alpha": base_logits, "m_beta": pln12_logits},
        sf_best,
        n_permutations=200,
        n_bootstrap=100,
    )
    assert audit_generic["contrast_pairs"] == ["m_beta_vs_m_alpha"]

    # Guards
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_interp16b_move_ranking_audit([], {"a": base_logits, "b": pln12_logits}, [])
    with pytest.raises(ValueError, match="at least 2 models"):
        evaluate_interp16b_move_ranking_audit(boards, {"a": base_logits}, sf_best)
    with pytest.raises(ValueError, match="depths length"):
        evaluate_interp16b_move_ranking_audit(
            boards, {"a": base_logits, "b": pln12_logits}, sf_best, depths=[1]
        )
    with pytest.raises(ValueError, match="strata length"):
        evaluate_interp16b_move_ranking_audit(
            boards, {"a": base_logits, "b": pln12_logits}, sf_best, strata=["x"]
        )
    with pytest.raises(ValueError, match="unknown model"):
        evaluate_interp16b_move_ranking_audit(
            boards,
            {"a": base_logits, "b": pln12_logits},
            sf_best,
            contrasts=[("a", "missing")],
        )


# ---------------------------------------------------------------------------
# 7. Part 16B-ii: evaluate_interp16b_policy_blend
# ---------------------------------------------------------------------------


def test_evaluate_interp16b_policy_blend_vs_base_and_pln():
    n = 10
    phases = ["opening"] * 5 + ["endgame"] * 5
    base_cp = [30.0] * n
    pln_cp = [15.0] * n
    base_sf = [0.0] * n
    pln_sf = [0.5] * 2 + [0.0] * 8
    base_mv = [f"b{i}" for i in range(n)]
    pln_mv = [f"p{i}" for i in range(n)]

    blend_cp = {
        "blend50_pol_base_val": [20.0] * n,  # beats base, worse than pln
        "blend50_pol_pln12_val": [5.0] * n,  # beats BOTH base and pln
        "blend50_pol_blend50_val": [12.0] * n,  # beats BOTH, 2nd best
    }
    blend_sf = {
        "blend50_pol_base_val": [0.0] * n,
        "blend50_pol_pln12_val": [1.0] * n,
        "blend50_pol_blend50_val": [1.0] * 5 + [0.0] * 5,
    }
    blend_mv = {
        "blend50_pol_base_val": base_mv,
        "blend50_pol_pln12_val": [f"x{i}" for i in range(n)],
        "blend50_pol_blend50_val": pln_mv,
    }

    res = evaluate_interp16b_policy_blend(
        blend_cp,
        blend_sf,
        blend_mv,
        base_cp_losses=base_cp,
        base_sf_match=base_sf,
        base_moves=base_mv,
        pln_cp_losses=pln_cp,
        pln_sf_match=pln_sf,
        pln_moves=pln_mv,
        phases=phases,
        n_permutations=1_000,
        n_bootstrap=300,
        seed=2026,
    )

    assert res["blend_variants"] == list(CANONICAL_BLEND_VARIANTS)
    ov = res["overall"]
    best = ov["best_blend_summary"]
    assert best["best_variant"] == "blend50_pol_pln12_val"
    assert pytest.approx(best["best_mean_cp_loss"]) == 5.0
    assert pytest.approx(best["delta_vs_base_cp_loss"]) == -25.0
    assert pytest.approx(best["delta_vs_pln_cp_loss"]) == -10.0
    assert best["beats_base_numerically"] is True
    assert best["beats_pln_numerically"] is True
    assert best["beats_both_numerically"] is True

    # Holm-adjusted contrasts vs Base and vs PLN
    c_base = ov["contrasts_vs_base"]["blend50_pol_pln12_val_vs_base_r8"]["metrics"]["cp_loss"]
    c_pln = ov["contrasts_vs_pln"]["blend50_pol_pln12_val_vs_pln_r12"]["metrics"]["cp_loss"]
    assert pytest.approx(c_base["delta_a_minus_b"]) == -25.0
    assert pytest.approx(c_pln["delta_a_minus_b"]) == -10.0
    assert c_base["p_two_holm_across_contrasts"] >= c_base["p_two_sided"]
    assert c_pln["p_two_holm_across_contrasts"] >= c_pln["p_two_sided"]

    # Move agreement vs Base (1.0 for blend50_pol_base_val) and vs PLN (1.0 for blend50_pol_blend50_val)
    assert ov["move_agreement_vs_base"]["blend50_pol_base_val_vs_base_r8"]["agreement_rate"] == 1.0
    assert (
        ov["move_agreement_vs_pln"]["blend50_pol_blend50_val_vs_pln_r12"]["agreement_rate"] == 1.0
    )
    assert set(res["by_phase"].keys()) == {"endgame", "opening"}

    # Guards
    with pytest.raises(ValueError, match="at least 1"):
        evaluate_interp16b_policy_blend(
            {},
            {},
            {},
            base_cp_losses=base_cp,
            base_sf_match=base_sf,
            base_moves=base_mv,
            pln_cp_losses=pln_cp,
            pln_sf_match=pln_sf,
            pln_moves=pln_mv,
        )
    with pytest.raises(ValueError, match="keys must match"):
        evaluate_interp16b_policy_blend(
            blend_cp,
            {"only_one": [0.0] * n},
            blend_mv,
            base_cp_losses=base_cp,
            base_sf_match=base_sf,
            base_moves=base_mv,
            pln_cp_losses=pln_cp,
            pln_sf_match=pln_sf,
            pln_moves=pln_mv,
        )
    with pytest.raises(ValueError, match="phases length"):
        evaluate_interp16b_policy_blend(
            blend_cp,
            blend_sf,
            blend_mv,
            base_cp_losses=base_cp,
            base_sf_match=base_sf,
            base_moves=base_mv,
            pln_cp_losses=pln_cp,
            pln_sf_match=pln_sf,
            pln_moves=pln_mv,
            phases=["opening"],
        )
