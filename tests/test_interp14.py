"""Deterministic unit tests for INTERP #14 (src/chessfm/interp/interp14.py)."""

from __future__ import annotations

import chess
import numpy as np
import pytest
import torch

from chessfm.engine.mcts import BatchedMCTSEngine, MCTSConfig, UniformHeuristicBackend
from chessfm.interp import (
    CachedInferenceBackend,
    LeafRecordingMCTSEngine,
    build_balanced_leaf_pool,
    canonical_fen4,
    classify_mcts_leaf,
    compute_leaf_wdl_metrics,
    compute_move_cp_loss_metrics,
    compute_pearson_correlation,
    evaluate_interp14a_leaf_calibration,
    evaluate_interp14b_search_comparison,
    select_phase_stratified_indices,
)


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


# ---------------------------------------------------------------------------
# 1. canonical_fen4, CachedInferenceBackend & LeafRecordingMCTSEngine
# ---------------------------------------------------------------------------


def test_canonical_fen4_and_validation():
    b = chess.Board()
    assert canonical_fen4(b.fen()) == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"
    with pytest.raises(ValueError, match="at least 4 fields"):
        canonical_fen4("8/8/8 w")


def test_cached_inference_backend_bit_exact_and_mcts16_zero_extra_evals():
    base = UniformHeuristicBackend()
    cached = CachedInferenceBackend(base)

    # Empty batch edge case
    p0, w0, m0 = cached.evaluate_batch([])
    assert p0.shape[0] == 0 and w0.shape == (0, 3) and m0.shape == (0,)

    # Duplicate boards within same batch only trigger 1 underlying NN eval
    b1 = chess.Board()
    b2 = chess.Board()
    b2.push_uci("e2e4")
    pol, wdl, mlh = cached.evaluate_batch([b1, b1.copy(), b2])
    assert pol.shape[0] == 3 and wdl.shape == (3, 3) and mlh.shape == (3,)
    assert np.array_equal(pol[0], pol[1])
    assert np.array_equal(wdl[0], wdl[1])
    assert cached.total_nn_evals == 2
    assert cached.cache_misses == 2
    assert cached.cache_hits == 1
    assert len(cached) == 2
    assert cached.get_cached(canonical_fen4(b1.fen())) is not None
    assert cached.stats() == {
        "cache_size": 2,
        "cache_hits": 1,
        "cache_misses": 2,
        "total_nn_evals": 2,
    }

    # Precompute validation and hit behavior
    with pytest.raises(ValueError, match="batch_size"):
        cached.precompute([b1], batch_size=0)
    assert cached.precompute([b1, b2], batch_size=2) == 0
    b3 = b2.copy()
    b3.push_uci("e7e5")
    assert cached.precompute([b1, b3], batch_size=1) == 1

    # Full MCTS-64 followed by MCTS-16 on the exact same root:
    # 0 extra NN evals for MCTS-16 and bit-identical best_move vs fresh uncached engine!
    root_board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    cached_mcts = CachedInferenceBackend(UniformHeuristicBackend())

    eng_64 = BatchedMCTSEngine(cached_mcts, _gumbel_cfg(64))
    res_64_cached = eng_64.search(root_board)
    evals_after_64 = cached_mcts.total_nn_evals
    assert evals_after_64 > 0

    eng_16 = BatchedMCTSEngine(cached_mcts, _gumbel_cfg(16))
    res_16_cached = eng_16.search(root_board)
    assert cached_mcts.total_nn_evals == evals_after_64  # Zero extra NN evals!

    fresh_16 = BatchedMCTSEngine(UniformHeuristicBackend(), _gumbel_cfg(16))
    res_16_fresh = fresh_16.search(root_board)
    fresh_64 = BatchedMCTSEngine(UniformHeuristicBackend(), _gumbel_cfg(64))
    res_64_fresh = fresh_64.search(root_board)

    assert res_16_cached.best_move == res_16_fresh.best_move
    assert res_64_cached.best_move == res_64_fresh.best_move
    assert np.allclose(res_16_cached.wdl, res_16_fresh.wdl, atol=1e-7)
    assert np.allclose(res_64_cached.wdl, res_64_fresh.wdl, atol=1e-7)


def test_leaf_recording_mcts_engine_extracts_depth2_to_4_and_preserves_search():
    root_board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    root_fen4 = canonical_fen4(root_board.fen())

    rec_engine = LeafRecordingMCTSEngine(UniformHeuristicBackend(), _gumbel_cfg(64))
    ref_engine = BatchedMCTSEngine(UniformHeuristicBackend(), _gumbel_cfg(64))

    # Plain search() without recording still works cleanly
    plain_res = rec_engine.search(root_board, nodes=16)
    assert plain_res.best_move in root_board.legal_moves

    # Invalid depth bounds guard
    with pytest.raises(ValueError, match="Invalid depth range"):
        rec_engine.search_and_collect_leaves(root_board, root_idx=0, min_depth=0, max_depth=4)
    with pytest.raises(ValueError, match="Invalid depth range"):
        rec_engine.search_and_collect_leaves(root_board, root_idx=0, min_depth=4, max_depth=2)

    rec_engine_fresh = LeafRecordingMCTSEngine(UniformHeuristicBackend(), _gumbel_cfg(64))
    res_rec, leaves = rec_engine_fresh.search_and_collect_leaves(
        root_board, root_idx=7, nodes=64, min_depth=2, max_depth=4
    )
    res_ref = ref_engine.search(root_board, nodes=64)

    assert res_rec.best_move == res_ref.best_move
    assert res_rec.nodes == res_ref.nodes
    assert np.allclose(res_rec.wdl, res_ref.wdl, atol=1e-7)
    assert len(leaves) > 10
    assert all(2 <= lv["depth"] <= 4 for lv in leaves)
    assert all(lv["root_idx"] == 7 for lv in leaves)
    assert all(len(lv["move_path_uci"]) == lv["depth"] for lv in leaves)
    assert all(lv["root_fen4"] == root_fen4 for lv in leaves)

    # Every recorded leaf FEN matches replaying move_path_uci from root_board
    for lv in leaves[:10]:
        sim = root_board.copy(stack=False)
        for uci in lv["move_path_uci"]:
            sim.push_uci(uci)
        assert canonical_fen4(sim.fen()) == lv["fen4"]


# ---------------------------------------------------------------------------
# 2. classify_mcts_leaf & build_balanced_leaf_pool
# ---------------------------------------------------------------------------


def test_classify_mcts_leaf_quiet_tactical_and_sacrifice_cases():
    start_fen = chess.Board().fen()

    # Quiet opening sequence
    quiet = classify_mcts_leaf(start_fen, ["e2e4", "e7e5", "g1f3"])
    assert quiet["depth"] == 3
    assert quiet["n_captures"] == 0
    assert quiet["n_checks"] == 0
    assert quiet["n_promotions"] == 0
    assert quiet["abs_material_swing_cp"] == 0
    assert quiet["is_tactical"] is False
    assert quiet["is_sacrifice_or_imbalance"] is False
    assert quiet["stratum"] == "quiet"

    # Pawn capture only -> tactical_non_sac (100 cp < 200 cp)
    pawn_cap = classify_mcts_leaf(start_fen, ["e2e4", "d7d5", "e4d5"])
    assert pawn_cap["n_captures"] == 1
    assert pawn_cap["abs_material_swing_cp"] == 100
    assert pawn_cap["is_tactical"] is True
    assert pawn_cap["is_sacrifice_or_imbalance"] is False
    assert pawn_cap["stratum"] == "tactical_non_sac"

    # Check only -> tactical_non_sac
    chk = classify_mcts_leaf(start_fen, ["e2e4", "e7e5", "d1h5", "g7g6", "h5e5"])
    assert chk["n_checks"] == 1
    assert chk["leaf_in_check"] is True
    assert chk["stratum"] == "tactical_non_sac"

    # En passant capture -> pawn value (100 cp), tactical_non_sac
    ep_fen = "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3"
    ep_cls = classify_mcts_leaf(ep_fen, ["e5d6"])
    assert ep_cls["n_captures"] == 1
    assert ep_cls["abs_material_swing_cp"] == 100
    assert ep_cls["stratum"] == "tactical_non_sac"

    # Equal minor-piece recapture (Bxf6 gxf6) -> tactical_non_sac (|320 - 330| = 10 < 200)
    trade_fen = "rnbqkb1r/pppppppp/5n2/6B1/8/8/PPPPPPPP/RN1QKBNR w KQkq - 2 3"
    trade = classify_mcts_leaf(trade_fen, ["g5f6", "g7f6"])
    assert trade["n_captures"] == 2
    assert trade["abs_material_swing_cp"] == 10
    assert trade["is_sacrifice_or_imbalance"] is False
    assert trade["stratum"] == "tactical_non_sac"

    # Sacrifice / material swing >= 200 cp (Bxh7+ Kxh7: -230 cp swing)
    sac_fen = "r1bq1rk1/pppp1ppp/2n2n2/2b5/2B5/3P1N2/PPP2PPP/RNBQ1RK1 w - - 0 7"
    # Direct piece sacrifice: Nxe5? No, test hanging knight capture: Nf3-g5 -> let's use Bxh7+
    greek_fen = "r1bq1rk1/ppp2ppp/2n2n2/3p4/3P4/2NB1N2/PPP2PPP/R1BQ1RK1 w - - 0 8"
    greek = classify_mcts_leaf(greek_fen, ["d3h7", "g8h7"])
    assert greek["n_captures"] == 2
    assert greek["n_checks"] == 1
    assert greek["abs_material_swing_cp"] == 230
    assert greek["is_sacrifice_or_imbalance"] is True
    assert greek["stratum"] == "sacrifice_or_imbalance"
    assert sac_fen != ""

    # Promotion -> +800 cp swing -> sacrifice_or_imbalance
    promo_fen = "7k/4P3/8/8/8/8/8/4K3 w - - 0 1"
    promo = classify_mcts_leaf(promo_fen, ["e7e8q"])
    assert promo["n_promotions"] == 1
    assert promo["abs_material_swing_cp"] == 800
    assert promo["stratum"] == "sacrifice_or_imbalance"

    # Illegal move raises ValueError
    with pytest.raises(ValueError, match="Illegal move"):
        classify_mcts_leaf(start_fen, ["e2e5"])


def test_build_balanced_leaf_pool_dedupe_exclusion_and_symmetry():
    root_a = chess.Board()
    root_b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")

    eng_base = LeafRecordingMCTSEngine(UniformHeuristicBackend(temperature=1.0), _gumbel_cfg(64))
    eng_pln = LeafRecordingMCTSEngine(UniformHeuristicBackend(temperature=0.35), _gumbel_cfg(64))

    _, b_leaves_0 = eng_base.search_and_collect_leaves(root_a, root_idx=0, nodes=64)
    _, b_leaves_1 = eng_base.search_and_collect_leaves(root_b, root_idx=1, nodes=64)
    _, p_leaves_0 = eng_pln.search_and_collect_leaves(root_a, root_idx=0, nodes=64)
    _, p_leaves_1 = eng_pln.search_and_collect_leaves(root_b, root_idx=1, nodes=64)

    # Inject a terminal checkmate leaf + a root FEN leaf + out-of-range depth leaf
    mate_board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert mate_board.is_checkmate()
    bad_leaves = [
        {
            "root_idx": 0,
            "root_fen": root_a.fen(),
            "depth": 2,
            "move_path_uci": ["f2f3", "e7e5"],
            "fen": mate_board.fen(),
            "fen4": canonical_fen4(mate_board.fen()),
            "is_terminal": False,  # Intentionally False to verify board.is_game_over() guard!
        },
        {
            "root_idx": 0,
            "root_fen": root_a.fen(),
            "depth": 2,
            "move_path_uci": ["g1f3", "g8f6"],
            "fen": root_a.fen(),
            "fen4": canonical_fen4(root_a.fen()),
            "is_terminal": False,
        },
        {
            "root_idx": 0,
            "root_fen": root_a.fen(),
            "depth": 1,
            "move_path_uci": ["e2e4"],
            "fen": root_b.fen(),
            "fen4": canonical_fen4(root_b.fen()),
            "is_terminal": False,
        },
    ]

    root_fen4s = {canonical_fen4(root_a.fen()), canonical_fen4(root_b.fen())}
    base_all = b_leaves_0 + b_leaves_1 + bad_leaves
    pln_all = p_leaves_0 + p_leaves_1

    selected, summary = build_balanced_leaf_pool(
        base_all,
        pln_all,
        root_fen4s=root_fen4s,
        max_leaves=40,
        seed=2026,
    )
    assert len(selected) == 40
    assert summary["n_selected"] == 40
    assert summary["n_excluded_root_or_terminal"] >= 2

    # Zero duplicates, zero roots, zero terminal positions
    sel_fen4s = [r["fen4"] for r in selected]
    assert len(sel_fen4s) == len(set(sel_fen4s))
    assert not (set(sel_fen4s) & root_fen4s)
    assert all(not chess.Board(r["fen"]).is_game_over() for r in selected)
    assert all(r["source_tree"] in {"shared", "base_only", "pln_only"} for r in selected)
    assert all(
        r["stratum"] in {"quiet", "tactical_non_sac", "sacrifice_or_imbalance"} for r in selected
    )

    # Symmetry: when unpaired leaves are not forced, base_only == pln_only
    sel_by_o = summary["selected_distribution"]["by_source_tree"]
    union_by_o = summary["union_distribution"]["by_source_tree"]
    if union_by_o["shared"] + 2 * min(union_by_o["base_only"], union_by_o["pln_only"]) >= 40:
        assert sel_by_o["base_only"] == sel_by_o["pln_only"]

    # Determinism check
    selected_2, _ = build_balanced_leaf_pool(
        base_all, pln_all, root_fen4s=root_fen4s, max_leaves=40, seed=2026
    )
    assert [r["fen4"] for r in selected] == [r["fen4"] for r in selected_2]

    # When max_leaves exceeds union, returns full union cleanly (exercises fallback fill path)
    sel_all, sum_all = build_balanced_leaf_pool(
        base_all, pln_all, root_fen4s=root_fen4s, max_leaves=10_000, seed=2026
    )
    assert len(sel_all) == sum_all["n_unique_union"]

    # Guard checks
    with pytest.raises(ValueError, match="max_leaves"):
        build_balanced_leaf_pool(base_all, pln_all, root_fen4s=root_fen4s, max_leaves=0)
    with pytest.raises(ValueError, match="Invalid depth bounds"):
        build_balanced_leaf_pool(base_all, pln_all, root_fen4s=root_fen4s, min_depth=4, max_depth=2)


# ---------------------------------------------------------------------------
# 3. Part 14A: compute_pearson_correlation, compute_leaf_wdl_metrics & evaluation
# ---------------------------------------------------------------------------


def test_compute_pearson_correlation_and_leaf_wdl_metrics():
    # Perfect positive & negative
    r_pos, p_pos = compute_pearson_correlation([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
    assert pytest.approx(r_pos, abs=1e-12) == 1.0
    assert p_pos == 0.0

    r_neg, p_neg = compute_pearson_correlation(
        torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]),
        torch.tensor([10.0, 8.0, 6.0, 4.0, 2.0]),
    )
    assert pytest.approx(r_neg, abs=1e-12) == -1.0
    assert p_neg == 0.0

    # Imperfect correlation & Fisher-z p-value
    r_mid, p_mid = compute_pearson_correlation(
        [0.1, 0.2, 0.35, 0.4, 0.6, 0.75, 0.85, 0.9],
        [0.15, 0.18, 0.45, 0.38, 0.55, 0.72, 0.88, 0.82],
    )
    assert 0.9 < r_mid < 1.0
    assert 0.0 < p_mid < 0.01

    # Edge cases: constant & n < 3 & length mismatch & non-finite
    assert compute_pearson_correlation([3.0, 3.0, 3.0, 3.0], [1.0, 2.0, 3.0, 4.0]) == (0.0, 1.0)
    assert compute_pearson_correlation([1.0, 2.0], [3.0, 4.0]) == (0.0, 1.0)
    with pytest.raises(ValueError, match="identical lengths"):
        compute_pearson_correlation([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="non-finite"):
        compute_pearson_correlation([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0])

    # compute_leaf_wdl_metrics delegates to INTERP #13B and adds Pearson r/p
    sf_wdl = np.array(
        [
            [0.90, 0.08, 0.02],
            [0.65, 0.25, 0.10],
            [0.20, 0.60, 0.20],
            [0.10, 0.25, 0.65],
            [0.02, 0.08, 0.90],
        ],
        dtype=np.float64,
    )
    sf_cp = np.array([500.0, 150.0, 0.0, -150.0, -500.0], dtype=np.float64)
    logits = np.log(sf_wdl + 1e-12)
    metrics = compute_leaf_wdl_metrics(logits, sf_wdl, sf_cp, n_bins=5)
    assert pytest.approx(metrics["brier_wdl_3class"], abs=1e-10) == 0.0
    assert pytest.approx(metrics["pearson_r_wdl"], abs=1e-9) == 1.0
    assert metrics["pearson_p_wdl"] == 0.0
    assert metrics["pearson_r_cp_clipped"] > 0.90
    assert 0.0 <= metrics["pearson_p_cp_clipped"] <= 1.0


def test_evaluate_interp14a_leaf_calibration_stratified_and_holm_monotonicity():
    rng = np.random.default_rng(7)
    n = 36
    sf_ev = np.linspace(0.05, 0.95, n)
    sf_d = np.full(n, 0.10)
    sf_w = np.clip(sf_ev - 0.5 * sf_d, 0.01, 0.98)
    sf_l = np.clip(1.0 - sf_w - sf_d, 0.01, 0.98)
    sf_wdl = np.stack([sf_w, sf_d, sf_l], axis=-1)
    sf_wdl = sf_wdl / sf_wdl.sum(axis=-1, keepdims=True)
    sf_cp = (sf_ev - 0.5) * 800.0

    # Make pln_r12 strongly better calibrated than base_r8, pln_r8 intermediate
    logits_pln12 = np.log(sf_wdl + 1e-6) + rng.normal(0.0, 0.05, size=(n, 3))
    logits_pln8 = np.log(sf_wdl + 1e-6) + rng.normal(0.0, 0.35, size=(n, 3))
    logits_base = np.log(sf_wdl + 1e-6) + rng.normal(0.0, 0.95, size=(n, 3))

    depths = [2, 3, 4] * (n // 3)
    strata = (["quiet", "tactical_non_sac", "sacrifice_or_imbalance"] * (n // 3))[:n]
    origins = (["shared", "base_only", "pln_only"] * (n // 3))[:n]
    metadata = [
        {
            "depth": depths[i],
            "stratum": strata[i],
            "is_tactical": strata[i] != "quiet",
            "source_tree": origins[i],
        }
        for i in range(n)
    ]

    res = evaluate_interp14a_leaf_calibration(
        {
            "base_r8": torch.from_numpy(logits_base),
            "pln_r8": logits_pln8,
            "pln_r12": logits_pln12,
        },
        sf_wdl,
        sf_cp,
        metadata,
        n_permutations=500,
        n_bootstrap=200,
        seed=2026,
    )

    assert res["n_leaves"] == n
    ov = res["overall"]
    assert ov["n_samples"] == n
    assert ov["models"]["pln_r12"]["brier_wdl_3class"] < ov["models"]["base_r8"]["brier_wdl_3class"]

    c_main = ov["contrasts"]["pln_r12_vs_base_r8"]["metrics"]["brier_wdl_3class"]
    assert c_main["delta_a_minus_b"] < 0.0
    assert c_main["p_two_sided"] < 0.02
    assert c_main["p_two_sided"] <= c_main["p_two_holm_within_contrast"] + 1e-12
    assert c_main["p_two_sided"] <= c_main["p_two_holm_across_contrasts"] + 1e-12
    assert (
        c_main["p_two_holm_across_contrasts"] <= c_main["p_two_bonferroni_across_contrasts"] + 1e-12
    )
    assert c_main["p_two_sided"] <= c_main["p_two_holm_all_tests"] + 1e-12

    cc = ov["correlation_contrasts"]["pln_r12_vs_base_r8"]
    assert cc["delta_spearman_r_wdl"]["delta_a_minus_b"] > 0.0
    assert cc["delta_pearson_r_wdl"]["delta_a_minus_b"] > 0.0
    assert cc["delta_pearson_r_wdl"]["ci95_low"] <= cc["delta_pearson_r_wdl"]["ci95_high"]

    # Check stratified keys exist with exact counts
    assert res["by_depth"]["2"]["n_samples"] == 12
    assert res["by_depth"]["3"]["n_samples"] == 12
    assert res["by_depth"]["4"]["n_samples"] == 12
    assert res["by_tactical_stratum"]["quiet"]["n_samples"] == 12
    assert res["by_tactical_stratum"]["tactical_all"]["n_samples"] == 24
    assert res["by_tactical_stratum"]["sacrifice_or_imbalance"]["n_samples"] == 12
    assert res["by_source_tree"]["shared"]["n_samples"] == 12
    assert res["by_source_tree"]["base_only"]["n_samples"] == 12
    assert res["by_source_tree"]["pln_only"]["n_samples"] == 12

    # Empty stratum edge case (only depth 2 present -> depth 3 & 4 have n_samples == 0)
    meta_d2 = [{"depth": 2, "stratum": "quiet", "is_tactical": False, "source_tree": "shared"}] * 4
    res_d2 = evaluate_interp14a_leaf_calibration(
        {"base_r8": logits_base[:4], "pln_r12": logits_pln12[:4]},
        sf_wdl[:4],
        sf_cp[:4],
        meta_d2,
        contrasts=(("pln_r12", "base_r8"),),
        n_permutations=50,
        n_bootstrap=0,
    )
    assert res_d2["by_depth"]["3"]["n_samples"] == 0
    assert (
        res_d2["overall"]["correlation_contrasts"]["pln_r12_vs_base_r8"]["delta_pearson_r_wdl"][
            "ci95_low"
        ]
        is None
    )

    # Validation guards
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_interp14a_leaf_calibration({}, sf_wdl, sf_cp, metadata)
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_interp14a_leaf_calibration({"base_r8": logits_base}, sf_wdl, sf_cp, [])
    with pytest.raises(ValueError, match="sf_wdl_probs"):
        evaluate_interp14a_leaf_calibration({"base_r8": logits_base}, sf_wdl[:2], sf_cp, metadata)
    with pytest.raises(ValueError, match="sf_cp"):
        evaluate_interp14a_leaf_calibration({"base_r8": logits_base}, sf_wdl, sf_cp[:2], metadata)
    with pytest.raises(ValueError, match="shape"):
        evaluate_interp14a_leaf_calibration({"base_r8": logits_base[:2]}, sf_wdl, sf_cp, metadata)
    with pytest.raises(ValueError, match="unknown model"):
        evaluate_interp14a_leaf_calibration(
            {"base_r8": logits_base}, sf_wdl, sf_cp, metadata, contrasts=(("missing", "base_r8"),)
        )


# ---------------------------------------------------------------------------
# 4. Part 14B: compute_move_cp_loss_metrics & evaluate_interp14b_search_comparison
# ---------------------------------------------------------------------------


def test_compute_move_cp_loss_metrics_and_search_comparison_with_did():
    # Single-array exact metrics
    losses = np.array([0.0, 20.0, 100.0, 350.0], dtype=np.float64)
    matches = torch.tensor([1.0, 0.0, 0.0, 0.0])
    m = compute_move_cp_loss_metrics(losses, matches)
    assert pytest.approx(m["mean_cp_loss"], abs=1e-12) == 117.5
    assert pytest.approx(m["median_cp_loss"], abs=1e-12) == 60.0
    assert m["n_blunders_100cp"] == 2
    assert pytest.approx(m["blunder_rate_100cp"], abs=1e-12) == 0.5
    assert m["n_severe_300cp"] == 1
    assert pytest.approx(m["severe_blunder_rate_300cp"], abs=1e-12) == 0.25
    assert m["n_sf_top1_matches"] == 1
    assert pytest.approx(m["sf_top1_match_rate"], abs=1e-12) == 0.25

    # Validation guards
    with pytest.raises(ValueError, match="non-empty"):
        compute_move_cp_loss_metrics([], [])
    with pytest.raises(ValueError, match="length"):
        compute_move_cp_loss_metrics([10.0, 20.0], [1.0])
    with pytest.raises(ValueError, match="non-finite"):
        compute_move_cp_loss_metrics([10.0], [float("nan")])
    with pytest.raises(ValueError, match="blunder_threshold_cp"):
        compute_move_cp_loss_metrics(
            [10.0], [1.0], blunder_threshold_cp=200.0, severe_threshold_cp=100.0
        )

    # Full Part 14B comparison with crossover + DiD search-gain contrast + phase breakdown
    n = 24
    phases = ["opening"] * 6 + ["middlegame"] * 12 + ["endgame"] * 6
    base_n1 = np.full(n, 40.0)
    base_m16 = np.full(n, 35.0)  # Base improves by -5 cp with MCTS-16
    pln_n1 = np.full(n, 70.0)  # PLN starts worse at nodes=1 (+30 cp)
    pln_m16 = np.full(n, 15.0)  # PLN improves massively (-55 cp) to beat Base by -20 cp!
    # Add small deterministic jitter so permutations have varied diffs
    jitter = np.linspace(-3.0, 3.0, n)
    base_n1 = np.maximum(0.0, base_n1 + jitter)
    base_m16 = np.maximum(0.0, base_m16 + jitter)
    pln_n1 = np.maximum(0.0, pln_n1 + jitter)
    pln_m16 = np.maximum(0.0, pln_m16 + jitter)

    res = evaluate_interp14b_search_comparison(
        {
            "base_r8_nodes1": base_n1,
            "base_r8_mcts16": base_m16,
            "pln_r12_nodes1": pln_n1,
            "pln_r12_mcts16": pln_m16,
        },
        {
            "base_r8_nodes1": (base_n1 < 10.0).astype(float),
            "base_r8_mcts16": (base_m16 < 10.0).astype(float),
            "pln_r12_nodes1": (pln_n1 < 10.0).astype(float),
            "pln_r12_mcts16": (pln_m16 < 10.0).astype(float),
        },
        primary_contrasts=(
            ("pln_r12_nodes1", "base_r8_nodes1"),
            ("pln_r12_mcts16", "base_r8_mcts16"),
            ("pln_r12_mcts16", "pln_r12_nodes1"),
            ("base_r8_mcts16", "base_r8_nodes1"),
        ),
        did_contrasts=(
            (
                "did_mcts16_gain_pln_vs_base",
                "pln_r12_mcts16",
                "pln_r12_nodes1",
                "base_r8_mcts16",
                "base_r8_nodes1",
            ),
        ),
        phases=phases,
        n_permutations=500,
        n_bootstrap=200,
        seed=2026,
    )

    ov = res["overall"]
    c_n1 = ov["contrasts"]["pln_r12_nodes1_vs_base_r8_nodes1"]["metrics"]["cp_loss"]
    c_16 = ov["contrasts"]["pln_r12_mcts16_vs_base_r8_mcts16"]["metrics"]["cp_loss"]
    did = ov["did_contrasts"]["did_mcts16_gain_pln_vs_base"]["metrics"]["cp_loss"]

    assert pytest.approx(c_n1["delta_a_minus_b"], abs=1e-9) == 30.0
    assert pytest.approx(c_16["delta_a_minus_b"], abs=1e-9) == -20.0
    assert pytest.approx(did["delta_a_minus_b"], abs=1e-9) == -50.0
    assert did["p_two_sided"] < 0.01
    assert set(res["by_phase"].keys()) == {"opening", "middlegame", "endgame"}
    assert res["by_phase"]["middlegame"]["n_samples"] == 12

    # Validation guards for evaluate_interp14b_search_comparison
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_interp14b_search_comparison({}, {}, primary_contrasts=())
    with pytest.raises(ValueError, match="matching keys"):
        evaluate_interp14b_search_comparison({"a": [1.0]}, {"b": [1.0]}, primary_contrasts=())
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_interp14b_search_comparison({"a": []}, {"a": []}, primary_contrasts=())
    with pytest.raises(ValueError, match="length mismatch"):
        evaluate_interp14b_search_comparison({"a": [1.0, 2.0]}, {"a": [1.0]}, primary_contrasts=())
    with pytest.raises(ValueError, match="expected 2"):
        evaluate_interp14b_search_comparison(
            {"a": [1.0, 2.0], "b": [1.0]}, {"a": [1.0, 0.0], "b": [1.0]}, primary_contrasts=()
        )
    with pytest.raises(ValueError, match="Primary contrast"):
        evaluate_interp14b_search_comparison(
            {"a": [1.0, 2.0]}, {"a": [1.0, 0.0]}, primary_contrasts=(("a", "missing"),)
        )
    with pytest.raises(ValueError, match="DiD contrast"):
        evaluate_interp14b_search_comparison(
            {"a": [1.0, 2.0]},
            {"a": [1.0, 0.0]},
            primary_contrasts=(),
            did_contrasts=(("d", "a", "a", "a", "missing"),),
        )
    with pytest.raises(ValueError, match="phases length"):
        evaluate_interp14b_search_comparison(
            {"a": [1.0, 2.0]},
            {"a": [1.0, 0.0]},
            primary_contrasts=(),
            phases=["opening"],
        )


# ---------------------------------------------------------------------------
# 5. select_phase_stratified_indices
# ---------------------------------------------------------------------------


def test_select_phase_stratified_indices_exact_proportions_and_determinism():
    phases = ["opening"] * 50 + ["middlegame"] * 110 + ["endgame"] * 40
    idx_32 = select_phase_stratified_indices(phases, 32, seed=2026)
    assert idx_32.shape == (32,)
    assert np.all(idx_32[:-1] < idx_32[1:])  # Strictly sorted unique indices
    selected_phases = [phases[int(i)] for i in idx_32]
    assert selected_phases.count("opening") == 8
    assert selected_phases.count("middlegame") == 18
    assert selected_phases.count("endgame") == 6

    # Determinism
    idx_32_again = select_phase_stratified_indices(phases, 32, seed=2026)
    assert np.array_equal(idx_32, idx_32_again)

    # Full pass-through when target_n >= len(phases)
    idx_full = select_phase_stratified_indices(phases, 200, seed=2026)
    assert np.array_equal(idx_full, np.arange(200, dtype=np.int64))

    # Validation guards
    with pytest.raises(ValueError, match="non-empty"):
        select_phase_stratified_indices([], 10)
    with pytest.raises(ValueError, match="target_n"):
        select_phase_stratified_indices(phases, 0)
