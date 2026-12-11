"""Unit tests for INTERP #30: Platonic Alignment & Move-Square Geometry of Loop-50M PLN."""

from __future__ import annotations

import math

import chess
import numpy as np
import pytest

from chessfm.chess_transformer.move_vocab import MOVE_TO_IDX, VOCAB_SIZE, flip_move_uci
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp30 import (
    DEFAULT_HAAR_SEEDS,
    build_compact_interp30_summary,
    canonical_fen4,
    classify_fen_phase,
    compare_pln_vs_base_paired,
    compute_rotation_geometry,
    decode_top1_legal_move,
    evaluate_graft_policy_and_cp,
    evaluate_pln_blunder_oracle,
    fit_and_eval_alignment_pair,
    select_disjoint_fen4_splits,
    summarize_haar_graft_controls,
)


def _generate_valid_fen4_pool(n: int = 80) -> list[str]:
    """Generate deterministic valid non-terminal FEN4s spanning opening/middlegame/endgame."""
    fens: list[str] = []
    # Opening positions from legal move walks
    openings = [
        ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"],
        ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7"],
        ["c2c4", "e7e5", "b1c3", "g8f6", "g2g3", "d7d5", "c4d5", "f6d5"],
        ["g1f3", "d7d5", "g2g3", "c7c5", "f1g2", "b8c6", "d2d4", "e7e6"],
    ]
    for line in openings:
        b = chess.Board()
        for uci in line:
            b.push(chess.Move.from_uci(uci))
            fens.append(canonical_fen4(b.fen()))

    # Middlegame positions (6..11 non-pawn pieces)
    mg_templates = [
        "r2q1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ -",
        "r1b2rk1/pp1n1ppp/2p1pn2/q7/2BP4/2N2N2/PP2QPPP/R4RK1 b - -",
        "2rq1rk1/pp1bppbp/3p1np1/8/3NP3/1BN1B3/PPP2PPP/R2Q1RK1 w - -",
        "r2q1rk1/1p2bppp/p1n1pn2/3p4/3P1B2/2NBPN2/PP3PPP/R2Q1RK1 b - -",
    ]
    for tmpl in mg_templates:
        b = chess.Board(f"{tmpl} 0 1")
        fens.append(canonical_fen4(b.fen()))
        for mv in list(b.legal_moves)[:6]:
            b2 = b.copy()
            b2.push(mv)
            fens.append(canonical_fen4(b2.fen()))

    # Endgame positions (<6 non-pawn pieces)
    eg_templates = [
        "8/5pk1/6p1/8/3R4/6P1/5P1P/3r2K1 w - -",
        "8/2p2pk1/1p4p1/8/1P2N3/6P1/5P1P/2b3K1 b - -",
        "8/5pk1/4p1p1/3p4/3P4/4P1P1/5PK1/8 w - -",
        "4r1k1/5ppp/8/8/8/8/5PPP/4R1K1 w - -",
    ]
    for tmpl in eg_templates:
        b = chess.Board(f"{tmpl} 0 1")
        fens.append(canonical_fen4(b.fen()))
        for mv in list(b.legal_moves)[:6]:
            b2 = b.copy()
            b2.push(mv)
            fens.append(canonical_fen4(b2.fen()))

    # Deduplicate preserving order
    unique = list(dict.fromkeys(fens))
    assert len(unique) >= n, f"Generated only {len(unique)} unique FEN4s, need {n}"
    return unique


class TestDisjointFen4Splits:
    def test_canonical_fen4_and_phase_classification(self) -> None:
        start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        assert canonical_fen4(start) == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"
        assert classify_fen_phase(start) == "opening"
        assert classify_fen_phase("8/5pk1/6p1/8/3R4/6P1/5P1P/3r2K1 w - -") == "endgame"
        assert (
            classify_fen_phase("2r2rk1/pp2ppbp/3p1np1/8/3NP3/2N1BP2/PPP3PP/2KR3R w - -")
            == "middlegame"
        )
        with pytest.raises(ValueError):
            canonical_fen4("invalid_fen")

    def test_strict_zero_overlap_and_deduplication(self) -> None:
        pool = _generate_valid_fen4_pool(70)
        # Inject duplicates, invalid FEN, and checkmate position
        dirty_pool = [
            *pool,
            *pool[:10],
            "not a valid fen string",
            "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq -",  # Fool's mate
        ]
        res = select_disjoint_fen4_splits(dirty_pool, n_calib=40, n_eval=25, seed=30)
        assert res["n_calib"] == 40
        assert res["n_eval"] == 25
        assert res["overlap_count"] == 0
        assert len(set(res["calib_fen4s"]) & set(res["eval_fen4s"])) == 0
        assert sum(res["phase_counts_calib"].values()) == 40
        assert sum(res["phase_counts_eval"].values()) == 25

    def test_insufficient_pool_raises(self) -> None:
        pool = _generate_valid_fen4_pool(30)[:10]
        with pytest.raises(ValueError, match="Not enough valid unique FEN4s"):
            select_disjoint_fen4_splits(pool, n_calib=8, n_eval=8, seed=30)


class TestRotationGeometryAndAlignment:
    def test_rotation_geometry_identity_and_90deg(self) -> None:
        eye = np.eye(8, dtype=np.float64)
        g_id = compute_rotation_geometry(eye)
        assert g_id["ortho_err"] < 1e-12
        assert g_id["det_sign"] == 1.0
        assert math.isclose(g_id["trace_normalized"], 1.0, abs_tol=1e-12)
        assert math.isclose(g_id["frobenius_dist_from_identity"], 0.0, abs_tol=1e-12)
        assert math.isclose(g_id["mean_rotation_angle_deg"], 0.0, abs_tol=1e-10)

        # 2D 90-degree rotation
        rot90 = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)
        g_90 = compute_rotation_geometry(rot90)
        assert g_90["ortho_err"] < 1e-12
        assert math.isclose(g_90["mean_rotation_angle_deg"], 90.0, abs_tol=1e-10)
        assert math.isclose(g_90["frobenius_dist_from_identity"], 1.0, abs_tol=1e-10)

        # Reflection (det = -1)
        refl = np.diag([-1.0, 1.0, 1.0, 1.0])
        g_refl = compute_rotation_geometry(refl)
        assert g_refl["det_sign"] == -1.0

    def test_fit_and_eval_alignment_exact_procrustes_vs_haar(self) -> None:
        rng = np.random.default_rng(7)
        d = 16
        # Random true orthogonal rotation + scale + translation
        q, r = np.linalg.qr(rng.standard_normal((d, d)))
        r_true = q * np.where(np.diag(r) >= 0.0, 1.0, -1.0)[None, :]
        true_scale = 1.75
        mu_r = rng.standard_normal(d)

        h_d_cal = rng.standard_normal((30, 8, d))
        h_r_cal = mu_r + true_scale * (h_d_cal @ r_true) + 0.01 * rng.standard_normal((30, 8, d))
        h_d_ev = rng.standard_normal((20, 8, d))
        h_r_ev = mu_r + true_scale * (h_d_ev @ r_true) + 0.01 * rng.standard_normal((20, 8, d))

        summary, pk, haar_keys = fit_and_eval_alignment_pair(
            h_d_cal, h_r_cal, h_d_ev, h_r_ev, haar_seeds=DEFAULT_HAAR_SEEDS, ortho_tol=1e-12
        )
        assert summary["procrustes"]["ortho_err"] < 1e-12
        assert summary["procrustes"]["ortho_verified"] is True
        assert summary["procrustes"]["heldout_r2"] > 0.999
        assert summary["procrustes"]["heldout_cosine"] > 0.999
        assert math.isclose(summary["procrustes"]["scale"], true_scale, rel_tol=1e-2)
        assert len(haar_keys) == 3
        assert summary["haar_control"]["max_ortho_err"] < 1e-12
        assert summary["r2_advantage_over_haar"] > 0.9
        assert pk.d_donor == d and pk.d_recipient == d


class TestGraftPolicyAndBlunderOracle:
    def test_decode_top1_legal_move_white_and_black(self) -> None:
        b_white = chess.Board()
        logits_w = np.full(VOCAB_SIZE, -10.0, dtype=np.float64)
        logits_w[MOVE_TO_IDX["e2e4"]] = 5.0
        assert decode_top1_legal_move(logits_w, b_white, flipped=True) == "e2e4"

        b_black = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
        logits_b = np.full(VOCAB_SIZE, -10.0, dtype=np.float64)
        # Canonical flipped e7e5 is e2e4
        logits_b[MOVE_TO_IDX[flip_move_uci("e7e5")]] = 6.0
        assert decode_top1_legal_move(logits_b, b_black, flipped=True) == "e7e5"

    def test_evaluate_graft_policy_cp_and_haar_summary(self) -> None:
        fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -",
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -",
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq -",
        ]
        rng = np.random.default_rng(42)
        z_nat = rng.standard_normal((4, VOCAB_SIZE)) * 0.5
        z_gr = z_nat.copy()
        # Shift logits slightly on pos 0 so graft rescues a blunder
        z_nat[0, MOVE_TO_IDX["a2a3"]] = 8.0
        z_gr[0, MOVE_TO_IDX["e2e4"]] = 9.0

        cp_nat = np.array([180.0, 20.0, 10.0, 5.0], dtype=np.float64)
        cp_gr = np.array([10.0, 20.0, 10.0, 5.0], dtype=np.float64)
        pk_sum, per_pos = evaluate_graft_policy_and_cp(
            fens, z_nat, z_gr, cp_nat, cp_gr, n_boot=100, seed=30
        )
        assert pk_sum["n_eval"] == 4
        assert math.isclose(pk_sum["sf_cp_delta_mean"], 42.5, abs_tol=1e-9)
        assert pk_sum["net_blunder_reduction_150cp"] == 1
        assert pk_sum["net_blunder_reduction_100cp"] == 1
        assert per_pos["kl_graft_native"].shape == (4,)

        # Haar control summary
        haar_sums = [
            {**pk_sum, "policy_kl_mean": 4.0, "top1_agree_native": 0.1, "sf_cp_delta_mean": -50.0}
            for _ in range(3)
        ]
        h_agg = summarize_haar_graft_controls(haar_sums, pk_sum)
        assert h_agg["n_seeds"] == 3
        assert h_agg["procrustes_vs_haar"]["sf_cp_delta_diff_pk_minus_haar"] > 90.0

    def test_evaluate_pln_blunder_oracle_separates_signal_from_noise(self) -> None:
        rng = np.random.default_rng(123)
        n = 80
        cp_loss = np.concatenate([rng.uniform(0.0, 40.0, 60), rng.uniform(110.0, 300.0, 20)])
        is_blunder = (cp_loss >= 100.0).astype(np.float64)
        signals = {
            "d_plat_move_sq": is_blunder * 0.9 + rng.normal(0.0, 0.15, n),
            "d_plat_global": is_blunder * 0.3 + rng.normal(0.0, 0.4, n),
            "policy_entropy": rng.normal(0.0, 1.0, n),
            "graft_reject_prob": is_blunder * 0.7 + rng.normal(0.0, 0.25, n),
            "d_haar_move_sq": rng.normal(0.0, 1.0, n),
        }
        res = evaluate_pln_blunder_oracle(cp_loss, signals, n_boot=200, seed=30)
        t100 = res["by_threshold"]["blunder_ge_100cp"]
        assert t100["n_blunders"] == 20
        assert t100["signals"]["d_plat_move_sq"]["auroc"] > 0.92
        assert (
            t100["signals"]["d_plat_move_sq"]["auroc"] > t100["signals"]["d_plat_global"]["auroc"]
        )
        assert t100["paired_tests"]["d_plat_move_sq_vs_policy_entropy"]["p_one_sided_a_gt_b"] < 0.05

    def test_paired_comparison_and_compact_summary_sanitization(self) -> None:
        def _fake_entry(r2: float, cos: float, kl: float, top1: float, dcp: float) -> dict:
            return {
                "alignment": {
                    "procrustes": {
                        "heldout_r2": r2,
                        "heldout_cosine": cos,
                        "scale": 1.1,
                        "ortho_err": 1e-14,
                        "rotation_geometry": {"ortho_err": 1e-14, "mean_rotation_angle_deg": 45.0},
                    },
                    "identity_baseline": {"heldout_r2": 0.1, "heldout_cosine": 0.2},
                    "haar_control": {"heldout_r2_mean": -0.5, "heldout_cosine_mean": 0.01},
                },
                "graft_procrustes": {
                    "policy_kl_mean": kl,
                    "top1_agree_native": top1,
                    "top1_agree_donor": 0.5,
                    "sf_cp_delta_mean": dcp,
                    "cp_loss_native_mean": 30.0,
                    "cp_loss_grafted_mean": 30.0 - dcp,
                },
                "graft_haar": {
                    "policy_kl_mean": 3.5,
                    "top1_agree_native_mean": 0.15,
                    "sf_cp_delta_mean": -60.0,
                },
            }

        d2p = {
            "r4": _fake_entry(0.75, 0.87, 0.35, 0.72, 12.0),
            "r8": _fake_entry(0.80, 0.90, 0.28, 0.78, 15.0),
            "r12": _fake_entry(0.82, 0.91, 0.25, 0.80, 16.0),
        }
        d2b = {
            "r4": _fake_entry(0.70, 0.84, 0.42, 0.68, 8.0),
            "r8": _fake_entry(0.76, 0.88, 0.31, 0.74, 11.0),
        }
        paired = compare_pln_vs_base_paired(d2p, d2b)
        assert math.isclose(paired["paired_r4_vs_r4"]["delta_r2_pln_minus_base"], 0.05)
        assert math.isclose(
            paired["native_depth_pln_r12_vs_base_r8"]["delta_r2_pln_minus_base"], 0.06
        )

        fake_oracle = evaluate_pln_blunder_oracle(
            np.array([10.0, 20.0, 120.0, 200.0]),
            {
                "d_plat_move_sq": np.array([0.1, 0.2, 0.8, 0.9]),
                "d_plat_global": np.array([0.2, 0.3, 0.5, 0.6]),
                "policy_entropy": np.array([0.5, 0.4, 0.6, 0.7]),
                "graft_reject_prob": np.array([0.1, 0.15, 0.7, 0.85]),
            },
            n_boot=50,
            seed=30,
        )
        report = {
            "experiment": "INTERP #30 test",
            "repo_root": ".",
            "splits": {"n_calib": 250, "n_eval": 200, "overlap_count": 0},
            "graft_alpha": 0.6,
            "haar_seeds": [101, 202, 303],
            "dense_to_pln": d2p,
            "dense_to_base": d2b,
            "paired_pln_vs_base": paired,
            "base_to_pln_r4": _fake_entry(0.88, 0.94, 0.18, 0.85, 5.0),
            "pln_blunder_oracle": {"r4": fake_oracle},
            "runtime_sec": 120.0,
        }
        summary = build_compact_interp30_summary(report)
        assert summary["repo_root"] == "."
        verify_no_forbidden_paths(summary)
        verify_no_nan_inf(summary)
