"""Unit tests for INTERP #33: Super-Teacher Emergence & Non-Transitivity Closure Test."""

from __future__ import annotations

import chess
import numpy as np
import pytest

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp32 import sf_cp_to_win_prob
from chessfm.interp.interp33 import (
    blend_logits,
    build_compact_interp33_summary,
    compute_gap_recovery_pct,
    compute_paired_comparison,
    evaluate_policy_arm,
    evaluate_recipient_family,
    evaluate_value_preservation,
    select_disjoint_calibration_fen4s,
)
from chessfm.interp.latent_safety import sanitize_for_json


def _make_valid_fen4_pool(n: int = 30) -> list[str]:
    """Generate distinct valid non-terminal FEN4s across opening/middlegame/endgame."""
    fens: list[str] = []
    board = chess.Board()
    # Opening positions via legal move sequences
    opening_lines = [
        ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7"],
        ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7", "e2e3", "e8g8"],
        ["c2c4", "e7e5", "b1c3", "g8f6", "g2g3", "d7d5", "c4d5", "f6d5", "f1g2", "d5b6"],
    ]
    for line in opening_lines:
        b = board.copy()
        for uci in line:
            b.push(chess.Move.from_uci(uci))
            f4 = " ".join(b.fen().split()[:4])
            if f4 not in fens:
                fens.append(f4)

    # Middlegame & endgame synthetic valid positions
    extra_fens = [
        "r3k2r/pp2qppp/2n2n2/3p4/3P4/2N2N2/PP2QPPP/R3K2R w KQkq -",
        "r4rk1/pp2qppp/2n2n2/3p4/3P4/2N2N2/PP2QPPP/R4RK1 b - -",
        "2r2rk1/pp2qppp/3p1n2/4p3/4P3/3P1N2/PP2QPPP/2R2RK1 w - -",
        "3r2k1/pp3ppp/3p1n2/4p3/4P3/3P1N2/PP3PPP/3R2K1 b - -",
        "4k3/pp3ppp/8/3p4/3P4/8/PP3PPP/4K3 w - -",
        "4k3/pp3ppp/8/3p4/3P4/4K3/PP3PPP/8 b - -",
        "4k3/p4ppp/8/1p1p4/3P4/4K3/PP3PPP/8 w - -",
        "4k3/5ppp/p7/1p1p4/3P4/4K3/PP3PPP/8 b - -",
        "4k3/5ppp/p7/1p1p4/3P4/3K4/PP3PPP/8 w - -",
        "4k3/5ppp/p7/1p1p4/1P1P4/3K4/P4PPP/8 b - -",
    ]
    for f4 in extra_fens:
        if f4 not in fens:
            fens.append(f4)
    return fens[: max(n, len(fens))]


def test_select_disjoint_calibration_fen4s_zero_overlap() -> None:
    pool = _make_valid_fen4_pool(35)
    eval_fens = pool[:10]
    res = select_disjoint_calibration_fen4s(pool, eval_fens, n_calib=12, seed=33)
    assert res["n_calib"] == 12
    assert res["overlap_count"] == 0
    assert len(set(res["calib_fen4s"]) & set(eval_fens)) == 0
    assert sum(res["phase_counts_calib"].values()) == 12


def test_select_disjoint_calibration_fen4s_errors() -> None:
    pool = _make_valid_fen4_pool(10)
    with pytest.raises(ValueError, match="n_calib"):
        select_disjoint_calibration_fen4s(pool, [], n_calib=0)
    with pytest.raises(ValueError, match="Not enough disjoint"):
        select_disjoint_calibration_fen4s(pool[:5], pool[:4], n_calib=5)


def test_blend_logits_and_gap_recovery() -> None:
    lr = np.array([[1.0, 2.0], [3.0, 4.0]])
    ld = np.array([[5.0, 6.0], [7.0, 8.0]])
    blended = blend_logits(lr, ld, 0.5)
    np.testing.assert_allclose(blended, np.array([[3.0, 4.0], [5.0, 6.0]]))

    with pytest.raises(ValueError, match="alpha"):
        blend_logits(lr, ld, 1.5)
    with pytest.raises(ValueError, match="shape"):
        blend_logits(lr, ld[:, :1], 0.5)

    # 0% recovery = native, 100% = dense, >100% = super-teacher
    assert compute_gap_recovery_pct(46.85, 46.85, 36.15) == pytest.approx(0.0)
    assert compute_gap_recovery_pct(36.15, 46.85, 36.15) == pytest.approx(100.0)
    assert compute_gap_recovery_pct(30.80, 46.85, 36.15) == pytest.approx(150.0)
    assert compute_gap_recovery_pct(30.0, 40.0, 40.0) == 0.0


def test_compute_paired_comparison_detects_shift() -> None:
    rng = np.random.default_rng(7)
    b = rng.uniform(30.0, 60.0, size=60)
    a = b - 12.0  # Arm A is consistently 12 cp better
    res = compute_paired_comparison(a, b, n_boot=300, n_perm=500, seed=33)
    assert res["n"] == 60
    assert res["mean_diff_a_minus_b"] == pytest.approx(-12.0)
    assert res["ci_95_high"] < 0.0
    assert res["perm_p_two_sided"] < 0.01


def test_evaluate_recipient_family_and_compact_summary() -> None:
    n = 30
    phases = ["opening"] * 10 + ["middlegame"] * 10 + ["endgame"] * 10
    sf_cp = np.linspace(-200.0, 200.0, n)
    positions = [
        {
            "fen4": f"pos_{i}",
            "full_fen": f"pos_{i} 0 1",
            "phase": phases[i],
            "turn_is_white": True,
            "sf_cp_white": float(sf_cp[i]),
            "sf_cp_mover": float(sf_cp[i]),
            "sf_win_prob_mover": float(sf_cp_to_win_prob(float(sf_cp[i]))),
        }
        for i in range(n)
    ]
    target = np.array([p["sf_win_prob_mover"] for p in positions], dtype=np.float64)

    def _arm(cp_vals: np.ndarray, moves: list[str], noise: float = 0.02) -> dict[str, object]:
        rng = np.random.default_rng(int(np.sum(cp_vals)) % 1000 + 1)
        w = np.clip(target + rng.normal(0.0, noise, size=n), 0.01, 0.99)
        h = np.clip(target + rng.normal(0.0, noise, size=n), 0.01, 0.99)
        return {
            "top1_cp_loss": cp_vals,
            "top1_moves_uci": moves,
            "wdl_expected": w,
            "hl_expected": h,
        }

    donor_arm = _arm(np.full(n, 36.0), ["e2e4"] * n)
    nat_arm = _arm(np.full(n, 48.0), ["d2d4"] * n)
    # Procrustes alpha=0.6 achieves Super-Teacher (30.0 < 36.0)
    proc_arms = {
        0.2: _arm(np.full(n, 44.0), ["d2d4"] * 20 + ["e2e4"] * 10),
        0.6: _arm(np.full(n, 30.0), ["e2e4"] * 25 + ["c2c4"] * 5),
        1.0: _arm(np.full(n, 38.0), ["e2e4"] * n),
    }
    haar_arms = {
        101: _arm(np.full(n, 120.0), ["a2a3"] * n, noise=0.15),
        202: _arm(np.full(n, 130.0), ["h2h3"] * n, noise=0.15),
    }
    le_arms = {
        0.5: _arm(np.full(n, 37.0), ["e2e4"] * n),
        0.6: _arm(np.full(n, 36.5), ["e2e4"] * n),
    }

    pol_check = evaluate_policy_arm(
        proc_arms[0.6]["top1_cp_loss"],
        proc_arms[0.6]["top1_moves_uci"],
        phases,
        native_recip_cp=nat_arm["top1_cp_loss"],
        native_recip_moves=nat_arm["top1_moves_uci"],
        donor_cp=donor_arm["top1_cp_loss"],
        donor_moves=donor_arm["top1_moves_uci"],
        n_boot=100,
        n_perm=200,
        seed=33,
    )
    assert pol_check["super_teacher_beats_dense"] is True
    assert pol_check["gap_recovery_pct"] == pytest.approx(150.0)

    val_check = evaluate_value_preservation(
        proc_arms[0.6]["wdl_expected"],
        proc_arms[0.6]["hl_expected"],
        positions,
        native_recip_wdl_sq_err=(nat_arm["wdl_expected"] - target) ** 2,
        native_recip_hl_sq_err=(nat_arm["hl_expected"] - target) ** 2,
        donor_wdl_sq_err=(donor_arm["wdl_expected"] - target) ** 2,
        donor_hl_sq_err=(donor_arm["hl_expected"] - target) ** 2,
        n_boot=100,
        n_perm=200,
        seed=33,
    )
    assert val_check["wdl_value"]["overall"]["brier"] >= 0.0

    fam = evaluate_recipient_family(
        family_name="Test PLN",
        positions=positions,
        donor_arm=donor_arm,
        native_recip_arm=nat_arm,
        procrustes_arms=proc_arms,
        haar_seed_arms=haar_arms,
        logit_ensemble_arms=le_arms,
        alignment_summary={"procrustes": {"heldout_r2": 0.9, "ortho_err": 1e-14}},
        haar_alpha=0.6,
        n_boot=100,
        n_perm=200,
        seed=33,
    )
    assert fam["best_procrustes_alpha"] == pytest.approx(0.6)
    assert fam["super_teacher_achieved"] is True
    assert fam["haar_control"]["mean_acpl"] == pytest.approx(125.0)
    assert "procrustes_a0.6_vs_haar_mean_a0.6" in fam["head_to_head_comparisons"]
    assert "procrustes_a0.6_vs_logit_ens_a0.6" in fam["head_to_head_comparisons"]

    # Build compact summary & verify zero forbidden paths / zero NaN
    mock_native = {
        "policy": {
            "overall": {"acpl": 36.0, "blunder_150_rate": 0.05, "blunder_300_rate": 0.0},
            "by_phase": {ph: {"acpl": 36.0} for ph in ("opening", "middlegame", "endgame")},
        },
        "value": {
            "wdl_value": {"overall": {"brier": 0.008}},
            "hl_gauss_value": {"overall": {"brier": 0.008}},
        },
    }
    report = {
        "schema_version": "interp33_v1",
        "repo_root": ".",
        "elapsed_seconds": 1.23,
        "zero_leakage_split": {"n_calib": 250, "n_eval": 300, "overlap_count": 0},
        "natives": {
            "dense_58m": mock_native,
            "loop_50m_pln_r12": mock_native,
            "loop_50m_base_r8": mock_native,
        },
        "pln_r4_to_r12": fam,
        "base_r4_to_r8": fam,
    }
    summary = sanitize_for_json(build_compact_interp33_summary(report))
    verify_no_forbidden_paths(summary)
    verify_no_nan_inf(summary)
    assert summary["super_teacher_achieved"] is True
