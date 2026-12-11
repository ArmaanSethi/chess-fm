"""Unit tests for INTERP #40: Geometric Verification of Platonic Distillation &
Breaking the Bidirectional Asymmetry Law.
"""

from __future__ import annotations

import numpy as np
import pytest

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp30 import fit_and_eval_alignment_pair
from chessfm.interp.interp40 import (
    DEFAULT_HAAR_SEEDS,
    DEFAULT_ORTHO_TOL,
    PART_A_GRAFT_ALPHA,
    PART_B_ALPHAS,
    PART_B_HAAR_ALPHA,
    build_compact_interp40_summary,
    evaluate_grafted_arm,
    evaluate_part_a_graft,
    evaluate_part_b_reverse_donor,
    summarize_native_arm,
    summarize_part_a_geometry,
    summarize_part_b_reverse_asymmetry,
)


def _make_synthetic_arm(
    cp_losses: np.ndarray,
    wdl_expected: np.ndarray,
    hl_expected: np.ndarray,
    moves: list[str],
) -> dict[str, object]:
    return {
        "top1_cp_loss": np.asarray(cp_losses, dtype=np.float64),
        "wdl_expected": np.asarray(wdl_expected, dtype=np.float64),
        "hl_expected": np.asarray(hl_expected, dtype=np.float64),
        "top1_moves_uci": list(moves),
    }


def _make_synthetic_alignment(
    rng: np.random.Generator,
    d_in: int,
    d_out: int,
    noise_std: float,
    n_cal: int = 30,
    n_ev: int = 24,
) -> dict[str, object]:
    """Generate synthetic hidden states (N, 4, D) and fit exact orthogonal Procrustes."""
    x_cal = rng.normal(size=(n_cal, 4, d_in))
    x_ev = rng.normal(size=(n_ev, 4, d_in))

    # True orthogonal projection matrix Q of shape (d_in, d_out)
    a = rng.normal(size=(max(d_in, d_out), max(d_in, d_out)))
    q_full, _ = np.linalg.qr(a)
    q_true = q_full[:d_in, :d_out]

    y_cal = x_cal @ q_true + noise_std * rng.normal(size=(n_cal, 4, d_out))
    y_ev = x_ev @ q_true + noise_std * rng.normal(size=(n_ev, 4, d_out))

    align, _, _ = fit_and_eval_alignment_pair(
        x_cal,
        y_cal,
        x_ev,
        y_ev,
        haar_seeds=DEFAULT_HAAR_SEEDS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    return align


def test_part_a_geometry_rectangular_procrustes_and_manifold_shift() -> None:
    rng = np.random.default_rng(4001)
    # Distilled student has lower noise (closer manifold) than base student
    alignments = {
        "prod_loop_50m_r4_to_prod_loop_1m_r4": _make_synthetic_alignment(rng, 16, 8, noise_std=0.8),
        "prod_loop_50m_r4_to_loop_1m_scaled_pln_r4": _make_synthetic_alignment(
            rng, 16, 8, noise_std=0.2
        ),
        "dense_58m_l12_to_prod_loop_1m_r4": _make_synthetic_alignment(rng, 16, 8, noise_std=0.9),
        "dense_58m_l12_to_loop_1m_scaled_pln_r4": _make_synthetic_alignment(
            rng, 16, 8, noise_std=0.25
        ),
        "loop_50m_scaled_r4_to_loop_1m_scaled_pln_r4": _make_synthetic_alignment(
            rng, 16, 8, noise_std=0.15
        ),
        "loop_50m_scaled_r4_to_prod_loop_1m_r4": _make_synthetic_alignment(
            rng, 16, 8, noise_std=0.85
        ),
    }

    geom = summarize_part_a_geometry(alignments, ortho_tol=DEFAULT_ORTHO_TOL)
    assert geom["all_ortho_verified"] is True
    assert geom["max_ortho_err"] < DEFAULT_ORTHO_TOL

    shifts = geom["distillation_manifold_shifts"]
    assert shifts["from_prod_loop_50m_r4"]["pulled_closer"] is True
    assert shifts["from_prod_loop_50m_r4"]["delta_r2"] > 0.2
    assert shifts["from_dense_58m_l12"]["pulled_closer"] is True
    assert shifts["from_dense_58m_l12"]["delta_cosine"] > 0.1
    assert shifts["from_loop_50m_scaled_r4"]["vs_prod_loop_1m"]["delta_r2"] > 0.2


def test_part_a_geometry_missing_pair_raises() -> None:
    with pytest.raises(KeyError, match="Missing required Part A alignment pairs"):
        summarize_part_a_geometry({})


def test_part_a_graft_stacking_vs_absorbed() -> None:
    n = 45
    phases = ["opening"] * 15 + ["middlegame"] * 15 + ["endgame"] * 15
    target = np.linspace(0.2, 0.8, n)
    sf_cp = np.linspace(-180.0, 180.0, n)

    native_arm = _make_synthetic_arm(np.full(n, 48.0), target + 0.08, target + 0.07, ["e2e4"] * n)
    donor_arm = _make_synthetic_arm(np.full(n, 36.0), target + 0.04, target + 0.04, ["d2d4"] * n)
    haar_arms = {
        101: _make_synthetic_arm(np.full(n, 62.0), target + 0.15, target + 0.14, ["c2c4"] * n),
        202: _make_synthetic_arm(np.full(n, 64.0), target + 0.16, target + 0.15, ["c2c4"] * n),
        303: _make_synthetic_arm(np.full(n, 60.0), target + 0.14, target + 0.13, ["c2c4"] * n),
    }

    # Case 1: Procrustes graft significantly improves over native & Haar
    strong_proc = _make_synthetic_arm(np.full(n, 39.0), target + 0.05, target + 0.05, ["d2d4"] * n)
    res_stack = evaluate_part_a_graft(
        procrustes_arm=strong_proc,
        haar_arms_by_seed=haar_arms,
        native_recip_arm=native_arm,
        donor_arm=donor_arm,
        phases=phases,
        target_win_prob=target,
        sf_cp_mover=sf_cp,
        alpha=PART_A_GRAFT_ALPHA,
        n_boot=200,
        n_perm=400,
        seed=40,
    )
    h1 = res_stack["headline"]
    assert h1["procrustes_acpl"] == pytest.approx(39.0)
    assert h1["delta_acpl_vs_native"] == pytest.approx(-9.0)
    assert h1["delta_acpl_vs_haar3"] == pytest.approx(-23.0)
    assert h1["gap_recovery_pct"] == pytest.approx(75.0)
    assert h1["graft_stacks_beyond_platonic_distill"] is True

    # Case 2: Graft does not beat native (already absorbed)
    absorbed_proc = _make_synthetic_arm(
        np.full(n, 49.0), target + 0.08, target + 0.07, ["e2e4"] * n
    )
    res_abs = evaluate_part_a_graft(
        procrustes_arm=absorbed_proc,
        haar_arms_by_seed=haar_arms,
        native_recip_arm=native_arm,
        donor_arm=donor_arm,
        phases=phases,
        target_win_prob=target,
        sf_cp_mover=sf_cp,
        alpha=PART_A_GRAFT_ALPHA,
        n_boot=200,
        n_perm=400,
        seed=40,
    )
    assert res_abs["headline"]["graft_stacks_beyond_platonic_distill"] is False


def test_part_b_reverse_asymmetry_and_compact_summary() -> None:
    rng = np.random.default_rng(4002)
    n = 45
    phases = ["opening"] * 15 + ["middlegame"] * 15 + ["endgame"] * 15
    target = np.linspace(0.2, 0.8, n)
    sf_cp = np.linspace(-200.0, 200.0, n)

    native_dense = _make_synthetic_arm(np.full(n, 36.0), target + 0.06, target + 0.06, ["e2e4"] * n)
    donor_50m = _make_synthetic_arm(np.full(n, 35.5), target + 0.04, target + 0.04, ["d2d4"] * n)
    haar_r4 = {
        101: _make_synthetic_arm(np.full(n, 55.0), target + 0.14, target + 0.14, ["a2a3"] * n),
        202: _make_synthetic_arm(np.full(n, 57.0), target + 0.15, target + 0.15, ["a2a3"] * n),
        303: _make_synthetic_arm(np.full(n, 53.0), target + 0.13, target + 0.13, ["a2a3"] * n),
    }
    proc_r4 = {
        0.2: _make_synthetic_arm(np.full(n, 34.0), target + 0.05, target + 0.05, ["d2d4"] * n),
        0.4: _make_synthetic_arm(np.full(n, 38.0), target + 0.06, target + 0.06, ["d2d4"] * n),
        0.6: _make_synthetic_arm(np.full(n, 43.0), target + 0.08, target + 0.08, ["d2d4"] * n),
    }
    proc_r8 = {
        0.2: _make_synthetic_arm(np.full(n, 35.8), target + 0.05, target + 0.05, ["d2d4"] * n),
        0.4: _make_synthetic_arm(np.full(n, 41.0), target + 0.07, target + 0.07, ["d2d4"] * n),
        0.6: _make_synthetic_arm(np.full(n, 46.0), target + 0.09, target + 0.09, ["d2d4"] * n),
    }

    r4_eval = evaluate_part_b_reverse_donor(
        donor_label="loop_50m_scaled_r4",
        procrustes_arms_by_alpha=proc_r4,
        haar_arms_by_seed=haar_r4,
        native_dense_arm=native_dense,
        donor_native_arm=donor_50m,
        phases=phases,
        target_win_prob=target,
        sf_cp_mover=sf_cp,
        haar_alpha=PART_B_HAAR_ALPHA,
        n_boot=200,
        n_perm=400,
        seed=40,
    )
    r8_eval = evaluate_part_b_reverse_donor(
        donor_label="loop_50m_scaled_r8",
        procrustes_arms_by_alpha=proc_r8,
        haar_arms_by_seed=haar_r4,
        native_dense_arm=native_dense,
        donor_native_arm=donor_50m,
        phases=phases,
        target_win_prob=target,
        sf_cp_mover=sf_cp,
        haar_alpha=PART_B_HAAR_ALPHA,
        n_boot=200,
        n_perm=400,
        seed=60,
    )

    assert r4_eval["headline"]["positive_reverse_specificity_at_a04"] is True
    assert r4_eval["headline"]["best_alpha"] == pytest.approx(0.2)
    assert r4_eval["headline"]["beats_native_dense_significant"] is True
    assert set(r4_eval["procrustes_alpha_sweep"].keys()) == {f"a{a:.1f}" for a in PART_B_ALPHAS}

    part_b_aligns = {
        "prod_loop_50m_r4_to_dense_58m_l12": _make_synthetic_alignment(rng, 16, 16, noise_std=0.7),
        "loop_50m_scaled_r4_to_dense_58m_l12": _make_synthetic_alignment(
            rng, 16, 16, noise_std=0.25
        ),
        "loop_50m_scaled_r8_to_dense_58m_l12": _make_synthetic_alignment(
            rng, 16, 16, noise_std=0.35
        ),
    }
    pb = summarize_part_b_reverse_asymmetry(
        alignments=part_b_aligns,
        donor_r4_eval=r4_eval,
        donor_r8_eval=r8_eval,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    assert pb["all_ortho_verified"] is True
    assert pb["verdict"]["breaks_asymmetry_specificity"] is True
    assert pb["verdict"]["best_donor_tap"] == "r4"
    assert pb["alignment_deltas_vs_prod_loop_50m"]["r4_delta_r2"] > 0.0

    # Assemble full report and test compact summary + hygiene invariants
    pa_aligns = {
        "prod_loop_50m_r4_to_prod_loop_1m_r4": _make_synthetic_alignment(rng, 16, 8, noise_std=0.7),
        "prod_loop_50m_r4_to_loop_1m_scaled_pln_r4": _make_synthetic_alignment(
            rng, 16, 8, noise_std=0.2
        ),
        "dense_58m_l12_to_prod_loop_1m_r4": _make_synthetic_alignment(rng, 16, 8, noise_std=0.8),
        "dense_58m_l12_to_loop_1m_scaled_pln_r4": _make_synthetic_alignment(
            rng, 16, 8, noise_std=0.25
        ),
        "loop_50m_scaled_r4_to_loop_1m_scaled_pln_r4": _make_synthetic_alignment(
            rng, 16, 8, noise_std=0.15
        ),
    }
    pa_geom = summarize_part_a_geometry(pa_aligns)
    pa_graft = evaluate_part_a_graft(
        procrustes_arm=proc_r4[0.2],
        haar_arms_by_seed=haar_r4,
        native_recip_arm=native_dense,
        donor_arm=donor_50m,
        phases=phases,
        target_win_prob=target,
        sf_cp_mover=sf_cp,
        n_boot=100,
        n_perm=200,
        seed=41,
    )
    native_sum = summarize_native_arm(
        native_dense, phases=phases, target_win_prob=target, sf_cp_mover=sf_cp
    )

    report = {
        "schema_version": "interp40_v1",
        "repo_root": ".",
        "elapsed_seconds": 12.3,
        "zero_leakage_split": {"n_calib": 250, "n_eval": 300, "overlap_count": 0},
        "identity_graft_checks": {"dense_58m_l12_identity_max_abs_diff": 0.0},
        "natives": {"dense_58m": native_sum},
        "part_a_platonic_distill_geometry": {
            "geometry": pa_geom,
            "graft_dense_l12_to_loop1m_pln_r4": pa_graft,
        },
        "part_b_reverse_asymmetry": pb,
    }
    summary = build_compact_interp40_summary(report)
    assert summary["repo_root"] == "."
    assert summary["zero_leakage_split"]["overlap_count"] == 0
    assert summary["part_b_reverse_asymmetry"]["verdict"]["breaks_asymmetry_specificity"] is True

    verify_no_forbidden_paths(report)
    verify_no_nan_inf(report)
    verify_no_forbidden_paths(summary)
    verify_no_nan_inf(summary)


def test_evaluate_grafted_arm_shape_mismatch_raises() -> None:
    arm = _make_synthetic_arm(np.zeros(5), np.zeros(5), np.zeros(5), ["e2e4"] * 5)
    bad = _make_synthetic_arm(np.zeros(4), np.zeros(4), np.zeros(4), ["e2e4"] * 4)
    with pytest.raises(ValueError, match="Shape mismatch"):
        evaluate_grafted_arm(
            arm,
            phases=["opening"] * 5,
            target_win_prob=np.zeros(5),
            sf_cp_mover=np.zeros(5),
            native_recip_arm=bad,
            donor_arm=arm,
        )
