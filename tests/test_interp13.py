"""Deterministic unit tests for INTERP #13 primitives (src/chessfm/interp/interp13.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from chessfm.interp import (
    adjust_pairwise_contrasts_holm,
    analytical_monitor_recall_curve,
    calibrate_analytical_recall_model,
    compare_models_paired_13b,
    compute_cross_scale_disagreement_monitor,
    compute_oof_rank_composite,
    compute_policy_breadth_and_sharpness,
    compute_trajectory_curvature_signals,
    compute_wdl_calibration_metrics,
    evaluate_interp13a_monitors,
    fit_platos_key,
    make_cv_folds,
)
from chessfm.interp.platos_key import PlatosKeyTransform

# ---------------------------------------------------------------------------
# Part 13A: Trajectory Curvature / Angular Jerk & Policy Flips
# ---------------------------------------------------------------------------


def test_trajectory_curvature_exact_geometry_and_policy_flips() -> None:
    """Verify exact angular jerk, acceleration norms, and legal-masked flip counts."""
    # N = 4 boards, R = 8 loops, D = 2 (using 3D shape (N, R, D))
    states = np.zeros((4, 8, 2), dtype=np.float64)

    # Board 0: Pure straight line along +x with step 1.0 -> jerk = 0, accel = 0
    for r in range(8):
        states[0, r] = [float(r), 0.0]

    # Board 1: Orthogonal alternating steps (+x, +y, +x, +y, ...) of length 1.0
    # Every consecutive velocity pair is perpendicular -> cos = 0 -> jerk = 1.0,
    # ||Δ²h||_2 = sqrt(2), accel_rel = sqrt(2).
    pos = np.array([0.0, 0.0])
    for r in range(8):
        states[1, r] = pos
        step = np.array([1.0, 0.0]) if r % 2 == 0 else np.array([0.0, 1.0])
        pos = pos + step

    # Board 2: Pure 180-degree oscillation (0, 1, 0, 1, ...) -> cos = -1 -> jerk = 2.0,
    # ||Δ²h||_2 = 2.0, accel_rel = 2.0.
    for r in range(8):
        states[2, r] = [float(r % 2), 0.0]

    # Board 3: Stationary constant state -> degenerate velocity -> jerk = 0, accel = 0
    states[3, :, :] = 3.0

    # Policy logits (N=4, R=8, V=5); move 4 is illegal and has huge logit to test masking
    logits = np.zeros((4, 8, 5), dtype=np.float64)
    logits[:, :, 4] = 100.0  # illegal decoy
    legal_masks = np.array([[True, True, True, True, False]] * 4, dtype=bool)

    # Board 0: always legal move 0 -> 0 late flips, 0 full flips, KL = 0, JS = 0
    logits[0, :, 0] = 5.0

    # Board 1: loops r=1..7 pick move 1, final loop r=8 picks move 2 -> 4 late flips (r=4..7), 7 full flips
    logits[1, :7, 1] = 6.0
    logits[1, 7, 2] = 6.0

    # Board 2: r=1..3 pick move 1, r=4..5 pick move 0, r=6..8 pick move 0 -> 0 late flips, 3 full flips
    logits[2, :3, 1] = 6.0
    logits[2, 3:, 0] = 6.0

    # Board 3: r=1..5 pick move 0, r=6,7 pick move 1, r=8 picks move 0 -> 2 late flips (r=6,7), 2 full flips
    logits[3, :, 0] = 6.0
    logits[3, 5:7, 1] = 8.0

    out = compute_trajectory_curvature_signals(
        states, logits, legal_masks, eval_loop=8, late_window=(6, 7, 8)
    )

    assert np.isclose(out["angular_jerk_mean"][0], 0.0, atol=1e-12)
    assert np.isclose(out["accel_l2_mean"][0], 0.0, atol=1e-12)
    assert np.isclose(out["accel_rel_late"][0], 0.0, atol=1e-12)

    assert np.isclose(out["angular_jerk_mean"][1], 1.0, atol=1e-7)
    assert np.isclose(out["angular_jerk_late"][1], 1.0, atol=1e-7)
    assert np.isclose(out["angular_jerk_max"][1], 1.0, atol=1e-7)
    assert np.isclose(out["accel_l2_mean"][1], math.sqrt(2.0), atol=1e-7)
    assert np.isclose(out["accel_rel_late"][1], math.sqrt(2.0), atol=1e-7)

    assert np.isclose(out["angular_jerk_mean"][2], 2.0, atol=1e-7)
    assert np.isclose(out["accel_l2_late"][2], 2.0, atol=1e-7)
    assert np.isclose(out["accel_rel_mean"][2], 2.0, atol=1e-7)

    assert np.isclose(out["angular_jerk_mean"][3], 0.0, atol=1e-12)
    assert np.isclose(out["accel_l2_mean"][3], 0.0, atol=1e-12)

    assert out["late_policy_flip_count"].tolist() == [0.0, 4.0, 0.0, 2.0]
    assert out["full_policy_flip_vs_final"].tolist() == [0.0, 7.0, 3.0, 2.0]
    assert np.isclose(out["late_policy_kl"][0], 0.0, atol=1e-12)
    assert out["late_policy_kl"][1] > 1.0
    assert out["late_policy_js"][1] > 0.1


def test_trajectory_curvature_4d_tensor_and_validation() -> None:
    """Confirm 4D torch tensor input works and invalid arguments raise ValueError."""
    states_4d = torch.randn(3, 8, 4, 6)
    logits = torch.randn(3, 8, 10)
    out = compute_trajectory_curvature_signals(states_4d, logits, None, eval_loop=6, late_window=())
    assert out["angular_jerk_late"].shape == (3,)
    assert np.all(np.isfinite(out["angular_jerk_mean"]))

    with pytest.raises(ValueError, match="eval_loop must be >= 3"):
        compute_trajectory_curvature_signals(states_4d, logits, None, eval_loop=2)
    with pytest.raises(ValueError, match="exceeds available loops"):
        compute_trajectory_curvature_signals(states_4d, logits, None, eval_loop=9)
    with pytest.raises(ValueError, match="states_seq must have shape"):
        compute_trajectory_curvature_signals(np.zeros((3, 8)), logits)
    with pytest.raises(ValueError, match="Batch size mismatch"):
        compute_trajectory_curvature_signals(states_4d, torch.randn(2, 8, 10))


# ---------------------------------------------------------------------------
# Part 13A: Zero-Training Fold-Local Rank Composite (Zero Transductive Leakage)
# ---------------------------------------------------------------------------


def test_oof_rank_composite_zero_transductive_leakage() -> None:
    """Perturbing other validation samples must leave target sample score bit-identical."""
    rng = np.random.default_rng(123)
    n = 50
    sig_a = rng.normal(size=n)
    sig_b = rng.uniform(0.0, 5.0, size=n)
    folds = make_cv_folds(n, n_folds=5, seed=7)

    oof_base, details = compute_oof_rank_composite({"a": sig_a, "b": sig_b}, ["a", "b"], folds)
    assert details["n_fitted_weights"] == 0
    assert details["transductive_leakage"] is False
    assert oof_base.shape == (n,)
    assert np.all((oof_base >= 0.0) & (oof_base <= 1.0))

    # Pick fold 0, keep target_idx = folds[0][0] fixed, violently corrupt all other indices in fold 0
    val_fold0 = folds[0]
    target_idx = int(val_fold0[0])
    other_val_idx = val_fold0[1:]

    sig_a_pert = sig_a.copy()
    sig_b_pert = sig_b.copy()
    sig_a_pert[other_val_idx] = 1e9
    sig_b_pert[other_val_idx] = -1e9

    oof_pert, _ = compute_oof_rank_composite({"a": sig_a_pert, "b": sig_b_pert}, ["a", "b"], folds)
    # Zero transductive leakage: target_idx score MUST be bit-for-bit identical!
    assert oof_pert[target_idx] == oof_base[target_idx]

    # Exact manual ECDF verification on target_idx
    tr_idx = np.concatenate(folds[1:])
    expected_a = np.searchsorted(np.sort(sig_a[tr_idx]), sig_a[target_idx], side="right") / len(
        tr_idx
    )
    expected_b = np.searchsorted(np.sort(sig_b[tr_idx]), sig_b[target_idx], side="right") / len(
        tr_idx
    )
    assert np.isclose(oof_base[target_idx], 0.5 * (expected_a + expected_b), atol=1e-15)


def test_oof_rank_composite_invalid_inputs() -> None:
    """Validate error checking on missing keys and invalid fold partitions."""
    folds = make_cv_folds(10, n_folds=5, seed=1)
    with pytest.raises(ValueError, match="non-empty"):
        compute_oof_rank_composite({"a": np.arange(10.0)}, [], folds)
    with pytest.raises(KeyError, match="missing"):
        compute_oof_rank_composite({"a": np.arange(10.0)}, ["b"], folds)
    with pytest.raises(ValueError, match="exact disjoint partition"):
        compute_oof_rank_composite({"a": np.arange(10.0)}, ["a"], [np.arange(5), np.arange(5)])


# ---------------------------------------------------------------------------
# Part 13A: Cross-Scale Platonic Disagreement Monitor
# ---------------------------------------------------------------------------


def test_cross_scale_disagreement_monitor_exact_and_ortho_guard() -> None:
    """Verify exact projection, Top-k square aggregation, dual-model tag, and ortho guard."""
    rng = np.random.default_rng(42)
    # Fit exact Procrustes 16 -> 32 on synthetic calibration states
    cal_1m = rng.normal(size=(40, 16, 16))
    q_mat, _ = np.linalg.qr(rng.normal(size=(32, 16)))
    true_rot = q_mat.T  # (16, 32), R R^T = I_16
    cal_50m = 2.0 * (cal_1m @ true_rot) + 0.5
    key = fit_platos_key(cal_1m, cal_50m)
    assert key.orthogonality_error < 1e-12

    # Construct eval set where Board 0 matches perfectly and Board 1 has error on its Top-8 tactical squares
    eval_1m = rng.normal(size=(3, 64, 16))
    eval_50m = key.transform(eval_1m).copy()
    tactical_scores = np.zeros((3, 64), dtype=np.float64)
    tactical_scores[:, :8] = np.linspace(10.0, 2.0, 8)  # squares 0..7 are Top-8

    # Perturb Board 1 on squares 0..7 by exact L2 norm = 3.0; perturb Board 2 on square 60 (non-top8) by 5.0
    eval_50m[1, :8, 0] += 3.0
    eval_50m[2, 60, 0] += 5.0

    res = compute_cross_scale_disagreement_monitor(
        eval_1m, eval_50m, key, tactical_scores, k_squares=8
    )
    assert res["information_regime"] == "dual_model_cross_scale"
    assert res["orthogonality_error"] < 1e-12
    sig = res["signals"]
    assert np.isclose(sig["platonic_disagreement_top8_mean"][0], 0.0, atol=1e-10)
    assert np.isclose(sig["platonic_disagreement_top8_mean"][1], 3.0, atol=1e-10)
    assert np.isclose(sig["platonic_disagreement_top8_max"][1], 3.0, atol=1e-10)
    assert np.isclose(sig["platonic_disagreement_top8_mean"][2], 0.0, atol=1e-10)
    assert np.isclose(sig["platonic_disagreement_all64_mean"][2], 5.0 / 64.0, atol=1e-10)
    assert np.isclose(sig["platonic_disagreement_all64_max"][2], 5.0, atol=1e-10)

    # Guardrail: broken orthogonality must raise ValueError
    bad_key = PlatosKeyTransform(
        mu_donor=key.mu_donor,
        mu_recipient=key.mu_recipient,
        rotation=key.rotation,
        scale=key.scale,
        singular_values=key.singular_values,
        fit_r2=key.fit_r2,
        fit_cosine=key.fit_cosine,
        orthogonality_error=1e-6,
    )
    with pytest.raises(ValueError, match="orthogonality_error"):
        compute_cross_scale_disagreement_monitor(eval_1m, eval_50m, bad_key, tactical_scores)


# ---------------------------------------------------------------------------
# Part 13A: 5-Fold OOF CV Evaluator + Full Bonferroni & Holm-Bonferroni
# ---------------------------------------------------------------------------


def test_evaluate_interp13a_monitors_cp_and_puzzle_modes() -> None:
    """Verify OOF CV recall, CP-loss reduction, regime separation, and Bonferroni monotonicity."""
    rng = np.random.default_rng(2026)
    n = 100
    is_blunder = np.zeros(n, dtype=bool)
    is_blunder[:20] = True  # 20% blunder rate

    fast_cp = np.where(is_blunder, 180.0, 10.0)
    esc_cp = np.where(is_blunder, 15.0, 10.0)
    fast_corr = ~is_blunder
    esc_corr = np.ones(n, dtype=bool)

    strong_signal = np.where(is_blunder, 10.0, 0.0) + rng.normal(0.0, 0.2, size=n)
    weak_signal = rng.normal(0.0, 1.0, size=n)
    dual_signal = np.where(is_blunder, 8.0, 0.0) + rng.normal(0.0, 0.5, size=n)

    out_cp = evaluate_interp13a_monitors(
        {
            "strong_single": strong_signal,
            "noise_single": weak_signal,
            "strong_dual": dual_signal,
        },
        is_error=is_blunder,
        composite_specs={"comp_strong_noise": ("strong_single", "noise_single")},
        information_regimes={"strong_dual": "dual_model_cross_scale"},
        fast_cp_losses=fast_cp,
        esc_cp_losses=esc_cp,
        fast_correct=fast_corr,
        esc_correct=esc_corr,
        target_budget=0.30,
        n_folds=5,
        n_random_seeds=20,
        n_permutations=1000,
        n_bootstrap=200,
        seed=42,
    )

    assert out_cp["n_monitors_tested"] == 4
    assert out_cp["primary_endpoint"] == "oof_cp_loss_vs_rand20"
    assert "strong_dual" in out_cp["rankings"]["dual_model_cross_scale"]
    assert "strong_dual" not in out_cp["rankings"]["single_model_latent"]

    m_strong = out_cp["monitors"]["strong_single"]
    assert m_strong["oof_cv"]["error_recall"] == pytest.approx(1.0)
    assert m_strong["auroc"]["point"] == pytest.approx(1.0)
    assert m_strong["oof_cv"]["cp_metrics"]["mean_cp_loss"] < out_cp["baseline_cp_loss"]
    assert m_strong["multiple_testing"]["bonferroni_p_one"] < 0.05

    # Check exact Bonferroni = min(1, M * raw) and raw <= holm <= bonferroni for every monitor
    for m_dict in out_cp["monitors"].values():
        mt = m_dict["multiple_testing"]
        assert np.isclose(mt["bonferroni_p_one"], min(1.0, 4 * mt["raw_p_one"]), atol=1e-12)
        assert np.isclose(mt["bonferroni_p_two"], min(1.0, 4 * mt["raw_p_two"]), atol=1e-12)
        assert mt["raw_p_one"] <= mt["holm_p_one"] + 1e-12
        assert mt["holm_p_one"] <= mt["bonferroni_p_one"] + 1e-12

    # Puzzle / accuracy-only mode (no CP losses), including an all-zero discrete-tie monitor
    out_puz = evaluate_interp13a_monitors(
        {
            "strong_single": strong_signal,
            "noise_single": weak_signal,
            "all_zero_tie": np.zeros(n, dtype=np.float64),
        },
        is_error=is_blunder,
        target_budget=0.30,
        n_folds=5,
        n_random_seeds=20,
        n_permutations=500,
        n_bootstrap=100,
        seed=42,
    )
    assert out_puz["primary_endpoint"] == "oof_error_recall_vs_rand20"
    assert out_puz["monitors"]["strong_single"]["oof_cv"]["cp_metrics"] is None
    assert out_puz["monitors"]["strong_single"]["oof_cv"]["error_recall"] == pytest.approx(1.0)
    assert out_puz["monitors"]["all_zero_tie"]["oof_cv"]["discrete_tie_overshoot"] is True
    assert out_puz["rankings"]["single_model_latent"][0] == "strong_single"


# ---------------------------------------------------------------------------
# Part 13A: Analytical Monitor-Recall Curve & Phase 5 Calibration
# ---------------------------------------------------------------------------


def test_analytical_monitor_recall_curve_identities_and_calibration() -> None:
    """Verify exact crossover identity r* = q_ref / q_cb, neutrality at p_esc, and monotonicity."""
    q_cb = 0.80
    q_ref = 0.60
    p_esc = 0.30
    r_star = q_ref / q_cb  # 0.75

    grid = [0.0, 0.20, p_esc, 0.5454545, r_star, 0.90, 1.0]
    curve = analytical_monitor_recall_curve(
        grid,
        p_esc=p_esc,
        plies_per_player=43.0,
        blunder_rate=0.025,
        rescue_q_cb=q_cb,
        rescue_q_ref=q_ref,
        use_discrete_survival=True,
    )
    assert np.isclose(curve["critical_recall_r_star"], r_star, atol=1e-12)
    assert curve["r_star_achievable_within_unit_interval"] is True

    # Identity 1: At r = p_esc, CB vs Equal-Budget Random has score = 0.5, Elo = 0.0
    row_rand_eq = curve["vs_equal_budget_random"][2]
    assert np.isclose(row_rand_eq["expected_score"], 0.5, atol=1e-12)
    assert np.isclose(row_rand_eq["elo_delta"], 0.0, atol=1e-12)

    # Identity 2: At r = r*, CB vs Always-Ref has score = 0.5, Elo = 0.0
    row_ref_eq = curve["vs_always_ref_search"][4]
    assert np.isclose(row_ref_eq["expected_score"], 0.5, atol=1e-12)
    assert np.isclose(row_ref_eq["elo_delta"], 0.0, atol=1e-12)

    # Strict monotonicity in recall r
    elos_rand = [row["elo_delta"] for row in curve["vs_equal_budget_random"]]
    elos_ref = [row["elo_delta"] for row in curve["vs_always_ref_search"]]
    assert all(b > a for a, b in zip(elos_rand[:-1], elos_rand[1:], strict=True))
    assert all(b > a for a, b in zip(elos_ref[:-1], elos_ref[1:], strict=True))

    # Continuous-time approximation agrees closely
    curve_cont = analytical_monitor_recall_curve(
        [r_star],
        p_esc=p_esc,
        plies_per_player=43.0,
        blunder_rate=0.025,
        rescue_q_cb=q_cb,
        rescue_q_ref=q_ref,
        use_discrete_survival=False,
    )
    assert np.isclose(curve_cont["vs_always_ref_search"][0]["elo_delta"], 0.0, atol=1e-12)

    # Calibration against Phase 5 1,200g H2H triad produces valid bounded physical parameters
    cal = calibrate_analytical_recall_model()
    cp = cal["calibrated_params"]
    assert 0.002 <= cp["b_eff_per_ply"] <= 0.20
    assert 0.05 <= cp["q_16_rescue"] <= cp["q_64_rescue"] <= 0.999
    assert np.isclose(
        cp["critical_recall_r_star"], cp["q_16_rescue"] / cp["q_64_rescue"], atol=1e-12
    )
    # M1 predicted positive, M3 predicted negative
    assert cal["phase5_triad_fit"]["M1_CB64_vs_Rand64"]["predicted_elo"] > 0.0
    assert cal["phase5_triad_fit"]["M3_CB64_vs_Always16"]["predicted_elo"] < 0.0


# ---------------------------------------------------------------------------
# Part 13B: WDL Calibration Metrics
# ---------------------------------------------------------------------------


def test_wdl_calibration_metrics_perfect_and_inverted() -> None:
    """Check exact Brier, ECE, MAE, and Spearman bounds on perfect vs inverted WDL."""
    sf_wdl = np.array(
        [
            [0.90, 0.08, 0.02],
            [0.50, 0.40, 0.10],
            [0.10, 0.80, 0.10],
            [0.05, 0.15, 0.80],
        ],
        dtype=np.float64,
    )
    sf_cp = np.array([400.0, 120.0, 0.0, -350.0], dtype=np.float64)

    # Perfect logits = log(sf_wdl) -> exact 0 error, Spearman = 1.0
    perfect_logits = np.log(sf_wdl)
    m_perf = compute_wdl_calibration_metrics(perfect_logits, sf_wdl, sf_cp, n_bins=10)
    assert np.isclose(m_perf["brier_wdl_3class"], 0.0, atol=1e-12)
    assert np.isclose(m_perf["brier_expected_score"], 0.0, atol=1e-12)
    assert np.isclose(m_perf["ece"], 0.0, atol=1e-12)
    assert np.isclose(m_perf["mae_expected_score"], 0.0, atol=1e-12)
    assert np.isclose(m_perf["spearman_r_wdl"], 1.0, atol=1e-12)
    assert np.isclose(m_perf["spearman_r_cp_clipped"], 1.0, atol=1e-12)
    assert sum(b["count"] for b in m_perf["calibration_bins"]) == 4

    # Worst-case deterministic inversion (N=3 so Spearman is well-defined and == -1.0)
    sf_extreme = np.array(
        [[1000.0, 0.0, 0.0], [500.0, 500.0, 0.0], [0.0, 0.0, 1000.0]], dtype=np.float64
    )
    bad_logits = np.array(
        [[-50.0, -50.0, 50.0], [-50.0, 50.0, -50.0], [50.0, -50.0, -50.0]], dtype=np.float64
    )
    m_bad = compute_wdl_calibration_metrics(
        bad_logits, sf_extreme, [500.0, 100.0, -500.0], n_bins=5
    )
    assert np.isclose(m_bad["per_position"]["brier_wdl_3class"][0], 2.0, atol=1e-12)
    assert np.isclose(m_bad["per_position"]["brier_expected_score"][0], 1.0, atol=1e-12)
    assert np.isclose(m_bad["spearman_r_wdl"], -1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Part 13B: Policy Breadth & Sharpness + Paired Comparison
# ---------------------------------------------------------------------------


def test_policy_breadth_and_sharpness_exact_and_illegal_masking() -> None:
    """Verify uniform entropy, single-legal edge case, illegal exclusion, and accepted masks."""
    # N = 3 boards, V = 6
    logits = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 99.0, 99.0],  # 4 legal moves uniform; moves 4,5 illegal decoys
            [10.0, 0.0, -1.0, -2.0, 99.0, -5.0],  # move 0 sharply best; move 4 illegal
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],  # only move 2 is legal
        ],
        dtype=np.float64,
    )
    legal_masks = np.array(
        [
            [True, True, True, True, False, False],
            [True, True, True, True, False, True],
            [False, False, True, False, False, False],
        ],
        dtype=bool,
    )
    targets = np.array([2, 1, 2], dtype=np.int64)
    accepted = np.zeros((3, 6), dtype=bool)
    accepted[1, 0] = True  # board 1 also accepts move 0 (e.g. alternate mate-in-1)
    sf_best = np.array([0, 0, -1], dtype=np.int64)  # board 2 has invalid SF idx

    res = compute_policy_breadth_and_sharpness(
        logits,
        legal_masks,
        targets,
        accepted_masks=accepted,
        sf_best_idx=sf_best,
        ks=(1, 3, 5),
    )
    pp = res["per_position"]

    # Board 0: uniform over 4 legal moves
    assert np.isclose(pp["entropy"][0], math.log(4.0), atol=1e-12)
    assert np.isclose(pp["norm_entropy"][0], 1.0, atol=1e-12)
    assert np.isclose(pp["eff_branching"][0], 4.0, atol=1e-12)
    assert np.isclose(pp["top1_prob"][0], 0.25, atol=1e-12)
    assert np.isclose(pp["top1_top2_margin"][0], 0.0, atol=1e-12)
    assert np.isclose(pp["top3_mass"][0], 0.75, atol=1e-12)
    assert np.isclose(pp["top5_mass"][0], 1.0, atol=1e-12)

    # Board 1: move 0 is top-1 AND in accepted_masks -> top1_hit_target == 1.0, top1_hit_sf == 1.0
    assert pp["top1_hit_target"][1] == 1.0
    assert pp["top1_hit_sf"][1] == 1.0
    assert pp["top1_prob"][1] > 0.999

    # Board 2: single legal move -> entropy=0, norm_entropy=0, top1_top2_margin=1
    assert np.isclose(pp["entropy"][2], 0.0, atol=1e-12)
    assert np.isclose(pp["norm_entropy"][2], 0.0, atol=1e-12)
    assert np.isclose(pp["top1_top2_margin"][2], 1.0, atol=1e-12)
    assert res["n_sf_valid"] == 2
    assert res["top1_recall_sf"] == pytest.approx(1.0)


def test_compare_models_paired_13b_and_cross_contrast_holm() -> None:
    """Verify paired permutation/bootstrap CIs and cross-contrast Holm-Bonferroni adjustment."""
    rng = np.random.default_rng(7)
    n = 60
    base = {
        "brier": rng.uniform(0.15, 0.25, size=n),
        "top3_hit": (rng.random(n) < 0.60).astype(np.float64),
    }
    better = {
        "brier": base["brier"] - 0.05,  # strictly lower Brier
        "top3_hit": np.ones(n, dtype=np.float64),  # strictly higher recall
    }

    c_same = compare_models_paired_13b(base, base, n_permutations=500, n_bootstrap=200, seed=1)
    assert c_same["metrics"]["brier"]["delta_a_minus_b"] == 0.0
    assert c_same["metrics"]["brier"]["p_two_sided"] == 1.0

    c_diff = compare_models_paired_13b(better, base, n_permutations=2000, n_bootstrap=500, seed=2)
    assert c_diff["metrics"]["brier"]["delta_a_minus_b"] == pytest.approx(-0.05)
    assert c_diff["metrics"]["brier"]["ci95_high"] < 0.0
    assert c_diff["metrics"]["brier"]["p_two_sided"] < 0.01

    adj = adjust_pairwise_contrasts_holm({"better_vs_base": c_diff, "same_vs_base": c_same})
    m_b = adj["better_vs_base"]["metrics"]["brier"]
    assert m_b["p_two_sided"] <= m_b["p_two_holm_across_contrasts"] + 1e-12
    assert m_b["p_two_holm_across_contrasts"] <= m_b["p_two_bonferroni_across_contrasts"] + 1e-12
    assert m_b["p_two_sided"] <= m_b["p_two_holm_all_tests"] + 1e-12
