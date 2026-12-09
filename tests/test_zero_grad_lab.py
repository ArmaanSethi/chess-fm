"""Deterministic CPU unit & integration tests for Phase 6 Zero-Grad Lab (ZG-1..ZG-4)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from chessfm.chess_transformer.config import get_config
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.chess_transformer.model import ChessTransformer
from chessfm.eval.puzzles import PuzzleRecord
from chessfm.interp import (
    DEFAULT_RIDGE_LAMBDA_GRID,
    apply_uncertainty_gated_blend,
    build_canonical_puzzle_plies,
    compute_aitken_acceleration,
    compute_gap_recovery_pct,
    compute_orthogonality_error,
    compute_platonic_disagreement_scores,
    compute_uncertainty_gate_signals,
    evaluate_alpha_phase_transition,
    evaluate_coda_readout_metrics,
    evaluate_coda_swap_matrix,
    extract_layer_states,
    extrapolate_loop_velocity,
    fit_calibration_gate_thresholds,
    fit_pure_uncentered_procrustes,
    linear_interpolate_states,
    paired_permutation_diff_pvalue,
    slerp_preserve_norm,
    spearman_rank_correlation,
    summarize_min_k_steering,
    tune_ridge_lambda_cv,
)


def _make_sample_puzzles() -> list[PuzzleRecord]:
    """Return 6 deterministic multi-category puzzles (White & Black, 1- and 2-ply)."""
    return [
        PuzzleRecord(
            puzzle_id="zg_mate1",
            rating=1050,
            fen="6k1/8/6K1/8/1Q6/8/8/R7 b - - 0 1",
            moves=("g8h8", "b4b8"),
        ),
        PuzzleRecord(
            puzzle_id="zg_mate2_black",
            rating=1450,
            fen="6k1/8/8/8/8/1q6/r7/5RK1 w - - 0 1",
            moves=("g1h1", "b3h3", "h1g1", "h3g2"),
        ),
        PuzzleRecord(
            puzzle_id="zg_promo",
            rating=1750,
            fen="7k/P7/8/8/8/8/8/6K1 b - - 0 1",
            moves=("h8g7", "a7a8q"),
        ),
        PuzzleRecord(
            puzzle_id="zg_check2",
            rating=2150,
            fen="4k3/8/8/8/8/8/3R4/4K3 b - - 0 1",
            moves=("e8f7", "d2f2", "f7e6", "f2e2"),
        ),
        PuzzleRecord(
            puzzle_id="zg_capture",
            rating=1300,
            fen="6k1/8/8/3p4/4P3/8/8/6K1 b - - 0 1",
            moves=("g8f7", "e4d5"),
        ),
        PuzzleRecord(
            puzzle_id="zg_quiet",
            rating=2550,
            fen="6k1/5ppp/8/8/8/8/5PPP/4R1K1 b - - 0 1",
            moves=("g8f8", "e1e3"),
        ),
    ]


# ---------------------------------------------------------------------------
# ZG-1: Platonic Mind-Meld (Linear Blend, SLERP, Uncertainty Gating)
# ---------------------------------------------------------------------------


def test_linear_interpolate_states_endpoints_midpoint_and_validation() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(size=(5, 8, 16)).astype(np.float32)
    target = rng.normal(size=(5, 8, 16)).astype(np.float32)

    out0 = linear_interpolate_states(base, target, 0.0)
    out1 = linear_interpolate_states(base, target, 1.0)
    out_mid = linear_interpolate_states(torch.from_numpy(base), target, 0.25, chunk_size=2)

    assert np.array_equal(out0, base)
    assert np.array_equal(out1, target)
    expected = (0.75 * base.astype(np.float64) + 0.25 * target.astype(np.float64)).astype(
        np.float32
    )
    assert np.allclose(out_mid, expected, atol=1e-6)
    assert out_mid.dtype == np.float32

    with pytest.raises(ValueError, match="finite"):
        linear_interpolate_states(base, target, float("nan"))
    with pytest.raises(ValueError, match="chunk_size"):
        linear_interpolate_states(base, target, 0.5, chunk_size=0)
    with pytest.raises(ValueError, match="Shape mismatch"):
        linear_interpolate_states(base, target[:, :4, :], 0.5)


def test_slerp_preserve_norm_general_collinear_antipodal_and_zero_norm() -> None:
    rng = np.random.default_rng(42)
    base = rng.normal(size=(6, 4, 12)).astype(np.float32)
    target = rng.normal(size=(6, 4, 12)).astype(np.float32)

    # Exact alpha=0 endpoint
    out0, err0 = slerp_preserve_norm(base, target, 0.0)
    assert err0 == 0.0
    assert np.array_equal(out0, base)

    # Exact alpha=1 preserves ||h_base||_2 while aligning direction with h_target
    out1, err1 = slerp_preserve_norm(base, target, 1.0, chunk_size=2)
    assert err1 < 1e-5
    base_norms = np.linalg.norm(base.astype(np.float64), axis=-1)
    out1_norms = np.linalg.norm(out1.astype(np.float64), axis=-1)
    assert np.allclose(out1_norms, base_norms, atol=1e-5)
    cos_to_target = np.sum(out1 * target, axis=-1) / (
        np.linalg.norm(out1, axis=-1) * np.linalg.norm(target, axis=-1)
    )
    assert np.allclose(cos_to_target, 1.0, atol=1e-5)

    # General midpoint geodesic angle check
    out_half, err_half = slerp_preserve_norm(base, target, 0.5, chunk_size=3)
    assert err_half < 1e-5
    u = base / np.linalg.norm(base, axis=-1, keepdims=True)
    v = target / np.linalg.norm(target, axis=-1, keepdims=True)
    w = out_half / np.linalg.norm(out_half, axis=-1, keepdims=True)
    theta_uv = np.arccos(np.clip(np.sum(u * v, axis=-1), -1.0, 1.0))
    theta_uw = np.arccos(np.clip(np.sum(u * w, axis=-1), -1.0, 1.0))
    assert np.allclose(theta_uw, 0.5 * theta_uv, atol=1e-4)

    # Edge cases: collinear positive, exact antipodal, zero-norm base, zero-norm target
    special_base = np.array(
        [
            [[3.0, 4.0, 0.0, 0.0]],  # norm = 5, collinear positive
            [[0.0, 6.0, 8.0, 0.0]],  # norm = 10, exact antipodal
            [[0.0, 0.0, 0.0, 0.0]],  # zero-norm base
            [[1.0, 2.0, 2.0, 0.0]],  # norm = 3, zero-norm target
        ],
        dtype=np.float32,
    )
    special_target = np.array(
        [
            [[6.0, 8.0, 1e-9, 0.0]],  # collinear positive (different norm)
            [[0.0, -3.0, -4.0, 0.0]],  # exact antipodal
            [[1.0, 1.0, 1.0, 1.0]],
            [[0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    sp_out, sp_err = slerp_preserve_norm(special_base, special_target, 0.5)
    assert np.all(np.isfinite(sp_out))
    assert sp_err < 1e-5
    # Antipodal at alpha=0.5 must preserve exact norm 10 and be orthogonal to base
    anti_vec = sp_out[1, 0].astype(np.float64)
    assert abs(np.linalg.norm(anti_vec) - 10.0) < 1e-4
    assert abs(np.dot(anti_vec, special_base[1, 0].astype(np.float64))) < 1e-4
    # Zero-norm base remains zero
    assert np.allclose(sp_out[2, 0], 0.0)
    # Zero-norm target keeps base vector
    assert np.allclose(sp_out[3, 0], special_base[3, 0], atol=1e-5)

    with pytest.raises(ValueError, match="finite"):
        slerp_preserve_norm(base, target, float("inf"))
    with pytest.raises(ValueError, match="chunk_size"):
        slerp_preserve_norm(base, target, 0.5, chunk_size=0)
    with pytest.raises(ValueError, match="strictly positive"):
        slerp_preserve_norm(base, target, 0.5, eps=0.0)
    with pytest.raises(ValueError, match="Shape mismatch"):
        slerp_preserve_norm(base, target[:2], 0.5)


def test_compute_uncertainty_gate_signals_and_calibration_thresholds() -> None:
    # 4 positions, 5 moves
    legal = np.array(
        [
            [True, True, False, False, False],
            [True, True, True, False, False],
            [True, False, False, True, False],
            [False, False, True, True, True],
        ],
        dtype=bool,
    )
    pol_r4 = np.array(
        [
            [0.0, 0.0, 10.0, 10.0, 10.0],  # legal tie (uniform over 2 moves)
            [5.0, 0.0, 0.0, 0.0, 0.0],  # legal argmax = 0
            [3.0, 0.0, 0.0, 1.0, 0.0],  # legal argmax = 0
            [0.0, 0.0, 1.0, 4.0, 0.0],  # legal argmax = 3
        ],
        dtype=np.float32,
    )
    pol_r8 = np.array(
        [
            [0.0, 0.0, -5.0, -5.0, -5.0],  # identical legal dist to r4 -> flip=0, JS=0, H=log(2)
            [0.0, 5.0, 0.0, 0.0, 0.0],  # flipped 0 -> 1
            [3.0, 0.0, 0.0, 1.0, 0.0],  # identical -> flip=0, JS=0
            [0.0, 0.0, 4.0, 1.0, 0.0],  # flipped 3 -> 2
        ],
        dtype=np.float32,
    )
    wdl_r1 = np.array(
        [
            [0.0, 0.0, 0.0],  # V = 0.5
            [10.0, 0.0, 0.0],  # V ~ 1.0
            [0.0, 10.0, 0.0],  # V ~ 0.5
            [0.0, 0.0, 10.0],  # V ~ 0.0
        ],
        dtype=np.float32,
    )
    wdl_r8 = np.array(
        [
            [0.0, 0.0, 0.0],  # swing = 0
            [0.0, 0.0, 10.0],  # swing ~ 1.0
            [10.0, 0.0, 0.0],  # swing ~ 0.5
            [0.0, 0.0, 10.0],  # swing = 0
        ],
        dtype=np.float32,
    )

    sigs = compute_uncertainty_gate_signals(pol_r4, pol_r8, wdl_r1, wdl_r8, legal)
    assert set(sigs.keys()) == {
        "value_swing_v8_v1",
        "policy_entropy_r8",
        "loop_flip_r4_r8",
        "policy_js_r4_r8",
    }
    assert np.allclose(sigs["loop_flip_r4_r8"], [0.0, 1.0, 0.0, 1.0])
    assert abs(sigs["policy_entropy_r8"][0] - math.log(2.0)) < 1e-6
    assert sigs["policy_js_r4_r8"][0] < 1e-12
    assert sigs["policy_js_r4_r8"][1] > 0.2
    assert sigs["value_swing_v8_v1"][0] < 1e-12
    assert sigs["value_swing_v8_v1"][1] > 0.99
    assert abs(sigs["value_swing_v8_v1"][2] - 0.5) < 1e-3

    # Calibration-only threshold fitting
    thresholds = fit_calibration_gate_thresholds(sigs, trigger_rates=(0.25, 0.5))
    assert "binary_flip" in thresholds["loop_flip_r4_r8"]
    assert abs(thresholds["loop_flip_r4_r8"]["binary_flip"]["calib_trigger_rate"] - 0.5) < 1e-12
    assert "p0.2" in thresholds["value_swing_v8_v1"] or "p0.3" in thresholds["value_swing_v8_v1"]
    assert thresholds["value_swing_v8_v1"]["p0.5"]["threshold"] is not None

    with pytest.raises(ValueError, match="share shape"):
        compute_uncertainty_gate_signals(pol_r4, pol_r8[:2], wdl_r1, wdl_r8, legal)
    with pytest.raises(ValueError, match="Row count mismatch"):
        compute_uncertainty_gate_signals(pol_r4, pol_r8, wdl_r1[:2], wdl_r8, legal)
    with pytest.raises(ValueError, match="non-empty"):
        fit_calibration_gate_thresholds({})
    with pytest.raises(ValueError, match="trigger_rate"):
        fit_calibration_gate_thresholds(sigs, trigger_rates=(1.0,))


def test_apply_uncertainty_gated_blend_beats_matched_rate_random_gating() -> None:
    puzzles = _make_sample_puzzles()
    bundle = build_canonical_puzzle_plies(puzzles)
    n_plies = bundle.num_plies
    vocab = bundle.legal_masks.shape[1]

    # Build logits where recipient solves puzzles 0..2 cleanly and fails 3..5,
    # while graft solves puzzles 3..5 cleanly and breaks 0..2.
    base_logits = np.full((n_plies, vocab), -5.0, dtype=np.float32)
    graft_logits = np.full((n_plies, vocab), -5.0, dtype=np.float32)
    eval_signal = np.zeros(n_plies, dtype=np.float64)

    for p_idx in range(bundle.num_puzzles):
        s, e = int(bundle.puzzle_ply_offsets[p_idx]), int(bundle.puzzle_ply_offsets[p_idx + 1])
        for row in range(s, e):
            exp_mv = int(bundle.expected_move_idx[row])
            legal_idxs = np.flatnonzero(bundle.legal_masks[row])
            wrong_mv = int(
                next(
                    i for i in legal_idxs if i != exp_mv and not bundle.checkmate_move_masks[row, i]
                )
            )
            if p_idx < 3:
                base_logits[row, exp_mv] = 8.0
                graft_logits[row, wrong_mv] = 8.0
                eval_signal[row] = 0.05
            else:
                base_logits[row, wrong_mv] = 8.0
                graft_logits[row, exp_mv] = 8.0
                eval_signal[row] = 0.95

    # Without bundle
    plain = apply_uncertainty_gated_blend(
        base_logits,
        graft_logits,
        eval_signal,
        threshold=0.5,
        calib_trigger_rate=0.40,
    )
    assert plain["n_triggered"] == int(np.sum(eval_signal >= 0.5))
    assert plain["rate_shift_pp"] == pytest.approx((plain["eval_trigger_rate"] - 0.40) * 100.0)

    # With bundle: gated blend solves 6/6 (100%), beating native (3/6 = 50%) and random gating (~50%)
    res = apply_uncertainty_gated_blend(
        base_logits,
        graft_logits,
        eval_signal,
        threshold=0.5,
        calib_trigger_rate=0.50,
        bundle=bundle,
        random_seeds=10,
        n_permutations=2000,
    )
    assert res["gated_acc_full"]["rate"] == pytest.approx(1.0)
    assert res["contingency_vs_recipient"]["n_recovered"] == 3
    assert res["contingency_vs_recipient"]["n_regressed"] == 0
    rand_blk = res["matched_rate_random_gating"]
    assert rand_blk["delta_vs_random_pp"] > 20.0
    assert rand_blk["paired_permutation_vs_random"]["mean_diff"] > 0.2
    assert rand_blk["paired_permutation_vs_random"]["p_one_sided_greater"] < 0.05

    with pytest.raises(ValueError, match="share shape"):
        apply_uncertainty_gated_blend(base_logits, graft_logits[:2], eval_signal, threshold=0.5)
    with pytest.raises(ValueError, match="length"):
        apply_uncertainty_gated_blend(base_logits, graft_logits, eval_signal[:2], threshold=0.5)
    with pytest.raises(ValueError, match="finite"):
        apply_uncertainty_gated_blend(
            base_logits, graft_logits, eval_signal, threshold=float("nan")
        )
    with pytest.raises(ValueError, match="random_seeds"):
        apply_uncertainty_gated_blend(
            base_logits, graft_logits, eval_signal, threshold=0.5, bundle=bundle, random_seeds=0
        )


# ---------------------------------------------------------------------------
# ZG-2: Latent Time-Travel (Pure Procrustes, Ridge CV, Velocity, Aitken, Gap)
# ---------------------------------------------------------------------------


def test_fit_pure_uncentered_procrustes_exact_and_semi_orthogonal() -> None:
    rng = np.random.default_rng(101)
    # Square exact orthogonal recovery (with non-zero mean to prove uncentered behavior)
    x_src = rng.normal(loc=2.5, scale=1.5, size=(6, 16, 20))
    q, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    x_dst = x_src @ q

    res = fit_pure_uncentered_procrustes(x_src, x_dst)
    assert res["orthogonality_error"] < 1e-12
    assert compute_orthogonality_error(res["rotation"]) < 1e-12
    assert np.allclose(res["rotation"], q, atol=1e-10)
    assert res["fit_r2"] > 0.999999
    assert res["fit_cosine"] > 0.999999

    # Rectangular down-projection (24 -> 12) and up-projection (12 -> 24)
    a_wide = rng.normal(size=(128, 24))
    b_narrow = rng.normal(size=(128, 12))
    res_down = fit_pure_uncentered_procrustes(a_wide, b_narrow)
    assert res_down["rotation"].shape == (24, 12)
    assert res_down["orthogonality_error"] < 1e-12

    res_up = fit_pure_uncentered_procrustes(torch.from_numpy(b_narrow), a_wide)
    assert res_up["rotation"].shape == (12, 24)
    assert res_up["orthogonality_error"] < 1e-12

    with pytest.raises(ValueError, match="Token count mismatch"):
        fit_pure_uncentered_procrustes(a_wide[:10], b_narrow)
    with pytest.raises(ValueError, match=">= 2D"):
        fit_pure_uncentered_procrustes(np.ones(5), np.ones(5))


def test_tune_ridge_lambda_cv_calib_only_and_regularization_selection() -> None:
    rng = np.random.default_rng(2026)
    # Case 1: Clean linear map -> prefers smallest lambda
    x_clean = rng.normal(size=(25, 4, 8))
    w_true = rng.normal(size=(8, 8))
    y_clean = x_clean @ w_true + 1.5
    cv_clean = tune_ridge_lambda_cv(x_clean, y_clean, lambdas=(0.0, 1e-2, 10.0, 1000.0))
    assert cv_clean["best_lambda"] == 0.0
    assert cv_clean["n_calib_train"] + cv_clean["n_calib_val"] == 25
    assert cv_clean["transform"].fit_r2 > 0.99999

    # Case 2: Noisy nearly-collinear inputs -> selects positive regularization > 1e-3
    base_dir = rng.normal(size=(30, 4, 2))
    proj = rng.normal(size=(2, 12))
    x_noisy = base_dir @ proj + 1e-2 * rng.normal(size=(30, 4, 12))
    y_noisy = base_dir @ rng.normal(size=(2, 12)) + 1.0 * rng.normal(size=(30, 4, 12))
    cv_noisy = tune_ridge_lambda_cv(x_noisy, y_noisy, lambdas=DEFAULT_RIDGE_LAMBDA_GRID)
    assert cv_noisy["best_lambda"] > 1e-3
    assert len(cv_noisy["lambda_sweep"]) == len(DEFAULT_RIDGE_LAMBDA_GRID)

    with pytest.raises(ValueError, match="at least 5"):
        tune_ridge_lambda_cv(x_clean[:3], y_clean[:3])
    with pytest.raises(ValueError, match="val_fraction"):
        tune_ridge_lambda_cv(x_clean, y_clean, val_fraction=1.0)
    with pytest.raises(ValueError, match="non-empty"):
        tune_ridge_lambda_cv(x_clean, y_clean, lambdas=())
    with pytest.raises(ValueError, match="finite and >= 0"):
        tune_ridge_lambda_cv(x_clean, y_clean, lambdas=(-1.0,))


def test_extrapolate_loop_velocity_and_gap_recovery_sign_flip_guard() -> None:
    h_prev = np.array([[[1.0, 2.0]]], dtype=np.float32)
    h_curr = np.array([[[3.0, 6.0]]], dtype=np.float32)
    ext = extrapolate_loop_velocity(torch.from_numpy(h_prev), h_curr, beta=1.5)
    assert np.allclose(ext, [[[6.0, 12.0]]])
    assert ext.dtype == np.float32

    with pytest.raises(ValueError, match="finite"):
        extrapolate_loop_velocity(h_prev, h_curr, beta=float("nan"))
    with pytest.raises(ValueError, match="Shape mismatch"):
        extrapolate_loop_velocity(h_prev, np.ones((2, 1, 2)), beta=1.0)

    # Gap recovery guard: positive gap works cleanly
    assert compute_gap_recovery_pct(0.50, 0.25, 0.75) == pytest.approx(50.0)
    assert compute_gap_recovery_pct(0.00, 0.25, 0.75) == pytest.approx(-50.0)
    # Negative gap (e.g. ZG-2 r6=74.70% > r8=74.40%, Haar=1.60%) MUST return None, NEVER +24,366%!
    assert compute_gap_recovery_pct(0.016, 0.747, 0.744) is None
    # Zero gap returns None
    assert compute_gap_recovery_pct(0.50, 0.70, 0.70) is None
    # Non-finite returns None
    assert compute_gap_recovery_pct(float("nan"), 0.2, 0.8) is None
    with pytest.raises(ValueError, match="min_positive_gap"):
        compute_gap_recovery_pct(0.5, 0.2, 0.8, min_positive_gap=-1.0)


def test_compute_aitken_acceleration_exact_fixed_point_and_zero_denom_stability() -> None:
    # Exact geometric contraction h_k = h_star + (0.5^k) * v -> Aitken recovers h_star exactly!
    rng = np.random.default_rng(13)
    h_star = rng.normal(loc=1.0, scale=2.0, size=(4, 8, 10))
    v = rng.normal(scale=3.0, size=(4, 8, 10))
    h0 = (h_star + v).astype(np.float32)
    h1 = (h_star + 0.5 * v).astype(np.float32)
    h2 = (h_star + 0.25 * v).astype(np.float32)

    out = compute_aitken_acceleration(h0, h1, h2, chunk_size=2)
    assert set(out.keys()) == {
        "aitken_elementwise_raw",
        "aitken_elementwise_clamped",
        "aitken_vector_mpe",
        "aitken_vector_mpe_clamped",
    }
    elem_raw, diag_raw = out["aitken_elementwise_raw"]
    vec_raw, diag_vec = out["aitken_vector_mpe"]
    vec_clamped, _ = out["aitken_vector_mpe_clamped"]

    assert np.allclose(elem_raw, h_star, atol=1e-4)
    assert np.allclose(vec_raw, h_star, atol=1e-4)
    assert np.allclose(vec_clamped, h_star, atol=1e-4)
    assert diag_raw["frac_valid_denom"] > 0.99
    assert abs(diag_vec["mean_gamma"] - 1.0) < 1e-4

    # Zero-denominator constant sequence must stay 100% finite and return h2 unchanged
    const = np.ones((3, 4, 6), dtype=np.float32) * 2.5
    out_const = compute_aitken_acceleration(const, const, const)
    for key, (arr, _) in out_const.items():
        assert np.all(np.isfinite(arr)), f"{key} produced non-finite values on constant input"
        assert np.allclose(arr, const)
    assert out_const["aitken_elementwise_raw"][1]["frac_valid_denom"] == 0.0

    # Clamping bounds check when dd is tiny relative to d2
    tiny_dd_0 = np.zeros((1, 1, 2), dtype=np.float32)
    tiny_dd_1 = np.ones((1, 1, 2), dtype=np.float32)
    tiny_dd_2 = np.full((1, 1, 2), 2.0001, dtype=np.float32)
    out_spike = compute_aitken_acceleration(tiny_dd_0, tiny_dd_1, tiny_dd_2, elem_cap_mult=2.0)
    raw_delta = np.max(np.abs(out_spike["aitken_elementwise_raw"][0] - tiny_dd_2))
    clamped_delta = np.max(np.abs(out_spike["aitken_elementwise_clamped"][0] - tiny_dd_2))
    assert raw_delta > 100.0
    assert clamped_delta <= 2.0 * 1.0002 + 1e-3

    with pytest.raises(ValueError, match="eps"):
        compute_aitken_acceleration(const, const, const, eps=0.0)
    with pytest.raises(ValueError, match="elem_cap_mult"):
        compute_aitken_acceleration(const, const, const, elem_cap_mult=-1.0)
    with pytest.raises(ValueError, match="vec_gamma_range"):
        compute_aitken_acceleration(const, const, const, vec_gamma_range=(5.0, 1.0))
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_aitken_acceleration(const, const[:1], const)


# ---------------------------------------------------------------------------
# ZG-3: Min-k Surgical Steering (Disagreement, Paired Perm, Phase, Summary)
# ---------------------------------------------------------------------------


def test_platonic_disagreement_and_paired_permutation_exact_and_mc() -> None:
    mapped = np.zeros((2, 4, 3), dtype=np.float32)
    recip = np.zeros((2, 4, 3), dtype=np.float32)
    mapped[0, 1] = [3.0, 4.0, 0.0]
    recip[1, 2] = [0.0, 0.0, 2.5]

    scores = compute_platonic_disagreement_scores(torch.from_numpy(mapped), recip)
    assert scores.shape == (2, 4)
    assert scores[0, 1] == pytest.approx(5.0)
    assert scores[1, 2] == pytest.approx(2.5)
    assert scores[0, 0] == pytest.approx(0.0)

    with pytest.raises(ValueError, match="shape \\(B, S, D\\)"):
        compute_platonic_disagreement_scores(np.ones((4, 3)), np.ones((4, 3)))

    # Exact paired permutation (n_nonzero = 10 <= 14 -> 2^10 = 1024 exact enumerations)
    a10 = np.ones(12, dtype=np.float64)
    b10 = np.array([1.0, 1.0] + [0.0] * 10, dtype=np.float64)
    res_exact = paired_permutation_diff_pvalue(a10, b10)
    assert res_exact["exact"] is True
    assert res_exact["n_nonzero"] == 10
    assert res_exact["n_permutations"] == 1024
    assert res_exact["p_one_sided_greater"] == pytest.approx(1.0 / 1024.0)
    assert res_exact["p_two_sided"] == pytest.approx(2.0 / 1024.0)

    # Identical arrays -> n_nonzero = 0, p = 1.0
    res_zero = paired_permutation_diff_pvalue(a10, a10)
    assert res_zero["n_nonzero"] == 0
    assert res_zero["p_two_sided"] == 1.0

    # Monte Carlo path (n_nonzero = 40 > 14)
    rng = np.random.default_rng(55)
    a40 = rng.normal(loc=0.6, scale=0.4, size=40)
    b40 = np.zeros(40)
    res_mc1 = paired_permutation_diff_pvalue(a40, b40, n_permutations=3000, seed=99)
    res_mc2 = paired_permutation_diff_pvalue(a40, b40, n_permutations=3000, seed=99)
    assert res_mc1["exact"] is False
    assert res_mc1 == res_mc2
    assert res_mc1["p_two_sided"] < 0.005

    with pytest.raises(ValueError, match="Length mismatch"):
        paired_permutation_diff_pvalue([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="n_permutations"):
        paired_permutation_diff_pvalue([1.0], [0.0], n_permutations=0)


def test_evaluate_alpha_phase_transition_monotonic_and_nonmonotonic() -> None:
    # Monotonic phase transition across 4 puzzles
    mono_full = {
        0.0: [False, False, False, False],
        0.2: [True, False, False, False],
        0.5: [True, True, True, False],
        1.0: [True, True, True, True],
    }
    mono_ply1 = {
        0.0: [False, False, False, False],
        0.2: [True, True, False, False],
        0.5: [True, True, True, True],
        1.0: [True, True, True, True],
    }
    probs = {
        0.0: [0.1, 0.1, 0.1, 0.1],
        0.2: [0.4, 0.2, 0.2, 0.2],
        0.5: [0.8, 0.7, 0.6, 0.3],
        1.0: [0.95] * 4,
    }

    res = evaluate_alpha_phase_transition(
        mono_full, solved_ply1_by_alpha=mono_ply1, expected_prob_by_alpha=probs
    )
    pts = res["phase_transition_summary"]
    assert pts["is_monotonic_nondecreasing_full"] is True
    assert pts["max_single_step_drop_pp"] == 0.0
    assert pts["n_ever_solved_full"] == 4
    # alpha* = [0.2, 0.5, 0.5, 1.0] -> mean=0.55, median=0.5
    assert pts["mean_alpha_star_full"] == pytest.approx(0.55)
    assert pts["median_alpha_star_full"] == pytest.approx(0.50)
    assert pts["steepest_alpha_interval"] == [0.2, 0.5]
    assert pts["steepest_step_gain_pp"] == pytest.approx(50.0)
    assert pts["total_gain_pp"] == pytest.approx(100.0)

    # Non-monotonic drop detection
    nonmono = {
        0.0: [False, False, False, False],
        0.5: [True, True, True, False],
        1.0: [True, False, False, False],
    }
    res_nm = evaluate_alpha_phase_transition(nonmono)
    pts_nm = res_nm["phase_transition_summary"]
    assert pts_nm["is_monotonic_nondecreasing_full"] is False
    assert pts_nm["max_single_step_drop_pp"] == pytest.approx(50.0)
    assert len(pts_nm["non_monotonic_steps"]) == 1

    with pytest.raises(ValueError, match="non-empty"):
        evaluate_alpha_phase_transition({})


def test_summarize_min_k_steering_multiseed_paired_and_info_regime() -> None:
    # 20 puzzles: 10 native pass, 10 native fail (all solved by donor & all64)
    native = np.array([True] * 10 + [False] * 10)
    donor = np.ones(20, dtype=bool)
    all64 = np.ones(20, dtype=bool)

    # Selector recovers 9/10 at k=4 and 10/10 at k=8 with 0 collateral damage
    sel_by_k = {
        4: np.array([True] * 10 + [True] * 9 + [False]),
        8: np.ones(20, dtype=bool),
    }
    # 5 random seeds each recover only 1-2/10
    rand_by_k = {
        4: [np.array([True] * 10 + [i == s for i in range(10)]) for s in range(5)],
        8: [
            np.array([True] * 10 + [(i in (s, (s + 1) % 10)) for i in range(10)]) for s in range(5)
        ],
    }
    bot_by_k = {
        4: np.array([True] * 10 + [False] * 10),
        8: np.array([True] * 10 + [True] + [False] * 9),
    }

    summary = summarize_min_k_steering(
        native,
        donor,
        all64,
        sel_by_k,
        rand_by_k,
        bottom_k_solved_by_k=bot_by_k,
        selector_info_regime="donor_free",
        n_permutations=2000,
    )
    assert summary["selector_info_regime"] == "donor_free"
    assert summary["n_native_fail"] == 10
    k4 = summary["by_k"]["k4"]
    assert k4["selector_contingency"]["n_recovered"] == 9
    assert k4["vs_random_k"]["n_seeds"] == 5
    assert k4["vs_random_k"]["paired_permutation_on_native_fail"]["p_two_sided_holm"] < 0.01
    assert k4["vs_random_k"]["median_p_two_sided_holm_on_native_fail"] < 0.05
    assert k4["vs_bottom_k_on_native_fail"]["p_two_sided_holm"] < 0.01

    # Also test donor_informed tag & edge case where native_fail is empty
    all_pass = np.ones(6, dtype=bool)
    sum_pass = summarize_min_k_steering(
        all_pass,
        all_pass,
        all_pass,
        {4: all_pass},
        {4: [all_pass, all_pass]},
        selector_info_regime="donor_informed",
    )
    assert sum_pass["selector_info_regime"] == "donor_informed"
    assert (
        sum_pass["by_k"]["k4"]["vs_random_k"]["paired_permutation_on_native_fail"]["p_two_sided"]
        == 1.0
    )

    with pytest.raises(ValueError, match="selector_info_regime"):
        summarize_min_k_steering(
            native, donor, all64, sel_by_k, rand_by_k, selector_info_regime="unknown"
        )


# ---------------------------------------------------------------------------
# ZG-4: 3x3 Coda Swap (Readout Metrics + Regime-Safe Swap Matrix)
# ---------------------------------------------------------------------------


def test_evaluate_coda_readout_metrics_tie_averaged_spearman_and_raw_legality() -> None:
    puzzles = _make_sample_puzzles()
    bundle = build_canonical_puzzle_plies(puzzles)
    n_plies = bundle.num_plies
    vocab = bundle.legal_masks.shape[1]

    # Construct policy logits with an ILLEGAL argmax on every ply (raw legality = 0.0),
    # while the highest LEGAL move is always the exact expected move (masked acc = 1.0).
    pol_graft = np.full((n_plies, vocab), -10.0, dtype=np.float32)
    pol_nat = np.full((n_plies, vocab), -10.0, dtype=np.float32)
    for row in range(n_plies):
        exp_mv = int(bundle.expected_move_idx[row])
        illegal_mv = int(np.flatnonzero(~bundle.legal_masks[row])[0])
        pol_graft[row, illegal_mv] = 20.0  # raw argmax is ILLEGAL!
        pol_graft[row, exp_mv] = 5.0  # legal-masked argmax is EXACT!
        pol_nat[row, exp_mv] = 5.0

    # Construct WDL logits with deliberate ties to verify tie-averaged Spearman
    wdl_b = np.array(
        [
            [5.0, 0.0, -5.0],
            [5.0, 0.0, -5.0],  # exact tie with row 0
            [0.0, 5.0, 0.0],
            [0.0, 5.0, 0.0],  # exact tie with row 2
            [-5.0, 0.0, 5.0],
            [-5.0, 0.0, 5.0],  # exact tie with row 4
            [2.0, 1.0, -1.0],
            [-1.0, 1.0, 2.0],
        ],
        dtype=np.float32,
    )
    assert wdl_b.shape[0] == n_plies
    # Reversed tie blocks with slight perturbation inside one tie group
    wdl_g = wdl_b.copy()
    wdl_g[1, 0] = 4.9  # breaks one tie slightly

    metrics, solved_full = evaluate_coda_readout_metrics(
        pol_graft,
        wdl_g,
        bundle=bundle,
        native_pol_recipient=pol_nat,
        native_wdl_recipient=wdl_b,
        native_pol_donor=pol_nat,
        native_wdl_donor=wdl_b,
        ratings=[p.rating for p in puzzles],
    )
    assert bool(np.all(solved_full))
    assert metrics["puzzle_top1_acc_full"]["rate"] == pytest.approx(1.0)
    assert metrics["raw_legal_move_rate"]["rate"] == pytest.approx(0.0)
    assert metrics["policy_top1_agree_vs_native_B"] == pytest.approx(1.0)
    assert metrics["puzzle_elo"] is not None

    # Exact parity against tie-averaged spearman_rank_correlation
    probs_g = torch.softmax(torch.from_numpy(wdl_g.astype(np.float64)), dim=-1).numpy()
    probs_b = torch.softmax(torch.from_numpy(wdl_b.astype(np.float64)), dim=-1).numpy()
    ev_g = probs_g[:, 0] + 0.5 * probs_g[:, 1]
    ev_b = probs_b[:, 0] + 0.5 * probs_b[:, 1]
    expected_rho, expected_p = spearman_rank_correlation(ev_g, ev_b)
    assert metrics["wdl_ev_spearman_r_vs_native_B"] == pytest.approx(expected_rho, abs=1e-12)
    assert metrics["wdl_ev_spearman_p_vs_native_B"] == pytest.approx(expected_p, abs=1e-12)


def test_evaluate_coda_swap_matrix_dense_ouro_and_huginn_regimes() -> None:
    torch.manual_seed(123)
    puzzles = _make_sample_puzzles()
    bundle = build_canonical_puzzle_plies(puzzles)

    # 3 distinct tiny models: Dense (final layer = 0 blocks left), Ouro Looped, Huginn-Dory Looped
    dense_cfg = get_config("tiny_test")
    ouro_cfg = get_config("loop_tiny_test", loop_regime="ouro_halt")
    huginn_cfg = get_config("loop_tiny_test", loop_regime="huginn_dory")

    models = {
        "dense_final": ChessTransformer(dense_cfg),
        "loop_ouro": LoopChessTransformer(ouro_cfg),
        "loop_huginn": LoopChessTransformer(huginn_cfg),
    }
    n_dense_layers = len(models["dense_final"].blocks)
    taps = {
        "dense_final": f"L{n_dense_layers}",  # 0 blocks remaining
        "loop_ouro": "r2",  # mid-loop -> runs loops 2..3 + coda via forward_from_graft
        "loop_huginn": "r2",  # tests huginn_dory prelude re-injection compatibility!
    }
    total_loops = {
        "loop_ouro": ouro_cfg.default_loops,
        "loop_huginn": huginn_cfg.default_loops,
    }

    # Extract states on synthetic calib boards and puzzle eval boards
    calib_planes = bundle.board_planes[:6].copy()
    eval_planes = bundle.board_planes
    calib_states = {}
    eval_states = {}
    for name, model in models.items():
        cal_dict = extract_layer_states(
            model, calib_planes, tap_points=[taps[name]], device="cpu", batch_size=4
        )
        ev_dict = extract_layer_states(
            model, eval_planes, tap_points=[taps[name]], device="cpu", batch_size=4
        )
        calib_states[name] = cal_dict[taps[name]]
        eval_states[name] = ev_dict[taps[name]]

    res = evaluate_coda_swap_matrix(
        models=models,
        taps=taps,
        calib_states=calib_states,
        eval_states=eval_states,
        bundle=bundle,
        total_loops_by_model=total_loops,
        haar_seeds=(0, 1, 2),
        device="cpu",
        batch_size=4,
        n_permutations=500,
    )

    assert res["model_order"] == ["dense_final", "loop_ouro", "loop_huginn"]
    assert res["n_off_diagonal_pairs"] == 6
    assert res["max_orthogonality_error"] < 1e-11

    # Verify architectural block-count metadata precision
    assert res["block_metadata"]["dense_final"]["total_remaining_transformer_blocks"] == 0
    assert res["block_metadata"]["loop_ouro"]["total_remaining_transformer_blocks"] > 0
    assert (
        res["block_metadata"]["loop_huginn"]["remaining_core_loops"] == ouro_cfg.default_loops - 2
    )

    # Diagonal self-graft parity
    for name in res["model_order"]:
        diag = res["cells"][name][name]
        assert diag["is_diagonal"] is True
        assert diag["self_procrustes_max_policy_abs_diff"] < 1e-3
        assert diag["self_procrustes_max_wdl_abs_diff"] < 1e-3
        assert diag["n_changed_vs_native"] == 0

    # Off-diagonal cells have Plato's Key, multi-seed Haar with raw legality, Unrotated, and Holm
    for a_name in res["model_order"]:
        for b_name in res["model_order"]:
            if a_name == b_name:
                continue
            cell = res["cells"][a_name][b_name]
            assert cell["is_diagonal"] is False
            assert "raw_legal_move_rate" in cell["platos_key"]
            assert "wdl_ev_spearman_r_vs_native_B" in cell["platos_key"]
            haar_blk = cell["haar_random_multiseed"]
            assert haar_blk["seeds"] == [0, 1, 2]
            assert "raw_legal_move_rate_mean" in haar_blk
            assert "pk_vs_haar_median_p_two_sided_holm" in haar_blk
            assert "p_two_sided_holm" in haar_blk["pk_vs_haar_paired_permutation"]
            assert "unrotated_identity" in cell

    with pytest.raises(ValueError, match="non-empty"):
        evaluate_coda_swap_matrix({}, {}, {}, {}, bundle)
    with pytest.raises(ValueError, match="haar_seeds"):
        evaluate_coda_swap_matrix(models, taps, calib_states, eval_states, bundle, haar_seeds=())
