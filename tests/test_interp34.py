"""Unit tests for INTERP #34: The Half-Life of a Transplanted Thought."""

from __future__ import annotations

import math

import numpy as np
import pytest

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp32 import sf_cp_to_win_prob
from chessfm.interp.interp34 import (
    DEFAULT_ALPHA,
    DEFAULT_R_GRAFTS,
    DEFAULT_TOTAL_LOOPS,
    build_compact_interp34_summary,
    compute_legal_policy_kl,
    evaluate_depth_sweep,
    fit_exponential_decay,
    summarize_decay_trajectory,
)
from chessfm.interp.latent_safety import sanitize_for_json


def test_compute_legal_policy_kl_exact_and_errors() -> None:
    # Identical logits -> KL = 0
    logits_p = np.array([[2.0, 0.0, 100.0], [1.0, 1.0, -50.0]], dtype=np.float64)
    logits_q = np.array([[2.0, 0.0, -100.0], [1.0, 1.0, 50.0]], dtype=np.float64)
    # Mask excludes index 2 (illegal move) so huge logit diff at idx 2 is ignored
    masks = [[0, 1], [0, 1]]
    kl_zero = compute_legal_policy_kl(logits_p, logits_q, masks)
    np.testing.assert_allclose(kl_zero, np.array([0.0, 0.0]), atol=1e-12)

    # Known analytical KL: p = [0.5, 0.5], q = softmax([log(3), 0]) = [0.75, 0.25]
    # KL(p || q) = 0.5 * ln(0.5/0.75) + 0.5 * ln(0.5/0.25) = 0.5 * ln(4/3)
    lp2 = np.array([[0.0, 0.0]], dtype=np.float64)
    lq2 = np.array([[math.log(3.0), 0.0]], dtype=np.float64)
    kl2 = compute_legal_policy_kl(lp2, lq2, [[0, 1]])
    assert kl2[0] == pytest.approx(0.5 * math.log(4.0 / 3.0), rel=1e-10)

    with pytest.raises(ValueError, match="2D"):
        compute_legal_policy_kl(np.zeros((2, 3)), np.zeros((2, 2)), masks)
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_legal_policy_kl(logits_p, logits_q, [[0, 1]])
    with pytest.raises(ValueError, match="Empty legal move"):
        compute_legal_policy_kl(logits_p, logits_q, [[], [0, 1]])


def test_fit_exponential_decay_exact_recovery_and_non_decay() -> None:
    tau_true = 4.0
    k = np.arange(0, 11)
    y = np.exp(-k / tau_true)
    fit = fit_exponential_decay(k, y)
    assert fit["decay_detected"] is True
    assert fit["tau_loops"] == pytest.approx(tau_true, rel=1e-5)
    assert fit["tau_half_loops"] == pytest.approx(tau_true * math.log(2.0), rel=1e-5)
    assert fit["r2"] == pytest.approx(1.0, abs=1e-9)
    assert fit["crossed_half_within_window"] is True
    assert fit["empirical_half_life_loops"] is not None
    assert abs(fit["empirical_half_life_loops"] - tau_true * math.log(2.0)) < 0.05

    # Non-decaying constant signal -> lambda == 0, tau_loops is None
    fit_flat = fit_exponential_decay(k, np.ones_like(k, dtype=np.float64))
    assert fit_flat["decay_detected"] is False
    assert fit_flat["tau_loops"] is None
    assert fit_flat["tau_half_loops"] is None
    assert fit_flat["crossed_half_within_window"] is False

    with pytest.raises(ValueError, match="len >= 2"):
        fit_exponential_decay([0], [1.0])


def test_summarize_decay_trajectory() -> None:
    r_graft = 4
    total_loops = 12
    n_pos = 20
    per_rel: dict[int, np.ndarray] = {}
    per_abs: dict[int, np.ndarray] = {}
    per_kl: dict[int, np.ndarray] = {}
    agree_nat: dict[int, float] = {}
    agree_den: dict[int, float] = {}
    for r in range(r_graft, total_loops + 1):
        k = r - r_graft
        per_rel[r] = np.full(n_pos, math.exp(-k / 3.5), dtype=np.float64)
        per_abs[r] = 10.0 * per_rel[r]
        per_kl[r] = np.full(n_pos, 0.8 * math.exp(-k / 2.5), dtype=np.float64)
        agree_nat[r] = 0.5 + 0.05 * k
        agree_den[r] = 0.8 - 0.04 * k

    res = summarize_decay_trajectory(
        r_graft=r_graft,
        total_loops=total_loops,
        per_loop_rel_norms=per_rel,
        per_loop_abs_norms=per_abs,
        per_loop_policy_kl=per_kl,
        per_loop_agree_native=agree_nat,
        per_loop_agree_dense=agree_den,
    )
    assert res["r_graft"] == 4
    assert res["k_max"] == 8
    assert len(res["trajectory"]) == 9
    assert res["latent_norm_decay"]["tau_loops"] == pytest.approx(3.5, rel=1e-4)
    assert res["policy_kl_decay"]["tau_loops"] == pytest.approx(2.5, rel=1e-4)
    assert res["trajectory"][0]["top1_agreement_with_native_at_r"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="at least 2 loops"):
        summarize_decay_trajectory(
            r_graft=12,
            total_loops=12,
            per_loop_rel_norms={12: np.ones(5)},
            per_loop_abs_norms={12: np.ones(5)},
            per_loop_policy_kl={12: np.ones(5)},
        )


def test_evaluate_depth_sweep_and_compact_summary() -> None:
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

    def _arm(acpl_val: float, move: str, noise: float = 0.02) -> dict[str, object]:
        rng = np.random.default_rng(int(acpl_val * 10) + 7)
        cp = np.clip(np.full(n, acpl_val) + rng.normal(0.0, 2.0, size=n), 0.0, 1000.0)
        w = np.clip(target + rng.normal(0.0, noise, size=n), 0.01, 0.99)
        h = np.clip(target + rng.normal(0.0, noise, size=n), 0.01, 0.99)
        return {
            "top1_cp_loss": cp,
            "top1_moves_uci": [move] * n,
            "wdl_expected": w,
            "hl_expected": h,
        }

    donor_arm = _arm(36.0, "e2e4")
    native_pln = _arm(47.0, "d2d4")
    # Simulate Continuation-Loop Wash-Out Law: deeper r_graft (smaller k_rem) -> better ACPL
    acpl_by_r = {2: 46.0, 4: 43.0, 6: 41.0, 8: 38.5, 10: 37.5, 12: 39.0}
    depth_arms = {r: _arm(acpl_by_r[r], "e2e4") for r in DEFAULT_R_GRAFTS}
    depth_aligns = {
        r: {
            "procrustes": {
                "ortho_err": 1e-14,
                "heldout_r2": 0.5 + 0.02 * r,
                "heldout_cosine": 0.8 + 0.01 * r,
            }
        }
        for r in DEFAULT_R_GRAFTS
    }
    haar_arms = {
        101: _arm(95.0, "a2a3", noise=0.12),
        202: _arm(105.0, "h2h3", noise=0.12),
        303: _arm(100.0, "b2b3", noise=0.12),
    }

    res = evaluate_depth_sweep(
        positions=positions,
        donor_arm=donor_arm,
        native_pln_arm=native_pln,
        depth_arms=depth_arms,
        depth_alignments=depth_aligns,
        haar_at_best_r_arms=haar_arms,
        total_loops=DEFAULT_TOTAL_LOOPS,
        alpha=DEFAULT_ALPHA,
        n_boot=100,
        n_perm=200,
        seed=34,
    )
    assert res["best_r_graft"]["r_graft"] == 10
    assert res["best_r_graft"]["k_rem"] == 2
    assert res["best_r_graft"]["rescued_ge_65pct"] is True
    assert res["haar_at_best_r"]["r_graft"] == 10
    assert res["haar_at_best_r"]["mean_acpl"] > 80.0
    assert res["washout_law_correlation"]["k_rem_vs_gap_recovery"]["spearman_rho"] < -0.5

    # Build decay trajectories & compact summary, verify zero forbidden paths & zero NaN
    decay_trajs = {
        "r_graft_2": summarize_decay_trajectory(
            r_graft=2,
            total_loops=12,
            per_loop_rel_norms={r: np.full(n, math.exp(-(r - 2) / 3.0)) for r in range(2, 13)},
            per_loop_abs_norms={
                r: np.full(n, 5.0 * math.exp(-(r - 2) / 3.0)) for r in range(2, 13)
            },
            per_loop_policy_kl={
                r: np.full(n, 0.6 * math.exp(-(r - 2) / 2.5)) for r in range(2, 13)
            },
        ),
    }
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
        "schema_version": "interp34_v1",
        "repo_root": ".",
        "elapsed_seconds": 1.23,
        "zero_leakage_split": {"n_calib": 250, "n_eval": 300, "overlap_count": 0},
        "natives": {"dense_58m": mock_native, "loop_50m_pln_r12": mock_native},
        "depth_sweep_results": res,
        "decay_trajectories": decay_trajs,
    }
    summary = sanitize_for_json(build_compact_interp34_summary(report))
    verify_no_forbidden_paths(summary)
    verify_no_nan_inf(summary)
    assert summary["best_r_graft"]["r_graft"] == 10
    assert "r_graft_2" in summary["half_life"]
