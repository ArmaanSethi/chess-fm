"""Unit tests for INTERP #35: Mechanistic Anatomy of Nullspace Dissipation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp32 import sf_cp_to_win_prob
from chessfm.interp.interp35 import (
    DEFAULT_SUBSPACE_KS,
    DEFAULT_SURGERY_RANKS,
    aggregate_haar_subspace_trajectories,
    apply_norm_matched_slerp,
    apply_readout_subspace_graft,
    build_compact_interp35_summary,
    compute_policy_readout_svd,
    decompose_radial_tangential,
    decompose_readout_subspace,
    evaluate_surgery_arms,
    summarize_subspace_trajectory,
)
from chessfm.interp.latent_safety import sanitize_for_json


def test_compute_policy_readout_svd_and_value_overlap() -> None:
    rng = np.random.default_rng(123)
    d_model = 16
    # Construct low-rank-4 policy weight (64, d_model, 8)
    basis = np.linalg.qr(rng.normal(size=(d_model, 4)))[0]  # (16, 4)
    coeffs = rng.normal(size=(64, 4, 8))
    w_pol = np.einsum("dk,skc->sdc", basis, coeffs)
    gamma = np.ones(d_model, dtype=np.float64)
    # Value weight lies purely in the orthogonal complement of basis
    q_full = np.linalg.qr(rng.normal(size=(d_model, d_model)))[0]
    # Use exact orthogonal complement of basis via projection
    v_raw = rng.normal(size=(4, d_model))
    v_orth = v_raw - (v_raw @ basis) @ basis.T

    res = compute_policy_readout_svd(
        w_pol,
        final_norm_weight=gamma,
        value_compress_weight=v_orth,
        ks=(2, 4, 8, 16),
    )
    assert res["d_model"] == d_model
    assert res["Vt"].shape == (d_model, d_model)
    np.testing.assert_allclose(res["Vt"] @ res["Vt"].T, np.eye(d_model), atol=1e-12)
    # Exact rank-4 policy weight captures 100% energy by k=4
    assert res["cumulative_energy_by_k"]["4"] == pytest.approx(1.0, abs=1e-12)
    assert res["effective_rank"] <= 4.0 + 1e-6
    # Orthogonal value subspace has 0 overlap with top-4 policy subspace
    assert res["value_rank"] == 4
    assert res["value_overlap_by_k"]["4"] == pytest.approx(0.0, abs=1e-11)
    assert res["value_overlap_by_k"]["16"] == pytest.approx(1.0, abs=1e-11)

    # 2D input with out_dim < d_model pads Vt to (d_model, d_model)
    res_2d = compute_policy_readout_svd(q_full[:6], ks=(4, 8))
    assert res_2d["Vt"].shape == (d_model, d_model)

    with pytest.raises(ValueError, match="2D or 3D"):
        compute_policy_readout_svd(np.ones((4,)))
    with pytest.raises(ValueError, match="final_norm_weight"):
        compute_policy_readout_svd(w_pol, final_norm_weight=np.ones(4))
    with pytest.raises(ValueError, match="value_compress_weight"):
        compute_policy_readout_svd(w_pol, value_compress_weight=np.ones((4, 4)))


def test_decompose_radial_tangential_exact_pythagoras_and_angle() -> None:
    # Pure radial scaling: h_graft = 1.5 * h_native -> radial_energy_frac == 1, angular == 0
    h_nat = np.array([[[3.0, 4.0, 0.0], [0.0, 5.0, 0.0]]], dtype=np.float64)
    h_rad = 1.5 * h_nat
    out_rad = decompose_radial_tangential(h_rad, h_nat)
    assert out_rad["radial_energy_frac"][0] == pytest.approx(1.0, abs=1e-12)
    assert out_rad["tangential_energy_frac"][0] == pytest.approx(0.0, abs=1e-12)
    assert out_rad["angular_rad"][0] == pytest.approx(0.0, abs=1e-7)
    assert out_rad["signed_radial_ratio"][0] == pytest.approx(0.5, abs=1e-12)

    # Pure orthogonal perturbation: delta perpendicular to h_native -> radial_energy_frac == 0
    delta_orth = np.array([[[0.0, 0.0, 5.0], [5.0, 0.0, 0.0]]], dtype=np.float64)
    out_tan = decompose_radial_tangential(h_nat + delta_orth, h_nat)
    assert out_tan["radial_energy_frac"][0] == pytest.approx(0.0, abs=1e-12)
    assert out_tan["tangential_energy_frac"][0] == pytest.approx(1.0, abs=1e-12)
    assert out_tan["tangential_norm_ratio"][0] == pytest.approx(1.0, abs=1e-12)
    assert out_tan["angular_rad"][0] == pytest.approx(math.pi / 4.0, abs=1e-12)

    # General random vectors satisfy exact Pythagorean conservation
    rng = np.random.default_rng(7)
    a = rng.normal(size=(8, 16, 32))
    b = rng.normal(size=(8, 16, 32))
    out = decompose_radial_tangential(a, b)
    np.testing.assert_allclose(
        out["radial_energy_frac"] + out["tangential_energy_frac"],
        np.ones(8),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        out["radial_norm"] ** 2 + out["tangential_norm"] ** 2,
        out["delta_norm"] ** 2,
        rtol=1e-12,
    )

    with pytest.raises(ValueError, match="matching 2D or 3D"):
        decompose_radial_tangential(np.zeros((2, 3)), np.zeros((2, 4)))


def test_decompose_readout_subspace_exact() -> None:
    d_model = 16
    vt = np.eye(d_model, dtype=np.float64)
    # Put 3/4 of energy in dims 0..3 and 1/4 in dims 4..7
    dh = np.zeros((4, 8, d_model), dtype=np.float64)
    dh[:, :, :4] = math.sqrt(3.0)
    dh[:, :, 4:8] = 1.0
    res = decompose_readout_subspace(dh, vt, ks=(4, 8, 16))
    np.testing.assert_allclose(res[4], np.full(4, 0.75), atol=1e-12)
    np.testing.assert_allclose(res[8], np.ones(4), atol=1e-12)
    np.testing.assert_allclose(res[16], np.ones(4), atol=1e-12)

    with pytest.raises(ValueError, match="Invalid ks"):
        decompose_readout_subspace(dh, vt, ks=(0, 4))
    with pytest.raises(ValueError, match="readout_Vt"):
        decompose_readout_subspace(dh, np.eye(8), ks=(4,))


def test_apply_norm_matched_slerp_and_readout_subspace_graft() -> None:
    rng = np.random.default_rng(99)
    h_nat = rng.normal(size=(5, 64, 32)) * 2.5
    h_map = rng.normal(size=(5, 64, 32)) * 7.0

    # alpha=0 -> exact identity
    h_id = apply_norm_matched_slerp(h_nat, h_map, alpha=0.0)
    np.testing.assert_allclose(h_id, h_nat, atol=1e-15)

    # alpha=0.6 -> exact per-square norm preservation
    h_slerp = apply_norm_matched_slerp(h_nat, h_map, alpha=0.6)
    r_nat = np.linalg.norm(h_nat, axis=-1)
    r_slerp = np.linalg.norm(h_slerp, axis=-1)
    np.testing.assert_allclose(r_slerp, r_nat, rtol=1e-12, atol=1e-12)

    # Geodesic angle is exact fraction alpha * theta
    u = h_nat / r_nat[..., None]
    v = h_map / np.linalg.norm(h_map, axis=-1, keepdims=True)
    w = h_slerp / r_slerp[..., None]
    theta_full = np.arccos(np.clip(np.sum(u * v, axis=-1), -1.0, 1.0))
    theta_slerp = np.arccos(np.clip(np.sum(u * w, axis=-1), -1.0, 1.0))
    np.testing.assert_allclose(theta_slerp, 0.6 * theta_full, rtol=1e-10, atol=1e-10)

    # Collinear edge case (theta == 0) does not produce NaN
    h_col = apply_norm_matched_slerp(h_nat, 3.0 * h_nat, alpha=0.6)
    assert np.all(np.isfinite(h_col))
    np.testing.assert_allclose(h_col, h_nat, rtol=1e-12, atol=1e-12)

    # Readout subspace graft: full rank matches linear graft; partial rank lies purely in V_k
    vt = np.linalg.qr(rng.normal(size=(32, 32)))[0]
    h_full = apply_readout_subspace_graft(h_nat, h_map, 0.6, vt, rank_k=32)
    h_lin = h_nat + 0.6 * (h_map - h_nat)
    np.testing.assert_allclose(h_full, h_lin, rtol=1e-12, atol=1e-12)

    h_k8 = apply_readout_subspace_graft(h_nat, h_map, 0.6, vt, rank_k=8)
    delta_k8 = h_k8 - h_nat
    frac_in_k8 = decompose_readout_subspace(delta_k8, vt, ks=(8,))[8]
    np.testing.assert_allclose(frac_in_k8, np.ones(5), atol=1e-12)

    with pytest.raises(ValueError, match="rank_k"):
        apply_readout_subspace_graft(h_nat, h_map, 0.6, vt, rank_k=0)


def test_trajectory_and_surgery_end_to_end_summary() -> None:
    rng = np.random.default_rng(35)
    d_model = 16
    ks = (2, 4, 8, 16)
    vt = np.eye(d_model, dtype=np.float64)

    def _make_traj(r_graft: int, rad_growth: float, ang_decay_tau: float) -> dict:
        per_rt = {}
        per_ro = {}
        for r in range(r_graft, 13):
            k = r - r_graft
            h_nat = np.ones((6, 4, d_model), dtype=np.float64)
            h_nat *= 1.0 + 0.1 * k
            # Radial grows, tangential decays
            theta = 0.4 * math.exp(-k / ang_decay_tau)
            h_g = h_nat * (1.0 + rad_growth * (1.0 + 0.2 * k))
            h_g[:, :, 0] += theta * np.linalg.norm(h_nat, axis=-1)
            rt = decompose_radial_tangential(h_g, h_nat)
            per_rt[r] = rt
            per_ro[r] = decompose_readout_subspace(h_g - h_nat, vt, ks=ks)
        return summarize_subspace_trajectory(
            r_graft=r_graft,
            total_loops=12,
            per_loop_rt=per_rt,
            per_loop_readout_total=per_ro,
            d_model=d_model,
            ks=ks,
        )

    p_traj = _make_traj(2, rad_growth=0.3, ang_decay_tau=2.0)
    h_trajs = [_make_traj(2, rad_growth=0.1, ang_decay_tau=5.0) for _ in range(3)]
    comp = aggregate_haar_subspace_trajectories(p_traj, h_trajs, ks=ks)
    assert comp["r_graft"] == 2
    assert len(comp["per_loop"]) == 11
    assert comp["procrustes_angular_decay"]["decay_detected"] is True

    # Synthetic 30-position surgery evaluation
    n = 30
    phases = ["opening"] * 10 + ["middlegame"] * 10 + ["endgame"] * 10
    sf_cp = np.linspace(-180.0, 180.0, n)
    positions = [
        {
            "phase": phases[i],
            "sf_cp_mover": float(sf_cp[i]),
            "sf_win_prob_mover": float(sf_cp_to_win_prob(float(sf_cp[i]))),
        }
        for i in range(n)
    ]
    target_prob = np.array([p["sf_win_prob_mover"] for p in positions], dtype=np.float64)

    moves_a = ["e2e4"] * n
    moves_b = ["d2d4"] * n
    native_arm = {
        "top1_cp_loss": np.full(n, 47.0),
        "top1_moves_uci": moves_a,
        "wdl_expected": np.clip(target_prob + rng.normal(0, 0.02, n), 0.0, 1.0),
        "hl_expected": np.clip(target_prob + rng.normal(0, 0.02, n), 0.0, 1.0),
    }
    dense_arm = {
        "top1_cp_loss": np.full(n, 36.0),
        "top1_moves_uci": moves_b,
        "wdl_expected": np.clip(target_prob + rng.normal(0, 0.02, n), 0.0, 1.0),
        "hl_expected": np.clip(target_prob + rng.normal(0, 0.02, n), 0.0, 1.0),
    }
    linear_arm = {
        "top1_cp_loss": np.full(n, 40.0),
        "top1_moves_uci": moves_b,
        "wdl_expected": np.clip(target_prob + rng.normal(0, 0.06, n), 0.0, 1.0),
        "hl_expected": np.clip(target_prob + rng.normal(0, 0.06, n), 0.0, 1.0),
    }
    slerp_arm = {
        "top1_cp_loss": np.full(n, 40.2),
        "top1_moves_uci": moves_b,
        "wdl_expected": native_arm["wdl_expected"].copy(),
        "hl_expected": native_arm["hl_expected"].copy(),
    }
    rank_arms = {
        64: {
            "top1_cp_loss": np.full(n, 43.0),
            "top1_moves_uci": moves_a,
            "wdl_expected": native_arm["wdl_expected"].copy(),
            "hl_expected": native_arm["hl_expected"].copy(),
        },
        128: {
            "top1_cp_loss": np.full(n, 40.5),
            "top1_moves_uci": moves_b,
            "wdl_expected": native_arm["wdl_expected"].copy(),
            "hl_expected": native_arm["hl_expected"].copy(),
        },
        256: {
            "top1_cp_loss": np.full(n, 40.1),
            "top1_moves_uci": moves_b,
            "wdl_expected": native_arm["wdl_expected"].copy(),
            "hl_expected": native_arm["hl_expected"].copy(),
        },
    }

    surg = evaluate_surgery_arms(
        positions=positions,
        native_arm=native_arm,
        dense_arm=dense_arm,
        linear_r8_arm=linear_arm,
        slerp_r8_arm=slerp_arm,
        rank_arms=rank_arms,
        slerp_max_norm_diff=1e-14,
        n_boot=200,
        n_perm=200,
        seed=35,
    )
    assert surg["min_rank_for_90pct_policy_gain"] == 128
    assert surg["slerp_r8"]["eliminated_wdl_brier_drift"] is True

    report = {
        "elapsed_seconds": 12.5,
        "zero_leakage_split": {"n_calib": 250, "n_eval": n, "overlap_count": 0},
        "readout_svd": {
            "effective_rank": 10.0,
            "cumulative_energy_by_k": {"16": 0.58},
            "value_overlap_by_k": {"16": 0.06},
        },
        "subspace_decomposition": {
            "procrustes_vs_haar": {"r_graft_2": comp},
        },
        "causal_surgery_r8": surg,
    }
    summary = build_compact_interp35_summary(report)
    clean = sanitize_for_json(summary)
    assert verify_no_nan_inf(clean) == []
    assert verify_no_forbidden_paths(clean) == []
    assert summary["schema_version"] == "interp35_v1"
    assert summary["rank_sweep_r8"]["min_rank_for_90pct_policy_gain"] == 128
    assert DEFAULT_SUBSPACE_KS == (16, 32, 64, 128)
    assert DEFAULT_SURGERY_RANKS == (64, 128, 256)
