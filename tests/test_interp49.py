"""Deterministic unit tests for INTERP #49 (Unified Platonic Coordinate Frame &
Multi-Donor Pooled Grafting).
"""

from __future__ import annotations

import json
import math

import numpy as np

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp49 import (
    DEFAULT_ORTHO_TOL,
    attach_heldout_model_to_unified_frame,
    build_compact_interp49_summary,
    evaluate_multi_donor_pooled_grafting_300pos,
    evaluate_unified_vs_pairwise_alignment,
    evaluate_universal_unified_probe,
    fit_unified_platonic_frame_gpa,
)
from chessfm.interp.platos_key import compute_orthogonality_error


def _rand_ortho(d_in: int, d_out: int, rng: np.random.Generator) -> np.ndarray:
    if d_in >= d_out:
        q, _ = np.linalg.qr(rng.standard_normal((d_in, d_out)), mode="reduced")
        return np.ascontiguousarray(q, dtype=np.float64)
    q, _ = np.linalg.qr(rng.standard_normal((d_out, d_in)), mode="reduced")
    return np.ascontiguousarray(q.T, dtype=np.float64)


def _make_synthetic_platonic_dataset(
    *,
    n_cal: int = 60,
    n_ev: int = 80,
    n_sq: int = 4,
    d_frame: int = 16,
    d_small: int = 8,
    noise_std: float = 0.25,
    seed: int = 49,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Generate 5 core d=16 + 2 held-out (d=16 & d=8) architectures sharing a Platonic latent."""
    rng = np.random.default_rng(seed)
    z_cal = rng.standard_normal((n_cal, n_sq, d_frame))
    z_ev = rng.standard_normal((n_ev, n_sq, d_frame))

    core_names = ("dense_58m", "loop_50m_scaled", "loop_base", "loop_pln", "loop_arloop")
    cal_map: dict[str, np.ndarray] = {}
    ev_map: dict[str, np.ndarray] = {}

    for idx, name in enumerate(core_names):
        rot = _rand_ortho(d_frame, d_frame, rng)
        scale = 1.0 + 0.2 * idx
        bias = rng.standard_normal(d_frame) * 0.5
        cal_map[name] = bias + scale * (z_cal @ rot) + noise_std * rng.standard_normal(z_cal.shape)
        ev_map[name] = bias + scale * (z_ev @ rot) + noise_std * rng.standard_normal(z_ev.shape)

    # Held-out same-dim
    rot_ho = _rand_ortho(d_frame, d_frame, rng)
    bias_ho = rng.standard_normal(d_frame) * 0.4
    cal_map["loop_ouro_halt_s2"] = (
        bias_ho + 1.3 * (z_cal @ rot_ho) + noise_std * rng.standard_normal(z_cal.shape)
    )
    ev_map["loop_ouro_halt_s2"] = (
        bias_ho + 1.3 * (z_ev @ rot_ho) + noise_std * rng.standard_normal(z_ev.shape)
    )

    # Held-out cross-scale (d_small -> d_frame)
    proj_small = _rand_ortho(d_frame, d_small, rng)
    bias_sm = rng.standard_normal(d_small) * 0.3
    cal_map["loop_1m_scaled_pln"] = (
        bias_sm
        + 0.9 * (z_cal @ proj_small)
        + noise_std * rng.standard_normal((n_cal, n_sq, d_small))
    )
    ev_map["loop_1m_scaled_pln"] = (
        bias_sm + 0.9 * (z_ev @ proj_small) + noise_std * rng.standard_normal((n_ev, n_sq, d_small))
    )

    return cal_map, ev_map, z_cal, z_ev


def test_gpa_orthogonality_and_convergence() -> None:
    cal_map, _, _, _ = _make_synthetic_platonic_dataset(noise_std=0.15, seed=1)
    core = ("dense_58m", "loop_50m_scaled", "loop_base", "loop_pln", "loop_arloop")
    frame = fit_unified_platonic_frame_gpa(cal_map, core_archs=core, max_iter=30, tol=1e-10)

    assert frame.d_frame == 16
    assert frame.gpa_converged is True
    assert frame.max_ortho_err <= DEFAULT_ORTHO_TOL
    for arch in core:
        ad = frame.adapters[arch]
        assert ad.is_core is True
        assert ad.ortho_err <= DEFAULT_ORTHO_TOL
        assert compute_orthogonality_error(ad.W) <= DEFAULT_ORTHO_TOL
        assert ad.fit_r2_to_frame > 0.85


def test_heldout_attachment_same_dim_and_cross_scale_preserves_zstar() -> None:
    cal_map, ev_map, _, _ = _make_synthetic_platonic_dataset(noise_std=0.15, seed=2)
    core = ("dense_58m", "loop_50m_scaled", "loop_base", "loop_pln", "loop_arloop")
    frame = fit_unified_platonic_frame_gpa(cal_map, core_archs=core)
    z_before = frame.z_star_calib.copy()

    ad_same = attach_heldout_model_to_unified_frame(
        frame, "loop_ouro_halt_s2", cal_map["loop_ouro_halt_s2"]
    )
    ad_small = attach_heldout_model_to_unified_frame(
        frame, "loop_1m_scaled_pln", cal_map["loop_1m_scaled_pln"]
    )

    assert np.array_equal(frame.z_star_calib, z_before)
    assert ad_same.is_core is False
    assert ad_same.W.shape == (16, 16)
    assert ad_same.ortho_err <= DEFAULT_ORTHO_TOL

    assert ad_small.is_core is False
    assert ad_small.W.shape == (8, 16)
    assert ad_small.ortho_err <= DEFAULT_ORTHO_TOL

    # Translate from small held-out to dense core via Unified Frame
    pred_dense = frame.translate("loop_1m_scaled_pln", "dense_58m", ev_map["loop_1m_scaled_pln"])
    assert pred_dense.shape == ev_map["dense_58m"].shape
    assert np.all(np.isfinite(pred_dense))


def test_unified_vs_pairwise_and_multi_donor_variance_reduction() -> None:
    cal_map, ev_map, _, _ = _make_synthetic_platonic_dataset(noise_std=0.45, seed=3)
    core = ("dense_58m", "loop_50m_scaled", "loop_base", "loop_pln", "loop_arloop")
    frame = fit_unified_platonic_frame_gpa(cal_map, core_archs=core)
    attach_heldout_model_to_unified_frame(frame, "loop_ouro_halt_s2", cal_map["loop_ouro_halt_s2"])
    attach_heldout_model_to_unified_frame(
        frame, "loop_1m_scaled_pln", cal_map["loop_1m_scaled_pln"]
    )

    report = evaluate_unified_vs_pairwise_alignment(frame, cal_map, ev_map)
    assert report["n_maps_unified"] == 7
    assert report["n_maps_pairwise"] == 42
    assert report["map_compression_factor"] == 6.0
    assert report["all_ortho_verified"] is True

    agg_core = report["aggregates"]["core_to_core"]
    assert agg_core["unified_r2_mean"] > agg_core["haar_r2_mean"] + 0.5
    assert agg_core["r2_retention_ratio_mean"] > 0.90

    # TransLatent multi-donor pooling theorem: 4-donor centroid beats single donor in held-out R^2
    md_a = report["multi_donor_reconstruction"]["target_a_dense_58m"]
    assert md_a["pooled_4_donor"]["heldout_r2"] > md_a["single_donor"]["heldout_r2"]
    assert md_a["pooled_4_donor"]["heldout_r2"] > md_a["pooled_4_donor"]["haar_heldout_r2_mean"]


def test_universal_unified_probe_zero_shot_transfer() -> None:
    cal_map, ev_map, z_cal, z_ev = _make_synthetic_platonic_dataset(
        n_cal=90, n_ev=120, noise_std=0.20, seed=4
    )
    core = ("dense_58m", "loop_50m_scaled", "loop_base", "loop_pln", "loop_arloop")
    frame = fit_unified_platonic_frame_gpa(cal_map, core_archs=core)
    attach_heldout_model_to_unified_frame(frame, "loop_ouro_halt_s2", cal_map["loop_ouro_halt_s2"])
    attach_heldout_model_to_unified_frame(
        frame, "loop_1m_scaled_pln", cal_map["loop_1m_scaled_pln"]
    )

    # Ground-truth SF-like value is a linear function of the true Platonic latent
    rng = np.random.default_rng(99)
    true_w = rng.standard_normal(16)
    true_w /= np.linalg.norm(true_w)
    cal_cp = 250.0 * (z_cal.mean(axis=1) @ true_w)
    ev_cp = 250.0 * (z_ev.mean(axis=1) @ true_w)
    cal_wp = 1.0 / (1.0 + np.exp(-cal_cp / 150.0))
    ev_wp = 1.0 / (1.0 + np.exp(-ev_cp / 150.0))

    probe = evaluate_universal_unified_probe(
        frame,
        cal_map,
        ev_map,
        calib_sf_cp_mover=cal_cp,
        eval_sf_cp_mover=ev_cp,
        calib_win_prob=cal_wp,
        eval_win_prob=ev_wp,
    )

    ho_same = probe["per_arch"]["loop_ouro_halt_s2"]
    ho_small = probe["per_arch"]["loop_1m_scaled_pln"]
    assert ho_same["is_core"] is False
    assert ho_same["unified_probe"]["value_r2"] > 0.70
    assert ho_same["unified_probe"]["advantage_auroc"] > 0.90
    assert ho_same["unified_probe"]["value_r2"] > ho_same["haar3_null"]["value_r2"] + 0.50

    assert ho_small["is_core"] is False
    assert ho_small["unified_probe"]["value_r2"] > 0.20
    assert ho_small["unified_probe"]["advantage_auroc"] > 0.75
    assert ho_small["unified_probe"]["value_r2"] > ho_small["haar3_null"]["value_r2"] + 0.20


def test_multi_donor_grafting_eval_and_compact_summary_sanitization() -> None:
    rng = np.random.default_rng(7)
    n = 60
    phases = ["opening"] * 20 + ["middlegame"] * 20 + ["endgame"] * 20
    sf_cp = rng.normal(0.0, 120.0, size=n)
    target_wp = 1.0 / (1.0 + np.exp(-sf_cp / 150.0))

    def _make_arm(base_cp: float, brier_noise: float, shift: int = 0) -> dict[str, object]:
        cp_loss = np.clip(rng.normal(base_cp, 8.0, size=n), 0.0, 400.0)
        wp = np.clip(target_wp + rng.normal(0.0, brier_noise, size=n), 0.0, 1.0)
        moves = [f"e2e{(i + shift) % 4 + 3}" for i in range(n)]
        return {
            "top1_cp_loss": cp_loss,
            "wdl_expected": wp,
            "hl_expected": wp,
            "top1_moves_uci": moves,
        }

    nat_dense = _make_arm(40.0, 0.12, shift=0)
    nat_s50 = _make_arm(38.0, 0.11, shift=1)

    ta_arms = {
        0.4: {
            "single_donor": _make_arm(35.0, 0.10, shift=1),
            "pooled_2_donor": _make_arm(33.0, 0.09, shift=2),
            "pooled_3_donor": _make_arm(31.0, 0.085, shift=2),
            "pooled_4_donor": _make_arm(28.0, 0.08, shift=3),
        },
        0.6: {
            "single_donor": _make_arm(36.0, 0.10, shift=1),
            "pooled_2_donor": _make_arm(34.0, 0.09, shift=2),
            "pooled_3_donor": _make_arm(32.0, 0.085, shift=2),
            "pooled_4_donor": _make_arm(30.0, 0.08, shift=3),
        },
    }
    ta_haar = {
        0.4: {s: _make_arm(55.0, 0.18, shift=s % 3) for s in (101, 202, 303)},
        0.6: {s: _make_arm(65.0, 0.20, shift=s % 3) for s in (101, 202, 303)},
    }
    tb_arms = {
        0.4: {
            "single_donor": _make_arm(37.0, 0.10, shift=1),
            "pooled_3_donor": _make_arm(34.0, 0.09, shift=2),
        },
        0.6: {
            "single_donor": _make_arm(38.0, 0.10, shift=1),
            "pooled_3_donor": _make_arm(35.0, 0.09, shift=2),
        },
    }
    tb_haar = {
        0.4: {s: _make_arm(58.0, 0.19, shift=s % 3) for s in (101, 202, 303)},
        0.6: {s: _make_arm(68.0, 0.21, shift=s % 3) for s in (101, 202, 303)},
    }

    graft_rep = evaluate_multi_donor_pooled_grafting_300pos(
        target_a_arms_by_alpha=ta_arms,
        target_a_haar_by_alpha=ta_haar,
        target_b_arms_by_alpha=tb_arms,
        target_b_haar_by_alpha=tb_haar,
        native_dense_arm=nat_dense,
        native_loop50m_scaled_arm=nat_s50,
        phases=phases,
        target_win_prob=target_wp,
        sf_cp_mover=sf_cp,
        n_boot=200,
        n_perm=400,
        seed=49,
    )

    p4_a04 = graft_rep["target_a_dense_58m_l12"]["by_alpha"]["alpha_0.4"]["conditions"][
        "pooled_4_donor"
    ]
    assert p4_a04["paired_cp_vs_native"]["mean_diff_a_minus_b"] < -5.0
    assert p4_a04["paired_cp_vs_native"]["perm_p_two_sided"] < 0.05
    assert p4_a04["paired_cp_vs_haar3"]["perm_p_two_sided"] < 0.05

    # Build full synthetic report & test compact summary serialization
    cal_map, ev_map, z_cal, z_ev = _make_synthetic_platonic_dataset(
        n_cal=40, n_ev=n, noise_std=0.2, seed=5
    )
    core = ("dense_58m", "loop_50m_scaled", "loop_base", "loop_pln", "loop_arloop")
    frame = fit_unified_platonic_frame_gpa(cal_map, core_archs=core)
    attach_heldout_model_to_unified_frame(frame, "loop_ouro_halt_s2", cal_map["loop_ouro_halt_s2"])
    attach_heldout_model_to_unified_frame(
        frame, "loop_1m_scaled_pln", cal_map["loop_1m_scaled_pln"]
    )
    align_rep = evaluate_unified_vs_pairwise_alignment(frame, cal_map, ev_map)
    probe_rep = evaluate_universal_unified_probe(
        frame,
        cal_map,
        ev_map,
        calib_sf_cp_mover=rng.normal(0, 100, size=40),
        eval_sf_cp_mover=sf_cp,
        calib_win_prob=np.full(40, 0.5),
        eval_win_prob=target_wp,
    )

    full_report = {
        "schema_version": "interp49_v1",
        "repo_root": ".",
        "elapsed_seconds": 1.23,
        "zero_leakage_split": {"n_calib": 40, "n_eval": n, "overlap_count": 0},
        "unified_vs_pairwise_alignment": align_rep,
        "multi_donor_pooled_grafting": graft_rep,
        "universal_unified_probe": probe_rep,
    }
    summary = build_compact_interp49_summary(full_report)
    verify_no_forbidden_paths(summary)
    verify_no_nan_inf(summary)
    serialized = json.dumps(summary, allow_nan=False)
    forbidden_prefix = "/" + "home" + "/" + "antigravity"
    assert forbidden_prefix not in serialized
    assert math.isfinite(summary["unified_frame"]["max_adapter_ortho_err"])
