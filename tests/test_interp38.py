"""Unit tests for INTERP #38 (5-Architecture Platonic Rosetta Atlas)."""

from __future__ import annotations

import numpy as np
import pytest

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp38 import (
    ARCH_ORDER,
    RECURRENT_ARCH_ORDER,
    TRANSITIVE_TARGETS,
    build_compact_interp38_summary,
    compose_platos_keys,
    compute_pairwise_alignment_atlas,
    evaluate_causal_graft_4arch,
    evaluate_transitive_2hop_manifold,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import fit_platos_key


def _random_so_matrix(rng: np.random.Generator, d: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q.astype(np.float64)


def _make_synthetic_5arch_states(
    *,
    n_calib: int = 30,
    n_eval: int = 24,
    n_sq: int = 8,
    d: int = 16,
    noise_std: float = 0.05,
    seed: int = 38,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    z_cal = rng.standard_normal((n_calib, n_sq, d))
    z_ev = rng.standard_normal((n_eval, n_sq, d))

    calib_by_arch: dict[str, np.ndarray] = {}
    eval_by_arch: dict[str, np.ndarray] = {}
    for idx, arch in enumerate(ARCH_ORDER):
        rot = _random_so_matrix(rng, d)
        scale = 0.8 + 0.15 * idx
        shift = rng.standard_normal((1, 1, d)) * 0.3
        calib_by_arch[arch] = (
            scale * (z_cal @ rot) + shift + noise_std * rng.standard_normal(z_cal.shape)
        )
        eval_by_arch[arch] = (
            scale * (z_ev @ rot) + shift + noise_std * rng.standard_normal(z_ev.shape)
        )
    return calib_by_arch, eval_by_arch


def test_compose_platos_keys_exact_parity_and_orthogonality() -> None:
    calib, evals = _make_synthetic_5arch_states(noise_std=0.04, seed=7)
    k_ab = fit_platos_key(calib["dense_58m"], calib["loop_base"])
    k_bc = fit_platos_key(calib["loop_base"], calib["loop_mor"])

    k_2hop = compose_platos_keys(k_ab, k_bc)
    assert k_2hop.orthogonality_error < 1e-12

    x = evals["dense_58m"]
    pred_composed = k_2hop.transform(x)
    pred_seq = k_bc.transform(k_ab.transform(x))
    assert np.max(np.abs(pred_composed - pred_seq)) < 1e-11


def test_compose_platos_keys_dim_mismatch_raises() -> None:
    rng = np.random.default_rng(11)
    k1 = fit_platos_key(rng.standard_normal((40, 8)), rng.standard_normal((40, 8)))
    k2 = fit_platos_key(rng.standard_normal((40, 6)), rng.standard_normal((40, 6)))
    with pytest.raises(ValueError, match="mismatched intermediate dim"):
        compose_platos_keys(k1, k2)


def test_pairwise_5x5_atlas_and_2hop_group_manifold() -> None:
    calib, evals = _make_synthetic_5arch_states(noise_std=0.04, seed=19)
    atlas, proc_keys, haar_keys = compute_pairwise_alignment_atlas(
        calib,
        evals,
        haar_seeds=(101, 202, 303),
        ortho_tol=1e-12,
    )

    assert atlas["summary"]["n_architectures"] == 5
    assert atlas["summary"]["n_ordered_pairs"] == 20
    assert atlas["summary"]["all_ortho_verified"] is True
    assert atlas["summary"]["max_ortho_err"] < 1e-12
    assert atlas["summary"]["heldout_r2_min"] > 0.95
    assert atlas["summary"]["r2_advantage_over_haar_min"] > 0.90
    assert atlas["summary"]["mean_cycle_angle_deg"] < 5.0
    assert len(atlas["matrices"]["heldout_r2"]) == 5
    assert len(atlas["inverse_consistency"]) == 10

    trans = evaluate_transitive_2hop_manifold(
        evals,
        proc_keys,
        haar_keys,
        source="dense_58m",
        bridge="loop_base",
        targets=TRANSITIVE_TARGETS,
        ortho_tol=1e-12,
    )
    assert trans["summary"]["group_manifold_coherent"] is True
    assert trans["summary"]["mean_r2_retention_pct"] > 98.0
    assert trans["summary"]["mean_residual_angle_deg"] < 10.0
    assert trans["summary"]["mean_haar_residual_angle_deg"] > 60.0
    for target in TRANSITIVE_TARGETS:
        t_rec = trans["per_target"][target]
        assert t_rec["composition_max_abs_err"] < 1e-11
        assert t_rec["two_hop_ortho_err"] < 1e-12


def test_causal_graft_4arch_and_compact_summary_sanitization() -> None:
    rng = np.random.default_rng(42)
    n = 60
    phases = ["opening"] * 20 + ["middlegame"] * 20 + ["endgame"] * 20
    target_prob = np.clip(rng.uniform(0.15, 0.85, size=n), 0.0, 1.0)
    sf_cp_mover = (target_prob - 0.5) * 400.0
    moves_base = ["e2e4"] * n
    moves_alt = ["d2d4"] * n

    def _make_arm(cp_loss: np.ndarray, moves: list[str]) -> dict[str, object]:
        return {
            "top1_cp_loss": cp_loss,
            "top1_moves_uci": moves,
            "wdl_expected": np.clip(target_prob + rng.normal(0.0, 0.05, size=n), 0.0, 1.0),
            "hl_expected": np.clip(target_prob + rng.normal(0.0, 0.05, size=n), 0.0, 1.0),
        }

    donor_cp = np.full(n, 20.0)
    native_arms: dict[str, dict[str, object]] = {"dense_58m": _make_arm(donor_cp, moves_base)}
    procrustes_arms: dict[str, dict[str, object]] = {}
    haar_arms: dict[str, list[dict[str, object]]] = {}

    for idx, arch in enumerate(RECURRENT_ARCH_ORDER):
        nat_cp = np.full(n, 60.0 + 10.0 * idx) + rng.uniform(0.0, 5.0, size=n)
        proc_cp = np.full(n, 30.0 + 5.0 * idx) + rng.uniform(0.0, 5.0, size=n)
        native_arms[arch] = _make_arm(nat_cp, moves_alt)
        procrustes_arms[arch] = _make_arm(proc_cp, moves_base)
        haar_arms[arch] = [
            _make_arm(np.full(n, 140.0 + 5.0 * s) + rng.uniform(0.0, 10.0, size=n), moves_alt)
            for s in range(3)
        ]

    causal = evaluate_causal_graft_4arch(
        native_arms,
        procrustes_arms,
        haar_arms,
        phases=phases,
        target_prob=target_prob,
        sf_cp_mover=sf_cp_mover,
        n_boot=200,
        n_perm=400,
        seed=38,
    )
    assert causal["summary"]["n_recurrent_archs"] == 4
    assert causal["summary"]["n_improve_over_native"] == 4
    assert causal["summary"]["all_crush_haar"] is True
    assert causal["summary"]["ouro_halt_accepts_graft"] is True
    assert causal["summary"]["mor_accepts_graft"] is True

    calib, evals = _make_synthetic_5arch_states(noise_std=0.05, seed=38)
    atlas, proc_keys, haar_keys = compute_pairwise_alignment_atlas(calib, evals)
    trans = evaluate_transitive_2hop_manifold(evals, proc_keys, haar_keys)

    report = {
        "schema_version": "interp38_v1",
        "repo_root": ".",
        "elapsed_seconds": 1.23,
        "stockfish": {"version": "Stockfish 17.1", "depth": 10},
        "zero_leakage_split": {"n_calib": 30, "n_eval": 24, "overlap_count": 0},
        "model_sanity_checks": {a: {"finite": True, "all_legal": True} for a in ARCH_ORDER},
        "identity_graft_checks": {a: {"max_abs_diff": 0.0} for a in RECURRENT_ARCH_ORDER},
        "pairwise_alignment_5x5": atlas,
        "transitive_2hop_manifold": trans,
        "causal_graft_4arch": causal,
    }
    summary = build_compact_interp38_summary(report)
    clean_report = sanitize_for_json(report)
    clean_summary = sanitize_for_json(summary)
    verify_no_nan_inf(clean_report)
    verify_no_nan_inf(clean_summary)
    verify_no_forbidden_paths(clean_report)
    verify_no_forbidden_paths(clean_summary)
    assert clean_summary["repo_root"] == "."
    assert len(clean_summary["native_acpl_5arch"]) == 5
    assert len(clean_summary["causal_graft_4arch"]["per_arch"]) == 4
