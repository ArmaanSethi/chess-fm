"""INTERP #38: The 5-Architecture Platonic Rosetta Atlas.

Complete ``5 x 5`` pairwise Orthogonal Procrustes alignment matrix (20 ordered
pairs), 2-hop transitive group-manifold composition fidelity
(``Dense-58M -> Loop-Base -> X`` vs direct ``Dense-58M -> X``), and zero-gradient
causal latent grafting (``Dense-58M L12 -> X r=4``, ``alpha=0.6``) across five
distinct 50M-parameter chess architectures:

1. ``dense_58m``: ``Dense-58M`` (16-layer dense stacked transformer, tap ``L12``)
2. ``loop_base``: ``Loop-Base`` (fixed-depth recurrent ``R=8``, tap ``r=4``)
3. ``loop_pln``: ``Loop-PLN`` (Poisson Log-Normal randomized depth ``R=12``, tap ``r=4``)
4. ``loop_ouro_halt``: ``Loop-OuroHalt`` (Stage-A adaptive halting ``R=8``, tap ``r=4``)
5. ``loop_mor``: ``Loop-MoR`` (Stage-A per-square Mixture-of-Recursions expert choice ``R=8``, tap ``r=4``)

Pure, deterministic float64 analysis library with strict zero-leakage assertions,
exact orthogonality verification (``ortho_err < 1e-12``), paired bootstrap 95%
CIs + two-sided paired sign-flip permutation p-values, and zero-NaN /
zero-devbox-path sanitization.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from chessfm.interp.interp30 import (
    DEFAULT_GRAFT_ALPHA,
    DEFAULT_HAAR_SEEDS,
    DEFAULT_ORTHO_TOL,
    compute_rotation_geometry,
    fit_and_eval_alignment_pair,
)
from chessfm.interp.interp32 import (
    PHASES,
    _evaluate_value_head_metrics,
    _summarize_cp_losses,
)
from chessfm.interp.interp33 import (
    compute_gap_recovery_pct,
    compute_paired_comparison,
    evaluate_policy_arm,
)
from chessfm.interp.platos_key import (
    PlatosKeyTransform,
    compute_orthogonality_error,
    compute_reconstruction_metrics,
)

ARCH_ORDER: tuple[str, ...] = (
    "dense_58m",
    "loop_base",
    "loop_pln",
    "loop_ouro_halt",
    "loop_mor",
)

RECURRENT_ARCH_ORDER: tuple[str, ...] = (
    "loop_base",
    "loop_pln",
    "loop_ouro_halt",
    "loop_mor",
)

TRANSITIVE_TARGETS: tuple[str, ...] = (
    "loop_pln",
    "loop_ouro_halt",
    "loop_mor",
)

ARCH_METADATA: dict[str, dict[str, Any]] = {
    "dense_58m": {
        "label": "Dense-58M",
        "spec_id": "prod_scale_50m",
        "tap": "L12",
        "total_loops": 1,
        "mechanism": "16-layer dense stacked transformer",
    },
    "loop_base": {
        "label": "Loop-Base",
        "spec_id": "prod_loop_50m",
        "tap": "r=4",
        "total_loops": 8,
        "mechanism": "fixed-depth recurrent (R=8)",
    },
    "loop_pln": {
        "label": "Loop-PLN",
        "spec_id": "prod_loop_50m_pln",
        "tap": "r=4",
        "total_loops": 12,
        "mechanism": "Poisson Log-Normal randomized depth (R=12)",
    },
    "loop_ouro_halt": {
        "label": "Loop-OuroHalt",
        "spec_id": "k4_ouro_halt",
        "tap": "r=4",
        "total_loops": 8,
        "mechanism": "adaptive halting (Stage-A K4 ouro_halt, R=8)",
    },
    "loop_mor": {
        "label": "Loop-MoR",
        "spec_id": "k4_mor_expert_choice",
        "tap": "r=4",
        "total_loops": 8,
        "mechanism": "per-square Mixture-of-Recursions expert choice (Stage-A K4, R=8)",
    },
}


# ---------------------------------------------------------------------------
# 1. Exact algebraic composition of orthogonal Procrustes maps
# ---------------------------------------------------------------------------


def compose_platos_keys(
    key_ab: PlatosKeyTransform,
    key_bc: PlatosKeyTransform,
    *,
    ortho_tol: float = DEFAULT_ORTHO_TOL,
) -> PlatosKeyTransform:
    """Compose ``T_{A->B}`` followed by ``T_{B->C}`` into a single ``PlatosKeyTransform``.

    Given:
      - ``T_{A->B}(x) = mu_b1 + s_ab * ((x - mu_a) @ R_ab)``
      - ``T_{B->C}(y) = mu_c  + s_bc * ((y - mu_b2) @ R_bc)``

    Their exact algebraic composition is:
      - ``T_{A->B->C}(x) = mu_c_eff + (s_ab * s_bc) * ((x - mu_a) @ (R_ab @ R_bc))``
      - where ``mu_c_eff = mu_c + s_bc * ((mu_b1 - mu_b2) @ R_bc)``.

    Verifies that the composed orthogonal matrix ``R_ab @ R_bc`` satisfies
    ``ortho_err < ortho_tol``.
    """
    if key_ab.d_recipient != key_bc.d_donor:
        raise ValueError(
            f"Cannot compose keys with mismatched intermediate dim: "
            f"{key_ab.d_recipient} vs {key_bc.d_donor}"
        )

    r_ab = np.asarray(key_ab.rotation, dtype=np.float64)
    r_bc = np.asarray(key_bc.rotation, dtype=np.float64)
    r_ac = r_ab @ r_bc
    ortho_err = float(compute_orthogonality_error(r_ac))
    if ortho_err >= float(ortho_tol):
        raise ValueError(
            f"Composed rotation orthogonality error {ortho_err:.3e} >= {ortho_tol:.1e}"
        )

    s_ab = float(key_ab.scale)
    s_bc = float(key_bc.scale)
    s_ac = float(s_ab * s_bc)

    mu_a = np.asarray(key_ab.mu_donor, dtype=np.float64)
    mu_b1 = np.asarray(key_ab.mu_recipient, dtype=np.float64)
    mu_b2 = np.asarray(key_bc.mu_donor, dtype=np.float64)
    mu_c = np.asarray(key_bc.mu_recipient, dtype=np.float64)
    mu_c_eff = mu_c + s_bc * ((mu_b1 - mu_b2) @ r_bc)

    sv = np.linalg.svd(r_ac, compute_uv=False)
    return PlatosKeyTransform(
        mu_donor=mu_a.copy(),
        mu_recipient=mu_c_eff.copy(),
        rotation=r_ac,
        scale=s_ac,
        singular_values=sv,
        fit_r2=float("nan"),
        fit_cosine=float("nan"),
        orthogonality_error=ortho_err,
    )


# ---------------------------------------------------------------------------
# 2. Complete 5x5 Pairwise Orthogonal Procrustes Alignment Matrix
# ---------------------------------------------------------------------------


def compute_pairwise_alignment_atlas(
    calib_states_by_arch: Mapping[str, np.ndarray],
    eval_states_by_arch: Mapping[str, np.ndarray],
    *,
    arch_order: Sequence[str] = ARCH_ORDER,
    haar_seeds: Sequence[int] = DEFAULT_HAAR_SEEDS,
    ortho_tol: float = DEFAULT_ORTHO_TOL,
) -> tuple[
    dict[str, Any],
    dict[tuple[str, str], PlatosKeyTransform],
    dict[tuple[str, str], list[PlatosKeyTransform]],
]:
    """Fit and evaluate all ordered pairs ``(A -> B)`` with ``A != B`` across architectures.

    Returns ``(atlas_report, procrustes_keys, haar_keys)`` where every ordered
    pair is verified for ``ortho_err < ortho_tol`` against 3-seed Haar controls.
    """
    archs = tuple(arch_order)
    for a in archs:
        if a not in calib_states_by_arch or a not in eval_states_by_arch:
            raise KeyError(f"Missing calibration or eval states for architecture {a!r}")

    n_arch = len(archs)
    r2_matrix = np.ones((n_arch, n_arch), dtype=np.float64)
    cosine_matrix = np.ones((n_arch, n_arch), dtype=np.float64)
    scale_matrix = np.ones((n_arch, n_arch), dtype=np.float64)
    mean_angle_deg_matrix = np.zeros((n_arch, n_arch), dtype=np.float64)
    haar_r2_matrix = np.ones((n_arch, n_arch), dtype=np.float64)
    r2_advantage_matrix = np.zeros((n_arch, n_arch), dtype=np.float64)
    identity_r2_matrix = np.ones((n_arch, n_arch), dtype=np.float64)

    pairs: dict[str, dict[str, Any]] = {}
    procrustes_keys: dict[tuple[str, str], PlatosKeyTransform] = {}
    haar_keys: dict[tuple[str, str], list[PlatosKeyTransform]] = {}

    off_diag_r2: list[float] = []
    off_diag_cos: list[float] = []
    off_diag_haar_r2: list[float] = []
    off_diag_r2_adv: list[float] = []
    off_diag_angles: list[float] = []
    off_diag_ortho_err: list[float] = []

    for i, donor in enumerate(archs):
        for j, recip in enumerate(archs):
            if i == j:
                continue
            pair_key = f"{donor}__to__{recip}"
            summary, pk, hks = fit_and_eval_alignment_pair(
                calib_states_by_arch[donor],
                calib_states_by_arch[recip],
                eval_states_by_arch[donor],
                eval_states_by_arch[recip],
                haar_seeds=haar_seeds,
                ortho_tol=ortho_tol,
            )
            pairs[pair_key] = {
                "donor": donor,
                "recipient": recip,
                **summary,
            }
            procrustes_keys[(donor, recip)] = pk
            haar_keys[(donor, recip)] = hks

            proc = summary["procrustes"]
            haar = summary["haar_control"]
            r2_val = float(proc["heldout_r2"])
            cos_val = float(proc["heldout_cosine"])
            scale_val = float(proc["scale"])
            angle_val = float(proc["rotation_geometry"]["mean_rotation_angle_deg"])
            haar_r2_val = float(haar["heldout_r2_mean"])
            adv_val = float(summary["r2_advantage_over_haar"])
            id_r2 = (
                float(summary["identity_baseline"]["heldout_r2"])
                if summary["identity_baseline"] is not None
                else 0.0
            )

            r2_matrix[i, j] = r2_val
            cosine_matrix[i, j] = cos_val
            scale_matrix[i, j] = scale_val
            mean_angle_deg_matrix[i, j] = angle_val
            haar_r2_matrix[i, j] = haar_r2_val
            r2_advantage_matrix[i, j] = adv_val
            identity_r2_matrix[i, j] = id_r2

            off_diag_r2.append(r2_val)
            off_diag_cos.append(cos_val)
            off_diag_haar_r2.append(haar_r2_val)
            off_diag_r2_adv.append(adv_val)
            off_diag_angles.append(angle_val)
            off_diag_ortho_err.append(float(proc["ortho_err"]))
            off_diag_ortho_err.append(float(haar["max_ortho_err"]))

    # Inverse-consistency audit across all unordered pairs {A, B}
    inverse_consistency: dict[str, dict[str, Any]] = {}
    cycle_angles: list[float] = []
    abs_r2_diffs: list[float] = []
    for i in range(n_arch):
        for j in range(i + 1, n_arch):
            a, b = archs[i], archs[j]
            pk_ab = procrustes_keys[(a, b)]
            pk_ba = procrustes_keys[(b, a)]
            cycle_rot = np.asarray(pk_ab.rotation, dtype=np.float64) @ np.asarray(
                pk_ba.rotation, dtype=np.float64
            )
            cycle_geom = compute_rotation_geometry(cycle_rot)
            r2_ab = float(r2_matrix[i, j])
            r2_ba = float(r2_matrix[j, i])
            abs_diff = abs(r2_ab - r2_ba)
            cycle_angles.append(float(cycle_geom["mean_rotation_angle_deg"]))
            abs_r2_diffs.append(abs_diff)
            inverse_consistency[f"{a}__and__{b}"] = {
                "arch_a": a,
                "arch_b": b,
                "r2_a_to_b": r2_ab,
                "r2_b_to_a": r2_ba,
                "abs_r2_asymmetry": float(abs_diff),
                "scale_product": float(pk_ab.scale * pk_ba.scale),
                "cycle_ortho_err": float(cycle_geom["ortho_err"]),
                "cycle_trace_normalized": float(cycle_geom["trace_normalized"]),
                "cycle_frobenius_dist_from_identity": float(
                    cycle_geom["frobenius_dist_from_identity"]
                ),
                "cycle_mean_angle_deg": float(cycle_geom["mean_rotation_angle_deg"]),
            }

    best_pair_key = max(pairs, key=lambda k: float(pairs[k]["procrustes"]["heldout_r2"]))
    worst_pair_key = min(pairs, key=lambda k: float(pairs[k]["procrustes"]["heldout_r2"]))

    summary_stats = {
        "n_architectures": n_arch,
        "n_ordered_pairs": len(pairs),
        "all_ortho_verified": bool(all(e < float(ortho_tol) for e in off_diag_ortho_err)),
        "max_ortho_err": float(max(off_diag_ortho_err)) if off_diag_ortho_err else 0.0,
        "heldout_r2_min": float(min(off_diag_r2)) if off_diag_r2 else 0.0,
        "heldout_r2_median": float(np.median(off_diag_r2)) if off_diag_r2 else 0.0,
        "heldout_r2_mean": float(np.mean(off_diag_r2)) if off_diag_r2 else 0.0,
        "heldout_r2_max": float(max(off_diag_r2)) if off_diag_r2 else 0.0,
        "heldout_cosine_min": float(min(off_diag_cos)) if off_diag_cos else 0.0,
        "heldout_cosine_mean": float(np.mean(off_diag_cos)) if off_diag_cos else 0.0,
        "heldout_cosine_max": float(max(off_diag_cos)) if off_diag_cos else 0.0,
        "haar_heldout_r2_mean": float(np.mean(off_diag_haar_r2)) if off_diag_haar_r2 else 0.0,
        "r2_advantage_over_haar_min": float(min(off_diag_r2_adv)) if off_diag_r2_adv else 0.0,
        "r2_advantage_over_haar_mean": float(np.mean(off_diag_r2_adv)) if off_diag_r2_adv else 0.0,
        "mean_rotation_angle_deg_mean": float(np.mean(off_diag_angles)) if off_diag_angles else 0.0,
        "mean_cycle_angle_deg": float(np.mean(cycle_angles)) if cycle_angles else 0.0,
        "max_abs_r2_asymmetry": float(max(abs_r2_diffs)) if abs_r2_diffs else 0.0,
        "best_pair": {
            "pair": best_pair_key,
            "heldout_r2": float(pairs[best_pair_key]["procrustes"]["heldout_r2"]),
            "heldout_cosine": float(pairs[best_pair_key]["procrustes"]["heldout_cosine"]),
        },
        "worst_pair": {
            "pair": worst_pair_key,
            "heldout_r2": float(pairs[worst_pair_key]["procrustes"]["heldout_r2"]),
            "heldout_cosine": float(pairs[worst_pair_key]["procrustes"]["heldout_cosine"]),
        },
    }

    atlas = {
        "arch_order": list(archs),
        "matrices": {
            "heldout_r2": r2_matrix.tolist(),
            "heldout_cosine": cosine_matrix.tolist(),
            "scale": scale_matrix.tolist(),
            "mean_rotation_angle_deg": mean_angle_deg_matrix.tolist(),
            "haar_heldout_r2": haar_r2_matrix.tolist(),
            "r2_advantage_over_haar": r2_advantage_matrix.tolist(),
            "identity_heldout_r2": identity_r2_matrix.tolist(),
        },
        "summary": summary_stats,
        "inverse_consistency": inverse_consistency,
        "pairs": pairs,
    }
    return atlas, procrustes_keys, haar_keys


# ---------------------------------------------------------------------------
# 3. 2-Hop Transitive Composition Fidelity (SO(D) Group Manifold Test)
# ---------------------------------------------------------------------------


def evaluate_transitive_2hop_manifold(
    eval_states_by_arch: Mapping[str, np.ndarray],
    procrustes_keys: Mapping[tuple[str, str], PlatosKeyTransform],
    haar_keys: Mapping[tuple[str, str], Sequence[PlatosKeyTransform]],
    *,
    source: str = "dense_58m",
    bridge: str = "loop_base",
    targets: Sequence[str] = TRANSITIVE_TARGETS,
    ortho_tol: float = DEFAULT_ORTHO_TOL,
) -> dict[str, Any]:
    """Measure 2-hop transitive composition ``R_{source->bridge} @ R_{bridge->X}`` vs direct ``R_{source->X}``.

    Tests whether the 5 distinct architectures inhabit a single coherent
    ``O(D)/SO(D)`` group manifold by checking both:
      1. **Operator closure**: residual rotation ``R_2hop^T @ R_direct`` angle & trace
         vs 2-hop Haar random orthogonal controls (~90 deg).
      2. **Held-out representation fidelity**: ``R^2`` retention and direct prediction
         agreement between ``T_{bridge->X}(T_{source->bridge}(h_source))`` and
         ``T_{source->X}(h_source)`` on the 300 held-out eval positions.
    """
    h_source_ev = np.asarray(eval_states_by_arch[source], dtype=np.float64)
    key_sb = procrustes_keys[(source, bridge)]
    haar_sb_list = haar_keys[(source, bridge)]

    per_target: dict[str, dict[str, Any]] = {}
    retentions: list[float] = []
    two_hop_r2s: list[float] = []
    direct_r2s: list[float] = []
    residual_angles: list[float] = []
    haar_residual_angles: list[float] = []
    pred_agree_cosines: list[float] = []

    for target in targets:
        h_target_ev = np.asarray(eval_states_by_arch[target], dtype=np.float64)
        key_bt = procrustes_keys[(bridge, target)]
        key_direct = procrustes_keys[(source, target)]

        key_2hop = compose_platos_keys(key_sb, key_bt, ortho_tol=ortho_tol)

        # Operator closure: R_res = R_2hop^T @ R_direct (Identity iff exact transitive closure)
        r_2hop = np.asarray(key_2hop.rotation, dtype=np.float64)
        r_direct = np.asarray(key_direct.rotation, dtype=np.float64)
        r_res = r_2hop.T @ r_direct
        res_geom = compute_rotation_geometry(r_res)

        # Held-out representation predictions
        pred_2hop = np.asarray(key_2hop.transform(h_source_ev), dtype=np.float64)
        pred_direct = np.asarray(key_direct.transform(h_source_ev), dtype=np.float64)
        m_2hop = compute_reconstruction_metrics(pred_2hop, h_target_ev)
        m_direct = compute_reconstruction_metrics(pred_direct, h_target_ev)
        m_agree = compute_reconstruction_metrics(pred_2hop, pred_direct)

        # Verify exact equivalence between composed key and sequential transform
        seq_pred = np.asarray(
            key_bt.transform(np.asarray(key_sb.transform(h_source_ev), dtype=np.float64)),
            dtype=np.float64,
        )
        composition_max_abs_err = float(np.max(np.abs(pred_2hop - seq_pred)))

        r2_direct = float(m_direct["r2"])
        r2_2hop = float(m_2hop["r2"])
        r2_retention_pct = float(100.0 * r2_2hop / r2_direct) if abs(r2_direct) > 1e-12 else 0.0

        # 2-hop Haar control
        haar_bt_list = haar_keys[(bridge, target)]
        n_seeds = min(len(haar_sb_list), len(haar_bt_list))
        haar_2hop_r2_vals: list[float] = []
        haar_2hop_res_angles: list[float] = []
        for s_idx in range(n_seeds):
            hk_2hop = compose_platos_keys(
                haar_sb_list[s_idx], haar_bt_list[s_idx], ortho_tol=ortho_tol
            )
            h_pred = np.asarray(hk_2hop.transform(h_source_ev), dtype=np.float64)
            hm = compute_reconstruction_metrics(h_pred, h_target_ev)
            haar_2hop_r2_vals.append(float(hm["r2"]))
            h_res_geom = compute_rotation_geometry(
                np.asarray(hk_2hop.rotation, dtype=np.float64).T @ r_direct
            )
            haar_2hop_res_angles.append(float(h_res_geom["mean_rotation_angle_deg"]))

        haar_2hop_r2_mean = float(np.mean(haar_2hop_r2_vals)) if haar_2hop_r2_vals else 0.0
        haar_res_angle_mean = float(np.mean(haar_2hop_res_angles)) if haar_2hop_res_angles else 90.0

        per_target[target] = {
            "path": f"{source} -> {bridge} -> {target}",
            "direct_path": f"{source} -> {target}",
            "two_hop_ortho_err": float(key_2hop.orthogonality_error),
            "composition_max_abs_err": composition_max_abs_err,
            "scale_2hop": float(key_2hop.scale),
            "scale_direct": float(key_direct.scale),
            "scale_ratio_2hop_over_direct": (
                float(key_2hop.scale / key_direct.scale)
                if abs(float(key_direct.scale)) > 1e-12
                else 0.0
            ),
            "direct_heldout_r2": r2_direct,
            "direct_heldout_cosine": float(m_direct["cosine"]),
            "two_hop_heldout_r2": r2_2hop,
            "two_hop_heldout_cosine": float(m_2hop["cosine"]),
            "r2_delta_2hop_minus_direct": float(r2_2hop - r2_direct),
            "r2_retention_pct": r2_retention_pct,
            "pred_agreement_r2": float(m_agree["r2"]),
            "pred_agreement_cosine": float(m_agree["cosine"]),
            "operator_residual": {
                "ortho_err": float(res_geom["ortho_err"]),
                "det_sign": float(res_geom["det_sign"]),
                "trace_normalized": float(res_geom["trace_normalized"]),
                "frobenius_dist_from_identity": float(res_geom["frobenius_dist_from_identity"]),
                "mean_residual_angle_deg": float(res_geom["mean_rotation_angle_deg"]),
                "median_residual_angle_deg": float(res_geom["median_rotation_angle_deg"]),
            },
            "haar_2hop_control": {
                "n_seeds": n_seeds,
                "heldout_r2_mean": haar_2hop_r2_mean,
                "mean_residual_angle_deg": haar_res_angle_mean,
                "r2_advantage_over_haar_2hop": float(r2_2hop - haar_2hop_r2_mean),
            },
        }

        retentions.append(r2_retention_pct)
        two_hop_r2s.append(r2_2hop)
        direct_r2s.append(r2_direct)
        residual_angles.append(float(res_geom["mean_rotation_angle_deg"]))
        haar_residual_angles.append(haar_res_angle_mean)
        pred_agree_cosines.append(float(m_agree["cosine"]))

    mean_ret = float(np.mean(retentions)) if retentions else 0.0
    mean_res_ang = float(np.mean(residual_angles)) if residual_angles else 0.0
    mean_haar_ang = float(np.mean(haar_residual_angles)) if haar_residual_angles else 90.0

    return {
        "source": source,
        "bridge": bridge,
        "targets": list(targets),
        "per_target": per_target,
        "summary": {
            "mean_direct_r2": float(np.mean(direct_r2s)) if direct_r2s else 0.0,
            "mean_two_hop_r2": float(np.mean(two_hop_r2s)) if two_hop_r2s else 0.0,
            "mean_r2_retention_pct": mean_ret,
            "min_r2_retention_pct": float(min(retentions)) if retentions else 0.0,
            "mean_pred_agreement_cosine": (
                float(np.mean(pred_agree_cosines)) if pred_agree_cosines else 0.0
            ),
            "mean_residual_angle_deg": mean_res_ang,
            "mean_haar_residual_angle_deg": mean_haar_ang,
            "angle_reduction_vs_haar_deg": float(mean_haar_ang - mean_res_ang),
            "group_manifold_coherent": bool(
                mean_ret >= 85.0 and mean_res_ang < mean_haar_ang - 15.0
            ),
        },
    }


# ---------------------------------------------------------------------------
# 4. Causal Zero-Gradient Grafting Across All 4 Recurrent Architectures
# ---------------------------------------------------------------------------


def _summarize_single_native_arm(
    arm: Mapping[str, Any],
    phases: Sequence[str],
    target_prob: np.ndarray,
    sf_cp_mover: np.ndarray,
) -> dict[str, Any]:
    cp = np.asarray(arm["top1_cp_loss"], dtype=np.float64)
    n = int(cp.size)
    return {
        "policy": {
            "overall": _summarize_cp_losses(cp.tolist()),
            "by_phase": {
                ph: _summarize_cp_losses([float(cp[i]) for i in range(n) if phases[i] == ph])
                for ph in PHASES
            },
        },
        "value": {
            "wdl_value": _evaluate_value_head_metrics(
                np.asarray(arm["wdl_expected"], dtype=np.float64),
                target_prob,
                sf_cp_mover,
                phases,
            ),
            "hl_gauss_value": _evaluate_value_head_metrics(
                np.asarray(arm["hl_expected"], dtype=np.float64),
                target_prob,
                sf_cp_mover,
                phases,
            ),
        },
    }


def evaluate_causal_graft_4arch(
    native_arms: Mapping[str, Mapping[str, Any]],
    procrustes_arms: Mapping[str, Mapping[str, Any]],
    haar_arms_by_arch: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    phases: Sequence[str],
    target_prob: np.ndarray,
    sf_cp_mover: np.ndarray,
    donor_arch: str = "dense_58m",
    recurrent_archs: Sequence[str] = RECURRENT_ARCH_ORDER,
    alpha: float = DEFAULT_GRAFT_ALPHA,
    haar_seeds: Sequence[int] = DEFAULT_HAAR_SEEDS,
    n_boot: int = 2000,
    n_perm: int = 4000,
    seed: int = 38,
) -> dict[str, Any]:
    """Evaluate native 5-arch performance and ``Dense-58M L12 -> X r=4`` grafting across 4 recurrent archs."""
    donor_arm = native_arms[donor_arch]
    donor_cp = np.asarray(donor_arm["top1_cp_loss"], dtype=np.float64)
    donor_moves = list(donor_arm["top1_moves_uci"])
    donor_acpl = float(np.mean(donor_cp))

    natives_summary: dict[str, dict[str, Any]] = {}
    for arch in (donor_arch, *recurrent_archs):
        natives_summary[arch] = _summarize_single_native_arm(
            native_arms[arch], phases, target_prob, sf_cp_mover
        )

    per_arch_graft: dict[str, dict[str, Any]] = {}
    for idx, arch in enumerate(recurrent_archs):
        arch_seed = int(seed) + 100 * (idx + 1)
        nat_arm = native_arms[arch]
        nat_cp = np.asarray(nat_arm["top1_cp_loss"], dtype=np.float64)
        nat_moves = list(nat_arm["top1_moves_uci"])
        nat_acpl = float(np.mean(nat_cp))
        nat_blunder150 = float(natives_summary[arch]["policy"]["overall"]["blunder_150_rate"])

        proc_arm = procrustes_arms[arch]
        proc_cp = np.asarray(proc_arm["top1_cp_loss"], dtype=np.float64)
        proc_eval = evaluate_policy_arm(
            proc_cp,
            list(proc_arm["top1_moves_uci"]),
            phases,
            native_recip_cp=nat_cp,
            native_recip_moves=nat_moves,
            donor_cp=donor_cp,
            donor_moves=donor_moves,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=arch_seed,
        )
        proc_val = {
            "wdl_value": _evaluate_value_head_metrics(
                np.asarray(proc_arm["wdl_expected"], dtype=np.float64),
                target_prob,
                sf_cp_mover,
                phases,
            ),
            "hl_gauss_value": _evaluate_value_head_metrics(
                np.asarray(proc_arm["hl_expected"], dtype=np.float64),
                target_prob,
                sf_cp_mover,
                phases,
            ),
        }

        haar_list = list(haar_arms_by_arch[arch])
        if not haar_list:
            raise ValueError(f"Expected >= 1 Haar control arm for {arch!r}")

        haar_per_seed: list[dict[str, Any]] = []
        haar_cp_stack: list[np.ndarray] = []
        for s_i, h_arm in enumerate(haar_list):
            h_cp = np.asarray(h_arm["top1_cp_loss"], dtype=np.float64)
            haar_cp_stack.append(h_cp)
            h_eval = evaluate_policy_arm(
                h_cp,
                list(h_arm["top1_moves_uci"]),
                phases,
                native_recip_cp=nat_cp,
                native_recip_moves=nat_moves,
                donor_cp=donor_cp,
                donor_moves=donor_moves,
                n_boot=n_boot,
                n_perm=n_perm,
                seed=arch_seed + 10 + s_i,
            )
            seed_val = int(haar_seeds[s_i]) if s_i < len(haar_seeds) else s_i
            haar_per_seed.append(
                {
                    "seed": seed_val,
                    "acpl": float(h_eval["overall"]["acpl"]),
                    "blunder_rate_150cp": float(h_eval["overall"]["blunder_150_rate"]),
                    "gap_recovery_pct": float(h_eval["gap_recovery_pct"]),
                    "vs_native_recip": h_eval["vs_native_recip"],
                }
            )

        haar_cp_mean_per_pos = np.mean(np.stack(haar_cp_stack, axis=0), axis=0)
        haar_acpls = np.array([h["acpl"] for h in haar_per_seed], dtype=np.float64)
        haar_b150s = np.array([h["blunder_rate_150cp"] for h in haar_per_seed], dtype=np.float64)
        haar_mean_acpl = float(np.mean(haar_acpls))
        haar_std_acpl = float(np.std(haar_acpls))
        haar_mean_b150 = float(np.mean(haar_b150s))
        haar_gap_rec = compute_gap_recovery_pct(haar_mean_acpl, nat_acpl, donor_acpl)

        vs_haar_pooled = compute_paired_comparison(
            proc_cp,
            haar_cp_mean_per_pos,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=arch_seed + 50,
        )

        proc_acpl = float(proc_eval["overall"]["acpl"])
        proc_b150 = float(proc_eval["overall"]["blunder_150_rate"])
        p_vs_nat = float(proc_eval["vs_native_recip"]["perm_p_two_sided"])
        p_vs_haar = float(vs_haar_pooled["perm_p_two_sided"])

        per_arch_graft[arch] = {
            "recipient": arch,
            "donor": donor_arch,
            "alpha": float(alpha),
            "native_acpl": nat_acpl,
            "native_blunder_rate_150cp": nat_blunder150,
            "donor_acpl": donor_acpl,
            "procrustes_graft": {
                "policy": proc_eval,
                "value": proc_val,
                "vs_haar_pooled": vs_haar_pooled,
            },
            "haar_control": {
                "n_seeds": len(haar_per_seed),
                "acpl_mean": haar_mean_acpl,
                "acpl_std": haar_std_acpl,
                "blunder_rate_150cp_mean": haar_mean_b150,
                "gap_recovery_pct": float(haar_gap_rec),
                "per_seed": haar_per_seed,
            },
            "headline": {
                "native_acpl": nat_acpl,
                "procrustes_acpl": proc_acpl,
                "haar_acpl_mean": haar_mean_acpl,
                "delta_vs_native_cp": float(proc_acpl - nat_acpl),
                "delta_vs_haar_cp": float(proc_acpl - haar_mean_acpl),
                "gap_recovery_pct": float(proc_eval["gap_recovery_pct"]),
                "native_blunder_rate_150cp": nat_blunder150,
                "procrustes_blunder_rate_150cp": proc_b150,
                "haar_blunder_rate_150cp_mean": haar_mean_b150,
                "p_vs_native": p_vs_nat,
                "p_vs_haar": p_vs_haar,
                "improves_over_native": bool(proc_acpl < nat_acpl),
                "significant_vs_native": bool(proc_acpl < nat_acpl and p_vs_nat < 0.05),
                "crushes_haar": bool(proc_acpl < haar_mean_acpl and p_vs_haar < 0.05),
            },
        }

    n_improve = sum(
        1 for a in recurrent_archs if per_arch_graft[a]["headline"]["improves_over_native"]
    )
    n_crush_haar = sum(1 for a in recurrent_archs if per_arch_graft[a]["headline"]["crushes_haar"])

    return {
        "donor": donor_arch,
        "alpha": float(alpha),
        "natives": natives_summary,
        "grafts": per_arch_graft,
        "summary": {
            "n_recurrent_archs": len(recurrent_archs),
            "n_improve_over_native": n_improve,
            "n_crush_haar_p005": n_crush_haar,
            "all_crush_haar": bool(n_crush_haar == len(recurrent_archs)),
            "ouro_halt_accepts_graft": bool(
                "loop_ouro_halt" in per_arch_graft
                and per_arch_graft["loop_ouro_halt"]["headline"]["improves_over_native"]
                and per_arch_graft["loop_ouro_halt"]["headline"]["crushes_haar"]
            ),
            "mor_accepts_graft": bool(
                "loop_mor" in per_arch_graft
                and per_arch_graft["loop_mor"]["headline"]["improves_over_native"]
                and per_arch_graft["loop_mor"]["headline"]["crushes_haar"]
            ),
        },
    }


# ---------------------------------------------------------------------------
# 5. Compact Summary Builder
# ---------------------------------------------------------------------------


def build_compact_interp38_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build compact JSON summary for ``results/phase24_interp38/interp38_summary.json``."""
    causal = report["causal_graft_4arch"]
    natives = causal["natives"]
    native_acpl_5arch = {
        arch: {
            "acpl": float(natives[arch]["policy"]["overall"]["acpl"]),
            "median_cpl": float(natives[arch]["policy"]["overall"]["median_cpl"]),
            "blunder_rate_150cp": float(natives[arch]["policy"]["overall"]["blunder_150_rate"]),
            "wdl_brier": float(natives[arch]["value"]["wdl_value"]["overall"]["brier"]),
        }
        for arch in ARCH_ORDER
        if arch in natives
    }

    atlas = report["pairwise_alignment_5x5"]
    trans = report["transitive_2hop_manifold"]

    graft_headlines = {
        arch: dict(causal["grafts"][arch]["headline"])
        for arch in RECURRENT_ARCH_ORDER
        if arch in causal["grafts"]
    }

    trans_compact = {
        target: {
            "direct_heldout_r2": float(val["direct_heldout_r2"]),
            "two_hop_heldout_r2": float(val["two_hop_heldout_r2"]),
            "r2_retention_pct": float(val["r2_retention_pct"]),
            "pred_agreement_cosine": float(val["pred_agreement_cosine"]),
            "mean_residual_angle_deg": float(val["operator_residual"]["mean_residual_angle_deg"]),
            "haar_mean_residual_angle_deg": float(
                val["haar_2hop_control"]["mean_residual_angle_deg"]
            ),
            "r2_advantage_over_haar_2hop": float(
                val["haar_2hop_control"]["r2_advantage_over_haar_2hop"]
            ),
        }
        for target, val in trans["per_target"].items()
    }

    return {
        "schema_version": report.get("schema_version", "interp38_v1"),
        "repo_root": ".",
        "elapsed_seconds": float(report.get("elapsed_seconds", 0.0)),
        "stockfish": report.get("stockfish", {}),
        "zero_leakage_split": report.get("zero_leakage_split", {}),
        "model_sanity_checks": report.get("model_sanity_checks", {}),
        "identity_graft_checks": report.get("identity_graft_checks", {}),
        "native_acpl_5arch": native_acpl_5arch,
        "pairwise_r2_summary": {
            **dict(atlas["summary"]),
            "arch_order": list(atlas["arch_order"]),
            "heldout_r2_matrix": atlas["matrices"]["heldout_r2"],
            "heldout_cosine_matrix": atlas["matrices"]["heldout_cosine"],
            "mean_rotation_angle_deg_matrix": atlas["matrices"]["mean_rotation_angle_deg"],
            "haar_heldout_r2_matrix": atlas["matrices"]["haar_heldout_r2"],
        },
        "transitive_2hop": {
            "source": trans["source"],
            "bridge": trans["bridge"],
            "per_target": trans_compact,
            "summary": dict(trans["summary"]),
        },
        "causal_graft_4arch": {
            "donor": causal["donor"],
            "alpha": float(causal["alpha"]),
            "per_arch": graft_headlines,
            "summary": dict(causal["summary"]),
        },
    }
