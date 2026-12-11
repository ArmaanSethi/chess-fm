"""INTERP #35: Mechanistic Anatomy of Nullspace Dissipation.

Subspace decomposition of the INTERP #34 paradox on ``Loop-50M PLN (R=12)``:
injecting ``Dense-58M L12 -> Loop-50M PLN r_graft=2`` (``alpha=0.6``) causes
functional policy KL to decay exponentially (``100% -> 10.9%``, ``tau_half=1.22``
loops, ``R^2=0.89``) while raw perturbation L2 norm ``||Delta h(r)||_2``
EXPANDS ``1.0x -> 2.17x``.

Pure, deterministic float64 analysis library supporting:
1. Policy-readout & value-readout weight SVD (effective linear map after
   ``final_norm`` scaling) and policy-vs-value subspace overlap.
2. Per-square Radial vs. Tangential decomposition of ``Delta h(r)`` relative
   to ``h_native(r)`` (exact per-square RMSNorm scale-invariance nullspace vs.
   unit-sphere angular direction change).
3. Policy-readout active vs. nullspace energy decomposition across
   ``k in [16, 32, 64, 128]`` for Procrustes vs. 3-seed Haar controls.
4. Trajectory summarization with exponential decay fitting on angular &
   tangential norm-ratio trajectories alongside raw L2 norm expansion.
5. Causal surgery operators at ``r* = 8, k_rem = 4``:
   - Pure tangential / norm-matched SLERP (zero per-square radial norm
     perturbation: ``||h_slerp||_2 == ||h_native||_2`` identically).
   - Top-``k`` policy-readout subspace filtered linear graft
     (``k in [64, 128, 256]`` out of ``d_model = 512``).
6. Full paired evaluation (policy ACPL, gap recovery %, retention vs. linear,
   WDL/HL-Gauss Brier preservation & paired permutation tests vs. Native,
   Dense-58M, and Linear ``r=8``) plus compact summary generation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from chessfm.interp.interp33 import (
    compute_gap_recovery_pct,
    compute_paired_comparison,
    evaluate_policy_arm,
    evaluate_value_preservation,
)
from chessfm.interp.interp34 import fit_exponential_decay

DEFAULT_SUBSPACE_KS: tuple[int, ...] = (16, 32, 64, 128)
DEFAULT_SURGERY_RANKS: tuple[int, ...] = (64, 128, 256)
DEFAULT_DECAY_INJECT_RS: tuple[int, ...] = (2, 4)
DEFAULT_SURGERY_R_GRAFT: int = 8
DEFAULT_TOTAL_LOOPS: int = 12
DEFAULT_ALPHA: float = 0.6
DEFAULT_N_SUBSPACE: int = 60


# ---------------------------------------------------------------------------
# 1. Policy & Value Readout Weight SVD
# ---------------------------------------------------------------------------


def compute_policy_readout_svd(
    policy_weight: np.ndarray,
    *,
    final_norm_weight: np.ndarray | None = None,
    value_compress_weight: np.ndarray | None = None,
    ks: Sequence[int] = (16, 32, 64, 128, 256),
) -> dict[str, Any]:
    """Compute exact float64 SVD of the effective policy readout projection.

    Supports ``SpatialUnsharedPolicyHead.weight`` of shape ``(64, d_model, 68)``
    or a generic 2D projection ``(out_dim, d_model)``. When ``final_norm_weight``
    ``gamma`` (shape ``(d_model,)``) is supplied, scales the ``d_model`` axis by
    ``gamma`` so the singular vectors reflect the exact post-RMSNorm readout map.
    """
    w = np.asarray(policy_weight, dtype=np.float64)
    if w.ndim == 3:
        # SpatialUnsharedPolicyHead: (64, d_model, 68) -> (64 * 68, d_model)
        d_model = int(w.shape[1])
        if final_norm_weight is not None:
            gamma = np.asarray(final_norm_weight, dtype=np.float64)
            if gamma.shape != (d_model,):
                raise ValueError(f"final_norm_weight shape {gamma.shape} != ({d_model},)")
            w = w * gamma[None, :, None]
        w_mat = np.transpose(w, (0, 2, 1)).reshape(-1, d_model)
    elif w.ndim == 2:
        d_model = int(w.shape[1])
        if final_norm_weight is not None:
            gamma = np.asarray(final_norm_weight, dtype=np.float64)
            if gamma.shape != (d_model,):
                raise ValueError(f"final_norm_weight shape {gamma.shape} != ({d_model},)")
            w_mat = w * gamma[None, :]
        else:
            w_mat = w
    else:
        raise ValueError(f"Expected 2D or 3D policy_weight, got shape {w.shape}")

    _, s, vt = np.linalg.svd(w_mat, full_matrices=False)
    # Pad Vt to (d_model, d_model) if out_dim < d_model
    if vt.shape[0] < d_model:
        _, _, vt_full = np.linalg.svd(w_mat, full_matrices=True)
        vt = vt_full
        s_full = np.zeros(d_model, dtype=np.float64)
        s_full[: s.size] = s
        s = s_full

    s_sq = s**2
    total_energy = float(np.sum(s_sq))
    if total_energy <= 1e-30:
        raise ValueError("Policy readout weight matrix has zero Frobenius energy.")
    p = s_sq / total_energy
    p_pos = p[p > 1e-30]
    effective_rank = float(math.exp(-float(np.sum(p_pos * np.log(p_pos)))))

    cum_energy_by_k: dict[str, float] = {}
    for k in ks:
        k_clamped = min(int(k), d_model)
        cum_energy_by_k[str(int(k))] = float(np.sum(p[:k_clamped]))

    value_overlap_by_k: dict[str, float] = {}
    value_rank = 0
    if value_compress_weight is not None:
        wv = np.asarray(value_compress_weight, dtype=np.float64)
        if wv.ndim != 2 or wv.shape[1] != d_model:
            raise ValueError(f"value_compress_weight expected (r_v, {d_model}), got {wv.shape}")
        if final_norm_weight is not None:
            gamma = np.asarray(final_norm_weight, dtype=np.float64)
            wv = wv * gamma[None, :]
        _, sv, vt_v = np.linalg.svd(wv, full_matrices=False)
        active_v = (
            sv > 1e-12 * float(sv[0])
            if sv.size > 0 and sv[0] > 0
            else np.zeros_like(sv, dtype=bool)
        )
        basis_v = vt_v[active_v]
        value_rank = int(basis_v.shape[0])
        if value_rank > 0:
            for k in ks:
                k_clamped = min(int(k), d_model)
                proj = basis_v @ vt[:k_clamped].T
                value_overlap_by_k[str(int(k))] = float(np.sum(proj**2) / float(value_rank))

    return {
        "d_model": d_model,
        "Vt": vt,
        "singular_values": s,
        "effective_rank": effective_rank,
        "cumulative_energy_by_k": cum_energy_by_k,
        "value_rank": value_rank,
        "value_overlap_by_k": value_overlap_by_k,
    }


# ---------------------------------------------------------------------------
# 2. Radial vs. Tangential Decomposition (RMSNorm Scale-Invariance Physics)
# ---------------------------------------------------------------------------


def decompose_radial_tangential(
    h_graft: np.ndarray,
    h_native: np.ndarray,
    *,
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Decompose ``Delta h = h_graft - h_native`` into per-square radial & tangential parts.

    Because ``LoopChessTransformer`` applies Pre-RMSNorm and ``final_norm`` per
    square along the last axis (``d_model``), the per-square radial direction
    ``u = h_native / ||h_native||_2`` is the exact local scale-invariance
    nullspace of RMSNorm, while the orthogonal complement ``Delta h_tan``
    rotates the unit-sphere direction.

    Accepts ``(B, S, D)`` or ``(B, D)`` arrays and returns per-position ``(B,)``
    float64 arrays.
    """
    hg = np.asarray(h_graft, dtype=np.float64)
    hn = np.asarray(h_native, dtype=np.float64)
    if hg.shape != hn.shape or hg.ndim not in (2, 3):
        raise ValueError(f"Expected matching 2D or 3D arrays, got {hg.shape} vs {hn.shape}")
    if hg.ndim == 2:
        hg = hg[:, None, :]
        hn = hn[:, None, :]

    delta = hg - hn  # (B, S, D)
    nat_tok_norm = np.linalg.norm(hn, axis=-1, keepdims=True)  # (B, S, 1)
    graft_tok_norm = np.linalg.norm(hg, axis=-1, keepdims=True)  # (B, S, 1)
    u = hn / np.maximum(nat_tok_norm, eps)  # (B, S, D)

    rad_coeff = np.sum(delta * u, axis=-1, keepdims=True)  # (B, S, 1)
    delta_rad = rad_coeff * u  # (B, S, D)
    delta_tan = delta - delta_rad  # (B, S, D)

    # Aggregate Frobenius energies across squares per position -> (B,)
    delta_sq = np.sum(delta**2, axis=(1, 2))
    rad_sq = np.sum(delta_rad**2, axis=(1, 2))
    tan_sq = np.sum(delta_tan**2, axis=(1, 2))
    nat_sq = np.sum(hn**2, axis=(1, 2))
    graft_sq = np.sum(hg**2, axis=(1, 2))

    delta_norm = np.sqrt(np.maximum(delta_sq, 0.0))
    radial_norm = np.sqrt(np.maximum(rad_sq, 0.0))
    tangential_norm = np.sqrt(np.maximum(tan_sq, 0.0))
    native_norm = np.sqrt(np.maximum(nat_sq, 0.0))
    graft_norm = np.sqrt(np.maximum(graft_sq, 0.0))

    denom_delta_sq = np.maximum(delta_sq, eps)
    radial_energy_frac = np.where(delta_sq > eps, rad_sq / denom_delta_sq, 0.0)
    tangential_energy_frac = np.where(delta_sq > eps, tan_sq / denom_delta_sq, 0.0)

    denom_nat = np.maximum(native_norm, eps)
    tangential_norm_ratio = tangential_norm / denom_nat
    radial_norm_ratio = radial_norm / denom_nat
    total_norm_ratio = delta_norm / denom_nat

    # Per-square cosine angle between h_graft and h_native, averaged over squares
    dot_gn = np.sum(hg * hn, axis=-1)  # (B, S)
    denom_gn = np.maximum(graft_tok_norm[..., 0] * nat_tok_norm[..., 0], eps)
    cos_gn = np.clip(dot_gn / denom_gn, -1.0, 1.0)
    angular_rad = np.mean(np.arccos(cos_gn), axis=1)  # (B,)

    signed_radial_ratio = np.mean(rad_coeff[..., 0] / np.maximum(nat_tok_norm[..., 0], eps), axis=1)

    return {
        "delta_norm": delta_norm,
        "radial_norm": radial_norm,
        "tangential_norm": tangential_norm,
        "native_norm": native_norm,
        "graft_norm": graft_norm,
        "radial_energy_frac": radial_energy_frac,
        "tangential_energy_frac": tangential_energy_frac,
        "tangential_norm_ratio": tangential_norm_ratio,
        "radial_norm_ratio": radial_norm_ratio,
        "total_norm_ratio": total_norm_ratio,
        "angular_rad": angular_rad,
        "signed_radial_ratio": signed_radial_ratio,
        "delta_tan": delta_tan,
    }


# ---------------------------------------------------------------------------
# 3. Policy-Readout Active vs. Nullspace Energy Decomposition
# ---------------------------------------------------------------------------


def decompose_readout_subspace(
    delta_h: np.ndarray,
    readout_Vt: np.ndarray,
    ks: Sequence[int] = DEFAULT_SUBSPACE_KS,
    *,
    eps: float = 1e-12,
) -> dict[int, np.ndarray]:
    """Compute fraction of ``delta_h`` Frobenius energy in top-``k`` rows of ``readout_Vt``.

    Args:
        delta_h: Perturbation tensor of shape ``(B, S, D)`` or ``(B, D)``.
        readout_Vt: Orthonormal right singular vectors of shape ``(D, D)`` (rows).
        ks: Subspace ranks ``k`` to measure (e.g. ``(16, 32, 64, 128)``).

    Returns:
        Mapping ``{k: per_position_energy_frac}`` where each value has shape ``(B,)``.
    """
    dh = np.asarray(delta_h, dtype=np.float64)
    vt = np.asarray(readout_Vt, dtype=np.float64)
    if dh.ndim == 2:
        dh = dh[:, None, :]
    elif dh.ndim != 3:
        raise ValueError(f"Expected 2D or 3D delta_h, got shape {dh.shape}")
    d_model = int(dh.shape[-1])
    if vt.ndim != 2 or vt.shape[1] != d_model:
        raise ValueError(f"readout_Vt expected (*, {d_model}), got {vt.shape}")

    max_k = max(int(k) for k in ks)
    if max_k > vt.shape[0] or min(int(k) for k in ks) < 1:
        raise ValueError(f"Invalid ks={ks} for readout_Vt shape {vt.shape}")

    # Project once onto top max_k singular vectors: (B, S, max_k)
    proj_all = dh @ vt[:max_k].T
    # Cumulative squared energy along subspace axis, summed over squares S -> (B, max_k)
    sq_per_dim = np.sum(proj_all**2, axis=1)  # (B, max_k)
    cum_sq = np.cumsum(sq_per_dim, axis=1)  # (B, max_k)
    total_sq = np.sum(dh**2, axis=(1, 2))  # (B,)
    denom = np.maximum(total_sq, eps)

    out: dict[int, np.ndarray] = {}
    for k in ks:
        ki = int(k)
        out[ki] = np.where(total_sq > eps, np.clip(cum_sq[:, ki - 1] / denom, 0.0, 1.0), 0.0)
    return out


# ---------------------------------------------------------------------------
# 4. Subspace Trajectory Summarizer & Procrustes vs. Haar Comparison
# ---------------------------------------------------------------------------


def summarize_subspace_trajectory(
    *,
    r_graft: int,
    total_loops: int,
    per_loop_rt: Mapping[int, Mapping[str, np.ndarray]],
    per_loop_readout_total: Mapping[int, Mapping[int, np.ndarray]],
    per_loop_readout_tan: Mapping[int, Mapping[int, np.ndarray]] | None = None,
    d_model: int = 512,
    ks: Sequence[int] = DEFAULT_SUBSPACE_KS,
) -> dict[str, Any]:
    """Summarize radial/tangential & policy-readout subspace evolution across ``r = r_graft..R``."""
    rs = list(range(int(r_graft), int(total_loops) + 1))
    if len(rs) < 2:
        raise ValueError(f"Need at least 2 loops, got r={r_graft}..{total_loops}")

    r0 = rs[0]
    delta0 = np.maximum(np.asarray(per_loop_rt[r0]["delta_norm"], dtype=np.float64), 1e-12)
    native0 = np.maximum(np.asarray(per_loop_rt[r0]["native_norm"], dtype=np.float64), 1e-12)
    tan_ratio0 = float(np.mean(per_loop_rt[r0]["tangential_norm_ratio"]))
    ang0 = float(np.mean(per_loop_rt[r0]["angular_rad"]))

    k_steps: list[int] = []
    delta_rel_series: list[float] = []
    tan_ratio_rel_series: list[float] = []
    ang_rel_series: list[float] = []
    trajectory: list[dict[str, Any]] = []

    for r in rs:
        k = r - int(r_graft)
        rt = per_loop_rt[r]
        delta_rel = np.asarray(rt["delta_norm"], dtype=np.float64) / delta0
        native_rel = np.asarray(rt["native_norm"], dtype=np.float64) / native0
        rad_frac = np.asarray(rt["radial_energy_frac"], dtype=np.float64)
        tan_frac = np.asarray(rt["tangential_energy_frac"], dtype=np.float64)
        tan_ratio = np.asarray(rt["tangential_norm_ratio"], dtype=np.float64)
        rad_ratio = np.asarray(rt["radial_norm_ratio"], dtype=np.float64)
        tot_ratio = np.asarray(rt["total_norm_ratio"], dtype=np.float64)
        ang = np.asarray(rt["angular_rad"], dtype=np.float64)
        signed_rad = np.asarray(rt["signed_radial_ratio"], dtype=np.float64)

        delta_rel_mean = float(np.mean(delta_rel))
        tan_ratio_mean = float(np.mean(tan_ratio))
        ang_mean = float(np.mean(ang))

        k_steps.append(k)
        delta_rel_series.append(delta_rel_mean)
        tan_ratio_rel_series.append(
            float(tan_ratio_mean / tan_ratio0) if tan_ratio0 > 1e-12 else 0.0
        )
        ang_rel_series.append(float(ang_mean / ang0) if ang0 > 1e-12 else 0.0)

        readout_tot_dict: dict[str, float] = {}
        readout_enrich_dict: dict[str, float] = {}
        readout_tan_dict: dict[str, float] = {}
        for rk in ks:
            rki = int(rk)
            frac_val = float(np.mean(per_loop_readout_total[r][rki]))
            readout_tot_dict[str(rki)] = frac_val
            readout_enrich_dict[str(rki)] = float(frac_val / (float(rki) / float(d_model)))
            if per_loop_readout_tan is not None and r in per_loop_readout_tan:
                readout_tan_dict[str(rki)] = float(np.mean(per_loop_readout_tan[r][rki]))

        row: dict[str, Any] = {
            "r": int(r),
            "k": int(k),
            "delta_norm_mean": float(np.mean(rt["delta_norm"])),
            "delta_norm_rel_mean": delta_rel_mean,
            "native_norm_mean": float(np.mean(rt["native_norm"])),
            "native_norm_rel_mean": float(np.mean(native_rel)),
            "radial_energy_frac_mean": float(np.mean(rad_frac)),
            "radial_energy_frac_std": float(np.std(rad_frac)),
            "tangential_energy_frac_mean": float(np.mean(tan_frac)),
            "tangential_norm_ratio_mean": tan_ratio_mean,
            "tangential_norm_ratio_rel": tan_ratio_rel_series[-1],
            "radial_norm_ratio_mean": float(np.mean(rad_ratio)),
            "total_norm_ratio_mean": float(np.mean(tot_ratio)),
            "angular_rad_mean": ang_mean,
            "angular_rad_std": float(np.std(ang)),
            "angular_rad_rel": ang_rel_series[-1],
            "signed_radial_ratio_mean": float(np.mean(signed_rad)),
            "readout_energy_frac_by_k": readout_tot_dict,
            "readout_enrichment_by_k": readout_enrich_dict,
        }
        if readout_tan_dict:
            row["tangential_readout_energy_frac_by_k"] = readout_tan_dict
        trajectory.append(row)

    return {
        "r_graft": int(r_graft),
        "total_loops": int(total_loops),
        "k_max": int(total_loops - r_graft),
        "n_positions": int(delta0.size),
        "delta_norm_decay": fit_exponential_decay(k_steps, delta_rel_series),
        "tangential_norm_ratio_decay": fit_exponential_decay(k_steps, tan_ratio_rel_series),
        "angular_rad_decay": fit_exponential_decay(k_steps, ang_rel_series),
        "trajectory": trajectory,
    }


def aggregate_haar_subspace_trajectories(
    procrustes_traj: Mapping[str, Any],
    haar_trajs: Sequence[Mapping[str, Any]],
    *,
    ks: Sequence[int] = DEFAULT_SUBSPACE_KS,
) -> dict[str, Any]:
    """Aggregate 3-seed Haar trajectories and compare loop-by-loop against Procrustes."""
    if not haar_trajs:
        raise ValueError("haar_trajs must be non-empty")
    p_rows = procrustes_traj["trajectory"]
    n_steps = len(p_rows)
    for ht in haar_trajs:
        if len(ht["trajectory"]) != n_steps:
            raise ValueError("Haar trajectory length mismatch with Procrustes")

    per_loop_comparison: list[dict[str, Any]] = []
    for idx in range(n_steps):
        prow = p_rows[idx]
        hrows = [ht["trajectory"][idx] for ht in haar_trajs]
        haar_delta_rel = [float(h["delta_norm_rel_mean"]) for h in hrows]
        haar_rad_frac = [float(h["radial_energy_frac_mean"]) for h in hrows]
        haar_tan_ratio = [float(h["tangential_norm_ratio_mean"]) for h in hrows]
        haar_ang = [float(h["angular_rad_mean"]) for h in hrows]

        haar_readout_mean: dict[str, float] = {}
        haar_readout_std: dict[str, float] = {}
        diff_readout: dict[str, float] = {}
        for rk in ks:
            sk = str(int(rk))
            vals = [float(h["readout_energy_frac_by_k"][sk]) for h in hrows]
            hm = float(np.mean(vals))
            haar_readout_mean[sk] = hm
            haar_readout_std[sk] = float(np.std(vals))
            diff_readout[sk] = float(float(prow["readout_energy_frac_by_k"][sk]) - hm)

        per_loop_comparison.append(
            {
                "r": int(prow["r"]),
                "k": int(prow["k"]),
                "procrustes_delta_norm_rel": float(prow["delta_norm_rel_mean"]),
                "haar_delta_norm_rel_mean": float(np.mean(haar_delta_rel)),
                "haar_delta_norm_rel_std": float(np.std(haar_delta_rel)),
                "procrustes_radial_energy_frac": float(prow["radial_energy_frac_mean"]),
                "haar_radial_energy_frac_mean": float(np.mean(haar_rad_frac)),
                "haar_radial_energy_frac_std": float(np.std(haar_rad_frac)),
                "procrustes_tangential_norm_ratio": float(prow["tangential_norm_ratio_mean"]),
                "haar_tangential_norm_ratio_mean": float(np.mean(haar_tan_ratio)),
                "haar_tangential_norm_ratio_std": float(np.std(haar_tan_ratio)),
                "procrustes_angular_rad": float(prow["angular_rad_mean"]),
                "haar_angular_rad_mean": float(np.mean(haar_ang)),
                "haar_angular_rad_std": float(np.std(haar_ang)),
                "procrustes_readout_energy_frac_by_k": dict(prow["readout_energy_frac_by_k"]),
                "haar_readout_energy_frac_mean_by_k": haar_readout_mean,
                "haar_readout_energy_frac_std_by_k": haar_readout_std,
                "procrustes_minus_haar_readout_by_k": diff_readout,
            }
        )

    return {
        "r_graft": int(procrustes_traj["r_graft"]),
        "total_loops": int(procrustes_traj["total_loops"]),
        "n_haar_seeds": len(haar_trajs),
        "procrustes_angular_decay": procrustes_traj["angular_rad_decay"],
        "procrustes_tangential_ratio_decay": procrustes_traj["tangential_norm_ratio_decay"],
        "per_loop": per_loop_comparison,
    }


# ---------------------------------------------------------------------------
# 5. Causal Surgery Operators (Norm-Matched SLERP & Top-k Readout Graft)
# ---------------------------------------------------------------------------


def apply_norm_matched_slerp(
    h_native: np.ndarray,
    h_mapped: np.ndarray,
    alpha: float,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Apply per-square norm-matched Spherical Linear Interpolation (SLERP).

    Rotates each square vector ``h_native[b, s, :]`` along the geodesic on the
    sphere of exact radius ``||h_native[b, s, :]||_2`` toward ``h_mapped[b, s, :]``
    by fraction ``alpha in [0, 1]``. Guarantees zero per-square radial norm
    perturbation (``||h_out||_2 == ||h_native||_2`` to float64 precision).
    """
    hn = np.asarray(h_native, dtype=np.float64)
    hm = np.asarray(h_mapped, dtype=np.float64)
    if hn.shape != hm.shape or hn.ndim not in (2, 3):
        raise ValueError(f"Expected matching 2D or 3D arrays, got {hn.shape} vs {hm.shape}")
    a = float(alpha)
    if a == 0.0:
        return hn.copy()

    r_nat = np.linalg.norm(hn, axis=-1, keepdims=True)
    r_map = np.linalg.norm(hm, axis=-1, keepdims=True)
    u = hn / np.maximum(r_nat, eps)
    v = hm / np.maximum(r_map, eps)

    cos_theta = np.clip(np.sum(u * v, axis=-1, keepdims=True), -1.0, 1.0)
    theta = np.arccos(cos_theta)
    sin_theta = np.sin(theta)

    # Geodesic SLERP where theta > 1e-6; linear normalized fallback near collinearity
    use_slerp = sin_theta > 1e-6
    safe_sin = np.where(use_slerp, sin_theta, 1.0)
    w_slerp = (np.sin((1.0 - a) * theta) * u + np.sin(a * theta) * v) / safe_sin
    w_lin = (1.0 - a) * u + a * v
    w_lin = w_lin / np.maximum(np.linalg.norm(w_lin, axis=-1, keepdims=True), eps)

    w = np.where(use_slerp, w_slerp, w_lin)
    w = w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), eps)
    return r_nat * w


def apply_readout_subspace_graft(
    h_native: np.ndarray,
    h_mapped: np.ndarray,
    alpha: float,
    readout_Vt: np.ndarray,
    rank_k: int,
) -> np.ndarray:
    """Project the linear graft perturbation onto the top-``rank_k`` policy readout subspace.

    Computes ``h_native + P_k (alpha * (h_mapped - h_native))`` where
    ``P_k = V_k^T V_k`` is the orthogonal projector onto ``readout_Vt[:rank_k]``.
    """
    hn = np.asarray(h_native, dtype=np.float64)
    hm = np.asarray(h_mapped, dtype=np.float64)
    vt = np.asarray(readout_Vt, dtype=np.float64)
    if hn.shape != hm.shape or hn.ndim not in (2, 3):
        raise ValueError(f"Expected matching 2D or 3D arrays, got {hn.shape} vs {hm.shape}")
    d_model = int(hn.shape[-1])
    if vt.ndim != 2 or vt.shape[1] != d_model:
        raise ValueError(f"readout_Vt expected (*, {d_model}), got {vt.shape}")
    k = int(rank_k)
    if k < 1 or k > vt.shape[0]:
        raise ValueError(f"rank_k={k} out of range [1, {vt.shape[0]}]")

    delta = float(alpha) * (hm - hn)
    vk = vt[:k]  # (k, D)
    delta_proj = (delta @ vk.T) @ vk
    return hn + delta_proj


# ---------------------------------------------------------------------------
# 6. Causal Surgery Evaluator at r* = 8
# ---------------------------------------------------------------------------


def evaluate_surgery_arms(
    *,
    positions: Sequence[Mapping[str, Any]],
    native_arm: Mapping[str, Any],
    dense_arm: Mapping[str, Any],
    linear_r8_arm: Mapping[str, Any],
    slerp_r8_arm: Mapping[str, Any],
    rank_arms: Mapping[int, Mapping[str, Any]],
    slerp_max_norm_diff: float,
    r_graft: int = DEFAULT_SURGERY_R_GRAFT,
    total_loops: int = DEFAULT_TOTAL_LOOPS,
    alpha: float = DEFAULT_ALPHA,
    n_boot: int = 2000,
    n_perm: int = 4000,
    seed: int = 35,
) -> dict[str, Any]:
    """Evaluate norm-matched SLERP & top-k readout-subspace surgery vs. linear graft at r*=8."""
    phases = [str(p["phase"]) for p in positions]
    target_prob = np.array([float(p["sf_win_prob_mover"]) for p in positions], dtype=np.float64)

    native_cp = np.asarray(native_arm["top1_cp_loss"], dtype=np.float64)
    dense_cp = np.asarray(dense_arm["top1_cp_loss"], dtype=np.float64)
    linear_cp = np.asarray(linear_r8_arm["top1_cp_loss"], dtype=np.float64)
    native_moves = [str(m) for m in native_arm["top1_moves_uci"]]
    dense_moves = [str(m) for m in dense_arm["top1_moves_uci"]]
    native_wdl = np.asarray(native_arm["wdl_expected"], dtype=np.float64)
    native_hl = np.asarray(native_arm["hl_expected"], dtype=np.float64)
    dense_wdl = np.asarray(dense_arm["wdl_expected"], dtype=np.float64)
    dense_hl = np.asarray(dense_arm["hl_expected"], dtype=np.float64)
    linear_wdl = np.asarray(linear_r8_arm["wdl_expected"], dtype=np.float64)
    linear_hl = np.asarray(linear_r8_arm["hl_expected"], dtype=np.float64)

    native_acpl = float(np.mean(native_cp))
    dense_acpl = float(np.mean(dense_cp))
    linear_acpl = float(np.mean(linear_cp))
    linear_gain = native_acpl - linear_acpl

    native_wdl_sq = (native_wdl - target_prob) ** 2
    native_hl_sq = (native_hl - target_prob) ** 2
    dense_wdl_sq = (dense_wdl - target_prob) ** 2
    dense_hl_sq = (dense_hl - target_prob) ** 2
    linear_wdl_sq = (linear_wdl - target_prob) ** 2
    linear_hl_sq = (linear_hl - target_prob) ** 2

    def _eval_one(arm: Mapping[str, Any], arm_seed: int) -> dict[str, Any]:
        cp = np.asarray(arm["top1_cp_loss"], dtype=np.float64)
        moves = [str(m) for m in arm["top1_moves_uci"]]
        wdl = np.asarray(arm["wdl_expected"], dtype=np.float64)
        hl = np.asarray(arm["hl_expected"], dtype=np.float64)
        pol = evaluate_policy_arm(
            cp,
            moves,
            phases,
            native_recip_cp=native_cp,
            native_recip_moves=native_moves,
            donor_cp=dense_cp,
            donor_moves=dense_moves,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=arm_seed,
        )
        val = evaluate_value_preservation(
            wdl,
            hl,
            positions,
            native_recip_wdl_sq_err=native_wdl_sq,
            native_recip_hl_sq_err=native_hl_sq,
            donor_wdl_sq_err=dense_wdl_sq,
            donor_hl_sq_err=dense_hl_sq,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=arm_seed + 100,
        )
        vs_linear_pol = compute_paired_comparison(
            cp, linear_cp, n_boot=n_boot, n_perm=n_perm, seed=arm_seed + 200
        )
        vs_linear_wdl = compute_paired_comparison(
            (wdl - target_prob) ** 2,
            linear_wdl_sq,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=arm_seed + 300,
        )
        vs_linear_hl = compute_paired_comparison(
            (hl - target_prob) ** 2,
            linear_hl_sq,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=arm_seed + 400,
        )
        arm_acpl = float(pol["overall"]["acpl"])
        gap_rec = compute_gap_recovery_pct(arm_acpl, native_acpl, dense_acpl)
        retention_vs_lin = (
            float(((native_acpl - arm_acpl) / linear_gain) * 100.0)
            if abs(linear_gain) > 1e-12
            else 0.0
        )
        return {
            "acpl": arm_acpl,
            "blunder_150_rate": float(pol["overall"]["blunder_150_rate"]),
            "blunder_300_rate": float(pol["overall"]["blunder_300_rate"]),
            "gap_recovery_pct": float(gap_rec),
            "policy_retention_vs_linear_pct": retention_vs_lin,
            "policy": pol,
            "value": val,
            "vs_linear_policy": vs_linear_pol,
            "vs_linear_wdl_brier": vs_linear_wdl,
            "vs_linear_hl_brier": vs_linear_hl,
        }

    linear_res = _eval_one(linear_r8_arm, seed + 10)
    slerp_res = _eval_one(slerp_r8_arm, seed + 1000)
    slerp_res["max_abs_norm_diff"] = float(slerp_max_norm_diff)
    slerp_res["eliminated_wdl_brier_drift"] = bool(
        float(slerp_res["value"]["wdl_brier_vs_native_recip"]["perm_p_two_sided"]) > 0.05
    )

    ranks_sorted = sorted(int(k) for k in rank_arms)
    rank_results: dict[str, dict[str, Any]] = {}
    min_rank_90: int | None = None
    for idx, k in enumerate(ranks_sorted):
        res_k = _eval_one(rank_arms[k], seed + 2000 + idx * 500)
        res_k["rank_k"] = int(k)
        res_k["eliminated_wdl_brier_drift"] = bool(
            float(res_k["value"]["wdl_brier_vs_native_recip"]["perm_p_two_sided"]) > 0.05
        )
        rank_results[f"k_{k}"] = res_k
        if min_rank_90 is None and float(res_k["policy_retention_vs_linear_pct"]) >= 90.0:
            min_rank_90 = int(k)

    return {
        "r_graft": int(r_graft),
        "k_rem": int(total_loops - r_graft),
        "alpha": float(alpha),
        "n_eval": int(native_cp.size),
        "native_acpl": native_acpl,
        "dense_acpl": dense_acpl,
        "linear_r8": linear_res,
        "slerp_r8": slerp_res,
        "rank_sweep": rank_results,
        "min_rank_for_90pct_policy_gain": min_rank_90,
    }


# ---------------------------------------------------------------------------
# 7. Compact Summary Builder
# ---------------------------------------------------------------------------


def build_compact_interp35_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact JSON-friendly summary of INTERP #35."""
    subspace_block = report["subspace_decomposition"]
    radial_vs_tangential: dict[str, Any] = {}
    readout_subspace: dict[str, Any] = {
        "policy_readout_effective_rank": float(report["readout_svd"]["effective_rank"]),
        "policy_readout_cum_energy_by_k": dict(report["readout_svd"]["cumulative_energy_by_k"]),
        "value_overlap_by_k": dict(report["readout_svd"]["value_overlap_by_k"]),
    }

    for r_key, comp in subspace_block["procrustes_vs_haar"].items():
        rows = comp["per_loop"]
        first = rows[0]
        last = rows[-1]
        radial_vs_tangential[r_key] = {
            "r_graft": int(comp["r_graft"]),
            "k_max": int(comp["total_loops"] - comp["r_graft"]),
            "procrustes_delta_norm_rel_final": float(last["procrustes_delta_norm_rel"]),
            "haar_delta_norm_rel_final": float(last["haar_delta_norm_rel_mean"]),
            "procrustes_radial_energy_frac_start": float(first["procrustes_radial_energy_frac"]),
            "procrustes_radial_energy_frac_final": float(last["procrustes_radial_energy_frac"]),
            "haar_radial_energy_frac_final": float(last["haar_radial_energy_frac_mean"]),
            "procrustes_tangential_norm_ratio_start": float(
                first["procrustes_tangential_norm_ratio"]
            ),
            "procrustes_tangential_norm_ratio_final": float(
                last["procrustes_tangential_norm_ratio"]
            ),
            "haar_tangential_norm_ratio_final": float(last["haar_tangential_norm_ratio_mean"]),
            "procrustes_angular_rad_start": float(first["procrustes_angular_rad"]),
            "procrustes_angular_rad_final": float(last["procrustes_angular_rad"]),
            "haar_angular_rad_final": float(last["haar_angular_rad_mean"]),
            "procrustes_angular_tau_half": comp["procrustes_angular_decay"]["tau_half_loops"],
            "procrustes_angular_exp_r2": float(comp["procrustes_angular_decay"]["r2"]),
            "procrustes_tan_ratio_tau_half": comp["procrustes_tangential_ratio_decay"][
                "tau_half_loops"
            ],
            "procrustes_tan_ratio_exp_r2": float(comp["procrustes_tangential_ratio_decay"]["r2"]),
        }
        readout_subspace[r_key] = {
            "procrustes_start_by_k": dict(first["procrustes_readout_energy_frac_by_k"]),
            "procrustes_final_by_k": dict(last["procrustes_readout_energy_frac_by_k"]),
            "haar_start_by_k": dict(first["haar_readout_energy_frac_mean_by_k"]),
            "haar_final_by_k": dict(last["haar_readout_energy_frac_mean_by_k"]),
            "procrustes_minus_haar_final_by_k": dict(last["procrustes_minus_haar_readout_by_k"]),
        }

    surg = report["causal_surgery_r8"]

    def _compact_arm(arm_d: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "acpl": float(arm_d["acpl"]),
            "blunder_150_rate": float(arm_d["blunder_150_rate"]),
            "blunder_300_rate": float(arm_d["blunder_300_rate"]),
            "gap_recovery_pct": float(arm_d["gap_recovery_pct"]),
            "policy_retention_vs_linear_pct": float(arm_d["policy_retention_vs_linear_pct"]),
            "p_vs_native": float(arm_d["policy"]["vs_native_recip"]["perm_p_two_sided"]),
            "p_vs_linear": float(arm_d["vs_linear_policy"]["perm_p_two_sided"]),
            "wdl_brier": float(arm_d["value"]["wdl_value"]["overall"]["brier"]),
            "wdl_brier_p_vs_native": float(
                arm_d["value"]["wdl_brier_vs_native_recip"]["perm_p_two_sided"]
            ),
            "wdl_brier_p_vs_linear": float(arm_d["vs_linear_wdl_brier"]["perm_p_two_sided"]),
            "hl_brier": float(arm_d["value"]["hl_gauss_value"]["overall"]["brier"]),
            "hl_brier_p_vs_native": float(
                arm_d["value"]["hl_brier_vs_native_recip"]["perm_p_two_sided"]
            ),
        }

    slerp_vs_linear = {
        "r_graft": int(surg["r_graft"]),
        "k_rem": int(surg["k_rem"]),
        "alpha": float(surg["alpha"]),
        "linear": _compact_arm(surg["linear_r8"]),
        "slerp": {
            **_compact_arm(surg["slerp_r8"]),
            "max_abs_norm_diff": float(surg["slerp_r8"]["max_abs_norm_diff"]),
            "eliminated_wdl_brier_drift": bool(surg["slerp_r8"]["eliminated_wdl_brier_drift"]),
        },
    }

    rank_sweep_compact: dict[str, Any] = {
        "min_rank_for_90pct_policy_gain": surg["min_rank_for_90pct_policy_gain"],
        "ranks": {
            k_key: {
                **_compact_arm(arm_d),
                "rank_k": int(arm_d["rank_k"]),
                "eliminated_wdl_brier_drift": bool(arm_d["eliminated_wdl_brier_drift"]),
            }
            for k_key, arm_d in surg["rank_sweep"].items()
        },
    }

    return {
        "schema_version": "interp35_v1",
        "repo_root": ".",
        "elapsed_seconds": float(report["elapsed_seconds"]),
        "zero_leakage_split": dict(report["zero_leakage_split"]),
        "radial_vs_tangential": radial_vs_tangential,
        "readout_subspace": readout_subspace,
        "slerp_vs_linear_r8": slerp_vs_linear,
        "rank_sweep_r8": rank_sweep_compact,
    }
