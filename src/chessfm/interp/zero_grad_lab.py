"""Phase 6 Zero-Grad Lab primitives (ZG-1 through ZG-4).

Reusable, pure NumPy/PyTorch, zero-gradient geometric interpretability primitives
built on top of :mod:`chessfm.interp.platos_key` and :mod:`chessfm.interp.loop_dynamics`:

- **ZG-1 (Platonic Mind-Meld):** ``linear_interpolate_states``, ``slerp_preserve_norm``,
  ``compute_uncertainty_gate_signals``, ``fit_calibration_gate_thresholds``, and
  ``apply_uncertainty_gated_blend`` (calibration-only thresholds + paired matched-rate
  random gating controls).
- **ZG-2 (Latent Time-Travel):** ``fit_pure_uncentered_procrustes``,
  ``tune_ridge_lambda_cv``, ``extrapolate_loop_velocity``, ``compute_aitken_acceleration``,
  and ``compute_gap_recovery_pct`` (strictly guarded against ``gap <= 0`` sign flips).
- **ZG-3 (Min-k Surgical Steering):** ``compute_platonic_disagreement_scores``
  (donor-informed selector), ``paired_permutation_diff_pvalue`` (exact/Monte Carlo
  paired sign-flip test across multi-seed controls), ``evaluate_alpha_phase_transition``,
  and ``summarize_min_k_steering``.
- **ZG-4 (3x3 Coda Swap):** ``evaluate_coda_readout_metrics`` (tie-averaged Spearman
  rank correlation + raw unmasked legality rate) and ``evaluate_coda_swap_matrix``
  (routing all continuations via ``forward_from_graft`` with multi-seed Haar controls
  and explicit architectural remaining-block metadata).

All functions accept in-memory arrays/tensors/models directly with zero hardcoded
filesystem or temporary paths.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chessfm.eval.puzzles import estimate_puzzle_elo
from chessfm.interp.loop_dynamics import spearman_rank_correlation
from chessfm.interp.platos_key import (
    CanonicalPuzzlePlies,
    compare_conditions_on_subset,
    compute_dark_tactics_contingency,
    compute_orthogonality_error,
    compute_reconstruction_metrics,
    fit_platos_key,
    fit_random_orthogonal_key,
    fit_ridge_map,
    fit_unrotated_identity_key,
    forward_from_graft,
    holm_bonferroni_adjust,
    is_looped_model,
    parse_tap_index,
    score_puzzle_predictions_exact,
    wilson_proportion_ci,
)

DEFAULT_RIDGE_LAMBDA_GRID: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _as_numpy_f64(arr: np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        out = arr.detach().cpu().numpy()
    else:
        out = np.asarray(arr)
    if out.size == 0:
        raise ValueError(f"{name} must be non-empty")
    return np.asarray(out, dtype=np.float64)


def _as_numpy_f32(arr: np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        out = arr.detach().cpu().numpy()
    else:
        out = np.asarray(arr)
    if out.size == 0:
        raise ValueError(f"{name} must be non-empty")
    return np.asarray(out, dtype=np.float32)


def _masked_softmax_np(logits: np.ndarray, legal_masks: np.ndarray) -> np.ndarray:
    lg = torch.from_numpy(np.asarray(logits, dtype=np.float64))
    mk = torch.from_numpy(np.asarray(legal_masks, dtype=bool))
    has_any = mk.any(dim=-1, keepdim=True)
    eff = torch.where(has_any, mk, torch.ones_like(mk))
    masked = lg.masked_fill(~eff, -1e9)
    return F.softmax(masked, dim=-1).numpy()


def _wdl_probs_and_ev(wdl_logits: np.ndarray | torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    lg = _as_numpy_f64(wdl_logits, "wdl_logits")
    if lg.ndim != 2 or lg.shape[1] != 3:
        raise ValueError(f"wdl_logits must have shape (N, 3), got {lg.shape}")
    probs = F.softmax(torch.from_numpy(lg), dim=-1).numpy()
    ev = probs[:, 0] + 0.5 * probs[:, 1]
    return probs, ev


def _pearson_r(x: np.ndarray, y: np.ndarray, *, eps: float = 1e-12) -> float:
    xc = np.asarray(x, dtype=np.float64) - float(np.mean(x))
    yc = np.asarray(y, dtype=np.float64) - float(np.mean(y))
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if denom <= eps:
        return 0.0
    return float(np.clip(np.dot(xc, yc) / denom, -1.0, 1.0))


def _orthogonal_unit_vector(u: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Construct a deterministic unit vector orthogonal to each row vector in ``u``."""
    d = u.shape[-1]
    if d < 2:
        return np.zeros_like(u)
    min_idx = np.argmin(np.abs(u), axis=-1)
    basis = np.zeros_like(u)
    flat_basis = basis.reshape(-1, d)
    flat_basis[np.arange(flat_basis.shape[0]), min_idx.ravel()] = 1.0
    proj = np.sum(basis * u, axis=-1, keepdims=True) * u
    perp = basis - proj
    perp_norm = np.linalg.norm(perp, axis=-1, keepdims=True)
    return perp / np.maximum(perp_norm, eps)


def _remaining_block_metadata(
    model: nn.Module,
    tap: int | str,
    *,
    total_loops: int | None = None,
) -> dict[str, Any]:
    """Return exact architectural block-count metadata downstream of ``tap``."""
    tap_idx = parse_tap_index(tap)
    if is_looped_model(model):
        resolved_loops = (
            int(model.config.default_loops) if total_loops is None else int(total_loops)
        )
        rem_loops = max(resolved_loops - tap_idx, 0)
        core_layers = len(getattr(model, "core_blocks", ()))
        coda_layers = len(getattr(model, "coda_blocks", ()))
        return {
            "is_looped": True,
            "tap_index": tap_idx,
            "total_loops": resolved_loops,
            "remaining_core_loops": rem_loops,
            "remaining_core_blocks": rem_loops * core_layers,
            "coda_blocks": coda_layers,
            "total_remaining_transformer_blocks": rem_loops * core_layers + coda_layers,
        }
    n_layers = len(model.blocks)
    rem_blocks = max(n_layers - tap_idx, 0)
    return {
        "is_looped": False,
        "tap_index": tap_idx,
        "total_layers": n_layers,
        "remaining_core_loops": 0,
        "remaining_core_blocks": rem_blocks,
        "coda_blocks": 0,
        "total_remaining_transformer_blocks": rem_blocks,
    }


# ---------------------------------------------------------------------------
# ZG-1: Platonic Mind-Meld (Linear Blend, Norm-Preserving SLERP, Gating)
# ---------------------------------------------------------------------------


def linear_interpolate_states(
    h_base: np.ndarray | torch.Tensor,
    h_target: np.ndarray | torch.Tensor,
    alpha: float,
    *,
    chunk_size: int = 128,
) -> np.ndarray:
    """Compute float64-accumulated linear state interpolation ``(1 - alpha) h_base + alpha h_target``.

    Args:
        h_base: Base/recipient hidden states of arbitrary shape ``(N, ..., D)``.
        h_target: Target/mapped-donor hidden states with identical shape.
        alpha: Blend coefficient (typically in ``[0.0, 1.0]``; must be finite).
        chunk_size: Leading-axis chunk size for low-RAM processing.

    Returns:
        Contiguous ``float32`` interpolated hidden states.
    """
    if not math.isfinite(alpha):
        raise ValueError(f"alpha must be finite, got {alpha!r}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    base = _as_numpy_f32(h_base, "h_base")
    target = _as_numpy_f32(h_target, "h_target")
    if base.shape != target.shape:
        raise ValueError(f"Shape mismatch: h_base {base.shape} vs h_target {target.shape}")

    a_f = float(alpha)
    if a_f == 0.0:
        return np.ascontiguousarray(base, dtype=np.float32)
    if a_f == 1.0:
        return np.ascontiguousarray(target, dtype=np.float32)

    n = int(base.shape[0])
    out = np.empty(base.shape, dtype=np.float32)
    w0 = 1.0 - a_f
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        blk = w0 * np.asarray(base[start:end], dtype=np.float64) + a_f * np.asarray(
            target[start:end], dtype=np.float64
        )
        out[start:end] = blk.astype(np.float32)
    return out


def slerp_preserve_norm(
    h_base: np.ndarray | torch.Tensor,
    h_target: np.ndarray | torch.Tensor,
    alpha: float,
    *,
    eps: float = 1e-12,
    collinear_tol: float = 1e-6,
    chunk_size: int = 128,
) -> tuple[np.ndarray, float]:
    """Per-token spherical linear interpolation preserving exact ``||h_base||_2``.

    Handles all geometric corner cases without NaN/Inf or norm collapse:
    - ``alpha == 0.0`` returns an exact float32 copy of ``h_base`` with error ``0.0``.
    - Near-collinear positive pairs (``sin(theta) < collinear_tol`` and ``cos(theta) >= 0``)
      smoothly fall back to normalized linear interpolation.
    - Near-antipodal pairs (``sin(theta) < collinear_tol`` and ``cos(theta) < 0``,
      ``theta ~ pi``) rotate along a deterministic orthogonal great-circle geodesic
      ``cos(alpha * pi) u + sin(alpha * pi) w_perp`` so ``||out||_2 == ||h_base||_2``
      even at ``alpha = 0.5``.
    - Zero-norm base tokens (``||h_base||_2 <= eps``) remain zero.

    Returns:
        Tuple ``(blended_f32, max_abs_norm_err)``.
    """
    if not math.isfinite(alpha):
        raise ValueError(f"alpha must be finite, got {alpha!r}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if eps <= 0.0 or collinear_tol <= 0.0:
        raise ValueError("eps and collinear_tol must be strictly positive")

    base = _as_numpy_f32(h_base, "h_base")
    target = _as_numpy_f32(h_target, "h_target")
    if base.shape != target.shape:
        raise ValueError(f"Shape mismatch: h_base {base.shape} vs h_target {target.shape}")

    a_f = float(alpha)
    if a_f == 0.0:
        return np.ascontiguousarray(base, dtype=np.float32), 0.0

    n = int(base.shape[0])
    out = np.empty(base.shape, dtype=np.float32)
    max_norm_err = 0.0

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        a = np.asarray(base[start:end], dtype=np.float64)
        b = np.asarray(target[start:end], dtype=np.float64)

        norm_a = np.linalg.norm(a, axis=-1, keepdims=True)
        norm_b = np.linalg.norm(b, axis=-1, keepdims=True)
        zero_a = norm_a <= eps
        zero_b = norm_b <= eps

        u = np.where(zero_a, 0.0, a / np.maximum(norm_a, eps))
        v = np.where(zero_b, u, b / np.maximum(norm_b, eps))

        cos_theta = np.clip(np.sum(u * v, axis=-1, keepdims=True), -1.0, 1.0)
        theta = np.arccos(cos_theta)
        sin_theta = np.sin(theta)

        small_sin = sin_theta < collinear_tol
        antipodal = small_sin & (cos_theta < 0.0) & (~zero_a) & (~zero_b)
        collinear_pos = small_sin & (~antipodal)

        safe_sin = np.where(small_sin, 1.0, sin_theta)
        w0 = np.sin((1.0 - a_f) * theta) / safe_sin
        w1 = np.sin(a_f * theta) / safe_sin
        slerp_dir = w0 * u + w1 * v

        lin_dir = (1.0 - a_f) * u + a_f * v
        lin_norm = np.linalg.norm(lin_dir, axis=-1, keepdims=True)
        lin_dir = np.where(lin_norm > eps, lin_dir / np.maximum(lin_norm, eps), u)

        if np.any(antipodal):
            w_perp = _orthogonal_unit_vector(u, eps=eps)
            anti_dir = math.cos(a_f * math.pi) * u + math.sin(a_f * math.pi) * w_perp
        else:
            anti_dir = u

        unit_dir = np.where(antipodal, anti_dir, np.where(collinear_pos, lin_dir, slerp_dir))
        unit_norm = np.linalg.norm(unit_dir, axis=-1, keepdims=True)
        unit_dir = np.where(
            zero_a,
            0.0,
            np.where(unit_norm > eps, unit_dir / np.maximum(unit_norm, eps), u),
        )

        blk_out = (norm_a * unit_dir).astype(np.float32)
        out[start:end] = blk_out

        out_norm = np.linalg.norm(blk_out.astype(np.float64), axis=-1)
        err = float(np.max(np.abs(out_norm - norm_a[..., 0])))
        if err > max_norm_err:
            max_norm_err = err

    return out, float(max_norm_err)


def compute_uncertainty_gate_signals(
    pol_r4: np.ndarray | torch.Tensor,
    pol_r8: np.ndarray | torch.Tensor,
    wdl_r1: np.ndarray | torch.Tensor,
    wdl_r8: np.ndarray | torch.Tensor,
    legal_masks: np.ndarray | torch.Tensor,
) -> dict[str, np.ndarray]:
    """Compute recipient-only loop uncertainty signals for zero-gradient gating.

    Signals returned (each shape ``(N,)`` float64):
    - ``value_swing_v8_v1``: ``|V_8 - V_1|`` from WDL expected scores.
    - ``policy_entropy_r8``: legal-masked Shannon entropy ``-sum(p_8 log p_8)``.
    - ``loop_flip_r4_r8``: binary indicator ``argmax(p_4) != argmax(p_8)``.
    - ``policy_js_r4_r8``: Jensen-Shannon divergence between legal-masked ``p_4`` and ``p_8``.
    """
    p4_lg = _as_numpy_f64(pol_r4, "pol_r4")
    p8_lg = _as_numpy_f64(pol_r8, "pol_r8")
    mk = np.asarray(
        legal_masks.detach().cpu().numpy()
        if isinstance(legal_masks, torch.Tensor)
        else legal_masks,
        dtype=bool,
    )
    if p4_lg.ndim != 2 or p8_lg.shape != p4_lg.shape or mk.shape != p4_lg.shape:
        raise ValueError(
            f"pol_r4 {p4_lg.shape}, pol_r8 {p8_lg.shape}, and legal_masks {mk.shape} "
            "must all share shape (N, V)"
        )

    _, v1 = _wdl_probs_and_ev(wdl_r1)
    _, v8 = _wdl_probs_and_ev(wdl_r8)
    if v1.shape[0] != p4_lg.shape[0] or v8.shape[0] != p4_lg.shape[0]:
        raise ValueError(
            f"Row count mismatch: policy has {p4_lg.shape[0]} rows vs "
            f"wdl_r1 {v1.shape[0]}, wdl_r8 {v8.shape[0]}"
        )

    p4 = _masked_softmax_np(p4_lg, mk)
    p8 = _masked_softmax_np(p8_lg, mk)

    loop_flip = (np.argmax(p4, axis=-1) != np.argmax(p8, axis=-1)).astype(np.float64)

    p8_safe = np.clip(p8, 1e-15, 1.0)
    policy_entropy_r8 = -np.sum(np.where(p8 > 0.0, p8 * np.log(p8_safe), 0.0), axis=-1)

    m = 0.5 * (p4 + p8)
    m_safe = np.clip(m, 1e-15, 1.0)
    p4_safe = np.clip(p4, 1e-15, 1.0)
    kl_4_m = np.sum(np.where(p4 > 0.0, p4 * (np.log(p4_safe) - np.log(m_safe)), 0.0), axis=-1)
    kl_8_m = np.sum(np.where(p8 > 0.0, p8 * (np.log(p8_safe) - np.log(m_safe)), 0.0), axis=-1)
    policy_js_r4_r8 = np.maximum(0.5 * (kl_4_m + kl_8_m), 0.0)

    value_swing_v8_v1 = np.abs(v8 - v1)

    return {
        "value_swing_v8_v1": value_swing_v8_v1,
        "policy_entropy_r8": policy_entropy_r8,
        "loop_flip_r4_r8": loop_flip,
        "policy_js_r4_r8": policy_js_r4_r8,
    }


def fit_calibration_gate_thresholds(
    calib_signals: Mapping[str, np.ndarray | torch.Tensor],
    *,
    trigger_rates: Sequence[float] = (0.1, 0.2, 0.3, 0.5),
    binary_signals: Sequence[str] = ("loop_flip_r4_r8",),
) -> dict[str, dict[str, dict[str, float | None]]]:
    """Fit uncertainty gate thresholds strictly on calibration-only signals (zero eval leakage).

    For each continuous signal and target trigger rate ``p in trigger_rates``, sets
    ``threshold = quantile(calib_signal, 1 - p)`` and records the empirical
    ``calib_trigger_rate = mean(calib_signal >= threshold)``. For binary signals
    (default ``"loop_flip_r4_r8"``), records a single ``"binary_flip"`` trigger at
    ``threshold = 0.5``.
    """
    if not calib_signals:
        raise ValueError("calib_signals must be non-empty")
    for pt in trigger_rates:
        if not (0.0 < float(pt) < 1.0):
            raise ValueError(f"Each trigger_rate must be in (0, 1), got {pt!r}")

    binary_set = set(binary_signals)
    fitted: dict[str, dict[str, dict[str, float | None]]] = {}
    for sig_name, raw_vals in calib_signals.items():
        vals = _as_numpy_f64(raw_vals, f"calib_signals[{sig_name!r}]").ravel()
        fitted[sig_name] = {}
        if sig_name in binary_set:
            fitted[sig_name]["binary_flip"] = {
                "threshold": 0.5,
                "target_rate": None,
                "calib_trigger_rate": float(np.mean(vals >= 0.5)),
            }
        else:
            for pt in trigger_rates:
                pt_f = float(pt)
                tau = float(np.quantile(vals, 1.0 - pt_f))
                fitted[sig_name][f"p{pt_f:.1f}"] = {
                    "threshold": tau,
                    "target_rate": pt_f,
                    "calib_trigger_rate": float(np.mean(vals >= tau)),
                }
    return fitted


def apply_uncertainty_gated_blend(
    base_logits: np.ndarray | torch.Tensor,
    graft_logits: np.ndarray | torch.Tensor,
    eval_signal: np.ndarray | torch.Tensor,
    *,
    threshold: float,
    calib_trigger_rate: float | None = None,
    bundle: CanonicalPuzzlePlies | None = None,
    native_recip_solved: np.ndarray | None = None,
    native_donor_solved: np.ndarray | None = None,
    random_seeds: int = 20,
    seed_offset: int = 1000,
    n_permutations: int = 10_000,
    perm_seed: int = 2026,
) -> dict[str, Any]:
    """Apply a calibration-thresholded uncertainty gate and compare against matched-rate random gating.

    When ``bundle`` is provided, scores both the uncertainty-gated logits and
    ``random_seeds`` matched-rate random-gating controls (each triggering the exact
    same number of plies ``n_triggered`` uniformly without replacement), and computes
    a direct paired permutation test (`paired_permutation_diff_pvalue`) plus per-seed
    paired McNemar summary of gated accuracy vs matched-rate random gating.
    """
    base = _as_numpy_f32(base_logits, "base_logits")
    graft = _as_numpy_f32(graft_logits, "graft_logits")
    sig = _as_numpy_f64(eval_signal, "eval_signal").ravel()

    if base.ndim != 2 or graft.shape != base.shape:
        raise ValueError(
            f"base_logits {base.shape} and graft_logits {graft.shape} must share shape (N, V)"
        )
    if sig.shape[0] != base.shape[0]:
        raise ValueError(f"eval_signal length ({sig.shape[0]}) != logits rows ({base.shape[0]})")
    if not math.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold!r}")

    trigger_mask = sig >= float(threshold)
    n_total = int(sig.shape[0])
    n_triggered = int(np.sum(trigger_mask))
    eval_rate = float(n_triggered / n_total)
    gated_logits = np.where(trigger_mask[:, None], graft, base)

    result: dict[str, Any] = {
        "threshold": float(threshold),
        "n_triggered": n_triggered,
        "n_total": n_total,
        "eval_trigger_rate": eval_rate,
        "calib_trigger_rate": float(calib_trigger_rate) if calib_trigger_rate is not None else None,
        "rate_shift_pp": (
            float((eval_rate - float(calib_trigger_rate)) * 100.0)
            if calib_trigger_rate is not None
            else None
        ),
        "trigger_mask": trigger_mask,
        "gated_logits": gated_logits,
    }

    if bundle is None:
        return result

    if random_seeds < 1:
        raise ValueError(f"random_seeds must be >= 1, got {random_seeds}")

    scored_gated = score_puzzle_predictions_exact(gated_logits, bundle)
    gated_solved = scored_gated["solved_full"]
    gated_ply1 = scored_gated["solved_first_move"]
    n_puzzles = bundle.num_puzzles

    if native_recip_solved is None:
        recip_solved = score_puzzle_predictions_exact(base, bundle)["solved_full"]
    else:
        recip_solved = np.asarray(native_recip_solved, dtype=bool)

    contingency_vs_recip = compute_dark_tactics_contingency(
        recip_solved,
        gated_solved,
        donor_solved=native_donor_solved,
    )

    # Matched-rate random gating control across ``random_seeds``
    rand_solved_rows: list[np.ndarray] = []
    rand_accs: list[float] = []
    per_seed_mcnemar_vs_rand: list[dict[str, Any]] = []
    all_mask = np.ones(n_puzzles, dtype=bool)

    for rs in range(random_seeds):
        rng = np.random.default_rng(int(seed_offset) + rs)
        rmask = np.zeros(n_total, dtype=bool)
        if n_triggered > 0:
            rmask[rng.choice(n_total, size=n_triggered, replace=False)] = True
        rpol = np.where(rmask[:, None], graft, base)
        r_solved = score_puzzle_predictions_exact(rpol, bundle)["solved_full"]
        rand_solved_rows.append(r_solved)
        rand_accs.append(float(np.mean(r_solved)))
        cmp_r = compare_conditions_on_subset(
            gated_solved, r_solved, all_mask, direction="a_greater_than_b"
        )
        per_seed_mcnemar_vs_rand.append({"seed": int(seed_offset) + rs, **cmp_r})

    rand_mat = np.stack([r.astype(np.float64) for r in rand_solved_rows], axis=0)
    mean_rand_per_puzzle = np.mean(rand_mat, axis=0)
    paired_perm = paired_permutation_diff_pvalue(
        gated_solved.astype(np.float64),
        mean_rand_per_puzzle,
        n_permutations=n_permutations,
        seed=perm_seed,
    )
    seed_p_two = [float(c["p_two_sided"]) for c in per_seed_mcnemar_vs_rand]
    seed_p_one = [float(c["p_one_sided"]) for c in per_seed_mcnemar_vs_rand]

    result.update(
        {
            "gated_acc_full": wilson_proportion_ci(int(np.sum(gated_solved)), n_puzzles),
            "gated_acc_ply1": wilson_proportion_ci(int(np.sum(gated_ply1)), n_puzzles),
            "contingency_vs_recipient": contingency_vs_recip,
            "matched_rate_random_gating": {
                "n_seeds": int(random_seeds),
                "acc_mean": float(np.mean(rand_accs)),
                "acc_std": float(np.std(rand_accs, ddof=0)),
                "delta_vs_random_pp": float(
                    (float(np.mean(gated_solved)) - float(np.mean(rand_accs))) * 100.0
                ),
                "paired_permutation_vs_random": paired_perm,
                "mcnemar_median_p_two_sided": float(np.median(seed_p_two)),
                "mcnemar_median_p_one_sided": float(np.median(seed_p_one)),
                "mcnemar_min_p_two_sided": float(np.min(seed_p_two)),
                "mcnemar_max_p_two_sided": float(np.max(seed_p_two)),
            },
        }
    )
    return result


# ---------------------------------------------------------------------------
# ZG-2: Latent Time-Travel (Pure Procrustes, Ridge CV, Velocity, Aitken)
# ---------------------------------------------------------------------------


def fit_pure_uncentered_procrustes(
    x_src: np.ndarray | torch.Tensor,
    x_dst: np.ndarray | torch.Tensor,
    *,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Fit pure uncentered Orthogonal/Semi-Orthogonal Procrustes rotation ``R = U V^T``.

    Minimizes ``||X_src R - X_dst||_F`` subject to ``R^T R = I`` (if ``d_src >= d_dst``)
    or ``R R^T = I`` (if ``d_src < d_dst``) with zero mean-centering and unit scale.
    """
    a = _as_numpy_f64(x_src, "x_src")
    b = _as_numpy_f64(x_dst, "x_dst")
    if a.ndim < 2 or b.ndim < 2:
        raise ValueError(f"Expected >= 2D arrays, got {a.shape} and {b.shape}")
    a2 = a.reshape(-1, a.shape[-1])
    b2 = b.reshape(-1, b.shape[-1])
    if a2.shape[0] != b2.shape[0]:
        raise ValueError(f"Token count mismatch: {a2.shape[0]} vs {b2.shape[0]}")

    u, s, vt = np.linalg.svd(a2.T @ b2, full_matrices=False)
    rot = np.ascontiguousarray(u @ vt, dtype=np.float64)
    ortho_err = compute_orthogonality_error(rot)
    pred = a2 @ rot
    fit_m = compute_reconstruction_metrics(pred, b2, eps=eps)
    return {
        "rotation": rot,
        "singular_values": np.ascontiguousarray(s, dtype=np.float64),
        "orthogonality_error": float(ortho_err),
        "fit_r2": float(fit_m["r2"]),
        "fit_cosine": float(fit_m["cosine"]),
        "fit_mse": float(fit_m["mse"]),
        "fit_relative_l2": float(fit_m["relative_l2"]),
    }


def tune_ridge_lambda_cv(
    cal_src: np.ndarray | torch.Tensor,
    cal_dst: np.ndarray | torch.Tensor,
    *,
    lambdas: Sequence[float] = DEFAULT_RIDGE_LAMBDA_GRID,
    val_fraction: float = 0.2,
    seed: int = 12345,
) -> dict[str, Any]:
    """Tune unconstrained Ridge ``lambda`` strictly on an internal calibration split.

    Splits calibration samples along axis 0 (board level) so no squares from a held-out
    calibration board leak into the training fold, picks the lowest validation MSE
    ``best_lambda``, and refits :func:`fit_ridge_map` on all calibration boards.
    """
    src = _as_numpy_f64(cal_src, "cal_src")
    dst = _as_numpy_f64(cal_dst, "cal_dst")
    if src.ndim < 2 or dst.ndim < 2 or src.shape[:-1] != dst.shape[:-1]:
        raise ValueError(f"Invalid calibration shapes: {src.shape} vs {dst.shape}")
    n_boards = int(src.shape[0])
    if n_boards < 5:
        raise ValueError(f"Need at least 5 calibration boards for CV split, got {n_boards}")
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction!r}")
    if not lambdas:
        raise ValueError("lambdas must be non-empty")
    for lam in lambdas:
        if lam < 0.0 or not math.isfinite(lam):
            raise ValueError(f"Every lambda must be finite and >= 0, got {lam!r}")

    n_val = max(1, min(n_boards - 1, int(round(n_boards * val_fraction))))
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_boards)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    x_tr = src[tr_idx].reshape(-1, src.shape[-1])
    y_tr = dst[tr_idx].reshape(-1, dst.shape[-1])
    x_va = src[val_idx].reshape(-1, src.shape[-1])
    y_va = dst[val_idx].reshape(-1, dst.shape[-1])

    mu_x = x_tr.mean(axis=0)
    mu_y = y_tr.mean(axis=0)
    xc_tr = x_tr - mu_x
    yc_tr = y_tr - mu_y
    xc_va = x_va - mu_x

    gram_base = xc_tr.T @ xc_tr
    rhs = xc_tr.T @ yc_tr
    eye = np.eye(xc_tr.shape[1], dtype=np.float64)

    sweep: list[dict[str, float]] = []
    best_lam = float(lambdas[0])
    best_mse = float("inf")
    for lam in lambdas:
        lam_f = float(lam)
        if lam_f == 0.0:
            w, _, _, _ = np.linalg.lstsq(xc_tr, yc_tr, rcond=None)
        else:
            w = np.linalg.solve(gram_base + lam_f * eye, rhs)
        pred_va = mu_y + (xc_va @ w)
        m_va = compute_reconstruction_metrics(pred_va, y_va)
        sweep.append(
            {
                "lambda": lam_f,
                "calib_val_mse": float(m_va["mse"]),
                "calib_val_r2": float(m_va["r2"]),
                "calib_val_cosine": float(m_va["cosine"]),
            }
        )
        if m_va["mse"] < best_mse:
            best_mse = float(m_va["mse"])
            best_lam = lam_f

    final_map = fit_ridge_map(src, dst, ridge_lambda=best_lam)
    return {
        "best_lambda": best_lam,
        "best_calib_val_mse": best_mse,
        "n_calib_train": int(tr_idx.size),
        "n_calib_val": int(val_idx.size),
        "lambda_sweep": sweep,
        "transform": final_map,
    }


def extrapolate_loop_velocity(
    h_prev: np.ndarray | torch.Tensor,
    h_curr: np.ndarray | torch.Tensor,
    beta: float,
) -> np.ndarray:
    """Zero-fit linear latent velocity extrapolation ``h_curr + beta * (h_curr - h_prev)``."""
    if not math.isfinite(beta):
        raise ValueError(f"beta must be finite, got {beta!r}")
    prev = _as_numpy_f64(h_prev, "h_prev")
    curr = _as_numpy_f64(h_curr, "h_curr")
    if prev.shape != curr.shape:
        raise ValueError(f"Shape mismatch: h_prev {prev.shape} vs h_curr {curr.shape}")
    out = curr + float(beta) * (curr - prev)
    return np.ascontiguousarray(out, dtype=np.float32)


def compute_aitken_acceleration(
    h_prev2: np.ndarray | torch.Tensor,
    h_prev1: np.ndarray | torch.Tensor,
    h_curr: np.ndarray | torch.Tensor,
    *,
    eps: float = 1e-6,
    elem_cap_mult: float = 2.0,
    vec_gamma_range: tuple[float, float] = (-2.0, 4.0),
    chunk_size: int = 256,
) -> dict[str, tuple[np.ndarray, dict[str, Any]]]:
    """Compute elementwise and vector (Anderson-1 / MPE) Aitken Delta^2 acceleration.

    Given three consecutive latent iterates ``(h_prev2, h_prev1, h_curr)`` with
    ``d1 = h_prev1 - h_prev2``, ``d2 = h_curr - h_prev1``, and ``dd = d2 - d1``:
    - ``aitken_elementwise_raw``: ``h_curr - d2^2 / dd`` where ``|dd| > eps``, else ``h_curr``.
    - ``aitken_elementwise_clamped``: elementwise step clamped to ``[-cap * |d2|, +cap * |d2|]``.
    - ``aitken_vector_mpe``: ``h_curr + gamma * d2`` with ``gamma = -<d2, dd> / ||dd||^2``
      (``gamma = 0`` when ``||dd||^2 <= eps``).
    - ``aitken_vector_mpe_clamped``: ``gamma`` clamped to ``vec_gamma_range``.

    Guaranteed finite (zero NaN/Inf) even on fixed-point / zero-denominator inputs.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps!r}")
    if elem_cap_mult < 0.0:
        raise ValueError(f"elem_cap_mult must be >= 0, got {elem_cap_mult!r}")
    if vec_gamma_range[0] > vec_gamma_range[1]:
        raise ValueError(f"Invalid vec_gamma_range: {vec_gamma_range!r}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    x0 = _as_numpy_f32(h_prev2, "h_prev2")
    x1 = _as_numpy_f32(h_prev1, "h_prev1")
    x2 = _as_numpy_f32(h_curr, "h_curr")
    if x0.shape != x1.shape or x1.shape != x2.shape:
        raise ValueError(f"Shape mismatch: {x0.shape}, {x1.shape}, {x2.shape}")

    n = int(x2.shape[0])
    shape = x2.shape
    h_elem_raw = np.empty(shape, dtype=np.float32)
    h_elem_clamped = np.empty(shape, dtype=np.float32)
    h_vec_raw = np.empty(shape, dtype=np.float32)
    h_vec_clamped = np.empty(shape, dtype=np.float32)

    valid_count = 0
    total_elems = 0
    max_abs_step = 0.0
    gamma_chunks: list[np.ndarray] = []
    abs_step_chunks: list[np.ndarray] = []

    g_lo, g_hi = float(vec_gamma_range[0]), float(vec_gamma_range[1])

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        h0 = x0[start:end].astype(np.float64)
        h1 = x1[start:end].astype(np.float64)
        h2 = x2[start:end].astype(np.float64)
        d1 = h1 - h0
        d2 = h2 - h1
        dd = d2 - d1

        valid_elem = np.abs(dd) > eps
        raw_step = np.zeros_like(h2)
        raw_step[valid_elem] = -(d2[valid_elem] * d2[valid_elem]) / dd[valid_elem]
        h_elem_raw[start:end] = (h2 + raw_step).astype(np.float32)

        cap = float(elem_cap_mult) * np.abs(d2)
        h_elem_clamped[start:end] = (h2 + np.clip(raw_step, -cap, cap)).astype(np.float32)

        dd_norm2 = np.sum(dd * dd, axis=-1, keepdims=True)
        dot_d2_dd = np.sum(d2 * dd, axis=-1, keepdims=True)
        gamma = np.where(dd_norm2 > eps, -dot_d2_dd / np.maximum(dd_norm2, eps), 0.0)
        h_vec_raw[start:end] = (h2 + gamma * d2).astype(np.float32)
        h_vec_clamped[start:end] = (h2 + np.clip(gamma, g_lo, g_hi) * d2).astype(np.float32)

        valid_count += int(np.sum(valid_elem))
        total_elems += int(valid_elem.size)
        abs_rs = np.abs(raw_step)
        max_abs_step = max(max_abs_step, float(np.max(abs_rs)))
        stride = max(1, abs_rs.size // 4096)
        abs_step_chunks.append(abs_rs.ravel()[::stride])
        gamma_chunks.append(gamma.ravel())

    gammas = np.concatenate(gamma_chunks)
    step_samp = np.concatenate(abs_step_chunks)
    diag_raw = {
        "frac_valid_denom": float(valid_count / max(total_elems, 1)),
        "median_abs_step": float(np.median(step_samp)),
        "p99_abs_step": float(np.percentile(step_samp, 99.0)),
        "max_abs_step": float(max_abs_step),
    }
    diag_vec = {
        "mean_gamma": float(np.mean(gammas)),
        "median_gamma": float(np.median(gammas)),
        "p05_gamma": float(np.percentile(gammas, 5.0)),
        "p95_gamma": float(np.percentile(gammas, 95.0)),
        "frac_gamma_positive": float(np.mean(gammas > 0.0)),
    }
    return {
        "aitken_elementwise_raw": (h_elem_raw, diag_raw),
        "aitken_elementwise_clamped": (h_elem_clamped, {"cap_mult": float(elem_cap_mult)}),
        "aitken_vector_mpe": (h_vec_raw, diag_vec),
        "aitken_vector_mpe_clamped": (
            h_vec_clamped,
            {**diag_vec, "clamp_range": [g_lo, g_hi]},
        ),
    }


def compute_gap_recovery_pct(
    acc_op: float,
    acc_src: float,
    acc_dst: float,
    *,
    min_positive_gap: float = 1e-6,
) -> float | None:
    """Compute percent of positive ``(acc_dst - acc_src)`` gap recovered by ``acc_op``.

    Returns ``None`` whenever ``acc_dst - acc_src <= min_positive_gap`` so that
    near-zero or sign-flipped gaps (such as ``r6 > r8``) can never produce spurious
    positive sign-flip explosions (e.g. ``+24,366%`` for a catastrophic drop).
    """
    if min_positive_gap < 0.0 or not math.isfinite(min_positive_gap):
        raise ValueError(f"min_positive_gap must be finite and >= 0, got {min_positive_gap!r}")
    gap = float(acc_dst) - float(acc_src)
    if not (math.isfinite(acc_op) and math.isfinite(gap)):
        return None
    if gap <= float(min_positive_gap):
        return None
    return float(100.0 * (float(acc_op) - float(acc_src)) / gap)


# ---------------------------------------------------------------------------
# ZG-3: Min-k Surgical Steering (Disagreement, Paired Permutation, Phase)
# ---------------------------------------------------------------------------


def compute_platonic_disagreement_scores(
    mapped_donor_states: np.ndarray | torch.Tensor,
    recipient_states: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Compute donor-informed per-square L2 disagreement ``||T(h_donor) - h_recipient||_2``.

    Note on selector information regime: unlike ``compute_per_square_loop_delta``
    (which is strictly **donor-free** and uses only recipient loop states), this
    selector uses the mapped donor representation and must therefore be labeled as
    **donor-informed** in scientific comparisons.

    Args:
        mapped_donor_states: Mapped donor states of shape ``(B, S, D)``.
        recipient_states: Recipient states of shape ``(B, S, D)``.

    Returns:
        ``float64`` disagreement score array of shape ``(B, S)``.
    """
    d_arr = _as_numpy_f64(mapped_donor_states, "mapped_donor_states")
    r_arr = _as_numpy_f64(recipient_states, "recipient_states")
    if d_arr.ndim != 3 or r_arr.shape != d_arr.shape:
        raise ValueError(
            f"mapped_donor_states {d_arr.shape} and recipient_states {r_arr.shape} "
            "must both have shape (B, S, D)"
        )
    diff = d_arr - r_arr
    return np.ascontiguousarray(np.linalg.norm(diff, axis=-1), dtype=np.float64)


def paired_permutation_diff_pvalue(
    a: Sequence[float | int | bool] | np.ndarray | torch.Tensor,
    b: Sequence[float | int | bool] | np.ndarray | torch.Tensor,
    *,
    n_permutations: int = 10_000,
    seed: int = 2026,
    exact_max_nonzero: int = 14,
) -> dict[str, Any]:
    """Paired sign-flip permutation test on ``d_i = a_i - b_i`` across matched items.

    Replaces unpaired Mann-Whitney U or single-seed Holm comparisons when comparing
    a selector against multi-seed random controls (where ``b_i`` is the per-puzzle
    mean across random seeds).

    When ``n_nonzero <= exact_max_nonzero``, enumerates all ``2^n_nonzero`` sign flips
    exactly; otherwise uses deterministic vectorized Monte Carlo with Phipson-Smyth
    ``(count + 1) / (n_permutations + 1)`` exact p-value correction.
    """
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}")
    a_arr = _as_numpy_f64(
        a if isinstance(a, (np.ndarray, torch.Tensor)) else np.asarray(a, dtype=np.float64), "a"
    ).ravel()
    b_arr = _as_numpy_f64(
        b if isinstance(b, (np.ndarray, torch.Tensor)) else np.asarray(b, dtype=np.float64), "b"
    ).ravel()
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"Length mismatch: a ({a_arr.size}) vs b ({b_arr.size})")

    diffs = a_arr - b_arr
    n_paired = int(diffs.size)
    nz = diffs[np.abs(diffs) > 1e-15]
    n_nonzero = int(nz.size)
    obs_mean = float(np.mean(diffs))
    obs_sum = float(np.sum(diffs))

    if n_nonzero == 0:
        return {
            "mean_diff": 0.0,
            "sum_diff": 0.0,
            "n_paired": n_paired,
            "n_nonzero": 0,
            "exact": True,
            "n_permutations": 1,
            "p_one_sided_greater": 1.0,
            "p_one_sided_less": 1.0,
            "p_two_sided": 1.0,
        }

    tol = 1e-12 * float(np.sum(np.abs(nz)))
    if n_nonzero <= exact_max_nonzero:
        n_total = 1 << n_nonzero
        bits = (
            np.arange(n_total, dtype=np.uint32)[:, None] >> np.arange(n_nonzero, dtype=np.uint32)
        ) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_sums = signs @ nz
        p_greater = float(np.mean(perm_sums >= obs_sum - tol))
        p_less = float(np.mean(perm_sums <= obs_sum + tol))
        p_two = float(np.mean(np.abs(perm_sums) >= abs(obs_sum) - tol))
        return {
            "mean_diff": obs_mean,
            "sum_diff": obs_sum,
            "n_paired": n_paired,
            "n_nonzero": n_nonzero,
            "exact": True,
            "n_permutations": int(n_total),
            "p_one_sided_greater": min(max(p_greater, 0.0), 1.0),
            "p_one_sided_less": min(max(p_less, 0.0), 1.0),
            "p_two_sided": min(max(p_two, 0.0), 1.0),
        }

    rng = np.random.default_rng(int(seed))
    count_greater = 0
    count_less = 0
    count_two = 0
    chunk = 2000
    remaining = int(n_permutations)
    while remaining > 0:
        cur = min(chunk, remaining)
        signs = rng.choice((-1.0, 1.0), size=(cur, n_nonzero))
        perm_sums = signs @ nz
        count_greater += int(np.sum(perm_sums >= obs_sum - tol))
        count_less += int(np.sum(perm_sums <= obs_sum + tol))
        count_two += int(np.sum(np.abs(perm_sums) >= abs(obs_sum) - tol))
        remaining -= cur

    denom = float(n_permutations + 1)
    return {
        "mean_diff": obs_mean,
        "sum_diff": obs_sum,
        "n_paired": n_paired,
        "n_nonzero": n_nonzero,
        "exact": False,
        "n_permutations": int(n_permutations),
        "p_one_sided_greater": float((count_greater + 1) / denom),
        "p_one_sided_less": float((count_less + 1) / denom),
        "p_two_sided": float((count_two + 1) / denom),
    }


def evaluate_alpha_phase_transition(
    solved_full_by_alpha: Mapping[float, Sequence[bool] | np.ndarray],
    *,
    solved_ply1_by_alpha: Mapping[float, Sequence[bool] | np.ndarray] | None = None,
    expected_prob_by_alpha: Mapping[float, Sequence[float] | np.ndarray] | None = None,
) -> dict[str, Any]:
    """Summarize continuous ``alpha`` phase transitions, first-solve thresholds, and monotonicity."""
    if not solved_full_by_alpha:
        raise ValueError("solved_full_by_alpha must be non-empty")

    alphas = sorted(float(a) for a in solved_full_by_alpha)
    lookup_full = {
        float(k): np.asarray(v, dtype=bool).ravel() for k, v in solved_full_by_alpha.items()
    }
    n_puzzles = int(lookup_full[alphas[0]].size)
    if n_puzzles == 0:
        raise ValueError("solved_full arrays must be non-empty")
    for a in alphas:
        if lookup_full[a].size != n_puzzles:
            raise ValueError(
                f"Inconsistent puzzle count at alpha={a}: {lookup_full[a].size} vs {n_puzzles}"
            )

    lookup_ply1 = (
        {float(k): np.asarray(v, dtype=bool).ravel() for k, v in solved_ply1_by_alpha.items()}
        if solved_ply1_by_alpha is not None
        else None
    )
    lookup_prob = (
        {
            float(k): np.asarray(v, dtype=np.float64).ravel()
            for k, v in expected_prob_by_alpha.items()
        }
        if expected_prob_by_alpha is not None
        else None
    )

    first_solve_full = np.full(n_puzzles, np.nan, dtype=np.float64)
    first_solve_ply1 = np.full(n_puzzles, np.nan, dtype=np.float64)
    by_alpha: dict[str, dict[str, Any]] = {}
    rates_full: list[float] = []

    for a in alphas:
        a_key = f"{a:.3g}"
        sf = lookup_full[a]
        newly_full = sf & np.isnan(first_solve_full)
        first_solve_full[newly_full] = a
        ci_full = wilson_proportion_ci(int(np.sum(sf)), n_puzzles)
        rates_full.append(float(ci_full["rate"]))

        row: dict[str, Any] = {
            "alpha": a,
            "solved_full": ci_full,
        }
        if lookup_ply1 is not None and a in lookup_ply1:
            sp1 = lookup_ply1[a]
            if sp1.size != n_puzzles:
                raise ValueError(f"Inconsistent ply1 length at alpha={a}")
            newly_p1 = sp1 & np.isnan(first_solve_ply1)
            first_solve_ply1[newly_p1] = a
            row["solved_ply1"] = wilson_proportion_ci(int(np.sum(sp1)), n_puzzles)
        if lookup_prob is not None and a in lookup_prob:
            probs = lookup_prob[a]
            row["mean_expected_move_prob"] = float(np.mean(probs))
            row["median_expected_move_prob"] = float(np.median(probs))
        by_alpha[a_key] = row

    # Monotonicity & steepest step analysis
    non_monotonic_steps: list[dict[str, float]] = []
    max_drop = 0.0
    steepest_gain = float("-inf")
    steepest_interval: tuple[float, float] | None = None
    for idx in range(len(alphas) - 1):
        delta = rates_full[idx + 1] - rates_full[idx]
        if delta < -1e-12:
            drop = -delta
            max_drop = max(max_drop, drop)
            non_monotonic_steps.append(
                {
                    "alpha_from": alphas[idx],
                    "alpha_to": alphas[idx + 1],
                    "delta_pp": float(delta * 100.0),
                }
            )
        if delta > steepest_gain:
            steepest_gain = delta
            steepest_interval = (alphas[idx], alphas[idx + 1])

    valid_full = first_solve_full[~np.isnan(first_solve_full)]
    valid_p1 = first_solve_ply1[~np.isnan(first_solve_ply1)]
    return {
        "n_puzzles": n_puzzles,
        "alpha_grid": alphas,
        "by_alpha": by_alpha,
        "phase_transition_summary": {
            "n_ever_solved_full": int(valid_full.size),
            "mean_alpha_star_full": float(np.mean(valid_full)) if valid_full.size else None,
            "median_alpha_star_full": float(np.median(valid_full)) if valid_full.size else None,
            "mean_alpha_star_ply1": float(np.mean(valid_p1)) if valid_p1.size else None,
            "median_alpha_star_ply1": float(np.median(valid_p1)) if valid_p1.size else None,
            "histogram_alpha_star_full": {
                f"{a:.3g}": int(np.sum(np.isclose(valid_full, a))) for a in alphas
            },
            "is_monotonic_nondecreasing_full": len(non_monotonic_steps) == 0,
            "max_single_step_drop_pp": float(max_drop * 100.0),
            "non_monotonic_steps": non_monotonic_steps,
            "total_gain_pp": float((rates_full[-1] - rates_full[0]) * 100.0),
            "steepest_alpha_interval": list(steepest_interval) if steepest_interval else None,
            "steepest_step_gain_pp": (
                float(steepest_gain * 100.0) if steepest_interval is not None else 0.0
            ),
        },
    }


def summarize_min_k_steering(
    native_solved: Sequence[bool] | np.ndarray,
    donor_solved: Sequence[bool] | np.ndarray,
    all64_solved: Sequence[bool] | np.ndarray,
    selector_solved_by_k: Mapping[int, Sequence[bool] | np.ndarray],
    random_solved_by_k: Mapping[int, Sequence[Sequence[bool] | np.ndarray]],
    *,
    bottom_k_solved_by_k: Mapping[int, Sequence[bool] | np.ndarray] | None = None,
    selector_info_regime: str = "donor_free",
    n_permutations: int = 10_000,
    perm_seed: int = 2026,
) -> dict[str, Any]:
    """Summarize Min-k surgical steering with multi-seed paired permutation & Holm tests.

    Unlike single-seed Holm or unpaired Mann-Whitney U, compares the selector against
    ALL random control seeds on matched puzzles via:
    1. Per-seed exact McNemar + median across seeds (``median_p_two_sided``), and
    2. Paired sign-flip permutation test (`paired_permutation_diff_pvalue`) of
       ``selector_solved - mean_random_solved`` on both ``native_fail`` and all puzzles,
    followed by Holm-Bonferroni correction across the ``k`` grid.
    """
    if selector_info_regime not in ("donor_free", "donor_informed"):
        raise ValueError(
            "selector_info_regime must be 'donor_free' or 'donor_informed', "
            f"got {selector_info_regime!r}"
        )
    nat = np.asarray(native_solved, dtype=bool).ravel()
    don = np.asarray(donor_solved, dtype=bool).ravel()
    a64 = np.asarray(all64_solved, dtype=bool).ravel()
    n = int(nat.size)
    if n == 0 or don.size != n or a64.size != n:
        raise ValueError(
            "native_solved, donor_solved, and all64_solved must have identical non-zero length"
        )
    if not selector_solved_by_k:
        raise ValueError("selector_solved_by_k must be non-empty")

    all_mask = np.ones(n, dtype=bool)
    native_fail_mask = ~nat
    native_pass_mask = nat

    ks = sorted(int(k) for k in selector_solved_by_k)
    by_k: dict[str, dict[str, Any]] = {}
    p_vs_native: dict[str, float] = {}
    p_vs_rand_fail_perm: dict[str, float] = {}
    p_vs_rand_fail_median_mcnemar: dict[str, float] = {}
    p_vs_bottom_fail: dict[str, float] = {}

    for k in ks:
        k_key = f"k{k}"
        sel = np.asarray(selector_solved_by_k[k], dtype=bool).ravel()
        if sel.size != n:
            raise ValueError(f"selector_solved_by_k[{k}] length ({sel.size}) != {n}")

        ct = compute_dark_tactics_contingency(nat, sel, donor_solved=don)
        p_vs_native[k_key] = float(ct["mcnemar_net"]["p_two_sided"])

        cmp_all64_net = compare_conditions_on_subset(
            sel, a64, all_mask, direction="a_greater_than_b"
        )
        cmp_all64_ret = compare_conditions_on_subset(
            sel, a64, native_pass_mask, direction="a_greater_than_b"
        )
        cmp_all64_rec = compare_conditions_on_subset(
            sel, a64, native_fail_mask, direction="a_greater_than_b"
        )

        entry: dict[str, Any] = {
            "k": k,
            "selector_contingency": ct,
            "vs_all64_net": cmp_all64_net,
            "vs_all64_retention_on_native_pass": cmp_all64_ret,
            "vs_all64_recovery_on_native_fail": cmp_all64_rec,
        }

        if bottom_k_solved_by_k is not None and k in bottom_k_solved_by_k:
            bot = np.asarray(bottom_k_solved_by_k[k], dtype=bool).ravel()
            if bot.size != n:
                raise ValueError(f"bottom_k_solved_by_k[{k}] length ({bot.size}) != {n}")
            cmp_bot_fail = compare_conditions_on_subset(
                sel, bot, native_fail_mask, direction="a_greater_than_b"
            )
            entry["vs_bottom_k_on_native_fail"] = cmp_bot_fail
            p_vs_bottom_fail[k_key] = float(cmp_bot_fail["p_two_sided"])

        if k in random_solved_by_k and len(random_solved_by_k[k]) > 0:
            rand_runs = [np.asarray(r, dtype=bool).ravel() for r in random_solved_by_k[k]]
            for idx, r_arr in enumerate(rand_runs):
                if r_arr.size != n:
                    raise ValueError(f"random_solved_by_k[{k}][{idx}] length ({r_arr.size}) != {n}")

            per_seed_fail = [
                {
                    "seed_index": idx,
                    **compare_conditions_on_subset(
                        sel, r_arr, native_fail_mask, direction="a_greater_than_b"
                    ),
                }
                for idx, r_arr in enumerate(rand_runs)
            ]
            rand_mat_all = np.stack([r.astype(np.float64) for r in rand_runs], axis=0)
            mean_rand_all = np.mean(rand_mat_all, axis=0)

            perm_all = paired_permutation_diff_pvalue(
                sel.astype(np.float64),
                mean_rand_all,
                n_permutations=n_permutations,
                seed=perm_seed + k,
            )
            if np.any(native_fail_mask):
                perm_fail = paired_permutation_diff_pvalue(
                    sel[native_fail_mask].astype(np.float64),
                    mean_rand_all[native_fail_mask],
                    n_permutations=n_permutations,
                    seed=perm_seed + 1000 + k,
                )
            else:
                perm_fail = {
                    "mean_diff": 0.0,
                    "sum_diff": 0.0,
                    "n_paired": 0,
                    "n_nonzero": 0,
                    "exact": True,
                    "n_permutations": 1,
                    "p_one_sided_greater": 1.0,
                    "p_one_sided_less": 1.0,
                    "p_two_sided": 1.0,
                }

            med_p_two = float(np.median([c["p_two_sided"] for c in per_seed_fail]))
            med_p_one = float(np.median([c["p_one_sided"] for c in per_seed_fail]))
            rand_rec_rates = [
                float(np.mean(r[native_fail_mask])) if np.any(native_fail_mask) else 0.0
                for r in rand_runs
            ]
            rand_accs = [float(np.mean(r)) for r in rand_runs]

            entry["vs_random_k"] = {
                "n_seeds": len(rand_runs),
                "random_acc_mean": float(np.mean(rand_accs)),
                "random_acc_std": float(np.std(rand_accs, ddof=0)),
                "random_recovery_mean": float(np.mean(rand_rec_rates)),
                "random_recovery_std": float(np.std(rand_rec_rates, ddof=0)),
                "median_p_two_sided_on_native_fail": med_p_two,
                "median_p_one_sided_on_native_fail": med_p_one,
                "paired_permutation_on_native_fail": perm_fail,
                "paired_permutation_all": perm_all,
                "per_seed_on_native_fail": per_seed_fail,
            }
            p_vs_rand_fail_perm[k_key] = float(perm_fail["p_two_sided"])
            p_vs_rand_fail_median_mcnemar[k_key] = med_p_two

        by_k[k_key] = entry

    holm_native = holm_bonferroni_adjust(p_vs_native)
    holm_rand_perm = holm_bonferroni_adjust(p_vs_rand_fail_perm) if p_vs_rand_fail_perm else {}
    holm_rand_med = (
        holm_bonferroni_adjust(p_vs_rand_fail_median_mcnemar)
        if p_vs_rand_fail_median_mcnemar
        else {}
    )
    holm_bottom = holm_bonferroni_adjust(p_vs_bottom_fail) if p_vs_bottom_fail else {}

    for k_key, entry in by_k.items():
        entry["selector_contingency"]["mcnemar_net"]["p_two_sided_holm"] = holm_native[k_key]
        if k_key in holm_rand_perm:
            entry["vs_random_k"]["paired_permutation_on_native_fail"]["p_two_sided_holm"] = (
                holm_rand_perm[k_key]
            )
            entry["vs_random_k"]["median_p_two_sided_holm_on_native_fail"] = holm_rand_med[k_key]
        if k_key in holm_bottom:
            entry["vs_bottom_k_on_native_fail"]["p_two_sided_holm"] = holm_bottom[k_key]

    return {
        "n_puzzles": n,
        "n_native_fail": int(np.sum(native_fail_mask)),
        "selector_info_regime": selector_info_regime,
        "k_grid": ks,
        "by_k": by_k,
    }


# ---------------------------------------------------------------------------
# ZG-4: 3x3 Coda Swap (Readout Metrics + Regime-Safe Swap Matrix)
# ---------------------------------------------------------------------------


def evaluate_coda_readout_metrics(
    policy_logits: np.ndarray | torch.Tensor,
    wdl_logits: np.ndarray | torch.Tensor,
    *,
    bundle: CanonicalPuzzlePlies,
    native_pol_recipient: np.ndarray | torch.Tensor,
    native_wdl_recipient: np.ndarray | torch.Tensor,
    native_pol_donor: np.ndarray | torch.Tensor,
    native_wdl_donor: np.ndarray | torch.Tensor,
    ratings: Sequence[int | float] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate grafted coda readout policy & WDL metrics with tie-averaged Spearman & raw legality.

    Always reports **raw unmasked legal move rate** alongside legal-masked puzzle
    accuracy (so high masked accuracy from low-legality random projections cannot hide
    behind legal masking), and computes WDL rank correlation using tie-averaged
    :func:`chessfm.interp.loop_dynamics.spearman_rank_correlation`.
    """
    pol = _as_numpy_f32(policy_logits, "policy_logits")
    wdl = _as_numpy_f32(wdl_logits, "wdl_logits")
    pol_b = _as_numpy_f32(native_pol_recipient, "native_pol_recipient")
    wdl_b = _as_numpy_f32(native_wdl_recipient, "native_wdl_recipient")
    pol_a = _as_numpy_f32(native_pol_donor, "native_pol_donor")
    wdl_a = _as_numpy_f32(native_wdl_donor, "native_wdl_donor")

    scored = score_puzzle_predictions_exact(pol, bundle)
    solved_full = scored["solved_full"]
    solved_ply1 = scored["solved_first_move"]
    pred_idx = scored["pred_move_idx"]

    n_puzzles = bundle.num_puzzles
    acc_full_ci = wilson_proportion_ci(int(np.sum(solved_full)), n_puzzles)
    acc_ply1_ci = wilson_proportion_ci(int(np.sum(solved_ply1)), n_puzzles)

    puzzle_elo = (
        estimate_puzzle_elo(ratings, solved_full.tolist())["elo"] if ratings is not None else None
    )

    # Raw (UNMASKED) legal move rate across all plies
    raw_argmax = np.argmax(pol, axis=-1)
    is_raw_legal = bundle.legal_masks[np.arange(bundle.num_plies), raw_argmax]
    raw_legal_ci = wilson_proportion_ci(int(np.sum(is_raw_legal)), bundle.num_plies)

    # Legal-masked top-1 agreement vs native recipient (B) and native donor (A)
    native_b_preds = score_puzzle_predictions_exact(pol_b, bundle)["pred_move_idx"]
    native_a_preds = score_puzzle_predictions_exact(pol_a, bundle)["pred_move_idx"]
    agree_b = float(np.mean(pred_idx == native_b_preds))
    agree_a = float(np.mean(pred_idx == native_a_preds))

    probs_g, ev_g = _wdl_probs_and_ev(wdl)
    probs_b, ev_b = _wdl_probs_and_ev(wdl_b)
    probs_a, ev_a = _wdl_probs_and_ev(wdl_a)

    spear_b_rho, spear_b_p = spearman_rank_correlation(ev_g, ev_b)
    spear_a_rho, spear_a_p = spearman_rank_correlation(ev_g, ev_a)

    metrics: dict[str, Any] = {
        "puzzle_top1_acc_full": acc_full_ci,
        "puzzle_top1_acc_ply1": acc_ply1_ci,
        "puzzle_elo": puzzle_elo,
        "raw_legal_move_rate": raw_legal_ci,
        "policy_top1_agree_vs_native_B": agree_b,
        "policy_top1_agree_vs_native_A": agree_a,
        "wdl_ev_mae_vs_native_B": float(np.mean(np.abs(ev_g - ev_b))),
        "wdl_ev_pearson_r_vs_native_B": _pearson_r(ev_g, ev_b),
        "wdl_ev_spearman_r_vs_native_B": float(spear_b_rho),
        "wdl_ev_spearman_p_vs_native_B": float(spear_b_p),
        "wdl_prob_l1_mae_vs_native_B": float(np.mean(np.abs(probs_g - probs_b))),
        "wdl_class_agree_vs_native_B": float(
            np.mean(np.argmax(probs_g, axis=-1) == np.argmax(probs_b, axis=-1))
        ),
        "wdl_ev_mae_vs_native_A": float(np.mean(np.abs(ev_g - ev_a))),
        "wdl_ev_pearson_r_vs_native_A": _pearson_r(ev_g, ev_a),
        "wdl_ev_spearman_r_vs_native_A": float(spear_a_rho),
        "wdl_ev_spearman_p_vs_native_A": float(spear_a_p),
        "wdl_class_agree_vs_native_A": float(
            np.mean(np.argmax(probs_g, axis=-1) == np.argmax(probs_a, axis=-1))
        ),
    }
    return metrics, solved_full


def evaluate_coda_swap_matrix(
    models: Mapping[str, nn.Module],
    taps: Mapping[str, int | str],
    calib_states: Mapping[str, np.ndarray | torch.Tensor],
    eval_states: Mapping[str, np.ndarray | torch.Tensor],
    bundle: CanonicalPuzzlePlies,
    *,
    ratings: Sequence[int | float] | None = None,
    total_loops_by_model: Mapping[str, int] | None = None,
    haar_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    amp_dtype: str = "none",
    n_permutations: int = 10_000,
    perm_seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate a complete ``M x M`` Coda Swap matrix across dense and looped models.

    All continuations are routed through :func:`chessfm.interp.platos_key.forward_from_graft`
    so dense models, Ouro looped models, and ``huginn_dory`` input-reinjected models are
    all handled faithfully. Diagonal entries verify exact identity self-graft parity and
    Procrustes self-map parity; off-diagonal entries evaluate Plato's Key alongside
    multi-seed Haar-random orthogonal controls (reporting both legal-masked accuracy and
    raw unmasked legality) and an unrotated identity baseline, with Holm-Bonferroni
    correction across all ``M * (M - 1)`` off-diagonal cells.
    """
    model_names = list(models.keys())
    if not model_names:
        raise ValueError("models must be non-empty")
    if not haar_seeds:
        raise ValueError("haar_seeds must be non-empty")
    for name in model_names:
        if name not in taps or name not in calib_states or name not in eval_states:
            raise ValueError(f"Missing tap, calib_states, or eval_states entry for model {name!r}")

    resolved_ratings = list(ratings) if ratings is not None else [p.rating for p in bundle.puzzles]

    # Compute exact native outputs via identity graft from each model's own tap
    native_pol: dict[str, np.ndarray] = {}
    native_wdl: dict[str, np.ndarray] = {}
    native_solved: dict[str, np.ndarray] = {}
    block_meta: dict[str, dict[str, Any]] = {}

    for name in model_names:
        tot_loops = (
            int(total_loops_by_model[name])
            if total_loops_by_model is not None and name in total_loops_by_model
            else None
        )
        block_meta[name] = _remaining_block_metadata(
            models[name], taps[name], total_loops=tot_loops
        )
        h_ev = _as_numpy_f32(eval_states[name], f"eval_states[{name!r}]")
        out_nat = forward_from_graft(
            models[name],
            bundle.board_planes,
            h_ev,
            inject_at=taps[name],
            total_loops=tot_loops,
            device=device,
            batch_size=batch_size,
            amp_dtype=amp_dtype,
        )
        native_pol[name] = out_nat["policy_logits"].numpy()
        native_wdl[name] = out_nat["wdl_logits"].numpy()
        native_solved[name] = score_puzzle_predictions_exact(native_pol[name], bundle)[
            "solved_full"
        ]

    cells: dict[str, dict[str, Any]] = {a: {} for a in model_names}
    off_diag_p_vs_haar_med: dict[str, float] = {}
    off_diag_p_vs_haar_perm: dict[str, float] = {}
    all_mask = np.ones(bundle.num_puzzles, dtype=bool)
    max_ortho_err = 0.0

    for b_name in model_names:
        b_model = models[b_name]
        b_tap = taps[b_name]
        b_loops = (
            int(total_loops_by_model[b_name])
            if total_loops_by_model is not None and b_name in total_loops_by_model
            else None
        )
        cal_b = _as_numpy_f32(calib_states[b_name], f"calib_states[{b_name!r}]")
        h_b = _as_numpy_f32(eval_states[b_name], f"eval_states[{b_name!r}]")

        for a_name in model_names:
            cal_a = _as_numpy_f32(calib_states[a_name], f"calib_states[{a_name!r}]")
            h_a = _as_numpy_f32(eval_states[a_name], f"eval_states[{a_name!r}]")

            if a_name == b_name:
                self_pk = fit_platos_key(cal_b, cal_b)
                max_ortho_err = max(max_ortho_err, float(self_pk.orthogonality_error))
                h_self_pk = self_pk.transform(h_b).astype(np.float32)
                out_pk = forward_from_graft(
                    b_model,
                    bundle.board_planes,
                    h_self_pk,
                    inject_at=b_tap,
                    total_loops=b_loops,
                    device=device,
                    batch_size=batch_size,
                    amp_dtype=amp_dtype,
                )
                pol_pk = out_pk["policy_logits"].numpy()
                wdl_pk = out_pk["wdl_logits"].numpy()
                pk_metrics, pk_solved = evaluate_coda_readout_metrics(
                    pol_pk,
                    wdl_pk,
                    bundle=bundle,
                    native_pol_recipient=native_pol[b_name],
                    native_wdl_recipient=native_wdl[b_name],
                    native_pol_donor=native_pol[a_name],
                    native_wdl_donor=native_wdl[a_name],
                    ratings=resolved_ratings,
                )
                cells[a_name][b_name] = {
                    "donor": a_name,
                    "recipient": b_name,
                    "is_diagonal": True,
                    "donor_block_metadata": block_meta[a_name],
                    "recipient_block_metadata": block_meta[b_name],
                    "self_procrustes_transform": self_pk.to_dict(),
                    "self_procrustes_max_policy_abs_diff": float(
                        np.max(np.abs(pol_pk - native_pol[b_name]))
                    ),
                    "self_procrustes_max_wdl_abs_diff": float(
                        np.max(np.abs(wdl_pk - native_wdl[b_name]))
                    ),
                    "platos_key": pk_metrics,
                    "n_changed_vs_native": int(np.sum(pk_solved != native_solved[b_name])),
                }
                continue

            # Off-diagonal cell: Plato's Key + multi-seed Haar + Unrotated Identity
            pk = fit_platos_key(cal_a, cal_b)
            max_ortho_err = max(max_ortho_err, float(pk.orthogonality_error))
            h_pk = pk.transform(h_a).astype(np.float32)
            out_pk = forward_from_graft(
                b_model,
                bundle.board_planes,
                h_pk,
                inject_at=b_tap,
                total_loops=b_loops,
                device=device,
                batch_size=batch_size,
                amp_dtype=amp_dtype,
            )
            pk_metrics, pk_solved = evaluate_coda_readout_metrics(
                out_pk["policy_logits"].numpy(),
                out_pk["wdl_logits"].numpy(),
                bundle=bundle,
                native_pol_recipient=native_pol[b_name],
                native_wdl_recipient=native_wdl[b_name],
                native_pol_donor=native_pol[a_name],
                native_wdl_donor=native_wdl[a_name],
                ratings=resolved_ratings,
            )

            # Multi-seed Haar-random orthogonal controls
            haar_seed_entries: list[dict[str, Any]] = []
            haar_solved_list: list[np.ndarray] = []
            haar_mcnemar_list: list[dict[str, Any]] = []
            for seed_val in haar_seeds:
                haar_tf = fit_random_orthogonal_key(cal_a, cal_b, seed=int(seed_val))
                max_ortho_err = max(max_ortho_err, float(haar_tf.orthogonality_error))
                h_haar = haar_tf.transform(h_a).astype(np.float32)
                out_h = forward_from_graft(
                    b_model,
                    bundle.board_planes,
                    h_haar,
                    inject_at=b_tap,
                    total_loops=b_loops,
                    device=device,
                    batch_size=batch_size,
                    amp_dtype=amp_dtype,
                )
                h_metrics, h_solved = evaluate_coda_readout_metrics(
                    out_h["policy_logits"].numpy(),
                    out_h["wdl_logits"].numpy(),
                    bundle=bundle,
                    native_pol_recipient=native_pol[b_name],
                    native_wdl_recipient=native_wdl[b_name],
                    native_pol_donor=native_pol[a_name],
                    native_wdl_donor=native_wdl[a_name],
                    ratings=resolved_ratings,
                )
                cmp_h = compare_conditions_on_subset(
                    pk_solved, h_solved, all_mask, direction="a_greater_than_b"
                )
                haar_seed_entries.append(
                    {
                        "seed": int(seed_val),
                        "orthogonality_error": float(haar_tf.orthogonality_error),
                        "metrics": h_metrics,
                        "pk_vs_haar_mcnemar": cmp_h,
                    }
                )
                haar_solved_list.append(h_solved)
                haar_mcnemar_list.append(cmp_h)

            haar_accs = [
                float(e["metrics"]["puzzle_top1_acc_full"]["rate"]) for e in haar_seed_entries
            ]
            haar_raw_legal = [
                float(e["metrics"]["raw_legal_move_rate"]["rate"]) for e in haar_seed_entries
            ]
            haar_mat = np.stack([s.astype(np.float64) for s in haar_solved_list], axis=0)
            pk_vs_haar_perm = paired_permutation_diff_pvalue(
                pk_solved.astype(np.float64),
                np.mean(haar_mat, axis=0),
                n_permutations=n_permutations,
                seed=perm_seed,
            )
            med_p_two = float(np.median([c["p_two_sided"] for c in haar_mcnemar_list]))
            med_p_one = float(np.median([c["p_one_sided"] for c in haar_mcnemar_list]))

            # Unrotated identity baseline
            unrot_tf = fit_unrotated_identity_key(cal_a, cal_b)
            h_unrot = unrot_tf.transform(h_a).astype(np.float32)
            out_u = forward_from_graft(
                b_model,
                bundle.board_planes,
                h_unrot,
                inject_at=b_tap,
                total_loops=b_loops,
                device=device,
                batch_size=batch_size,
                amp_dtype=amp_dtype,
            )
            unrot_metrics, unrot_solved = evaluate_coda_readout_metrics(
                out_u["policy_logits"].numpy(),
                out_u["wdl_logits"].numpy(),
                bundle=bundle,
                native_pol_recipient=native_pol[b_name],
                native_wdl_recipient=native_wdl[b_name],
                native_pol_donor=native_pol[a_name],
                native_wdl_donor=native_wdl[a_name],
                ratings=resolved_ratings,
            )
            cmp_unrot = compare_conditions_on_subset(
                pk_solved, unrot_solved, all_mask, direction="a_greater_than_b"
            )

            pair_key = f"{a_name}_to_{b_name}"
            off_diag_p_vs_haar_med[pair_key] = med_p_two
            off_diag_p_vs_haar_perm[pair_key] = float(pk_vs_haar_perm["p_two_sided"])

            cells[a_name][b_name] = {
                "donor": a_name,
                "recipient": b_name,
                "is_diagonal": False,
                "donor_block_metadata": block_meta[a_name],
                "recipient_block_metadata": block_meta[b_name],
                "platos_key_transform": pk.to_dict(),
                "platos_key": pk_metrics,
                "haar_random_multiseed": {
                    "seeds": [int(s) for s in haar_seeds],
                    "puzzle_top1_acc_full_mean": float(np.mean(haar_accs)),
                    "puzzle_top1_acc_full_std": float(np.std(haar_accs, ddof=0)),
                    "raw_legal_move_rate_mean": float(np.mean(haar_raw_legal)),
                    "raw_legal_move_rate_std": float(np.std(haar_raw_legal, ddof=0)),
                    "pk_vs_haar_median_p_two_sided": med_p_two,
                    "pk_vs_haar_median_p_one_sided": med_p_one,
                    "pk_vs_haar_paired_permutation": pk_vs_haar_perm,
                    "per_seed": haar_seed_entries,
                },
                "unrotated_identity": unrot_metrics,
                "pk_vs_unrotated_mcnemar": cmp_unrot,
            }

    holm_med = holm_bonferroni_adjust(off_diag_p_vs_haar_med) if off_diag_p_vs_haar_med else {}
    holm_perm = holm_bonferroni_adjust(off_diag_p_vs_haar_perm) if off_diag_p_vs_haar_perm else {}
    for a_name in model_names:
        for b_name in model_names:
            if a_name == b_name:
                continue
            pair_key = f"{a_name}_to_{b_name}"
            h_block = cells[a_name][b_name]["haar_random_multiseed"]
            h_block["pk_vs_haar_median_p_two_sided_holm"] = holm_med[pair_key]
            h_block["pk_vs_haar_paired_permutation"]["p_two_sided_holm"] = holm_perm[pair_key]

    return {
        "model_order": model_names,
        "taps": {k: str(v) for k, v in taps.items()},
        "block_metadata": block_meta,
        "max_orthogonality_error": float(max_ortho_err),
        "n_off_diagonal_pairs": len(off_diag_p_vs_haar_med),
        "cells": cells,
    }
