"""INTERP #13: Breaking the Monitor-Recall Barrier & Mechanistic PLN Crossover.

Provides scientifically controlled, zero-leakage interpretability and evaluation
primitives for the two parts of Phase 10 INTERP #13:

1. **Part 13A — Geometric & Cross-Architecture Blunder Monitors + Recall Law:**
   - ``compute_trajectory_curvature_signals``: loop trajectory angular jerk
     (``1 - cos(Δh_r, Δh_{r-1})``), second-order acceleration norm (``||Δ²h_r||_2``
     and relative acceleration), and late-loop / full-loop legal-masked policy flip
     counts against the final loop ``r = eval_loop``.
   - ``compute_oof_rank_composite``: zero-training composite latent monitor
     (0 fitted weights) using strictly fold-local empirical-CDF percentile ranks
     (``searchsorted(sorted_train, val) / len(train)``) with zero transductive
     test-batch leakage.
   - ``compute_cross_scale_disagreement_monitor``: cross-scale Platonic disagreement
     ``||R_{1M->50M} h_1m - h_50m||_2`` on Top-``k`` tactical squares selected
     strictly unsupervised via ``LoopChess-1M`` per-square loop delta, explicitly
     tagged ``information_regime = "dual_model_cross_scale"``.
   - ``evaluate_interp13a_monitors``: unified strict 5-fold OOF CV evaluator at
     a fixed escalation budget (default 30%) computing exact blunder/error recall,
     AUROC + bootstrap 95% CI, OOF static CP loss, paired permutation ``p_one`` /
     ``p_two`` vs 20-seed matched random, and full Bonferroni + Holm-Bonferroni
     adjustments across all ``M`` tested triggers.
   - ``analytical_monitor_recall_curve`` & ``calibrate_analytical_recall_model``:
     closed-form competing-risks survival law mapping monitor blunder recall ``r``
     and escalation rate ``p`` across ``L`` plies/player to expected live-game score,
     Elo delta, and exact critical recall threshold ``r* = q_ref / q_cb`` calibrated
     against the Phase 5 1,200-game strict-FIDE H2H triad.

2. **Part 13B — Mechanistic Cause of the PLN Search-Regime Crossover:**
   - ``compute_wdl_calibration_metrics``: 3-class WDL Brier score, expected-score
     Brier/MSE, uniform-bin ECE + per-bin reliability table, MAE vs Stockfish 17.1
     exact WDL EV, and Spearman ``r`` vs SF 17.1 WDL EV and clipped/unclipped CP.
   - ``compute_policy_breadth_and_sharpness``: legal-masked Top-1 / Top-3 / Top-5 /
     Top-16 policy recall (against benchmark target/checkmate mask and SF 17.1 best
     move), best-move probability mass, legal-masked Shannon entropy ``H(p)``,
     normalized entropy ``H(p) / log(n_legal)``, effective branching factor
     ``exp(H(p))``, Top-1 probability, Top-1 − Top-2 margin, and Top-3/Top-5 mass.
   - ``compare_models_paired_13b`` & ``adjust_pairwise_contrasts_holm``: exact paired
     permutation ``p_two`` + paired percentile bootstrap 95% CI + Holm-Bonferroni
     adjustment across pairwise model contrasts.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from chessfm.interp.circuit_breaker import (
    CircuitBreakerPolicy,
    paired_bootstrap_mean_diff_ci,
    select_topk_risk_mask,
    subset_permutation_pvalue,
)
from chessfm.interp.latent_safety import (
    _fast_binary_auroc,
    bootstrap_auroc_ci,
    sanitize_for_json,
)
from chessfm.interp.loop_dynamics import spearman_rank_correlation
from chessfm.interp.platos_key import (
    PlatosKeyTransform,
    holm_bonferroni_adjust,
    select_topk_squares,
)
from chessfm.interp.zero_grad_lab import (
    compute_platonic_disagreement_scores,
    paired_permutation_diff_pvalue,
)

# ---------------------------------------------------------------------------
# Internal Numerically Safe Helpers
# ---------------------------------------------------------------------------


def _to_f64_array(x: Sequence[Any] | np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    """Convert a tensor/array/sequence to contiguous float64 numpy array."""
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        arr = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _normalize_legal_masks(
    legal_masks: np.ndarray | torch.Tensor | None,
    n_boards: int,
    vocab_size: int,
) -> np.ndarray:
    """Validate and return boolean legal-move mask array of shape ``(N, V)``."""
    if legal_masks is None:
        return np.ones((n_boards, vocab_size), dtype=bool)
    if isinstance(legal_masks, torch.Tensor):
        masks = legal_masks.detach().cpu().numpy().astype(bool, copy=False)
    else:
        masks = np.asarray(legal_masks, dtype=bool)
    if masks.shape != (n_boards, vocab_size):
        raise ValueError(
            f"legal_masks must have shape ({n_boards}, {vocab_size}), got {masks.shape}"
        )
    if np.any(~np.any(masks, axis=-1)):
        raise ValueError("Every board must have at least one legal move in legal_masks")
    return np.ascontiguousarray(masks, dtype=bool)


def _masked_softmax_and_log_softmax_2d(
    logits: np.ndarray,
    legal_masks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute numerically stable legal-masked softmax and log-softmax for ``(N, V)``."""
    masked = np.where(legal_masks, logits, -np.inf)
    row_max = np.max(masked, axis=-1, keepdims=True)
    shifted = np.where(legal_masks, masked - row_max, -np.inf)
    exp_vals = np.where(legal_masks, np.exp(shifted), 0.0)
    sum_exp = np.sum(exp_vals, axis=-1, keepdims=True)
    log_denom = np.log(np.maximum(sum_exp, 1e-300))
    log_probs = np.where(legal_masks, shifted - log_denom, -np.inf)
    probs = exp_vals / np.maximum(sum_exp, 1e-300)
    return probs, log_probs


def _wdl_softmax_and_ev(wdl_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert ``(N, 3)`` WDL logits ``(W, D, L)`` to probabilities and expected score."""
    if wdl_logits.ndim != 2 or wdl_logits.shape[1] != 3:
        raise ValueError(f"wdl_logits must have shape (N, 3), got {wdl_logits.shape}")
    shift = wdl_logits - np.max(wdl_logits, axis=-1, keepdims=True)
    exp_w = np.exp(shift)
    probs = exp_w / np.sum(exp_w, axis=-1, keepdims=True)
    ev = probs[:, 0] + 0.5 * probs[:, 1]
    return probs, ev


def _kl_divergence_rows(
    p: np.ndarray,
    log_p: np.ndarray,
    log_q: np.ndarray,
) -> np.ndarray:
    """Compute row-wise ``KL(p || q) >= 0`` on legal support."""
    valid = p > 1e-30
    safe_lp = np.where(valid, log_p, 0.0)
    safe_lq = np.where(valid, log_q, 0.0)
    diff = np.where(valid, p * (safe_lp - safe_lq), 0.0)
    return np.maximum(np.sum(diff, axis=-1), 0.0)


def _js_divergence_rows(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Compute row-wise Jensen-Shannon divergence ``JS(p, q) >= 0`` (nats)."""
    m = 0.5 * (p + q)
    vp = p > 1e-30
    vq = q > 1e-30
    kl_pm = np.sum(
        np.where(vp, p * (np.log(np.maximum(p, 1e-30)) - np.log(np.maximum(m, 1e-30))), 0.0),
        axis=-1,
    )
    kl_qm = np.sum(
        np.where(vq, q * (np.log(np.maximum(q, 1e-30)) - np.log(np.maximum(m, 1e-30))), 0.0),
        axis=-1,
    )
    return np.maximum(0.5 * (kl_pm + kl_qm), 0.0)


def _bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply full Bonferroni correction ``min(1.0, M * p)`` across ``M`` tests."""
    m = len(p_values)
    if m == 0:
        return []
    return [float(min(1.0, max(0.0, float(p) * m))) for p in p_values]


def _holm_adjust_list(p_values: Sequence[float]) -> list[float]:
    """Delegate list-ordered Holm-Bonferroni correction to ``platos_key.holm_bonferroni_adjust``."""
    if not p_values:
        return []
    mapping = {str(i): float(p) for i, p in enumerate(p_values)}
    adj = holm_bonferroni_adjust(mapping)
    return [float(adj[str(i)]) for i in range(len(p_values))]


def make_cv_folds(n: int, *, n_folds: int = 5, seed: int = 42) -> list[np.ndarray]:
    """Deterministically partition ``0..n-1`` into ``k`` disjoint CV folds.

    Matches the exact fold permutation convention in
    ``circuit_breaker.evaluate_online_calibrated_threshold_cv``.
    """
    if n < 2:
        raise ValueError(f"Need at least 2 samples to build CV folds, got {n}")
    k = max(2, min(int(n_folds), int(n)))
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(int(n))
    return [np.asarray(f, dtype=np.int64) for f in np.array_split(perm, k)]


# ---------------------------------------------------------------------------
# Part 13A: Geometric, Composite, and Cross-Scale Blunder Monitors
# ---------------------------------------------------------------------------


def compute_trajectory_curvature_signals(
    states_seq: np.ndarray | torch.Tensor,
    policy_logits: np.ndarray | torch.Tensor,
    legal_masks: np.ndarray | torch.Tensor | None = None,
    *,
    eval_loop: int = 8,
    late_window: Sequence[int] = (6, 7, 8),
    eps: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Compute geometric loop-trajectory curvature and policy-flip risk signals.

    Given per-loop hidden states ``h_1, ..., h_R`` (shape ``(N, R, S, D)`` or
    ``(N, R, D)``) and per-loop policy logits ``(N, R, V)``, computes:

    - First differences ``Δh_r = h_r - h_{r-1}`` for ``r = 2..eval_loop``
    - Second differences ``Δ²h_r = Δh_r - Δh_{r-1}`` for ``r = 3..eval_loop``
    - Angular jerk ``j_r = 1 - cos(Δh_r, Δh_{r-1})`` in ``[0, 2]`` (0 when either
      velocity vector is degenerate ``<= eps``), aggregated over all steps
      (``angular_jerk_mean``, ``angular_jerk_max``) and over ``late_window``
      (``angular_jerk_late``).
    - Second-order acceleration norm ``||Δ²h_r||_2`` (``accel_l2_mean``,
      ``accel_l2_late``) and relative acceleration
      ``||Δ²h_r||_2 / (||Δh_{r-1}||_2 + eps)`` (``accel_rel_mean``,
      ``accel_rel_late``).
    - Legal-masked policy flip counts relative to the final loop ``r = eval_loop``:
      ``late_policy_flip_count`` (``sum_{r=max(1,eval_loop-4)..eval_loop-1} 1[a_r != a_R]``;
      for ``eval_loop=8`` this is ``r in {4, 5, 6, 7}``) and
      ``full_policy_flip_vs_final`` (``sum_{r=1..eval_loop-1} 1[a_r != a_R]``).
    - Legal-masked final-step policy divergence ``late_policy_kl``
      (``KL(p_R || p_{R-1})``) and ``late_policy_js`` (``JS(p_R, p_{R-1})``).
    """
    raw_states = (
        states_seq.detach().cpu().numpy()
        if isinstance(states_seq, torch.Tensor)
        else np.asarray(states_seq)
    )
    logits = _to_f64_array(policy_logits, "policy_logits")

    if raw_states.ndim == 4:
        n_boards, r_states, n_sq, d_model = raw_states.shape
        feat_dim = n_sq * d_model
    elif raw_states.ndim == 3:
        n_boards, r_states, feat_dim = raw_states.shape
    else:
        raise ValueError(
            f"states_seq must have shape (N, R, S, D) or (N, R, D), got {raw_states.shape}"
        )

    if logits.ndim != 3:
        raise ValueError(f"policy_logits must have shape (N, R, V), got {logits.shape}")
    if logits.shape[0] != n_boards:
        raise ValueError(
            f"Batch size mismatch: states_seq ({n_boards}) vs policy_logits ({logits.shape[0]})"
        )

    r_eval = int(eval_loop)
    if r_eval < 3:
        raise ValueError(f"eval_loop must be >= 3 to compute curvature/jerk, got {r_eval}")
    if r_states < r_eval or logits.shape[1] < r_eval:
        raise ValueError(
            f"eval_loop={r_eval} exceeds available loops "
            f"(states={r_states}, logits={logits.shape[1]})"
        )

    masks = _normalize_legal_masks(legal_masks, n_boards, logits.shape[2])

    # Compute curvature/jerk in float64 chunks along batch axis to bound peak memory
    n_curv_steps = r_eval - 2
    angular_jerk = np.empty((n_boards, n_curv_steps), dtype=np.float64)
    accel_l2 = np.empty((n_boards, n_curv_steps), dtype=np.float64)
    accel_rel = np.empty((n_boards, n_curv_steps), dtype=np.float64)

    chunk_size = 128
    for start in range(0, n_boards, chunk_size):
        end = min(start + chunk_size, n_boards)
        h_chunk = np.asarray(raw_states[start:end, :r_eval], dtype=np.float64).reshape(
            end - start, r_eval, feat_dim
        )
        if not np.all(np.isfinite(h_chunk)):
            raise ValueError("states_seq contains non-finite values (NaN or Inf)")
        vel = h_chunk[:, 1:, :] - h_chunk[:, :-1, :]  # (B, r_eval - 1, F)
        v_prev = vel[:, :-1, :]  # Δh_{r-1}
        v_curr = vel[:, 1:, :]  # Δh_r
        accel = v_curr - v_prev  # (B, r_eval - 2, F)

        norm_prev = np.linalg.norm(v_prev, axis=-1)
        norm_curr = np.linalg.norm(v_curr, axis=-1)
        a_l2 = np.linalg.norm(accel, axis=-1)

        dot = np.sum(v_curr * v_prev, axis=-1)
        denom = norm_curr * norm_prev
        non_degen = (norm_curr > eps) & (norm_prev > eps)
        cos_sim = np.where(non_degen, np.clip(dot / np.maximum(denom, eps), -1.0, 1.0), 1.0)

        angular_jerk[start:end] = np.where(non_degen, 1.0 - cos_sim, 0.0)
        accel_l2[start:end] = a_l2
        accel_rel[start:end] = a_l2 / (norm_prev + eps)

    # Curvature loop indices correspond to r = 3, 4, ..., r_eval
    valid_late_idx = sorted({int(r) - 3 for r in late_window if 3 <= int(r) <= r_eval})
    if not valid_late_idx:
        valid_late_idx = [angular_jerk.shape[1] - 1]

    angular_jerk_mean = np.mean(angular_jerk, axis=-1)
    angular_jerk_late = np.mean(angular_jerk[:, valid_late_idx], axis=-1)
    angular_jerk_max = np.max(angular_jerk, axis=-1)
    accel_l2_mean = np.mean(accel_l2, axis=-1)
    accel_l2_late = np.mean(accel_l2[:, valid_late_idx], axis=-1)
    accel_rel_mean = np.mean(accel_rel, axis=-1)
    accel_rel_late = np.mean(accel_rel[:, valid_late_idx], axis=-1)

    # Legal-masked top-1 moves across loops r = 1..r_eval
    top1_per_loop = np.empty((n_boards, r_eval), dtype=np.int64)
    p_prev = None
    lp_prev = None
    p_final = None
    lp_final = None
    for r_idx in range(r_eval):
        masked_row = np.where(masks, logits[:, r_idx, :], -np.inf)
        top1_per_loop[:, r_idx] = np.argmax(masked_row, axis=-1)
        if r_idx == r_eval - 2:
            p_prev, lp_prev = _masked_softmax_and_log_softmax_2d(logits[:, r_idx, :], masks)
        elif r_idx == r_eval - 1:
            p_final, lp_final = _masked_softmax_and_log_softmax_2d(logits[:, r_idx, :], masks)

    assert p_prev is not None and lp_prev is not None
    assert p_final is not None and lp_final is not None

    final_top1 = top1_per_loop[:, r_eval - 1 : r_eval]  # (N, 1)
    late_start = max(0, r_eval - 5)  # r=4 -> idx=3 when r_eval=8 (r in {4,5,6,7})
    late_policy_flip_count = np.sum(
        top1_per_loop[:, late_start : r_eval - 1] != final_top1, axis=-1
    ).astype(np.float64)
    full_policy_flip_vs_final = np.sum(
        top1_per_loop[:, : r_eval - 1] != final_top1, axis=-1
    ).astype(np.float64)

    late_policy_kl = _kl_divergence_rows(p_final, lp_final, lp_prev)
    late_policy_js = _js_divergence_rows(p_final, p_prev)

    return {
        "angular_jerk_mean": np.ascontiguousarray(angular_jerk_mean, dtype=np.float64),
        "angular_jerk_late": np.ascontiguousarray(angular_jerk_late, dtype=np.float64),
        "angular_jerk_max": np.ascontiguousarray(angular_jerk_max, dtype=np.float64),
        "accel_l2_mean": np.ascontiguousarray(accel_l2_mean, dtype=np.float64),
        "accel_l2_late": np.ascontiguousarray(accel_l2_late, dtype=np.float64),
        "accel_rel_mean": np.ascontiguousarray(accel_rel_mean, dtype=np.float64),
        "accel_rel_late": np.ascontiguousarray(accel_rel_late, dtype=np.float64),
        "late_policy_flip_count": np.ascontiguousarray(late_policy_flip_count, dtype=np.float64),
        "full_policy_flip_vs_final": np.ascontiguousarray(
            full_policy_flip_vs_final, dtype=np.float64
        ),
        "late_policy_kl": np.ascontiguousarray(late_policy_kl, dtype=np.float64),
        "late_policy_js": np.ascontiguousarray(late_policy_js, dtype=np.float64),
    }


def _ecdf_percentile_rank(sorted_train: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Strict fold-local ECDF rank ``searchsorted(sorted_train, val) / len(train)``.

    Depends ONLY on ``sorted_train`` and each scalar ``val_i`` independently —
    never on any other element in ``values`` (zero transductive leakage).
    """
    n_tr = float(sorted_train.size)
    if n_tr <= 0.0:
        raise ValueError("sorted_train must be non-empty")
    ranks = np.searchsorted(sorted_train, values, side="right").astype(np.float64)
    return ranks / n_tr


def compute_oof_rank_composite(
    signals_dict: Mapping[str, Sequence[float] | np.ndarray],
    component_keys: Sequence[str],
    folds: Sequence[np.ndarray],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute a zero-training composite monitor via strictly fold-local ECDF ranks.

    For each fold ``f``:
    1. Fit empirical CDFs strictly on the 4 training folds (``sorted_tr``) for every
       component in ``component_keys`` (equal ``1/K`` weight, 0 fitted parameters).
    2. Score each held-out position ``i in val_idx`` strictly against ``sorted_tr``
       via ``searchsorted(sorted_tr, val_i, side="right") / len(tr_idx)`` — NEVER
       transductively across the held-out batch!
    3. Also compute fold-local training composite scores ``fold_train_scores[f]``
       (evaluated on ``tr_idx`` using the same ``sorted_tr``) so online threshold
       calibration ``tau_f`` uses strictly training-fold scores.

    Returns:
        ``(oof_scores, fold_details)`` where ``oof_scores`` has shape ``(N,)`` and
        ``fold_details`` stores ``fold_train_scores`` and ``fold_val_scores`` for
        zero-leakage threshold calibration.
    """
    keys = [str(k) for k in component_keys]
    if not keys:
        raise ValueError("component_keys must be non-empty")
    arrays: dict[str, np.ndarray] = {}
    n_total: int | None = None
    for k in keys:
        if k not in signals_dict:
            raise KeyError(f"Component signal {k!r} missing from signals_dict")
        arr = _to_f64_array(signals_dict[k], f"signals_dict[{k!r}]").ravel()
        if n_total is None:
            n_total = int(arr.size)
        elif int(arr.size) != n_total:
            raise ValueError(f"Length mismatch for {k!r}: {arr.size} vs {n_total}")
        arrays[k] = arr

    assert n_total is not None
    if len(folds) < 2:
        raise ValueError(f"Need at least 2 folds, got {len(folds)}")

    seen = np.zeros(n_total, dtype=np.int64)
    fold_indices = [np.asarray(f, dtype=np.int64).ravel() for f in folds]
    for f_idx in fold_indices:
        if f_idx.size == 0:
            raise ValueError("All folds must be non-empty")
        if np.any((f_idx < 0) | (f_idx >= n_total)):
            raise ValueError("Fold indices out of range")
        seen[f_idx] += 1
    if not np.all(seen == 1):
        raise ValueError("folds must form an exact disjoint partition of 0..N-1")

    oof_scores = np.empty(n_total, dtype=np.float64)
    fold_train_scores: list[np.ndarray] = []
    fold_val_scores: list[np.ndarray] = []

    inv_k = 1.0 / float(len(keys))
    for f_num, val_idx in enumerate(fold_indices):
        tr_idx = np.concatenate([fold_indices[j] for j in range(len(fold_indices)) if j != f_num])
        tr_accum = np.zeros(tr_idx.size, dtype=np.float64)
        val_accum = np.zeros(val_idx.size, dtype=np.float64)
        for k in keys:
            sorted_tr = np.sort(arrays[k][tr_idx])
            tr_accum += _ecdf_percentile_rank(sorted_tr, arrays[k][tr_idx])
            val_accum += _ecdf_percentile_rank(sorted_tr, arrays[k][val_idx])
        tr_comp = tr_accum * inv_k
        val_comp = val_accum * inv_k
        oof_scores[val_idx] = val_comp
        fold_train_scores.append(tr_comp)
        fold_val_scores.append(val_comp)

    return oof_scores, {
        "component_keys": keys,
        "n_fitted_weights": 0,
        "transductive_leakage": False,
        "fold_train_scores": fold_train_scores,
        "fold_val_scores": fold_val_scores,
    }


def compute_cross_scale_disagreement_monitor(
    h_1m: np.ndarray | torch.Tensor,
    h_50m: np.ndarray | torch.Tensor,
    platos_key_1m_to_50m: PlatosKeyTransform,
    tactical_square_scores: np.ndarray | torch.Tensor,
    *,
    k_squares: int = 8,
    max_ortho_error: float = 1e-12,
) -> dict[str, Any]:
    """Compute Cross-Scale Platonic Disagreement ``||R_{1M->50M} h_1m - h_50m||_2``.

    Projects ``LoopChess-1M`` hidden states into ``LoopChess-50M`` space via a
    disjointly calibrated :class:`PlatosKeyTransform`, verifies orthogonality error
    ``< max_ortho_error``, computes per-square L2 disagreement, and aggregates over
    the Top-``k_squares`` tactical squares selected strictly unsupervised via
    ``LoopChess-1M`` per-square loop delta (plus all-64 and max ablations).

    Explicitly tags ``information_regime = "dual_model_cross_scale"`` so dual-model
    oversight monitors are never conflated with single-model latent triggers.
    """
    if float(platos_key_1m_to_50m.orthogonality_error) >= float(max_ortho_error):
        raise ValueError(
            f"PlatosKeyTransform orthogonality_error "
            f"{platos_key_1m_to_50m.orthogonality_error:.3e} >= {max_ortho_error:.3e}"
        )

    h1 = _to_f64_array(h_1m, "h_1m")
    h50 = _to_f64_array(h_50m, "h_50m")
    sq_scores = _to_f64_array(tactical_square_scores, "tactical_square_scores")

    if h1.ndim != 3 or h50.ndim != 3:
        raise ValueError(f"h_1m {h1.shape} and h_50m {h50.shape} must both have shape (N, S, D)")
    if h1.shape[:2] != h50.shape[:2]:
        raise ValueError(f"Batch/square mismatch: h_1m {h1.shape[:2]} vs h_50m {h50.shape[:2]}")
    if sq_scores.shape != h1.shape[:2]:
        raise ValueError(
            f"tactical_square_scores {sq_scores.shape} must match (N, S) = {h1.shape[:2]}"
        )
    if not (1 <= int(k_squares) <= h1.shape[1]):
        raise ValueError(f"k_squares must be in [1, {h1.shape[1]}], got {k_squares}")

    h1_mapped = np.asarray(platos_key_1m_to_50m.transform(h1), dtype=np.float64)
    per_sq = compute_platonic_disagreement_scores(h1_mapped, h50)  # (N, S)
    _, topk_mask = select_topk_squares(sq_scores, k=int(k_squares))  # (N, S) bool

    # Extract Top-k values per board cleanly using the boolean mask
    top_k_mean = np.sum(np.where(topk_mask, per_sq, 0.0), axis=-1) / float(k_squares)
    top_k_max = np.max(np.where(topk_mask, per_sq, -np.inf), axis=-1)
    all64_mean = np.mean(per_sq, axis=-1)
    all64_max = np.max(per_sq, axis=-1)

    key_prefix = f"platonic_disagreement_top{int(k_squares)}"
    return {
        "information_regime": "dual_model_cross_scale",
        "selector_regime": "unsupervised_loop1m_cum_delta_topk",
        "k_squares": int(k_squares),
        "orthogonality_error": float(platos_key_1m_to_50m.orthogonality_error),
        "fit_r2": float(platos_key_1m_to_50m.fit_r2),
        "fit_cosine": float(platos_key_1m_to_50m.fit_cosine),
        "signals": {
            f"{key_prefix}_mean": np.ascontiguousarray(top_k_mean, dtype=np.float64),
            f"{key_prefix}_max": np.ascontiguousarray(top_k_max, dtype=np.float64),
            "platonic_disagreement_all64_mean": np.ascontiguousarray(all64_mean, dtype=np.float64),
            "platonic_disagreement_all64_max": np.ascontiguousarray(all64_max, dtype=np.float64),
        },
        "per_square_disagreement": per_sq,
        "topk_square_mask": topk_mask,
    }


def _random_equal_budget_expectations(
    n_samples: int,
    k_escalated: int,
    *,
    n_random_seeds: int = 20,
    seed: int = 2026,
    is_error: np.ndarray,
    fast_cp: np.ndarray | None = None,
    esc_cp: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build 20-seed equal-budget random controls matched to exact count ``k_escalated``."""
    rng = np.random.default_rng(int(seed))
    k = max(0, min(int(k_escalated), int(n_samples)))
    err_f = is_error.astype(np.float64)
    n_err = float(np.sum(err_f))

    rand_caught_per_pos = np.zeros(n_samples, dtype=np.float64)
    rand_recalls: list[float] = []
    rand_cp_per_pos = np.zeros(n_samples, dtype=np.float64) if fast_cp is not None else None
    rand_cp_means: list[float] = []

    for _ in range(int(n_random_seeds)):
        mask = np.zeros(n_samples, dtype=bool)
        if k > 0:
            chosen = rng.choice(n_samples, size=k, replace=False)
            mask[chosen] = True
        caught = np.where(mask, err_f, 0.0)
        rand_caught_per_pos += caught
        rand_recalls.append(float(np.sum(caught) / n_err) if n_err > 0 else 0.0)
        if fast_cp is not None and esc_cp is not None and rand_cp_per_pos is not None:
            cp_s = np.where(mask, esc_cp, fast_cp)
            rand_cp_per_pos += cp_s
            rand_cp_means.append(float(np.mean(cp_s)))

    denom = float(max(int(n_random_seeds), 1))
    rand_caught_per_pos /= denom
    if rand_cp_per_pos is not None:
        rand_cp_per_pos /= denom

    return {
        "k_escalated": k,
        "n_random_seeds": int(n_random_seeds),
        "rand_caught_per_pos": rand_caught_per_pos,
        "rand_recall_mean": float(np.mean(rand_recalls)),
        "rand_recall_std": float(np.std(rand_recalls)),
        "rand_cp_per_pos": rand_cp_per_pos,
        "rand_cp_mean": float(np.mean(rand_cp_means)) if rand_cp_means else None,
        "rand_cp_std": float(np.std(rand_cp_means)) if rand_cp_means else None,
    }


def evaluate_interp13a_monitors(
    monitors: Mapping[str, np.ndarray | Sequence[float]],
    *,
    is_error: Sequence[bool | int] | np.ndarray,
    composite_specs: Mapping[str, Sequence[str]] | None = None,
    information_regimes: Mapping[str, str] | None = None,
    fast_cp_losses: Sequence[float] | np.ndarray | None = None,
    esc_cp_losses: Sequence[float] | np.ndarray | None = None,
    fast_correct: Sequence[bool | int] | np.ndarray | None = None,
    esc_correct: Sequence[bool | int] | np.ndarray | None = None,
    target_budget: float = 0.30,
    n_folds: int = 5,
    n_random_seeds: int = 20,
    n_permutations: int = 10_000,
    n_bootstrap: int = 2_000,
    seed: int = 42,
    blunder_threshold_cp: float = 100.0,
) -> dict[str, Any]:
    """Evaluate single-model, fold-local composite, and cross-scale monitors via 5-fold OOF CV.

    For every monitor (both standalone signals in ``monitors`` and zero-training
    fold-local rank composites in ``composite_specs``):
    1. Calibrates per-fold online thresholds ``tau_f`` strictly on the 4 training
       folds (for composites, empirical CDFs are also fit strictly on the 4 training
       folds -> zero transductive leakage!).
    2. Computes OOF escalation mask ``oof_mask`` and exact top-``round(budget*N)``
       mask on the OOF scores.
    3. Measures exact blunder/error recall, error AUROC + bootstrap 95% CI, OOF
       static CP loss & remaining blunders (when CP losses are provided), and
       paired permutation ``p_one`` / ``p_two`` vs 20-seed equal-budget random
       (plus exact finite-sample subset permutation p-value).
    4. Applies BOTH full Bonferroni (``min(1.0, M * p)``) AND Holm-Bonferroni
       corrections across ALL ``M`` tested monitors.
    """
    err = (np.asarray(is_error, dtype=np.float64).ravel() > 0.5).astype(bool)
    n = int(err.size)
    if n < 4:
        raise ValueError(f"Need at least 4 samples for 5-fold OOF evaluation, got {n}")
    n_errors = int(np.sum(err))

    f_cp = (
        _to_f64_array(fast_cp_losses, "fast_cp_losses").ravel()
        if fast_cp_losses is not None
        else None
    )
    e_cp = (
        _to_f64_array(esc_cp_losses, "esc_cp_losses").ravel() if esc_cp_losses is not None else None
    )
    if (f_cp is None) != (e_cp is None):
        raise ValueError("Provide both fast_cp_losses and esc_cp_losses, or neither")
    if f_cp is not None and (f_cp.size != n or (e_cp is not None and e_cp.size != n)):
        raise ValueError("CP loss arrays must match length of is_error")

    f_corr = (
        (np.asarray(fast_correct, dtype=np.float64).ravel() > 0.5).astype(np.float64)
        if fast_correct is not None
        else None
    )
    e_corr = (
        (np.asarray(esc_correct, dtype=np.float64).ravel() > 0.5).astype(np.float64)
        if esc_correct is not None
        else None
    )

    raw_signals: dict[str, np.ndarray] = {}
    for name, vals in monitors.items():
        arr = _to_f64_array(vals, f"monitors[{name!r}]").ravel()
        if arr.size != n:
            raise ValueError(f"Monitor {name!r} has length {arr.size}, expected {n}")
        raw_signals[str(name)] = arr

    folds = make_cv_folds(n, n_folds=n_folds, seed=seed)
    regimes = dict(information_regimes or {})

    # Build unified registry of (name, oof_scores, fold_train_list, fold_val_list, meta)
    eval_entries: list[
        tuple[str, np.ndarray, list[np.ndarray], list[np.ndarray], dict[str, Any]]
    ] = []
    for name, arr in raw_signals.items():
        f_tr = [
            arr[np.concatenate([folds[j] for j in range(len(folds)) if j != f_i])]
            for f_i in range(len(folds))
        ]
        f_va = [arr[folds[f_i]] for f_i in range(len(folds))]
        eval_entries.append(
            (
                name,
                arr,
                f_tr,
                f_va,
                {
                    "monitor_type": "standalone",
                    "information_regime": regimes.get(name, "single_model_latent"),
                },
            )
        )

    if composite_specs:
        for comp_name, comp_keys in composite_specs.items():
            cname = str(comp_name)
            oof_comp, comp_details = compute_oof_rank_composite(raw_signals, comp_keys, folds)
            eval_entries.append(
                (
                    cname,
                    oof_comp,
                    comp_details["fold_train_scores"],
                    comp_details["fold_val_scores"],
                    {
                        "monitor_type": "zero_training_fold_local_composite",
                        "component_keys": list(comp_details["component_keys"]),
                        "n_fitted_weights": 0,
                        "transductive_leakage": False,
                        "information_regime": regimes.get(cname, "single_model_latent"),
                    },
                )
            )

    if not eval_entries:
        raise ValueError("At least one monitor or composite_spec must be provided")

    monitor_names: list[str] = []
    per_monitor: dict[str, dict[str, Any]] = {}
    primary_p_ones: list[float] = []
    primary_p_twos: list[float] = []
    subset_p_ones: list[float] = []

    base_cp_mean = float(np.mean(f_cp)) if f_cp is not None else None
    esc_cp_mean = float(np.mean(e_cp)) if e_cp is not None else None
    base_blunder_count = (
        int(np.sum(f_cp >= float(blunder_threshold_cp))) if f_cp is not None else None
    )

    for idx_m, (name, oof_scores, f_tr_list, f_va_list, meta) in enumerate(eval_entries):
        monitor_names.append(name)

        # Strict fold-local online threshold calibration
        oof_mask = np.zeros(n, dtype=bool)
        thresholds: list[float] = []
        for f_i, val_idx in enumerate(folds):
            pol = CircuitBreakerPolicy(risk_name=name, budget_frac=float(target_budget))
            tau = pol.fit_threshold_from_calibration(f_tr_list[f_i], float(target_budget))
            thresholds.append(float(tau))
            val_scores = f_va_list[f_i]
            for pos_local, pos_global in enumerate(val_idx):
                oof_mask[int(pos_global)] = pol.should_escalate_single(float(val_scores[pos_local]))

        exact_mask = select_topk_risk_mask(oof_scores, float(target_budget))

        oof_k = int(np.sum(oof_mask))
        exact_k = int(np.sum(exact_mask))
        oof_rate = float(oof_k / n)
        exact_rate = float(exact_k / n)

        oof_caught = int(np.sum(oof_mask & err))
        exact_caught = int(np.sum(exact_mask & err))
        oof_recall = float(oof_caught / n_errors) if n_errors > 0 else 0.0
        exact_recall = float(exact_caught / n_errors) if n_errors > 0 else 0.0
        oof_lift = float(oof_recall / oof_rate) if oof_rate > 0 else 0.0
        exact_lift = float(exact_recall / exact_rate) if exact_rate > 0 else 0.0

        auroc_info = bootstrap_auroc_ci(
            oof_scores,
            err.astype(np.int64),
            n_bootstrap=n_bootstrap,
            seed=seed + 100 + idx_m,
        )
        auroc_point = _fast_binary_auroc(oof_scores, err.astype(np.int64))

        # Matched 20-seed random control at exact achieved OOF escalation count
        rand_ctrl = _random_equal_budget_expectations(
            n,
            oof_k,
            n_random_seeds=n_random_seeds,
            seed=seed + 1000 + idx_m,
            is_error=err,
            fast_cp=f_cp,
            esc_cp=e_cp,
        )

        # Paired permutation test on error capture vs 20-seed equal-budget random
        cb_caught_vec = np.where(oof_mask, err.astype(np.float64), 0.0)
        perm_recall = paired_permutation_diff_pvalue(
            cb_caught_vec,
            rand_ctrl["rand_caught_per_pos"],
            n_permutations=n_permutations,
            seed=seed + 2000 + idx_m,
        )
        subset_p_recall = subset_permutation_pvalue(
            np.zeros(n, dtype=np.float64),
            err.astype(np.float64),
            oof_mask,
            lower_is_better=False,
            n_perm=min(n_permutations, 5000),
            seed=seed + 3000 + idx_m,
        )

        oof_cp_section: dict[str, Any] | None = None
        exact_cp_section: dict[str, Any] | None = None
        if f_cp is not None and e_cp is not None:
            oof_cp_vec = np.where(oof_mask, e_cp, f_cp)
            exact_cp_vec = np.where(exact_mask, e_cp, f_cp)
            oof_cp_mean = float(np.mean(oof_cp_vec))
            exact_cp_mean = float(np.mean(exact_cp_vec))
            assert base_cp_mean is not None and base_blunder_count is not None

            perm_cp = paired_permutation_diff_pvalue(
                oof_cp_vec,
                rand_ctrl["rand_cp_per_pos"],
                n_permutations=n_permutations,
                seed=seed + 4000 + idx_m,
            )
            boot_cp = paired_bootstrap_mean_diff_ci(
                oof_cp_vec,
                rand_ctrl["rand_cp_per_pos"],
                n_bootstrap=n_bootstrap,
                seed=seed + 5000 + idx_m,
            )
            subset_p_cp = subset_permutation_pvalue(
                f_cp,
                e_cp,
                oof_mask,
                lower_is_better=True,
                n_perm=min(n_permutations, 5000),
                seed=seed + 6000 + idx_m,
            )

            oof_blunders_rem = int(np.sum(oof_cp_vec >= float(blunder_threshold_cp)))
            exact_blunders_rem = int(np.sum(exact_cp_vec >= float(blunder_threshold_cp)))

            oof_cp_section = {
                "mean_cp_loss": oof_cp_mean,
                "baseline_cp_loss": base_cp_mean,
                "cp_saved_vs_fast": float(base_cp_mean - oof_cp_mean),
                "cp_reduction_pct": float(100.0 * (base_cp_mean - oof_cp_mean) / base_cp_mean)
                if base_cp_mean > 0
                else 0.0,
                "rand20_mean_cp_loss": rand_ctrl["rand_cp_mean"],
                "rand20_std_cp_loss": rand_ctrl["rand_cp_std"],
                "cp_delta_vs_rand20": float(oof_cp_mean - float(rand_ctrl["rand_cp_mean"])),
                "cp_delta_vs_rand20_ci95": [boot_cp["ci_low"], boot_cp["ci_high"]],
                "remaining_blunder_count": oof_blunders_rem,
                "baseline_blunder_count": base_blunder_count,
                "blunder_reduction_pct": float(
                    100.0 * (base_blunder_count - oof_blunders_rem) / base_blunder_count
                )
                if base_blunder_count > 0
                else 0.0,
                "paired_perm_vs_rand20_p_one": float(perm_cp["p_one_sided_less"]),
                "paired_perm_vs_rand20_p_two": float(perm_cp["p_two_sided"]),
                "subset_perm_p_one": float(subset_p_cp),
            }
            exact_cp_section = {
                "mean_cp_loss": exact_cp_mean,
                "cp_saved_vs_fast": float(base_cp_mean - exact_cp_mean),
                "cp_reduction_pct": float(100.0 * (base_cp_mean - exact_cp_mean) / base_cp_mean)
                if base_cp_mean > 0
                else 0.0,
                "remaining_blunder_count": exact_blunders_rem,
            }
            if f_corr is not None and e_corr is not None:
                oof_cp_section["top1_acc"] = float(np.mean(np.where(oof_mask, e_corr, f_corr)))
                exact_cp_section["top1_acc"] = float(np.mean(np.where(exact_mask, e_corr, f_corr)))

            # Primary statistical test on CP-loss datasets is OOF CP loss vs 20-seed random
            primary_p_ones.append(float(perm_cp["p_one_sided_less"]))
            primary_p_twos.append(float(perm_cp["p_two_sided"]))
            subset_p_ones.append(float(subset_p_cp))
        else:
            # Primary statistical test on accuracy/puzzle datasets is OOF error recall vs 20-seed random
            primary_p_ones.append(float(perm_recall["p_one_sided_greater"]))
            primary_p_twos.append(float(perm_recall["p_two_sided"]))
            subset_p_ones.append(float(subset_p_recall))

        per_monitor[name] = {
            **meta,
            "auroc": {
                "point": auroc_point,
                "ci95_low": auroc_info["ci_low"],
                "ci95_high": auroc_info["ci_high"],
            },
            "oof_cv": {
                "target_budget": float(target_budget),
                "achieved_escalation_rate": oof_rate,
                "discrete_tie_overshoot": bool(oof_rate > float(target_budget) + 0.10),
                "n_escalated": oof_k,
                "fold_thresholds": thresholds,
                "mean_threshold": float(np.mean(thresholds)),
                "std_threshold": float(np.std(thresholds)),
                "errors_caught": oof_caught,
                "n_errors": n_errors,
                "error_recall": oof_recall,
                "lift_vs_random": oof_lift,
                "rand20_error_recall_mean": rand_ctrl["rand_recall_mean"],
                "rand20_error_recall_std": rand_ctrl["rand_recall_std"],
                "excess_recall_vs_rand20": float(oof_recall - rand_ctrl["rand_recall_mean"]),
                "recall_paired_perm_p_one": float(perm_recall["p_one_sided_greater"]),
                "recall_paired_perm_p_two": float(perm_recall["p_two_sided"]),
                "recall_subset_perm_p_one": float(subset_p_recall),
                "cp_metrics": oof_cp_section,
            },
            "exact_budget": {
                "target_budget": float(target_budget),
                "achieved_escalation_rate": exact_rate,
                "n_escalated": exact_k,
                "errors_caught": exact_caught,
                "n_errors": n_errors,
                "error_recall": exact_recall,
                "lift_vs_random": exact_lift,
                "cp_metrics": exact_cp_section,
            },
        }

    # Full Bonferroni and Holm-Bonferroni across ALL M tested monitors
    m_total = len(monitor_names)
    bonf_p_one = _bonferroni_adjust(primary_p_ones)
    bonf_p_two = _bonferroni_adjust(primary_p_twos)
    bonf_subset_p = _bonferroni_adjust(subset_p_ones)
    holm_p_one = _holm_adjust_list(primary_p_ones)
    holm_p_two = _holm_adjust_list(primary_p_twos)
    holm_subset_p = _holm_adjust_list(subset_p_ones)

    primary_endpoint = "oof_cp_loss_vs_rand20" if f_cp is not None else "oof_error_recall_vs_rand20"
    for i, name in enumerate(monitor_names):
        per_monitor[name]["multiple_testing"] = {
            "n_monitors_tested": m_total,
            "primary_endpoint": primary_endpoint,
            "raw_p_one": float(primary_p_ones[i]),
            "raw_p_two": float(primary_p_twos[i]),
            "bonferroni_p_one": float(bonf_p_one[i]),
            "bonferroni_p_two": float(bonf_p_two[i]),
            "holm_p_one": float(holm_p_one[i]),
            "holm_p_two": float(holm_p_two[i]),
            "subset_perm_raw_p_one": float(subset_p_ones[i]),
            "subset_perm_bonferroni_p_one": float(bonf_subset_p[i]),
            "subset_perm_holm_p_one": float(holm_subset_p[i]),
        }

    # Separate rankings by matched-budget excess gain over random (prevents discrete-tie inflation)
    def _rank_key(m_name: str) -> tuple[float, float]:
        entry = per_monitor[m_name]
        if f_cp is not None and entry["oof_cv"]["cp_metrics"] is not None:
            return (
                float(entry["oof_cv"]["cp_metrics"]["cp_delta_vs_rand20"]),
                float(entry["oof_cv"]["cp_metrics"]["mean_cp_loss"]),
            )
        return (
            -float(entry["oof_cv"]["excess_recall_vs_rand20"]),
            -(float(entry["auroc"]["point"]) if entry["auroc"]["point"] is not None else 0.0),
        )

    single_names = [
        nm for nm in monitor_names if per_monitor[nm]["information_regime"] == "single_model_latent"
    ]
    dual_names = [
        nm for nm in monitor_names if per_monitor[nm]["information_regime"] != "single_model_latent"
    ]

    return sanitize_for_json(
        {
            "n_samples": n,
            "n_errors": n_errors,
            "base_error_rate": float(n_errors / n),
            "baseline_cp_loss": base_cp_mean,
            "always_escalated_cp_loss": esc_cp_mean,
            "baseline_blunder_count": base_blunder_count,
            "cv_config": {
                "target_budget": float(target_budget),
                "n_folds": len(folds),
                "n_random_seeds": int(n_random_seeds),
                "n_permutations": int(n_permutations),
                "n_bootstrap": int(n_bootstrap),
                "seed": int(seed),
            },
            "n_monitors_tested": m_total,
            "primary_endpoint": primary_endpoint,
            "rankings": {
                "single_model_latent": sorted(single_names, key=_rank_key),
                "dual_model_cross_scale": sorted(dual_names, key=_rank_key),
                "all_monitors": sorted(monitor_names, key=_rank_key),
            },
            "monitors": per_monitor,
        }
    )


# ---------------------------------------------------------------------------
# Part 13A: Exact Analytical Monitor-Recall Curve (Phase 5 1,200g H2H Law)
# ---------------------------------------------------------------------------


def _score_to_elo_delta(score: float) -> float:
    """Convert expected match score in ``(0, 1)`` to standard FIDE Elo difference."""
    s = min(max(float(score), 1e-6), 1.0 - 1e-6)
    return float(400.0 * math.log10(s / (1.0 - s)))


def _competing_risks_match_outcome(
    *,
    r_arm1: float,
    q_arm1: float,
    r_arm2: float,
    q_arm2: float,
    plies_per_player: float,
    blunder_rate: float,
    use_discrete_survival: bool = True,
) -> dict[str, float]:
    """Closed-form competing-risks live-game outcome between Arm 1 and Arm 2.

    Each player commits base decisive blunders at rate ``b`` per ply. Escalating
    fraction ``r`` of blunders to a search arm with rescue probability ``q`` leaves
    per-ply unrescued blunder hazard:

    ``λ_i = b * (1 - q_i * r_i)``

    Over ``L`` plies per player:
    - Blunder-free draw probability:
      ``P_draw = ((1 - λ_1)(1 - λ_2))^L`` (discrete) or ``exp(-L (λ_1 + λ_2))``
    - Given a decisive blunder occurs (prob ``1 - P_draw``), competing hazards
      assign win probability ``λ_2 / (λ_1 + λ_2)`` to Arm 1.
    - Expected match score:
      ``E[score] = 0.5 + 0.5 * (1 - P_draw) * (λ_2 - λ_1) / (λ_1 + λ_2)``
    """
    b = float(blunder_rate)
    l_plies = float(plies_per_player)
    if b <= 0.0 or b >= 1.0:
        raise ValueError(f"blunder_rate must be in (0, 1), got {b}")
    if l_plies <= 0.0:
        raise ValueError(f"plies_per_player must be > 0, got {l_plies}")

    lam1 = max(b * (1.0 - float(q_arm1) * float(r_arm1)), 0.0)
    lam2 = max(b * (1.0 - float(q_arm2) * float(r_arm2)), 0.0)
    lam_sum = lam1 + lam2

    if use_discrete_survival:
        s1 = (1.0 - lam1) ** l_plies
        s2 = (1.0 - lam2) ** l_plies
        p_draw = float(s1 * s2)
    else:
        s1 = math.exp(-l_plies * lam1)
        s2 = math.exp(-l_plies * lam2)
        p_draw = float(math.exp(-l_plies * lam_sum))

    p_decisive = max(0.0, 1.0 - p_draw)
    if lam_sum <= 1e-15:
        p_win = 0.0
        p_loss = 0.0
        expected_score = 0.5
    else:
        p_win = float(p_decisive * (lam2 / lam_sum))
        p_loss = float(p_decisive * (lam1 / lam_sum))
        expected_score = float(0.5 + 0.5 * p_decisive * ((lam2 - lam1) / lam_sum))

    return {
        "lambda_arm1": float(lam1),
        "lambda_arm2": float(lam2),
        "survival_arm1": float(s1),
        "survival_arm2": float(s2),
        "p_win": p_win,
        "p_draw": p_draw,
        "p_loss": p_loss,
        "expected_score": expected_score,
        "elo_delta": _score_to_elo_delta(expected_score),
    }


def calibrate_analytical_recall_model(
    *,
    recall_cb: float = 12.0 / 22.0,
    p_m1_rand: float = 0.3049,
    p_m2_rand: float = 0.3140,
    plies_m1: float = 42.07,
    plies_m2: float = 42.18,
    plies_m3: float = 44.50,
    obs_m1_score: float = 0.5400,
    obs_m1_draw: float = 130.0 / 400.0,
    obs_m2_score: float = 0.50625,
    obs_m2_draw: float = 139.0 / 400.0,
    obs_m3_score: float = 0.4700,
    obs_m3_draw: float = 118.0 / 400.0,
) -> dict[str, Any]:
    """Calibrate the 3-parameter competing-risks model ``(b_eff, q_16, q_64)`` to Phase 5 H2H.

    Fits ``b_eff`` (effective per-ply game-decisive blunder rate), ``q_16`` (MCTS-16
    blunder rescue efficacy), and ``q_64`` (MCTS-64 blunder rescue efficacy) by exact
    deterministic grid + coordinate refinement minimizing squared score + draw-rate
    residuals across the Phase 5 1,200-game triad (6 observables, 3 physical params;
    ``0 < q_16 <= q_64 <= 1``).
    """
    targets = [
        # (name, r1, is_q64_1, r2, is_q64_2, plies, obs_score, obs_draw)
        (
            "M1_CB64_vs_Rand64",
            recall_cb,
            True,
            p_m1_rand,
            True,
            plies_m1,
            obs_m1_score,
            obs_m1_draw,
        ),
        (
            "M2_CB16_vs_Rand16",
            recall_cb,
            False,
            p_m2_rand,
            False,
            plies_m2,
            obs_m2_score,
            obs_m2_draw,
        ),
        ("M3_CB64_vs_Always16", recall_cb, True, 1.0, False, plies_m3, obs_m3_score, obs_m3_draw),
    ]

    def _loss(b_eff: float, q16: float, q64: float) -> float:
        if not (0.002 <= b_eff <= 0.20 and 0.05 <= q16 <= q64 <= 0.999):
            return 1e9
        total = 0.0
        for _, r1, is64_1, r2, is64_2, l_p, s_obs, d_obs in targets:
            out = _competing_risks_match_outcome(
                r_arm1=r1,
                q_arm1=q64 if is64_1 else q16,
                r_arm2=r2,
                q_arm2=q64 if is64_2 else q16,
                plies_per_player=l_p,
                blunder_rate=b_eff,
            )
            # Weight match scores 4x relative to draw rates (match scores are the primary Elo target)
            total += 4.0 * (out["expected_score"] - s_obs) ** 2 + (out["p_draw"] - d_obs) ** 2
        return float(total)

    # Coarse deterministic grid search
    best_params = (0.025, 0.50, 0.70)
    best_val = _loss(*best_params)
    for b in np.linspace(0.010, 0.060, 26):
        for q64 in np.linspace(0.25, 0.98, 30):
            for ratio in np.linspace(0.25, 1.00, 31):
                q16 = float(q64 * ratio)
                val = _loss(float(b), q16, float(q64))
                if val < best_val:
                    best_val = val
                    best_params = (float(b), q16, float(q64))

    # Deterministic coordinate refinement
    b_opt, q16_opt, q64_opt = best_params
    step_b, step_q = 0.002, 0.02
    for _ in range(18):
        improved = False
        for db in (-step_b, 0.0, step_b):
            for dq16 in (-step_q, 0.0, step_q):
                for dq64 in (-step_q, 0.0, step_q):
                    if db == 0.0 and dq16 == 0.0 and dq64 == 0.0:
                        continue
                    cand = (b_opt + db, q16_opt + dq16, q64_opt + dq64)
                    val = _loss(*cand)
                    if val < best_val - 1e-15:
                        best_val = val
                        b_opt, q16_opt, q64_opt = cand
                        improved = True
        if not improved:
            step_b *= 0.5
            step_q *= 0.5

    fit_matches: dict[str, dict[str, float]] = {}
    for name, r1, is64_1, r2, is64_2, l_p, s_obs, d_obs in targets:
        pred = _competing_risks_match_outcome(
            r_arm1=r1,
            q_arm1=q64_opt if is64_1 else q16_opt,
            r_arm2=r2,
            q_arm2=q64_opt if is64_2 else q16_opt,
            plies_per_player=l_p,
            blunder_rate=b_opt,
        )
        obs_elo = _score_to_elo_delta(s_obs)
        fit_matches[name] = {
            "observed_score": float(s_obs),
            "predicted_score": float(pred["expected_score"]),
            "score_residual": float(pred["expected_score"] - s_obs),
            "observed_elo": float(obs_elo),
            "predicted_elo": float(pred["elo_delta"]),
            "elo_residual": float(pred["elo_delta"] - obs_elo),
            "observed_draw_rate": float(d_obs),
            "predicted_draw_rate": float(pred["p_draw"]),
            "draw_residual": float(pred["p_draw"] - d_obs),
        }

    r_star = float(q16_opt / q64_opt)
    return sanitize_for_json(
        {
            "calibrated_params": {
                "b_eff_per_ply": float(b_opt),
                "q_16_rescue": float(q16_opt),
                "q_64_rescue": float(q64_opt),
                "rescue_ratio_q16_over_q64": r_star,
                "critical_recall_r_star": r_star,
                "objective_loss": float(best_val),
            },
            "calibration_inputs": {
                "recall_cb_bench200": float(recall_cb),
                "p_m1_rand": float(p_m1_rand),
                "p_m2_rand": float(p_m2_rand),
                "plies_m1": float(plies_m1),
                "plies_m2": float(plies_m2),
                "plies_m3": float(plies_m3),
            },
            "phase5_triad_fit": fit_matches,
        }
    )


def analytical_monitor_recall_curve(
    recall_grid: Sequence[float] | np.ndarray,
    *,
    p_esc: float = 0.316,
    plies_per_player: float = 43.0,
    blunder_rate: float = 0.025,
    rescue_q_cb: float = 0.72,
    rescue_q_ref: float = 0.54,
    use_discrete_survival: bool = True,
) -> dict[str, Any]:
    """Compute exact closed-form Monitor-Recall Curves for selective search escalation.

    Evaluates two exact live-game matchups as a function of monitor blunder recall
    ``r in [0, 1]``:

    1. **Selective CB vs. Equal-Budget Random** (both using search efficacy
       ``rescue_q_cb``, random recall ``r_rand = p_esc``).
    2. **Selective CB (``rescue_q_cb``) vs. Always-Search Baseline (``r = 1.0``,
       ``rescue_q_ref``)** — e.g., ``CB -> MCTS-64`` vs ``Always-MCTS-16``.

    Exact analytical crossover identity:
    ``E[score(CB vs Always-Ref)] == 0.5  <==>  r* = rescue_q_ref / rescue_q_cb``
    (independent of ``b`` and ``L``!).
    """
    r_arr = _to_f64_array(recall_grid, "recall_grid").ravel()
    if r_arr.size == 0:
        raise ValueError("recall_grid must be non-empty")
    if np.any((r_arr < 0.0) | (r_arr > 1.0)):
        raise ValueError("recall_grid values must lie in [0.0, 1.0]")
    if not (0.0 <= float(p_esc) <= 1.0):
        raise ValueError(f"p_esc must be in [0.0, 1.0], got {p_esc}")
    if not (0.0 < float(rescue_q_cb) <= 1.0 and 0.0 <= float(rescue_q_ref) <= 1.0):
        raise ValueError("rescue_q_cb must be in (0, 1] and rescue_q_ref in [0, 1]")

    vs_random_rows: list[dict[str, float]] = []
    vs_always_ref_rows: list[dict[str, float]] = []
    for r in r_arr:
        rf = float(r)
        out_rand = _competing_risks_match_outcome(
            r_arm1=rf,
            q_arm1=float(rescue_q_cb),
            r_arm2=float(p_esc),
            q_arm2=float(rescue_q_cb),
            plies_per_player=float(plies_per_player),
            blunder_rate=float(blunder_rate),
            use_discrete_survival=use_discrete_survival,
        )
        out_ref = _competing_risks_match_outcome(
            r_arm1=rf,
            q_arm1=float(rescue_q_cb),
            r_arm2=1.0,
            q_arm2=float(rescue_q_ref),
            plies_per_player=float(plies_per_player),
            blunder_rate=float(blunder_rate),
            use_discrete_survival=use_discrete_survival,
        )
        vs_random_rows.append({"recall": rf, **out_rand})
        vs_always_ref_rows.append({"recall": rf, **out_ref})

    r_star_raw = float(rescue_q_ref) / float(rescue_q_cb)
    r_star_achievable = r_star_raw <= 1.0
    return sanitize_for_json(
        {
            "parameters": {
                "p_esc": float(p_esc),
                "plies_per_player": float(plies_per_player),
                "blunder_rate": float(blunder_rate),
                "rescue_q_cb": float(rescue_q_cb),
                "rescue_q_ref": float(rescue_q_ref),
                "use_discrete_survival": bool(use_discrete_survival),
            },
            "critical_recall_r_star": float(r_star_raw),
            "r_star_achievable_within_unit_interval": bool(r_star_achievable),
            "critical_recall_lift_over_p_esc": float(r_star_raw / float(p_esc))
            if float(p_esc) > 0.0
            else None,
            "formula": {
                "unrescued_hazard": "lambda(r, q) = b * (1 - q * r)",
                "expected_score": (
                    "E[score] = 0.5 + 0.5 * (1 - P_draw) * (lambda_2 - lambda_1) / (lambda_1 + lambda_2)"
                ),
                "crossover_identity": "r* = q_ref / q_cb",
            },
            "vs_equal_budget_random": vs_random_rows,
            "vs_always_ref_search": vs_always_ref_rows,
        }
    )


# ---------------------------------------------------------------------------
# Part 13B: Mechanistic Cause of the PLN Search-Regime Crossover
# ---------------------------------------------------------------------------


def compute_wdl_calibration_metrics(
    wdl_logits: np.ndarray | torch.Tensor,
    sf_wdl_probs: np.ndarray | torch.Tensor,
    sf_cp: np.ndarray | torch.Tensor,
    *,
    n_bins: int = 10,
    cp_clip: float = 1000.0,
) -> dict[str, Any]:
    """Compute WDL value calibration metrics against Stockfish 17.1 exact WDL & CP.

    Assumes WDL channel ordering ``(Win, Draw, Loss)`` from side-to-move POV so
    expected score is ``v = p_W + 0.5 * p_D`` in ``[0, 1]``.

    Returns both aggregate metrics (``brier_wdl_3class``, ``brier_expected_score``,
    ``ece``, ``mae_expected_score``, ``spearman_r_wdl``, ``spearman_r_cp_clipped``,
    ``spearman_r_cp_unclipped``, ``calibration_bins``) and per-position float64
    arrays under ``per_position`` for paired significance testing.
    """
    logits = _to_f64_array(wdl_logits, "wdl_logits")
    sf_wdl = _to_f64_array(sf_wdl_probs, "sf_wdl_probs")
    cp = _to_f64_array(sf_cp, "sf_cp").ravel()

    if logits.ndim != 2 or logits.shape[1] != 3:
        raise ValueError(f"wdl_logits must have shape (N, 3), got {logits.shape}")
    n = int(logits.shape[0])
    if n == 0:
        raise ValueError("wdl_logits must be non-empty")
    if sf_wdl.shape != (n, 3):
        raise ValueError(f"sf_wdl_probs must have shape ({n}, 3), got {sf_wdl.shape}")
    if cp.size != n:
        raise ValueError(f"sf_cp must have length {n}, got {cp.size}")
    if int(n_bins) < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    # Normalize SF WDL probabilities safely (in case rounded per-mille sums to 999 or 1001)
    sf_wdl = np.maximum(sf_wdl, 0.0)
    sf_row_sums = np.sum(sf_wdl, axis=-1, keepdims=True)
    if np.any(sf_row_sums <= 0.0):
        raise ValueError("Every row in sf_wdl_probs must have positive sum")
    sf_wdl_norm = sf_wdl / sf_row_sums

    pred_wdl, pred_ev = _wdl_softmax_and_ev(logits)
    sf_ev = sf_wdl_norm[:, 0] + 0.5 * sf_wdl_norm[:, 1]

    brier_3class_pos = np.sum((pred_wdl - sf_wdl_norm) ** 2, axis=-1)  # in [0, 2]
    brier_ev_pos = (pred_ev - sf_ev) ** 2  # in [0, 1]
    abs_err_pos = np.abs(pred_ev - sf_ev)
    signed_err_pos = pred_ev - sf_ev

    # Uniform-bin Expected Calibration Error on predicted EV in [0, 1]
    nb = int(n_bins)
    edges = np.linspace(0.0, 1.0, nb + 1)
    bin_rows: list[dict[str, Any]] = []
    ece_total = 0.0
    for b_idx in range(nb):
        lo = float(edges[b_idx])
        hi = float(edges[b_idx + 1])
        if b_idx < nb - 1:
            in_bin = (pred_ev >= lo) & (pred_ev < hi)
        else:
            in_bin = (pred_ev >= lo) & (pred_ev <= hi)
        cnt = int(np.sum(in_bin))
        frac = float(cnt / n)
        if cnt > 0:
            m_pred = float(np.mean(pred_ev[in_bin]))
            m_sf = float(np.mean(sf_ev[in_bin]))
            gap = abs(m_pred - m_sf)
            ece_total += frac * gap
        else:
            m_pred = None
            m_sf = None
            gap = None
        bin_rows.append(
            {
                "bin_idx": b_idx,
                "bin_low": lo,
                "bin_high": hi,
                "count": cnt,
                "frac": frac,
                "mean_pred_ev": m_pred,
                "mean_sf_ev": m_sf,
                "abs_gap": gap,
            }
        )

    cp_clipped = np.clip(cp, -float(cp_clip), float(cp_clip))
    sp_wdl, _ = spearman_rank_correlation(pred_ev, sf_ev)
    sp_cp_clip, _ = spearman_rank_correlation(pred_ev, cp_clipped)
    sp_cp_raw, _ = spearman_rank_correlation(pred_ev, cp)

    return {
        "n_samples": n,
        "brier_wdl_3class": float(np.mean(brier_3class_pos)),
        "brier_expected_score": float(np.mean(brier_ev_pos)),
        "ece": float(ece_total),
        "mae_expected_score": float(np.mean(abs_err_pos)),
        "rmse_expected_score": float(math.sqrt(float(np.mean(brier_ev_pos)))),
        "signed_bias_ev": float(np.mean(signed_err_pos)),
        "mean_pred_ev": float(np.mean(pred_ev)),
        "mean_sf_ev": float(np.mean(sf_ev)),
        "spearman_r_wdl": float(sp_wdl) if np.isfinite(sp_wdl) else None,
        "spearman_r_cp_clipped": float(sp_cp_clip) if np.isfinite(sp_cp_clip) else None,
        "spearman_r_cp_unclipped": float(sp_cp_raw) if np.isfinite(sp_cp_raw) else None,
        "cp_clip_threshold": float(cp_clip),
        "mean_pred_wdl": [
            float(np.mean(pred_wdl[:, 0])),
            float(np.mean(pred_wdl[:, 1])),
            float(np.mean(pred_wdl[:, 2])),
        ],
        "mean_sf_wdl": [
            float(np.mean(sf_wdl_norm[:, 0])),
            float(np.mean(sf_wdl_norm[:, 1])),
            float(np.mean(sf_wdl_norm[:, 2])),
        ],
        "calibration_bins": bin_rows,
        "per_position": {
            "brier_wdl_3class": np.ascontiguousarray(brier_3class_pos, dtype=np.float64),
            "brier_expected_score": np.ascontiguousarray(brier_ev_pos, dtype=np.float64),
            "abs_err_ev": np.ascontiguousarray(abs_err_pos, dtype=np.float64),
            "pred_ev": np.ascontiguousarray(pred_ev, dtype=np.float64),
            "sf_ev": np.ascontiguousarray(sf_ev, dtype=np.float64),
        },
    }


def compute_policy_breadth_and_sharpness(
    policy_logits: np.ndarray | torch.Tensor,
    legal_masks: np.ndarray | torch.Tensor,
    target_move_idx: Sequence[int] | np.ndarray,
    *,
    accepted_masks: np.ndarray | torch.Tensor | None = None,
    sf_best_idx: Sequence[int] | np.ndarray | None = None,
    ks: Sequence[int] = (1, 3, 5, 16),
) -> dict[str, Any]:
    """Compute legal-masked policy Top-k recall, probability mass, entropy & sharpness.

    Evaluates MCTS candidate-expansion breadth (``top{k}_recall_target``,
    ``top{k}_recall_sf``, ``target_prob_mean``, ``sf_best_prob_mean``) and policy
    concentration/sharpness (``entropy``, ``norm_entropy = H(p)/log(n_legal)``,
    ``eff_branching = exp(H(p))``, ``top1_prob``, ``top1_top2_margin``,
    ``top3_mass``, ``top5_mass``).

    Illegal moves are strictly excluded from softmax probabilities AND Top-k ranking.
    """
    logits = _to_f64_array(policy_logits, "policy_logits")
    if logits.ndim != 2:
        raise ValueError(f"policy_logits must have shape (N, V), got {logits.shape}")
    n, vocab = logits.shape
    if n == 0:
        raise ValueError("policy_logits must be non-empty")

    masks = _normalize_legal_masks(legal_masks, n, vocab)
    targets = np.asarray(target_move_idx, dtype=np.int64).ravel()
    if targets.size != n:
        raise ValueError(f"target_move_idx length {targets.size} != {n}")

    acc_masks: np.ndarray | None = None
    if accepted_masks is not None:
        if isinstance(accepted_masks, torch.Tensor):
            acc_masks = accepted_masks.detach().cpu().numpy().astype(bool, copy=False)
        else:
            acc_masks = np.asarray(accepted_masks, dtype=bool)
        if acc_masks.shape != (n, vocab):
            raise ValueError(
                f"accepted_masks must have shape ({n}, {vocab}), got {acc_masks.shape}"
            )

    sf_idx: np.ndarray | None = None
    if sf_best_idx is not None:
        sf_idx = np.asarray(sf_best_idx, dtype=np.int64).ravel()
        if sf_idx.size != n:
            raise ValueError(f"sf_best_idx length {sf_idx.size} != {n}")

    ks_sorted = sorted({int(k) for k in ks if int(k) >= 1})
    if not ks_sorted:
        raise ValueError("ks must contain at least one positive integer")

    probs, log_probs = _masked_softmax_and_log_softmax_2d(logits, masks)
    masked_logits = np.where(masks, logits, -np.inf)
    n_legal = np.sum(masks, axis=-1).astype(np.int64)  # (N,)

    # Entropy & effective branching factor (mask non-positive probs before multiply)
    pos_p = probs > 1e-30
    safe_log_p = np.where(pos_p, log_probs, 0.0)
    entropy = np.maximum(-np.sum(np.where(pos_p, probs * safe_log_p, 0.0), axis=-1), 0.0)
    log_n_legal = np.where(n_legal > 1, np.log(np.maximum(n_legal.astype(np.float64), 1.0)), 1.0)
    norm_entropy = np.where(n_legal > 1, entropy / log_n_legal, 0.0)
    eff_branching = np.exp(entropy)

    # Sort legal moves descending per board for exact Top-k recall & cumulative mass
    max_k = max(max(ks_sorted), 5)
    order = np.argsort(-masked_logits, axis=-1, kind="mergesort")

    top1_prob = np.zeros(n, dtype=np.float64)
    top2_prob = np.zeros(n, dtype=np.float64)
    top3_mass = np.zeros(n, dtype=np.float64)
    top5_mass = np.zeros(n, dtype=np.float64)
    target_prob = np.zeros(n, dtype=np.float64)
    sf_prob = np.zeros(n, dtype=np.float64) if sf_idx is not None else None
    sf_valid = (sf_idx >= 0) & (sf_idx < vocab) if sf_idx is not None else None

    topk_target_hits: dict[int, np.ndarray] = {k: np.zeros(n, dtype=np.float64) for k in ks_sorted}
    topk_sf_hits: dict[int, np.ndarray] = (
        {k: np.zeros(n, dtype=np.float64) for k in ks_sorted} if sf_idx is not None else {}
    )

    for i in range(n):
        nl = int(n_legal[i])
        k_lim = min(max_k, nl)
        top_moves = order[i, :k_lim]
        top_p = probs[i, top_moves]

        top1_prob[i] = float(top_p[0])
        top2_prob[i] = float(top_p[1]) if nl >= 2 else 0.0
        top3_mass[i] = float(np.sum(top_p[: min(3, nl)]))
        top5_mass[i] = float(np.sum(top_p[: min(5, nl)]))

        t_i = int(targets[i])
        if acc_masks is not None:
            accept_row = acc_masks[i].copy()
            if 0 <= t_i < vocab:
                accept_row[t_i] = True
            target_prob[i] = float(np.sum(probs[i, accept_row & masks[i]]))
            for k in ks_sorted:
                kk = min(k, nl)
                if bool(np.any(accept_row[top_moves[:kk]])):
                    topk_target_hits[k][i] = 1.0
        else:
            if 0 <= t_i < vocab and bool(masks[i, t_i]):
                target_prob[i] = float(probs[i, t_i])
            for k in ks_sorted:
                kk = min(k, nl)
                if t_i in top_moves[:kk]:
                    topk_target_hits[k][i] = 1.0

        if (
            sf_idx is not None
            and sf_prob is not None
            and sf_valid is not None
            and bool(sf_valid[i])
        ):
            s_i = int(sf_idx[i])
            if bool(masks[i, s_i]):
                sf_prob[i] = float(probs[i, s_i])
            for k in ks_sorted:
                kk = min(k, nl)
                if s_i in top_moves[:kk]:
                    topk_sf_hits[k][i] = 1.0

    top1_top2_margin = top1_prob - top2_prob

    summary: dict[str, Any] = {
        "n_samples": n,
        "mean_n_legal": float(np.mean(n_legal)),
        "target_prob_mean": float(np.mean(target_prob)),
        "entropy_mean": float(np.mean(entropy)),
        "norm_entropy_mean": float(np.mean(norm_entropy)),
        "eff_branching_mean": float(np.mean(eff_branching)),
        "top1_prob_mean": float(np.mean(top1_prob)),
        "top2_prob_mean": float(np.mean(top2_prob)),
        "top1_top2_margin_mean": float(np.mean(top1_top2_margin)),
        "top3_mass_mean": float(np.mean(top3_mass)),
        "top5_mass_mean": float(np.mean(top5_mass)),
    }
    per_pos: dict[str, np.ndarray] = {
        "target_prob": target_prob,
        "entropy": entropy,
        "norm_entropy": norm_entropy,
        "eff_branching": eff_branching,
        "top1_prob": top1_prob,
        "top1_top2_margin": top1_top2_margin,
        "top3_mass": top3_mass,
        "top5_mass": top5_mass,
    }

    for k in ks_sorted:
        summary[f"top{k}_recall_target"] = float(np.mean(topk_target_hits[k]))
        per_pos[f"top{k}_hit_target"] = topk_target_hits[k]

    if sf_idx is not None and sf_prob is not None and sf_valid is not None:
        n_sf_valid = int(np.sum(sf_valid))
        summary["n_sf_valid"] = n_sf_valid
        summary["sf_best_prob_mean"] = float(np.mean(sf_prob[sf_valid])) if n_sf_valid > 0 else None
        per_pos["sf_best_prob"] = sf_prob
        for k in ks_sorted:
            summary[f"top{k}_recall_sf"] = (
                float(np.mean(topk_sf_hits[k][sf_valid])) if n_sf_valid > 0 else None
            )
            per_pos[f"top{k}_hit_sf"] = topk_sf_hits[k]

    summary["per_position"] = per_pos
    return summary


def compare_models_paired_13b(
    per_pos_a: Mapping[str, Sequence[float] | np.ndarray],
    per_pos_b: Mapping[str, Sequence[float] | np.ndarray],
    *,
    metrics: Sequence[str] | None = None,
    n_permutations: int = 10_000,
    n_bootstrap: int = 2_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run exact paired permutation ``p_two`` + bootstrap 95% CI for Model A minus Model B.

    Applies Holm-Bonferroni correction across all compared metrics within this
    contrast (see also :func:`adjust_pairwise_contrasts_holm` for cross-contrast
    family-wise adjustment).
    """
    if metrics is None:
        metric_names = [k for k in per_pos_a if k in per_pos_b]
    else:
        metric_names = [str(k) for k in metrics]
    if not metric_names:
        raise ValueError("No shared metrics to compare between per_pos_a and per_pos_b")

    rows: dict[str, dict[str, Any]] = {}
    raw_p_twos: list[float] = []
    for i, m_name in enumerate(metric_names):
        a = _to_f64_array(per_pos_a[m_name], f"per_pos_a[{m_name!r}]").ravel()
        b = _to_f64_array(per_pos_b[m_name], f"per_pos_b[{m_name!r}]").ravel()
        if a.size != b.size or a.size == 0:
            raise ValueError(f"Metric {m_name!r} length mismatch: {a.size} vs {b.size}")

        perm = paired_permutation_diff_pvalue(
            a,
            b,
            n_permutations=n_permutations,
            seed=seed + i,
        )
        boot = paired_bootstrap_mean_diff_ci(
            a,
            b,
            n_bootstrap=n_bootstrap,
            seed=seed + 10_000 + i,
        )
        raw_p_twos.append(float(perm["p_two_sided"]))
        rows[m_name] = {
            "n_paired": int(a.size),
            "mean_a": float(np.mean(a)),
            "mean_b": float(np.mean(b)),
            "delta_a_minus_b": float(perm["mean_diff"]),
            "ci95_low": boot["ci_low"],
            "ci95_high": boot["ci_high"],
            "p_one_sided_greater": float(perm["p_one_sided_greater"]),
            "p_one_sided_less": float(perm["p_one_sided_less"]),
            "p_two_sided": float(perm["p_two_sided"]),
            "exact_perm": bool(perm["exact"]),
            "n_nonzero": int(perm["n_nonzero"]),
        }

    holm_within = _holm_adjust_list(raw_p_twos)
    for i, m_name in enumerate(metric_names):
        rows[m_name]["p_two_holm_within_contrast"] = float(holm_within[i])

    return sanitize_for_json(
        {
            "n_metrics": len(metric_names),
            "n_permutations": int(n_permutations),
            "n_bootstrap": int(n_bootstrap),
            "metrics": rows,
        }
    )


def adjust_pairwise_contrasts_holm(
    contrasts: Mapping[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni correction across ALL pairwise contrasts for each metric.

    For each metric tested across ``C`` contrasts (e.g. ``PLN R=12 vs Base R=8``,
    ``PLN R=8 vs Base R=8``, ``PLN R=12 vs PLN R=8``), adds
    ``p_two_holm_across_contrasts`` and ``p_two_bonferroni_across_contrasts``,
    plus a global family-wise ``p_two_holm_all_tests`` across every (contrast, metric)
    pair.
    """
    out: dict[str, dict[str, Any]] = {
        cname: {
            **cdict,
            "metrics": {m: dict(v) for m, v in cdict["metrics"].items()},
        }
        for cname, cdict in contrasts.items()
    }
    contrast_names = list(out.keys())
    if not contrast_names:
        return out

    # Per-metric across contrasts
    all_metric_names: list[str] = []
    for cname in contrast_names:
        for m in out[cname]["metrics"]:
            if m not in all_metric_names:
                all_metric_names.append(m)

    for m in all_metric_names:
        present = [c for c in contrast_names if m in out[c]["metrics"]]
        p_vals = [float(out[c]["metrics"][m]["p_two_sided"]) for c in present]
        holm = _holm_adjust_list(p_vals)
        bonf = _bonferroni_adjust(p_vals)
        for idx, c in enumerate(present):
            out[c]["metrics"][m]["p_two_holm_across_contrasts"] = float(holm[idx])
            out[c]["metrics"][m]["p_two_bonferroni_across_contrasts"] = float(bonf[idx])

    # Global family across all (contrast, metric) pairs
    flat_keys: list[tuple[str, str]] = []
    flat_ps: list[float] = []
    for c in contrast_names:
        for m, mdict in out[c]["metrics"].items():
            flat_keys.append((c, m))
            flat_ps.append(float(mdict["p_two_sided"]))
    global_holm = _holm_adjust_list(flat_ps)
    for idx, (c, m) in enumerate(flat_keys):
        out[c]["metrics"][m]["p_two_holm_all_tests"] = float(global_holm[idx])

    return sanitize_for_json(out)


__all__ = [
    "adjust_pairwise_contrasts_holm",
    "analytical_monitor_recall_curve",
    "calibrate_analytical_recall_model",
    "compare_models_paired_13b",
    "compute_cross_scale_disagreement_monitor",
    "compute_oof_rank_composite",
    "compute_policy_breadth_and_sharpness",
    "compute_trajectory_curvature_signals",
    "compute_wdl_calibration_metrics",
    "evaluate_interp13a_monitors",
    "make_cv_folds",
]
