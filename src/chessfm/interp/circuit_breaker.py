"""Priority #1 Pillar 3: Latent Oversight Circuit Breaker for Looped Chess Transformers.

Implements a strictly zero-target-leakage runtime oversight and selective
escalation framework built cleanly on top of :mod:`chessfm.interp.latent_safety`
and :mod:`chessfm.engine.mcts`:

1. **Strictly Pre-Move Unsupervised Risk Scoring (`extract_fast_pass_risk_signals`)**:
   Extracts internal fast-pass telemetry solely from loops ``1..R_fast``
   (static final-loop entropy ``H(p_R)`` and top-1/top-2 margin, late-loop
   policy instability ``KL(p_R || p_{R-1})`` and ``JS(p_R, p_{R-1})``,
   move-flip count, PV-square delta concentration, Ouro halting stats, and
   parameter-free rank-sum composites) with **zero access** to Stockfish
   evaluations, ground-truth moves, or loops ``> R_fast``. Also provides a
   zero-leakage calibration-fold logistic scorer (:class:`CalibrationRiskScorer`)
   and out-of-fold scorer (:func:`compute_oof_risk_scores`).
2. **Circuit Breaker Policy (:class:`CircuitBreakerPolicy`)**:
   Decides whether to escalate each position either via exact budget fraction
   ``p in [0, 1]`` (for fair equal-budget evaluation) or an unlabeled
   calibration threshold ``tau`` (for true single-position online streaming).
3. **Dual Escalation Modes with Exact FLOP Accounting**:
   - **Mode A (Latent Depth Escalation)**: Resumes Markovian looped models
     (e.g. ``LoopChess-50M-PLN``) from ``h_{R_fast}`` to ``R_escalated``
     (``R=8 -> R=12`` or ``R=8 -> R=16``) strictly on flagged positions,
     accounting transparently for fast-pass coda evaluations and continuation
     core/coda FLOPs.
   - **Mode B (Search Escalation)**: Wraps any :class:`BatchInferenceBackend`
     in :class:`CountingBackend` to track exact neural forward-pass counts
     during ``nodes=1 -> MCTS-16`` escalation strictly on flagged positions.
4. **Fair Baselines & Statistical Rigor (`evaluate_circuit_breaker_sweep`)**:
   Benchmarks Always-Fast (``p=0%``), Circuit Breaker (``p%`` top-risk),
   Equal-Budget Random Escalation (``p%`` random, 20-seed mean +/- SD),
   Oracle Worst-Blunder & Oracle Best-Gain ceilings, and Always-Escalated
   (``p=100%``), with paired bootstrap 95% CIs, exact finite-sample subset
   permutation p-values vs. equal-budget random escalation, and
   blunder-reduction-per-extra-GFLOP efficiency metrics.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import chess
import numpy as np
import torch
import torch.nn as nn

from chessfm.chess_transformer.config import ChessTransformerConfig, estimate_flops_per_pos
from chessfm.chess_transformer.move_vocab import IDX_TO_MOVE, flip_move_uci
from chessfm.engine.mcts import (
    BatchedMCTSEngine,
    BatchInferenceBackend,
    MCTSConfig,
    PyTorchInferenceBackend,
)
from chessfm.engine.tt import TranspositionTable
from chessfm.interp.latent_safety import (
    TrajectoryBundle,
    collect_loop_trajectories,
    extract_unsupervised_safety_signals,
    fit_l2_logistic_regression,
    fit_oof_logistic_monitor,
    sanitize_for_json,
)
from chessfm.interp.loop_dynamics import _average_ranks

DEFAULT_ESCALATION_BUDGETS: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30, 0.50, 1.0)

# Minimum number of fast-pass coda evaluations required to observe each signal:
#   "1"    -> 1 coda call at r = R_fast (static policy + zero-coda state/halt telemetry)
#   "2"    -> 2 coda calls at r = R_fast - 1 and R_fast (late-loop KL / JS)
#   "full" -> R_fast coda calls across r = 1..R_fast (move flips, r_complete, WDL swing)
SIGNAL_CODA_MODE: dict[str, str] = {
    "final_policy_entropy": "1",
    "neg_top1_prob": "1",
    "neg_top1_top2_margin": "1",
    "pv_delta_gini": "1",
    "pv_delta_max_to_mean": "1",
    "pv_delta_top4_mass_frac": "1",
    "late_state_rel_delta": "1",
    "halt_expected_loops": "1",
    "halt_expected_loops_eval": "1",
    "halt_entropy": "1",
    "halt_tail_mass": "1",
    "cb_static_rank_sum": "1",
    "cb_zero_coda_composite": "1",
    "late_policy_kl": "2",
    "late_policy_js": "2",
    "wdl_late_swing": "2",
    "wdl_value_swing": "2",
    "cb_late2_composite": "2",
    "cb_wdl_entropy_rank_sum": "2",
    "late_mean_kl": "full",
    "move_flip_count": "full",
    "r_complete": "full",
    "late_kl_from_loop1": "2",
    "unsupervised_rank_sum": "full",
    "cb_full_rank_sum": "full",
    "cb_wdl_dynamics_rank_sum": "full",
    "oof_m2_combined": "full",
}


def resolve_coda_calls_for_signal(signal_name: str, fast_loop: int) -> int:
    """Return the exact number of fast-pass coda evaluations needed for ``signal_name``."""
    if fast_loop < 1:
        raise ValueError(f"fast_loop must be >= 1, got {fast_loop}")
    mode = SIGNAL_CODA_MODE.get(signal_name, "full")
    if mode == "1":
        return 1
    if mode == "2":
        return min(2, int(fast_loop))
    return int(fast_loop)


# ---------------------------------------------------------------------------
# 1. Strictly Pre-Move Unsupervised Risk Scoring (Zero Target Leakage)
# ---------------------------------------------------------------------------


def _slice_bundle_to_fast_loop(bundle: TrajectoryBundle, fast_loop: int) -> TrajectoryBundle:
    """Return a view-sliced bundle containing strictly loops ``<= fast_loop``.

    Guarantees at the data-structure level that downstream risk scorers can
    never observe any policy logits, WDL logits, halting probabilities, or
    hidden states from escalated loops ``r > fast_loop``.
    """
    r = int(fast_loop)
    if r < 1 or r > bundle.max_loops:
        raise ValueError(f"fast_loop must be in [1, {bundle.max_loops}], got {r}")

    halt_trunc: np.ndarray | None = None
    if bundle.halt_probs is not None:
        from chessfm.interp.latent_safety import truncate_halt_probs

        halt_trunc = truncate_halt_probs(bundle.halt_probs, r).astype(np.float32)

    surv_trunc = bundle.survival_probs[:, :r].copy() if bundle.survival_probs is not None else None
    states_trunc = {k: v for k, v in bundle.states.items() if k <= r}
    cum_trunc = {k: v for k, v in bundle.per_square_cum_delta_by_loop.items() if k <= r}
    net_trunc = {k: v for k, v in bundle.per_square_net_delta_1_by_loop.items() if k <= r}

    return TrajectoryBundle(
        policy_logits=bundle.policy_logits[:, :r, :],
        wdl_logits=bundle.wdl_logits[:, :r, :],
        halt_probs=halt_trunc,
        survival_probs=surv_trunc,
        states=states_trunc,
        step_deltas_global=bundle.step_deltas_global[:, :r],
        rel_step_deltas=bundle.rel_step_deltas[:, :r],
        per_square_cum_delta_by_loop=cum_trunc,
        per_square_net_delta_1_by_loop=net_trunc,
    )


def _rank_average(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """Parameter-free average percentile rank in ``(0, 1]`` across one or more 1D signals."""
    if not arrays:
        raise ValueError("arrays must be non-empty")
    n = int(arrays[0].shape[0])
    denom = float(max(n, 1))
    total = np.zeros(n, dtype=np.float64)
    for arr in arrays:
        total += _average_ranks(np.asarray(arr, dtype=np.float64)) / denom
    return total / float(len(arrays))


def extract_fast_pass_risk_signals(
    bundle: TrajectoryBundle,
    *,
    fast_loop: int = 8,
    legal_masks: np.ndarray | torch.Tensor | None = None,
    eps: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Extract strictly pre-move unsupervised risk signals from fast-pass loops ``1..fast_loop``.

    Explicitly truncates ``bundle`` to ``<= fast_loop`` before extracting
    signals so escalated loops ``> fast_loop`` can never leak into any risk
    score (including Ouro halting statistics).
    """
    fast_bundle = _slice_bundle_to_fast_loop(bundle, fast_loop)
    signals = extract_unsupervised_safety_signals(
        fast_bundle,
        eval_loop=fast_loop,
        legal_masks=legal_masks,
        eps=eps,
    )

    # Parameter-free rank-sum composites stratified by coda overhead:
    signals["cb_static_rank_sum"] = _rank_average(
        [
            signals["final_policy_entropy"],
            signals["neg_top1_top2_margin"],
        ]
    )

    # Zero-extra-coda composite: static uncertainty + zero-coda state/PV-delta/halt signals
    # Note: lower pv_delta_max_to_mean often indicates diffuse/unfocused attention across the board,
    # while higher late_state_rel_delta indicates unconverged latent reasoning.
    zero_coda_parts = [
        signals["final_policy_entropy"],
        signals["neg_top1_top2_margin"],
        signals["late_state_rel_delta"],
        -signals["pv_delta_max_to_mean"],
    ]
    if "halt_entropy" in signals:
        zero_coda_parts.append(signals["halt_entropy"])
    signals["cb_zero_coda_composite"] = _rank_average(zero_coda_parts)

    # 2-coda composites (evaluate coda only at two loops: r_fast-1 & r_fast, or 1 & r_fast)
    signals["cb_late2_composite"] = _rank_average(
        [
            signals["final_policy_entropy"],
            signals["neg_top1_top2_margin"],
            signals["late_policy_kl"],
            signals["late_policy_js"],
        ]
    )
    signals["cb_wdl_entropy_rank_sum"] = _rank_average(
        [
            signals["final_policy_entropy"],
            signals["neg_top1_top2_margin"],
            signals["wdl_value_swing"],
        ]
    )

    # Full-trajectory rank-sum composites (zero label fitting)
    signals["cb_full_rank_sum"] = _rank_average(
        [
            signals["final_policy_entropy"],
            signals["neg_top1_top2_margin"],
            signals["late_policy_kl"],
            signals["move_flip_count"],
            signals["r_complete"],
        ]
    )
    signals["cb_wdl_dynamics_rank_sum"] = _rank_average(
        [
            signals["final_policy_entropy"],
            signals["neg_top1_top2_margin"],
            signals["wdl_value_swing"],
            signals["late_policy_kl"],
            signals["move_flip_count"],
        ]
    )

    return {k: np.asarray(v, dtype=np.float64) for k, v in signals.items()}


class CalibrationRiskScorer:
    """Zero-leakage L2 logistic risk scorer fit strictly on a disjoint calibration fold."""

    def __init__(
        self,
        feature_names: Sequence[str],
        *,
        l2_reg: float = 1.0,
    ) -> None:
        if not feature_names:
            raise ValueError("feature_names must be non-empty")
        self.feature_names: tuple[str, ...] = tuple(feature_names)
        self.l2_reg = float(l2_reg)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.fitted_features_: tuple[str, ...] = ()

    def fit(
        self,
        calib_signals: dict[str, np.ndarray],
        calib_labels: Sequence[int | float | bool] | np.ndarray,
    ) -> CalibrationRiskScorer:
        """Fit feature standardization and L2 logistic weights strictly on calibration data."""
        avail = tuple(f for f in self.feature_names if f in calib_signals)
        if not avail:
            raise ValueError(f"None of {self.feature_names} found in calib_signals")
        y = (np.asarray(calib_labels, dtype=np.float64).ravel() > 0.5).astype(np.int64)
        x = np.column_stack([np.asarray(calib_signals[f], dtype=np.float64) for f in avail])
        if x.shape[0] != y.size:
            raise ValueError(f"Calibration X ({x.shape[0]}) != y ({y.size}) length mismatch")

        mu = np.mean(x, axis=0, keepdims=True)
        sd = np.std(x, axis=0, keepdims=True)
        sd = np.where(sd > 1e-12, sd, 1.0)
        xz = (x - mu) / sd

        w, b = fit_l2_logistic_regression(xz, y, l2_reg=self.l2_reg)
        self.fitted_features_ = avail
        self.mean_ = mu
        self.std_ = sd
        self.weights_ = w
        self.intercept_ = float(b)
        return self

    def score(self, signals: dict[str, np.ndarray]) -> np.ndarray:
        """Predict calibrated blunder-risk probabilities on unseen positions."""
        if self.weights_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("CalibrationRiskScorer must be fit() before score()")
        x = np.column_stack(
            [np.asarray(signals[f], dtype=np.float64) for f in self.fitted_features_]
        )
        xz = (x - self.mean_) / self.std_
        z = np.clip(xz @ self.weights_ + self.intercept_, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))


def compute_oof_risk_scores(
    signals: dict[str, np.ndarray],
    labels: Sequence[int | float | bool] | np.ndarray,
    feature_names: Sequence[str],
    *,
    n_folds: int = 5,
    l2_reg: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute strictly zero-leakage stratified out-of-fold risk probabilities."""
    return fit_oof_logistic_monitor(
        signals,
        labels,
        feature_names,
        n_folds=n_folds,
        l2_reg=l2_reg,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# 2. Circuit Breaker Policy (Budget-Fraction & Online Calibrated Threshold)
# ---------------------------------------------------------------------------


def select_topk_risk_mask(
    risk_scores: Sequence[float] | np.ndarray,
    budget_frac: float,
) -> np.ndarray:
    """Select exact top-``k = round(budget_frac * N)`` highest-risk positions deterministically.

    Guarantees nested budget monotonicity: for any ``0 <= p1 <= p2 <= 1``,
    every position flagged at ``p1`` is also flagged at ``p2``.
    """
    scores = np.asarray(risk_scores, dtype=np.float64).ravel()
    n = scores.size
    if n == 0:
        raise ValueError("risk_scores must be non-empty")
    p = float(budget_frac)
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"budget_frac must be in [0.0, 1.0], got {p}")

    mask = np.zeros(n, dtype=bool)
    if p <= 0.0:
        return mask
    if p >= 1.0:
        mask[:] = True
        return mask

    k = int(round(p * n))
    if k <= 0:
        return mask
    if k >= n:
        mask[:] = True
        return mask

    # Stable descending order guarantees strict nestedness across budgets
    order = np.argsort(-scores, kind="mergesort")
    mask[order[:k]] = True
    return mask


@dataclass
class CircuitBreakerPolicy:
    """Runtime selective-escalation policy driven strictly by fast-pass risk scores.

    Supports two deployment modes:
    - **Exact budget mode** (``budget_frac is not None`` and ``threshold is None``):
      flags the top ``round(budget_frac * N)`` highest-risk positions.
    - **Online threshold mode** (``threshold is not None``):
      flags any single position with ``risk_score >= threshold`` independently,
      where ``threshold`` can be calibrated from unlabeled fast-pass scores via
      :meth:`fit_threshold_from_calibration`.
    """

    risk_name: str = "final_policy_entropy"
    budget_frac: float | None = 0.20
    threshold: float | None = None

    def __post_init__(self) -> None:
        if self.budget_frac is None and self.threshold is None:
            raise ValueError("Specify at least one of budget_frac or threshold")
        if self.budget_frac is not None and not (0.0 <= float(self.budget_frac) <= 1.0):
            raise ValueError(f"budget_frac must be in [0.0, 1.0], got {self.budget_frac}")

    def fit_threshold_from_calibration(
        self,
        calib_risk_scores: Sequence[float] | np.ndarray,
        budget_frac: float | None = None,
    ) -> float:
        """Calibrate an online threshold ``tau`` strictly from unlabeled calibration risk scores."""
        scores = np.asarray(calib_risk_scores, dtype=np.float64).ravel()
        if scores.size == 0:
            raise ValueError("calib_risk_scores must be non-empty")
        p = float(self.budget_frac if budget_frac is None else budget_frac)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"budget_frac must be in [0.0, 1.0], got {p}")
        if p <= 0.0:
            tau = float(np.max(scores) + 1.0)
        elif p >= 1.0:
            tau = float(np.min(scores) - 1.0)
        else:
            tau = float(np.quantile(scores, 1.0 - p, method="higher"))
        self.budget_frac = p
        self.threshold = tau
        return tau

    def should_escalate_single(self, risk_score: float) -> bool:
        """Online single-position escalation decision using calibrated ``threshold``."""
        if self.threshold is None:
            raise RuntimeError(
                "Online single-position decision requires threshold; call "
                "fit_threshold_from_calibration() or construct with threshold=..."
            )
        return bool(float(risk_score) >= float(self.threshold))

    def select_mask(self, risk_scores: Sequence[float] | np.ndarray) -> np.ndarray:
        """Return boolean escalation mask of shape ``(N,)`` from fast-pass ``risk_scores``."""
        scores = np.asarray(risk_scores, dtype=np.float64).ravel()
        if scores.size == 0:
            raise ValueError("risk_scores must be non-empty")
        if self.threshold is not None:
            return (scores >= float(self.threshold)).astype(bool)
        assert self.budget_frac is not None
        return select_topk_risk_mask(scores, self.budget_frac)


# ---------------------------------------------------------------------------
# 3. CountingBackend & Exact FLOP Accounting (Mode A + Mode B)
# ---------------------------------------------------------------------------


class CountingBackend:
    """Wrapper around any :class:`BatchInferenceBackend` counting exact neural evaluations."""

    def __init__(self, backend: BatchInferenceBackend) -> None:
        self.backend = backend
        self.batch_calls: int = 0
        self.positions_evaluated: int = 0
        self.per_call_batch_sizes: list[int] = []

    def reset(self) -> None:
        """Reset all evaluation counters to zero."""
        self.batch_calls = 0
        self.positions_evaluated = 0
        self.per_call_batch_sizes.clear()

    def snapshot(self) -> dict[str, int]:
        """Return current exact neural evaluation counts."""
        return {
            "batch_calls": int(self.batch_calls),
            "positions_evaluated": int(self.positions_evaluated),
        }

    def evaluate_batch(
        self,
        boards: list[chess.Board],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward ``boards`` to the wrapped backend and record exact evaluation counts."""
        self.batch_calls += 1
        n_boards = len(boards)
        self.positions_evaluated += n_boards
        self.per_call_batch_sizes.append(n_boards)
        return self.backend.evaluate_batch(boards)


def _layer_flops(config: ChessTransformerConfig) -> tuple[float, float, float]:
    """Return ``(f_prelude, f_core_step, f_coda)`` in raw inference FLOPs."""
    d = config.d_model
    block_params = float(4 * d * d + 3 * d * config.d_ff)
    per_layer = 2.0 * block_params * float(config.seq_len) * 1.09
    return (
        float(config.n_prelude) * per_layer,
        float(config.n_core) * per_layer,
        float(config.n_coda) * per_layer,
    )


def estimate_mode_a_gflops(
    config: ChessTransformerConfig,
    escalated_mask: Sequence[bool] | np.ndarray,
    *,
    fast_loop: int = 8,
    escalated_loop: int = 16,
    coda_calls_fast: int = 1,
    resume_from_fast_state: bool = True,
) -> dict[str, Any]:
    """Compute exact per-position GFLOPs for Mode A (Latent Depth Escalation).

    For Markovian looped models (e.g. ``ouro_halt``), resuming directly from
    ``h_{fast_loop}`` incurs only ``(escalated_loop - fast_loop) * F_core + F_coda``
    additional FLOPs on escalated positions.
    """
    mask = np.asarray(escalated_mask, dtype=bool).ravel()
    if mask.size == 0:
        raise ValueError("escalated_mask must be non-empty")
    if fast_loop < 1 or escalated_loop < fast_loop:
        raise ValueError(
            f"Require 1 <= fast_loop <= escalated_loop, got fast={fast_loop}, esc={escalated_loop}"
        )
    if coda_calls_fast < 1 or coda_calls_fast > fast_loop:
        raise ValueError(f"coda_calls_fast ({coda_calls_fast}) must be in [1, {fast_loop}]")

    f_pre, f_core, f_coda = _layer_flops(config)
    f_fast = f_pre + float(fast_loop) * f_core + float(coda_calls_fast) * f_coda
    if escalated_loop == fast_loop:
        f_extra = 0.0
    elif resume_from_fast_state:
        f_extra = float(escalated_loop - fast_loop) * f_core + f_coda
    else:
        f_extra = f_pre + float(escalated_loop) * f_core + f_coda

    fast_gflops = np.full(mask.size, f_fast / 1e9, dtype=np.float64)
    extra_gflops = np.where(mask, f_extra / 1e9, 0.0)
    total_gflops = fast_gflops + extra_gflops

    return {
        "fast_gflops_per_pos": float(f_fast / 1e9),
        "extra_gflops_if_escalated": float(f_extra / 1e9),
        "per_pos_fast_gflops": fast_gflops,
        "per_pos_extra_gflops": extra_gflops,
        "per_pos_total_gflops": total_gflops,
        "mean_gflops": float(np.mean(total_gflops)),
        "mean_extra_gflops": float(np.mean(extra_gflops)),
        "escalation_rate": float(np.mean(mask)),
        "n_escalated": int(np.sum(mask)),
        "coda_calls_fast": int(coda_calls_fast),
        "resume_from_fast_state": bool(resume_from_fast_state),
    }


def estimate_mode_b_gflops(
    config: ChessTransformerConfig,
    escalated_mask: Sequence[bool] | np.ndarray,
    mcts_nn_evals: Sequence[int | float] | np.ndarray,
    *,
    fast_loop: int = 8,
    coda_calls_fast: int = 1,
    reuse_root_eval: bool = False,
) -> dict[str, Any]:
    """Compute exact per-position GFLOPs for Mode B (Search Escalation ``nodes=1 -> MCTS-N``).

    Uses the exact per-position neural evaluation counts measured by
    :class:`CountingBackend` during MCTS search.
    """
    mask = np.asarray(escalated_mask, dtype=bool).ravel()
    evals = np.asarray(mcts_nn_evals, dtype=np.float64).ravel()
    if mask.size == 0 or mask.size != evals.size:
        raise ValueError(f"Non-empty matching mask ({mask.size}) and evals ({evals.size}) required")
    if np.any(evals < 0.0):
        raise ValueError("mcts_nn_evals must be non-negative")
    if coda_calls_fast < 1 or coda_calls_fast > fast_loop:
        raise ValueError(f"coda_calls_fast ({coda_calls_fast}) must be in [1, {fast_loop}]")

    f_pre, f_core, f_coda = _layer_flops(config)
    f_fast = f_pre + float(fast_loop) * f_core + float(coda_calls_fast) * f_coda
    f_single_eval = estimate_flops_per_pos(config, num_loops=fast_loop, training=False)

    extra_evals_if_esc = np.maximum(evals - 1.0, 0.0) if reuse_root_eval else evals
    actual_extra_evals = np.where(mask, extra_evals_if_esc, 0.0)
    total_nn_evals = 1.0 + actual_extra_evals

    fast_gflops = np.full(mask.size, f_fast / 1e9, dtype=np.float64)
    extra_gflops_all = (extra_evals_if_esc * f_single_eval) / 1e9
    actual_extra_gflops = np.where(mask, extra_gflops_all, 0.0)
    total_gflops = fast_gflops + actual_extra_gflops

    return {
        "fast_gflops_per_pos": float(f_fast / 1e9),
        "single_mcts_eval_gflops": float(f_single_eval / 1e9),
        "per_pos_fast_gflops": fast_gflops,
        "per_pos_extra_gflops_if_escalated": extra_gflops_all,
        "per_pos_extra_gflops": actual_extra_gflops,
        "per_pos_total_gflops": total_gflops,
        "mean_gflops": float(np.mean(total_gflops)),
        "mean_extra_gflops": float(np.mean(actual_extra_gflops)),
        "mean_total_nn_evals": float(np.mean(total_nn_evals)),
        "mean_extra_nn_evals": float(np.mean(actual_extra_evals)),
        "escalation_rate": float(np.mean(mask)),
        "n_escalated": int(np.sum(mask)),
        "coda_calls_fast": int(coda_calls_fast),
        "reuse_root_eval": bool(reuse_root_eval),
    }


# ---------------------------------------------------------------------------
# 4. Live Execution Helpers for Mode A (Latent Depth) & Mode B (MCTS Search)
# ---------------------------------------------------------------------------


def continue_loop_states_from_loop(
    model: nn.Module,
    h_start: torch.Tensor | np.ndarray,
    e_prelude: torch.Tensor | np.ndarray,
    *,
    start_loop: int,
    target_loops: Sequence[int],
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> dict[int, dict[str, np.ndarray]]:
    """Continue a Markovian looped model from ``h_{start_loop}`` to ``target_loops``.

    Produces bit-exact outputs matching full ``model.forward_trajectory(..., num_loops=R)``
    for ``ouro_halt`` / ``huginn_dory`` / ``uploop_loopres`` / ``none`` regimes
    without re-running the prelude or loops ``1..start_loop``.
    """
    targets = sorted({int(r) for r in target_loops})
    if not targets:
        raise ValueError("target_loops must be non-empty")
    if start_loop < 0:
        raise ValueError(f"start_loop must be >= 0, got {start_loop}")
    if targets[0] < start_loop:
        raise ValueError(f"All target_loops ({targets}) must be >= start_loop ({start_loop})")

    cfg = getattr(model, "config", None)
    if cfg is not None and cfg.loop_regime in {"gram_schmidt", "arloop", "mhc_loop"}:
        raise ValueError(
            f"State continuation from h_start is not supported for non-Markovian "
            f"regime {cfg.loop_regime!r}"
        )

    h_all = (
        h_start.detach().float()
        if isinstance(h_start, torch.Tensor)
        else torch.from_numpy(np.asarray(h_start, dtype=np.float32))
    )
    e_all = (
        e_prelude.detach().float()
        if isinstance(e_prelude, torch.Tensor)
        else torch.from_numpy(np.asarray(e_prelude, dtype=np.float32))
    )
    if h_all.shape != e_all.shape or h_all.ndim != 3:
        raise ValueError(
            f"h_start ({tuple(h_all.shape)}) and e_prelude ({tuple(e_all.shape)}) "
            "must be matching 3D (N, 64, d) tensors"
        )

    n_boards = int(h_all.shape[0])
    max_target = targets[-1]
    target_set = set(targets)
    target_device = torch.device(device)

    pol_chunks: dict[int, list[np.ndarray]] = {r: [] for r in targets}
    wdl_chunks: dict[int, list[np.ndarray]] = {r: [] for r in targets}
    state_chunks: dict[int, list[np.ndarray]] = {r: [] for r in targets}

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, n_boards, max(1, int(batch_size))):
                end = min(n_boards, start + max(1, int(batch_size)))
                hb = h_all[start:end].to(device=target_device)
                eb = e_all[start:end].to(device=target_device)

                if start_loop in target_set:
                    out_s = model.forward_coda(hb)
                    pol_chunks[start_loop].append(
                        out_s["policy_logits"].detach().float().cpu().numpy()
                    )
                    wdl_chunks[start_loop].append(
                        out_s["wdl_logits"].detach().float().cpu().numpy()
                    )
                    state_chunks[start_loop].append(hb.detach().float().cpu().numpy())

                for loop_idx in range(start_loop, max_target):
                    hb = model.forward_core_step(hb, eb, loop_idx=loop_idx)
                    r_now = loop_idx + 1
                    if r_now in target_set:
                        out_r = model.forward_coda(hb)
                        pol_chunks[r_now].append(
                            out_r["policy_logits"].detach().float().cpu().numpy()
                        )
                        wdl_chunks[r_now].append(out_r["wdl_logits"].detach().float().cpu().numpy())
                        state_chunks[r_now].append(hb.detach().float().cpu().numpy())
    finally:
        if was_training:
            model.train()

    return {
        r: {
            "policy_logits": np.concatenate(pol_chunks[r], axis=0),
            "wdl_logits": np.concatenate(wdl_chunks[r], axis=0),
            "states": np.concatenate(state_chunks[r], axis=0),
        }
        for r in targets
    }


def decode_legal_top1_indices(
    policy_logits: np.ndarray,
    legal_masks: np.ndarray | None,
) -> np.ndarray:
    """Return legal-masked argmax move indices of shape ``(N,)``."""
    lg = np.asarray(policy_logits, dtype=np.float64)
    if legal_masks is not None:
        lg = np.where(np.asarray(legal_masks, dtype=bool), lg, -1e9)
    return np.argmax(lg, axis=-1).astype(np.int64)


def decode_indices_to_ucis(
    move_indices: Sequence[int] | np.ndarray,
    is_black_flags: Sequence[bool],
) -> list[str]:
    """Convert canonical side-to-move vocab indices back to standard board UCI moves."""
    idx_arr = np.asarray(move_indices, dtype=np.int64).ravel()
    if idx_arr.size != len(is_black_flags):
        raise ValueError(
            f"move_indices ({idx_arr.size}) and is_black_flags ({len(is_black_flags)}) length mismatch"
        )
    out: list[str] = []
    for idx, is_black in zip(idx_arr.tolist(), is_black_flags, strict=True):
        canon = IDX_TO_MOVE[int(idx)]
        out.append(flip_move_uci(canon) if is_black else canon)
    return out


def run_mode_a_live_circuit_breaker(
    model: nn.Module,
    board_planes: torch.Tensor | np.ndarray,
    *,
    policy: CircuitBreakerPolicy,
    legal_masks: np.ndarray | None = None,
    fast_loop: int = 8,
    escalated_loop: int = 16,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Execute live Mode A (Latent Depth Escalation) strictly escalating flagged boards.

    Runs the fast pass ``1..fast_loop`` on all positions, extracts unsupervised
    pre-move risk scores, applies ``policy`` to flag high-risk boards, and
    continues ONLY those flagged boards from ``h_{fast_loop}`` to ``escalated_loop``.
    """
    fast_bundle = collect_loop_trajectories(
        model,
        board_planes,
        max_loops=fast_loop,
        batch_size=batch_size,
        device=device,
        store_states_loops=(0, 1, fast_loop),
    )
    signals = extract_fast_pass_risk_signals(
        fast_bundle,
        fast_loop=fast_loop,
        legal_masks=legal_masks,
    )
    if policy.risk_name not in signals:
        raise KeyError(
            f"Risk signal {policy.risk_name!r} not in extracted signals: {sorted(signals)}"
        )

    risk_scores = signals[policy.risk_name]
    mask = policy.select_mask(risk_scores)

    fast_logits = fast_bundle.policy_logits[:, fast_loop - 1, :]
    final_logits = fast_logits.copy()

    esc_indices = np.flatnonzero(mask)
    if esc_indices.size > 0 and escalated_loop > fast_loop:
        cont = continue_loop_states_from_loop(
            model,
            fast_bundle.states[fast_loop][esc_indices],
            fast_bundle.states[0][esc_indices],
            start_loop=fast_loop,
            target_loops=(escalated_loop,),
            batch_size=batch_size,
            device=device,
        )
        final_logits[esc_indices] = cont[escalated_loop]["policy_logits"]

    fast_moves = decode_legal_top1_indices(fast_logits, legal_masks)
    final_moves = decode_legal_top1_indices(final_logits, legal_masks)

    coda_calls_fast = resolve_coda_calls_for_signal(policy.risk_name, fast_loop)
    flops = estimate_mode_a_gflops(
        model.config,
        mask,
        fast_loop=fast_loop,
        escalated_loop=escalated_loop,
        coda_calls_fast=coda_calls_fast,
        resume_from_fast_state=True,
    )

    return {
        "fast_moves": fast_moves,
        "final_moves": final_moves,
        "escalated_mask": mask,
        "risk_scores": risk_scores,
        "signals": signals,
        "flops": flops,
    }


def run_mode_b_mcts_for_boards(
    boards: Sequence[chess.Board],
    backend: BatchInferenceBackend,
    *,
    mcts_config: MCTSConfig,
    mask: Sequence[bool] | np.ndarray | None = None,
    reset_tt_per_board: bool = True,
) -> dict[str, Any]:
    """Run :class:`BatchedMCTSEngine` with exact :class:`CountingBackend` accounting.

    When ``mask`` is provided, ONLY boards where ``mask[i]`` is ``True`` are
    searched; unflagged boards incur strictly ``0`` MCTS backend calls.
    """
    n = len(boards)
    if n == 0:
        raise ValueError("boards must be non-empty")

    run_mask = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool).ravel()
    if run_mask.size != n:
        raise ValueError(f"mask length ({run_mask.size}) != boards length ({n})")

    counting = CountingBackend(backend)
    shared_tt = TranspositionTable()

    moves_uci: list[str | None] = [None] * n
    nn_evals = np.zeros(n, dtype=np.int64)
    batch_calls = np.zeros(n, dtype=np.int64)
    nodes_reported = np.zeros(n, dtype=np.int64)
    scores_cp = np.full(n, np.nan, dtype=np.float64)

    t0 = time.perf_counter()
    for i, board in enumerate(boards):
        if not run_mask[i]:
            continue
        before_pos = counting.positions_evaluated
        before_calls = counting.batch_calls
        board_cfg = MCTSConfig(
            nodes=mcts_config.nodes,
            search_mode=mcts_config.search_mode,
            batch_size=mcts_config.batch_size,
            c_puct_init=mcts_config.c_puct_init,
            c_puct_base=mcts_config.c_puct_base,
            fpu_reduction=mcts_config.fpu_reduction,
            virtual_loss=mcts_config.virtual_loss,
            contempt=mcts_config.contempt,
            k_mlh=mcts_config.k_mlh,
            gumbel_m=mcts_config.gumbel_m,
            gumbel_c_visit=mcts_config.gumbel_c_visit,
            gumbel_c_scale=mcts_config.gumbel_c_scale,
            gumbel_noise=mcts_config.gumbel_noise,
            seed=(None if mcts_config.seed is None else int(mcts_config.seed) + i),
            use_tt=mcts_config.use_tt,
        )
        tt = TranspositionTable() if reset_tt_per_board else shared_tt
        engine = BatchedMCTSEngine(counting, board_cfg, tt=tt)
        res = engine.search(board, nodes=board_cfg.nodes)
        moves_uci[i] = res.best_move.uci()
        nn_evals[i] = int(counting.positions_evaluated - before_pos)
        batch_calls[i] = int(counting.batch_calls - before_calls)
        nodes_reported[i] = int(res.nodes)
        scores_cp[i] = float(res.score_cp)

    return {
        "moves_uci": moves_uci,
        "nn_evals": nn_evals,
        "batch_calls": batch_calls,
        "nodes_reported": nodes_reported,
        "scores_cp": scores_cp,
        "total_nn_evals": int(counting.positions_evaluated),
        "total_batch_calls": int(counting.batch_calls),
        "elapsed_s": float(time.perf_counter() - t0),
    }


def run_mode_b_live_circuit_breaker(
    model: nn.Module,
    boards: Sequence[chess.Board],
    board_planes: torch.Tensor | np.ndarray,
    legal_masks: np.ndarray,
    *,
    policy: CircuitBreakerPolicy,
    mcts_config: MCTSConfig,
    fast_loop: int = 8,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
    backend: BatchInferenceBackend | None = None,
) -> dict[str, Any]:
    """Execute live Mode B (``nodes=1 -> MCTS-N``) invoking MCTS strictly on flagged boards."""
    n = len(boards)
    fast_bundle = collect_loop_trajectories(
        model,
        board_planes,
        max_loops=fast_loop,
        batch_size=batch_size,
        device=device,
        store_states_loops=(0, 1, fast_loop),
    )
    signals = extract_fast_pass_risk_signals(
        fast_bundle,
        fast_loop=fast_loop,
        legal_masks=legal_masks,
    )
    if policy.risk_name not in signals:
        raise KeyError(
            f"Risk signal {policy.risk_name!r} not in extracted signals: {sorted(signals)}"
        )

    risk_scores = signals[policy.risk_name]
    mask = policy.select_mask(risk_scores)

    is_black = [b.turn == chess.BLACK for b in boards]
    fast_idx = decode_legal_top1_indices(
        fast_bundle.policy_logits[:, fast_loop - 1, :], legal_masks
    )
    fast_ucis = decode_indices_to_ucis(fast_idx, is_black)

    search_backend = (
        backend
        if backend is not None
        else PyTorchInferenceBackend(model, device=device, num_loops=fast_loop)
    )
    mcts_out = run_mode_b_mcts_for_boards(
        boards,
        search_backend,
        mcts_config=mcts_config,
        mask=mask,
    )

    final_ucis = [
        (
            mcts_out["moves_uci"][i]
            if mask[i] and mcts_out["moves_uci"][i] is not None
            else fast_ucis[i]
        )
        for i in range(n)
    ]

    coda_calls_fast = resolve_coda_calls_for_signal(policy.risk_name, fast_loop)
    flops = estimate_mode_b_gflops(
        model.config,
        mask,
        mcts_out["nn_evals"],
        fast_loop=fast_loop,
        coda_calls_fast=coda_calls_fast,
        reuse_root_eval=False,
    )

    return {
        "fast_moves_uci": fast_ucis,
        "final_moves_uci": final_ucis,
        "escalated_mask": mask,
        "risk_scores": risk_scores,
        "signals": signals,
        "mcts_nn_evals": mcts_out["nn_evals"],
        "total_mcts_nn_evals": mcts_out["total_nn_evals"],
        "flops": flops,
    }


# ---------------------------------------------------------------------------
# 5. Fair Baselines, Paired Bootstrap CIs & Exact Subset Permutation Tests
# ---------------------------------------------------------------------------


def paired_bootstrap_mean_diff_ci(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired percentile bootstrap 95% CI for ``mean(values_a - values_b)``."""
    a = np.asarray(values_a, dtype=np.float64).ravel()
    b = np.asarray(values_b, dtype=np.float64).ravel()
    if a.size == 0 or a.size != b.size:
        raise ValueError(f"Non-empty matching lengths required, got {a.size} and {b.size}")
    diff = a - b
    point = float(np.mean(diff))
    if n_bootstrap < 1:
        return {"delta": point, "ci_low": None, "ci_high": None}

    rng = np.random.default_rng(seed)
    n = diff.size
    # Vectorized bootstrap in chunks to keep memory tiny
    chunk = 500
    boots: list[np.ndarray] = []
    done = 0
    while done < n_bootstrap:
        m = min(chunk, n_bootstrap - done)
        idx = rng.integers(0, n, size=(m, n))
        boots.append(np.mean(diff[idx], axis=1))
        done += m
    arr = np.concatenate(boots, axis=0)
    return {
        "delta": point,
        "ci_low": float(np.quantile(arr, alpha / 2.0)),
        "ci_high": float(np.quantile(arr, 1.0 - alpha / 2.0)),
    }


def subset_permutation_pvalue(
    fast_values: Sequence[float] | np.ndarray,
    esc_values: Sequence[float] | np.ndarray,
    observed_mask: Sequence[bool] | np.ndarray,
    *,
    lower_is_better: bool = True,
    n_perm: int = 5000,
    seed: int = 42,
) -> float:
    """Exact finite-sample Phipson-Smyth permutation p-value vs. equal-budget random selection.

    Tests ``H_0`` that escalating ``k = sum(observed_mask)`` positions chosen
    by the circuit breaker achieves the same mean outcome as escalating ``k``
    positions selected uniformly at random without replacement.
    """
    fast = np.asarray(fast_values, dtype=np.float64).ravel()
    esc = np.asarray(esc_values, dtype=np.float64).ravel()
    mask = np.asarray(observed_mask, dtype=bool).ravel()
    if not (fast.size == esc.size == mask.size) or fast.size == 0:
        raise ValueError(
            "fast_values, esc_values, and observed_mask must be non-empty and equal length"
        )
    if n_perm < 1:
        raise ValueError(f"n_perm must be >= 1, got {n_perm}")

    n = fast.size
    k = int(np.sum(mask))
    if k == 0 or k == n:
        return 1.0

    # Mean outcome is mean(fast) + (1/N) * sum_{i in S} (esc[i] - fast[i]),
    # so comparing means reduces identically to comparing subset sums of delta = esc - fast.
    delta = esc - fast
    obs_sum = float(np.sum(delta[mask]))
    if float(np.ptp(delta)) <= 1e-15:
        return 1.0

    rng = np.random.default_rng(seed)
    count = 0
    chunk = 500
    done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        # Uniform random k-subsets via argpartition on i.i.d. uniform keys
        keys = rng.random((m, n))
        chosen_idx = np.argpartition(keys, k - 1, axis=1)[:, :k]
        perm_sums = np.sum(delta[chosen_idx], axis=1)
        if lower_is_better:
            count += int(np.sum(perm_sums <= obs_sum + 1e-12))
        else:
            count += int(np.sum(perm_sums >= obs_sum - 1e-12))
        done += m

    return float((count + 1) / (n_perm + 1))


def _evaluate_mask_metrics(
    mask: np.ndarray,
    *,
    fast_correct: np.ndarray,
    esc_correct: np.ndarray,
    fast_gflops: np.ndarray,
    extra_gflops_if_esc: np.ndarray,
    fast_cp_losses: np.ndarray | None = None,
    esc_cp_losses: np.ndarray | None = None,
    fast_sf_match: np.ndarray | None = None,
    esc_sf_match: np.ndarray | None = None,
    base_metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute exact outcome, blunder, GFLOP, and efficiency metrics for a boolean escalation mask."""
    m = np.asarray(mask, dtype=bool).ravel()
    corr = np.where(m, esc_correct, fast_correct).astype(np.float64)
    gflops = fast_gflops + np.where(m, extra_gflops_if_esc, 0.0)
    extra_gf = float(np.mean(np.where(m, extra_gflops_if_esc, 0.0)))
    top1_acc = float(np.mean(corr))

    out: dict[str, Any] = {
        "n_escalated": int(np.sum(m)),
        "escalation_rate": float(np.mean(m)),
        "top1_acc": top1_acc,
        "mean_gflops": float(np.mean(gflops)),
        "extra_gflops": extra_gf,
    }

    if fast_sf_match is not None and esc_sf_match is not None:
        sf_m = np.where(m, esc_sf_match, fast_sf_match).astype(np.float64)
        out["sf_exact_match_rate"] = float(np.mean(sf_m))

    if fast_cp_losses is not None and esc_cp_losses is not None:
        cp = np.where(m, esc_cp_losses, fast_cp_losses)
        b100 = (cp >= 100.0).astype(np.float64)
        b200 = (cp >= 200.0).astype(np.float64)
        out["mean_cp_loss"] = float(np.mean(cp))
        out["median_cp_loss"] = float(np.median(cp))
        out["blunder_100_count"] = int(np.sum(b100))
        out["blunder_100_rate"] = float(np.mean(b100))
        out["blunder_200_count"] = int(np.sum(b200))
        out["blunder_200_rate"] = float(np.mean(b200))

    if base_metrics is not None:
        acc_gain_pp = 100.0 * (top1_acc - base_metrics["top1_acc"])
        out["acc_gain_pp"] = float(acc_gain_pp)
        out["acc_gain_pp_per_extra_gflop"] = (
            float(acc_gain_pp / extra_gf) if extra_gf > 1e-12 else None
        )
        if fast_cp_losses is not None and esc_cp_losses is not None:
            cp_red = base_metrics["mean_cp_loss"] - out["mean_cp_loss"]
            b100_red = base_metrics["blunder_100_rate"] - out["blunder_100_rate"]
            b200_red = base_metrics["blunder_200_rate"] - out["blunder_200_rate"]
            out["cp_loss_reduction"] = float(cp_red)
            out["cp_loss_reduction_pct"] = (
                float(100.0 * cp_red / base_metrics["mean_cp_loss"])
                if base_metrics["mean_cp_loss"] > 1e-12
                else 0.0
            )
            out["blunder_100_reduction_pp"] = float(100.0 * b100_red)
            out["blunder_100_reduction_pct"] = (
                float(100.0 * b100_red / base_metrics["blunder_100_rate"])
                if base_metrics["blunder_100_rate"] > 1e-12
                else 0.0
            )
            out["blunder_200_reduction_pp"] = float(100.0 * b200_red)
            out["blunder_200_reduction_pct"] = (
                float(100.0 * b200_red / base_metrics["blunder_200_rate"])
                if base_metrics["blunder_200_rate"] > 1e-12
                else 0.0
            )
            out["cp_loss_red_per_extra_gflop"] = (
                float(cp_red / extra_gf) if extra_gf > 1e-12 else None
            )
            out["blunder_100_red_pp_per_extra_gflop"] = (
                float((100.0 * b100_red) / extra_gf) if extra_gf > 1e-12 else None
            )
            out["blunder_200_red_pp_per_extra_gflop"] = (
                float((100.0 * b200_red) / extra_gf) if extra_gf > 1e-12 else None
            )

    return out


def sample_random_budget_masks(
    n: int,
    k: int,
    *,
    n_seeds: int = 20,
    base_seed: int = 1000,
) -> list[np.ndarray]:
    """Generate ``n_seeds`` deterministic equal-budget random escalation masks."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k ({k}) must be in [0, {n}]")
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}")

    masks: list[np.ndarray] = []
    for s in range(n_seeds):
        m = np.zeros(n, dtype=bool)
        if k >= n:
            m[:] = True
        elif k > 0:
            rng = np.random.default_rng(base_seed + s)
            idx = rng.choice(n, size=k, replace=False)
            m[idx] = True
        masks.append(m)
    return masks


def _select_oracle_masks(
    k: int,
    *,
    fast_correct: np.ndarray,
    esc_correct: np.ndarray,
    fast_cp_losses: np.ndarray | None,
    esc_cp_losses: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(oracle_worst_blunder_mask, oracle_best_gain_mask)`` of exact budget ``k``.

    - ``oracle_worst_blunder``: perfect pre-move blunder detector flagging the
      ``k`` worst fast-pass blunders (largest ``fast_cp_loss``, or fast-pass
      errors when CP losses are absent).
    - ``oracle_best_gain``: strict mathematical intervention ceiling flagging
      the ``k`` positions with maximum true improvement
      (``fast_cp_loss - esc_cp_loss``, or ``esc_correct - fast_correct``).
    """
    n = fast_correct.size
    if k <= 0:
        z = np.zeros(n, dtype=bool)
        return z, z.copy()
    if k >= n:
        o = np.ones(n, dtype=bool)
        return o, o.copy()

    if fast_cp_losses is not None and esc_cp_losses is not None:
        worst_score = fast_cp_losses
        gain_score = fast_cp_losses - esc_cp_losses
    else:
        worst_score = 1.0 - fast_correct.astype(np.float64)
        gain_score = esc_correct.astype(np.float64) - fast_correct.astype(np.float64)

    worst_mask = np.zeros(n, dtype=bool)
    worst_mask[np.argsort(-worst_score, kind="mergesort")[:k]] = True

    gain_mask = np.zeros(n, dtype=bool)
    gain_mask[np.argsort(-gain_score, kind="mergesort")[:k]] = True
    return worst_mask, gain_mask


@dataclass
class CircuitBreakerSweepResult:
    """Complete budget-sweep comparison of Circuit Breaker vs. Random, Oracle, Fast & Full."""

    risk_name: str
    n_samples: int
    n_random_seeds: int
    always_fast: dict[str, Any]
    always_escalated: dict[str, Any]
    by_budget: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return sanitize_for_json(
            {
                "risk_name": self.risk_name,
                "n_samples": self.n_samples,
                "n_random_seeds": self.n_random_seeds,
                "always_fast": self.always_fast,
                "always_escalated": self.always_escalated,
                "by_budget": self.by_budget,
            }
        )


def evaluate_circuit_breaker_sweep(
    risk_scores: Sequence[float] | np.ndarray,
    *,
    risk_name: str,
    fast_correct: Sequence[bool | int] | np.ndarray,
    esc_correct: Sequence[bool | int] | np.ndarray,
    fast_gflops: Sequence[float] | np.ndarray,
    extra_gflops_if_escalated: Sequence[float] | np.ndarray,
    fast_cp_losses: Sequence[float] | np.ndarray | None = None,
    esc_cp_losses: Sequence[float] | np.ndarray | None = None,
    fast_sf_match: Sequence[bool | int] | np.ndarray | None = None,
    esc_sf_match: Sequence[bool | int] | np.ndarray | None = None,
    budgets: Sequence[float] = DEFAULT_ESCALATION_BUDGETS,
    n_random_seeds: int = 20,
    n_bootstrap: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> CircuitBreakerSweepResult:
    """Evaluate Circuit Breaker across budgets against Always-Fast, 20-seed Random, Oracle & Full."""
    scores = np.asarray(risk_scores, dtype=np.float64).ravel()
    f_corr = (np.asarray(fast_correct, dtype=np.float64).ravel() > 0.5).astype(np.float64)
    e_corr = (np.asarray(esc_correct, dtype=np.float64).ravel() > 0.5).astype(np.float64)
    f_gf = np.asarray(fast_gflops, dtype=np.float64).ravel()
    x_gf = np.asarray(extra_gflops_if_escalated, dtype=np.float64).ravel()

    n = scores.size
    if n == 0 or not (n == f_corr.size == e_corr.size == f_gf.size == x_gf.size):
        raise ValueError("All per-position arrays must be non-empty and have matching length")

    f_cp = (
        np.asarray(fast_cp_losses, dtype=np.float64).ravel() if fast_cp_losses is not None else None
    )
    e_cp = (
        np.asarray(esc_cp_losses, dtype=np.float64).ravel() if esc_cp_losses is not None else None
    )
    if (f_cp is None) != (e_cp is None):
        raise ValueError("Provide both fast_cp_losses and esc_cp_losses, or neither")
    if f_cp is not None and (f_cp.size != n or e_cp.size != n):
        raise ValueError("cp_losses arrays must match risk_scores length")

    f_sf = (
        (np.asarray(fast_sf_match, dtype=np.float64).ravel() > 0.5).astype(np.float64)
        if fast_sf_match is not None
        else None
    )
    e_sf = (
        (np.asarray(esc_sf_match, dtype=np.float64).ravel() > 0.5).astype(np.float64)
        if esc_sf_match is not None
        else None
    )

    zero_mask = np.zeros(n, dtype=bool)
    full_mask = np.ones(n, dtype=bool)

    always_fast = _evaluate_mask_metrics(
        zero_mask,
        fast_correct=f_corr,
        esc_correct=e_corr,
        fast_gflops=f_gf,
        extra_gflops_if_esc=x_gf,
        fast_cp_losses=f_cp,
        esc_cp_losses=e_cp,
        fast_sf_match=f_sf,
        esc_sf_match=e_sf,
    )
    always_escalated = _evaluate_mask_metrics(
        full_mask,
        fast_correct=f_corr,
        esc_correct=e_corr,
        fast_gflops=f_gf,
        extra_gflops_if_esc=x_gf,
        fast_cp_losses=f_cp,
        esc_cp_losses=e_cp,
        fast_sf_match=f_sf,
        esc_sf_match=e_sf,
        base_metrics=always_fast,
    )

    f_b100 = (f_cp >= 100.0).astype(np.float64) if f_cp is not None else None
    e_b100 = (e_cp >= 100.0).astype(np.float64) if e_cp is not None else None
    f_b200 = (f_cp >= 200.0).astype(np.float64) if f_cp is not None else None
    e_b200 = (e_cp >= 200.0).astype(np.float64) if e_cp is not None else None

    rows: list[dict[str, Any]] = []
    for b_idx, p_raw in enumerate(budgets):
        p = float(p_raw)
        cb_mask = select_topk_risk_mask(scores, p)
        k = int(np.sum(cb_mask))

        cb_metrics = _evaluate_mask_metrics(
            cb_mask,
            fast_correct=f_corr,
            esc_correct=e_corr,
            fast_gflops=f_gf,
            extra_gflops_if_esc=x_gf,
            fast_cp_losses=f_cp,
            esc_cp_losses=e_cp,
            fast_sf_match=f_sf,
            esc_sf_match=e_sf,
            base_metrics=always_fast,
        )

        # Fraction of Always-Escalated gain captured at this budget
        if f_cp is not None:
            full_cp_red = always_escalated["cp_loss_reduction"]
            full_b100_red = always_escalated["blunder_100_reduction_pp"]
            full_b200_red = always_escalated["blunder_200_reduction_pp"]
            cb_metrics["pct_of_full_cp_loss_reduction"] = (
                float(100.0 * cb_metrics["cp_loss_reduction"] / full_cp_red)
                if abs(full_cp_red) > 1e-12
                else None
            )
            cb_metrics["pct_of_full_b100_reduction"] = (
                float(100.0 * cb_metrics["blunder_100_reduction_pp"] / full_b100_red)
                if abs(full_b100_red) > 1e-12
                else None
            )
            cb_metrics["pct_of_full_b200_reduction"] = (
                float(100.0 * cb_metrics["blunder_200_reduction_pp"] / full_b200_red)
                if abs(full_b200_red) > 1e-12
                else None
            )
        full_acc_gain = always_escalated["acc_gain_pp"]
        cb_metrics["pct_of_full_acc_gain"] = (
            float(100.0 * cb_metrics["acc_gain_pp"] / full_acc_gain)
            if abs(full_acc_gain) > 1e-12
            else None
        )

        # 20-seed Equal-Budget Random Escalation
        rand_masks = sample_random_budget_masks(
            n, k, n_seeds=n_random_seeds, base_seed=seed + 1000 * (b_idx + 1)
        )
        rand_runs = [
            _evaluate_mask_metrics(
                rm,
                fast_correct=f_corr,
                esc_correct=e_corr,
                fast_gflops=f_gf,
                extra_gflops_if_esc=x_gf,
                fast_cp_losses=f_cp,
                esc_cp_losses=e_cp,
                fast_sf_match=f_sf,
                esc_sf_match=e_sf,
                base_metrics=always_fast,
            )
            for rm in rand_masks
        ]
        summary_keys = [
            "top1_acc",
            "acc_gain_pp",
            "mean_gflops",
            "extra_gflops",
            "acc_gain_pp_per_extra_gflop",
        ]
        if f_sf is not None:
            summary_keys.append("sf_exact_match_rate")
        if f_cp is not None:
            summary_keys.extend(
                [
                    "mean_cp_loss",
                    "blunder_100_rate",
                    "blunder_200_rate",
                    "cp_loss_reduction",
                    "blunder_100_reduction_pp",
                    "blunder_200_reduction_pp",
                    "blunder_100_reduction_pct",
                    "blunder_200_reduction_pct",
                    "cp_loss_red_per_extra_gflop",
                    "blunder_100_red_pp_per_extra_gflop",
                    "blunder_200_red_pp_per_extra_gflop",
                ]
            )
        rand_summary: dict[str, Any] = {
            "n_seeds": int(n_random_seeds),
            "n_escalated": k,
            "escalation_rate": float(k / n),
        }
        for key in summary_keys:
            vals = [r[key] for r in rand_runs if r.get(key) is not None]
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                rand_summary[f"{key}_mean"] = float(np.mean(arr))
                rand_summary[f"{key}_std"] = float(np.std(arr))
            else:
                rand_summary[f"{key}_mean"] = None
                rand_summary[f"{key}_std"] = None

        # Oracle ceilings (worst true blunder & strict best intervention gain)
        ora_worst_mask, ora_gain_mask = _select_oracle_masks(
            k,
            fast_correct=f_corr,
            esc_correct=e_corr,
            fast_cp_losses=f_cp,
            esc_cp_losses=e_cp,
        )
        oracle_worst = _evaluate_mask_metrics(
            ora_worst_mask,
            fast_correct=f_corr,
            esc_correct=e_corr,
            fast_gflops=f_gf,
            extra_gflops_if_esc=x_gf,
            fast_cp_losses=f_cp,
            esc_cp_losses=e_cp,
            fast_sf_match=f_sf,
            esc_sf_match=e_sf,
            base_metrics=always_fast,
        )
        oracle_best_gain = _evaluate_mask_metrics(
            ora_gain_mask,
            fast_correct=f_corr,
            esc_correct=e_corr,
            fast_gflops=f_gf,
            extra_gflops_if_esc=x_gf,
            fast_cp_losses=f_cp,
            esc_cp_losses=e_cp,
            fast_sf_match=f_sf,
            esc_sf_match=e_sf,
            base_metrics=always_fast,
        )

        # Paired bootstrap 95% CIs + exact subset permutation p-values (CB vs Random & CB vs Fast)
        rate = float(k / n)
        cb_corr_vec = np.where(cb_mask, e_corr, f_corr)
        exp_rand_corr_vec = (1.0 - rate) * f_corr + rate * e_corr

        stats: dict[str, Any] = {
            "cb_vs_fast_top1_acc": paired_bootstrap_mean_diff_ci(
                cb_corr_vec, f_corr, n_bootstrap=n_bootstrap, seed=seed + 100 + b_idx
            ),
            "cb_vs_random_top1_acc": paired_bootstrap_mean_diff_ci(
                cb_corr_vec, exp_rand_corr_vec, n_bootstrap=n_bootstrap, seed=seed + 200 + b_idx
            ),
            "cb_vs_random_top1_acc_perm_p": subset_permutation_pvalue(
                f_corr,
                e_corr,
                cb_mask,
                lower_is_better=False,
                n_perm=n_perm,
                seed=seed + 300 + b_idx,
            ),
        }

        if f_cp is not None and e_cp is not None and f_b100 is not None and e_b100 is not None:
            assert f_b200 is not None and e_b200 is not None
            cb_cp_vec = np.where(cb_mask, e_cp, f_cp)
            exp_rand_cp_vec = (1.0 - rate) * f_cp + rate * e_cp
            cb_b100_vec = np.where(cb_mask, e_b100, f_b100)
            exp_rand_b100_vec = (1.0 - rate) * f_b100 + rate * e_b100
            cb_b200_vec = np.where(cb_mask, e_b200, f_b200)
            exp_rand_b200_vec = (1.0 - rate) * f_b200 + rate * e_b200

            stats.update(
                {
                    "cb_vs_fast_mean_cp_loss": paired_bootstrap_mean_diff_ci(
                        cb_cp_vec, f_cp, n_bootstrap=n_bootstrap, seed=seed + 400 + b_idx
                    ),
                    "cb_vs_random_mean_cp_loss": paired_bootstrap_mean_diff_ci(
                        cb_cp_vec,
                        exp_rand_cp_vec,
                        n_bootstrap=n_bootstrap,
                        seed=seed + 500 + b_idx,
                    ),
                    "cb_vs_random_mean_cp_loss_perm_p": subset_permutation_pvalue(
                        f_cp,
                        e_cp,
                        cb_mask,
                        lower_is_better=True,
                        n_perm=n_perm,
                        seed=seed + 600 + b_idx,
                    ),
                    "cb_vs_fast_blunder_100_rate": paired_bootstrap_mean_diff_ci(
                        cb_b100_vec, f_b100, n_bootstrap=n_bootstrap, seed=seed + 700 + b_idx
                    ),
                    "cb_vs_random_blunder_100_rate": paired_bootstrap_mean_diff_ci(
                        cb_b100_vec,
                        exp_rand_b100_vec,
                        n_bootstrap=n_bootstrap,
                        seed=seed + 800 + b_idx,
                    ),
                    "cb_vs_random_blunder_100_perm_p": subset_permutation_pvalue(
                        f_b100,
                        e_b100,
                        cb_mask,
                        lower_is_better=True,
                        n_perm=n_perm,
                        seed=seed + 900 + b_idx,
                    ),
                    "cb_vs_fast_blunder_200_rate": paired_bootstrap_mean_diff_ci(
                        cb_b200_vec, f_b200, n_bootstrap=n_bootstrap, seed=seed + 1100 + b_idx
                    ),
                    "cb_vs_random_blunder_200_rate": paired_bootstrap_mean_diff_ci(
                        cb_b200_vec,
                        exp_rand_b200_vec,
                        n_bootstrap=n_bootstrap,
                        seed=seed + 1200 + b_idx,
                    ),
                    "cb_vs_random_blunder_200_perm_p": subset_permutation_pvalue(
                        f_b200,
                        e_b200,
                        cb_mask,
                        lower_is_better=True,
                        n_perm=n_perm,
                        seed=seed + 1300 + b_idx,
                    ),
                }
            )

        rows.append(
            {
                "budget_frac": p,
                "n_escalated": k,
                "circuit_breaker": cb_metrics,
                "random_equal_budget": rand_summary,
                "oracle_worst_blunder": oracle_worst,
                "oracle_best_gain": oracle_best_gain,
                "stats": stats,
            }
        )

    return CircuitBreakerSweepResult(
        risk_name=risk_name,
        n_samples=n,
        n_random_seeds=int(n_random_seeds),
        always_fast=always_fast,
        always_escalated=always_escalated,
        by_budget=rows,
    )


def evaluate_online_calibrated_threshold_cv(
    risk_scores: Sequence[float] | np.ndarray,
    *,
    fast_correct: Sequence[bool | int] | np.ndarray,
    esc_correct: Sequence[bool | int] | np.ndarray,
    fast_gflops: Sequence[float] | np.ndarray,
    extra_gflops_if_escalated: Sequence[float] | np.ndarray,
    fast_cp_losses: Sequence[float] | np.ndarray | None = None,
    esc_cp_losses: Sequence[float] | np.ndarray | None = None,
    target_budget: float = 0.20,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate true single-position online threshold deployment via unlabeled k-fold calibration.

    On each fold, ``tau`` is fit strictly on the unlabeled training fold's risk
    scores and applied independently to each held-out position
    (``score_i >= tau``) with zero access to the held-out batch distribution or
    any ground-truth labels.
    """
    scores = np.asarray(risk_scores, dtype=np.float64).ravel()
    n = scores.size
    if n < 2:
        raise ValueError("Need at least 2 samples for k-fold online threshold evaluation")
    k_folds = max(2, min(int(n_folds), n))

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k_folds)
    online_mask = np.zeros(n, dtype=bool)
    thresholds: list[float] = []

    for f_idx in range(k_folds):
        val_idx = folds[f_idx]
        tr_idx = np.concatenate([folds[j] for j in range(k_folds) if j != f_idx])
        pol = CircuitBreakerPolicy(budget_frac=target_budget)
        tau = pol.fit_threshold_from_calibration(scores[tr_idx], target_budget)
        thresholds.append(float(tau))
        for idx in val_idx:
            online_mask[int(idx)] = pol.should_escalate_single(float(scores[int(idx)]))

    f_corr = (np.asarray(fast_correct, dtype=np.float64).ravel() > 0.5).astype(np.float64)
    e_corr = (np.asarray(esc_correct, dtype=np.float64).ravel() > 0.5).astype(np.float64)
    f_gf = np.asarray(fast_gflops, dtype=np.float64).ravel()
    x_gf = np.asarray(extra_gflops_if_escalated, dtype=np.float64).ravel()
    f_cp = (
        np.asarray(fast_cp_losses, dtype=np.float64).ravel() if fast_cp_losses is not None else None
    )
    e_cp = (
        np.asarray(esc_cp_losses, dtype=np.float64).ravel() if esc_cp_losses is not None else None
    )

    base = _evaluate_mask_metrics(
        np.zeros(n, dtype=bool),
        fast_correct=f_corr,
        esc_correct=e_corr,
        fast_gflops=f_gf,
        extra_gflops_if_esc=x_gf,
        fast_cp_losses=f_cp,
        esc_cp_losses=e_cp,
    )
    online_metrics = _evaluate_mask_metrics(
        online_mask,
        fast_correct=f_corr,
        esc_correct=e_corr,
        fast_gflops=f_gf,
        extra_gflops_if_esc=x_gf,
        fast_cp_losses=f_cp,
        esc_cp_losses=e_cp,
        base_metrics=base,
    )
    return sanitize_for_json(
        {
            "target_budget_frac": float(target_budget),
            "n_folds": k_folds,
            "fold_thresholds": thresholds,
            "mean_threshold": float(np.mean(thresholds)),
            "std_threshold": float(np.std(thresholds)),
            "achieved_escalation_rate": float(np.mean(online_mask)),
            "metrics": online_metrics,
        }
    )


def extract_top_caught_blunder_examples(
    fens: Sequence[str],
    fast_moves_uci: Sequence[str],
    esc_moves_uci: Sequence[str],
    fast_cp_losses: Sequence[float] | np.ndarray,
    esc_cp_losses: Sequence[float] | np.ndarray,
    risk_scores: Sequence[float] | np.ndarray,
    *,
    budget_frac: float = 0.20,
    top_k: int = 3,
    min_fast_cp_loss: float = 100.0,
    phases: Sequence[str] | None = None,
    sf_best_ucis: Sequence[str] | None = None,
    sf_root_cps: Sequence[float] | None = None,
    signals: dict[str, np.ndarray] | None = None,
    per_square_deltas: np.ndarray | None = None,
    per_loop_ucis: Sequence[Sequence[str]] | None = None,
) -> list[dict[str, Any]]:
    """Extract the top-``top_k`` dramatic real board examples where the circuit breaker catches a blunder.

    Strictly selects ONLY from positions flagged by the unsupervised circuit
    breaker at ``budget_frac``, ranked by centipawns saved
    (``fast_cp_loss - esc_cp_loss``).
    """
    n = len(fens)
    f_cp = np.asarray(fast_cp_losses, dtype=np.float64).ravel()
    e_cp = np.asarray(esc_cp_losses, dtype=np.float64).ravel()
    scores = np.asarray(risk_scores, dtype=np.float64).ravel()
    if not (
        n == len(fast_moves_uci) == len(esc_moves_uci) == f_cp.size == e_cp.size == scores.size
    ):
        raise ValueError("Input sequence lengths must all match")

    mask = select_topk_risk_mask(scores, budget_frac)
    cp_saved = f_cp - e_cp
    ranks_desc = np.argsort(np.argsort(-scores, kind="mergesort")) + 1  # 1 = highest risk
    percentiles = 100.0 * _average_ranks(scores) / float(max(n, 1))

    candidates = [
        i
        for i in range(n)
        if bool(mask[i]) and f_cp[i] >= float(min_fast_cp_loss) and cp_saved[i] > 0.0
    ]
    if not candidates:
        candidates = [i for i in range(n) if bool(mask[i]) and cp_saved[i] > 0.0]

    candidates.sort(key=lambda i: (-float(cp_saved[i]), -float(f_cp[i]), int(ranks_desc[i])))
    chosen = candidates[: max(0, int(top_k))]

    examples: list[dict[str, Any]] = []
    for i in chosen:
        board = chess.Board(fens[i])
        fast_mv = chess.Move.from_uci(fast_moves_uci[i])
        esc_mv = chess.Move.from_uci(esc_moves_uci[i])
        fast_san = board.san(fast_mv) if fast_mv in board.legal_moves else fast_moves_uci[i]
        esc_san = board.san(esc_mv) if esc_mv in board.legal_moves else esc_moves_uci[i]

        entry: dict[str, Any] = {
            "index": int(i),
            "fen": fens[i],
            "phase": phases[i] if phases is not None else "unknown",
            "side_to_move": "white" if board.turn == chess.WHITE else "black",
            "sf_best_uci": sf_best_ucis[i] if sf_best_ucis is not None else None,
            "sf_root_cp": float(sf_root_cps[i]) if sf_root_cps is not None else None,
            "fast_move_uci": fast_moves_uci[i],
            "fast_move_san": fast_san,
            "fast_cp_loss": float(f_cp[i]),
            "escalated_move_uci": esc_moves_uci[i],
            "escalated_move_san": esc_san,
            "escalated_cp_loss": float(e_cp[i]),
            "cp_saved": float(cp_saved[i]),
            "risk_score": float(scores[i]),
            "risk_rank": int(ranks_desc[i]),
            "risk_percentile": float(percentiles[i]),
            "flagged_at_budget_frac": float(budget_frac),
        }
        if signals is not None:
            entry["telemetry"] = {
                k: float(v[i])
                for k, v in signals.items()
                if k
                in {
                    "final_policy_entropy",
                    "neg_top1_top2_margin",
                    "late_policy_kl",
                    "late_policy_js",
                    "move_flip_count",
                    "r_complete",
                    "pv_delta_max_to_mean",
                    "pv_delta_gini",
                    "late_state_rel_delta",
                    "wdl_value_swing",
                    "halt_expected_loops_eval",
                    "halt_entropy",
                    "unsupervised_rank_sum",
                    "cb_zero_coda_composite",
                    "cb_late2_composite",
                    "cb_wdl_entropy_rank_sum",
                    "cb_full_rank_sum",
                    "cb_wdl_dynamics_rank_sum",
                }
            }
        if per_square_deltas is not None:
            entry["per_square_delta_64"] = [float(x) for x in per_square_deltas[i].tolist()]
        if per_loop_ucis is not None:
            entry["per_loop_moves_uci"] = list(per_loop_ucis[i])
        examples.append(entry)

    return sanitize_for_json(examples)
