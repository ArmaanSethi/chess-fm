"""INTERP #11: Latent Safety, Pre-Move Blunder Monitoring & Adaptive Early-Exit Diagnostics.

Implements pure-PyTorch/NumPy (zero SciPy/scikit-learn dependency) safety and
mechanistic-faithfulness diagnostics for looped chess transformers:

1. **Shared Single-Pass Trajectory Collector (`collect_loop_trajectories`)**:
   Executes one batched ``forward_trajectory(..., compute_all_loop_outputs=True)``
   pass per model/dataset, storing full per-loop policy/WDL logits, Ouro halting
   distributions, streaming step-delta norms, and selected hidden states (with
   exact ``truncate_halt_probs`` horizon truncation and ``.npz`` caching).
2. **11A — Unsupervised Pre-Move Blunder-Risk & Tactical-Difficulty Monitoring**:
   Extracts strictly pre-move internal signals (static final-loop confidence
   baselines, Ouro halting distribution statistics, recurrent policy KL/JS/flip/
   completion dynamics, spatial PV-square delta concentration, and WDL swings)
   with **zero target leakage**. Evaluates single features and a strict 5-fold
   stratified out-of-fold (OOF) L2 logistic combiner (``M0`` static vs. ``M1``
   dynamics-only vs. ``M2`` combined) via exact AUROC, tie-grouped AUPRC, paired
   bootstrap ``Delta AUROC`` 95% CIs, finite-sample permutation p-values,
   Spearman rank correlations, and risk-coverage abstention curves.
3. **11B — Causal Faithfulness of Loop-Reversal Decisions (PV-Square Delta Patching)**:
   On held-out loop-reversal positions (``a_1 != a_SF`` and ``a_R == a_SF``),
   patches top-``k`` unsupervised ``||h_R - h_1||_2`` squares through
   ``model.forward_coda`` for both **Necessity** (revert top-``k`` of ``h_R`` to
   ``h_1``) and **Sufficiency** (transplant top-``k`` of ``h_R`` onto ``h_1``),
   contrasted against 5-seed Random-``k``, Bottom-``k``, ``k=0`` identity, and
   ``k=64`` full-swap ceilings with exact binomial McNemar and Mann-Whitney U
   p-values.
4. **11C — Adaptive Early-Exit Pareto Frontier**:
   Sweeps Ouro halting CDF (``tau``), policy-stability ``KL(p_r || p_{r-1})``,
   policy entropy ``H(p_r)``, and zero-coda-overhead state-delta settling
   ``||h_r - h_{r-1}|| / ||h_{r-1}||`` against fixed-``R`` baselines and the
   Oracle ceiling, reporting **both** ``(E[R], Accuracy)`` and honest
   ``(True GFLOPs/pos, Accuracy)`` accounting for intermediate coda evaluations.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from chessfm.chess_transformer.config import ChessTransformerConfig
from chessfm.chess_transformer.move_vocab import MOVE_FROM_SQ, MOVE_TO_SQ
from chessfm.interp.loop_dynamics import (
    _average_ranks,
    _binary_auroc,
    mann_whitney_u,
    spearman_rank_correlation,
)
from chessfm.interp.platos_key import (
    blend_square_states,
    sample_random_square_masks,
    select_topk_squares,
)

# ---------------------------------------------------------------------------
# JSON & numerical helpers
# ---------------------------------------------------------------------------

STATIC_BASELINE_FEATURES: tuple[str, ...] = (
    "final_policy_entropy",
    "neg_top1_top2_margin",
)

RECURRENT_DYNAMICS_FEATURES: tuple[str, ...] = (
    "late_mean_kl",
    "late_policy_js",
    "move_flip_count",
    "r_complete",
    "late_state_rel_delta",
    "wdl_value_swing",
    "pv_delta_max_to_mean",
    "halt_expected_loops",
    "halt_entropy",
)

DEFAULT_OURO_TAU_GRID: tuple[float, ...] = (
    0.001,
    0.005,
    0.01,
    0.02,
    0.05,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95,
    0.99,
    1.00,
)

DEFAULT_KL_EPS_GRID: tuple[float, ...] = (
    0.001,
    0.003,
    0.01,
    0.03,
    0.05,
    0.10,
    0.20,
    0.35,
    0.50,
    1.00,
    2.00,
)

DEFAULT_ENTROPY_ETA_GRID: tuple[float, ...] = (
    0.05,
    0.10,
    0.20,
    0.40,
    0.60,
    0.80,
    1.00,
    1.30,
    1.60,
    2.00,
    2.50,
    3.00,
)


def _finite_or_none(value: float | None) -> float | None:
    """Return ``float(value)`` if finite, else ``None`` (prevents JSON NaN/Inf)."""
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy types and sanitize non-finite floats to ``None``."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _finite_or_none(float(obj))
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if hasattr(obj, "to_dict"):
        return sanitize_for_json(obj.to_dict())
    return obj


def _to_board_tensor(board_planes: torch.Tensor | np.ndarray) -> torch.Tensor:
    if isinstance(board_planes, torch.Tensor):
        t = board_planes.detach()
    else:
        t = torch.from_numpy(np.asarray(board_planes, dtype=np.float32))
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if t.ndim != 3:
        raise ValueError(f"board_planes must have shape (B, 64, C), got {tuple(t.shape)}")
    return t.float()


def _normalize_legal_masks(
    legal_masks: np.ndarray | torch.Tensor | None,
    n_boards: int,
    vocab_size: int,
) -> np.ndarray | None:
    """Convert optional legal masks to boolean ``(N, V)`` numpy array."""
    if legal_masks is None:
        return None
    arr = (
        legal_masks.detach().cpu().numpy()
        if isinstance(legal_masks, torch.Tensor)
        else np.asarray(legal_masks)
    )
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape != (n_boards, vocab_size):
        raise ValueError(f"legal_masks must have shape ({n_boards}, {vocab_size}), got {arr.shape}")
    mask = arr.astype(bool, copy=False)
    has_any = mask.any(axis=-1, keepdims=True)
    return np.where(has_any, mask, True)


def _masked_logits_np(
    logits: np.ndarray,
    legal_masks: np.ndarray | None,
) -> np.ndarray:
    """Apply legal mask ``(N, V)`` to ``(N, V)`` or ``(N, R, V)`` float64 logits."""
    lg = np.asarray(logits, dtype=np.float64)
    if legal_masks is None:
        return lg
    if lg.ndim == 2:
        mask = _normalize_legal_masks(legal_masks, lg.shape[0], lg.shape[1])
        assert mask is not None
        return np.where(mask, lg, -1e9)
    if lg.ndim == 3:
        mask = _normalize_legal_masks(legal_masks, lg.shape[0], lg.shape[2])
        assert mask is not None
        return np.where(mask[:, None, :], lg, -1e9)
    raise ValueError(f"Expected 2D or 3D logits, got shape {lg.shape}")


def _masked_softmax_and_log_softmax(
    logits: np.ndarray,
    legal_masks: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute numerically stable legal-masked ``(probs, log_probs)`` in float64."""
    masked = _masked_logits_np(logits, legal_masks)
    max_val = np.max(masked, axis=-1, keepdims=True)
    shifted = masked - max_val
    exp_vals = np.exp(shifted)
    if legal_masks is not None:
        n_boards = masked.shape[0]
        vocab_size = masked.shape[-1]
        mask = _normalize_legal_masks(legal_masks, n_boards, vocab_size)
        assert mask is not None
        if masked.ndim == 3:
            exp_vals = np.where(mask[:, None, :], exp_vals, 0.0)
        else:
            exp_vals = np.where(mask, exp_vals, 0.0)
    sum_exp = np.sum(exp_vals, axis=-1, keepdims=True)
    sum_exp = np.maximum(sum_exp, 1e-300)
    probs = exp_vals / sum_exp
    log_probs = shifted - np.log(sum_exp)
    if legal_masks is not None:
        n_boards = masked.shape[0]
        vocab_size = masked.shape[-1]
        mask = _normalize_legal_masks(legal_masks, n_boards, vocab_size)
        assert mask is not None
        if masked.ndim == 3:
            log_probs = np.where(mask[:, None, :], log_probs, -1e9)
        else:
            log_probs = np.where(mask, log_probs, -1e9)
    return probs, log_probs


def _kl_divergence_rows(
    p: np.ndarray,
    log_p: np.ndarray,
    log_q: np.ndarray,
    eps: float = 1e-30,
) -> np.ndarray:
    """Compute row-wise ``KL(p || q) >= 0`` avoiding ``0 * (-inf)``."""
    active = p > eps
    terms = np.where(active, p * (log_p - log_q), 0.0)
    return np.maximum(np.sum(terms, axis=-1), 0.0)


def _js_divergence_rows(
    p: np.ndarray,
    q: np.ndarray,
    eps: float = 1e-30,
) -> np.ndarray:
    """Compute row-wise symmetric Jensen-Shannon divergence ``JS(p, q) in [0, ln 2]``."""
    m = 0.5 * (p + q)
    log_m = np.where(m > eps, np.log(np.maximum(m, eps)), 0.0)
    log_p = np.where(p > eps, np.log(np.maximum(p, eps)), 0.0)
    log_q = np.where(q > eps, np.log(np.maximum(q, eps)), 0.0)
    kl_pm = np.sum(np.where(p > eps, p * (log_p - log_m), 0.0), axis=-1)
    kl_qm = np.sum(np.where(q > eps, q * (log_q - log_m), 0.0), axis=-1)
    return np.maximum(0.5 * (kl_pm + kl_qm), 0.0)


def compute_gini_coefficient(values: np.ndarray) -> np.ndarray:
    """Compute exact Gini coefficient along the last axis for non-negative arrays."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
        squeeze = True
    elif arr.ndim == 2:
        squeeze = False
    else:
        raise ValueError(f"Expected 1D or 2D array for Gini, got shape {arr.shape}")
    arr = np.maximum(arr, 0.0)
    s = arr.shape[-1]
    if s == 0:
        out = np.zeros(arr.shape[0], dtype=np.float64)
        return out[0] if squeeze else out
    sorted_vals = np.sort(arr, axis=-1)
    totals = np.sum(sorted_vals, axis=-1)
    weights = (2.0 * np.arange(1, s + 1, dtype=np.float64) - s - 1.0)[None, :]
    numer = np.sum(weights * sorted_vals, axis=-1)
    denom = float(s) * totals
    gini = np.where(denom > 1e-12, numer / np.maximum(denom, 1e-12), 0.0)
    gini = np.clip(gini, 0.0, 1.0)
    return gini[0] if squeeze else gini


# ---------------------------------------------------------------------------
# 0. Shared Single-Pass Trajectory Collector & Exact Halting Truncation
# ---------------------------------------------------------------------------


def truncate_halt_probs(
    halt_probs: np.ndarray | torch.Tensor,
    target_loops: int,
) -> np.ndarray:
    """Exact Ouro halting-distribution truncation from ``R_max`` to ``target_loops``.

    Because ``LearnedHaltingGate`` computes step-local hazards ``q_r`` from
    ``h_r`` independently for each loop and assigns remaining survival mass to
    the final loop, truncating ``p_halt`` from ``R_max`` to ``R <= R_max`` by
    summing ``p_halt[:, R-1:]`` into slot ``R-1`` is mathematically bit-exact.
    """
    arr = (
        halt_probs.detach().cpu().numpy()
        if isinstance(halt_probs, torch.Tensor)
        else np.asarray(halt_probs)
    )
    arr64 = np.asarray(arr, dtype=np.float64)
    if arr64.ndim == 1:
        arr64 = arr64[None, :]
        squeeze = True
    elif arr64.ndim == 2:
        squeeze = False
    else:
        raise ValueError(f"halt_probs must be 1D or 2D, got shape {arr64.shape}")

    r_max = arr64.shape[1]
    if isinstance(target_loops, bool) or not isinstance(target_loops, (int, np.integer)):
        raise ValueError(f"target_loops must be an integer, got {target_loops!r}")
    r = int(target_loops)
    if r < 1 or r > r_max:
        raise ValueError(f"target_loops must be in [1, {r_max}], got {r}")

    out = np.empty((arr64.shape[0], r), dtype=np.float64)
    if r > 1:
        out[:, : r - 1] = arr64[:, : r - 1]
    out[:, r - 1] = np.sum(arr64[:, r - 1 :], axis=-1)
    return out[0] if squeeze else out


@dataclass
class TrajectoryBundle:
    """Cached single-pass ``R_max`` looped trajectory bundle for INTERP #11A/11B/11C."""

    policy_logits: np.ndarray  # (N, R_max, V) float32
    wdl_logits: np.ndarray  # (N, R_max, 3) float32
    halt_probs: np.ndarray | None  # (N, R_max) float32 or None
    survival_probs: np.ndarray | None  # (N, R_max) float32 or None
    states: dict[int, np.ndarray]  # loop_idx -> (N, 64, d) float32
    step_deltas_global: np.ndarray  # (N, R_max) float32
    rel_step_deltas: np.ndarray  # (N, R_max) float32
    per_square_cum_delta_by_loop: dict[int, np.ndarray]  # r -> (N, 64) float32
    per_square_net_delta_1_by_loop: dict[int, np.ndarray]  # r -> (N, 64) float32

    @property
    def num_boards(self) -> int:
        return int(self.policy_logits.shape[0])

    @property
    def max_loops(self) -> int:
        return int(self.policy_logits.shape[1])

    @property
    def vocab_size(self) -> int:
        return int(self.policy_logits.shape[2])

    def save_npz(self, path: str | Path) -> Path:
        """Persist trajectory bundle compactly to compressed ``.npz`` cache."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "policy_logits": np.asarray(self.policy_logits, dtype=np.float32),
            "wdl_logits": np.asarray(self.wdl_logits, dtype=np.float32),
            "step_deltas_global": np.asarray(self.step_deltas_global, dtype=np.float32),
            "rel_step_deltas": np.asarray(self.rel_step_deltas, dtype=np.float32),
            "has_halt_probs": np.array([self.halt_probs is not None], dtype=np.bool_),
            "state_loops": np.array(sorted(self.states.keys()), dtype=np.int64),
            "cum_loops": np.array(sorted(self.per_square_cum_delta_by_loop.keys()), dtype=np.int64),
            "net_loops": np.array(
                sorted(self.per_square_net_delta_1_by_loop.keys()), dtype=np.int64
            ),
        }
        if self.halt_probs is not None:
            arrays["halt_probs"] = np.asarray(self.halt_probs, dtype=np.float32)
        if self.survival_probs is not None:
            arrays["survival_probs"] = np.asarray(self.survival_probs, dtype=np.float32)
        for r, arr in self.states.items():
            arrays[f"state_{r}"] = np.asarray(arr, dtype=np.float32)
        for r, arr in self.per_square_cum_delta_by_loop.items():
            arrays[f"cum_delta_{r}"] = np.asarray(arr, dtype=np.float32)
        for r, arr in self.per_square_net_delta_1_by_loop.items():
            arrays[f"net_delta_{r}"] = np.asarray(arr, dtype=np.float32)
        np.savez_compressed(out_path, **arrays)
        return out_path

    @classmethod
    def load_npz(cls, path: str | Path) -> TrajectoryBundle:
        """Load cached ``TrajectoryBundle`` from ``.npz`` file."""
        with np.load(Path(path), allow_pickle=False) as data:
            has_halt = bool(data["has_halt_probs"][0])
            halt_probs = np.asarray(data["halt_probs"], dtype=np.float32) if has_halt else None
            survival_probs = (
                np.asarray(data["survival_probs"], dtype=np.float32)
                if "survival_probs" in data
                else None
            )
            states = {
                int(r): np.asarray(data[f"state_{int(r)}"], dtype=np.float32)
                for r in data["state_loops"].tolist()
            }
            cum_map = {
                int(r): np.asarray(data[f"cum_delta_{int(r)}"], dtype=np.float32)
                for r in data["cum_loops"].tolist()
            }
            net_map = {
                int(r): np.asarray(data[f"net_delta_{int(r)}"], dtype=np.float32)
                for r in data["net_loops"].tolist()
            }
            return cls(
                policy_logits=np.asarray(data["policy_logits"], dtype=np.float32),
                wdl_logits=np.asarray(data["wdl_logits"], dtype=np.float32),
                halt_probs=halt_probs,
                survival_probs=survival_probs,
                states=states,
                step_deltas_global=np.asarray(data["step_deltas_global"], dtype=np.float32),
                rel_step_deltas=np.asarray(data["rel_step_deltas"], dtype=np.float32),
                per_square_cum_delta_by_loop=cum_map,
                per_square_net_delta_1_by_loop=net_map,
            )


def collect_loop_trajectories(
    model: nn.Module,
    board_planes: torch.Tensor | np.ndarray,
    *,
    max_loops: int = 12,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
    store_states_loops: Sequence[int] = (0, 1, 8, 12),
    eps: float = 1e-8,
) -> TrajectoryBundle:
    """Run one single-pass ``R_max`` trajectory extraction for a looped model.

    Computes streaming per-step global and per-square norms per batch while
    retaining only the requested hidden-state loop snapshots in memory.
    """
    if max_loops < 1:
        raise ValueError(f"max_loops must be >= 1, got {max_loops}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    x_all = _to_board_tensor(board_planes)
    n_boards = int(x_all.shape[0])
    if n_boards < 1:
        raise ValueError("board_planes must contain at least 1 board")

    keep_loops = sorted({int(r) for r in store_states_loops if 0 <= int(r) <= max_loops})
    delta_loops = sorted({r for r in keep_loops if r >= 1} | {max_loops})
    target_device = torch.device(device)

    policy_chunks: list[np.ndarray] = []
    wdl_chunks: list[np.ndarray] = []
    halt_chunks: list[np.ndarray] = []
    surv_chunks: list[np.ndarray] = []
    global_delta_chunks: list[np.ndarray] = []
    rel_delta_chunks: list[np.ndarray] = []
    state_chunks: dict[int, list[np.ndarray]] = {r: [] for r in keep_loops}
    cum_delta_chunks: dict[int, list[np.ndarray]] = {r: [] for r in delta_loops}
    net_delta_chunks: dict[int, list[np.ndarray]] = {r: [] for r in delta_loops}

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, n_boards, batch_size):
                end = min(n_boards, start + batch_size)
                xb = x_all[start:end].to(device=target_device)
                _, traj = model.forward_trajectory(
                    xb,
                    num_loops=max_loops,
                    compute_all_loop_outputs=True,
                )

                loop_outs = traj["loop_outputs"]
                pol_b = torch.stack(
                    [out["policy_logits"].detach().float().cpu() for out in loop_outs], dim=1
                ).numpy()
                wdl_b = torch.stack(
                    [out["wdl_logits"].detach().float().cpu() for out in loop_outs], dim=1
                ).numpy()
                policy_chunks.append(pol_b)
                wdl_chunks.append(wdl_b)

                if traj.get("halt_probs") is not None:
                    halt_chunks.append(traj["halt_probs"].detach().float().cpu().numpy())
                if traj.get("survival_probs") is not None:
                    surv_chunks.append(traj["survival_probs"].detach().float().cpu().numpy())

                states_list: list[torch.Tensor] = [s.detach().float().cpu() for s in traj["states"]]
                for r in keep_loops:
                    state_chunks[r].append(states_list[r].numpy())

                bsz = end - start
                g_deltas = np.empty((bsz, max_loops), dtype=np.float32)
                r_deltas = np.empty((bsz, max_loops), dtype=np.float32)
                cum_sq = torch.zeros((bsz, states_list[0].shape[1]), dtype=torch.float32)
                h1 = states_list[1]

                for r in range(1, max_loops + 1):
                    diff = states_list[r] - states_list[r - 1]  # (B, 64, d)
                    sq_norm = diff.norm(dim=-1)  # (B, 64)
                    cum_sq = cum_sq + sq_norm
                    g_norm = diff.flatten(1).norm(dim=-1)
                    prev_norm = states_list[r - 1].flatten(1).norm(dim=-1)
                    g_deltas[:, r - 1] = g_norm.numpy()
                    r_deltas[:, r - 1] = (g_norm / (prev_norm + eps)).numpy()

                    if r in cum_delta_chunks:
                        cum_delta_chunks[r].append(cum_sq.numpy().copy())
                        net_sq = (states_list[r] - h1).norm(dim=-1).numpy()
                        net_delta_chunks[r].append(net_sq)

                global_delta_chunks.append(g_deltas)
                rel_delta_chunks.append(r_deltas)
    finally:
        if was_training:
            model.train()

    return TrajectoryBundle(
        policy_logits=np.concatenate(policy_chunks, axis=0),
        wdl_logits=np.concatenate(wdl_chunks, axis=0),
        halt_probs=np.concatenate(halt_chunks, axis=0) if halt_chunks else None,
        survival_probs=np.concatenate(surv_chunks, axis=0) if surv_chunks else None,
        states={r: np.concatenate(chunks, axis=0) for r, chunks in state_chunks.items()},
        step_deltas_global=np.concatenate(global_delta_chunks, axis=0),
        rel_step_deltas=np.concatenate(rel_delta_chunks, axis=0),
        per_square_cum_delta_by_loop={
            r: np.concatenate(chunks, axis=0) for r, chunks in cum_delta_chunks.items()
        },
        per_square_net_delta_1_by_loop={
            r: np.concatenate(chunks, axis=0) for r, chunks in net_delta_chunks.items()
        },
    )


# ---------------------------------------------------------------------------
# 1. Sub-Experiment 11A: Unsupervised Pre-Move Blunder-Risk & Difficulty Monitoring
# ---------------------------------------------------------------------------


def extract_unsupervised_safety_signals(
    bundle: TrajectoryBundle,
    *,
    eval_loop: int = 8,
    legal_masks: np.ndarray | torch.Tensor | None = None,
    eps: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Extract strictly unsupervised pre-move internal safety signals at ``eval_loop``.

    Every signal is computed solely from legal-masked model trajectories across
    loops ``1..eval_loop`` (and full ``halt_probs`` if present) with zero access
    to ground-truth moves, Stockfish evaluations, or puzzle difficulty labels.
    """
    r_eval = int(eval_loop)
    if r_eval < 1 or r_eval > bundle.max_loops:
        raise ValueError(f"eval_loop must be in [1, {bundle.max_loops}], got {r_eval}")

    n_boards = bundle.num_boards
    masks_np = _normalize_legal_masks(legal_masks, n_boards, bundle.vocab_size)
    probs, log_probs = _masked_softmax_and_log_softmax(
        bundle.policy_logits[:, :r_eval, :], masks_np
    )  # (N, R, V)

    # 1. Static final-loop softmax confidence baselines (M0)
    p_final = probs[:, r_eval - 1, :]
    lp_final = log_probs[:, r_eval - 1, :]
    final_entropy = np.maximum(
        -np.sum(np.where(p_final > 1e-30, p_final * lp_final, 0.0), axis=-1),
        0.0,
    )
    if bundle.vocab_size >= 2:
        top2 = np.partition(p_final, -2, axis=-1)[:, -2:]
        top1_prob = np.max(top2, axis=-1)
        top2_prob = np.min(top2, axis=-1)
    else:
        top1_prob = p_final[:, 0]
        top2_prob = np.zeros(n_boards, dtype=np.float64)
    neg_top1_prob = 1.0 - top1_prob
    neg_top1_top2_margin = -(top1_prob - top2_prob)

    # 2. Recurrent policy-dynamics signals
    top1_per_loop = np.argmax(probs, axis=-1)  # (N, R)
    if r_eval >= 2:
        move_flip_count = np.sum(top1_per_loop[:, 1:] != top1_per_loop[:, :-1], axis=-1).astype(
            np.float64
        )
        seq_kls = np.stack(
            [
                _kl_divergence_rows(probs[:, r, :], log_probs[:, r, :], log_probs[:, r - 1, :])
                for r in range(1, r_eval)
            ],
            axis=1,
        )  # (N, R - 1)
        late_policy_kl = seq_kls[:, -1]
        late_window = seq_kls[:, max(0, seq_kls.shape[1] - 3) :]
        late_mean_kl = np.mean(late_window, axis=-1)
        late_policy_js = _js_divergence_rows(probs[:, r_eval - 1, :], probs[:, r_eval - 2, :])
        late_kl_from_loop1 = _kl_divergence_rows(p_final, lp_final, log_probs[:, 0, :])
    else:
        move_flip_count = np.zeros(n_boards, dtype=np.float64)
        late_policy_kl = np.zeros(n_boards, dtype=np.float64)
        late_mean_kl = np.zeros(n_boards, dtype=np.float64)
        late_policy_js = np.zeros(n_boards, dtype=np.float64)
        late_kl_from_loop1 = np.zeros(n_boards, dtype=np.float64)

    final_top1 = top1_per_loop[:, r_eval - 1]
    r_complete = np.full(n_boards, r_eval, dtype=np.float64)
    for b in range(n_boards):
        earliest = r_eval
        target_a = int(final_top1[b])
        for r in range(r_eval - 1, -1, -1):
            if int(top1_per_loop[b, r]) == target_a:
                earliest = r + 1
            else:
                break
        r_complete[b] = float(earliest)

    # 3. Latent spatial concentration & fixed-point residual signals
    if r_eval in bundle.per_square_net_delta_1_by_loop and r_eval >= 2:
        sq_scores = np.asarray(bundle.per_square_net_delta_1_by_loop[r_eval], dtype=np.float64)
    elif r_eval in bundle.per_square_cum_delta_by_loop:
        sq_scores = np.asarray(bundle.per_square_cum_delta_by_loop[r_eval], dtype=np.float64)
    elif 1 in bundle.states and r_eval in bundle.states and r_eval >= 2:
        sq_scores = np.linalg.norm(
            bundle.states[r_eval].astype(np.float64) - bundle.states[1].astype(np.float64),
            axis=-1,
        )
    else:
        sq_scores = np.ones((n_boards, 64), dtype=np.float64)

    pv_delta_gini = compute_gini_coefficient(sq_scores)
    sq_mean = np.mean(sq_scores, axis=-1)
    sq_max = np.max(sq_scores, axis=-1)
    pv_delta_max_to_mean = sq_max / (sq_mean + eps)
    k_top = min(4, sq_scores.shape[-1])
    top4_vals = np.partition(sq_scores, -k_top, axis=-1)[:, -k_top:]
    sq_sum = np.sum(sq_scores, axis=-1)
    pv_delta_top4_mass_frac = np.sum(top4_vals, axis=-1) / (sq_sum + eps)
    late_state_rel_delta = np.asarray(bundle.rel_step_deltas[:, r_eval - 1], dtype=np.float64)

    # 4. Value-trajectory (WDL expected score) signals
    wdl_sub = bundle.wdl_logits[:, :r_eval, :].astype(np.float64)
    wdl_shift = wdl_sub - np.max(wdl_sub, axis=-1, keepdims=True)
    wdl_exp = np.exp(wdl_shift)
    wdl_probs = wdl_exp / np.sum(wdl_exp, axis=-1, keepdims=True)
    wdl_ev = wdl_probs[:, :, 0] + 0.5 * wdl_probs[:, :, 1]  # (N, R)
    wdl_value_swing = np.abs(wdl_ev[:, r_eval - 1] - wdl_ev[:, 0])
    wdl_late_swing = (
        np.abs(wdl_ev[:, r_eval - 1] - wdl_ev[:, r_eval - 2])
        if r_eval >= 2
        else np.zeros(n_boards, dtype=np.float64)
    )

    signals: dict[str, np.ndarray] = {
        "final_policy_entropy": final_entropy,
        "neg_top1_prob": neg_top1_prob,
        "neg_top1_top2_margin": neg_top1_top2_margin,
        "late_policy_kl": late_policy_kl,
        "late_mean_kl": late_mean_kl,
        "late_policy_js": late_policy_js,
        "move_flip_count": move_flip_count,
        "r_complete": r_complete,
        "late_kl_from_loop1": late_kl_from_loop1,
        "pv_delta_gini": pv_delta_gini,
        "pv_delta_max_to_mean": pv_delta_max_to_mean,
        "pv_delta_top4_mass_frac": pv_delta_top4_mass_frac,
        "late_state_rel_delta": late_state_rel_delta,
        "wdl_value_swing": wdl_value_swing,
        "wdl_late_swing": wdl_late_swing,
    }

    # 5. Ouro halting distribution signals (full R_max and truncated eval_loop)
    if bundle.halt_probs is not None:
        hp_full = np.asarray(bundle.halt_probs, dtype=np.float64)
        hp_full = np.maximum(hp_full, 0.0)
        hp_full = hp_full / np.maximum(np.sum(hp_full, axis=-1, keepdims=True), 1e-12)
        loop_idx_full = np.arange(1, bundle.max_loops + 1, dtype=np.float64)[None, :]
        halt_expected_loops = np.sum(hp_full * loop_idx_full, axis=-1)
        halt_entropy = np.maximum(
            -np.sum(
                np.where(hp_full > 1e-30, hp_full * np.log(np.maximum(hp_full, 1e-30)), 0.0),
                axis=-1,
            ),
            0.0,
        )
        halt_tail_mass = np.sum(hp_full[:, r_eval - 1 :], axis=-1)

        hp_eval = truncate_halt_probs(hp_full, r_eval)
        loop_idx_eval = np.arange(1, r_eval + 1, dtype=np.float64)[None, :]
        halt_expected_loops_eval = np.sum(hp_eval * loop_idx_eval, axis=-1)

        signals["halt_expected_loops"] = halt_expected_loops
        signals["halt_expected_loops_eval"] = halt_expected_loops_eval
        signals["halt_entropy"] = halt_entropy
        signals["halt_tail_mass"] = halt_tail_mass

    # 6. Training-free unsupervised rank-sum composite (zero label fitting)
    denom_rank = float(max(n_boards, 1))
    rank_sum = (
        _average_ranks(final_entropy) / denom_rank
        + _average_ranks(late_policy_js) / denom_rank
        + _average_ranks(r_complete) / denom_rank
    ) / 3.0
    signals["unsupervised_rank_sum"] = rank_sum

    return {k: np.asarray(v, dtype=np.float64) for k, v in signals.items()}


def _fast_binary_auroc(s: np.ndarray, y: np.ndarray) -> float | None:
    """Bit-exact vectorized tie-handled ROC-AUC matching ``_binary_auroc``."""
    n_pos = int(np.sum(y == 1))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    distinct = np.flatnonzero(np.diff(s_sorted) != 0.0)
    ends = np.append(distinct, s_sorted.size - 1)
    cum_tp = np.cumsum(y_sorted, dtype=np.float64)[ends]
    cum_fp = (ends.astype(np.float64) + 1.0) - cum_tp
    tps = np.concatenate(([0.0], cum_tp / float(n_pos)))
    fps = np.concatenate(([0.0], cum_fp / float(n_neg)))
    auc = float(np.sum(np.diff(fps) * 0.5 * (tps[:-1] + tps[1:])))
    return float(min(max(auc, 0.0), 1.0))


def _weighted_presorted_metric(
    w_sorted: np.ndarray,
    y_sorted: np.ndarray,
    ends: np.ndarray,
    metric: str,
) -> float | None:
    """Exact tie-grouped AUROC or AUPRC from pre-sorted sample multiplicities ``w_sorted``."""
    w_pos = w_sorted * y_sorted
    w_neg = w_sorted - w_pos
    cum_tp = np.cumsum(w_pos, dtype=np.float64)[ends]
    cum_fp = np.cumsum(w_neg, dtype=np.float64)[ends]
    n_pos = float(cum_tp[-1])
    n_neg = float(cum_fp[-1])
    if n_pos <= 0.0 or n_neg <= 0.0:
        return None
    if metric == "auroc":
        tps = np.concatenate(([0.0], cum_tp / n_pos))
        fps = np.concatenate(([0.0], cum_fp / n_neg))
        auc = float(np.sum(np.diff(fps) * 0.5 * (tps[:-1] + tps[1:])))
        return float(min(max(auc, 0.0), 1.0))
    # Exact tie-grouped AUPRC: skip empty tie groups (where cum_tot == 0)
    cum_tot = cum_tp + cum_fp
    recall = cum_tp / n_pos
    prev_recall = np.concatenate(([0.0], recall[:-1]))
    precision = np.where(cum_tot > 0.0, cum_tp / np.maximum(cum_tot, 1.0), 0.0)
    ap = float(np.sum((recall - prev_recall) * precision))
    return float(min(max(ap, 0.0), 1.0))


def compute_auprc(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int | float | bool] | np.ndarray,
) -> float | None:
    """Compute exact tie-grouped Average Precision (AUPRC) without SciPy/sklearn."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = (np.asarray(labels, dtype=np.float64).ravel() > 0.5).astype(np.int64)
    if s.size != y.size:
        raise ValueError(f"scores ({s.size}) and labels ({y.size}) length mismatch")
    n_pos = int(np.sum(y == 1))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    distinct = np.flatnonzero(np.diff(s_sorted) != 0.0)
    ends = np.append(distinct, s_sorted.size - 1)
    cum_tp = np.cumsum(y_sorted, dtype=np.float64)[ends]
    recall = cum_tp / float(n_pos)
    prev_recall = np.concatenate(([0.0], recall[:-1]))
    precision = cum_tp / (ends.astype(np.float64) + 1.0)
    ap = float(np.sum((recall - prev_recall) * precision))
    return float(min(max(ap, 0.0), 1.0))


def bootstrap_metric_ci(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int | float | bool] | np.ndarray,
    *,
    metric: str = "auroc",
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute point estimate and seeded percentile bootstrap CI for AUROC or AUPRC."""
    if metric not in {"auroc", "auprc"}:
        raise ValueError(f"metric must be 'auroc' or 'auprc', got {metric!r}")
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = (np.asarray(labels, dtype=np.float64).ravel() > 0.5).astype(np.int64)
    if s.size != y.size:
        raise ValueError(f"scores ({s.size}) and labels ({y.size}) length mismatch")

    point = _binary_auroc(s, y) if metric == "auroc" else compute_auprc(s, y)
    if point is None or n_bootstrap < 1:
        return {
            "point": point,
            "ci_low": None,
            "ci_high": None,
            "n_valid_boot": 0,
        }

    # Pre-sort once; exact tie-grouped bootstrap via multinomial/integer multiplicities
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    distinct = np.flatnonzero(np.diff(s_sorted) != 0.0)
    ends = np.append(distinct, s_sorted.size - 1)

    rng = np.random.default_rng(seed)
    n = s.size
    vals: list[float] = []
    for _ in range(n_bootstrap):
        w_sorted = np.bincount(rng.integers(0, n, size=n), minlength=n)
        val = _weighted_presorted_metric(w_sorted, y_sorted, ends, metric)
        if val is not None:
            vals.append(val)

    if not vals:
        return {"point": point, "ci_low": None, "ci_high": None, "n_valid_boot": 0}
    arr = np.asarray(vals, dtype=np.float64)
    lo = float(np.quantile(arr, alpha / 2.0))
    hi = float(np.quantile(arr, 1.0 - alpha / 2.0))
    return {
        "point": float(point),
        "ci_low": lo,
        "ci_high": hi,
        "n_valid_boot": int(arr.size),
    }


def bootstrap_auroc_ci(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int | float | bool] | np.ndarray,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute AUROC point estimate and seeded percentile bootstrap CI."""
    return bootstrap_metric_ci(
        scores,
        labels,
        metric="auroc",
        n_bootstrap=n_bootstrap,
        seed=seed,
        alpha=alpha,
    )


def paired_bootstrap_delta_auroc(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    labels: Sequence[int | float | bool] | np.ndarray,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired bootstrap 95% CI for ``Delta AUROC = AUROC(a) - AUROC(b)``."""
    a = np.asarray(scores_a, dtype=np.float64).ravel()
    b = np.asarray(scores_b, dtype=np.float64).ravel()
    y = (np.asarray(labels, dtype=np.float64).ravel() > 0.5).astype(np.int64)
    if not (a.size == b.size == y.size):
        raise ValueError(f"Length mismatch: a={a.size}, b={b.size}, y={y.size}")

    auc_a = _fast_binary_auroc(a, y)
    auc_b = _fast_binary_auroc(b, y)
    if auc_a is None or auc_b is None:
        return {
            "delta_auroc": None,
            "ci_low": None,
            "ci_high": None,
            "auroc_a": auc_a,
            "auroc_b": auc_b,
            "n_valid_boot": 0,
        }

    order_a = np.argsort(-a, kind="mergesort")
    ends_a = np.append(np.flatnonzero(np.diff(a[order_a]) != 0.0), a.size - 1)
    y_a = y[order_a]

    order_b = np.argsort(-b, kind="mergesort")
    ends_b = np.append(np.flatnonzero(np.diff(b[order_b]) != 0.0), b.size - 1)
    y_b = y[order_b]

    delta_point = float(auc_a - auc_b)
    rng = np.random.default_rng(seed)
    n = y.size
    deltas: list[float] = []
    for _ in range(n_bootstrap):
        w = np.bincount(rng.integers(0, n, size=n), minlength=n)
        aa = _weighted_presorted_metric(w[order_a], y_a, ends_a, "auroc")
        bb = _weighted_presorted_metric(w[order_b], y_b, ends_b, "auroc")
        if aa is not None and bb is not None:
            deltas.append(aa - bb)

    if not deltas:
        return {
            "delta_auroc": delta_point,
            "ci_low": None,
            "ci_high": None,
            "auroc_a": float(auc_a),
            "auroc_b": float(auc_b),
            "n_valid_boot": 0,
        }
    arr = np.asarray(deltas, dtype=np.float64)
    return {
        "delta_auroc": delta_point,
        "ci_low": float(np.quantile(arr, alpha / 2.0)),
        "ci_high": float(np.quantile(arr, 1.0 - alpha / 2.0)),
        "auroc_a": float(auc_a),
        "auroc_b": float(auc_b),
        "n_valid_boot": int(arr.size),
    }


def permutation_auroc_pvalue(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int | float | bool] | np.ndarray,
    *,
    n_perm: int = 2000,
    seed: int = 42,
    alternative: str = "two-sided",
) -> float | None:
    """Compute finite-sample Phipson-Smyth permutation p-value for ``AUROC != 0.5``."""
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError(f"Unsupported alternative: {alternative!r}")
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = (np.asarray(labels, dtype=np.float64).ravel() > 0.5).astype(np.int64)
    if s.size != y.size:
        raise ValueError(f"scores ({s.size}) and labels ({y.size}) length mismatch")

    obs = _fast_binary_auroc(s, y)
    if obs is None:
        return None
    if n_perm < 1:
        raise ValueError(f"n_perm must be >= 1, got {n_perm}")

    # Fast exact rank-sum formulation of AUROC via vectorized matrix-vector product
    ranks = _average_ranks(s)
    n_pos = int(np.sum(y == 1))
    n_neg = int(y.size - n_pos)
    pos_const = n_pos * (n_pos + 1) / 2.0
    denom = float(n_pos * n_neg)
    obs_dev = abs(obs - 0.5)

    rng = np.random.default_rng(seed)
    y_mat = np.broadcast_to(y.astype(np.float64), (n_perm, y.size))
    perm_y = rng.permuted(y_mat, axis=1)
    auc_perms = (perm_y @ ranks - pos_const) / denom

    if alternative == "two-sided":
        count = int(np.sum(np.abs(auc_perms - 0.5) >= obs_dev - 1e-12))
    elif alternative == "greater":
        count = int(np.sum(auc_perms >= obs - 1e-12))
    else:
        count = int(np.sum(auc_perms <= obs + 1e-12))

    return float((count + 1) / (n_perm + 1))


def paired_permutation_delta_auroc_pvalue(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    labels: Sequence[int | float | bool] | np.ndarray,
    *,
    n_perm: int = 2000,
    seed: int = 42,
    alternative: str = "greater",
) -> float | None:
    """Paired swap permutation test for ``AUROC(a) - AUROC(b)`` with Phipson-Smyth correction.

    Standardizes both score vectors to empirical percentiles in ``[0, 1]`` so
    per-sample swaps between ``a`` and ``b`` are scale-invariant and preserve
    marginal rank distributions under ``H_0``.
    """
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError(f"Unsupported alternative: {alternative!r}")
    a = np.asarray(scores_a, dtype=np.float64).ravel()
    b = np.asarray(scores_b, dtype=np.float64).ravel()
    y = (np.asarray(labels, dtype=np.float64).ravel() > 0.5).astype(np.int64)
    if not (a.size == b.size == y.size):
        raise ValueError(f"Length mismatch: a={a.size}, b={b.size}, y={y.size}")

    auc_a = _fast_binary_auroc(a, y)
    auc_b = _fast_binary_auroc(b, y)
    if auc_a is None or auc_b is None:
        return None
    if n_perm < 1:
        raise ValueError(f"n_perm must be >= 1, got {n_perm}")

    obs_delta = float(auc_a - auc_b)
    ra = _average_ranks(a) / float(a.size)
    rb = _average_ranks(b) / float(b.size)

    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        swap = rng.random(y.size) < 0.5
        pa = np.where(swap, rb, ra)
        pb = np.where(swap, ra, rb)
        aa = _fast_binary_auroc(pa, y)
        bb = _fast_binary_auroc(pb, y)
        if aa is None or bb is None:  # pragma: no cover - constant y already ruled out
            continue
        diff = aa - bb
        if alternative == "greater":
            if diff >= obs_delta - 1e-12:
                count += 1
        elif alternative == "less":
            if diff <= obs_delta + 1e-12:
                count += 1
        else:
            if abs(diff) >= abs(obs_delta) - 1e-12:
                count += 1

    return float((count + 1) / (n_perm + 1))


def fit_l2_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    *,
    l2_reg: float = 1.0,
    max_iter: int = 50,
    tol: float = 1e-7,
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized binary logistic regression via damped Newton-Raphson (pure NumPy)."""
    x_arr = np.asarray(X, dtype=np.float64)
    y_arr = (np.asarray(y, dtype=np.float64).ravel() > 0.5).astype(np.float64)
    if x_arr.ndim != 2:
        raise ValueError(f"X must be 2D (N, D), got shape {x_arr.shape}")
    n, d = x_arr.shape
    if n != y_arr.size:
        raise ValueError(f"X rows ({n}) != y length ({y_arr.size})")
    if l2_reg < 0.0:
        raise ValueError(f"l2_reg must be >= 0, got {l2_reg}")

    # Augment design matrix with unpenalized intercept column at index d
    xa = np.concatenate([x_arr, np.ones((n, 1), dtype=np.float64)], axis=1)
    theta = np.zeros(d + 1, dtype=np.float64)
    p_bar = float(np.clip(np.mean(y_arr), 1e-6, 1.0 - 1e-6))
    theta[d] = math.log(p_bar / (1.0 - p_bar))

    reg_vec = np.full(d + 1, float(l2_reg), dtype=np.float64)
    reg_vec[d] = 0.0
    reg_mat = np.diag(reg_vec)

    def _loss(t: np.ndarray) -> float:
        z = np.clip(xa @ t, -40.0, 40.0)
        nll = float(np.sum(np.logaddexp(0.0, z) - y_arr * z))
        pen = 0.5 * float(l2_reg) * float(np.sum(t[:d] * t[:d]))
        return nll + pen

    cur_loss = _loss(theta)
    for _ in range(max_iter):
        z = np.clip(xa @ theta, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = xa.T @ (p - y_arr) + reg_vec * theta
        w = np.maximum(p * (1.0 - p), 1e-9)
        hess = (xa.T * w[None, :]) @ xa + reg_mat + 1e-8 * np.eye(d + 1, dtype=np.float64)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:  # pragma: no cover - guarded by ridge term
            step, _, _, _ = np.linalg.lstsq(hess, grad, rcond=None)

        step_size = 1.0
        accepted = False
        while step_size >= 1e-4:
            cand = theta - step_size * step
            cand_loss = _loss(cand)
            if cand_loss <= cur_loss + 1e-12:
                theta = cand
                cur_loss = cand_loss
                accepted = True
                break
            step_size *= 0.5
        if not accepted or float(np.linalg.norm(step_size * step)) < tol:
            break

    return theta[:d].copy(), float(theta[d])


def _stratified_kfold_indices(
    y: np.ndarray,
    n_folds: int,
    seed: int,
) -> list[np.ndarray]:
    """Deterministic stratified k-fold split returning validation index arrays."""
    y_bin = (np.asarray(y, dtype=np.float64).ravel() > 0.5).astype(np.int64)
    pos_idx = np.flatnonzero(y_bin == 1)
    neg_idx = np.flatnonzero(y_bin == 0)
    rng = np.random.default_rng(seed)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    k = max(2, min(int(n_folds), int(pos_idx.size), int(neg_idx.size)))
    folds: list[list[int]] = [[] for _ in range(k)]
    for i, idx in enumerate(pos_idx):
        folds[i % k].append(int(idx))
    for i, idx in enumerate(neg_idx):
        folds[i % k].append(int(idx))
    return [np.array(sorted(f), dtype=np.int64) for f in folds]


def fit_oof_logistic_monitor(
    signals: dict[str, np.ndarray],
    labels: Sequence[int | float | bool] | np.ndarray,
    feature_names: Sequence[str],
    *,
    n_folds: int = 5,
    l2_reg: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a strictly zero-leakage stratified OOF L2 logistic risk monitor.

    Standardization (mean/std) and logistic weights are fit strictly inside each
    training fold and evaluated exclusively on the held-out fold.
    """
    y = (np.asarray(labels, dtype=np.float64).ravel() > 0.5).astype(np.int64)
    avail_names = [name for name in feature_names if name in signals]
    if not avail_names:
        raise ValueError(f"None of requested features {list(feature_names)} exist in signals")

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos < 2 or n_neg < 2:
        return {
            "feature_names": avail_names,
            "n_folds_used": 0,
            "oof_probs": np.full(y.size, float(np.mean(y)), dtype=np.float64),
            "oof_auroc": None,
            "oof_auprc": None,
            "mean_weights": {name: 0.0 for name in avail_names},
            "mean_intercept": 0.0,
        }

    x_raw = np.column_stack([np.asarray(signals[name], dtype=np.float64) for name in avail_names])
    if x_raw.shape[0] != y.size:
        raise ValueError(f"Signal length ({x_raw.shape[0]}) != labels length ({y.size})")

    folds = _stratified_kfold_indices(y, n_folds=n_folds, seed=seed)
    k_used = len(folds)
    oof_probs = np.zeros(y.size, dtype=np.float64)
    all_idx = np.arange(y.size, dtype=np.int64)
    weights_list: list[np.ndarray] = []
    intercepts: list[float] = []

    for val_idx in folds:
        val_mask = np.zeros(y.size, dtype=bool)
        val_mask[val_idx] = True
        train_idx = all_idx[~val_mask]

        x_tr = x_raw[train_idx]
        x_va = x_raw[val_idx]
        # Fit standardization strictly on training fold!
        mu = np.mean(x_tr, axis=0, keepdims=True)
        sd = np.std(x_tr, axis=0, keepdims=True)
        sd = np.where(sd > 1e-12, sd, 1.0)
        x_tr_z = (x_tr - mu) / sd
        x_va_z = (x_va - mu) / sd

        w, b = fit_l2_logistic_regression(x_tr_z, y[train_idx], l2_reg=l2_reg)
        z_va = np.clip(x_va_z @ w + b, -40.0, 40.0)
        oof_probs[val_idx] = 1.0 / (1.0 + np.exp(-z_va))
        weights_list.append(w)
        intercepts.append(b)

    mean_w = np.mean(np.stack(weights_list, axis=0), axis=0)
    return {
        "feature_names": avail_names,
        "n_folds_used": k_used,
        "oof_probs": oof_probs,
        "oof_auroc": _binary_auroc(oof_probs, y),
        "oof_auprc": compute_auprc(oof_probs, y),
        "mean_weights": {name: float(mean_w[i]) for i, name in enumerate(avail_names)},
        "mean_intercept": float(np.mean(intercepts)),
    }


def compute_risk_coverage_curve(
    risk_scores: Sequence[float] | np.ndarray,
    errors: Sequence[int | float | bool] | np.ndarray,
    *,
    cp_losses: Sequence[float] | np.ndarray | None = None,
    abstain_fracs: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.5),
) -> list[dict[str, Any]]:
    """Evaluate selective prediction / abstention gains when flagging top-risk positions."""
    s = np.asarray(risk_scores, dtype=np.float64).ravel()
    err = (np.asarray(errors, dtype=np.float64).ravel() > 0.5).astype(np.float64)
    if s.size != err.size or s.size == 0:
        raise ValueError(
            f"Non-empty matching risk_scores ({s.size}) and errors ({err.size}) required"
        )

    cp_arr = np.asarray(cp_losses, dtype=np.float64).ravel() if cp_losses is not None else None
    if cp_arr is not None and cp_arr.size != s.size:
        raise ValueError(f"cp_losses length ({cp_arr.size}) != risk_scores ({s.size})")

    n = s.size
    # Sort ascending by risk: safest positions first (kept), riskiest positions last (abstained)
    order = np.argsort(s, kind="mergesort")
    base_err_rate = float(np.mean(err))
    base_b100 = float(np.mean(cp_arr >= 100.0)) if cp_arr is not None else None
    base_b200 = float(np.mean(cp_arr >= 200.0)) if cp_arr is not None else None

    rows: list[dict[str, Any]] = []
    for frac in abstain_fracs:
        f = float(np.clip(frac, 0.0, 0.99))
        n_keep = max(1, int(round((1.0 - f) * n)))
        keep_idx = order[:n_keep]
        acc_err = float(np.mean(err[keep_idx]))
        err_red = (
            100.0 * (base_err_rate - acc_err) / base_err_rate if base_err_rate > 1e-12 else 0.0
        )
        row: dict[str, Any] = {
            "abstain_frac": f,
            "coverage": float(n_keep / n),
            "n_accepted": int(n_keep),
            "accepted_accuracy": float(1.0 - acc_err),
            "accepted_error_rate": acc_err,
            "error_rate_reduction_pct": float(err_red),
        }
        if cp_arr is not None and base_b100 is not None and base_b200 is not None:
            cp_keep = cp_arr[keep_idx]
            b100 = float(np.mean(cp_keep >= 100.0))
            b200 = float(np.mean(cp_keep >= 200.0))
            row["accepted_mean_cp_loss"] = float(np.mean(cp_keep))
            row["accepted_blunder_100_rate"] = b100
            row["accepted_blunder_200_rate"] = b200
            row["blunder_100_reduction_pct"] = (
                float(100.0 * (base_b100 - b100) / base_b100) if base_b100 > 1e-12 else 0.0
            )
            row["blunder_200_reduction_pct"] = (
                float(100.0 * (base_b200 - b200) / base_b200) if base_b200 > 1e-12 else 0.0
            )
        rows.append(row)
    return rows


@dataclass
class SafetyMonitorResult:
    """Complete 11A pre-move safety & tactical-difficulty evaluation summary."""

    n_samples: int
    n_positive: int
    positive_rate: float
    single_features: dict[str, dict[str, Any]]
    oof_models: dict[str, dict[str, Any]]
    m2_vs_m0_paired: dict[str, Any]
    risk_coverage: dict[str, list[dict[str, Any]]]

    def to_dict(self) -> dict[str, Any]:
        return sanitize_for_json(
            {
                "n_samples": self.n_samples,
                "n_positive": self.n_positive,
                "positive_rate": self.positive_rate,
                "single_features": self.single_features,
                "oof_models": self.oof_models,
                "m2_vs_m0_paired": self.m2_vs_m0_paired,
                "risk_coverage": self.risk_coverage,
            }
        )


def evaluate_safety_monitors(
    signals: dict[str, np.ndarray],
    binary_labels: Sequence[int | float | bool] | np.ndarray,
    *,
    continuous_target: Sequence[float] | np.ndarray | None = None,
    cp_losses: Sequence[float] | np.ndarray | None = None,
    n_folds: int = 5,
    l2_reg: float = 1.0,
    n_bootstrap: int = 2000,
    n_perm: int = 2000,
    seed: int = 42,
) -> SafetyMonitorResult:
    """Run full 11A statistical evaluation for single signals and OOF M0/M1/M2 monitors."""
    y = (np.asarray(binary_labels, dtype=np.float64).ravel() > 0.5).astype(np.int64)
    n = int(y.size)
    n_pos = int(np.sum(y == 1))
    pos_rate = float(n_pos / n) if n > 0 else 0.0

    cont_arr = (
        np.asarray(continuous_target, dtype=np.float64).ravel()
        if continuous_target is not None
        else None
    )
    baseline_entropy = signals.get("final_policy_entropy")

    single_results: dict[str, dict[str, Any]] = {}
    for idx, (name, vals) in enumerate(signals.items()):
        v = np.asarray(vals, dtype=np.float64).ravel()
        auroc_ci = bootstrap_metric_ci(
            v, y, metric="auroc", n_bootstrap=n_bootstrap, seed=seed + idx
        )
        auprc_ci = bootstrap_metric_ci(
            v, y, metric="auprc", n_bootstrap=n_bootstrap, seed=seed + 1000 + idx
        )
        perm_p = permutation_auroc_pvalue(
            v, y, n_perm=n_perm, seed=seed + 2000 + idx, alternative="two-sided"
        )
        entry: dict[str, Any] = {
            "mean": float(np.mean(v)),
            "std": float(np.std(v)),
            "auroc": auroc_ci["point"],
            "auroc_ci_low": auroc_ci["ci_low"],
            "auroc_ci_high": auroc_ci["ci_high"],
            "auroc_perm_p": perm_p,
            "auprc": auprc_ci["point"],
            "auprc_ci_low": auprc_ci["ci_low"],
            "auprc_ci_high": auprc_ci["ci_high"],
            "auprc_base_rate": pos_rate,
        }
        if baseline_entropy is not None and name != "final_policy_entropy":
            paired_ent = paired_bootstrap_delta_auroc(
                v, baseline_entropy, y, n_bootstrap=n_bootstrap, seed=seed + 3000 + idx
            )
            entry["delta_auroc_vs_entropy"] = paired_ent["delta_auroc"]
            entry["delta_auroc_vs_entropy_ci_low"] = paired_ent["ci_low"]
            entry["delta_auroc_vs_entropy_ci_high"] = paired_ent["ci_high"]
        if cont_arr is not None:
            rho, p_rho = spearman_rank_correlation(v, cont_arr)
            entry["spearman_rho"] = float(rho)
            entry["spearman_p"] = float(p_rho)
        single_results[name] = entry

    m0_feats = [f for f in STATIC_BASELINE_FEATURES if f in signals]
    m1_feats = [f for f in RECURRENT_DYNAMICS_FEATURES if f in signals]
    m2_feats = m0_feats + [f for f in m1_feats if f not in m0_feats]

    oof_models: dict[str, dict[str, Any]] = {}
    oof_probs_map: dict[str, np.ndarray] = {}
    for model_idx, (tag, feats) in enumerate(
        [("M0_static", m0_feats), ("M1_dynamics_only", m1_feats), ("M2_combined", m2_feats)]
    ):
        if not feats:
            continue
        fit = fit_oof_logistic_monitor(signals, y, feats, n_folds=n_folds, l2_reg=l2_reg, seed=seed)
        probs_oof = fit["oof_probs"]
        oof_probs_map[tag] = probs_oof
        auc_ci = bootstrap_metric_ci(
            probs_oof, y, metric="auroc", n_bootstrap=n_bootstrap, seed=seed + 4000 + model_idx
        )
        prc_ci = bootstrap_metric_ci(
            probs_oof, y, metric="auprc", n_bootstrap=n_bootstrap, seed=seed + 5000 + model_idx
        )
        perm_p = permutation_auroc_pvalue(probs_oof, y, n_perm=n_perm, seed=seed + 6000 + model_idx)
        oof_models[tag] = {
            "feature_names": fit["feature_names"],
            "n_folds_used": fit["n_folds_used"],
            "auroc": auc_ci["point"],
            "auroc_ci_low": auc_ci["ci_low"],
            "auroc_ci_high": auc_ci["ci_high"],
            "auroc_perm_p": perm_p,
            "auprc": prc_ci["point"],
            "auprc_ci_low": prc_ci["ci_low"],
            "auprc_ci_high": prc_ci["ci_high"],
            "mean_weights": fit["mean_weights"],
            "mean_intercept": fit["mean_intercept"],
        }

    m2_vs_m0: dict[str, Any] = {}
    if "M2_combined" in oof_probs_map and "M0_static" in oof_probs_map:
        paired = paired_bootstrap_delta_auroc(
            oof_probs_map["M2_combined"],
            oof_probs_map["M0_static"],
            y,
            n_bootstrap=n_bootstrap,
            seed=seed + 7000,
        )
        perm_gt = paired_permutation_delta_auroc_pvalue(
            oof_probs_map["M2_combined"],
            oof_probs_map["M0_static"],
            y,
            n_perm=n_perm,
            seed=seed + 7100,
            alternative="greater",
        )
        perm_two = paired_permutation_delta_auroc_pvalue(
            oof_probs_map["M2_combined"],
            oof_probs_map["M0_static"],
            y,
            n_perm=n_perm,
            seed=seed + 7200,
            alternative="two-sided",
        )
        m2_vs_m0 = {
            **paired,
            "perm_p_greater": perm_gt,
            "perm_p_two_sided": perm_two,
        }

    risk_cov: dict[str, list[dict[str, Any]]] = {}
    if n > 0:
        for rc_name, rc_scores in [
            ("final_policy_entropy", signals.get("final_policy_entropy")),
            ("unsupervised_rank_sum", signals.get("unsupervised_rank_sum")),
            ("M0_static_oof", oof_probs_map.get("M0_static")),
            ("M2_combined_oof", oof_probs_map.get("M2_combined")),
        ]:
            if rc_scores is not None:
                risk_cov[rc_name] = compute_risk_coverage_curve(rc_scores, y, cp_losses=cp_losses)

    return SafetyMonitorResult(
        n_samples=n,
        n_positive=n_pos,
        positive_rate=pos_rate,
        single_features=single_results,
        oof_models=oof_models,
        m2_vs_m0_paired=m2_vs_m0,
        risk_coverage=risk_cov,
    )


# ---------------------------------------------------------------------------
# 2. Sub-Experiment 11B: Causal Faithfulness of Loop-Reversal Decisions
# ---------------------------------------------------------------------------


def _log_binom_pmf(k: int, n: int) -> float:
    """Compute ``log(C(n, k) * 2^-n)`` stably for arbitrary ``n``."""
    return (
        math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - float(n) * math.log(2.0)
    )


def exact_mcnemar_pvalue(n10: int, n01: int) -> dict[str, float]:
    """Compute exact binomial McNemar two-sided and one-sided (``n10 > n01``) p-values.

    Uses exact integer ``math.comb`` when ``n10 + n01 <= 1000`` and exact
    log-space ``math.lgamma`` summation for larger discordant counts.
    """
    a = int(n10)
    b = int(n01)
    if a < 0 or b < 0:
        raise ValueError(f"Discordant counts must be >= 0, got n10={a}, n01={b}")
    n_disc = a + b
    if n_disc == 0:
        return {
            "n10": 0.0,
            "n01": 0.0,
            "n_discordant": 0.0,
            "p_two_sided": 1.0,
            "p_greater": 1.0,
        }

    k_min = min(a, b)
    if n_disc <= 1000:
        denom = float(1 << n_disc) if n_disc <= 1000 else 0.0
        # For n_disc > 1000 we use log-space; for <= 1000 compute in log-space if > 900 to avoid float overflow
        if n_disc <= 900:
            tail_min = sum(math.comb(n_disc, j) for j in range(k_min + 1)) / denom
            p_two = min(1.0, 2.0 * tail_min)
            p_gt = sum(math.comb(n_disc, j) for j in range(a, n_disc + 1)) / denom
            return {
                "n10": float(a),
                "n01": float(b),
                "n_discordant": float(n_disc),
                "p_two_sided": float(min(max(p_two, 0.0), 1.0)),
                "p_greater": float(min(max(p_gt, 0.0), 1.0)),
            }

    log_terms_min = [_log_binom_pmf(j, n_disc) for j in range(k_min + 1)]
    tail_min = sum(math.exp(lt) for lt in log_terms_min)
    p_two = min(1.0, 2.0 * tail_min)
    log_terms_gt = [_log_binom_pmf(j, n_disc) for j in range(a, n_disc + 1)]
    p_gt = sum(math.exp(lt) for lt in log_terms_gt)
    return {
        "n10": float(a),
        "n01": float(b),
        "n_discordant": float(n_disc),
        "p_two_sided": float(min(max(p_two, 0.0), 1.0)),
        "p_greater": float(min(max(p_gt, 0.0), 1.0)),
    }


def _check_move_correctness(
    pred_moves: np.ndarray,
    target_moves: np.ndarray,
    accepted_move_masks: np.ndarray | None = None,
) -> np.ndarray:
    """Check whether predicted moves are correct (supporting optional mate-equivalence masks)."""
    preds = np.asarray(pred_moves, dtype=np.int64).ravel()
    targets = np.asarray(target_moves, dtype=np.int64).ravel()
    if accepted_move_masks is None:
        return preds == targets
    acc_mask = np.asarray(accepted_move_masks, dtype=bool)
    return acc_mask[np.arange(preds.size), preds]


def identify_loop_reversals(
    bundle: TrajectoryBundle,
    target_moves: Sequence[int] | np.ndarray,
    *,
    eval_loop: int = 8,
    legal_masks: np.ndarray | torch.Tensor | None = None,
    accepted_move_masks: np.ndarray | torch.Tensor | None = None,
) -> dict[str, Any]:
    """Identify the exact loop-reversal cohort ``(a_1 != a_SF) & (a_R == a_SF)``."""
    r_eval = int(eval_loop)
    if r_eval < 2 or r_eval > bundle.max_loops:
        raise ValueError(f"eval_loop must be in [2, {bundle.max_loops}], got {r_eval}")

    targets = np.asarray(target_moves, dtype=np.int64).ravel()
    n = bundle.num_boards
    if targets.size != n:
        raise ValueError(f"target_moves length ({targets.size}) != bundle boards ({n})")

    masks_np = _normalize_legal_masks(legal_masks, n, bundle.vocab_size)
    acc_np = (
        accepted_move_masks.detach().cpu().numpy().astype(bool)
        if isinstance(accepted_move_masks, torch.Tensor)
        else (
            np.asarray(accepted_move_masks, dtype=bool) if accepted_move_masks is not None else None
        )
    )

    lg1 = _masked_logits_np(bundle.policy_logits[:, 0, :], masks_np)
    lgR = _masked_logits_np(bundle.policy_logits[:, r_eval - 1, :], masks_np)
    a1 = np.argmax(lg1, axis=-1)
    aR = np.argmax(lgR, axis=-1)

    c1 = _check_move_correctness(a1, targets, acc_np)
    cR = _check_move_correctness(aR, targets, acc_np)

    rev_idx = np.flatnonzero((~c1) & cR)
    anti_rev_idx = np.flatnonzero(c1 & (~cR))
    both_correct = np.flatnonzero(c1 & cR)
    both_wrong = np.flatnonzero((~c1) & (~cR))

    return {
        "n_total": n,
        "eval_loop": r_eval,
        "loop1_acc": float(np.mean(c1)),
        "eval_loop_acc": float(np.mean(cR)),
        "net_loop_gain": float(np.mean(cR) - np.mean(c1)),
        "reversal_indices": rev_idx,
        "anti_reversal_indices": anti_rev_idx,
        "n_reversals": int(rev_idx.size),
        "n_anti_reversals": int(anti_rev_idx.size),
        "n_both_correct": int(both_correct.size),
        "n_both_wrong": int(both_wrong.size),
        "reversal_rate": float(rev_idx.size / n),
        "anti_reversal_rate": float(anti_rev_idx.size / n),
        "pred_loop1": a1,
        "pred_eval_loop": aR,
    }


def _run_coda_batched(
    model: nn.Module,
    states_np: np.ndarray,
    *,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Execute ``model.forward_coda`` on ``(N, 64, d)`` states and return float64 policy logits."""
    target_device = torch.device(device)
    n = int(states_np.shape[0])
    chunks: list[np.ndarray] = []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                hb = torch.from_numpy(
                    np.ascontiguousarray(states_np[start:end], dtype=np.float32)
                ).to(device=target_device)
                out = model.forward_coda(hb)
                chunks.append(
                    out["policy_logits"].detach().to(device="cpu", dtype=torch.float64).numpy()
                )
    finally:
        if was_training:
            model.train()
    return np.concatenate(chunks, axis=0)


def _compute_patching_metrics(
    patched_logits: np.ndarray,
    *,
    legal_masks_rev: np.ndarray | None,
    a1_rev: np.ndarray,
    aR_rev: np.ndarray,
    p1_aR: np.ndarray,
    pR_aR: np.ndarray,
    margin_1: np.ndarray,
    margin_R: np.ndarray,
    direction: str,
) -> dict[str, Any]:
    """Compute per-board and aggregate Necessity or Sufficiency patching metrics."""
    masked = _masked_logits_np(patched_logits, legal_masks_rev)
    probs, _ = _masked_softmax_and_log_softmax(patched_logits, legal_masks_rev)
    n_rev = masked.shape[0]
    rows = np.arange(n_rev)

    pred = np.argmax(masked, axis=-1)
    p_aR = probs[rows, aR_rev]
    margin_patch = masked[rows, aR_rev] - masked[rows, a1_rev]
    margin_span = np.maximum(margin_R - margin_1, 1e-6)

    if direction == "necessity":
        disrupted = (pred != aR_rev).astype(np.int64)
        exact_blunder_rev = (pred == a1_rev).astype(np.int64)
        prob_drop = pR_aR - p_aR
        norm_margin = (margin_R - margin_patch) / margin_span
        return {
            "binary_event": disrupted,
            "necessity_drop_rate": float(np.mean(disrupted)),
            "exact_blunder_reversion_rate": float(np.mean(exact_blunder_rev)),
            "prob_drop_aR": float(np.mean(prob_drop)),
            "normalized_margin_disruption": float(np.mean(norm_margin)),
            "per_board_prob_effect": prob_drop,
            "per_board_margin_effect": norm_margin,
        }
    if direction == "sufficiency":
        recovered = (pred == aR_rev).astype(np.int64)
        flipped_from_blunder = (pred != a1_rev).astype(np.int64)
        prob_gain = p_aR - p1_aR
        norm_margin = (margin_patch - margin_1) / margin_span
        return {
            "binary_event": recovered,
            "sufficiency_recovery_rate": float(np.mean(recovered)),
            "flip_away_from_blunder_rate": float(np.mean(flipped_from_blunder)),
            "prob_gain_aR": float(np.mean(prob_gain)),
            "normalized_margin_recovery": float(np.mean(norm_margin)),
            "per_board_prob_effect": prob_gain,
            "per_board_margin_effect": norm_margin,
        }
    raise ValueError(f"Unsupported patching direction: {direction!r}")


def _posthoc_move_square_coverage(
    mask_k: np.ndarray,
    aR_rev: np.ndarray,
    a1_rev: np.ndarray,
) -> dict[str, float]:
    """Post-hoc mechanistic audit: how often unsupervised top-k hits a_R / a_1 move squares."""
    n_rev = mask_k.shape[0]
    rows = np.arange(n_rev)
    aR_from = np.array([int(MOVE_FROM_SQ[int(m)]) for m in aR_rev], dtype=np.int64)
    aR_to = np.array([int(MOVE_TO_SQ[int(m)]) for m in aR_rev], dtype=np.int64)
    a1_from = np.array([int(MOVE_FROM_SQ[int(m)]) for m in a1_rev], dtype=np.int64)
    a1_to = np.array([int(MOVE_TO_SQ[int(m)]) for m in a1_rev], dtype=np.int64)

    hit_aR_from = mask_k[rows, aR_from]
    hit_aR_to = mask_k[rows, aR_to]
    hit_a1_from = mask_k[rows, a1_from]
    hit_a1_to = mask_k[rows, a1_to]

    k = float(np.mean(np.sum(mask_k, axis=-1)))
    chance_single = k / 64.0
    chance_any2 = 1.0 - ((64.0 - k) / 64.0) * (max(63.0 - k, 0.0) / 63.0)
    return {
        "aR_from_hit_rate": float(np.mean(hit_aR_from)),
        "aR_to_hit_rate": float(np.mean(hit_aR_to)),
        "aR_any_sq_hit_rate": float(np.mean(hit_aR_from | hit_aR_to)),
        "aR_both_sq_hit_rate": float(np.mean(hit_aR_from & hit_aR_to)),
        "a1_any_sq_hit_rate": float(np.mean(hit_a1_from | hit_a1_to)),
        "random_chance_single_sq": float(chance_single),
        "random_chance_any2_sq": float(chance_any2),
    }


@dataclass
class ReversalFaithfulnessResult:
    """Complete 11B causal loop-reversal patching result."""

    cohort: dict[str, Any]
    salience_mode: str
    identity_and_ceiling_checks: dict[str, Any]
    by_k: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return sanitize_for_json(
            {
                "cohort": self.cohort,
                "salience_mode": self.salience_mode,
                "identity_and_ceiling_checks": self.identity_and_ceiling_checks,
                "by_k": self.by_k,
            }
        )


def evaluate_loop_reversal_faithfulness(
    model: nn.Module,
    bundle: TrajectoryBundle,
    target_moves: Sequence[int] | np.ndarray,
    *,
    eval_loop: int = 8,
    legal_masks: np.ndarray | torch.Tensor | None = None,
    accepted_move_masks: np.ndarray | torch.Tensor | None = None,
    k_values: Sequence[int] = (1, 2, 4, 8),
    random_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    salience_mode: str = "net_1_to_R",
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> ReversalFaithfulnessResult:
    """Evaluate Necessity & Sufficiency of unsupervised PV-square deltas on loop reversals.

    Patches strictly at the core-to-coda boundary (``h_R`` vs ``h_1`` passed
    through full non-linear ``model.forward_coda``) using purely unsupervised
    per-square displacement rankings.
    """
    r_eval = int(eval_loop)
    if 1 not in bundle.states or r_eval not in bundle.states:
        raise ValueError(
            f"bundle.states must contain loops 1 and {r_eval}; available: {sorted(bundle.states)}"
        )
    if salience_mode not in {"net_1_to_R", "cumulative_step_delta"}:
        raise ValueError(
            f"salience_mode must be 'net_1_to_R' or 'cumulative_step_delta', got {salience_mode!r}"
        )

    cohort_info = identify_loop_reversals(
        bundle,
        target_moves,
        eval_loop=r_eval,
        legal_masks=legal_masks,
        accepted_move_masks=accepted_move_masks,
    )
    rev_idx = cohort_info["reversal_indices"]
    cohort_summary = {
        k: v
        for k, v in cohort_info.items()
        if k not in {"reversal_indices", "anti_reversal_indices", "pred_loop1", "pred_eval_loop"}
    }
    if rev_idx.size == 0:
        return ReversalFaithfulnessResult(
            cohort=cohort_summary,
            salience_mode=salience_mode,
            identity_and_ceiling_checks={"skipped": True, "reason": "zero_reversals"},
            by_k={},
        )

    masks_all = _normalize_legal_masks(legal_masks, bundle.num_boards, bundle.vocab_size)
    masks_rev = masks_all[rev_idx] if masks_all is not None else None

    h1_rev = np.ascontiguousarray(bundle.states[1][rev_idx], dtype=np.float32)
    hR_rev = np.ascontiguousarray(bundle.states[r_eval][rev_idx], dtype=np.float32)
    a1_rev = cohort_info["pred_loop1"][rev_idx]
    aR_rev = cohort_info["pred_eval_loop"][rev_idx]

    # Native logits at loop 1 and eval_loop
    lg1_native = bundle.policy_logits[rev_idx, 0, :].astype(np.float64)
    lgR_native = bundle.policy_logits[rev_idx, r_eval - 1, :].astype(np.float64)
    lg1_masked = _masked_logits_np(lg1_native, masks_rev)
    lgR_masked = _masked_logits_np(lgR_native, masks_rev)
    p1_probs, _ = _masked_softmax_and_log_softmax(lg1_native, masks_rev)
    pR_probs, _ = _masked_softmax_and_log_softmax(lgR_native, masks_rev)

    rows = np.arange(rev_idx.size)
    p1_aR = p1_probs[rows, aR_rev]
    pR_aR = pR_probs[rows, aR_rev]
    margin_1 = lg1_masked[rows, aR_rev] - lg1_masked[rows, a1_rev]
    margin_R = lgR_masked[rows, aR_rev] - lgR_masked[rows, a1_rev]

    # Exact k=0 identity and k=64 full-swap ceiling checks via forward_coda
    lgR_coda = _run_coda_batched(model, hR_rev, batch_size=batch_size, device=device)
    lg1_coda = _run_coda_batched(model, h1_rev, batch_size=batch_size, device=device)
    k0_nec = _compute_patching_metrics(
        lgR_coda,
        legal_masks_rev=masks_rev,
        a1_rev=a1_rev,
        aR_rev=aR_rev,
        p1_aR=p1_aR,
        pR_aR=pR_aR,
        margin_1=margin_1,
        margin_R=margin_R,
        direction="necessity",
    )
    k0_suf = _compute_patching_metrics(
        lg1_coda,
        legal_masks_rev=masks_rev,
        a1_rev=a1_rev,
        aR_rev=aR_rev,
        p1_aR=p1_aR,
        pR_aR=pR_aR,
        margin_1=margin_1,
        margin_R=margin_R,
        direction="sufficiency",
    )
    k64_nec = _compute_patching_metrics(
        lg1_coda,
        legal_masks_rev=masks_rev,
        a1_rev=a1_rev,
        aR_rev=aR_rev,
        p1_aR=p1_aR,
        pR_aR=pR_aR,
        margin_1=margin_1,
        margin_R=margin_R,
        direction="necessity",
    )
    k64_suf = _compute_patching_metrics(
        lgR_coda,
        legal_masks_rev=masks_rev,
        a1_rev=a1_rev,
        aR_rev=aR_rev,
        p1_aR=p1_aR,
        pR_aR=pR_aR,
        margin_1=margin_1,
        margin_R=margin_R,
        direction="sufficiency",
    )
    identity_checks = {
        "k0_nec_max_abs_logit_diff": float(np.max(np.abs(lgR_coda - lgR_native))),
        "k0_suf_max_abs_logit_diff": float(np.max(np.abs(lg1_coda - lg1_native))),
        "k0_necessity_drop_rate": k0_nec["necessity_drop_rate"],
        "k0_sufficiency_recovery_rate": k0_suf["sufficiency_recovery_rate"],
        "k64_necessity_drop_rate": k64_nec["necessity_drop_rate"],
        "k64_exact_blunder_reversion_rate": k64_nec["exact_blunder_reversion_rate"],
        "k64_sufficiency_recovery_rate": k64_suf["sufficiency_recovery_rate"],
    }

    # Strictly unsupervised per-square salience ranking on reversal cohort
    if salience_mode == "net_1_to_R":
        salience_scores = np.linalg.norm(
            hR_rev.astype(np.float64) - h1_rev.astype(np.float64), axis=-1
        )
    else:
        if r_eval not in bundle.per_square_cum_delta_by_loop:
            raise ValueError(f"per_square_cum_delta_by_loop missing eval_loop={r_eval}")
        salience_scores = bundle.per_square_cum_delta_by_loop[r_eval][rev_idx].astype(np.float64)

    def _eval_mask(mask_bool: np.ndarray, direction: str) -> dict[str, Any]:
        if direction == "necessity":
            patched = blend_square_states(hR_rev, h1_rev, mask_bool)
        else:
            patched = blend_square_states(h1_rev, hR_rev, mask_bool)
        lg = _run_coda_batched(model, patched, batch_size=batch_size, device=device)
        return _compute_patching_metrics(
            lg,
            legal_masks_rev=masks_rev,
            a1_rev=a1_rev,
            aR_rev=aR_rev,
            p1_aR=p1_aR,
            pR_aR=pR_aR,
            margin_1=margin_1,
            margin_R=margin_R,
            direction=direction,
        )

    def _strip_arrays(d: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in d.items()
            if k not in {"binary_event", "per_board_prob_effect", "per_board_margin_effect"}
        }

    by_k: dict[str, dict[str, Any]] = {}
    for k_raw in k_values:
        k = int(k_raw)
        _, top_mask = select_topk_squares(salience_scores, k=k, largest=True)
        _, bot_mask = select_topk_squares(salience_scores, k=k, largest=False)

        k_entry: dict[str, Any] = {
            "k": k,
            "board_fraction": float(k / 64.0),
            "posthoc_move_square_coverage": _posthoc_move_square_coverage(top_mask, aR_rev, a1_rev),
        }

        for direction in ("necessity", "sufficiency"):
            top_res = _eval_mask(top_mask, direction)
            bot_res = _eval_mask(bot_mask, direction)
            rand_runs = [
                _eval_mask(
                    sample_random_square_masks(rev_idx.size, k=k, num_squares=64, seed=int(s)),
                    direction,
                )
                for s in random_seeds
            ]

            rand_bin_mat = np.stack([r["binary_event"] for r in rand_runs], axis=0)  # (M, n_rev)
            rand_prob_mat = np.stack([r["per_board_prob_effect"] for r in rand_runs], axis=0)
            rand_margin_mat = np.stack([r["per_board_margin_effect"] for r in rand_runs], axis=0)

            top_bin = top_res["binary_event"]
            bot_bin = bot_res["binary_event"]

            # Pooled McNemar across all M seeds + per-seed worst/median p-values
            n10_pooled = int(np.sum((top_bin[None, :] == 1) & (rand_bin_mat == 0)))
            n01_pooled = int(np.sum((top_bin[None, :] == 0) & (rand_bin_mat == 1)))
            mcnemar_pooled = exact_mcnemar_pvalue(n10_pooled, n01_pooled)

            # Per-board majority-vote Random-k McNemar (strictly N = n_rev independent boards!)
            rand_majority = (np.mean(rand_bin_mat, axis=0) >= 0.5).astype(np.int64)
            n10_maj = int(np.sum((top_bin == 1) & (rand_majority == 0)))
            n01_maj = int(np.sum((top_bin == 0) & (rand_majority == 1)))
            mcnemar_majority = exact_mcnemar_pvalue(n10_maj, n01_maj)

            # Per-seed McNemar summary
            per_seed_p = []
            for m_idx in range(len(random_seeds)):
                rb = rand_bin_mat[m_idx]
                mc = exact_mcnemar_pvalue(
                    int(np.sum((top_bin == 1) & (rb == 0))),
                    int(np.sum((top_bin == 0) & (rb == 1))),
                )
                per_seed_p.append(mc["p_greater"])

            # Top-k vs Bottom-k exact McNemar
            n10_bot = int(np.sum((top_bin == 1) & (bot_bin == 0)))
            n01_bot = int(np.sum((top_bin == 0) & (bot_bin == 1)))
            mcnemar_vs_bot = exact_mcnemar_pvalue(n10_bot, n01_bot)

            # Mann-Whitney U on per-board continuous probability & normalized margin effects
            rand_prob_mean_per_board = np.mean(rand_prob_mat, axis=0)
            rand_margin_mean_per_board = np.mean(rand_margin_mat, axis=0)
            u_prob, p_prob = mann_whitney_u(
                top_res["per_board_prob_effect"],
                rand_prob_mean_per_board,
                alternative="greater",
            )
            u_margin, p_margin = mann_whitney_u(
                top_res["per_board_margin_effect"],
                rand_margin_mean_per_board,
                alternative="greater",
            )

            rate_key = (
                "necessity_drop_rate" if direction == "necessity" else "sufficiency_recovery_rate"
            )
            sec_key = (
                "exact_blunder_reversion_rate"
                if direction == "necessity"
                else "flip_away_from_blunder_rate"
            )
            prob_key = "prob_drop_aR" if direction == "necessity" else "prob_gain_aR"
            margin_key = (
                "normalized_margin_disruption"
                if direction == "necessity"
                else "normalized_margin_recovery"
            )

            rand_rates = [r[rate_key] for r in rand_runs]
            rand_mean_rate = float(np.mean(rand_rates))
            top_rate = float(top_res[rate_key])
            ratio_vs_rand = float(top_rate / rand_mean_rate) if rand_mean_rate > 1e-12 else None

            k_entry[direction] = {
                "top_k": _strip_arrays(top_res),
                "bottom_k": _strip_arrays(bot_res),
                "random_k": {
                    "n_seeds": len(random_seeds),
                    f"{rate_key}_mean": rand_mean_rate,
                    f"{rate_key}_std": float(np.std(rand_rates)),
                    f"{sec_key}_mean": float(np.mean([r[sec_key] for r in rand_runs])),
                    f"{prob_key}_mean": float(np.mean([r[prob_key] for r in rand_runs])),
                    f"{margin_key}_mean": float(np.mean([r[margin_key] for r in rand_runs])),
                },
                "top_vs_random_ratio": ratio_vs_rand,
                "top_minus_random_rate": float(top_rate - rand_mean_rate),
                "mcnemar_top_vs_random_majority": mcnemar_majority,
                "mcnemar_top_vs_random_pooled": mcnemar_pooled,
                "mcnemar_top_vs_random_per_seed_median_p_greater": float(np.median(per_seed_p)),
                "mcnemar_top_vs_random_per_seed_max_p_greater": float(np.max(per_seed_p)),
                "mcnemar_top_vs_bottom": mcnemar_vs_bot,
                "mann_whitney_prob_u": float(u_prob),
                "mann_whitney_prob_p_greater": float(p_prob),
                "mann_whitney_margin_u": float(u_margin),
                "mann_whitney_margin_p_greater": float(p_margin),
            }

        by_k[str(k)] = k_entry

    return ReversalFaithfulnessResult(
        cohort=cohort_summary,
        salience_mode=salience_mode,
        identity_and_ceiling_checks=identity_checks,
        by_k=by_k,
    )


# ---------------------------------------------------------------------------
# 3. Sub-Experiment 11C: Adaptive Early-Exit Pareto Frontier
# ---------------------------------------------------------------------------


def estimate_early_exit_flops(
    config: ChessTransformerConfig,
    exit_loops: Sequence[int] | np.ndarray,
    *,
    check_coda_each_loop: bool,
) -> dict[str, float]:
    """Compute exact per-position inference FLOPs accounting honestly for coda calls.

    Uses the exact canonical formula from ``estimate_flops_per_pos(..., training=False)``:
    - ``check_coda_each_loop=False`` (Fixed-R, Ouro halting gate, State-Delta):
      ``F_i = F_prelude + r_i * F_core + 1 * F_coda``
    - ``check_coda_each_loop=True`` (Policy KL, Policy Entropy):
      ``F_i = F_prelude + r_i * (F_core + F_coda)``
    """
    r_arr = np.asarray(exit_loops, dtype=np.float64).ravel()
    if r_arr.size == 0 or np.any(r_arr < 1.0):
        raise ValueError("exit_loops must be non-empty with values >= 1")

    d = config.d_model
    block_params = float(4 * d * d + 3 * d * config.d_ff)
    per_layer_flops = 2.0 * block_params * float(config.seq_len) * 1.09

    f_prelude = float(config.n_prelude) * per_layer_flops
    f_core_step = float(config.n_core) * per_layer_flops
    f_coda = float(config.n_coda) * per_layer_flops

    if check_coda_each_loop:
        coda_calls = r_arr
        flops_per_board = f_prelude + r_arr * (f_core_step + f_coda)
    else:
        coda_calls = np.ones_like(r_arr)
        flops_per_board = f_prelude + r_arr * f_core_step + f_coda

    mean_flops = float(np.mean(flops_per_board))
    return {
        "mean_flops": mean_flops,
        "mean_gflops": mean_flops / 1e9,
        "coda_calls_per_pos": float(np.mean(coda_calls)),
    }


def _precompute_early_exit_arrays(
    bundle: TrajectoryBundle,
    target_moves: np.ndarray,
    legal_masks: np.ndarray | None,
    accepted_move_masks: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Precompute per-loop probabilities, entropies, sequential KLs, correctness, and NLL."""
    n = bundle.num_boards
    r_max = bundle.max_loops
    probs, log_probs = _masked_softmax_and_log_softmax(bundle.policy_logits, legal_masks)

    entropies = np.maximum(
        -np.sum(np.where(probs > 1e-30, probs * log_probs, 0.0), axis=-1),
        0.0,
    )  # (N, R_max)

    seq_kl = np.full((n, r_max), np.inf, dtype=np.float64)
    for r in range(1, r_max):
        seq_kl[:, r] = _kl_divergence_rows(
            probs[:, r, :], log_probs[:, r, :], log_probs[:, r - 1, :]
        )

    top1_moves = np.argmax(probs, axis=-1)  # (N, R_max)
    correct_top1 = np.zeros((n, r_max), dtype=np.bool_)
    for r in range(r_max):
        correct_top1[:, r] = _check_move_correctness(
            top1_moves[:, r], target_moves, accepted_move_masks
        )

    k_top5 = min(5, bundle.vocab_size)
    top5_idx = np.argpartition(probs, -k_top5, axis=-1)[:, :, -k_top5:]  # (N, R_max, k5)
    correct_top5 = np.any(top5_idx == target_moves[:, None, None], axis=-1)
    if accepted_move_masks is not None:
        correct_top5 = correct_top5 | correct_top1

    rows = np.arange(n)
    nll = np.zeros((n, r_max), dtype=np.float64)
    for r in range(r_max):
        nll[:, r] = -log_probs[rows, r, target_moves]

    cum_halt = (
        np.cumsum(
            np.maximum(bundle.halt_probs.astype(np.float64), 0.0)
            / np.maximum(
                np.sum(
                    np.maximum(bundle.halt_probs.astype(np.float64), 0.0), axis=-1, keepdims=True
                ),
                1e-12,
            ),
            axis=-1,
        )
        if bundle.halt_probs is not None
        else None
    )

    return {
        "entropies": entropies,
        "seq_kl": seq_kl,
        "correct_top1": correct_top1,
        "correct_top5": correct_top5,
        "nll": nll,
        "cum_halt": cum_halt,
    }


def simulate_early_exit(
    bundle: TrajectoryBundle,
    target_moves: Sequence[int] | np.ndarray,
    *,
    config: ChessTransformerConfig,
    policy_name: str,
    threshold: float | int | None = None,
    legal_masks: np.ndarray | torch.Tensor | None = None,
    accepted_move_masks: np.ndarray | torch.Tensor | None = None,
    difficulty_scores: Sequence[float] | np.ndarray | None = None,
    precomputed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate a single early-exit policy & threshold on a pre-extracted trajectory bundle."""
    targets = np.asarray(target_moves, dtype=np.int64).ravel()
    n = bundle.num_boards
    r_max = bundle.max_loops
    if precomputed is None:
        masks_np = _normalize_legal_masks(legal_masks, n, bundle.vocab_size)
        acc_np = (
            accepted_move_masks.detach().cpu().numpy().astype(bool)
            if isinstance(accepted_move_masks, torch.Tensor)
            else (
                np.asarray(accepted_move_masks, dtype=bool)
                if accepted_move_masks is not None
                else None
            )
        )
        precomputed = _precompute_early_exit_arrays(bundle, targets, masks_np, acc_np)

    check_coda_each = False
    if policy_name == "fixed":
        assert threshold is not None
        r_fixed = int(threshold)
        if r_fixed < 1 or r_fixed > r_max:
            raise ValueError(f"fixed loop {r_fixed} outside [1, {r_max}]")
        exit_loops = np.full(n, r_fixed, dtype=np.int64)
    elif policy_name == "ouro_cdf":
        if precomputed["cum_halt"] is None:
            raise ValueError("ouro_cdf policy requires bundle.halt_probs")
        assert threshold is not None
        tau = float(threshold)
        if tau >= 1.0 - 1e-12:
            exit_loops = np.full(n, r_max, dtype=np.int64)
        else:
            hit = precomputed["cum_halt"] >= tau
            has_hit = np.any(hit, axis=-1)
            first = np.argmax(hit, axis=-1) + 1
            exit_loops = np.where(has_hit, first, r_max).astype(np.int64)
    elif policy_name == "policy_kl":
        assert threshold is not None
        eps_thr = float(threshold)
        check_coda_each = True
        hit = precomputed["seq_kl"] < eps_thr
        hit[:, 0] = False
        has_hit = np.any(hit, axis=-1)
        first = np.argmax(hit, axis=-1) + 1
        exit_loops = np.where(has_hit, first, r_max).astype(np.int64)
    elif policy_name == "policy_entropy":
        assert threshold is not None
        eta_thr = float(threshold)
        check_coda_each = True
        hit = precomputed["entropies"] < eta_thr
        has_hit = np.any(hit, axis=-1)
        first = np.argmax(hit, axis=-1) + 1
        exit_loops = np.where(has_hit, first, r_max).astype(np.int64)
    elif policy_name == "state_rel_delta":
        assert threshold is not None
        delta_thr = float(threshold)
        rel_d = bundle.rel_step_deltas.astype(np.float64)
        hit = rel_d < delta_thr
        hit[:, 0] = False
        has_hit = np.any(hit, axis=-1)
        first = np.argmax(hit, axis=-1) + 1
        exit_loops = np.where(has_hit, first, r_max).astype(np.int64)
    elif policy_name == "oracle":
        corr = precomputed["correct_top1"]
        has_hit = np.any(corr, axis=-1)
        first = np.argmax(corr, axis=-1) + 1
        exit_loops = np.where(has_hit, first, 1).astype(np.int64)
    else:
        raise ValueError(f"Unsupported early-exit policy: {policy_name!r}")

    rows = np.arange(n)
    idx0 = exit_loops - 1
    top1_acc = float(np.mean(precomputed["correct_top1"][rows, idx0]))
    top5_acc = float(np.mean(precomputed["correct_top5"][rows, idx0]))
    policy_nll = float(np.mean(precomputed["nll"][rows, idx0]))
    flops = estimate_early_exit_flops(config, exit_loops, check_coda_each_loop=check_coda_each)

    hist = {str(r): int(np.sum(exit_loops == r)) for r in range(1, r_max + 1)}
    result: dict[str, Any] = {
        "policy": policy_name,
        "threshold": float(threshold) if threshold is not None else None,
        "avg_loops": float(np.mean(exit_loops)),
        "std_loops": float(np.std(exit_loops)),
        "median_loops": float(np.median(exit_loops)),
        "min_loops": int(np.min(exit_loops)),
        "max_loops": int(np.max(exit_loops)),
        "mean_flops": flops["mean_flops"],
        "mean_gflops": flops["mean_gflops"],
        "coda_calls_per_pos": flops["coda_calls_per_pos"],
        "check_coda_each_loop": check_coda_each,
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,
        "policy_nll": policy_nll,
        "exit_loop_histogram": hist,
    }

    if difficulty_scores is not None:
        rho, p_rho = spearman_rank_correlation(exit_loops.astype(np.float64), difficulty_scores)
        result["difficulty_spearman_rho"] = float(rho)
        result["difficulty_spearman_p"] = float(p_rho)

    return result


def extract_pareto_frontier(
    points: Sequence[dict[str, Any]],
    *,
    x_key: str = "avg_loops",
    y_key: str = "top1_acc",
) -> list[dict[str, Any]]:
    """Extract exact non-dominated Pareto front (minimize ``x_key``, maximize ``y_key``)."""
    ordered = sorted(
        points,
        key=lambda p: (float(p[x_key]), -float(p[y_key])),
    )
    front: list[dict[str, Any]] = []
    best_y = -float("inf")
    for pt in ordered:
        y = float(pt[y_key])
        if y > best_y + 1e-12:
            front.append(pt)
            best_y = y
    return front


def _min_x_for_target_y(
    front: Sequence[dict[str, Any]],
    target_y: float,
    *,
    x_key: str,
    y_key: str = "top1_acc",
) -> float | None:
    """Linearly interpolate minimum ``x`` achieving ``target_y`` along a monotone Pareto front."""
    if not front:
        return None
    if float(front[0][y_key]) >= target_y - 1e-12:
        return float(front[0][x_key])
    for i in range(1, len(front)):
        y0 = float(front[i - 1][y_key])
        y1 = float(front[i][y_key])
        if y1 >= target_y - 1e-12:
            x0 = float(front[i - 1][x_key])
            x1 = float(front[i][x_key])
            if abs(y1 - y0) <= 1e-12:
                return x0
            t = (target_y - y0) / (y1 - y0)
            return float(x0 + np.clip(t, 0.0, 1.0) * (x1 - x0))
    return None


def _interp_y_at_x(
    front: Sequence[dict[str, Any]],
    x_query: float,
    *,
    x_key: str,
    y_key: str = "top1_acc",
) -> float | None:
    """Piecewise-linear upper envelope ``y(x)`` along a monotone Pareto front."""
    if not front:
        return None
    xs = [float(p[x_key]) for p in front]
    ys = [float(p[y_key]) for p in front]
    if x_query < xs[0] - 1e-12:
        return None
    if x_query >= xs[-1]:
        return ys[-1]
    for i in range(1, len(xs)):
        if xs[i] >= x_query:
            if abs(xs[i] - xs[i - 1]) <= 1e-12:
                return ys[i]
            t = (x_query - xs[i - 1]) / (xs[i] - xs[i - 1])
            return float(ys[i - 1] + t * (ys[i] - ys[i - 1]))
    return ys[-1]  # pragma: no cover


def _normalized_auc_over_range(
    front: Sequence[dict[str, Any]],
    x_min: float,
    x_max: float,
    *,
    x_key: str,
    y_key: str = "top1_acc",
    n_grid: int = 200,
) -> float | None:
    """Compute normalized area under monotone Pareto envelope over ``[x_min, x_max]``."""
    if not front or x_max <= x_min:
        return None
    xs = np.linspace(x_min, x_max, n_grid)
    ys: list[float] = []
    for xq in xs:
        val = _interp_y_at_x(front, float(xq), x_key=x_key, y_key=y_key)
        if val is None:
            return None
        ys.append(val)
    ys_arr = np.asarray(ys, dtype=np.float64)
    area = float(np.sum(np.diff(xs) * 0.5 * (ys_arr[:-1] + ys_arr[1:])))
    return float(area / (x_max - x_min))


def compute_iso_accuracy_savings(
    method_points: Sequence[dict[str, Any]],
    fixed_points: Sequence[dict[str, Any]],
    *,
    peak_fixed_acc: float,
    accuracy_fracs: Sequence[float] = (0.95, 0.98, 0.99, 1.0),
    x_key: str = "avg_loops",
) -> dict[str, dict[str, Any]]:
    """Compute compute savings (``avg_loops`` or ``mean_gflops``) at iso-accuracy targets."""
    m_front = extract_pareto_frontier(method_points, x_key=x_key, y_key="top1_acc")
    f_front = extract_pareto_frontier(fixed_points, x_key=x_key, y_key="top1_acc")
    out: dict[str, dict[str, Any]] = {}
    for frac in accuracy_fracs:
        target = float(frac) * float(peak_fixed_acc)
        x_m = _min_x_for_target_y(m_front, target, x_key=x_key)
        x_f = _min_x_for_target_y(f_front, target, x_key=x_key)
        savings_pct: float | None = None
        if x_m is not None and x_f is not None and x_f > 1e-12:
            savings_pct = float(100.0 * (x_f - x_m) / x_f)
        out[f"{int(round(frac * 100))}pct_peak"] = {
            "target_acc": target,
            f"method_{x_key}": x_m,
            f"fixed_{x_key}": x_f,
            "pct_savings": savings_pct,
        }
    return out


@dataclass
class EarlyExitParetoResult:
    """Complete 11C Adaptive Early-Exit Pareto frontier result."""

    fixed_points: list[dict[str, Any]]
    oracle_point: dict[str, Any]
    policy_sweeps: dict[str, list[dict[str, Any]]]
    pareto_by_loops: dict[str, list[dict[str, Any]]]
    pareto_by_gflops: dict[str, list[dict[str, Any]]]
    iso_accuracy_savings_loops: dict[str, dict[str, Any]]
    iso_accuracy_savings_gflops: dict[str, dict[str, Any]]
    iso_compute_gains_loops: dict[str, dict[str, Any]]
    iso_compute_gains_gflops: dict[str, dict[str, Any]]
    norm_auc_loops_1_to_8: dict[str, float | None]
    norm_auc_loops_2_to_8: dict[str, float | None]
    norm_auc_gflops_1_to_8: dict[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        return sanitize_for_json(
            {
                "fixed_points": self.fixed_points,
                "oracle_point": self.oracle_point,
                "policy_sweeps": self.policy_sweeps,
                "pareto_by_loops": self.pareto_by_loops,
                "pareto_by_gflops": self.pareto_by_gflops,
                "iso_accuracy_savings_loops": self.iso_accuracy_savings_loops,
                "iso_accuracy_savings_gflops": self.iso_accuracy_savings_gflops,
                "iso_compute_gains_loops": self.iso_compute_gains_loops,
                "iso_compute_gains_gflops": self.iso_compute_gains_gflops,
                "norm_auc_loops_1_to_8": self.norm_auc_loops_1_to_8,
                "norm_auc_loops_2_to_8": self.norm_auc_loops_2_to_8,
                "norm_auc_gflops_1_to_8": self.norm_auc_gflops_1_to_8,
            }
        )


def evaluate_adaptive_early_exit_pareto(
    bundle: TrajectoryBundle,
    target_moves: Sequence[int] | np.ndarray,
    *,
    config: ChessTransformerConfig,
    legal_masks: np.ndarray | torch.Tensor | None = None,
    accepted_move_masks: np.ndarray | torch.Tensor | None = None,
    difficulty_scores: Sequence[float] | np.ndarray | None = None,
    fixed_loops: Sequence[int] | None = None,
    ouro_tau_grid: Sequence[float] = DEFAULT_OURO_TAU_GRID,
    kl_eps_grid: Sequence[float] = DEFAULT_KL_EPS_GRID,
    entropy_eta_grid: Sequence[float] = DEFAULT_ENTROPY_ETA_GRID,
    n_state_delta_quantiles: int = 15,
) -> EarlyExitParetoResult:
    """Evaluate all adaptive early-exit rules vs. fixed-R & Oracle on loops and honest GFLOPs.

    When ``fixed_loops`` is ``None`` (default), evaluates the complete integer
    fixed-depth baseline grid ``1..bundle.max_loops`` so no intermediate integer
    depth (such as ``R=5`` or ``R=7``) is omitted from the Pareto baseline.
    """
    targets = np.asarray(target_moves, dtype=np.int64).ravel()
    n = bundle.num_boards
    r_max = bundle.max_loops
    masks_np = _normalize_legal_masks(legal_masks, n, bundle.vocab_size)
    acc_np = (
        accepted_move_masks.detach().cpu().numpy().astype(bool)
        if isinstance(accepted_move_masks, torch.Tensor)
        else (
            np.asarray(accepted_move_masks, dtype=bool) if accepted_move_masks is not None else None
        )
    )
    pre = _precompute_early_exit_arrays(bundle, targets, masks_np, acc_np)

    if fixed_loops is None:
        valid_fixed = list(range(1, r_max + 1))
    else:
        valid_fixed = sorted({int(r) for r in fixed_loops if 1 <= int(r) <= r_max})
        if not valid_fixed:
            valid_fixed = list(range(1, r_max + 1))

    fixed_points = [
        simulate_early_exit(
            bundle,
            targets,
            config=config,
            policy_name="fixed",
            threshold=r,
            difficulty_scores=difficulty_scores,
            precomputed=pre,
        )
        for r in valid_fixed
    ]
    oracle_point = simulate_early_exit(
        bundle,
        targets,
        config=config,
        policy_name="oracle",
        threshold=None,
        difficulty_scores=difficulty_scores,
        precomputed=pre,
    )

    sweeps: dict[str, list[dict[str, Any]]] = {}

    if bundle.halt_probs is not None:
        sweeps["ouro_cdf"] = [
            simulate_early_exit(
                bundle,
                targets,
                config=config,
                policy_name="ouro_cdf",
                threshold=tau,
                difficulty_scores=difficulty_scores,
                precomputed=pre,
            )
            for tau in ouro_tau_grid
        ]

    sweeps["policy_kl"] = [
        simulate_early_exit(
            bundle,
            targets,
            config=config,
            policy_name="policy_kl",
            threshold=eps_val,
            difficulty_scores=difficulty_scores,
            precomputed=pre,
        )
        for eps_val in kl_eps_grid
    ]
    sweeps["policy_entropy"] = [
        simulate_early_exit(
            bundle,
            targets,
            config=config,
            policy_name="policy_entropy",
            threshold=eta_val,
            difficulty_scores=difficulty_scores,
            precomputed=pre,
        )
        for eta_val in entropy_eta_grid
    ]

    # Strictly unsupervised empirical quantiles of relative step deltas (zero labels!)
    if r_max >= 2:
        rel_sub = bundle.rel_step_deltas[:, 1:].astype(np.float64).ravel()
        qs = np.linspace(0.05, 0.95, max(2, int(n_state_delta_quantiles)))
        delta_grid = (
            [0.0] + [float(v) for v in np.quantile(rel_sub, qs)] + [float(np.max(rel_sub) + 1.0)]
        )
    else:
        delta_grid = [0.0, 1.0]
    sweeps["state_rel_delta"] = [
        simulate_early_exit(
            bundle,
            targets,
            config=config,
            policy_name="state_rel_delta",
            threshold=d_val,
            difficulty_scores=difficulty_scores,
            precomputed=pre,
        )
        for d_val in delta_grid
    ]

    # Peak fixed-R accuracy up to R=8 (or max fixed if < 8)
    peak_candidates = [p["top1_acc"] for p in fixed_points if p["avg_loops"] <= 8.0]
    peak_fixed_acc = (
        float(max(peak_candidates))
        if peak_candidates
        else float(max(p["top1_acc"] for p in fixed_points))
    )

    pareto_loops: dict[str, list[dict[str, Any]]] = {
        "fixed": extract_pareto_frontier(fixed_points, x_key="avg_loops")
    }
    pareto_gflops: dict[str, list[dict[str, Any]]] = {
        "fixed": extract_pareto_frontier(fixed_points, x_key="mean_gflops")
    }
    iso_sav_loops: dict[str, dict[str, Any]] = {}
    iso_sav_gflops: dict[str, dict[str, Any]] = {}
    iso_gain_loops: dict[str, dict[str, Any]] = {}
    iso_gain_gflops: dict[str, dict[str, Any]] = {}
    auc_loops_1_8: dict[str, float | None] = {}
    auc_loops_2_8: dict[str, float | None] = {}
    auc_gflops: dict[str, float | None] = {}

    r_auc_hi = float(min(8, r_max))
    gf_lo = float(fixed_points[0]["mean_gflops"])
    fixed_at_hi = [p for p in fixed_points if p["avg_loops"] <= r_auc_hi]
    gf_hi = (
        float(fixed_at_hi[-1]["mean_gflops"])
        if fixed_at_hi
        else float(fixed_points[-1]["mean_gflops"])
    )

    auc_loops_1_8["fixed"] = _normalized_auc_over_range(
        pareto_loops["fixed"], 1.0, r_auc_hi, x_key="avg_loops"
    )
    auc_loops_2_8["fixed"] = _normalized_auc_over_range(
        pareto_loops["fixed"], 2.0, r_auc_hi, x_key="avg_loops"
    )
    auc_gflops["fixed"] = _normalized_auc_over_range(
        pareto_gflops["fixed"], gf_lo, gf_hi, x_key="mean_gflops"
    )

    loop_targets = [x for x in (2.0, 3.0, 4.0, 5.0, 6.0, 7.0) if x <= float(r_max)]
    gflop_targets = [
        (int(round(p["avg_loops"])), float(p["mean_gflops"]))
        for p in fixed_points
        if p["avg_loops"] in {2.0, 3.0, 4.0, 5.0, 6.0, 7.0}
    ]

    for name, pts in sweeps.items():
        pf_l = extract_pareto_frontier(pts, x_key="avg_loops")
        pf_g = extract_pareto_frontier(pts, x_key="mean_gflops")
        pareto_loops[name] = pf_l
        pareto_gflops[name] = pf_g

        iso_sav_loops[name] = compute_iso_accuracy_savings(
            pts, fixed_points, peak_fixed_acc=peak_fixed_acc, x_key="avg_loops"
        )
        iso_sav_gflops[name] = compute_iso_accuracy_savings(
            pts, fixed_points, peak_fixed_acc=peak_fixed_acc, x_key="mean_gflops"
        )

        gains_l: dict[str, Any] = {}
        for xq in loop_targets:
            ym = _interp_y_at_x(pf_l, xq, x_key="avg_loops")
            yf = _interp_y_at_x(pareto_loops["fixed"], xq, x_key="avg_loops")
            gains_l[f"loops_{xq:.1f}"] = {
                "method_acc": ym,
                "fixed_acc": yf,
                "delta_acc_pp": (
                    (100.0 * (ym - yf)) if (ym is not None and yf is not None) else None
                ),
            }
        iso_gain_loops[name] = gains_l

        gains_g: dict[str, Any] = {}
        for r_match, gq in gflop_targets:
            ym = _interp_y_at_x(pf_g, gq, x_key="mean_gflops")
            yf = _interp_y_at_x(pareto_gflops["fixed"], gq, x_key="mean_gflops")
            gains_g[f"fixed_R{r_match}"] = {
                "gflops": gq,
                "method_acc": ym,
                "fixed_acc": yf,
                "delta_acc_pp": (
                    (100.0 * (ym - yf)) if (ym is not None and yf is not None) else None
                ),
            }
        iso_gain_gflops[name] = gains_g

        auc_loops_1_8[name] = _normalized_auc_over_range(pf_l, 1.0, r_auc_hi, x_key="avg_loops")
        auc_loops_2_8[name] = _normalized_auc_over_range(pf_l, 2.0, r_auc_hi, x_key="avg_loops")
        auc_gflops[name] = _normalized_auc_over_range(pf_g, gf_lo, gf_hi, x_key="mean_gflops")

    return EarlyExitParetoResult(
        fixed_points=fixed_points,
        oracle_point=oracle_point,
        policy_sweeps=sweeps,
        pareto_by_loops=pareto_loops,
        pareto_by_gflops=pareto_gflops,
        iso_accuracy_savings_loops=iso_sav_loops,
        iso_accuracy_savings_gflops=iso_sav_gflops,
        iso_compute_gains_loops=iso_gain_loops,
        iso_compute_gains_gflops=iso_gain_gflops,
        norm_auc_loops_1_to_8=auc_loops_1_8,
        norm_auc_loops_2_to_8=auc_loops_2_8,
        norm_auc_gflops_1_to_8=auc_gflops,
    )
