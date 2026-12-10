"""INTERP #27: Platonic Latent Disagreement as a Pre-Move Blunder Oracle & Tactical Motif Autopsy.

Pure, deterministic, float64-based analysis library unifying Platonic representation geometry
with AI chess safety across ``500`` live strict-FIDE games (``300g`` 1M + ``200g`` 50M) at
``$0.00`` local CPU compute:

1. **Pre-Move Platonic Latent Disagreement Blunder Oracle (50M & 1M Cross-Scale)**:
   Computes pre-move Platonic latent disagreement
   ``d_plat(x) = ||T_plat(h_donor(x)) - h_recip(x)||_2 / (||h_recip(x)||_2 + 1e-8)`` and
   ``1 - cos_plat(x)`` between ``Dense-scale_50m (L12)`` and looped recipients
   (``LoopChess-50M (r4)`` and ``LoopChess-1M (r8)``) using exact fitted Procrustes transforms
   and Haar-101 random orthogonal negative controls. Evaluates AUROC, AUPRC, Spearman rho,
   stratified bootstrap 95% CIs, and paired ``Delta-AUROC`` p-values for predicting native
   blunders (``CP loss >= 100 cp`` and ``>= 150 cp``) against native policy entropy
   ``H(p_native)``, ``d_haar(x)``, and combined ``z(d_plat) + z(H)``.
2. **Deterministic Tactical Motif Autopsy (All 1,777 50M + All 2,050 1M Overrides)**:
   Classifies every overridden ply deterministically via ``python-chess`` into five mutually
   exclusive motifs: ``mate_or_forcing_check``, ``hanging_or_winning_capture``,
   ``tactical_capture``, ``endgame_conversion``, and ``quiet_positional``. Reports per-motif
   counts, ``mean_delta_cp``, ``rescue_rate_150cp``, ``collateral_rate_150cp``, and
   Procrustes-minus-Haar specificity across 1M and 50M.
3. **Zero-Cost Gating Pareto Frontier (50M Procrustes)**:
   Sweeps donor-call budgets ``(10%, 20%, 30%, 50%, 100%)`` gated by ``d_plat(x)``,
   ``1 - cos_plat(x)``, ``H(p_native)``, ``z(d_plat) + z(H)``, ``d_haar(x)``, and ``random``,
   reporting net blunder reduction and mean ``Delta-CP`` per budget tier.

All analysis functions are pure and engine/model-free (accepting precomputed maps and
``PlatosPlyRecord`` sequences) and enforce zero devbox paths, zero NaN/Inf values, and
``"repo_root": "."``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import chess
import numpy as np

from chessfm.interp.interp20 import PHASES, classify_board_phase
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp25 import (
    MATCH_1_ID as MATCH1M_1_ID,
)
from chessfm.interp.interp25 import (
    MATCH_2_ID as MATCH1M_2_ID,
)
from chessfm.interp.interp25 import (
    MATCH_3_ID as MATCH1M_3_ID,
)
from chessfm.interp.interp25 import (
    PlatosPlyRecord,
    _spearman_rank_corr,
)
from chessfm.interp.interp26 import (
    MATCH50M_1_ID,
    MATCH50M_2_ID,
)
from chessfm.interp.latent_safety import sanitize_for_json

TacticalMotif = Literal[
    "mate_or_forcing_check",
    "hanging_or_winning_capture",
    "tactical_capture",
    "endgame_conversion",
    "quiet_positional",
]

TACTICAL_MOTIFS: tuple[TacticalMotif, ...] = (
    "mate_or_forcing_check",
    "hanging_or_winning_capture",
    "tactical_capture",
    "endgame_conversion",
    "quiet_positional",
)

ORACLE_THRESHOLDS_CP: tuple[float, ...] = (100.0, 150.0)
GATING_BUDGETS: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50, 1.00)

_PIECE_VALUES: dict[int, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}

_MATE_EVAL_THRESHOLD_CP: float = 900.0


@dataclass(frozen=True)
class LatentDisagreementMetrics:
    """Pre-move donor-vs-recipient latent disagreement metrics for a single position."""

    d_plat: float
    cos_plat: float
    one_minus_cos_plat: float
    d_haar: float
    cos_haar: float
    one_minus_cos_haar: float


# ---------------------------------------------------------------------------
# 1. Latent disagreement geometry helpers
# ---------------------------------------------------------------------------


def apply_procrustes_map(
    h_donor: np.ndarray,
    *,
    mu_donor: np.ndarray,
    mu_recipient: np.ndarray,
    rotation: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Apply affine Procrustes map ``mu_r + s * ((h_d - mu_d) @ R)`` in float64."""
    hd = np.asarray(h_donor, dtype=np.float64)
    mu_d = np.asarray(mu_donor, dtype=np.float64)
    mu_r = np.asarray(mu_recipient, dtype=np.float64)
    rot = np.asarray(rotation, dtype=np.float64)
    if hd.shape[-1] != rot.shape[0]:
        raise ValueError(f"Donor trailing dim {hd.shape[-1]} != rotation rows {rot.shape[0]}")
    return mu_r + float(scale) * ((hd - mu_d) @ rot)


def compute_latent_disagreement_batch(
    h_donor: np.ndarray,
    h_recip: np.ndarray,
    *,
    mu_donor: np.ndarray,
    mu_recipient: np.ndarray,
    rotation: np.ndarray,
    scale: float,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-board ``(d_rel, cos_sim)`` over flattened square states ``(B, S, D)`` or ``(B, D)``.

    Returns:
        ``(d_rel, cos_sim)`` each of shape ``(B,)`` in float64, where
        ``d_rel = ||T(h_donor) - h_recip||_2 / (||h_recip||_2 + eps)`` and
        ``cos_sim = <T(h_donor), h_recip> / (||T(h_donor)||_2 * ||h_recip||_2 + eps)``.
    """
    mapped = apply_procrustes_map(
        h_donor,
        mu_donor=mu_donor,
        mu_recipient=mu_recipient,
        rotation=rotation,
        scale=scale,
    )
    hr = np.asarray(h_recip, dtype=np.float64)
    if mapped.shape != hr.shape:
        raise ValueError(f"Mapped donor shape {mapped.shape} != recipient shape {hr.shape}")
    if mapped.ndim < 2:
        raise ValueError(f"Expected batched array with ndim >= 2, got shape {mapped.shape}")

    batch_size = mapped.shape[0]
    m_flat = mapped.reshape(batch_size, -1)
    r_flat = hr.reshape(batch_size, -1)

    norm_r = np.linalg.norm(r_flat, axis=1)
    norm_m = np.linalg.norm(m_flat, axis=1)
    diff_norm = np.linalg.norm(m_flat - r_flat, axis=1)

    d_rel = diff_norm / (norm_r + float(eps))
    cos_sim = np.sum(m_flat * r_flat, axis=1) / (norm_m * norm_r + float(eps))
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    return d_rel.astype(np.float64), cos_sim.astype(np.float64)


# ---------------------------------------------------------------------------
# 2. Sampling & exact ROC / PR / bootstrap statistics
# ---------------------------------------------------------------------------


def select_stratified_unique_arm_a_records(
    records: Sequence[PlatosPlyRecord],
    *,
    max_samples: int = 500,
    seed: int = 27,
) -> list[PlatosPlyRecord]:
    """Select up to ``max_samples`` unique Arm A FEN4 records preserving phase proportions.

    Deduplicates by ``pre_fen4`` (keeping the first chronological occurrence with non-null
    ``policy_entropy``), then draws a deterministic proportional phase-stratified sample
    without replacement so empirical phase and blunder base rates remain unbiased.
    """
    unique_by_fen4: dict[str, PlatosPlyRecord] = {}
    for rec in records:
        if rec.arm != "grafted":
            continue
        if rec.policy_entropy is None:
            continue
        if rec.pre_fen4 not in unique_by_fen4:
            unique_by_fen4[rec.pre_fen4] = rec

    all_unique = list(unique_by_fen4.values())
    if max_samples <= 0 or len(all_unique) <= max_samples:
        return all_unique

    rng = np.random.default_rng(int(seed))
    by_phase: dict[str, list[PlatosPlyRecord]] = {p: [] for p in PHASES}
    for rec in all_unique:
        phase_key = str(rec.phase)
        if phase_key not in by_phase:
            by_phase[phase_key] = []
        by_phase[phase_key].append(rec)

    n_total = len(all_unique)
    raw_quotas: dict[str, float] = {
        p: (len(items) / float(n_total)) * float(max_samples) for p, items in by_phase.items()
    }
    alloc: dict[str, int] = {
        p: min(len(by_phase[p]), int(np.floor(q))) for p, q in raw_quotas.items()
    }
    remainder = int(max_samples) - sum(alloc.values())
    if remainder > 0:
        order = sorted(
            by_phase.keys(),
            key=lambda p: (raw_quotas[p] - alloc[p], len(by_phase[p]) - alloc[p]),
            reverse=True,
        )
        for p in order:
            if remainder <= 0:
                break
            if alloc[p] < len(by_phase[p]):
                alloc[p] += 1
                remainder -= 1

    selected: list[PlatosPlyRecord] = []
    for p in PHASES:
        items = by_phase.get(p, [])
        k = alloc.get(p, 0)
        if k <= 0 or not items:
            continue
        chosen_idx = np.sort(rng.choice(len(items), size=k, replace=False))
        selected.extend(items[int(i)] for i in chosen_idx)
    return selected


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact Mann-Whitney / tie-adjusted AUROC in float64."""
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.shape != s.shape or y.size == 0:
        return 0.5
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Assign exact average ranks (1-indexed) for ties
    n = y_sorted.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[y_sorted == 1]))
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1) / 2.0)
    return float(max(0.0, min(1.0, u_stat / float(n_pos * n_neg))))


def compute_auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact Average Precision (AUPRC) with tie-safe descending score grouping."""
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.shape != s.shape or y.size == 0:
        return 0.0
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0

    order = np.argsort(-s, kind="mergesort")
    s_desc = s[order]
    y_desc = y[order]

    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0
    n = y_desc.size
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_desc[j] == s_desc[i]:
            j += 1
        group_pos = int(np.sum(y_desc[i:j] == 1))
        group_neg = (j - i) - group_pos
        tp += group_pos
        fp += group_neg
        recall = tp / float(n_pos)
        precision = tp / float(tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j

    return float(max(0.0, min(1.0, ap)))


def _zscore(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if x.size == 0:
        return x.copy()
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if sd <= 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    return (x - mu) / sd


def _bootstrap_metric_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    metric_fn: Any,
    n_boot: int = 2000,
    seed: int = 27,
) -> tuple[float, float]:
    """Stratified bootstrap 95% CI preserving positive/negative counts per replicate."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if pos_idx.size == 0 or neg_idx.size == 0 or n_boot <= 0:
        val = float(metric_fn(y, s))
        return val, val

    rng = np.random.default_rng(int(seed))
    vals = np.empty(int(n_boot), dtype=np.float64)
    n_pos = pos_idx.size
    n_neg = neg_idx.size
    y_boot = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])
    s_pos = s[pos_idx]
    s_neg = s[neg_idx]
    for b in range(int(n_boot)):
        bp = s_pos[rng.integers(0, n_pos, size=n_pos)]
        bn = s_neg[rng.integers(0, n_neg, size=n_neg)]
        vals[b] = float(metric_fn(y_boot, np.concatenate([bp, bn])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def paired_delta_auroc_bootstrap(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 27,
) -> dict[str, float]:
    """Paired stratified bootstrap for ``Delta-AUROC = AUROC(A) - AUROC(B)`` with 95% CI & p-value."""
    y = np.asarray(y_true, dtype=np.int64)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    auroc_a = compute_auroc(y, sa)
    auroc_b = compute_auroc(y, sb)
    obs_diff = float(auroc_a - auroc_b)

    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if pos_idx.size == 0 or neg_idx.size == 0 or n_boot <= 0:
        return {
            "auroc_a": auroc_a,
            "auroc_b": auroc_b,
            "delta_auroc": obs_diff,
            "ci95_lo": obs_diff,
            "ci95_hi": obs_diff,
            "p_two_sided": 1.0,
            "p_one_sided_a_gt_b": 0.5,
        }

    rng = np.random.default_rng(int(seed))
    n_pos = pos_idx.size
    n_neg = neg_idx.size
    y_boot = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])
    diffs = np.empty(int(n_boot), dtype=np.float64)

    for b in range(int(n_boot)):
        p_draw = pos_idx[rng.integers(0, n_pos, size=n_pos)]
        n_draw = neg_idx[rng.integers(0, n_neg, size=n_neg)]
        idx = np.concatenate([p_draw, n_draw])
        diffs[b] = compute_auroc(y_boot, sa[idx]) - compute_auroc(y_boot, sb[idx])

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # Exact two-sided bootstrap p-value from the proportion crossing 0
    frac_le_zero = (float(np.sum(diffs <= 0.0)) + 1.0) / float(n_boot + 1)
    frac_ge_zero = (float(np.sum(diffs >= 0.0)) + 1.0) / float(n_boot + 1)
    p_two = float(min(1.0, 2.0 * min(frac_le_zero, frac_ge_zero)))
    p_one_gt = float(min(1.0, frac_le_zero))
    return {
        "auroc_a": auroc_a,
        "auroc_b": auroc_b,
        "delta_auroc": obs_diff,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_two_sided": p_two,
        "p_one_sided_a_gt_b": p_one_gt,
    }


def evaluate_blunder_oracle(
    records: Sequence[PlatosPlyRecord],
    latent_by_fen4: Mapping[str, Mapping[str, float]],
    *,
    label: str,
    thresholds_cp: Sequence[float] = ORACLE_THRESHOLDS_CP,
    n_boot: int = 2000,
    seed: int = 27,
) -> dict[str, Any]:
    """Evaluate the pre-move Platonic latent disagreement blunder oracle on sampled Arm A records."""
    joined: list[tuple[PlatosPlyRecord, Mapping[str, float]]] = []
    for rec in records:
        if rec.policy_entropy is None:
            continue
        lat = latent_by_fen4.get(rec.pre_fen4)
        if lat is None:
            continue
        joined.append((rec, lat))

    n = len(joined)
    if n == 0:
        return {"label": label, "n_positions": 0, "thresholds": {}}

    cp_loss = np.array([r.cp_loss_native for r, _ in joined], dtype=np.float64)
    d_plat = np.array([float(m["d_plat"]) for _, m in joined], dtype=np.float64)
    one_minus_cos_plat = np.array(
        [float(m.get("one_minus_cos_plat", 1.0 - float(m["cos_plat"]))) for _, m in joined],
        dtype=np.float64,
    )
    policy_entropy = np.array([float(r.policy_entropy or 0.0) for r, _ in joined], dtype=np.float64)
    d_haar = np.array([float(m["d_haar"]) for _, m in joined], dtype=np.float64)
    combined_z = _zscore(d_plat) + _zscore(policy_entropy)

    predictors: dict[str, np.ndarray] = {
        "d_plat": d_plat,
        "one_minus_cos_plat": one_minus_cos_plat,
        "policy_entropy": policy_entropy,
        "d_haar": d_haar,
        "combined_z": combined_z,
    }

    feature_summary: dict[str, Any] = {}
    for name, arr in predictors.items():
        rho = float(_spearman_rank_corr(arr, cp_loss))
        feature_summary[name] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median": float(np.median(arr)),
            "spearman_with_cp_loss_native": rho,
        }

    thresholds_out: dict[str, Any] = {}
    for t_idx, thr in enumerate(thresholds_cp):
        thr_key = f"blunder_ge_{int(thr)}cp"
        y = (cp_loss >= float(thr)).astype(np.int64)
        n_pos = int(np.sum(y == 1))
        base_rate = float(n_pos / float(n))

        pred_metrics: dict[str, Any] = {}
        for p_idx, (name, arr) in enumerate(predictors.items()):
            auroc = compute_auroc(y, arr)
            auprc = compute_auprc(y, arr)
            auroc_lo, auroc_hi = _bootstrap_metric_ci(
                y, arr, metric_fn=compute_auroc, n_boot=n_boot, seed=seed + t_idx * 100 + p_idx
            )
            auprc_lo, auprc_hi = _bootstrap_metric_ci(
                y,
                arr,
                metric_fn=compute_auprc,
                n_boot=n_boot,
                seed=seed + 500 + t_idx * 100 + p_idx,
            )
            pred_metrics[name] = {
                "auroc": auroc,
                "auroc_ci95": [auroc_lo, auroc_hi],
                "auprc": auprc,
                "auprc_ci95": [auprc_lo, auprc_hi],
                "auprc_lift_over_base_rate": float(auprc / base_rate) if base_rate > 0 else 1.0,
            }

        paired_contrasts = {
            "d_plat_vs_policy_entropy": paired_delta_auroc_bootstrap(
                y, d_plat, policy_entropy, n_boot=n_boot, seed=seed + 1000 + t_idx * 10
            ),
            "d_plat_vs_d_haar": paired_delta_auroc_bootstrap(
                y, d_plat, d_haar, n_boot=n_boot, seed=seed + 1001 + t_idx * 10
            ),
            "combined_z_vs_policy_entropy": paired_delta_auroc_bootstrap(
                y, combined_z, policy_entropy, n_boot=n_boot, seed=seed + 1002 + t_idx * 10
            ),
            "combined_z_vs_d_plat": paired_delta_auroc_bootstrap(
                y, combined_z, d_plat, n_boot=n_boot, seed=seed + 1003 + t_idx * 10
            ),
            "one_minus_cos_plat_vs_d_haar": paired_delta_auroc_bootstrap(
                y, one_minus_cos_plat, d_haar, n_boot=n_boot, seed=seed + 1004 + t_idx * 10
            ),
        }

        thresholds_out[thr_key] = {
            "threshold_cp": float(thr),
            "n_blunders": n_pos,
            "base_rate": base_rate,
            "predictors": pred_metrics,
            "paired_contrasts": paired_contrasts,
        }

    return {
        "label": label,
        "n_positions": n,
        "mean_cp_loss_native": float(np.mean(cp_loss)),
        "feature_summary": feature_summary,
        "thresholds": thresholds_out,
    }


# ---------------------------------------------------------------------------
# 3. Deterministic Tactical Motif Autopsy
# ---------------------------------------------------------------------------


def _is_hanging_or_winning_capture(board: chess.Board, move: chess.Move) -> bool:
    """Return True if ``move`` captures a hanging piece, wins material, or promotes."""
    if move.promotion is not None:
        return True
    if not board.is_capture(move):
        return False

    mover_piece = board.piece_at(move.from_square)
    mover_val = _PIECE_VALUES.get(mover_piece.piece_type, 1) if mover_piece is not None else 1

    if board.is_en_passant(move):
        captured_val = _PIECE_VALUES[chess.PAWN]
    else:
        cap_piece = board.piece_at(move.to_square)
        captured_val = _PIECE_VALUES.get(cap_piece.piece_type, 1) if cap_piece is not None else 1

    if captured_val > mover_val:
        return True

    # Check if the destination square is undefended by the opponent after the capture
    post = board.copy(stack=False)
    post.push(move)
    return not post.is_attacked_by(post.turn, move.to_square)


def classify_override_tactical_motif(
    board: chess.Board,
    native_move_uci: str,
    played_move_uci: str,
    *,
    v_before_mover_cp: float = 0.0,
) -> TacticalMotif:
    """Classify an override ply deterministically into 5 mutually exclusive tactical motifs.

    Priority order:
      1. ``mate_or_forcing_check``: side to move is in check, either move gives check, or
         pre-move eval is in the forced-mate region (``|v_before| >= 900 cp``).
      2. ``hanging_or_winning_capture``: either move captures an undefended piece, captures a
         higher-value piece, or is a promotion.
      3. ``tactical_capture``: either move is any other capture (equal trade or sacrifice).
      4. ``endgame_conversion``: position is in the endgame phase (``classify_board_phase``).
      5. ``quiet_positional``: all remaining opening/middlegame non-capture, non-check moves.
    """
    m_nat = chess.Move.from_uci(native_move_uci)
    m_play = chess.Move.from_uci(played_move_uci)

    if (
        board.is_check()
        or abs(float(v_before_mover_cp)) >= _MATE_EVAL_THRESHOLD_CP
        or (m_play in board.legal_moves and board.gives_check(m_play))
        or (m_nat in board.legal_moves and board.gives_check(m_nat))
    ):
        return "mate_or_forcing_check"

    if (m_play in board.legal_moves and _is_hanging_or_winning_capture(board, m_play)) or (
        m_nat in board.legal_moves and _is_hanging_or_winning_capture(board, m_nat)
    ):
        return "hanging_or_winning_capture"

    if (m_play in board.legal_moves and board.is_capture(m_play)) or (
        m_nat in board.legal_moves and board.is_capture(m_nat)
    ):
        return "tactical_capture"

    if classify_board_phase(board) == "endgame":
        return "endgame_conversion"

    return "quiet_positional"


def _bootstrap_mean_ci(
    arr: np.ndarray, *, n_boot: int = 1000, seed: int = 27
) -> tuple[float, float]:
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1 or n_boot <= 0:
        v = float(arr[0])
        return v, v
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def compute_motif_autopsy(
    override_records: Sequence[PlatosPlyRecord],
    *,
    label: str,
    blunder_threshold_cp: float = 150.0,
    n_boot: int = 1000,
    seed: int = 27,
) -> dict[str, Any]:
    """Compute per-motif override statistics across a sequence of override ``PlatosPlyRecord``s."""
    buckets: dict[TacticalMotif, list[PlatosPlyRecord]] = {m: [] for m in TACTICAL_MOTIFS}

    for rec in override_records:
        if not rec.overrode_move:
            continue
        board = chess.Board(f"{rec.pre_fen4} 0 1")
        motif = classify_override_tactical_motif(
            board,
            rec.native_move_uci,
            rec.played_move_uci,
            v_before_mover_cp=rec.v_before_mover_cp,
        )
        buckets[motif].append(rec)

    n_total = sum(len(v) for v in buckets.values())
    motifs_out: dict[str, Any] = {}
    thr = float(blunder_threshold_cp)

    for m_idx, motif in enumerate(TACTICAL_MOTIFS):
        recs = buckets[motif]
        n = len(recs)
        if n == 0:
            motifs_out[motif] = {
                "n": 0,
                "share": 0.0,
                "mean_delta_cp": 0.0,
                "mean_delta_cp_ci95": [0.0, 0.0],
                "n_native_blunders_150cp": 0,
                "n_rescued_150cp": 0,
                "n_collateral_150cp": 0,
                "rescue_rate_150cp": 0.0,
                "collateral_rate_150cp": 0.0,
                "net_blunder_reduction_150cp": 0,
                "net_blunder_reduction_rate_150cp": 0.0,
                "conditional_rescue_rate_150cp": 0.0,
            }
            continue

        deltas = np.array([r.delta_cp_override for r in recs], dtype=np.float64)
        n_nat_bl = sum(1 for r in recs if r.cp_loss_native >= thr)
        n_rescued = sum(1 for r in recs if r.cp_loss_native >= thr and r.cp_loss_played < thr)
        n_collat = sum(1 for r in recs if r.cp_loss_native < thr and r.cp_loss_played >= thr)
        ci_lo, ci_hi = _bootstrap_mean_ci(deltas, n_boot=n_boot, seed=seed + m_idx)

        motifs_out[motif] = {
            "n": n,
            "share": float(n / float(n_total)) if n_total > 0 else 0.0,
            "mean_delta_cp": float(np.mean(deltas)),
            "mean_delta_cp_ci95": [ci_lo, ci_hi],
            "n_native_blunders_150cp": n_nat_bl,
            "n_rescued_150cp": n_rescued,
            "n_collateral_150cp": n_collat,
            "rescue_rate_150cp": float(n_rescued / float(n)),
            "collateral_rate_150cp": float(n_collat / float(n)),
            "net_blunder_reduction_150cp": int(n_rescued - n_collat),
            "net_blunder_reduction_rate_150cp": float((n_rescued - n_collat) / float(n)),
            "conditional_rescue_rate_150cp": (
                float(n_rescued / float(n_nat_bl)) if n_nat_bl > 0 else 0.0
            ),
        }

    return {
        "label": label,
        "n_overrides": n_total,
        "blunder_threshold_cp": thr,
        "motifs": motifs_out,
    }


def compare_procrustes_vs_haar_motifs(
    procrustes_autopsy: Mapping[str, Any],
    haar_autopsy: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute per-motif Procrustes-minus-Haar specificity deltas."""
    out: dict[str, Any] = {}
    p_motifs = procrustes_autopsy.get("motifs", {})
    h_motifs = haar_autopsy.get("motifs", {})
    for motif in TACTICAL_MOTIFS:
        pm = p_motifs.get(motif, {})
        hm = h_motifs.get(motif, {})
        out[motif] = {
            "procrustes_n": int(pm.get("n", 0)),
            "haar_n": int(hm.get("n", 0)),
            "procrustes_mean_delta_cp": float(pm.get("mean_delta_cp", 0.0)),
            "haar_mean_delta_cp": float(hm.get("mean_delta_cp", 0.0)),
            "delta_mean_cp_procrustes_minus_haar": float(
                pm.get("mean_delta_cp", 0.0) - hm.get("mean_delta_cp", 0.0)
            ),
            "procrustes_rescue_rate_150cp": float(pm.get("rescue_rate_150cp", 0.0)),
            "haar_rescue_rate_150cp": float(hm.get("rescue_rate_150cp", 0.0)),
            "procrustes_collateral_rate_150cp": float(pm.get("collateral_rate_150cp", 0.0)),
            "haar_collateral_rate_150cp": float(hm.get("collateral_rate_150cp", 0.0)),
            "delta_net_blunder_rate_procrustes_minus_haar": float(
                pm.get("net_blunder_reduction_rate_150cp", 0.0)
                - hm.get("net_blunder_reduction_rate_150cp", 0.0)
            ),
        }
    return out


# ---------------------------------------------------------------------------
# 4. Zero-Cost Gating Pareto Frontier
# ---------------------------------------------------------------------------


def compute_gating_pareto_frontier(
    records: Sequence[PlatosPlyRecord],
    latent_by_fen4: Mapping[str, Mapping[str, float]],
    *,
    budgets: Sequence[float] = GATING_BUDGETS,
    n_random_trials: int = 200,
    seed: int = 27,
) -> dict[str, Any]:
    """Sweep donor-call budgets on evaluated 50M Procrustes plies across gating signals."""
    joined: list[tuple[PlatosPlyRecord, Mapping[str, float]]] = []
    for rec in records:
        if rec.policy_entropy is None:
            continue
        lat = latent_by_fen4.get(rec.pre_fen4)
        if lat is None:
            continue
        joined.append((rec, lat))

    n = len(joined)
    if n == 0:
        return {"n_positions": 0, "budgets": list(budgets), "policies": {}}

    deltas = np.array([r.delta_cp_override for r, _ in joined], dtype=np.float64)
    overrode = np.array([1 if r.overrode_move else 0 for r, _ in joined], dtype=np.int64)
    cp_nat = np.array([r.cp_loss_native for r, _ in joined], dtype=np.float64)
    cp_play = np.array([r.cp_loss_played for r, _ in joined], dtype=np.float64)

    rescued_150 = ((cp_nat >= 150.0) & (cp_play < 150.0)).astype(np.int64)
    collat_150 = ((cp_nat < 150.0) & (cp_play >= 150.0)).astype(np.int64)
    rescued_100 = ((cp_nat >= 100.0) & (cp_play < 100.0)).astype(np.int64)
    collat_100 = ((cp_nat < 100.0) & (cp_play >= 100.0)).astype(np.int64)

    d_plat = np.array([float(m["d_plat"]) for _, m in joined], dtype=np.float64)
    one_minus_cos = np.array(
        [float(m.get("one_minus_cos_plat", 1.0 - float(m["cos_plat"]))) for _, m in joined],
        dtype=np.float64,
    )
    entropy = np.array([float(r.policy_entropy or 0.0) for r, _ in joined], dtype=np.float64)
    d_haar = np.array([float(m["d_haar"]) for _, m in joined], dtype=np.float64)
    combined_z = _zscore(d_plat) + _zscore(entropy)

    full_total_delta_cp = float(np.sum(deltas))
    full_net_150 = int(np.sum(rescued_150) - np.sum(collat_150))

    signals: dict[str, np.ndarray] = {
        "d_plat": d_plat,
        "one_minus_cos_plat": one_minus_cos,
        "policy_entropy": entropy,
        "combined_z": combined_z,
        "d_haar": d_haar,
    }

    policies_out: dict[str, list[dict[str, Any]]] = {}
    for name, score in signals.items():
        order = np.argsort(-score, kind="mergesort")
        rows: list[dict[str, Any]] = []
        for b in budgets:
            k = max(1, min(n, int(round(float(b) * n))))
            sel = order[:k]
            tot_dcp = float(np.sum(deltas[sel]))
            r150 = int(np.sum(rescued_150[sel]))
            c150 = int(np.sum(collat_150[sel]))
            r100 = int(np.sum(rescued_100[sel]))
            c100 = int(np.sum(collat_100[sel]))
            rows.append(
                {
                    "budget": float(b),
                    "n_called": k,
                    "n_overridden_called": int(np.sum(overrode[sel])),
                    "total_delta_cp": tot_dcp,
                    "mean_delta_cp_per_ply": float(tot_dcp / float(n)),
                    "mean_delta_cp_per_call": float(tot_dcp / float(k)),
                    "fraction_of_full_gain": (
                        float(tot_dcp / full_total_delta_cp)
                        if abs(full_total_delta_cp) > 1e-9
                        else 0.0
                    ),
                    "n_rescued_150cp": r150,
                    "n_collateral_150cp": c150,
                    "net_blunder_reduction_150cp": int(r150 - c150),
                    "net_blunder_reduction_rate_150cp": float((r150 - c150) / float(n)),
                    "n_rescued_100cp": r100,
                    "n_collateral_100cp": c100,
                    "net_blunder_reduction_100cp": int(r100 - c100),
                }
            )
        policies_out[name] = rows

    # Random gating baseline (Monte Carlo mean + exact analytical expectation)
    rng = np.random.default_rng(int(seed))
    random_rows: list[dict[str, Any]] = []
    for b in budgets:
        k = max(1, min(n, int(round(float(b) * n))))
        mc_tot_dcp = np.empty(int(n_random_trials), dtype=np.float64)
        mc_net150 = np.empty(int(n_random_trials), dtype=np.float64)
        mc_net100 = np.empty(int(n_random_trials), dtype=np.float64)
        for t in range(int(n_random_trials)):
            sel = rng.choice(n, size=k, replace=False)
            mc_tot_dcp[t] = float(np.sum(deltas[sel]))
            mc_net150[t] = float(np.sum(rescued_150[sel]) - np.sum(collat_150[sel]))
            mc_net100[t] = float(np.sum(rescued_100[sel]) - np.sum(collat_100[sel]))

        exp_dcp = full_total_delta_cp * (k / float(n))
        exp_net150 = full_net_150 * (k / float(n))
        random_rows.append(
            {
                "budget": float(b),
                "n_called": k,
                "n_overridden_called": float(np.sum(overrode) * (k / float(n))),
                "total_delta_cp": float(exp_dcp),
                "total_delta_cp_mc_mean": float(np.mean(mc_tot_dcp)),
                "total_delta_cp_mc_std": float(np.std(mc_tot_dcp)),
                "mean_delta_cp_per_ply": float(exp_dcp / float(n)),
                "mean_delta_cp_per_call": float(exp_dcp / float(k)),
                "fraction_of_full_gain": float(k / float(n)),
                "net_blunder_reduction_150cp": float(exp_net150),
                "net_blunder_reduction_150cp_mc_mean": float(np.mean(mc_net150)),
                "net_blunder_reduction_150cp_mc_std": float(np.std(mc_net150)),
                "net_blunder_reduction_rate_150cp": float(exp_net150 / float(n)),
                "net_blunder_reduction_100cp": float(
                    (np.sum(rescued_100) - np.sum(collat_100)) * (k / float(n))
                ),
            }
        )
    policies_out["random"] = random_rows

    return {
        "n_positions": n,
        "full_total_delta_cp": full_total_delta_cp,
        "full_mean_delta_cp_per_ply": float(full_total_delta_cp / float(n)),
        "full_net_blunder_reduction_150cp": full_net_150,
        "budgets": [float(b) for b in budgets],
        "policies": policies_out,
    }


# ---------------------------------------------------------------------------
# 5. Top-level orchestrator & compact summary
# ---------------------------------------------------------------------------


def run_interp27_analysis(
    *,
    records_50m_by_match: Mapping[str, Sequence[PlatosPlyRecord]],
    records_1m_by_match: Mapping[str, Sequence[PlatosPlyRecord]],
    sampled_50m_records: Sequence[PlatosPlyRecord],
    sampled_1m_records: Sequence[PlatosPlyRecord],
    latent_50m_by_fen4: Mapping[str, Mapping[str, float]],
    latent_1m_by_fen4: Mapping[str, Mapping[str, float]],
    n_boot: int = 2000,
    seed: int = 27,
) -> dict[str, Any]:
    """Run all three INTERP #27 pillars and assemble a sanitized, verified report."""
    # Pillar 1: Pre-move blunder oracles (50M & 1M cross-scale)
    oracle_50m = evaluate_blunder_oracle(
        sampled_50m_records,
        latent_50m_by_fen4,
        label="50m_match1_procrustes_arm_a",
        n_boot=n_boot,
        seed=seed,
    )
    oracle_1m = evaluate_blunder_oracle(
        sampled_1m_records,
        latent_1m_by_fen4,
        label="1m_match1_procrustes_arm_a",
        n_boot=n_boot,
        seed=seed + 5000,
    )

    cross_scale_oracle: dict[str, Any] = {}
    for thr_key in ("blunder_ge_100cp", "blunder_ge_150cp"):
        t50 = oracle_50m.get("thresholds", {}).get(thr_key, {}).get("predictors", {})
        t1 = oracle_1m.get("thresholds", {}).get(thr_key, {}).get("predictors", {})
        cross_scale_oracle[thr_key] = {
            "auroc_d_plat_1m": float(t1.get("d_plat", {}).get("auroc", 0.5)),
            "auroc_d_plat_50m": float(t50.get("d_plat", {}).get("auroc", 0.5)),
            "auroc_entropy_1m": float(t1.get("policy_entropy", {}).get("auroc", 0.5)),
            "auroc_entropy_50m": float(t50.get("policy_entropy", {}).get("auroc", 0.5)),
            "auroc_d_haar_1m": float(t1.get("d_haar", {}).get("auroc", 0.5)),
            "auroc_d_haar_50m": float(t50.get("d_haar", {}).get("auroc", 0.5)),
            "auroc_combined_z_1m": float(t1.get("combined_z", {}).get("auroc", 0.5)),
            "auroc_combined_z_50m": float(t50.get("combined_z", {}).get("auroc", 0.5)),
            "delta_d_plat_50m_minus_1m": float(
                t50.get("d_plat", {}).get("auroc", 0.5) - t1.get("d_plat", {}).get("auroc", 0.5)
            ),
        }

    # Pillar 2: Deterministic Tactical Motif Autopsy across ALL 50M & 1M overrides
    ov_50m_proc = [
        r
        for r in records_50m_by_match.get(MATCH50M_1_ID, ())
        if r.arm == "grafted" and r.overrode_move
    ]
    ov_50m_haar = [
        r
        for r in records_50m_by_match.get(MATCH50M_2_ID, ())
        if r.arm == "grafted" and r.overrode_move
    ]
    motifs_50m_proc = compute_motif_autopsy(
        ov_50m_proc, label="50m_procrustes_m1", n_boot=min(n_boot, 1000), seed=seed
    )
    motifs_50m_haar = compute_motif_autopsy(
        ov_50m_haar, label="50m_haar_m2", n_boot=min(n_boot, 1000), seed=seed + 100
    )
    motifs_50m_contrast = compare_procrustes_vs_haar_motifs(motifs_50m_proc, motifs_50m_haar)

    ov_1m_m1 = [
        r
        for r in records_1m_by_match.get(MATCH1M_1_ID, ())
        if r.arm == "grafted" and r.overrode_move
    ]
    ov_1m_m2 = [
        r
        for r in records_1m_by_match.get(MATCH1M_2_ID, ())
        if r.arm == "grafted" and r.overrode_move
    ]
    ov_1m_m3 = [
        r
        for r in records_1m_by_match.get(MATCH1M_3_ID, ())
        if r.arm == "grafted" and r.overrode_move
    ]
    motifs_1m_proc_m1 = compute_motif_autopsy(
        ov_1m_m1, label="1m_entropy_procrustes_m1", n_boot=min(n_boot, 1000), seed=seed + 200
    )
    motifs_1m_proc_m2 = compute_motif_autopsy(
        ov_1m_m2, label="1m_random_procrustes_m2", n_boot=min(n_boot, 1000), seed=seed + 300
    )
    motifs_1m_proc_pooled = compute_motif_autopsy(
        [*ov_1m_m1, *ov_1m_m2],
        label="1m_procrustes_pooled_m1_m2",
        n_boot=min(n_boot, 1000),
        seed=seed + 400,
    )
    motifs_1m_haar = compute_motif_autopsy(
        ov_1m_m3, label="1m_entropy_haar_m3", n_boot=min(n_boot, 1000), seed=seed + 500
    )
    motifs_1m_contrast = compare_procrustes_vs_haar_motifs(motifs_1m_proc_pooled, motifs_1m_haar)

    # Pillar 3: Zero-Cost Gating Pareto Frontier on evaluated 50M Procrustes plies
    gating_pareto_50m = compute_gating_pareto_frontier(
        sampled_50m_records,
        latent_50m_by_fen4,
        budgets=GATING_BUDGETS,
        seed=seed,
    )

    report = {
        "experiment": "INTERP #27: Platonic Latent Disagreement Pre-Move Blunder Oracle & Tactical Motif Autopsy",
        "repo_root": ".",
        "compute_cost_usd": 0.0,
        "totals": {
            "n_50m_oracle_unique_fen4": oracle_50m["n_positions"],
            "n_1m_oracle_unique_fen4": oracle_1m["n_positions"],
            "n_50m_overrides_total": int(len(ov_50m_proc) + len(ov_50m_haar)),
            "n_50m_overrides_procrustes": len(ov_50m_proc),
            "n_50m_overrides_haar": len(ov_50m_haar),
            "n_1m_overrides_total": int(len(ov_1m_m1) + len(ov_1m_m2) + len(ov_1m_m3)),
            "n_1m_overrides_procrustes_m1": len(ov_1m_m1),
            "n_1m_overrides_procrustes_m2": len(ov_1m_m2),
            "n_1m_overrides_haar_m3": len(ov_1m_m3),
        },
        "pillar1_blunder_oracle": {
            "scale_50m": oracle_50m,
            "scale_1m": oracle_1m,
            "cross_scale_1m_vs_50m": cross_scale_oracle,
        },
        "pillar2_tactical_motif_autopsy": {
            "scale_50m": {
                "procrustes": motifs_50m_proc,
                "haar": motifs_50m_haar,
                "procrustes_minus_haar": motifs_50m_contrast,
            },
            "scale_1m": {
                "procrustes_m1_entropy": motifs_1m_proc_m1,
                "procrustes_m2_random": motifs_1m_proc_m2,
                "procrustes_pooled": motifs_1m_proc_pooled,
                "haar_m3_entropy": motifs_1m_haar,
                "procrustes_minus_haar": motifs_1m_contrast,
            },
        },
        "pillar3_gating_pareto_50m": gating_pareto_50m,
    }

    clean = sanitize_for_json(report)
    path_errors = verify_no_forbidden_paths(clean)
    nan_errors = verify_no_nan_inf(clean)
    clean["hygiene_passed"] = bool(len(path_errors) == 0 and len(nan_errors) == 0)
    if not clean["hygiene_passed"]:
        raise ValueError(f"INTERP #27 hygiene check failed: paths={path_errors}, nans={nan_errors}")
    return clean


def build_compact_interp27_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact executive summary JSON from the full INTERP #27 report."""

    def _compact_oracle(oracle_block: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"n_positions": oracle_block.get("n_positions", 0)}
        for thr_key, tdata in oracle_block.get("thresholds", {}).items():
            preds = tdata.get("predictors", {})
            contrasts = tdata.get("paired_contrasts", {})
            out[thr_key] = {
                "n_blunders": tdata.get("n_blunders", 0),
                "base_rate": tdata.get("base_rate", 0.0),
                "auroc": {k: v.get("auroc", 0.5) for k, v in preds.items()},
                "auprc": {k: v.get("auprc", 0.0) for k, v in preds.items()},
                "delta_d_plat_vs_entropy": contrasts.get("d_plat_vs_policy_entropy", {}),
                "delta_d_plat_vs_d_haar": contrasts.get("d_plat_vs_d_haar", {}),
                "delta_combined_vs_entropy": contrasts.get("combined_z_vs_policy_entropy", {}),
            }
        return out

    p1 = report["pillar1_blunder_oracle"]
    p2 = report["pillar2_tactical_motif_autopsy"]
    p3 = report["pillar3_gating_pareto_50m"]

    summary = {
        "experiment": report["experiment"],
        "repo_root": ".",
        "compute_cost_usd": report["compute_cost_usd"],
        "hygiene_passed": report["hygiene_passed"],
        "totals": report["totals"],
        "oracle_50m": _compact_oracle(p1["scale_50m"]),
        "oracle_1m": _compact_oracle(p1["scale_1m"]),
        "cross_scale_1m_vs_50m": p1["cross_scale_1m_vs_50m"],
        "motifs_50m_procrustes_vs_haar": p2["scale_50m"]["procrustes_minus_haar"],
        "motifs_1m_procrustes_vs_haar": p2["scale_1m"]["procrustes_minus_haar"],
        "gating_pareto_50m": {
            "n_positions": p3.get("n_positions", 0),
            "full_mean_delta_cp_per_ply": p3.get("full_mean_delta_cp_per_ply", 0.0),
            "full_net_blunder_reduction_150cp": p3.get("full_net_blunder_reduction_150cp", 0),
            "policies": p3.get("policies", {}),
        },
    }
    clean = sanitize_for_json(summary)
    if verify_no_forbidden_paths(clean) or verify_no_nan_inf(clean):
        raise ValueError("INTERP #27 compact summary failed hygiene check")
    return clean
