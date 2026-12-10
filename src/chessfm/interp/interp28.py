"""INTERP #28: Localized Square-Level Platonic Disagreement & Grafted Policy-Head KL Blunder Oracle.

Pure, deterministic, float64-based analysis library testing the Localization Hypothesis from
INTERP #27 across the exact same phase-stratified live game cohorts (500 unique 50M Arm A FEN4s
and 400 unique 1M Arm A FEN4s) at ``$0.00`` local CPU compute:

1. **Per-Square Localized Latent Disagreement**:
   - ``d_plat_global``: 64-square global relative L2 disagreement (INTERP #27 baseline).
   - ``d_plat_max``: maximum per-square relative L2 disagreement over the 64 board tokens.
   - ``d_plat_top4``: mean of the top-4 highest-disagreement squares.
   - ``d_plat_move_sq``: mean disagreement on the ``from_sq`` and ``to_sq`` of ``m_native``
     in canonical side-to-move coordinates (vertically flipped ``sq ^ 56`` when Black to move,
     matching ``encode_fen_mode0(..., flip_if_black=True)`` and ``move_vocab.flip_move_uci``).
2. **Grafted Policy-Head Divergence**:
   - ``kl_graft_native``: ``KL(p_grafted || p_native)`` over legal moves.
   - ``js_graft_native``: Jensen-Shannon divergence ``JS(p_grafted, p_native)`` over legal moves.
   - ``graft_reject_prob``: ``1 - p_grafted(m_native)``.
   - ``policy_entropy``: single-model native policy entropy ``H(p_native)``.
   - ``kl_haar_native``: Haar-101 random orthogonal negative control ``KL(p_haar || p_native)``.
   - ``combined_kl_entropy``: ``z(kl_graft_native) + z(policy_entropy)``.
3. **Blunder Oracle & 50M Gating Pareto Frontier**:
   - Evaluates AUROC, AUPRC, Spearman rho, stratified bootstrap 95% CIs, and paired
     ``Delta-AUROC`` p-values vs ``policy_entropy`` and vs ``kl_haar_native`` at both
     ``>= 100 cp`` and ``>= 150 cp`` native blunder thresholds (for both 50M and 1M).
   - Evaluates the 50M donor-call Pareto frontier across budgets ``(10%, 20%, 30%, 50%, 100%)``
     comparing policy-divergence gates, localized latent gates, global ``d_plat``, entropy,
     Haar negative control, and random gating.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import chess
import numpy as np

from chessfm.chess_transformer.move_vocab import (
    MOVE_TO_IDX,
    flip_move_uci,
    legal_move_mask,
)
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp25 import PlatosPlyRecord, _spearman_rank_corr
from chessfm.interp.interp27 import (
    GATING_BUDGETS,
    ORACLE_THRESHOLDS_CP,
    _zscore,
    apply_procrustes_map,
    compute_auprc,
    compute_auroc,
)
from chessfm.interp.latent_safety import sanitize_for_json

SIGNAL_NAMES: tuple[str, ...] = (
    "d_plat_global",
    "d_plat_max",
    "d_plat_top4",
    "d_plat_move_sq",
    "kl_graft_native",
    "js_graft_native",
    "graft_reject_prob",
    "policy_entropy",
    "kl_haar_native",
    "combined_kl_entropy",
)

PARETO_SIGNAL_NAMES: tuple[str, ...] = (
    "kl_graft_native",
    "js_graft_native",
    "graft_reject_prob",
    "combined_kl_entropy",
    "d_plat_max",
    "d_plat_top4",
    "d_plat_move_sq",
    "d_plat_global",
    "policy_entropy",
    "kl_haar_native",
)


# ---------------------------------------------------------------------------
# 1. Canonical square indexing & localized per-square disagreement
# ---------------------------------------------------------------------------


def canonical_move_squares(
    fen: str, move_uci: str, *, flip_if_black: bool = True
) -> tuple[int, int]:
    """Return ``(from_sq, to_sq)`` in ``0..63`` token coordinates matching ``encode_fen_mode0``.

    ``encode_fen_mode0(..., flip_if_black=True)`` maps board square ``sq = rank * 8 + file``
    to ``sq ^ 56`` (vertical rank flip) whenever side-to-move is Black (``stm == "b"``).
    """
    parts = fen.strip().split()
    if len(parts) < 2:
        raise ValueError(f"FEN must have at least 2 fields, got: {fen!r}")
    is_black = parts[1] == "b"
    do_flip = bool(flip_if_black) and is_black

    move = chess.Move.from_uci(move_uci)
    from_sq = int(move.from_square ^ 56) if do_flip else int(move.from_square)
    to_sq = int(move.to_square ^ 56) if do_flip else int(move.to_square)
    return from_sq, to_sq


def compute_localized_disagreement_batch(
    h_donor: np.ndarray,
    h_recip: np.ndarray,
    *,
    mu_donor: np.ndarray,
    mu_recipient: np.ndarray,
    rotation: np.ndarray,
    scale: float,
    move_squares: Sequence[tuple[int, int]] | None = None,
    top_k: int = 4,
    eps: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Compute global and localized per-square relative L2 disagreement over ``(B, 64, D)``.

    Returns float64 arrays of shape ``(B,)``:
      - ``d_global``: ``||T(h_d) - h_r||_F / (||h_r||_F + eps)`` (identical to INTERP #27 ``d_plat``)
      - ``d_max``: ``max_{s in 0..63} d_sq[s]``
      - ``d_top4``: mean of the ``top_k`` highest per-square ``d_sq[s]`` values
      - ``d_move_sq``: mean of ``d_sq[from_sq]`` and ``d_sq[to_sq]`` (present iff ``move_squares`` given)
      - ``d_sq``: full ``(B, 64)`` per-square relative L2 matrix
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
    if mapped.ndim != 3:
        raise ValueError(f"Expected 3D (B, S, D) states, got shape {mapped.shape}")

    batch_size, n_sq, _ = mapped.shape
    if top_k < 1 or top_k > n_sq:
        raise ValueError(f"top_k must be in [1, {n_sq}], got {top_k}")

    diff = mapped - hr
    m_flat = diff.reshape(batch_size, -1)
    r_flat = hr.reshape(batch_size, -1)
    d_global = np.linalg.norm(m_flat, axis=1) / (np.linalg.norm(r_flat, axis=1) + float(eps))

    sq_diff_norm = np.linalg.norm(diff, axis=2)  # (B, 64)
    sq_recip_norm = np.linalg.norm(hr, axis=2)  # (B, 64)
    d_sq = sq_diff_norm / (sq_recip_norm + float(eps))

    d_max = np.max(d_sq, axis=1)
    d_top_k = np.mean(np.sort(d_sq, axis=1)[:, -int(top_k) :], axis=1)

    out: dict[str, np.ndarray] = {
        "d_global": d_global.astype(np.float64),
        "d_max": d_max.astype(np.float64),
        "d_top4": d_top_k.astype(np.float64),
        "d_sq": d_sq.astype(np.float64),
    }

    if move_squares is not None:
        if len(move_squares) != batch_size:
            raise ValueError(f"move_squares length {len(move_squares)} != batch_size {batch_size}")
        d_move = np.empty(batch_size, dtype=np.float64)
        for i, (f_sq, t_sq) in enumerate(move_squares):
            if not (0 <= f_sq < n_sq and 0 <= t_sq < n_sq):
                raise ValueError(f"Square indices ({f_sq}, {t_sq}) out of range [0, {n_sq})")
            d_move[i] = 0.5 * (d_sq[i, f_sq] + d_sq[i, t_sq])
        out["d_move_sq"] = d_move

    return out


# ---------------------------------------------------------------------------
# 2. Policy-head divergence metrics (KL, JS, rejection probability, entropy)
# ---------------------------------------------------------------------------


def _log_softmax_1d(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    if z.size == 0:
        raise ValueError("Cannot compute log_softmax of empty logits")
    m = float(np.max(z))
    shifted = z - m
    lse = math.log(float(np.sum(np.exp(shifted))))
    return shifted - lse


def compute_policy_divergence_metrics(
    logits_native: np.ndarray,
    logits_grafted: np.ndarray,
    board: chess.Board,
    native_move_uci: str,
    *,
    flipped: bool = True,
    eps: float = 1e-15,
) -> dict[str, float]:
    """Compute legal-move ``KL(p_grafted || p_native)``, ``JS``, ``1 - p_grafted(m_native)``, and ``H(p_native)``."""
    mask = legal_move_mask(board, flipped=flipped)
    legal_indices = np.flatnonzero(mask)
    if legal_indices.size == 0:
        raise ValueError(f"No legal moves for FEN: {board.fen()}")

    z_nat = np.asarray(logits_native, dtype=np.float64)[legal_indices]
    z_gr = np.asarray(logits_grafted, dtype=np.float64)[legal_indices]
    if not (np.all(np.isfinite(z_nat)) and np.all(np.isfinite(z_gr))):
        raise ValueError("Non-finite policy logits on legal moves")

    log_p_nat = _log_softmax_1d(z_nat)
    log_p_gr = _log_softmax_1d(z_gr)
    p_nat = np.exp(log_p_nat)
    p_gr = np.exp(log_p_gr)

    # Renormalize defensively for exact float64 sum=1
    p_nat = p_nat / float(np.sum(p_nat))
    p_gr = p_gr / float(np.sum(p_gr))

    # Entropy H(p_native) in nats
    entropy_nat = float(-np.sum(p_nat * log_p_nat))
    entropy_nat = max(0.0, entropy_nat)

    # KL(p_grafted || p_native) = sum p_gr * (log p_gr - log p_nat)
    kl_gr_nat = float(np.sum(p_gr * (log_p_gr - log_p_nat)))
    kl_gr_nat = max(0.0, kl_gr_nat)

    # JS(p_grafted, p_native) = 0.5 * KL(p_gr || m) + 0.5 * KL(p_nat || m)
    m_prob = 0.5 * (p_gr + p_nat)
    log_m = np.log(np.maximum(m_prob, float(eps)))
    kl_gr_m = float(np.sum(np.where(p_gr > 0.0, p_gr * (log_p_gr - log_m), 0.0)))
    kl_nat_m = float(np.sum(np.where(p_nat > 0.0, p_nat * (log_p_nat - log_m), 0.0)))
    js_gr_nat = max(0.0, min(math.log(2.0), 0.5 * (kl_gr_m + kl_nat_m)))

    # Grafted rejection probability of m_native: 1 - p_grafted(m_native)
    should_flip = bool(flipped) and (board.turn == chess.BLACK)
    canon_uci = flip_move_uci(native_move_uci) if should_flip else native_move_uci
    target_vocab_idx = MOVE_TO_IDX.get(canon_uci)
    if target_vocab_idx is None:
        raise ValueError(f"Canonical move {canon_uci!r} (from {native_move_uci!r}) not in vocab")
    pos_matches = np.flatnonzero(legal_indices == target_vocab_idx)
    if pos_matches.size != 1:
        raise ValueError(
            f"Native move {native_move_uci!r} (canonical {canon_uci!r}) is not legal in {board.fen()}"
        )
    p_gr_native = float(p_gr[int(pos_matches[0])])
    graft_reject_prob = float(max(0.0, min(1.0, 1.0 - p_gr_native)))

    return {
        "kl_graft_native": kl_gr_nat,
        "js_graft_native": js_gr_nat,
        "graft_reject_prob": graft_reject_prob,
        "p_grafted_native": p_gr_native,
        "policy_entropy_recomputed": entropy_nat,
    }


# ---------------------------------------------------------------------------
# 3. Blunder oracle evaluation across all 10 signals
# ---------------------------------------------------------------------------


def _extract_signal_arrays(
    joined: Sequence[tuple[PlatosPlyRecord, Mapping[str, float]]],
) -> dict[str, np.ndarray]:
    """Build the 10 float64 predictor arrays aligned to ``joined``."""
    d_plat_global = np.array([float(m["d_plat_global"]) for _, m in joined], dtype=np.float64)
    d_plat_max = np.array([float(m["d_plat_max"]) for _, m in joined], dtype=np.float64)
    d_plat_top4 = np.array([float(m["d_plat_top4"]) for _, m in joined], dtype=np.float64)
    d_plat_move_sq = np.array([float(m["d_plat_move_sq"]) for _, m in joined], dtype=np.float64)
    kl_graft_native = np.array([float(m["kl_graft_native"]) for _, m in joined], dtype=np.float64)
    js_graft_native = np.array([float(m["js_graft_native"]) for _, m in joined], dtype=np.float64)
    graft_reject_prob = np.array(
        [float(m["graft_reject_prob"]) for _, m in joined], dtype=np.float64
    )
    policy_entropy = np.array(
        [
            float(
                r.policy_entropy if r.policy_entropy is not None else m.get("policy_entropy", 0.0)
            )
            for r, m in joined
        ],
        dtype=np.float64,
    )
    kl_haar_native = np.array([float(m["kl_haar_native"]) for _, m in joined], dtype=np.float64)
    combined_kl_entropy = _zscore(kl_graft_native) + _zscore(policy_entropy)

    return {
        "d_plat_global": d_plat_global,
        "d_plat_max": d_plat_max,
        "d_plat_top4": d_plat_top4,
        "d_plat_move_sq": d_plat_move_sq,
        "kl_graft_native": kl_graft_native,
        "js_graft_native": js_graft_native,
        "graft_reject_prob": graft_reject_prob,
        "policy_entropy": policy_entropy,
        "kl_haar_native": kl_haar_native,
        "combined_kl_entropy": combined_kl_entropy,
    }


def _fast_auroc_from_pos_neg(s_pos: np.ndarray, s_neg: np.ndarray) -> float:
    """Exact tie-adjusted Mann-Whitney AUROC using binary search (0 Python loops)."""
    n_pos = s_pos.size
    n_neg = s_neg.size
    if n_pos == 0 or n_neg == 0:
        return 0.5
    neg_sorted = np.sort(s_neg)
    lo = np.searchsorted(neg_sorted, s_pos, side="left")
    hi = np.searchsorted(neg_sorted, s_pos, side="right")
    val = float(np.sum(lo) + np.sum(hi)) / float(2 * n_pos * n_neg)
    return float(max(0.0, min(1.0, val)))


def _fast_auprc(y: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-safe Average Precision (AUPRC) with vectorized tie grouping."""
    n_pos = int(np.sum(y == 1))
    if n_pos == 0 or y.size == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    s_desc = scores[order]
    y_desc = y[order]
    # Indices of the last element in each tie group
    distinct_ends = np.flatnonzero(s_desc[1:] != s_desc[:-1])
    group_ends = np.append(distinct_ends, y_desc.size - 1)
    cum_tp = np.cumsum(y_desc == 1, dtype=np.float64)[group_ends]
    cum_total = (group_ends + 1).astype(np.float64)
    recalls = cum_tp / float(n_pos)
    precisions = cum_tp / cum_total
    delta_recalls = np.diff(recalls, prepend=0.0)
    ap = float(np.sum(delta_recalls * precisions))
    return float(max(0.0, min(1.0, ap)))


def _bootstrap_auroc_ci_fast(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 28,
) -> tuple[float, float]:
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    if pos_idx.size == 0 or neg_idx.size == 0 or n_boot <= 0:
        v = compute_auroc(y_true, scores)
        return v, v
    rng = np.random.default_rng(int(seed))
    s_pos = scores[pos_idx]
    s_neg = scores[neg_idx]
    n_pos = pos_idx.size
    n_neg = neg_idx.size
    vals = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        bp = s_pos[rng.integers(0, n_pos, size=n_pos)]
        bn = s_neg[rng.integers(0, n_neg, size=n_neg)]
        vals[b] = _fast_auroc_from_pos_neg(bp, bn)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _bootstrap_auprc_ci_fast(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 28,
) -> tuple[float, float]:
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    if pos_idx.size == 0 or neg_idx.size == 0 or n_boot <= 0:
        v = compute_auprc(y_true, scores)
        return v, v
    rng = np.random.default_rng(int(seed))
    s_pos = scores[pos_idx]
    s_neg = scores[neg_idx]
    n_pos = pos_idx.size
    n_neg = neg_idx.size
    y_boot = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])
    vals = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        bp = s_pos[rng.integers(0, n_pos, size=n_pos)]
        bn = s_neg[rng.integers(0, n_neg, size=n_neg)]
        vals[b] = _fast_auprc(y_boot, np.concatenate([bp, bn]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _paired_delta_auroc_fast(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 28,
) -> dict[str, float]:
    """Exact paired stratified bootstrap for ``Delta-AUROC = AUROC(A) - AUROC(B)``."""
    auroc_a = compute_auroc(y_true, scores_a)
    auroc_b = compute_auroc(y_true, scores_b)
    obs_diff = float(auroc_a - auroc_b)

    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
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
    sa_pos = scores_a[pos_idx]
    sa_neg = scores_a[neg_idx]
    sb_pos = scores_b[pos_idx]
    sb_neg = scores_b[neg_idx]
    diffs = np.empty(int(n_boot), dtype=np.float64)

    for b in range(int(n_boot)):
        p_draw = rng.integers(0, n_pos, size=n_pos)
        n_draw = rng.integers(0, n_neg, size=n_neg)
        diffs[b] = _fast_auroc_from_pos_neg(sa_pos[p_draw], sa_neg[n_draw]) - (
            _fast_auroc_from_pos_neg(sb_pos[p_draw], sb_neg[n_draw])
        )

    lo, hi = np.percentile(diffs, [2.5, 97.5])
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


def evaluate_localized_blunder_oracle(
    records: Sequence[PlatosPlyRecord],
    signals_by_fen4: Mapping[str, Mapping[str, float]],
    *,
    label: str,
    thresholds_cp: Sequence[float] = ORACLE_THRESHOLDS_CP,
    n_boot: int = 2000,
    seed: int = 28,
) -> dict[str, Any]:
    """Evaluate all 10 INTERP #28 blunder oracle signals with bootstrap CIs and paired contrasts."""
    joined: list[tuple[PlatosPlyRecord, Mapping[str, float]]] = []
    for rec in records:
        if rec.policy_entropy is None:
            continue
        sig = signals_by_fen4.get(rec.pre_fen4)
        if sig is None:
            continue
        joined.append((rec, sig))

    n = len(joined)
    if n == 0:
        return {"label": label, "n_positions": 0, "thresholds": {}}

    cp_loss = np.array([r.cp_loss_native for r, _ in joined], dtype=np.float64)
    predictors = _extract_signal_arrays(joined)

    feature_summary: dict[str, Any] = {}
    for name in SIGNAL_NAMES:
        arr = predictors[name]
        feature_summary[name] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median": float(np.median(arr)),
            "spearman_with_cp_loss_native": float(_spearman_rank_corr(arr, cp_loss)),
        }

    thresholds_out: dict[str, Any] = {}
    for t_idx, thr in enumerate(thresholds_cp):
        thr_key = f"blunder_ge_{int(thr)}cp"
        y = (cp_loss >= float(thr)).astype(np.int64)
        n_pos = int(np.sum(y == 1))
        base_rate = float(n_pos / float(n))

        pred_metrics: dict[str, Any] = {}
        for p_idx, name in enumerate(SIGNAL_NAMES):
            arr = predictors[name]
            auroc = compute_auroc(y, arr)
            auprc = compute_auprc(y, arr)
            auroc_lo, auroc_hi = _bootstrap_auroc_ci_fast(
                y, arr, n_boot=n_boot, seed=seed + t_idx * 100 + p_idx
            )
            auprc_lo, auprc_hi = _bootstrap_auprc_ci_fast(
                y, arr, n_boot=n_boot, seed=seed + 500 + t_idx * 100 + p_idx
            )
            pred_metrics[name] = {
                "auroc": auroc,
                "auroc_ci95": [auroc_lo, auroc_hi],
                "auprc": auprc,
                "auprc_ci95": [auprc_lo, auprc_hi],
                "auprc_lift_over_base_rate": float(auprc / base_rate) if base_rate > 0 else 1.0,
            }

        vs_entropy: dict[str, Any] = {}
        vs_kl_haar: dict[str, Any] = {}
        for p_idx, name in enumerate(SIGNAL_NAMES):
            arr = predictors[name]
            if name != "policy_entropy":
                vs_entropy[f"{name}_vs_policy_entropy"] = _paired_delta_auroc_fast(
                    y,
                    arr,
                    predictors["policy_entropy"],
                    n_boot=n_boot,
                    seed=seed + 1000 + t_idx * 100 + p_idx,
                )
            if name != "kl_haar_native":
                vs_kl_haar[f"{name}_vs_kl_haar_native"] = _paired_delta_auroc_fast(
                    y,
                    arr,
                    predictors["kl_haar_native"],
                    n_boot=n_boot,
                    seed=seed + 2000 + t_idx * 100 + p_idx,
                )

        best_signal = max(SIGNAL_NAMES, key=lambda k: pred_metrics[k]["auroc"])
        thresholds_out[thr_key] = {
            "threshold_cp": float(thr),
            "n_blunders": n_pos,
            "base_rate": base_rate,
            "best_signal": best_signal,
            "best_auroc": float(pred_metrics[best_signal]["auroc"]),
            "predictors": pred_metrics,
            "paired_vs_policy_entropy": vs_entropy,
            "paired_vs_kl_haar_native": vs_kl_haar,
        }

    return {
        "label": label,
        "n_positions": n,
        "mean_cp_loss_native": float(np.mean(cp_loss)),
        "feature_summary": feature_summary,
        "thresholds": thresholds_out,
    }


# ---------------------------------------------------------------------------
# 4. 50M Donor-Call / Selective-Override Gating Pareto Frontier
# ---------------------------------------------------------------------------


def compute_localized_gating_pareto(
    records: Sequence[PlatosPlyRecord],
    signals_by_fen4: Mapping[str, Mapping[str, float]],
    *,
    budgets: Sequence[float] = GATING_BUDGETS,
    n_random_trials: int = 200,
    seed: int = 28,
) -> dict[str, Any]:
    """Sweep gating budgets on 50M Procrustes plies across all localized & policy-KL signals."""
    joined: list[tuple[PlatosPlyRecord, Mapping[str, float]]] = []
    for rec in records:
        if rec.policy_entropy is None:
            continue
        sig = signals_by_fen4.get(rec.pre_fen4)
        if sig is None:
            continue
        joined.append((rec, sig))

    n = len(joined)
    if n == 0:
        return {"n_positions": 0, "budgets": list(budgets), "policies": {}, "best_by_budget": {}}

    deltas = np.array([r.delta_cp_override for r, _ in joined], dtype=np.float64)
    overrode = np.array([1 if r.overrode_move else 0 for r, _ in joined], dtype=np.int64)
    cp_nat = np.array([r.cp_loss_native for r, _ in joined], dtype=np.float64)
    cp_play = np.array([r.cp_loss_played for r, _ in joined], dtype=np.float64)

    rescued_150 = ((cp_nat >= 150.0) & (cp_play < 150.0)).astype(np.int64)
    collat_150 = ((cp_nat < 150.0) & (cp_play >= 150.0)).astype(np.int64)
    rescued_100 = ((cp_nat >= 100.0) & (cp_play < 100.0)).astype(np.int64)
    collat_100 = ((cp_nat < 100.0) & (cp_play >= 100.0)).astype(np.int64)

    predictors = _extract_signal_arrays(joined)
    full_total_delta_cp = float(np.sum(deltas))
    full_net_150 = int(np.sum(rescued_150) - np.sum(collat_150))
    full_net_100 = int(np.sum(rescued_100) - np.sum(collat_100))

    policies_out: dict[str, list[dict[str, Any]]] = {}
    for name in PARETO_SIGNAL_NAMES:
        score = predictors[name]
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

    # Random baseline (analytical expectation + Monte Carlo std)
    rng = np.random.default_rng(int(seed))
    random_rows: list[dict[str, Any]] = []
    for b in budgets:
        k = max(1, min(n, int(round(float(b) * n))))
        mc_tot_dcp = np.empty(int(n_random_trials), dtype=np.float64)
        mc_net150 = np.empty(int(n_random_trials), dtype=np.float64)
        for t in range(int(n_random_trials)):
            sel = rng.choice(n, size=k, replace=False)
            mc_tot_dcp[t] = float(np.sum(deltas[sel]))
            mc_net150[t] = float(np.sum(rescued_150[sel]) - np.sum(collat_150[sel]))
        exp_dcp = full_total_delta_cp * (k / float(n))
        exp_net150 = full_net_150 * (k / float(n))
        exp_net100 = full_net_100 * (k / float(n))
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
                "net_blunder_reduction_100cp": float(exp_net100),
            }
        )
    policies_out["random"] = random_rows

    # Identify best policy at each budget tier by total_delta_cp (and compare to entropy & d_plat_global)
    best_by_budget: dict[str, Any] = {}
    for b_idx, b in enumerate(budgets):
        b_key = f"budget_{int(round(float(b) * 100))}pct"
        candidates = list(PARETO_SIGNAL_NAMES)
        best_pol = max(candidates, key=lambda p: policies_out[p][b_idx]["total_delta_cp"])
        best_row = policies_out[best_pol][b_idx]
        ent_row = policies_out["policy_entropy"][b_idx]
        glob_row = policies_out["d_plat_global"][b_idx]
        kl_row = policies_out["kl_graft_native"][b_idx]
        rej_row = policies_out["graft_reject_prob"][b_idx]
        best_by_budget[b_key] = {
            "budget": float(b),
            "best_policy": best_pol,
            "best_total_delta_cp": float(best_row["total_delta_cp"]),
            "best_mean_delta_cp_per_ply": float(best_row["mean_delta_cp_per_ply"]),
            "best_fraction_of_full_gain": float(best_row["fraction_of_full_gain"]),
            "best_net_blunder_reduction_150cp": int(best_row["net_blunder_reduction_150cp"]),
            "kl_graft_native_total_delta_cp": float(kl_row["total_delta_cp"]),
            "kl_graft_native_net_150cp": int(kl_row["net_blunder_reduction_150cp"]),
            "graft_reject_prob_total_delta_cp": float(rej_row["total_delta_cp"]),
            "graft_reject_prob_net_150cp": int(rej_row["net_blunder_reduction_150cp"]),
            "policy_entropy_total_delta_cp": float(ent_row["total_delta_cp"]),
            "policy_entropy_net_150cp": int(ent_row["net_blunder_reduction_150cp"]),
            "d_plat_global_total_delta_cp": float(glob_row["total_delta_cp"]),
            "d_plat_global_net_150cp": int(glob_row["net_blunder_reduction_150cp"]),
            "kl_beats_entropy": bool(kl_row["total_delta_cp"] > ent_row["total_delta_cp"]),
            "kl_beats_d_plat_global": bool(kl_row["total_delta_cp"] > glob_row["total_delta_cp"]),
            "reject_prob_beats_entropy": bool(
                rej_row["total_delta_cp"] > ent_row["total_delta_cp"]
            ),
        }

    return {
        "n_positions": n,
        "full_total_delta_cp": full_total_delta_cp,
        "full_mean_delta_cp_per_ply": float(full_total_delta_cp / float(n)),
        "full_net_blunder_reduction_150cp": full_net_150,
        "full_net_blunder_reduction_100cp": full_net_100,
        "budgets": [float(b) for b in budgets],
        "policies": policies_out,
        "best_by_budget": best_by_budget,
    }


# ---------------------------------------------------------------------------
# 5. Top-level orchestrator & compact summary
# ---------------------------------------------------------------------------


def run_interp28_analysis(
    *,
    sampled_50m_records: Sequence[PlatosPlyRecord],
    sampled_1m_records: Sequence[PlatosPlyRecord],
    signals_50m_by_fen4: Mapping[str, Mapping[str, float]],
    signals_1m_by_fen4: Mapping[str, Mapping[str, float]],
    graft_config: Mapping[str, Any] | None = None,
    n_boot: int = 2000,
    seed: int = 28,
) -> dict[str, Any]:
    """Run INTERP #28 analysis (50M & 1M localized blunder oracles + 50M gating Pareto)."""
    oracle_50m = evaluate_localized_blunder_oracle(
        sampled_50m_records,
        signals_50m_by_fen4,
        label="50m_match1_procrustes_arm_a",
        n_boot=n_boot,
        seed=seed,
    )
    oracle_1m = evaluate_localized_blunder_oracle(
        sampled_1m_records,
        signals_1m_by_fen4,
        label="1m_match1_procrustes_arm_a",
        n_boot=n_boot,
        seed=seed + 5000,
    )
    pareto_50m = compute_localized_gating_pareto(
        sampled_50m_records,
        signals_50m_by_fen4,
        budgets=GATING_BUDGETS,
        seed=seed,
    )

    report = {
        "experiment": "INTERP #28: Localized Square-Level Platonic Disagreement & Grafted Policy-Head KL Blunder Oracle",
        "repo_root": ".",
        "compute_cost_usd": 0.0,
        "graft_config": dict(graft_config or {}),
        "totals": {
            "n_50m_unique_fen4": oracle_50m["n_positions"],
            "n_1m_unique_fen4": oracle_1m["n_positions"],
        },
        "oracle_50m": oracle_50m,
        "oracle_1m": oracle_1m,
        "pareto_50m": pareto_50m,
    }

    clean = sanitize_for_json(report)
    path_errors = verify_no_forbidden_paths(clean)
    nan_errors = verify_no_nan_inf(clean)
    clean["hygiene_passed"] = bool(len(path_errors) == 0 and len(nan_errors) == 0)
    if not clean["hygiene_passed"]:
        raise ValueError(f"INTERP #28 hygiene check failed: paths={path_errors}, nans={nan_errors}")
    return clean


def build_compact_interp28_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact executive summary JSON from the full INTERP #28 report."""

    def _compact_oracle(oracle_block: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"n_positions": oracle_block.get("n_positions", 0)}
        for thr_key, tdata in oracle_block.get("thresholds", {}).items():
            preds = tdata.get("predictors", {})
            vs_ent = tdata.get("paired_vs_policy_entropy", {})
            vs_haar = tdata.get("paired_vs_kl_haar_native", {})
            out[thr_key] = {
                "n_blunders": tdata.get("n_blunders", 0),
                "base_rate": tdata.get("base_rate", 0.0),
                "best_signal": tdata.get("best_signal", ""),
                "best_auroc": tdata.get("best_auroc", 0.5),
                "auroc": {k: preds[k]["auroc"] for k in SIGNAL_NAMES if k in preds},
                "auroc_ci95": {k: preds[k]["auroc_ci95"] for k in SIGNAL_NAMES if k in preds},
                "auprc": {k: preds[k]["auprc"] for k in SIGNAL_NAMES if k in preds},
                "paired_vs_policy_entropy": {
                    k: {
                        "delta_auroc": v.get("delta_auroc", 0.0),
                        "p_two_sided": v.get("p_two_sided", 1.0),
                    }
                    for k, v in vs_ent.items()
                },
                "paired_vs_kl_haar_native": {
                    k: {
                        "delta_auroc": v.get("delta_auroc", 0.0),
                        "p_two_sided": v.get("p_two_sided", 1.0),
                    }
                    for k, v in vs_haar.items()
                },
            }
        return out

    summary = {
        "experiment": report["experiment"],
        "repo_root": ".",
        "compute_cost_usd": report["compute_cost_usd"],
        "hygiene_passed": report["hygiene_passed"],
        "graft_config": report.get("graft_config", {}),
        "totals": report["totals"],
        "oracle_50m": _compact_oracle(report["oracle_50m"]),
        "oracle_1m": _compact_oracle(report["oracle_1m"]),
        "pareto_50m_best_by_budget": report["pareto_50m"].get("best_by_budget", {}),
        "pareto_50m_full_total_delta_cp": report["pareto_50m"].get("full_total_delta_cp", 0.0),
        "pareto_50m_full_net_150cp": report["pareto_50m"].get(
            "full_net_blunder_reduction_150cp", 0
        ),
    }
    clean = sanitize_for_json(summary)
    if verify_no_forbidden_paths(clean) or verify_no_nan_inf(clean):
        raise ValueError("INTERP #28 compact summary failed hygiene check")
    return clean
