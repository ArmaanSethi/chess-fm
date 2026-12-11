"""INTERP #30: Platonic Alignment & Move-Square Geometry of Loop-50M PLN vs Base Loop-50M & Dense-58M.

Pure, deterministic, float64-based analysis library unifying two core pillars of LoopChess:
  1. **PLN Stability (Poisson Log-Normal randomized-horizon training, R=12)** vs fixed-horizon
     baseline ``Loop-50M`` (R=8) and dense reference ``Dense-58M`` (L12).
  2. **Plato's Key Orthogonal Procrustes Geometry & Move-Square Blunder Detection**:
     - (A) ``Dense-58M L12 -> Loop-50M PLN`` across loop depths ``r in [4, 6, 8, 12]``
     - (B) ``Dense-58M L12 -> Loop-50M base`` across loop depths ``r in [4, 8]`` on the
       exact same disjoint calibration/eval FEN4 splits (100% paired apples-to-apples).
     - (C) ``Loop-50M base r4 -> Loop-50M PLN r4`` (same-family looped-to-looped rotation
       vs manifold warp decomposition).
     - (D) INTERP #28/#29 localized ``d_plat_move_sq`` blunder-detection oracle on
       ``Loop-50M PLN`` comparing ``d_plat_move_sq`` vs ``d_plat_global`` vs
       ``policy_entropy`` vs ``graft_reject_prob`` (plus 3-seed Haar controls).

All statistical routines run in float64 with strict zero-leakage FEN4 split assertions,
exact orthogonality error checks (``ortho_err < 1e-12``), and zero-NaN / zero-devbox-path
report sanitization.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import chess
import numpy as np

from chessfm.chess_transformer.move_vocab import (
    IDX_TO_MOVE,
    flip_move_uci,
    legal_move_mask,
)
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp25 import _spearman_rank_corr
from chessfm.interp.interp27 import compute_auprc, compute_auroc
from chessfm.interp.interp28 import (
    _bootstrap_auprc_ci_fast,
    _bootstrap_auroc_ci_fast,
    _paired_delta_auroc_fast,
    compute_policy_divergence_metrics,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import (
    PlatosKeyTransform,
    compute_orthogonality_error,
    compute_reconstruction_metrics,
    fit_platos_key,
    fit_random_orthogonal_key,
)

DEFAULT_N_CALIB: int = 250
DEFAULT_N_EVAL: int = 200
DEFAULT_GRAFT_ALPHA: float = 0.6
DEFAULT_HAAR_SEEDS: tuple[int, ...] = (101, 202, 303)
DEFAULT_ORTHO_TOL: float = 1e-12
PLN_DEPTHS: tuple[int, ...] = (4, 6, 8, 12)
BASE_DEPTHS: tuple[int, ...] = (4, 8)
ORACLE_THRESHOLDS_CP: tuple[float, ...] = (100.0, 150.0)

ORACLE_SIGNAL_ORDER: tuple[str, ...] = (
    "d_plat_move_sq",
    "d_plat_global",
    "d_plat_max",
    "d_plat_top4",
    "policy_entropy",
    "graft_reject_prob",
    "kl_graft_native",
    "js_graft_native",
    "d_haar_move_sq",
    "kl_haar_native",
)


# ---------------------------------------------------------------------------
# 1. Zero-leakage phase-stratified FEN4 splitting
# ---------------------------------------------------------------------------


def canonical_fen4(fen: str) -> str:
    """Return the canonical 4-field FEN key ``board stm castling ep``."""
    parts = fen.strip().split()
    if len(parts) < 4:
        raise ValueError(f"FEN must have at least 4 fields, got: {fen!r}")
    return " ".join(parts[:4])


def classify_fen_phase(fen: str) -> str:
    """Classify a FEN into ``opening``, ``middlegame``, or ``endgame`` by non-pawn pieces."""
    board = chess.Board(fen if len(fen.split()) >= 6 else f"{canonical_fen4(fen)} 0 1")
    non_pawn_pieces = sum(
        1
        for sq in chess.SQUARES
        if (piece := board.piece_at(sq)) is not None
        and piece.piece_type not in (chess.PAWN, chess.KING)
    )
    if non_pawn_pieces >= 12:
        return "opening"
    if non_pawn_pieces >= 6:
        return "middlegame"
    return "endgame"


def select_disjoint_fen4_splits(
    fen4_pool: Sequence[str],
    *,
    n_calib: int = DEFAULT_N_CALIB,
    n_eval: int = DEFAULT_N_EVAL,
    seed: int = 30,
) -> dict[str, Any]:
    """Deterministically sample strictly disjoint phase-stratified calibration & eval FEN4s.

    Filters out invalid or terminal positions (requiring ``>= 2`` legal moves so top-1
    choices and policy entropy are non-degenerate), deduplicates by canonical 4-field FEN,
    and verifies ``len(set(calib) & set(eval)) == 0``.
    """
    if n_calib <= 0 or n_eval <= 0:
        raise ValueError(f"n_calib and n_eval must be positive, got ({n_calib}, {n_eval})")

    seen: set[str] = set()
    by_phase: dict[str, list[str]] = {"opening": [], "middlegame": [], "endgame": []}
    for raw in fen4_pool:
        try:
            f4 = canonical_fen4(str(raw))
        except ValueError:
            continue
        if f4 in seen:
            continue
        try:
            board = chess.Board(f"{f4} 0 1")
        except ValueError:
            continue
        if board.is_game_over() or board.legal_moves.count() < 2:
            continue
        seen.add(f4)
        phase = classify_fen_phase(f4)
        by_phase[phase].append(f4)

    total_needed = int(n_calib) + int(n_eval)
    total_valid = sum(len(v) for v in by_phase.values())
    if total_valid < total_needed:
        raise ValueError(f"Not enough valid unique FEN4s: need {total_needed}, found {total_valid}")

    rng = np.random.default_rng(int(seed))
    for phase in ("opening", "middlegame", "endgame"):
        by_phase[phase].sort()
        order = rng.permutation(len(by_phase[phase]))
        by_phase[phase] = [by_phase[phase][int(i)] for i in order]

    # Allocate targets proportionally across phases (balanced when pool permits)
    phases = ("opening", "middlegame", "endgame")
    selected_calib: list[str] = []
    selected_eval: list[str] = []
    phase_counts_calib: dict[str, int] = {p: 0 for p in phases}
    phase_counts_eval: dict[str, int] = {p: 0 for p in phases}

    # Target equal 1/3 share per phase, capping by availability, then fill remainder
    def _allocate(total_k: int, avail: dict[str, list[str]]) -> dict[str, int]:
        quotas = {p: 0 for p in phases}
        rem = total_k
        while rem > 0:
            eligible = [p for p in phases if quotas[p] < len(avail[p])]
            if not eligible:
                break
            step = max(1, rem // len(eligible))
            progressed = False
            for p in eligible:
                take = min(step, len(avail[p]) - quotas[p], rem)
                if take > 0:
                    quotas[p] += take
                    rem -= take
                    progressed = True
                if rem == 0:
                    break
            if not progressed:
                break
        return quotas

    total_quotas = _allocate(total_needed, by_phase)
    calib_quotas: dict[str, int] = {}
    eval_quotas: dict[str, int] = {}
    frac = float(n_calib) / float(total_needed)
    for p in phases:
        q = total_quotas[p]
        qc = int(round(q * frac))
        qc = max(0, min(q, qc))
        calib_quotas[p] = qc
        eval_quotas[p] = q - qc

    # Rebalance rounding drift so sums match n_calib and n_eval exactly
    while sum(calib_quotas.values()) < n_calib:
        for p in phases:
            if eval_quotas[p] > 0 and sum(calib_quotas.values()) < n_calib:
                calib_quotas[p] += 1
                eval_quotas[p] -= 1
    while sum(calib_quotas.values()) > n_calib:
        for p in phases:
            if calib_quotas[p] > 0 and sum(calib_quotas.values()) > n_calib:
                calib_quotas[p] -= 1
                eval_quotas[p] += 1

    for p in phases:
        qc = calib_quotas[p]
        qe = eval_quotas[p]
        selected_calib.extend(by_phase[p][:qc])
        selected_eval.extend(by_phase[p][qc : qc + qe])
        phase_counts_calib[p] = qc
        phase_counts_eval[p] = qe

    overlap = set(selected_calib) & set(selected_eval)
    if overlap:
        raise AssertionError(f"Zero-leakage violation: {len(overlap)} overlapping FEN4s")
    if len(selected_calib) != n_calib or len(selected_eval) != n_eval:
        raise AssertionError(
            f"Split size mismatch: got ({len(selected_calib)}, {len(selected_eval)}), "
            f"expected ({n_calib}, {n_eval})"
        )

    return {
        "calib_fen4s": selected_calib,
        "eval_fen4s": selected_eval,
        "n_calib": len(selected_calib),
        "n_eval": len(selected_eval),
        "overlap_count": 0,
        "phase_counts_calib": phase_counts_calib,
        "phase_counts_eval": phase_counts_eval,
        "pool_valid_unique": total_valid,
        "seed": int(seed),
    }


# ---------------------------------------------------------------------------
# 2. Orthogonal rotation geometry & Procrustes + 3-seed Haar alignment
# ---------------------------------------------------------------------------


def compute_rotation_geometry(rotation: np.ndarray, *, eps: float = 1e-12) -> dict[str, float]:
    """Quantify how much an orthogonal Procrustes map ``R`` rotates vs preserves the basis.

    For square ``R`` (``D x D``), computes:
      - ``ortho_err``: ``||R^T R - I||_F``
      - ``det_sign``: ``+1.0`` (proper rotation) or ``-1.0`` (reflection)
      - ``trace_normalized``: ``trace(R) / D`` (1.0 = identity, 0.0 = Haar random)
      - ``frobenius_dist_from_identity``: ``||R - I||_F / sqrt(2 * D)`` in ``[0, sqrt(2)]``
      - ``mean_rotation_angle_deg`` / ``median_rotation_angle_deg``: principal rotation
        angles in ``[0, 180]`` degrees from eigenvalues ``exp(i * theta)`` of ``R``.
    """
    r_mat = np.asarray(rotation, dtype=np.float64)
    if r_mat.ndim != 2:
        raise ValueError(f"Expected 2D rotation matrix, got shape {r_mat.shape}")
    ortho_err = float(compute_orthogonality_error(r_mat))
    d_in, d_out = r_mat.shape
    if d_in != d_out:
        return {
            "ortho_err": ortho_err,
            "is_square": 0.0,
            "d_in": float(d_in),
            "d_out": float(d_out),
        }

    eye = np.eye(d_in, dtype=np.float64)
    sign, _ = np.linalg.slogdet(r_mat)
    trace_norm = float(np.trace(r_mat) / float(d_in))
    frob_id = float(np.linalg.norm(r_mat - eye, ord="fro") / math.sqrt(2.0 * float(d_in)))
    eigvals = np.linalg.eigvals(r_mat)
    angles_deg = np.abs(np.angle(eigvals)) * (180.0 / math.pi)
    return {
        "ortho_err": ortho_err,
        "is_square": 1.0,
        "det_sign": float(1.0 if sign >= 0.0 else -1.0),
        "trace_normalized": trace_norm,
        "frobenius_dist_from_identity": frob_id,
        "mean_rotation_angle_deg": float(np.mean(angles_deg)),
        "median_rotation_angle_deg": float(np.median(angles_deg)),
        "max_rotation_angle_deg": float(np.max(angles_deg)),
    }


def fit_and_eval_alignment_pair(
    h_donor_calib: np.ndarray,
    h_recip_calib: np.ndarray,
    h_donor_eval: np.ndarray,
    h_recip_eval: np.ndarray,
    *,
    haar_seeds: Sequence[int] = DEFAULT_HAAR_SEEDS,
    ortho_tol: float = DEFAULT_ORTHO_TOL,
) -> tuple[dict[str, Any], PlatosKeyTransform, list[PlatosKeyTransform]]:
    """Fit exact orthogonal Procrustes + multi-seed Haar controls and score on held-out eval.

    Verifies ``ortho_err < ortho_tol`` (default ``1e-12``) for both Procrustes and every
    Haar random orthogonal control.
    """
    hd_cal = np.asarray(h_donor_calib, dtype=np.float64)
    hr_cal = np.asarray(h_recip_calib, dtype=np.float64)
    hd_ev = np.asarray(h_donor_eval, dtype=np.float64)
    hr_ev = np.asarray(h_recip_eval, dtype=np.float64)

    pk = fit_platos_key(hd_cal, hr_cal)
    if pk.orthogonality_error >= ortho_tol:
        raise ValueError(
            f"Procrustes orthogonality error {pk.orthogonality_error:.3e} >= {ortho_tol:.1e}"
        )

    pred_ev = np.asarray(pk.transform(hd_ev), dtype=np.float64)
    ev_metrics = compute_reconstruction_metrics(pred_ev, hr_ev)
    rot_geom = compute_rotation_geometry(pk.rotation)

    # Also compute unaligned (identity) baseline when dimensions match
    identity_metrics: dict[str, float] | None = None
    if hd_ev.shape == hr_ev.shape:
        identity_metrics = compute_reconstruction_metrics(hd_ev, hr_ev)

    haar_keys: list[PlatosKeyTransform] = []
    haar_per_seed: list[dict[str, Any]] = []
    for s in haar_seeds:
        hk = fit_random_orthogonal_key(hd_cal, hr_cal, seed=int(s), match_norm=True)
        if hk.orthogonality_error >= ortho_tol:
            raise ValueError(
                f"Haar seed={s} orthogonality error {hk.orthogonality_error:.3e} >= {ortho_tol:.1e}"
            )
        h_pred = np.asarray(hk.transform(hd_ev), dtype=np.float64)
        hm = compute_reconstruction_metrics(h_pred, hr_ev)
        haar_keys.append(hk)
        haar_per_seed.append(
            {
                "seed": int(s),
                "scale": float(hk.scale),
                "ortho_err": float(hk.orthogonality_error),
                "fit_r2": float(hk.fit_r2),
                "fit_cosine": float(hk.fit_cosine),
                "heldout_r2": float(hm["r2"]),
                "heldout_cosine": float(hm["cosine"]),
            }
        )

    haar_r2s = np.array([h["heldout_r2"] for h in haar_per_seed], dtype=np.float64)
    haar_cos = np.array([h["heldout_cosine"] for h in haar_per_seed], dtype=np.float64)
    haar_mean_r2 = float(np.mean(haar_r2s)) if haar_r2s.size else 0.0
    haar_std_r2 = float(np.std(haar_r2s)) if haar_r2s.size else 0.0
    haar_mean_cos = float(np.mean(haar_cos)) if haar_cos.size else 0.0
    haar_std_cos = float(np.std(haar_cos)) if haar_cos.size else 0.0

    summary = {
        "n_calib": int(hd_cal.shape[0]),
        "n_eval": int(hd_ev.shape[0]),
        "d_donor": int(pk.d_donor),
        "d_recipient": int(pk.d_recipient),
        "procrustes": {
            "scale": float(pk.scale),
            "ortho_err": float(pk.orthogonality_error),
            "ortho_verified": bool(pk.orthogonality_error < ortho_tol),
            "fit_r2": float(pk.fit_r2),
            "fit_cosine": float(pk.fit_cosine),
            "heldout_r2": float(ev_metrics["r2"]),
            "heldout_cosine": float(ev_metrics["cosine"]),
            "rotation_geometry": rot_geom,
        },
        "identity_baseline": (
            {
                "heldout_r2": float(identity_metrics["r2"]),
                "heldout_cosine": float(identity_metrics["cosine"]),
            }
            if identity_metrics is not None
            else None
        ),
        "haar_control": {
            "n_seeds": len(haar_per_seed),
            "seeds": [int(s) for s in haar_seeds],
            "heldout_r2_mean": haar_mean_r2,
            "heldout_r2_std": haar_std_r2,
            "heldout_cosine_mean": haar_mean_cos,
            "heldout_cosine_std": haar_std_cos,
            "max_ortho_err": float(max((h["ortho_err"] for h in haar_per_seed), default=0.0)),
            "per_seed": haar_per_seed,
        },
        "r2_advantage_over_haar": float(ev_metrics["r2"] - haar_mean_r2),
        "cosine_advantage_over_haar": float(ev_metrics["cosine"] - haar_mean_cos),
    }
    return summary, pk, haar_keys


# ---------------------------------------------------------------------------
# 3. Post-graft policy divergence, move agreement & Stockfish CP delta
# ---------------------------------------------------------------------------


def decode_top1_legal_move(
    logits: np.ndarray,
    board: chess.Board,
    *,
    flipped: bool = True,
) -> str:
    """Decode the highest-logit legal move in real (unflipped) UCI coordinates."""
    mask = legal_move_mask(board, flipped=flipped)
    legal_indices = np.flatnonzero(mask)
    if legal_indices.size == 0:
        raise ValueError(f"No legal moves for FEN: {board.fen()}")
    z = np.asarray(logits, dtype=np.float64)[legal_indices]
    best_vocab_idx = int(legal_indices[int(np.argmax(z))])
    canon_uci = IDX_TO_MOVE[best_vocab_idx]
    should_flip = bool(flipped) and (board.turn == chess.BLACK)
    return flip_move_uci(canon_uci) if should_flip else canon_uci


def _bootstrap_mean_ci(
    values: np.ndarray, *, n_boot: int = 2000, seed: int = 30
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or n_boot <= 0:
        m = float(np.mean(arr)) if arr.size else 0.0
        return m, m
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate_graft_policy_and_cp(
    fen4s_eval: Sequence[str],
    logits_native: np.ndarray,
    logits_grafted: np.ndarray,
    cp_loss_native: np.ndarray,
    cp_loss_grafted: np.ndarray,
    *,
    native_moves_uci: Sequence[str] | None = None,
    grafted_moves_uci: Sequence[str] | None = None,
    donor_moves_uci: Sequence[str] | None = None,
    flipped: bool = True,
    n_boot: int = 2000,
    seed: int = 30,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute post-graft policy KL/JS, top-1 move agreement, and Stockfish CP delta.

    Convention: ``delta_cp_graft = cp_loss_native - cp_loss_grafted`` so positive values
    indicate the graft *improved* move quality (reduced centipawn loss vs native).
    """
    n = len(fen4s_eval)
    if n == 0:
        raise ValueError("fen4s_eval must be non-empty")

    z_nat = np.asarray(logits_native, dtype=np.float64)
    z_gr = np.asarray(logits_grafted, dtype=np.float64)
    cp_nat = np.asarray(cp_loss_native, dtype=np.float64)
    cp_gr = np.asarray(cp_loss_grafted, dtype=np.float64)
    if not (z_nat.shape[0] == z_gr.shape[0] == cp_nat.shape[0] == cp_gr.shape[0] == n):
        raise ValueError("Mismatched eval array lengths in evaluate_graft_policy_and_cp")

    kls = np.empty(n, dtype=np.float64)
    jss = np.empty(n, dtype=np.float64)
    rejects = np.empty(n, dtype=np.float64)
    entropies = np.empty(n, dtype=np.float64)
    agree_nat = np.empty(n, dtype=np.float64)
    agree_don = np.empty(n, dtype=np.float64) if donor_moves_uci is not None else None

    for i, f4 in enumerate(fen4s_eval):
        board = chess.Board(f"{canonical_fen4(f4)} 0 1")
        m_nat = (
            str(native_moves_uci[i])
            if native_moves_uci is not None
            else decode_top1_legal_move(z_nat[i], board, flipped=flipped)
        )
        m_gr = (
            str(grafted_moves_uci[i])
            if grafted_moves_uci is not None
            else decode_top1_legal_move(z_gr[i], board, flipped=flipped)
        )
        div = compute_policy_divergence_metrics(z_nat[i], z_gr[i], board, m_nat, flipped=flipped)
        kls[i] = div["kl_graft_native"]
        jss[i] = div["js_graft_native"]
        rejects[i] = div["graft_reject_prob"]
        entropies[i] = div["policy_entropy_recomputed"]
        agree_nat[i] = 1.0 if m_gr == m_nat else 0.0
        if agree_don is not None and donor_moves_uci is not None:
            agree_don[i] = 1.0 if m_gr == str(donor_moves_uci[i]) else 0.0

    delta_cp = cp_nat - cp_gr
    ci_lo, ci_hi = _bootstrap_mean_ci(delta_cp, n_boot=n_boot, seed=seed)
    override_mask = agree_nat < 0.5
    n_overrides = int(np.sum(override_mask))
    mean_dcp_override = float(np.mean(delta_cp[override_mask])) if n_overrides > 0 else 0.0

    rescued_100 = int(np.sum((cp_nat >= 100.0) & (cp_gr < 100.0)))
    collat_100 = int(np.sum((cp_nat < 100.0) & (cp_gr >= 100.0)))
    rescued_150 = int(np.sum((cp_nat >= 150.0) & (cp_gr < 150.0)))
    collat_150 = int(np.sum((cp_nat < 150.0) & (cp_gr >= 150.0)))

    summary: dict[str, Any] = {
        "n_eval": n,
        "policy_kl_mean": float(np.mean(kls)),
        "policy_kl_median": float(np.median(kls)),
        "policy_js_mean": float(np.mean(jss)),
        "graft_reject_prob_mean": float(np.mean(rejects)),
        "native_policy_entropy_mean": float(np.mean(entropies)),
        "top1_agree_native": float(np.mean(agree_nat)),
        "top1_agree_donor": float(np.mean(agree_don)) if agree_don is not None else None,
        "override_rate": float(n_overrides / float(n)),
        "n_overrides": n_overrides,
        "cp_loss_native_mean": float(np.mean(cp_nat)),
        "cp_loss_grafted_mean": float(np.mean(cp_gr)),
        "sf_cp_delta_mean": float(np.mean(delta_cp)),
        "sf_cp_delta_median": float(np.median(delta_cp)),
        "sf_cp_delta_ci95_lo": ci_lo,
        "sf_cp_delta_ci95_hi": ci_hi,
        "sf_cp_delta_on_overrides_mean": mean_dcp_override,
        "n_native_blunders_100cp": int(np.sum(cp_nat >= 100.0)),
        "n_native_blunders_150cp": int(np.sum(cp_nat >= 150.0)),
        "net_blunder_reduction_100cp": int(rescued_100 - collat_100),
        "net_blunder_reduction_150cp": int(rescued_150 - collat_150),
    }
    per_pos = {
        "kl_graft_native": kls,
        "js_graft_native": jss,
        "graft_reject_prob": rejects,
        "policy_entropy": entropies,
        "top1_agree_native": agree_nat,
        "delta_cp_graft": delta_cp,
    }
    return summary, per_pos


def summarize_haar_graft_controls(
    haar_graft_summaries: Sequence[Mapping[str, Any]],
    procrustes_graft_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Aggregate 3-seed Haar post-graft metrics and compare against Procrustes."""
    if not haar_graft_summaries:
        return {"n_seeds": 0}

    def _agg(key: str) -> tuple[float, float]:
        vals = np.array([float(h[key]) for h in haar_graft_summaries], dtype=np.float64)
        return float(np.mean(vals)), float(np.std(vals))

    kl_m, kl_s = _agg("policy_kl_mean")
    top1_m, top1_s = _agg("top1_agree_native")
    cp_loss_m, cp_loss_s = _agg("cp_loss_grafted_mean")
    dcp_m, dcp_s = _agg("sf_cp_delta_mean")

    pk_kl = float(procrustes_graft_summary["policy_kl_mean"])
    pk_top1 = float(procrustes_graft_summary["top1_agree_native"])
    pk_dcp = float(procrustes_graft_summary["sf_cp_delta_mean"])

    return {
        "n_seeds": len(haar_graft_summaries),
        "policy_kl_mean": kl_m,
        "policy_kl_std": kl_s,
        "top1_agree_native_mean": top1_m,
        "top1_agree_native_std": top1_s,
        "cp_loss_grafted_mean": cp_loss_m,
        "cp_loss_grafted_std": cp_loss_s,
        "sf_cp_delta_mean": dcp_m,
        "sf_cp_delta_std": dcp_s,
        "procrustes_vs_haar": {
            "kl_diff_pk_minus_haar": float(pk_kl - kl_m),
            "kl_ratio_pk_over_haar": float(pk_kl / max(kl_m, 1e-12)),
            "top1_agree_diff_pk_minus_haar": float(pk_top1 - top1_m),
            "sf_cp_delta_diff_pk_minus_haar": float(pk_dcp - dcp_m),
        },
        "per_seed": [dict(h) for h in haar_graft_summaries],
    }


# ---------------------------------------------------------------------------
# 4. Localized d_plat_move_sq blunder-detection oracle on Loop-50M PLN
# ---------------------------------------------------------------------------


def evaluate_pln_blunder_oracle(
    cp_loss_native: np.ndarray,
    signals: Mapping[str, np.ndarray],
    *,
    label: str = "loop_50m_pln_r4_oracle",
    thresholds_cp: Sequence[float] = ORACLE_THRESHOLDS_CP,
    n_boot: int = 2000,
    seed: int = 30,
) -> dict[str, Any]:
    """Evaluate blunder-detection AUROC, AUPRC, Spearman rho, and paired Delta-AUROC tests."""
    cp_arr = np.asarray(cp_loss_native, dtype=np.float64)
    n = int(cp_arr.size)
    if n == 0:
        raise ValueError("cp_loss_native must be non-empty")

    ordered_names = [k for k in ORACLE_SIGNAL_ORDER if k in signals]
    for k in signals:
        if k not in ordered_names:
            ordered_names.append(k)

    sig_arrays: dict[str, np.ndarray] = {}
    for name in ordered_names:
        arr = np.asarray(signals[name], dtype=np.float64)
        if arr.shape != (n,):
            raise ValueError(f"Signal {name!r} has shape {arr.shape}, expected ({n},)")
        sig_arrays[name] = arr

    spearman_with_cp: dict[str, float] = {
        name: float(_spearman_rank_corr(sig_arrays[name], cp_arr)) for name in ordered_names
    }

    by_threshold: dict[str, Any] = {}
    for t_idx, thr in enumerate(thresholds_cp):
        t_key = f"blunder_ge_{int(round(float(thr)))}cp"
        y = (cp_arr >= float(thr)).astype(np.int64)
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        base_rate = float(n_pos / float(n))

        per_signal: dict[str, Any] = {}
        for s_idx, name in enumerate(ordered_names):
            sc = sig_arrays[name]
            auroc = float(compute_auroc(y, sc))
            auprc = float(compute_auprc(y, sc))
            auroc_lo, auroc_hi = _bootstrap_auroc_ci_fast(
                y, sc, n_boot=n_boot, seed=int(seed) + 100 * t_idx + s_idx
            )
            auprc_lo, auprc_hi = _bootstrap_auprc_ci_fast(
                y, sc, n_boot=n_boot, seed=int(seed) + 5000 + 100 * t_idx + s_idx
            )
            per_signal[name] = {
                "auroc": auroc,
                "auroc_ci95_lo": auroc_lo,
                "auroc_ci95_hi": auroc_hi,
                "auprc": auprc,
                "auprc_ci95_lo": auprc_lo,
                "auprc_ci95_hi": auprc_hi,
                "auprc_lift": float(auprc / base_rate) if base_rate > 0.0 else 0.0,
                "spearman_rho_cp_loss": spearman_with_cp[name],
                "mean": float(np.mean(sc)),
                "std": float(np.std(sc)),
            }

        paired_tests: dict[str, Any] = {}
        pairs_to_test = [
            ("d_plat_move_sq_vs_d_plat_global", "d_plat_move_sq", "d_plat_global"),
            ("d_plat_move_sq_vs_policy_entropy", "d_plat_move_sq", "policy_entropy"),
            ("d_plat_move_sq_vs_d_haar_move_sq", "d_plat_move_sq", "d_haar_move_sq"),
            ("graft_reject_prob_vs_policy_entropy", "graft_reject_prob", "policy_entropy"),
            ("graft_reject_prob_vs_d_plat_move_sq", "graft_reject_prob", "d_plat_move_sq"),
            ("d_plat_move_sq_vs_kl_graft_native", "d_plat_move_sq", "kl_graft_native"),
        ]
        for p_idx, (pkey, sa, sb) in enumerate(pairs_to_test):
            if sa in sig_arrays and sb in sig_arrays:
                paired_tests[pkey] = _paired_delta_auroc_fast(
                    y,
                    sig_arrays[sa],
                    sig_arrays[sb],
                    n_boot=n_boot,
                    seed=int(seed) + 9000 + 100 * t_idx + p_idx,
                )

        best_signal = max(ordered_names, key=lambda k: per_signal[k]["auroc"])
        by_threshold[t_key] = {
            "threshold_cp": float(thr),
            "n_eval": n,
            "n_blunders": n_pos,
            "n_non_blunders": n_neg,
            "blunder_rate": base_rate,
            "best_signal_by_auroc": best_signal,
            "best_auroc": float(per_signal[best_signal]["auroc"]),
            "signals": per_signal,
            "paired_tests": paired_tests,
        }

    return {
        "label": label,
        "n_eval": n,
        "cp_loss_native_mean": float(np.mean(cp_arr)),
        "cp_loss_native_median": float(np.median(cp_arr)),
        "spearman_with_cp_loss": spearman_with_cp,
        "by_threshold": by_threshold,
    }


# ---------------------------------------------------------------------------
# 5. Paired PLN vs Base comparison & compact summary
# ---------------------------------------------------------------------------


def compare_pln_vs_base_paired(
    dense_to_pln: Mapping[str, Mapping[str, Any]],
    dense_to_base: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare ``Dense-58M L12 -> Loop-50M PLN`` vs ``Loop-50M base`` on identical FEN4 splits."""

    def _diff_entry(pln_entry: Mapping[str, Any], base_entry: Mapping[str, Any]) -> dict[str, Any]:
        p_al = pln_entry["alignment"]["procrustes"]
        b_al = base_entry["alignment"]["procrustes"]
        p_gr = pln_entry["graft_procrustes"]
        b_gr = base_entry["graft_procrustes"]
        return {
            "pln_heldout_r2": float(p_al["heldout_r2"]),
            "base_heldout_r2": float(b_al["heldout_r2"]),
            "delta_r2_pln_minus_base": float(p_al["heldout_r2"] - b_al["heldout_r2"]),
            "pln_heldout_cosine": float(p_al["heldout_cosine"]),
            "base_heldout_cosine": float(b_al["heldout_cosine"]),
            "delta_cosine_pln_minus_base": float(p_al["heldout_cosine"] - b_al["heldout_cosine"]),
            "pln_policy_kl": float(p_gr["policy_kl_mean"]),
            "base_policy_kl": float(b_gr["policy_kl_mean"]),
            "delta_policy_kl_pln_minus_base": float(
                p_gr["policy_kl_mean"] - b_gr["policy_kl_mean"]
            ),
            "pln_top1_agree_native": float(p_gr["top1_agree_native"]),
            "base_top1_agree_native": float(b_gr["top1_agree_native"]),
            "delta_top1_agree_pln_minus_base": float(
                p_gr["top1_agree_native"] - b_gr["top1_agree_native"]
            ),
            "pln_sf_cp_delta": float(p_gr["sf_cp_delta_mean"]),
            "base_sf_cp_delta": float(b_gr["sf_cp_delta_mean"]),
            "delta_sf_cp_delta_pln_minus_base": float(
                p_gr["sf_cp_delta_mean"] - b_gr["sf_cp_delta_mean"]
            ),
        }

    out: dict[str, Any] = {}
    for shared_depth in ("r4", "r8"):
        if shared_depth in dense_to_pln and shared_depth in dense_to_base:
            out[f"paired_{shared_depth}_vs_{shared_depth}"] = _diff_entry(
                dense_to_pln[shared_depth], dense_to_base[shared_depth]
            )
    if "r12" in dense_to_pln and "r8" in dense_to_base:
        out["native_depth_pln_r12_vs_base_r8"] = _diff_entry(
            dense_to_pln["r12"], dense_to_base["r8"]
        )
    return out


def build_compact_interp30_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact, sanitized, zero-devbox-path summary JSON for INTERP #30."""

    def _slim_depth_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
        al = entry["alignment"]
        pk = al["procrustes"]
        hc = al["haar_control"]
        gp = entry["graft_procrustes"]
        gh = entry["graft_haar"]
        return {
            "heldout_r2": float(pk["heldout_r2"]),
            "heldout_cosine": float(pk["heldout_cosine"]),
            "scale": float(pk["scale"]),
            "ortho_err": float(pk["ortho_err"]),
            "haar_r2_mean": float(hc["heldout_r2_mean"]),
            "haar_cosine_mean": float(hc["heldout_cosine_mean"]),
            "graft_policy_kl": float(gp["policy_kl_mean"]),
            "haar_policy_kl": float(gh["policy_kl_mean"]),
            "graft_top1_agree_native": float(gp["top1_agree_native"]),
            "haar_top1_agree_native": float(gh["top1_agree_native_mean"]),
            "graft_top1_agree_donor": gp.get("top1_agree_donor"),
            "graft_sf_cp_delta": float(gp["sf_cp_delta_mean"]),
            "haar_sf_cp_delta": float(gh["sf_cp_delta_mean"]),
            "cp_loss_native_mean": float(gp["cp_loss_native_mean"]),
            "cp_loss_grafted_mean": float(gp["cp_loss_grafted_mean"]),
        }

    dense_to_pln_slim = {k: _slim_depth_entry(v) for k, v in report["dense_to_pln"].items()}
    dense_to_base_slim = {k: _slim_depth_entry(v) for k, v in report["dense_to_base"].items()}
    base_to_pln_raw = report["base_to_pln_r4"]
    b2p_pk = base_to_pln_raw["alignment"]["procrustes"]
    base_to_pln_slim = {
        **_slim_depth_entry(base_to_pln_raw),
        "identity_heldout_r2": (
            float(base_to_pln_raw["alignment"]["identity_baseline"]["heldout_r2"])
            if base_to_pln_raw["alignment"].get("identity_baseline") is not None
            else None
        ),
        "rotation_geometry": b2p_pk["rotation_geometry"],
    }

    pln_oracle_slim: dict[str, Any] = {}
    for depth_key, orc in report["pln_blunder_oracle"].items():
        thr_out: dict[str, Any] = {}
        for t_key, t_val in orc["by_threshold"].items():
            thr_out[t_key] = {
                "n_blunders": int(t_val["n_blunders"]),
                "blunder_rate": float(t_val["blunder_rate"]),
                "best_signal_by_auroc": t_val["best_signal_by_auroc"],
                "best_auroc": float(t_val["best_auroc"]),
                "aurocs": {s: float(t_val["signals"][s]["auroc"]) for s in t_val["signals"]},
                "auprcs": {s: float(t_val["signals"][s]["auprc"]) for s in t_val["signals"]},
                "paired_delta_auroc": {
                    pk: {
                        "delta_auroc": float(pv["delta_auroc"]),
                        "p_two_sided": float(pv["p_two_sided"]),
                        "p_one_sided_a_gt_b": float(pv["p_one_sided_a_gt_b"]),
                    }
                    for pk, pv in t_val["paired_tests"].items()
                },
            }
        pln_oracle_slim[depth_key] = {
            "n_eval": int(orc["n_eval"]),
            "cp_loss_native_mean": float(orc["cp_loss_native_mean"]),
            "spearman_with_cp_loss": {k: float(v) for k, v in orc["spearman_with_cp_loss"].items()},
            "by_threshold": thr_out,
        }

    summary = sanitize_for_json(
        {
            "experiment": report["experiment"],
            "repo_root": ".",
            "compute_cost_usd": 0.0,
            "splits": report["splits"],
            "graft_alpha": float(report["graft_alpha"]),
            "haar_seeds": list(report["haar_seeds"]),
            "dense_to_pln": dense_to_pln_slim,
            "dense_to_base": dense_to_base_slim,
            "paired_pln_vs_base": report["paired_pln_vs_base"],
            "base_to_pln_r4": base_to_pln_slim,
            "pln_blunder_oracle": pln_oracle_slim,
            "runtime_sec": report.get("runtime_sec"),
        }
    )
    verify_no_forbidden_paths(summary)
    verify_no_nan_inf(summary)
    return summary
