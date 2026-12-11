"""INTERP #33: Super-Teacher Emergence & Non-Transitivity Closure Test.

Tests whether zero-gradient Plato's Key orthogonal Procrustes latent grafting
(``Dense-58M L12 -> Loop-50M PLN r4`` continuing to ``r=12``, AND
``Dense-58M L12 -> Loop-50M Base r4`` continuing to ``r=8``) closes or
surpasses ``Dense-58M``'s ``10.70 cp`` raw 1-node policy prior advantage on the
exact 300 live MCTS-256 contested positions from INTERP #32.

Pure, deterministic float64 analysis library supporting:
1. Strict zero-leakage calibration FEN4 selection (disjoint from the 300 eval
   positions with verified ``overlap_count == 0``).
2. Procrustes + 3-seed Haar orthogonal transform fitting & held-out alignment
   diagnostics (``ortho_err < 1e-12``, ``R^2``, cosine similarity).
3. Logit-space ensembling baseline ``(1 - alpha) * logits_recip + alpha * logits_donor``.
4. Exact 1-node policy metrics (ACPL, median CPL, ``>=100cp`` / ``>=150cp`` /
   ``>=300cp`` blunder rates, phase breakdown, gap-recovery %, move agreement,
   and paired bootstrap 95% CIs + two-sided paired sign-flip permutation p-values
   against Native Recipient, Native ``Dense-58M``, 3-seed Haar control, and
   Logit-Space Ensembling).
5. Value-head preservation audit (WDL & HL-Gauss Brier score, MAE, critical
   sign-flip rate, and paired permutation p-values vs Native Recipient and
   Native ``Dense-58M``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import chess
import numpy as np

from chessfm.interp.interp30 import (
    DEFAULT_HAAR_SEEDS,
    DEFAULT_N_CALIB,
    DEFAULT_ORTHO_TOL,
    canonical_fen4,
    classify_fen_phase,
    fit_and_eval_alignment_pair,
)
from chessfm.interp.interp32 import (
    CP_CLIP,
    CRITICAL_THRESHOLD_CP,
    PHASES,
    _evaluate_value_head_metrics,
    _summarize_cp_losses,
    paired_bootstrap_ci,
    paired_permutation_p,
)

DEFAULT_ALPHAS: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)
DEFAULT_LOGIT_ENSEMBLE_ALPHAS: tuple[float, ...] = (0.5, 0.6)
DEFAULT_HAAR_ALPHA: float = 0.6


# ---------------------------------------------------------------------------
# 1. Strict zero-leakage calibration FEN4 selection
# ---------------------------------------------------------------------------


def select_disjoint_calibration_fen4s(
    candidate_fen4_pool: Sequence[str],
    eval_fen4s: Sequence[str],
    *,
    n_calib: int = DEFAULT_N_CALIB,
    seed: int = 33,
) -> dict[str, Any]:
    """Select ``n_calib`` phase-stratified calibration FEN4s strictly disjoint from ``eval_fen4s``.

    Filters invalid/terminal positions (requiring ``>= 2`` legal moves),
    deduplicates by canonical 4-field FEN, excludes every FEN4 in ``eval_fen4s``,
    and asserts ``len(set(calib_fen4s) & set(eval_fen4s)) == 0``.
    """
    if n_calib <= 0:
        raise ValueError(f"n_calib must be positive, got {n_calib}")

    eval_set = {canonical_fen4(str(f)) for f in eval_fen4s}
    seen: set[str] = set()
    by_phase: dict[str, list[str]] = {ph: [] for ph in PHASES}

    for raw in candidate_fen4_pool:
        try:
            f4 = canonical_fen4(str(raw))
        except ValueError:
            continue
        if f4 in eval_set or f4 in seen:
            continue
        try:
            board = chess.Board(f"{f4} 0 1")
        except ValueError:
            continue
        if board.is_game_over() or board.legal_moves.count() < 2:
            continue
        seen.add(f4)
        ph = classify_fen_phase(f4)
        by_phase[ph].append(f4)

    total_valid = sum(len(v) for v in by_phase.values())
    if total_valid < int(n_calib):
        raise ValueError(
            f"Not enough disjoint calibration FEN4s: need {n_calib}, found {total_valid}"
        )

    rng = np.random.default_rng(int(seed))
    for ph in PHASES:
        by_phase[ph].sort()
        order = rng.permutation(len(by_phase[ph]))
        by_phase[ph] = [by_phase[ph][int(i)] for i in order]

    quotas = {ph: 0 for ph in PHASES}
    rem = int(n_calib)
    while rem > 0:
        eligible = [ph for ph in PHASES if quotas[ph] < len(by_phase[ph])]
        if not eligible:
            break
        step = max(1, rem // len(eligible))
        progressed = False
        for ph in eligible:
            take = min(step, len(by_phase[ph]) - quotas[ph], rem)
            if take > 0:
                quotas[ph] += take
                rem -= take
                progressed = True
            if rem == 0:
                break
        if not progressed:
            break

    calib_fen4s: list[str] = []
    for ph in PHASES:
        calib_fen4s.extend(by_phase[ph][: quotas[ph]])

    overlap = set(calib_fen4s) & eval_set
    if overlap:
        raise AssertionError(
            f"Zero-leakage violation: {len(overlap)} calibration FEN4s overlap eval set"
        )
    if len(calib_fen4s) != int(n_calib):
        raise AssertionError(f"Expected {n_calib} calibration FEN4s, got {len(calib_fen4s)}")

    return {
        "calib_fen4s": calib_fen4s,
        "n_calib": len(calib_fen4s),
        "n_eval": len(eval_set),
        "overlap_count": 0,
        "phase_counts_calib": dict(quotas),
        "pool_disjoint_valid_unique": total_valid,
        "seed": int(seed),
    }


# ---------------------------------------------------------------------------
# 2. Logit-space ensembling baseline & gap-recovery math
# ---------------------------------------------------------------------------


def blend_logits(
    logits_recip: np.ndarray,
    logits_donor: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Compute naive output-logit ensemble ``(1 - alpha) * logits_recip + alpha * logits_donor``."""
    lr = np.asarray(logits_recip, dtype=np.float64)
    ld = np.asarray(logits_donor, dtype=np.float64)
    if lr.shape != ld.shape:
        raise ValueError(f"Logit shape mismatch: {lr.shape} vs {ld.shape}")
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {a}")
    return (1.0 - a) * lr + a * ld


def compute_gap_recovery_pct(
    acpl_arm: float,
    acpl_native_recip: float,
    acpl_donor: float,
) -> float:
    """Compute percentage of the ``native_recip -> donor`` ACPL gap recovered.

    ``0.0%`` means no change from ``native_recip``; ``100.0%`` matches ``donor``;
    ``>100.0%`` indicates Super-Teacher Emergence (lower ACPL than ``donor``).
    """
    gap = float(acpl_native_recip) - float(acpl_donor)
    if abs(gap) <= 1e-12:
        return 0.0
    return float(100.0 * (float(acpl_native_recip) - float(acpl_arm)) / gap)


def compute_paired_comparison(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 2000,
    n_perm: int = 4000,
    seed: int = 33,
) -> dict[str, Any]:
    """Compare paired arrays ``values_a - values_b`` with bootstrap 95% CI and permutation p."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired array shape mismatch: {a.shape} vs {b.shape}")
    diffs = a - b
    ci = paired_bootstrap_ci(diffs, n_boot=int(n_boot), seed=int(seed))
    p_val = paired_permutation_p(diffs, n_perm=int(n_perm), seed=int(seed) + 17)
    return {
        "n": int(diffs.size),
        "mean_a": float(np.mean(a)) if a.size else 0.0,
        "mean_b": float(np.mean(b)) if b.size else 0.0,
        "mean_diff_a_minus_b": float(ci["mean"]),
        "ci_95_low": float(ci["ci_low"]),
        "ci_95_high": float(ci["ci_high"]),
        "perm_p_two_sided": float(p_val),
    }


# ---------------------------------------------------------------------------
# 3. Single-arm policy & value evaluation
# ---------------------------------------------------------------------------


def evaluate_policy_arm(
    cp_losses: Sequence[float] | np.ndarray,
    moves_uci: Sequence[str],
    phases: Sequence[str],
    *,
    native_recip_cp: np.ndarray,
    native_recip_moves: Sequence[str],
    donor_cp: np.ndarray,
    donor_moves: Sequence[str],
    n_boot: int = 2000,
    n_perm: int = 4000,
    seed: int = 33,
) -> dict[str, Any]:
    """Evaluate 1-node policy quality, phase breakdown, move telemetry, and paired tests."""
    cp = np.asarray(cp_losses, dtype=np.float64)
    n = int(cp.size)
    if len(moves_uci) != n or len(phases) != n:
        raise ValueError("Length mismatch among cp_losses, moves_uci, and phases")

    overall = _summarize_cp_losses(cp.tolist())
    by_phase = {
        ph: _summarize_cp_losses([float(cp[i]) for i in range(n) if phases[i] == ph])
        for ph in PHASES
    }

    acpl_arm = float(overall["acpl"])
    acpl_nat = float(np.mean(native_recip_cp))
    acpl_don = float(np.mean(donor_cp))
    gap_rec = compute_gap_recovery_pct(acpl_arm, acpl_nat, acpl_don)

    agree_nat = sum(1 for m1, m2 in zip(moves_uci, native_recip_moves, strict=True) if m1 == m2)
    agree_don = sum(1 for m1, m2 in zip(moves_uci, donor_moves, strict=True) if m1 == m2)
    flipped_mask = np.array(
        [m1 != m2 for m1, m2 in zip(moves_uci, native_recip_moves, strict=True)],
        dtype=bool,
    )
    n_flipped = int(np.sum(flipped_mask))
    if n_flipped > 0:
        # Positive means grafted/ensemble move saved CP vs native recipient
        flipped_gain = float(np.mean(native_recip_cp[flipped_mask] - cp[flipped_mask]))
        flipped_improved = int(np.sum(cp[flipped_mask] < native_recip_cp[flipped_mask]))
        flipped_worsened = int(np.sum(cp[flipped_mask] > native_recip_cp[flipped_mask]))
    else:
        flipped_gain = 0.0
        flipped_improved = 0
        flipped_worsened = 0

    vs_nat = compute_paired_comparison(cp, native_recip_cp, n_boot=n_boot, n_perm=n_perm, seed=seed)
    vs_don = compute_paired_comparison(cp, donor_cp, n_boot=n_boot, n_perm=n_perm, seed=seed + 101)

    return {
        "overall": overall,
        "by_phase": by_phase,
        "gap_recovery_pct": float(gap_rec),
        "super_teacher_beats_dense": bool(acpl_arm < acpl_don),
        "super_teacher_p_lt_005": bool(acpl_arm < acpl_don and vs_don["perm_p_two_sided"] < 0.05),
        "move_telemetry": {
            "agreement_with_native_recip": float(agree_nat / n) if n else 0.0,
            "agreement_with_dense": float(agree_don / n) if n else 0.0,
            "flip_count_vs_native_recip": n_flipped,
            "flip_rate_vs_native_recip": float(n_flipped / n) if n else 0.0,
            "flipped_mean_cp_saved": float(flipped_gain),
            "flipped_improved_count": flipped_improved,
            "flipped_worsened_count": flipped_worsened,
        },
        "vs_native_recip": vs_nat,
        "vs_dense_58m": vs_don,
    }


def evaluate_value_preservation(
    wdl_expected: Sequence[float] | np.ndarray,
    hl_expected: Sequence[float] | np.ndarray,
    positions: Sequence[Mapping[str, Any]],
    *,
    native_recip_wdl_sq_err: np.ndarray,
    native_recip_hl_sq_err: np.ndarray,
    donor_wdl_sq_err: np.ndarray,
    donor_hl_sq_err: np.ndarray,
    critical_cp: float = CRITICAL_THRESHOLD_CP,
    n_boot: int = 2000,
    n_perm: int = 4000,
    seed: int = 33,
) -> dict[str, Any]:
    """Audit WDL & HL-Gauss value-head calibration and paired Brier preservation."""
    wdl_p = np.asarray(wdl_expected, dtype=np.float64)
    hl_p = np.asarray(hl_expected, dtype=np.float64)
    phases = [str(p["phase"]) for p in positions]
    target_prob = np.array([float(p["sf_win_prob_mover"]) for p in positions], dtype=np.float64)
    sf_cp_mover = np.array([float(p["sf_cp_mover"]) for p in positions], dtype=np.float64)

    wdl_metrics = _evaluate_value_head_metrics(
        wdl_p, target_prob, sf_cp_mover, phases, critical_cp=critical_cp
    )
    hl_metrics = _evaluate_value_head_metrics(
        hl_p, target_prob, sf_cp_mover, phases, critical_cp=critical_cp
    )

    wdl_sq_err = (wdl_p - target_prob) ** 2
    hl_sq_err = (hl_p - target_prob) ** 2

    return {
        "wdl_value": wdl_metrics,
        "hl_gauss_value": hl_metrics,
        "wdl_brier_vs_native_recip": compute_paired_comparison(
            wdl_sq_err, native_recip_wdl_sq_err, n_boot=n_boot, n_perm=n_perm, seed=seed
        ),
        "hl_brier_vs_native_recip": compute_paired_comparison(
            hl_sq_err, native_recip_hl_sq_err, n_boot=n_boot, n_perm=n_perm, seed=seed + 23
        ),
        "wdl_brier_vs_dense_58m": compute_paired_comparison(
            wdl_sq_err, donor_wdl_sq_err, n_boot=n_boot, n_perm=n_perm, seed=seed + 47
        ),
        "hl_brier_vs_dense_58m": compute_paired_comparison(
            hl_sq_err, donor_hl_sq_err, n_boot=n_boot, n_perm=n_perm, seed=seed + 71
        ),
    }


# ---------------------------------------------------------------------------
# 4. Recipient family assembly (Procrustes sweep + Haar + Logit Ensemble)
# ---------------------------------------------------------------------------


def evaluate_recipient_family(
    *,
    family_name: str,
    positions: Sequence[Mapping[str, Any]],
    donor_arm: Mapping[str, Any],
    native_recip_arm: Mapping[str, Any],
    procrustes_arms: Mapping[float, Mapping[str, Any]],
    haar_seed_arms: Mapping[int, Mapping[str, Any]],
    logit_ensemble_arms: Mapping[float, Mapping[str, Any]],
    alignment_summary: Mapping[str, Any],
    haar_alpha: float = DEFAULT_HAAR_ALPHA,
    n_boot: int = 2000,
    n_perm: int = 4000,
    seed: int = 33,
) -> dict[str, Any]:
    """Assemble full INTERP #33 statistical evaluation for one recipient family (PLN or Base).

    Each arm mapping must provide:
      - ``top1_cp_loss``: ``(N,)`` float64 array
      - ``top1_moves_uci``: list of ``N`` UCI strings
      - ``wdl_expected``: ``(N,)`` float64 array
      - ``hl_expected``: ``(N,)`` float64 array
    """
    phases = [str(p["phase"]) for p in positions]
    target_prob = np.array([float(p["sf_win_prob_mover"]) for p in positions], dtype=np.float64)

    donor_cp = np.asarray(donor_arm["top1_cp_loss"], dtype=np.float64)
    donor_moves = list(donor_arm["top1_moves_uci"])
    donor_wdl_sq = (np.asarray(donor_arm["wdl_expected"], dtype=np.float64) - target_prob) ** 2
    donor_hl_sq = (np.asarray(donor_arm["hl_expected"], dtype=np.float64) - target_prob) ** 2

    nat_cp = np.asarray(native_recip_arm["top1_cp_loss"], dtype=np.float64)
    nat_moves = list(native_recip_arm["top1_moves_uci"])
    nat_wdl_sq = (np.asarray(native_recip_arm["wdl_expected"], dtype=np.float64) - target_prob) ** 2
    nat_hl_sq = (np.asarray(native_recip_arm["hl_expected"], dtype=np.float64) - target_prob) ** 2

    # 1. Alpha sweep for Procrustes latent graft
    alpha_sweep: dict[str, Any] = {}
    best_alpha_key = ""
    best_acpl = math.inf
    for idx, alpha in enumerate(sorted(procrustes_arms.keys())):
        akey = f"alpha_{alpha:.1f}"
        arm = procrustes_arms[alpha]
        pol_res = evaluate_policy_arm(
            arm["top1_cp_loss"],
            arm["top1_moves_uci"],
            phases,
            native_recip_cp=nat_cp,
            native_recip_moves=nat_moves,
            donor_cp=donor_cp,
            donor_moves=donor_moves,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 100 * (idx + 1),
        )
        val_res = evaluate_value_preservation(
            arm["wdl_expected"],
            arm["hl_expected"],
            positions,
            native_recip_wdl_sq_err=nat_wdl_sq,
            native_recip_hl_sq_err=nat_hl_sq,
            donor_wdl_sq_err=donor_wdl_sq,
            donor_hl_sq_err=donor_hl_sq,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 1000 + 100 * (idx + 1),
        )
        alpha_sweep[akey] = {
            "alpha": float(alpha),
            "policy": pol_res,
            "value": val_res,
        }
        acpl_val = float(pol_res["overall"]["acpl"])
        if acpl_val < best_acpl:
            best_acpl = acpl_val
            best_alpha_key = akey

    # 2. 3-Seed Haar random orthogonal control at haar_alpha
    haar_per_seed: dict[str, Any] = {}
    haar_cp_stack: list[np.ndarray] = []
    haar_wdl_briers: list[float] = []
    haar_hl_briers: list[float] = []
    for idx, hseed in enumerate(sorted(haar_seed_arms.keys())):
        arm = haar_seed_arms[hseed]
        cp_arr = np.asarray(arm["top1_cp_loss"], dtype=np.float64)
        haar_cp_stack.append(cp_arr)
        pol_res = evaluate_policy_arm(
            cp_arr,
            arm["top1_moves_uci"],
            phases,
            native_recip_cp=nat_cp,
            native_recip_moves=nat_moves,
            donor_cp=donor_cp,
            donor_moves=donor_moves,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 3000 + 100 * (idx + 1),
        )
        val_res = evaluate_value_preservation(
            arm["wdl_expected"],
            arm["hl_expected"],
            positions,
            native_recip_wdl_sq_err=nat_wdl_sq,
            native_recip_hl_sq_err=nat_hl_sq,
            donor_wdl_sq_err=donor_wdl_sq,
            donor_hl_sq_err=donor_hl_sq,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 4000 + 100 * (idx + 1),
        )
        haar_wdl_briers.append(float(val_res["wdl_value"]["overall"]["brier"]))
        haar_hl_briers.append(float(val_res["hl_gauss_value"]["overall"]["brier"]))
        haar_per_seed[f"seed_{hseed}"] = {
            "seed": int(hseed),
            "policy": pol_res,
            "value": val_res,
        }

    haar_mean_per_pos_cp = np.mean(np.stack(haar_cp_stack, axis=0), axis=0)
    haar_acpls = [float(v["policy"]["overall"]["acpl"]) for v in haar_per_seed.values()]
    haar_b150s = [float(v["policy"]["overall"]["blunder_150_rate"]) for v in haar_per_seed.values()]
    haar_b300s = [float(v["policy"]["overall"]["blunder_300_rate"]) for v in haar_per_seed.values()]
    haar_summary = {
        "alpha": float(haar_alpha),
        "n_seeds": len(haar_seed_arms),
        "mean_acpl": float(np.mean(haar_acpls)),
        "std_acpl": float(np.std(haar_acpls)),
        "mean_blunder_150_rate": float(np.mean(haar_b150s)),
        "mean_blunder_300_rate": float(np.mean(haar_b300s)),
        "mean_wdl_brier": float(np.mean(haar_wdl_briers)),
        "mean_hl_brier": float(np.mean(haar_hl_briers)),
        "vs_native_recip": compute_paired_comparison(
            haar_mean_per_pos_cp, nat_cp, n_boot=n_boot, n_perm=n_perm, seed=seed + 5000
        ),
        "per_seed": haar_per_seed,
    }

    # 3. Logit-space ensembling baselines
    logit_ens_results: dict[str, Any] = {}
    for idx, alpha in enumerate(sorted(logit_ensemble_arms.keys())):
        akey = f"alpha_{alpha:.1f}"
        arm = logit_ensemble_arms[alpha]
        pol_res = evaluate_policy_arm(
            arm["top1_cp_loss"],
            arm["top1_moves_uci"],
            phases,
            native_recip_cp=nat_cp,
            native_recip_moves=nat_moves,
            donor_cp=donor_cp,
            donor_moves=donor_moves,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 6000 + 100 * (idx + 1),
        )
        val_res = evaluate_value_preservation(
            arm["wdl_expected"],
            arm["hl_expected"],
            positions,
            native_recip_wdl_sq_err=nat_wdl_sq,
            native_recip_hl_sq_err=nat_hl_sq,
            donor_wdl_sq_err=donor_wdl_sq,
            donor_hl_sq_err=donor_hl_sq,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 7000 + 100 * (idx + 1),
        )
        logit_ens_results[akey] = {
            "alpha": float(alpha),
            "policy": pol_res,
            "value": val_res,
        }

    # 4. Head-to-head paired comparisons: Procrustes vs Haar & Procrustes vs Logit Ensemble
    best_alpha_val = float(alpha_sweep[best_alpha_key]["alpha"])
    best_proc_cp = np.asarray(procrustes_arms[best_alpha_val]["top1_cp_loss"], dtype=np.float64)

    head_to_head: dict[str, Any] = {}
    if haar_alpha in procrustes_arms:
        proc_h_cp = np.asarray(procrustes_arms[haar_alpha]["top1_cp_loss"], dtype=np.float64)
        head_to_head[f"procrustes_a{haar_alpha:.1f}_vs_haar_mean_a{haar_alpha:.1f}"] = (
            compute_paired_comparison(
                proc_h_cp, haar_mean_per_pos_cp, n_boot=n_boot, n_perm=n_perm, seed=seed + 8100
            )
        )
    head_to_head["best_procrustes_vs_haar_mean"] = compute_paired_comparison(
        best_proc_cp, haar_mean_per_pos_cp, n_boot=n_boot, n_perm=n_perm, seed=seed + 8200
    )

    for idx, le_alpha in enumerate(sorted(logit_ensemble_arms.keys())):
        le_cp = np.asarray(logit_ensemble_arms[le_alpha]["top1_cp_loss"], dtype=np.float64)
        head_to_head[f"best_procrustes_vs_logit_ens_a{le_alpha:.1f}"] = compute_paired_comparison(
            best_proc_cp, le_cp, n_boot=n_boot, n_perm=n_perm, seed=seed + 8300 + 50 * idx
        )
        if le_alpha in procrustes_arms:
            proc_eq_cp = np.asarray(procrustes_arms[le_alpha]["top1_cp_loss"], dtype=np.float64)
            head_to_head[f"procrustes_a{le_alpha:.1f}_vs_logit_ens_a{le_alpha:.1f}"] = (
                compute_paired_comparison(
                    proc_eq_cp, le_cp, n_boot=n_boot, n_perm=n_perm, seed=seed + 8500 + 50 * idx
                )
            )

    return {
        "family": family_name,
        "alignment": dict(alignment_summary),
        "best_procrustes_alpha_key": best_alpha_key,
        "best_procrustes_alpha": best_alpha_val,
        "best_procrustes_acpl": float(best_acpl),
        "best_procrustes_gap_recovery_pct": float(
            alpha_sweep[best_alpha_key]["policy"]["gap_recovery_pct"]
        ),
        "super_teacher_achieved": bool(
            alpha_sweep[best_alpha_key]["policy"]["super_teacher_beats_dense"]
        ),
        "super_teacher_p_lt_005": bool(
            alpha_sweep[best_alpha_key]["policy"]["super_teacher_p_lt_005"]
        ),
        "procrustes_alpha_sweep": alpha_sweep,
        "haar_control": haar_summary,
        "logit_ensemble": logit_ens_results,
        "head_to_head_comparisons": head_to_head,
    }


def build_compact_interp33_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact JSON summary for INTERP #33."""
    natives = report["natives"]
    pln = report["pln_r4_to_r12"]
    base = report["base_r4_to_r8"]

    def _compact_sweep(sweep: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in sweep.items():
            pol = v["policy"]
            val = v["value"]
            out[k] = {
                "alpha": float(v["alpha"]),
                "acpl": float(pol["overall"]["acpl"]),
                "blunder_150_rate": float(pol["overall"]["blunder_150_rate"]),
                "blunder_300_rate": float(pol["overall"]["blunder_300_rate"]),
                "gap_recovery_pct": float(pol["gap_recovery_pct"]),
                "p_vs_native": float(pol["vs_native_recip"]["perm_p_two_sided"]),
                "p_vs_dense": float(pol["vs_dense_58m"]["perm_p_two_sided"]),
                "wdl_brier": float(val["wdl_value"]["overall"]["brier"]),
                "hl_brier": float(val["hl_gauss_value"]["overall"]["brier"]),
                "wdl_brier_p_vs_native": float(
                    val["wdl_brier_vs_native_recip"]["perm_p_two_sided"]
                ),
                "by_phase_acpl": {ph: float(pol["by_phase"][ph]["acpl"]) for ph in PHASES},
            }
        return out

    def _compact_le(le: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in le.items():
            pol = v["policy"]
            out[k] = {
                "alpha": float(v["alpha"]),
                "acpl": float(pol["overall"]["acpl"]),
                "blunder_150_rate": float(pol["overall"]["blunder_150_rate"]),
                "blunder_300_rate": float(pol["overall"]["blunder_300_rate"]),
                "gap_recovery_pct": float(pol["gap_recovery_pct"]),
                "p_vs_native": float(pol["vs_native_recip"]["perm_p_two_sided"]),
                "p_vs_dense": float(pol["vs_dense_58m"]["perm_p_two_sided"]),
            }
        return out

    return {
        "schema_version": str(report["schema_version"]),
        "repo_root": str(report["repo_root"]),
        "elapsed_seconds": float(report["elapsed_seconds"]),
        "zero_leakage_split": dict(report["zero_leakage_split"]),
        "natives": {
            k: {
                "acpl": float(v["policy"]["overall"]["acpl"]),
                "blunder_150_rate": float(v["policy"]["overall"]["blunder_150_rate"]),
                "blunder_300_rate": float(v["policy"]["overall"]["blunder_300_rate"]),
                "wdl_brier": float(v["value"]["wdl_value"]["overall"]["brier"]),
                "hl_brier": float(v["value"]["hl_gauss_value"]["overall"]["brier"]),
                "by_phase_acpl": {ph: float(v["policy"]["by_phase"][ph]["acpl"]) for ph in PHASES},
            }
            for k, v in natives.items()
        },
        "pln_r4_to_r12": {
            "best_alpha": float(pln["best_procrustes_alpha"]),
            "best_acpl": float(pln["best_procrustes_acpl"]),
            "best_gap_recovery_pct": float(pln["best_procrustes_gap_recovery_pct"]),
            "super_teacher_achieved": bool(pln["super_teacher_achieved"]),
            "super_teacher_p_lt_005": bool(pln["super_teacher_p_lt_005"]),
            "procrustes_sweep": _compact_sweep(pln["procrustes_alpha_sweep"]),
            "haar_a06": {
                "mean_acpl": float(pln["haar_control"]["mean_acpl"]),
                "std_acpl": float(pln["haar_control"]["std_acpl"]),
                "mean_blunder_150_rate": float(pln["haar_control"]["mean_blunder_150_rate"]),
                "mean_blunder_300_rate": float(pln["haar_control"]["mean_blunder_300_rate"]),
                "mean_wdl_brier": float(pln["haar_control"]["mean_wdl_brier"]),
                "mean_hl_brier": float(pln["haar_control"]["mean_hl_brier"]),
            },
            "logit_ensemble": _compact_le(pln["logit_ensemble"]),
            "head_to_head_comparisons": dict(pln["head_to_head_comparisons"]),
        },
        "base_r4_to_r8": {
            "best_alpha": float(base["best_procrustes_alpha"]),
            "best_acpl": float(base["best_procrustes_acpl"]),
            "best_gap_recovery_pct": float(base["best_procrustes_gap_recovery_pct"]),
            "super_teacher_achieved": bool(base["super_teacher_achieved"]),
            "super_teacher_p_lt_005": bool(base["super_teacher_p_lt_005"]),
            "procrustes_sweep": _compact_sweep(base["procrustes_alpha_sweep"]),
            "haar_a06": {
                "mean_acpl": float(base["haar_control"]["mean_acpl"]),
                "std_acpl": float(base["haar_control"]["std_acpl"]),
                "mean_blunder_150_rate": float(base["haar_control"]["mean_blunder_150_rate"]),
                "mean_blunder_300_rate": float(base["haar_control"]["mean_blunder_300_rate"]),
                "mean_wdl_brier": float(base["haar_control"]["mean_wdl_brier"]),
                "mean_hl_brier": float(base["haar_control"]["mean_hl_brier"]),
            },
            "logit_ensemble": _compact_le(base["logit_ensemble"]),
            "head_to_head_comparisons": dict(base["head_to_head_comparisons"]),
        },
        "super_teacher_achieved": bool(
            pln["super_teacher_achieved"] or base["super_teacher_achieved"]
        ),
        "super_teacher_p_lt_005": bool(
            pln["super_teacher_p_lt_005"] or base["super_teacher_p_lt_005"]
        ),
    }


__all__ = [
    "CP_CLIP",
    "DEFAULT_ALPHAS",
    "DEFAULT_HAAR_ALPHA",
    "DEFAULT_HAAR_SEEDS",
    "DEFAULT_LOGIT_ENSEMBLE_ALPHAS",
    "DEFAULT_N_CALIB",
    "DEFAULT_ORTHO_TOL",
    "PHASES",
    "blend_logits",
    "build_compact_interp33_summary",
    "compute_gap_recovery_pct",
    "compute_paired_comparison",
    "evaluate_policy_arm",
    "evaluate_recipient_family",
    "evaluate_value_preservation",
    "fit_and_eval_alignment_pair",
    "select_disjoint_calibration_fen4s",
]
