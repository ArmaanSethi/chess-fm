"""INTERP #39: 8-Chip TPU Priority #1B Platonic Distillation & Scaled Loop-50M
Benchmark + Pooled 400-Game Live Platonic Safety CB Closure.

Pure, deterministic float64 analysis library supporting:
1. **Gate K6 PyTorch <-> JAX Parity Audit** for both new 8-Chip TPU checkpoints
   (``loop_1m_scaled_pln/best.safetensors`` and ``loop_50m_scaled/best.safetensors``)
   against their exported ``best_ref_logits.json`` reference tensors (max abs diff,
   per-head diffs, policy KL, top-1 agreement, strict weight & finiteness checks),
   plus structured TPU training / 10k-puzzle Elo curve summaries.
2. **Head-to-Head 1-Node SF-17.1 ``d=10`` Policy & Value Probe on the 300 Live
   MCTS-256 Contested Positions (INTERP #32 benchmark)**:
   - ``loop_1m_scaled_pln`` (``R=8`` and ``R=12``, zero donor at inference) vs
     ``prod_loop_1m`` (``R=8``): exact ACPL drop, ``>=150cp`` blunder drop, value
     WDL & HL-Gauss Brier improvement, paired bootstrap 95% CIs, and two-sided
     paired sign-flip permutation p-values.
   - ``loop_50m_scaled`` (``R=8``) vs ``prod_loop_50m`` (``R=8``) AND vs
     ``Dense-58M``: directly tests whether ``loop_50m_scaled`` (83.22% puzzles /
     2,091 Puzzle Elo) beats ``Dense-58M``'s 1-node policy ACPL and value Brier.
3. **Pooled 400-Game Live Platonic Safety CB Forensic Closure (7,762 Strict-FIDE
   games, 0 violations)**:
   - Strict-FIDE PGN replay + 1-to-1 PGN-to-JSONL move alignment for all 200 new
     Phase 25 games (``pairs 50..99`` Platonic-CB vs Entropy-CB & Platonic-CB vs
     Haar-CB) alongside the 200 Phase 24 Safety CB games (``pairs 0..49``).
   - Disjoint-pair pooling of ``Platonic-CB`` vs ``Entropy-CB`` across all 200
     games (``pairs 0..99``): W-D-L, pentanomial, BT Elo + 95% CI, opening-pair
     permutation p-value, SPRT(0, +50) LLR & decision, and pooled node telemetry.
   - Verified summaries of ``Platonic-CB`` vs ``Haar-CB`` (100g) and
     ``Platonic-CB`` vs ``Uniform-MCTS8`` (100g, including node-budget delta).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from chessfm.interp.interp31 import compute_pair_pool_statistics
from chessfm.interp.interp32 import (
    PHASES,
    _evaluate_value_head_metrics,
    _summarize_cp_losses,
)
from chessfm.interp.interp33 import (
    compute_gap_recovery_pct,
    compute_paired_comparison,
)
from chessfm.interp.interp36 import extract_pair_records_from_match
from chessfm.interp.interp37 import analyze_single_phase24_match

# Cumulative strict-FIDE ledger baseline (from INTERP #37)
PRIOR_STRICT_FIDE_GAMES: int = 7562
PRIOR_STRICT_FIDE_VIOLATIONS: int = 0
EXPECTED_NEW_PHASE25_GAMES: int = 200
EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES: int = 7762

DEFAULT_KL_THRESHOLD: float = 1e-5
BLUNDER_150_CP: float = 150.0
BLUNDER_300_CP: float = 300.0
CRITICAL_CP_GAP: float = 100.0

# Safety CB match IDs
P24_MATCH_ENTROPY: str = "match1_platonic_cb_vs_entropy_cb"
P24_MATCH_UNIFORM: str = "match2_platonic_cb_vs_uniform_mcts8"
P25_MATCH_ENTROPY: str = "match1_platonic_cb_vs_entropy_cb"
P25_MATCH_HAAR: str = "match2_platonic_cb_vs_haar_cb"

# Arm keys for the 300-position live MCTS-256 probe
PROBE_ARM_ORDER: tuple[str, ...] = (
    "prod_loop_1m_r8",
    "loop_1m_scaled_pln_r8",
    "loop_1m_scaled_pln_r12",
    "prod_loop_50m_r8",
    "loop_50m_scaled_r8",
    "dense_58m",
)


# ---------------------------------------------------------------------------
# 1. Gate K6 PyTorch <-> JAX Parity & TPU Session Summary
# ---------------------------------------------------------------------------


def _softmax_stable(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _log_softmax_stable(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def compute_gate_k6_parity_metrics(
    pt_outputs: Mapping[str, np.ndarray | None],
    ref_data: Mapping[str, Any],
    *,
    checkpoint_rel: str,
    ref_logits_rel: str,
    preset: str,
    loop_regime: str = "ouro_halt",
    param_count: int,
    weights_finite: bool = True,
    strict_loaded: bool = True,
    kl_threshold: float = DEFAULT_KL_THRESHOLD,
) -> dict[str, Any]:
    """Compute Gate K6 PyTorch <-> JAX parity metrics in pure float64.

    Compares PyTorch forward outputs (``policy_logits``, ``wdl_logits``,
    ``hl_gauss_logits``, ``mlh``, ``halt_probs``) against exported JAX
    reference tensors from ``best_ref_logits.json`` / ``ref_logits.json``.
    """
    pt_pol = np.asarray(pt_outputs["policy_logits"], dtype=np.float64)
    ref_pol = np.asarray(ref_data["policy_logits"], dtype=np.float64)
    if pt_pol.shape != ref_pol.shape:
        raise ValueError(f"Policy logit shape mismatch: {pt_pol.shape} vs {ref_pol.shape}")

    policy_diff = float(np.max(np.abs(pt_pol - ref_pol)))
    max_abs_diff = policy_diff

    head_diffs: dict[str, float | None] = {
        "policy_max_abs_diff": policy_diff,
        "wdl_max_abs_diff": None,
        "hl_gauss_max_abs_diff": None,
        "mlh_max_abs_diff": None,
        "halt_probs_max_abs_diff": None,
    }
    outputs_finite = bool(np.all(np.isfinite(pt_pol)))

    head_specs = (
        ("wdl_logits", "wdl_max_abs_diff"),
        ("hl_gauss_logits", "hl_gauss_max_abs_diff"),
        ("mlh", "mlh_max_abs_diff"),
        ("halt_probs", "halt_probs_max_abs_diff"),
    )
    for key, out_key in head_specs:
        pt_val = pt_outputs.get(key)
        ref_val = ref_data.get(key)
        if pt_val is not None:
            pt_arr = np.asarray(pt_val, dtype=np.float64)
            outputs_finite = outputs_finite and bool(np.all(np.isfinite(pt_arr)))
            if ref_val is not None:
                ref_arr = np.asarray(ref_val, dtype=np.float64).reshape(pt_arr.shape)
                diff = float(np.max(np.abs(pt_arr - ref_arr)))
                head_diffs[out_key] = diff
                max_abs_diff = max(max_abs_diff, diff)

    p_ref = np.clip(_softmax_stable(ref_pol), 1e-12, 1.0)
    log_p_pt = _log_softmax_stable(pt_pol)
    kl_per_sample = np.sum(p_ref * (np.log(p_ref) - log_p_pt), axis=-1)
    policy_kl = max(0.0, float(np.mean(kl_per_sample)))

    pt_top1 = np.argmax(pt_pol, axis=-1)
    ref_top1 = np.argmax(ref_pol, axis=-1)
    top1_agreement = float(np.mean(pt_top1 == ref_top1))

    passed = bool(
        strict_loaded
        and weights_finite
        and outputs_finite
        and math.isfinite(policy_kl)
        and policy_kl < float(kl_threshold)
        and top1_agreement == 1.0
    )

    ref_num_loops = ref_data.get("num_loops")
    return {
        "checkpoint": str(checkpoint_rel),
        "ref_logits": str(ref_logits_rel),
        "preset": str(preset),
        "loop_regime": str(loop_regime),
        "strict_loaded": bool(strict_loaded),
        "param_count": int(param_count),
        "weights_finite": bool(weights_finite),
        "outputs_finite": bool(outputs_finite),
        "ref_batch_size": int(pt_pol.shape[0]),
        "ref_num_loops": int(ref_num_loops) if ref_num_loops is not None else None,
        "kl_threshold": float(kl_threshold),
        "max_abs_diff": float(max_abs_diff),
        **head_diffs,
        "policy_kl": float(policy_kl),
        "top1_agreement": float(top1_agreement),
        "passed": passed,
    }


def summarize_tpu_training_and_eval(
    session_summary: Mapping[str, Any],
    eval_1m: Mapping[str, Any],
    eval_50m: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract clean, path-sanitized training & 10k-puzzle eval summaries for TPU P1B."""
    s1 = session_summary.get("stage1_loop1m_scale_pln_eval", {})
    s1a = s1.get("stage_1a_scale", {}).get("train_state", {})
    s1b = s1.get("stage_1b_pln", {}).get("train_state", {})
    s2 = session_summary.get("stage2_loop50m_scale_eval", {})
    s2a = s2.get("stage_2a_scale", {}).get("train_state", {})
    cal = s1.get("platonic_calibration", {})

    def _extract_eval_summary(ev: Mapping[str, Any]) -> dict[str, Any]:
        puz_acc = {str(k): float(v) for k, v in ev.get("puzzles_accuracy_pct_by_loop", {}).items()}
        puz_elo = {str(k): float(v) for k, v in ev.get("puzzles_elo_by_loop", {}).items()}
        val_top1 = {str(k): float(v) for k, v in ev.get("val_top1_pct_by_loop", {}).items()}
        val_full = {
            str(k): {
                "num_positions": int(v["num_positions"]),
                "top1_pct": float(v["top1_pct"]),
                "top5_pct": float(v["top5_pct"]),
            }
            for k, v in ev.get("val_full_by_loop", {}).items()
        }
        best_loop = max(puz_elo, key=lambda k: puz_elo[k]) if puz_elo else None
        return {
            "preset": str(ev.get("preset", "")),
            "compute_dtype": str(ev.get("compute_dtype", "")),
            "num_tpu_devices": int(ev.get("num_tpu_devices", 0)),
            "puzzles_total": int(ev.get("puzzles_total", 0)),
            "best_puzzle_loop": int(best_loop) if best_loop is not None else None,
            "best_puzzle_accuracy_pct": float(puz_acc[best_loop]) if best_loop else None,
            "best_puzzle_elo": float(puz_elo[best_loop]) if best_loop else None,
            "puzzles_accuracy_pct_by_loop": puz_acc,
            "puzzles_elo_by_loop": puz_elo,
            "val_top1_pct_by_loop": val_top1,
            "val_full_by_loop": val_full,
        }

    return {
        "commit_sha": str(session_summary.get("commit_sha", "")),
        "total_elapsed_sec": float(session_summary.get("total_elapsed_sec", 0.0)),
        "stage0_preflight_passed": bool(
            session_summary.get("stage0_preflight_pytest", {}).get("passed", False)
        ),
        "loop_1m_scaled_pln": {
            "platonic_distill_enabled": bool(s1.get("platonic_distill_enabled", False)),
            "platonic_r_align": int(cal.get("r_align", 0)),
            "platonic_max_orthogonality_error": float(cal.get("max_orthogonality_error", 0.0)),
            "platonic_weight": float(s1a.get("platonic_weight", 0.0)),
            "platonic_kl_weight": float(s1a.get("platonic_kl_weight", 0.0)),
            "stage1a_steps": int(s1a.get("step", 0)),
            "stage1a_best_val_loss": float(s1a.get("best_val_loss", 0.0)),
            "stage1b_pln_steps": int(s1b.get("step", 0)),
            "stage1b_pln_best_val_loss": float(s1b.get("best_val_loss", 0.0)),
            "stage1b_pln_min_loops": s1b.get("pln_min_loops"),
            "stage1b_pln_max_loops": s1b.get("pln_max_loops"),
            "eval": _extract_eval_summary(eval_1m),
        },
        "loop_50m_scaled": {
            "stage2a_steps": int(s2a.get("step", 0)),
            "stage2a_total_steps": int(s2a.get("total_steps", 0)),
            "stage2a_best_val_loss": float(s2a.get("best_val_loss", 0.0)),
            "stage2a_stopped_for_budget": bool(s2a.get("stopped_for_budget", False)),
            "stage2a_last_pos_per_sec": float(
                s2.get("stage_2a_scale", {}).get("last_pos_per_sec", 0.0)
            ),
            "eval": _extract_eval_summary(eval_50m),
        },
    }


# ---------------------------------------------------------------------------
# 2. 300-Position Live MCTS-256 Policy & Value Probe
# ---------------------------------------------------------------------------


def evaluate_single_model_arm(
    cp_losses: Sequence[float] | np.ndarray,
    moves_uci: Sequence[str],
    wdl_expected: Sequence[float] | np.ndarray,
    hl_expected: Sequence[float] | np.ndarray,
    sf_expected_scores: Sequence[float] | np.ndarray,
    phases: Sequence[str],
    *,
    sf_cp_mover: Sequence[float] | np.ndarray | None = None,
    critical_mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute complete 1-node policy & value metrics for one model arm."""
    cp = np.asarray(cp_losses, dtype=np.float64)
    wdl = np.asarray(wdl_expected, dtype=np.float64)
    hl = np.asarray(hl_expected, dtype=np.float64)
    sf_exp = np.asarray(sf_expected_scores, dtype=np.float64)
    n = int(cp.size)
    if not (len(moves_uci) == n == wdl.size == hl.size == sf_exp.size == len(phases)):
        raise ValueError("Length mismatch across arm evaluation arrays")

    cp_m = (
        np.asarray(sf_cp_mover, dtype=np.float64)
        if sf_cp_mover is not None
        else np.zeros(n, dtype=np.float64)
    )

    overall = _summarize_cp_losses(cp.tolist())
    by_phase = {
        ph: _summarize_cp_losses([float(cp[i]) for i in range(n) if phases[i] == ph])
        for ph in PHASES
    }

    critical_summary: dict[str, Any] | None = None
    if critical_mask is not None:
        cmask = np.asarray(critical_mask, dtype=bool)
        if cmask.shape != (n,):
            raise ValueError(f"critical_mask shape mismatch: {cmask.shape} vs ({n},)")
        critical_summary = _summarize_cp_losses(cp[cmask].tolist())

    value_wdl = _evaluate_value_head_metrics(wdl, sf_exp, cp_m, phases)
    value_hl = _evaluate_value_head_metrics(hl, sf_exp, cp_m, phases)

    return {
        "n_positions": n,
        "policy": {
            "overall": overall,
            "by_phase": by_phase,
            "critical_ge_100cp": critical_summary,
        },
        "value_wdl": value_wdl,
        "value_hl_gauss": value_hl,
    }


def compare_model_arms(
    arm_a: Mapping[str, Any],
    arm_b: Mapping[str, Any],
    sf_expected_scores: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 2000,
    n_perm: int = 4000,
    seed: int = 39,
) -> dict[str, Any]:
    """Paired statistical comparison of ``arm_a`` minus ``arm_b`` on the 300 probe positions.

    Negative ACPL / blunder / Brier diffs mean ``arm_a`` is BETTER (lower error) than ``arm_b``.
    """
    cp_a = np.asarray(arm_a["top1_cp_loss"], dtype=np.float64)
    cp_b = np.asarray(arm_b["top1_cp_loss"], dtype=np.float64)
    wdl_a = np.asarray(arm_a["wdl_expected"], dtype=np.float64)
    wdl_b = np.asarray(arm_b["wdl_expected"], dtype=np.float64)
    hl_a = np.asarray(arm_a["hl_expected"], dtype=np.float64)
    hl_b = np.asarray(arm_b["hl_expected"], dtype=np.float64)
    sf_exp = np.asarray(sf_expected_scores, dtype=np.float64)
    moves_a = list(arm_a["top1_moves_uci"])
    moves_b = list(arm_b["top1_moves_uci"])

    n = int(cp_a.size)
    if not (cp_b.size == n == wdl_a.size == wdl_b.size == hl_a.size == hl_b.size == sf_exp.size):
        raise ValueError("Shape mismatch in compare_model_arms")

    acpl_cmp = compute_paired_comparison(cp_a, cp_b, n_boot=n_boot, n_perm=n_perm, seed=seed)
    blunder150_a = (cp_a >= BLUNDER_150_CP).astype(np.float64)
    blunder150_b = (cp_b >= BLUNDER_150_CP).astype(np.float64)
    blunder150_cmp = compute_paired_comparison(
        blunder150_a, blunder150_b, n_boot=n_boot, n_perm=n_perm, seed=seed + 101
    )
    blunder300_a = (cp_a >= BLUNDER_300_CP).astype(np.float64)
    blunder300_b = (cp_b >= BLUNDER_300_CP).astype(np.float64)
    blunder300_cmp = compute_paired_comparison(
        blunder300_a, blunder300_b, n_boot=n_boot, n_perm=n_perm, seed=seed + 202
    )

    wdl_sq_a = (wdl_a - sf_exp) ** 2
    wdl_sq_b = (wdl_b - sf_exp) ** 2
    wdl_brier_cmp = compute_paired_comparison(
        wdl_sq_a, wdl_sq_b, n_boot=n_boot, n_perm=n_perm, seed=seed + 303
    )

    hl_sq_a = (hl_a - sf_exp) ** 2
    hl_sq_b = (hl_b - sf_exp) ** 2
    hl_brier_cmp = compute_paired_comparison(
        hl_sq_a, hl_sq_b, n_boot=n_boot, n_perm=n_perm, seed=seed + 404
    )

    flipped = np.array([ma != mb for ma, mb in zip(moves_a, moves_b, strict=True)], dtype=bool)
    n_flipped = int(np.sum(flipped))
    agree_rate = float(1.0 - n_flipped / n) if n > 0 else 0.0
    if n_flipped > 0:
        cp_saved = cp_b[flipped] - cp_a[flipped]
        mean_cp_saved_on_flips = float(np.mean(cp_saved))
        frac_flips_improved = float(np.mean(cp_saved > 1e-9))
        frac_flips_worsened = float(np.mean(cp_saved < -1e-9))
    else:
        mean_cp_saved_on_flips = 0.0
        frac_flips_improved = 0.0
        frac_flips_worsened = 0.0

    return {
        "n": n,
        "acpl_diff_a_minus_b": acpl_cmp,
        "blunder_150_diff_a_minus_b": blunder150_cmp,
        "blunder_300_diff_a_minus_b": blunder300_cmp,
        "wdl_brier_diff_a_minus_b": wdl_brier_cmp,
        "hl_brier_diff_a_minus_b": hl_brier_cmp,
        "top1_move_agreement": agree_rate,
        "n_flipped_moves": n_flipped,
        "flip_rate": float(n_flipped / n) if n > 0 else 0.0,
        "mean_cp_saved_on_flips": mean_cp_saved_on_flips,
        "frac_flips_improved": frac_flips_improved,
        "frac_flips_worsened": frac_flips_worsened,
    }


def analyze_interp39_probe_300(
    arms: Mapping[str, Mapping[str, Any]],
    positions: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 2000,
    n_perm: int = 4000,
    seed: int = 39,
) -> dict[str, Any]:
    """Run full 300-position policy & value benchmark for TPU P1B models vs baselines."""
    phases = [str(p["phase"]) for p in positions]
    sf_exp = np.array(
        [float(p.get("sf_win_prob_mover", p.get("sf_expected_mover", 0.5))) for p in positions],
        dtype=np.float64,
    )
    sf_cp_mover = np.array(
        [
            float(p["sf_cp_mover"])
            if "sf_cp_mover" in p
            else (
                (1.0 if bool(p.get("turn_is_white", True)) else -1.0)
                * float(p.get("sf_cp_white", 0.0))
            )
            for p in positions
        ],
        dtype=np.float64,
    )
    critical_mask = np.abs(sf_cp_mover) >= CRITICAL_CP_GAP

    arm_reports: dict[str, dict[str, Any]] = {}
    for key in PROBE_ARM_ORDER:
        if key not in arms:
            raise KeyError(f"Missing required probe arm: {key}")
        arm = arms[key]
        arm_reports[key] = evaluate_single_model_arm(
            arm["top1_cp_loss"],
            arm["top1_moves_uci"],
            arm["wdl_expected"],
            arm["hl_expected"],
            sf_exp,
            phases,
            sf_cp_mover=sf_cp_mover,
            critical_mask=critical_mask,
        )

    cmp_1m_r8_vs_base = compare_model_arms(
        arms["loop_1m_scaled_pln_r8"],
        arms["prod_loop_1m_r8"],
        sf_exp,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
    )
    cmp_1m_r12_vs_base = compare_model_arms(
        arms["loop_1m_scaled_pln_r12"],
        arms["prod_loop_1m_r8"],
        sf_exp,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 1000,
    )
    cmp_1m_r12_vs_r8 = compare_model_arms(
        arms["loop_1m_scaled_pln_r12"],
        arms["loop_1m_scaled_pln_r8"],
        sf_exp,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 2000,
    )

    cmp_50m_scaled_vs_prod50m = compare_model_arms(
        arms["loop_50m_scaled_r8"],
        arms["prod_loop_50m_r8"],
        sf_exp,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 3000,
    )
    cmp_50m_scaled_vs_dense = compare_model_arms(
        arms["loop_50m_scaled_r8"],
        arms["dense_58m"],
        sf_exp,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 4000,
    )

    acpl_prod50m = float(arm_reports["prod_loop_50m_r8"]["policy"]["overall"]["acpl"])
    acpl_scaled50m = float(arm_reports["loop_50m_scaled_r8"]["policy"]["overall"]["acpl"])
    acpl_dense = float(arm_reports["dense_58m"]["policy"]["overall"]["acpl"])
    brier_wdl_scaled50m = float(arm_reports["loop_50m_scaled_r8"]["value_wdl"]["overall"]["brier"])
    brier_wdl_dense = float(arm_reports["dense_58m"]["value_wdl"]["overall"]["brier"])
    brier_hl_scaled50m = float(
        arm_reports["loop_50m_scaled_r8"]["value_hl_gauss"]["overall"]["brier"]
    )
    brier_hl_dense = float(arm_reports["dense_58m"]["value_hl_gauss"]["overall"]["brier"])

    gap_recovery_vs_dense_pct = compute_gap_recovery_pct(acpl_scaled50m, acpl_prod50m, acpl_dense)

    return {
        "n_positions": len(positions),
        "phase_counts": {ph: sum(1 for x in phases if x == ph) for ph in PHASES},
        "n_critical_ge_100cp": int(np.sum(critical_mask)),
        "arms": arm_reports,
        "loop1m_platonic_distill": {
            "zero_donor_at_inference": True,
            "loop_1m_scaled_pln_r8_vs_prod_loop_1m_r8": cmp_1m_r8_vs_base,
            "loop_1m_scaled_pln_r12_vs_prod_loop_1m_r8": cmp_1m_r12_vs_base,
            "loop_1m_scaled_pln_r12_vs_loop_1m_scaled_pln_r8": cmp_1m_r12_vs_r8,
        },
        "loop50m_scaled_vs_baselines": {
            "loop_50m_scaled_r8_vs_prod_loop_50m_r8": cmp_50m_scaled_vs_prod50m,
            "loop_50m_scaled_r8_vs_dense_58m": cmp_50m_scaled_vs_dense,
            "gap_recovery_vs_dense_58m_pct": float(gap_recovery_vs_dense_pct),
            "beats_dense_58m_policy_acpl": bool(acpl_scaled50m < acpl_dense),
            "beats_dense_58m_wdl_brier": bool(brier_wdl_scaled50m < brier_wdl_dense),
            "beats_dense_58m_hl_brier": bool(brier_hl_scaled50m < brier_hl_dense),
        },
    }


# ---------------------------------------------------------------------------
# 3. Pooled 400-Game Live Platonic Safety CB Forensic Closure (7,762g Ledger)
# ---------------------------------------------------------------------------


def _pool_telemetry(t1: Mapping[str, Any], t2: Mapping[str, Any]) -> dict[str, Any]:
    """Pool ply-level telemetry across two disjoint matches with identical arm roles."""
    a_plies = int(t1["arm_a_plies"]) + int(t2["arm_a_plies"])
    b_plies = int(t1["arm_b_plies"]) + int(t2["arm_b_plies"])
    a_trig = int(t1["arm_a_triggered"]) + int(t2["arm_a_triggered"])
    b_trig = int(t1["arm_b_triggered"]) + int(t2["arm_b_triggered"])
    a_nodes = int(t1["arm_a_total_nodes"]) + int(t2["arm_a_total_nodes"])
    b_nodes = int(t1["arm_b_total_nodes"]) + int(t2["arm_b_total_nodes"])
    a_donor = int(t1["arm_a_donor_calls"]) + int(t2["arm_a_donor_calls"])
    b_donor = int(t1["arm_b_donor_calls"]) + int(t2["arm_b_donor_calls"])

    a_mean_nodes = float(a_nodes / a_plies) if a_plies > 0 else 0.0
    b_mean_nodes = float(b_nodes / b_plies) if b_plies > 0 else 0.0
    node_delta_pct = (
        float(100.0 * (a_mean_nodes - b_mean_nodes) / b_mean_nodes) if b_mean_nodes > 0 else 0.0
    )

    return {
        "total_ply_rows": int(t1["total_ply_rows"]) + int(t2["total_ply_rows"]),
        "arm_a_plies": a_plies,
        "arm_b_plies": b_plies,
        "arm_a_triggered": a_trig,
        "arm_a_trigger_rate": float(a_trig / a_plies) if a_plies > 0 else 0.0,
        "arm_b_triggered": b_trig,
        "arm_b_trigger_rate": float(b_trig / b_plies) if b_plies > 0 else 0.0,
        "arm_a_donor_calls": a_donor,
        "arm_b_donor_calls": b_donor,
        "arm_a_total_nodes": a_nodes,
        "arm_b_total_nodes": b_nodes,
        "arm_a_mean_nodes_per_move": a_mean_nodes,
        "arm_b_mean_nodes_per_move": b_mean_nodes,
        "node_delta_pct_a_vs_b": node_delta_pct,
    }


def pool_platonic_vs_entropy_200g(
    p24_match_payload: Mapping[str, Any],
    p25_match_payload: Mapping[str, Any],
    p24_telemetry: Mapping[str, Any],
    p25_telemetry: Mapping[str, Any],
    *,
    n_boot: int = 2000,
    n_perm: int = 100000,
    seed: int = 20261239,
) -> dict[str, Any]:
    """Pool ``Platonic-CB`` vs ``Entropy-CB`` across Phase 24 (0..49) & Phase 25 (50..99)."""
    p24_pairs = extract_pair_records_from_match(p24_match_payload, pair_key_prefix="p24_")
    p25_pairs = extract_pair_records_from_match(p25_match_payload, pair_key_prefix="p25_")

    p24_indices = {int(pr["pair_idx"]) for pr in p24_pairs}
    p25_indices = {int(pr["pair_idx"]) for pr in p25_pairs}
    overlap = sorted(p24_indices & p25_indices)
    if overlap:
        raise ValueError(f"Opening-pair overlap between Phase 24 and Phase 25: {overlap[:10]}")

    pooled_pairs = list(p24_pairs) + list(p25_pairs)
    pooled_stats = compute_pair_pool_statistics(
        pooled_pairs,
        opponent_name="entropy_cb_mcts32_1m",
        elo0=0.0,
        elo1=50.0,
        alpha=0.05,
        beta=0.05,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
    )
    pooled_telemetry = _pool_telemetry(p24_telemetry, p25_telemetry)

    return {
        "n_pairs_phase24": len(p24_pairs),
        "n_pairs_phase25": len(p25_pairs),
        "n_pairs_pooled": len(pooled_pairs),
        "n_games_pooled": len(pooled_pairs) * 2,
        "pair_index_overlap": len(overlap),
        "pair_index_min": min(p24_indices | p25_indices) if pooled_pairs else None,
        "pair_index_max": max(p24_indices | p25_indices) if pooled_pairs else None,
        "contiguous_0_to_99": bool(
            (p24_indices | p25_indices) == set(range(100)) and len(overlap) == 0
        ),
        "stats": pooled_stats,
        "telemetry": pooled_telemetry,
    }


def analyze_safety_cb_400g_closure(
    *,
    p24_summary: Mapping[str, Any],
    p24_dir: Path,
    p25_summary: Mapping[str, Any],
    p25_dir: Path,
    seed: int = 20261239,
) -> dict[str, Any]:
    """Run full 400-game Live Platonic Safety CB forensic closure & 7,762g ledger update."""
    p24_m1 = p24_summary["matches"][P24_MATCH_ENTROPY]
    p24_m2 = p24_summary["matches"][P24_MATCH_UNIFORM]
    p25_m1 = p25_summary["matches"][P25_MATCH_ENTROPY]
    p25_m2 = p25_summary["matches"][P25_MATCH_HAAR]

    audit_p24_m1 = analyze_single_phase24_match(
        p24_m1,
        pgn_path=p24_dir / f"{P24_MATCH_ENTROPY}.pgn",
        jsonl_path=p24_dir / f"{P24_MATCH_ENTROPY}_plies.jsonl",
        expected_games=100,
        seed=seed + 1,
    )
    audit_p24_m2 = analyze_single_phase24_match(
        p24_m2,
        pgn_path=p24_dir / f"{P24_MATCH_UNIFORM}.pgn",
        jsonl_path=p24_dir / f"{P24_MATCH_UNIFORM}_plies.jsonl",
        expected_games=100,
        seed=seed + 2,
    )
    audit_p25_m1 = analyze_single_phase24_match(
        p25_m1,
        pgn_path=p25_dir / f"{P25_MATCH_ENTROPY}.pgn",
        jsonl_path=p25_dir / f"{P25_MATCH_ENTROPY}_plies.jsonl",
        expected_games=100,
        seed=seed + 3,
    )
    audit_p25_m2 = analyze_single_phase24_match(
        p25_m2,
        pgn_path=p25_dir / f"{P25_MATCH_HAAR}.pgn",
        jsonl_path=p25_dir / f"{P25_MATCH_HAAR}_plies.jsonl",
        expected_games=100,
        seed=seed + 4,
    )

    new_p25_audits = (audit_p25_m1, audit_p25_m2)
    new_p25_games = sum(
        int(a["forensic_replay"]["total_pgn_games_replayed"]) for a in new_p25_audits
    )
    new_p25_illegal = sum(int(a["forensic_replay"]["illegal_moves"]) for a in new_p25_audits)
    new_p25_forced_twofold = sum(
        int(a["forensic_replay"]["forced_twofold_draws"]) for a in new_p25_audits
    )
    new_p25_forced_hm99 = sum(
        int(a["forensic_replay"]["forced_hm99_draws"]) for a in new_p25_audits
    )
    new_p25_mismatches = sum(int(a["forensic_replay"]["result_mismatches"]) for a in new_p25_audits)
    new_p25_jsonl_mismatches = sum(
        int(a["ply_telemetry"]["pgn_alignment"]["move_mismatches"]) for a in new_p25_audits
    )
    new_p25_violations = (
        new_p25_illegal
        + new_p25_forced_twofold
        + new_p25_forced_hm99
        + new_p25_mismatches
        + new_p25_jsonl_mismatches
    )
    all_400_passed = all(
        bool(a["forensic_replay"]["passed"]) and bool(a["ply_telemetry"]["pgn_alignment"]["passed"])
        for a in (audit_p24_m1, audit_p24_m2, audit_p25_m1, audit_p25_m2)
    )

    cumulative_games = PRIOR_STRICT_FIDE_GAMES + new_p25_games
    cumulative_violations = PRIOR_STRICT_FIDE_VIOLATIONS + new_p25_violations

    pooled_entropy = pool_platonic_vs_entropy_200g(
        p24_m1,
        p25_m1,
        audit_p24_m1["ply_telemetry"],
        audit_p25_m1["ply_telemetry"],
        seed=seed + 10,
    )

    # Node delta % for Platonic-CB vs Uniform-MCTS8 (Phase 24 Match 2)
    unif_a_nodes = float(audit_p24_m2["ply_telemetry"]["arm_a_mean_nodes_per_move"])
    unif_b_nodes = float(audit_p24_m2["ply_telemetry"]["arm_b_mean_nodes_per_move"])
    unif_node_delta_pct = (
        float(100.0 * (unif_a_nodes - unif_b_nodes) / unif_b_nodes) if unif_b_nodes > 0 else 0.0
    )

    # Node delta % for Platonic-CB vs Haar-CB (Phase 25 Match 2)
    haar_a_nodes = float(audit_p25_m2["ply_telemetry"]["arm_a_mean_nodes_per_move"])
    haar_b_nodes = float(audit_p25_m2["ply_telemetry"]["arm_b_mean_nodes_per_move"])
    haar_node_delta_pct = (
        float(100.0 * (haar_a_nodes - haar_b_nodes) / haar_b_nodes) if haar_b_nodes > 0 else 0.0
    )

    return {
        "strict_fide_ledger": {
            "prior_games": PRIOR_STRICT_FIDE_GAMES,
            "prior_violations": PRIOR_STRICT_FIDE_VIOLATIONS,
            "new_phase25_games": new_p25_games,
            "new_phase25_illegal_moves": new_p25_illegal,
            "new_phase25_forced_twofold_draws": new_p25_forced_twofold,
            "new_phase25_forced_hm99_draws": new_p25_forced_hm99,
            "new_phase25_result_mismatches": new_p25_mismatches,
            "new_phase25_jsonl_move_mismatches": new_p25_jsonl_mismatches,
            "new_phase25_violations": new_p25_violations,
            "cumulative_strict_fide_games": cumulative_games,
            "cumulative_violations": cumulative_violations,
            "matches_expected_7762": bool(
                cumulative_games == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES
                and cumulative_violations == 0
                and all_400_passed
            ),
        },
        "pooled_platonic_vs_entropy_200g": pooled_entropy,
        "platonic_vs_haar_100g": {
            "match_audit": audit_p25_m2,
            "node_delta_pct_a_vs_b": haar_node_delta_pct,
        },
        "platonic_vs_uniform_mcts8_100g": {
            "match_audit": audit_p24_m2,
            "node_delta_pct_a_vs_b": unif_node_delta_pct,
        },
        "per_phase_entropy_submatches": {
            "phase24_pairs_0_49": audit_p24_m1,
            "phase25_pairs_50_99": audit_p25_m1,
        },
    }


# ---------------------------------------------------------------------------
# 4. Compact Summary Builder
# ---------------------------------------------------------------------------


def build_compact_interp39_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build compact, human- and machine-readable summary JSON for INTERP #39."""
    k6 = report["tpu_k6_parity"]
    probe = report["probe_300"]
    arms = probe["arms"]
    l1m = probe["loop1m_platonic_distill"]
    l50 = probe["loop50m_scaled_vs_baselines"]
    cb = report["safety_cb_400g"]

    def _compact_cmp(c: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "acpl_diff": round(float(c["acpl_diff_a_minus_b"]["mean_diff_a_minus_b"]), 4),
            "acpl_ci95": [
                round(float(c["acpl_diff_a_minus_b"]["ci_95_low"]), 4),
                round(float(c["acpl_diff_a_minus_b"]["ci_95_high"]), 4),
            ],
            "acpl_perm_p": float(c["acpl_diff_a_minus_b"]["perm_p_two_sided"]),
            "blunder150_diff_pct": round(
                100.0 * float(c["blunder_150_diff_a_minus_b"]["mean_diff_a_minus_b"]), 4
            ),
            "blunder150_perm_p": float(c["blunder_150_diff_a_minus_b"]["perm_p_two_sided"]),
            "wdl_brier_diff": round(float(c["wdl_brier_diff_a_minus_b"]["mean_diff_a_minus_b"]), 6),
            "wdl_brier_perm_p": float(c["wdl_brier_diff_a_minus_b"]["perm_p_two_sided"]),
            "hl_brier_diff": round(float(c["hl_brier_diff_a_minus_b"]["mean_diff_a_minus_b"]), 6),
            "hl_brier_perm_p": float(c["hl_brier_diff_a_minus_b"]["perm_p_two_sided"]),
            "top1_move_agreement": round(float(c["top1_move_agreement"]), 4),
            "mean_cp_saved_on_flips": round(float(c["mean_cp_saved_on_flips"]), 4),
        }

    def _compact_cb_match(stats: Mapping[str, Any], node_delta_pct: float) -> dict[str, Any]:
        bt = stats["bt_elo_delta"]
        perm = stats["opening_pair_permutation"]
        sprt = stats["pentanomial_sprt_0_50"]
        return {
            "games": int(stats["total_games"]),
            "wdl": f"{stats['wins_p1']}-{stats['draws']}-{stats['losses_p1']}",
            "score_rate": round(float(stats["score_rate_p1"]), 4),
            "pentanomial": dict(stats["pentanomial"]),
            "bt_elo": round(float(bt["elo"]), 2),
            "bt_ci95": [round(float(bt["ci_low"]), 2), round(float(bt["ci_high"]), 2)],
            "pair_perm_p_two_sided": float(perm["p_two_sided"]),
            "pair_perm_p_one_sided": float(perm["p_one_sided_greater"]),
            "sprt_0_50_llr": round(float(sprt["llr"]), 4),
            "sprt_0_50_decision": str(sprt["decision"]),
            "node_delta_pct": round(float(node_delta_pct), 2),
        }

    p_ent = cb["pooled_platonic_vs_entropy_200g"]
    p_haar = cb["platonic_vs_haar_100g"]
    p_unif = cb["platonic_vs_uniform_mcts8_100g"]

    return {
        "schema_version": str(report.get("schema_version", "interp39_v1")),
        "repo_root": ".",
        "tpu_k6_parity": {
            name: {
                "passed": bool(v["passed"]),
                "param_count": int(v["param_count"]),
                "max_abs_diff": float(v["max_abs_diff"]),
                "policy_kl": float(v["policy_kl"]),
                "top1_agreement": float(v["top1_agreement"]),
                "ref_logits": str(v["ref_logits"]),
            }
            for name, v in k6.items()
        },
        "tpu_puzzles_headline": {
            "loop_1m_scaled_pln": {
                "best_loop": report["tpu_training_and_eval"]["loop_1m_scaled_pln"]["eval"][
                    "best_puzzle_loop"
                ],
                "best_puzzle_accuracy_pct": report["tpu_training_and_eval"]["loop_1m_scaled_pln"][
                    "eval"
                ]["best_puzzle_accuracy_pct"],
                "best_puzzle_elo": report["tpu_training_and_eval"]["loop_1m_scaled_pln"]["eval"][
                    "best_puzzle_elo"
                ],
            },
            "loop_50m_scaled": {
                "best_loop": report["tpu_training_and_eval"]["loop_50m_scaled"]["eval"][
                    "best_puzzle_loop"
                ],
                "best_puzzle_accuracy_pct": report["tpu_training_and_eval"]["loop_50m_scaled"][
                    "eval"
                ]["best_puzzle_accuracy_pct"],
                "best_puzzle_elo": report["tpu_training_and_eval"]["loop_50m_scaled"]["eval"][
                    "best_puzzle_elo"
                ],
            },
        },
        "probe_300_arms": {
            k: {
                "acpl": round(float(v["policy"]["overall"]["acpl"]), 4),
                "blunder_150_pct": round(
                    100.0 * float(v["policy"]["overall"]["blunder_150_rate"]), 4
                ),
                "blunder_300_pct": round(
                    100.0 * float(v["policy"]["overall"]["blunder_300_rate"]), 4
                ),
                "median_cpl": round(float(v["policy"]["overall"]["median_cpl"]), 4),
                "wdl_brier": round(float(v["value_wdl"]["overall"]["brier"]), 6),
                "hl_brier": round(float(v["value_hl_gauss"]["overall"]["brier"]), 6),
            }
            for k, v in arms.items()
        },
        "loop1m_platonic_distill": {
            "zero_donor_at_inference": True,
            "r8_vs_prod_loop_1m": _compact_cmp(l1m["loop_1m_scaled_pln_r8_vs_prod_loop_1m_r8"]),
            "r12_vs_prod_loop_1m": _compact_cmp(l1m["loop_1m_scaled_pln_r12_vs_prod_loop_1m_r8"]),
            "r12_vs_r8": _compact_cmp(l1m["loop_1m_scaled_pln_r12_vs_loop_1m_scaled_pln_r8"]),
        },
        "loop50m_scaled_vs_dense": {
            "vs_prod_loop_50m": _compact_cmp(l50["loop_50m_scaled_r8_vs_prod_loop_50m_r8"]),
            "vs_dense_58m": _compact_cmp(l50["loop_50m_scaled_r8_vs_dense_58m"]),
            "gap_recovery_vs_dense_58m_pct": round(float(l50["gap_recovery_vs_dense_58m_pct"]), 2),
            "beats_dense_58m_policy_acpl": bool(l50["beats_dense_58m_policy_acpl"]),
            "beats_dense_58m_wdl_brier": bool(l50["beats_dense_58m_wdl_brier"]),
            "beats_dense_58m_hl_brier": bool(l50["beats_dense_58m_hl_brier"]),
        },
        "safety_cb_400g": {
            "strict_fide_ledger": dict(cb["strict_fide_ledger"]),
            "pooled_platonic_vs_entropy_200g": _compact_cb_match(
                p_ent["stats"], p_ent["telemetry"]["node_delta_pct_a_vs_b"]
            ),
            "platonic_vs_haar_100g": _compact_cb_match(
                p_haar["match_audit"]["recomputed_stats"], p_haar["node_delta_pct_a_vs_b"]
            ),
            "platonic_vs_uniform_mcts8_100g": _compact_cb_match(
                p_unif["match_audit"]["recomputed_stats"], p_unif["node_delta_pct_a_vs_b"]
            ),
        },
    }
