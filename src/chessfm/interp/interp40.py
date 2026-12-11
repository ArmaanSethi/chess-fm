"""INTERP #40: Geometric Verification of Platonic Distillation & Breaking the
Bidirectional Asymmetry Law.

Pure, deterministic float64 analysis library supporting two falsifiable questions
using the 8-Chip TPU Priority #1B checkpoints (``loop_1m_scaled_pln`` and
``loop_50m_scaled``, both ``loop_regime="ouro_halt"``) on the strict zero-leakage
250-calibration / 300-evaluation disjoint live MCTS-256 FEN4 split:

1. **Part A — Geometric Verification of Platonic Distillation
   (``loop_1m_scaled_pln`` vs ``prod_loop_1m``)**:
   - Exact orthogonal Procrustes maps (``ortho_err < 1e-12``) from:
     - ``prod_loop_50m (r=4) -> prod_loop_1m (r=4)`` vs
       ``prod_loop_50m (r=4) -> loop_1m_scaled_pln (r=4)``
     - ``Dense-58M (L12) -> prod_loop_1m (r=4)`` vs
       ``Dense-58M (L12) -> loop_1m_scaled_pln (r=4)``
     - ``loop_50m_scaled (r=4) -> loop_1m_scaled_pln (r=4)``
       (plus optional ``loop_50m_scaled (r=4) -> prod_loop_1m (r=4)``).
   - Quantifies whether Platonic distillation physically pulled ``Loop-1M``'s
     latent manifold closer to ``Loop-50M`` and ``Dense-58M`` on held-out
     ``R^2`` and cosine similarity.
   - Evaluates additive zero-gradient grafting
     (``Dense-58M L12 -> loop_1m_scaled_pln r=4 -> r=8``, ``alpha=0.6`` vs
     3-seed Haar control) to test whether Platonic distillation already absorbed
     the graft gain or whether zero-gradient grafting stacks further on top of
     ``loop_1m_scaled_pln``.

2. **Part B — Breaking the Bidirectional Asymmetry Law
   (``loop_50m_scaled -> Dense-58M L12``)**:
   - Tests whether replacing the weaker ``prod_loop_50m`` donor with the
     stronger ``loop_50m_scaled`` donor (``r=4`` and ``r=8`` states) in Reverse
     Plato's Key (``Loop -> Dense-58M L12``, ``alpha in [0.2, 0.4, 0.6]`` vs
     Native ``Dense-58M`` and 3-seed Haar control at ``alpha=0.4``) achieves
     positive reverse geometric specificity (significantly beating Haar) and/or
     beats Native ``Dense-58M`` in 1-node Policy ACPL, ``>=150cp`` blunder rate,
     and WDL Brier.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from chessfm.interp.interp30 import (
    DEFAULT_HAAR_SEEDS,
    DEFAULT_N_CALIB,
    DEFAULT_ORTHO_TOL,
)
from chessfm.interp.interp32 import (
    PHASES,
    _evaluate_value_head_metrics,
    _summarize_cp_losses,
)
from chessfm.interp.interp33 import (
    compute_gap_recovery_pct,
    compute_paired_comparison,
)

PART_A_GRAFT_ALPHA: float = 0.6
PART_B_ALPHAS: tuple[float, ...] = (0.2, 0.4, 0.6)
PART_B_HAAR_ALPHA: float = 0.4
SIGNIFICANCE_ALPHA: float = 0.05

PART_A_REQUIRED_PAIRS: tuple[str, ...] = (
    "prod_loop_50m_r4_to_prod_loop_1m_r4",
    "prod_loop_50m_r4_to_loop_1m_scaled_pln_r4",
    "dense_58m_l12_to_prod_loop_1m_r4",
    "dense_58m_l12_to_loop_1m_scaled_pln_r4",
    "loop_50m_scaled_r4_to_loop_1m_scaled_pln_r4",
)

PART_B_REQUIRED_PAIRS: tuple[str, ...] = (
    "prod_loop_50m_r4_to_dense_58m_l12",
    "loop_50m_scaled_r4_to_dense_58m_l12",
    "loop_50m_scaled_r8_to_dense_58m_l12",
)


# ---------------------------------------------------------------------------
# 1. Shared Arm & Alignment Helpers
# ---------------------------------------------------------------------------


def _extract_alignment_headline(align: Mapping[str, Any]) -> dict[str, Any]:
    """Extract compact float64 Procrustes + Haar alignment metrics."""
    proc = align["procrustes"]
    haar = align["haar_control"]
    return {
        "n_calib": int(align["n_calib"]),
        "n_eval": int(align["n_eval"]),
        "d_donor": int(align["d_donor"]),
        "d_recipient": int(align["d_recipient"]),
        "ortho_err": float(proc["ortho_err"]),
        "ortho_verified": bool(proc["ortho_verified"]),
        "scale": float(proc["scale"]),
        "fit_r2": float(proc["fit_r2"]),
        "fit_cosine": float(proc["fit_cosine"]),
        "heldout_r2": float(proc["heldout_r2"]),
        "heldout_cosine": float(proc["heldout_cosine"]),
        "haar_heldout_r2_mean": float(haar["heldout_r2_mean"]),
        "haar_heldout_cosine_mean": float(haar["heldout_cosine_mean"]),
        "delta_r2_vs_haar": float(proc["heldout_r2"]) - float(haar["heldout_r2_mean"]),
        "delta_cosine_vs_haar": float(proc["heldout_cosine"]) - float(haar["heldout_cosine_mean"]),
    }


def summarize_native_arm(
    arm: Mapping[str, Any],
    *,
    phases: Sequence[str],
    target_win_prob: np.ndarray,
    sf_cp_mover: np.ndarray,
) -> dict[str, Any]:
    """Summarize 1-node policy and value metrics for a single native reference arm."""
    cp = np.asarray(arm["top1_cp_loss"], dtype=np.float64)
    n = int(cp.size)
    if len(phases) != n:
        raise ValueError(f"Phase length mismatch: {len(phases)} vs {n}")

    return {
        "policy": {
            "overall": _summarize_cp_losses(cp.tolist()),
            "by_phase": {
                ph: _summarize_cp_losses([float(cp[i]) for i in range(n) if phases[i] == ph])
                for ph in PHASES
            },
        },
        "value": {
            "wdl_value": _evaluate_value_head_metrics(
                np.asarray(arm["wdl_expected"], dtype=np.float64),
                target_win_prob,
                sf_cp_mover,
                phases,
            ),
            "hl_gauss_value": _evaluate_value_head_metrics(
                np.asarray(arm["hl_expected"], dtype=np.float64),
                target_win_prob,
                sf_cp_mover,
                phases,
            ),
        },
    }


def evaluate_grafted_arm(
    arm: Mapping[str, Any],
    *,
    phases: Sequence[str],
    target_win_prob: np.ndarray,
    sf_cp_mover: np.ndarray,
    native_recip_arm: Mapping[str, Any],
    donor_arm: Mapping[str, Any],
    haar_mean_cp: np.ndarray | None = None,
    haar_mean_wdl_brier_vec: np.ndarray | None = None,
    n_boot: int = 2000,
    n_perm: int = 4000,
    seed: int = 40,
) -> dict[str, Any]:
    """Evaluate a grafted arm's policy & value metrics with paired permutation tests."""
    cp = np.asarray(arm["top1_cp_loss"], dtype=np.float64)
    nat_cp = np.asarray(native_recip_arm["top1_cp_loss"], dtype=np.float64)
    don_cp = np.asarray(donor_arm["top1_cp_loss"], dtype=np.float64)
    n = int(cp.size)
    if nat_cp.shape != (n,) or don_cp.shape != (n,) or len(phases) != n:
        raise ValueError("Shape mismatch among arm CP losses, reference arms, and phases")

    moves = list(arm["top1_moves_uci"])
    nat_moves = list(native_recip_arm["top1_moves_uci"])
    don_moves = list(donor_arm["top1_moves_uci"])

    overall = _summarize_cp_losses(cp.tolist())
    by_phase = {
        ph: _summarize_cp_losses([float(cp[i]) for i in range(n) if phases[i] == ph])
        for ph in PHASES
    }

    wdl_pred = np.asarray(arm["wdl_expected"], dtype=np.float64)
    hl_pred = np.asarray(arm["hl_expected"], dtype=np.float64)
    nat_wdl_pred = np.asarray(native_recip_arm["wdl_expected"], dtype=np.float64)
    nat_hl_pred = np.asarray(native_recip_arm["hl_expected"], dtype=np.float64)

    wdl_metrics = _evaluate_value_head_metrics(wdl_pred, target_win_prob, sf_cp_mover, phases)
    hl_metrics = _evaluate_value_head_metrics(hl_pred, target_win_prob, sf_cp_mover, phases)

    wdl_sq_err = (wdl_pred - target_win_prob) ** 2
    nat_wdl_sq_err = (nat_wdl_pred - target_win_prob) ** 2
    hl_sq_err = (hl_pred - target_win_prob) ** 2
    nat_hl_sq_err = (nat_hl_pred - target_win_prob) ** 2

    agree_nat = float(np.mean([m == nm for m, nm in zip(moves, nat_moves, strict=True)]))
    agree_don = float(np.mean([m == dm for m, dm in zip(moves, don_moves, strict=True)]))
    override_nat = 1.0 - agree_nat

    vs_native_cp = compute_paired_comparison(
        cp, nat_cp, n_boot=n_boot, n_perm=n_perm, seed=seed + 1
    )
    vs_donor_cp = compute_paired_comparison(cp, don_cp, n_boot=n_boot, n_perm=n_perm, seed=seed + 2)
    vs_native_wdl = compute_paired_comparison(
        wdl_sq_err, nat_wdl_sq_err, n_boot=n_boot, n_perm=n_perm, seed=seed + 3
    )
    vs_native_hl = compute_paired_comparison(
        hl_sq_err, nat_hl_sq_err, n_boot=n_boot, n_perm=n_perm, seed=seed + 4
    )

    vs_haar_cp: dict[str, Any] | None = None
    if haar_mean_cp is not None:
        vs_haar_cp = compute_paired_comparison(
            cp,
            np.asarray(haar_mean_cp, dtype=np.float64),
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 5,
        )

    vs_haar_wdl: dict[str, Any] | None = None
    if haar_mean_wdl_brier_vec is not None:
        vs_haar_wdl = compute_paired_comparison(
            wdl_sq_err,
            np.asarray(haar_mean_wdl_brier_vec, dtype=np.float64),
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 6,
        )

    return {
        "policy": {
            "overall": overall,
            "by_phase": by_phase,
            "gap_recovery_pct": compute_gap_recovery_pct(
                float(overall["acpl"]),
                float(np.mean(nat_cp)),
                float(np.mean(don_cp)),
            ),
            "move_agreement_with_native_recip": agree_nat,
            "move_override_rate_vs_native_recip": override_nat,
            "move_agreement_with_donor": agree_don,
            "paired_vs_native_recip": vs_native_cp,
            "paired_vs_donor": vs_donor_cp,
            "paired_vs_haar3": vs_haar_cp,
        },
        "value": {
            "wdl_value": wdl_metrics,
            "hl_gauss_value": hl_metrics,
            "wdl_brier_paired_vs_native_recip": vs_native_wdl,
            "hl_brier_paired_vs_native_recip": vs_native_hl,
            "wdl_brier_paired_vs_haar3": vs_haar_wdl,
        },
    }


def _aggregate_haar_arms(
    haar_arms_by_seed: Mapping[int, Mapping[str, Any]],
    *,
    phases: Sequence[str],
    target_win_prob: np.ndarray,
    sf_cp_mover: np.ndarray,
    native_recip_arm: Mapping[str, Any],
    donor_arm: Mapping[str, Any],
    n_boot: int = 2000,
    n_perm: int = 4000,
    seed: int = 40,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Summarize multi-seed Haar control arms and return mean per-position CP & WDL sq-error."""
    if not haar_arms_by_seed:
        raise ValueError("haar_arms_by_seed must be non-empty")

    per_seed: dict[str, Any] = {}
    cp_stack: list[np.ndarray] = []
    wdl_sq_stack: list[np.ndarray] = []
    acpls: list[float] = []
    b150s: list[float] = []
    wdl_briers: list[float] = []

    for idx, s in enumerate(sorted(haar_arms_by_seed)):
        arm = haar_arms_by_seed[s]
        ev = evaluate_grafted_arm(
            arm,
            phases=phases,
            target_win_prob=target_win_prob,
            sf_cp_mover=sf_cp_mover,
            native_recip_arm=native_recip_arm,
            donor_arm=donor_arm,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 100 + idx * 10,
        )
        per_seed[str(s)] = ev
        cp_arr = np.asarray(arm["top1_cp_loss"], dtype=np.float64)
        wdl_arr = np.asarray(arm["wdl_expected"], dtype=np.float64)
        cp_stack.append(cp_arr)
        wdl_sq_stack.append((wdl_arr - target_win_prob) ** 2)
        acpls.append(float(ev["policy"]["overall"]["acpl"]))
        b150s.append(100.0 * float(ev["policy"]["overall"]["blunder_150_rate"]))
        wdl_briers.append(float(ev["value"]["wdl_value"]["overall"]["brier"]))

    mean_cp_vec = np.mean(np.stack(cp_stack, axis=0), axis=0)
    mean_wdl_sq_vec = np.mean(np.stack(wdl_sq_stack, axis=0), axis=0)
    nat_cp = np.asarray(native_recip_arm["top1_cp_loss"], dtype=np.float64)
    nat_wdl_sq = (
        np.asarray(native_recip_arm["wdl_expected"], dtype=np.float64) - target_win_prob
    ) ** 2

    pooled_vs_native_cp = compute_paired_comparison(
        mean_cp_vec, nat_cp, n_boot=n_boot, n_perm=n_perm, seed=seed + 190
    )
    pooled_vs_native_wdl = compute_paired_comparison(
        mean_wdl_sq_vec, nat_wdl_sq, n_boot=n_boot, n_perm=n_perm, seed=seed + 191
    )

    summary = {
        "n_seeds": len(acpls),
        "seeds": [int(s) for s in sorted(haar_arms_by_seed)],
        "mean_acpl": float(np.mean(acpls)),
        "std_acpl": float(np.std(acpls)),
        "mean_blunder_150_pct": float(np.mean(b150s)),
        "mean_wdl_brier": float(np.mean(wdl_briers)),
        "std_wdl_brier": float(np.std(wdl_briers)),
        "paired_vs_native_recip": pooled_vs_native_cp,
        "wdl_brier_paired_vs_native_recip": pooled_vs_native_wdl,
        "per_seed": per_seed,
    }
    return summary, mean_cp_vec, mean_wdl_sq_vec


# ---------------------------------------------------------------------------
# 2. Part A: Geometric Verification of Platonic Distillation
# ---------------------------------------------------------------------------


def summarize_part_a_geometry(
    alignments: Mapping[str, Mapping[str, Any]],
    *,
    ortho_tol: float = DEFAULT_ORTHO_TOL,
) -> dict[str, Any]:
    """Quantify whether Platonic distillation pulled Loop-1M closer to Loop-50M & Dense-58M."""
    missing = [k for k in PART_A_REQUIRED_PAIRS if k not in alignments]
    if missing:
        raise KeyError(f"Missing required Part A alignment pairs: {missing}")

    pairs_summary = {k: _extract_alignment_headline(v) for k, v in alignments.items()}
    all_ortho_ok = all(
        float(v["ortho_err"]) < float(ortho_tol) and bool(v["ortho_verified"])
        for v in pairs_summary.values()
    )
    max_ortho_err = max(float(v["ortho_err"]) for v in pairs_summary.values())

    p50_to_1m_base = pairs_summary["prod_loop_50m_r4_to_prod_loop_1m_r4"]
    p50_to_1m_pln = pairs_summary["prod_loop_50m_r4_to_loop_1m_scaled_pln_r4"]
    d58_to_1m_base = pairs_summary["dense_58m_l12_to_prod_loop_1m_r4"]
    d58_to_1m_pln = pairs_summary["dense_58m_l12_to_loop_1m_scaled_pln_r4"]
    s50_to_1m_pln = pairs_summary["loop_50m_scaled_r4_to_loop_1m_scaled_pln_r4"]

    delta_r2_p50 = float(p50_to_1m_pln["heldout_r2"]) - float(p50_to_1m_base["heldout_r2"])
    delta_cos_p50 = float(p50_to_1m_pln["heldout_cosine"]) - float(p50_to_1m_base["heldout_cosine"])
    delta_r2_d58 = float(d58_to_1m_pln["heldout_r2"]) - float(d58_to_1m_base["heldout_r2"])
    delta_cos_d58 = float(d58_to_1m_pln["heldout_cosine"]) - float(d58_to_1m_base["heldout_cosine"])

    s50_delta: dict[str, float] | None = None
    if "loop_50m_scaled_r4_to_prod_loop_1m_r4" in pairs_summary:
        s50_to_1m_base = pairs_summary["loop_50m_scaled_r4_to_prod_loop_1m_r4"]
        s50_delta = {
            "heldout_r2_prod_1m": float(s50_to_1m_base["heldout_r2"]),
            "heldout_r2_scaled_pln": float(s50_to_1m_pln["heldout_r2"]),
            "delta_r2": float(s50_to_1m_pln["heldout_r2"]) - float(s50_to_1m_base["heldout_r2"]),
            "heldout_cosine_prod_1m": float(s50_to_1m_base["heldout_cosine"]),
            "heldout_cosine_scaled_pln": float(s50_to_1m_pln["heldout_cosine"]),
            "delta_cosine": float(s50_to_1m_pln["heldout_cosine"])
            - float(s50_to_1m_base["heldout_cosine"]),
        }

    return {
        "ortho_tol": float(ortho_tol),
        "all_ortho_verified": bool(all_ortho_ok),
        "max_ortho_err": float(max_ortho_err),
        "pairs": pairs_summary,
        "distillation_manifold_shifts": {
            "from_prod_loop_50m_r4": {
                "prod_loop_1m_r2": float(p50_to_1m_base["heldout_r2"]),
                "loop_1m_scaled_pln_r2": float(p50_to_1m_pln["heldout_r2"]),
                "delta_r2": delta_r2_p50,
                "prod_loop_1m_cosine": float(p50_to_1m_base["heldout_cosine"]),
                "loop_1m_scaled_pln_cosine": float(p50_to_1m_pln["heldout_cosine"]),
                "delta_cosine": delta_cos_p50,
                "pulled_closer": bool(delta_r2_p50 > 0.0 and delta_cos_p50 > 0.0),
            },
            "from_dense_58m_l12": {
                "prod_loop_1m_r2": float(d58_to_1m_base["heldout_r2"]),
                "loop_1m_scaled_pln_r2": float(d58_to_1m_pln["heldout_r2"]),
                "delta_r2": delta_r2_d58,
                "prod_loop_1m_cosine": float(d58_to_1m_base["heldout_cosine"]),
                "loop_1m_scaled_pln_cosine": float(d58_to_1m_pln["heldout_cosine"]),
                "delta_cosine": delta_cos_d58,
                "pulled_closer": bool(delta_r2_d58 > 0.0 and delta_cos_d58 > 0.0),
            },
            "from_loop_50m_scaled_r4": {
                "loop_1m_scaled_pln_r2": float(s50_to_1m_pln["heldout_r2"]),
                "loop_1m_scaled_pln_cosine": float(s50_to_1m_pln["heldout_cosine"]),
                "vs_prod_loop_1m": s50_delta,
            },
        },
    }


def evaluate_part_a_graft(
    *,
    procrustes_arm: Mapping[str, Any],
    haar_arms_by_seed: Mapping[int, Mapping[str, Any]],
    native_recip_arm: Mapping[str, Any],
    donor_arm: Mapping[str, Any],
    phases: Sequence[str],
    target_win_prob: np.ndarray,
    sf_cp_mover: np.ndarray,
    alpha: float = PART_A_GRAFT_ALPHA,
    n_boot: int = 2000,
    n_perm: int = 4000,
    seed: int = 40,
) -> dict[str, Any]:
    """Evaluate Dense-58M L12 -> loop_1m_scaled_pln r=4 additive grafting vs 3-seed Haar."""
    haar_summary, haar_mean_cp, haar_mean_wdl_sq = _aggregate_haar_arms(
        haar_arms_by_seed,
        phases=phases,
        target_win_prob=target_win_prob,
        sf_cp_mover=sf_cp_mover,
        native_recip_arm=native_recip_arm,
        donor_arm=donor_arm,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
    )

    proc_eval = evaluate_grafted_arm(
        procrustes_arm,
        phases=phases,
        target_win_prob=target_win_prob,
        sf_cp_mover=sf_cp_mover,
        native_recip_arm=native_recip_arm,
        donor_arm=donor_arm,
        haar_mean_cp=haar_mean_cp,
        haar_mean_wdl_brier_vec=haar_mean_wdl_sq,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 20,
    )

    vs_nat = proc_eval["policy"]["paired_vs_native_recip"]
    vs_haar = proc_eval["policy"]["paired_vs_haar3"]
    assert vs_haar is not None

    delta_vs_nat = float(vs_nat["mean_diff_a_minus_b"])
    p_vs_nat = float(vs_nat["perm_p_two_sided"])
    delta_vs_haar = float(vs_haar["mean_diff_a_minus_b"])
    p_vs_haar = float(vs_haar["perm_p_two_sided"])

    stacks_beyond_distill = bool(
        delta_vs_nat < 0.0
        and p_vs_nat < SIGNIFICANCE_ALPHA
        and delta_vs_haar < 0.0
        and p_vs_haar < SIGNIFICANCE_ALPHA
    )

    return {
        "donor": "dense_58m_l12",
        "recipient": "loop_1m_scaled_pln_r4_to_r8",
        "alpha": float(alpha),
        "procrustes": proc_eval,
        "haar_control": haar_summary,
        "headline": {
            "native_loop_1m_scaled_pln_acpl": float(np.mean(native_recip_arm["top1_cp_loss"])),
            "donor_dense_58m_acpl": float(np.mean(donor_arm["top1_cp_loss"])),
            "procrustes_acpl": float(proc_eval["policy"]["overall"]["acpl"]),
            "procrustes_blunder_150_pct": 100.0
            * float(proc_eval["policy"]["overall"]["blunder_150_rate"]),
            "procrustes_wdl_brier": float(proc_eval["value"]["wdl_value"]["overall"]["brier"]),
            "haar3_mean_acpl": float(haar_summary["mean_acpl"]),
            "haar3_mean_blunder_150_pct": float(haar_summary["mean_blunder_150_pct"]),
            "haar3_mean_wdl_brier": float(haar_summary["mean_wdl_brier"]),
            "delta_acpl_vs_native": delta_vs_nat,
            "perm_p_vs_native": p_vs_nat,
            "delta_acpl_vs_haar3": delta_vs_haar,
            "perm_p_vs_haar3": p_vs_haar,
            "gap_recovery_pct": float(proc_eval["policy"]["gap_recovery_pct"]),
            "graft_stacks_beyond_platonic_distill": stacks_beyond_distill,
        },
    }


# ---------------------------------------------------------------------------
# 3. Part B: Breaking the Bidirectional Asymmetry Law
# ---------------------------------------------------------------------------


def evaluate_part_b_reverse_donor(
    *,
    donor_label: str,
    procrustes_arms_by_alpha: Mapping[float, Mapping[str, Any]],
    haar_arms_by_seed: Mapping[int, Mapping[str, Any]],
    native_dense_arm: Mapping[str, Any],
    donor_native_arm: Mapping[str, Any],
    phases: Sequence[str],
    target_win_prob: np.ndarray,
    sf_cp_mover: np.ndarray,
    haar_alpha: float = PART_B_HAAR_ALPHA,
    n_boot: int = 2000,
    n_perm: int = 4000,
    seed: int = 40,
) -> dict[str, Any]:
    """Evaluate Reverse Plato's Key (loop_50m_scaled -> Dense-58M L12) for one donor tap."""
    if not procrustes_arms_by_alpha:
        raise ValueError("procrustes_arms_by_alpha must be non-empty")

    haar_summary, haar_mean_cp, haar_mean_wdl_sq = _aggregate_haar_arms(
        haar_arms_by_seed,
        phases=phases,
        target_win_prob=target_win_prob,
        sf_cp_mover=sf_cp_mover,
        native_recip_arm=native_dense_arm,
        donor_arm=donor_native_arm,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
    )

    sweep: dict[str, Any] = {}
    for idx, alpha in enumerate(sorted(procrustes_arms_by_alpha)):
        a_key = f"a{alpha:.1f}"
        sweep[a_key] = evaluate_grafted_arm(
            procrustes_arms_by_alpha[alpha],
            phases=phases,
            target_win_prob=target_win_prob,
            sf_cp_mover=sf_cp_mover,
            native_recip_arm=native_dense_arm,
            donor_arm=donor_native_arm,
            haar_mean_cp=haar_mean_cp,
            haar_mean_wdl_brier_vec=haar_mean_wdl_sq,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 20 + idx * 10,
        )

    best_key = min(sweep, key=lambda k: float(sweep[k]["policy"]["overall"]["acpl"]))
    best_arm = sweep[best_key]
    best_alpha = float(best_key[1:])

    haar_a_key = f"a{float(haar_alpha):.1f}"
    if haar_a_key not in sweep:
        raise KeyError(f"Expected alpha={haar_alpha} in procrustes_arms_by_alpha for Haar contrast")
    matched_proc = sweep[haar_a_key]

    matched_vs_haar = matched_proc["policy"]["paired_vs_haar3"]
    assert matched_vs_haar is not None
    matched_vs_nat = matched_proc["policy"]["paired_vs_native_recip"]
    best_vs_nat = best_arm["policy"]["paired_vs_native_recip"]
    best_vs_haar = best_arm["policy"]["paired_vs_haar3"]
    assert best_vs_haar is not None

    spec_delta_a04 = float(matched_vs_haar["mean_diff_a_minus_b"])
    spec_p_a04 = float(matched_vs_haar["perm_p_two_sided"])
    positive_specificity_a04 = bool(spec_delta_a04 < 0.0 and spec_p_a04 < SIGNIFICANCE_ALPHA)

    best_delta_vs_nat = float(best_vs_nat["mean_diff_a_minus_b"])
    best_p_vs_nat = float(best_vs_nat["perm_p_two_sided"])
    beats_native_sig = bool(best_delta_vs_nat < 0.0 and best_p_vs_nat < SIGNIFICANCE_ALPHA)
    beats_native_raw = bool(best_delta_vs_nat < 0.0)

    return {
        "donor_label": str(donor_label),
        "recipient_label": "dense_58m_l12",
        "haar_alpha": float(haar_alpha),
        "procrustes_alpha_sweep": sweep,
        "haar_control_at_a04": haar_summary,
        "headline": {
            "native_dense_58m_acpl": float(np.mean(native_dense_arm["top1_cp_loss"])),
            "donor_native_acpl": float(np.mean(donor_native_arm["top1_cp_loss"])),
            "a04_procrustes_acpl": float(matched_proc["policy"]["overall"]["acpl"]),
            "a04_procrustes_blunder_150_pct": 100.0
            * float(matched_proc["policy"]["overall"]["blunder_150_rate"]),
            "a04_procrustes_wdl_brier": float(
                matched_proc["value"]["wdl_value"]["overall"]["brier"]
            ),
            "a04_haar3_mean_acpl": float(haar_summary["mean_acpl"]),
            "a04_haar3_mean_blunder_150_pct": float(haar_summary["mean_blunder_150_pct"]),
            "a04_haar3_mean_wdl_brier": float(haar_summary["mean_wdl_brier"]),
            "a04_delta_acpl_vs_native": float(matched_vs_nat["mean_diff_a_minus_b"]),
            "a04_perm_p_vs_native": float(matched_vs_nat["perm_p_two_sided"]),
            "a04_specificity_delta_acpl_vs_haar3": spec_delta_a04,
            "a04_specificity_perm_p_vs_haar3": spec_p_a04,
            "positive_reverse_specificity_at_a04": positive_specificity_a04,
            "best_alpha": best_alpha,
            "best_acpl": float(best_arm["policy"]["overall"]["acpl"]),
            "best_blunder_150_pct": 100.0
            * float(best_arm["policy"]["overall"]["blunder_150_rate"]),
            "best_wdl_brier": float(best_arm["value"]["wdl_value"]["overall"]["brier"]),
            "best_delta_acpl_vs_native": best_delta_vs_nat,
            "best_perm_p_vs_native": best_p_vs_nat,
            "best_delta_acpl_vs_haar3": float(best_vs_haar["mean_diff_a_minus_b"]),
            "best_perm_p_vs_haar3": float(best_vs_haar["perm_p_two_sided"]),
            "beats_native_dense_raw": beats_native_raw,
            "beats_native_dense_significant": beats_native_sig,
        },
    }


def summarize_part_b_reverse_asymmetry(
    *,
    alignments: Mapping[str, Mapping[str, Any]],
    donor_r4_eval: Mapping[str, Any],
    donor_r8_eval: Mapping[str, Any],
    ortho_tol: float = DEFAULT_ORTHO_TOL,
) -> dict[str, Any]:
    """Synthesize Part B reverse geometry & grafting results across r=4 and r=8 donor states."""
    missing = [k for k in PART_B_REQUIRED_PAIRS if k not in alignments]
    if missing:
        raise KeyError(f"Missing required Part B alignment pairs: {missing}")

    pairs_summary = {k: _extract_alignment_headline(v) for k, v in alignments.items()}
    all_ortho_ok = all(
        float(v["ortho_err"]) < float(ortho_tol) and bool(v["ortho_verified"])
        for v in pairs_summary.values()
    )
    max_ortho_err = max(float(v["ortho_err"]) for v in pairs_summary.values())

    base_rev = pairs_summary["prod_loop_50m_r4_to_dense_58m_l12"]
    r4_rev = pairs_summary["loop_50m_scaled_r4_to_dense_58m_l12"]
    r8_rev = pairs_summary["loop_50m_scaled_r8_to_dense_58m_l12"]

    h_r4 = donor_r4_eval["headline"]
    h_r8 = donor_r8_eval["headline"]
    best_tap = "r4" if float(h_r4["best_acpl"]) <= float(h_r8["best_acpl"]) else "r8"
    best_h = h_r4 if best_tap == "r4" else h_r8

    return {
        "ortho_tol": float(ortho_tol),
        "all_ortho_verified": bool(all_ortho_ok),
        "max_ortho_err": float(max_ortho_err),
        "reverse_alignments": pairs_summary,
        "alignment_deltas_vs_prod_loop_50m": {
            "r4_delta_r2": float(r4_rev["heldout_r2"]) - float(base_rev["heldout_r2"]),
            "r4_delta_cosine": float(r4_rev["heldout_cosine"]) - float(base_rev["heldout_cosine"]),
            "r8_delta_r2": float(r8_rev["heldout_r2"]) - float(base_rev["heldout_r2"]),
            "r8_delta_cosine": float(r8_rev["heldout_cosine"]) - float(base_rev["heldout_cosine"]),
        },
        "donor_r4_to_dense_l12": donor_r4_eval,
        "donor_r8_to_dense_l12": donor_r8_eval,
        "verdict": {
            "positive_reverse_specificity_r4_a04": bool(
                h_r4["positive_reverse_specificity_at_a04"]
            ),
            "positive_reverse_specificity_r8_a04": bool(
                h_r8["positive_reverse_specificity_at_a04"]
            ),
            "breaks_asymmetry_specificity": bool(
                h_r4["positive_reverse_specificity_at_a04"]
                or h_r8["positive_reverse_specificity_at_a04"]
            ),
            "beats_native_dense_raw": bool(
                h_r4["beats_native_dense_raw"] or h_r8["beats_native_dense_raw"]
            ),
            "beats_native_dense_significant": bool(
                h_r4["beats_native_dense_significant"] or h_r8["beats_native_dense_significant"]
            ),
            "best_donor_tap": best_tap,
            "best_alpha": float(best_h["best_alpha"]),
            "best_acpl": float(best_h["best_acpl"]),
            "best_delta_acpl_vs_native": float(best_h["best_delta_acpl_vs_native"]),
            "best_perm_p_vs_native": float(best_h["best_perm_p_vs_native"]),
            "native_dense_58m_acpl": float(best_h["native_dense_58m_acpl"]),
        },
    }


# ---------------------------------------------------------------------------
# 4. Compact Summary Builder
# ---------------------------------------------------------------------------


def build_compact_interp40_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build compact, zero-devbox-path summary JSON from the full INTERP #40 report."""
    pa = report["part_a_platonic_distill_geometry"]
    pb = report["part_b_reverse_asymmetry"]

    return {
        "schema_version": str(report.get("schema_version", "interp40_v1")),
        "repo_root": ".",
        "elapsed_seconds": float(report.get("elapsed_seconds", 0.0)),
        "zero_leakage_split": dict(report["zero_leakage_split"]),
        "identity_graft_checks": dict(report["identity_graft_checks"]),
        "natives": {
            k: {
                "acpl": float(v["policy"]["overall"]["acpl"]),
                "blunder_150_pct": 100.0 * float(v["policy"]["overall"]["blunder_150_rate"]),
                "wdl_brier": float(v["value"]["wdl_value"]["overall"]["brier"]),
                "hl_brier": float(v["value"]["hl_gauss_value"]["overall"]["brier"]),
            }
            for k, v in report["natives"].items()
        },
        "part_a_platonic_distill_geometry": {
            "all_ortho_verified": bool(pa["geometry"]["all_ortho_verified"]),
            "max_ortho_err": float(pa["geometry"]["max_ortho_err"]),
            "pairs_r2_cos": {
                k: {
                    "heldout_r2": float(v["heldout_r2"]),
                    "heldout_cosine": float(v["heldout_cosine"]),
                    "ortho_err": float(v["ortho_err"]),
                }
                for k, v in pa["geometry"]["pairs"].items()
            },
            "distillation_manifold_shifts": pa["geometry"]["distillation_manifold_shifts"],
            "graft_a06_headline": pa["graft_dense_l12_to_loop1m_pln_r4"]["headline"],
        },
        "part_b_reverse_asymmetry": {
            "all_ortho_verified": bool(pb["all_ortho_verified"]),
            "max_ortho_err": float(pb["max_ortho_err"]),
            "reverse_alignments_r2_cos": {
                k: {
                    "heldout_r2": float(v["heldout_r2"]),
                    "heldout_cosine": float(v["heldout_cosine"]),
                    "ortho_err": float(v["ortho_err"]),
                }
                for k, v in pb["reverse_alignments"].items()
            },
            "alignment_deltas_vs_prod_loop_50m": pb["alignment_deltas_vs_prod_loop_50m"],
            "donor_r4_headline": pb["donor_r4_to_dense_l12"]["headline"],
            "donor_r8_headline": pb["donor_r8_to_dense_l12"]["headline"],
            "donor_r4_alpha_acpls": {
                k: {
                    "acpl": float(v["policy"]["overall"]["acpl"]),
                    "blunder_150_pct": 100.0 * float(v["policy"]["overall"]["blunder_150_rate"]),
                    "wdl_brier": float(v["value"]["wdl_value"]["overall"]["brier"]),
                    "delta_vs_native": float(
                        v["policy"]["paired_vs_native_recip"]["mean_diff_a_minus_b"]
                    ),
                    "perm_p_vs_native": float(
                        v["policy"]["paired_vs_native_recip"]["perm_p_two_sided"]
                    ),
                    "delta_vs_haar3": float(v["policy"]["paired_vs_haar3"]["mean_diff_a_minus_b"]),
                    "perm_p_vs_haar3": float(v["policy"]["paired_vs_haar3"]["perm_p_two_sided"]),
                }
                for k, v in pb["donor_r4_to_dense_l12"]["procrustes_alpha_sweep"].items()
            },
            "donor_r8_alpha_acpls": {
                k: {
                    "acpl": float(v["policy"]["overall"]["acpl"]),
                    "blunder_150_pct": 100.0 * float(v["policy"]["overall"]["blunder_150_rate"]),
                    "wdl_brier": float(v["value"]["wdl_value"]["overall"]["brier"]),
                    "delta_vs_native": float(
                        v["policy"]["paired_vs_native_recip"]["mean_diff_a_minus_b"]
                    ),
                    "perm_p_vs_native": float(
                        v["policy"]["paired_vs_native_recip"]["perm_p_two_sided"]
                    ),
                    "delta_vs_haar3": float(v["policy"]["paired_vs_haar3"]["mean_diff_a_minus_b"]),
                    "perm_p_vs_haar3": float(v["policy"]["paired_vs_haar3"]["perm_p_two_sided"]),
                }
                for k, v in pb["donor_r8_to_dense_l12"]["procrustes_alpha_sweep"].items()
            },
            "verdict": pb["verdict"],
        },
    }


__all__ = [
    "DEFAULT_HAAR_SEEDS",
    "DEFAULT_N_CALIB",
    "DEFAULT_ORTHO_TOL",
    "PART_A_GRAFT_ALPHA",
    "PART_A_REQUIRED_PAIRS",
    "PART_B_ALPHAS",
    "PART_B_HAAR_ALPHA",
    "PART_B_REQUIRED_PAIRS",
    "SIGNIFICANCE_ALPHA",
    "build_compact_interp40_summary",
    "evaluate_grafted_arm",
    "evaluate_part_a_graft",
    "evaluate_part_b_reverse_donor",
    "summarize_native_arm",
    "summarize_part_a_geometry",
    "summarize_part_b_reverse_asymmetry",
]
