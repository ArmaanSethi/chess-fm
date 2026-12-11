"""INTERP #34: The Half-Life of a Transplanted Thought — Continuation-Loop Wash-Out Law.

Tests the causal prediction from INTERP #33 on ``Loop-50M PLN (R=12)``:
  - INTERP #33 found ``Base r4->r8`` (4 continuation loops) recovered ``67.69%``
    of ``Dense-58M``'s policy gap (``47.74 -> 39.89 cp``, ``p=0.003``), while
    ``PLN r4->r12`` (8 continuation loops) recovered only ``40.55%``
    (``46.85 -> 42.51 cp``).
  - INTERP #34 holds ``Loop-50M PLN`` total depth fixed at ``R = 12`` and sweeps
    injection depth ``r_graft in [2, 4, 6, 8, 10, 12]`` (continuation loops
    ``k_rem = 12 - r_graft in [10, 8, 6, 4, 2, 0]``) at ``alpha = 0.6`` on the
    exact 300 live MCTS-256 contested positions & 250 disjoint calibration FEN4s
    from INTERP #33 (``overlap_count == 0``).

Pure, deterministic float64 analysis library supporting:
1. Legal-move masked policy KL divergence ``KL(p_graft(r) || p_native(r))``.
2. Nonlinear least-squares exponential decay fitting ``exp(-k / tau)`` and
   empirical half-life ``tau_half`` estimation for transplanted thoughts.
3. Latent perturbation norm & policy KL decay trajectory summarization.
4. Full depth-sweep evaluation (alignment, policy ACPL & gap recovery %,
   paired permutation tests vs Native ``PLN R=12``, vs ``Dense-58M``, vs
   ``r_graft = 4``, and vs 3-seed Haar control at optimal ``r*``, plus WDL &
   HL-Gauss value-head preservation audit and wash-out correlation test).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from chessfm.interp.interp30 import (
    DEFAULT_HAAR_SEEDS,
    DEFAULT_N_CALIB,
    DEFAULT_ORTHO_TOL,
    fit_and_eval_alignment_pair,
)
from chessfm.interp.interp32 import CP_CLIP, PHASES
from chessfm.interp.interp33 import (
    compute_gap_recovery_pct,
    compute_paired_comparison,
    evaluate_policy_arm,
    evaluate_value_preservation,
    select_disjoint_calibration_fen4s,
)

DEFAULT_R_GRAFTS: tuple[int, ...] = (2, 4, 6, 8, 10, 12)
DEFAULT_TOTAL_LOOPS: int = 12
DEFAULT_ALPHA: float = 0.6
DEFAULT_DECAY_INJECT_RS: tuple[int, ...] = (2, 4)


# ---------------------------------------------------------------------------
# 1. Legal-move masked policy KL divergence
# ---------------------------------------------------------------------------


def compute_legal_policy_kl(
    logits_p: np.ndarray,
    logits_q: np.ndarray,
    legal_indices_per_pos: Sequence[Sequence[int] | np.ndarray],
) -> np.ndarray:
    """Compute per-position ``KL(p || q)`` in nats over each position's legal moves.

    ``p = softmax(logits_p[legal])`` (grafted policy),
    ``q = softmax(logits_q[legal])`` (native policy).
    """
    lp = np.asarray(logits_p, dtype=np.float64)
    lq = np.asarray(logits_q, dtype=np.float64)
    if lp.shape != lq.shape or lp.ndim != 2:
        raise ValueError(f"Expected matching 2D logit arrays, got {lp.shape} vs {lq.shape}")
    n = lp.shape[0]
    if len(legal_indices_per_pos) != n:
        raise ValueError(
            f"Length mismatch: logits have {n} rows, got {len(legal_indices_per_pos)} masks"
        )

    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        idx = np.asarray(legal_indices_per_pos[i], dtype=np.int64)
        if idx.size == 0:
            raise ValueError(f"Empty legal move index list at position {i}")
        zp = lp[i, idx]
        zq = lq[i, idx]
        zp = zp - np.max(zp)
        zq = zq - np.max(zq)
        log_p = zp - math.log(float(np.sum(np.exp(zp))))
        log_q = zq - math.log(float(np.sum(np.exp(zq))))
        p = np.exp(log_p)
        kl = float(np.sum(p * (log_p - log_q)))
        out[i] = max(0.0, kl)
    return out


# ---------------------------------------------------------------------------
# 2. Exponential decay fitting & Thought Half-Life
# ---------------------------------------------------------------------------


def _golden_section_min(
    fn: Any,
    lo: float,
    hi: float,
    *,
    n_iter: int = 80,
) -> float:
    """Deterministic 1D golden-section minimization on ``[lo, hi]``."""
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    a = float(lo)
    b = float(hi)
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = float(fn(c))
    fd = float(fn(d))
    for _ in range(n_iter):
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - phi * (b - a)
            fc = float(fn(c))
        else:
            a = c
            c = d
            fc = fd
            d = a + phi * (b - a)
            fd = float(fn(d))
    return 0.5 * (a + b)


def fit_exponential_decay(
    k_steps: Sequence[int] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    *,
    max_lambda: float = 10.0,
) -> dict[str, Any]:
    """Fit ``y(k) = exp(-k / tau)`` via exact 1D nonlinear least squares in original space.

    Also computes empirical half-life via linear interpolation of the first
    crossing of ``0.5`` (if ``y`` drops to ``<= 0.5`` within the observed
    window) and goodness-of-fit ``R^2``.
    """
    k = np.asarray(k_steps, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if k.ndim != 1 or y.ndim != 1 or k.size != y.size or k.size < 2:
        raise ValueError(f"Expected matching 1D arrays with len >= 2, got {k.shape} and {y.shape}")

    def _sse(lam: float) -> float:
        pred = np.exp(-lam * k)
        diff = y - pred
        return float(np.dot(diff, diff))

    # Coarse grid search followed by golden-section refinement around best bracket
    grid = np.linspace(0.0, float(max_lambda), 401)
    grid_losses = np.array([_sse(float(g)) for g in grid], dtype=np.float64)
    best_idx = int(np.argmin(grid_losses))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(grid.size - 1, best_idx + 1)])
    lam_opt = _golden_section_min(_sse, lo, hi, n_iter=80)
    # Check boundary endpoints explicitly
    candidates = [(lam_opt, _sse(lam_opt)), (0.0, _sse(0.0)), (float(max_lambda), _sse(max_lambda))]
    lam_best, sse_best = min(candidates, key=lambda t: t[1])

    y_hat = np.exp(-lam_best * k)
    y_mean = float(np.mean(y))
    sst = float(np.sum((y - y_mean) ** 2))
    if sst > 1e-15:
        r2 = float(1.0 - sse_best / sst)
    else:
        r2 = 1.0 if sse_best <= 1e-15 else 0.0
    rmse = float(math.sqrt(sse_best / float(y.size)))

    if lam_best > 1e-9:
        tau_loops: float | None = float(1.0 / lam_best)
        tau_half_loops: float | None = float(math.log(2.0) / lam_best)
        decay_detected = True
    else:
        tau_loops = None
        tau_half_loops = None
        decay_detected = False

    # Empirical half-life: first linear crossing of 0.5
    emp_half: float | None = None
    for i in range(1, y.size):
        if y[i - 1] >= 0.5 and y[i] <= 0.5:
            dy = float(y[i - 1] - y[i])
            if dy > 1e-15:
                frac = float((y[i - 1] - 0.5) / dy)
                emp_half = float(k[i - 1] + frac * (k[i] - k[i - 1]))
            else:
                emp_half = float(k[i])
            break

    return {
        "lambda": float(lam_best),
        "tau_loops": tau_loops,
        "tau_half_loops": tau_half_loops,
        "empirical_half_life_loops": emp_half,
        "crossed_half_within_window": bool(emp_half is not None),
        "decay_detected": bool(decay_detected),
        "r2": float(r2),
        "rmse": float(rmse),
        "k_steps": [int(x) for x in k],
        "observed": [float(x) for x in y],
        "predicted": [float(x) for x in y_hat],
        "final_retention": float(y[-1]),
    }


def summarize_decay_trajectory(
    *,
    r_graft: int,
    total_loops: int,
    per_loop_rel_norms: Mapping[int, Sequence[float] | np.ndarray],
    per_loop_abs_norms: Mapping[int, Sequence[float] | np.ndarray],
    per_loop_policy_kl: Mapping[int, Sequence[float] | np.ndarray],
    per_loop_agree_native: Mapping[int, float] | None = None,
    per_loop_agree_dense: Mapping[int, float] | None = None,
) -> dict[str, Any]:
    """Summarize latent perturbation norm & policy KL decay across ``r = r_graft..total_loops``."""
    rs = list(range(int(r_graft), int(total_loops) + 1))
    if len(rs) < 2:
        raise ValueError(
            f"Need at least 2 loops for decay trajectory, got r={r_graft}..{total_loops}"
        )

    k_steps: list[int] = []
    rel_norm_means: list[float] = []
    kl_means: list[float] = []
    trajectory: list[dict[str, Any]] = []

    kl_r0 = float(np.mean(np.asarray(per_loop_policy_kl[rs[0]], dtype=np.float64)))
    for r in rs:
        k = r - int(r_graft)
        rn = np.asarray(per_loop_rel_norms[r], dtype=np.float64)
        an = np.asarray(per_loop_abs_norms[r], dtype=np.float64)
        kl = np.asarray(per_loop_policy_kl[r], dtype=np.float64)
        rn_mean = float(np.mean(rn))
        kl_mean = float(np.mean(kl))
        kl_rel = float(kl_mean / kl_r0) if kl_r0 > 1e-12 else 0.0

        k_steps.append(k)
        rel_norm_means.append(rn_mean)
        kl_means.append(kl_rel)

        row: dict[str, Any] = {
            "r": int(r),
            "k": int(k),
            "rel_norm_mean": rn_mean,
            "rel_norm_std": float(np.std(rn)),
            "rel_norm_median": float(np.median(rn)),
            "rel_norm_q25": float(np.percentile(rn, 25)),
            "rel_norm_q75": float(np.percentile(rn, 75)),
            "abs_norm_mean": float(np.mean(an)),
            "policy_kl_mean": kl_mean,
            "policy_kl_std": float(np.std(kl)),
            "policy_kl_median": float(np.median(kl)),
            "policy_kl_rel_to_r0": kl_rel,
        }
        if per_loop_agree_native is not None and r in per_loop_agree_native:
            row["top1_agreement_with_native_at_r"] = float(per_loop_agree_native[r])
        if per_loop_agree_dense is not None and r in per_loop_agree_dense:
            row["top1_agreement_with_dense"] = float(per_loop_agree_dense[r])
        trajectory.append(row)

    latent_fit = fit_exponential_decay(k_steps, rel_norm_means)
    kl_fit = fit_exponential_decay(k_steps, kl_means)

    return {
        "r_graft": int(r_graft),
        "total_loops": int(total_loops),
        "k_max": int(total_loops - r_graft),
        "n_positions": int(len(per_loop_rel_norms[rs[0]])),
        "initial_policy_kl_mean": float(kl_r0),
        "trajectory": trajectory,
        "latent_norm_decay": latent_fit,
        "policy_kl_decay": kl_fit,
    }


# ---------------------------------------------------------------------------
# 3. Correlation helper (Pearson & Spearman, pure numpy)
# ---------------------------------------------------------------------------


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average-tie rank array (pure numpy)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    sx = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sx[j + 1] == sx[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _pearson_and_spearman(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 2 or np.std(xa) <= 1e-15 or np.std(ya) <= 1e-15:
        return {"pearson_r": 0.0, "spearman_rho": 0.0}
    pearson = float(np.corrcoef(xa, ya)[0, 1])
    rx = _rankdata(xa)
    ry = _rankdata(ya)
    spearman = float(np.corrcoef(rx, ry)[0, 1])
    return {"pearson_r": pearson, "spearman_rho": spearman}


# ---------------------------------------------------------------------------
# 4. Depth sweep evaluation & compact summary
# ---------------------------------------------------------------------------


def evaluate_depth_sweep(
    *,
    positions: Sequence[Mapping[str, Any]],
    donor_arm: Mapping[str, Any],
    native_pln_arm: Mapping[str, Any],
    depth_arms: Mapping[int, Mapping[str, Any]],
    depth_alignments: Mapping[int, Mapping[str, Any]],
    haar_at_best_r_arms: Mapping[int, Mapping[str, Any]],
    best_r_override: int | None = None,
    total_loops: int = DEFAULT_TOTAL_LOOPS,
    alpha: float = DEFAULT_ALPHA,
    n_boot: int = 2000,
    n_perm: int = 4000,
    seed: int = 34,
) -> dict[str, Any]:
    """Assemble full INTERP #34 depth-sweep statistical evaluation on ``Loop-50M PLN (R=12)``."""
    phases = [str(p["phase"]) for p in positions]
    target_prob = np.array([float(p["sf_win_prob_mover"]) for p in positions], dtype=np.float64)

    donor_cp = np.asarray(donor_arm["top1_cp_loss"], dtype=np.float64)
    donor_moves = list(donor_arm["top1_moves_uci"])
    donor_wdl_sq = (np.asarray(donor_arm["wdl_expected"], dtype=np.float64) - target_prob) ** 2
    donor_hl_sq = (np.asarray(donor_arm["hl_expected"], dtype=np.float64) - target_prob) ** 2

    nat_cp = np.asarray(native_pln_arm["top1_cp_loss"], dtype=np.float64)
    nat_moves = list(native_pln_arm["top1_moves_uci"])
    nat_wdl_sq = (np.asarray(native_pln_arm["wdl_expected"], dtype=np.float64) - target_prob) ** 2
    nat_hl_sq = (np.asarray(native_pln_arm["hl_expected"], dtype=np.float64) - target_prob) ** 2

    r4_cp = np.asarray(depth_arms[4]["top1_cp_loss"], dtype=np.float64) if 4 in depth_arms else None

    sorted_rs = sorted(depth_arms.keys())
    depth_sweep: dict[str, Any] = {}
    best_r = sorted_rs[0]
    best_acpl = math.inf

    k_rems: list[float] = []
    acpls: list[float] = []
    gap_recs: list[float] = []

    for idx, r_graft in enumerate(sorted_rs):
        rkey = f"r_{r_graft}"
        k_rem = int(total_loops - r_graft)
        arm = depth_arms[r_graft]
        cp_arr = np.asarray(arm["top1_cp_loss"], dtype=np.float64)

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
        vs_r4 = (
            compute_paired_comparison(
                cp_arr, r4_cp, n_boot=n_boot, n_perm=n_perm, seed=seed + 2000 + 100 * (idx + 1)
            )
            if r4_cp is not None
            else None
        )

        acpl_val = float(pol_res["overall"]["acpl"])
        gap_rec = float(pol_res["gap_recovery_pct"])
        k_rems.append(float(k_rem))
        acpls.append(acpl_val)
        gap_recs.append(gap_rec)

        depth_sweep[rkey] = {
            "r_graft": int(r_graft),
            "k_rem": int(k_rem),
            "alpha": float(alpha),
            "alignment": dict(depth_alignments[r_graft]),
            "policy": pol_res,
            "vs_r4": vs_r4,
            "value": val_res,
        }
        if acpl_val < best_acpl:
            best_acpl = acpl_val
            best_r = int(r_graft)

    if best_r_override is not None:
        best_r = int(best_r_override)
    best_r_key = f"r_{best_r}"
    best_cp = np.asarray(depth_arms[best_r]["top1_cp_loss"], dtype=np.float64)

    # 3-Seed Haar random orthogonal control at best_r
    haar_per_seed: dict[str, Any] = {}
    haar_cp_stack: list[np.ndarray] = []
    haar_wdl_briers: list[float] = []
    haar_hl_briers: list[float] = []
    for idx, hseed in enumerate(sorted(haar_at_best_r_arms.keys())):
        arm = haar_at_best_r_arms[hseed]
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
            seed=seed + 4000 + 100 * (idx + 1),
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
            seed=seed + 5000 + 100 * (idx + 1),
        )
        haar_wdl_briers.append(float(val_res["wdl_value"]["overall"]["brier"]))
        haar_hl_briers.append(float(val_res["hl_gauss_value"]["overall"]["brier"]))
        haar_per_seed[f"seed_{hseed}"] = {
            "seed": int(hseed),
            "policy": pol_res,
            "value": val_res,
        }

    haar_mean_cp = np.mean(np.stack(haar_cp_stack, axis=0), axis=0)
    haar_acpls = [float(v["policy"]["overall"]["acpl"]) for v in haar_per_seed.values()]
    haar_b150s = [float(v["policy"]["overall"]["blunder_150_rate"]) for v in haar_per_seed.values()]
    haar_b300s = [float(v["policy"]["overall"]["blunder_300_rate"]) for v in haar_per_seed.values()]

    haar_at_best_r = {
        "r_graft": int(best_r),
        "k_rem": int(total_loops - best_r),
        "alpha": float(alpha),
        "n_seeds": len(haar_at_best_r_arms),
        "mean_acpl": float(np.mean(haar_acpls)),
        "std_acpl": float(np.std(haar_acpls)),
        "mean_blunder_150_rate": float(np.mean(haar_b150s)),
        "mean_blunder_300_rate": float(np.mean(haar_b300s)),
        "mean_wdl_brier": float(np.mean(haar_wdl_briers)),
        "mean_hl_brier": float(np.mean(haar_hl_briers)),
        "procrustes_best_r_vs_haar_mean": compute_paired_comparison(
            best_cp, haar_mean_cp, n_boot=n_boot, n_perm=n_perm, seed=seed + 7000
        ),
        "haar_mean_vs_native_pln": compute_paired_comparison(
            haar_mean_cp, nat_cp, n_boot=n_boot, n_perm=n_perm, seed=seed + 7100
        ),
        "per_seed": haar_per_seed,
    }

    best_entry = depth_sweep[best_r_key]
    best_summary = {
        "r_graft": int(best_r),
        "k_rem": int(total_loops - best_r),
        "alpha": float(alpha),
        "acpl": float(best_entry["policy"]["overall"]["acpl"]),
        "gap_recovery_pct": float(best_entry["policy"]["gap_recovery_pct"]),
        "rescued_ge_65pct": bool(float(best_entry["policy"]["gap_recovery_pct"]) >= 65.0),
        "p_vs_native": float(best_entry["policy"]["vs_native_recip"]["perm_p_two_sided"]),
        "p_vs_dense": float(best_entry["policy"]["vs_dense_58m"]["perm_p_two_sided"]),
        "p_vs_r4": (
            float(best_entry["vs_r4"]["perm_p_two_sided"])
            if best_entry["vs_r4"] is not None
            else None
        ),
        "p_vs_haar_mean": float(
            haar_at_best_r["procrustes_best_r_vs_haar_mean"]["perm_p_two_sided"]
        ),
        "wdl_brier": float(best_entry["value"]["wdl_value"]["overall"]["brier"]),
        "hl_brier": float(best_entry["value"]["hl_gauss_value"]["overall"]["brier"]),
        "wdl_brier_p_vs_native": float(
            best_entry["value"]["wdl_brier_vs_native_recip"]["perm_p_two_sided"]
        ),
    }

    washout_corr = {
        "k_rem_vs_gap_recovery": _pearson_and_spearman(k_rems, gap_recs),
        "k_rem_vs_acpl": _pearson_and_spearman(k_rems, acpls),
    }

    return {
        "total_loops": int(total_loops),
        "alpha": float(alpha),
        "depth_sweep": depth_sweep,
        "best_r_graft": best_summary,
        "haar_at_best_r": haar_at_best_r,
        "washout_law_correlation": washout_corr,
    }


def build_compact_interp34_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact JSON summary for INTERP #34."""
    natives = report["natives"]
    sweep = report["depth_sweep_results"]["depth_sweep"]
    best_r = report["depth_sweep_results"]["best_r_graft"]
    haar = report["depth_sweep_results"]["haar_at_best_r"]
    corr = report["depth_sweep_results"]["washout_law_correlation"]
    decay = report["decay_trajectories"]

    compact_sweep: dict[str, Any] = {}
    for rkey, entry in sweep.items():
        pol = entry["policy"]
        val = entry["value"]
        aln = entry["alignment"]["procrustes"]
        compact_sweep[rkey] = {
            "r_graft": int(entry["r_graft"]),
            "k_rem": int(entry["k_rem"]),
            "ortho_err": float(aln["ortho_err"]),
            "heldout_r2": float(aln["heldout_r2"]),
            "heldout_cosine": float(aln["heldout_cosine"]),
            "acpl": float(pol["overall"]["acpl"]),
            "blunder_150_rate": float(pol["overall"]["blunder_150_rate"]),
            "blunder_300_rate": float(pol["overall"]["blunder_300_rate"]),
            "gap_recovery_pct": float(pol["gap_recovery_pct"]),
            "p_vs_native": float(pol["vs_native_recip"]["perm_p_two_sided"]),
            "p_vs_dense": float(pol["vs_dense_58m"]["perm_p_two_sided"]),
            "p_vs_r4": (
                float(entry["vs_r4"]["perm_p_two_sided"]) if entry["vs_r4"] is not None else None
            ),
            "wdl_brier": float(val["wdl_value"]["overall"]["brier"]),
            "hl_brier": float(val["hl_gauss_value"]["overall"]["brier"]),
            "wdl_brier_p_vs_native": float(val["wdl_brier_vs_native_recip"]["perm_p_two_sided"]),
            "hl_brier_p_vs_native": float(val["hl_brier_vs_native_recip"]["perm_p_two_sided"]),
            "by_phase_acpl": {ph: float(pol["by_phase"][ph]["acpl"]) for ph in PHASES},
        }

    compact_half_life: dict[str, Any] = {}
    for dkey, dval in decay.items():
        ln = dval["latent_norm_decay"]
        kl = dval["policy_kl_decay"]
        compact_half_life[dkey] = {
            "r_graft": int(dval["r_graft"]),
            "k_max": int(dval["k_max"]),
            "latent_norm_tau_loops": ln["tau_loops"],
            "latent_norm_tau_half_loops": ln["tau_half_loops"],
            "latent_norm_empirical_half_life": ln["empirical_half_life_loops"],
            "latent_norm_exp_r2": float(ln["r2"]),
            "latent_norm_final_retention": float(ln["final_retention"]),
            "policy_kl_initial_nats": float(dval["initial_policy_kl_mean"]),
            "policy_kl_tau_loops": kl["tau_loops"],
            "policy_kl_tau_half_loops": kl["tau_half_loops"],
            "policy_kl_empirical_half_life": kl["empirical_half_life_loops"],
            "policy_kl_exp_r2": float(kl["r2"]),
            "policy_kl_final_retention": float(kl["final_retention"]),
            "rel_norm_by_k": [float(row["rel_norm_mean"]) for row in dval["trajectory"]],
            "policy_kl_by_k": [float(row["policy_kl_mean"]) for row in dval["trajectory"]],
        }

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
        "depth_sweep": compact_sweep,
        "best_r_graft": dict(best_r),
        "haar_at_best_r": {
            "r_graft": int(haar["r_graft"]),
            "k_rem": int(haar["k_rem"]),
            "alpha": float(haar["alpha"]),
            "mean_acpl": float(haar["mean_acpl"]),
            "std_acpl": float(haar["std_acpl"]),
            "mean_blunder_150_rate": float(haar["mean_blunder_150_rate"]),
            "mean_blunder_300_rate": float(haar["mean_blunder_300_rate"]),
            "mean_wdl_brier": float(haar["mean_wdl_brier"]),
            "mean_hl_brier": float(haar["mean_hl_brier"]),
            "procrustes_vs_haar_diff_cp": float(
                haar["procrustes_best_r_vs_haar_mean"]["mean_diff_a_minus_b"]
            ),
            "procrustes_vs_haar_p": float(
                haar["procrustes_best_r_vs_haar_mean"]["perm_p_two_sided"]
            ),
        },
        "washout_law_correlation": dict(corr),
        "half_life": compact_half_life,
    }


__all__ = [
    "CP_CLIP",
    "DEFAULT_ALPHA",
    "DEFAULT_DECAY_INJECT_RS",
    "DEFAULT_HAAR_SEEDS",
    "DEFAULT_N_CALIB",
    "DEFAULT_ORTHO_TOL",
    "DEFAULT_R_GRAFTS",
    "DEFAULT_TOTAL_LOOPS",
    "PHASES",
    "build_compact_interp34_summary",
    "compute_gap_recovery_pct",
    "compute_legal_policy_kl",
    "compute_paired_comparison",
    "evaluate_depth_sweep",
    "fit_and_eval_alignment_pair",
    "fit_exponential_decay",
    "select_disjoint_calibration_fen4s",
    "summarize_decay_trajectory",
]
