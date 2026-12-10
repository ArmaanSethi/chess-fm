"""INTERP #29: Full-Population Out-of-Sample Validation & Mechanistic Decomposition of Move-Square Platonic Gating.

Pure, deterministic, float64-based analysis library rigorously testing INTERP #28's
``d_plat_move_sq`` 3.125x Pareto discovery across the ENTIRE live Procrustes override
populations with strict opening-pair-level 5-fold cross-validation (zero leakage):

1. **Full 50M Override Population**: all 487 Match-1 Procrustes overrides across all 100 games
   (50 opening pairs, 10 opening pairs = 20 games per CV fold).
2. **Full 1M Procrustes Override Populations**:
   - Match-2 random-gated SLERP Procrustes overrides (unbiased 1M scale-invariance test).
   - Match-1 entropy-gated SLERP Procrustes overrides (entropy-pre-filtered 1M cohort).
3. **5-Fold Opening-Pair-Level Cross-Validation**:
   - Fits the quantile threshold ``tau`` strictly on 4 training folds (40 opening pairs) and
     evaluates strictly out-of-sample on the held-out fold (10 opening pairs) across retention
     fractions ``q in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00)``.
   - Compares ``d_plat_move_sq``, ``d_plat_global``, ``d_plat_max``, ``policy_entropy``,
     ``d_haar_move_sq`` (Haar negative control), and ``always_on (q=1.0)``.
4. **Mechanistic Decomposition**:
   - Quartile breakdown (Q1..Q4) of ``d_plat_move_sq`` showing ``mean_delta_cp``, rescue rate,
     and collateral damage rate across quartiles, plus Q4-vs-Q1 permutation tests and Spearman
     rank correlations with ``delta_cp_override``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp25 import PlatosPlyRecord
from chessfm.interp.latent_safety import sanitize_for_json

CV_SIGNAL_NAMES: tuple[str, ...] = (
    "d_plat_move_sq",
    "d_plat_global",
    "d_plat_max",
    "policy_entropy",
    "d_haar_move_sq",
)

CV_RETENTION_FRACTIONS: tuple[float, ...] = (
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    1.00,
)

DEFAULT_N_FOLDS: int = 5


# ---------------------------------------------------------------------------
# 1. Statistical helpers (vectorized permutation tests & Spearman rho)
# ---------------------------------------------------------------------------


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute exact 1-based average ranks (tie-safe) in float64."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_x = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def two_sample_permutation_test_mean_diff(
    group_a: np.ndarray,
    group_b: np.ndarray,
    *,
    n_perm: int = 2000,
    seed: int = 29,
) -> dict[str, float]:
    """Two-sample permutation test on ``mean(group_a) - mean(group_b)``."""
    a = np.asarray(group_a, dtype=np.float64)
    b = np.asarray(group_b, dtype=np.float64)
    na = a.size
    nb = b.size
    if na == 0 or nb == 0:
        return {
            "obs_diff": 0.0,
            "p_two_sided": 1.0,
            "p_one_sided_gt": 0.5,
        }

    obs_diff = float(np.mean(a) - np.mean(b))
    if n_perm <= 0:
        return {
            "obs_diff": obs_diff,
            "p_two_sided": 1.0,
            "p_one_sided_gt": 0.5,
        }

    pooled = np.concatenate([a, b])
    n_tot = pooled.size
    total_sum = float(np.sum(pooled))
    rng = np.random.default_rng(int(seed))

    ge_abs = 0
    ge_one = 0
    chunk = 500
    remaining = int(n_perm)
    inv_na = 1.0 / float(na)
    inv_nb = 1.0 / float(nb)

    while remaining > 0:
        m = min(chunk, remaining)
        # Random selection of na indices per row without replacement via argpartition
        keys = rng.random((m, n_tot))
        idx_a = np.argpartition(keys, na - 1, axis=1)[:, :na]
        sum_a = np.sum(pooled[idx_a], axis=1)
        mean_a = sum_a * inv_na
        mean_b = (total_sum - sum_a) * inv_nb
        diffs = mean_a - mean_b
        ge_abs += int(np.sum(np.abs(diffs) >= abs(obs_diff) - 1e-12))
        ge_one += int(np.sum(diffs >= obs_diff - 1e-12))
        remaining -= m

    p_two = float((ge_abs + 1) / float(n_perm + 1))
    p_one = float((ge_one + 1) / float(n_perm + 1))
    return {
        "obs_diff": obs_diff,
        "p_two_sided": min(1.0, p_two),
        "p_one_sided_gt": min(1.0, p_one),
    }


def spearman_with_permutation_p(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_perm: int = 2000,
    seed: int = 29,
) -> dict[str, float]:
    """Compute tie-safe Spearman rank correlation with exact permutation p-values."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    n = xv.size
    if n < 3 or yv.size != n:
        return {"rho": 0.0, "p_two_sided": 1.0, "p_one_sided_gt": 0.5}

    rx = _average_ranks(xv)
    ry = _average_ranks(yv)
    rx_c = rx - float(np.mean(rx))
    ry_c = ry - float(np.mean(ry))
    nx = float(np.linalg.norm(rx_c))
    ny = float(np.linalg.norm(ry_c))
    if nx <= 1e-15 or ny <= 1e-15:
        return {"rho": 0.0, "p_two_sided": 1.0, "p_one_sided_gt": 0.5}

    rx_u = rx_c / nx
    ry_u = ry_c / ny
    obs_rho = float(np.clip(np.dot(rx_u, ry_u), -1.0, 1.0))

    if n_perm <= 0:
        return {"rho": obs_rho, "p_two_sided": 1.0, "p_one_sided_gt": 0.5}

    rng = np.random.default_rng(int(seed))
    ge_abs = 0
    ge_one = 0
    chunk = 500
    remaining = int(n_perm)
    while remaining > 0:
        m = min(chunk, remaining)
        # Generate m random permutations of ry_u
        perm_idx = np.argsort(rng.random((m, n)), axis=1)
        perm_rhos = ry_u[perm_idx] @ rx_u
        ge_abs += int(np.sum(np.abs(perm_rhos) >= abs(obs_rho) - 1e-12))
        ge_one += int(np.sum(perm_rhos >= obs_rho - 1e-12))
        remaining -= m

    p_two = float((ge_abs + 1) / float(n_perm + 1))
    p_one = float((ge_one + 1) / float(n_perm + 1))
    return {
        "rho": obs_rho,
        "p_two_sided": min(1.0, p_two),
        "p_one_sided_gt": min(1.0, p_one),
    }


# ---------------------------------------------------------------------------
# 2. Opening-pair fold assignment & override population helpers
# ---------------------------------------------------------------------------


def assign_opening_pair_folds(
    pair_indices: Sequence[int],
    *,
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = 29,
) -> dict[int, int]:
    """Deterministically assign unique opening ``pair_idx`` values to ``n_folds`` balanced folds."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    unique_pairs = sorted({int(p) for p in pair_indices})
    if len(unique_pairs) < n_folds:
        raise ValueError(
            f"Need at least {n_folds} unique opening pairs for {n_folds}-fold CV, "
            f"got {len(unique_pairs)}"
        )
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(np.array(unique_pairs, dtype=np.int64))
    return {int(pair_id): int(idx % n_folds) for idx, pair_id in enumerate(perm)}


def _join_override_records(
    records: Sequence[PlatosPlyRecord],
    signals_by_fen4: Mapping[str, Mapping[str, float]],
    signal_names: Sequence[str] = CV_SIGNAL_NAMES,
) -> tuple[list[PlatosPlyRecord], dict[str, np.ndarray]]:
    """Join override records with their precomputed signal dictionary."""
    joined_recs: list[PlatosPlyRecord] = []
    signal_lists: dict[str, list[float]] = {name: [] for name in signal_names}

    for rec in records:
        if not rec.overrode_move:
            continue
        sig = signals_by_fen4.get(rec.pre_fen4)
        if sig is None:
            raise KeyError(f"Missing signal entry for override FEN4: {rec.pre_fen4!r}")
        joined_recs.append(rec)
        for name in signal_names:
            if name == "policy_entropy":
                val = (
                    float(rec.policy_entropy)
                    if rec.policy_entropy is not None
                    else float(sig["policy_entropy_recomputed"])
                )
            else:
                if name not in sig:
                    raise KeyError(f"Signal {name!r} missing for FEN4 {rec.pre_fen4!r}")
                val = float(sig[name])
            signal_lists[name].append(val)

    arrays = {name: np.array(vals, dtype=np.float64) for name, vals in signal_lists.items()}
    return joined_recs, arrays


def evaluate_override_population_baseline(
    records: Sequence[PlatosPlyRecord],
    *,
    label: str,
) -> dict[str, Any]:
    """Summarize the full always-on override population."""
    ov = [r for r in records if r.overrode_move]
    n = len(ov)
    if n == 0:
        return {"label": label, "n_overrides": 0}

    deltas = np.array([r.delta_cp_override for r in ov], dtype=np.float64)
    cp_nat = np.array([r.cp_loss_native for r in ov], dtype=np.float64)
    cp_play = np.array([r.cp_loss_played for r in ov], dtype=np.float64)
    r150 = int(np.sum((cp_nat >= 150.0) & (cp_play < 150.0)))
    c150 = int(np.sum((cp_nat < 150.0) & (cp_play >= 150.0)))
    r100 = int(np.sum((cp_nat >= 100.0) & (cp_play < 100.0)))
    c100 = int(np.sum((cp_nat < 100.0) & (cp_play >= 100.0)))

    return {
        "label": label,
        "n_overrides": n,
        "n_unique_fen4": len({r.pre_fen4 for r in ov}),
        "n_opening_pairs": len({r.pair_idx for r in ov}),
        "n_games": len({r.game_id for r in ov}),
        "total_delta_cp": float(np.sum(deltas)),
        "mean_delta_cp": float(np.mean(deltas)),
        "median_delta_cp": float(np.median(deltas)),
        "std_delta_cp": float(np.std(deltas)),
        "n_rescued_150cp": r150,
        "n_collateral_150cp": c150,
        "net_blunder_reduction_150cp": int(r150 - c150),
        "rescue_rate_150cp": float(r150 / float(n)),
        "collateral_rate_150cp": float(c150 / float(n)),
        "n_rescued_100cp": r100,
        "n_collateral_100cp": c100,
        "net_blunder_reduction_100cp": int(r100 - c100),
        "mean_cp_loss_native": float(np.mean(cp_nat)),
        "mean_cp_loss_played": float(np.mean(cp_play)),
        "blunder_rate_native_150cp": float(np.mean(cp_nat >= 150.0)),
    }


# ---------------------------------------------------------------------------
# 3. 5-Fold Opening-Pair-Level Cross-Validation (zero leakage)
# ---------------------------------------------------------------------------


def evaluate_opening_pair_cv(
    records: Sequence[PlatosPlyRecord],
    signals_by_fen4: Mapping[str, Mapping[str, float]],
    *,
    label: str,
    retention_fractions: Sequence[float] = CV_RETENTION_FRACTIONS,
    signal_names: Sequence[str] = CV_SIGNAL_NAMES,
    n_folds: int = DEFAULT_N_FOLDS,
    n_perm: int = 2000,
    seed: int = 29,
) -> dict[str, Any]:
    """Run strict opening-pair-level K-fold CV calibrating quantile thresholds out-of-sample."""
    ov, signal_arrays = _join_override_records(records, signals_by_fen4, signal_names=signal_names)
    n = len(ov)
    if n == 0:
        return {"label": label, "n_overrides": 0, "signals": {}}

    pair_arr = np.array([int(r.pair_idx) for r in ov], dtype=np.int64)
    fold_map = assign_opening_pair_folds(pair_arr.tolist(), n_folds=n_folds, seed=seed)
    fold_ids = np.array([fold_map[int(p)] for p in pair_arr], dtype=np.int64)

    # Explicit zero-leakage verification across folds
    fold_pair_counts: list[int] = []
    fold_override_counts: list[int] = []
    for f in range(n_folds):
        test_pairs = set(pair_arr[fold_ids == f].tolist())
        train_pairs = set(pair_arr[fold_ids != f].tolist())
        if test_pairs & train_pairs:
            raise RuntimeError(
                f"Opening-pair leakage detected in fold {f}: {test_pairs & train_pairs}"
            )
        fold_pair_counts.append(len(test_pairs))
        fold_override_counts.append(int(np.sum(fold_ids == f)))

    deltas = np.array([r.delta_cp_override for r in ov], dtype=np.float64)
    cp_nat = np.array([r.cp_loss_native for r in ov], dtype=np.float64)
    cp_play = np.array([r.cp_loss_played for r in ov], dtype=np.float64)
    rescued_150 = ((cp_nat >= 150.0) & (cp_play < 150.0)).astype(np.int64)
    collat_150 = ((cp_nat < 150.0) & (cp_play >= 150.0)).astype(np.int64)
    rescued_100 = ((cp_nat >= 100.0) & (cp_play < 100.0)).astype(np.int64)
    collat_100 = ((cp_nat < 100.0) & (cp_play >= 100.0)).astype(np.int64)

    always_on_total_dcp = float(np.sum(deltas))
    always_on_net_150 = int(np.sum(rescued_150) - np.sum(collat_150))

    signals_out: dict[str, list[dict[str, Any]]] = {}
    for s_idx, sig_name in enumerate(signal_names):
        scores = signal_arrays[sig_name]
        rows: list[dict[str, Any]] = []
        for q_idx, q_raw in enumerate(retention_fractions):
            q = float(q_raw)
            if not (0.0 < q <= 1.0):
                raise ValueError(f"Retention fraction q must be in (0, 1], got {q}")

            accepted_oos = np.zeros(n, dtype=bool)
            taus: list[float] = []
            fold_totals: list[float] = []

            for f in range(n_folds):
                test_mask = fold_ids == f
                train_mask = ~test_mask
                train_scores = scores[train_mask]
                test_scores = scores[test_mask]

                if q >= 1.0 - 1e-12:
                    tau_f = float(np.min(train_scores))
                    acc_f = np.ones(test_scores.size, dtype=bool)
                else:
                    tau_f = float(np.quantile(train_scores, 1.0 - q))
                    acc_f = test_scores >= tau_f

                taus.append(tau_f)
                accepted_oos[test_mask] = acc_f
                fold_totals.append(float(np.sum(deltas[test_mask][acc_f])))

            n_acc = int(np.sum(accepted_oos))
            n_rej = int(n - n_acc)
            acc_deltas = deltas[accepted_oos]
            rej_deltas = deltas[~accepted_oos]

            tot_dcp = float(np.sum(acc_deltas))
            mean_acc = float(np.mean(acc_deltas)) if n_acc > 0 else 0.0
            mean_rej = float(np.mean(rej_deltas)) if n_rej > 0 else 0.0
            perm = two_sample_permutation_test_mean_diff(
                acc_deltas,
                rej_deltas,
                n_perm=n_perm,
                seed=seed + s_idx * 100 + q_idx,
            )

            r150 = int(np.sum(rescued_150[accepted_oos]))
            c150 = int(np.sum(collat_150[accepted_oos]))
            r100 = int(np.sum(rescued_100[accepted_oos]))
            c100 = int(np.sum(collat_100[accepted_oos]))

            rows.append(
                {
                    "target_q": q,
                    "n_total_overrides": n,
                    "n_accepted": n_acc,
                    "n_rejected": n_rej,
                    "actual_retention_rate": float(n_acc / float(n)),
                    "total_delta_cp": tot_dcp,
                    "gain_ratio_vs_always_on": (
                        float(tot_dcp / always_on_total_dcp)
                        if abs(always_on_total_dcp) > 1e-9
                        else 0.0
                    ),
                    "mean_delta_cp_per_accepted_override": mean_acc,
                    "mean_delta_cp_per_rejected_override": mean_rej,
                    "accepted_minus_rejected_diff_cp": float(perm["obs_diff"]),
                    "accepted_minus_rejected_perm_p_two_sided": float(perm["p_two_sided"]),
                    "accepted_minus_rejected_perm_p_one_sided_gt": float(perm["p_one_sided_gt"]),
                    "n_rescued_150cp": r150,
                    "n_collateral_150cp": c150,
                    "net_blunder_reduction_150cp": int(r150 - c150),
                    "rescue_rate_150cp": float(r150 / float(n_acc)) if n_acc > 0 else 0.0,
                    "collateral_rate_150cp": float(c150 / float(n_acc)) if n_acc > 0 else 0.0,
                    "n_rescued_100cp": r100,
                    "n_collateral_100cp": c100,
                    "net_blunder_reduction_100cp": int(r100 - c100),
                    "calibrated_tau_mean": float(np.mean(taus)),
                    "calibrated_tau_std": float(np.std(taus)),
                    "calibrated_taus_by_fold": taus,
                    "fold_total_delta_cp": fold_totals,
                }
            )
        signals_out[sig_name] = rows

    # Best signal per target q
    best_by_q: dict[str, Any] = {}
    for q_idx, q_raw in enumerate(retention_fractions):
        q = float(q_raw)
        q_key = f"q_{int(round(q * 100))}pct"
        best_sig = max(signal_names, key=lambda s: signals_out[s][q_idx]["total_delta_cp"])
        best_row = signals_out[best_sig][q_idx]
        best_by_q[q_key] = {
            "target_q": q,
            "best_signal": best_sig,
            "best_total_delta_cp": float(best_row["total_delta_cp"]),
            "best_gain_ratio_vs_always_on": float(best_row["gain_ratio_vs_always_on"]),
            "best_net_blunder_reduction_150cp": int(best_row["net_blunder_reduction_150cp"]),
            "by_signal_total_delta_cp": {
                s: float(signals_out[s][q_idx]["total_delta_cp"]) for s in signal_names
            },
        }

    # Best strict sub-100% operating point overall and for d_plat_move_sq
    sub100_indices = [i for i, q in enumerate(retention_fractions) if float(q) < 1.0 - 1e-12]
    best_overall_sub100: dict[str, Any] = {}
    best_move_sq_sub100: dict[str, Any] = {}
    if sub100_indices:
        best_pair = max(
            ((s, idx) for s in signal_names for idx in sub100_indices),
            key=lambda p: signals_out[p[0]][p[1]]["total_delta_cp"],
        )
        best_s, best_i = best_pair
        row = signals_out[best_s][best_i]
        best_overall_sub100 = {
            "signal": best_s,
            **{
                k: v
                for k, v in row.items()
                if k not in ("calibrated_taus_by_fold", "fold_total_delta_cp")
            },
        }
        if "d_plat_move_sq" in signals_out:
            best_m_idx = max(
                sub100_indices,
                key=lambda idx: signals_out["d_plat_move_sq"][idx]["total_delta_cp"],
            )
            mrow = signals_out["d_plat_move_sq"][best_m_idx]
            best_move_sq_sub100 = {
                "signal": "d_plat_move_sq",
                **{
                    k: v
                    for k, v in mrow.items()
                    if k not in ("calibrated_taus_by_fold", "fold_total_delta_cp")
                },
            }

    return {
        "label": label,
        "n_overrides": n,
        "n_opening_pairs": len(fold_map),
        "n_folds": int(n_folds),
        "zero_pair_leakage_verified": True,
        "fold_opening_pair_counts": fold_pair_counts,
        "fold_override_counts": fold_override_counts,
        "always_on_total_delta_cp": always_on_total_dcp,
        "always_on_net_blunder_reduction_150cp": always_on_net_150,
        "retention_fractions": [float(q) for q in retention_fractions],
        "signals": signals_out,
        "best_by_q": best_by_q,
        "best_overall_sub100": best_overall_sub100,
        "best_d_plat_move_sq_sub100": best_move_sq_sub100,
    }


# ---------------------------------------------------------------------------
# 4. Mechanistic decomposition (Q1..Q4 quartiles + Spearman rho)
# ---------------------------------------------------------------------------


def compute_mechanistic_quartile_decomposition(
    records: Sequence[PlatosPlyRecord],
    signals_by_fen4: Mapping[str, Mapping[str, float]],
    *,
    primary_signal: str = "d_plat_move_sq",
    signal_names: Sequence[str] = CV_SIGNAL_NAMES,
    n_perm: int = 2000,
    seed: int = 29,
) -> dict[str, Any]:
    """Decompose override outcomes across Q1..Q4 of ``primary_signal`` and compute Spearman rhos."""
    ov, signal_arrays = _join_override_records(records, signals_by_fen4, signal_names=signal_names)
    n = len(ov)
    if n == 0:
        return {"primary_signal": primary_signal, "n_overrides": 0, "quartiles": []}

    if primary_signal not in signal_arrays:
        raise ValueError(f"primary_signal {primary_signal!r} not in signal_names {signal_names}")

    deltas = np.array([r.delta_cp_override for r in ov], dtype=np.float64)
    cp_nat = np.array([r.cp_loss_native for r in ov], dtype=np.float64)
    cp_play = np.array([r.cp_loss_played for r in ov], dtype=np.float64)
    rescued_150 = ((cp_nat >= 150.0) & (cp_play < 150.0)).astype(np.int64)
    collat_150 = ((cp_nat < 150.0) & (cp_play >= 150.0)).astype(np.int64)

    spearman_vs_delta_cp: dict[str, Any] = {}
    spearman_vs_cp_loss_native: dict[str, Any] = {}
    for s_idx, sig_name in enumerate(signal_names):
        arr = signal_arrays[sig_name]
        spearman_vs_delta_cp[sig_name] = spearman_with_permutation_p(
            arr, deltas, n_perm=n_perm, seed=seed + 1000 + s_idx
        )
        spearman_vs_cp_loss_native[sig_name] = spearman_with_permutation_p(
            arr, cp_nat, n_perm=n_perm, seed=seed + 2000 + s_idx
        )

    primary_vals = signal_arrays[primary_signal]
    order = np.argsort(primary_vals, kind="mergesort")
    splits = np.array_split(order, 4)

    quartiles: list[dict[str, Any]] = []
    for q_idx, idxs in enumerate(splits):
        m = int(idxs.size)
        if m == 0:
            quartiles.append({"quartile": f"Q{q_idx + 1}", "n_overrides": 0})
            continue
        q_sig = primary_vals[idxs]
        q_del = deltas[idxs]
        q_nat = cp_nat[idxs]
        q_play = cp_play[idxs]
        r150 = int(np.sum(rescued_150[idxs]))
        c150 = int(np.sum(collat_150[idxs]))
        quartiles.append(
            {
                "quartile": f"Q{q_idx + 1}",
                "n_overrides": m,
                "signal_min": float(np.min(q_sig)),
                "signal_max": float(np.max(q_sig)),
                "signal_mean": float(np.mean(q_sig)),
                "total_delta_cp": float(np.sum(q_del)),
                "mean_delta_cp": float(np.mean(q_del)),
                "median_delta_cp": float(np.median(q_del)),
                "n_rescued_150cp": r150,
                "n_collateral_150cp": c150,
                "net_blunder_reduction_150cp": int(r150 - c150),
                "rescue_rate_150cp": float(r150 / float(m)),
                "collateral_rate_150cp": float(c150 / float(m)),
                "mean_cp_loss_native": float(np.mean(q_nat)),
                "mean_cp_loss_played": float(np.mean(q_play)),
                "blunder_rate_native_150cp": float(np.mean(q_nat >= 150.0)),
            }
        )

    q1_idxs = splits[0]
    q4_idxs = splits[3]
    q4_vs_q1 = two_sample_permutation_test_mean_diff(
        deltas[q4_idxs],
        deltas[q1_idxs],
        n_perm=n_perm,
        seed=seed + 3000,
    )
    q1_coll = quartiles[0].get("collateral_rate_150cp", 0.0)
    q4_coll = quartiles[3].get("collateral_rate_150cp", 0.0)
    q1_resc = quartiles[0].get("rescue_rate_150cp", 0.0)
    q4_resc = quartiles[3].get("rescue_rate_150cp", 0.0)
    q_means = [float(q.get("mean_delta_cp", 0.0)) for q in quartiles]
    monotonic = all(q_means[i] <= q_means[i + 1] for i in range(len(q_means) - 1))

    return {
        "primary_signal": primary_signal,
        "n_overrides": n,
        "spearman_vs_delta_cp": spearman_vs_delta_cp,
        "spearman_vs_cp_loss_native": spearman_vs_cp_loss_native,
        "quartiles": quartiles,
        "q4_vs_q1_contrast": {
            "q4_minus_q1_mean_delta_cp": float(q4_vs_q1["obs_diff"]),
            "q4_minus_q1_perm_p_two_sided": float(q4_vs_q1["p_two_sided"]),
            "q4_minus_q1_perm_p_one_sided_gt": float(q4_vs_q1["p_one_sided_gt"]),
            "q4_minus_q1_collateral_rate_150cp": float(q4_coll - q1_coll),
            "q4_minus_q1_rescue_rate_150cp": float(q4_resc - q1_resc),
            "monotonic_mean_delta_cp_q1_to_q4": bool(monotonic),
        },
    }


# ---------------------------------------------------------------------------
# 5. Top-level orchestrator & compact summary
# ---------------------------------------------------------------------------


def _analyze_cohort(
    records: Sequence[PlatosPlyRecord],
    signals_by_fen4: Mapping[str, Mapping[str, float]],
    *,
    label: str,
    n_folds: int = DEFAULT_N_FOLDS,
    n_perm: int = 2000,
    seed: int = 29,
) -> dict[str, Any]:
    return {
        "baseline": evaluate_override_population_baseline(records, label=label),
        "cv_5fold": evaluate_opening_pair_cv(
            records,
            signals_by_fen4,
            label=label,
            n_folds=n_folds,
            n_perm=n_perm,
            seed=seed,
        ),
        "mechanistic": compute_mechanistic_quartile_decomposition(
            records,
            signals_by_fen4,
            primary_signal="d_plat_move_sq",
            n_perm=n_perm,
            seed=seed,
        ),
    }


def run_interp29_analysis(
    *,
    overrides_50m_m1: Sequence[PlatosPlyRecord],
    signals_50m_by_fen4: Mapping[str, Mapping[str, float]],
    overrides_1m_m2: Sequence[PlatosPlyRecord],
    overrides_1m_m1: Sequence[PlatosPlyRecord],
    signals_1m_by_fen4: Mapping[str, Mapping[str, float]],
    config_meta: Mapping[str, Any] | None = None,
    n_folds: int = DEFAULT_N_FOLDS,
    n_perm: int = 2000,
    seed: int = 29,
) -> dict[str, Any]:
    """Run full INTERP #29 out-of-sample validation & mechanistic decomposition."""
    cohort_50m_m1 = _analyze_cohort(
        overrides_50m_m1,
        signals_50m_by_fen4,
        label="50m_match1_procrustes_overrides",
        n_folds=n_folds,
        n_perm=n_perm,
        seed=seed,
    )
    cohort_1m_m2 = _analyze_cohort(
        overrides_1m_m2,
        signals_1m_by_fen4,
        label="1m_match2_random_gated_procrustes_overrides",
        n_folds=n_folds,
        n_perm=n_perm,
        seed=seed + 10000,
    )
    cohort_1m_m1 = _analyze_cohort(
        overrides_1m_m1,
        signals_1m_by_fen4,
        label="1m_match1_entropy_gated_procrustes_overrides",
        n_folds=n_folds,
        n_perm=n_perm,
        seed=seed + 20000,
    )

    def _move_sq_verdict(cohort: Mapping[str, Any]) -> dict[str, Any]:
        base = cohort["baseline"]
        cv = cohort["cv_5fold"]
        mech = cohort["mechanistic"]
        best_ms = cv.get("best_d_plat_move_sq_sub100", {})
        sp = mech.get("spearman_vs_delta_cp", {}).get("d_plat_move_sq", {})
        always_dcp = float(base.get("total_delta_cp", 0.0))
        best_dcp = float(best_ms.get("total_delta_cp", 0.0))
        return {
            "n_overrides": int(base.get("n_overrides", 0)),
            "always_on_total_delta_cp": always_dcp,
            "best_sub100_q": float(best_ms.get("target_q", 1.0)),
            "best_sub100_total_delta_cp": best_dcp,
            "beats_always_on_oos": bool(best_dcp > always_dcp),
            "spearman_rho_delta_cp": float(sp.get("rho", 0.0)),
            "spearman_p_two_sided": float(sp.get("p_two_sided", 1.0)),
            "q4_minus_q1_mean_delta_cp": float(
                mech.get("q4_vs_q1_contrast", {}).get("q4_minus_q1_mean_delta_cp", 0.0)
            ),
            "q4_minus_q1_p_two_sided": float(
                mech.get("q4_vs_q1_contrast", {}).get("q4_minus_q1_perm_p_two_sided", 1.0)
            ),
        }

    v50 = _move_sq_verdict(cohort_50m_m1)
    v1_m2 = _move_sq_verdict(cohort_1m_m2)
    v1_m1 = _move_sq_verdict(cohort_1m_m1)

    if (
        v50["beats_always_on_oos"]
        and v1_m2["beats_always_on_oos"]
        and v1_m2["spearman_rho_delta_cp"] > 0.0
    ):
        law_status = "scale_invariant_positive"
    elif v50["beats_always_on_oos"] and not v1_m2["beats_always_on_oos"]:
        law_status = "50m_emergent"
    elif not v50["beats_always_on_oos"] and v1_m2["beats_always_on_oos"]:
        law_status = "1m_only"
    else:
        law_status = "null_or_inconclusive"

    report = {
        "experiment": "INTERP #29: Full-Population Out-of-Sample Validation & Mechanistic Decomposition of Move-Square Platonic Gating",
        "repo_root": ".",
        "compute_cost_usd": 0.0,
        "config": dict(config_meta or {}),
        "totals": {
            "n_50m_m1_overrides": cohort_50m_m1["baseline"]["n_overrides"],
            "n_50m_m1_unique_fen4": cohort_50m_m1["baseline"]["n_unique_fen4"],
            "n_1m_m2_overrides": cohort_1m_m2["baseline"]["n_overrides"],
            "n_1m_m2_unique_fen4": cohort_1m_m2["baseline"]["n_unique_fen4"],
            "n_1m_m1_overrides": cohort_1m_m1["baseline"]["n_overrides"],
            "n_1m_m1_unique_fen4": cohort_1m_m1["baseline"]["n_unique_fen4"],
        },
        "cohort_50m_m1": cohort_50m_m1,
        "cohort_1m_m2": cohort_1m_m2,
        "cohort_1m_m1": cohort_1m_m1,
        "scale_invariance_comparison": {
            "law_status": law_status,
            "50m_m1": v50,
            "1m_m2": v1_m2,
            "1m_m1": v1_m1,
        },
    }

    clean = sanitize_for_json(report)
    path_errors = verify_no_forbidden_paths(clean)
    nan_errors = verify_no_nan_inf(clean)
    clean["hygiene_passed"] = bool(len(path_errors) == 0 and len(nan_errors) == 0)
    if not clean["hygiene_passed"]:
        raise ValueError(f"INTERP #29 hygiene check failed: paths={path_errors}, nans={nan_errors}")
    return clean


def build_compact_interp29_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact executive summary JSON from the full INTERP #29 report."""

    def _compact_cohort(cohort: Mapping[str, Any]) -> dict[str, Any]:
        cv = cohort["cv_5fold"]
        mech = cohort["mechanistic"]
        return {
            "baseline": cohort["baseline"],
            "zero_pair_leakage_verified": cv.get("zero_pair_leakage_verified", False),
            "best_overall_sub100": cv.get("best_overall_sub100", {}),
            "best_d_plat_move_sq_sub100": cv.get("best_d_plat_move_sq_sub100", {}),
            "best_by_q": cv.get("best_by_q", {}),
            "spearman_vs_delta_cp": mech.get("spearman_vs_delta_cp", {}),
            "quartiles_d_plat_move_sq": mech.get("quartiles", []),
            "q4_vs_q1_contrast": mech.get("q4_vs_q1_contrast", {}),
        }

    summary = {
        "experiment": report["experiment"],
        "repo_root": report["repo_root"],
        "compute_cost_usd": report["compute_cost_usd"],
        "hygiene_passed": report["hygiene_passed"],
        "totals": report["totals"],
        "scale_invariance_comparison": report["scale_invariance_comparison"],
        "cohort_50m_m1": _compact_cohort(report["cohort_50m_m1"]),
        "cohort_1m_m2": _compact_cohort(report["cohort_1m_m2"]),
        "cohort_1m_m1": _compact_cohort(report["cohort_1m_m1"]),
    }
    return sanitize_for_json(summary)
