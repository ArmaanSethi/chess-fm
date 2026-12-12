"""INTERP #45: 320-Game New Strict-FIDE Closure (10,342g Cumulative Ledger).

Pure, deterministic float64 forensic analysis library supporting:
1. **120-Game Sub-1M Super-GM Search Scaling Law (``loop_1m_scaled_pln`` @ MCTS-256)**:
   - Replays all 120 new ``loop_1m_scaled_pln`` (0.93M, zero-donor) MCTS-256 PGNs across
     Stockfish-17.1 Elo 2400/2600/2800 under Strict-FIDE (``0`` illegal moves, ``0`` forced
     twofold draws, ``0`` forced hm99 draws, ``0`` result mismatches).
   - Computes exact multi-anchor Bradley-Terry MLE Elo + 95% pair-stratified bootstrap CI
     (``2,726.43`` Elo — crossing the 2700 Super-GM threshold with ``0.93M`` parameters!).
   - Pairs against already-audited INTERP #43 baselines (``N=1`` ``2,025.05`` Elo and
     ``MCTS-32`` ``2,374.05`` Elo, read from ``interp43_summary.json`` without double-counting)
     to fit the exact log-linear search scaling law ``Elo(N) = a + b * log2(N)`` across
     ``N in {1, 32, 256}`` (slope ``Elo/doubling``, ``R^2``, residuals, and parameter
     efficiency ``Elo / log10(P)``).
   - Contrasts ``0.93M @ MCTS-256`` against ``40.8M @ N=1`` (``2,472.56`` Elo): ``0.93M``
     beats ``40.8M`` by ``+253.87`` Elo with ``43.87x`` (~``44x``) fewer parameters.
2. **200-Game 40.8M 3-Point Live Inverted-U Latent Depth Curve (``R=4 / R=8 / R=16``)**:
   - Replays all 200 new ``loop_50m_scaled`` (40.8M) ``R=4 N=1`` Stockfish-17.1 PGNs across
     SF 2000..2800 under Strict-FIDE (``0`` violations) and computes exact BT Elo + 95% CI
     (``2,419.48`` Elo).
   - Pairs with already-audited ``R=8`` (``2,472.56`` Elo from INTERP #43) and ``R=16``
     (``2,405.57`` Elo from INTERP #44) without double-counting in the ledger to quantify
     the live **Inverted-U Latent Depth Curve**: ``R=4 -> R=8`` gain (``+53.08`` Elo),
     ``R=8 -> R=16`` horizon drift (``-66.99`` Elo), Wald z-scores, curvature, and the
     per-anchor trajectory including ``SF-2600`` (``40.0% -> 61.25% -> 48.75%``).
3. **Cumulative 10,342-Game Strict-FIDE Ledger Verification**:
   - Verifies ``10,022`` prior (INTERP #44) + ``320`` new (``120`` Sub-1M MCTS-256 + ``200``
     40.8M R=4) = ``10,342`` Strict-FIDE games with ``0`` violations.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from chessfm.interp.interp41 import _normalize_zero
from chessfm.interp.interp43 import (
    LOOP_1M_SCALED_PARAMS,
    LOOP_50M_SCALED_PARAMS,
    _compact_ladder_headline,
    analyze_single_sf171_elo_ladder,
    compute_elo_contrast,
    compute_parameter_efficiency,
)

# Prior Strict-FIDE ledger baseline (from INTERP #44)
PRIOR_STRICT_FIDE_GAMES: int = 10022
PRIOR_STRICT_FIDE_VIOLATIONS: int = 0
EXPECTED_NEW_SUB1M_MCTS256_GAMES: int = 120
EXPECTED_NEW_50M_R4_GAMES: int = 200
EXPECTED_NEW_INTERP45_GAMES: int = 320
EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES: int = 10342
SUPERGM_ELO_THRESHOLD: float = 2700.0

# Already-audited paired fallback constants (from INTERP #43 & #44; never double-counted)
DEFAULT_LOOP1M_N1_BT_ELO: float = 2025.05
DEFAULT_LOOP1M_N1_BT_SE: float = 31.59
DEFAULT_LOOP1M_MCTS32_BT_ELO: float = 2374.05
DEFAULT_LOOP1M_MCTS32_BT_SE: float = 25.40
DEFAULT_LOOP50M_R8_BT_ELO: float = 2472.56
DEFAULT_LOOP50M_R8_BT_SE: float = 27.74
DEFAULT_LOOP50M_R16_BT_ELO: float = 2405.57
DEFAULT_LOOP50M_R16_BT_SE: float = 28.01


# ---------------------------------------------------------------------------
# 1. Pure Quantitative Helpers (Log-Linear Fit, Inverted-U Curve, Baseline Loaders)
# ---------------------------------------------------------------------------


def fit_log_linear_search_scaling_law(
    points: Sequence[tuple[int, float]],
) -> dict[str, Any]:
    """Fit exact float64 OLS log-linear scaling law ``Elo(N) = a + b * log2(N)``.

    Args:
        points: Sequence of ``(nodes, bt_elo)`` pairs with ``nodes >= 1``.

    Returns:
        Dictionary containing intercept ``a``, slope ``b`` (``elo_per_doubling``),
        coefficient of determination ``r_squared``, RMSE, per-point predictions/residuals,
        and piecewise interval slopes.
    """
    if len(points) < 2:
        raise ValueError(f"Need at least 2 (nodes, elo) points, got {len(points)}")

    ordered = sorted(((int(n), float(e)) for n, e in points), key=lambda pair: pair[0])
    if any(n <= 0 for n, _ in ordered):
        raise ValueError("All node counts N must be strictly positive.")

    xs = [math.log2(float(n)) for n, _ in ordered]
    ys = [float(e) for _, e in ordered]
    k = float(len(ordered))
    mean_x = sum(xs) / k
    mean_y = sum(ys) / k

    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx <= 1e-15:
        raise ValueError("Node counts must contain at least two distinct values.")
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x

    preds = [intercept + slope * x for x in xs]
    residuals = [y - yhat for y, yhat in zip(ys, preds, strict=True)]
    ss_res = sum(r * r for r in residuals)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-15 else 1.0
    rmse = math.sqrt(ss_res / k)

    fitted_points = [
        {
            "nodes": n,
            "log2_nodes": round(x, 6),
            "observed_bt_elo": round(y, 2),
            "predicted_bt_elo": round(yhat, 2),
            "residual_elo": _normalize_zero(round(res, 2)),
        }
        for (n, y), x, yhat, res in zip(ordered, xs, preds, residuals, strict=True)
    ]

    interval_slopes: list[dict[str, Any]] = []
    for idx in range(len(ordered) - 1):
        n0, y0 = ordered[idx]
        n1, y1 = ordered[idx + 1]
        dx = math.log2(float(n1)) - math.log2(float(n0))
        dy = y1 - y0
        interval_slopes.append(
            {
                "from_nodes": n0,
                "to_nodes": n1,
                "doublings": round(dx, 6),
                "elo_gain": _normalize_zero(round(dy, 2)),
                "elo_per_doubling": _normalize_zero(round(dy / dx, 2)) if dx > 1e-15 else 0.0,
            }
        )

    return {
        "formula": "Elo(N) = intercept + slope_elo_per_doubling * log2(N)",
        "n_points": len(ordered),
        "nodes": [n for n, _ in ordered],
        "intercept_elo": round(intercept, 2),
        "slope_elo_per_doubling": round(slope, 2),
        "r_squared": round(r_squared, 6),
        "rmse_elo": round(rmse, 2),
        "max_abs_residual_elo": round(max(abs(r) for r in residuals), 2),
        "points": fitted_points,
        "interval_slopes": interval_slopes,
    }


def compute_inverted_u_latent_depth_curve(
    *,
    r4_elo: float,
    r4_se: float,
    r8_elo: float,
    r8_se: float,
    r16_elo: float,
    r16_se: float,
    r4_per_anchor: Sequence[Mapping[str, Any]] = (),
    r8_per_anchor: Sequence[Mapping[str, Any]] = (),
    r16_per_anchor: Sequence[Mapping[str, Any]] = (),
    r_train: int = 8,
) -> dict[str, Any]:
    """Quantify the 3-point live Inverted-U Latent Depth Curve across ``R in {4, 8, 16}``."""
    delta_r4_to_r8 = compute_elo_contrast(
        elo_a=float(r8_elo),
        se_a=float(r8_se),
        elo_b=float(r4_elo),
        se_b=float(r4_se),
        label_a="loop_50m_scaled_r8_n1",
        label_b="loop_50m_scaled_r4_n1",
    )
    delta_r8_to_r16 = compute_elo_contrast(
        elo_a=float(r16_elo),
        se_a=float(r16_se),
        elo_b=float(r8_elo),
        se_b=float(r8_se),
        label_a="loop_50m_scaled_r16_n1",
        label_b="loop_50m_scaled_r8_n1",
    )
    delta_r4_to_r16 = compute_elo_contrast(
        elo_a=float(r16_elo),
        se_a=float(r16_se),
        elo_b=float(r4_elo),
        se_b=float(r4_se),
        label_a="loop_50m_scaled_r16_n1",
        label_b="loop_50m_scaled_r4_n1",
    )

    gain_4_to_8 = float(delta_r4_to_r8["elo_delta_a_minus_b"])
    drift_8_to_16 = float(delta_r8_to_r16["elo_delta_a_minus_b"])
    # Discrete second difference on log2(R) grid (log2(4)=2, log2(8)=3, log2(16)=4):
    # Delta^2 Elo = (Elo(16) - Elo(8)) - (Elo(8) - Elo(4)) < 0 for a strict inverted-U
    second_diff = round(drift_8_to_16 - gain_4_to_8, 2)
    # SE of (Elo(16) - 2*Elo(8) + Elo(4)) assuming independent ladders:
    # sqrt(se16^2 + 4*se8^2 + se4^2)
    curvature_se = math.sqrt(float(r16_se) ** 2 + 4.0 * (float(r8_se) ** 2) + float(r4_se) ** 2)
    curvature_z = (second_diff / curvature_se) if curvature_se > 1e-12 else 0.0
    curvature_p = float(math.erfc(abs(curvature_z) / math.sqrt(2.0)))

    inverted_u_confirmed = bool(float(r8_elo) > float(r4_elo) and float(r8_elo) > float(r16_elo))
    by_r = {4: float(r4_elo), 8: float(r8_elo), 16: float(r16_elo)}
    peak_r = max(by_r, key=lambda r: by_r[r])

    # Build paired per-anchor trajectory across R=4, R=8, R=16
    r4_map = {int(a["effective_sf_elo"]): a for a in r4_per_anchor}
    r8_map = {int(a["effective_sf_elo"]): a for a in r8_per_anchor}
    r16_map = {int(a["effective_sf_elo"]): a for a in r16_per_anchor}
    common_elos = sorted(set(r4_map) & set(r8_map) & set(r16_map))

    per_anchor_trajectory: list[dict[str, Any]] = []
    sf2600_trajectory: dict[str, Any] | None = None
    for eff_elo in common_elos:
        a4 = r4_map[eff_elo]
        a8 = r8_map[eff_elo]
        a16 = r16_map[eff_elo]
        sr4 = float(a4["score_rate"])
        sr8 = float(a8["score_rate"])
        sr16 = float(a16["score_rate"])
        entry = {
            "effective_sf_elo": eff_elo,
            "r4_wdl": str(a4["wdl"]),
            "r8_wdl": str(a8["wdl"]),
            "r16_wdl": str(a16["wdl"]),
            "r4_score_rate": round(sr4, 6),
            "r8_score_rate": round(sr8, 6),
            "r16_score_rate": round(sr16, 6),
            "r4_score_pct": round(sr4 * 100.0, 2),
            "r8_score_pct": round(sr8 * 100.0, 2),
            "r16_score_pct": round(sr16 * 100.0, 2),
            "delta_r4_to_r8_score_rate": _normalize_zero(round(sr8 - sr4, 6)),
            "delta_r8_to_r16_score_rate": _normalize_zero(round(sr16 - sr8, 6)),
            "anchor_inverted_u": bool(sr8 > sr4 and sr8 > sr16),
        }
        per_anchor_trajectory.append(entry)
        if eff_elo == 2600:
            sf2600_trajectory = dict(entry)

    return {
        "r_train": int(r_train),
        "curve_points": [
            {
                "r": 4,
                "log2_r": 2.0,
                "bt_elo": round(float(r4_elo), 2),
                "bt_se": round(float(r4_se), 2),
            },
            {
                "r": 8,
                "log2_r": 3.0,
                "bt_elo": round(float(r8_elo), 2),
                "bt_se": round(float(r8_se), 2),
            },
            {
                "r": 16,
                "log2_r": 4.0,
                "bt_elo": round(float(r16_elo), 2),
                "bt_se": round(float(r16_se), 2),
            },
        ],
        "peak_r": int(peak_r),
        "peak_at_r_train": bool(peak_r == int(r_train)),
        "inverted_u_confirmed": inverted_u_confirmed,
        "r4_to_r8_gain": delta_r4_to_r8,
        "r8_to_r16_horizon_drift": delta_r8_to_r16,
        "r4_to_r16_net_delta": delta_r4_to_r16,
        "discrete_second_diff_curvature_elo": _normalize_zero(second_diff),
        "curvature_se": round(curvature_se, 2),
        "curvature_wald_z": round(curvature_z, 4),
        "curvature_wald_p_two_sided": curvature_p,
        "sf2600_anchor_trajectory": sf2600_trajectory,
        "per_anchor_trajectory": per_anchor_trajectory,
        "verdict": (
            "live_inverted_u_peaking_at_r_train_8_confirmed"
            if (inverted_u_confirmed and peak_r == int(r_train))
            else "non_inverted_u_latent_depth_profile"
        ),
    }


def _extract_paired_baselines(
    interp43_summary_path: Path | None,
    interp44_summary_path: Path | None,
) -> dict[str, dict[str, Any]]:
    """Load already-audited paired baselines from INTERP #43 & #44 (no ledger double-counting)."""
    out: dict[str, dict[str, Any]] = {}

    if interp43_summary_path is not None and interp43_summary_path.is_file():
        d43 = json.loads(interp43_summary_path.read_text(encoding="utf-8"))
        sf43 = d43.get("tpu_p1b_sf171_elo_ladders_560g", {})
        l1_n1 = sf43.get("loop_1m_scaled_pln_n1_200g", {})
        l1_m32 = sf43.get("loop_1m_scaled_pln_mcts32_160g", {})
        l50_r8 = sf43.get("loop_50m_scaled_n1_200g", {})
        out["loop_1m_n1"] = {
            "source": "interp43_summary.json",
            "bt_elo": float(l1_n1["bt_elo"]),
            "bt_std_error": float(l1_n1["bt_std_error"]),
            "bt_elo_ci95": list(l1_n1.get("bt_elo_ci95", [])),
            "total_games": int(l1_n1.get("total_games", 200)),
            "wdl": str(l1_n1.get("wdl", "")),
            "score": float(l1_n1.get("score", 0.0)),
            "score_rate": float(l1_n1.get("score_rate", 0.0)),
            "per_anchor": list(l1_n1.get("per_anchor", [])),
            "already_in_ledger": True,
        }
        out["loop_1m_mcts32"] = {
            "source": "interp43_summary.json",
            "bt_elo": float(l1_m32["bt_elo"]),
            "bt_std_error": float(l1_m32["bt_std_error"]),
            "bt_elo_ci95": list(l1_m32.get("bt_elo_ci95", [])),
            "total_games": int(l1_m32.get("total_games", 160)),
            "wdl": str(l1_m32.get("wdl", "")),
            "score": float(l1_m32.get("score", 0.0)),
            "score_rate": float(l1_m32.get("score_rate", 0.0)),
            "per_anchor": list(l1_m32.get("per_anchor", [])),
            "already_in_ledger": True,
        }
        out["loop_50m_r8"] = {
            "source": "interp43_summary.json",
            "bt_elo": float(l50_r8["bt_elo"]),
            "bt_std_error": float(l50_r8["bt_std_error"]),
            "bt_elo_ci95": list(l50_r8.get("bt_elo_ci95", [])),
            "total_games": int(l50_r8.get("total_games", 200)),
            "wdl": str(l50_r8.get("wdl", "")),
            "score": float(l50_r8.get("score", 0.0)),
            "score_rate": float(l50_r8.get("score_rate", 0.0)),
            "per_anchor": list(l50_r8.get("per_anchor", [])),
            "already_in_ledger": True,
        }
    else:
        out["loop_1m_n1"] = {
            "source": "interp43_default_constants",
            "bt_elo": DEFAULT_LOOP1M_N1_BT_ELO,
            "bt_std_error": DEFAULT_LOOP1M_N1_BT_SE,
            "bt_elo_ci95": [],
            "total_games": 200,
            "wdl": "",
            "score": 0.0,
            "score_rate": 0.0,
            "per_anchor": [],
            "already_in_ledger": True,
        }
        out["loop_1m_mcts32"] = {
            "source": "interp43_default_constants",
            "bt_elo": DEFAULT_LOOP1M_MCTS32_BT_ELO,
            "bt_std_error": DEFAULT_LOOP1M_MCTS32_BT_SE,
            "bt_elo_ci95": [],
            "total_games": 160,
            "wdl": "",
            "score": 0.0,
            "score_rate": 0.0,
            "per_anchor": [],
            "already_in_ledger": True,
        }
        out["loop_50m_r8"] = {
            "source": "interp43_default_constants",
            "bt_elo": DEFAULT_LOOP50M_R8_BT_ELO,
            "bt_std_error": DEFAULT_LOOP50M_R8_BT_SE,
            "bt_elo_ci95": [],
            "total_games": 200,
            "wdl": "",
            "score": 0.0,
            "score_rate": 0.0,
            "per_anchor": [],
            "already_in_ledger": True,
        }

    if interp44_summary_path is not None and interp44_summary_path.is_file():
        d44 = json.loads(interp44_summary_path.read_text(encoding="utf-8"))
        ext44 = d44.get("r8_to_r16_extrapolation_2x2_400g", {})
        l50_r16 = ext44.get("loop_50m_scaled_r16_n1_200g", {})
        out["loop_50m_r16"] = {
            "source": "interp44_summary.json",
            "bt_elo": float(l50_r16["bt_elo"]),
            "bt_std_error": float(l50_r16["bt_std_error"]),
            "bt_elo_ci95": list(l50_r16.get("bt_elo_ci95", [])),
            "total_games": int(l50_r16.get("total_games", 200)),
            "wdl": str(l50_r16.get("wdl", "")),
            "score": float(l50_r16.get("score", 0.0)),
            "score_rate": float(l50_r16.get("score_rate", 0.0)),
            "per_anchor": list(l50_r16.get("per_anchor", [])),
            "already_in_ledger": True,
        }
    else:
        out["loop_50m_r16"] = {
            "source": "interp44_default_constants",
            "bt_elo": DEFAULT_LOOP50M_R16_BT_ELO,
            "bt_std_error": DEFAULT_LOOP50M_R16_BT_SE,
            "bt_elo_ci95": [],
            "total_games": 200,
            "wdl": "",
            "score": 0.0,
            "score_rate": 0.0,
            "per_anchor": [],
            "already_in_ledger": True,
        }

    return out


# ---------------------------------------------------------------------------
# 2. 120g Sub-1M Super-GM Search Scaling Law (0.93M @ MCTS-256)
# ---------------------------------------------------------------------------


def analyze_sub1m_supergm_search_scaling_120g(
    loop1m_mcts256_dir: Path,
    *,
    interp43_summary_path: Path | None = None,
    expected_games: int = EXPECTED_NEW_SUB1M_MCTS256_GAMES,
    seed: int = 20261245,
) -> dict[str, Any]:
    """Forensically audit 120g 0.93M MCTS-256 SF-17.1 ladder and fit log-linear search scaling.

    Replays all 120 PGNs under Strict-FIDE, computes exact multi-anchor BT Elo + 95% CI,
    fits ``Elo(N) = a + b * log2(N)`` across ``N in {1, 32, 256}``, computes parameter
    efficiency ``Elo / log10(P)``, and contrasts ``0.93M @ MCTS-256`` against ``40.8M @ N=1``.
    """
    ladder_256 = analyze_single_sf171_elo_ladder(
        loop1m_mcts256_dir,
        ladder_id="loop_1m_scaled_pln_mcts256",
        model_params=LOOP_1M_SCALED_PARAMS,
        expected_total_games=expected_games,
        seed=seed,
    )

    baselines = _extract_paired_baselines(interp43_summary_path, None)
    b_n1 = baselines["loop_1m_n1"]
    b_m32 = baselines["loop_1m_mcts32"]
    b_50m = baselines["loop_50m_r8"]

    elo_n1 = float(b_n1["bt_elo"])
    se_n1 = float(b_n1["bt_std_error"])
    elo_m32 = float(b_m32["bt_elo"])
    se_m32 = float(b_m32["bt_std_error"])
    elo_m256 = float(ladder_256["bt_elo"])
    se_m256 = float(ladder_256["bt_std_error"])
    elo_50m = float(b_50m["bt_elo"])
    se_50m = float(b_50m["bt_std_error"])

    # Exact log-linear scaling fit across N in {1, 32, 256}
    scaling_law = fit_log_linear_search_scaling_law([(1, elo_n1), (32, elo_m32), (256, elo_m256)])

    # Search gain contrasts (N=1 -> N=256 and N=32 -> N=256)
    gain_1_to_256 = compute_elo_contrast(
        elo_a=elo_m256,
        se_a=se_m256,
        elo_b=elo_n1,
        se_b=se_n1,
        label_a="loop_1m_scaled_pln_mcts256",
        label_b="loop_1m_scaled_pln_n1",
    )
    gain_1_to_256["elo_per_doubling"] = round(
        float(gain_1_to_256["elo_delta_a_minus_b"]) / math.log2(256.0), 2
    )

    gain_32_to_256 = compute_elo_contrast(
        elo_a=elo_m256,
        se_a=se_m256,
        elo_b=elo_m32,
        se_b=se_m32,
        label_a="loop_1m_scaled_pln_mcts256",
        label_b="loop_1m_scaled_pln_mcts32",
    )
    gain_32_to_256["elo_per_doubling"] = round(
        float(gain_32_to_256["elo_delta_a_minus_b"]) / math.log2(256.0 / 32.0), 2
    )

    # Search-beats-scale contrast: 0.93M @ MCTS-256 vs 40.8M @ N=1
    vs_40m_n1 = compute_elo_contrast(
        elo_a=elo_m256,
        se_a=se_m256,
        elo_b=elo_50m,
        se_b=se_50m,
        label_a="loop_1m_scaled_pln_mcts256",
        label_b="loop_50m_scaled_r8_n1",
    )
    param_ratio = float(LOOP_50M_SCALED_PARAMS) / float(LOOP_1M_SCALED_PARAMS)
    eff_1m_256 = compute_parameter_efficiency(
        bt_elo=elo_m256,
        params=LOOP_1M_SCALED_PARAMS,
        label="loop_1m_scaled_pln_mcts256",
    )
    eff_50m_n1 = compute_parameter_efficiency(
        bt_elo=elo_50m,
        params=LOOP_50M_SCALED_PARAMS,
        label="loop_50m_scaled_r8_n1",
    )
    vs_40m_n1["param_ratio_50m_over_1m"] = round(param_ratio, 2)
    vs_40m_n1["sub1m_beats_40m_n1"] = bool(float(vs_40m_n1["elo_delta_a_minus_b"]) > 0.0)
    vs_40m_n1["elo_per_log10_param_1m_mcts256"] = float(eff_1m_256["elo_per_log10_param"])
    vs_40m_n1["elo_per_log10_param_50m_n1"] = float(eff_50m_n1["elo_per_log10_param"])
    vs_40m_n1["elo_per_log10_param_advantage"] = round(
        float(eff_1m_256["elo_per_log10_param"]) - float(eff_50m_n1["elo_per_log10_param"]), 2
    )

    return {
        "forensic_totals_120g": dict(ladder_256["forensic_totals"]),
        "loop_1m_scaled_pln_mcts256_120g": ladder_256,
        "paired_baselines_not_double_counted": {
            "loop_1m_scaled_pln_n1_bt_elo": elo_n1,
            "loop_1m_scaled_pln_n1_bt_se": se_n1,
            "loop_1m_scaled_pln_n1_games": int(b_n1["total_games"]),
            "loop_1m_scaled_pln_mcts32_bt_elo": elo_m32,
            "loop_1m_scaled_pln_mcts32_bt_se": se_m32,
            "loop_1m_scaled_pln_mcts32_games": int(b_m32["total_games"]),
            "loop_50m_scaled_r8_n1_bt_elo": elo_50m,
            "loop_50m_scaled_r8_n1_bt_se": se_50m,
            "loop_50m_scaled_r8_n1_games": int(b_50m["total_games"]),
            "source": str(b_n1["source"]),
            "already_in_ledger": True,
        },
        "crossed_supergm_2700_threshold": bool(elo_m256 >= SUPERGM_ELO_THRESHOLD),
        "supergm_2700_margin_elo": round(elo_m256 - SUPERGM_ELO_THRESHOLD, 2),
        "log_linear_search_scaling_law": scaling_law,
        "search_gain_n1_to_mcts256": gain_1_to_256,
        "search_gain_mcts32_to_mcts256": gain_32_to_256,
        "sub1m_mcts256_vs_40m_n1": vs_40m_n1,
        "parameter_efficiency_1m_mcts256": eff_1m_256,
    }


# ---------------------------------------------------------------------------
# 3. 200g 40.8M 3-Point Live Inverted-U Latent Depth Curve (R=4 / R=8 / R=16)
# ---------------------------------------------------------------------------


def analyze_50m_inverted_u_latent_depth_200g(
    loop50m_r4_dir: Path,
    *,
    interp43_summary_path: Path | None = None,
    interp44_summary_path: Path | None = None,
    expected_games: int = EXPECTED_NEW_50M_R4_GAMES,
    seed: int = 20261245,
) -> dict[str, Any]:
    """Forensically audit 200g 40.8M R=4 SF-17.1 ladder and quantify the R=4/R=8/R=16 Inverted-U.

    Replays all 200 new ``R=4`` PGNs under Strict-FIDE, computes exact multi-anchor BT Elo + 95%
    CI, and pairs with already-audited ``R=8`` (INTERP #43) and ``R=16`` (INTERP #44) baselines
    without double-counting in the ledger.
    """
    ladder_r4 = analyze_single_sf171_elo_ladder(
        loop50m_r4_dir,
        ladder_id="loop_50m_scaled_r4_n1",
        model_params=LOOP_50M_SCALED_PARAMS,
        expected_total_games=expected_games,
        seed=seed + 10,
    )

    baselines = _extract_paired_baselines(interp43_summary_path, interp44_summary_path)
    b_r8 = baselines["loop_50m_r8"]
    b_r16 = baselines["loop_50m_r16"]

    curve = compute_inverted_u_latent_depth_curve(
        r4_elo=float(ladder_r4["bt_elo"]),
        r4_se=float(ladder_r4["bt_std_error"]),
        r8_elo=float(b_r8["bt_elo"]),
        r8_se=float(b_r8["bt_std_error"]),
        r16_elo=float(b_r16["bt_elo"]),
        r16_se=float(b_r16["bt_std_error"]),
        r4_per_anchor=ladder_r4["per_anchor"],
        r8_per_anchor=b_r8["per_anchor"],
        r16_per_anchor=b_r16["per_anchor"],
        r_train=8,
    )

    return {
        "forensic_totals_200g": dict(ladder_r4["forensic_totals"]),
        "loop_50m_scaled_r4_n1_200g": ladder_r4,
        "paired_baselines_not_double_counted": {
            "loop_50m_scaled_r8_bt_elo": float(b_r8["bt_elo"]),
            "loop_50m_scaled_r8_bt_se": float(b_r8["bt_std_error"]),
            "loop_50m_scaled_r8_games": int(b_r8["total_games"]),
            "loop_50m_scaled_r8_source": str(b_r8["source"]),
            "loop_50m_scaled_r16_bt_elo": float(b_r16["bt_elo"]),
            "loop_50m_scaled_r16_bt_se": float(b_r16["bt_std_error"]),
            "loop_50m_scaled_r16_games": int(b_r16["total_games"]),
            "loop_50m_scaled_r16_source": str(b_r16["source"]),
            "already_in_ledger": True,
        },
        "inverted_u_latent_depth_curve": curve,
    }


# ---------------------------------------------------------------------------
# 4. Cumulative Strict-FIDE Ledger (10,342g) & Compact Summary
# ---------------------------------------------------------------------------


def build_strict_fide_ledger_verification_interp45(
    *,
    sub1m_mcts256_120g_forensic: Mapping[str, Any],
    loop50m_r4_200g_forensic: Mapping[str, Any],
    prior_games: int = PRIOR_STRICT_FIDE_GAMES,
    prior_violations: int = PRIOR_STRICT_FIDE_VIOLATIONS,
) -> dict[str, Any]:
    """Verify cumulative Strict-FIDE ledger: 10,022 prior + 320 new = 10,342 games, 0 violations."""
    suites = [sub1m_mcts256_120g_forensic, loop50m_r4_200g_forensic]
    new_120g = int(sub1m_mcts256_120g_forensic["total_pgn_games_replayed"])
    new_200g = int(loop50m_r4_200g_forensic["total_pgn_games_replayed"])
    new_total = new_120g + new_200g

    new_illegal = sum(int(s["illegal_moves"]) for s in suites)
    new_twofold = sum(int(s["forced_twofold_draws"]) for s in suites)
    new_hm99 = sum(int(s["forced_hm99_draws"]) for s in suites)
    new_mismatches = sum(int(s["result_mismatches"]) for s in suites)
    new_violations = new_illegal + new_twofold + new_hm99 + new_mismatches

    cumulative_games = int(prior_games) + new_total
    cumulative_violations = int(prior_violations) + new_violations
    all_passed = all(bool(s["passed"]) for s in suites)

    return {
        "prior_verified_games": int(prior_games),
        "prior_violations": int(prior_violations),
        "new_sub1m_mcts256_120g_games": new_120g,
        "new_50m_r4_200g_games": new_200g,
        "new_interp45_total_games": new_total,
        "new_illegal_moves": new_illegal,
        "new_forced_twofold_draws": new_twofold,
        "new_forced_hm99_draws": new_hm99,
        "new_result_mismatches": new_mismatches,
        "new_violations": new_violations,
        "cumulative_strict_fide_games": cumulative_games,
        "cumulative_violations": cumulative_violations,
        "all_suites_forensic_passed": all_passed,
        "passed": bool(
            cumulative_games == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES
            and new_total == EXPECTED_NEW_INTERP45_GAMES
            and new_120g == EXPECTED_NEW_SUB1M_MCTS256_GAMES
            and new_200g == EXPECTED_NEW_50M_R4_GAMES
            and cumulative_violations == 0
            and all_passed
        ),
    }


def build_compact_interp45_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact, self-contained summary JSON for INTERP #45 (0 devbox paths, 0 NaN/Inf)."""
    sub1m = report["sub1m_supergm_search_scaling_120g"]
    inv_u = report["loop50m_inverted_u_latent_depth_200g"]
    ledger = report["strict_fide_ledger"]

    return {
        "schema_version": "interp45_v1",
        "analysis": "INTERP #45",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "strict_fide_ledger": dict(ledger),
        "sub1m_supergm_search_scaling_120g": {
            "paired_baselines_not_double_counted": dict(
                sub1m["paired_baselines_not_double_counted"]
            ),
            "loop_1m_scaled_pln_mcts256_120g": _compact_ladder_headline(
                sub1m["loop_1m_scaled_pln_mcts256_120g"]
            ),
            "crossed_supergm_2700_threshold": bool(sub1m["crossed_supergm_2700_threshold"]),
            "supergm_2700_margin_elo": float(sub1m["supergm_2700_margin_elo"]),
            "log_linear_search_scaling_law": dict(sub1m["log_linear_search_scaling_law"]),
            "search_gain_n1_to_mcts256": dict(sub1m["search_gain_n1_to_mcts256"]),
            "search_gain_mcts32_to_mcts256": dict(sub1m["search_gain_mcts32_to_mcts256"]),
            "sub1m_mcts256_vs_40m_n1": dict(sub1m["sub1m_mcts256_vs_40m_n1"]),
            "parameter_efficiency_1m_mcts256": dict(sub1m["parameter_efficiency_1m_mcts256"]),
        },
        "loop50m_inverted_u_latent_depth_200g": {
            "paired_baselines_not_double_counted": dict(
                inv_u["paired_baselines_not_double_counted"]
            ),
            "loop_50m_scaled_r4_n1_200g": _compact_ladder_headline(
                inv_u["loop_50m_scaled_r4_n1_200g"]
            ),
            "inverted_u_latent_depth_curve": dict(inv_u["inverted_u_latent_depth_curve"]),
        },
        "wall_sec": float(report.get("wall_sec", 0.0)),
    }
