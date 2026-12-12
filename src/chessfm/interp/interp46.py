"""INTERP #46: 400-Game New Strict-FIDE Closure (10,742g Cumulative Ledger).

Pure, deterministic float64 forensic analysis library supporting:
1. **200-Game Universal Double-Scale 2x3 Live Inverted-U Latent Depth Law (1,200g Paired)**:
   - Replays all 200 new ``loop_1m_scaled_pln`` (0.93M, zero-donor) ``R=4 N=1`` Stockfish-17.1
     PGNs across SF 1600..2400 under Strict-FIDE (``0`` illegal moves, ``0`` forced twofold
     draws, ``0`` forced hm99 draws, ``0`` result mismatches).
   - Computes exact multi-anchor Bradley-Terry MLE Elo + 95% pair-stratified bootstrap CI
     (``1,997.22`` Elo).
   - Pairs with already-audited ``0.93M R=8`` (``2,025.05``, INTERP #43) and ``0.93M R=16``
     (``1,969.37``, INTERP #44) AND ``40.8M R=4/8/16`` (``2,419.48`` / ``2,472.56`` /
     ``2,405.57`` from INTERP #45/#43/#44) without double-counting in the ledger to establish
     the **Universal Double-Scale Inverted-U Latent Depth Law**: ``2/2`` scales (spanning
     ``44x`` parameter range, ``1,200`` paired Strict-FIDE games) peak strictly at
     ``R_train = 8`` with negative discrete second-difference curvature at both scales.
2. **200-Game Apples-to-Apples Dense-58M vs Loop-50M-Scaled SF-17.1 Transitivity Closure**:
   - Replays all 200 new ``Dense-58M`` (58.2M) ``N=1`` Stockfish-17.1 PGNs across SF
     2000..2800 under Strict-FIDE (``0`` violations) and computes exact BT Elo + 95% CI
     (``2,335.86`` Elo).
   - Computes the apples-to-apples contrast ``loop_50m_scaled (2,472.56) - Dense-58M
     (2,335.86) = +136.70`` Elo (Wald z, two-sided p-value, per-anchor gaps across
     SF 2000..2800 including SF-2400 and SF-2600, ``-29.86%`` fewer parameters).
   - Contrasts ``0.93M @ MCTS-32 (2,374.05)`` vs ``Dense-58M @ N=1 (2,335.86)`` (``+38.19``
     Elo with ``62.7x`` fewer parameters) and ``0.93M @ MCTS-256 (2,726.43)`` vs
     ``Dense-58M @ N=1`` (``+390.57`` Elo).
   - Evaluates the **H2H-vs-SF-17.1 Transitivity Triangle** comparing direct live H2H
     (``+43.66`` Elo, 200g, INTERP #41) against indirect SF-17.1 Elo ladder delta
     (``+136.70`` Elo, 400g).
3. **Cumulative 10,742-Game Strict-FIDE Ledger Verification**:
   - Verifies ``10,342`` prior (INTERP #45) + ``400`` new (``200`` 0.93M R=4 + ``200``
     Dense-58M N=1) = ``10,742`` Strict-FIDE games with ``0`` violations.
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

# Exact parameter counts (aligned with INTERP #41)
LOOP_1M_SCALED_EXACT_PARAMS: int = 928_291
LOOP_50M_SCALED_EXACT_PARAMS: int = 40_821_387
DENSE_58M_EXACT_PARAMS: int = 58_199_435

# Prior Strict-FIDE ledger baseline (from INTERP #45)
PRIOR_STRICT_FIDE_GAMES: int = 10342
PRIOR_STRICT_FIDE_VIOLATIONS: int = 0
EXPECTED_NEW_LOOP1M_R4_GAMES: int = 200
EXPECTED_NEW_DENSE58M_N1_GAMES: int = 200
EXPECTED_NEW_INTERP46_GAMES: int = 400
EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES: int = 10742

# Already-audited paired fallback constants (INTERP #41/#43/#44/#45; never double-counted)
DEFAULT_LOOP1M_R8_BT_ELO: float = 2025.05
DEFAULT_LOOP1M_R8_BT_SE: float = 31.59
DEFAULT_LOOP1M_R16_BT_ELO: float = 1969.37
DEFAULT_LOOP1M_R16_BT_SE: float = 30.54
DEFAULT_LOOP1M_MCTS32_BT_ELO: float = 2374.05
DEFAULT_LOOP1M_MCTS32_BT_SE: float = 25.40
DEFAULT_LOOP1M_MCTS256_BT_ELO: float = 2726.43
DEFAULT_LOOP1M_MCTS256_BT_SE: float = 27.91
DEFAULT_LOOP50M_R4_BT_ELO: float = 2419.48
DEFAULT_LOOP50M_R4_BT_SE: float = 26.71
DEFAULT_LOOP50M_R8_BT_ELO: float = 2472.56
DEFAULT_LOOP50M_R8_BT_SE: float = 27.74
DEFAULT_LOOP50M_R16_BT_ELO: float = 2405.57
DEFAULT_LOOP50M_R16_BT_SE: float = 28.01
DEFAULT_H2H_LOOP50M_VS_DENSE58M_BT_ELO: float = 43.66
DEFAULT_H2H_LOOP50M_VS_DENSE58M_BT_SE: float = 18.67
DEFAULT_H2H_LOOP50M_VS_DENSE58M_GAMES: int = 200


# ---------------------------------------------------------------------------
# 1. Pure Quantitative Helpers (Inverted-U, Double-Scale Meta, Transitivity)
# ---------------------------------------------------------------------------


def compute_scale_inverted_u_curve(
    *,
    scale_id: str,
    model_params: int,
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
    games_per_point: tuple[int, int, int] = (200, 200, 200),
) -> dict[str, Any]:
    """Quantify a 3-point live Inverted-U Latent Depth Curve across ``R in {4, 8, 16}``."""
    delta_r4_to_r8 = compute_elo_contrast(
        elo_a=float(r8_elo),
        se_a=float(r8_se),
        elo_b=float(r4_elo),
        se_b=float(r4_se),
        label_a=f"{scale_id}_r8_n1",
        label_b=f"{scale_id}_r4_n1",
    )
    delta_r8_to_r16 = compute_elo_contrast(
        elo_a=float(r16_elo),
        se_a=float(r16_se),
        elo_b=float(r8_elo),
        se_b=float(r8_se),
        label_a=f"{scale_id}_r16_n1",
        label_b=f"{scale_id}_r8_n1",
    )
    delta_r4_to_r16 = compute_elo_contrast(
        elo_a=float(r16_elo),
        se_a=float(r16_se),
        elo_b=float(r4_elo),
        se_b=float(r4_se),
        label_a=f"{scale_id}_r16_n1",
        label_b=f"{scale_id}_r4_n1",
    )

    gain_4_to_8 = float(delta_r4_to_r8["elo_delta_a_minus_b"])
    drift_8_to_16 = float(delta_r8_to_r16["elo_delta_a_minus_b"])
    # Discrete second difference on log2(R) grid (log2(4)=2, log2(8)=3, log2(16)=4):
    # Delta^2 Elo = (Elo(16) - Elo(8)) - (Elo(8) - Elo(4)) < 0 for a strict inverted-U
    second_diff = round(drift_8_to_16 - gain_4_to_8, 2)
    curvature_se = math.sqrt(float(r16_se) ** 2 + 4.0 * (float(r8_se) ** 2) + float(r4_se) ** 2)
    curvature_z = (second_diff / curvature_se) if curvature_se > 1e-12 else 0.0
    curvature_p = float(math.erfc(abs(curvature_z) / math.sqrt(2.0)))

    inverted_u_confirmed = bool(float(r8_elo) > float(r4_elo) and float(r8_elo) > float(r16_elo))
    by_r = {4: float(r4_elo), 8: float(r8_elo), 16: float(r16_elo)}
    peak_r = max(by_r, key=lambda r: by_r[r])

    r4_map = {int(a["effective_sf_elo"]): a for a in r4_per_anchor}
    r8_map = {int(a["effective_sf_elo"]): a for a in r8_per_anchor}
    r16_map = {int(a["effective_sf_elo"]): a for a in r16_per_anchor}
    common_elos = sorted(set(r4_map) & set(r8_map) & set(r16_map))

    per_anchor_trajectory: list[dict[str, Any]] = []
    for eff_elo in common_elos:
        a4 = r4_map[eff_elo]
        a8 = r8_map[eff_elo]
        a16 = r16_map[eff_elo]
        sr4 = float(a4["score_rate"])
        sr8 = float(a8["score_rate"])
        sr16 = float(a16["score_rate"])
        per_anchor_trajectory.append(
            {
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
        )

    return {
        "scale_id": scale_id,
        "model_params": int(model_params),
        "r_train": int(r_train),
        "total_paired_games": int(sum(games_per_point)),
        "curve_points": [
            {
                "r": 4,
                "log2_r": 2.0,
                "games": int(games_per_point[0]),
                "bt_elo": round(float(r4_elo), 2),
                "bt_se": round(float(r4_se), 2),
            },
            {
                "r": 8,
                "log2_r": 3.0,
                "games": int(games_per_point[1]),
                "bt_elo": round(float(r8_elo), 2),
                "bt_se": round(float(r8_se), 2),
            },
            {
                "r": 16,
                "log2_r": 4.0,
                "games": int(games_per_point[2]),
                "bt_elo": round(float(r16_elo), 2),
                "bt_se": round(float(r16_se), 2),
            },
        ],
        "peak_r": int(peak_r),
        "peak_at_r_train": bool(peak_r == int(r_train)),
        "inverted_u_confirmed": inverted_u_confirmed,
        "curvature_negative": bool(second_diff < 0.0),
        "r4_to_r8_gain": delta_r4_to_r8,
        "r8_to_r16_horizon_drift": delta_r8_to_r16,
        "r4_to_r16_net_delta": delta_r4_to_r16,
        "discrete_second_diff_curvature_elo": _normalize_zero(second_diff),
        "curvature_se": round(curvature_se, 2),
        "curvature_wald_z": round(curvature_z, 4),
        "curvature_wald_p_two_sided": curvature_p,
        "per_anchor_trajectory": per_anchor_trajectory,
        "verdict": (
            "live_inverted_u_peaking_at_r_train_8_confirmed"
            if (inverted_u_confirmed and peak_r == int(r_train))
            else "non_inverted_u_latent_depth_profile"
        ),
    }


def combine_double_scale_inverted_u_law(
    *,
    curve_1m: Mapping[str, Any],
    curve_50m: Mapping[str, Any],
) -> dict[str, Any]:
    """Combine 0.93M (600g) and 40.8M (600g) Inverted-U curves into the 1,200g 2x3 law."""
    c1 = float(curve_1m["discrete_second_diff_curvature_elo"])
    se1 = float(curve_1m["curvature_se"])
    c50 = float(curve_50m["discrete_second_diff_curvature_elo"])
    se50 = float(curve_50m["curvature_se"])

    # Inverse-variance weighted fixed-effect meta-analysis of discrete second-difference curvature
    w1 = 1.0 / (se1 * se1) if se1 > 1e-12 else 0.0
    w50 = 1.0 / (se50 * se50) if se50 > 1e-12 else 0.0
    w_tot = w1 + w50
    pooled_curv = ((w1 * c1 + w50 * c50) / w_tot) if w_tot > 1e-12 else 0.5 * (c1 + c50)
    pooled_se = math.sqrt(1.0 / w_tot) if w_tot > 1e-12 else 0.0
    pooled_z = (pooled_curv / pooled_se) if pooled_se > 1e-12 else 0.0
    pooled_p_two = float(math.erfc(abs(pooled_z) / math.sqrt(2.0)))
    pooled_p_one = float(0.5 * math.erfc(-pooled_z / math.sqrt(2.0)))

    # Cross-scale consistency of curvature and R4->R8 / R8->R16 deltas
    curvature_consistency = compute_elo_contrast(
        elo_a=c50,
        se_a=se50,
        elo_b=c1,
        se_b=se1,
        label_a="curvature_loop_50m_scaled",
        label_b="curvature_loop_1m_scaled_pln",
    )

    scales_peaking = int(
        bool(curve_1m["inverted_u_confirmed"] and curve_1m["peak_at_r_train"])
    ) + int(bool(curve_50m["inverted_u_confirmed"] and curve_50m["peak_at_r_train"]))
    both_negative = bool(c1 < 0.0 and c50 < 0.0)
    universal_confirmed = bool(scales_peaking == 2 and both_negative)

    total_games = int(curve_1m["total_paired_games"]) + int(curve_50m["total_paired_games"])
    param_span = float(LOOP_50M_SCALED_EXACT_PARAMS) / float(LOOP_1M_SCALED_EXACT_PARAMS)

    return {
        "design_matrix": "2_scales_x_3_depths_R4_R8_R16",
        "r_train": 8,
        "scales_tested": 2,
        "param_span_ratio_50m_over_1m": round(param_span, 2),
        "total_paired_strict_fide_games": total_games,
        "new_games_in_interp46": EXPECTED_NEW_LOOP1M_R4_GAMES,
        "already_audited_games_in_ledger": total_games - EXPECTED_NEW_LOOP1M_R4_GAMES,
        "scales_peaking_strictly_at_r_train_8": scales_peaking,
        "both_curvatures_negative": both_negative,
        "universal_double_scale_inverted_u_confirmed": universal_confirmed,
        "pooled_curvature_meta": {
            "method": "inverse_variance_weighted_fixed_effect",
            "curvature_1m_elo": round(c1, 2),
            "curvature_50m_elo": round(c50, 2),
            "pooled_curvature_elo": _normalize_zero(round(pooled_curv, 2)),
            "pooled_curvature_se": round(pooled_se, 2),
            "pooled_wald_z": round(pooled_z, 4),
            "pooled_wald_p_two_sided": pooled_p_two,
            "pooled_wald_p_one_sided_negative": pooled_p_one,
            "significant_at_0_05_two_sided": bool(pooled_p_two < 0.05),
            "significant_at_0_05_one_sided": bool(pooled_p_one < 0.05),
        },
        "cross_scale_curvature_consistency": curvature_consistency,
        "loop_1m_scaled_pln_curve_600g": dict(curve_1m),
        "loop_50m_scaled_curve_600g": dict(curve_50m),
        "verdict": (
            "universal_double_scale_inverted_u_at_r_train_8_confirmed"
            if universal_confirmed
            else "partial_or_non_universal_latent_depth_profile"
        ),
    }


def compute_per_anchor_model_gaps(
    *,
    per_anchor_a: Sequence[Mapping[str, Any]],
    per_anchor_b: Sequence[Mapping[str, Any]],
    label_a: str,
    label_b: str,
) -> list[dict[str, Any]]:
    """Compute paired per-anchor score-rate and single-anchor BT Elo gaps (A minus B)."""
    map_a = {int(a["effective_sf_elo"]): a for a in per_anchor_a}
    map_b = {int(b["effective_sf_elo"]): b for b in per_anchor_b}
    common = sorted(set(map_a) & set(map_b))

    gaps: list[dict[str, Any]] = []
    for eff_elo in common:
        aa = map_a[eff_elo]
        bb = map_b[eff_elo]
        sra = float(aa["score_rate"])
        srb = float(bb["score_rate"])
        bt_a = float(aa["single_anchor_bt_elo"])
        bt_b = float(bb["single_anchor_bt_elo"])
        gaps.append(
            {
                "effective_sf_elo": eff_elo,
                "label_a": label_a,
                "label_b": label_b,
                "a_wdl": str(aa["wdl"]),
                "b_wdl": str(bb["wdl"]),
                "a_score_rate": round(sra, 6),
                "b_score_rate": round(srb, 6),
                "a_score_pct": round(sra * 100.0, 2),
                "b_score_pct": round(srb * 100.0, 2),
                "score_rate_delta_a_minus_b": _normalize_zero(round(sra - srb, 6)),
                "score_pct_delta_a_minus_b": _normalize_zero(round((sra - srb) * 100.0, 2)),
                "a_single_anchor_bt_elo": round(bt_a, 2),
                "b_single_anchor_bt_elo": round(bt_b, 2),
                "single_anchor_bt_elo_delta_a_minus_b": _normalize_zero(round(bt_a - bt_b, 2)),
            }
        )
    return gaps


def compute_h2h_vs_sf171_transitivity_triangle(
    *,
    sf_delta_elo: float,
    sf_delta_se: float,
    h2h_elo: float,
    h2h_se: float,
    h2h_games: int,
    sf_games_loop50m: int = 200,
    sf_games_dense58m: int = 200,
) -> dict[str, Any]:
    """Compare direct live H2H vs indirect Stockfish-17.1 Elo difference for transitivity."""
    discrepancy = compute_elo_contrast(
        elo_a=float(sf_delta_elo),
        se_a=float(sf_delta_se),
        elo_b=float(h2h_elo),
        se_b=float(h2h_se),
        label_a="sf171_indirect_loop50m_minus_dense58m",
        label_b="direct_h2h_loop50m_vs_dense58m",
    )
    same_sign = bool(
        (float(sf_delta_elo) > 0.0 and float(h2h_elo) > 0.0)
        or (float(sf_delta_elo) < 0.0 and float(h2h_elo) < 0.0)
    )
    amplification = (
        round(float(sf_delta_elo) / float(h2h_elo), 2) if abs(float(h2h_elo)) > 1e-9 else None
    )
    return {
        "direct_h2h_games": int(h2h_games),
        "sf171_indirect_games_total": int(sf_games_loop50m) + int(sf_games_dense58m),
        "direct_h2h_bt_elo": round(float(h2h_elo), 2),
        "direct_h2h_bt_se": round(float(h2h_se), 2),
        "sf171_indirect_delta_elo": round(float(sf_delta_elo), 2),
        "sf171_indirect_delta_se": round(float(sf_delta_se), 2),
        "sf171_minus_h2h_discrepancy": discrepancy,
        "same_direction_confirmed": same_sign,
        "sf171_amplification_ratio": amplification,
        "non_transitivity_significant_at_0_05": bool(float(discrepancy["wald_p_two_sided"]) < 0.05),
        "verdict": (
            "directional_agreement_with_sf171_amplification"
            if (same_sign and float(sf_delta_elo) > float(h2h_elo))
            else ("directional_agreement" if same_sign else "directional_disagreement")
        ),
    }


def _extract_paired_baselines_interp46(
    *,
    interp41_summary_path: Path | None,
    interp43_summary_path: Path | None,
    interp44_summary_path: Path | None,
    interp45_summary_path: Path | None,
) -> dict[str, dict[str, Any]]:
    """Load already-audited paired baselines from INTERP #41/#43/#44/#45 (no double-counting)."""
    out: dict[str, dict[str, Any]] = {}

    if interp41_summary_path is not None and interp41_summary_path.is_file():
        d41 = json.loads(interp41_summary_path.read_text(encoding="utf-8"))
        h2h = d41.get("loop50m_scaled_200g", {})
        out["h2h_loop50m_vs_dense58m"] = {
            "source": "interp41_summary.json",
            "bt_elo": float(h2h["bt_elo"]),
            "bt_std_error": float(h2h["bt_std_error"]),
            "bt_elo_ci95": list(h2h.get("bt_elo_ci95", [])),
            "total_games": int(h2h.get("total_games", DEFAULT_H2H_LOOP50M_VS_DENSE58M_GAMES)),
            "wdl": str(h2h.get("wdl", "")),
            "score_a": float(h2h.get("score_a", 0.0)),
            "score_rate_a": float(h2h.get("score_rate_a", 0.0)),
            "already_in_ledger": True,
        }
    else:
        out["h2h_loop50m_vs_dense58m"] = {
            "source": "interp41_default_constants",
            "bt_elo": DEFAULT_H2H_LOOP50M_VS_DENSE58M_BT_ELO,
            "bt_std_error": DEFAULT_H2H_LOOP50M_VS_DENSE58M_BT_SE,
            "bt_elo_ci95": [],
            "total_games": DEFAULT_H2H_LOOP50M_VS_DENSE58M_GAMES,
            "wdl": "",
            "score_a": 0.0,
            "score_rate_a": 0.0,
            "already_in_ledger": True,
        }

    if interp43_summary_path is not None and interp43_summary_path.is_file():
        d43 = json.loads(interp43_summary_path.read_text(encoding="utf-8"))
        sf43 = d43.get("tpu_p1b_sf171_elo_ladders_560g", {})
        for key, src_key, default_g in (
            ("loop_1m_r8", "loop_1m_scaled_pln_n1_200g", 200),
            ("loop_1m_mcts32", "loop_1m_scaled_pln_mcts32_160g", 160),
            ("loop_50m_r8", "loop_50m_scaled_n1_200g", 200),
        ):
            item = sf43.get(src_key, {})
            out[key] = {
                "source": "interp43_summary.json",
                "bt_elo": float(item["bt_elo"]),
                "bt_std_error": float(item["bt_std_error"]),
                "bt_elo_ci95": list(item.get("bt_elo_ci95", [])),
                "total_games": int(item.get("total_games", default_g)),
                "wdl": str(item.get("wdl", "")),
                "score": float(item.get("score", 0.0)),
                "score_rate": float(item.get("score_rate", 0.0)),
                "per_anchor": list(item.get("per_anchor", [])),
                "already_in_ledger": True,
            }
    else:
        for key, elo, se, g in (
            ("loop_1m_r8", DEFAULT_LOOP1M_R8_BT_ELO, DEFAULT_LOOP1M_R8_BT_SE, 200),
            ("loop_1m_mcts32", DEFAULT_LOOP1M_MCTS32_BT_ELO, DEFAULT_LOOP1M_MCTS32_BT_SE, 160),
            ("loop_50m_r8", DEFAULT_LOOP50M_R8_BT_ELO, DEFAULT_LOOP50M_R8_BT_SE, 200),
        ):
            out[key] = {
                "source": "interp43_default_constants",
                "bt_elo": elo,
                "bt_std_error": se,
                "bt_elo_ci95": [],
                "total_games": g,
                "wdl": "",
                "score": 0.0,
                "score_rate": 0.0,
                "per_anchor": [],
                "already_in_ledger": True,
            }

    if interp44_summary_path is not None and interp44_summary_path.is_file():
        d44 = json.loads(interp44_summary_path.read_text(encoding="utf-8"))
        ext44 = d44.get("r8_to_r16_extrapolation_2x2_400g", {})
        for key, src_key in (
            ("loop_1m_r16", "loop_1m_scaled_pln_r16_n1_200g"),
            ("loop_50m_r16", "loop_50m_scaled_r16_n1_200g"),
        ):
            item = ext44.get(src_key, {})
            out[key] = {
                "source": "interp44_summary.json",
                "bt_elo": float(item["bt_elo"]),
                "bt_std_error": float(item["bt_std_error"]),
                "bt_elo_ci95": list(item.get("bt_elo_ci95", [])),
                "total_games": int(item.get("total_games", 200)),
                "wdl": str(item.get("wdl", "")),
                "score": float(item.get("score", 0.0)),
                "score_rate": float(item.get("score_rate", 0.0)),
                "per_anchor": list(item.get("per_anchor", [])),
                "already_in_ledger": True,
            }
    else:
        for key, elo, se in (
            ("loop_1m_r16", DEFAULT_LOOP1M_R16_BT_ELO, DEFAULT_LOOP1M_R16_BT_SE),
            ("loop_50m_r16", DEFAULT_LOOP50M_R16_BT_ELO, DEFAULT_LOOP50M_R16_BT_SE),
        ):
            out[key] = {
                "source": "interp44_default_constants",
                "bt_elo": elo,
                "bt_std_error": se,
                "bt_elo_ci95": [],
                "total_games": 200,
                "wdl": "",
                "score": 0.0,
                "score_rate": 0.0,
                "per_anchor": [],
                "already_in_ledger": True,
            }

    if interp45_summary_path is not None and interp45_summary_path.is_file():
        d45 = json.loads(interp45_summary_path.read_text(encoding="utf-8"))
        l50_r4 = d45.get("loop50m_inverted_u_latent_depth_200g", {}).get(
            "loop_50m_scaled_r4_n1_200g", {}
        )
        l1_m256 = d45.get("sub1m_supergm_search_scaling_120g", {}).get(
            "loop_1m_scaled_pln_mcts256_120g", {}
        )
        out["loop_50m_r4"] = {
            "source": "interp45_summary.json",
            "bt_elo": float(l50_r4["bt_elo"]),
            "bt_std_error": float(l50_r4["bt_std_error"]),
            "bt_elo_ci95": list(l50_r4.get("bt_elo_ci95", [])),
            "total_games": int(l50_r4.get("total_games", 200)),
            "wdl": str(l50_r4.get("wdl", "")),
            "score": float(l50_r4.get("score", 0.0)),
            "score_rate": float(l50_r4.get("score_rate", 0.0)),
            "per_anchor": list(l50_r4.get("per_anchor", [])),
            "already_in_ledger": True,
        }
        out["loop_1m_mcts256"] = {
            "source": "interp45_summary.json",
            "bt_elo": float(l1_m256["bt_elo"]),
            "bt_std_error": float(l1_m256["bt_std_error"]),
            "bt_elo_ci95": list(l1_m256.get("bt_elo_ci95", [])),
            "total_games": int(l1_m256.get("total_games", 120)),
            "wdl": str(l1_m256.get("wdl", "")),
            "score": float(l1_m256.get("score", 0.0)),
            "score_rate": float(l1_m256.get("score_rate", 0.0)),
            "per_anchor": list(l1_m256.get("per_anchor", [])),
            "already_in_ledger": True,
        }
    else:
        out["loop_50m_r4"] = {
            "source": "interp45_default_constants",
            "bt_elo": DEFAULT_LOOP50M_R4_BT_ELO,
            "bt_std_error": DEFAULT_LOOP50M_R4_BT_SE,
            "bt_elo_ci95": [],
            "total_games": 200,
            "wdl": "",
            "score": 0.0,
            "score_rate": 0.0,
            "per_anchor": [],
            "already_in_ledger": True,
        }
        out["loop_1m_mcts256"] = {
            "source": "interp45_default_constants",
            "bt_elo": DEFAULT_LOOP1M_MCTS256_BT_ELO,
            "bt_std_error": DEFAULT_LOOP1M_MCTS256_BT_SE,
            "bt_elo_ci95": [],
            "total_games": 120,
            "wdl": "",
            "score": 0.0,
            "score_rate": 0.0,
            "per_anchor": [],
            "already_in_ledger": True,
        }

    return out


# ---------------------------------------------------------------------------
# 2. 200g New 0.93M R=4 -> Complete 1,200g 2x3 Double-Scale Inverted-U Law
# ---------------------------------------------------------------------------


def analyze_double_scale_inverted_u_2x3_200g(
    loop1m_r4_dir: Path,
    *,
    interp43_summary_path: Path | None = None,
    interp44_summary_path: Path | None = None,
    interp45_summary_path: Path | None = None,
    expected_games: int = EXPECTED_NEW_LOOP1M_R4_GAMES,
    seed: int = 20261246,
) -> dict[str, Any]:
    """Audit 200g new 0.93M R=4 ladder and prove the 1,200g 2x3 Double-Scale Inverted-U Law.

    Replays all 200 new ``loop_1m_scaled_pln`` ``R=4 N=1`` PGNs under Strict-FIDE, computes
    exact multi-anchor BT Elo + 95% CI, and pairs with already-audited ``0.93M R=8/16`` and
    ``40.8M R=4/8/16`` ladders (without double-counting in the ledger).
    """
    ladder_1m_r4 = analyze_single_sf171_elo_ladder(
        loop1m_r4_dir,
        ladder_id="loop_1m_scaled_pln_r4_n1",
        model_params=LOOP_1M_SCALED_PARAMS,
        expected_total_games=expected_games,
        seed=seed,
    )

    baselines = _extract_paired_baselines_interp46(
        interp41_summary_path=None,
        interp43_summary_path=interp43_summary_path,
        interp44_summary_path=interp44_summary_path,
        interp45_summary_path=interp45_summary_path,
    )
    b1_r8 = baselines["loop_1m_r8"]
    b1_r16 = baselines["loop_1m_r16"]
    b50_r4 = baselines["loop_50m_r4"]
    b50_r8 = baselines["loop_50m_r8"]
    b50_r16 = baselines["loop_50m_r16"]

    curve_1m = compute_scale_inverted_u_curve(
        scale_id="loop_1m_scaled_pln",
        model_params=LOOP_1M_SCALED_PARAMS,
        r4_elo=float(ladder_1m_r4["bt_elo"]),
        r4_se=float(ladder_1m_r4["bt_std_error"]),
        r8_elo=float(b1_r8["bt_elo"]),
        r8_se=float(b1_r8["bt_std_error"]),
        r16_elo=float(b1_r16["bt_elo"]),
        r16_se=float(b1_r16["bt_std_error"]),
        r4_per_anchor=ladder_1m_r4["per_anchor"],
        r8_per_anchor=b1_r8["per_anchor"],
        r16_per_anchor=b1_r16["per_anchor"],
        r_train=8,
        games_per_point=(
            int(ladder_1m_r4["total_games"]),
            int(b1_r8["total_games"]),
            int(b1_r16["total_games"]),
        ),
    )

    curve_50m = compute_scale_inverted_u_curve(
        scale_id="loop_50m_scaled",
        model_params=LOOP_50M_SCALED_PARAMS,
        r4_elo=float(b50_r4["bt_elo"]),
        r4_se=float(b50_r4["bt_std_error"]),
        r8_elo=float(b50_r8["bt_elo"]),
        r8_se=float(b50_r8["bt_std_error"]),
        r16_elo=float(b50_r16["bt_elo"]),
        r16_se=float(b50_r16["bt_std_error"]),
        r4_per_anchor=b50_r4["per_anchor"],
        r8_per_anchor=b50_r8["per_anchor"],
        r16_per_anchor=b50_r16["per_anchor"],
        r_train=8,
        games_per_point=(
            int(b50_r4["total_games"]),
            int(b50_r8["total_games"]),
            int(b50_r16["total_games"]),
        ),
    )

    law_2x3 = combine_double_scale_inverted_u_law(curve_1m=curve_1m, curve_50m=curve_50m)

    return {
        "forensic_totals_200g": dict(ladder_1m_r4["forensic_totals"]),
        "loop_1m_scaled_pln_r4_n1_200g": ladder_1m_r4,
        "paired_baselines_not_double_counted": {
            "loop_1m_scaled_pln_r8_bt_elo": float(b1_r8["bt_elo"]),
            "loop_1m_scaled_pln_r8_bt_se": float(b1_r8["bt_std_error"]),
            "loop_1m_scaled_pln_r8_games": int(b1_r8["total_games"]),
            "loop_1m_scaled_pln_r8_source": str(b1_r8["source"]),
            "loop_1m_scaled_pln_r16_bt_elo": float(b1_r16["bt_elo"]),
            "loop_1m_scaled_pln_r16_bt_se": float(b1_r16["bt_std_error"]),
            "loop_1m_scaled_pln_r16_games": int(b1_r16["total_games"]),
            "loop_1m_scaled_pln_r16_source": str(b1_r16["source"]),
            "loop_50m_scaled_r4_bt_elo": float(b50_r4["bt_elo"]),
            "loop_50m_scaled_r4_bt_se": float(b50_r4["bt_std_error"]),
            "loop_50m_scaled_r4_games": int(b50_r4["total_games"]),
            "loop_50m_scaled_r4_source": str(b50_r4["source"]),
            "loop_50m_scaled_r8_bt_elo": float(b50_r8["bt_elo"]),
            "loop_50m_scaled_r8_bt_se": float(b50_r8["bt_std_error"]),
            "loop_50m_scaled_r8_games": int(b50_r8["total_games"]),
            "loop_50m_scaled_r8_source": str(b50_r8["source"]),
            "loop_50m_scaled_r16_bt_elo": float(b50_r16["bt_elo"]),
            "loop_50m_scaled_r16_bt_se": float(b50_r16["bt_std_error"]),
            "loop_50m_scaled_r16_games": int(b50_r16["total_games"]),
            "loop_50m_scaled_r16_source": str(b50_r16["source"]),
            "already_in_ledger": True,
        },
        "double_scale_inverted_u_2x3_law": law_2x3,
    }


# ---------------------------------------------------------------------------
# 3. 200g New Dense-58M N=1 -> Apples-to-Apples Loop-50M & Transitivity
# ---------------------------------------------------------------------------


def analyze_dense58m_vs_loop50m_sf171_transitivity_200g(
    dense58m_n1_dir: Path,
    *,
    interp41_summary_path: Path | None = None,
    interp43_summary_path: Path | None = None,
    interp45_summary_path: Path | None = None,
    expected_games: int = EXPECTED_NEW_DENSE58M_N1_GAMES,
    seed: int = 20261246,
) -> dict[str, Any]:
    """Audit 200g new Dense-58M N=1 SF-17.1 ladder and close the H2H-vs-SF transitivity triangle."""
    ladder_dense = analyze_single_sf171_elo_ladder(
        dense58m_n1_dir,
        ladder_id="dense_58m_n1",
        model_params=DENSE_58M_EXACT_PARAMS,
        expected_total_games=expected_games,
        seed=seed + 10,
    )

    baselines = _extract_paired_baselines_interp46(
        interp41_summary_path=interp41_summary_path,
        interp43_summary_path=interp43_summary_path,
        interp44_summary_path=None,
        interp45_summary_path=interp45_summary_path,
    )
    b50_r8 = baselines["loop_50m_r8"]
    b1_m32 = baselines["loop_1m_mcts32"]
    b1_m256 = baselines["loop_1m_mcts256"]
    b_h2h = baselines["h2h_loop50m_vs_dense58m"]

    dense_elo = float(ladder_dense["bt_elo"])
    dense_se = float(ladder_dense["bt_std_error"])
    loop50m_elo = float(b50_r8["bt_elo"])
    loop50m_se = float(b50_r8["bt_std_error"])
    mcts32_elo = float(b1_m32["bt_elo"])
    mcts32_se = float(b1_m32["bt_std_error"])
    mcts256_elo = float(b1_m256["bt_elo"])
    mcts256_se = float(b1_m256["bt_std_error"])

    # 1. Apples-to-apples N=1 contrast: Loop-50M-Scaled (40.8M) vs Dense-58M (58.2M)
    loop50m_vs_dense58m = compute_elo_contrast(
        elo_a=loop50m_elo,
        se_a=loop50m_se,
        elo_b=dense_elo,
        se_b=dense_se,
        label_a="loop_50m_scaled_r8_n1",
        label_b="dense_58m_n1",
    )
    param_reduction_pct = round(
        (1.0 - float(LOOP_50M_SCALED_EXACT_PARAMS) / float(DENSE_58M_EXACT_PARAMS)) * 100.0, 2
    )
    eff_loop50m = compute_parameter_efficiency(
        bt_elo=loop50m_elo,
        params=LOOP_50M_SCALED_EXACT_PARAMS,
        label="loop_50m_scaled_r8_n1",
    )
    eff_dense58m = compute_parameter_efficiency(
        bt_elo=dense_elo,
        params=DENSE_58M_EXACT_PARAMS,
        label="dense_58m_n1",
    )
    per_anchor_gaps = compute_per_anchor_model_gaps(
        per_anchor_a=b50_r8["per_anchor"],
        per_anchor_b=ladder_dense["per_anchor"],
        label_a="loop_50m_scaled_r8_n1",
        label_b="dense_58m_n1",
    )
    gap_by_elo = {int(g["effective_sf_elo"]): g for g in per_anchor_gaps}
    loop50m_vs_dense58m["loop50m_params"] = LOOP_50M_SCALED_EXACT_PARAMS
    loop50m_vs_dense58m["dense58m_params"] = DENSE_58M_EXACT_PARAMS
    loop50m_vs_dense58m["param_reduction_pct"] = param_reduction_pct
    loop50m_vs_dense58m["loop50m_beats_dense58m"] = bool(
        float(loop50m_vs_dense58m["elo_delta_a_minus_b"]) > 0.0
    )
    loop50m_vs_dense58m["elo_per_log10_param_loop50m"] = float(eff_loop50m["elo_per_log10_param"])
    loop50m_vs_dense58m["elo_per_log10_param_dense58m"] = float(eff_dense58m["elo_per_log10_param"])
    loop50m_vs_dense58m["elo_per_log10_param_advantage"] = round(
        float(eff_loop50m["elo_per_log10_param"]) - float(eff_dense58m["elo_per_log10_param"]), 2
    )
    loop50m_vs_dense58m["sf2400_gap"] = gap_by_elo.get(2400)
    loop50m_vs_dense58m["sf2600_gap"] = gap_by_elo.get(2600)
    loop50m_vs_dense58m["per_anchor_gaps"] = per_anchor_gaps

    # 2. Sub-1M search vs Dense-58M N=1 contrasts (62.7x fewer params)
    param_ratio_dense_over_1m = round(
        float(DENSE_58M_EXACT_PARAMS) / float(LOOP_1M_SCALED_EXACT_PARAMS), 2
    )
    sub1m_mcts32_vs_dense58m = compute_elo_contrast(
        elo_a=mcts32_elo,
        se_a=mcts32_se,
        elo_b=dense_elo,
        se_b=dense_se,
        label_a="loop_1m_scaled_pln_mcts32",
        label_b="dense_58m_n1",
    )
    sub1m_mcts32_vs_dense58m["loop1m_params"] = LOOP_1M_SCALED_EXACT_PARAMS
    sub1m_mcts32_vs_dense58m["dense58m_params"] = DENSE_58M_EXACT_PARAMS
    sub1m_mcts32_vs_dense58m["param_ratio_dense58m_over_1m"] = param_ratio_dense_over_1m
    sub1m_mcts32_vs_dense58m["sub1m_mcts32_beats_dense58m_n1"] = bool(
        float(sub1m_mcts32_vs_dense58m["elo_delta_a_minus_b"]) > 0.0
    )

    sub1m_mcts256_vs_dense58m = compute_elo_contrast(
        elo_a=mcts256_elo,
        se_a=mcts256_se,
        elo_b=dense_elo,
        se_b=dense_se,
        label_a="loop_1m_scaled_pln_mcts256",
        label_b="dense_58m_n1",
    )
    sub1m_mcts256_vs_dense58m["param_ratio_dense58m_over_1m"] = param_ratio_dense_over_1m
    sub1m_mcts256_vs_dense58m["sub1m_mcts256_beats_dense58m_n1"] = bool(
        float(sub1m_mcts256_vs_dense58m["elo_delta_a_minus_b"]) > 0.0
    )

    # 3. H2H vs SF-17.1 Transitivity Triangle
    transitivity = compute_h2h_vs_sf171_transitivity_triangle(
        sf_delta_elo=float(loop50m_vs_dense58m["elo_delta_a_minus_b"]),
        sf_delta_se=float(loop50m_vs_dense58m["se_combined"]),
        h2h_elo=float(b_h2h["bt_elo"]),
        h2h_se=float(b_h2h["bt_std_error"]),
        h2h_games=int(b_h2h["total_games"]),
        sf_games_loop50m=int(b50_r8["total_games"]),
        sf_games_dense58m=int(ladder_dense["total_games"]),
    )

    return {
        "forensic_totals_200g": dict(ladder_dense["forensic_totals"]),
        "dense_58m_n1_200g": ladder_dense,
        "paired_baselines_not_double_counted": {
            "loop_50m_scaled_r8_bt_elo": loop50m_elo,
            "loop_50m_scaled_r8_bt_se": loop50m_se,
            "loop_50m_scaled_r8_games": int(b50_r8["total_games"]),
            "loop_50m_scaled_r8_source": str(b50_r8["source"]),
            "loop_1m_scaled_pln_mcts32_bt_elo": mcts32_elo,
            "loop_1m_scaled_pln_mcts32_bt_se": mcts32_se,
            "loop_1m_scaled_pln_mcts32_games": int(b1_m32["total_games"]),
            "loop_1m_scaled_pln_mcts32_source": str(b1_m32["source"]),
            "loop_1m_scaled_pln_mcts256_bt_elo": mcts256_elo,
            "loop_1m_scaled_pln_mcts256_bt_se": mcts256_se,
            "loop_1m_scaled_pln_mcts256_games": int(b1_m256["total_games"]),
            "loop_1m_scaled_pln_mcts256_source": str(b1_m256["source"]),
            "h2h_loop50m_vs_dense58m_bt_elo": float(b_h2h["bt_elo"]),
            "h2h_loop50m_vs_dense58m_bt_se": float(b_h2h["bt_std_error"]),
            "h2h_loop50m_vs_dense58m_games": int(b_h2h["total_games"]),
            "h2h_loop50m_vs_dense58m_source": str(b_h2h["source"]),
            "already_in_ledger": True,
        },
        "loop50m_vs_dense58m_sf171_contrast": loop50m_vs_dense58m,
        "sub1m_mcts32_vs_dense58m_n1": sub1m_mcts32_vs_dense58m,
        "sub1m_mcts256_vs_dense58m_n1": sub1m_mcts256_vs_dense58m,
        "h2h_vs_sf171_transitivity_triangle": transitivity,
    }


# ---------------------------------------------------------------------------
# 4. Cumulative Strict-FIDE Ledger (10,742g) & Compact Summary
# ---------------------------------------------------------------------------


def build_strict_fide_ledger_verification_interp46(
    *,
    loop1m_r4_200g_forensic: Mapping[str, Any],
    dense58m_n1_200g_forensic: Mapping[str, Any],
    prior_games: int = PRIOR_STRICT_FIDE_GAMES,
    prior_violations: int = PRIOR_STRICT_FIDE_VIOLATIONS,
) -> dict[str, Any]:
    """Verify cumulative Strict-FIDE ledger: 10,342 prior + 400 new = 10,742 games, 0 violations."""
    suites = [loop1m_r4_200g_forensic, dense58m_n1_200g_forensic]
    new_1m_r4 = int(loop1m_r4_200g_forensic["total_pgn_games_replayed"])
    new_dense58m = int(dense58m_n1_200g_forensic["total_pgn_games_replayed"])
    new_total = new_1m_r4 + new_dense58m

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
        "new_loop1m_r4_200g_games": new_1m_r4,
        "new_dense58m_n1_200g_games": new_dense58m,
        "new_interp46_total_games": new_total,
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
            and new_total == EXPECTED_NEW_INTERP46_GAMES
            and new_1m_r4 == EXPECTED_NEW_LOOP1M_R4_GAMES
            and new_dense58m == EXPECTED_NEW_DENSE58M_N1_GAMES
            and cumulative_violations == 0
            and all_passed
        ),
    }


def build_compact_interp46_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact, self-contained summary JSON for INTERP #46 (0 devbox paths, 0 NaN/Inf)."""
    inv_u = report["double_scale_inverted_u_2x3_200g"]
    dense = report["dense58m_vs_loop50m_sf171_transitivity_200g"]
    ledger = report["strict_fide_ledger"]

    return {
        "schema_version": "interp46_v1",
        "analysis": "INTERP #46",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "strict_fide_ledger": dict(ledger),
        "double_scale_inverted_u_2x3_200g": {
            "paired_baselines_not_double_counted": dict(
                inv_u["paired_baselines_not_double_counted"]
            ),
            "loop_1m_scaled_pln_r4_n1_200g": _compact_ladder_headline(
                inv_u["loop_1m_scaled_pln_r4_n1_200g"]
            ),
            "double_scale_inverted_u_2x3_law": dict(inv_u["double_scale_inverted_u_2x3_law"]),
        },
        "dense58m_vs_loop50m_sf171_transitivity_200g": {
            "paired_baselines_not_double_counted": dict(
                dense["paired_baselines_not_double_counted"]
            ),
            "dense_58m_n1_200g": _compact_ladder_headline(dense["dense_58m_n1_200g"]),
            "loop50m_vs_dense58m_sf171_contrast": dict(dense["loop50m_vs_dense58m_sf171_contrast"]),
            "sub1m_mcts32_vs_dense58m_n1": dict(dense["sub1m_mcts32_vs_dense58m_n1"]),
            "sub1m_mcts256_vs_dense58m_n1": dict(dense["sub1m_mcts256_vs_dense58m_n1"]),
            "h2h_vs_sf171_transitivity_triangle": dict(dense["h2h_vs_sf171_transitivity_triangle"]),
        },
        "wall_sec": float(report.get("wall_sec", 0.0)),
    }
