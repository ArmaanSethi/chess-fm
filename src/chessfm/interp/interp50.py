"""INTERP #50: 800-Game New Strict-FIDE Closure (11,994g Cumulative Ledger) —
``loop_mup`` Monotonic Fixed-Point Depth Stability to 8x Depth (``R=64``) vs
``arloop`` -215.93 Elo Collapse & 200g Shootout v2 50M Live Scale-Inversion H2H.

Pure, deterministic float64 forensic analysis library supporting:
1. **600-Game Fixed-Point Depth Stability Analysis (``loop_mup`` 8x Depth vs ``arloop`` 4x Collapse)**:
   - Forensically replays all 600 Strict-FIDE PGNs (``0`` violations):
     - ``loop_mup`` 1M ``R=8`` (120g), ``R=32`` (120g, 4x depth), and ``R=64`` (120g, 8x depth)
       across SF-17.1 anchors ``1400, 1600, 1800, 2000``.
     - ``arloop`` 1M control ``R=8`` (120g) and ``R=32`` (120g, 4x depth) across the exact same
       SF-17.1 anchors ``1400, 1600, 1800, 2000``.
   - Verifies exact multi-anchor Bradley-Terry MLE Elos + 95% pair-stratified bootstrap CIs:
     - ``loop_mup``: ``1,773.02 -> 1,785.34 -> 1,789.47`` (``+16.45`` Elo, strictly monotonic
       fixed-point stability all the way to 8x training depth ``R=64``).
     - ``arloop``: ``1,728.28 -> 1,512.35`` (``-215.93`` Elo catastrophic collapse at 4x depth).
   - Computes the exact 4x-depth stability interaction
     ``(loop_mup_R32 - loop_mup_R8) - (arloop_R32 - arloop_R8) = +228.25`` Elo with Wald ``z``
     and two-sided ``p``-value, and contrasts ``loop_mup``'s 8x-depth stability against
     ``ouro_halt``'s ``-61.33`` Elo drift at just 2x depth (``R=16``, INTERP #44).
2. **200-Game Shootout v2 50M Live Scale-Inversion H2H (``loop_50m_ouro_halt`` vs ``loop_50m_arloop``)**:
   - Forensically replays all 200 Strict-FIDE PGNs (``0`` violations, 100% PGN-JSONL alignment,
     exact 100W/100B color balance) at ``N=1, R=8``.
   - Computes exact WDL (``67-78-55``, ``106.0/200 = 53.00%``), BT Elo + 95% CI (``+20.87`` Elo),
     color split (``52.5W / 53.5B`` — positive with both colors), opening-pair permutation
     ``p``-values, pentanomial distribution, and SPRT(0, +50), confirming ``ouro_halt > arloop``
     at 50M LIVE (matching the Phase 29 TPU Shootout v2 Scale-Inversion Law).
3. **Cumulative 11,994-Game Strict-FIDE Ledger Verification**:
   - Verifies ``11,194`` prior (INTERP #48) + ``800`` new (``600`` 1M fixed-point depth stability
     + ``200`` 50M live scale-inversion H2H) = ``11,994`` Strict-FIDE games with ``0`` violations.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from chessfm.interp.interp37 import _aggregate_forensic_totals, analyze_single_phase24_match
from chessfm.interp.interp41 import (
    _format_pool_headline,
    compute_color_split,
    compute_termination_and_length_breakdown,
)
from chessfm.interp.interp43 import (
    LOOP_1M_SCALED_PARAMS,
    _compact_ladder_headline,
    analyze_single_sf171_elo_ladder,
    compute_elo_contrast,
)
from chessfm.interp.interp44 import (
    _compute_per_anchor_deltas,
    _load_single_match_payload,
)

# Prior Strict-FIDE ledger baseline (from INTERP #48)
PRIOR_STRICT_FIDE_GAMES: int = 11194
PRIOR_STRICT_FIDE_VIOLATIONS: int = 0
EXPECTED_NEW_LOOPMUP_R8_GAMES: int = 120
EXPECTED_NEW_LOOPMUP_R32_GAMES: int = 120
EXPECTED_NEW_LOOPMUP_R64_GAMES: int = 120
EXPECTED_NEW_ARLOOP_R8_GAMES: int = 120
EXPECTED_NEW_ARLOOP_R32_GAMES: int = 120
EXPECTED_NEW_DEPTH_STABILITY_600G_GAMES: int = 600
EXPECTED_NEW_SHOOTOUT_50M_H2H_200G_GAMES: int = 200
EXPECTED_NEW_INTERP50_GAMES: int = 800
EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES: int = 11994

# Default 50M live H2H match ID
SHOOTOUT_V2_50M_H2H_MATCH_ID: str = "match1_loop50m_ouro_halt_vs_loop50m_arloop"

# Audited INTERP #44 ouro_halt 2x-depth (R=8 -> R=16) drift reference constants (never double-counted)
INTERP44_OURO_HALT_50M_R16_DELTA_ELO: float = -66.99
INTERP44_OURO_HALT_50M_R16_SE: float = 39.42
INTERP44_OURO_HALT_1M_R16_DELTA_ELO: float = -55.68
INTERP44_OURO_HALT_1M_R16_SE: float = 43.94
INTERP44_OURO_HALT_MEAN_R16_DELTA_ELO: float = -61.33


# ---------------------------------------------------------------------------
# Pure statistical & monotonic depth helpers
# ---------------------------------------------------------------------------


def check_monotonic_depth_curve(
    points: Sequence[tuple[int, float, float]],
    *,
    regime: str = "loop_mup",
) -> dict[str, Any]:
    """Verify monotonic fixed-point depth stability across ordered ``(loops, bt_elo, score_rate)``.

    Parameters
    ----------
    points:
        Ordered sequence of ``(num_loops, bt_elo, score_rate)`` tuples in strictly
        increasing loop depth order (e.g. ``R=8, R=32, R=64``).
    regime:
        Model regime label for reporting.
    """
    if len(points) < 2:
        raise ValueError("check_monotonic_depth_curve requires at least 2 depth points")

    ordered = sorted(((int(r), float(e), float(s)) for r, e, s in points), key=lambda x: x[0])
    loops = [p[0] for p in ordered]
    elos = [p[1] for p in ordered]
    scores = [p[2] for p in ordered]

    if len(set(loops)) != len(loops):
        raise ValueError(f"Duplicate loop depths in points: {loops}")

    step_deltas_elo = [round(elos[i + 1] - elos[i], 2) for i in range(len(elos) - 1)]
    step_deltas_score = [round(scores[i + 1] - scores[i], 6) for i in range(len(scores) - 1)]

    strictly_monotonic_elo = all(d > 0.0 for d in step_deltas_elo)
    non_decreasing_elo = all(d >= 0.0 for d in step_deltas_elo)
    strictly_monotonic_score = all(d > 0.0 for d in step_deltas_score)
    non_decreasing_score = all(d >= 0.0 for d in step_deltas_score)

    base_loops = loops[0]
    max_loops = loops[-1]
    depth_multiple = round(max_loops / base_loops, 2) if base_loops > 0 else 0.0
    total_elo_gain = round(elos[-1] - elos[0], 2)
    total_score_gain = round(scores[-1] - scores[0], 6)

    return {
        "regime": str(regime),
        "loops": loops,
        "bt_elos": [round(e, 2) for e in elos],
        "score_rates": [round(s, 6) for s in scores],
        "depth_multiple_max_over_base": depth_multiple,
        "step_elo_deltas": step_deltas_elo,
        "step_score_rate_deltas": step_deltas_score,
        "total_elo_gain_max_minus_base": total_elo_gain,
        "total_score_rate_gain_max_minus_base": total_score_gain,
        "strictly_monotonic_elo": strictly_monotonic_elo,
        "non_decreasing_elo": non_decreasing_elo,
        "strictly_monotonic_score_rate": strictly_monotonic_score,
        "non_decreasing_score_rate": non_decreasing_score,
        "fixed_point_stable": bool(non_decreasing_elo and total_elo_gain >= 0.0),
    }


def compute_depth_stability_interaction(
    *,
    regime_a_name: str,
    regime_a_r_base_elo: float,
    regime_a_r_base_se: float,
    regime_a_r_extrap_elo: float,
    regime_a_r_extrap_se: float,
    regime_b_name: str,
    regime_b_r_base_elo: float,
    regime_b_r_base_se: float,
    regime_b_r_extrap_elo: float,
    regime_b_r_extrap_se: float,
    base_loops: int = 8,
    extrap_loops: int = 32,
) -> dict[str, Any]:
    """Compute exact depth-stability difference-in-differences interaction and Wald test.

    Tests ``H0: (Elo_A(R_extrap) - Elo_A(R_base)) - (Elo_B(R_extrap) - Elo_B(R_base)) = 0``
    using independent multi-anchor Bradley-Terry standard errors.
    """
    delta_a = compute_elo_contrast(
        elo_a=float(regime_a_r_extrap_elo),
        se_a=float(regime_a_r_extrap_se),
        elo_b=float(regime_a_r_base_elo),
        se_b=float(regime_a_r_base_se),
        label_a=f"{regime_a_name}_r{extrap_loops}",
        label_b=f"{regime_a_name}_r{base_loops}",
    )
    delta_b = compute_elo_contrast(
        elo_a=float(regime_b_r_extrap_elo),
        se_a=float(regime_b_r_extrap_se),
        elo_b=float(regime_b_r_base_elo),
        se_b=float(regime_b_r_base_se),
        label_a=f"{regime_b_name}_r{extrap_loops}",
        label_b=f"{regime_b_name}_r{base_loops}",
    )
    interaction = compute_elo_contrast(
        elo_a=float(delta_a["elo_delta_a_minus_b"]),
        se_a=float(delta_a["se_combined"]),
        elo_b=float(delta_b["elo_delta_a_minus_b"]),
        se_b=float(delta_b["se_combined"]),
        label_a=f"{regime_a_name}_delta_r{extrap_loops}_minus_r{base_loops}",
        label_b=f"{regime_b_name}_delta_r{extrap_loops}_minus_r{base_loops}",
    )
    return {
        "base_loops": int(base_loops),
        "extrap_loops": int(extrap_loops),
        "depth_multiple": round(float(extrap_loops) / float(base_loops), 2),
        "regime_a_delta": delta_a,
        "regime_b_delta": delta_b,
        "interaction_a_minus_b_elo": float(interaction["elo_delta_a_minus_b"]),
        "interaction_se": float(interaction["se_combined"]),
        "wald_z": float(interaction["wald_z"]),
        "wald_p_two_sided": float(interaction["wald_p_two_sided"]),
        "significant_p_lt_0_01": bool(float(interaction["wald_p_two_sided"]) < 0.01),
        "significant_p_lt_0_05": bool(float(interaction["wald_p_two_sided"]) < 0.05),
    }


def _extract_interp44_ouro_halt_r16_drift(
    interp44_summary_path: Path | None,
) -> dict[str, Any]:
    """Load audited INTERP #44 ``ouro_halt`` 2x-depth (``R=8 -> R=16``) drift baselines."""
    if interp44_summary_path is not None and interp44_summary_path.is_file():
        raw = json.loads(interp44_summary_path.read_text(encoding="utf-8"))
        ext = raw.get("r8_to_r16_extrapolation_2x2_400g", {})
        d50 = ext.get("extrapolation_delta_50m_r16_minus_r8", {})
        d1 = ext.get("extrapolation_delta_1m_r16_minus_r8", {})
        sv = ext.get("search_vs_latent_extrapolation", {})
        if d50 and d1 and sv:
            se_50 = float(d50["se_combined"])
            se_1 = float(d1["se_combined"])
            mean_se = round(0.5 * math.sqrt(se_50 * se_50 + se_1 * se_1), 2)
            return {
                "source": "interp44_summary.json",
                "already_in_ledger": True,
                "depth_transition": "R=8 -> R=16 (2x depth)",
                "ouro_halt_50m_r16_minus_r8_elo": float(d50["elo_delta_a_minus_b"]),
                "ouro_halt_50m_r16_minus_r8_se": se_50,
                "ouro_halt_1m_r16_minus_r8_elo": float(d1["elo_delta_a_minus_b"]),
                "ouro_halt_1m_r16_minus_r8_se": se_1,
                "ouro_halt_mean_r16_minus_r8_elo": float(sv["mean_r16_extrapolation_elo_delta"]),
                "ouro_halt_mean_r16_minus_r8_se": mean_se,
            }

    mean_se = round(
        0.5 * math.sqrt(INTERP44_OURO_HALT_50M_R16_SE**2 + INTERP44_OURO_HALT_1M_R16_SE**2),
        2,
    )
    return {
        "source": "interp44_audited_constants",
        "already_in_ledger": True,
        "depth_transition": "R=8 -> R=16 (2x depth)",
        "ouro_halt_50m_r16_minus_r8_elo": INTERP44_OURO_HALT_50M_R16_DELTA_ELO,
        "ouro_halt_50m_r16_minus_r8_se": INTERP44_OURO_HALT_50M_R16_SE,
        "ouro_halt_1m_r16_minus_r8_elo": INTERP44_OURO_HALT_1M_R16_DELTA_ELO,
        "ouro_halt_1m_r16_minus_r8_se": INTERP44_OURO_HALT_1M_R16_SE,
        "ouro_halt_mean_r16_minus_r8_elo": INTERP44_OURO_HALT_MEAN_R16_DELTA_ELO,
        "ouro_halt_mean_r16_minus_r8_se": mean_se,
    }


def _aggregate_ladder_forensics(
    ladders: Sequence[Mapping[str, Any]],
    *,
    expected_total_games: int,
) -> dict[str, Any]:
    """Aggregate Strict-FIDE forensic replay totals across multiple SF-17.1 ladders."""
    f_list = [dict(lad["forensic_totals"]) for lad in ladders]
    total_games = sum(int(f["total_pgn_games_replayed"]) for f in f_list)
    illegal = sum(int(f["illegal_moves"]) for f in f_list)
    twofold = sum(int(f["forced_twofold_draws"]) for f in f_list)
    hm99 = sum(int(f["forced_hm99_draws"]) for f in f_list)
    mismatches = sum(int(f["result_mismatches"]) for f in f_list)
    dup_slots = sum(int(f.get("duplicate_slot_violations", 0)) for f in f_list)
    unidentified = sum(int(f.get("unidentified_games", 0)) for f in f_list)
    all_passed = all(bool(f["passed"]) for f in f_list)
    return {
        "n_ladders": len(f_list),
        "total_pgn_games_replayed": total_games,
        "illegal_moves": illegal,
        "forced_twofold_draws": twofold,
        "forced_hm99_draws": hm99,
        "result_mismatches": mismatches,
        "duplicate_slot_violations": dup_slots,
        "unidentified_games": unidentified,
        "passed": bool(
            all_passed
            and total_games == int(expected_total_games)
            and illegal == 0
            and twofold == 0
            and hm99 == 0
            and mismatches == 0
            and dup_slots == 0
            and unidentified == 0
        ),
    }


# ---------------------------------------------------------------------------
# 1. 600-Game Fixed-Point Depth Stability (loop_mup 8x vs arloop 4x)
# ---------------------------------------------------------------------------


def analyze_loopmup_fixed_point_8x_depth_600g(
    *,
    loopmup_r8_r32_dir: Path,
    loopmup_r64_dir: Path,
    arloop_r8_r32_dir: Path,
    interp44_summary_path: Path | None = None,
    expected_games_per_ladder: int = 120,
    seed: int = 20261250,
) -> dict[str, Any]:
    """Forensically replay all 600 1M SF-17.1 PGNs and verify 8x-depth fixed-point stability.

    Replays:
    - ``loop_mup`` 1M ``R=8`` (120g) & ``R=32`` (120g) under ``loopmup_r8_r32_dir/{r8,r32}``
    - ``loop_mup`` 1M ``R=64`` (120g, 8x depth) under ``loopmup_r64_dir/r64``
    - ``arloop`` 1M ``R=8`` (120g) & ``R=32`` (120g) under ``arloop_r8_r32_dir/{r8,r32}``

    Computes exact multi-anchor BT Elos + 95% CIs, monotonic depth-curve check for ``loop_mup``,
    4x-depth stability interaction ``(loop_mup_delta - arloop_delta)`` with Wald z & p-value,
    and contrast against ``ouro_halt``'s ``-61.33`` Elo drift at 2x depth (INTERP #44).
    """
    l_mup_r8 = analyze_single_sf171_elo_ladder(
        loopmup_r8_r32_dir / "r8",
        ladder_id="loop_mup_1m_r8_n1",
        model_params=LOOP_1M_SCALED_PARAMS,
        expected_total_games=expected_games_per_ladder,
        seed=seed + 1,
    )
    l_mup_r32 = analyze_single_sf171_elo_ladder(
        loopmup_r8_r32_dir / "r32",
        ladder_id="loop_mup_1m_r32_n1",
        model_params=LOOP_1M_SCALED_PARAMS,
        expected_total_games=expected_games_per_ladder,
        seed=seed + 2,
    )
    l_mup_r64 = analyze_single_sf171_elo_ladder(
        loopmup_r64_dir / "r64",
        ladder_id="loop_mup_1m_r64_n1",
        model_params=LOOP_1M_SCALED_PARAMS,
        expected_total_games=expected_games_per_ladder,
        seed=seed + 3,
    )
    l_ar_r8 = analyze_single_sf171_elo_ladder(
        arloop_r8_r32_dir / "r8",
        ladder_id="arloop_1m_r8_n1",
        model_params=LOOP_1M_SCALED_PARAMS,
        expected_total_games=expected_games_per_ladder,
        seed=seed + 4,
    )
    l_ar_r32 = analyze_single_sf171_elo_ladder(
        arloop_r8_r32_dir / "r32",
        ladder_id="arloop_1m_r32_n1",
        model_params=LOOP_1M_SCALED_PARAMS,
        expected_total_games=expected_games_per_ladder,
        seed=seed + 5,
    )

    # Monotonic depth stability curve for loop_mup (R=8 -> R=32 -> R=64)
    loop_mup_depth_curve = check_monotonic_depth_curve(
        [
            (8, float(l_mup_r8["bt_elo"]), float(l_mup_r8["score_rate"])),
            (32, float(l_mup_r32["bt_elo"]), float(l_mup_r32["score_rate"])),
            (64, float(l_mup_r64["bt_elo"]), float(l_mup_r64["score_rate"])),
        ],
        regime="loop_mup",
    )

    # Exact 4x-depth stability interaction: (loop_mup R32-R8) - (arloop R32-R8)
    interaction_4x = compute_depth_stability_interaction(
        regime_a_name="loop_mup_1m",
        regime_a_r_base_elo=float(l_mup_r8["bt_elo"]),
        regime_a_r_base_se=float(l_mup_r8["bt_std_error"]),
        regime_a_r_extrap_elo=float(l_mup_r32["bt_elo"]),
        regime_a_r_extrap_se=float(l_mup_r32["bt_std_error"]),
        regime_b_name="arloop_1m",
        regime_b_r_base_elo=float(l_ar_r8["bt_elo"]),
        regime_b_r_base_se=float(l_ar_r8["bt_std_error"]),
        regime_b_r_extrap_elo=float(l_ar_r32["bt_elo"]),
        regime_b_r_extrap_se=float(l_ar_r32["bt_std_error"]),
        base_loops=8,
        extrap_loops=32,
    )

    # Additional contrasts
    loop_mup_r64_vs_r8 = compute_elo_contrast(
        elo_a=float(l_mup_r64["bt_elo"]),
        se_a=float(l_mup_r64["bt_std_error"]),
        elo_b=float(l_mup_r8["bt_elo"]),
        se_b=float(l_mup_r8["bt_std_error"]),
        label_a="loop_mup_1m_r64_n1",
        label_b="loop_mup_1m_r8_n1",
    )
    loop_mup_r64_vs_r32 = compute_elo_contrast(
        elo_a=float(l_mup_r64["bt_elo"]),
        se_a=float(l_mup_r64["bt_std_error"]),
        elo_b=float(l_mup_r32["bt_elo"]),
        se_b=float(l_mup_r32["bt_std_error"]),
        label_a="loop_mup_1m_r64_n1",
        label_b="loop_mup_1m_r32_n1",
    )
    loop_mup_vs_arloop_at_r8 = compute_elo_contrast(
        elo_a=float(l_mup_r8["bt_elo"]),
        se_a=float(l_mup_r8["bt_std_error"]),
        elo_b=float(l_ar_r8["bt_elo"]),
        se_b=float(l_ar_r8["bt_std_error"]),
        label_a="loop_mup_1m_r8_n1",
        label_b="arloop_1m_r8_n1",
    )
    loop_mup_vs_arloop_at_r32 = compute_elo_contrast(
        elo_a=float(l_mup_r32["bt_elo"]),
        se_a=float(l_mup_r32["bt_std_error"]),
        elo_b=float(l_ar_r32["bt_elo"]),
        se_b=float(l_ar_r32["bt_std_error"]),
        label_a="loop_mup_1m_r32_n1",
        label_b="arloop_1m_r32_n1",
    )

    # Per-anchor delta tables
    per_anchor_deltas = {
        "loop_mup_r32_minus_r8": _compute_per_anchor_deltas(
            l_mup_r32["per_anchor"], l_mup_r8["per_anchor"]
        ),
        "loop_mup_r64_minus_r8": _compute_per_anchor_deltas(
            l_mup_r64["per_anchor"], l_mup_r8["per_anchor"]
        ),
        "arloop_r32_minus_r8": _compute_per_anchor_deltas(
            l_ar_r32["per_anchor"], l_ar_r8["per_anchor"]
        ),
    }

    # Contrast against INTERP #44 ouro_halt 2x-depth (R=16) drift
    ouro_ref = _extract_interp44_ouro_halt_r16_drift(interp44_summary_path)
    loop_mup_8x_vs_ouro_2x_mean = compute_elo_contrast(
        elo_a=float(loop_mup_r64_vs_r8["elo_delta_a_minus_b"]),
        se_a=float(loop_mup_r64_vs_r8["se_combined"]),
        elo_b=float(ouro_ref["ouro_halt_mean_r16_minus_r8_elo"]),
        se_b=float(ouro_ref["ouro_halt_mean_r16_minus_r8_se"]),
        label_a="loop_mup_1m_delta_r64_minus_r8_8x",
        label_b="ouro_halt_mean_delta_r16_minus_r8_2x",
    )
    loop_mup_8x_vs_ouro_1m_2x = compute_elo_contrast(
        elo_a=float(loop_mup_r64_vs_r8["elo_delta_a_minus_b"]),
        se_a=float(loop_mup_r64_vs_r8["se_combined"]),
        elo_b=float(ouro_ref["ouro_halt_1m_r16_minus_r8_elo"]),
        se_b=float(ouro_ref["ouro_halt_1m_r16_minus_r8_se"]),
        label_a="loop_mup_1m_delta_r64_minus_r8_8x",
        label_b="ouro_halt_1m_delta_r16_minus_r8_2x",
    )

    contrast_vs_ouro_halt_2x = {
        "interp44_ouro_halt_reference": ouro_ref,
        "loop_mup_8x_delta_elo": float(loop_mup_r64_vs_r8["elo_delta_a_minus_b"]),
        "ouro_halt_2x_mean_delta_elo": float(ouro_ref["ouro_halt_mean_r16_minus_r8_elo"]),
        "ouro_halt_2x_1m_delta_elo": float(ouro_ref["ouro_halt_1m_r16_minus_r8_elo"]),
        "ouro_halt_2x_50m_delta_elo": float(ouro_ref["ouro_halt_50m_r16_minus_r8_elo"]),
        "loop_mup_8x_minus_ouro_2x_mean": loop_mup_8x_vs_ouro_2x_mean,
        "loop_mup_8x_minus_ouro_1m_2x": loop_mup_8x_vs_ouro_1m_2x,
        "loop_mup_8x_beats_ouro_2x": bool(
            float(loop_mup_r64_vs_r8["elo_delta_a_minus_b"]) > 0.0
            and float(ouro_ref["ouro_halt_mean_r16_minus_r8_elo"]) < 0.0
        ),
    }

    forensic_totals_600g = _aggregate_ladder_forensics(
        [l_mup_r8, l_mup_r32, l_mup_r64, l_ar_r8, l_ar_r32],
        expected_total_games=expected_games_per_ladder * 5,
    )
    forensic_totals_600g.update(
        {
            "loop_mup_r8_games": int(l_mup_r8["forensic_totals"]["total_pgn_games_replayed"]),
            "loop_mup_r32_games": int(l_mup_r32["forensic_totals"]["total_pgn_games_replayed"]),
            "loop_mup_r64_games": int(l_mup_r64["forensic_totals"]["total_pgn_games_replayed"]),
            "arloop_r8_games": int(l_ar_r8["forensic_totals"]["total_pgn_games_replayed"]),
            "arloop_r32_games": int(l_ar_r32["forensic_totals"]["total_pgn_games_replayed"]),
        }
    )

    return {
        "forensic_totals_600g": forensic_totals_600g,
        "loop_mup_1m_r8_120g": l_mup_r8,
        "loop_mup_1m_r32_120g": l_mup_r32,
        "loop_mup_1m_r64_120g": l_mup_r64,
        "arloop_1m_r8_120g": l_ar_r8,
        "arloop_1m_r32_120g": l_ar_r32,
        "loop_mup_monotonic_depth_curve": loop_mup_depth_curve,
        "depth_stability_interaction_4x": interaction_4x,
        "loop_mup_r64_minus_r8": loop_mup_r64_vs_r8,
        "loop_mup_r64_minus_r32": loop_mup_r64_vs_r32,
        "loop_mup_vs_arloop_at_r8": loop_mup_vs_arloop_at_r8,
        "loop_mup_vs_arloop_at_r32": loop_mup_vs_arloop_at_r32,
        "per_anchor_deltas": per_anchor_deltas,
        "contrast_vs_ouro_halt_2x_interp44": contrast_vs_ouro_halt_2x,
        "verdict": (
            "loop_mup_monotonic_fixed_point_8x_confirmed_vs_arloop_collapse"
            if (
                bool(loop_mup_depth_curve["strictly_monotonic_elo"])
                and float(interaction_4x["interaction_a_minus_b_elo"]) > 0.0
                and bool(interaction_4x["significant_p_lt_0_01"])
                and bool(forensic_totals_600g["passed"])
            )
            else "partial_or_inconclusive_depth_stability"
        ),
    }


# ---------------------------------------------------------------------------
# 2. 200-Game Shootout v2 50M Live Scale-Inversion H2H
# ---------------------------------------------------------------------------


def analyze_shootout_v2_50m_live_h2h_200g(
    h2h_dir: Path,
    *,
    match_id: str = SHOOTOUT_V2_50M_H2H_MATCH_ID,
    expected_games: int = EXPECTED_NEW_SHOOTOUT_50M_H2H_200G_GAMES,
    seed: int = 20261250,
) -> dict[str, Any]:
    """Forensically replay all 200 Shootout v2 50M Live H2H PGNs (``ouro_halt`` vs ``arloop``).

    Verifies Strict-FIDE compliance (``0`` violations), 100% PGN-JSONL alignment, exact 100W/100B
    color balance, and computes exact WDL, BT Elo + 95% CI, color split, opening-pair permutation
    p-values, pentanomial distribution, and SPRT(0, +50), confirming ``ouro_halt > arloop`` live.
    """
    m_payload = _load_single_match_payload(h2h_dir, match_id)
    actual_match_id = str(m_payload.get("match_id", match_id))

    match_analysis = analyze_single_phase24_match(
        m_payload,
        pgn_path=h2h_dir / f"{actual_match_id}.pgn",
        jsonl_path=h2h_dir / f"{actual_match_id}_plies.jsonl",
        expected_games=expected_games,
        seed=seed,
    )

    games_list = list(m_payload.get("games", []))
    color_split = compute_color_split(games_list)
    terminations = compute_termination_and_length_breakdown(games_list)
    forensic_totals = _aggregate_forensic_totals([match_analysis])

    recomputed = match_analysis["recomputed_stats"]
    headline = _format_pool_headline(
        recomputed,
        color_split=color_split,
        terminations=terminations,
        forensic_passed=bool(forensic_totals["passed"]),
        pgn_jsonl_aligned=bool(forensic_totals["all_pgn_jsonl_aligned"]),
    )

    # Pair index completeness check (0..expected_pairs-1)
    completed_pairs = sorted(int(i) for i in m_payload.get("completed_pair_indices", []))
    expected_pairs = expected_games // 2
    pair_indices_complete = completed_pairs == list(range(expected_pairs))

    elo_delta = float(recomputed["bt_elo_delta"]["elo"])
    white_score = float(color_split["white"]["score"])
    black_score = float(color_split["black"]["score"])
    white_games = int(color_split["white"]["games"])
    black_games = int(color_split["black"]["games"])
    positive_both_colors = bool(white_score > 0.5 * white_games and black_score > 0.5 * black_games)
    ouro_halt_leads_live = bool(elo_delta > 0.0 and float(recomputed["score_rate_p1"]) > 0.5)

    return {
        "match_id": actual_match_id,
        "player_a_id": str(match_analysis["player_a_id"]),
        "player_a_label": str(match_analysis["player_a_label"]),
        "player_b_id": str(match_analysis["player_b_id"]),
        "player_b_label": str(match_analysis["player_b_label"]),
        "total_loops": 8,
        "nodes_per_move": 1,
        "completed_pair_count": len(completed_pairs),
        "pair_indices_range": (
            [completed_pairs[0], completed_pairs[-1]] if completed_pairs else []
        ),
        "pair_indices_complete": pair_indices_complete,
        "elo_parity_abs_diff": float(match_analysis["elo_parity_abs_diff"]),
        "forensic_totals_200g": forensic_totals,
        "headline": headline,
        "color_split": color_split,
        "terminations": terminations,
        "reported_telemetry": dict(match_analysis.get("reported_telemetry", {})),
        "ply_telemetry": dict(match_analysis.get("ply_telemetry", {})),
        "scale_inversion_live_confirmation": {
            "ouro_halt_leads_live_50m": ouro_halt_leads_live,
            "positive_with_both_colors": positive_both_colors,
            "white_score": white_score,
            "black_score": black_score,
            "bt_elo_ouro_minus_arloop": elo_delta,
            "bt_ci_95": [
                float(recomputed["bt_elo_delta"]["ci_low"]),
                float(recomputed["bt_elo_delta"]["ci_high"]),
            ],
            "opening_pair_perm_p_one_sided_greater": float(
                recomputed["opening_pair_permutation"]["p_one_sided_greater"]
            ),
            "opening_pair_perm_p_two_sided": float(
                recomputed["opening_pair_permutation"]["p_two_sided"]
            ),
            "sprt_0_50_decision": str(recomputed["pentanomial_sprt_0_50"]["decision"]),
            "sprt_0_50_llr": float(recomputed["pentanomial_sprt_0_50"]["llr"]),
            "verdict": (
                "ouro_halt_beats_arloop_at_50m_live_both_colors"
                if (
                    ouro_halt_leads_live
                    and positive_both_colors
                    and bool(forensic_totals["passed"])
                )
                else "inconclusive_or_reversed_50m_live_h2h"
            ),
        },
        "full_match_analysis": match_analysis,
    }


# ---------------------------------------------------------------------------
# 3. Cumulative Strict-FIDE Ledger Verification (11,194 -> 11,994)
# ---------------------------------------------------------------------------


def build_strict_fide_ledger_verification_interp50(
    *,
    depth_stability_600g_forensic: Mapping[str, Any],
    shootout_50m_h2h_200g_forensic: Mapping[str, Any],
    prior_games: int = PRIOR_STRICT_FIDE_GAMES,
    prior_violations: int = PRIOR_STRICT_FIDE_VIOLATIONS,
) -> dict[str, Any]:
    """Verify cumulative Strict-FIDE ledger: 11,194 prior + 800 new = 11,994 games, 0 violations."""
    suites = [depth_stability_600g_forensic, shootout_50m_h2h_200g_forensic]
    new_600g = int(depth_stability_600g_forensic["total_pgn_games_replayed"])
    new_200g = int(shootout_50m_h2h_200g_forensic["total_pgn_games_replayed"])
    new_total = new_600g + new_200g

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
        "new_depth_stability_600g_games": new_600g,
        "new_loop_mup_r8_games": int(depth_stability_600g_forensic.get("loop_mup_r8_games", 0)),
        "new_loop_mup_r32_games": int(depth_stability_600g_forensic.get("loop_mup_r32_games", 0)),
        "new_loop_mup_r64_games": int(depth_stability_600g_forensic.get("loop_mup_r64_games", 0)),
        "new_arloop_r8_games": int(depth_stability_600g_forensic.get("arloop_r8_games", 0)),
        "new_arloop_r32_games": int(depth_stability_600g_forensic.get("arloop_r32_games", 0)),
        "new_shootout_50m_h2h_200g_games": new_200g,
        "new_interp50_total_games": new_total,
        "prior_baselines_not_double_counted": True,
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
            and new_total == EXPECTED_NEW_INTERP50_GAMES
            and new_600g == EXPECTED_NEW_DEPTH_STABILITY_600G_GAMES
            and new_200g == EXPECTED_NEW_SHOOTOUT_50M_H2H_200G_GAMES
            and cumulative_violations == 0
            and all_passed
        ),
    }


# ---------------------------------------------------------------------------
# 4. Compact Summary Builder (0 devbox paths, 0 NaN/Inf)
# ---------------------------------------------------------------------------


def build_compact_interp50_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact, self-contained summary JSON for INTERP #50 (0 devbox paths, 0 NaN/Inf)."""
    depth = report["loopmup_fixed_point_8x_depth_600g"]
    h2h = report["shootout_v2_50m_live_h2h_200g"]
    ledger = report["strict_fide_ledger"]

    return {
        "schema_version": "interp50_v1",
        "analysis": "INTERP #50",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "strict_fide_ledger": dict(ledger),
        "loopmup_fixed_point_8x_depth_600g": {
            "forensic_totals_600g": dict(depth["forensic_totals_600g"]),
            "loop_mup_1m_r8_120g": _compact_ladder_headline(depth["loop_mup_1m_r8_120g"]),
            "loop_mup_1m_r32_120g": _compact_ladder_headline(depth["loop_mup_1m_r32_120g"]),
            "loop_mup_1m_r64_120g": _compact_ladder_headline(depth["loop_mup_1m_r64_120g"]),
            "arloop_1m_r8_120g": _compact_ladder_headline(depth["arloop_1m_r8_120g"]),
            "arloop_1m_r32_120g": _compact_ladder_headline(depth["arloop_1m_r32_120g"]),
            "loop_mup_monotonic_depth_curve": dict(depth["loop_mup_monotonic_depth_curve"]),
            "depth_stability_interaction_4x": dict(depth["depth_stability_interaction_4x"]),
            "loop_mup_r64_minus_r8": dict(depth["loop_mup_r64_minus_r8"]),
            "loop_mup_r64_minus_r32": dict(depth["loop_mup_r64_minus_r32"]),
            "loop_mup_vs_arloop_at_r8": dict(depth["loop_mup_vs_arloop_at_r8"]),
            "loop_mup_vs_arloop_at_r32": dict(depth["loop_mup_vs_arloop_at_r32"]),
            "contrast_vs_ouro_halt_2x_interp44": dict(depth["contrast_vs_ouro_halt_2x_interp44"]),
            "verdict": str(depth["verdict"]),
        },
        "shootout_v2_50m_live_h2h_200g": {
            "match_id": str(h2h["match_id"]),
            "player_a_id": str(h2h["player_a_id"]),
            "player_b_id": str(h2h["player_b_id"]),
            "total_loops": int(h2h["total_loops"]),
            "nodes_per_move": int(h2h["nodes_per_move"]),
            "completed_pair_count": int(h2h["completed_pair_count"]),
            "pair_indices_range": list(h2h["pair_indices_range"]),
            "pair_indices_complete": bool(h2h["pair_indices_complete"]),
            "elo_parity_abs_diff": float(h2h["elo_parity_abs_diff"]),
            "forensic_totals_200g": dict(h2h["forensic_totals_200g"]),
            "headline": dict(h2h["headline"]),
            "color_split": dict(h2h["color_split"]),
            "scale_inversion_live_confirmation": dict(h2h["scale_inversion_live_confirmation"]),
        },
        "wall_sec": float(report.get("wall_sec", 0.0)),
    }
