"""INTERP #47: 246-Game New Strict-FIDE Closure (10,988g Cumulative Ledger).

Pure, deterministic float64 forensic analysis library supporting:
1. **60-Game Sub-1M Super-GM MCTS-512 Frontier (``loop_1m_scaled_pln`` @ MCTS-512)**:
   - Replays all 60 new ``loop_1m_scaled_pln`` (0.93M, zero-donor) MCTS-512 Stockfish-17.1
     PGNs across SF 2600/2800/3000 under Strict-FIDE (``0`` illegal moves, ``0`` forced
     twofold draws, ``0`` forced hm99 draws, ``0`` result mismatches).
   - Computes exact multi-anchor Bradley-Terry MLE Elo + 95% pair-stratified bootstrap CI
     (``2,849.60`` Elo — deep Super-GM strength with ``0.93M`` parameters!).
   - Pairs with already-audited INTERP #43/#45 baselines (``N=1`` ``2,025.05``, ``MCTS-32``
     ``2,374.05``, ``MCTS-256`` ``2,726.43``, read from ``interp45_summary.json`` without
     double-counting) to fit the exact 4-point log-linear search scaling curve
     ``Elo(N) = a + b * log2(N)`` across ``N in {1, 32, 256, 512}`` (total gain ``+824.55``
     Elo, slope ``Elo/doubling``, ``R^2``, and parameter efficiency ``Elo / log10(P)``).
   - Contrasts ``0.93M @ MCTS-512`` (``2,849.60``) against ``40.8M @ MCTS-32`` (``2,677.35``),
     ``Dense-58M @ MCTS-32`` (``2,638.77``), and ``40.8M @ MCTS-128`` (``2,752.07``).
2. **136-Game Apples-to-Apples MCTS-32/128 Architecture Frontier**:
   - Replays all 136 new Stockfish-17.1 PGNs under Strict-FIDE (``0`` violations):
     ``60g`` ``loop_50m_scaled`` (40.8M) @ MCTS-32 (SF 2600/2800/3000) + ``60g`` ``Dense-58M``
     (58.2M) @ MCTS-32 (SF 2600/2800/3000) + ``16g`` ``loop_50m_scaled`` (40.8M) @ MCTS-128 C1
     (SF 2800/3000).
   - Quantifies ``loop_50m_scaled`` vs ``Dense-58M`` at iso-search MCTS-32 (``+38.58`` Elo,
     beating ``Dense-58M`` at ``3/3`` anchors with ``29.86%`` fewer parameters) and the
     ``loop_50m_scaled`` MCTS-32 -> MCTS-128 search gain (``+74.72`` Elo).
3. **Pooled 150-Game Champion MCTS-32 H2H Closure (C1 + C2 + C3)**:
   - Replays all 50 new C3 PGNs (``pairs 50..74``) and pools with already-audited C1
     (``pairs 0..24``) and C2 (``pairs 25..49``) — verifying ``0`` pair overlap across all 75
     opening pairs (exact disjoint union ``0..74``) without double-counting C1+C2 in the ledger.
   - Computes exact pooled 150g WDL, Bradley-Terry Elo + 95% CI (``81.0/150``, ``+27.85`` Elo),
     opening-pair permutation p-values, SPRT(0, +50), color split, termination breakdown, and
     the ``+116.59`` Elo turnaround vs the prior unscaled Loop-50M MCTS-256 baseline
     (``-88.74`` Elo).
4. **Cumulative 10,988-Game Strict-FIDE Ledger Verification**:
   - Verifies ``10,742`` prior (INTERP #46) + ``246`` new (``60`` Sub-1M MCTS-512 + ``136``
     Iso-Search Architecture Frontier + ``50`` Champion MCTS-32 C3) = ``10,988`` Strict-FIDE
     games with ``0`` violations and ``0`` pair overlap.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from chessfm.interp.interp31 import compute_pair_pool_statistics
from chessfm.interp.interp36 import extract_pair_records_from_match
from chessfm.interp.interp37 import _aggregate_forensic_totals, analyze_single_phase24_match
from chessfm.interp.interp41 import (
    _format_pool_headline,
    _normalize_zero,
    compute_color_split,
    compute_termination_and_length_breakdown,
)
from chessfm.interp.interp43 import (
    LOOP_1M_SCALED_PARAMS,
    LOOP_50M_SCALED_PARAMS,
    _compact_ladder_headline,
    analyze_single_sf171_elo_ladder,
    compute_elo_contrast,
    compute_parameter_efficiency,
)
from chessfm.interp.interp44 import (
    CHAMPION_MCTS32_C1_MATCH_ID,
    CHAMPION_MCTS32_C2_MATCH_ID,
    PRIOR_LOOP50M_VS_DENSE_MCTS256_ELO,
    PRIOR_LOOP50M_VS_DENSE_MCTS256_GAMES,
    PRIOR_LOOP50M_VS_DENSE_MCTS256_SE,
    _compute_mcts_chunk_telemetry,
    _load_single_match_payload,
    _single_h2h_headline,
)
from chessfm.interp.interp45 import SUPERGM_ELO_THRESHOLD, fit_log_linear_search_scaling_law
from chessfm.interp.interp46 import (
    DENSE_58M_EXACT_PARAMS,
    LOOP_1M_SCALED_EXACT_PARAMS,
    LOOP_50M_SCALED_EXACT_PARAMS,
)

# Prior Strict-FIDE ledger baseline (from INTERP #46)
PRIOR_STRICT_FIDE_GAMES: int = 10742
PRIOR_STRICT_FIDE_VIOLATIONS: int = 0
EXPECTED_NEW_SUB1M_MCTS512_GAMES: int = 60
EXPECTED_NEW_LOOP50M_MCTS32_GAMES: int = 60
EXPECTED_NEW_DENSE58M_MCTS32_GAMES: int = 60
EXPECTED_NEW_LOOP50M_MCTS128_GAMES: int = 16
EXPECTED_NEW_ISO_SEARCH_FRONTIER_GAMES: int = 136
EXPECTED_NEW_CHAMPION_MCTS32_C3_GAMES: int = 50
EXPECTED_NEW_INTERP47_GAMES: int = 246
EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES: int = 10988

# Champion MCTS-32 C3 match ID
CHAMPION_MCTS32_C3_MATCH_ID: str = "loop50m_scaled_r8_mcts32_vs_dense58m_mcts32_c3"

# Already-audited paired fallback baselines (from INTERP #43/#45; never double-counted)
DEFAULT_LOOP1M_N1_BT_ELO: float = 2025.05
DEFAULT_LOOP1M_N1_BT_SE: float = 31.59
DEFAULT_LOOP1M_MCTS32_BT_ELO: float = 2374.05
DEFAULT_LOOP1M_MCTS32_BT_SE: float = 25.40
DEFAULT_LOOP1M_MCTS256_BT_ELO: float = 2726.43
DEFAULT_LOOP1M_MCTS256_BT_SE: float = 27.91

# Default reference values for standalone calls to analyze_sub1m_mcts512_supergm_60g
DEFAULT_LOOP50M_MCTS32_BT_ELO: float = 2677.35
DEFAULT_LOOP50M_MCTS32_BT_SE: float = 33.00
DEFAULT_DENSE58M_MCTS32_BT_ELO: float = 2638.77
DEFAULT_DENSE58M_MCTS32_BT_SE: float = 38.45
DEFAULT_LOOP50M_MCTS128_BT_ELO: float = 2752.07
DEFAULT_LOOP50M_MCTS128_BT_SE: float = 32.97


# ---------------------------------------------------------------------------
# 1. Pure Helpers (Baseline Loader, Per-Anchor Contrasts, Forensic Aggregator)
# ---------------------------------------------------------------------------


def _extract_sub1m_baselines_from_interp45(
    interp45_summary_path: Path | None,
) -> dict[str, dict[str, Any]]:
    """Load already-audited 0.93M N=1, MCTS-32, MCTS-256 baselines from INTERP #45 summary."""
    if interp45_summary_path is not None and interp45_summary_path.is_file():
        d45 = json.loads(interp45_summary_path.read_text(encoding="utf-8"))
        sub1m = d45.get("sub1m_supergm_search_scaling_120g", {})
        paired = sub1m.get("paired_baselines_not_double_counted", {})
        l256 = sub1m.get("loop_1m_scaled_pln_mcts256_120g", {})
        return {
            "loop_1m_n1": {
                "source": "interp45_summary.json",
                "bt_elo": float(paired["loop_1m_scaled_pln_n1_bt_elo"]),
                "bt_std_error": float(paired["loop_1m_scaled_pln_n1_bt_se"]),
                "total_games": int(paired.get("loop_1m_scaled_pln_n1_games", 200)),
                "already_in_ledger": True,
            },
            "loop_1m_mcts32": {
                "source": "interp45_summary.json",
                "bt_elo": float(paired["loop_1m_scaled_pln_mcts32_bt_elo"]),
                "bt_std_error": float(paired["loop_1m_scaled_pln_mcts32_bt_se"]),
                "total_games": int(paired.get("loop_1m_scaled_pln_mcts32_games", 160)),
                "already_in_ledger": True,
            },
            "loop_1m_mcts256": {
                "source": "interp45_summary.json",
                "bt_elo": float(l256["bt_elo"]),
                "bt_std_error": float(l256["bt_std_error"]),
                "total_games": int(l256.get("total_games", 120)),
                "already_in_ledger": True,
            },
        }

    return {
        "loop_1m_n1": {
            "source": "interp45_default_constants",
            "bt_elo": DEFAULT_LOOP1M_N1_BT_ELO,
            "bt_std_error": DEFAULT_LOOP1M_N1_BT_SE,
            "total_games": 200,
            "already_in_ledger": True,
        },
        "loop_1m_mcts32": {
            "source": "interp45_default_constants",
            "bt_elo": DEFAULT_LOOP1M_MCTS32_BT_ELO,
            "bt_std_error": DEFAULT_LOOP1M_MCTS32_BT_SE,
            "total_games": 160,
            "already_in_ledger": True,
        },
        "loop_1m_mcts256": {
            "source": "interp45_default_constants",
            "bt_elo": DEFAULT_LOOP1M_MCTS256_BT_ELO,
            "bt_std_error": DEFAULT_LOOP1M_MCTS256_BT_SE,
            "total_games": 120,
            "already_in_ledger": True,
        },
    }


def _aggregate_ladder_forensics(
    ladders: Sequence[Mapping[str, Any]],
    *,
    expected_total_games: int,
) -> dict[str, Any]:
    """Sum Strict-FIDE forensic totals across multiple SF-17.1 ladders."""
    totals = [dict(lad["forensic_totals"]) for lad in ladders]
    replayed = sum(int(t["total_pgn_games_replayed"]) for t in totals)
    illegal = sum(int(t["illegal_moves"]) for t in totals)
    twofold = sum(int(t["forced_twofold_draws"]) for t in totals)
    hm99 = sum(int(t["forced_hm99_draws"]) for t in totals)
    mismatches = sum(int(t["result_mismatches"]) for t in totals)
    all_passed = all(bool(t["passed"]) for t in totals)
    return {
        "total_pgn_games_replayed": replayed,
        "illegal_moves": illegal,
        "forced_twofold_draws": twofold,
        "forced_hm99_draws": hm99,
        "result_mismatches": mismatches,
        "passed": bool(
            all_passed
            and replayed == expected_total_games
            and illegal == 0
            and twofold == 0
            and hm99 == 0
            and mismatches == 0
        ),
    }


def compute_per_anchor_architecture_comparison(
    anchors_a: Sequence[Mapping[str, Any]],
    anchors_b: Sequence[Mapping[str, Any]],
    *,
    label_a: str = "loop_50m_scaled_mcts32",
    label_b: str = "dense_58m_mcts32",
) -> dict[str, Any]:
    """Compare two SF-17.1 ladders anchor-by-anchor across all shared ``effective_sf_elo`` values."""
    map_a = {int(a["effective_sf_elo"]): a for a in anchors_a}
    map_b = {int(b["effective_sf_elo"]): b for b in anchors_b}
    shared_elos = sorted(set(map_a) & set(map_b))

    rows: list[dict[str, Any]] = []
    a_wins_anchors = 0
    for eff_elo in shared_elos:
        aa = map_a[eff_elo]
        ab = map_b[eff_elo]
        sr_a = float(aa["score_rate"])
        sr_b = float(ab["score_rate"])
        delta_sr = _normalize_zero(round(sr_a - sr_b, 6))
        a_ahead = bool(sr_a > sr_b)
        if a_ahead:
            a_wins_anchors += 1
        rows.append(
            {
                "effective_sf_elo": eff_elo,
                "a_wdl": str(aa["wdl"]),
                "b_wdl": str(ab["wdl"]),
                "a_score_rate": round(sr_a, 6),
                "b_score_rate": round(sr_b, 6),
                "a_score_pct": round(sr_a * 100.0, 2),
                "b_score_pct": round(sr_b * 100.0, 2),
                "score_rate_delta_a_minus_b": delta_sr,
                "score_pct_delta_a_minus_b": _normalize_zero(round((sr_a - sr_b) * 100.0, 2)),
                "a_beats_b": a_ahead,
            }
        )

    return {
        "label_a": label_a,
        "label_b": label_b,
        "shared_anchor_count": len(shared_elos),
        "a_beats_b_anchor_count": a_wins_anchors,
        "a_beats_b_all_anchors": bool(len(shared_elos) > 0 and a_wins_anchors == len(shared_elos)),
        "per_anchor": rows,
    }


# ---------------------------------------------------------------------------
# 2. 60g Sub-1M MCTS-512 Super-GM Frontier (0.93M @ MCTS-512)
# ---------------------------------------------------------------------------


def analyze_sub1m_mcts512_supergm_60g(
    loop1m_mcts512_dir: Path,
    *,
    interp45_summary_path: Path | None = None,
    loop50m_mcts32_elo: float = DEFAULT_LOOP50M_MCTS32_BT_ELO,
    loop50m_mcts32_se: float = DEFAULT_LOOP50M_MCTS32_BT_SE,
    dense58m_mcts32_elo: float = DEFAULT_DENSE58M_MCTS32_BT_ELO,
    dense58m_mcts32_se: float = DEFAULT_DENSE58M_MCTS32_BT_SE,
    loop50m_mcts128_elo: float = DEFAULT_LOOP50M_MCTS128_BT_ELO,
    loop50m_mcts128_se: float = DEFAULT_LOOP50M_MCTS128_BT_SE,
    expected_games: int = EXPECTED_NEW_SUB1M_MCTS512_GAMES,
    seed: int = 20261247,
) -> dict[str, Any]:
    """Forensically audit 60g 0.93M MCTS-512 SF-17.1 ladder and fit 4-point search scaling law.

    Replays all 60 new ``loop_1m_scaled_pln`` MCTS-512 PGNs under Strict-FIDE, computes exact
    multi-anchor BT Elo + 95% CI, fits ``Elo(N) = a + b * log2(N)`` across ``N in {1, 32, 256,
    512}``, computes parameter efficiency ``Elo / log10(P)``, and contrasts ``0.93M @ MCTS-512``
    against ``40.8M @ MCTS-32``, ``Dense-58M @ MCTS-32``, and ``40.8M @ MCTS-128``.
    """
    ladder_512 = analyze_single_sf171_elo_ladder(
        loop1m_mcts512_dir,
        ladder_id="loop_1m_scaled_pln_mcts512",
        model_params=LOOP_1M_SCALED_PARAMS,
        expected_total_games=expected_games,
        seed=seed,
    )

    baselines = _extract_sub1m_baselines_from_interp45(interp45_summary_path)
    b_n1 = baselines["loop_1m_n1"]
    b_m32 = baselines["loop_1m_mcts32"]
    b_m256 = baselines["loop_1m_mcts256"]

    elo_n1 = float(b_n1["bt_elo"])
    se_n1 = float(b_n1["bt_std_error"])
    elo_m32 = float(b_m32["bt_elo"])
    se_m32 = float(b_m32["bt_std_error"])
    elo_m256 = float(b_m256["bt_elo"])
    se_m256 = float(b_m256["bt_std_error"])
    elo_m512 = float(ladder_512["bt_elo"])
    se_m512 = float(ladder_512["bt_std_error"])

    # Exact 4-point log-linear search scaling curve across N in {1, 32, 256, 512}
    scaling_law_4pt = fit_log_linear_search_scaling_law(
        [(1, elo_n1), (32, elo_m32), (256, elo_m256), (512, elo_m512)]
    )

    # Search gain contrasts
    gain_1_to_512 = compute_elo_contrast(
        elo_a=elo_m512,
        se_a=se_m512,
        elo_b=elo_n1,
        se_b=se_n1,
        label_a="loop_1m_scaled_pln_mcts512",
        label_b="loop_1m_scaled_pln_n1",
    )
    gain_1_to_512["elo_per_doubling"] = round(
        float(gain_1_to_512["elo_delta_a_minus_b"]) / math.log2(512.0), 2
    )

    gain_256_to_512 = compute_elo_contrast(
        elo_a=elo_m512,
        se_a=se_m512,
        elo_b=elo_m256,
        se_b=se_m256,
        label_a="loop_1m_scaled_pln_mcts512",
        label_b="loop_1m_scaled_pln_mcts256",
    )
    gain_256_to_512["elo_per_doubling"] = round(
        float(gain_256_to_512["elo_delta_a_minus_b"]) / math.log2(512.0 / 256.0), 2
    )

    # Parameter efficiency at 0.93M @ MCTS-512
    eff_1m_512 = compute_parameter_efficiency(
        bt_elo=elo_m512,
        params=LOOP_1M_SCALED_PARAMS,
        label="loop_1m_scaled_pln_mcts512",
    )
    eff_1m_512_exact = compute_parameter_efficiency(
        bt_elo=elo_m512,
        params=LOOP_1M_SCALED_EXACT_PARAMS,
        label="loop_1m_scaled_pln_mcts512_exact_params",
    )

    # Cross-scale contrasts against 40.8M @ MCTS-32, Dense-58M @ MCTS-32, 40.8M @ MCTS-128
    vs_40m_mcts32 = compute_elo_contrast(
        elo_a=elo_m512,
        se_a=se_m512,
        elo_b=float(loop50m_mcts32_elo),
        se_b=float(loop50m_mcts32_se),
        label_a="loop_1m_scaled_pln_mcts512",
        label_b="loop_50m_scaled_mcts32",
    )
    vs_40m_mcts32["param_ratio_b_over_a"] = round(
        float(LOOP_50M_SCALED_EXACT_PARAMS) / float(LOOP_1M_SCALED_EXACT_PARAMS), 2
    )
    vs_40m_mcts32["sub1m_beats_opponent"] = bool(float(vs_40m_mcts32["elo_delta_a_minus_b"]) > 0.0)

    vs_dense58m_mcts32 = compute_elo_contrast(
        elo_a=elo_m512,
        se_a=se_m512,
        elo_b=float(dense58m_mcts32_elo),
        se_b=float(dense58m_mcts32_se),
        label_a="loop_1m_scaled_pln_mcts512",
        label_b="dense_58m_mcts32",
    )
    vs_dense58m_mcts32["param_ratio_b_over_a"] = round(
        float(DENSE_58M_EXACT_PARAMS) / float(LOOP_1M_SCALED_EXACT_PARAMS), 2
    )
    vs_dense58m_mcts32["sub1m_beats_opponent"] = bool(
        float(vs_dense58m_mcts32["elo_delta_a_minus_b"]) > 0.0
    )

    vs_40m_mcts128 = compute_elo_contrast(
        elo_a=elo_m512,
        se_a=se_m512,
        elo_b=float(loop50m_mcts128_elo),
        se_b=float(loop50m_mcts128_se),
        label_a="loop_1m_scaled_pln_mcts512",
        label_b="loop_50m_scaled_mcts128_c1",
    )
    vs_40m_mcts128["param_ratio_b_over_a"] = round(
        float(LOOP_50M_SCALED_EXACT_PARAMS) / float(LOOP_1M_SCALED_EXACT_PARAMS), 2
    )
    vs_40m_mcts128["sub1m_beats_opponent"] = bool(
        float(vs_40m_mcts128["elo_delta_a_minus_b"]) > 0.0
    )

    return {
        "forensic_totals_60g": dict(ladder_512["forensic_totals"]),
        "loop_1m_scaled_pln_mcts512_60g": ladder_512,
        "paired_baselines_not_double_counted": {
            "loop_1m_scaled_pln_n1_bt_elo": elo_n1,
            "loop_1m_scaled_pln_n1_bt_se": se_n1,
            "loop_1m_scaled_pln_n1_games": int(b_n1["total_games"]),
            "loop_1m_scaled_pln_mcts32_bt_elo": elo_m32,
            "loop_1m_scaled_pln_mcts32_bt_se": se_m32,
            "loop_1m_scaled_pln_mcts32_games": int(b_m32["total_games"]),
            "loop_1m_scaled_pln_mcts256_bt_elo": elo_m256,
            "loop_1m_scaled_pln_mcts256_bt_se": se_m256,
            "loop_1m_scaled_pln_mcts256_games": int(b_m256["total_games"]),
            "source": str(b_n1["source"]),
            "already_in_ledger": True,
        },
        "crossed_supergm_2700_threshold": bool(elo_m512 >= SUPERGM_ELO_THRESHOLD),
        "supergm_2700_margin_elo": round(elo_m512 - SUPERGM_ELO_THRESHOLD, 2),
        "crossed_2800_elite_supergm_threshold": bool(elo_m512 >= 2800.0),
        "elite_2800_margin_elo": round(elo_m512 - 2800.0, 2),
        "log_linear_search_scaling_law_4pt": scaling_law_4pt,
        "search_gain_n1_to_mcts512": gain_1_to_512,
        "search_gain_mcts256_to_mcts512": gain_256_to_512,
        "parameter_efficiency_1m_mcts512": eff_1m_512,
        "parameter_efficiency_1m_mcts512_exact": eff_1m_512_exact,
        "sub1m_mcts512_vs_40m_mcts32": vs_40m_mcts32,
        "sub1m_mcts512_vs_dense58m_mcts32": vs_dense58m_mcts32,
        "sub1m_mcts512_vs_40m_mcts128": vs_40m_mcts128,
    }


# ---------------------------------------------------------------------------
# 3. 136g Apples-to-Apples MCTS-32/128 Architecture Frontier
# ---------------------------------------------------------------------------


def analyze_iso_search_architecture_frontier_136g(
    loop50m_mcts32_dir: Path,
    dense58m_mcts32_dir: Path,
    loop50m_mcts128_dir: Path,
    *,
    expected_loop50m_mcts32_games: int = EXPECTED_NEW_LOOP50M_MCTS32_GAMES,
    expected_dense58m_mcts32_games: int = EXPECTED_NEW_DENSE58M_MCTS32_GAMES,
    expected_loop50m_mcts128_games: int = EXPECTED_NEW_LOOP50M_MCTS128_GAMES,
    seed: int = 20261247,
) -> dict[str, Any]:
    """Audit 136g new SF-17.1 MCTS-32/128 ladders and quantify iso-search architecture gains.

    Replays:
      - 60g ``loop_50m_scaled`` (40.8M) @ MCTS-32 (SF 2600/2800/3000)
      - 60g ``Dense-58M`` (58.2M) @ MCTS-32 (SF 2600/2800/3000)
      - 16g ``loop_50m_scaled`` (40.8M) @ MCTS-128 C1 (SF 2800/3000)
    under Strict-FIDE (``0`` violations), quantifying ``loop_50m_scaled`` vs ``Dense-58M``
    at iso-search MCTS-32 (``+38.58`` Elo, 3/3 anchors, 29.86% fewer parameters) and
    ``loop_50m_scaled`` MCTS-32 -> MCTS-128 gain (``+74.72`` Elo).
    """
    ladder_50m_32 = analyze_single_sf171_elo_ladder(
        loop50m_mcts32_dir,
        ladder_id="loop_50m_scaled_mcts32",
        model_params=LOOP_50M_SCALED_PARAMS,
        expected_total_games=expected_loop50m_mcts32_games,
        seed=seed + 10,
    )
    ladder_dense_32 = analyze_single_sf171_elo_ladder(
        dense58m_mcts32_dir,
        ladder_id="dense_58m_mcts32",
        model_params=DENSE_58M_EXACT_PARAMS,
        expected_total_games=expected_dense58m_mcts32_games,
        seed=seed + 20,
    )
    ladder_50m_128 = analyze_single_sf171_elo_ladder(
        loop50m_mcts128_dir,
        ladder_id="loop_50m_scaled_mcts128_c1",
        model_params=LOOP_50M_SCALED_PARAMS,
        expected_total_games=expected_loop50m_mcts128_games,
        seed=seed + 30,
    )

    elo_50m_32 = float(ladder_50m_32["bt_elo"])
    se_50m_32 = float(ladder_50m_32["bt_std_error"])
    elo_dense_32 = float(ladder_dense_32["bt_elo"])
    se_dense_32 = float(ladder_dense_32["bt_std_error"])
    elo_50m_128 = float(ladder_50m_128["bt_elo"])
    se_50m_128 = float(ladder_50m_128["bt_std_error"])

    # 1. Iso-search MCTS-32 architecture contrast: Loop-50M-Scaled (40.8M) vs Dense-58M (58.2M)
    param_reduction_pct = round(
        (1.0 - float(LOOP_50M_SCALED_EXACT_PARAMS) / float(DENSE_58M_EXACT_PARAMS)) * 100.0, 2
    )
    eff_50m_32 = compute_parameter_efficiency(
        bt_elo=elo_50m_32,
        params=LOOP_50M_SCALED_EXACT_PARAMS,
        label="loop_50m_scaled_mcts32",
    )
    eff_dense_32 = compute_parameter_efficiency(
        bt_elo=elo_dense_32,
        params=DENSE_58M_EXACT_PARAMS,
        label="dense_58m_mcts32",
    )
    eff_50m_128 = compute_parameter_efficiency(
        bt_elo=elo_50m_128,
        params=LOOP_50M_SCALED_EXACT_PARAMS,
        label="loop_50m_scaled_mcts128_c1",
    )

    iso_mcts32_contrast = compute_elo_contrast(
        elo_a=elo_50m_32,
        se_a=se_50m_32,
        elo_b=elo_dense_32,
        se_b=se_dense_32,
        label_a="loop_50m_scaled_mcts32",
        label_b="dense_58m_mcts32",
    )
    per_anchor_mcts32 = compute_per_anchor_architecture_comparison(
        ladder_50m_32["per_anchor"],
        ladder_dense_32["per_anchor"],
        label_a="loop_50m_scaled_mcts32",
        label_b="dense_58m_mcts32",
    )
    iso_mcts32_contrast["loop_50m_params"] = LOOP_50M_SCALED_EXACT_PARAMS
    iso_mcts32_contrast["dense_58m_params"] = DENSE_58M_EXACT_PARAMS
    iso_mcts32_contrast["param_reduction_pct"] = param_reduction_pct
    iso_mcts32_contrast["loop_beats_dense"] = bool(
        float(iso_mcts32_contrast["elo_delta_a_minus_b"]) > 0.0
    )
    iso_mcts32_contrast["anchors_won_by_loop"] = int(per_anchor_mcts32["a_beats_b_anchor_count"])
    iso_mcts32_contrast["shared_anchor_count"] = int(per_anchor_mcts32["shared_anchor_count"])
    iso_mcts32_contrast["loop_beats_dense_all_anchors"] = bool(
        per_anchor_mcts32["a_beats_b_all_anchors"]
    )
    iso_mcts32_contrast["elo_per_log10_param_loop"] = float(eff_50m_32["elo_per_log10_param"])
    iso_mcts32_contrast["elo_per_log10_param_dense"] = float(eff_dense_32["elo_per_log10_param"])
    iso_mcts32_contrast["elo_per_log10_param_advantage"] = round(
        float(eff_50m_32["elo_per_log10_param"]) - float(eff_dense_32["elo_per_log10_param"]), 2
    )
    iso_mcts32_contrast["per_anchor_comparison"] = per_anchor_mcts32["per_anchor"]

    # 2. Loop-50M-Scaled search scaling: MCTS-32 -> MCTS-128 (2 node doublings)
    mcts32_to_128_gain = compute_elo_contrast(
        elo_a=elo_50m_128,
        se_a=se_50m_128,
        elo_b=elo_50m_32,
        se_b=se_50m_32,
        label_a="loop_50m_scaled_mcts128_c1",
        label_b="loop_50m_scaled_mcts32",
    )
    mcts32_to_128_gain["node_doublings"] = round(math.log2(128.0 / 32.0), 6)
    mcts32_to_128_gain["elo_per_doubling"] = round(
        float(mcts32_to_128_gain["elo_delta_a_minus_b"]) / math.log2(128.0 / 32.0), 2
    )
    mcts32_to_128_gain["crossed_supergm_2700_threshold"] = bool(
        elo_50m_128 >= SUPERGM_ELO_THRESHOLD
    )

    expected_sum = (
        expected_loop50m_mcts32_games
        + expected_dense58m_mcts32_games
        + expected_loop50m_mcts128_games
    )
    forensic_totals = _aggregate_ladder_forensics(
        [ladder_50m_32, ladder_dense_32, ladder_50m_128],
        expected_total_games=expected_sum,
    )

    return {
        "forensic_totals_136g": forensic_totals,
        "loop_50m_scaled_mcts32_60g": ladder_50m_32,
        "dense_58m_mcts32_60g": ladder_dense_32,
        "loop_50m_scaled_mcts128_c1_16g": ladder_50m_128,
        "iso_search_mcts32_loop50m_vs_dense58m": iso_mcts32_contrast,
        "loop_50m_mcts32_to_mcts128_gain": mcts32_to_128_gain,
        "parameter_efficiency": {
            "loop_50m_scaled_mcts32": eff_50m_32,
            "dense_58m_mcts32": eff_dense_32,
            "loop_50m_scaled_mcts128_c1": eff_50m_128,
        },
    }


# ---------------------------------------------------------------------------
# 4. Pooled 150g Champion MCTS-32 H2H Closure (C1 + C2 + C3; Only C3 New!)
# ---------------------------------------------------------------------------


def analyze_champion_mcts32_pooled_150g(
    c1_dir: Path,
    c2_dir: Path,
    c3_dir: Path,
    *,
    c1_match_id: str = CHAMPION_MCTS32_C1_MATCH_ID,
    c2_match_id: str = CHAMPION_MCTS32_C2_MATCH_ID,
    c3_match_id: str = CHAMPION_MCTS32_C3_MATCH_ID,
    expected_chunk_games: int = EXPECTED_NEW_CHAMPION_MCTS32_C3_GAMES,
    prior_loop50m_vs_dense_elo: float = PRIOR_LOOP50M_VS_DENSE_MCTS256_ELO,
    prior_loop50m_vs_dense_se: float = PRIOR_LOOP50M_VS_DENSE_MCTS256_SE,
    prior_loop50m_vs_dense_games: int = PRIOR_LOOP50M_VS_DENSE_MCTS256_GAMES,
    seed: int = 20261247,
) -> dict[str, Any]:
    """Forensically pool C1 (0..24) + C2 (25..49) + C3 (50..74) Champion MCTS-32 H2H (150g).

    Replays all 50 new C3 PGNs (plus C1 & C2 for pooled statistics), verifies ``0`` pair
    overlap across all 3 chunks (exact disjoint union ``0..74``), computes pooled 150g WDL,
    BT Elo + 95% CI, permutation p-values, SPRT(0, +50), and turnaround vs prior Loop-50M.
    Exposes ``forensic_totals_new_c3_50g`` separately so C1+C2 (already in the INTERP #44
    ledger) are NEVER double-counted in the INTERP #47 ledger.
    """
    m_c1 = _load_single_match_payload(c1_dir, c1_match_id)
    m_c2 = _load_single_match_payload(c2_dir, c2_match_id)
    m_c3 = _load_single_match_payload(c3_dir, c3_match_id)

    actual_c1_id = str(m_c1.get("match_id", c1_match_id))
    actual_c2_id = str(m_c2.get("match_id", c2_match_id))
    actual_c3_id = str(m_c3.get("match_id", c3_match_id))

    a_c1 = analyze_single_phase24_match(
        m_c1,
        pgn_path=c1_dir / f"{actual_c1_id}.pgn",
        jsonl_path=c1_dir / f"{actual_c1_id}_plies.jsonl",
        expected_games=expected_chunk_games,
        seed=seed,
    )
    a_c2 = analyze_single_phase24_match(
        m_c2,
        pgn_path=c2_dir / f"{actual_c2_id}.pgn",
        jsonl_path=c2_dir / f"{actual_c2_id}_plies.jsonl",
        expected_games=expected_chunk_games,
        seed=seed + 1,
    )
    a_c3 = analyze_single_phase24_match(
        m_c3,
        pgn_path=c3_dir / f"{actual_c3_id}.pgn",
        jsonl_path=c3_dir / f"{actual_c3_id}_plies.jsonl",
        expected_games=expected_chunk_games,
        seed=seed + 2,
    )

    # Disjointness audit across C1 (0..24), C2 (25..49), C3 (50..74)
    idx_c1 = sorted(int(i) for i in m_c1.get("completed_pair_indices", []))
    idx_c2 = sorted(int(i) for i in m_c2.get("completed_pair_indices", []))
    idx_c3 = sorted(int(i) for i in m_c3.get("completed_pair_indices", []))
    set_c1, set_c2, set_c3 = set(idx_c1), set(idx_c2), set(idx_c3)
    overlap_12 = sorted(set_c1 & set_c2)
    overlap_13 = sorted(set_c1 & set_c3)
    overlap_23 = sorted(set_c2 & set_c3)
    all_overlap = sorted(set(overlap_12) | set(overlap_13) | set(overlap_23))
    union = sorted(set_c1 | set_c2 | set_c3)

    expected_pairs_per_chunk = expected_chunk_games // 2
    expected_total_pairs = expected_pairs_per_chunk * 3
    pair_disjoint_ok = bool(
        len(all_overlap) == 0
        and len(idx_c1) == expected_pairs_per_chunk
        and len(idx_c2) == expected_pairs_per_chunk
        and len(idx_c3) == expected_pairs_per_chunk
        and union == list(range(expected_total_pairs))
    )

    # Pool C1 + C2 + C3 pair records and compute exact pooled 150g statistics
    rec_c1 = extract_pair_records_from_match(m_c1, pair_key_prefix="c1_")
    rec_c2 = extract_pair_records_from_match(m_c2, pair_key_prefix="c2_")
    rec_c3 = extract_pair_records_from_match(m_c3, pair_key_prefix="c3_")
    pooled_stats = compute_pair_pool_statistics(
        rec_c1 + rec_c2 + rec_c3,
        opponent_name=str(m_c1.get("player_b_id", "dense_58m_mcts32")),
        n_boot=2000,
        n_perm=100000,
        seed=seed + 10,
    )
    pooled_games = (
        list(m_c1.get("games", [])) + list(m_c2.get("games", [])) + list(m_c3.get("games", []))
    )
    pooled_color = compute_color_split(pooled_games)
    pooled_terms = compute_termination_and_length_breakdown(pooled_games)

    pooled_headline = _format_pool_headline(
        pooled_stats,
        color_split=pooled_color,
        terminations=pooled_terms,
        forensic_passed=bool(
            a_c1["forensic_replay"]["passed"]
            and a_c2["forensic_replay"]["passed"]
            and a_c3["forensic_replay"]["passed"]
            and pair_disjoint_ok
        ),
        pgn_jsonl_aligned=bool(
            a_c1["ply_telemetry"]["pgn_alignment"]["passed"]
            and a_c2["ply_telemetry"]["pgn_alignment"]["passed"]
            and a_c3["ply_telemetry"]["pgn_alignment"]["passed"]
        ),
        extra={
            "pair_overlap_count": len(all_overlap),
            "pair_disjoint_verified": pair_disjoint_ok,
        },
    )

    c1_headline = _single_h2h_headline(a_c1, m_c1)
    c2_headline = _single_h2h_headline(a_c2, m_c2)
    c3_headline = _single_h2h_headline(a_c3, m_c3)

    # Turnaround vs prior unscaled Loop-50M R=8 vs Dense-58M MCTS-256 (-88.74 Elo)
    turnaround = compute_elo_contrast(
        elo_a=float(pooled_headline["bt_elo"]),
        se_a=float(pooled_headline["bt_std_error"]),
        elo_b=float(prior_loop50m_vs_dense_elo),
        se_b=float(prior_loop50m_vs_dense_se),
        label_a="loop_50m_scaled_r8_mcts32_vs_dense58m_150g",
        label_b="prior_loop_50m_r8_mcts256_vs_dense58m_84g",
    )
    turnaround["prior_games"] = int(prior_loop50m_vs_dense_games)
    turnaround["new_games"] = int(pooled_headline["total_games"])
    turnaround["turnaround_elo_swing"] = turnaround["elo_delta_a_minus_b"]
    turnaround["sign_flip_to_positive"] = bool(
        float(pooled_headline["bt_elo"]) > 0.0 and float(prior_loop50m_vs_dense_elo) < 0.0
    )

    # Separate NEW C3 50g forensic totals (for ledger — no C1+C2 double counting!)
    forensic_new_c3 = _aggregate_forensic_totals([a_c3])
    forensic_new_c3["c1_c2_c3_pair_overlap"] = len(all_overlap)
    forensic_new_c3["pair_disjoint_verified"] = pair_disjoint_ok
    forensic_new_c3["passed"] = bool(
        forensic_new_c3["passed"]
        and pair_disjoint_ok
        and int(forensic_new_c3["total_pgn_games_replayed"]) == expected_chunk_games
    )

    forensic_pooled_150g = _aggregate_forensic_totals([a_c1, a_c2, a_c3])
    forensic_pooled_150g["c1_c2_c3_pair_overlap"] = len(all_overlap)
    forensic_pooled_150g["pair_disjoint_verified"] = pair_disjoint_ok
    forensic_pooled_150g["passed"] = bool(
        forensic_pooled_150g["passed"]
        and pair_disjoint_ok
        and int(forensic_pooled_150g["total_pgn_games_replayed"]) == expected_chunk_games * 3
    )

    return {
        "c1_kernel_id": str(m_c1.get("_kernel_id", "")),
        "c2_kernel_id": str(m_c2.get("_kernel_id", "")),
        "c3_kernel_id": str(m_c3.get("_kernel_id", "")),
        "c1_c2_already_in_ledger": True,
        "new_ledger_games_from_c3_only": int(forensic_new_c3["total_pgn_games_replayed"]),
        "player_a_id": str(m_c1.get("player_a_id", "")),
        "player_a_label": str(m_c1.get("player_a_label", "")),
        "player_b_id": str(m_c1.get("player_b_id", "")),
        "player_b_label": str(m_c1.get("player_b_label", "")),
        "mcts_nodes": int(m_c1.get("_mcts_nodes", 32)),
        "total_loops": int(m_c1.get("_total_loops", 8)),
        "loop_regime": str(m_c1.get("_loop_regime", "ouro_halt")),
        "c1_pair_indices_range": [min(idx_c1), max(idx_c1)] if idx_c1 else [],
        "c2_pair_indices_range": [min(idx_c2), max(idx_c2)] if idx_c2 else [],
        "c3_pair_indices_range": [min(idx_c3), max(idx_c3)] if idx_c3 else [],
        "pair_overlap_indices": all_overlap,
        "pair_overlap_count": len(all_overlap),
        "pair_disjoint_verified": pair_disjoint_ok,
        "forensic_totals_new_c3_50g": forensic_new_c3,
        "forensic_totals_pooled_150g": forensic_pooled_150g,
        "telemetry_150g": _compute_mcts_chunk_telemetry([m_c1, m_c2, m_c3]),
        "pooled_150g": pooled_headline,
        "chunk1_50g": c1_headline,
        "chunk2_50g": c2_headline,
        "chunk3_50g": c3_headline,
        "turnaround_vs_prior_loop50m_mcts256": turnaround,
    }


# ---------------------------------------------------------------------------
# 5. Cumulative Strict-FIDE Ledger (10,988g) & Compact Summary
# ---------------------------------------------------------------------------


def build_strict_fide_ledger_verification_interp47(
    *,
    sub1m_mcts512_60g_forensic: Mapping[str, Any],
    iso_search_frontier_136g_forensic: Mapping[str, Any],
    champion_mcts32_c3_50g_forensic: Mapping[str, Any],
    prior_games: int = PRIOR_STRICT_FIDE_GAMES,
    prior_violations: int = PRIOR_STRICT_FIDE_VIOLATIONS,
) -> dict[str, Any]:
    """Verify cumulative Strict-FIDE ledger: 10,742 prior + 246 new = 10,988 games, 0 violations."""
    suites = [
        sub1m_mcts512_60g_forensic,
        iso_search_frontier_136g_forensic,
        champion_mcts32_c3_50g_forensic,
    ]
    new_60g = int(sub1m_mcts512_60g_forensic["total_pgn_games_replayed"])
    new_136g = int(iso_search_frontier_136g_forensic["total_pgn_games_replayed"])
    new_50g = int(champion_mcts32_c3_50g_forensic["total_pgn_games_replayed"])
    new_total = new_60g + new_136g + new_50g

    new_illegal = sum(int(s["illegal_moves"]) for s in suites)
    new_twofold = sum(int(s["forced_twofold_draws"]) for s in suites)
    new_hm99 = sum(int(s["forced_hm99_draws"]) for s in suites)
    new_mismatches = sum(int(s["result_mismatches"]) for s in suites)
    new_violations = new_illegal + new_twofold + new_hm99 + new_mismatches
    pair_overlap = int(champion_mcts32_c3_50g_forensic.get("c1_c2_c3_pair_overlap", 0))

    cumulative_games = int(prior_games) + new_total
    cumulative_violations = int(prior_violations) + new_violations
    all_passed = all(bool(s["passed"]) for s in suites)

    return {
        "prior_verified_games": int(prior_games),
        "prior_violations": int(prior_violations),
        "new_sub1m_mcts512_60g_games": new_60g,
        "new_iso_search_frontier_136g_games": new_136g,
        "new_champion_mcts32_c3_50g_games": new_50g,
        "new_interp47_total_games": new_total,
        "c1_c2_not_double_counted": True,
        "c1_c2_c3_pair_overlap": pair_overlap,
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
            and new_total == EXPECTED_NEW_INTERP47_GAMES
            and new_60g == EXPECTED_NEW_SUB1M_MCTS512_GAMES
            and new_136g == EXPECTED_NEW_ISO_SEARCH_FRONTIER_GAMES
            and new_50g == EXPECTED_NEW_CHAMPION_MCTS32_C3_GAMES
            and pair_overlap == 0
            and cumulative_violations == 0
            and all_passed
        ),
    }


def build_compact_interp47_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact, self-contained summary JSON for INTERP #47 (0 devbox paths, 0 NaN/Inf)."""
    sub1m = report["sub1m_mcts512_supergm_60g"]
    iso = report["iso_search_architecture_frontier_136g"]
    champ = report["champion_mcts32_pooled_150g"]
    ledger = report["strict_fide_ledger"]

    return {
        "schema_version": "interp47_v1",
        "analysis": "INTERP #47",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "strict_fide_ledger": dict(ledger),
        "sub1m_mcts512_supergm_60g": {
            "paired_baselines_not_double_counted": dict(
                sub1m["paired_baselines_not_double_counted"]
            ),
            "loop_1m_scaled_pln_mcts512_60g": _compact_ladder_headline(
                sub1m["loop_1m_scaled_pln_mcts512_60g"]
            ),
            "crossed_supergm_2700_threshold": bool(sub1m["crossed_supergm_2700_threshold"]),
            "supergm_2700_margin_elo": float(sub1m["supergm_2700_margin_elo"]),
            "crossed_2800_elite_supergm_threshold": bool(
                sub1m["crossed_2800_elite_supergm_threshold"]
            ),
            "elite_2800_margin_elo": float(sub1m["elite_2800_margin_elo"]),
            "log_linear_search_scaling_law_4pt": dict(sub1m["log_linear_search_scaling_law_4pt"]),
            "search_gain_n1_to_mcts512": dict(sub1m["search_gain_n1_to_mcts512"]),
            "search_gain_mcts256_to_mcts512": dict(sub1m["search_gain_mcts256_to_mcts512"]),
            "parameter_efficiency_1m_mcts512": dict(sub1m["parameter_efficiency_1m_mcts512"]),
            "sub1m_mcts512_vs_40m_mcts32": dict(sub1m["sub1m_mcts512_vs_40m_mcts32"]),
            "sub1m_mcts512_vs_dense58m_mcts32": dict(sub1m["sub1m_mcts512_vs_dense58m_mcts32"]),
            "sub1m_mcts512_vs_40m_mcts128": dict(sub1m["sub1m_mcts512_vs_40m_mcts128"]),
        },
        "iso_search_architecture_frontier_136g": {
            "loop_50m_scaled_mcts32_60g": _compact_ladder_headline(
                iso["loop_50m_scaled_mcts32_60g"]
            ),
            "dense_58m_mcts32_60g": _compact_ladder_headline(iso["dense_58m_mcts32_60g"]),
            "loop_50m_scaled_mcts128_c1_16g": _compact_ladder_headline(
                iso["loop_50m_scaled_mcts128_c1_16g"]
            ),
            "iso_search_mcts32_loop50m_vs_dense58m": dict(
                iso["iso_search_mcts32_loop50m_vs_dense58m"]
            ),
            "loop_50m_mcts32_to_mcts128_gain": dict(iso["loop_50m_mcts32_to_mcts128_gain"]),
            "parameter_efficiency": dict(iso["parameter_efficiency"]),
        },
        "champion_mcts32_pooled_150g": {
            "c1_c2_already_in_ledger": bool(champ["c1_c2_already_in_ledger"]),
            "new_ledger_games_from_c3_only": int(champ["new_ledger_games_from_c3_only"]),
            "c1_pair_indices_range": list(champ["c1_pair_indices_range"]),
            "c2_pair_indices_range": list(champ["c2_pair_indices_range"]),
            "c3_pair_indices_range": list(champ["c3_pair_indices_range"]),
            "pair_overlap_count": int(champ["pair_overlap_count"]),
            "pair_disjoint_verified": bool(champ["pair_disjoint_verified"]),
            "telemetry_150g": dict(champ["telemetry_150g"]),
            "pooled_150g": dict(champ["pooled_150g"]),
            "chunk1_50g": dict(champ["chunk1_50g"]),
            "chunk2_50g": dict(champ["chunk2_50g"]),
            "chunk3_50g": dict(champ["chunk3_50g"]),
            "turnaround_vs_prior_loop50m_mcts256": dict(
                champ["turnaround_vs_prior_loop50m_mcts256"]
            ),
        },
        "wall_sec": float(report.get("wall_sec", 0.0)),
    }
