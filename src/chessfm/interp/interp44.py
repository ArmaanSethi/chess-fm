"""INTERP #44: 500-Game New Strict-FIDE Closure Crossing 10,000 Audited Games (10,022g).

Pure, deterministic float64 forensic analysis library supporting:
1. **Pooled 100-Game Champion MCTS-32 H2H Closure (``loop_50m_scaled`` vs ``Dense-58M``)**:
   - Pools Chunk 1 (``pairs 0..24``, 50g) and Chunk 2 (``pairs 25..49``, 50g) of
     ``loop_50m_scaled`` (40.8M, ``R=8``, MCTS-32) vs ``Dense-58M`` (58.2M, MCTS-32).
   - Audits ``0`` pair overlap (exact disjoint union ``0..49``), replays all 100 PGNs
     under Strict-FIDE (``0`` illegal moves, ``0`` forced twofold draws, ``0`` forced
     hm99 draws, ``0`` result mismatches, exact 1-to-1 PGN-to-JSONL move alignment).
   - Computes exact pooled WDL, Bradley-Terry Elo + 95% pair-stratified bootstrap CI,
     pentanomial distribution, opening-pair permutation p-values, SPRT(0, +50) LLR,
     color split, termination breakdown, and the exact Elo turnaround vs the prior
     unscaled ``Loop-50M R=8`` vs ``Dense-58M`` MCTS-256 baseline (``-88.74`` Elo).
2. **400-Game Live ``R=8 -> R=16`` Latent Extrapolation 2x2 Matrix**:
   - Replays all 400 new ``R=16`` Stockfish-17.1 PGNs (200g ``loop_50m_scaled`` R=16
     across SF 2000..2800 + 200g ``loop_1m_scaled_pln`` R=16 across SF 1600..2400)
     under Strict-FIDE (``0`` violations).
   - Pairs against the already-audited ``R=8`` Stockfish-17.1 baselines from INTERP #43
     (read from ``interp43_summary.json`` without double-counting in the ledger) to
     compute exact ``R=16 - R=8`` Elo deltas, Wald z-scores, and per-anchor shifts.
   - Contrasts uncalibrated latent recurrence extrapolation beyond ``R_train=8``
     (``R=8 -> R=16``) against explicit MCTS-32 tree search scaling (``+349.00`` Elo
     on ``0.93M`` from INTERP #43).
3. **Cumulative 10,022-Game Strict-FIDE Ledger Verification (10,000-Game Milestone)**:
   - Verifies ``9,522`` prior (INTERP #43) + ``500`` new (``100`` Champion MCTS-32 +
     ``400`` R=16 Extrapolation Matrix) = ``10,022`` Strict-FIDE games with ``0``
     violations and ``0`` pair overlap.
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
)

# Prior strict-FIDE ledger baseline (from INTERP #43)
PRIOR_STRICT_FIDE_GAMES: int = 9522
PRIOR_STRICT_FIDE_VIOLATIONS: int = 0
EXPECTED_NEW_CHAMPION_MCTS32_GAMES: int = 100
EXPECTED_NEW_R16_EXTRAPOLATION_GAMES: int = 400
EXPECTED_NEW_INTERP44_GAMES: int = 500
EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES: int = 10022
STRICT_FIDE_MILESTONE_TARGET: int = 10000

# Champion MCTS-32 chunk match IDs
CHAMPION_MCTS32_C1_MATCH_ID: str = "loop50m_scaled_r8_mcts32_vs_dense58m_mcts32_c1"
CHAMPION_MCTS32_C2_MATCH_ID: str = "loop50m_scaled_r8_mcts32_vs_dense58m_mcts32_c2"

# Prior unscaled Loop-50M R=8 vs Dense-58M MCTS-256 baseline (INTERP #26 / H2H-256 #3)
PRIOR_LOOP50M_VS_DENSE_MCTS256_ELO: float = -88.74
PRIOR_LOOP50M_VS_DENSE_MCTS256_SE: float = 30.96
PRIOR_LOOP50M_VS_DENSE_MCTS256_GAMES: int = 84

# Paired R=8 & MCTS-32 Stockfish-17.1 fallback baselines (already audited in INTERP #43)
DEFAULT_LOOP50M_R8_BT_ELO: float = 2472.56
DEFAULT_LOOP50M_R8_BT_SE: float = 27.74
DEFAULT_LOOP1M_R8_BT_ELO: float = 2025.05
DEFAULT_LOOP1M_R8_BT_SE: float = 31.59
DEFAULT_LOOP1M_MCTS32_GAIN_ELO: float = 349.0
DEFAULT_LOOP1M_MCTS32_GAIN_SE: float = 40.54


# ---------------------------------------------------------------------------
# 1. Pure Helpers
# ---------------------------------------------------------------------------


def _load_single_match_payload(chunk_dir: Path, expected_match_id: str) -> dict[str, Any]:
    """Load the match dict from a single-match ``h2h_summary.json`` payload."""
    summary_path = chunk_dir / "h2h_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if "match" in summary and isinstance(summary["match"], Mapping):
        match = dict(summary["match"])
    elif "matches" in summary and expected_match_id in summary["matches"]:
        match = dict(summary["matches"][expected_match_id])
    else:
        raise KeyError(
            f"Could not find 'match' or 'matches[{expected_match_id!r}]' in {summary_path}"
        )
    match["_kernel_id"] = str(summary.get("kernel_id", ""))
    match["_mcts_nodes"] = int(summary.get("mcts_nodes", 32))
    match["_total_loops"] = int(summary.get("total_loops", 8))
    match["_loop_regime"] = str(summary.get("loop_regime", "ouro_halt"))
    return match


def _compute_mcts_chunk_telemetry(matches: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate move counts, node counts, and latency across H2H MCTS games."""
    a_moves = 0
    b_moves = 0
    a_nodes = 0
    b_nodes = 0
    a_sec = 0.0
    b_sec = 0.0
    for m in matches:
        for g in m.get("games", []):
            a_moves += int(g.get("a_moves", 0))
            b_moves += int(g.get("b_moves", 0))
            a_nodes += int(g.get("a_total_nodes", 0))
            b_nodes += int(g.get("b_total_nodes", 0))
            a_sec += float(g.get("a_sec", 0.0))
            b_sec += float(g.get("b_sec", 0.0))
    return {
        "player_a_total_moves": a_moves,
        "player_b_total_moves": b_moves,
        "player_a_mean_nodes_per_move": round(a_nodes / a_moves, 2) if a_moves > 0 else 0.0,
        "player_b_mean_nodes_per_move": round(b_nodes / b_moves, 2) if b_moves > 0 else 0.0,
        "player_a_mean_sec_per_move": round(a_sec / a_moves, 3) if a_moves > 0 else 0.0,
        "player_b_mean_sec_per_move": round(b_sec / b_moves, 3) if b_moves > 0 else 0.0,
    }


def _single_h2h_headline(
    analysis: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Format a compact headline dict for a single H2H chunk."""
    games = list(payload.get("games", []))
    return _format_pool_headline(
        analysis["recomputed_stats"],
        color_split=compute_color_split(games),
        terminations=compute_termination_and_length_breakdown(games),
        forensic_passed=bool(analysis["forensic_replay"]["passed"]),
        pgn_jsonl_aligned=bool(analysis["ply_telemetry"]["pgn_alignment"]["passed"]),
    )


def _extract_r8_baselines(
    interp43_summary_path: Path | None,
) -> dict[str, dict[str, Any]]:
    """Read paired R=8 and MCTS-32 baselines from INTERP #43 summary JSON (no double-counting)."""
    if interp43_summary_path is not None and interp43_summary_path.is_file():
        data = json.loads(interp43_summary_path.read_text(encoding="utf-8"))
        sf = data.get("tpu_p1b_sf171_elo_ladders_560g", {})
        l50 = sf.get("loop_50m_scaled_n1_200g", {})
        l1 = sf.get("loop_1m_scaled_pln_n1_200g", {})
        mcts = sf.get("mcts32_search_scaling_gain_1m", {})
        return {
            "loop_50m_scaled_r8": {
                "source": "interp43_summary.json",
                "bt_elo": float(l50["bt_elo"]),
                "bt_std_error": float(l50["bt_std_error"]),
                "bt_elo_ci95": list(l50.get("bt_elo_ci95", [])),
                "total_games": int(l50.get("total_games", 200)),
                "wdl": str(l50.get("wdl", "")),
                "score": float(l50.get("score", 0.0)),
                "score_rate": float(l50.get("score_rate", 0.0)),
                "per_anchor": list(l50.get("per_anchor", [])),
                "already_in_ledger": True,
            },
            "loop_1m_scaled_pln_r8": {
                "source": "interp43_summary.json",
                "bt_elo": float(l1["bt_elo"]),
                "bt_std_error": float(l1["bt_std_error"]),
                "bt_elo_ci95": list(l1.get("bt_elo_ci95", [])),
                "total_games": int(l1.get("total_games", 200)),
                "wdl": str(l1.get("wdl", "")),
                "score": float(l1.get("score", 0.0)),
                "score_rate": float(l1.get("score_rate", 0.0)),
                "per_anchor": list(l1.get("per_anchor", [])),
                "already_in_ledger": True,
            },
            "loop_1m_mcts32_search_gain": {
                "source": "interp43_summary.json",
                "elo_delta": float(mcts["elo_delta_a_minus_b"]),
                "se_combined": float(mcts["se_combined"]),
                "wald_z": float(mcts["wald_z"]),
                "wald_p_two_sided": float(mcts["wald_p_two_sided"]),
                "already_in_ledger": True,
            },
        }

    return {
        "loop_50m_scaled_r8": {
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
        },
        "loop_1m_scaled_pln_r8": {
            "source": "interp43_default_constants",
            "bt_elo": DEFAULT_LOOP1M_R8_BT_ELO,
            "bt_std_error": DEFAULT_LOOP1M_R8_BT_SE,
            "bt_elo_ci95": [],
            "total_games": 200,
            "wdl": "",
            "score": 0.0,
            "score_rate": 0.0,
            "per_anchor": [],
            "already_in_ledger": True,
        },
        "loop_1m_mcts32_search_gain": {
            "source": "interp43_default_constants",
            "elo_delta": DEFAULT_LOOP1M_MCTS32_GAIN_ELO,
            "se_combined": DEFAULT_LOOP1M_MCTS32_GAIN_SE,
            "wald_z": round(DEFAULT_LOOP1M_MCTS32_GAIN_ELO / DEFAULT_LOOP1M_MCTS32_GAIN_SE, 4),
            "wald_p_two_sided": float(
                math.erfc(
                    abs(DEFAULT_LOOP1M_MCTS32_GAIN_ELO / DEFAULT_LOOP1M_MCTS32_GAIN_SE)
                    / math.sqrt(2.0)
                )
            ),
            "already_in_ledger": True,
        },
    }


def _compute_per_anchor_deltas(
    r16_anchors: Sequence[Mapping[str, Any]],
    r8_anchors: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Pair R=16 and R=8 per-anchor metrics by ``effective_sf_elo``."""
    r8_by_elo = {int(a["effective_sf_elo"]): a for a in r8_anchors}
    deltas: list[dict[str, Any]] = []
    for a16 in r16_anchors:
        eff_elo = int(a16["effective_sf_elo"])
        a8 = r8_by_elo.get(eff_elo)
        if a8 is None:
            continue
        deltas.append(
            {
                "effective_sf_elo": eff_elo,
                "r8_wdl": str(a8["wdl"]),
                "r16_wdl": str(a16["wdl"]),
                "r8_score_rate": float(a8["score_rate"]),
                "r16_score_rate": float(a16["score_rate"]),
                "score_rate_delta_r16_minus_r8": _normalize_zero(
                    round(float(a16["score_rate"]) - float(a8["score_rate"]), 6)
                ),
                "r8_single_anchor_bt_elo": float(a8["single_anchor_bt_elo"]),
                "r16_single_anchor_bt_elo": float(a16["single_anchor_bt_elo"]),
                "single_anchor_bt_elo_delta": _normalize_zero(
                    round(float(a16["single_anchor_bt_elo"]) - float(a8["single_anchor_bt_elo"]), 2)
                ),
            }
        )
    return deltas


# ---------------------------------------------------------------------------
# 2. Pooled 100g Champion MCTS-32 H2H Closure
# ---------------------------------------------------------------------------


def analyze_champion_mcts32_pooled_100g(
    c1_dir: Path,
    c2_dir: Path,
    *,
    c1_match_id: str = CHAMPION_MCTS32_C1_MATCH_ID,
    c2_match_id: str = CHAMPION_MCTS32_C2_MATCH_ID,
    expected_chunk_games: int = 50,
    prior_loop50m_vs_dense_elo: float = PRIOR_LOOP50M_VS_DENSE_MCTS256_ELO,
    prior_loop50m_vs_dense_se: float = PRIOR_LOOP50M_VS_DENSE_MCTS256_SE,
    prior_loop50m_vs_dense_games: int = PRIOR_LOOP50M_VS_DENSE_MCTS256_GAMES,
    seed: int = 20261244,
) -> dict[str, Any]:
    """Forensically pool C1 (pairs 0..24) + C2 (pairs 25..49) Champion MCTS-32 H2H.

    Verifies ``0`` pair overlap, replays all 100 PGNs under Strict-FIDE, aligns all
    per-ply JSONL rows, computes pooled WDL/BT Elo/CI/pentanomial/permutation-p/SPRT,
    and quantifies the Elo turnaround vs the prior unscaled Loop-50M MCTS-256 baseline.
    """
    m_c1 = _load_single_match_payload(c1_dir, c1_match_id)
    m_c2 = _load_single_match_payload(c2_dir, c2_match_id)

    actual_c1_id = str(m_c1.get("match_id", c1_match_id))
    actual_c2_id = str(m_c2.get("match_id", c2_match_id))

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

    # Disjointness audit between C1 (0..24) and C2 (25..49)
    idx_c1 = sorted(int(i) for i in m_c1.get("completed_pair_indices", []))
    idx_c2 = sorted(int(i) for i in m_c2.get("completed_pair_indices", []))
    overlap = sorted(set(idx_c1) & set(idx_c2))
    union = sorted(set(idx_c1) | set(idx_c2))
    expected_pairs_per_chunk = expected_chunk_games // 2
    expected_total_pairs = expected_pairs_per_chunk * 2
    pair_disjoint_ok = bool(
        len(overlap) == 0
        and len(idx_c1) == expected_pairs_per_chunk
        and len(idx_c2) == expected_pairs_per_chunk
        and union == list(range(expected_total_pairs))
    )

    # Pool C1 + C2 pair records and compute exact pooled statistics
    rec_c1 = extract_pair_records_from_match(m_c1, pair_key_prefix="c1_")
    rec_c2 = extract_pair_records_from_match(m_c2, pair_key_prefix="c2_")
    pooled_stats = compute_pair_pool_statistics(
        rec_c1 + rec_c2,
        opponent_name=str(m_c1.get("player_b_id", "dense_58m_mcts32")),
        n_boot=2000,
        n_perm=100000,
        seed=seed + 10,
    )
    pooled_games = list(m_c1.get("games", [])) + list(m_c2.get("games", []))
    pooled_color = compute_color_split(pooled_games)
    pooled_terms = compute_termination_and_length_breakdown(pooled_games)

    pooled_headline = _format_pool_headline(
        pooled_stats,
        color_split=pooled_color,
        terminations=pooled_terms,
        forensic_passed=bool(
            a_c1["forensic_replay"]["passed"]
            and a_c2["forensic_replay"]["passed"]
            and pair_disjoint_ok
        ),
        pgn_jsonl_aligned=bool(
            a_c1["ply_telemetry"]["pgn_alignment"]["passed"]
            and a_c2["ply_telemetry"]["pgn_alignment"]["passed"]
        ),
        extra={
            "pair_overlap_count": len(overlap),
            "pair_disjoint_verified": pair_disjoint_ok,
        },
    )

    c1_headline = _single_h2h_headline(a_c1, m_c1)
    c2_headline = _single_h2h_headline(a_c2, m_c2)

    # Turnaround vs prior unscaled Loop-50M R=8 vs Dense-58M MCTS-256 (-88.74 Elo)
    turnaround = compute_elo_contrast(
        elo_a=float(pooled_headline["bt_elo"]),
        se_a=float(pooled_headline["bt_std_error"]),
        elo_b=float(prior_loop50m_vs_dense_elo),
        se_b=float(prior_loop50m_vs_dense_se),
        label_a="loop_50m_scaled_r8_mcts32_vs_dense58m_100g",
        label_b="prior_loop_50m_r8_mcts256_vs_dense58m_84g",
    )
    turnaround["prior_games"] = int(prior_loop50m_vs_dense_games)
    turnaround["new_games"] = int(pooled_headline["total_games"])
    turnaround["turnaround_elo_swing"] = turnaround["elo_delta_a_minus_b"]
    turnaround["sign_flip_to_positive"] = bool(
        float(pooled_headline["bt_elo"]) > 0.0 and float(prior_loop50m_vs_dense_elo) < 0.0
    )

    # Chunk-to-chunk variance check (C1 vs C2)
    chunk_contrast = compute_elo_contrast(
        elo_a=float(c1_headline["bt_elo"]),
        se_a=float(c1_headline["bt_std_error"]),
        elo_b=float(c2_headline["bt_elo"]),
        se_b=float(c2_headline["bt_std_error"]),
        label_a="c1_pairs_0_24_50g",
        label_b="c2_pairs_25_49_50g",
    )

    forensic_totals = _aggregate_forensic_totals([a_c1, a_c2])
    forensic_totals["c1_c2_pair_overlap"] = len(overlap)
    forensic_totals["pair_disjoint_verified"] = pair_disjoint_ok
    forensic_totals["passed"] = bool(
        forensic_totals["passed"]
        and pair_disjoint_ok
        and int(forensic_totals["total_pgn_games_replayed"]) == expected_chunk_games * 2
    )

    return {
        "c1_kernel_id": str(m_c1.get("_kernel_id", "")),
        "c2_kernel_id": str(m_c2.get("_kernel_id", "")),
        "player_a_id": str(m_c1.get("player_a_id", "")),
        "player_a_label": str(m_c1.get("player_a_label", "")),
        "player_b_id": str(m_c1.get("player_b_id", "")),
        "player_b_label": str(m_c1.get("player_b_label", "")),
        "mcts_nodes": int(m_c1.get("_mcts_nodes", 32)),
        "total_loops": int(m_c1.get("_total_loops", 8)),
        "loop_regime": str(m_c1.get("_loop_regime", "ouro_halt")),
        "c1_pair_indices_range": [min(idx_c1), max(idx_c1)] if idx_c1 else [],
        "c2_pair_indices_range": [min(idx_c2), max(idx_c2)] if idx_c2 else [],
        "pair_overlap_indices": overlap,
        "pair_overlap_count": len(overlap),
        "pair_disjoint_verified": pair_disjoint_ok,
        "forensic_totals_100g": forensic_totals,
        "telemetry_100g": _compute_mcts_chunk_telemetry([m_c1, m_c2]),
        "pooled_100g": pooled_headline,
        "chunk1_50g": c1_headline,
        "chunk2_50g": c2_headline,
        "chunk1_vs_chunk2_contrast": chunk_contrast,
        "turnaround_vs_prior_loop50m_mcts256": turnaround,
    }


# ---------------------------------------------------------------------------
# 3. 400g Live R=8 -> R=16 Latent Extrapolation 2x2 Matrix
# ---------------------------------------------------------------------------


def analyze_r8_to_r16_extrapolation_2x2_400g(
    loop50m_r16_dir: Path,
    loop1m_r16_dir: Path,
    *,
    interp43_summary_path: Path | None = None,
    expected_50m_r16_games: int = 200,
    expected_1m_r16_games: int = 200,
    seed: int = 20261244,
) -> dict[str, Any]:
    """Forensically analyze 400 new R=16 SF-17.1 games and pair against R=8 baselines.

    Replays 200g ``loop_50m_scaled`` R=16 + 200g ``loop_1m_scaled_pln`` R=16 under
    Strict-FIDE, computes paired ``R=16 - R=8`` Elo deltas + Wald z-scores using the
    already-audited INTERP #43 R=8 baselines (without double-counting them in the
    Strict-FIDE ledger), and compares latent recurrence extrapolation (``R=8 -> R=16``)
    against explicit MCTS-32 search scaling (``+349.00`` Elo).
    """
    l_50m_r16 = analyze_single_sf171_elo_ladder(
        loop50m_r16_dir,
        ladder_id="loop_50m_scaled_r16_n1",
        model_params=LOOP_50M_SCALED_PARAMS,
        expected_total_games=expected_50m_r16_games,
        seed=seed + 20,
    )
    l_1m_r16 = analyze_single_sf171_elo_ladder(
        loop1m_r16_dir,
        ladder_id="loop_1m_scaled_pln_r16_n1",
        model_params=LOOP_1M_SCALED_PARAMS,
        expected_total_games=expected_1m_r16_games,
        seed=seed + 30,
    )

    baselines = _extract_r8_baselines(interp43_summary_path)
    b50 = baselines["loop_50m_scaled_r8"]
    b1 = baselines["loop_1m_scaled_pln_r8"]
    mcts_1m = baselines["loop_1m_mcts32_search_gain"]

    # Paired R=16 - R=8 Elo deltas + Wald z-scores
    delta_50m = compute_elo_contrast(
        elo_a=float(l_50m_r16["bt_elo"]),
        se_a=float(l_50m_r16["bt_std_error"]),
        elo_b=float(b50["bt_elo"]),
        se_b=float(b50["bt_std_error"]),
        label_a="loop_50m_scaled_r16_n1",
        label_b="loop_50m_scaled_r8_n1",
    )
    delta_50m["per_anchor_deltas"] = _compute_per_anchor_deltas(
        l_50m_r16["per_anchor"], b50["per_anchor"]
    )

    delta_1m = compute_elo_contrast(
        elo_a=float(l_1m_r16["bt_elo"]),
        se_a=float(l_1m_r16["bt_std_error"]),
        elo_b=float(b1["bt_elo"]),
        se_b=float(b1["bt_std_error"]),
        label_a="loop_1m_scaled_pln_r16_n1",
        label_b="loop_1m_scaled_pln_r8_n1",
    )
    delta_1m["per_anchor_deltas"] = _compute_per_anchor_deltas(
        l_1m_r16["per_anchor"], b1["per_anchor"]
    )

    # Cross-scale consistency: does R=16 degradation scale-invariantly hit both 40.8M and 0.93M?
    diff_of_deltas = compute_elo_contrast(
        elo_a=float(delta_50m["elo_delta_a_minus_b"]),
        se_a=float(delta_50m["se_combined"]),
        elo_b=float(delta_1m["elo_delta_a_minus_b"]),
        se_b=float(delta_1m["se_combined"]),
        label_a="delta_r16_minus_r8_50m",
        label_b="delta_r16_minus_r8_1m",
    )

    # Parameter scaling at R=16 (40.8M vs 0.93M)
    param_scaling_r16 = compute_elo_contrast(
        elo_a=float(l_50m_r16["bt_elo"]),
        se_a=float(l_50m_r16["bt_std_error"]),
        elo_b=float(l_1m_r16["bt_elo"]),
        se_b=float(l_1m_r16["bt_std_error"]),
        label_a="loop_50m_scaled_r16_n1",
        label_b="loop_1m_scaled_pln_r16_n1",
    )

    # Latent extrapolation (R=8 -> R=16) vs Explicit Search (MCTS-32)
    mcts_vs_r16_1m = compute_elo_contrast(
        elo_a=float(mcts_1m["elo_delta"]),
        se_a=float(mcts_1m["se_combined"]),
        elo_b=float(delta_1m["elo_delta_a_minus_b"]),
        se_b=float(delta_1m["se_combined"]),
        label_a="mcts32_search_gain_1m",
        label_b="r16_extrapolation_delta_1m",
    )
    search_vs_latent_extrapolation = {
        "r16_extrapolation_50m_elo_delta": float(delta_50m["elo_delta_a_minus_b"]),
        "r16_extrapolation_1m_elo_delta": float(delta_1m["elo_delta_a_minus_b"]),
        "mean_r16_extrapolation_elo_delta": round(
            0.5
            * (float(delta_50m["elo_delta_a_minus_b"]) + float(delta_1m["elo_delta_a_minus_b"])),
            2,
        ),
        "mcts32_search_gain_1m_elo_delta": float(mcts_1m["elo_delta"]),
        "mcts32_minus_r16_1m_advantage_elo": float(mcts_vs_r16_1m["elo_delta_a_minus_b"]),
        "mcts32_minus_r16_1m_wald_z": float(mcts_vs_r16_1m["wald_z"]),
        "mcts32_minus_r16_1m_wald_p_two_sided": float(mcts_vs_r16_1m["wald_p_two_sided"]),
        "both_scales_degrade_beyond_r_train_8": bool(
            float(delta_50m["elo_delta_a_minus_b"]) < 0.0
            and float(delta_1m["elo_delta_a_minus_b"]) < 0.0
        ),
        "verdict": (
            "explicit_search_dominates_uncalibrated_latent_extrapolation"
            if (
                float(delta_50m["elo_delta_a_minus_b"]) < 0.0
                and float(delta_1m["elo_delta_a_minus_b"]) < 0.0
                and float(mcts_1m["elo_delta"]) > 0.0
            )
            else "mixed_extrapolation_signal"
        ),
    }

    # Aggregate 400g forensic totals (ONLY new R=16 games; R=8 baselines not double-counted)
    f_list = [l_50m_r16["forensic_totals"], l_1m_r16["forensic_totals"]]
    total_games = sum(int(f["total_pgn_games_replayed"]) for f in f_list)
    total_illegal = sum(int(f["illegal_moves"]) for f in f_list)
    total_twofold = sum(int(f["forced_twofold_draws"]) for f in f_list)
    total_hm99 = sum(int(f["forced_hm99_draws"]) for f in f_list)
    total_mismatches = sum(int(f["result_mismatches"]) for f in f_list)
    total_dup_slots = sum(int(f["duplicate_slot_violations"]) for f in f_list)
    total_unidentified = sum(int(f["unidentified_games"]) for f in f_list)
    expected_sum = expected_50m_r16_games + expected_1m_r16_games

    forensic_totals_400g = {
        "total_pgn_games_replayed": total_games,
        "illegal_moves": total_illegal,
        "forced_twofold_draws": total_twofold,
        "forced_hm99_draws": total_hm99,
        "result_mismatches": total_mismatches,
        "duplicate_slot_violations": total_dup_slots,
        "unidentified_games": total_unidentified,
        "passed": bool(
            all(bool(f["passed"]) for f in f_list)
            and total_games == expected_sum
            and total_illegal == 0
            and total_twofold == 0
            and total_hm99 == 0
            and total_mismatches == 0
        ),
    }

    return {
        "forensic_totals_400g": forensic_totals_400g,
        "r8_baselines_from_interp43_not_double_counted": {
            "loop_50m_scaled_r8_bt_elo": float(b50["bt_elo"]),
            "loop_50m_scaled_r8_bt_se": float(b50["bt_std_error"]),
            "loop_50m_scaled_r8_games": int(b50["total_games"]),
            "loop_1m_scaled_pln_r8_bt_elo": float(b1["bt_elo"]),
            "loop_1m_scaled_pln_r8_bt_se": float(b1["bt_std_error"]),
            "loop_1m_scaled_pln_r8_games": int(b1["total_games"]),
            "source": str(b50["source"]),
            "already_in_ledger": True,
        },
        "loop_50m_scaled_r16_n1_200g": l_50m_r16,
        "loop_1m_scaled_pln_r16_n1_200g": l_1m_r16,
        "extrapolation_delta_50m_r16_minus_r8": delta_50m,
        "extrapolation_delta_1m_r16_minus_r8": delta_1m,
        "cross_scale_delta_consistency_50m_vs_1m": diff_of_deltas,
        "parameter_scaling_at_r16_50m_vs_1m": param_scaling_r16,
        "search_vs_latent_extrapolation": search_vs_latent_extrapolation,
    }


# ---------------------------------------------------------------------------
# 4. Cumulative Strict-FIDE Ledger (10,022g — 10k Milestone) & Compact Summary
# ---------------------------------------------------------------------------


def build_strict_fide_ledger_verification_interp44(
    *,
    champion_mcts32_100g_forensic: Mapping[str, Any],
    extrapolation_400g_forensic: Mapping[str, Any],
    prior_games: int = PRIOR_STRICT_FIDE_GAMES,
    prior_violations: int = PRIOR_STRICT_FIDE_VIOLATIONS,
) -> dict[str, Any]:
    """Verify cumulative Strict-FIDE ledger: 9,522 prior + 500 new = 10,022 games, 0 violations."""
    suites = [champion_mcts32_100g_forensic, extrapolation_400g_forensic]
    new_champ = int(champion_mcts32_100g_forensic["total_pgn_games_replayed"])
    new_r16 = int(extrapolation_400g_forensic["total_pgn_games_replayed"])
    new_total = new_champ + new_r16

    new_illegal = sum(int(s["illegal_moves"]) for s in suites)
    new_twofold = sum(int(s["forced_twofold_draws"]) for s in suites)
    new_hm99 = sum(int(s["forced_hm99_draws"]) for s in suites)
    new_mismatches = sum(int(s["result_mismatches"]) for s in suites)
    new_violations = new_illegal + new_twofold + new_hm99 + new_mismatches
    pair_overlap = int(champion_mcts32_100g_forensic.get("c1_c2_pair_overlap", 0))

    cumulative_games = int(prior_games) + new_total
    cumulative_violations = int(prior_violations) + new_violations
    all_passed = all(bool(s["passed"]) for s in suites)
    crossed_10k = bool(cumulative_games >= STRICT_FIDE_MILESTONE_TARGET)

    return {
        "prior_verified_games": int(prior_games),
        "prior_violations": int(prior_violations),
        "new_champion_mcts32_100g_games": new_champ,
        "new_r16_extrapolation_400g_games": new_r16,
        "new_interp44_total_games": new_total,
        "new_illegal_moves": new_illegal,
        "new_forced_twofold_draws": new_twofold,
        "new_forced_hm99_draws": new_hm99,
        "new_result_mismatches": new_mismatches,
        "c1_c2_pair_overlap": pair_overlap,
        "new_violations": new_violations,
        "cumulative_strict_fide_games": cumulative_games,
        "cumulative_violations": cumulative_violations,
        "crossed_10k_milestone": crossed_10k,
        "milestone_10000_exceeded_by": cumulative_games - STRICT_FIDE_MILESTONE_TARGET,
        "all_suites_forensic_passed": all_passed,
        "passed": bool(
            cumulative_games == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES
            and new_total == EXPECTED_NEW_INTERP44_GAMES
            and cumulative_violations == 0
            and pair_overlap == 0
            and crossed_10k
            and all_passed
        ),
    }


def build_compact_interp44_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact, self-contained summary JSON for INTERP #44 (0 devbox paths, 0 NaN/Inf)."""
    champ = report["champion_mcts32_pooled_100g"]
    extrap = report["r8_to_r16_extrapolation_2x2_400g"]
    ledger = report["strict_fide_ledger"]

    return {
        "schema_version": "interp44_v1",
        "analysis": "INTERP #44",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "strict_fide_ledger": dict(ledger),
        "champion_mcts32_pooled_100g": {
            "player_a_id": str(champ["player_a_id"]),
            "player_a_label": str(champ["player_a_label"]),
            "player_b_id": str(champ["player_b_id"]),
            "player_b_label": str(champ["player_b_label"]),
            "mcts_nodes": int(champ["mcts_nodes"]),
            "total_loops": int(champ["total_loops"]),
            "loop_regime": str(champ["loop_regime"]),
            "pair_overlap_count": int(champ["pair_overlap_count"]),
            "pair_disjoint_verified": bool(champ["pair_disjoint_verified"]),
            "telemetry_100g": dict(champ["telemetry_100g"]),
            "pooled_100g": dict(champ["pooled_100g"]),
            "chunk1_50g": dict(champ["chunk1_50g"]),
            "chunk2_50g": dict(champ["chunk2_50g"]),
            "chunk1_vs_chunk2_contrast": dict(champ["chunk1_vs_chunk2_contrast"]),
            "turnaround_vs_prior_loop50m_mcts256": dict(
                champ["turnaround_vs_prior_loop50m_mcts256"]
            ),
        },
        "r8_to_r16_extrapolation_2x2_400g": {
            "r8_baselines_from_interp43_not_double_counted": dict(
                extrap["r8_baselines_from_interp43_not_double_counted"]
            ),
            "loop_50m_scaled_r16_n1_200g": _compact_ladder_headline(
                extrap["loop_50m_scaled_r16_n1_200g"]
            ),
            "loop_1m_scaled_pln_r16_n1_200g": _compact_ladder_headline(
                extrap["loop_1m_scaled_pln_r16_n1_200g"]
            ),
            "extrapolation_delta_50m_r16_minus_r8": dict(
                extrap["extrapolation_delta_50m_r16_minus_r8"]
            ),
            "extrapolation_delta_1m_r16_minus_r8": dict(
                extrap["extrapolation_delta_1m_r16_minus_r8"]
            ),
            "cross_scale_delta_consistency_50m_vs_1m": dict(
                extrap["cross_scale_delta_consistency_50m_vs_1m"]
            ),
            "parameter_scaling_at_r16_50m_vs_1m": dict(
                extrap["parameter_scaling_at_r16_50m_vs_1m"]
            ),
            "search_vs_latent_extrapolation": dict(extrap["search_vs_latent_extrapolation"]),
        },
        "wall_sec": float(report.get("wall_sec", 0.0)),
    }
