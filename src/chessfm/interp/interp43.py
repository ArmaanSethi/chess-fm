"""INTERP #43: 960-Game Live Reverse Plato's Key Super-Teacher Matrix & TPU #1B SF-17.1 Elo Ladder Closure.

Pure, deterministic float64 analysis library supporting:
1. **400-Game Live Reverse Plato's Key Super-Teacher Matrix**:
   - Replays all 400 PGNs across Part 1 (``pairs 0..49``: 100g ``RevProcrustes`` vs
     ``Dense-58M`` + 100g ``RevHaar3`` vs ``Dense-58M``) and Part 2 (``pairs 50..99``:
     100g ``RevProcrustes`` vs ``Dense-58M`` + ``pairs 0..49``: 100g ``RevProcrustes``
     vs Native ``loop_50m_scaled`` donor) under Strict-FIDE (``0`` illegal moves, ``0``
     forced twofold draws, ``0`` forced hm99 draws, ``0`` result mismatches, exact
     1-to-1 PGN-to-JSONL move alignment, and ``0`` Part1/Part2 pair overlap).
   - Computes exact pooled 200g ``RevProcrustes`` vs ``Dense-58M`` (``106.0/200``, BT
     Elo + 95% bootstrap CI, opening-pair permutation p-values, SPRT(0, +50) LLR,
     pentanomial, color split, termination breakdown), 100g ``RevHaar3`` vs
     ``Dense-58M`` (``10.5/100``, ``-372.25 Elo``), pooled Reverse Geometric
     Specificity (``Procrustes - Haar``), and 100g ``RevProcrustes`` vs Native
     ``loop_50m_scaled`` (``49.0/100``, ``-6.95 Elo`` — honest Donor-Recipient
     Interpolation Law).
2. **560-Game TPU #1B Stockfish-17.1 Strict-FIDE Elo Ladder Closure**:
   - Replays all 560 Stockfish-17.1 PGNs across 3 ladders:
     * ``loop_1m_scaled_pln`` (0.93M, zero-donor) N=1 (200g, SF 1600..2400)
     * ``loop_1m_scaled_pln`` (0.93M, zero-donor) MCTS-32 (160g, SF 2200..2800)
     * ``loop_50m_scaled`` (40.8M) N=1 (200g, SF 2000..2800)
   - Verifies ``0`` Strict-FIDE violations, recomputes multi-anchor Bradley-Terry MLE
     Elo + 95% pair-stratified bootstrap CIs, per-anchor WDL & single-anchor BT Elo,
     parameter-efficiency metrics (``Elo / log10(params)``, ``Elo / M_params``, Elo per
     parameter doubling), and MCTS-32 search scaling gain on ``0.93M`` (``+349.00 Elo``).
3. **Cumulative 9,522-Game Strict-FIDE Ledger Verification**:
   - Verifies ``8,562`` prior (INTERP #42) + ``960`` new (``400`` Reverse Plato's Key +
     ``560`` SF-17.1 ladders) = ``9,522`` Strict-FIDE games with ``0`` violations.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from chessfm.eval.bradley_terry import OpponentMatchResult, estimate_bradley_terry_elo
from chessfm.interp.interp31 import compute_pair_pool_statistics, forensic_replay_pgn
from chessfm.interp.interp36 import extract_pair_records_from_match
from chessfm.interp.interp37 import _aggregate_forensic_totals, analyze_single_phase24_match
from chessfm.interp.interp41 import (
    _format_pool_headline,
    _normalize_zero,
    compute_color_split,
    compute_termination_and_length_breakdown,
)

# Prior strict-FIDE ledger baseline (from INTERP #42)
PRIOR_STRICT_FIDE_GAMES: int = 8562
PRIOR_STRICT_FIDE_VIOLATIONS: int = 0
EXPECTED_NEW_REVERSE_400G_GAMES: int = 400
EXPECTED_NEW_SF_LADDERS_560G_GAMES: int = 560
EXPECTED_NEW_INTERP43_GAMES: int = 960
EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES: int = 9522

# Reverse Plato's Key 400g match IDs
REV_PROC_PART1_MATCH_ID: str = "match1_rev_procrustes_loop50m_scaled_r8_to_dense_vs_native"
REV_HAAR3_MATCH_ID: str = "match2_rev_haar3_loop50m_scaled_r8_to_dense_vs_native"
REV_PROC_PART2_MATCH_ID: str = "match1_rev_procrustes_loop50m_scaled_r8_to_dense_vs_native_part2"
REV_PROC_VS_DONOR_MATCH_ID: str = (
    "match2_rev_procrustes_loop50m_scaled_r8_to_dense_vs_native_loop50m_scaled"
)

# Model parameter counts for TPU #1B parameter-efficiency scaling
LOOP_1M_SCALED_PARAMS: int = 930_000
LOOP_50M_SCALED_PARAMS: int = 40_800_000


# ---------------------------------------------------------------------------
# 1. Pure Quantitative Helpers (Specificity, Wald Contrast, Parameter Efficiency)
# ---------------------------------------------------------------------------


def compute_reverse_geometric_specificity(
    *,
    procrustes_elo: float,
    procrustes_se: float,
    procrustes_score_rate: float,
    haar_elo: float,
    haar_se: float,
    haar_score_rate: float,
    procrustes_games: int,
    haar_games: int,
    label: str = "pooled_200g_procrustes_vs_100g_haar3",
) -> dict[str, Any]:
    """Quantify Reverse Geometric Specificity: ``Procrustes - Haar3`` Elo & Wald z-test."""
    p_elo = float(procrustes_elo)
    h_elo = float(haar_elo)
    spec_elo = round(p_elo - h_elo, 2)
    score_rate_diff = round(float(procrustes_score_rate) - float(haar_score_rate), 6)
    se_comb = float(math.hypot(float(procrustes_se), float(haar_se)))
    if se_comb > 1e-12:
        z_stat = float((p_elo - h_elo) / se_comb)
        p_two = float(math.erfc(abs(z_stat) / math.sqrt(2.0)))
    else:
        z_stat = 0.0
        p_two = 1.0

    return {
        "label": str(label),
        "procrustes_games": int(procrustes_games),
        "haar_games": int(haar_games),
        "procrustes_bt_elo": _normalize_zero(round(p_elo, 2)),
        "haar_bt_elo": _normalize_zero(round(h_elo, 2)),
        "specificity_elo_procrustes_minus_haar": _normalize_zero(spec_elo),
        "score_rate_delta_procrustes_minus_haar": _normalize_zero(score_rate_diff),
        "se_combined": round(se_comb, 2),
        "wald_z": round(z_stat, 4),
        "wald_p_two_sided": p_two,
        "specificity_confirmed": bool(spec_elo > 0.0 and p_two < 0.001),
    }


def compute_parameter_efficiency(
    *,
    bt_elo: float,
    params: int,
    label: str,
) -> dict[str, Any]:
    """Compute parameter-efficiency metrics for a model at a given Stockfish-17.1 BT Elo."""
    n_params = int(params)
    if n_params <= 1:
        raise ValueError(f"params must be > 1, got {params!r}")
    elo = float(bt_elo)
    log10_params = math.log10(float(n_params))
    params_m = float(n_params) / 1e6
    return {
        "label": str(label),
        "params": n_params,
        "params_millions": round(params_m, 4),
        "log10_params": round(log10_params, 6),
        "bt_elo": _normalize_zero(round(elo, 2)),
        "elo_per_log10_param": round(elo / log10_params, 2),
        "elo_per_million_params": round(elo / params_m, 2),
    }


def compute_elo_contrast(
    *,
    elo_a: float,
    se_a: float,
    elo_b: float,
    se_b: float,
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    """Compute exact Elo difference ``A - B``, combined SE, Wald z, and two-sided p-value."""
    diff = float(elo_a) - float(elo_b)
    se_comb = float(math.hypot(float(se_a), float(se_b)))
    if se_comb > 1e-12:
        z_stat = diff / se_comb
        p_two = float(math.erfc(abs(z_stat) / math.sqrt(2.0)))
    else:
        z_stat = 0.0
        p_two = 1.0
    return {
        "label_a": str(label_a),
        "label_b": str(label_b),
        "elo_a": _normalize_zero(round(float(elo_a), 2)),
        "elo_b": _normalize_zero(round(float(elo_b), 2)),
        "elo_delta_a_minus_b": _normalize_zero(round(diff, 2)),
        "se_combined": round(se_comb, 2),
        "wald_z": round(z_stat, 4),
        "wald_p_two_sided": p_two,
    }


# ---------------------------------------------------------------------------
# 2. 400-Game Live Reverse Plato's Key Super-Teacher Matrix
# ---------------------------------------------------------------------------


def _extract_fit_summary(fit_report: Mapping[str, Any]) -> dict[str, Any]:
    """Extract sanitized Procrustes fit & overlap audit metadata without filesystem paths."""
    if not fit_report:
        return {}
    rev_proc = fit_report.get("reverse_procrustes", {})
    audit = rev_proc.get("audit", {})
    overlap = fit_report.get("overlap_audit", {})
    return {
        "calib_n": int(fit_report.get("calib_n", 0)),
        "donor_model": str(fit_report.get("donor_model", "")),
        "donor_r": int(fit_report.get("donor_r", 0)),
        "dense_inject_layer": int(fit_report.get("dense_inject_layer", 0)),
        "linear_alpha": float(fit_report.get("linear_alpha", 0.0)),
        "fit_r2": round(float(rev_proc.get("fit_r2", 0.0)), 6),
        "fit_cosine": round(float(rev_proc.get("fit_cosine", 0.0)), 6),
        "scale": float(rev_proc.get("scale", 0.0)),
        "orthogonality_error": float(audit.get("orthogonality_error", 0.0)),
        "procrustes_audit_passed": bool(audit.get("passed", False)),
        "overlap_audit_passed": bool(overlap.get("passed", False)),
        "n_overlap_fen4": int(overlap.get("n_overlap_fen4", 0)),
        "fast_l12_parity_max_abs_diff": float(fit_report.get("fast_l12_parity_max_abs_diff", 0.0)),
        "self_graft_dense_l12_ref_max_abs_diff": float(
            fit_report.get("self_graft_dense_l12_ref_max_abs_diff", 0.0)
        ),
        "self_graft_dense_l12_fast_max_abs_diff": float(
            fit_report.get("self_graft_dense_l12_fast_max_abs_diff", 0.0)
        ),
    }


def analyze_reverse_platos_400g_matrix(
    part1_dir: Path,
    part2_dir: Path,
    *,
    expected_match_games: int = 100,
    seed: int = 20261243,
) -> dict[str, Any]:
    """Forensically analyze the 400-game Reverse Plato's Key Super-Teacher Matrix.

    Pools Part 1 (``pairs 0..49``, 100g) and Part 2 (``pairs 50..99``, 100g) of
    ``RevProcrustes(loop_50m_scaled r=8 -> Dense-58M L12, a=0.6)`` vs ``Dense-58M``,
    audits ``0`` pair overlap, compares against 100g ``RevHaar3`` vs ``Dense-58M`` for
    Reverse Geometric Specificity, and evaluates 100g ``RevProcrustes`` vs Native
    ``loop_50m_scaled`` donor for the Donor-Recipient Interpolation Law.
    """
    p1_summary = json.loads((part1_dir / "h2h_summary.json").read_text(encoding="utf-8"))
    p2_summary = json.loads((part2_dir / "h2h_summary.json").read_text(encoding="utf-8"))

    fit1_path = part1_dir / "platos_key_fit_report.json"
    fit2_path = part2_dir / "platos_key_fit_report.json"
    fit1 = json.loads(fit1_path.read_text(encoding="utf-8")) if fit1_path.is_file() else {}
    fit2 = json.loads(fit2_path.read_text(encoding="utf-8")) if fit2_path.is_file() else {}

    m1_p1 = p1_summary["matches"][REV_PROC_PART1_MATCH_ID]
    m2_haar = p1_summary["matches"][REV_HAAR3_MATCH_ID]
    m1_p2 = p2_summary["matches"][REV_PROC_PART2_MATCH_ID]
    m2_donor = p2_summary["matches"][REV_PROC_VS_DONOR_MATCH_ID]

    a_p1 = analyze_single_phase24_match(
        m1_p1,
        pgn_path=part1_dir / f"{REV_PROC_PART1_MATCH_ID}.pgn",
        jsonl_path=part1_dir / f"{REV_PROC_PART1_MATCH_ID}_plies.jsonl",
        expected_games=expected_match_games,
        seed=seed,
    )
    a_haar = analyze_single_phase24_match(
        m2_haar,
        pgn_path=part1_dir / f"{REV_HAAR3_MATCH_ID}.pgn",
        jsonl_path=part1_dir / f"{REV_HAAR3_MATCH_ID}_plies.jsonl",
        expected_games=expected_match_games,
        seed=seed + 1,
    )
    a_p2 = analyze_single_phase24_match(
        m1_p2,
        pgn_path=part2_dir / f"{REV_PROC_PART2_MATCH_ID}.pgn",
        jsonl_path=part2_dir / f"{REV_PROC_PART2_MATCH_ID}_plies.jsonl",
        expected_games=expected_match_games,
        seed=seed + 2,
    )
    a_donor = analyze_single_phase24_match(
        m2_donor,
        pgn_path=part2_dir / f"{REV_PROC_VS_DONOR_MATCH_ID}.pgn",
        jsonl_path=part2_dir / f"{REV_PROC_VS_DONOR_MATCH_ID}_plies.jsonl",
        expected_games=expected_match_games,
        seed=seed + 3,
    )

    # Disjointness audit between Part 1 (0..49) and Part 2 (50..99)
    idx_p1 = sorted(int(i) for i in m1_p1.get("completed_pair_indices", []))
    idx_p2 = sorted(int(i) for i in m1_p2.get("completed_pair_indices", []))
    overlap = sorted(set(idx_p1) & set(idx_p2))
    union = sorted(set(idx_p1) | set(idx_p2))
    expected_pairs_per_part = expected_match_games // 2
    expected_total_pairs = expected_pairs_per_part * 2
    pair_disjoint_ok = bool(
        len(overlap) == 0
        and len(idx_p1) == expected_pairs_per_part
        and len(idx_p2) == expected_pairs_per_part
        and union == list(range(expected_total_pairs))
    )

    # Pool Part 1 + Part 2 (200g RevProcrustes vs Dense-58M)
    rec_p1 = extract_pair_records_from_match(m1_p1, pair_key_prefix="p1_")
    rec_p2 = extract_pair_records_from_match(m1_p2, pair_key_prefix="p2_")
    pooled_proc_stats = compute_pair_pool_statistics(
        rec_p1 + rec_p2,
        opponent_name=str(m1_p1.get("player_b_id", "native_dense58m")),
        n_boot=2000,
        n_perm=100000,
        seed=seed + 10,
    )
    pooled_proc_games = list(m1_p1.get("games", [])) + list(m1_p2.get("games", []))
    pooled_proc_color = compute_color_split(pooled_proc_games)
    pooled_proc_terms = compute_termination_and_length_breakdown(pooled_proc_games)

    pooled_proc_headline = _format_pool_headline(
        pooled_proc_stats,
        color_split=pooled_proc_color,
        terminations=pooled_proc_terms,
        forensic_passed=bool(
            a_p1["forensic_replay"]["passed"]
            and a_p2["forensic_replay"]["passed"]
            and pair_disjoint_ok
        ),
        pgn_jsonl_aligned=bool(
            a_p1["ply_telemetry"]["pgn_alignment"]["passed"]
            and a_p2["ply_telemetry"]["pgn_alignment"]["passed"]
        ),
        extra={
            "pair_overlap_count": len(overlap),
            "pair_disjoint_verified": pair_disjoint_ok,
        },
    )

    # Individual match headlines
    def _single_headline(analysis: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
        games = list(payload.get("games", []))
        return _format_pool_headline(
            analysis["recomputed_stats"],
            color_split=compute_color_split(games),
            terminations=compute_termination_and_length_breakdown(games),
            forensic_passed=bool(analysis["forensic_replay"]["passed"]),
            pgn_jsonl_aligned=bool(analysis["ply_telemetry"]["pgn_alignment"]["passed"]),
        )

    part1_proc_headline = _single_headline(a_p1, m1_p1)
    part2_proc_headline = _single_headline(a_p2, m1_p2)
    haar3_headline = _single_headline(a_haar, m2_haar)
    vs_donor_headline = _single_headline(a_donor, m2_donor)

    # Reverse Geometric Specificity (Procrustes - Haar3)
    specificity_pooled = compute_reverse_geometric_specificity(
        procrustes_elo=float(pooled_proc_headline["bt_elo"]),
        procrustes_se=float(pooled_proc_headline["bt_std_error"]),
        procrustes_score_rate=float(pooled_proc_headline["score_rate_a"]),
        haar_elo=float(haar3_headline["bt_elo"]),
        haar_se=float(haar3_headline["bt_std_error"]),
        haar_score_rate=float(haar3_headline["score_rate_a"]),
        procrustes_games=int(pooled_proc_headline["total_games"]),
        haar_games=int(haar3_headline["total_games"]),
        label="pooled_200g_rev_procrustes_minus_100g_rev_haar3",
    )
    specificity_part1_matched = compute_reverse_geometric_specificity(
        procrustes_elo=float(part1_proc_headline["bt_elo"]),
        procrustes_se=float(part1_proc_headline["bt_std_error"]),
        procrustes_score_rate=float(part1_proc_headline["score_rate_a"]),
        haar_elo=float(haar3_headline["bt_elo"]),
        haar_se=float(haar3_headline["bt_std_error"]),
        haar_score_rate=float(haar3_headline["score_rate_a"]),
        procrustes_games=int(part1_proc_headline["total_games"]),
        haar_games=int(haar3_headline["total_games"]),
        label="part1_matched_100g_rev_procrustes_minus_100g_rev_haar3",
    )

    # Honest Donor-Recipient Interpolation Law assessment
    vs_recipient_elo = float(pooled_proc_headline["bt_elo"])
    vs_donor_elo = float(vs_donor_headline["bt_elo"])
    interpolation_law = {
        "donor_model": "loop_50m_scaled (40.8M, r=8)",
        "recipient_model": "Dense-58M (58.2M, L12, alpha=0.6)",
        "grafted_vs_native_recipient_200g_bt_elo": _normalize_zero(round(vs_recipient_elo, 2)),
        "grafted_vs_native_donor_100g_bt_elo": _normalize_zero(round(vs_donor_elo, 2)),
        "strictly_beats_native_recipient": bool(vs_recipient_elo > 0.0),
        "exceeds_native_donor_super_teacher": bool(vs_donor_elo > 0.0),
        "interpolation_regime_confirmed": bool(vs_recipient_elo > 0.0 and vs_donor_elo <= 0.0),
        "verdict": (
            "donor_recipient_interpolation_confirmed"
            if (vs_recipient_elo > 0.0 and vs_donor_elo <= 0.0)
            else (
                "super_teacher_exceeded_donor"
                if (vs_recipient_elo > 0.0 and vs_donor_elo > 0.0)
                else "non_positive_transfer"
            )
        ),
    }

    forensic_totals = _aggregate_forensic_totals([a_p1, a_haar, a_p2, a_donor])
    forensic_totals["part1_part2_pair_overlap"] = len(overlap)
    forensic_totals["pair_disjoint_verified"] = pair_disjoint_ok
    forensic_totals["passed"] = bool(
        forensic_totals["passed"]
        and pair_disjoint_ok
        and int(forensic_totals["total_pgn_games_replayed"]) == EXPECTED_NEW_REVERSE_400G_GAMES
    )

    return {
        "part1_kernel_id": str(p1_summary.get("kernel_id", "")),
        "part2_kernel_id": str(p2_summary.get("kernel_id", "")),
        "donor_model": str(p1_summary.get("donor_model", "loop_50m_scaled")),
        "donor_r": int(p1_summary.get("donor_r", 8)),
        "dense_inject_layer": int(p1_summary.get("dense_inject_layer", 12)),
        "linear_alpha": float(p1_summary.get("linear_alpha", 0.6)),
        "fit_part1": _extract_fit_summary(fit1),
        "fit_part2": _extract_fit_summary(fit2),
        "forensic_totals_400g": forensic_totals,
        "pooled_rev_procrustes_vs_dense58m_200g": pooled_proc_headline,
        "part1_rev_procrustes_vs_dense58m_100g": part1_proc_headline,
        "part2_rev_procrustes_vs_dense58m_100g": part2_proc_headline,
        "rev_haar3_vs_dense58m_100g": haar3_headline,
        "rev_procrustes_vs_native_donor_100g": vs_donor_headline,
        "reverse_geometric_specificity_pooled": specificity_pooled,
        "reverse_geometric_specificity_part1_matched": specificity_part1_matched,
        "donor_recipient_interpolation_law": interpolation_law,
    }


# ---------------------------------------------------------------------------
# 3. 560-Game TPU #1B Stockfish-17.1 Strict-FIDE Elo Ladder Closure
# ---------------------------------------------------------------------------


def _normalize_sf_games_for_split(games: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Adapt Stockfish ladder game dicts to ``compute_color_split`` / termination schema."""
    adapted: list[dict[str, Any]] = []
    for g in games:
        adapted.append(
            {
                "player_a_color": str(g.get("model_color", g.get("player_a_color", ""))),
                "player_a_score": float(g.get("model_score", g.get("player_a_score", 0.5))),
                "plies": int(g.get("plies", 0)),
                "termination": str(g.get("termination", "unknown")),
            }
        )
    return adapted


def analyze_single_sf171_elo_ladder(
    ladder_dir: Path,
    *,
    ladder_id: str,
    model_params: int,
    expected_total_games: int | None = None,
    seed: int = 20261243,
) -> dict[str, Any]:
    """Replay all per-anchor PGNs of a Stockfish-17.1 Elo ladder and recompute multi-anchor BT."""
    summary = json.loads((ladder_dir / "stockfish_match.json").read_text(encoding="utf-8"))
    model_label = str(summary["model_label"])
    max_plies = int(summary.get("max_plies", 400))
    per_anchor_raw = list(summary.get("per_anchor", []))
    if not per_anchor_raw:
        raise ValueError(f"No per_anchor entries found in {ladder_dir / 'stockfish_match.json'}")

    opp_results: list[OpponentMatchResult] = []
    per_anchor_out: list[dict[str, Any]] = []
    all_games_adapted: list[dict[str, Any]] = []
    total_pentanomial: Counter[str] = Counter()

    total_replayed = 0
    total_illegal = 0
    total_twofold = 0
    total_hm99 = 0
    total_mismatches = 0
    total_dup_slots = 0
    total_unidentified = 0
    total_max_plies_cap = 0
    all_anchors_passed = True

    total_wins = 0
    total_draws = 0
    total_losses = 0
    total_score = 0.0
    total_model_moves = 0
    weighted_model_ms = 0.0

    for a_idx, anchor in enumerate(per_anchor_raw):
        anchor_id = str(anchor["anchor_id"])
        eff_elo = int(anchor.get("effective_sf_elo", anchor["requested_sf_elo"]))
        exp_anchor_games = int(anchor["total_games"])
        pgn_path = ladder_dir / anchor_id / "stockfish_match.pgn"
        if not pgn_path.is_file():
            raise FileNotFoundError(f"Missing anchor PGN: {pgn_path}")

        replay = forensic_replay_pgn(
            pgn_path,
            arm_a_token=model_label,
            max_plies=max_plies,
            expected_games=exp_anchor_games,
        )
        replayed_games = replay["games"]
        replayed_scores = tuple(float(g["arm_a_score"]) for g in replayed_games)
        replayed_score_sum = float(sum(replayed_scores))
        reported_score_sum = float(anchor["score"])
        score_aligned = abs(replayed_score_sum - reported_score_sum) < 1e-9

        # Reconstruct pair outcomes from replayed PGN games grouped by pair_idx
        by_pair: dict[int, list[float]] = {}
        for g in replayed_games:
            by_pair.setdefault(int(g["pair_idx"]), []).append(float(g["arm_a_score"]))
        pair_scores: list[float] = []
        anchor_pent: Counter[str] = Counter()
        for pidx in sorted(by_pair.keys()):
            ps = by_pair[pidx]
            if len(ps) == 2:
                s = float(ps[0] + ps[1])
                pair_scores.append(s)
                if s == 0.0:
                    anchor_pent["LL"] += 1
                elif s == 0.5:
                    anchor_pent["LD"] += 1
                elif s == 1.0:
                    anchor_pent["WL_DD"] += 1
                elif s == 1.5:
                    anchor_pent["WD"] += 1
                elif s == 2.0:
                    anchor_pent["WW"] += 1
        total_pentanomial.update(anchor_pent)

        wins = sum(1 for s in replayed_scores if s == 1.0)
        draws = sum(1 for s in replayed_scores if s == 0.5)
        losses = sum(1 for s in replayed_scores if s == 0.0)
        n_g = len(replayed_scores)

        opp_res = OpponentMatchResult(
            opponent=f"sf_uci_{eff_elo}",
            anchor_elo=float(eff_elo),
            outcomes=replayed_scores,
            pair_outcomes=tuple(pair_scores) if pair_scores else None,
        )
        opp_results.append(opp_res)

        single_bt = estimate_bradley_terry_elo(
            [opp_res], n_bootstrap=2000, ci_level=0.95, seed=seed + 100 + a_idx
        )

        anchor_passed = bool(replay["passed"] and score_aligned)
        all_anchors_passed = bool(all_anchors_passed and anchor_passed)

        total_replayed += int(replay["total_pgn_games_replayed"])
        total_illegal += int(replay["illegal_moves"])
        total_twofold += int(replay["forced_twofold_draws"])
        total_hm99 += int(replay["forced_hm99_draws"])
        total_mismatches += int(replay["result_mismatches"])
        total_dup_slots += int(replay["duplicate_slot_violations"])
        total_unidentified += int(replay["unidentified_games"])
        total_max_plies_cap += int(replay["max_plies_cap_games"])

        total_wins += wins
        total_draws += draws
        total_losses += losses
        total_score += replayed_score_sum

        tel = anchor.get("telemetry", {})
        m_moves = int(tel.get("model_total_moves", 0))
        m_ms = float(tel.get("model_mean_ms_per_move", 0.0))
        total_model_moves += m_moves
        weighted_model_ms += m_moves * m_ms

        all_games_adapted.extend(_normalize_sf_games_for_split(anchor.get("games", [])))

        per_anchor_out.append(
            {
                "anchor_id": anchor_id,
                "effective_sf_elo": eff_elo,
                "games": n_g,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "wdl": f"{wins}-{draws}-{losses}",
                "score": replayed_score_sum,
                "score_rate": round(replayed_score_sum / n_g, 6) if n_g > 0 else 0.0,
                "single_anchor_bt_elo": _normalize_zero(round(float(single_bt.elo), 2)),
                "single_anchor_bt_ci95": [
                    _normalize_zero(round(float(single_bt.ci_low), 2)),
                    _normalize_zero(round(float(single_bt.ci_high), 2)),
                ],
                "pentanomial": {
                    k: int(anchor_pent.get(k, 0)) for k in ("LL", "LD", "WL_DD", "WD", "WW")
                },
                "forensic_passed": anchor_passed,
                "score_aligned_with_json": score_aligned,
                "mean_plies": round(float(replay["mean_plies"]), 2),
                "model_mean_ms_per_move": round(m_ms, 2),
            }
        )

    # Multi-anchor Bradley-Terry MLE + 95% pair-stratified bootstrap CI
    multi_bt = estimate_bradley_terry_elo(opp_results, n_bootstrap=2000, ci_level=0.95, seed=seed)
    reported_bt = summary.get("bradley_terry", {})
    reported_elo = float(reported_bt.get("elo", multi_bt.elo))
    bt_abs_diff = round(abs(float(multi_bt.elo) - reported_elo), 4)

    color_split = compute_color_split(all_games_adapted)
    terminations = compute_termination_and_length_breakdown(all_games_adapted)
    param_eff = compute_parameter_efficiency(
        bt_elo=float(multi_bt.elo),
        params=model_params,
        label=ladder_id,
    )

    expected_ok = True if expected_total_games is None else (total_replayed == expected_total_games)
    forensic_totals = {
        "total_pgn_games_replayed": total_replayed,
        "illegal_moves": total_illegal,
        "forced_twofold_draws": total_twofold,
        "forced_hm99_draws": total_hm99,
        "result_mismatches": total_mismatches,
        "duplicate_slot_violations": total_dup_slots,
        "unidentified_games": total_unidentified,
        "max_plies_cap_games": total_max_plies_cap,
        "passed": bool(
            all_anchors_passed
            and expected_ok
            and total_illegal == 0
            and total_twofold == 0
            and total_hm99 == 0
            and total_mismatches == 0
            and total_dup_slots == 0
            and total_unidentified == 0
        ),
    }

    mean_model_ms = (
        round(weighted_model_ms / total_model_moves, 2) if total_model_moves > 0 else 0.0
    )

    return {
        "ladder_id": str(ladder_id),
        "kernel_id": str(summary.get("kernel_id", "")),
        "model_label": model_label,
        "model_preset": str(summary.get("model_preset", "")),
        "model_loop_regime": str(summary.get("model_loop_regime", "")),
        "model_loops": int(summary.get("model_loops", 8)),
        "model_nodes": int(summary.get("model_nodes", 1)),
        "model_params": int(model_params),
        "stockfish_id": str(summary.get("stockfish_id", "Stockfish 17.1")),
        "stockfish_movetime_sec": float(summary.get("stockfish_movetime_sec", 0.05)),
        "requested_sf_elos": [int(e) for e in summary.get("requested_sf_elos", [])],
        "total_games": total_replayed,
        "wins": total_wins,
        "draws": total_draws,
        "losses": total_losses,
        "wdl": f"{total_wins}-{total_draws}-{total_losses}",
        "score": float(total_score),
        "score_rate": round(total_score / total_replayed, 6) if total_replayed > 0 else 0.0,
        "bt_elo": _normalize_zero(round(float(multi_bt.elo), 2)),
        "bt_elo_ci95": [
            _normalize_zero(round(float(multi_bt.ci_low), 2)),
            _normalize_zero(round(float(multi_bt.ci_high), 2)),
        ],
        "bt_std_error": round(float(multi_bt.std_error), 2),
        "reported_bt_elo": _normalize_zero(round(reported_elo, 2)),
        "bt_elo_recomputed_vs_reported_abs_diff": bt_abs_diff,
        "regularized": bool(multi_bt.regularized),
        "bound_type": str(multi_bt.bound_type),
        "pentanomial": {
            k: int(total_pentanomial.get(k, 0)) for k in ("LL", "LD", "WL_DD", "WD", "WW")
        },
        "color_split": color_split,
        "terminations": terminations["termination_counts"],
        "mean_plies": round(float(terminations["game_lengths"]["all"]["mean"]), 2),
        "model_mean_ms_per_move": mean_model_ms,
        "parameter_efficiency": param_eff,
        "per_anchor": per_anchor_out,
        "forensic_totals": forensic_totals,
    }


def analyze_tpu_p1b_sf171_elo_ladders_560g(
    loop1m_n1_dir: Path,
    loop1m_mcts32_dir: Path,
    loop50m_n1_dir: Path,
    *,
    expected_1m_n1_games: int = 200,
    expected_1m_mcts32_games: int = 160,
    expected_50m_n1_games: int = 200,
    seed: int = 20261243,
) -> dict[str, Any]:
    """Forensically analyze all 560g of TPU #1B Stockfish-17.1 Strict-FIDE Elo ladders."""
    l_1m_n1 = analyze_single_sf171_elo_ladder(
        loop1m_n1_dir,
        ladder_id="loop_1m_scaled_pln_n1",
        model_params=LOOP_1M_SCALED_PARAMS,
        expected_total_games=expected_1m_n1_games,
        seed=seed + 20,
    )
    l_1m_mcts32 = analyze_single_sf171_elo_ladder(
        loop1m_mcts32_dir,
        ladder_id="loop_1m_scaled_pln_mcts32",
        model_params=LOOP_1M_SCALED_PARAMS,
        expected_total_games=expected_1m_mcts32_games,
        seed=seed + 30,
    )
    l_50m_n1 = analyze_single_sf171_elo_ladder(
        loop50m_n1_dir,
        ladder_id="loop_50m_scaled_n1",
        model_params=LOOP_50M_SCALED_PARAMS,
        expected_total_games=expected_50m_n1_games,
        seed=seed + 40,
    )

    # Search scaling gain on 0.93M: MCTS-32 vs N=1
    mcts32_gain_1m = compute_elo_contrast(
        elo_a=float(l_1m_mcts32["bt_elo"]),
        se_a=float(l_1m_mcts32["bt_std_error"]),
        elo_b=float(l_1m_n1["bt_elo"]),
        se_b=float(l_1m_n1["bt_std_error"]),
        label_a="loop_1m_scaled_pln_mcts32",
        label_b="loop_1m_scaled_pln_n1",
    )
    mcts32_gain_1m["elo_per_node_doubling"] = round(
        float(mcts32_gain_1m["elo_delta_a_minus_b"]) / math.log2(32.0), 2
    )

    # Parameter scaling gain at N=1: 40.8M vs 0.93M
    param_scaling_n1 = compute_elo_contrast(
        elo_a=float(l_50m_n1["bt_elo"]),
        se_a=float(l_50m_n1["bt_std_error"]),
        elo_b=float(l_1m_n1["bt_elo"]),
        se_b=float(l_1m_n1["bt_std_error"]),
        label_a="loop_50m_scaled_n1",
        label_b="loop_1m_scaled_pln_n1",
    )
    param_ratio = float(LOOP_50M_SCALED_PARAMS) / float(LOOP_1M_SCALED_PARAMS)
    param_doublings = math.log2(param_ratio)
    param_scaling_n1["param_ratio_50m_over_1m"] = round(param_ratio, 2)
    param_scaling_n1["param_doublings"] = round(param_doublings, 4)
    param_scaling_n1["elo_per_param_doubling"] = round(
        float(param_scaling_n1["elo_delta_a_minus_b"]) / param_doublings, 2
    )

    # Search-vs-Scale equivalence: 0.93M MCTS-32 vs 40.8M N=1
    search_vs_scale = compute_elo_contrast(
        elo_a=float(l_1m_mcts32["bt_elo"]),
        se_a=float(l_1m_mcts32["bt_std_error"]),
        elo_b=float(l_50m_n1["bt_elo"]),
        se_b=float(l_50m_n1["bt_std_error"]),
        label_a="loop_1m_scaled_pln_mcts32",
        label_b="loop_50m_scaled_n1",
    )
    n1_gap = float(param_scaling_n1["elo_delta_a_minus_b"])
    mcts_gain = float(mcts32_gain_1m["elo_delta_a_minus_b"])
    search_vs_scale["param_gap_recovered_pct_by_mcts32"] = (
        round((mcts_gain / n1_gap) * 100.0, 2) if n1_gap > 1e-12 else 0.0
    )

    # Aggregate 560g forensic totals
    f_list = [
        l_1m_n1["forensic_totals"],
        l_1m_mcts32["forensic_totals"],
        l_50m_n1["forensic_totals"],
    ]
    total_games = sum(int(f["total_pgn_games_replayed"]) for f in f_list)
    total_illegal = sum(int(f["illegal_moves"]) for f in f_list)
    total_twofold = sum(int(f["forced_twofold_draws"]) for f in f_list)
    total_hm99 = sum(int(f["forced_hm99_draws"]) for f in f_list)
    total_mismatches = sum(int(f["result_mismatches"]) for f in f_list)
    total_dup_slots = sum(int(f["duplicate_slot_violations"]) for f in f_list)
    total_unidentified = sum(int(f["unidentified_games"]) for f in f_list)
    expected_sum = expected_1m_n1_games + expected_1m_mcts32_games + expected_50m_n1_games

    forensic_totals_560g = {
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
        "forensic_totals_560g": forensic_totals_560g,
        "loop_1m_scaled_pln_n1_200g": l_1m_n1,
        "loop_1m_scaled_pln_mcts32_160g": l_1m_mcts32,
        "loop_50m_scaled_n1_200g": l_50m_n1,
        "mcts32_search_scaling_gain_1m": mcts32_gain_1m,
        "parameter_scaling_n1_50m_vs_1m": param_scaling_n1,
        "search_vs_scale_1m_mcts32_vs_50m_n1": search_vs_scale,
    }


# ---------------------------------------------------------------------------
# 4. Cumulative Strict-FIDE Ledger (9,522g) & Compact Summary
# ---------------------------------------------------------------------------


def build_strict_fide_ledger_verification_interp43(
    *,
    reverse_400g_forensic: Mapping[str, Any],
    sf_ladders_560g_forensic: Mapping[str, Any],
    prior_games: int = PRIOR_STRICT_FIDE_GAMES,
    prior_violations: int = PRIOR_STRICT_FIDE_VIOLATIONS,
) -> dict[str, Any]:
    """Verify cumulative Strict-FIDE ledger: 8,562 prior + 960 new = 9,522 games, 0 violations."""
    suites = [reverse_400g_forensic, sf_ladders_560g_forensic]
    new_rev = int(reverse_400g_forensic["total_pgn_games_replayed"])
    new_sf = int(sf_ladders_560g_forensic["total_pgn_games_replayed"])
    new_total = new_rev + new_sf

    new_illegal = sum(int(s["illegal_moves"]) for s in suites)
    new_twofold = sum(int(s["forced_twofold_draws"]) for s in suites)
    new_hm99 = sum(int(s["forced_hm99_draws"]) for s in suites)
    new_mismatches = sum(int(s["result_mismatches"]) for s in suites)
    new_violations = new_illegal + new_twofold + new_hm99 + new_mismatches
    pair_overlap = int(reverse_400g_forensic.get("part1_part2_pair_overlap", 0))

    cumulative_games = int(prior_games) + new_total
    cumulative_violations = int(prior_violations) + new_violations
    all_passed = all(bool(s["passed"]) for s in suites)

    return {
        "prior_verified_games": int(prior_games),
        "prior_violations": int(prior_violations),
        "new_reverse_platos_400g_games": new_rev,
        "new_sf171_elo_ladders_560g_games": new_sf,
        "new_interp43_total_games": new_total,
        "new_illegal_moves": new_illegal,
        "new_forced_twofold_draws": new_twofold,
        "new_forced_hm99_draws": new_hm99,
        "new_result_mismatches": new_mismatches,
        "part1_part2_pair_overlap": pair_overlap,
        "new_violations": new_violations,
        "cumulative_strict_fide_games": cumulative_games,
        "cumulative_violations": cumulative_violations,
        "all_suites_forensic_passed": all_passed,
        "passed": bool(
            cumulative_games == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES
            and new_total == EXPECTED_NEW_INTERP43_GAMES
            and cumulative_violations == 0
            and pair_overlap == 0
            and all_passed
        ),
    }


def _compact_ladder_headline(ladder: Mapping[str, Any]) -> dict[str, Any]:
    """Extract a compact headline dict for one Stockfish-17.1 Elo ladder."""
    return {
        "ladder_id": str(ladder["ladder_id"]),
        "model_label": str(ladder["model_label"]),
        "model_params": int(ladder["model_params"]),
        "model_nodes": int(ladder["model_nodes"]),
        "requested_sf_elos": list(ladder["requested_sf_elos"]),
        "total_games": int(ladder["total_games"]),
        "wdl": str(ladder["wdl"]),
        "score": float(ladder["score"]),
        "score_rate": float(ladder["score_rate"]),
        "bt_elo": float(ladder["bt_elo"]),
        "bt_elo_ci95": list(ladder["bt_elo_ci95"]),
        "bt_std_error": float(ladder["bt_std_error"]),
        "bt_elo_recomputed_vs_reported_abs_diff": float(
            ladder["bt_elo_recomputed_vs_reported_abs_diff"]
        ),
        "pentanomial": dict(ladder["pentanomial"]),
        "mean_plies": float(ladder["mean_plies"]),
        "model_mean_ms_per_move": float(ladder["model_mean_ms_per_move"]),
        "parameter_efficiency": dict(ladder["parameter_efficiency"]),
        "per_anchor": [
            {
                "effective_sf_elo": int(a["effective_sf_elo"]),
                "games": int(a["games"]),
                "wdl": str(a["wdl"]),
                "score": float(a["score"]),
                "score_rate": float(a["score_rate"]),
                "single_anchor_bt_elo": float(a["single_anchor_bt_elo"]),
                "forensic_passed": bool(a["forensic_passed"]),
            }
            for a in ladder["per_anchor"]
        ],
        "forensic_passed": bool(ladder["forensic_totals"]["passed"]),
    }


def build_compact_interp43_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact, self-contained summary JSON for INTERP #43 (0 devbox paths, 0 NaN/Inf)."""
    rev = report["reverse_platos_400g_matrix"]
    sf = report["tpu_p1b_sf171_elo_ladders_560g"]
    ledger = report["strict_fide_ledger"]

    return {
        "schema_version": "interp43_v1",
        "analysis": "INTERP #43",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "strict_fide_ledger": dict(ledger),
        "reverse_platos_400g_matrix": {
            "donor_model": str(rev["donor_model"]),
            "donor_r": int(rev["donor_r"]),
            "dense_inject_layer": int(rev["dense_inject_layer"]),
            "linear_alpha": float(rev["linear_alpha"]),
            "pooled_rev_procrustes_vs_dense58m_200g": dict(
                rev["pooled_rev_procrustes_vs_dense58m_200g"]
            ),
            "part1_rev_procrustes_vs_dense58m_100g": dict(
                rev["part1_rev_procrustes_vs_dense58m_100g"]
            ),
            "part2_rev_procrustes_vs_dense58m_100g": dict(
                rev["part2_rev_procrustes_vs_dense58m_100g"]
            ),
            "rev_haar3_vs_dense58m_100g": dict(rev["rev_haar3_vs_dense58m_100g"]),
            "rev_procrustes_vs_native_donor_100g": dict(rev["rev_procrustes_vs_native_donor_100g"]),
            "reverse_geometric_specificity_pooled": dict(
                rev["reverse_geometric_specificity_pooled"]
            ),
            "reverse_geometric_specificity_part1_matched": dict(
                rev["reverse_geometric_specificity_part1_matched"]
            ),
            "donor_recipient_interpolation_law": dict(rev["donor_recipient_interpolation_law"]),
        },
        "tpu_p1b_sf171_elo_ladders_560g": {
            "loop_1m_scaled_pln_n1_200g": _compact_ladder_headline(
                sf["loop_1m_scaled_pln_n1_200g"]
            ),
            "loop_1m_scaled_pln_mcts32_160g": _compact_ladder_headline(
                sf["loop_1m_scaled_pln_mcts32_160g"]
            ),
            "loop_50m_scaled_n1_200g": _compact_ladder_headline(sf["loop_50m_scaled_n1_200g"]),
            "mcts32_search_scaling_gain_1m": dict(sf["mcts32_search_scaling_gain_1m"]),
            "parameter_scaling_n1_50m_vs_1m": dict(sf["parameter_scaling_n1_50m_vs_1m"]),
            "search_vs_scale_1m_mcts32_vs_50m_n1": dict(sf["search_vs_scale_1m_mcts32_vs_50m_n1"]),
        },
        "wall_sec": float(report.get("wall_sec", 0.0)),
    }
