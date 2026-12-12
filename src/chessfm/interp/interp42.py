"""INTERP #42: 200-Game MCTS-Search & Scale-Boundary Forensic Closure.

Pure, deterministic float64 analysis library supporting:
1. **Pooled 100-Game Root-Grafted Plato's Key MCTS-32 (Chunk 1 + Chunk 2, pairs 0..49)**:
   - Pools C1 (``pairs 0..24``, 50g) and C2 (``pairs 25..49``, 50g), verifies ``0`` pair
     overlap and exact ``0..49`` coverage, replays all 100 PGNs under Strict-FIDE
     (``0`` illegal moves, ``0`` forced twofold draws, ``0`` forced hm99 draws, ``0``
     result mismatches, 1-to-1 PGN-to-JSONL move alignment).
   - Computes exact WDL, Bradley-Terry Elo + 95% bootstrap CI, pentanomial buckets,
     opening-pair permutation p-values, SPRT(0, +50) LLR, color split, termination
     breakdown, and MCTS node/donor telemetry.
   - Quantifies **MCTS-32 lookahead absorption** relative to N=1 Plato's Key baselines
     read directly from INTERP #31 (200g pooled ``+38.37 Elo``, 100g Always-On
     ``+45.42 Elo``) and INTERP #41 (300g pooled ``+33.69 Elo``).
2. **100-Game 50M Platonic Safety CB MCTS-16 & Capability-Gap Scaling Law**:
   - Replays all 100 PGNs (``50g`` vs ``Uniform-MCTS4`` + ``50g`` vs ``Entropy-CB``)
     under Strict-FIDE with 1-to-1 PGN-to-JSONL move alignment.
   - Extracts live telemetry (trigger rate, mean nodes/move, node savings vs
     ``Uniform-MCTS4`` and ``Entropy-CB``, donor calls, latency), exact WDL, BT Elo +
     95% CI, pentanomial, permutation p-values, and SPRT(0, +50) LLR.
   - Compares side-by-side against the 1M 400g Platonic Safety CB triple lock (from
     INTERP #39) and ``graft_reject_prob`` blunder-oracle AUROC (from INTERP #28:
     ``0.7039`` at 1M vs ``0.6349`` at 50M) to formalize the **Capability-Gap Scaling
     Law for Platonic Safety Circuit Breakers**.
3. **Cumulative 8,562-Game Strict-FIDE Ledger Verification**:
   - Verifies ``8,362`` prior (INTERP #41) + ``200`` new = ``8,562`` Strict-FIDE games
     with ``0`` violations.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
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

# Prior strict-FIDE ledger baseline (from INTERP #41)
PRIOR_STRICT_FIDE_GAMES: int = 8362
PRIOR_STRICT_FIDE_VIOLATIONS: int = 0
EXPECTED_NEW_PHASE27_GAMES: int = 200
EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES: int = 8562

# Match IDs
ROOT_GRAFT_MCTS32_C1_MATCH_ID: str = "root_graft_platos_mcts32_vs_native_loop50m_mcts32_c1"
ROOT_GRAFT_MCTS32_C2_MATCH_ID: str = "root_graft_platos_mcts32_vs_native_loop50m_mcts32_c2"
SAFETY_CB_50M_MATCH_1: str = "match1_platonic_cb_vs_uniform_mcts4"
SAFETY_CB_50M_MATCH_2: str = "match2_platonic_cb_vs_entropy_cb"


# ---------------------------------------------------------------------------
# 1. Pure Quantitative Helpers (MCTS Absorption & Node Savings)
# ---------------------------------------------------------------------------


def compute_mcts_lookahead_absorption(
    mcts_elo: float,
    *,
    baseline_n1_elo: float,
    baseline_label: str,
    baseline_games: int | None = None,
) -> dict[str, Any]:
    """Quantify how much of an N=1 Plato's Key Elo gain is absorbed by MCTS lookahead.

    ``retention_ratio = mcts_elo / baseline_n1_elo`` and
    ``absorption_ratio = 1.0 - retention_ratio`` when ``baseline_n1_elo > 0``.
    """
    m_elo = float(mcts_elo)
    b_elo = float(baseline_n1_elo)
    delta = round(m_elo - b_elo, 2)
    if b_elo > 1e-12:
        retention_ratio = float(m_elo / b_elo)
        absorption_ratio = float(1.0 - retention_ratio)
        retention_pct = round(retention_ratio * 100.0, 2)
        absorption_pct = round(absorption_ratio * 100.0, 2)
    else:
        retention_ratio = 0.0
        absorption_ratio = 0.0
        retention_pct = 0.0
        absorption_pct = 0.0

    out: dict[str, Any] = {
        "baseline_label": str(baseline_label),
        "baseline_n1_elo": round(b_elo, 2),
        "mcts32_elo": round(m_elo, 2),
        "elo_delta_mcts_minus_n1": _normalize_zero(delta),
        "retention_ratio": round(retention_ratio, 4),
        "retention_pct": _normalize_zero(retention_pct),
        "absorption_ratio": round(absorption_ratio, 4),
        "absorption_pct": _normalize_zero(absorption_pct),
    }
    if baseline_games is not None:
        out["baseline_games"] = int(baseline_games)
    return out


def compute_node_efficiency_metrics(
    *,
    arm_a_mean_nodes: float,
    arm_b_mean_nodes: float,
    arm_a_trigger_rate: float,
    arm_b_trigger_rate: float,
    arm_a_donor_calls: int,
    arm_a_plies: int,
    arm_a_mean_ms: float = 0.0,
    arm_b_mean_ms: float = 0.0,
) -> dict[str, Any]:
    """Compute exact MCTS node savings, node delta %, and trigger/donor telemetry."""
    a_nodes = float(arm_a_mean_nodes)
    b_nodes = float(arm_b_mean_nodes)
    if b_nodes > 1e-12:
        node_delta_pct = round(((a_nodes - b_nodes) / b_nodes) * 100.0, 2)
        node_savings_pct = round(((b_nodes - a_nodes) / b_nodes) * 100.0, 2)
        node_ratio = round(a_nodes / b_nodes, 4)
    else:
        node_delta_pct = 0.0
        node_savings_pct = 0.0
        node_ratio = 0.0

    return {
        "arm_a_trigger_rate": round(float(arm_a_trigger_rate), 4),
        "arm_b_trigger_rate": round(float(arm_b_trigger_rate), 4),
        "arm_a_mean_nodes_per_move": round(a_nodes, 4),
        "arm_b_mean_nodes_per_move": round(b_nodes, 4),
        "node_ratio_a_over_b": node_ratio,
        "node_delta_pct_a_vs_b": _normalize_zero(node_delta_pct),
        "node_savings_pct_a_vs_b": _normalize_zero(node_savings_pct),
        "arm_a_donor_calls": int(arm_a_donor_calls),
        "arm_a_donor_calls_per_move": (
            round(float(arm_a_donor_calls / arm_a_plies), 4) if arm_a_plies > 0 else 0.0
        ),
        "arm_a_mean_ms_per_move": round(float(arm_a_mean_ms), 2),
        "arm_b_mean_ms_per_move": round(float(arm_b_mean_ms), 2),
    }


def _extract_single_match_payload(summary_payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Extract match dict from single-match (``match``) or multi-match (``matches``) summaries."""
    if "match" in summary_payload and isinstance(summary_payload["match"], Mapping):
        return summary_payload["match"]
    matches = summary_payload.get("matches", {})
    if isinstance(matches, Mapping) and len(matches) == 1:
        return next(iter(matches.values()))
    raise ValueError("Expected single match payload under 'match' or 1-entry 'matches'.")


# ---------------------------------------------------------------------------
# 2. Pooled 100-Game Root-Grafted Plato's Key MCTS-32 Analysis (C1 + C2)
# ---------------------------------------------------------------------------


def analyze_root_graft_mcts32_pooled_100g(
    c1_dir: Path,
    c2_dir: Path,
    *,
    interp31_summary_path: Path | None = None,
    interp41_summary_path: Path | None = None,
    expected_chunk_games: int = 50,
    seed: int = 20261242,
) -> dict[str, Any]:
    """Pool Chunk 1 (pairs 0..24) + Chunk 2 (pairs 25..49) of Root-Grafted MCTS-32 (100g)."""
    c1_summary = json.loads((c1_dir / "h2h_summary.json").read_text(encoding="utf-8"))
    c2_summary = json.loads((c2_dir / "h2h_summary.json").read_text(encoding="utf-8"))

    m1_payload = _extract_single_match_payload(c1_summary)
    m2_payload = _extract_single_match_payload(c2_summary)
    m1_id = str(m1_payload["match_id"])
    m2_id = str(m2_payload["match_id"])

    c1_analysis = analyze_single_phase24_match(
        m1_payload,
        pgn_path=c1_dir / f"{m1_id}.pgn",
        jsonl_path=c1_dir / f"{m1_id}_plies.jsonl",
        expected_games=expected_chunk_games,
        seed=seed,
    )
    c2_analysis = analyze_single_phase24_match(
        m2_payload,
        pgn_path=c2_dir / f"{m2_id}.pgn",
        jsonl_path=c2_dir / f"{m2_id}_plies.jsonl",
        expected_games=expected_chunk_games,
        seed=seed + 1,
    )

    idx1 = sorted(int(i) for i in m1_payload.get("completed_pair_indices", []))
    idx2 = sorted(int(i) for i in m2_payload.get("completed_pair_indices", []))
    overlap = sorted(set(idx1) & set(idx2))
    union = sorted(set(idx1) | set(idx2))
    expected_pairs_per_chunk = expected_chunk_games // 2
    expected_total_pairs = expected_pairs_per_chunk * 2
    pair_disjoint_ok = bool(
        len(overlap) == 0
        and len(idx1) == expected_pairs_per_chunk
        and len(idx2) == expected_pairs_per_chunk
        and union == list(range(expected_total_pairs))
    )

    records_c1 = extract_pair_records_from_match(m1_payload, pair_key_prefix="c1_")
    records_c2 = extract_pair_records_from_match(m2_payload, pair_key_prefix="c2_")
    pooled_stats = compute_pair_pool_statistics(
        records_c1 + records_c2,
        opponent_name=str(m1_payload.get("player_b_id", "native_mcts32_loop50m")),
        n_boot=2000,
        n_perm=100000,
        seed=seed + 2,
    )

    pooled_games = list(m1_payload.get("games", [])) + list(m2_payload.get("games", []))
    color_split = compute_color_split(pooled_games)
    term_breakdown = compute_termination_and_length_breakdown(pooled_games)
    forensic_totals = _aggregate_forensic_totals([c1_analysis, c2_analysis])
    forensic_totals["chunk_pair_overlap"] = len(overlap)
    forensic_totals["passed"] = bool(forensic_totals["passed"] and pair_disjoint_ok)

    # Pooled MCTS-32 telemetry from JSONL
    t1 = c1_analysis["ply_telemetry"]
    t2 = c2_analysis["ply_telemetry"]
    arm_a_plies = int(t1["arm_a_plies"]) + int(t2["arm_a_plies"])
    arm_b_plies = int(t1["arm_b_plies"]) + int(t2["arm_b_plies"])
    arm_a_total_nodes = int(t1["arm_a_total_nodes"]) + int(t2["arm_a_total_nodes"])
    arm_b_total_nodes = int(t1["arm_b_total_nodes"]) + int(t2["arm_b_total_nodes"])
    arm_a_donor_calls = int(t1["arm_a_donor_calls"]) + int(t2["arm_a_donor_calls"])
    arm_b_donor_calls = int(t1["arm_b_donor_calls"]) + int(t2["arm_b_donor_calls"])
    arm_a_mean_nodes = float(arm_a_total_nodes / arm_a_plies) if arm_a_plies > 0 else 0.0
    arm_b_mean_nodes = float(arm_b_total_nodes / arm_b_plies) if arm_b_plies > 0 else 0.0
    arm_a_mean_ms = (
        float(
            (
                t1["arm_a_mean_elapsed_ms"] * t1["arm_a_plies"]
                + t2["arm_a_mean_elapsed_ms"] * t2["arm_a_plies"]
            )
            / arm_a_plies
        )
        if arm_a_plies > 0
        else 0.0
    )
    arm_b_mean_ms = (
        float(
            (
                t1["arm_b_mean_elapsed_ms"] * t1["arm_b_plies"]
                + t2["arm_b_mean_elapsed_ms"] * t2["arm_b_plies"]
            )
            / arm_b_plies
        )
        if arm_b_plies > 0
        else 0.0
    )
    pooled_telemetry = {
        "arm_a_plies": arm_a_plies,
        "arm_b_plies": arm_b_plies,
        "arm_a_total_nodes": arm_a_total_nodes,
        "arm_b_total_nodes": arm_b_total_nodes,
        "arm_a_mean_nodes_per_move": round(arm_a_mean_nodes, 4),
        "arm_b_mean_nodes_per_move": round(arm_b_mean_nodes, 4),
        "arm_a_donor_calls": arm_a_donor_calls,
        "arm_b_donor_calls": arm_b_donor_calls,
        "arm_a_donor_calls_per_move": (
            round(float(arm_a_donor_calls / arm_a_plies), 4) if arm_a_plies > 0 else 0.0
        ),
        "arm_a_mean_ms_per_move": round(arm_a_mean_ms, 2),
        "arm_b_mean_ms_per_move": round(arm_b_mean_ms, 2),
    }

    # Quantify MCTS-32 lookahead absorption vs prior N=1 Plato's Key baselines (read from JSONs)
    mcts32_elo = _normalize_zero(pooled_stats["bt_elo_delta"]["elo"])
    lookahead_absorption: dict[str, Any] = {}
    if interp31_summary_path is not None and interp31_summary_path.is_file():
        i31 = json.loads(interp31_summary_path.read_text(encoding="utf-8"))
        p1_200g = i31.get("part1_pooled_200g_platos_50m_vs_native", {})
        n1_200g_elo = float(p1_200g["bt_elo_delta"]["elo"])
        n1_200g_games = int(p1_200g.get("total_games", 200))
        lookahead_absorption["vs_n1_pooled_200g_interp31"] = compute_mcts_lookahead_absorption(
            mcts32_elo,
            baseline_n1_elo=n1_200g_elo,
            baseline_label="50M N=1 Plato's Key Pooled 200g (INTERP #31)",
            baseline_games=n1_200g_games,
        )
        rec = i31.get("part2_movesq_live_vs_static_reconciliation", {}).get("reconciliation", {})
        if "always_on_live_elo_vs_native" in rec:
            lookahead_absorption["vs_n1_always_on_100g_interp31"] = (
                compute_mcts_lookahead_absorption(
                    mcts32_elo,
                    baseline_n1_elo=float(rec["always_on_live_elo_vs_native"]),
                    baseline_label="50M N=1 Always-On Plato's Key 100g (INTERP #31)",
                    baseline_games=100,
                )
            )
    if interp41_summary_path is not None and interp41_summary_path.is_file():
        i41 = json.loads(interp41_summary_path.read_text(encoding="utf-8"))
        p300 = i41.get("pooled_300g_50m_procrustes", {})
        if "bt_elo" in p300:
            lookahead_absorption["vs_n1_pooled_300g_interp41"] = compute_mcts_lookahead_absorption(
                mcts32_elo,
                baseline_n1_elo=float(p300["bt_elo"]),
                baseline_label="50M N=1 Plato's Key Pooled 300g (INTERP #41)",
                baseline_games=int(p300.get("total_games", 300)),
            )

    c1_headline = _format_pool_headline(
        c1_analysis["recomputed_stats"],
        color_split=compute_color_split(list(m1_payload.get("games", []))),
        terminations=compute_termination_and_length_breakdown(list(m1_payload.get("games", []))),
        forensic_passed=bool(c1_analysis["forensic_replay"]["passed"]),
        pgn_jsonl_aligned=bool(c1_analysis["ply_telemetry"]["pgn_alignment"]["passed"]),
    )
    c2_headline = _format_pool_headline(
        c2_analysis["recomputed_stats"],
        color_split=compute_color_split(list(m2_payload.get("games", []))),
        terminations=compute_termination_and_length_breakdown(list(m2_payload.get("games", []))),
        forensic_passed=bool(c2_analysis["forensic_replay"]["passed"]),
        pgn_jsonl_aligned=bool(c2_analysis["ply_telemetry"]["pgn_alignment"]["passed"]),
    )

    pooled_headline = _format_pool_headline(
        pooled_stats,
        color_split=color_split,
        terminations=term_breakdown,
        forensic_passed=bool(forensic_totals["passed"]),
        pgn_jsonl_aligned=bool(forensic_totals["all_pgn_jsonl_aligned"]),
        extra={
            "mcts_nodes": int(c1_summary.get("mcts_nodes", 32)),
            "graft_r": int(c1_summary.get("graft_r", 4)),
            "graft_alpha": float(c1_summary.get("graft_alpha", 0.6)),
            "pair_overlap_count": len(overlap),
            "pair_disjoint_verified": pair_disjoint_ok,
            "telemetry": pooled_telemetry,
            "lookahead_absorption": lookahead_absorption,
        },
    )

    return {
        "c1_kernel_id": str(c1_summary.get("kernel_id", "")),
        "c2_kernel_id": str(c2_summary.get("kernel_id", "")),
        "player_a_label": str(m1_payload.get("player_a_label", "")),
        "player_b_label": str(m1_payload.get("player_b_label", "")),
        "pair_audit": {
            "c1_pair_count": len(idx1),
            "c2_pair_count": len(idx2),
            "c1_range": [idx1[0], idx1[-1]] if idx1 else [],
            "c2_range": [idx2[0], idx2[-1]] if idx2 else [],
            "overlap_indices": overlap,
            "overlap_count": len(overlap),
            "union_count": len(union),
            "exact_disjoint_coverage": pair_disjoint_ok,
        },
        "forensic_totals_100g": forensic_totals,
        "chunk1_50g": {k: v for k, v in c1_analysis.items() if k != "pair_records"},
        "chunk2_50g": {k: v for k, v in c2_analysis.items() if k != "pair_records"},
        "chunk1_headline": c1_headline,
        "chunk2_headline": c2_headline,
        "pooled_100g_stats": pooled_stats,
        "pooled_telemetry": pooled_telemetry,
        "lookahead_absorption": lookahead_absorption,
        "color_split": color_split,
        "termination_and_lengths": term_breakdown,
        "headline": pooled_headline,
    }


# ---------------------------------------------------------------------------
# 3. 100-Game 50M Platonic Safety CB MCTS-16 & Capability-Gap Scaling Law
# ---------------------------------------------------------------------------


def build_capability_gap_scaling_summary(
    *,
    cb50m_vs_uniform_elo: float,
    cb50m_vs_uniform_node_delta_pct: float,
    cb50m_vs_entropy_elo: float,
    cb50m_vs_entropy_node_delta_pct: float,
    interp39_summary: Mapping[str, Any] | None = None,
    interp28_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Formalize the Capability-Gap Scaling Law comparing 1M vs 50M Platonic Safety CB."""
    cb1m_block: dict[str, Any] = {}
    if interp39_summary is not None:
        s400 = interp39_summary.get("safety_cb_400g", {})
        u_arm = s400.get("platonic_vs_uniform_mcts8_100g", {})
        e_arm = s400.get("pooled_platonic_vs_entropy_200g", {})
        h_arm = s400.get("platonic_vs_haar_100g", {})
        cb1m_block = {
            "vs_uniform_mcts8_100g": {
                "games": int(u_arm.get("games", 100)),
                "wdl": str(u_arm.get("wdl", "")),
                "bt_elo": float(u_arm.get("bt_elo", 0.0)),
                "bt_ci95": list(u_arm.get("bt_ci95", [])),
                "node_delta_pct": float(u_arm.get("node_delta_pct", 0.0)),
            },
            "vs_entropy_cb_200g": {
                "games": int(e_arm.get("games", 200)),
                "wdl": str(e_arm.get("wdl", "")),
                "bt_elo": float(e_arm.get("bt_elo", 0.0)),
                "bt_ci95": list(e_arm.get("bt_ci95", [])),
                "sprt_0_50_decision": str(e_arm.get("sprt_0_50_decision", "")),
                "node_delta_pct": float(e_arm.get("node_delta_pct", 0.0)),
            },
            "vs_haar_cb_100g": {
                "games": int(h_arm.get("games", 100)),
                "wdl": str(h_arm.get("wdl", "")),
                "bt_elo": float(h_arm.get("bt_elo", 0.0)),
                "bt_ci95": list(h_arm.get("bt_ci95", [])),
                "sprt_0_50_decision": str(h_arm.get("sprt_0_50_decision", "")),
                "node_delta_pct": float(h_arm.get("node_delta_pct", 0.0)),
            },
        }

    oracle_block: dict[str, Any] = {}
    if interp28_summary is not None:
        o1m = interp28_summary.get("oracle_1m", {}).get("blunder_ge_100cp", {})
        o50m = interp28_summary.get("oracle_50m", {}).get("blunder_ge_100cp", {})
        auroc_1m_rej = float(o1m.get("auroc", {}).get("graft_reject_prob", 0.0))
        auroc_1m_ent = float(o1m.get("auroc", {}).get("policy_entropy", 0.0))
        auroc_50m_rej = float(o50m.get("auroc", {}).get("graft_reject_prob", 0.0))
        auroc_50m_ent = float(o50m.get("auroc", {}).get("policy_entropy", 0.0))
        adv_1m = round(auroc_1m_rej - auroc_1m_ent, 4)
        adv_50m = round(auroc_50m_rej - auroc_50m_ent, 4)
        oracle_block = {
            "graft_reject_prob_auroc_1m": round(auroc_1m_rej, 4),
            "policy_entropy_auroc_1m": round(auroc_1m_ent, 4),
            "auroc_advantage_over_entropy_1m": adv_1m,
            "auroc_advantage_p_two_1m": float(
                o1m.get("paired_vs_policy_entropy", {})
                .get("graft_reject_prob_vs_policy_entropy", {})
                .get("p_two_sided", 1.0)
            ),
            "graft_reject_prob_auroc_50m": round(auroc_50m_rej, 4),
            "policy_entropy_auroc_50m": round(auroc_50m_ent, 4),
            "auroc_advantage_over_entropy_50m": adv_50m,
            "auroc_advantage_p_two_50m": float(
                o50m.get("paired_vs_policy_entropy", {})
                .get("graft_reject_prob_vs_policy_entropy", {})
                .get("p_two_sided", 1.0)
            ),
            "auroc_drop_1m_to_50m": round(auroc_50m_rej - auroc_1m_rej, 4),
            "entropy_advantage_compression_1m_to_50m": round(adv_50m - adv_1m, 4),
        }

    elo_drop_vs_uniform: float | None = None
    elo_drop_vs_entropy: float | None = None
    if cb1m_block:
        elo_drop_vs_uniform = round(
            float(cb50m_vs_uniform_elo) - float(cb1m_block["vs_uniform_mcts8_100g"]["bt_elo"]), 2
        )
        elo_drop_vs_entropy = round(
            float(cb50m_vs_entropy_elo) - float(cb1m_block["vs_entropy_cb_200g"]["bt_elo"]), 2
        )

    law_confirmed = bool(
        (not oracle_block or oracle_block["auroc_drop_1m_to_50m"] < 0.0)
        and (elo_drop_vs_uniform is None or elo_drop_vs_uniform < 0.0)
        and (elo_drop_vs_entropy is None or elo_drop_vs_entropy < 0.0)
    )

    return {
        "donor_model": "Dense-58M (58.2M params, L12)",
        "recipient_1m": "Loop-1M (0.93M params, large donor-recipient capability gap)",
        "recipient_50m": "Loop-50M (40.8M params, narrow donor-recipient capability gap)",
        "blunder_oracle_auroc_scaling": oracle_block,
        "live_1m_safety_cb_400g_triple_lock": cb1m_block,
        "live_50m_safety_cb_100g": {
            "vs_uniform_mcts4_50g_bt_elo": _normalize_zero(cb50m_vs_uniform_elo),
            "vs_uniform_mcts4_node_delta_pct": _normalize_zero(cb50m_vs_uniform_node_delta_pct),
            "vs_entropy_cb_50g_bt_elo": _normalize_zero(cb50m_vs_entropy_elo),
            "vs_entropy_cb_node_delta_pct": _normalize_zero(cb50m_vs_entropy_node_delta_pct),
        },
        "scale_boundary_contrasts": {
            "elo_shift_vs_uniform_1m_to_50m": elo_drop_vs_uniform,
            "elo_shift_vs_entropy_1m_to_50m": elo_drop_vs_entropy,
            "capability_gap_scaling_law_confirmed": law_confirmed,
        },
    }


def analyze_50m_safety_cb_mcts16_100g(
    cb50m_dir: Path,
    *,
    interp39_summary_path: Path | None = None,
    interp28_summary_path: Path | None = None,
    expected_match_games: int = 50,
    seed: int = 20261242,
) -> dict[str, Any]:
    """Forensically analyze 100g 50M Platonic Safety CB MCTS-16 + Capability-Gap Scaling Law."""
    cb_summary = json.loads((cb50m_dir / "h2h_summary.json").read_text(encoding="utf-8"))
    fit_path = cb50m_dir / "platos_key_fit_report.json"
    fit_report = json.loads(fit_path.read_text(encoding="utf-8")) if fit_path.is_file() else {}

    m1_payload = cb_summary["matches"][SAFETY_CB_50M_MATCH_1]
    m2_payload = cb_summary["matches"][SAFETY_CB_50M_MATCH_2]

    m1_analysis = analyze_single_phase24_match(
        m1_payload,
        pgn_path=cb50m_dir / f"{SAFETY_CB_50M_MATCH_1}.pgn",
        jsonl_path=cb50m_dir / f"{SAFETY_CB_50M_MATCH_1}_plies.jsonl",
        expected_games=expected_match_games,
        seed=seed + 10,
    )
    m2_analysis = analyze_single_phase24_match(
        m2_payload,
        pgn_path=cb50m_dir / f"{SAFETY_CB_50M_MATCH_2}.pgn",
        jsonl_path=cb50m_dir / f"{SAFETY_CB_50M_MATCH_2}_plies.jsonl",
        expected_games=expected_match_games,
        seed=seed + 11,
    )
    forensic_totals = _aggregate_forensic_totals([m1_analysis, m2_analysis])

    m1_t = m1_analysis["ply_telemetry"]
    m1_eff = compute_node_efficiency_metrics(
        arm_a_mean_nodes=float(m1_t["arm_a_mean_nodes_per_move"]),
        arm_b_mean_nodes=float(m1_t["arm_b_mean_nodes_per_move"]),
        arm_a_trigger_rate=float(m1_t["arm_a_trigger_rate"]),
        arm_b_trigger_rate=float(m1_t["arm_b_trigger_rate"]),
        arm_a_donor_calls=int(m1_t["arm_a_donor_calls"]),
        arm_a_plies=int(m1_t["arm_a_plies"]),
        arm_a_mean_ms=float(m1_t["arm_a_mean_elapsed_ms"]),
        arm_b_mean_ms=float(m1_t["arm_b_mean_elapsed_ms"]),
    )
    m2_t = m2_analysis["ply_telemetry"]
    m2_eff = compute_node_efficiency_metrics(
        arm_a_mean_nodes=float(m2_t["arm_a_mean_nodes_per_move"]),
        arm_b_mean_nodes=float(m2_t["arm_b_mean_nodes_per_move"]),
        arm_a_trigger_rate=float(m2_t["arm_a_trigger_rate"]),
        arm_b_trigger_rate=float(m2_t["arm_b_trigger_rate"]),
        arm_a_donor_calls=int(m2_t["arm_a_donor_calls"]),
        arm_a_plies=int(m2_t["arm_a_plies"]),
        arm_a_mean_ms=float(m2_t["arm_a_mean_elapsed_ms"]),
        arm_b_mean_ms=float(m2_t["arm_b_mean_elapsed_ms"]),
    )

    m1_color = compute_color_split(list(m1_payload.get("games", [])))
    m1_terms = compute_termination_and_length_breakdown(list(m1_payload.get("games", [])))
    m2_color = compute_color_split(list(m2_payload.get("games", [])))
    m2_terms = compute_termination_and_length_breakdown(list(m2_payload.get("games", [])))

    m1_headline = _format_pool_headline(
        m1_analysis["recomputed_stats"],
        color_split=m1_color,
        terminations=m1_terms,
        forensic_passed=bool(m1_analysis["forensic_replay"]["passed"]),
        pgn_jsonl_aligned=bool(m1_analysis["ply_telemetry"]["pgn_alignment"]["passed"]),
        extra={"telemetry": m1_eff},
    )
    m2_headline = _format_pool_headline(
        m2_analysis["recomputed_stats"],
        color_split=m2_color,
        terminations=m2_terms,
        forensic_passed=bool(m2_analysis["forensic_replay"]["passed"]),
        pgn_jsonl_aligned=bool(m2_analysis["ply_telemetry"]["pgn_alignment"]["passed"]),
        extra={"telemetry": m2_eff},
    )

    interp39_obj = (
        json.loads(interp39_summary_path.read_text(encoding="utf-8"))
        if interp39_summary_path is not None and interp39_summary_path.is_file()
        else None
    )
    interp28_obj = (
        json.loads(interp28_summary_path.read_text(encoding="utf-8"))
        if interp28_summary_path is not None and interp28_summary_path.is_file()
        else None
    )

    scaling_law = build_capability_gap_scaling_summary(
        cb50m_vs_uniform_elo=float(m1_headline["bt_elo"]),
        cb50m_vs_uniform_node_delta_pct=float(m1_eff["node_delta_pct_a_vs_b"]),
        cb50m_vs_entropy_elo=float(m2_headline["bt_elo"]),
        cb50m_vs_entropy_node_delta_pct=float(m2_eff["node_delta_pct_a_vs_b"]),
        interp39_summary=interp39_obj,
        interp28_summary=interp28_obj,
    )

    calibration_summary: dict[str, Any] = {}
    if fit_report:
        calibration_summary = {
            "calib_n": int(fit_report.get("calib_n", 0)),
            "trigger_quantile": float(fit_report.get("trigger_quantile", 0.75)),
            "tau_reject": float(fit_report.get("tau_reject", 0.0)),
            "tau_entropy": float(fit_report.get("tau_entropy", 0.0)),
            "calib_reject_prob_trigger_rate": float(
                fit_report.get("calib_reject_prob_trigger_rate", 0.0)
            ),
            "calib_entropy_trigger_rate": float(fit_report.get("calib_entropy_trigger_rate", 0.0)),
            "overlap_audit_passed": bool(fit_report.get("overlap_audit", {}).get("passed", False)),
        }

    return {
        "kernel_id": str(cb_summary.get("kernel_id", "")),
        "cb_mcts_nodes": int(cb_summary.get("cb_mcts_nodes", 16)),
        "uniform_mcts_nodes": int(cb_summary.get("uniform_mcts_nodes", 4)),
        "calibration": calibration_summary,
        "forensic_totals_100g": forensic_totals,
        "match1_platonic_cb_vs_uniform_mcts4": {
            k: v for k, v in m1_analysis.items() if k != "pair_records"
        },
        "match2_platonic_cb_vs_entropy_cb": {
            k: v for k, v in m2_analysis.items() if k != "pair_records"
        },
        "match1_headline": m1_headline,
        "match2_headline": m2_headline,
        "capability_gap_scaling_law": scaling_law,
    }


# ---------------------------------------------------------------------------
# 4. Cumulative Strict-FIDE Ledger (8,562g) & Compact Summary
# ---------------------------------------------------------------------------


def build_strict_fide_ledger_verification_interp42(
    *,
    root_graft_100g_forensic: Mapping[str, Any],
    safety_cb_50m_100g_forensic: Mapping[str, Any],
    prior_games: int = PRIOR_STRICT_FIDE_GAMES,
    prior_violations: int = PRIOR_STRICT_FIDE_VIOLATIONS,
) -> dict[str, Any]:
    """Verify cumulative strict-FIDE ledger: 8,362 prior + 200 new = 8,562 games, 0 violations."""
    suites = [root_graft_100g_forensic, safety_cb_50m_100g_forensic]
    new_rg = int(root_graft_100g_forensic["total_pgn_games_replayed"])
    new_cb = int(safety_cb_50m_100g_forensic["total_pgn_games_replayed"])
    new_total = new_rg + new_cb

    new_illegal = sum(int(s["illegal_moves"]) for s in suites)
    new_twofold = sum(int(s["forced_twofold_draws"]) for s in suites)
    new_hm99 = sum(int(s["forced_hm99_draws"]) for s in suites)
    new_mismatches = sum(int(s["result_mismatches"]) for s in suites)
    new_violations = new_illegal + new_twofold + new_hm99 + new_mismatches
    chunk_pair_overlap = int(root_graft_100g_forensic.get("chunk_pair_overlap", 0))

    cumulative_games = int(prior_games) + new_total
    cumulative_violations = int(prior_violations) + new_violations
    all_passed = all(bool(s["passed"]) for s in suites)

    return {
        "prior_verified_games": int(prior_games),
        "prior_violations": int(prior_violations),
        "new_root_graft_mcts32_games": new_rg,
        "new_safety_cb_50m_mcts16_games": new_cb,
        "new_phase27_total_games": new_total,
        "new_illegal_moves": new_illegal,
        "new_forced_twofold_draws": new_twofold,
        "new_forced_hm99_draws": new_hm99,
        "new_result_mismatches": new_mismatches,
        "chunk_pair_overlap": chunk_pair_overlap,
        "new_violations": new_violations,
        "cumulative_strict_fide_games": cumulative_games,
        "cumulative_violations": cumulative_violations,
        "all_suites_forensic_passed": all_passed,
        "passed": bool(
            cumulative_games == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES
            and new_total == EXPECTED_NEW_PHASE27_GAMES
            and cumulative_violations == 0
            and chunk_pair_overlap == 0
            and all_passed
        ),
    }


def build_compact_interp42_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact, self-contained summary JSON for INTERP #42."""
    rg = report["root_graft_mcts32_100g"]
    cb = report["safety_cb_50m_100g"]
    ledger = report["strict_fide_ledger"]

    return {
        "schema_version": "interp42_v1",
        "analysis": "INTERP #42",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "strict_fide_ledger": dict(ledger),
        "root_graft_mcts32_100g": dict(rg["headline"]),
        "root_graft_mcts32_chunks": {
            "chunk1_pairs_0_24": dict(rg["chunk1_headline"]),
            "chunk2_pairs_25_49": dict(rg["chunk2_headline"]),
        },
        "safety_cb_50m_100g": {
            "calibration": dict(cb["calibration"]),
            "match1_platonic_cb_vs_uniform_mcts4": dict(cb["match1_headline"]),
            "match2_platonic_cb_vs_entropy_cb": dict(cb["match2_headline"]),
            "capability_gap_scaling_law": dict(cb["capability_gap_scaling_law"]),
        },
        "wall_sec": float(report.get("wall_sec", 0.0)),
    }
