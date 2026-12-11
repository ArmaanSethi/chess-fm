"""Unit tests for INTERP #37: Phase 24 600-Game Forensic & Mechanistic Closure."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp37 import (
    EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES,
    PRIOR_STRICT_FIDE_GAMES,
    _compute_node_efficiency,
    _safe_quantiles,
    _two_sample_permutation_diff,
    analyze_ply_jsonl_telemetry,
    build_compact_interp37_summary,
    build_strict_fide_ledger_verification_interp37,
    extract_stratified_cb_plies,
    summarize_sf_cb_trigger_audit,
)


def _write_synthetic_pgn_and_jsonl(
    tmp_path: Path,
    *,
    white_label: str = "PlayerA",
    black_label: str = "PlayerB",
    white_id: str = "player_a",
    black_id: str = "player_b",
) -> tuple[Path, Path]:
    """Write a valid 2-game opening pair (Scholar's Mate + Reverse) PGN and matching JSONL."""
    pgn_path = tmp_path / "match.pgn"
    jsonl_path = tmp_path / "match_plies.jsonl"

    # Game 1: 1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# (1-0)
    moves_g1 = ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"]
    # Game 2: Fool's mate 1. f3 e5 2. g4 Qh4# (0-1)
    moves_g2 = ["f2f3", "e7e5", "g2g4", "d8h4"]

    pgn_chunks: list[str] = []
    jsonl_rows: list[str] = []

    for rnd, w_lbl, b_lbl, w_id, b_id, moves, res in [
        ("1.1", white_label, black_label, white_id, black_id, moves_g1, "1-0"),
        ("1.2", black_label, white_label, black_id, white_id, moves_g2, "0-1"),
    ]:
        game = chess.pgn.Game()
        game.headers["Event"] = "Test"
        game.headers["Round"] = rnd
        game.headers["White"] = w_lbl
        game.headers["Black"] = b_lbl
        game.headers["Result"] = res
        game.headers["Termination"] = "checkmate"
        board = game.board()
        node: chess.pgn.GameNode = game
        for ply_1idx, uci in enumerate(moves, start=1):
            mv = chess.Move.from_uci(uci)
            is_w = board.turn == chess.WHITE
            pid = w_id if is_w else b_id
            trig = (ply_1idx % 2 == 1) if pid == white_id else (ply_1idx % 2 == 0)
            nodes_used = 32 if trig else 1
            jsonl_rows.append(
                json.dumps(
                    {
                        "match_id": "test_match",
                        "pair_idx": 0,
                        "round": rnd,
                        "ply": ply_1idx,
                        "side_to_move": "w" if is_w else "b",
                        "player_id": pid,
                        "mode": "triggered" if trig else "nodes1",
                        "triggered": trig,
                        "signal_value": 1.25 if trig else 0.35,
                        "nodes_used": nodes_used,
                        "move_uci": uci,
                        "donor_calls": 1 if pid == white_id else 0,
                        "elapsed_ms": 250.0 if trig else 50.0,
                    }
                )
            )
            node = node.add_variation(mv)
            board.push(mv)
        pgn_chunks.append(str(game))

    pgn_path.write_text("\n\n".join(pgn_chunks) + "\n", encoding="utf-8")
    jsonl_path.write_text("\n".join(jsonl_rows) + "\n", encoding="utf-8")
    return pgn_path, jsonl_path


def test_safe_quantiles_empty_and_nonempty() -> None:
    empty = _safe_quantiles([])
    assert empty["count"] == 0
    assert empty["mean"] == 0.0

    q = _safe_quantiles([10.0, 20.0, 30.0, 40.0])
    assert q["count"] == 4
    assert q["mean"] == 25.0
    assert q["median"] == 25.0
    assert q["min"] == 10.0
    assert q["max"] == 40.0


def test_compute_node_efficiency_pareto_dominant_vs_marginal() -> None:
    # Pareto dominant: higher Elo AND fewer nodes/move (like Match 2: +63.23 Elo, 7.623 vs 7.906)
    dom = _compute_node_efficiency(
        elo=63.23,
        ci_low=10.43,
        ci_high=119.11,
        a_mean_nodes=7.623,
        b_mean_nodes=7.906,
        a_total_nodes=33076,
        b_total_nodes=34274,
        a_trigger_rate=0.2136,
        b_trigger_rate=0.0,
    )
    assert dom["pareto_dominant_fewer_nodes_higher_elo"] is True
    assert dom["node_delta_a_minus_b"] < 0.0
    assert dom["node_savings_pct_vs_b"] > 3.5
    assert dom["marginal_elo_per_extra_node"] is None
    assert dom["elo_per_node_used"] > 8.0

    # Positive node delta: higher Elo with slightly more nodes (like Match 1: +38.37 Elo, 7.43 vs 6.928)
    marg = _compute_node_efficiency(
        elo=38.37,
        ci_low=-6.95,
        ci_high=85.04,
        a_mean_nodes=7.43,
        b_mean_nodes=6.928,
        a_total_nodes=28012,
        b_total_nodes=26085,
        a_trigger_rate=0.2074,
        b_trigger_rate=0.1912,
    )
    assert marg["pareto_dominant_fewer_nodes_higher_elo"] is False
    assert marg["marginal_elo_per_extra_node"] is not None
    assert marg["marginal_elo_per_extra_node"] > 70.0


def test_ply_jsonl_telemetry_and_stratified_extraction(tmp_path: Path) -> None:
    pgn_path, jsonl_path = _write_synthetic_pgn_and_jsonl(tmp_path)

    # Verify telemetry + PGN alignment
    pgn_games = [
        {
            "pair_idx": 0,
            "round": "1.1",
            "moves_uci": ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"],
        },
        {
            "pair_idx": 0,
            "round": "1.2",
            "moves_uci": ["f2f3", "e7e5", "g2g4", "d8h4"],
        },
    ]
    tel = analyze_ply_jsonl_telemetry(
        jsonl_path,
        player_a_id="player_a",
        pgn_games=pgn_games,
    )
    assert tel["total_ply_rows"] == 11
    assert tel["arm_a_plies"] == 6
    assert tel["arm_b_plies"] == 5
    assert tel["pgn_alignment"]["passed"] is True
    assert tel["pgn_alignment"]["games_matched"] == 2
    assert tel["arm_a_signal_triggered"]["mean"] == 1.25
    assert tel["arm_a_signal_nontriggered"]["mean"] == 0.35

    # Verify stratified extraction reconstructs valid pre-move FENs
    sampled = extract_stratified_cb_plies(
        pgn_path,
        jsonl_path,
        player_id="player_a",
        n_triggered=10,
        n_untriggered=10,
        seed=42,
    )
    assert len(sampled) == 6
    for row in sampled:
        b = chess.Board(row["fen_before"])
        assert chess.Move.from_uci(row["move_uci"]) in b.legal_moves


def test_summarize_sf_cb_trigger_audit_selectivity() -> None:
    # Construct synthetic cohorts where Platonic-CB triggers on high-gap tactical positions
    platonic_rows: list[dict[str, Any]] = []
    entropy_rows: list[dict[str, Any]] = []
    for i in range(20):
        platonic_rows.append(
            {
                "ply": 20 + i,
                "triggered": True,
                "tactical_gap_cp": 260.0 + (i % 5) * 20.0,
                "pv1_cp": 150.0,
                "cpl": 15.0,
                "in_check": (i % 4 == 0),
                "played_best": True,
                "signal_value": 1.1,
            }
        )
        platonic_rows.append(
            {
                "ply": 20 + i,
                "triggered": False,
                "tactical_gap_cp": 40.0 + (i % 5) * 10.0,
                "pv1_cp": 30.0,
                "cpl": 20.0,
                "in_check": False,
                "played_best": False,
                "signal_value": 0.4,
            }
        )
        entropy_rows.append(
            {
                "ply": 20 + i,
                "triggered": True,
                "tactical_gap_cp": 90.0 + (i % 5) * 10.0,
                "pv1_cp": 60.0,
                "cpl": 45.0,
                "in_check": False,
                "played_best": False,
                "signal_value": 2.4,
            }
        )
        entropy_rows.append(
            {
                "ply": 20 + i,
                "triggered": False,
                "tactical_gap_cp": 50.0 + (i % 5) * 10.0,
                "pv1_cp": 40.0,
                "cpl": 25.0,
                "in_check": False,
                "played_best": True,
                "signal_value": 1.1,
            }
        )

    audit = summarize_sf_cb_trigger_audit(
        {"match1_platonic_cb": platonic_rows, "match1_entropy_cb": entropy_rows},
        engine_name="Stockfish 16",
        depth=10,
        seed=123,
    )
    p_sel = audit["cohorts"]["match1_platonic_cb"]["selectivity_triggered_minus_nontriggered"]
    assert p_sel["tactical_gap_cp"]["diff_a_minus_b"] > 200.0
    assert p_sel["tactical_gap_cp"]["p_two_sided"] < 0.01

    p_vs_e = audit["platonic_vs_entropy_triggered_comparison"]
    assert p_vs_e["tactical_gap_cp"]["diff_a_minus_b"] > 150.0
    assert p_vs_e["tactical_gap_cp"]["p_two_sided"] < 0.01
    assert p_vs_e["forcing_only_move_150cp_diff_platonic_minus_entropy"] > 0.5


def test_two_sample_permutation_diff_edge_cases() -> None:
    empty = _two_sample_permutation_diff([], [1.0, 2.0], n_perm=100, seed=1)
    assert empty["p_two_sided"] == 1.0
    sep = _two_sample_permutation_diff([10.0, 11.0, 12.0], [1.0, 2.0, 3.0], n_perm=500, seed=1)
    assert sep["diff_a_minus_b"] == 9.0
    assert sep["p_one_sided_a_greater"] < 0.1


def test_strict_fide_ledger_verification_7562() -> None:
    clean_200 = {
        "total_pgn_games_replayed": 200,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    ledger = build_strict_fide_ledger_verification_interp37(
        safety_cb_forensic=clean_200,
        reverse_forensic=clean_200,
        drip_forensic=clean_200,
    )
    assert ledger["prior_verified_games"] == PRIOR_STRICT_FIDE_GAMES
    assert ledger["new_phase24_total_games"] == 600
    assert ledger["cumulative_strict_fide_games"] == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES
    assert ledger["cumulative_violations"] == 0
    assert ledger["passed"] is True

    # Failure case: 1 violation fails the ledger
    bad_200 = dict(clean_200, illegal_moves=1, passed=False)
    bad_ledger = build_strict_fide_ledger_verification_interp37(
        safety_cb_forensic=bad_200,
        reverse_forensic=clean_200,
        drip_forensic=clean_200,
    )
    assert bad_ledger["cumulative_violations"] == 1
    assert bad_ledger["passed"] is False


def test_compact_summary_builder_schema_and_sanitization() -> None:
    def _dummy_match(elo: float) -> dict[str, Any]:
        return {
            "reported_stats": {
                "total_games": 100,
                "score_p1": 55.0,
                "wins_p1": 30,
                "draws": 50,
                "losses_p1": 20,
                "pentanomial": {"LL": 2, "LD": 8, "WL_DD": 25, "WD": 10, "WW": 5},
                "bt_elo_delta": {"elo": elo, "ci_low": elo - 40.0, "ci_high": elo + 40.0},
                "opening_pair_permutation": {"p_one_sided": 0.05, "p_two_sided": 0.10},
                "pentanomial_sprt_0_50": {"llr": 1.2, "decision": "inconclusive"},
            },
            "ply_telemetry": {
                "arm_a_mean_nodes_per_move": 7.5,
                "arm_b_mean_nodes_per_move": 7.9,
                "arm_a_trigger_rate": 0.21,
                "arm_b_trigger_rate": 0.0,
                "pgn_alignment": {"passed": True},
            },
            "terminations": {"checkmate": 50, "threefold": 50},
            "forensic_replay": {"passed": True},
        }

    report: dict[str, Any] = {
        "strict_fide_ledger": {
            "cumulative_strict_fide_games": 7562,
            "cumulative_violations": 0,
            "passed": True,
        },
        "safety_cb_200g": {
            "matches": {
                "match1_platonic_cb_vs_entropy_cb": _dummy_match(38.37),
                "match2_platonic_cb_vs_uniform_mcts8": _dummy_match(63.23),
            },
            "efficiency_audit": {"platonic_uses_fewer_nodes_than_uniform_mcts8": True},
        },
        "sf_cb_trigger_audit": {
            "engine_name": "Stockfish 16",
            "depth": 10,
            "cohorts": {},
            "platonic_vs_entropy_triggered_comparison": {},
        },
        "reverse_asymmetry_200g": {
            "reverse_matches": {
                "match1_rev_procrustes_loop_to_dense_vs_native": _dummy_match(-41.89),
                "match2_rev_haar3_loop_to_dense_vs_native": _dummy_match(-38.37),
            },
            "asymmetry_contrast": {
                "forward_procrustes_elo": 45.42,
                "forward_haar3_elo": -288.06,
                "forward_specificity_elo": 333.48,
                "reverse_procrustes_elo": -41.89,
                "reverse_haar3_elo": -38.37,
                "reverse_specificity_elo": -3.52,
                "bidirectional_asymmetry_gap_elo": 337.0,
                "reverse_paired_proc_vs_haar": {"p_two_sided": 0.85},
            },
            "shared_fen4_override_rates": {
                "reverse": {"comparisons": {}},
                "forward": {"comparisons": {}},
            },
        },
        "sustained_drip_200g": {
            "matches": {
                "match1_sustained_drip_vs_native_loop50m": _dummy_match(3.47),
                "match2_sustained_drip_vs_singleshot_zg1a": _dummy_match(-10.43),
            },
            "drip_vs_singleshot_contrast": {
                "drip_vs_native_elo": 3.47,
                "drip_vs_singleshot_direct_elo": -10.43,
                "forward_singleshot_vs_native_elo": 45.42,
                "elo_drop_drip_minus_singleshot_vs_native": -41.95,
                "r8_has_k_rem_zero": True,
                "k_rem_loop_trajectory": [],
            },
            "shared_fen4_override_rates": {"comparisons": {}},
        },
    }

    summary = build_compact_interp37_summary(report)
    assert summary["repo_root"] == "."
    assert summary["strict_fide_ledger"]["cumulative_strict_fide_games"] == 7562
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []
