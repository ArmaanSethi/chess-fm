"""Unit tests for INTERP #36 forensic & mechanistic analysis library."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import chess.pgn
import pytest

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp32 import canonical_fen4
from chessfm.interp.interp36 import (
    MATCH_HAAR_VS_PLN,
    MATCH_R4_VS_PLN,
    MATCH_R8_VS_DENSE,
    MATCH_R8_VS_PLN,
    aggregate_h2h256_search_telemetry,
    analyze_platos_key_ply_telemetry,
    build_compact_interp36_summary,
    build_strict_fide_ledger_verification,
    compare_matched_opening_pairs,
    compute_shared_fen4_move_agreement,
    extract_pair_records_from_match,
    run_sf171_autopsy_40g,
)


def _write_synthetic_pgn(
    path: Path,
    games_spec: list[tuple[str, str, list[str], str, int, str]],
) -> None:
    """Write synthetic PGN games: (white, black, moves_uci, result, pair_idx, round)."""
    with path.open("w", encoding="utf-8") as fh:
        for white, black, moves_uci, result, pair_idx, rnd in games_spec:
            game = chess.pgn.Game()
            game.headers["White"] = white
            game.headers["Black"] = black
            game.headers["Result"] = result
            game.headers["PairIndex"] = str(pair_idx)
            game.headers["Round"] = rnd
            node = game
            board = chess.Board()
            for uci in moves_uci:
                mv = chess.Move.from_uci(uci)
                assert mv in board.legal_moves
                node = node.add_variation(mv)
                board.push(mv)
            print(game, file=fh, end="\n\n")


def test_extract_pair_records_from_match_and_errors() -> None:
    match_payload = {
        "games": [
            {"pair_idx": 1, "player_a_color": "black", "player_a_score": 0.5, "plies": 80},
            {"pair_idx": 0, "player_a_color": "white", "player_a_score": 1.0, "plies": 60},
            {"pair_idx": 0, "player_a_color": "black", "player_a_score": 0.0, "plies": 70},
            {"pair_idx": 1, "player_a_color": "white", "player_a_score": 1.0, "plies": 90},
        ]
    }
    pairs = extract_pair_records_from_match(match_payload, pair_key_prefix="m1:")
    assert [p["pair_idx"] for p in pairs] == [0, 1]
    assert pairs[0]["pair_key"] == "m1:0"
    assert pairs[0]["score_p1_as_white"] == 1.0
    assert pairs[0]["score_p1_as_black"] == 0.0
    assert pairs[1]["score_p1_as_white"] == 1.0
    assert pairs[1]["score_p1_as_black"] == 0.5

    with pytest.raises(ValueError, match="Incomplete color pair"):
        extract_pair_records_from_match(
            {
                "games": [
                    {"pair_idx": 0, "player_a_color": "white", "player_a_score": 1.0, "plies": 10}
                ]
            }
        )

    with pytest.raises(ValueError, match="Unexpected player_a_color"):
        extract_pair_records_from_match(
            {
                "games": [
                    {"pair_idx": 0, "player_a_color": "green", "player_a_score": 1.0, "plies": 10}
                ]
            }
        )


def test_compare_matched_opening_pairs() -> None:
    pairs_a = [
        {"pair_idx": i, "score_p1_as_white": 1.0, "score_p1_as_black": 0.5} for i in range(10)
    ]
    pairs_b = [
        {"pair_idx": i, "score_p1_as_white": 0.0, "score_p1_as_black": 0.5} for i in range(10)
    ]
    res = compare_matched_opening_pairs(
        pairs_a,
        pairs_b,
        label_a="procrustes",
        label_b="haar",
        n_boot=200,
        n_perm=2000,
        seed=42,
    )
    assert res["n_shared_pairs"] == 10
    assert res["mean_score_rate_diff_a_minus_b"] == pytest.approx(0.5)
    assert res["pairs_a_better"] == 10
    assert res["pairs_b_better"] == 0
    assert res["p_two_sided"] < 0.01

    with pytest.raises(ValueError, match="No shared opening pairs"):
        compare_matched_opening_pairs(
            [{"pair_idx": 0, "score_p1_as_white": 1.0, "score_p1_as_black": 1.0}],
            [{"pair_idx": 1, "score_p1_as_white": 0.0, "score_p1_as_black": 0.0}],
            label_a="a",
            label_b="b",
        )


def test_analyze_platos_key_ply_telemetry_alignment(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "plies.jsonl"
    rows = [
        {
            "pair_idx": 0,
            "round": "1.1",
            "ply": 1,
            "player_id": "arm_a",
            "triggered": True,
            "move_uci": "e2e4",
            "donor_calls": 1,
            "elapsed_ms": 100.0,
            "r_graft": 8,
            "k_rem": 4,
            "haar_seed": 101,
        },
        {
            "pair_idx": 0,
            "round": "1.1",
            "ply": 2,
            "player_id": "arm_b",
            "triggered": False,
            "move_uci": "e7e5",
            "donor_calls": 0,
            "elapsed_ms": 50.0,
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    pgn_games_ok = [{"pair_idx": 0, "round": "1.1", "moves_uci": ["e2e4", "e7e5"]}]
    res_ok = analyze_platos_key_ply_telemetry(
        jsonl_path, player_a_id="arm_a", pgn_games=pgn_games_ok
    )
    assert res_ok["arm_a_trigger_rate"] == pytest.approx(1.0)
    assert res_ok["arm_a_donor_calls"] == 1
    assert res_ok["haar_seed_counts"] == {"101": 1}
    assert res_ok["pgn_alignment"]["passed"] is True

    pgn_games_bad = [{"pair_idx": 0, "round": "1.1", "moves_uci": ["d2d4", "e7e5"]}]
    res_bad = analyze_platos_key_ply_telemetry(
        jsonl_path, player_a_id="arm_a", pgn_games=pgn_games_bad
    )
    assert res_bad["pgn_alignment"]["move_mismatches"] == 1
    assert res_bad["pgn_alignment"]["passed"] is False


def test_compute_shared_fen4_move_agreement(tmp_path: Path) -> None:
    pgn1 = tmp_path / "m1.pgn"
    pgn2 = tmp_path / "m2.pgn"
    # From startpos: P_A plays e2e4, P_B plays d2d4 -> 1 shared FEN4 (startpos), 1 override
    # After 1. e2e4: P_B plays e7e5; in game 2, P_A plays e7e5 -> 1 shared FEN4, 0 overrides
    _write_synthetic_pgn(
        pgn1,
        [("PlayerA", "PlayerB", ["e2e4", "e7e5", "g1f3"], "1/2-1/2", 0, "1.1")],
    )
    _write_synthetic_pgn(
        pgn2,
        [
            ("PlayerB", "PlayerA", ["d2d4", "d7d5"], "1/2-1/2", 0, "1.2"),
            ("PlayerC", "PlayerA", ["e2e4", "e7e5"], "1/2-1/2", 1, "2.1"),
        ],
    )
    res = compute_shared_fen4_move_agreement(
        [pgn1, pgn2],
        comparison_pairs=[("a_vs_b", "PlayerA", "PlayerB")],
    )
    comp = res["comparisons"]["a_vs_b"]
    assert comp["shared_fen4s"] == 2
    assert comp["move_overrides"] == 1
    assert comp["move_agreements"] == 1
    assert comp["override_rate"] == pytest.approx(0.5)
    assert res["determinism_conflicts_by_player"]["PlayerA"] == 0


def test_aggregate_h2h256_search_telemetry_dedupes() -> None:
    g0 = {
        "pair_idx": 0,
        "player_a_color": "white",
        "wall_sec": 100.0,
        "player_a_moves": 20,
        "player_a_nn_evals": 2000,
        "player_a_nn_calls": 200,
        "player_a_nn_sec": 60.0,
        "player_a_search_sec": 60.0,
        "player_b_moves": 20,
        "player_b_nn_evals": 2100,
        "player_b_nn_calls": 210,
        "player_b_nn_sec": 40.0,
        "player_b_search_sec": 40.0,
    }
    # Duplicate g0 in chunk c2 must be ignored
    res = aggregate_h2h256_search_telemetry([("c1", {"games": [g0]}), ("c2", {"games": [g0]})])
    assert res["n_games"] == 1
    assert res["pln_r12"]["mean_nn_evals_per_move"] == pytest.approx(100.0)
    assert res["base_r8"]["mean_nn_evals_per_move"] == pytest.approx(105.0)
    assert res["search_sec_ratio_pln_over_base"] == pytest.approx(1.5)


def test_run_sf171_autopsy_40g_synthetic() -> None:
    b0 = chess.Board()
    f0 = canonical_fen4(b0.fen())
    b0.push_uci("e2e4")
    f1 = canonical_fen4(b0.fen())
    b0.push_uci("e7e5")
    f2 = canonical_fen4(b0.fen())

    parsed_games = [
        {
            "game_idx": 0,
            "chunk_idx": 0,
            "white": "PLN",
            "black": "Base",
            "arm_a_is_white": True,
            "result": "0-1",
            "arm_a_score": 0.0,
            "arm_a_outcome": "L",
            "n_plies": 2,
            "plies": [
                {
                    "ply": 1,
                    "mover": "arm_a",
                    "mover_is_white": True,
                    "phase": "opening",
                    "fen4_before": f0,
                    "full_fen_before": chess.STARTING_FEN,
                    "fen4_after": f1,
                    "move_uci": "e2e4",
                },
                {
                    "ply": 2,
                    "mover": "arm_b",
                    "mover_is_white": False,
                    "phase": "opening",
                    "fen4_before": f1,
                    "full_fen_before": f1 + " 0 1",
                    "fen4_after": f2,
                    "move_uci": "e7e5",
                },
            ],
        }
    ]
    # arm_a drops from +20 to -180 (200cp blunder), arm_b maintains -180 (0cp loss)
    sf_map = {f0: 20.0, f1: -180.0, f2: -180.0}
    out = run_sf171_autopsy_40g(parsed_games, sf_map, n_boot=100, seed=7)
    dh = out["diagnostic_highlights"]
    assert dh["overall_acpl_pln"] == pytest.approx(200.0)
    assert dh["overall_acpl_base"] == pytest.approx(0.0)
    assert dh["overall_blunder_150_rate_pln"] == pytest.approx(1.0)
    assert dh["overall_blunder_150_rate_base"] == pytest.approx(0.0)
    assert dh["worst_phase_for_pln"] == "opening"


def test_strict_fide_ledger_and_compact_summary() -> None:
    mat_ok = {
        "total_pgn_games_replayed": 400,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    h2h_ok = {
        "total_pgn_games_replayed": 40,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    ledger = build_strict_fide_ledger_verification(
        matrix_forensic_totals=mat_ok,
        h2h_forensic_totals=h2h_ok,
    )
    assert ledger["cumulative_strict_fide_games"] == 6962
    assert ledger["cumulative_violations"] == 0
    assert ledger["passed"] is True

    h2h_bad = dict(h2h_ok, illegal_moves=1, passed=False)
    ledger_bad = build_strict_fide_ledger_verification(
        matrix_forensic_totals=mat_ok,
        h2h_forensic_totals=h2h_bad,
    )
    assert ledger_bad["cumulative_violations"] == 1
    assert ledger_bad["passed"] is False

    # Minimal report -> compact summary passes sanitization gates
    stub_match = {
        "stats": {
            "total_games": 100,
            "score_p1": 50.5,
            "wins_p1": 23,
            "draws": 55,
            "losses_p1": 22,
            "pentanomial": {"LL": 4, "LD": 11, "WL_DD": 16, "WD": 18, "WW": 1},
            "bt_elo_delta": {"elo": 3.47, "ci_low": -45.42, "ci_high": 48.96},
            "opening_pair_permutation": {"p_two_sided": 1.0, "p_one_sided_less": 0.5},
            "pentanomial_sprt_0_50": {"llr": -1.73, "decision": "inconclusive"},
        },
        "forensic_pgn_audit": {"mean_plies": 84.17},
        "termination_rates": {"checkmate_rate": 0.45, "threefold_repetition_rate": 0.52},
        "ply_telemetry": {"arm_a_mean_elapsed_ms": 900.0},
    }
    report = {
        "schema_version": "interp36_v1",
        "repo_root": ".",
        "elapsed_seconds": 12.3,
        "sf_engine": "Stockfish 17.1",
        "sf_depth": 10,
        "pln_400g_matrix": {
            "forensic_totals": mat_ok,
            "matches": {
                MATCH_R8_VS_PLN: stub_match,
                MATCH_R4_VS_PLN: stub_match,
                MATCH_R8_VS_DENSE: stub_match,
                MATCH_HAAR_VS_PLN: stub_match,
            },
            "pooled_200g_pln_procrustes_vs_native": {
                "total_games": 200,
                "score_p1": 104.5,
                "score_rate_p1": 0.5225,
                "wins_p1": 50,
                "draws": 109,
                "losses_p1": 41,
                "pentanomial": {"LL": 5, "LD": 24, "WL_DD": 32, "WD": 35, "WW": 4},
                "bt_elo_delta": {"elo": 15.65, "ci_low": -15.0, "ci_high": 46.0},
                "opening_pair_permutation": {"p_two_sided": 0.35},
                "pentanomial_sprt_0_50": {"llr": -1.46, "decision": "inconclusive"},
            },
            "geometric_specificity": {
                "r8_vs_haar_elo_delta": 318.82,
                "r4_vs_haar_elo_delta": 343.20,
                "r4_vs_r8_elo_delta": 24.38,
                "paired_r8_vs_haar": {"p_two_sided": 1e-5},
                "paired_r4_vs_haar": {"p_two_sided": 1e-5},
                "paired_r4_vs_r8": {"p_two_sided": 0.45},
            },
            "r4_vs_r8_diagnosis": {
                "r8_live_override_rate": 0.1351,
                "r4_live_override_rate": 0.1095,
                "haar3_live_override_rate": 0.3398,
                "r8_vs_r4_shared_agreement_rate": 0.9032,
                "r8_vs_dense_agreement_rate": 0.7548,
                "native_pln_vs_dense_agreement_rate": 0.7047,
                "explanation": "synthetic",
            },
        },
        "h2h256_pln_vs_base_40g": {
            "forensic_totals": h2h_ok,
            "pooled": {
                "total_games": 40,
                "total_pairs": 20,
                "score_p1": 15.0,
                "score_rate_p1": 0.375,
                "wins_p1": 5,
                "draws": 20,
                "losses_p1": 15,
                "pentanomial": {"LL": 3, "LD": 6, "WL_DD": 9, "WD": 2, "WW": 0},
                "bt_elo_delta": {"elo": -88.74, "ci_low": -168.4, "ci_high": -26.11},
                "opening_pair_permutation": {
                    "p_two_sided": 0.0390625,
                    "p_one_sided_less": 0.01953125,
                },
                "pentanomial_sprt_0_50": {"llr": -2.700422, "decision": "inconclusive"},
            },
            "color_split": {"white_score": 8.0, "black_score": 7.0},
            "search_telemetry": {"n_games": 40},
        },
        "sf_autopsy_40g": {
            "diagnostic_highlights": {
                "overall_acpl_pln": 30.0,
                "overall_acpl_base": 25.0,
                "overall_acpl_diff_pln_minus_base": 5.0,
                "contested_acpl_pln": 28.0,
                "contested_acpl_base": 23.0,
                "contested_acpl_diff_pln_minus_base": 5.0,
                "overall_blunder_150_rate_pln": 0.05,
                "overall_blunder_150_rate_base": 0.03,
                "overall_blunder_300_rate_pln": 0.02,
                "overall_blunder_300_rate_base": 0.01,
                "phase_breakdown": {},
                "worst_phase_for_pln": "endgame",
            },
            "paired_game_acpl_diff_arm_a_minus_arm_b": {
                "overall": {"p_value": 0.05},
                "contested": {"p_value": 0.04},
            },
            "first_blunder_attribution": {
                "all_decisive": {
                    "n_decisive_games": 20,
                    "first_blunder_by_loser": 16,
                    "loser_first_blunder_rate": 0.8,
                    "phase_counts": {"opening": 2, "middlegame": 8, "endgame": 6},
                },
                "arm_a_losses": {"first_blunder_by_loser": 12},
                "arm_a_wins": {"first_blunder_by_loser": 4},
            },
        },
        "strict_fide_ledger": ledger,
    }
    summary = build_compact_interp36_summary(report)
    assert summary["repo_root"] == "."
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []
