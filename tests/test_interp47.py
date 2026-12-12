"""Unit and forensic contract tests for INTERP #47 (10,988g Strict-FIDE Closure)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp44 import CHAMPION_MCTS32_C1_MATCH_ID, CHAMPION_MCTS32_C2_MATCH_ID
from chessfm.interp.interp45 import fit_log_linear_search_scaling_law
from chessfm.interp.interp47 import (
    CHAMPION_MCTS32_C3_MATCH_ID,
    EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES,
    PRIOR_STRICT_FIDE_GAMES,
    analyze_champion_mcts32_pooled_150g,
    analyze_iso_search_architecture_frontier_136g,
    analyze_sub1m_mcts512_supergm_60g,
    build_compact_interp47_summary,
    build_strict_fide_ledger_verification_interp47,
    compute_per_anchor_architecture_comparison,
)
from chessfm.interp.latent_safety import sanitize_for_json


def _make_checkmate_game(
    *,
    pair_idx: int,
    round_str: str,
    white: str,
    black: str,
    white_wins: bool,
) -> tuple[chess.pgn.Game, list[str], str]:
    """Create a legal Strict-FIDE checkmate PGN game (Scholar's or Fool's mate)."""
    game = chess.pgn.Game()
    game.headers["Event"] = "TestINTERP47"
    game.headers["Site"] = "UnitTest"
    game.headers["Round"] = round_str
    game.headers["PairIndex"] = str(pair_idx)
    game.headers["White"] = white
    game.headers["Black"] = black

    if white_wins:
        moves_uci = ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"]
        result = "1-0"
    else:
        moves_uci = ["f2f3", "e7e5", "g2g4", "d8h4"]
        result = "0-1"

    game.headers["Result"] = result
    game.headers["Termination"] = "checkmate"
    node = game
    board = chess.Board()
    for uci in moves_uci:
        mv = chess.Move.from_uci(uci)
        assert mv in board.legal_moves
        board.push(mv)
        node = node.add_variation(mv)
    assert board.is_checkmate()
    return game, moves_uci, result


def _write_synthetic_sf_ladder(
    ladder_dir: Path,
    *,
    model_label: str,
    model_loops: int,
    model_nodes: int,
    anchor_specs: list[tuple[int, list[tuple[bool, bool]]]],
) -> None:
    """Write synthetic Stockfish-17.1 ladder JSON and per-anchor Strict-FIDE PGNs."""
    ladder_dir.mkdir(parents=True, exist_ok=True)
    per_anchor: list[dict[str, Any]] = []
    total_games = 0

    for sf_elo, pair_results in anchor_specs:
        anchor_id = f"sf_elo_{sf_elo}"
        a_dir = ladder_dir / anchor_id
        a_dir.mkdir(parents=True, exist_ok=True)
        sf_label = f"Stockfish 17.1 (Elo {sf_elo})"

        pgn_chunks: list[str] = []
        games_meta: list[dict[str, Any]] = []
        score_sum = 0.0

        for pidx, (win_w, win_b) in enumerate(pair_results):
            g1, m1, r1 = _make_checkmate_game(
                pair_idx=pidx,
                round_str=f"{pidx + 1}.1",
                white=model_label,
                black=sf_label,
                white_wins=win_w,
            )
            pgn_chunks.append(str(g1))
            s1 = 1.0 if win_w else 0.0
            score_sum += s1
            games_meta.append(
                {
                    "sf_elo": sf_elo,
                    "pair_idx": pidx,
                    "round": f"{pidx + 1}.1",
                    "model_color": "white",
                    "model_score": s1,
                    "result": r1,
                    "plies": len(m1),
                    "termination": "checkmate",
                }
            )

            g2, m2, r2 = _make_checkmate_game(
                pair_idx=pidx,
                round_str=f"{pidx + 1}.2",
                white=sf_label,
                black=model_label,
                white_wins=(not win_b),
            )
            pgn_chunks.append(str(g2))
            s2 = 1.0 if win_b else 0.0
            score_sum += s2
            games_meta.append(
                {
                    "sf_elo": sf_elo,
                    "pair_idx": pidx,
                    "round": f"{pidx + 1}.2",
                    "model_color": "black",
                    "model_score": s2,
                    "result": r2,
                    "plies": len(m2),
                    "termination": "checkmate",
                }
            )

        (a_dir / "stockfish_match.pgn").write_text("\n\n".join(pgn_chunks) + "\n", encoding="utf-8")
        n_g = len(pair_results) * 2
        total_games += n_g
        per_anchor.append(
            {
                "anchor_id": anchor_id,
                "requested_sf_elo": sf_elo,
                "effective_sf_elo": sf_elo,
                "total_games": n_g,
                "score": score_sum,
                "telemetry": {"model_total_moves": n_g * 4, "model_mean_ms_per_move": 120.0},
                "games": games_meta,
            }
        )

    summary = {
        "kernel_id": f"test-sf-{model_label}",
        "model_label": model_label,
        "model_preset": "test",
        "model_loop_regime": "ouro_halt",
        "model_loops": model_loops,
        "model_nodes": model_nodes,
        "stockfish_id": "Stockfish 17.1",
        "stockfish_movetime_sec": 0.05,
        "requested_sf_elos": [e for e, _ in anchor_specs],
        "max_plies": 400,
        "total_games": total_games,
        "bradley_terry": {"elo": 2700.0},
        "per_anchor": per_anchor,
    }
    (ladder_dir / "stockfish_match.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def _write_synthetic_mcts_chunk(
    chunk_dir: Path,
    *,
    match_id: str,
    chunk_num: int,
    pair_indices: list[int],
    a_win_white_pairs: set[int],
    a_win_black_pairs: set[int],
) -> None:
    """Write a single-match ``h2h_summary.json`` + PGN + per-ply JSONL chunk."""
    chunk_dir.mkdir(parents=True, exist_ok=True)
    player_a_id = "loop_50m_scaled_tpu_p1b_r8_mcts32"
    player_a_label = "ChessFM-v2-Loop50M-Scaled-TPU-P1B-R8-40.8M-MCTS32"
    player_b_id = "dense_58m_mcts32"
    player_b_label = "ChessFM-v2-Dense58M-58.2M-MCTS32"

    pgn_chunks: list[str] = []
    jsonl_lines: list[str] = []
    games_meta: list[dict[str, Any]] = []
    pair_records: list[dict[str, Any]] = []

    for pidx in pair_indices:
        w1 = pidx in a_win_white_pairs
        g1, moves1, res1 = _make_checkmate_game(
            pair_idx=pidx,
            round_str=f"{pidx + 1}.1",
            white=player_a_label,
            black=player_b_label,
            white_wins=w1,
        )
        pgn_chunks.append(str(g1))
        s1 = 1.0 if w1 else 0.0
        for ply_i, uci in enumerate(moves1):
            is_a = ply_i % 2 == 0
            jsonl_lines.append(
                json.dumps(
                    {
                        "match_id": match_id,
                        "pair_idx": pidx,
                        "round": f"{pidx + 1}.1",
                        "ply": ply_i + 1,
                        "player_id": player_a_id if is_a else player_b_id,
                        "move_uci": uci,
                        "nodes_used": 32,
                        "elapsed_ms": 100.0 if is_a else 50.0,
                    }
                )
            )
        games_meta.append(
            {
                "match_id": match_id,
                "pair_idx": pidx,
                "round": f"{pidx + 1}.1",
                "opening_fen": chess.STARTING_FEN,
                "player_a_color": "white",
                "white": player_a_label,
                "black": player_b_label,
                "result": res1,
                "player_a_score": s1,
                "plies": len(moves1),
                "termination": "checkmate",
                "a_moves": (len(moves1) + 1) // 2,
                "a_total_nodes": 32 * ((len(moves1) + 1) // 2),
                "a_sec": 0.4,
                "b_moves": len(moves1) // 2,
                "b_total_nodes": 32 * (len(moves1) // 2),
                "b_sec": 0.2,
            }
        )

        w2_for_a = pidx in a_win_black_pairs
        g2, moves2, res2 = _make_checkmate_game(
            pair_idx=pidx,
            round_str=f"{pidx + 1}.2",
            white=player_b_label,
            black=player_a_label,
            white_wins=(not w2_for_a),
        )
        pgn_chunks.append(str(g2))
        s2 = 1.0 if w2_for_a else 0.0
        for ply_i, uci in enumerate(moves2):
            is_a = ply_i % 2 == 1
            jsonl_lines.append(
                json.dumps(
                    {
                        "match_id": match_id,
                        "pair_idx": pidx,
                        "round": f"{pidx + 1}.2",
                        "ply": ply_i + 1,
                        "player_id": player_a_id if is_a else player_b_id,
                        "move_uci": uci,
                        "nodes_used": 32,
                        "elapsed_ms": 100.0 if is_a else 50.0,
                    }
                )
            )
        games_meta.append(
            {
                "match_id": match_id,
                "pair_idx": pidx,
                "round": f"{pidx + 1}.2",
                "opening_fen": chess.STARTING_FEN,
                "player_a_color": "black",
                "white": player_b_label,
                "black": player_a_label,
                "result": res2,
                "player_a_score": s2,
                "plies": len(moves2),
                "termination": "checkmate",
                "a_moves": len(moves2) // 2,
                "a_total_nodes": 32 * (len(moves2) // 2),
                "a_sec": 0.3,
                "b_moves": (len(moves2) + 1) // 2,
                "b_total_nodes": 32 * ((len(moves2) + 1) // 2),
                "b_sec": 0.2,
            }
        )
        pair_records.append(
            {
                "pair_idx": pidx,
                "opening_fen": chess.STARTING_FEN,
                "white_game_score": s1,
                "black_game_score": s2,
                "pair_score": s1 + s2,
            }
        )

    (chunk_dir / f"{match_id}.pgn").write_text("\n\n".join(pgn_chunks) + "\n", encoding="utf-8")
    (chunk_dir / f"{match_id}_plies.jsonl").write_text(
        "\n".join(jsonl_lines) + "\n", encoding="utf-8"
    )
    summary = {
        "kernel_id": f"test-champion-c{chunk_num}",
        "mcts_nodes": 32,
        "total_loops": 8,
        "loop_regime": "ouro_halt",
        "match": {
            "match_id": match_id,
            "player_a_id": player_a_id,
            "player_a_label": player_a_label,
            "player_b_id": player_b_id,
            "player_b_label": player_b_label,
            "completed_pair_indices": pair_indices,
            "games": games_meta,
            "pair_records": pair_records,
        },
    }
    (chunk_dir / "h2h_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _write_synthetic_interp45_summary(path45: Path) -> None:
    """Write minimal INTERP #45 summary containing 0.93M N=1, MCTS-32, MCTS-256 baselines."""
    payload45 = {
        "sub1m_supergm_search_scaling_120g": {
            "paired_baselines_not_double_counted": {
                "loop_1m_scaled_pln_n1_bt_elo": 2025.05,
                "loop_1m_scaled_pln_n1_bt_se": 31.59,
                "loop_1m_scaled_pln_n1_games": 200,
                "loop_1m_scaled_pln_mcts32_bt_elo": 2374.05,
                "loop_1m_scaled_pln_mcts32_bt_se": 25.4,
                "loop_1m_scaled_pln_mcts32_games": 160,
            },
            "loop_1m_scaled_pln_mcts256_120g": {
                "bt_elo": 2726.43,
                "bt_std_error": 27.91,
                "total_games": 120,
            },
        }
    }
    path45.write_text(json.dumps(payload45, indent=2), encoding="utf-8")


def test_four_point_log_linear_search_scaling_law_and_sub1m_mcts512(tmp_path: Path) -> None:
    """4-point log-linear OLS fits N={1,32,256,512} accurately and audits MCTS-512 frontier."""
    exact = fit_log_linear_search_scaling_law(
        [(1, 2000.0), (32, 2450.0), (256, 2720.0), (512, 2810.0)]
    )
    assert exact["n_points"] == 4
    assert exact["nodes"] == [1, 32, 256, 512]
    assert abs(exact["intercept_elo"] - 2000.0) < 1e-6
    assert abs(exact["slope_elo_per_doubling"] - 90.0) < 1e-6
    assert abs(exact["r_squared"] - 1.0) < 1e-6
    assert len(exact["interval_slopes"]) == 3

    # Empirical INTERP #47 4-point 0.93M curve
    emp = fit_log_linear_search_scaling_law(
        [(1, 2025.05), (32, 2374.05), (256, 2726.43), (512, 2849.60)]
    )
    assert emp["n_points"] == 4
    assert emp["slope_elo_per_doubling"] > 90.0
    assert emp["r_squared"] > 0.98
    assert emp["interval_slopes"][-1]["from_nodes"] == 256
    assert emp["interval_slopes"][-1]["to_nodes"] == 512
    assert abs(emp["interval_slopes"][-1]["elo_gain"] - 123.17) < 0.05

    # Synthetic 12-game MCTS-512 ladder (4 games per anchor across 2600/2800/3000)
    ladder_dir = tmp_path / "mcts512"
    _write_synthetic_sf_ladder(
        ladder_dir,
        model_label="ChessFM-v2-Loop1M-Scaled-PLN-MCTS512",
        model_loops=8,
        model_nodes=512,
        anchor_specs=[
            (2600, [(True, True), (True, False)]),
            (2800, [(True, False), (True, False)]),
            (3000, [(True, False), (False, False)]),
        ],
    )
    p45 = tmp_path / "interp45_summary.json"
    _write_synthetic_interp45_summary(p45)

    res = analyze_sub1m_mcts512_supergm_60g(
        ladder_dir,
        interp45_summary_path=p45,
        loop50m_mcts32_elo=2677.35,
        loop50m_mcts32_se=33.0,
        dense58m_mcts32_elo=2638.77,
        dense58m_mcts32_se=38.45,
        loop50m_mcts128_elo=2752.07,
        loop50m_mcts128_se=32.97,
        expected_games=12,
        seed=42,
    )
    assert res["forensic_totals_60g"]["passed"] is True
    assert res["forensic_totals_60g"]["total_pgn_games_replayed"] == 12
    assert res["log_linear_search_scaling_law_4pt"]["n_points"] == 4
    assert res["paired_baselines_not_double_counted"]["already_in_ledger"] is True
    assert res["parameter_efficiency_1m_mcts512"]["elo_per_log10_param"] > 400.0
    assert res["search_gain_n1_to_mcts512"]["elo_delta_a_minus_b"] > 500.0
    assert res["sub1m_mcts512_vs_40m_mcts32"]["sub1m_beats_opponent"] is True
    assert res["sub1m_mcts512_vs_dense58m_mcts32"]["sub1m_beats_opponent"] is True


def test_iso_search_architecture_frontier_136g(tmp_path: Path) -> None:
    """Iso-search frontier compares Loop-50M vs Dense-58M at MCTS-32 and quantifies MCTS-32->128."""
    comp = compute_per_anchor_architecture_comparison(
        [
            {"effective_sf_elo": 2600, "wdl": "11-5-4", "score_rate": 0.675},
            {"effective_sf_elo": 2800, "wdl": "0-9-11", "score_rate": 0.225},
            {"effective_sf_elo": 3000, "wdl": "2-3-15", "score_rate": 0.175},
        ],
        [
            {"effective_sf_elo": 2600, "wdl": "12-2-6", "score_rate": 0.65},
            {"effective_sf_elo": 2800, "wdl": "2-4-14", "score_rate": 0.20},
            {"effective_sf_elo": 3000, "wdl": "0-4-16", "score_rate": 0.10},
        ],
    )
    assert comp["shared_anchor_count"] == 3
    assert comp["a_beats_b_anchor_count"] == 3
    assert comp["a_beats_b_all_anchors"] is True

    d_loop32 = tmp_path / "loop50m_mcts32"
    d_dense32 = tmp_path / "dense58m_mcts32"
    d_loop128 = tmp_path / "loop50m_mcts128"

    _write_synthetic_sf_ladder(
        d_loop32,
        model_label="ChessFM-v2-Loop50M-Scaled-MCTS32",
        model_loops=8,
        model_nodes=32,
        anchor_specs=[
            (2600, [(True, True), (True, False)]),
            (2800, [(True, False), (False, False)]),
            (3000, [(True, False), (False, False)]),
        ],
    )
    _write_synthetic_sf_ladder(
        d_dense32,
        model_label="ChessFM-v2-Dense58M-MCTS32",
        model_loops=1,
        model_nodes=32,
        anchor_specs=[
            (2600, [(True, False), (True, False)]),
            (2800, [(False, False), (False, False)]),
            (3000, [(False, False), (False, False)]),
        ],
    )
    _write_synthetic_sf_ladder(
        d_loop128,
        model_label="ChessFM-v2-Loop50M-Scaled-MCTS128",
        model_loops=8,
        model_nodes=128,
        anchor_specs=[
            (2800, [(True, True), (True, False)]),
            (3000, [(True, False), (True, False)]),
        ],
    )

    res = analyze_iso_search_architecture_frontier_136g(
        d_loop32,
        d_dense32,
        d_loop128,
        expected_loop50m_mcts32_games=12,
        expected_dense58m_mcts32_games=12,
        expected_loop50m_mcts128_games=8,
        seed=42,
    )
    assert res["forensic_totals_136g"]["passed"] is True
    assert res["forensic_totals_136g"]["total_pgn_games_replayed"] == 32
    iso = res["iso_search_mcts32_loop50m_vs_dense58m"]
    assert iso["loop_beats_dense"] is True
    assert iso["loop_beats_dense_all_anchors"] is True
    assert iso["anchors_won_by_loop"] == 3
    assert math.isclose(iso["param_reduction_pct"], 29.86, abs_tol=0.05)
    assert res["loop_50m_mcts32_to_mcts128_gain"]["elo_delta_a_minus_b"] > 0.0
    assert res["loop_50m_mcts32_to_mcts128_gain"]["node_doublings"] == 2.0


def test_champion_mcts32_pooled_150g_disjoint_and_overlap_detection(tmp_path: Path) -> None:
    """Pools C1+C2+C3 with 0 overlap, separates new C3 ledger count, and flags pair overlap."""
    c1_dir = tmp_path / "c1"
    c2_dir = tmp_path / "c2"
    c3_dir = tmp_path / "c3"

    _write_synthetic_mcts_chunk(
        c1_dir,
        match_id=CHAMPION_MCTS32_C1_MATCH_ID,
        chunk_num=1,
        pair_indices=[0, 1, 2, 3, 4],
        a_win_white_pairs={0, 1, 2, 3},
        a_win_black_pairs={0, 1, 2},
    )
    _write_synthetic_mcts_chunk(
        c2_dir,
        match_id=CHAMPION_MCTS32_C2_MATCH_ID,
        chunk_num=2,
        pair_indices=[5, 6, 7, 8, 9],
        a_win_white_pairs={5, 6, 7},
        a_win_black_pairs={5, 6},
    )
    _write_synthetic_mcts_chunk(
        c3_dir,
        match_id=CHAMPION_MCTS32_C3_MATCH_ID,
        chunk_num=3,
        pair_indices=[10, 11, 12, 13, 14],
        a_win_white_pairs={10, 11, 12, 13},
        a_win_black_pairs={10, 11},
    )

    res = analyze_champion_mcts32_pooled_150g(
        c1_dir, c2_dir, c3_dir, expected_chunk_games=10, seed=42
    )
    assert res["pair_disjoint_verified"] is True
    assert res["pair_overlap_count"] == 0
    assert res["c1_pair_indices_range"] == [0, 4]
    assert res["c2_pair_indices_range"] == [5, 9]
    assert res["c3_pair_indices_range"] == [10, 14]
    assert res["c1_c2_already_in_ledger"] is True
    assert res["new_ledger_games_from_c3_only"] == 10
    assert res["forensic_totals_new_c3_50g"]["total_pgn_games_replayed"] == 10
    assert res["forensic_totals_new_c3_50g"]["passed"] is True
    assert res["forensic_totals_pooled_150g"]["total_pgn_games_replayed"] == 30
    assert res["pooled_150g"]["total_games"] == 30
    assert res["pooled_150g"]["bt_elo"] > 0.0
    assert res["turnaround_vs_prior_loop50m_mcts256"]["sign_flip_to_positive"] is True

    # Negative check: overlapping pair index 9 in C3 must fail disjoint audit
    c3_bad = tmp_path / "c3_overlap"
    _write_synthetic_mcts_chunk(
        c3_bad,
        match_id=CHAMPION_MCTS32_C3_MATCH_ID,
        chunk_num=3,
        pair_indices=[9, 10, 11, 12, 13],
        a_win_white_pairs={9, 10},
        a_win_black_pairs={9},
    )
    bad_res = analyze_champion_mcts32_pooled_150g(
        c1_dir, c2_dir, c3_bad, expected_chunk_games=10, seed=42
    )
    assert bad_res["pair_disjoint_verified"] is False
    assert bad_res["pair_overlap_count"] == 1
    assert bad_res["pair_overlap_indices"] == [9]
    assert bad_res["forensic_totals_new_c3_50g"]["passed"] is False


def test_strict_fide_ledger_verification_10988_pass_and_fail() -> None:
    """Verifies exact 10,742 + 246 = 10,988 ledger arithmetic and rejects any violation/overlap."""
    clean_60 = {
        "total_pgn_games_replayed": 60,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    clean_136 = {
        "total_pgn_games_replayed": 136,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    clean_50 = {
        "total_pgn_games_replayed": 50,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "c1_c2_c3_pair_overlap": 0,
        "passed": True,
    }

    ok = build_strict_fide_ledger_verification_interp47(
        sub1m_mcts512_60g_forensic=clean_60,
        iso_search_frontier_136g_forensic=clean_136,
        champion_mcts32_c3_50g_forensic=clean_50,
    )
    assert ok["prior_verified_games"] == PRIOR_STRICT_FIDE_GAMES == 10742
    assert ok["new_interp47_total_games"] == 246
    assert ok["cumulative_strict_fide_games"] == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES == 10988
    assert ok["cumulative_violations"] == 0
    assert ok["c1_c2_not_double_counted"] is True
    assert ok["passed"] is True

    # Fail on any violation
    bad_violation = dict(clean_60, illegal_moves=1, passed=False)
    fail_v = build_strict_fide_ledger_verification_interp47(
        sub1m_mcts512_60g_forensic=bad_violation,
        iso_search_frontier_136g_forensic=clean_136,
        champion_mcts32_c3_50g_forensic=clean_50,
    )
    assert fail_v["passed"] is False
    assert fail_v["cumulative_violations"] == 1

    # Fail on pair overlap
    bad_overlap = dict(clean_50, c1_c2_c3_pair_overlap=2)
    fail_o = build_strict_fide_ledger_verification_interp47(
        sub1m_mcts512_60g_forensic=clean_60,
        iso_search_frontier_136g_forensic=clean_136,
        champion_mcts32_c3_50g_forensic=bad_overlap,
    )
    assert fail_o["passed"] is False
    assert fail_o["c1_c2_c3_pair_overlap"] == 2


def test_compact_interp47_summary_sanitization_and_serialization(tmp_path: Path) -> None:
    """Compact INTERP #47 summary serializes cleanly with 0 forbidden paths and 0 NaN/Inf."""
    d_1m512 = tmp_path / "mcts512"
    d_loop32 = tmp_path / "loop32"
    d_dense32 = tmp_path / "dense32"
    d_loop128 = tmp_path / "loop128"
    c1, c2, c3 = tmp_path / "c1", tmp_path / "c2", tmp_path / "c3"

    _write_synthetic_sf_ladder(
        d_1m512,
        model_label="Loop1M-MCTS512",
        model_loops=8,
        model_nodes=512,
        anchor_specs=[(2600, [(True, True)]), (2800, [(True, False)]), (3000, [(False, False)])],
    )
    _write_synthetic_sf_ladder(
        d_loop32,
        model_label="Loop50M-MCTS32",
        model_loops=8,
        model_nodes=32,
        anchor_specs=[(2600, [(True, True)]), (2800, [(True, False)]), (3000, [(False, False)])],
    )
    _write_synthetic_sf_ladder(
        d_dense32,
        model_label="Dense58M-MCTS32",
        model_loops=1,
        model_nodes=32,
        anchor_specs=[(2600, [(True, False)]), (2800, [(False, False)]), (3000, [(False, False)])],
    )
    _write_synthetic_sf_ladder(
        d_loop128,
        model_label="Loop50M-MCTS128",
        model_loops=8,
        model_nodes=128,
        anchor_specs=[(2800, [(True, True)]), (3000, [(True, False)])],
    )
    for cdir, mid, num, pids in (
        (c1, CHAMPION_MCTS32_C1_MATCH_ID, 1, [0, 1]),
        (c2, CHAMPION_MCTS32_C2_MATCH_ID, 2, [2, 3]),
        (c3, CHAMPION_MCTS32_C3_MATCH_ID, 3, [4, 5]),
    ):
        _write_synthetic_mcts_chunk(
            cdir,
            match_id=mid,
            chunk_num=num,
            pair_indices=pids,
            a_win_white_pairs={pids[0]},
            a_win_black_pairs={pids[0]},
        )

    iso = analyze_iso_search_architecture_frontier_136g(
        d_loop32,
        d_dense32,
        d_loop128,
        expected_loop50m_mcts32_games=6,
        expected_dense58m_mcts32_games=6,
        expected_loop50m_mcts128_games=4,
        seed=7,
    )
    sub1m = analyze_sub1m_mcts512_supergm_60g(
        d_1m512,
        interp45_summary_path=None,  # exercises fallback constants cleanly
        loop50m_mcts32_elo=float(iso["loop_50m_scaled_mcts32_60g"]["bt_elo"]),
        loop50m_mcts32_se=float(iso["loop_50m_scaled_mcts32_60g"]["bt_std_error"]),
        dense58m_mcts32_elo=float(iso["dense_58m_mcts32_60g"]["bt_elo"]),
        dense58m_mcts32_se=float(iso["dense_58m_mcts32_60g"]["bt_std_error"]),
        loop50m_mcts128_elo=float(iso["loop_50m_scaled_mcts128_c1_16g"]["bt_elo"]),
        loop50m_mcts128_se=float(iso["loop_50m_scaled_mcts128_c1_16g"]["bt_std_error"]),
        expected_games=6,
        seed=7,
    )
    champ = analyze_champion_mcts32_pooled_150g(c1, c2, c3, expected_chunk_games=4, seed=7)
    ledger = build_strict_fide_ledger_verification_interp47(
        sub1m_mcts512_60g_forensic=sub1m["forensic_totals_60g"],
        iso_search_frontier_136g_forensic=iso["forensic_totals_136g"],
        champion_mcts32_c3_50g_forensic=champ["forensic_totals_new_c3_50g"],
    )

    report = {
        "schema_version": "interp47_v1",
        "analysis": "INTERP #47",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": 0.12,
        "strict_fide_ledger": ledger,
        "sub1m_mcts512_supergm_60g": sub1m,
        "iso_search_architecture_frontier_136g": iso,
        "champion_mcts32_pooled_150g": champ,
    }
    summary = sanitize_for_json(build_compact_interp47_summary(report))
    assert summary["schema_version"] == "interp47_v1"
    assert summary["sub1m_mcts512_supergm_60g"]["paired_baselines_not_double_counted"][
        "source"
    ] == ("interp45_default_constants")
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []
    serialized = json.dumps(summary, allow_nan=False)
    assert "/home/" not in serialized
    assert "NaN" not in serialized
