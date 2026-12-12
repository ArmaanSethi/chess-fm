"""Unit and forensic contract tests for INTERP #44 (10,022g Strict-FIDE Closure)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp44 import (
    CHAMPION_MCTS32_C1_MATCH_ID,
    CHAMPION_MCTS32_C2_MATCH_ID,
    EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES,
    PRIOR_LOOP50M_VS_DENSE_MCTS256_ELO,
    PRIOR_STRICT_FIDE_GAMES,
    analyze_champion_mcts32_pooled_100g,
    analyze_r8_to_r16_extrapolation_2x2_400g,
    build_compact_interp44_summary,
    build_strict_fide_ledger_verification_interp44,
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
    game.headers["Event"] = "TestINTERP44"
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
        # Game 1: A plays White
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

        # Game 2: A plays Black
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
                "b_sec": 0.15,
            }
        )
        pair_records.append(
            {
                "pair_idx": pidx,
                "opening_fen": chess.STARTING_FEN,
                "score_p1_as_white": s1,
                "score_p1_as_black": s2,
                "pair_score": s1 + s2,
            }
        )

    (chunk_dir / f"{match_id}.pgn").write_text("\n\n".join(pgn_chunks) + "\n", encoding="utf-8")
    (chunk_dir / f"{match_id}_plies.jsonl").write_text(
        "\n".join(jsonl_lines) + "\n", encoding="utf-8"
    )
    summary = {
        "kernel_id": f"test-mcts32-c{chunk_num}",
        "chunk_num": chunk_num,
        "total_loops": 8,
        "loop_regime": "ouro_halt",
        "mcts_nodes": 32,
        "match": {
            "match_id": match_id,
            "player_a_id": player_a_id,
            "player_a_label": player_a_label,
            "player_b_id": player_b_id,
            "player_b_label": player_b_label,
            "completed_pair_indices": list(pair_indices),
            "remaining_pair_indices": [],
            "match_complete": True,
            "wall_sec": 1.0,
            "telemetry": {},
            "stats": {"bt_elo_delta": {"elo": 0.0}},
            "pair_records": pair_records,
            "games": games_meta,
        },
    }
    (chunk_dir / "h2h_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _write_synthetic_sf_ladder(
    ladder_dir: Path,
    *,
    model_label: str,
    model_loops: int,
    anchor_specs: list[tuple[int, list[tuple[bool, bool]]]],
) -> None:
    """Write synthetic Stockfish-17.1 R=16 ladder JSON and per-anchor Strict-FIDE PGNs."""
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
                "telemetry": {"model_total_moves": n_g * 4, "model_mean_ms_per_move": 25.0},
                "games": games_meta,
            }
        )

    summary = {
        "kernel_id": f"test-sf-{model_label}",
        "model_label": model_label,
        "model_preset": "test",
        "model_loop_regime": "ouro_halt",
        "model_loops": model_loops,
        "model_nodes": 1,
        "stockfish_id": "Stockfish 17.1",
        "stockfish_movetime_sec": 0.05,
        "requested_sf_elos": [e for e, _ in anchor_specs],
        "max_plies": 400,
        "total_games": total_games,
        "bradley_terry": {"elo": 2100.0},
        "per_anchor": per_anchor,
    }
    (ladder_dir / "stockfish_match.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def _write_synthetic_interp43_summary(path: Path) -> None:
    """Write a minimal INTERP #43 summary JSON with R=8 and MCTS-32 baselines."""
    payload = {
        "tpu_p1b_sf171_elo_ladders_560g": {
            "loop_50m_scaled_n1_200g": {
                "bt_elo": 2472.56,
                "bt_std_error": 27.74,
                "bt_elo_ci95": [2416.7, 2526.32],
                "total_games": 200,
                "wdl": "89-48-63",
                "score": 113.0,
                "score_rate": 0.565,
                "per_anchor": [
                    {
                        "effective_sf_elo": 2000,
                        "wdl": "26-7-7",
                        "score_rate": 0.7375,
                        "single_anchor_bt_elo": 2179.45,
                    },
                    {
                        "effective_sf_elo": 2400,
                        "wdl": "20-15-5",
                        "score_rate": 0.6875,
                        "single_anchor_bt_elo": 2536.97,
                    },
                ],
            },
            "loop_1m_scaled_pln_n1_200g": {
                "bt_elo": 2025.05,
                "bt_std_error": 31.59,
                "bt_elo_ci95": [1963.8, 2089.43],
                "total_games": 200,
                "wdl": "84-41-75",
                "score": 104.5,
                "score_rate": 0.5225,
                "per_anchor": [
                    {
                        "effective_sf_elo": 1600,
                        "wdl": "32-5-3",
                        "score_rate": 0.8625,
                        "single_anchor_bt_elo": 1918.98,
                    },
                    {
                        "effective_sf_elo": 2000,
                        "wdl": "12-9-19",
                        "score_rate": 0.4125,
                        "single_anchor_bt_elo": 1938.57,
                    },
                ],
            },
            "mcts32_search_scaling_gain_1m": {
                "elo_delta_a_minus_b": 349.0,
                "se_combined": 40.54,
                "wald_z": 8.6098,
                "wald_p_two_sided": 7.316361813054488e-18,
            },
        }
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_champion_mcts32_pooling_and_turnaround(tmp_path: Path) -> None:
    """Pooling disjoint C1 + C2 verifies 0 overlap, Strict-FIDE replay, and turnaround swing."""
    c1_dir = tmp_path / "c1"
    c2_dir = tmp_path / "c2"

    # 3 pairs in C1 (0..2) -> 4/6 wins; 3 pairs in C2 (3..5) -> 3/6 wins => pooled 7/12 = 58.33%
    _write_synthetic_mcts_chunk(
        c1_dir,
        match_id=CHAMPION_MCTS32_C1_MATCH_ID,
        chunk_num=1,
        pair_indices=[0, 1, 2],
        a_win_white_pairs={0, 1, 2},
        a_win_black_pairs={0},
    )
    _write_synthetic_mcts_chunk(
        c2_dir,
        match_id=CHAMPION_MCTS32_C2_MATCH_ID,
        chunk_num=2,
        pair_indices=[3, 4, 5],
        a_win_white_pairs={3, 4},
        a_win_black_pairs={3},
    )

    out = analyze_champion_mcts32_pooled_100g(
        c1_dir=c1_dir,
        c2_dir=c2_dir,
        expected_chunk_games=6,
        seed=20261244,
    )

    assert out["pair_overlap_count"] == 0
    assert out["pair_disjoint_verified"] is True
    assert out["forensic_totals_100g"]["passed"] is True
    assert out["forensic_totals_100g"]["total_pgn_games_replayed"] == 12
    assert out["pooled_100g"]["total_games"] == 12
    assert out["pooled_100g"]["score_a"] == 7.0
    assert out["pooled_100g"]["bt_elo"] > 0.0
    assert out["pooled_100g"]["pgn_jsonl_aligned"] is True

    # Turnaround vs prior -88.74 Elo baseline must be strictly positive and sign-flipped
    turn = out["turnaround_vs_prior_loop50m_mcts256"]
    expected_swing = round(out["pooled_100g"]["bt_elo"] - PRIOR_LOOP50M_VS_DENSE_MCTS256_ELO, 2)
    assert abs(turn["turnaround_elo_swing"] - expected_swing) < 1e-6
    assert turn["sign_flip_to_positive"] is True


def test_champion_mcts32_overlap_detection_fails_gate(tmp_path: Path) -> None:
    """Overlapping pair indices between C1 and C2 must be detected and fail the forensic gate."""
    c1_dir = tmp_path / "c1_ov"
    c2_dir = tmp_path / "c2_ov"

    _write_synthetic_mcts_chunk(
        c1_dir,
        match_id=CHAMPION_MCTS32_C1_MATCH_ID,
        chunk_num=1,
        pair_indices=[0, 1, 2],
        a_win_white_pairs={0, 1},
        a_win_black_pairs={0},
    )
    # Pair 2 overlaps with C1!
    _write_synthetic_mcts_chunk(
        c2_dir,
        match_id=CHAMPION_MCTS32_C2_MATCH_ID,
        chunk_num=2,
        pair_indices=[2, 3, 4],
        a_win_white_pairs={2, 3},
        a_win_black_pairs={2},
    )

    out = analyze_champion_mcts32_pooled_100g(
        c1_dir=c1_dir,
        c2_dir=c2_dir,
        expected_chunk_games=6,
        seed=20261244,
    )

    assert out["pair_overlap_indices"] == [2]
    assert out["pair_overlap_count"] == 1
    assert out["pair_disjoint_verified"] is False
    assert out["forensic_totals_100g"]["c1_c2_pair_overlap"] == 1
    assert out["forensic_totals_100g"]["passed"] is False
    assert out["pooled_100g"]["forensic_passed"] is False


def test_r8_to_r16_extrapolation_2x2_delta_and_wald_z(tmp_path: Path) -> None:
    """R=16 SF ladders replay cleanly, compute negative R=16 - R=8 deltas & Wald z vs MCTS-32."""
    l50_dir = tmp_path / "l50_r16"
    l1_dir = tmp_path / "l1_r16"
    i43_path = tmp_path / "interp43_summary.json"
    _write_synthetic_interp43_summary(i43_path)

    # 50M R=16: scores ~50% across SF 2000 & 2400 -> BT Elo ~2200 (< 2472.56 R=8 baseline)
    _write_synthetic_sf_ladder(
        l50_dir,
        model_label="ChessFM-v2-Loop50M-Scaled-TPU-P1B-OuroHalt-R16-N1",
        model_loops=16,
        anchor_specs=[
            (2000, [(True, True), (True, False), (True, False)]),
            (2400, [(True, False), (False, False), (False, False)]),
        ],
    )
    # 1M R=16: scores ~50% across SF 1600 & 2000 -> BT Elo ~1800 (< 2025.05 R=8 baseline)
    _write_synthetic_sf_ladder(
        l1_dir,
        model_label="ChessFM-v2-Loop1M-Scaled-PLN-TPU-P1B-OuroHalt-R16-N1",
        model_loops=16,
        anchor_specs=[
            (1600, [(True, True), (True, False), (True, False)]),
            (2000, [(True, False), (False, False), (False, False)]),
        ],
    )

    out = analyze_r8_to_r16_extrapolation_2x2_400g(
        loop50m_r16_dir=l50_dir,
        loop1m_r16_dir=l1_dir,
        interp43_summary_path=i43_path,
        expected_50m_r16_games=12,
        expected_1m_r16_games=12,
        seed=20261244,
    )

    assert out["forensic_totals_400g"]["passed"] is True
    assert out["forensic_totals_400g"]["total_pgn_games_replayed"] == 24
    assert out["r8_baselines_from_interp43_not_double_counted"]["already_in_ledger"] is True

    d50 = out["extrapolation_delta_50m_r16_minus_r8"]
    d1 = out["extrapolation_delta_1m_r16_minus_r8"]
    assert d50["elo_delta_a_minus_b"] < 0.0
    assert d1["elo_delta_a_minus_b"] < 0.0
    assert d50["wald_z"] < 0.0
    assert d1["wald_z"] < 0.0
    assert len(d50["per_anchor_deltas"]) == 2
    assert len(d1["per_anchor_deltas"]) == 2

    svl = out["search_vs_latent_extrapolation"]
    assert svl["both_scales_degrade_beyond_r_train_8"] is True
    assert svl["mcts32_search_gain_1m_elo_delta"] == 349.0
    assert svl["mcts32_minus_r16_1m_advantage_elo"] > 349.0
    assert svl["verdict"] == "explicit_search_dominates_uncalibrated_latent_extrapolation"


def test_strict_fide_ledger_10022_milestone_verification() -> None:
    """Ledger verifies 9,522 + 500 = 10,022 games (10k milestone) and rejects violations/overlap."""
    clean_champ = {
        "total_pgn_games_replayed": 100,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "c1_c2_pair_overlap": 0,
        "passed": True,
    }
    clean_extrap = {
        "total_pgn_games_replayed": 400,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }

    ledger_ok = build_strict_fide_ledger_verification_interp44(
        champion_mcts32_100g_forensic=clean_champ,
        extrapolation_400g_forensic=clean_extrap,
    )
    assert ledger_ok["prior_verified_games"] == PRIOR_STRICT_FIDE_GAMES == 9522
    assert ledger_ok["new_interp44_total_games"] == 500
    assert (
        ledger_ok["cumulative_strict_fide_games"] == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES == 10022
    )
    assert ledger_ok["crossed_10k_milestone"] is True
    assert ledger_ok["milestone_10000_exceeded_by"] == 22
    assert ledger_ok["cumulative_violations"] == 0
    assert ledger_ok["passed"] is True

    # Violation fails ledger gate
    bad_extrap = dict(clean_extrap, illegal_moves=1)
    ledger_bad_v = build_strict_fide_ledger_verification_interp44(
        champion_mcts32_100g_forensic=clean_champ,
        extrapolation_400g_forensic=bad_extrap,
    )
    assert ledger_bad_v["cumulative_violations"] == 1
    assert ledger_bad_v["passed"] is False

    # Pair overlap fails ledger gate
    bad_champ = dict(clean_champ, c1_c2_pair_overlap=2)
    ledger_bad_ov = build_strict_fide_ledger_verification_interp44(
        champion_mcts32_100g_forensic=bad_champ,
        extrapolation_400g_forensic=clean_extrap,
    )
    assert ledger_bad_ov["c1_c2_pair_overlap"] == 2
    assert ledger_bad_ov["passed"] is False


def test_compact_interp44_summary_serialization_hygiene(tmp_path: Path) -> None:
    """Compact summary serializes cleanly with 0 forbidden paths and 0 NaN/Inf values."""
    c1_dir = tmp_path / "c1"
    c2_dir = tmp_path / "c2"
    l50_dir = tmp_path / "l50_r16"
    l1_dir = tmp_path / "l1_r16"
    i43_path = tmp_path / "interp43_summary.json"

    _write_synthetic_mcts_chunk(
        c1_dir,
        match_id=CHAMPION_MCTS32_C1_MATCH_ID,
        chunk_num=1,
        pair_indices=[0, 1],
        a_win_white_pairs={0, 1},
        a_win_black_pairs={0},
    )
    _write_synthetic_mcts_chunk(
        c2_dir,
        match_id=CHAMPION_MCTS32_C2_MATCH_ID,
        chunk_num=2,
        pair_indices=[2, 3],
        a_win_white_pairs={2},
        a_win_black_pairs={2},
    )
    _write_synthetic_sf_ladder(
        l50_dir,
        model_label="ChessFM-v2-Loop50M-Scaled-TPU-P1B-OuroHalt-R16-N1",
        model_loops=16,
        anchor_specs=[(2000, [(True, False), (True, True)])],
    )
    _write_synthetic_sf_ladder(
        l1_dir,
        model_label="ChessFM-v2-Loop1M-Scaled-PLN-TPU-P1B-OuroHalt-R16-N1",
        model_loops=16,
        anchor_specs=[(1600, [(True, False), (True, True)])],
    )
    _write_synthetic_interp43_summary(i43_path)

    champ = analyze_champion_mcts32_pooled_100g(
        c1_dir=c1_dir, c2_dir=c2_dir, expected_chunk_games=4, seed=20261244
    )
    extrap = analyze_r8_to_r16_extrapolation_2x2_400g(
        loop50m_r16_dir=l50_dir,
        loop1m_r16_dir=l1_dir,
        interp43_summary_path=i43_path,
        expected_50m_r16_games=4,
        expected_1m_r16_games=4,
        seed=20261244,
    )
    ledger = build_strict_fide_ledger_verification_interp44(
        champion_mcts32_100g_forensic=champ["forensic_totals_100g"],
        extrapolation_400g_forensic=extrap["forensic_totals_400g"],
    )

    report = {
        "schema_version": "interp44_v1",
        "analysis": "INTERP #44",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": 0.5,
        "strict_fide_ledger": ledger,
        "champion_mcts32_pooled_100g": champ,
        "r8_to_r16_extrapolation_2x2_400g": extrap,
    }
    summary = sanitize_for_json(build_compact_interp44_summary(report))

    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []
    encoded = json.dumps(summary, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["schema_version"] == "interp44_v1"
    assert decoded["analysis"] == "INTERP #44"
    assert "champion_mcts32_pooled_100g" in decoded
    assert "r8_to_r16_extrapolation_2x2_400g" in decoded
    assert "strict_fide_ledger" in decoded
