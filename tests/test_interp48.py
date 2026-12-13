"""Deterministic unit and forensic contract tests for INTERP #48 (11,194g Strict-FIDE Closure)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp44 import CHAMPION_MCTS32_C1_MATCH_ID, CHAMPION_MCTS32_C2_MATCH_ID
from chessfm.interp.interp47 import CHAMPION_MCTS32_C3_MATCH_ID
from chessfm.interp.interp48 import (
    CHAMPION_MCTS32_C4_MATCH_ID,
    EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES,
    PRIOR_STRICT_FIDE_GAMES,
    analyze_200g_champion_mcts32_and_mcts128_114g,
    analyze_pooled_sf171_elo_ladders,
    analyze_sub1m_2912_5pt_scaling_92g,
    analyze_tpu_shootout_v2_scale_inversion,
    build_compact_interp48_summary,
    build_strict_fide_ledger_verification_interp48,
    compute_scale_inversion_interaction,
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
    game.headers["Event"] = "TestINTERP48"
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
    anchor_specs: list[tuple[int, list[tuple[int, bool, bool]]]],
) -> None:
    """Write synthetic SF-17.1 ladder JSON and per-anchor Strict-FIDE PGNs with explicit pair_idx."""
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

        for pidx, win_w, win_b in pair_results:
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
        n_g = len(games_meta)
        total_games += n_g
        wins = int(score_sum)
        per_anchor.append(
            {
                "anchor_id": anchor_id,
                "requested_sf_elo": sf_elo,
                "effective_sf_elo": sf_elo,
                "total_games": n_g,
                "wins": wins,
                "draws": 0,
                "losses": n_g - wins,
                "score": score_sum,
                "telemetry": {
                    "model_total_moves": n_g * 3,
                    "model_mean_ms_per_move": 120.0,
                },
                "games": games_meta,
            }
        )

    payload = {
        "kernel_id": "unit_test_kernel",
        "model_label": model_label,
        "model_preset": "loop_1m_scaled",
        "model_loop_regime": "ouro_halt",
        "model_loops": model_loops,
        "model_nodes": model_nodes,
        "stockfish_id": "Stockfish 17.1",
        "stockfish_movetime_sec": 0.05,
        "max_plies": 400,
        "requested_sf_elos": [s[0] for s in anchor_specs],
        "total_games": total_games,
        "per_anchor": per_anchor,
        "bradley_terry": {"elo": 2850.0},
    }
    (ladder_dir / "stockfish_match.json").write_text(json.dumps(payload), encoding="utf-8")


def _write_synthetic_h2h_chunk(
    chunk_dir: Path,
    *,
    match_id: str,
    pair_specs: list[tuple[int, bool, bool]],
    player_a_id: str = "loop_50m_scaled_r8_mcts32",
    player_b_id: str = "dense_58m_mcts32",
) -> None:
    """Write a synthetic Strict-FIDE H2H chunk (h2h_summary.json + PGN + JSONL)."""
    chunk_dir.mkdir(parents=True, exist_ok=True)
    pgn_chunks: list[str] = []
    jsonl_lines: list[str] = []
    games_meta: list[dict[str, Any]] = []
    pair_indices: list[int] = []

    for pidx, a_wins_w, a_wins_b in pair_specs:
        pair_indices.append(pidx)
        for slot, (a_white, a_wins) in enumerate([(True, a_wins_w), (False, a_wins_b)], start=1):
            white = player_a_id if a_white else player_b_id
            black = player_b_id if a_white else player_a_id
            white_wins = a_wins if a_white else (not a_wins)
            g, moves, res = _make_checkmate_game(
                pair_idx=pidx,
                round_str=f"{pidx + 1}.{slot}",
                white=white,
                black=black,
                white_wins=white_wins,
            )
            pgn_chunks.append(str(g))
            a_score = 1.0 if a_wins else 0.0
            games_meta.append(
                {
                    "match_id": match_id,
                    "pair_idx": pidx,
                    "round": f"{pidx + 1}.{slot}",
                    "opening_fen": chess.STARTING_FEN,
                    "player_a_color": "white" if a_white else "black",
                    "white": white,
                    "black": black,
                    "player_a_score": a_score,
                    "result": res,
                    "plies": len(moves),
                    "termination": "checkmate",
                    "a_moves": (len(moves) + 1) // 2 if a_white else len(moves) // 2,
                    "a_total_nodes": 32 * ((len(moves) + 1) // 2 if a_white else len(moves) // 2),
                    "a_sec": 0.4,
                    "b_moves": len(moves) // 2 if a_white else (len(moves) + 1) // 2,
                    "b_total_nodes": 32 * (len(moves) // 2 if a_white else (len(moves) + 1) // 2),
                    "b_sec": 0.2,
                }
            )
            for ply_i, uci in enumerate(moves, start=1):
                mover = white if ply_i % 2 == 1 else black
                jsonl_lines.append(
                    json.dumps(
                        {
                            "match_id": match_id,
                            "pair_idx": pidx,
                            "round": f"{pidx + 1}.{slot}",
                            "ply": ply_i,
                            "player_id": mover,
                            "move_uci": uci,
                            "nodes_used": 32,
                            "elapsed_ms": 25.0,
                        }
                    )
                )

    (chunk_dir / f"{match_id}.pgn").write_text("\n\n".join(pgn_chunks) + "\n", encoding="utf-8")
    (chunk_dir / f"{match_id}_plies.jsonl").write_text(
        "\n".join(jsonl_lines) + "\n", encoding="utf-8"
    )
    summary = {
        "kernel_id": f"unit_test_{match_id}",
        "mcts_nodes": 32,
        "total_loops": 8,
        "loop_regime": "ouro_halt",
        "matches": {
            match_id: {
                "match_id": match_id,
                "player_a_id": player_a_id,
                "player_a_label": player_a_id,
                "player_b_id": player_b_id,
                "player_b_label": player_b_id,
                "completed_pair_indices": pair_indices,
                "games": games_meta,
            }
        },
    }
    (chunk_dir / "h2h_summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _write_synthetic_shootout_v2(root: Path) -> tuple[Path, Path]:
    """Write a complete 7-model synthetic TPU Shootout v2 fixture matching real numbers."""
    s1 = root / "stage1_loop1m"
    s2 = root / "stage2_loop50m_h2h"
    s1.mkdir(parents=True, exist_ok=True)
    s2.mkdir(parents=True, exist_ok=True)

    stage1_data = {
        "arloop": (41.59, 63.38, 54.82, 1653.80, 1500.14, 4658, 4.0788),
        "gram_schmidt": (38.78, 60.06, 53.61, 1592.00, 1480.00, 4858, 4.0608),
        "loop_mup": (23.59, 60.93, 59.40, 1608.00, 1580.00, 4925, 4.0569),
        "mhc_loop": (43.03, 61.12, 54.15, 1612.00, 1490.00, 4694, 4.0385),
        "ouro_halt": (36.11, 58.68, 52.82, 1568.00, 1466.00, 4875, 4.0736),
    }
    stage2_data = {
        "arloop": (47.58, 64.82, 56.88, 1681.00, 1536.00, 13515, 3.8853),
        "ouro_halt": (46.63, 66.72, 59.30, 1717.81, 1578.94, 16519, 3.8305),
    }

    fake_prefix = "/" + "kaggle" + "/" + "working"
    for stage_dir, preset, table in (
        (s1, "loop_1m", stage1_data),
        (s2, "loop_50m", stage2_data),
    ):
        for regime, (r1, r8, r32, elo8, elo32, step, vloss) in table.items():
            ev = {
                "preset": preset,
                "regime": regime,
                "checkpoint": f"{fake_prefix}/{preset}_{regime}/best.safetensors",
                "compute_dtype": "bfloat16",
                "num_tpu_devices": 8,
                "evaluated_loops": [1, 2, 4, 8, 12, 16, 32],
                "puzzles_accuracy_pct_by_loop": {
                    "1": r1,
                    "2": round((r1 + r8) / 2.0, 2),
                    "4": round(r8 - 1.5, 2),
                    "8": r8,
                    "12": round(r8 - 0.5, 2),
                    "16": round(r8 - 1.2, 2),
                    "32": r32,
                },
                "puzzles_elo_by_loop": {
                    "1": 1300.0,
                    "2": 1480.0,
                    "4": 1580.0,
                    "8": elo8,
                    "12": elo8 - 8.0,
                    "16": elo8 - 20.0,
                    "32": elo32,
                },
                "val_top1_pct_by_loop": {"1": 38.0, "8": 46.0, "32": 42.0},
                "val_full_by_loop": {
                    "8": {"num_positions": 100000, "top1_pct": 46.5, "top5_pct": 87.0}
                },
                "loop_drift_diagnostics": {
                    "mean_adj_state_cos": 0.991,
                    "mean_adj_delta_cos": 0.942,
                },
                "elapsed_sec": 150.0,
            }
            (stage_dir / f"eval_{preset}_{regime}.json").write_text(
                json.dumps(ev), encoding="utf-8"
            )
            mdir = stage_dir / f"{preset}_{regime}"
            mdir.mkdir(parents=True, exist_ok=True)
            (mdir / "train_state.json").write_text(
                json.dumps(
                    {
                        "step": step,
                        "total_steps": 12500 if preset == "loop_1m" else 20000,
                        "best_val_loss": vloss,
                        "elapsed_sec": 2000.0,
                        "stopped_for_budget": True,
                    }
                ),
                encoding="utf-8",
            )
    return s1, s2


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_sub1m_5pt_log_linear_scaling_and_pooled_mcts512(tmp_path: Path) -> None:
    """Verify 5-point log-linear fit, pooled MCTS-512 C1+C2, and no C1 double-counting."""
    d_1024 = tmp_path / "mcts1024"
    d_512_c1 = tmp_path / "mcts512_c1"
    d_512_c2 = tmp_path / "mcts512_c2"

    _write_synthetic_sf_ladder(
        d_1024,
        model_label="Loop1M-MCTS1024",
        model_loops=8,
        model_nodes=1024,
        anchor_specs=[
            (2800, [(0, True, True), (1, True, False)]),
            (3000, [(0, True, False), (1, True, False)]),
        ],
    )
    _write_synthetic_sf_ladder(
        d_512_c1,
        model_label="Loop1M-MCTS512",
        model_loops=8,
        model_nodes=512,
        anchor_specs=[
            (2600, [(0, True, True), (1, True, False)]),
            (2800, [(0, True, False), (1, False, False)]),
            (3000, [(0, True, False), (1, False, False)]),
        ],
    )
    _write_synthetic_sf_ladder(
        d_512_c2,
        model_label="Loop1M-MCTS512",
        model_loops=8,
        model_nodes=512,
        anchor_specs=[
            (2600, [(2, True, True), (3, True, True)]),
            (2800, [(2, True, False), (3, True, False)]),
            (3000, [(2, True, False), (3, False, False)]),
        ],
    )

    out = analyze_sub1m_2912_5pt_scaling_92g(
        loop1m_mcts1024_dir=d_1024,
        loop1m_mcts512_c1_dir=d_512_c1,
        loop1m_mcts512_c2_dir=d_512_c2,
        interp45_summary_path=None,
        expected_mcts1024_games=8,
        expected_mcts512_chunk_games=12,
        seed=4801,
    )

    law = out["log_linear_search_scaling_law_5pt"]
    assert law["n_points"] == 5
    assert law["nodes"] == [1, 32, 256, 512, 1024]
    assert 0.90 <= float(law["r_squared"]) <= 1.0
    assert float(law["slope_elo_per_doubling"]) > 70.0

    # Pooled 512 has 24 games (C1 12 + C2 12), 0 overlap, but ONLY 20 new games (8 + 12) counted
    assert out["loop_1m_scaled_pln_mcts512_pooled_120g"]["total_games"] == 24
    assert out["loop_1m_scaled_pln_mcts512_pooled_120g"]["pair_overlap_count"] == 0
    assert out["loop_1m_scaled_pln_mcts512_pooled_120g"]["pair_disjoint_verified"] is True

    f_new = out["forensic_totals_new_92g"]
    assert f_new["passed"] is True
    assert f_new["total_pgn_games_replayed"] == 20
    assert f_new["mcts512_c1_not_double_counted"] is True
    assert f_new["mcts512_c1_c2_pair_overlap"] == 0


def test_pooled_sf171_overlap_guard_detects_duplicate_pairs(tmp_path: Path) -> None:
    """Verify SF-17.1 multi-chunk pooling rejects overlapping pair indices."""
    c1 = tmp_path / "c1"
    c2 = tmp_path / "c2"
    _write_synthetic_sf_ladder(
        c1,
        model_label="Loop50M-MCTS128",
        model_loops=8,
        model_nodes=128,
        anchor_specs=[(2800, [(0, True, False), (1, True, False)])],
    )
    # Overlap on pair_idx=1!
    _write_synthetic_sf_ladder(
        c2,
        model_label="Loop50M-MCTS128",
        model_loops=8,
        model_nodes=128,
        anchor_specs=[(2800, [(1, True, False), (2, True, False)])],
    )

    res = analyze_pooled_sf171_elo_ladders(
        [c1, c2],
        ladder_id="overlap_test",
        model_params=40_800_000,
        new_chunk_indices=[1],
        expected_chunk_games=[4, 4],
        seed=4802,
    )
    assert res["pair_overlap_count"] == 1
    assert res["pair_disjoint_verified"] is False
    assert res["forensic_totals"]["passed"] is False
    assert res["forensic_totals_new_chunks"]["passed"] is False


def test_200g_champion_mcts32_pooling_and_40g_mcts128_comparison(tmp_path: Path) -> None:
    """Verify 4-chunk Champion MCTS-32 pooling + 40g MCTS-128 comparison without double-counting."""
    c_dirs = [tmp_path / f"champ_c{i}" for i in range(1, 5)]
    m_ids = [
        CHAMPION_MCTS32_C1_MATCH_ID,
        CHAMPION_MCTS32_C2_MATCH_ID,
        CHAMPION_MCTS32_C3_MATCH_ID,
        CHAMPION_MCTS32_C4_MATCH_ID,
    ]
    for i, (c_dir, m_id) in enumerate(zip(c_dirs, m_ids, strict=True)):
        base = i * 2
        _write_synthetic_h2h_chunk(
            c_dir,
            match_id=m_id,
            pair_specs=[(base, True, True), (base + 1, True, False)],
        )

    m128_c1 = tmp_path / "m128_c1"
    m128_c2 = tmp_path / "m128_c2"
    d128 = tmp_path / "dense_128"
    _write_synthetic_sf_ladder(
        m128_c1,
        model_label="Loop50M-MCTS128",
        model_loops=8,
        model_nodes=128,
        anchor_specs=[
            (2800, [(0, True, False)]),
            (3000, [(0, False, False)]),
        ],
    )
    _write_synthetic_sf_ladder(
        m128_c2,
        model_label="Loop50M-MCTS128",
        model_loops=8,
        model_nodes=128,
        anchor_specs=[
            (2800, [(1, True, False), (2, True, False)]),
            (3000, [(1, True, False), (2, False, False)]),
        ],
    )
    _write_synthetic_sf_ladder(
        d128,
        model_label="Dense58M-MCTS128",
        model_loops=1,
        model_nodes=128,
        anchor_specs=[
            (2800, [(0, True, False), (1, True, False), (2, False, False)]),
            (3000, [(0, True, False), (1, False, False), (2, False, False)]),
        ],
    )

    out = analyze_200g_champion_mcts32_and_mcts128_114g(
        champion_c1_dir=c_dirs[0],
        champion_c2_dir=c_dirs[1],
        champion_c3_dir=c_dirs[2],
        champion_c4_dir=c_dirs[3],
        loop50m_mcts128_c1_dir=m128_c1,
        loop50m_mcts128_c2_dir=m128_c2,
        dense58m_mcts128_dir=d128,
        expected_champion_chunk_games=4,
        expected_loop50m_mcts128_c1_games=4,
        expected_loop50m_mcts128_c2_games=8,
        expected_dense58m_mcts128_games=12,
        seed=4803,
    )

    champ = out["champion_mcts32_pooled_200g"]
    assert champ["pair_overlap_count"] == 0
    assert champ["pair_disjoint_verified"] is True
    assert champ["pooled_200g"]["total_games"] == 16
    assert champ["c1_c2_c3_already_in_ledger"] is True
    assert champ["new_ledger_games_from_c4_only"] == 4
    assert champ["turnaround_vs_prior_loop50m_mcts256"]["sign_flip_to_positive"] is True

    m128 = out["mcts128_40g_comparison"]
    assert m128["loop_50m_scaled_mcts128_pooled_40g"]["total_games"] == 12
    assert m128["loop_50m_scaled_mcts128_pooled_40g"]["pair_overlap_count"] == 0
    assert m128["dense_58m_mcts128_40g"]["total_games"] == 12

    # Only C4 (4g) + MCTS-128 C2 (8g) + Dense-128 (12g) = 24 new games!
    f_new = out["forensic_totals_new_114g"]
    assert f_new["passed"] is True
    assert f_new["total_pgn_games_replayed"] == 24
    assert f_new["champion_c1_c2_c3_not_double_counted"] is True
    assert f_new["loop50m_mcts128_c1_not_double_counted"] is True


def test_champion_200g_overlap_guard_fails_on_duplicate_pair(tmp_path: Path) -> None:
    """Verify Champion C1..C4 pooling fails cleanly when C4 overlaps C3."""
    c_dirs = [tmp_path / f"champ_c{i}" for i in range(1, 5)]
    m_ids = [
        CHAMPION_MCTS32_C1_MATCH_ID,
        CHAMPION_MCTS32_C2_MATCH_ID,
        CHAMPION_MCTS32_C3_MATCH_ID,
        CHAMPION_MCTS32_C4_MATCH_ID,
    ]
    pair_ranges = [[(0, True, False)], [(1, True, False)], [(2, True, False)], [(2, True, False)]]
    for c_dir, m_id, ps in zip(c_dirs, m_ids, pair_ranges, strict=True):
        _write_synthetic_h2h_chunk(c_dir, match_id=m_id, pair_specs=ps)

    m128_c1 = tmp_path / "m128_c1"
    m128_c2 = tmp_path / "m128_c2"
    d128 = tmp_path / "d128"
    _write_synthetic_sf_ladder(
        m128_c1,
        model_label="L",
        model_loops=8,
        model_nodes=128,
        anchor_specs=[(2800, [(0, True, False)])],
    )
    _write_synthetic_sf_ladder(
        m128_c2,
        model_label="L",
        model_loops=8,
        model_nodes=128,
        anchor_specs=[(2800, [(1, True, False)])],
    )
    _write_synthetic_sf_ladder(
        d128,
        model_label="D",
        model_loops=1,
        model_nodes=128,
        anchor_specs=[(2800, [(0, True, False)])],
    )

    out = analyze_200g_champion_mcts32_and_mcts128_114g(
        champion_c1_dir=c_dirs[0],
        champion_c2_dir=c_dirs[1],
        champion_c3_dir=c_dirs[2],
        champion_c4_dir=c_dirs[3],
        loop50m_mcts128_c1_dir=m128_c1,
        loop50m_mcts128_c2_dir=m128_c2,
        dense58m_mcts128_dir=d128,
        expected_champion_chunk_games=2,
        expected_loop50m_mcts128_c1_games=2,
        expected_loop50m_mcts128_c2_games=2,
        expected_dense58m_mcts128_games=2,
        seed=4804,
    )
    assert out["champion_mcts32_pooled_200g"]["pair_overlap_count"] == 1
    assert out["champion_mcts32_pooled_200g"]["pair_disjoint_verified"] is False
    assert out["forensic_totals_new_114g"]["passed"] is False


def test_tpu_shootout_v2_scale_inversion_and_loop_mup_stability(tmp_path: Path) -> None:
    """Verify exact 6.60% Scale-Inversion Law and loop_mup R=32 Stability Champion."""
    s1, s2 = _write_synthetic_shootout_v2(tmp_path)
    out = analyze_tpu_shootout_v2_scale_inversion(stage1_dir=s1, stage2_dir=s2)

    assert out["total_models_evaluated"] == 7
    assert out["stage1_loop1m_leaderboard_r8"][0]["regime"] == "arloop"
    assert out["stage2_loop50m_h2h_r8"][0]["regime"] == "ouro_halt"

    inv = out["scale_inversion_law"]
    assert inv["scale_inversion_confirmed"] is True
    assert inv["winner_at_1m"] == "arloop"
    assert inv["winner_at_50m"] == "ouro_halt"
    assert math.isclose(inv["gap_1m_arloop_minus_ouro_pct"], 4.70, abs_tol=1e-6)
    assert math.isclose(inv["gap_50m_ouro_minus_arloop_pct"], 1.90, abs_tol=1e-6)
    assert math.isclose(inv["interaction_flip_pct"], 6.60, abs_tol=1e-6)
    assert math.isclose(inv["ouro_scaling_gain_advantage_pct"], 6.60, abs_tol=1e-6)

    # Also test direct helper for non-inversion case
    no_inv = compute_scale_inversion_interaction(
        arloop_1m_r8_pct=62.0,
        ouro_1m_r8_pct=58.0,
        arloop_50m_r8_pct=67.0,
        ouro_50m_r8_pct=65.0,
    )
    assert no_inv["scale_inversion_confirmed"] is False

    # Loop-muP R=32 Stability Champion
    mup = out["loop_mup_r32_stability_champion"]
    assert mup["champion_regime"] == "loop_mup"
    assert mup["stability_champion_regime"] == "loop_mup"
    assert math.isclose(mup["loop_mup_r32_acc_pct"], 59.40, abs_tol=1e-6)
    assert math.isclose(mup["loop_mup_r32_minus_r8_pct"], -1.53, abs_tol=1e-6)
    assert math.isclose(mup["arloop_1m_r32_minus_r8_pct"], -8.56, abs_tol=1e-6)
    assert mup["loop_mup_beats_all_7_models_at_r32"] is True

    # Ensure raw checkpoint path was stripped
    dumped = json.dumps(out)
    forbidden_tok = "/" + "kaggle" + "/" + "working"
    assert forbidden_tok not in dumped


def test_strict_fide_ledger_11194_and_compact_summary_hygiene(tmp_path: Path) -> None:
    """Verify 10,988 + 206 = 11,194 Strict-FIDE ledger & zero-path/zero-NaN compact summary."""
    f92 = {
        "total_pgn_games_replayed": 92,
        "new_mcts1024_games": 32,
        "new_mcts512_c2_games": 60,
        "mcts512_c1_c2_pair_overlap": 0,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    f114 = {
        "total_pgn_games_replayed": 114,
        "new_champion_mcts32_c4_games": 50,
        "new_loop50m_mcts128_c2_games": 24,
        "new_dense58m_mcts128_games": 40,
        "champion_c1_c4_pair_overlap": 0,
        "loop50m_mcts128_c1_c2_pair_overlap": 0,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    ledger = build_strict_fide_ledger_verification_interp48(
        sub1m_92g_forensic=f92,
        champion_and_mcts128_114g_forensic=f114,
    )
    assert ledger["prior_verified_games"] == PRIOR_STRICT_FIDE_GAMES == 10988
    assert ledger["new_interp48_total_games"] == 206
    assert ledger["cumulative_strict_fide_games"] == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES == 11194
    assert ledger["cumulative_violations"] == 0
    assert ledger["total_pair_overlap"] == 0
    assert ledger["passed"] is True

    # Failure guard: any overlap or violation must fail ledger
    bad_f92 = dict(f92, mcts512_c1_c2_pair_overlap=1)
    assert (
        build_strict_fide_ledger_verification_interp48(
            sub1m_92g_forensic=bad_f92,
            champion_and_mcts128_114g_forensic=f114,
        )["passed"]
        is False
    )

    # Compact summary hygiene round-trip on synthetic full report
    s1, s2 = _write_synthetic_shootout_v2(tmp_path / "shootout")
    shootout = analyze_tpu_shootout_v2_scale_inversion(stage1_dir=s1, stage2_dir=s2)
    dummy_ladder: dict[str, Any] = {
        "ladder_id": "dummy",
        "model_label": "Dummy",
        "model_params": 930_000,
        "model_nodes": 512,
        "requested_sf_elos": [2800],
        "total_games": 32,
        "wdl": "16-8-8",
        "score": 20.0,
        "score_rate": 0.625,
        "bt_elo": 2911.79,
        "bt_elo_ci95": [2840.0, 2985.0],
        "bt_std_error": 36.5,
        "bt_elo_recomputed_vs_reported_abs_diff": 0.0,
        "pentanomial": {"LL": 0, "LD": 2, "WL_DD": 4, "WD": 6, "WW": 4},
        "mean_plies": 120.0,
        "model_mean_ms_per_move": 100.0,
        "parameter_efficiency": {"elo_per_log10_param": 487.8},
        "per_anchor": [
            {
                "effective_sf_elo": 2800,
                "games": 32,
                "wdl": "16-8-8",
                "score": 20.0,
                "score_rate": 0.625,
                "single_anchor_bt_elo": 2911.79,
                "forensic_passed": True,
            }
        ],
        "forensic_totals": {"passed": True},
    }
    report = {
        "strict_fide_ledger": ledger,
        "sub1m_2912_5pt_scaling_92g": {
            "paired_baselines_not_double_counted": {"already_in_ledger": True},
            "loop_1m_scaled_pln_mcts1024_32g": dummy_ladder,
            "loop_1m_scaled_pln_mcts512_pooled_120g": dummy_ladder,
            "sf3000_score_pct_mcts1024": 53.12,
            "crossed_supergm_2700_threshold": True,
            "crossed_2800_elite_supergm_threshold": True,
            "crossed_2900_frontier_threshold": True,
            "margin_over_2900_elo": 11.79,
            "log_linear_search_scaling_law_5pt": {"n_points": 5},
            "search_gain_n1_to_mcts1024": {"elo_delta_a_minus_b": 886.74},
            "search_gain_mcts512_to_mcts1024": {"elo_delta_a_minus_b": 51.0},
            "parameter_efficiency_1m_mcts1024": {"elo_per_log10_param": 487.8},
            "parameter_efficiency_1m_mcts512_pooled": {"elo_per_log10_param": 479.0},
        },
        "champion_200g_and_mcts128_114g": {
            "champion_mcts32_pooled_200g": {
                "c1_c2_c3_already_in_ledger": True,
                "new_ledger_games_from_c4_only": 50,
                "c1_pair_indices_range": [0, 24],
                "c2_pair_indices_range": [25, 49],
                "c3_pair_indices_range": [50, 74],
                "c4_pair_indices_range": [75, 99],
                "pair_overlap_count": 0,
                "pair_disjoint_verified": True,
                "telemetry_200g": {},
                "pooled_200g": {"total_games": 200, "bt_elo": 38.37},
                "chunk1_50g": {},
                "chunk2_50g": {},
                "chunk3_50g": {},
                "chunk4_50g": {},
                "turnaround_vs_prior_loop50m_mcts256": {"turnaround_elo_swing": 127.11},
            },
            "mcts128_40g_comparison": {
                "loop_50m_scaled_mcts128_pooled_40g": dummy_ladder,
                "dense_58m_mcts128_40g": dummy_ladder,
                "loop50m_vs_dense58m_mcts128_40g": {"elo_delta_a_minus_b": -51.84},
                "parameter_efficiency": {},
            },
        },
        "tpu_shootout_v2_scale_inversion": shootout,
        "wall_sec": 1.25,
    }
    summary = sanitize_for_json(build_compact_interp48_summary(report))
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []
    serialized = json.dumps(summary, allow_nan=False)
    devbox_prefix = "/" + "home" + "/" + "antigravity"
    assert devbox_prefix not in serialized
    assert json.loads(serialized)["strict_fide_ledger"]["cumulative_strict_fide_games"] == 11194
