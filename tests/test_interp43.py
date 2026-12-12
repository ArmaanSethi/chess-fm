"""Unit and forensic contract tests for INTERP #43 (960g Reverse Plato's Key + SF-17.1 Ladders)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import pytest

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp43 import (
    EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES,
    LOOP_1M_SCALED_PARAMS,
    LOOP_50M_SCALED_PARAMS,
    PRIOR_STRICT_FIDE_GAMES,
    REV_HAAR3_MATCH_ID,
    REV_PROC_PART1_MATCH_ID,
    REV_PROC_PART2_MATCH_ID,
    REV_PROC_VS_DONOR_MATCH_ID,
    analyze_reverse_platos_400g_matrix,
    analyze_tpu_p1b_sf171_elo_ladders_560g,
    build_compact_interp43_summary,
    build_strict_fide_ledger_verification_interp43,
    compute_elo_contrast,
    compute_parameter_efficiency,
    compute_reverse_geometric_specificity,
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
    game.headers["Event"] = "TestINTERP43"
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


def _write_synthetic_h2h_match(
    out_dir: Path,
    *,
    match_id: str,
    player_a_id: str,
    player_a_label: str,
    player_b_id: str,
    player_b_label: str,
    pair_indices: list[int],
    a_win_white_pairs: set[int],
    a_win_black_pairs: set[int],
) -> dict[str, Any]:
    """Write paired PGN + per-ply JSONL files and return the h2h_summary match dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pgn_path = out_dir / f"{match_id}.pgn"
    jsonl_path = out_dir / f"{match_id}_plies.jsonl"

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
                        "pair_idx": pidx,
                        "round": f"{pidx + 1}.1",
                        "ply": ply_i + 1,
                        "player_id": player_a_id if is_a else player_b_id,
                        "move_uci": uci,
                        "triggered": False,
                        "nodes_used": 1,
                        "donor_calls": 1 if is_a else 0,
                        "elapsed_ms": 5.0,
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
                        "pair_idx": pidx,
                        "round": f"{pidx + 1}.2",
                        "ply": ply_i + 1,
                        "player_id": player_a_id if is_a else player_b_id,
                        "move_uci": uci,
                        "triggered": False,
                        "nodes_used": 1,
                        "donor_calls": 1 if is_a else 0,
                        "elapsed_ms": 5.0,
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

    pgn_path.write_text("\n\n".join(pgn_chunks) + "\n", encoding="utf-8")
    jsonl_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

    return {
        "match_id": match_id,
        "title": f"Synthetic {match_id}",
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
    }


def _write_synthetic_sf_ladder(
    ladder_dir: Path,
    *,
    model_label: str,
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
                    "white": model_label,
                    "black": sf_label,
                    "result": r1,
                    "model_score": s1,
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
                    "white": sf_label,
                    "black": model_label,
                    "result": r2,
                    "model_score": s2,
                    "plies": len(m2),
                    "termination": "checkmate",
                }
            )

        (a_dir / "stockfish_match.pgn").write_text("\n\n".join(pgn_chunks) + "\n", encoding="utf-8")
        n_g = 2 * len(pair_results)
        total_games += n_g
        per_anchor.append(
            {
                "anchor_id": anchor_id,
                "requested_sf_elo": sf_elo,
                "effective_sf_elo": sf_elo,
                "sf_label": sf_label,
                "total_games": n_g,
                "score": score_sum,
                "telemetry": {"model_total_moves": 20, "model_mean_ms_per_move": 12.5},
                "games": games_meta,
            }
        )

    summary = {
        "kernel_id": f"synth/{model_label}",
        "model_label": model_label,
        "model_preset": "synth",
        "model_loop_regime": "ouro_halt",
        "model_loops": 8,
        "model_nodes": model_nodes,
        "stockfish_id": "Stockfish 17.1",
        "stockfish_movetime_sec": 0.05,
        "requested_sf_elos": [s[0] for s in anchor_specs],
        "max_plies": 400,
        "total_games": total_games,
        "bradley_terry": {"elo": 2000.0},
        "per_anchor": per_anchor,
    }
    (ladder_dir / "stockfish_match.json").write_text(json.dumps(summary), encoding="utf-8")


def test_compute_reverse_geometric_specificity_and_elo_contrast() -> None:
    spec = compute_reverse_geometric_specificity(
        procrustes_elo=20.87,
        procrustes_se=16.0,
        procrustes_score_rate=0.53,
        haar_elo=-372.25,
        haar_se=38.67,
        haar_score_rate=0.105,
        procrustes_games=200,
        haar_games=100,
    )
    assert spec["specificity_elo_procrustes_minus_haar"] == 393.12
    assert abs(spec["score_rate_delta_procrustes_minus_haar"] - 0.425) < 1e-9
    assert spec["wald_z"] > 9.0
    assert spec["wald_p_two_sided"] < 1e-10
    assert spec["specificity_confirmed"] is True

    zero_se = compute_elo_contrast(
        elo_a=2374.05,
        se_a=0.0,
        elo_b=2025.05,
        se_b=0.0,
        label_a="mcts32",
        label_b="n1",
    )
    assert zero_se["elo_delta_a_minus_b"] == 349.0
    assert zero_se["wald_z"] == 0.0
    assert zero_se["wald_p_two_sided"] == 1.0


def test_compute_parameter_efficiency() -> None:
    eff_1m = compute_parameter_efficiency(
        bt_elo=2025.05, params=LOOP_1M_SCALED_PARAMS, label="loop_1m_n1"
    )
    eff_50m = compute_parameter_efficiency(
        bt_elo=2472.56, params=LOOP_50M_SCALED_PARAMS, label="loop_50m_n1"
    )
    assert eff_1m["params_millions"] == 0.93
    assert eff_50m["params_millions"] == 40.8
    assert eff_1m["elo_per_log10_param"] > eff_50m["elo_per_log10_param"]
    assert eff_1m["elo_per_million_params"] > eff_50m["elo_per_million_params"]

    with pytest.raises(ValueError, match="params must be > 1"):
        compute_parameter_efficiency(bt_elo=2000.0, params=1, label="bad")


def test_analyze_reverse_platos_400g_matrix_pooling_and_overlap_detection(tmp_path: Path) -> None:
    p1_dir = tmp_path / "part1"
    p2_dir = tmp_path / "part2"

    # 2 pairs (4 games) per match: Part 1 has pairs [0, 1], Part 2 has pairs [2, 3]
    m1_p1 = _write_synthetic_h2h_match(
        p1_dir,
        match_id=REV_PROC_PART1_MATCH_ID,
        player_a_id="rev_proc",
        player_a_label="RevProc",
        player_b_id="native_dense58m",
        player_b_label="NativeDense",
        pair_indices=[0, 1],
        a_win_white_pairs={0, 1},
        a_win_black_pairs={0},
    )
    m2_haar = _write_synthetic_h2h_match(
        p1_dir,
        match_id=REV_HAAR3_MATCH_ID,
        player_a_id="rev_haar3",
        player_a_label="RevHaar3",
        player_b_id="native_dense58m",
        player_b_label="NativeDense",
        pair_indices=[0, 1],
        a_win_white_pairs=set(),
        a_win_black_pairs=set(),
    )
    m1_p2 = _write_synthetic_h2h_match(
        p2_dir,
        match_id=REV_PROC_PART2_MATCH_ID,
        player_a_id="rev_proc",
        player_a_label="RevProc",
        player_b_id="native_dense58m",
        player_b_label="NativeDense",
        pair_indices=[2, 3],
        a_win_white_pairs={2, 3},
        a_win_black_pairs={2},
    )
    m2_donor = _write_synthetic_h2h_match(
        p2_dir,
        match_id=REV_PROC_VS_DONOR_MATCH_ID,
        player_a_id="rev_proc",
        player_a_label="RevProc",
        player_b_id="native_loop50m_scaled",
        player_b_label="NativeLoop50M",
        pair_indices=[0, 1],
        a_win_white_pairs={0},
        a_win_black_pairs=set(),
    )

    (p1_dir / "h2h_summary.json").write_text(
        json.dumps(
            {
                "kernel_id": "synth/p1",
                "donor_model": "loop_50m_scaled",
                "donor_r": 8,
                "dense_inject_layer": 12,
                "linear_alpha": 0.6,
                "matches": {REV_PROC_PART1_MATCH_ID: m1_p1, REV_HAAR3_MATCH_ID: m2_haar},
            }
        ),
        encoding="utf-8",
    )
    (p2_dir / "h2h_summary.json").write_text(
        json.dumps(
            {
                "kernel_id": "synth/p2",
                "donor_model": "loop_50m_scaled",
                "donor_r": 8,
                "dense_inject_layer": 12,
                "linear_alpha": 0.6,
                "matches": {REV_PROC_PART2_MATCH_ID: m1_p2, REV_PROC_VS_DONOR_MATCH_ID: m2_donor},
            }
        ),
        encoding="utf-8",
    )

    res = analyze_reverse_platos_400g_matrix(p1_dir, p2_dir, expected_match_games=4, seed=123)
    pooled = res["pooled_rev_procrustes_vs_dense58m_200g"]
    assert pooled["total_games"] == 8
    assert pooled["score_a"] == 6.0
    assert pooled["pair_overlap_count"] == 0
    assert pooled["pair_disjoint_verified"] is True
    assert (
        res["reverse_geometric_specificity_pooled"]["specificity_elo_procrustes_minus_haar"] > 0.0
    )
    assert (
        res["donor_recipient_interpolation_law"]["verdict"]
        == "donor_recipient_interpolation_confirmed"
    )

    # Inject pair overlap (pair 1 appears in both Part 1 and Part 2) and confirm detection
    m1_p2_overlap = dict(m1_p2)
    m1_p2_overlap["completed_pair_indices"] = [1, 2]
    (p2_dir / "h2h_summary.json").write_text(
        json.dumps(
            {
                "kernel_id": "synth/p2_overlap",
                "matches": {
                    REV_PROC_PART2_MATCH_ID: m1_p2_overlap,
                    REV_PROC_VS_DONOR_MATCH_ID: m2_donor,
                },
            }
        ),
        encoding="utf-8",
    )
    res_ov = analyze_reverse_platos_400g_matrix(p1_dir, p2_dir, expected_match_games=4, seed=123)
    assert res_ov["forensic_totals_400g"]["part1_part2_pair_overlap"] == 1
    assert res_ov["forensic_totals_400g"]["pair_disjoint_verified"] is False
    assert res_ov["forensic_totals_400g"]["passed"] is False


def test_analyze_tpu_p1b_sf171_elo_ladders_560g_synthetic(tmp_path: Path) -> None:
    d_1m_n1 = tmp_path / "sf_1m_n1"
    d_1m_mcts = tmp_path / "sf_1m_mcts32"
    d_50m_n1 = tmp_path / "sf_50m_n1"

    _write_synthetic_sf_ladder(
        d_1m_n1,
        model_label="Loop1M-N1",
        model_nodes=1,
        anchor_specs=[
            (1800, [(True, True), (True, False)]),
            (2200, [(False, False), (True, False)]),
        ],
    )
    _write_synthetic_sf_ladder(
        d_1m_mcts,
        model_label="Loop1M-MCTS32",
        model_nodes=32,
        anchor_specs=[
            (2200, [(True, True), (True, False)]),
            (2600, [(False, False), (True, False)]),
        ],
    )
    _write_synthetic_sf_ladder(
        d_50m_n1,
        model_label="Loop50M-N1",
        model_nodes=1,
        anchor_specs=[
            (2400, [(True, True), (True, False)]),
            (2600, [(True, False), (False, False)]),
        ],
    )

    out = analyze_tpu_p1b_sf171_elo_ladders_560g(
        d_1m_n1,
        d_1m_mcts,
        d_50m_n1,
        expected_1m_n1_games=8,
        expected_1m_mcts32_games=8,
        expected_50m_n1_games=8,
        seed=456,
    )
    assert out["forensic_totals_560g"]["passed"] is True
    assert out["forensic_totals_560g"]["total_pgn_games_replayed"] == 24
    assert out["mcts32_search_scaling_gain_1m"]["elo_delta_a_minus_b"] > 200.0
    assert out["parameter_scaling_n1_50m_vs_1m"]["elo_delta_a_minus_b"] > 300.0
    assert out["parameter_scaling_n1_50m_vs_1m"]["param_ratio_50m_over_1m"] == 43.87
    assert len(out["loop_1m_scaled_pln_n1_200g"]["per_anchor"]) == 2


def test_ledger_verification_and_compact_summary_hygiene(tmp_path: Path) -> None:
    rev_forensic = {
        "total_pgn_games_replayed": 400,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "part1_part2_pair_overlap": 0,
        "passed": True,
    }
    sf_forensic = {
        "total_pgn_games_replayed": 560,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    ledger = build_strict_fide_ledger_verification_interp43(
        reverse_400g_forensic=rev_forensic,
        sf_ladders_560g_forensic=sf_forensic,
    )
    assert ledger["prior_verified_games"] == PRIOR_STRICT_FIDE_GAMES
    assert ledger["new_interp43_total_games"] == 960
    assert ledger["cumulative_strict_fide_games"] == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES
    assert ledger["cumulative_violations"] == 0
    assert ledger["passed"] is True

    # Violation failure mode
    bad_rev = dict(rev_forensic, part1_part2_pair_overlap=1)
    bad_ledger = build_strict_fide_ledger_verification_interp43(
        reverse_400g_forensic=bad_rev,
        sf_ladders_560g_forensic=sf_forensic,
    )
    assert bad_ledger["passed"] is False

    # Build a minimal report and verify compact summary serialization hygiene
    stub_ladder = {
        "ladder_id": "stub",
        "model_label": "StubModel",
        "model_params": LOOP_1M_SCALED_PARAMS,
        "model_nodes": 1,
        "requested_sf_elos": [1600, 1800],
        "total_games": 80,
        "wdl": "50-10-20",
        "score": 55.0,
        "score_rate": 0.6875,
        "bt_elo": 2025.05,
        "bt_elo_ci95": [1963.8, 2086.62],
        "bt_std_error": 31.04,
        "bt_elo_recomputed_vs_reported_abs_diff": 0.0,
        "pentanomial": {"LL": 2, "LD": 3, "WL_DD": 5, "WD": 10, "WW": 20},
        "mean_plies": 85.0,
        "model_mean_ms_per_move": 40.0,
        "parameter_efficiency": compute_parameter_efficiency(
            bt_elo=2025.05, params=LOOP_1M_SCALED_PARAMS, label="stub"
        ),
        "per_anchor": [
            {
                "effective_sf_elo": 1600,
                "games": 40,
                "wdl": "32-5-3",
                "score": 34.5,
                "score_rate": 0.8625,
                "single_anchor_bt_elo": 1918.98,
                "forensic_passed": True,
            }
        ],
        "forensic_totals": {"passed": True},
    }
    report = {
        "schema_version": "interp43_v1",
        "analysis": "INTERP #43",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": 1.23,
        "strict_fide_ledger": ledger,
        "reverse_platos_400g_matrix": {
            "donor_model": "loop_50m_scaled",
            "donor_r": 8,
            "dense_inject_layer": 12,
            "linear_alpha": 0.6,
            "pooled_rev_procrustes_vs_dense58m_200g": {"bt_elo": 20.87},
            "part1_rev_procrustes_vs_dense58m_100g": {"bt_elo": 34.86},
            "part2_rev_procrustes_vs_dense58m_100g": {"bt_elo": 6.95},
            "rev_haar3_vs_dense58m_100g": {"bt_elo": -372.25},
            "rev_procrustes_vs_native_donor_100g": {"bt_elo": -6.95},
            "reverse_geometric_specificity_pooled": {
                "specificity_elo_procrustes_minus_haar": 393.12
            },
            "reverse_geometric_specificity_part1_matched": {
                "specificity_elo_procrustes_minus_haar": 407.11
            },
            "donor_recipient_interpolation_law": {
                "verdict": "donor_recipient_interpolation_confirmed"
            },
        },
        "tpu_p1b_sf171_elo_ladders_560g": {
            "loop_1m_scaled_pln_n1_200g": stub_ladder,
            "loop_1m_scaled_pln_mcts32_160g": stub_ladder,
            "loop_50m_scaled_n1_200g": stub_ladder,
            "mcts32_search_scaling_gain_1m": {"elo_delta_a_minus_b": 349.0},
            "parameter_scaling_n1_50m_vs_1m": {"elo_delta_a_minus_b": 447.51},
            "search_vs_scale_1m_mcts32_vs_50m_n1": {"elo_delta_a_minus_b": -98.51},
        },
    }
    summary = sanitize_for_json(build_compact_interp43_summary(report))
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []
    serialized = json.dumps(summary, allow_nan=False)
    assert json.loads(serialized)["strict_fide_ledger"]["cumulative_strict_fide_games"] == 9522
