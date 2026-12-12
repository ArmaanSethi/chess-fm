"""Unit and forensic contract tests for INTERP #42 (200g MCTS-Search & Scale-Boundary Closure)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp42 import (
    EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES,
    PRIOR_STRICT_FIDE_GAMES,
    ROOT_GRAFT_MCTS32_C1_MATCH_ID,
    ROOT_GRAFT_MCTS32_C2_MATCH_ID,
    SAFETY_CB_50M_MATCH_1,
    SAFETY_CB_50M_MATCH_2,
    analyze_50m_safety_cb_mcts16_100g,
    analyze_root_graft_mcts32_pooled_100g,
    build_capability_gap_scaling_summary,
    build_compact_interp42_summary,
    build_strict_fide_ledger_verification_interp42,
    compute_mcts_lookahead_absorption,
    compute_node_efficiency_metrics,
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
    """Create a legal strict-FIDE checkmate PGN game (Scholar's or Fool's mate)."""
    game = chess.pgn.Game()
    game.headers["Event"] = "TestH2H"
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


def _write_synthetic_match_files(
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
    nodes_a: int = 32,
    nodes_b: int = 32,
    trigger_a_every: int = 1,
    trigger_b_every: int = 0,
    donor_calls_a: int = 1,
) -> dict[str, Any]:
    """Write matching PGN + per-ply JSONL files and return the h2h_summary match dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pgn_path = out_dir / f"{match_id}.pgn"
    jsonl_path = out_dir / f"{match_id}_plies.jsonl"

    pgn_chunks: list[str] = []
    jsonl_lines: list[str] = []
    games_meta: list[dict[str, Any]] = []
    pair_records: list[dict[str, Any]] = []
    a_ply_counter = 0
    b_ply_counter = 0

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
            if is_a:
                a_ply_counter += 1
                trig = trigger_a_every > 0 and (a_ply_counter % trigger_a_every == 0)
                nodes = nodes_a if trig else 1
            else:
                b_ply_counter += 1
                trig = trigger_b_every > 0 and (b_ply_counter % trigger_b_every == 0)
                nodes = nodes_b if (trigger_b_every == 0 or trig) else 1
            jsonl_lines.append(
                json.dumps(
                    {
                        "pair_idx": pidx,
                        "round": f"{pidx + 1}.1",
                        "ply": ply_i + 1,
                        "player_id": player_a_id if is_a else player_b_id,
                        "move_uci": uci,
                        "triggered": trig,
                        "nodes_used": nodes,
                        "donor_calls": donor_calls_a if is_a else 0,
                        "elapsed_ms": 10.0 if is_a else 8.0,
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
            if is_a:
                a_ply_counter += 1
                trig = trigger_a_every > 0 and (a_ply_counter % trigger_a_every == 0)
                nodes = nodes_a if trig else 1
            else:
                b_ply_counter += 1
                trig = trigger_b_every > 0 and (b_ply_counter % trigger_b_every == 0)
                nodes = nodes_b if (trigger_b_every == 0 or trig) else 1
            jsonl_lines.append(
                json.dumps(
                    {
                        "pair_idx": pidx,
                        "round": f"{pidx + 1}.2",
                        "ply": ply_i + 1,
                        "player_id": player_a_id if is_a else player_b_id,
                        "move_uci": uci,
                        "triggered": trig,
                        "nodes_used": nodes,
                        "donor_calls": donor_calls_a if is_a else 0,
                        "elapsed_ms": 10.0 if is_a else 8.0,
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


def test_compute_mcts_lookahead_absorption() -> None:
    res = compute_mcts_lookahead_absorption(
        13.90,
        baseline_n1_elo=38.37,
        baseline_label="N=1 200g",
        baseline_games=200,
    )
    assert res["baseline_games"] == 200
    assert res["elo_delta_mcts_minus_n1"] == -24.47
    assert abs(res["retention_pct"] - 36.23) < 0.05
    assert abs(res["absorption_pct"] - 63.77) < 0.05
    assert abs(res["retention_pct"] + res["absorption_pct"] - 100.0) < 1e-6

    zero_base = compute_mcts_lookahead_absorption(
        10.0, baseline_n1_elo=0.0, baseline_label="zero_baseline"
    )
    assert zero_base["retention_ratio"] == 0.0
    assert zero_base["absorption_ratio"] == 0.0


def test_compute_node_efficiency_metrics() -> None:
    eff = compute_node_efficiency_metrics(
        arm_a_mean_nodes=5.396,
        arm_b_mean_nodes=3.957,
        arm_a_trigger_rate=0.2931,
        arm_b_trigger_rate=0.0,
        arm_a_donor_calls=2252,
        arm_a_plies=2252,
        arm_a_mean_ms=2703.67,
        arm_b_mean_ms=1729.44,
    )
    assert eff["node_delta_pct_a_vs_b"] > 36.0
    assert eff["node_savings_pct_a_vs_b"] < -36.0
    assert eff["arm_a_donor_calls_per_move"] == 1.0


def test_root_graft_pooling_and_overlap_detection(tmp_path: Path) -> None:
    c1_dir = tmp_path / "c1"
    c2_dir = tmp_path / "c2"

    m1 = _write_synthetic_match_files(
        c1_dir,
        match_id=ROOT_GRAFT_MCTS32_C1_MATCH_ID,
        player_a_id="root_graft_platos_mcts32_loop50m",
        player_a_label="ChessFM-v2-RootGrafted-PlatosKey-a060-Loop50M-R8-MCTS32",
        player_b_id="native_mcts32_loop50m",
        player_b_label="ChessFM-v2-Native-Loop50M-R8-MCTS32",
        pair_indices=[0, 1, 2],
        a_win_white_pairs={0, 1, 2},
        a_win_black_pairs={0},
    )
    m2 = _write_synthetic_match_files(
        c2_dir,
        match_id=ROOT_GRAFT_MCTS32_C2_MATCH_ID,
        player_a_id="root_graft_platos_mcts32_loop50m",
        player_a_label="ChessFM-v2-RootGrafted-PlatosKey-a060-Loop50M-R8-MCTS32",
        player_b_id="native_mcts32_loop50m",
        player_b_label="ChessFM-v2-Native-Loop50M-R8-MCTS32",
        pair_indices=[3, 4, 5],
        a_win_white_pairs={3, 4},
        a_win_black_pairs={3},
    )
    (c1_dir / "h2h_summary.json").write_text(
        json.dumps({"kernel_id": "c1", "mcts_nodes": 32, "graft_r": 4, "match": m1}),
        encoding="utf-8",
    )
    (c2_dir / "h2h_summary.json").write_text(
        json.dumps({"kernel_id": "c2", "mcts_nodes": 32, "graft_r": 4, "match": m2}),
        encoding="utf-8",
    )

    i31_path = tmp_path / "interp31_summary.json"
    i31_path.write_text(
        json.dumps(
            {
                "part1_pooled_200g_platos_50m_vs_native": {
                    "total_games": 200,
                    "bt_elo_delta": {"elo": 38.37},
                },
                "part2_movesq_live_vs_static_reconciliation": {
                    "reconciliation": {"always_on_live_elo_vs_native": 45.42}
                },
            }
        ),
        encoding="utf-8",
    )
    i41_path = tmp_path / "interp41_summary.json"
    i41_path.write_text(
        json.dumps({"pooled_300g_50m_procrustes": {"total_games": 300, "bt_elo": 33.69}}),
        encoding="utf-8",
    )

    out = analyze_root_graft_mcts32_pooled_100g(
        c1_dir,
        c2_dir,
        interp31_summary_path=i31_path,
        interp41_summary_path=i41_path,
        expected_chunk_games=6,
        seed=42,
    )
    assert out["pair_audit"]["overlap_count"] == 0
    assert out["pair_audit"]["exact_disjoint_coverage"] is True
    assert out["forensic_totals_100g"]["passed"] is True
    assert out["headline"]["total_games"] == 12
    assert out["headline"]["wins_a"] == 7
    assert out["headline"]["losses_a"] == 5
    assert "vs_n1_pooled_200g_interp31" in out["lookahead_absorption"]
    assert "vs_n1_pooled_300g_interp41" in out["lookahead_absorption"]

    # Now introduce an intentional pair overlap (pair 2 in both chunks) and verify detection
    m2_overlap = _write_synthetic_match_files(
        c2_dir,
        match_id=ROOT_GRAFT_MCTS32_C2_MATCH_ID,
        player_a_id="root_graft_platos_mcts32_loop50m",
        player_a_label="ChessFM-v2-RootGrafted-PlatosKey-a060-Loop50M-R8-MCTS32",
        player_b_id="native_mcts32_loop50m",
        player_b_label="ChessFM-v2-Native-Loop50M-R8-MCTS32",
        pair_indices=[2, 3, 4],
        a_win_white_pairs={2},
        a_win_black_pairs=set(),
    )
    (c2_dir / "h2h_summary.json").write_text(
        json.dumps({"kernel_id": "c2", "mcts_nodes": 32, "graft_r": 4, "match": m2_overlap}),
        encoding="utf-8",
    )
    out_overlap = analyze_root_graft_mcts32_pooled_100g(
        c1_dir,
        c2_dir,
        expected_chunk_games=6,
        seed=42,
    )
    assert out_overlap["pair_audit"]["overlap_indices"] == [2]
    assert out_overlap["pair_audit"]["exact_disjoint_coverage"] is False
    assert out_overlap["forensic_totals_100g"]["passed"] is False


def test_capability_gap_scaling_summary() -> None:
    interp39_mock = {
        "safety_cb_400g": {
            "platonic_vs_uniform_mcts8_100g": {
                "games": 100,
                "wdl": "36-46-18",
                "bt_elo": 63.23,
                "bt_ci95": [10.43, 119.11],
                "node_delta_pct": -3.58,
            },
            "pooled_platonic_vs_entropy_200g": {
                "games": 200,
                "wdl": "68-93-39",
                "bt_elo": 50.74,
                "bt_ci95": [17.39, 83.2],
                "sprt_0_50_decision": "H1_accepted",
                "node_delta_pct": 1.84,
            },
            "platonic_vs_haar_100g": {
                "games": 100,
                "wdl": "39-47-14",
                "bt_elo": 88.74,
                "bt_ci95": [48.96, 134.95],
                "sprt_0_50_decision": "H1_accepted",
                "node_delta_pct": 0.38,
            },
        }
    }
    interp28_mock = {
        "oracle_1m": {
            "blunder_ge_100cp": {
                "auroc": {"graft_reject_prob": 0.70394252, "policy_entropy": 0.57835913},
                "paired_vs_policy_entropy": {
                    "graft_reject_prob_vs_policy_entropy": {"p_two_sided": 0.001}
                },
            }
        },
        "oracle_50m": {
            "blunder_ge_100cp": {
                "auroc": {"graft_reject_prob": 0.63486919, "policy_entropy": 0.60687614},
                "paired_vs_policy_entropy": {
                    "graft_reject_prob_vs_policy_entropy": {"p_two_sided": 0.2749}
                },
            }
        },
    }

    scaling = build_capability_gap_scaling_summary(
        cb50m_vs_uniform_elo=-56.07,
        cb50m_vs_uniform_node_delta_pct=36.37,
        cb50m_vs_entropy_elo=0.0,
        cb50m_vs_entropy_node_delta_pct=-3.61,
        interp39_summary=interp39_mock,
        interp28_summary=interp28_mock,
    )
    oracle = scaling["blunder_oracle_auroc_scaling"]
    assert oracle["graft_reject_prob_auroc_1m"] == 0.7039
    assert oracle["graft_reject_prob_auroc_50m"] == 0.6349
    assert oracle["auroc_drop_1m_to_50m"] < 0.0
    assert scaling["scale_boundary_contrasts"]["elo_shift_vs_uniform_1m_to_50m"] == -119.3
    assert scaling["scale_boundary_contrasts"]["elo_shift_vs_entropy_1m_to_50m"] == -50.74
    assert scaling["scale_boundary_contrasts"]["capability_gap_scaling_law_confirmed"] is True


def test_ledger_verification_and_compact_summary_hygiene(tmp_path: Path) -> None:
    # Verify ledger pass & fail paths
    rg_ok = {
        "total_pgn_games_replayed": 100,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "chunk_pair_overlap": 0,
        "passed": True,
    }
    cb_ok = {
        "total_pgn_games_replayed": 100,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    ledger = build_strict_fide_ledger_verification_interp42(
        root_graft_100g_forensic=rg_ok,
        safety_cb_50m_100g_forensic=cb_ok,
    )
    assert ledger["prior_verified_games"] == PRIOR_STRICT_FIDE_GAMES
    assert ledger["cumulative_strict_fide_games"] == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES
    assert ledger["cumulative_violations"] == 0
    assert ledger["passed"] is True

    rg_bad = dict(rg_ok, chunk_pair_overlap=1)
    ledger_bad = build_strict_fide_ledger_verification_interp42(
        root_graft_100g_forensic=rg_bad,
        safety_cb_50m_100g_forensic=cb_ok,
    )
    assert ledger_bad["passed"] is False

    # End-to-end synthetic 50M Safety CB + compact summary hygiene check
    cb_dir = tmp_path / "cb50m"
    m1 = _write_synthetic_match_files(
        cb_dir,
        match_id=SAFETY_CB_50M_MATCH_1,
        player_a_id="platonic_cb_mcts16_50m",
        player_a_label="ChessFM-v2-Platonic-CB-MCTS16-Loop50M-R8",
        player_b_id="uniform_mcts4_50m",
        player_b_label="ChessFM-v2-Uniform-MCTS4-Loop50M-R8",
        pair_indices=[0, 1],
        a_win_white_pairs={0},
        a_win_black_pairs=set(),
        nodes_a=16,
        nodes_b=4,
        trigger_a_every=4,
        trigger_b_every=0,
        donor_calls_a=1,
    )
    m2 = _write_synthetic_match_files(
        cb_dir,
        match_id=SAFETY_CB_50M_MATCH_2,
        player_a_id="platonic_cb_mcts16_50m",
        player_a_label="ChessFM-v2-Platonic-CB-MCTS16-Loop50M-R8",
        player_b_id="entropy_cb_mcts16_50m",
        player_b_label="ChessFM-v2-Entropy-CB-MCTS16-Loop50M-R8",
        pair_indices=[0, 1],
        a_win_white_pairs={0},
        a_win_black_pairs={1},
        nodes_a=16,
        nodes_b=16,
        trigger_a_every=4,
        trigger_b_every=4,
        donor_calls_a=1,
    )
    (cb_dir / "h2h_summary.json").write_text(
        json.dumps(
            {
                "kernel_id": "cb50m_test",
                "cb_mcts_nodes": 16,
                "uniform_mcts_nodes": 4,
                "matches": {SAFETY_CB_50M_MATCH_1: m1, SAFETY_CB_50M_MATCH_2: m2},
            }
        ),
        encoding="utf-8",
    )
    cb_out = analyze_50m_safety_cb_mcts16_100g(cb_dir, expected_match_games=4, seed=42)
    assert cb_out["forensic_totals_100g"]["passed"] is True
    assert cb_out["match2_headline"]["bt_elo"] == 0.0

    fake_report: dict[str, Any] = {
        "schema_version": "interp42_v1",
        "analysis": "INTERP #42",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": 0.12,
        "strict_fide_ledger": ledger,
        "root_graft_mcts32_100g": {
            "headline": {"total_games": 100, "bt_elo": 13.9},
            "chunk1_headline": {"total_games": 50, "bt_elo": 27.85},
            "chunk2_headline": {"total_games": 50, "bt_elo": 0.0},
        },
        "safety_cb_50m_100g": cb_out,
    }
    summary = sanitize_for_json(build_compact_interp42_summary(fake_report))
    assert summary["schema_version"] == "interp42_v1"
    assert summary["strict_fide_ledger"]["cumulative_strict_fide_games"] == 8562
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []
    # Verify strict JSON serialization (no NaN/Inf)
    serialized = json.dumps(summary, allow_nan=False)
    assert "interp42_v1" in serialized
