"""Unit tests for INTERP #32: Neural Chess Non-Transitivity Autopsy & Value Calibration Probe."""

from __future__ import annotations

import math
from pathlib import Path

import chess
import numpy as np
import pytest

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp32 import (
    analyze_match_autopsy,
    build_compact_interp32_summary,
    canonical_fen4,
    classify_board_phase,
    compare_pln_vs_base_autopsies,
    evaluate_value_and_policy_probe,
    hl_gauss_logits_to_expected_score,
    paired_bootstrap_ci,
    paired_permutation_p,
    parse_h2h_pgns,
    sample_phase_stratified_contested_positions,
    score_to_elo_diff,
    sf_cp_to_win_prob,
    wdl_logits_to_expected_score,
)


def test_basic_transforms_and_phase_classifier() -> None:
    assert (
        canonical_fen4(chess.Board().fen())
        == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"
    )
    with pytest.raises(ValueError):
        canonical_fen4("invalid fen")

    assert classify_board_phase(chess.Board()) == "opening"
    mid = chess.Board("r2q1rk1/ppp2ppp/2n2n2/3p4/3P4/2N2N2/PPP2PPP/R2Q1RK1 w - - 0 10")
    assert classify_board_phase(mid) == "middlegame"
    end = chess.Board("4k3/8/8/3r4/8/8/3R4/4K3 w - - 0 40")
    assert classify_board_phase(end) == "endgame"

    assert math.isclose(float(sf_cp_to_win_prob(0.0)), 0.5, abs_tol=1e-9)
    assert float(sf_cp_to_win_prob(400.0)) > 0.90
    assert float(sf_cp_to_win_prob(-400.0)) < 0.10
    assert math.isclose(
        float(sf_cp_to_win_prob(200.0)) + float(sf_cp_to_win_prob(-200.0)), 1.0, abs_tol=1e-9
    )

    assert math.isclose(score_to_elo_diff(0.5), 0.0, abs_tol=1e-9)
    assert score_to_elo_diff(0.75) > 150.0
    assert score_to_elo_diff(0.25) < -150.0


def test_wdl_and_hl_gauss_expected_score() -> None:
    wdl = np.array(
        [
            [0.0, 0.0, 0.0],  # uniform -> 1/3 + 0.5*(1/3) = 0.5
            [10.0, -10.0, -10.0],  # win -> ~1.0
            [-10.0, -10.0, 10.0],  # loss -> ~0.0
            [-10.0, 10.0, -10.0],  # draw -> ~0.5
        ],
        dtype=np.float64,
    )
    scores = wdl_logits_to_expected_score(wdl)
    assert np.allclose(scores, [0.5, 1.0, 0.0, 0.5], atol=1e-4)

    hl_uniform = np.zeros((2, 128), dtype=np.float64)
    hl_scores = hl_gauss_logits_to_expected_score(hl_uniform)
    assert np.allclose(hl_scores, [0.5, 0.5], atol=1e-9)

    hl_high = np.full((1, 128), -20.0, dtype=np.float64)
    hl_high[0, -1] = 20.0
    assert float(hl_gauss_logits_to_expected_score(hl_high)[0]) > 0.99


def test_paired_bootstrap_and_permutation() -> None:
    diffs = np.array([-0.10, -0.12, -0.08, -0.11, -0.09, -0.13, -0.07, -0.10], dtype=np.float64)
    ci = paired_bootstrap_ci(diffs, n_boot=500, seed=42)
    assert ci["n"] == 8
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"] < 0.0

    p_sig = paired_permutation_p(diffs, n_perm=1000, seed=42)
    assert p_sig < 0.02

    zeros = np.zeros(10, dtype=np.float64)
    assert paired_permutation_p(zeros, n_perm=500, seed=42) == 1.0


def _write_synthetic_pgn(path: Path, arm_a_name: str, arm_b_name: str) -> None:
    pgn_text = f"""[Event "Test"]
[White "{arm_a_name}"]
[Black "{arm_b_name}"]
[Result "0-1"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 0-1

[Event "Test"]
[White "{arm_b_name}"]
[Black "{arm_a_name}"]
[Result "1-0"]

1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7 1-0

[Event "Test"]
[White "{arm_a_name}"]
[Black "{arm_b_name}"]
[Result "1/2-1/2"]

1. c4 e5 2. Nc3 Nf6 1/2-1/2

[Event "Test"]
[White "{arm_b_name}"]
[Black "{arm_a_name}"]
[Result "0-1"]

1. e4 c5 2. Nf3 d6 0-1
"""
    path.write_text(pgn_text, encoding="utf-8")


def test_parse_autopsy_and_probe_end_to_end(tmp_path: Path) -> None:
    pgn_pln = tmp_path / "pln.pgn"
    pgn_base = tmp_path / "base.pgn"
    _write_synthetic_pgn(pgn_pln, "ChessFM-v2-loop_50m_pln-R12-N256", "ChessFM-v2-scale_50m-N256")
    _write_synthetic_pgn(pgn_base, "ChessFM-v2-loop_50m-R8-N256", "ChessFM-v2-scale_50m-N256")

    pln_games, pln_fens = parse_h2h_pgns(
        [pgn_pln], arm_a_token="loop_50m_pln", arm_b_token="scale_50m"
    )
    base_games, base_fens = parse_h2h_pgns(
        [pgn_base], arm_a_token="loop_50m-R8", arm_b_token="scale_50m"
    )
    assert len(pln_games) == 4
    assert len(base_games) == 4

    # Construct deterministic synthetic SF evals with a deliberate >=150cp blunder by Arm A in game 0
    sf_map: dict[str, float] = {}
    for f4 in {**pln_fens, **base_fens}:
        sf_map[f4] = 20.0
    # In game 0 (Arm A is White, loses 0-1): ply 3 (Bb5) drops White eval from +20 to -200 -> 220cp loss
    sf_map[pln_games[0]["plies"][2]["fen4_before"]] = 20.0
    sf_map[pln_games[0]["plies"][2]["fen4_after"]] = -200.0
    # In game 1 (Arm A is Black, loses 1-0): ply 4 (e6) raises White eval from +20 to +380 -> 360cp loss
    sf_map[pln_games[1]["plies"][3]["fen4_before"]] = 20.0
    sf_map[pln_games[1]["plies"][3]["fen4_after"]] = 380.0

    pln_aut = analyze_match_autopsy(
        pln_games, sf_map, arm_a_name="PLN", arm_b_name="Dense", n_boot=200, seed=7
    )
    base_aut = analyze_match_autopsy(
        base_games, sf_map, arm_a_name="Base", arm_b_name="Dense", n_boot=200, seed=8
    )

    rec = pln_aut["match_record"]
    assert rec["n_games"] == 4
    assert rec["arm_a_wins"] == 1
    assert rec["draws"] == 1
    assert rec["arm_a_losses"] == 2
    assert rec["pentanomial"]["LL"] == 1  # games 0 & 1 are both losses
    assert rec["pentanomial"]["WD"] == 1  # games 2 & 3 are D + W

    assert pln_aut["arm_a"]["overall"]["blunder_150_count"] >= 2
    assert pln_aut["arm_a"]["overall"]["blunder_300_count"] >= 1
    fb_losses = pln_aut["first_blunder_attribution"]["arm_a_losses"]
    assert fb_losses["n_decisive_games"] == 2
    assert fb_losses["first_blunder_by_loser"] == 2

    cmp_pb = compare_pln_vs_base_autopsies(pln_aut, base_aut)
    assert cmp_pb["ll_counts"]["pln"] == "1/2"
    assert set(cmp_pb["by_phase"].keys()) == {"opening", "middlegame", "endgame"}

    # Sample contested positions & run value/policy probe
    positions = sample_phase_stratified_contested_positions(
        pln_games, sf_map, n_total=12, contested_cp=300.0, seed=7
    )
    assert len(positions) > 0
    # Force at least two critical positions for sign-flip coverage
    positions[0]["sf_cp_mover"] = 180.0
    positions[0]["sf_win_prob_mover"] = float(sf_cp_to_win_prob(180.0))
    if len(positions) > 1:
        positions[1]["sf_cp_mover"] = -180.0
        positions[1]["sf_win_prob_mover"] = float(sf_cp_to_win_prob(-180.0))

    n = len(positions)
    target = np.array([p["sf_win_prob_mover"] for p in positions], dtype=np.float64)
    preds = {
        "dense_58m": {
            "wdl_expected": np.clip(target + 0.01, 0.0, 1.0),
            "hl_expected": np.clip(target + 0.01, 0.0, 1.0),
            "top1_cp_loss": np.full(n, 15.0, dtype=np.float64),
        },
        "loop_50m_base_r8": {
            "wdl_expected": np.clip(1.0 - target, 0.0, 1.0),  # deliberately bad sign flips
            "hl_expected": np.clip(1.0 - target, 0.0, 1.0),
            "top1_cp_loss": np.full(n, 35.0, dtype=np.float64),
        },
        "loop_50m_pln_r12": {
            "wdl_expected": np.clip(target + 0.05, 0.0, 1.0),
            "hl_expected": np.clip(target + 0.05, 0.0, 1.0),
            "top1_cp_loss": np.full(n, 25.0, dtype=np.float64),
        },
    }
    probe = evaluate_value_and_policy_probe(positions, preds, n_boot=200, seed=7)
    assert probe["n_positions"] == n
    assert (
        probe["models"]["dense_58m"]["wdl_value"]["overall"]["brier"]
        < (probe["models"]["loop_50m_base_r8"]["wdl_value"]["overall"]["brier"])
    )
    assert (
        probe["models"]["loop_50m_base_r8"]["wdl_value"]["critical_positions"]["sign_flip_rate"]
        == 1.0
    )
    assert probe["paired_comparisons"]["dense_vs_pln_r12"]["wdl_brier_diff"]["mean"] < 0.0

    report = {
        "schema_version": "interp32_v1",
        "repo_root": ".",
        "stockfish": {"version": "Stockfish 17.1", "depth": 10},
        "pln_60g_autopsy": pln_aut,
        "base_84g_autopsy": base_aut,
        "pln_vs_base_comparison": cmp_pb,
        "value_and_policy_probe_300": probe,
    }
    summary = build_compact_interp32_summary(report)
    verify_no_forbidden_paths(summary)
    verify_no_nan_inf(summary)
    assert summary["repo_root"] == "."
