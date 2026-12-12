"""Unit and forensic contract tests for INTERP #45 (10,342g Strict-FIDE Closure)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp45 import (
    EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES,
    PRIOR_STRICT_FIDE_GAMES,
    analyze_50m_inverted_u_latent_depth_200g,
    analyze_sub1m_supergm_search_scaling_120g,
    build_compact_interp45_summary,
    build_strict_fide_ledger_verification_interp45,
    compute_inverted_u_latent_depth_curve,
    fit_log_linear_search_scaling_law,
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
    game.headers["Event"] = "TestINTERP45"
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
        "bradley_terry": {"elo": 2500.0},
        "per_anchor": per_anchor,
    }
    (ladder_dir / "stockfish_match.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def _write_synthetic_interp43_and_44_summaries(path43: Path, path44: Path) -> None:
    """Write minimal INTERP #43 and #44 summaries containing paired R=8, MCTS-32, and R=16 baselines."""
    payload43 = {
        "tpu_p1b_sf171_elo_ladders_560g": {
            "loop_1m_scaled_pln_n1_200g": {
                "bt_elo": 2025.05,
                "bt_std_error": 31.59,
                "bt_elo_ci95": [1963.8, 2089.43],
                "total_games": 200,
                "wdl": "84-41-75",
                "score": 104.5,
                "score_rate": 0.5225,
                "per_anchor": [],
            },
            "loop_1m_scaled_pln_mcts32_160g": {
                "bt_elo": 2374.05,
                "bt_std_error": 25.4,
                "bt_elo_ci95": [2325.64, 2423.9],
                "total_games": 160,
                "wdl": "43-33-84",
                "score": 59.5,
                "score_rate": 0.371875,
                "per_anchor": [],
            },
            "loop_50m_scaled_n1_200g": {
                "bt_elo": 2472.56,
                "bt_std_error": 27.74,
                "bt_elo_ci95": [2416.7, 2526.32],
                "total_games": 200,
                "wdl": "89-48-63",
                "score": 113.0,
                "score_rate": 0.565,
                "per_anchor": [
                    {"effective_sf_elo": 2400, "wdl": "20-15-5", "score_rate": 0.6875},
                    {"effective_sf_elo": 2600, "wdl": "20-9-11", "score_rate": 0.6125},
                ],
            },
        }
    }
    payload44 = {
        "r8_to_r16_extrapolation_2x2_400g": {
            "loop_50m_scaled_r16_n1_200g": {
                "bt_elo": 2405.57,
                "bt_std_error": 28.01,
                "bt_elo_ci95": [2349.84, 2458.62],
                "total_games": 200,
                "wdl": "83-36-81",
                "score": 101.0,
                "score_rate": 0.505,
                "per_anchor": [
                    {"effective_sf_elo": 2400, "wdl": "15-8-17", "score_rate": 0.475},
                    {"effective_sf_elo": 2600, "wdl": "14-11-15", "score_rate": 0.4875},
                ],
            }
        }
    }
    path43.write_text(json.dumps(payload43, indent=2), encoding="utf-8")
    path44.write_text(json.dumps(payload44, indent=2), encoding="utf-8")


def test_log_linear_search_scaling_law_exact_and_empirical() -> None:
    """Exact log-linear OLS recovers slope/intercept/R^2=1.0 on noiseless data and fits N={1,32,256}."""
    exact = fit_log_linear_search_scaling_law([(1, 2000.0), (32, 2400.0), (256, 2640.0)])
    assert abs(exact["intercept_elo"] - 2000.0) < 1e-6
    assert abs(exact["slope_elo_per_doubling"] - 80.0) < 1e-6
    assert abs(exact["r_squared"] - 1.0) < 1e-6
    assert exact["max_abs_residual_elo"] == 0.0
    assert len(exact["interval_slopes"]) == 2
    assert exact["interval_slopes"][0]["elo_per_doubling"] == 80.0
    assert exact["interval_slopes"][1]["elo_per_doubling"] == 80.0

    # Empirical 0.93M points (2025.05, 2374.05, 2726.43)
    emp = fit_log_linear_search_scaling_law([(1, 2025.05), (32, 2374.05), (256, 2726.43)])
    assert emp["slope_elo_per_doubling"] > 80.0
    assert emp["r_squared"] > 0.96
    assert emp["points"][-1]["nodes"] == 256
    assert (
        emp["interval_slopes"][1]["elo_per_doubling"]
        > emp["interval_slopes"][0]["elo_per_doubling"]
    )


def test_inverted_u_latent_depth_curve_and_sf2600_trajectory() -> None:
    """Inverted-U helper confirms peak at R=8, negative curvature, and SF-2600 40.0%->61.25%->48.75%."""
    curve = compute_inverted_u_latent_depth_curve(
        r4_elo=2419.48,
        r4_se=27.56,
        r8_elo=2472.56,
        r8_se=27.74,
        r16_elo=2405.57,
        r16_se=28.01,
        r4_per_anchor=[{"effective_sf_elo": 2600, "wdl": "13-6-21", "score_rate": 0.40}],
        r8_per_anchor=[{"effective_sf_elo": 2600, "wdl": "20-9-11", "score_rate": 0.6125}],
        r16_per_anchor=[{"effective_sf_elo": 2600, "wdl": "14-11-15", "score_rate": 0.4875}],
        r_train=8,
    )

    assert curve["inverted_u_confirmed"] is True
    assert curve["peak_r"] == 8
    assert curve["peak_at_r_train"] is True
    assert abs(curve["r4_to_r8_gain"]["elo_delta_a_minus_b"] - 53.08) < 1e-6
    assert abs(curve["r8_to_r16_horizon_drift"]["elo_delta_a_minus_b"] - (-66.99)) < 1e-6
    assert abs(curve["discrete_second_diff_curvature_elo"] - (-120.07)) < 1e-6
    assert curve["curvature_wald_z"] < -1.5
    assert curve["verdict"] == "live_inverted_u_peaking_at_r_train_8_confirmed"

    sf2600 = curve["sf2600_anchor_trajectory"]
    assert sf2600 is not None
    assert sf2600["r4_score_pct"] == 40.0
    assert sf2600["r8_score_pct"] == 61.25
    assert sf2600["r16_score_pct"] == 48.75
    assert sf2600["anchor_inverted_u"] is True


def test_sub1m_supergm_parameter_efficiency_and_beats_40m_n1(tmp_path: Path) -> None:
    """0.93M MCTS-256 ladder replays cleanly, beats 40.8M N=1 with ~44x fewer params, high Elo/log10(P)."""
    m256_dir = tmp_path / "m256"
    p43 = tmp_path / "interp43_summary.json"
    p44 = tmp_path / "interp44_summary.json"
    _write_synthetic_interp43_and_44_summaries(p43, p44)

    # Strong performance at SF 2600 & 2800 -> BT Elo > 2700 (> 2472.56 40.8M N=1)
    _write_synthetic_sf_ladder(
        m256_dir,
        model_label="ChessFM-v2-Loop1M-Scaled-PLN-TPU-P1B-OuroHalt-R8-MCTS256",
        model_loops=8,
        model_nodes=256,
        anchor_specs=[
            (2600, [(True, True), (True, True), (True, False)]),
            (2800, [(True, False), (True, False), (False, False)]),
        ],
    )

    out = analyze_sub1m_supergm_search_scaling_120g(
        loop1m_mcts256_dir=m256_dir,
        interp43_summary_path=p43,
        expected_games=12,
        seed=20261245,
    )

    assert out["forensic_totals_120g"]["passed"] is True
    assert out["forensic_totals_120g"]["total_pgn_games_replayed"] == 12
    assert out["paired_baselines_not_double_counted"]["already_in_ledger"] is True
    assert out["crossed_supergm_2700_threshold"] is True

    vs40 = out["sub1m_mcts256_vs_40m_n1"]
    assert vs40["sub1m_beats_40m_n1"] is True
    assert vs40["elo_delta_a_minus_b"] > 200.0
    assert abs(vs40["param_ratio_50m_over_1m"] - 43.87) < 0.05
    assert vs40["elo_per_log10_param_advantage"] > 100.0

    eff = out["parameter_efficiency_1m_mcts256"]
    expected_eff = round(out["loop_1m_scaled_pln_mcts256_120g"]["bt_elo"] / math.log10(930_000), 2)
    assert abs(eff["elo_per_log10_param"] - expected_eff) < 0.02


def test_strict_fide_ledger_10342_verification() -> None:
    """Ledger verifies 10,022 + 320 = 10,342 games (0 violations) and rejects violations/shortfalls."""
    clean_120 = {
        "total_pgn_games_replayed": 120,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    clean_200 = {
        "total_pgn_games_replayed": 200,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }

    ok = build_strict_fide_ledger_verification_interp45(
        sub1m_mcts256_120g_forensic=clean_120,
        loop50m_r4_200g_forensic=clean_200,
    )
    assert ok["prior_verified_games"] == PRIOR_STRICT_FIDE_GAMES == 10022
    assert ok["new_interp45_total_games"] == 320
    assert ok["cumulative_strict_fide_games"] == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES == 10342
    assert ok["cumulative_violations"] == 0
    assert ok["passed"] is True

    # Violation fails ledger gate
    bad_v = build_strict_fide_ledger_verification_interp45(
        sub1m_mcts256_120g_forensic=dict(clean_120, forced_twofold_draws=1),
        loop50m_r4_200g_forensic=clean_200,
    )
    assert bad_v["cumulative_violations"] == 1
    assert bad_v["passed"] is False

    # Shortfall in game count fails ledger gate
    bad_n = build_strict_fide_ledger_verification_interp45(
        sub1m_mcts256_120g_forensic=clean_120,
        loop50m_r4_200g_forensic=dict(clean_200, total_pgn_games_replayed=198),
    )
    assert bad_n["cumulative_strict_fide_games"] == 10340
    assert bad_n["passed"] is False


def test_compact_interp45_summary_serialization_hygiene(tmp_path: Path) -> None:
    """Compact summary serializes cleanly with 0 forbidden paths and 0 NaN/Inf values."""
    m256_dir = tmp_path / "m256"
    r4_dir = tmp_path / "r4"
    p43 = tmp_path / "interp43_summary.json"
    p44 = tmp_path / "interp44_summary.json"
    _write_synthetic_interp43_and_44_summaries(p43, p44)

    _write_synthetic_sf_ladder(
        m256_dir,
        model_label="ChessFM-v2-Loop1M-Scaled-PLN-TPU-P1B-OuroHalt-R8-MCTS256",
        model_loops=8,
        model_nodes=256,
        anchor_specs=[(2600, [(True, True), (True, False)])],
    )
    _write_synthetic_sf_ladder(
        r4_dir,
        model_label="ChessFM-v2-Loop50M-Scaled-TPU-P1B-OuroHalt-R4-N1",
        model_loops=4,
        model_nodes=1,
        anchor_specs=[
            (2400, [(True, False), (True, False)]),
            (2600, [(True, False), (False, False)]),
        ],
    )

    sub1m = analyze_sub1m_supergm_search_scaling_120g(
        loop1m_mcts256_dir=m256_dir,
        interp43_summary_path=p43,
        expected_games=4,
        seed=20261245,
    )
    inv_u = analyze_50m_inverted_u_latent_depth_200g(
        loop50m_r4_dir=r4_dir,
        interp43_summary_path=p43,
        interp44_summary_path=p44,
        expected_games=8,
        seed=20261245,
    )
    ledger = build_strict_fide_ledger_verification_interp45(
        sub1m_mcts256_120g_forensic=sub1m["forensic_totals_120g"],
        loop50m_r4_200g_forensic=inv_u["forensic_totals_200g"],
    )

    report = {
        "schema_version": "interp45_v1",
        "analysis": "INTERP #45",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": 0.4,
        "strict_fide_ledger": ledger,
        "sub1m_supergm_search_scaling_120g": sub1m,
        "loop50m_inverted_u_latent_depth_200g": inv_u,
    }
    summary = sanitize_for_json(build_compact_interp45_summary(report))

    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []
    encoded = json.dumps(summary, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["schema_version"] == "interp45_v1"
    assert decoded["analysis"] == "INTERP #45"
    assert "sub1m_supergm_search_scaling_120g" in decoded
    assert "loop50m_inverted_u_latent_depth_200g" in decoded
    assert "strict_fide_ledger" in decoded
