"""Unit and forensic contract tests for INTERP #46 (10,742g Strict-FIDE Closure)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp46 import (
    EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES,
    PRIOR_STRICT_FIDE_GAMES,
    analyze_dense58m_vs_loop50m_sf171_transitivity_200g,
    analyze_double_scale_inverted_u_2x3_200g,
    build_compact_interp46_summary,
    build_strict_fide_ledger_verification_interp46,
    combine_double_scale_inverted_u_law,
    compute_h2h_vs_sf171_transitivity_triangle,
    compute_per_anchor_model_gaps,
    compute_scale_inverted_u_curve,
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
    game.headers["Event"] = "TestINTERP46"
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
    model_loops: int | None,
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

    summary: dict[str, Any] = {
        "kernel_id": f"test-sf-{model_label}",
        "model_label": model_label,
        "model_preset": "test",
        "model_nodes": model_nodes,
        "stockfish_id": "Stockfish 17.1",
        "stockfish_movetime_sec": 0.05,
        "requested_sf_elos": [e for e, _ in anchor_specs],
        "max_plies": 400,
        "total_games": total_games,
        "bradley_terry": {"elo": 2200.0},
        "per_anchor": per_anchor,
    }
    if model_loops is not None:
        summary["model_loop_regime"] = "ouro_halt"
        summary["model_loops"] = model_loops
    else:
        summary["model_looped"] = False

    (ladder_dir / "stockfish_match.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def _write_synthetic_paired_summaries(
    path41: Path, path43: Path, path44: Path, path45: Path
) -> None:
    """Write minimal INTERP #41/#43/#44/#45 summaries with paired already-audited baselines."""
    payload41 = {
        "loop50m_scaled_200g": {
            "total_games": 200,
            "wdl": "63-99-38",
            "score_a": 112.5,
            "score_rate_a": 0.5625,
            "bt_elo": 43.66,
            "bt_std_error": 18.67,
            "bt_elo_ci95": [5.21, 79.53],
        }
    }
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
                "per_anchor": [
                    {
                        "effective_sf_elo": 1800,
                        "wdl": "17-13-10",
                        "score_rate": 0.5875,
                        "single_anchor_bt_elo": 1861.43,
                    },
                    {
                        "effective_sf_elo": 2000,
                        "wdl": "12-9-19",
                        "score_rate": 0.4125,
                        "single_anchor_bt_elo": 1938.57,
                    },
                ],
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
                    {
                        "effective_sf_elo": 2400,
                        "wdl": "20-15-5",
                        "score_rate": 0.6875,
                        "single_anchor_bt_elo": 2536.97,
                    },
                    {
                        "effective_sf_elo": 2600,
                        "wdl": "20-9-11",
                        "score_rate": 0.6125,
                        "single_anchor_bt_elo": 2679.53,
                    },
                ],
            },
        }
    }
    payload44 = {
        "r8_to_r16_extrapolation_2x2_400g": {
            "loop_1m_scaled_pln_r16_n1_200g": {
                "bt_elo": 1969.37,
                "bt_std_error": 30.54,
                "bt_elo_ci95": [1907.74, 2027.84],
                "total_games": 200,
                "wdl": "72-45-83",
                "score": 94.5,
                "score_rate": 0.4725,
                "per_anchor": [
                    {
                        "effective_sf_elo": 1800,
                        "wdl": "19-9-12",
                        "score_rate": 0.5875,
                        "single_anchor_bt_elo": 1861.43,
                    },
                    {
                        "effective_sf_elo": 2000,
                        "wdl": "18-9-13",
                        "score_rate": 0.5625,
                        "single_anchor_bt_elo": 2043.66,
                    },
                ],
            },
            "loop_50m_scaled_r16_n1_200g": {
                "bt_elo": 2405.57,
                "bt_std_error": 28.01,
                "bt_elo_ci95": [2349.84, 2458.62],
                "total_games": 200,
                "wdl": "83-36-81",
                "score": 101.0,
                "score_rate": 0.505,
                "per_anchor": [
                    {
                        "effective_sf_elo": 2400,
                        "wdl": "15-8-17",
                        "score_rate": 0.475,
                        "single_anchor_bt_elo": 2382.61,
                    },
                    {
                        "effective_sf_elo": 2600,
                        "wdl": "14-11-15",
                        "score_rate": 0.4875,
                        "single_anchor_bt_elo": 2591.31,
                    },
                ],
            },
        }
    }
    payload45 = {
        "sub1m_supergm_search_scaling_120g": {
            "loop_1m_scaled_pln_mcts256_120g": {
                "bt_elo": 2726.43,
                "bt_std_error": 27.91,
                "bt_elo_ci95": [2671.12, 2781.31],
                "total_games": 120,
                "wdl": "63-29-28",
                "score": 77.5,
                "score_rate": 0.645833,
                "per_anchor": [],
            }
        },
        "loop50m_inverted_u_latent_depth_200g": {
            "loop_50m_scaled_r4_n1_200g": {
                "bt_elo": 2419.48,
                "bt_std_error": 26.71,
                "bt_elo_ci95": [2369.37, 2472.56],
                "total_games": 200,
                "wdl": "82-43-75",
                "score": 103.5,
                "score_rate": 0.5175,
                "per_anchor": [
                    {
                        "effective_sf_elo": 2400,
                        "wdl": "18-10-12",
                        "score_rate": 0.575,
                        "single_anchor_bt_elo": 2452.51,
                    },
                    {
                        "effective_sf_elo": 2600,
                        "wdl": "9-14-17",
                        "score_rate": 0.4,
                        "single_anchor_bt_elo": 2529.56,
                    },
                ],
            }
        },
    }
    path41.write_text(json.dumps(payload41, indent=2), encoding="utf-8")
    path43.write_text(json.dumps(payload43, indent=2), encoding="utf-8")
    path44.write_text(json.dumps(payload44, indent=2), encoding="utf-8")
    path45.write_text(json.dumps(payload45, indent=2), encoding="utf-8")


def test_double_scale_inverted_u_law_2x3_empirical_and_rejection() -> None:
    """Empirical 0.93M + 40.8M curves confirm 2/2 universal Inverted-U at R=8; monotonic fails."""
    c1 = compute_scale_inverted_u_curve(
        scale_id="loop_1m_scaled_pln",
        model_params=930_000,
        r4_elo=1997.22,
        r4_se=26.11,
        r8_elo=2025.05,
        r8_se=31.59,
        r16_elo=1969.37,
        r16_se=30.54,
    )
    c50 = compute_scale_inverted_u_curve(
        scale_id="loop_50m_scaled",
        model_params=40_800_000,
        r4_elo=2419.48,
        r4_se=26.71,
        r8_elo=2472.56,
        r8_se=27.74,
        r16_elo=2405.57,
        r16_se=28.01,
    )
    law = combine_double_scale_inverted_u_law(curve_1m=c1, curve_50m=c50)

    assert c1["peak_r"] == 8
    assert c1["inverted_u_confirmed"] is True
    assert abs(c1["r4_to_r8_gain"]["elo_delta_a_minus_b"] - 27.83) < 1e-6
    assert abs(c1["r8_to_r16_horizon_drift"]["elo_delta_a_minus_b"] - (-55.68)) < 1e-6
    assert abs(c1["discrete_second_diff_curvature_elo"] - (-83.51)) < 1e-6

    assert c50["peak_r"] == 8
    assert c50["inverted_u_confirmed"] is True
    assert abs(c50["discrete_second_diff_curvature_elo"] - (-120.07)) < 1e-6

    assert law["total_paired_strict_fide_games"] == 1200
    assert law["scales_peaking_strictly_at_r_train_8"] == 2
    assert law["both_curvatures_negative"] is True
    assert law["universal_double_scale_inverted_u_confirmed"] is True
    assert law["pooled_curvature_meta"]["pooled_curvature_elo"] < -90.0
    assert law["pooled_curvature_meta"]["pooled_wald_z"] < -2.0
    assert law["pooled_curvature_meta"]["significant_at_0_05_two_sided"] is True
    assert law["verdict"] == "universal_double_scale_inverted_u_at_r_train_8_confirmed"

    # Negative control: monotonic 1M curve fails universal 2/2 confirmation
    c1_mono = compute_scale_inverted_u_curve(
        scale_id="loop_1m_scaled_pln",
        model_params=930_000,
        r4_elo=1950.0,
        r4_se=25.0,
        r8_elo=2000.0,
        r8_se=25.0,
        r16_elo=2050.0,
        r16_se=25.0,
    )
    law_fail = combine_double_scale_inverted_u_law(curve_1m=c1_mono, curve_50m=c50)
    assert c1_mono["inverted_u_confirmed"] is False
    assert law_fail["scales_peaking_strictly_at_r_train_8"] == 1
    assert law_fail["universal_double_scale_inverted_u_confirmed"] is False


def test_transitivity_triangle_and_per_anchor_gaps() -> None:
    """Verify H2H-vs-SF-17.1 transitivity triangle and per-anchor SF-2400/2600 gaps."""
    tri = compute_h2h_vs_sf171_transitivity_triangle(
        sf_delta_elo=136.70,
        sf_delta_se=41.93,
        h2h_elo=43.66,
        h2h_se=18.67,
        h2h_games=200,
    )
    assert tri["same_direction_confirmed"] is True
    assert abs(tri["sf171_minus_h2h_discrepancy"]["elo_delta_a_minus_b"] - 93.04) < 1e-6
    assert abs(tri["sf171_amplification_ratio"] - round(136.70 / 43.66, 2)) < 1e-6
    assert tri["non_transitivity_significant_at_0_05"] is True
    assert tri["verdict"] == "directional_agreement_with_sf171_amplification"

    gaps = compute_per_anchor_model_gaps(
        per_anchor_a=[
            {
                "effective_sf_elo": 2400,
                "wdl": "20-15-5",
                "score_rate": 0.6875,
                "single_anchor_bt_elo": 2536.97,
            },
            {
                "effective_sf_elo": 2600,
                "wdl": "20-9-11",
                "score_rate": 0.6125,
                "single_anchor_bt_elo": 2679.53,
            },
        ],
        per_anchor_b=[
            {
                "effective_sf_elo": 2400,
                "wdl": "15-6-19",
                "score_rate": 0.45,
                "single_anchor_bt_elo": 2365.14,
            },
            {
                "effective_sf_elo": 2600,
                "wdl": "8-4-28",
                "score_rate": 0.25,
                "single_anchor_bt_elo": 2409.15,
            },
        ],
        label_a="loop_50m_scaled_r8_n1",
        label_b="dense_58m_n1",
    )
    assert len(gaps) == 2
    assert abs(gaps[0]["score_pct_delta_a_minus_b"] - 23.75) < 1e-6
    assert abs(gaps[1]["score_pct_delta_a_minus_b"] - 36.25) < 1e-6


def test_analyze_double_scale_inverted_u_2x3_end_to_end_synthetic(tmp_path: Path) -> None:
    """Synthetic 8-game 0.93M R=4 ladder replays cleanly and builds the 2x3 Double-Scale law."""
    r4_dir = tmp_path / "loop1m_r4"
    _write_synthetic_sf_ladder(
        r4_dir,
        model_label="Loop1M-Scaled-R4-N1",
        model_loops=4,
        model_nodes=1,
        anchor_specs=[
            (1800, [(True, True), (True, False)]),
            (2000, [(False, False), (True, False)]),
        ],
    )
    p41 = tmp_path / "interp41_summary.json"
    p43 = tmp_path / "interp43_summary.json"
    p44 = tmp_path / "interp44_summary.json"
    p45 = tmp_path / "interp45_summary.json"
    _write_synthetic_paired_summaries(p41, p43, p44, p45)

    res = analyze_double_scale_inverted_u_2x3_200g(
        r4_dir,
        interp43_summary_path=p43,
        interp44_summary_path=p44,
        interp45_summary_path=p45,
        expected_games=8,
        seed=20261246,
    )
    assert res["forensic_totals_200g"]["passed"] is True
    assert res["forensic_totals_200g"]["total_pgn_games_replayed"] == 8
    assert res["paired_baselines_not_double_counted"]["already_in_ledger"] is True
    law = res["double_scale_inverted_u_2x3_law"]
    assert law["scales_peaking_strictly_at_r_train_8"] == 2
    assert law["universal_double_scale_inverted_u_confirmed"] is True
    assert len(law["loop_1m_scaled_pln_curve_600g"]["per_anchor_trajectory"]) == 2
    assert len(law["loop_50m_scaled_curve_600g"]["per_anchor_trajectory"]) == 2


def test_analyze_dense58m_vs_loop50m_transitivity_end_to_end_synthetic(tmp_path: Path) -> None:
    """Synthetic 8-game Dense-58M ladder replays cleanly and computes transitivity + 62.7x ratio."""
    dense_dir = tmp_path / "dense58m_n1"
    _write_synthetic_sf_ladder(
        dense_dir,
        model_label="Dense58M-N1",
        model_loops=None,
        model_nodes=1,
        anchor_specs=[
            (2400, [(True, False), (False, False)]),
            (2600, [(False, False), (False, True)]),
        ],
    )
    p41 = tmp_path / "interp41_summary.json"
    p43 = tmp_path / "interp43_summary.json"
    p44 = tmp_path / "interp44_summary.json"
    p45 = tmp_path / "interp45_summary.json"
    _write_synthetic_paired_summaries(p41, p43, p44, p45)

    res = analyze_dense58m_vs_loop50m_sf171_transitivity_200g(
        dense_dir,
        interp41_summary_path=p41,
        interp43_summary_path=p43,
        interp45_summary_path=p45,
        expected_games=8,
        seed=20261246,
    )
    assert res["forensic_totals_200g"]["passed"] is True
    assert res["forensic_totals_200g"]["total_pgn_games_replayed"] == 8
    contrast = res["loop50m_vs_dense58m_sf171_contrast"]
    assert contrast["loop50m_beats_dense58m"] is True
    assert abs(contrast["param_reduction_pct"] - 29.86) < 1e-6
    assert contrast["sf2400_gap"] is not None
    assert contrast["sf2600_gap"] is not None

    m32_vs_dense = res["sub1m_mcts32_vs_dense58m_n1"]
    assert abs(m32_vs_dense["param_ratio_dense58m_over_1m"] - 62.7) < 0.05
    assert m32_vs_dense["sub1m_mcts32_beats_dense58m_n1"] is True

    tri = res["h2h_vs_sf171_transitivity_triangle"]
    assert tri["same_direction_confirmed"] is True


def test_strict_fide_ledger_verification_10742_and_violation_rejection() -> None:
    """Ledger passes at 10,342 + 400 = 10,742 with 0 violations and rejects any violation."""
    ok_1m_r4 = {
        "total_pgn_games_replayed": 200,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    ok_dense = {
        "total_pgn_games_replayed": 200,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    ledger = build_strict_fide_ledger_verification_interp46(
        loop1m_r4_200g_forensic=ok_1m_r4,
        dense58m_n1_200g_forensic=ok_dense,
    )
    assert ledger["prior_verified_games"] == PRIOR_STRICT_FIDE_GAMES == 10342
    assert ledger["new_interp46_total_games"] == 400
    assert ledger["cumulative_strict_fide_games"] == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES == 10742
    assert ledger["cumulative_violations"] == 0
    assert ledger["passed"] is True

    bad_dense = dict(ok_dense, forced_twofold_draws=1, passed=False)
    bad_ledger = build_strict_fide_ledger_verification_interp46(
        loop1m_r4_200g_forensic=ok_1m_r4,
        dense58m_n1_200g_forensic=bad_dense,
    )
    assert bad_ledger["cumulative_violations"] == 1
    assert bad_ledger["passed"] is False


def test_compact_interp46_summary_hygiene_no_devbox_no_nan(tmp_path: Path) -> None:
    """Compact INTERP #46 summary serializes with strict allow_nan=False and 0 devbox paths."""
    r4_dir = tmp_path / "loop1m_r4"
    dense_dir = tmp_path / "dense58m_n1"
    _write_synthetic_sf_ladder(
        r4_dir,
        model_label="Loop1M-Scaled-R4-N1",
        model_loops=4,
        model_nodes=1,
        anchor_specs=[
            (1800, [(True, True), (True, False)]),
            (2000, [(False, False), (True, False)]),
        ],
    )
    _write_synthetic_sf_ladder(
        dense_dir,
        model_label="Dense58M-N1",
        model_loops=None,
        model_nodes=1,
        anchor_specs=[
            (2400, [(True, False), (False, False)]),
            (2600, [(False, False), (False, True)]),
        ],
    )
    p41 = tmp_path / "interp41_summary.json"
    p43 = tmp_path / "interp43_summary.json"
    p44 = tmp_path / "interp44_summary.json"
    p45 = tmp_path / "interp45_summary.json"
    _write_synthetic_paired_summaries(p41, p43, p44, p45)

    inv_u = analyze_double_scale_inverted_u_2x3_200g(
        r4_dir,
        interp43_summary_path=p43,
        interp44_summary_path=p44,
        interp45_summary_path=p45,
        expected_games=8,
    )
    dense = analyze_dense58m_vs_loop50m_sf171_transitivity_200g(
        dense_dir,
        interp41_summary_path=p41,
        interp43_summary_path=p43,
        interp45_summary_path=p45,
        expected_games=8,
    )
    ledger = build_strict_fide_ledger_verification_interp46(
        loop1m_r4_200g_forensic=inv_u["forensic_totals_200g"],
        dense58m_n1_200g_forensic=dense["forensic_totals_200g"],
    )

    report = {
        "schema_version": "interp46_v1",
        "analysis": "INTERP #46",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": 0.42,
        "strict_fide_ledger": ledger,
        "double_scale_inverted_u_2x3_200g": inv_u,
        "dense58m_vs_loop50m_sf171_transitivity_200g": dense,
    }
    summary = sanitize_for_json(build_compact_interp46_summary(report))
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []
    encoded = json.dumps(summary, allow_nan=False)
    assert math.isfinite(
        summary["double_scale_inverted_u_2x3_200g"]["loop_1m_scaled_pln_r4_n1_200g"]["bt_elo"]
    )
    assert math.isfinite(
        summary["dense58m_vs_loop50m_sf171_transitivity_200g"]["dense_58m_n1_200g"]["bt_elo"]
    )
    assert ("/home/" + "antigravity") not in encoded
    assert "devbox" not in encoded
