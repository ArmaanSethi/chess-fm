"""Unit tests for INTERP #51 (Sub-1M 3,059 Elo, 3-Way 4x/16x Loop-MuP, TransLatent 2-Donor, TPU P3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from chessfm.interp import (
    CUMULATIVE_FIDE_GAMES_PRIOR_INTERP50,
    analyze_sub1m_3000_frontier,
    analyze_three_way_depth_stability,
    analyze_tpu_p3_loopmup_scaled,
    analyze_translatent_live_2donor,
    build_interp51_markdown_report,
    fit_mcts_log2_scaling_law,
    normal_two_sided_p,
    pool_bradley_terry_opponents,
    run_interp51_analysis,
)


def _mock_bt_payload(elo: float, games: int, score: float, se: float = 40.0) -> dict:
    return {
        "all_forensic_pgn_audits_passed": True,
        "bradley_terry": {
            "elo": elo,
            "ci_low": elo - 1.96 * se,
            "ci_high": elo + 1.96 * se,
            "std_error": se,
            "total_games": games,
            "total_score": score,
            "score_rate": score / games,
            "per_opponent": {
                "sf_uci_2800": {"anchor_elo": 2800.0, "games": games // 2, "score": score * 0.55},
                "sf_uci_3000": {"anchor_elo": 3000.0, "games": games // 2, "score": score * 0.45},
            },
        },
    }


def test_pool_bradley_terry_opponents_and_errors() -> None:
    d1 = {"sf_uci_2800": {"anchor_elo": 2800.0, "games": 16, "score": 8.0}}
    d2 = {"sf_uci_2800": {"anchor_elo": 2800.0, "games": 24, "score": 12.0}}
    res = pool_bradley_terry_opponents([d1, d2])
    assert res["total_games"] == 40
    assert res["total_score"] == 20.0
    assert abs(res["elo"] - 2800.0) < 0.05
    assert res["ci_low"] < res["elo"] < res["ci_high"]

    with pytest.raises(ValueError):
        pool_bradley_terry_opponents([])


def test_fit_mcts_log2_scaling_law_exact_line() -> None:
    pts = [(1, 2000.0), (2, 2100.0), (4, 2200.0), (8, 2300.0)]
    fit = fit_mcts_log2_scaling_law(pts)
    assert abs(fit["slope_elo_per_doubling"] - 100.0) < 1e-6
    assert abs(fit["intercept_n1_elo"] - 2000.0) < 1e-6
    assert abs(fit["r_squared"] - 1.0) < 1e-6

    with pytest.raises(ValueError):
        fit_mcts_log2_scaling_law([(1, 2000.0)])


def test_normal_two_sided_p() -> None:
    assert abs(normal_two_sided_p(0.0) - 1.0) < 1e-9
    assert 0.04 < normal_two_sided_p(1.96) < 0.055


def test_run_interp51_analysis_end_to_end(tmp_path: Path) -> None:
    p_c1 = tmp_path / "c1.json"
    p_c2 = tmp_path / "c2.json"
    p_2048 = tmp_path / "m2048.json"
    p_50 = tmp_path / "m50.json"
    p_r128 = tmp_path / "r128.json"
    p_ouro = tmp_path / "ouro.json"
    p_tl = tmp_path / "tl.json"
    p_tpu = tmp_path / "tpu.json"
    p_i50 = tmp_path / "i50.json"

    p_c1.write_text(json.dumps(_mock_bt_payload(2911.79, 32, 16.5)))
    p_c2.write_text(json.dumps(_mock_bt_payload(2915.72, 48, 25.0)))
    p_2048.write_text(json.dumps(_mock_bt_payload(3058.86, 20, 14.0, se=55.99)))
    p_50.write_text(json.dumps(_mock_bt_payload(2931.48, 12, 6.5, se=51.85)))

    p_r128.write_text(
        json.dumps(
            {
                "by_loops": {
                    "r128": {
                        "total_games": 120,
                        "score": 66.0,
                        "all_forensic_pgn_audits_passed": True,
                        "bradley_terry": {
                            "elo": 1748.55,
                            "ci_low": 1687.89,
                            "ci_high": 1806.05,
                            "std_error": 30.48,
                            "per_opponent": {"sf_uci_2000": {"score_rate": 0.466667}},
                        },
                    }
                }
            }
        )
    )
    p_ouro.write_text(
        json.dumps(
            {
                "total_games_all_loops": 240,
                "all_forensic_pgn_audits_passed": True,
                "by_loops": {
                    "r8": {"bradley_terry": {"elo": 1848.29, "std_error": 34.04}},
                    "r32": {"bradley_terry": {"elo": 1700.0, "std_error": 37.80}},
                },
            }
        )
    )
    p_tl.write_text(
        json.dumps(
            {
                "matches": {
                    "match1_translatent_2donor_pooled_vs_native_dense58m": {
                        "forensic_pgn_audit": {"passed": True},
                        "stats": {
                            "total_games": 100,
                            "wins_p1": 24,
                            "draws": 55,
                            "losses_p1": 21,
                            "score_p1": 51.5,
                            "score_rate_p1": 0.515,
                            "bt_elo_delta": {"elo": 10.43, "ci_low": -31.35, "ci_high": 56.07},
                            "opening_pair_permutation": {"p_two_sided": 0.7624},
                            "pentanomial_sprt_0_50": {"llr": -1.60, "decision": "inconclusive"},
                        },
                    },
                    "match2_translatent_2donor_pooled_vs_single_donor_scaled": {
                        "forensic_pgn_audit": {"passed": True},
                        "stats": {
                            "total_games": 100,
                            "wins_p1": 25,
                            "draws": 46,
                            "losses_p1": 29,
                            "score_p1": 48.0,
                            "score_rate_p1": 0.48,
                            "bt_elo_delta": {"elo": -13.9, "ci_low": -56.07, "ci_high": 27.85},
                            "opening_pair_permutation": {"p_two_sided": 0.6393},
                            "pentanomial_sprt_0_50": {"llr": -3.70, "decision": "H0_reject"},
                        },
                    },
                }
            }
        )
    )
    p_tpu.write_text(
        json.dumps(
            {
                "stage0_preflight": {"passed": True},
                "total_elapsed_sec": 19664.4,
                "stage1_loop1m_mup_scaled": {
                    "telemetry": {
                        "train_state": {
                            "preset": "loop_1m",
                            "loop_regime": "loop_mup",
                            "step": 18401,
                            "best_val_loss": 3.8445,
                            "elapsed_sec": 7204.0,
                        }
                    },
                    "puzzles_accuracy_pct_by_loop": {
                        "8": 68.0,
                        "16": 67.87,
                        "32": 67.9,
                        "64": 67.68,
                    },
                    "val_top1_pct_by_loop": {"8": 48.975, "16": 48.915, "32": 48.935, "64": 48.81},
                },
                "stage2_loop50m_mup_scaled": {
                    "telemetry": {
                        "train_state": {
                            "preset": "loop_50m",
                            "loop_regime": "loop_mup",
                            "step": 21695,
                            "best_val_loss": 3.728,
                            "elapsed_sec": 8471.3,
                        }
                    },
                    "puzzles_accuracy_pct_by_loop": {
                        "8": 71.84,
                        "16": 71.97,
                        "32": 72.12,
                        "64": 72.06,
                    },
                    "val_top1_pct_by_loop": {"8": 50.0, "16": 50.115, "32": 50.1, "64": 50.04},
                },
            }
        )
    )
    p_i50.write_text(
        json.dumps(
            {
                "loopmup_fixed_point_8x_depth_600g": {
                    "loop_mup_1m_r8_120g": {"bt_elo": 1773.02, "bt_std_error": 34.72},
                    "loop_mup_1m_r32_120g": {"bt_elo": 1785.34, "bt_std_error": 32.39},
                    "loop_mup_1m_r64_120g": {"bt_elo": 1789.47, "bt_std_error": 31.05},
                    "arloop_1m_r8_120g": {"bt_elo": 1728.28, "bt_std_error": 35.10},
                    "arloop_1m_r32_120g": {"bt_elo": 1512.35, "bt_std_error": 37.22},
                }
            }
        )
    )

    summary = run_interp51_analysis(
        mcts1024_c1_path=p_c1,
        mcts1024_c2_path=p_c2,
        mcts2048_path=p_2048,
        m50_mcts256_path=p_50,
        loopmup_r128_path=p_r128,
        ouro_path=p_ouro,
        translatent_path=p_tl,
        tpu_p3_path=p_tpu,
        interp50_summary_path=p_i50,
    )
    assert summary["ledger"]["new_strict_fide_games"] == 640
    assert (
        summary["ledger"]["cumulative_strict_fide_games"]
        == CUMULATIVE_FIDE_GAMES_PRIOR_INTERP50 + 640
    )
    assert summary["ledger"]["all_forensic_pgn_audits_passed"] is True
    assert summary["part_a_sub1m_3000_frontier"]["loop_1m_mcts2048"]["breaks_3000_elo"] is True
    assert (
        summary["part_b_three_way_depth_stability"]["interaction_loop_mup_vs_ouro_4x"][
            "interaction_elo"
        ]
        > 150.0
    )
    assert (
        summary["part_c_translatent_live_2donor"][
            "confirms_geometric_vs_functional_pooling_paradox"
        ]
        is True
    )
    assert summary["part_d_tpu_p3_loopmup_scaled"]["eliminates_50m_inverted_u_at_8x_depth"] is True

    md = build_interp51_markdown_report(summary)
    assert "3058.86" in md
    assert "12,634" in md

    # Also verify direct helpers are exported cleanly
    assert callable(analyze_sub1m_3000_frontier)
    assert callable(analyze_three_way_depth_stability)
    assert callable(analyze_translatent_live_2donor)
    assert callable(analyze_tpu_p3_loopmup_scaled)
