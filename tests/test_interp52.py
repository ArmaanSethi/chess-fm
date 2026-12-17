"""Unit tests for INTERP #52 (Phase 32 Seal: 40g MCTS-2048 replication, 1M/50M Loop-MuP live proof)."""

from __future__ import annotations

import json
from pathlib import Path

from chessfm.interp import (
    CUMULATIVE_FIDE_GAMES_PRIOR_INTERP51,
    analyze_mcts2048_pooled_40g,
    analyze_scaled_loopmup_1m_and_50m_live,
    build_interp52_markdown_report,
    run_interp52_analysis,
    verify_no_forbidden_paths,
    verify_no_nan_inf,
)


def _mock_mcts2048_payload(
    elo: float,
    ci_low: float,
    ci_high: float,
    se: float,
    score_2800: float,
    score_3000: float,
) -> dict:
    total_score = score_2800 + score_3000
    return {
        "claim_draw_shortcuts": 0,
        "all_forensic_pgn_audits_passed": True,
        "per_anchor": [
            {
                "forensic_pgn_audit": {
                    "illegal_moves": 0,
                    "forced_twofold_draws": 0,
                    "forced_hm99_draws": 0,
                }
            },
            {
                "forensic_pgn_audit": {
                    "illegal_moves": 0,
                    "forced_twofold_draws": 0,
                    "forced_hm99_draws": 0,
                }
            },
        ],
        "bradley_terry": {
            "elo": elo,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "std_error": se,
            "total_games": 20,
            "total_score": total_score,
            "score_rate": total_score / 20.0,
            "per_opponent": {
                "sf_uci_2800": {"anchor_elo": 2800.0, "games": 10, "score": score_2800},
                "sf_uci_3000": {"anchor_elo": 3000.0, "games": 10, "score": score_3000},
            },
        },
    }


def _mock_loopmup_ladder_payload(
    *,
    preset: str,
    games_per_loop: int,
    r8_elo: float,
    r8_se: float,
    r8_score: float,
    r32_elo: float,
    r32_se: float,
    r32_score: float,
    paired_p: float,
    anchor_elo: float,
) -> dict:
    def _loop_block(elo: float, se: float, score: float) -> dict:
        return {
            "total_games": games_per_loop,
            "wins": int(score),
            "draws": 0,
            "losses": games_per_loop - int(score),
            "score": score,
            "score_rate": score / games_per_loop,
            "all_forensic_pgn_audits_passed": True,
            "per_anchor": [
                {
                    "forensic_pgn_audit": {
                        "illegal_moves": 0,
                        "forced_twofold_draws": 0,
                        "forced_hm99_draws": 0,
                    }
                }
            ],
            "bradley_terry": {
                "elo": elo,
                "ci_low": elo - 1.96 * se,
                "ci_high": elo + 1.96 * se,
                "std_error": se,
                "total_games": games_per_loop,
                "total_score": score,
                "score_rate": score / games_per_loop,
                "per_opponent": {
                    f"sf_uci_{int(anchor_elo)}": {
                        "anchor_elo": anchor_elo,
                        "games": games_per_loop,
                        "score": score,
                        "score_rate": score / games_per_loop,
                    }
                },
            },
        }

    return {
        "model_preset": preset,
        "model_loop_regime": "loop_mup",
        "claim_draw_shortcuts": 0,
        "total_games_all_loops": 2 * games_per_loop,
        "all_forensic_pgn_audits_passed": True,
        "paired_r32_vs_r8": {"paired_permutation_p_two_sided": paired_p},
        "by_loops": {
            "r8": _loop_block(r8_elo, r8_se, r8_score),
            "r32": _loop_block(r32_elo, r32_se, r32_score),
        },
    }


def test_analyze_mcts2048_pooled_40g_with_custom_points() -> None:
    c1 = _mock_mcts2048_payload(3058.86, 2975.85, 3187.92, 55.99, 8.0, 6.0)
    c2 = _mock_mcts2048_payload(3016.34, 2918.87, 3105.32, 50.41, 7.0, 6.0)
    res = analyze_mcts2048_pooled_40g(
        mcts2048_c1=c1,
        mcts2048_c2=c2,
        prior_1m_points=[(1, 2000.0), (1024, 2900.0)],
    )
    assert res["chunks_above_3000_elo"] == 2
    assert res["both_chunks_above_3000_elo"] is True
    assert res["pooled_40g"]["total_games"] == 40
    assert res["pooled_40g"]["total_score"] == 27.0
    assert abs(res["pooled_40g"]["elo"] - 3037.21) < 0.05
    assert res["six_point_mcts_scaling_law"]["n_points"] == 3
    assert res["new_strict_fide_games"] == 20


def test_analyze_scaled_loopmup_1m_and_50m_live_records_and_stability() -> None:
    m1 = _mock_loopmup_ladder_payload(
        preset="loop_1m",
        games_per_loop=120,
        r8_elo=2031.23,
        r8_se=42.85,
        r8_score=76.0,
        r32_elo=1968.93,
        r32_se=31.25,
        r32_score=68.5,
        paired_p=0.2711,
        anchor_elo=2000.0,
    )
    m50 = _mock_loopmup_ladder_payload(
        preset="loop_50m",
        games_per_loop=80,
        r8_elo=2204.19,
        r8_se=37.20,
        r8_score=17.5,
        r32_elo=2179.88,
        r32_se=36.08,
        r32_score=16.0,
        paired_p=0.7458,
        anchor_elo=2400.0,
    )
    res = analyze_scaled_loopmup_1m_and_50m_live(
        loopmup_1m_summary=m1,
        loopmup_50m_summary=m50,
    )
    assert res["new_strict_fide_games"] == 400
    assert res["sub1m_n1_record"]["breaks_prior_sub1m_n1_record"] is True
    assert abs(res["sub1m_n1_record"]["delta_elo"] - 6.18) < 1e-6
    assert res["confirms_50m_4x_fixed_point_stability"] is True
    assert res["confirms_1m_4x_fixed_point_stability"] is True
    assert abs(res["loop_1m_mup_scaled"]["wald_r32_vs_r8"]["delta_elo"] - (-62.30)) < 1e-6
    assert abs(res["loop_50m_mup_scaled"]["wald_r32_vs_r8"]["delta_elo"] - (-24.31)) < 1e-6
    assert res["loop_50m_mup_scaled"]["wald_r32_vs_r8"]["z_stat"] == -0.47


def test_run_interp52_analysis_end_to_end(tmp_path: Path) -> None:
    p_c1 = tmp_path / "mcts2048_c1.json"
    p_c2 = tmp_path / "mcts2048_c2.json"
    p_1m = tmp_path / "loopmup_1m.json"
    p_50m = tmp_path / "loopmup_50m.json"

    p_c1.write_text(json.dumps(_mock_mcts2048_payload(3058.86, 2975.85, 3187.92, 55.99, 8.0, 6.0)))
    p_c2.write_text(json.dumps(_mock_mcts2048_payload(3016.34, 2918.87, 3105.32, 50.41, 7.0, 6.0)))
    p_1m.write_text(
        json.dumps(
            _mock_loopmup_ladder_payload(
                preset="loop_1m",
                games_per_loop=120,
                r8_elo=2031.23,
                r8_se=42.85,
                r8_score=76.0,
                r32_elo=1968.93,
                r32_se=31.25,
                r32_score=68.5,
                paired_p=0.2711,
                anchor_elo=2000.0,
            )
        )
    )
    p_50m.write_text(
        json.dumps(
            _mock_loopmup_ladder_payload(
                preset="loop_50m",
                games_per_loop=80,
                r8_elo=2204.19,
                r8_se=37.20,
                r8_score=17.5,
                r32_elo=2179.88,
                r32_se=36.08,
                r32_score=16.0,
                paired_p=0.7458,
                anchor_elo=2400.0,
            )
        )
    )

    summary = run_interp52_analysis(
        mcts2048_c1_path=p_c1,
        mcts2048_c2_path=p_c2,
        loopmup_1m_path=p_1m,
        loopmup_50m_path=p_50m,
    )

    assert summary["study_id"] == "INTERP_52"
    assert summary["phase"] == "Phase 32"
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []

    led = summary["ledger"]
    assert led["prior_cumulative_strict_fide_games"] == CUMULATIVE_FIDE_GAMES_PRIOR_INTERP51
    assert led["new_strict_fide_games"] == 420
    assert led["cumulative_strict_fide_games"] == 13_054
    assert led["all_forensic_pgn_audits_passed"] is True
    assert led["illegal_moves"] == 0
    assert led["claim_draw_violations"] == 0

    part_a = summary["part_a_mcts2048_pooled_40g"]
    assert part_a["both_chunks_above_3000_elo"] is True
    assert part_a["pooled_40g"]["elo"] == 3037.21
    assert part_a["pooled_40g"]["total_games"] == 40
    assert part_a["pooled_40g"]["total_score"] == 27.0
    assert part_a["six_point_mcts_scaling_law"]["r_squared"] > 0.98

    part_b = summary["part_b_scaled_loopmup_1m_and_50m_live"]
    assert part_b["sub1m_n1_record"]["breaks_prior_sub1m_n1_record"] is True
    assert part_b["confirms_50m_4x_fixed_point_stability"] is True

    md = build_interp52_markdown_report(summary)
    assert "3037.21" in md
    assert "13,054" in md
    assert "2031.23" in md
    assert "2204.19" in md
    assert "2179.88" in md
