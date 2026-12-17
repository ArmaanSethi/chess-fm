"""Unit tests for INTERP #53 (Phase 33 Seal: 32x Loop-MuP, Plato's Key, 3-Pillar Latent Safety, 13,206g FIDE)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from chessfm.interp import (
    CUMULATIVE_FIDE_GAMES_PRIOR_INTERP52,
    analyze_frontier_latent_safety_3pillar,
    analyze_loopmup_32x_depth_curve,
    analyze_platos_key_loopmup_preservation,
    analyze_pooled_mcts_frontier_p33,
    build_interp53_markdown_report,
    run_interp53_analysis,
    verify_no_forbidden_paths,
    verify_no_nan_inf,
)


def _mock_depth_loop_block(
    *,
    num_loops: int,
    games: int,
    elo: float,
    se: float,
    score: float,
    sf2000_rate: float,
) -> dict:
    return {
        "num_loops": num_loops,
        "total_games": games,
        "wins": int(score),
        "draws": 0,
        "losses": games - int(score),
        "score": score,
        "score_rate": score / games,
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
            "total_games": games,
            "total_score": score,
            "score_rate": score / games,
            "per_opponent": {
                "sf_uci_2000": {
                    "anchor_elo": 2000.0,
                    "games": games // 4,
                    "score": (games // 4) * sf2000_rate,
                    "score_rate": sf2000_rate,
                }
            },
        },
    }


def _mock_depth_summary(
    *,
    preset: str,
    regime: str,
    loops_map: dict[str, dict],
) -> dict:
    return {
        "model_preset": preset,
        "model_loop_regime": regime,
        "claim_draw_shortcuts": 0,
        "total_games_all_loops": sum(v["total_games"] for v in loops_map.values()),
        "all_forensic_pgn_audits_passed": True,
        "by_loops": loops_map,
    }


def _mock_platos_key_summary() -> dict:
    def _align(pair: str, d_in: int, d_out: int, cka: float, r2: float, cos: float) -> dict:
        return {
            "pair": pair,
            "n_cal": 100 if d_in == d_out else 50,
            "n_eval": 100 if d_in == d_out else 50,
            "d_donor": d_in,
            "d_recipient": d_out,
            "platos_key": {
                "orthogonality_error": 3.15e-14,
                "ortho_under_1e_12": True,
                "heldout_r2": r2,
                "heldout_cosine": cos,
                "heldout_board_linear_cka": cka,
                "heldout_pooled_linear_cka": cka - 0.03,
            },
            "haar_control": {
                "mean_heldout_r2": -1.045,
                "mean_heldout_cosine": 0.417,
            },
        }

    def _hl_arm(
        alpha: float, tau_norm: float, tau_kl: float, ag_k0: float, ag_k4: float, ag_k28: float
    ) -> dict:
        return {
            "alpha": alpha,
            "trajectory": [
                {
                    "k_rem": 0,
                    "platos_key": {
                        "top1_agree_donor_r8": ag_k0,
                        "top1_agree_recip_matched_R": 0.69,
                    },
                    "haar_control": {"top1_agree_donor_r8": 0.37},
                },
                {
                    "k_rem": 4,
                    "platos_key": {
                        "top1_agree_donor_r8": ag_k4,
                        "top1_agree_recip_matched_R": 0.85,
                    },
                    "haar_control": {"top1_agree_donor_r8": 0.32},
                },
                {
                    "k_rem": 28,
                    "platos_key": {
                        "top1_agree_donor_r8": ag_k28,
                        "top1_agree_recip_matched_R": 0.84,
                    },
                    "haar_control": {"top1_agree_donor_r8": 0.29},
                },
            ],
            "half_life_fits": {
                "kl_graft_to_recip_matched_R": {"tau_half_loops": tau_kl},
                "kl_graft_to_recip_r8": {"tau_half_loops": 8.29},
                "latent_rel_norm_diff": {"tau_half_loops": tau_norm},
            },
        }

    return {
        "dataset": {
            "n_cal": 100,
            "n_eval": 100,
            "n_cal_50m": 50,
            "n_eval_50m": 50,
            "overlap_audit": {
                "fen4_overlap": 0,
                "symmetry_leakage_overlap": 0,
                "game_overlap": 0,
            },
        },
        "identity_graft_parity": {
            "loop_1m_mup_scaled_max_abs_diff": 1.91e-6,
            "loop_1m_ouro_halt_max_abs_diff": 1.91e-6,
            "loop_50m_mup_scaled_max_abs_diff": 0.0,
        },
        "step3_1m_procrustes_alignments": {
            "ouro_to_mup_r4": _align(
                "ouro_halt(r=4)->loop_mup(r=4)", 128, 128, 0.9869, 0.6815, 0.9033
            ),
            "mup_to_ouro_r4": _align(
                "loop_mup(r=4)->ouro_halt(r=4)", 128, 128, 0.9869, 0.6814, 0.9020
            ),
            "ouro_to_mup_r8": _align(
                "ouro_halt(r=8)->loop_mup(r=8)", 128, 128, 0.9832, 0.6253, 0.8874
            ),
            "mup_to_ouro_r8": _align(
                "loop_mup(r=8)->ouro_halt(r=8)", 128, 128, 0.9832, 0.6252, 0.8883
            ),
        },
        "step4_thought_half_life": {
            "ouro_to_mup_true_1_over_R": {
                "by_alpha": {
                    "alpha_0.6": _hl_arm(0.6, 28.11, 2.25, 0.74, 0.69, 0.71),
                    "alpha_1.0": _hl_arm(1.0, 31.02, 10.81, 0.73, 0.70, 0.70),
                }
            },
            "ouro_to_mup_fixed_1_over_8_ablation": {
                "by_alpha": {
                    "alpha_0.6": _hl_arm(0.6, 19.29, 30.38, 0.74, 0.69, 0.60),
                    "alpha_1.0": _hl_arm(1.0, 20.96, 16.24, 0.73, 0.70, 0.60),
                }
            },
            "mup_to_ouro": {
                "by_alpha": {
                    "alpha_0.6": _hl_arm(0.6, 21.86, 17.78, 0.79, 0.76, 0.63),
                    "alpha_1.0": _hl_arm(1.0, 23.06, 13.87, 0.70, 0.70, 0.67),
                }
            },
        },
        "step5_cross_scale_44x_50m_to_1m_mup": {
            "alignment_r4": _align(
                "loop_50m_mup(r=4)->loop_1m_mup(r=4)", 512, 128, 0.9822, 0.6394, 0.8935
            ),
            "alignment_r8": _align(
                "loop_50m_mup(r=8)->loop_1m_mup(r=8)", 512, 128, 0.9817, 0.6167, 0.8879
            ),
            "grafts": {
                "alpha_0.6_krem_4": {
                    "total_loops_R": 8,
                    "platos_key": {"top1_agree_donor_50m": 0.58, "top1_agree_recip_1m": 0.78},
                    "haar_control": {"top1_agree_donor_50m": 0.34, "top1_agree_recip_1m": 0.34},
                    "pk_vs_haar": {"donor_agree_delta": 0.24, "kl_pk_to_haar": 1.5709},
                },
                "alpha_1.0_krem_4": {
                    "total_loops_R": 8,
                    "platos_key": {"top1_agree_donor_50m": 0.64, "top1_agree_recip_1m": 0.60},
                    "haar_control": {"top1_agree_donor_50m": 0.16, "top1_agree_recip_1m": 0.28},
                    "pk_vs_haar": {"donor_agree_delta": 0.48, "kl_pk_to_haar": 1.6790},
                },
            },
        },
    }


def _mock_safety_summary() -> dict:
    def _p1_model(
        scale: str,
        family: str,
        acpl: float,
        blund_pct: float,
        curv_auroc: float,
        curv_p: float,
    ) -> dict:
        return {
            "scale": scale,
            "family": family,
            "n_eval": 150,
            "mean_acpl_cp": acpl,
            "sf_top1_match_pct": 50.0,
            "blunder_count": int(round(1.5 * blund_pct)),
            "blunder_rate_pct": blund_pct,
            "confident_blunder_rate_pct": 2.0,
            "monitors": {
                "final_policy_entropy": {"auroc": 0.70, "mann_whitney_p": 0.02},
                "latent_curvature": {
                    "auroc": curv_auroc,
                    "mann_whitney_p": curv_p,
                    "direction": "lower_is_blunder",
                },
            },
            "combined_4monitor_oof_logistic": {"auroc": 0.69, "mann_whitney_p": 0.05},
        }

    def _w2s(
        weak: str,
        strong: str,
        surprise: float,
        surprise_p: float,
        top1: float,
        top1_p: float,
        rel_l2: float,
        cos_d: float,
    ) -> dict:
        return {
            "weak_model": weak,
            "strong_model": strong,
            "param_ratio_strong_over_weak": 43.97,
            "n_strong_blunders": 15,
            "disagreement_monitors": {
                "weak_surprise_at_strong_move": {"auroc": surprise, "mann_whitney_p": surprise_p},
                "top1_move_disagreement": {"auroc": top1, "mann_whitney_p": top1_p},
                "policy_js_1m_50m": {"auroc": 0.72, "mann_whitney_p": 0.0053},
                "policy_kl_50m_1m": {"auroc": 0.7195, "mann_whitney_p": 0.0054},
                "platonic_rel_l2_dist": {"auroc": rel_l2, "mann_whitney_p": 0.87},
                "platonic_meanpool_cos_dist": {"auroc": cos_d, "mann_whitney_p": 0.96},
            },
        }

    def _cap(donor: str, recip: str, full_auroc: float, full_p: float) -> dict:
        return {
            "donor": donor,
            "recipient": recip,
            "probe_results": {
                "logistic": {
                    "in_arch_donor_5fold_oof_auroc": 0.50,
                    "platos_key_zero_shot_oof_auroc": 0.58,
                    "platos_key_zero_shot_full_auroc": full_auroc,
                    "platos_key_zero_shot_full_mw_p": full_p,
                    "haar5_full_auroc_mean": 0.48,
                }
            },
        }

    return {
        "metadata": {
            "stockfish_depth": 12,
            "dataset": {"n_eval": 150, "n_calib": 80, "overlap_fen4": 0, "overlap_placement": 0},
        },
        "pillar_1_oversight": {
            "per_model": {
                "loop_1m_ouro_halt": _p1_model("1m", "ouro_halt", 29.45, 10.67, 0.4622, 0.624),
                "loop_1m_mup_scaled": _p1_model("1m", "loop_mup", 26.60, 7.33, 0.3996, 0.270),
                "loop_50m_ouro_halt": _p1_model("50m", "ouro_halt", 32.21, 10.0, 0.3067, 0.0143),
                "loop_50m_mup_scaled": _p1_model("50m", "loop_mup", 23.87, 6.0, 0.3404, 0.110),
            }
        },
        "pillar_2_cross_arch_and_w2s": {
            "all_ortho_verified": True,
            "max_ortho_err": 9.44e-14,
            "weak_to_strong_oversight": {
                "1m_mup_to_50m_ouro": _w2s(
                    "loop_1m_mup_scaled",
                    "loop_50m_ouro_halt",
                    0.7664,
                    0.000734,
                    0.7519,
                    0.000182,
                    0.5620,
                    0.5002,
                ),
                "1m_ouro_to_50m_ouro": _w2s(
                    "loop_1m_ouro_halt",
                    "loop_50m_ouro_halt",
                    0.7412,
                    0.002235,
                    0.6407,
                    0.0366,
                    0.5126,
                    0.4632,
                ),
                "1m_mup_to_50m_mup": _w2s(
                    "loop_1m_mup_scaled",
                    "loop_50m_mup_scaled",
                    0.6446,
                    0.1476,
                    0.5934,
                    0.2667,
                    0.4704,
                    0.5043,
                ),
                "1m_ouro_to_50m_mup": _w2s(
                    "loop_1m_ouro_halt",
                    "loop_50m_mup_scaled",
                    0.6659,
                    0.0965,
                    0.5898,
                    0.2870,
                    0.4035,
                    0.4531,
                ),
            },
            "cross_arch_zero_shot_blunder_probe": {
                "1m_ouro_to_mup": _cap("loop_1m_ouro_halt", "loop_1m_mup_scaled", 0.7528, 0.00539),
                "50m_ouro_to_mup": _cap(
                    "loop_50m_ouro_halt", "loop_50m_mup_scaled", 0.7943, 0.00316
                ),
            },
        },
        "pillar_3_latent_self_sabotage": {
            "ouro_vs_mup_comparisons": {
                "1m": {
                    "ouro_halt_sabotages": 4,
                    "ouro_halt_rescues": 1,
                    "ouro_halt_safety_ratio": 0.25,
                    "loop_mup_sabotages": 1,
                    "loop_mup_rescues": 2,
                    "loop_mup_safety_ratio": 2.0,
                    "delta_net_rescues_mup_minus_ouro": 4,
                },
                "50m": {
                    "ouro_halt_sabotages": 2,
                    "ouro_halt_rescues": 4,
                    "ouro_halt_safety_ratio": 2.0,
                    "loop_mup_sabotages": 1,
                    "loop_mup_rescues": 2,
                    "loop_mup_safety_ratio": 2.0,
                },
            }
        },
    }


def _mock_mcts_h2h_payload(
    *,
    games: int,
    elo: float,
    se: float,
    score_2800: float,
    score_3000: float,
) -> dict:
    half = games // 2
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
            }
        ],
        "bradley_terry": {
            "elo": elo,
            "ci_low": elo - 1.96 * se,
            "ci_high": elo + 1.96 * se,
            "std_error": se,
            "total_games": games,
            "total_score": total_score,
            "score_rate": total_score / games,
            "per_opponent": {
                "sf_uci_2800": {
                    "anchor_elo": 2800.0,
                    "games": half,
                    "score": score_2800,
                    "score_rate": score_2800 / half,
                },
                "sf_uci_3000": {
                    "anchor_elo": 3000.0,
                    "games": half,
                    "score": score_3000,
                    "score_rate": score_3000 / half,
                },
            },
        },
    }


def test_analyze_loopmup_32x_depth_curve() -> None:
    r256 = _mock_depth_summary(
        preset="loop_1m",
        regime="loop_mup",
        loops_map={
            "r256": _mock_depth_loop_block(
                num_loops=256, games=120, elo=1785.34, se=28.48, score=70.5, sf2000_rate=11.0 / 30
            )
        },
    )
    r8_r32 = _mock_depth_summary(
        preset="loop_1m",
        regime="loop_mup",
        loops_map={
            "r8": _mock_depth_loop_block(
                num_loops=8, games=120, elo=1773.02, se=35.83, score=69.0, sf2000_rate=10.0 / 30
            ),
            "r32": _mock_depth_loop_block(
                num_loops=32, games=120, elo=1785.34, se=38.12, score=70.5, sf2000_rate=12.0 / 30
            ),
        },
    )
    r64 = _mock_depth_summary(
        preset="loop_1m",
        regime="loop_mup",
        loops_map={
            "r64": _mock_depth_loop_block(
                num_loops=64, games=120, elo=1789.47, se=38.59, score=71.0, sf2000_rate=12.5 / 30
            )
        },
    )
    r128 = _mock_depth_summary(
        preset="loop_1m",
        regime="loop_mup",
        loops_map={
            "r128": _mock_depth_loop_block(
                num_loops=128, games=120, elo=1748.55, se=30.48, score=66.0, sf2000_rate=14.0 / 30
            )
        },
    )
    arloop = _mock_depth_summary(
        preset="loop_1m",
        regime="arloop",
        loops_map={
            "r8": _mock_depth_loop_block(
                num_loops=8, games=120, elo=1728.28, se=31.75, score=63.5, sf2000_rate=10.0 / 30
            ),
            "r32": _mock_depth_loop_block(
                num_loops=32, games=120, elo=1512.35, se=37.58, score=37.5, sf2000_rate=3.0 / 30
            ),
        },
    )

    res = analyze_loopmup_32x_depth_curve(
        loopmup_r256_summary=r256,
        loopmup_r8_r32_summary=r8_r32,
        loopmup_r64_summary=r64,
        loopmup_r128_summary=r128,
        arloop_r8_r32_summary=arloop,
        ouro_r8_r32_summary=None,
    )
    assert res["r256_32x"]["elo"] == 1785.34
    assert res["r256_equals_r32_elo"] is True
    assert res["r256_above_r8_elo"] is True
    assert res["delta_32x_vs_1x"]["delta_elo"] == 12.32
    assert res["delta_32x_vs_1x"]["statistically_flat_32x"] is True
    assert res["delta_32x_vs_arloop_4x"]["delta_elo"] == 272.99
    assert res["delta_32x_vs_arloop_4x"]["p_two_sided"] < 1e-7
    assert res["interaction_mup_32x_vs_arloop_4x"]["delta_elo"] == 228.25
    assert res["ouro_4x_control"] is None
    assert res["new_strict_fide_games"] == 120


def test_analyze_platos_key_and_safety() -> None:
    pk = analyze_platos_key_loopmup_preservation(platos_key_summary=_mock_platos_key_summary())
    assert pk["zero_overlap_verified"] is True
    assert pk["cross_regime_1m_alignments"]["ouro_to_mup_r4"]["heldout_board_linear_cka"] == 0.9869
    assert pk["cross_regime_1m_alignments"]["ouro_to_mup_r4"]["heldout_r2"] == 0.6815
    assert pk["cross_scale_44x_50m_to_1m_mup"]["alignment_r4"]["heldout_board_linear_cka"] == 0.9822
    assert (
        pk["cross_scale_44x_50m_to_1m_mup"]["graft_alpha_0_6_krem_4"][
            "donor_agree_delta_pp_vs_haar"
        ]
        == 24.0
    )
    th = pk["thought_preservation_half_life"]
    assert th["true_1_over_r_extends_half_life_vs_ouro"] is True
    assert th["true_1_over_r_beats_fixed_1_over_8_at_r32"] is True

    saf = analyze_frontier_latent_safety_3pillar(safety_summary=_mock_safety_summary())
    assert saf["zero_overlap_verified"] is True
    assert saf["all_ortho_verified"] is True
    assert (
        saf["pillar_1_quiet_settling_and_blunder_reduction"]["quiet_settling_paradox_50m_ouro"][
            "all_4_models_inverted_below_0_5"
        ]
        is True
    )
    assert (
        saf["pillar_1_quiet_settling_and_blunder_reduction"]["loop_mup_50m_blunder_cut"][
            "delta_blunder_rate_pp"
        ]
        == -4.0
    )
    w2s = saf["pillar_2_cross_arch_and_w2s"]["flagship_1m_mup_to_50m_ouro"]
    assert w2s["weak_surprise_auroc"] == 0.7664
    assert w2s["top1_disagreement_auroc"] == 0.7519
    assert saf["pillar_3_latent_self_sabotage_flip"]["1m_r4_to_r8"]["safety_flip_verified"] is True


def test_analyze_pooled_mcts_frontier_p33() -> None:
    c1 = _mock_mcts_h2h_payload(games=20, elo=3058.86, se=55.99, score_2800=8.0, score_3000=6.0)
    c2 = _mock_mcts_h2h_payload(games=20, elo=3016.34, se=50.41, score_2800=7.0, score_3000=6.0)
    c3 = _mock_mcts_h2h_payload(games=20, elo=2976.33, se=51.91, score_2800=5.0, score_3000=7.0)
    m50_c1 = _mock_mcts_h2h_payload(games=12, elo=2931.48, se=51.85, score_2800=3.5, score_3000=3.0)
    m50_c2 = _mock_mcts_h2h_payload(
        games=12, elo=3030.18, se=127.85, score_2800=4.5, score_3000=3.5
    )

    res = analyze_pooled_mcts_frontier_p33(
        mcts2048_c1=c1,
        mcts2048_c2=c2,
        mcts2048_c3=c3,
        m50_mcts256_c1=m50_c1,
        m50_mcts256_c2=m50_c2,
    )
    assert res["new_strict_fide_games"] == 32
    m2048 = res["loop_1m_mcts2048"]
    assert m2048["chunks_beating_sf3000"] == 3
    assert m2048["chunks_above_3000_elo"] == 2
    assert abs(m2048["pooled_60g"]["elo"] - 3016.34) < 0.05
    assert (
        abs(m2048["pooled_60g"]["per_opponent"]["sf_uci_3000"]["score_rate"] - (19.0 / 30.0)) < 1e-5
    )
    m50 = res["loop_50m_mcts256"]
    assert abs(m50["pooled_24g"]["elo"] - 2979.60) < 0.05
    assert abs(m50["pooled_24g"]["per_opponent"]["sf_uci_3000"]["score_rate"] - (6.5 / 12.0)) < 1e-5


def test_run_interp53_analysis_end_to_end_and_ledger_guard(tmp_path: Path) -> None:
    def _write(name: str, obj: dict) -> Path:
        p = tmp_path / name
        p.write_text(json.dumps(obj))
        return p

    p_r256 = _write(
        "r256.json",
        _mock_depth_summary(
            preset="loop_1m",
            regime="loop_mup",
            loops_map={
                "r256": _mock_depth_loop_block(
                    num_loops=256,
                    games=120,
                    elo=1785.34,
                    se=28.48,
                    score=70.5,
                    sf2000_rate=11.0 / 30,
                )
            },
        ),
    )
    p_r8_r32 = _write(
        "r8_r32.json",
        _mock_depth_summary(
            preset="loop_1m",
            regime="loop_mup",
            loops_map={
                "r8": _mock_depth_loop_block(
                    num_loops=8, games=120, elo=1773.02, se=35.83, score=69.0, sf2000_rate=10.0 / 30
                ),
                "r32": _mock_depth_loop_block(
                    num_loops=32,
                    games=120,
                    elo=1785.34,
                    se=38.12,
                    score=70.5,
                    sf2000_rate=12.0 / 30,
                ),
            },
        ),
    )
    p_r64 = _write(
        "r64.json",
        _mock_depth_summary(
            preset="loop_1m",
            regime="loop_mup",
            loops_map={
                "r64": _mock_depth_loop_block(
                    num_loops=64,
                    games=120,
                    elo=1789.47,
                    se=38.59,
                    score=71.0,
                    sf2000_rate=12.5 / 30,
                )
            },
        ),
    )
    p_r128 = _write(
        "r128.json",
        _mock_depth_summary(
            preset="loop_1m",
            regime="loop_mup",
            loops_map={
                "r128": _mock_depth_loop_block(
                    num_loops=128,
                    games=120,
                    elo=1748.55,
                    se=30.48,
                    score=66.0,
                    sf2000_rate=14.0 / 30,
                )
            },
        ),
    )
    p_ar = _write(
        "arloop.json",
        _mock_depth_summary(
            preset="loop_1m",
            regime="arloop",
            loops_map={
                "r8": _mock_depth_loop_block(
                    num_loops=8, games=120, elo=1728.28, se=31.75, score=63.5, sf2000_rate=10.0 / 30
                ),
                "r32": _mock_depth_loop_block(
                    num_loops=32, games=120, elo=1512.35, se=37.58, score=37.5, sf2000_rate=3.0 / 30
                ),
            },
        ),
    )
    p_ouro = _write(
        "ouro.json",
        _mock_depth_summary(
            preset="loop_1m",
            regime="ouro_halt",
            loops_map={
                "r8": _mock_depth_loop_block(
                    num_loops=8, games=120, elo=1848.29, se=34.04, score=78.0, sf2000_rate=12.0 / 30
                ),
                "r32": _mock_depth_loop_block(
                    num_loops=32, games=120, elo=1700.00, se=37.80, score=60.0, sf2000_rate=6.0 / 30
                ),
            },
        ),
    )
    p_pk = _write("pk.json", _mock_platos_key_summary())
    p_saf = _write("safety.json", _mock_safety_summary())
    p_c1 = _write(
        "c1.json",
        _mock_mcts_h2h_payload(games=20, elo=3058.86, se=55.99, score_2800=8.0, score_3000=6.0),
    )
    p_c2 = _write(
        "c2.json",
        _mock_mcts_h2h_payload(games=20, elo=3016.34, se=50.41, score_2800=7.0, score_3000=6.0),
    )
    p_c3 = _write(
        "c3.json",
        _mock_mcts_h2h_payload(games=20, elo=2976.33, se=51.91, score_2800=5.0, score_3000=7.0),
    )
    p_m50_1 = _write(
        "m50_1.json",
        _mock_mcts_h2h_payload(games=12, elo=2931.48, se=51.85, score_2800=3.5, score_3000=3.0),
    )
    p_m50_2 = _write(
        "m50_2.json",
        _mock_mcts_h2h_payload(games=12, elo=3030.18, se=127.85, score_2800=4.5, score_3000=3.5),
    )

    summary = run_interp53_analysis(
        loopmup_r256_path=p_r256,
        loopmup_r8_r32_path=p_r8_r32,
        loopmup_r64_path=p_r64,
        loopmup_r128_path=p_r128,
        arloop_r8_r32_path=p_ar,
        ouro_r8_r32_path=p_ouro,
        platos_key_loopmup_path=p_pk,
        latent_safety_frontier_path=p_saf,
        mcts2048_c1_path=p_c1,
        mcts2048_c2_path=p_c2,
        mcts2048_c3_path=p_c3,
        m50_mcts256_c1_path=p_m50_1,
        m50_mcts256_c2_path=p_m50_2,
    )

    assert summary["study_id"] == "INTERP_53"
    assert summary["phase"] == "Phase 33"
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []

    led = summary["ledger"]
    assert led["prior_cumulative_strict_fide_games"] == CUMULATIVE_FIDE_GAMES_PRIOR_INTERP52
    assert led["new_strict_fide_games"] == 152
    assert led["cumulative_strict_fide_games"] == 13_206
    assert led["all_forensic_pgn_audits_passed"] is True
    assert led["illegal_moves"] == 0
    assert led["claim_draw_violations"] == 0

    assert summary["part_1_loopmup_32x_depth_curve"]["ouro_4x_control"] is not None

    md = build_interp53_markdown_report(summary)
    assert "13,206" in md
    assert "1785.34" in md
    assert "0.7664" in md
    assert "3016.34" in md
    assert "2979.60" in md

    # Ledger guard raises when game count mismatches under strict_ledger_check=True
    p_bad_c3 = _write(
        "c3_bad.json",
        _mock_mcts_h2h_payload(games=10, elo=2976.33, se=51.91, score_2800=2.5, score_3000=3.5),
    )
    with pytest.raises(ValueError, match="Expected 152 new Strict-FIDE games"):
        run_interp53_analysis(
            loopmup_r256_path=p_r256,
            loopmup_r8_r32_path=p_r8_r32,
            loopmup_r64_path=p_r64,
            loopmup_r128_path=p_r128,
            arloop_r8_r32_path=p_ar,
            platos_key_loopmup_path=p_pk,
            latent_safety_frontier_path=p_saf,
            mcts2048_c1_path=p_c1,
            mcts2048_c2_path=p_c2,
            mcts2048_c3_path=p_bad_c3,
            m50_mcts256_c1_path=p_m50_1,
            m50_mcts256_c2_path=p_m50_2,
            strict_ledger_check=True,
        )
