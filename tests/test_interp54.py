"""Unit tests for INTERP #54 (Phase 34 Seal: Universal Safety SAE & Zero-Shot Safety Steering)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from chessfm.interp import (
    analyze_cross_arch_safety_steering,
    analyze_universal_safety_sae_transfer,
    build_interp54_markdown_report,
    run_interp54_analysis,
    verify_no_forbidden_paths,
    verify_no_nan_inf,
)


def _mock_steering_arm(
    *,
    beta: float,
    acpl: float,
    blunder_pct: float,
    net_rescues: int = 0,
    flip_pct: float = 0.0,
    wilcoxon_p_base: float = 1.0,
    ctrl_acpl: float = 24.0,
    ctrl_blunder_pct: float = 6.0,
    wilcoxon_p_ctrl: float = 0.5,
) -> dict:
    blunder_count = int(round(1.5 * blunder_pct))
    base: dict = {
        "beta": beta,
        "acpl_cp": acpl,
        "median_cpl_cp": 0.0,
        "sf_top1_match_pct": 50.0,
        "blunder_count": blunder_count,
        "blunder_rate_pct": blunder_pct,
        "blunder_150_rate_pct": 4.0,
        "delta_acpl_vs_unsteered": acpl - (32.2133 if acpl > 28 else 23.8667),
        "delta_blunder_rate_pct_vs_unsteered": blunder_pct - (10.0 if acpl > 28 else 6.0),
        "blunder_rescues": max(net_rescues, 0),
        "new_blunders": max(-net_rescues, 0),
        "net_rescues": net_rescues,
        "move_flip_rate_pct": flip_pct,
        "mean_policy_kl_steered_vs_base": 0.01 if abs(beta) > 1e-15 else 0.0,
        "mean_policy_kl_base_vs_steered": 0.01 if abs(beta) > 1e-15 else 0.0,
    }
    if abs(beta) > 1e-15:
        base.update(
            {
                "mcnemar_vs_unsteered_p": 1.0,
                "wilcoxon_vs_unsteered": {
                    "n_total": 150,
                    "n_nonzero": 11,
                    "w_stat": 21.0,
                    "p_two_sided": wilcoxon_p_base,
                    "method": "exact_enumeration",
                },
                "perm_p_vs_unsteered": wilcoxon_p_base,
                "control_label": "haar5" if acpl < 28 else "rand5",
                "control_5seed_acpl_mean": ctrl_acpl,
                "control_5seed_acpl_std": 1.0,
                "control_5seed_blunder_rate_pct_mean": ctrl_blunder_pct,
                "control_5seed_blunder_rate_pct_std": 0.5,
                "control_5seed_net_rescues_mean": -1.0,
                "control_5seed_policy_kl_mean": 0.01,
                "delta_acpl_vs_control_mean": acpl - ctrl_acpl,
                "delta_blunder_rate_pct_vs_control_mean": blunder_pct - ctrl_blunder_pct,
                "wilcoxon_vs_control": {
                    "n_total": 150,
                    "n_nonzero": 23,
                    "w_stat": 88.0,
                    "p_two_sided": wilcoxon_p_ctrl,
                    "method": "normal_tie_corrected",
                },
                "perm_p_vs_control": wilcoxon_p_ctrl,
            }
        )
    else:
        base["delta_acpl_vs_unsteered"] = 0.0
        base["delta_blunder_rate_pct_vs_unsteered"] = 0.0
    return base


def _mock_phase34_summary(
    *,
    overlap_fen4: int = 0,
    sae_overlap: int = 0,
    ortho_ok: bool = True,
) -> dict:
    ortho_err = 3.13e-14 if ortho_ok else 1e-6

    def _concept_disc(fid: int, auroc: float, mw_p: float, n_pos: int) -> dict:
        return {
            "n_pos": n_pos,
            "n_neg": 150 - n_pos,
            "top_feature_id": fid,
            "best_pooling": "max",
            "top_feature_stats": {
                "auroc": auroc,
                "mann_whitney_p": mw_p,
                "perm_p_two_sided": 0.00025,
                "pos_mean": 2.5,
                "neg_mean": 0.3,
                "pos_fire_rate": 0.9,
                "neg_fire_rate": 0.2,
            },
        }

    def _concept_xfer(
        fid: int,
        native_auc: float,
        plato_auc: float,
        plato_p: float,
        unaligned_auc: float,
        haar_auc: float,
    ) -> dict:
        return {
            "transferred_feature_id": fid,
            "pooling": "max",
            "ouro_native_auroc": native_auc,
            "platos_key": {
                "auroc": plato_auc,
                "mann_whitney_p": plato_p,
                "perm_p_two_sided": min(plato_p * 1.1, 1.0),
                "pos_mean": 1.8,
                "neg_mean": 0.3,
                "pos_fire_rate": 0.85,
                "neg_fire_rate": 0.25,
            },
            "unaligned": {
                "auroc": unaligned_auc,
                "mann_whitney_p": 1.0,
                "perm_p_two_sided": 1.0,
            },
            "haar5_auroc_mean": haar_auc,
            "haar5_auroc_std": 0.06,
            "delta_plato_minus_unaligned": plato_auc - unaligned_auc,
            "delta_plato_minus_haar": plato_auc - haar_auc,
        }

    in_r4 = {
        "0.0": _mock_steering_arm(beta=0.0, acpl=32.2133, blunder_pct=10.0),
        "0.05": _mock_steering_arm(
            beta=0.05, acpl=32.0667, blunder_pct=10.0, flip_pct=1.3333, wilcoxon_p_base=1.0
        ),
        "0.15": _mock_steering_arm(
            beta=0.15,
            acpl=32.96,
            blunder_pct=11.3333,
            net_rescues=-2,
            flip_pct=5.3333,
            wilcoxon_p_base=0.9375,
        ),
        "0.3": _mock_steering_arm(
            beta=0.3,
            acpl=31.0467,
            blunder_pct=10.0,
            flip_pct=16.0,
            wilcoxon_p_base=0.1776,
            ctrl_acpl=32.268,
            wilcoxon_p_ctrl=0.1144,
        ),
        "-0.15": _mock_steering_arm(
            beta=-0.15,
            acpl=33.2333,
            blunder_pct=9.3333,
            net_rescues=1,
            flip_pct=9.3333,
            wilcoxon_p_base=0.3804,
        ),
    }
    in_r8 = {
        "0.0": _mock_steering_arm(beta=0.0, acpl=32.2133, blunder_pct=10.0),
        "0.05": _mock_steering_arm(
            beta=0.05, acpl=32.0, blunder_pct=10.0, flip_pct=1.3333, wilcoxon_p_base=0.5
        ),
        "0.15": _mock_steering_arm(
            beta=0.15,
            acpl=33.9333,
            blunder_pct=11.3333,
            net_rescues=-2,
            flip_pct=4.0,
            wilcoxon_p_base=0.8125,
        ),
        "0.3": _mock_steering_arm(
            beta=0.3,
            acpl=30.0267,
            blunder_pct=10.6667,
            net_rescues=-1,
            flip_pct=12.6667,
            wilcoxon_p_base=0.3575439453125,
            ctrl_acpl=32.9013,
            ctrl_blunder_pct=9.8667,
            wilcoxon_p_ctrl=0.08656470812467466,
        ),
        "-0.15": _mock_steering_arm(
            beta=-0.15,
            acpl=33.4,
            blunder_pct=8.6667,
            net_rescues=2,
            flip_pct=8.6667,
            wilcoxon_p_base=0.2324,
        ),
    }
    cross_r4 = {
        "0.0": _mock_steering_arm(beta=0.0, acpl=23.8667, blunder_pct=6.0),
        "0.05": _mock_steering_arm(
            beta=0.05,
            acpl=23.48,
            blunder_pct=5.3333,
            net_rescues=1,
            flip_pct=2.0,
            wilcoxon_p_base=0.5,
        ),
        "0.15": _mock_steering_arm(
            beta=0.15,
            acpl=23.2,
            blunder_pct=5.3333,
            net_rescues=1,
            flip_pct=2.6667,
            wilcoxon_p_base=0.25,
            ctrl_acpl=25.1307,
            wilcoxon_p_ctrl=0.078125,
        ),
        "0.3": _mock_steering_arm(
            beta=0.3,
            acpl=23.0667,
            blunder_pct=5.3333,
            net_rescues=1,
            flip_pct=9.3333,
            wilcoxon_p_base=0.8501,
            ctrl_acpl=25.9547,
            wilcoxon_p_ctrl=0.9365,
        ),
        "-0.15": _mock_steering_arm(
            beta=-0.15,
            acpl=24.5867,
            blunder_pct=7.3333,
            net_rescues=-2,
            flip_pct=7.3333,
            wilcoxon_p_base=0.625,
        ),
    }
    cross_r8 = {
        "0.0": _mock_steering_arm(beta=0.0, acpl=23.8667, blunder_pct=6.0),
        "0.05": _mock_steering_arm(
            beta=0.05,
            acpl=23.6067,
            blunder_pct=5.3333,
            net_rescues=1,
            flip_pct=0.6667,
            wilcoxon_p_base=1.0,
        ),
        "0.15": _mock_steering_arm(
            beta=0.15,
            acpl=23.2133,
            blunder_pct=5.3333,
            net_rescues=1,
            flip_pct=5.3333,
            wilcoxon_p_base=0.4375,
        ),
        "0.3": _mock_steering_arm(
            beta=0.3,
            acpl=21.9333,
            blunder_pct=4.6667,
            net_rescues=2,
            flip_pct=9.3333,
            wilcoxon_p_base=0.3203125,
            ctrl_acpl=26.0507,
            ctrl_blunder_pct=6.9333,
            wilcoxon_p_ctrl=0.13218525350312618,
        ),
        "-0.15": _mock_steering_arm(
            beta=-0.15,
            acpl=26.7267,
            blunder_pct=7.3333,
            net_rescues=-2,
            flip_pct=2.6667,
            wilcoxon_p_base=0.375,
            ctrl_acpl=25.3213,
            wilcoxon_p_ctrl=0.0830,
        ),
    }

    blunder_xfer = _concept_xfer(384, 0.7080, 0.6324, 0.141763, 0.5, 0.4923)
    blunder_xfer["n_mup_blunders"] = 11
    blunder_xfer["n_ouro_blunders"] = 16
    blunder_xfer["plato_auroc_on_ouro_blunders"] = 0.6623

    return {
        "study": "phase34_sota_safety_steering_sae",
        "metadata": {
            "stockfish_version": "Stockfish 17.1",
            "stockfish_depth": 12,
            "blunder_threshold_cp": 100.0,
            "good_move_threshold_cp": 50.0,
            "sharp_gap_threshold_cp": 150.0,
            "seed": 33,
            "dataset": {
                "source_pgn": "results/phase31_loopmup_1m_r128_16x_sf/all_games.pgn",
                "n_eval": 150,
                "eval_phase_counts": {"middlegame": 75, "endgame": 75},
                "n_calib": 80,
                "calib_phase_counts": {"middlegame": 40, "endgame": 40},
                "overlap_fen4": overlap_fen4,
                "overlap_placement": 0,
            },
        },
        "part_a_safety_steering": {
            "n_calib": 80,
            "n_eval": 150,
            "betas": [0.0, 0.05, 0.15, 0.3, -0.15],
            "taps": ["r4", "r8"],
            "v_safe_calibration": {
                "by_tap": {
                    "r4": {
                        "n_calib": 80,
                        "n_good_lt50cp": 63,
                        "n_blunder_ge100cp": 9,
                        "raw_diff_norm": 7804.72,
                        "calib_blunder_auroc": 0.8545,
                    },
                    "r8": {
                        "n_calib": 80,
                        "n_good_lt50cp": 60,
                        "n_blunder_ge100cp": 10,
                        "raw_diff_norm": 16687.59,
                        "calib_blunder_auroc": 0.9171,
                    },
                },
                "cosine_r4_vs_r8": 0.816,
            },
            "platos_key_50m_ouro_to_mup": {
                "r4": {
                    "method": "platos_key_procrustes_svd",
                    "d_donor": 512,
                    "d_recipient": 512,
                    "scale": 0.235341,
                    "fit_r2": 0.6025,
                    "fit_cosine": 0.8794,
                    "orthogonality_error": 9.23e-14 if ortho_ok else 1e-6,
                    "ortho_verified_le_1e12": ortho_ok,
                    "eval_r2": 0.5151,
                    "eval_cosine": 0.8536,
                    "haar5_eval_r2_mean": -0.6083,
                },
                "r8": {
                    "method": "platos_key_procrustes_svd",
                    "d_donor": 512,
                    "d_recipient": 512,
                    "scale": 0.177975,
                    "fit_r2": 0.5562,
                    "fit_cosine": 0.8623,
                    "orthogonality_error": 9.18e-14 if ortho_ok else 1e-6,
                    "ortho_verified_le_1e12": ortho_ok,
                    "eval_r2": 0.4566,
                    "eval_cosine": 0.8324,
                    "haar5_eval_r2_mean": -0.5683,
                },
            },
            "in_architecture_steering_50m_ouro_halt": {"r4": in_r4, "r8": in_r8},
            "cross_architecture_steering_50m_mup_scaled": {"r4": cross_r4, "r8": cross_r8},
            "honest_verdict": {
                "in_architecture": {
                    "target": "loop_50m_ouro_halt",
                    "verdict": "neutral_or_inconclusive",
                    "best_positive_beta_tap": "r8",
                    "best_positive_beta": "0.3",
                    "best_delta_acpl_cp": -2.1867,
                    "best_delta_blunder_rate_pct": 0.6667,
                    "best_wilcoxon_p_vs_unsteered": 0.3575439453125,
                    "best_wilcoxon_p_vs_control": 0.08656470812467466,
                },
                "cross_architecture": {
                    "target": "loop_50m_mup_scaled",
                    "verdict": "neutral_or_inconclusive",
                    "best_positive_beta_tap": "r8",
                    "best_positive_beta": "0.3",
                    "best_delta_acpl_cp": -1.9333,
                    "best_delta_blunder_rate_pct": -1.3333,
                    "best_wilcoxon_p_vs_unsteered": 0.3203125,
                    "best_wilcoxon_p_vs_control": 0.13218525350312618,
                },
            },
        },
        "part_b_universal_safety_sae": {
            "sae_training_dataset": {
                "n_train": 200,
                "phase_counts": {"middlegame": 100, "endgame": 100},
                "overlap_with_eval_and_calib_fen4": sae_overlap,
                "overlap_with_eval_and_calib_placement": 0,
            },
            "sae_training": {
                "d_in": 128,
                "n_latents": 512,
                "k": 16,
                "epochs": 50,
                "n_train_tokens": 12800,
                "train_r2": 0.8793,
                "train_cosine": 0.9655,
                "train_dead_latent_frac": 0.0,
                "train_l0_mean": 16.0,
            },
            "ouro_halt_eval": {
                "n_eval_boards": 150,
                "n_eval_tokens": 9600,
                "reconstruction": {
                    "r2": 0.8339,
                    "cosine": 0.9528,
                    "mse": 44133.36,
                    "relative_l2": 0.3079,
                },
                "dead_latent_frac": 0.0,
                "l0_mean": 16.0,
            },
            "discovered_monosemantic_features": {
                "in_check": _concept_disc(70, 1.0, 1.58e-15, 14),
                "piece_en_prise": _concept_disc(333, 0.7764, 2.04e-10, 72),
                "sharp_tactical_position": _concept_disc(153, 0.8019, 0.000394, 12),
                "model_blunder": _concept_disc(384, 0.7080, 0.006607, 16),
            },
            "platos_key_1m_mup_to_ouro": {
                "method": "platos_key_procrustes_svd",
                "d_donor": 128,
                "d_recipient": 128,
                "scale": 3.642709,
                "fit_r2": 0.6478,
                "fit_cosine": 0.8955,
                "orthogonality_error": ortho_err,
                "ortho_verified_le_1e12": ortho_ok,
                "eval_state_r2": 0.6183,
                "eval_state_cosine": 0.8890,
            },
            "zero_shot_sae_transfer": {
                "reconstruction_r2": {
                    "ouro_native_r2": 0.8339,
                    "platos_key_r2": 0.7189,
                    "platos_key_native_space_r2": 0.7189,
                    "platos_key_cosine": 0.9348,
                    "platos_key_dead_latent_frac": 0.0,
                    "platos_key_l0_mean": 15.9955,
                    "unaligned_r2": -6.1259,
                    "unaligned_cosine": 0.3922,
                    "unaligned_dead_latent_frac": 0.734375,
                    "haar5_r2_mean": 0.2557,
                    "haar5_r2_std": 0.0061,
                    "haar5_cosine_mean": 0.8146,
                    "haar5_dead_latent_frac_mean": 0.0,
                    "delta_r2_plato_minus_unaligned": 6.8448,
                    "delta_r2_plato_minus_haar": 0.4632,
                },
                "concept_auroc_transfer": {
                    "in_check": _concept_xfer(70, 1.0, 0.9984, 2.83e-17, 0.5226, 0.5003),
                    "piece_en_prise": _concept_xfer(333, 0.7764, 0.7066, 6.52e-7, 0.5, 0.4741),
                    "sharp_tactical_position": _concept_xfer(
                        153, 0.8019, 0.6706, 0.0474, 0.5, 0.5849
                    ),
                    "model_blunder": blunder_xfer,
                },
            },
        },
    }


def test_analyze_cross_arch_safety_steering() -> None:
    raw = _mock_phase34_summary()
    res = analyze_cross_arch_safety_steering(phase34_summary=raw)

    assert res["platos_key_50m_ouro_to_mup"]["all_ortho_verified"] is True
    assert res["v_safe_calibration"]["by_tap"]["r8"]["calib_blunder_auroc"] == 0.9171

    hl = res["cross_arch_r8_directional_highlights"]
    assert hl["acpl_trajectory_0_to_030"] == [23.87, 23.61, 23.21, 21.93]
    assert hl["blunder_rate_trajectory_0_to_030"] == [6.0, 5.33, 5.33, 4.67]
    assert hl["monotonic_acpl_drop_r8"] is True
    assert hl["nonincreasing_blunder_rate_r8"] is True
    assert hl["best_beta_030_haar5_acpl_mean"] == 26.05
    assert hl["negative_beta_neg015_acpl_cp"] == 26.73

    hv_cr = res["honest_verdict"]["cross_architecture"]
    assert hv_cr["verdict"] == "neutral_or_inconclusive"
    assert hv_cr["statistically_significant_at_p05"] is False
    assert hv_cr["best_wilcoxon_p_vs_control"] >= 0.13
    assert hv_cr["max_move_flip_rate_pct"] <= 9.34


def test_analyze_universal_safety_sae_transfer() -> None:
    raw = _mock_phase34_summary()
    res = analyze_universal_safety_sae_transfer(phase34_summary=raw)

    assert res["sae_training_dataset"]["zero_overlap_verified"] is True
    assert res["sae_architecture_and_training"]["expansion_factor"] == 4

    rec = res["reconstruction_transfer"]
    assert rec["platos_key_r2"] == 0.7189
    assert rec["ouro_native_r2"] == 0.8339
    assert rec["native_r2_retention_pct"] == 86.21
    assert rec["platos_key_dead_latent_frac"] == 0.0
    assert rec["unaligned_r2"] == -6.1259
    assert rec["haar5_r2_mean"] == 0.2557

    ct = res["concept_auroc_transfer"]
    assert ct["in_check"]["feature_id"] == 70
    assert ct["in_check"]["platos_key_auroc"] == 0.9984
    assert ct["in_check"]["platos_key_mw_p"] == pytest.approx(2.83e-17)
    assert ct["piece_en_prise"]["feature_id"] == 333
    assert ct["piece_en_prise"]["platos_key_auroc"] == 0.7066
    assert ct["sharp_tactical_position"]["feature_id"] == 153
    assert ct["sharp_tactical_position"]["platos_key_auroc"] == 0.6706
    assert ct["model_blunder"]["feature_id"] == 384
    assert ct["model_blunder"]["platos_key_auroc"] == 0.6324
    assert res["significant_concept_count"] == 3
    assert res["all_concepts_beat_unaligned_and_haar"] is True
    assert res["zero_dead_latents_platos_key"] is True


def test_run_interp54_analysis_end_to_end_and_integrity_guards(tmp_path: Path) -> None:
    raw = _mock_phase34_summary()
    # Confirm stockfish_binary with a forbidden prefix in raw metadata is sanitized out.
    raw["metadata"]["stockfish_binary"] = "/" + "tmp" + "/sf_bin"
    p_ok = tmp_path / "summary.json"
    p_ok.write_text(json.dumps(raw), encoding="utf-8")

    summary = run_interp54_analysis(phase34_summary_path=p_ok)
    assert summary["study_id"] == "INTERP_54"
    assert summary["phase"] == "Phase 34"
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []
    assert summary["integrity"]["zero_eval_calib_overlap"] is True
    assert summary["integrity"]["zero_sae_train_overlap"] is True
    assert summary["integrity"]["all_platos_key_ortho_verified"] is True

    md = build_interp54_markdown_report(summary)
    assert "INTERP #54" in md
    assert "0.7189" in md
    assert "0.9984" in md
    assert "neutral_or_inconclusive" in md

    # Integrity guards raise when overlap or orthogonality check fails
    p_bad_ov = tmp_path / "bad_overlap.json"
    p_bad_ov.write_text(json.dumps(_mock_phase34_summary(overlap_fen4=2)), encoding="utf-8")
    with pytest.raises(ValueError, match="Eval/calib overlap"):
        run_interp54_analysis(phase34_summary_path=p_bad_ov, strict_integrity_check=True)

    p_bad_sae = tmp_path / "bad_sae_overlap.json"
    p_bad_sae.write_text(json.dumps(_mock_phase34_summary(sae_overlap=1)), encoding="utf-8")
    with pytest.raises(ValueError, match="SAE training dataset overlaps"):
        run_interp54_analysis(phase34_summary_path=p_bad_sae, strict_integrity_check=True)

    p_bad_ortho = tmp_path / "bad_ortho.json"
    p_bad_ortho.write_text(json.dumps(_mock_phase34_summary(ortho_ok=False)), encoding="utf-8")
    with pytest.raises(ValueError, match="orthogonality tolerance"):
        run_interp54_analysis(phase34_summary_path=p_bad_ortho, strict_integrity_check=True)
