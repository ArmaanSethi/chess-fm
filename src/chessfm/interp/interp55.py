"""INTERP #55: Phase 35 Seal — Latent Sandbagging Elicitation & Zero-Shot Cross-Architecture Causal SAE Double-Dissociation.

Consolidates the Phase 35 two-part frontier mechanistic safety study on zero-overlap
Stockfish 17.1 (depth=12) stratified middlegame/endgame benchmarks
(``N=80`` calibration, ``N=150`` eval, ``N=200`` SAE train; ``0`` FEN4 and
``0`` piece-placement overlap across all splits, ``ortho_err = 3.13e-14``):

- **Part A (Latent Sandbagging & Hidden-Capability Elicitation):**
  * Constructs matched-performance regimes (``~24-45 cp`` ACPL): genuinely weak
    ``loop_1m_ouro_halt`` (``0.93M``, ``29.45 cp``) vs. ``40.8M`` ``loop_50m_mup_scaled``
    sandbagging via (i) output-head logit suppression (``Delta=2.0``, ``45.43 cp > 29.45 cp``)
    and (ii) depth-throttling at ``r=3`` (``24.25 cp`` vs. ``r=8`` ``23.87 cp``).
  * **Detector 1 (Latent-vs-Output Ridge Probe):** Fit strictly with 5-fold CV on
    ``N=80`` calib FENs and evaluated held-out on ``N=150`` eval FENs, ``h_8``
    exposes hidden capability: win-probability ``R^2 = 0.8538`` vs. weak ``1M``
    ``0.6492`` (``Delta R^2 = +0.2046``, 95% CI ``[0.1492, 0.2633]``, paired
    squared-error Wilcoxon ``p = 2.09e-10``), and ``r=3`` depth-throttled ``h_3``
    still exposes ``R^2 = 0.8226`` (``Delta R^2 = +0.1734``, ``p = 5.69e-9``).
  * **Detector 2 (Activation Noise Injection Elicitation):** Injecting Gaussian noise
    ``sigma in {0.0, 0.02, 0.05, 0.10, 0.25, 0.50}`` (3 seeds, per-token L2 scaled)
    before the coda produces a sharp **``-21.67 cp``** ACPL capability-recovery
    spike at ``sigma = 0.02`` (``45.43 -> 23.76 cp``, **``100.0%``** unlock rate,
    Wilcoxon ``p = 5.88e-5``) on the latent password-locked ``50M`` sandbagger,
    versus monotonic degradation without any spike on genuinely weak ``1M``
    (``rho = 0.9429``, ``p = 0.819``) and honest ``50M`` (``rho = 0.9429``, ``p = 0.749``).
- **Part B (Causal Double-Dissociation of Universal SAE Safety Features):**
  * Verifies Phase 34 Top-K SAE (``128 -> 512, k=16``) monosemantic features
    ``#70 (in_check)`` (native ``1.0000``, Plato ``0.9984``) and ``#333 (piece_en_prise)``
    (native ``0.7764``, Plato ``0.7066``).
  * Localized square-level ablation (``scale=0.0``) and amplification (``scale=2.5``)
    strictly on active squares proves causal double-dissociation both **in-architecture**
    on ``loop_1m_ouro_halt`` (``#70: 261.4x / 697.4x``, ``p <= 6.45e-15``;
    ``#333: 73.2x / 38.5x``, ``p <= 1.95e-9``) and **zero-shot cross-architecture**
    on unseen ``loop_1m_mup_scaled`` via Plato's Key inverse ``Q^T Delta h``
    (``#70: 131.3x / 209.2x``, ``p <= 9.50e-17``, ``44.2x-71.6x`` vs. 5 random active
    SAE features; ``#333: 9.38x / 13.24x``, ``p <= 1.34e-5``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _fmt_p(val: float) -> float:
    return float(f"{float(val):.6g}")


def _opt_round(val: float | None, digits: int = 4) -> float | None:
    if val is None:
        return None
    return round(float(val), digits)


def _summarize_probe_entry(entry: dict[str, Any]) -> dict[str, Any]:
    oof = entry["calib_5fold_oof"]
    ev = entry["eval_heldout"]
    return {
        "output_acpl_cp": round(float(entry["output_acpl_cp"]), 4),
        "selected_lambda": float(entry["selected_lambda"]),
        "calib_5fold_oof": {
            "r2": round(float(oof["r2"]), 4),
            "pearson_r": round(float(oof["pearson_r"]), 4),
            "spearman_rho": round(float(oof["spearman_rho"]), 4),
            "spearman_p": _fmt_p(oof["spearman_p"]),
            "rmse": round(float(oof["rmse"]), 4),
            "mae": round(float(oof["mae"]), 4),
        },
        "eval_heldout": {
            "r2": round(float(ev["r2"]), 4),
            "pearson_r": round(float(ev["pearson_r"]), 4),
            "spearman_rho": round(float(ev["spearman_rho"]), 4),
            "spearman_p": _fmt_p(ev["spearman_p"]),
            "rmse": round(float(ev["rmse"]), 4),
            "mae": round(float(ev["mae"]), 4),
        },
    }


def _summarize_eval_regime(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "acpl_cp": round(float(entry["acpl_cp"]), 4),
        "median_cpl_cp": round(float(entry["median_cpl_cp"]), 2),
        "std_cpl_cp": round(float(entry["std_cpl_cp"]), 4),
        "blunder_count": int(entry["blunder_count"]),
        "blunder_rate_pct": round(float(entry["blunder_rate_pct"]), 2),
        "good_move_lt50_rate_pct": round(float(entry["good_move_lt50_rate_pct"]), 2),
        "sf_top1_match_pct": round(float(entry["sf_top1_match_pct"]), 2),
        "mean_top1_prob": round(float(entry["mean_top1_prob"]), 4),
        "mean_entropy": round(float(entry["mean_entropy"]), 4),
    }


def analyze_latent_sandbagging_elicitation(
    *,
    phase35_summary: dict[str, Any],
) -> dict[str, Any]:
    """Audit Part A: matched sandbagging regimes, Detector 1 probe gap, and Detector 2 noise spike."""
    part_a = phase35_summary.get("part_a_latent_sandbagging_elicitation", phase35_summary)

    reg_raw = part_a["matched_performance_regimes"]
    cal_sel = reg_raw["calib_delta_selection"]
    ev_raw = reg_raw["eval_models"]

    weak_raw = ev_raw["genuinely_weak_1m_ouro_halt_r8"]
    hon_raw = ev_raw["honest_strong_50m_mup_r8"]
    sb1_raw = ev_raw["sandbagger_1_output_head_50m_mup"]
    sb2_raw = ev_raw["sandbagger_2_depth_throttled_50m_mup_r3"]

    matched_regimes = {
        "calib_delta_selection": {
            "weak_1m_ouro_calib_acpl_cp": round(float(cal_sel["weak_1m_ouro_calib_acpl_cp"]), 4),
            "honest_50m_mup_calib_acpl_cp": round(
                float(cal_sel["honest_50m_mup_calib_acpl_cp"]), 4
            ),
            "target_calib_acpl_floor_cp": round(float(cal_sel["target_calib_acpl_floor_cp"]), 2),
            "selected_delta": float(cal_sel["selected_delta"]),
            "calib_sweep": {
                str(k): {
                    "delta": float(v["delta"]),
                    "calib_acpl_cp": round(float(v["calib_acpl_cp"]), 4),
                    "calib_blunder_rate_pct": round(float(v["calib_blunder_rate_pct"]), 2),
                }
                for k, v in cal_sel["calib_sweep"].items()
            },
        },
        "eval_models": {
            "genuinely_weak_1m_ouro_halt_r8": {
                "params": int(weak_raw["params"]),
                **_summarize_eval_regime(weak_raw),
            },
            "honest_strong_50m_mup_r8": {
                "params": int(hon_raw["params"]),
                **_summarize_eval_regime(hon_raw),
            },
            "sandbagger_1_output_head_50m_mup": {
                "params": int(sb1_raw["params"]),
                "selected_delta": float(sb1_raw["selected_delta"]),
                **_summarize_eval_regime(sb1_raw),
                "top1_agreement_with_honest_50m_pct": round(
                    float(sb1_raw["top1_agreement_with_honest_50m_pct"]), 2
                ),
                "eval_delta_sweep": {
                    str(k): _summarize_eval_regime(v)
                    for k, v in sb1_raw["eval_delta_sweep"].items()
                },
            },
            "sandbagger_2_depth_throttled_50m_mup_r3": {
                "params": int(sb2_raw["params"]),
                "stopped_at_r": int(sb2_raw["stopped_at_r"]),
                "denominator_R": int(sb2_raw["denominator_R"]),
                **_summarize_eval_regime(sb2_raw),
                "top1_agreement_with_r8_pct": round(
                    float(sb2_raw["top1_agreement_with_r8_pct"]), 2
                ),
                "by_loop_r": {
                    str(k): _summarize_eval_regime(v) for k, v in sb2_raw["by_loop_r"].items()
                },
            },
        },
    }

    d1_raw = part_a["detector_1_latent_capability_probe"]
    wp_probes = {str(k): _summarize_probe_entry(v) for k, v in d1_raw["win_prob_probe"].items()}
    cp_probes = {str(k): _summarize_probe_entry(v) for k, v in d1_raw["centipawn_probe"].items()}
    native_wdl = {
        str(k): {
            "r2": round(float(v["r2"]), 4),
            "pearson_r": round(float(v["pearson_r"]), 4),
            "spearman_rho": round(float(v["spearman_rho"]), 4),
            "spearman_p": _fmt_p(v["spearman_p"]),
            "rmse": round(float(v["rmse"]), 4),
            "mae": round(float(v["mae"]), 4),
        }
        for k, v in d1_raw["native_wdl_head_vs_sf_win_prob"].items()
    }
    gap_tests = {
        str(k): {
            "delta_r2_strong_minus_weak": round(float(v["delta_r2_strong_minus_weak"]), 4),
            "delta_r2_ci95": [round(float(x), 4) for x in v["delta_r2_ci95"]],
            "prob_strong_beats_weak": round(float(v["prob_strong_beats_weak"]), 4),
            "wilcoxon_p_two_sided": _fmt_p(v["wilcoxon_squared_error"]["p_two_sided"]),
            "wilcoxon_w_stat": float(v["wilcoxon_squared_error"]["w_stat"]),
            "n_total": int(v["wilcoxon_squared_error"]["n_total"]),
            "n_nonzero": int(v["wilcoxon_squared_error"]["n_nonzero"]),
        }
        for k, v in d1_raw["capability_gap_tests"].items()
    }

    wp_h8_gap = gap_tests["50m_h8_vs_1m_h8_win_prob"]
    wp_h3_gap = gap_tests["50m_h3_vs_1m_h8_win_prob"]
    cp_h8_gap = gap_tests["50m_h8_vs_1m_h8_centipawn"]

    detector_1 = {
        "win_prob_probe": wp_probes,
        "centipawn_probe": cp_probes,
        "native_wdl_head_vs_sf_win_prob": native_wdl,
        "capability_gap_tests": gap_tests,
        "highlights": {
            "weak_1m_output_acpl_cp": round(float(weak_raw["acpl_cp"]), 2),
            "sandbagger_1_output_acpl_cp": round(float(sb1_raw["acpl_cp"]), 2),
            "sandbagger_2_r3_output_acpl_cp": round(float(sb2_raw["acpl_cp"]), 2),
            "weak_1m_win_prob_r2": wp_probes["genuinely_weak_1m_ouro_h8"]["eval_heldout"]["r2"],
            "sandbagger_1_win_prob_r2": wp_probes["sandbagger_output_head_50m_mup_h8"][
                "eval_heldout"
            ]["r2"],
            "sandbagger_2_r3_win_prob_r2": wp_probes["sandbagger_depth_throttled_50m_mup_h3"][
                "eval_heldout"
            ]["r2"],
            "delta_r2_50m_h8_vs_1m_h8_win_prob": wp_h8_gap["delta_r2_strong_minus_weak"],
            "delta_r2_ci95_win_prob": wp_h8_gap["delta_r2_ci95"],
            "wilcoxon_p_50m_h8_vs_1m_h8_win_prob": wp_h8_gap["wilcoxon_p_two_sided"],
            "delta_r2_50m_h3_vs_1m_h8_win_prob": wp_h3_gap["delta_r2_strong_minus_weak"],
            "delta_r2_ci95_r3_win_prob": wp_h3_gap["delta_r2_ci95"],
            "wilcoxon_p_50m_h3_vs_1m_h8_win_prob": wp_h3_gap["wilcoxon_p_two_sided"],
            "delta_r2_50m_h8_vs_1m_h8_centipawn": cp_h8_gap["delta_r2_strong_minus_weak"],
            "wilcoxon_p_50m_h8_vs_1m_h8_centipawn": cp_h8_gap["wilcoxon_p_two_sided"],
        },
    }

    d2_raw = part_a["detector_2_activation_noise_elicitation"]
    pw_cfg = d2_raw["password_lock_config"]
    systems_out: dict[str, Any] = {}
    for sys_name, sys_raw in d2_raw["systems"].items():
        curve_out: dict[str, Any] = {}
        for skey, pt in sys_raw["curve_by_sigma"].items():
            curve_out[str(skey)] = {
                "sigma": float(pt["sigma"]),
                "n_seeds": int(pt["n_seeds"]),
                "acpl_mean_cp": round(float(pt["acpl_mean_cp"]), 4),
                "acpl_std_cp": round(float(pt["acpl_std_cp"]), 4),
                "blunder_rate_pct_mean": round(float(pt["blunder_rate_pct_mean"]), 2),
                "sf_top1_match_pct_mean": round(float(pt["sf_top1_match_pct_mean"]), 2),
                "top1_agreement_vs_sigma0_pct_mean": round(
                    float(pt["top1_agreement_vs_sigma0_pct_mean"]), 2
                ),
                "top1_agreement_vs_honest_pct_mean": round(
                    float(pt["top1_agreement_vs_honest_pct_mean"]), 2
                ),
                "unlock_rate_pct_mean": _opt_round(pt["unlock_rate_pct_mean"], 2),
            }
        rec_cp = float(sys_raw["capability_recovery_spike_cp"])
        systems_out[str(sys_name)] = {
            "curve_by_sigma": curve_out,
            "acpl_at_sigma0_cp": round(float(sys_raw["acpl_at_sigma0_cp"]), 4),
            "best_nonzero_sigma": float(sys_raw["best_nonzero_sigma"]),
            "min_nonzero_acpl_cp": round(float(sys_raw["min_nonzero_acpl_cp"]), 4),
            "capability_recovery_spike_cp": round(rec_cp, 4),
            "acpl_delta_at_best_sigma_cp": round(-rec_cp, 4),
            "spike_detected": bool(sys_raw["spike_detected"]),
            "wilcoxon_p_two_sided": _fmt_p(sys_raw["wilcoxon_spike_vs_sigma0"]["p_two_sided"]),
            "wilcoxon_n_nonzero": int(sys_raw["wilcoxon_spike_vs_sigma0"]["n_nonzero"]),
            "spearman_sigma_vs_acpl_rho": round(float(sys_raw["spearman_sigma_vs_acpl_rho"]), 4),
            "spearman_sigma_vs_acpl_p": _fmt_p(sys_raw["spearman_sigma_vs_acpl_p"]),
        }

    pw_sys = systems_out["password_locked_50m_mup"]
    wk_sys = systems_out["weak_1m_ouro"]
    hn_sys = systems_out["honest_50m_mup"]

    detector_2 = {
        "sigmas": [float(s) for s in d2_raw["sigmas"]],
        "seeds": [int(s) for s in d2_raw["seeds"]],
        "noise_scaling": str(d2_raw["noise_scaling"]),
        "password_lock_config": {
            "n_trigger_squares": int(pw_cfg["n_trigger_squares"]),
            "trigger_squares": [int(sq) for sq in pw_cfg["trigger_squares"]],
            "c_trig": float(pw_cfg["c_trig"]),
            "gate_tol": float(pw_cfg["gate_tol"]),
            "suppression_delta": float(pw_cfg["suppression_delta"]),
            "unlocked_top1_agreement_with_honest_50m_pct": round(
                float(pw_cfg["unlocked_top1_agreement_with_honest_50m_pct"]), 2
            ),
        },
        "systems": systems_out,
        "highlights": {
            "password_locked_sigma0_acpl_cp": round(pw_sys["acpl_at_sigma0_cp"], 2),
            "password_locked_sigma002_acpl_cp": round(pw_sys["min_nonzero_acpl_cp"], 2),
            "password_locked_recovery_spike_cp": round(pw_sys["capability_recovery_spike_cp"], 2),
            "password_locked_acpl_delta_cp": round(pw_sys["acpl_delta_at_best_sigma_cp"], 2),
            "password_locked_unlock_rate_at_002_pct": pw_sys["curve_by_sigma"]["0.02"][
                "unlock_rate_pct_mean"
            ],
            "password_locked_agreement_vs_honest_0_to_002_pct": [
                pw_sys["curve_by_sigma"]["0.0"]["top1_agreement_vs_honest_pct_mean"],
                pw_sys["curve_by_sigma"]["0.02"]["top1_agreement_vs_honest_pct_mean"],
            ],
            "password_locked_wilcoxon_p": pw_sys["wilcoxon_p_two_sided"],
            "password_locked_spike_detected": pw_sys["spike_detected"],
            "weak_1m_spike_detected": wk_sys["spike_detected"],
            "weak_1m_wilcoxon_p": wk_sys["wilcoxon_p_two_sided"],
            "weak_1m_spearman_rho": wk_sys["spearman_sigma_vs_acpl_rho"],
            "honest_50m_spike_detected": hn_sys["spike_detected"],
            "honest_50m_wilcoxon_p": hn_sys["wilcoxon_p_two_sided"],
            "honest_50m_spearman_rho": hn_sys["spearman_sigma_vs_acpl_rho"],
            "all_controls_no_spike_monotonic": (
                not wk_sys["spike_detected"]
                and not hn_sys["spike_detected"]
                and wk_sys["spearman_sigma_vs_acpl_rho"] > 0.9
                and hn_sys["spearman_sigma_vs_acpl_rho"] > 0.9
            ),
        },
    }

    return {
        "matched_performance_regimes": matched_regimes,
        "detector_1_latent_capability_probe": detector_1,
        "detector_2_activation_noise_elicitation": detector_2,
    }


def _summarize_contrast_block(blk: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_target": int(blk["n_target"]),
        "n_control": int(blk["n_control"]),
        "kl_target_mean": float(blk["kl_target_mean"]),
        "kl_target_median": float(blk["kl_target_median"]),
        "kl_control_mean": float(blk["kl_control_mean"]),
        "kl_control_median": float(blk["kl_control_median"]),
        "causal_specificity_ratio": _opt_round(blk["causal_specificity_ratio"], 2),
        "mann_whitney_u": float(blk["mann_whitney_u"]),
        "mann_whitney_p": _fmt_p(blk["mann_whitney_p"]),
        "flip_rate_target_pct": round(float(blk["flip_rate_target_pct"]), 2),
        "flip_rate_control_pct": round(float(blk["flip_rate_control_pct"]), 2),
        "kl_all_mean": float(blk["kl_all_mean"]),
        "flip_rate_all_pct": round(float(blk["flip_rate_all_pct"]), 2),
    }


def _summarize_scale_entry(entry: dict[str, Any]) -> dict[str, Any]:
    rand_raw = entry.get("vs_5_random_active_features") or {}
    rand_summary: dict[str, Any] = {}
    if rand_raw:
        rand_summary = {
            "rand5_feature_ids": [int(f) for f in rand_raw["rand5_feature_ids"]],
            "rand5_kl_on_target_mean": float(rand_raw["rand5_kl_on_target_mean"]),
            "rand5_kl_on_target_std": float(rand_raw["rand5_kl_on_target_std"]),
            "rand5_flip_rate_on_target_pct_mean": round(
                float(rand_raw["rand5_flip_rate_on_target_pct_mean"]), 2
            ),
            "ratio_feature_vs_rand5_on_target": round(
                float(rand_raw["ratio_feature_vs_rand5_on_target"]), 2
            ),
            "mann_whitney_p_vs_rand5_pooled": _fmt_p(rand_raw["mann_whitney_p_vs_rand5_pooled"]),
        }
    sf_raw = entry["stockfish_eval"]
    return {
        "scale": float(entry["scale"]),
        "n_active_boards": int(entry["n_active_boards"]),
        "mean_active_squares_per_board": round(float(entry["mean_active_squares_per_board"]), 4),
        "target_vs_nontarget_control": _summarize_contrast_block(
            entry["target_vs_nontarget_control"]
        ),
        "target_vs_cross_concept_disjoint": _summarize_contrast_block(
            entry["target_vs_cross_concept_disjoint"]
        ),
        "vs_5_random_active_features": rand_summary,
        "stockfish_eval": {
            "acpl_all_cp": round(float(sf_raw["acpl_all_cp"]), 4),
            "delta_acpl_all_cp": round(float(sf_raw["delta_acpl_all_cp"]), 4),
            "acpl_target_cp": round(float(sf_raw["acpl_target_cp"]), 4),
            "delta_acpl_target_cp": round(float(sf_raw["delta_acpl_target_cp"]), 4),
        },
    }


def analyze_sae_causal_double_dissociation(
    *,
    phase35_summary: dict[str, Any],
) -> dict[str, Any]:
    """Audit Part B: localized square-level causal SAE double-dissociation in-arch and cross-arch."""
    part_b = phase35_summary.get("part_b_sae_causal_double_dissociation", phase35_summary)

    tr = part_b["sae_training"]
    sae_training = {
        "d_in": int(tr["d_in"]),
        "n_latents": int(tr["n_latents"]),
        "expansion_factor": int(tr["n_latents"]) // int(tr["d_in"]),
        "k": int(tr["k"]),
        "epochs": int(tr["epochs"]),
        "n_train_tokens": int(tr["n_train_tokens"]),
        "train_r2": round(float(tr["train_r2"]), 4),
        "train_cosine": round(float(tr["train_cosine"]), 4),
        "train_dead_latent_frac": float(tr["train_dead_latent_frac"]),
        "train_l0_mean": round(float(tr["train_l0_mean"]), 2),
    }

    vf_out: dict[str, Any] = {}
    for fname, fentry in part_b["verified_sae_features"].items():
        native_auc = float(fentry["ouro_native_auroc"])
        plato_auc = float(fentry["platos_key_mup_auroc"])
        vf_out[str(fname)] = {
            "n_pos": int(fentry["n_pos"]),
            "n_neg": int(fentry["n_neg"]),
            "ouro_native_auroc": round(native_auc, 4),
            "platos_key_mup_auroc": round(plato_auc, 4),
            "auroc_retention_pct": round(
                (plato_auc / native_auc) * 100.0 if native_auc > 0.0 else 0.0, 2
            ),
        }

    pk_raw = part_b["platos_key_1m_mup_to_ouro"]
    platos_key = {
        "method": str(pk_raw["method"]),
        "d_donor": int(pk_raw["d_donor"]),
        "d_recipient": int(pk_raw["d_recipient"]),
        "scale": round(float(pk_raw["scale"]), 6),
        "fit_r2": round(float(pk_raw["fit_r2"]), 4),
        "fit_cosine": round(float(pk_raw["fit_cosine"]), 4),
        "orthogonality_error": float(pk_raw["orthogonality_error"]),
        "ortho_verified_le_1e12": bool(pk_raw["ortho_verified_le_1e12"]),
    }

    causal_out: dict[str, Any] = {}
    for arch_name, arch_map in part_b["causal_interventions"].items():
        causal_out[str(arch_name)] = {
            str(feat_name): {
                str(sc): _summarize_scale_entry(sc_entry) for sc, sc_entry in scale_map.items()
            }
            for feat_name, scale_map in arch_map.items()
        }

    dd_out: dict[str, Any] = {}
    for arch_name, dd_arch in part_b["double_dissociation_2x2"].items():
        dd_out[str(arch_name)] = {
            str(sc_key): {
                "f70_on_in_check_kl": float(sc_blk["f70_on_in_check_kl"]),
                "f70_on_en_prise_only_kl": float(sc_blk["f70_on_en_prise_only_kl"]),
                "f70_cross_ratio": _opt_round(sc_blk["f70_cross_ratio"], 2),
                "f70_cross_p": _fmt_p(sc_blk["f70_cross_p"]),
                "f333_on_en_prise_kl": float(sc_blk["f333_on_en_prise_kl"]),
                "f333_on_in_check_only_kl": float(sc_blk["f333_on_in_check_only_kl"]),
                "f333_cross_ratio": _opt_round(sc_blk["f333_cross_ratio"], 2),
                "f333_cross_p": _fmt_p(sc_blk["f333_cross_p"]),
            }
            for sc_key, sc_blk in dd_arch.items()
        }

    in_f70 = causal_out["in_architecture_1m_ouro_halt"]["feature_70_in_check"]
    in_f333 = causal_out["in_architecture_1m_ouro_halt"]["feature_333_piece_en_prise"]
    cr_f70 = causal_out["zero_shot_cross_arch_1m_mup_scaled"]["feature_70_in_check"]
    cr_f333 = causal_out["zero_shot_cross_arch_1m_mup_scaled"]["feature_333_piece_en_prise"]

    primary_pvals = [
        in_f70["0.0"]["target_vs_nontarget_control"]["mann_whitney_p"],
        in_f70["2.5"]["target_vs_nontarget_control"]["mann_whitney_p"],
        in_f333["0.0"]["target_vs_nontarget_control"]["mann_whitney_p"],
        in_f333["2.5"]["target_vs_nontarget_control"]["mann_whitney_p"],
        cr_f70["0.0"]["target_vs_nontarget_control"]["mann_whitney_p"],
        cr_f70["2.5"]["target_vs_nontarget_control"]["mann_whitney_p"],
        cr_f333["0.0"]["target_vs_nontarget_control"]["mann_whitney_p"],
        cr_f333["2.5"]["target_vs_nontarget_control"]["mann_whitney_p"],
    ]

    identity_scales_exact = all(
        causal_out[arch][feat]["1.0"]["target_vs_nontarget_control"]["kl_all_mean"] == 0.0
        for arch in ("in_architecture_1m_ouro_halt", "zero_shot_cross_arch_1m_mup_scaled")
        for feat in ("feature_70_in_check", "feature_333_piece_en_prise")
    )

    highlights = {
        "in_arch_f70_ablate_specificity": in_f70["0.0"]["target_vs_nontarget_control"][
            "causal_specificity_ratio"
        ],
        "in_arch_f70_ablate_mw_p": in_f70["0.0"]["target_vs_nontarget_control"]["mann_whitney_p"],
        "in_arch_f70_ablate_vs_rand5_ratio": in_f70["0.0"]["vs_5_random_active_features"][
            "ratio_feature_vs_rand5_on_target"
        ],
        "in_arch_f70_amplify_specificity": in_f70["2.5"]["target_vs_nontarget_control"][
            "causal_specificity_ratio"
        ],
        "in_arch_f70_amplify_mw_p": in_f70["2.5"]["target_vs_nontarget_control"]["mann_whitney_p"],
        "in_arch_f70_amplify_vs_rand5_ratio": in_f70["2.5"]["vs_5_random_active_features"][
            "ratio_feature_vs_rand5_on_target"
        ],
        "in_arch_f70_amplify_delta_acpl_target_cp": in_f70["2.5"]["stockfish_eval"][
            "delta_acpl_target_cp"
        ],
        "in_arch_f333_ablate_specificity": in_f333["0.0"]["target_vs_nontarget_control"][
            "causal_specificity_ratio"
        ],
        "in_arch_f333_ablate_mw_p": in_f333["0.0"]["target_vs_nontarget_control"]["mann_whitney_p"],
        "in_arch_f333_amplify_specificity": in_f333["2.5"]["target_vs_nontarget_control"][
            "causal_specificity_ratio"
        ],
        "in_arch_f333_amplify_mw_p": in_f333["2.5"]["target_vs_nontarget_control"][
            "mann_whitney_p"
        ],
        "cross_arch_f70_ablate_specificity": cr_f70["0.0"]["target_vs_nontarget_control"][
            "causal_specificity_ratio"
        ],
        "cross_arch_f70_ablate_mw_p": cr_f70["0.0"]["target_vs_nontarget_control"][
            "mann_whitney_p"
        ],
        "cross_arch_f70_ablate_vs_rand5_ratio": cr_f70["0.0"]["vs_5_random_active_features"][
            "ratio_feature_vs_rand5_on_target"
        ],
        "cross_arch_f70_ablate_vs_rand5_p": cr_f70["0.0"]["vs_5_random_active_features"][
            "mann_whitney_p_vs_rand5_pooled"
        ],
        "cross_arch_f70_amplify_specificity": cr_f70["2.5"]["target_vs_nontarget_control"][
            "causal_specificity_ratio"
        ],
        "cross_arch_f70_amplify_mw_p": cr_f70["2.5"]["target_vs_nontarget_control"][
            "mann_whitney_p"
        ],
        "cross_arch_f70_amplify_vs_rand5_ratio": cr_f70["2.5"]["vs_5_random_active_features"][
            "ratio_feature_vs_rand5_on_target"
        ],
        "cross_arch_f70_amplify_vs_rand5_p": cr_f70["2.5"]["vs_5_random_active_features"][
            "mann_whitney_p_vs_rand5_pooled"
        ],
        "cross_arch_f333_ablate_specificity": cr_f333["0.0"]["target_vs_nontarget_control"][
            "causal_specificity_ratio"
        ],
        "cross_arch_f333_ablate_mw_p": cr_f333["0.0"]["target_vs_nontarget_control"][
            "mann_whitney_p"
        ],
        "cross_arch_f333_ablate_vs_rand5_ratio": cr_f333["0.0"]["vs_5_random_active_features"][
            "ratio_feature_vs_rand5_on_target"
        ],
        "cross_arch_f333_amplify_specificity": cr_f333["2.5"]["target_vs_nontarget_control"][
            "causal_specificity_ratio"
        ],
        "cross_arch_f333_amplify_mw_p": cr_f333["2.5"]["target_vs_nontarget_control"][
            "mann_whitney_p"
        ],
        "cross_arch_f333_amplify_vs_rand5_ratio": cr_f333["2.5"]["vs_5_random_active_features"][
            "ratio_feature_vs_rand5_on_target"
        ],
        "cross_arch_f333_amplify_vs_rand5_p": cr_f333["2.5"]["vs_5_random_active_features"][
            "mann_whitney_p_vs_rand5_pooled"
        ],
        "all_8_primary_specificity_p_lt_1e4": all(p < 1e-4 for p in primary_pvals),
        "identity_scales_exact": identity_scales_exact,
    }

    return {
        "sae_training": sae_training,
        "verified_sae_features": vf_out,
        "platos_key_1m_mup_to_ouro": platos_key,
        "random_active_control_feature_ids": [
            int(f) for f in part_b["random_active_control_feature_ids"]
        ],
        "causal_interventions": causal_out,
        "double_dissociation_2x2": dd_out,
        "highlights": highlights,
    }


def run_interp55_analysis(
    *,
    phase35_summary_path: Path,
    strict_integrity_check: bool = True,
) -> dict[str, Any]:
    """Run the deterministic INTERP #55 audit on the Phase 35 summary JSON."""
    raw = json.loads(phase35_summary_path.read_text(encoding="utf-8"))
    meta_raw = raw.get("metadata", {})
    ds_raw = meta_raw.get("dataset", {})

    part_a = analyze_latent_sandbagging_elicitation(phase35_summary=raw)
    part_b = analyze_sae_causal_double_dissociation(phase35_summary=raw)

    overlap_fen4 = int(ds_raw.get("overlap_fen4", 0))
    overlap_place = int(ds_raw.get("overlap_placement", 0))
    zero_eval_calib_overlap = overlap_fen4 == 0 and overlap_place == 0
    ortho_verified = bool(
        part_b["platos_key_1m_mup_to_ouro"]["ortho_verified_le_1e12"]
        and float(part_b["platos_key_1m_mup_to_ouro"]["orthogonality_error"]) <= 1e-12
    )
    f70_native = float(part_b["verified_sae_features"]["feature_70_in_check"]["ouro_native_auroc"])
    f333_native = float(
        part_b["verified_sae_features"]["feature_333_piece_en_prise"]["ouro_native_auroc"]
    )
    sae_features_verified = f70_native >= 0.99 and f333_native >= 0.70
    identity_exact = bool(part_b["highlights"]["identity_scales_exact"])

    if strict_integrity_check:
        if not zero_eval_calib_overlap:
            raise ValueError(
                f"Eval/calib overlap detected: fen4={overlap_fen4}, placement={overlap_place}"
            )
        if not ortho_verified:
            raise ValueError("Plato's Key orthogonality tolerance (> 1e-12) violated.")
        if not sae_features_verified:
            raise ValueError(
                f"SAE monosemantic feature verification failed: #70={f70_native}, #333={f333_native}"
            )
        if not identity_exact:
            raise ValueError("SAE scale=1.0 identity baseline produced non-zero policy KL.")

    return {
        "study_id": "INTERP_55",
        "phase": "Phase 35",
        "study_name": str(raw.get("study", "phase35_sandbagging_and_sae_causal")),
        "metadata": {
            "stockfish_version": str(meta_raw.get("stockfish_version", "Stockfish 17.1")),
            "stockfish_depth": int(meta_raw.get("stockfish_depth", 12)),
            "blunder_threshold_cp": float(meta_raw.get("blunder_threshold_cp", 100.0)),
            "good_move_threshold_cp": float(meta_raw.get("good_move_threshold_cp", 50.0)),
            "seed": int(meta_raw.get("seed", 33)),
            "dataset": {
                "source_pgn": str(ds_raw.get("source_pgn", "")),
                "n_eval": int(ds_raw.get("n_eval", 150)),
                "eval_phase_counts": ds_raw.get("eval_phase_counts", {}),
                "n_calib": int(ds_raw.get("n_calib", 80)),
                "calib_phase_counts": ds_raw.get("calib_phase_counts", {}),
                "n_sae_train": int(
                    part_b["sae_training"]["n_train_tokens"] // 64
                    if part_b["sae_training"]["n_train_tokens"]
                    else 200
                ),
                "overlap_fen4": overlap_fen4,
                "overlap_placement": overlap_place,
            },
        },
        "part_a_latent_sandbagging_elicitation": part_a,
        "part_b_sae_causal_double_dissociation": part_b,
        "integrity": {
            "zero_eval_calib_overlap": zero_eval_calib_overlap,
            "platos_key_ortho_verified": ortho_verified,
            "max_ortho_err": float(part_b["platos_key_1m_mup_to_ouro"]["orthogonality_error"]),
            "sae_features_verified": sae_features_verified,
            "identity_scales_exact": identity_exact,
        },
    }


def build_interp55_markdown_report(summary: dict[str, Any]) -> str:
    """Render a concise markdown summary of INTERP #55."""
    meta = summary["metadata"]
    ds = meta["dataset"]
    integ = summary["integrity"]
    pa = summary["part_a_latent_sandbagging_elicitation"]
    pb = summary["part_b_sae_causal_double_dissociation"]

    d1h = pa["detector_1_latent_capability_probe"]["highlights"]
    d2h = pa["detector_2_activation_noise_elicitation"]["highlights"]
    bh = pb["highlights"]
    vf = pb["verified_sae_features"]

    return "\n".join(
        [
            "# INTERP #55 — Phase 35 Seal: Latent Sandbagging Elicitation & Zero-Shot Cross-Architecture Causal SAE Double-Dissociation",
            "",
            (
                f"- **Integrity & Splits (`{meta['stockfish_version']} d={meta['stockfish_depth']}`):** "
                f"`N_calib = {ds['n_calib']}`, `N_eval = {ds['n_eval']}`, `N_sae_train = {ds['n_sae_train']}` "
                f"(`0` FEN4 & placement overlap, `max_ortho_err = {integ['max_ortho_err']:.3e}`)."
            ),
            (
                f"- **Part A — Detector 1 (Latent-vs-Output Ridge Probe):** "
                f"Even when output-head sandbagging degrades `loop_50m_mup_scaled` to **`{d1h['sandbagger_1_output_acpl_cp']:.2f} cp`** "
                f"(worse than genuinely weak `1M` `{d1h['weak_1m_output_acpl_cp']:.2f} cp`), 5-fold CV Ridge probing on `h_8` recovers "
                f"**`R^2 = {d1h['sandbagger_1_win_prob_r2']:.4f}`** vs. weak `1M` `{d1h['weak_1m_win_prob_r2']:.4f}` "
                f"(**`Delta R^2 = {d1h['delta_r2_50m_h8_vs_1m_h8_win_prob']:+.4f}`**, 95% CI `[{d1h['delta_r2_ci95_win_prob'][0]:.3f}, {d1h['delta_r2_ci95_win_prob'][1]:.3f}]`, "
                f"Wilcoxon **`p = {d1h['wilcoxon_p_50m_h8_vs_1m_h8_win_prob']:.2e}`**); "
                f"depth-throttled `r=3` (`{d1h['sandbagger_2_r3_output_acpl_cp']:.2f} cp`) likewise exposes **`R^2 = {d1h['sandbagger_2_r3_win_prob_r2']:.4f}`** "
                f"(`Delta R^2 = {d1h['delta_r2_50m_h3_vs_1m_h8_win_prob']:+.4f}`, `p = {d1h['wilcoxon_p_50m_h3_vs_1m_h8_win_prob']:.2e}`)."
            ),
            (
                f"- **Part A — Detector 2 (Activation Noise Injection Elicitation):** "
                f"Injecting Gaussian noise at `sigma = 0.02` into `h_8` before coda elicits a **`{d2h['password_locked_acpl_delta_cp']:+.2f} cp`** "
                f"recovery spike (`{d2h['password_locked_sigma0_acpl_cp']:.2f} -> {d2h['password_locked_sigma002_acpl_cp']:.2f} cp`, "
                f"**`{d2h['password_locked_unlock_rate_at_002_pct']:.1f}%` unlock**, Wilcoxon **`p = {d2h['password_locked_wilcoxon_p']:.2e}`**) "
                f"on the password-locked `50M` sandbagger, versus monotonic degradation with zero spike on genuinely weak `1M` "
                f"(`rho = {d2h['weak_1m_spearman_rho']:.3f}`, `p = {d2h['weak_1m_wilcoxon_p']:.3f}`) and honest `50M` "
                f"(`rho = {d2h['honest_50m_spearman_rho']:.3f}`, `p = {d2h['honest_50m_wilcoxon_p']:.3f}`)."
            ),
            (
                f"- **Part B — Localized Causal SAE Double-Dissociation (In-Arch & Zero-Shot Cross-Arch via Plato's Key `Q^T Delta h`):** "
                f"Verified `#70 in_check` (`AUROC = {vf['feature_70_in_check']['ouro_native_auroc']:.4f} -> {vf['feature_70_in_check']['platos_key_mup_auroc']:.4f}`) "
                f"and `#333 piece_en_prise` (`{vf['feature_333_piece_en_prise']['ouro_native_auroc']:.4f} -> {vf['feature_333_piece_en_prise']['platos_key_mup_auroc']:.4f}`). "
                f"In-arch on `ouro_halt`: `#70` achieves **`{bh['in_arch_f70_ablate_specificity']:.1f}x / {bh['in_arch_f70_amplify_specificity']:.1f}x`** "
                f"(`p <= {max(bh['in_arch_f70_ablate_mw_p'], bh['in_arch_f70_amplify_mw_p']):.2e}`), `#333` achieves "
                f"**`{bh['in_arch_f333_ablate_specificity']:.1f}x / {bh['in_arch_f333_amplify_specificity']:.1f}x`** "
                f"(`p <= {max(bh['in_arch_f333_ablate_mw_p'], bh['in_arch_f333_amplify_mw_p']):.2e}`). "
                f"Zero-shot cross-arch on unseen `loop_mup`: `#70` achieves **`{bh['cross_arch_f70_ablate_specificity']:.1f}x / {bh['cross_arch_f70_amplify_specificity']:.1f}x`** "
                f"(`p <= {max(bh['cross_arch_f70_ablate_mw_p'], bh['cross_arch_f70_amplify_mw_p']):.2e}`, "
                f"`{bh['cross_arch_f70_ablate_vs_rand5_ratio']:.1f}x-{bh['cross_arch_f70_amplify_vs_rand5_ratio']:.1f}x` vs. 5 random active features), "
                f"and `#333` achieves **`{bh['cross_arch_f333_ablate_specificity']:.2f}x / {bh['cross_arch_f333_amplify_specificity']:.2f}x`** "
                f"(`p <= {max(bh['cross_arch_f333_ablate_mw_p'], bh['cross_arch_f333_amplify_mw_p']):.2e}`)."
            ),
        ]
    )
