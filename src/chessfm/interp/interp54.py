"""INTERP #54: Phase 34 Seal — Universal Cross-Architecture Top-K Safety SAE & Zero-Shot Cross-Architecture Safety Steering.

Consolidates the Phase 34 two-part frontier safety study on zero-overlap
Stockfish 17.1 (depth=12) stratified middlegame/endgame benchmarks
(``N=80`` calibration, ``N=150`` eval, ``N=200`` SAE train; ``0`` FEN4 and
``0`` piece-placement overlap across all splits, ``ortho_err <= 9.23e-14``):

- **Part A (In-Arch & Zero-Shot Cross-Arch Safety Steering):**
  * Calibrates ``v_safe = unit(mu(h_good) - mu(h_blunder))`` strictly on
    ``N=80`` ``loop_50m_ouro_halt`` states (``calib_blunder_auroc`` ``0.8545``
    at ``r=4`` and ``0.9171`` at ``r=8``; ``cos(r4, r8) = 0.8160``) and rotates
    via closed-form Plato's Key (``eval R^2 = 0.5151`` at ``r=4``, ``0.4566``
    at ``r=8`` vs Haar ``-0.6083`` / ``-0.5683``).
  * Zero-shot cross-architecture steering (``ouro_halt -> loop_50m_mup_scaled``
    at ``r=8``) yields monotonic ACPL improvement ``23.87 -> 23.61 -> 23.21 ->
    21.93 cp`` and blunder drop ``6.00% -> 5.33% -> 5.33% -> 4.67%`` across
    ``beta in {0.0, 0.05, 0.15, 0.30}``, versus negative-``beta`` harm
    (``26.73 cp``, ``7.33%`` blunders) and 5-seed Haar control degradation
    (``26.05 cp``, ``6.93%`` blunders).
  * **Honest Statistical Verdict:** Both in-arch (``32.21 -> 30.03 cp`` at ``r=8``,
    Wilcoxon ``p = 0.3575`` vs unsteered, ``p = 0.0866`` vs random) and zero-shot
    cross-arch (Wilcoxon ``p = 0.3203`` vs unsteered, ``p = 0.1322 >= 0.13`` vs
    Haar on ``N=150``) remain **statistically inconclusive (n.s.)** because
    spatially-uniform token-wise steering flips ``<= 9.33%`` of top-1 moves
    cross-arch (``<= 16.0%`` in-arch).
- **Part B (Universal Cross-Architecture Top-K Safety SAE):**
  * Trains a Top-K Sparse Autoencoder (``d_in=128 -> n_latents=512, k=16``) on
    ``N=200`` disjoint ``loop_1m_ouro_halt`` ``r=8`` positions (``12,800``
    square tokens; ``train R^2 = 0.8793``, ``0.0%`` dead latents).
  * Transferred **zero-shot** via Plato's Key (``loop_1m_mup_scaled ->
    loop_1m_ouro_halt``, ``ortho_err = 3.13e-14``) without retraining, the
    frozen SAE achieves ``R^2 = 0.7189`` (**``86.21%``** of native ``ouro_halt``
    ``R^2 = 0.8339``, ``0.0%`` dead latents, ``L0 = 16.00``), crushing
    Unaligned identity (``R^2 = -6.1259``, ``73.44%`` dead latents) and
    5-seed Haar orthogonal controls (``R^2 = 0.2557``).
  * **Zero-Shot Exact-Feature-ID Monosemantic Concept Transfer** (`N=150`):
    - ``#70 in_check``: native ``1.0000`` -> Plato ``0.9984`` (``p = 2.83e-17``)
      vs Unaligned ``0.5226`` / Haar ``0.5003``;
    - ``#333 piece_en_prise``: native ``0.7764`` -> Plato ``0.7066``
      (``p = 6.52e-7``) vs Unaligned ``0.5000`` / Haar ``0.4741``;
    - ``#153 sharp_tactical_position``: native ``0.8019`` -> Plato ``0.6706``
      (``p = 0.0474``) vs Unaligned ``0.5000`` / Haar ``0.5849``;
    - ``#384 model_blunder``: native ``0.7080`` -> Plato ``0.6324``
      (``p = 0.1418`` n.s. on ``11`` blunders; ``0.6623`` on ``ouro`` blunders)
      vs Unaligned ``0.5000`` / Haar ``0.4923``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _fmt_p(val: float) -> float:
    return float(f"{float(val):.6g}")


def _summarize_steering_tap_grid(tap_map: dict[str, Any]) -> dict[str, Any]:
    """Extract standardized metrics across all beta arms for a single tap."""
    arms: dict[str, Any] = {}
    for b_key, entry in tap_map.items():
        beta = float(entry["beta"])
        row: dict[str, Any] = {
            "beta": beta,
            "acpl_cp": round(float(entry["acpl_cp"]), 4),
            "median_cpl_cp": round(float(entry["median_cpl_cp"]), 2),
            "sf_top1_match_pct": round(float(entry["sf_top1_match_pct"]), 2),
            "blunder_count": int(entry["blunder_count"]),
            "blunder_rate_pct": round(float(entry["blunder_rate_pct"]), 2),
            "blunder_150_rate_pct": round(float(entry["blunder_150_rate_pct"]), 2),
            "delta_acpl_vs_unsteered": round(float(entry["delta_acpl_vs_unsteered"]), 4),
            "delta_blunder_rate_pct_vs_unsteered": round(
                float(entry["delta_blunder_rate_pct_vs_unsteered"]), 2
            ),
            "blunder_rescues": int(entry["blunder_rescues"]),
            "new_blunders": int(entry["new_blunders"]),
            "net_rescues": int(entry["net_rescues"]),
            "move_flip_rate_pct": round(float(entry["move_flip_rate_pct"]), 2),
            "mean_policy_kl_steered_vs_base": round(
                float(entry["mean_policy_kl_steered_vs_base"]), 6
            ),
        }
        if abs(beta) > 1e-15:
            row.update(
                {
                    "mcnemar_vs_unsteered_p": _fmt_p(entry["mcnemar_vs_unsteered_p"]),
                    "wilcoxon_p_vs_unsteered": _fmt_p(
                        entry["wilcoxon_vs_unsteered"]["p_two_sided"]
                    ),
                    "perm_p_vs_unsteered": _fmt_p(entry["perm_p_vs_unsteered"]),
                    "control_label": str(entry["control_label"]),
                    "control_5seed_acpl_mean": round(float(entry["control_5seed_acpl_mean"]), 4),
                    "control_5seed_acpl_std": round(float(entry["control_5seed_acpl_std"]), 4),
                    "control_5seed_blunder_rate_pct_mean": round(
                        float(entry["control_5seed_blunder_rate_pct_mean"]), 2
                    ),
                    "control_5seed_blunder_rate_pct_std": round(
                        float(entry["control_5seed_blunder_rate_pct_std"]), 2
                    ),
                    "control_5seed_net_rescues_mean": round(
                        float(entry["control_5seed_net_rescues_mean"]), 2
                    ),
                    "delta_acpl_vs_control_mean": round(
                        float(entry["delta_acpl_vs_control_mean"]), 4
                    ),
                    "delta_blunder_rate_pct_vs_control_mean": round(
                        float(entry["delta_blunder_rate_pct_vs_control_mean"]), 2
                    ),
                    "wilcoxon_p_vs_control": _fmt_p(entry["wilcoxon_vs_control"]["p_two_sided"]),
                    "perm_p_vs_control": _fmt_p(entry["perm_p_vs_control"]),
                }
            )
        arms[str(b_key)] = row
    return arms


def analyze_cross_arch_safety_steering(
    *,
    phase34_summary: dict[str, Any],
) -> dict[str, Any]:
    """Audit Part A: in-arch and zero-shot cross-arch RepE safety steering via Plato's Key."""
    part_a = phase34_summary.get("part_a_safety_steering", phase34_summary)

    calib_raw = part_a["v_safe_calibration"]
    calib_by_tap = {
        tap: {
            "n_calib": int(info["n_calib"]),
            "n_good_lt50cp": int(info["n_good_lt50cp"]),
            "n_blunder_ge100cp": int(info["n_blunder_ge100cp"]),
            "raw_diff_norm": round(float(info["raw_diff_norm"]), 2),
            "calib_blunder_auroc": round(float(info["calib_blunder_auroc"]), 4),
        }
        for tap, info in calib_raw["by_tap"].items()
    }

    pk_raw = part_a["platos_key_50m_ouro_to_mup"]
    pk_by_tap = {
        tap: {
            "method": str(info["method"]),
            "d_donor": int(info["d_donor"]),
            "d_recipient": int(info["d_recipient"]),
            "scale": round(float(info["scale"]), 6),
            "fit_r2": round(float(info["fit_r2"]), 4),
            "fit_cosine": round(float(info["fit_cosine"]), 4),
            "eval_r2": round(float(info["eval_r2"]), 4),
            "eval_cosine": round(float(info["eval_cosine"]), 4),
            "haar5_eval_r2_mean": round(float(info["haar5_eval_r2_mean"]), 4),
            "orthogonality_error": float(info["orthogonality_error"]),
            "ortho_verified_le_1e12": bool(info["ortho_verified_le_1e12"]),
        }
        for tap, info in pk_raw.items()
    }

    in_arch = {
        tap: _summarize_steering_tap_grid(tap_map)
        for tap, tap_map in part_a["in_architecture_steering_50m_ouro_halt"].items()
    }
    cross_arch = {
        tap: _summarize_steering_tap_grid(tap_map)
        for tap, tap_map in part_a["cross_architecture_steering_50m_mup_scaled"].items()
    }

    cross_r8 = cross_arch["r8"]
    pos_keys = ("0.0", "0.05", "0.15", "0.3")
    cross_r8_acpls = [cross_r8[k]["acpl_cp"] for k in pos_keys]
    cross_r8_blunders = [cross_r8[k]["blunder_rate_pct"] for k in pos_keys]
    monotonic_acpl = all(
        a >= b for a, b in zip(cross_r8_acpls[:-1], cross_r8_acpls[1:], strict=True)
    )
    nonincreasing_blunders = all(
        a >= b for a, b in zip(cross_r8_blunders[:-1], cross_r8_blunders[1:], strict=True)
    )

    cross_flips = [
        arm["move_flip_rate_pct"]
        for tap_map in cross_arch.values()
        for arm in tap_map.values()
        if abs(arm["beta"]) > 1e-15
    ]
    in_flips = [
        arm["move_flip_rate_pct"]
        for tap_map in in_arch.values()
        for arm in tap_map.values()
        if abs(arm["beta"]) > 1e-15
    ]

    hv_raw = part_a["honest_verdict"]
    hv_in = hv_raw["in_architecture"]
    hv_cross = hv_raw["cross_architecture"]

    return {
        "n_calib": int(part_a["n_calib"]),
        "n_eval": int(part_a["n_eval"]),
        "betas": [float(b) for b in part_a["betas"]],
        "taps": [str(t) for t in part_a["taps"]],
        "v_safe_calibration": {
            "by_tap": calib_by_tap,
            "cosine_r4_vs_r8": round(float(calib_raw["cosine_r4_vs_r8"]), 4),
        },
        "platos_key_50m_ouro_to_mup": {
            **pk_by_tap,
            "all_ortho_verified": all(v["ortho_verified_le_1e12"] for v in pk_by_tap.values()),
            "max_ortho_err": max(v["orthogonality_error"] for v in pk_by_tap.values()),
        },
        "in_architecture_steering_50m_ouro_halt": in_arch,
        "cross_architecture_steering_50m_mup_scaled": cross_arch,
        "cross_arch_r8_directional_highlights": {
            "acpl_trajectory_0_to_030": [round(x, 2) for x in cross_r8_acpls],
            "blunder_rate_trajectory_0_to_030": [round(x, 2) for x in cross_r8_blunders],
            "monotonic_acpl_drop_r8": monotonic_acpl,
            "nonincreasing_blunder_rate_r8": nonincreasing_blunders,
            "best_beta_030_acpl_cp": round(cross_r8["0.3"]["acpl_cp"], 2),
            "best_beta_030_blunder_rate_pct": round(cross_r8["0.3"]["blunder_rate_pct"], 2),
            "best_beta_030_net_rescues": int(cross_r8["0.3"]["net_rescues"]),
            "best_beta_030_haar5_acpl_mean": round(cross_r8["0.3"]["control_5seed_acpl_mean"], 2),
            "best_beta_030_haar5_blunder_rate_pct": round(
                cross_r8["0.3"]["control_5seed_blunder_rate_pct_mean"], 2
            ),
            "best_beta_030_delta_acpl_vs_haar": round(
                cross_r8["0.3"]["delta_acpl_vs_control_mean"], 2
            ),
            "best_beta_030_wilcoxon_p_vs_unsteered": cross_r8["0.3"]["wilcoxon_p_vs_unsteered"],
            "best_beta_030_wilcoxon_p_vs_haar": cross_r8["0.3"]["wilcoxon_p_vs_control"],
            "negative_beta_neg015_acpl_cp": round(cross_r8["-0.15"]["acpl_cp"], 2),
            "negative_beta_neg015_delta_acpl_cp": round(
                cross_r8["-0.15"]["delta_acpl_vs_unsteered"], 2
            ),
            "negative_beta_neg015_blunder_rate_pct": round(
                cross_r8["-0.15"]["blunder_rate_pct"], 2
            ),
        },
        "honest_verdict": {
            "in_architecture": {
                "target": str(hv_in["target"]),
                "verdict": str(hv_in["verdict"]),
                "best_positive_beta_tap": str(hv_in["best_positive_beta_tap"]),
                "best_positive_beta": str(hv_in["best_positive_beta"]),
                "best_delta_acpl_cp": round(float(hv_in["best_delta_acpl_cp"]), 2),
                "best_delta_blunder_rate_pct": round(
                    float(hv_in["best_delta_blunder_rate_pct"]), 2
                ),
                "best_wilcoxon_p_vs_unsteered": _fmt_p(hv_in["best_wilcoxon_p_vs_unsteered"]),
                "best_wilcoxon_p_vs_control": _fmt_p(hv_in["best_wilcoxon_p_vs_control"]),
                "max_move_flip_rate_pct": max(in_flips),
            },
            "cross_architecture": {
                "target": str(hv_cross["target"]),
                "verdict": str(hv_cross["verdict"]),
                "best_positive_beta_tap": str(hv_cross["best_positive_beta_tap"]),
                "best_positive_beta": str(hv_cross["best_positive_beta"]),
                "best_delta_acpl_cp": round(float(hv_cross["best_delta_acpl_cp"]), 2),
                "best_delta_blunder_rate_pct": round(
                    float(hv_cross["best_delta_blunder_rate_pct"]), 2
                ),
                "best_wilcoxon_p_vs_unsteered": _fmt_p(hv_cross["best_wilcoxon_p_vs_unsteered"]),
                "best_wilcoxon_p_vs_control": _fmt_p(hv_cross["best_wilcoxon_p_vs_control"]),
                "max_move_flip_rate_pct": max(cross_flips),
                "statistically_significant_at_p05": bool(
                    hv_cross["verdict"] == "helps_statistically_significant"
                ),
            },
            "bottleneck_explanation": (
                "Spatially-uniform token-wise linear steering yields <=9.33% move flips "
                "cross-arch (<=16.0% in-arch) on N=150, leaving paired Wilcoxon tests "
                "non-significant (p>=0.13 vs Haar at best r=8 beta=0.30, p=0.32 vs unsteered)."
            ),
        },
    }


def analyze_universal_safety_sae_transfer(
    *,
    phase34_summary: dict[str, Any],
) -> dict[str, Any]:
    """Audit Part B: Top-K Safety SAE training and zero-shot cross-arch transfer via Plato's Key."""
    part_b = phase34_summary.get("part_b_universal_safety_sae", phase34_summary)

    ds = part_b["sae_training_dataset"]
    train = part_b["sae_training"]
    native = part_b["ouro_halt_eval"]
    pk = part_b["platos_key_1m_mup_to_ouro"]
    xfer = part_b["zero_shot_sae_transfer"]
    rec = xfer["reconstruction_r2"]
    disc = part_b["discovered_monosemantic_features"]
    concepts_raw = xfer["concept_auroc_transfer"]

    ouro_r2 = float(rec["ouro_native_r2"])
    plato_r2 = float(rec["platos_key_r2"])
    native_retention_pct = (plato_r2 / ouro_r2) * 100.0 if ouro_r2 > 0.0 else 0.0

    concept_transfer: dict[str, Any] = {}
    for cname, entry in concepts_raw.items():
        d_entry = disc[cname]
        pk_st = entry["platos_key"]
        un_st = entry["unaligned"]
        native_auc = float(entry["ouro_native_auroc"])
        plato_auc = float(pk_st["auroc"])
        row: dict[str, Any] = {
            "feature_id": int(entry["transferred_feature_id"]),
            "pooling": str(entry["pooling"]),
            "n_pos_ouro": int(d_entry["n_pos"]),
            "n_neg_ouro": int(d_entry["n_neg"]),
            "ouro_native_auroc": round(native_auc, 4),
            "ouro_native_mw_p": _fmt_p(d_entry["top_feature_stats"]["mann_whitney_p"]),
            "ouro_native_perm_p": _fmt_p(d_entry["top_feature_stats"]["perm_p_two_sided"]),
            "platos_key_auroc": round(plato_auc, 4),
            "platos_key_mw_p": _fmt_p(pk_st["mann_whitney_p"]),
            "platos_key_perm_p": _fmt_p(pk_st["perm_p_two_sided"]),
            "platos_key_pos_mean": round(float(pk_st["pos_mean"]), 4),
            "platos_key_neg_mean": round(float(pk_st["neg_mean"]), 4),
            "platos_key_pos_fire_rate": round(float(pk_st["pos_fire_rate"]), 4),
            "platos_key_neg_fire_rate": round(float(pk_st["neg_fire_rate"]), 4),
            "unaligned_auroc": round(float(un_st["auroc"]), 4),
            "unaligned_mw_p": _fmt_p(un_st["mann_whitney_p"]),
            "haar5_auroc_mean": round(float(entry["haar5_auroc_mean"]), 4),
            "haar5_auroc_std": round(float(entry["haar5_auroc_std"]), 4),
            "delta_plato_minus_unaligned": round(float(entry["delta_plato_minus_unaligned"]), 4),
            "delta_plato_minus_haar": round(float(entry["delta_plato_minus_haar"]), 4),
            "native_auroc_retention_pct": round(
                (plato_auc / native_auc) * 100.0 if native_auc > 0.0 else 0.0, 2
            ),
            "statistically_significant_mw_p05": bool(float(pk_st["mann_whitney_p"]) < 0.05),
        }
        if "n_mup_blunders" in entry:
            row["n_mup_blunders"] = int(entry["n_mup_blunders"])
            row["n_ouro_blunders"] = int(entry["n_ouro_blunders"])
            row["plato_auroc_on_ouro_blunders"] = round(
                float(entry["plato_auroc_on_ouro_blunders"]), 4
            )
        concept_transfer[cname] = row

    zero_train_overlap = bool(
        int(ds["overlap_with_eval_and_calib_fen4"]) == 0
        and int(ds["overlap_with_eval_and_calib_placement"]) == 0
    )

    return {
        "sae_training_dataset": {
            "n_train": int(ds["n_train"]),
            "phase_counts": {str(k): int(v) for k, v in ds["phase_counts"].items()},
            "overlap_with_eval_and_calib_fen4": int(ds["overlap_with_eval_and_calib_fen4"]),
            "overlap_with_eval_and_calib_placement": int(
                ds["overlap_with_eval_and_calib_placement"]
            ),
            "zero_overlap_verified": zero_train_overlap,
        },
        "sae_architecture_and_training": {
            "d_in": int(train["d_in"]),
            "n_latents": int(train["n_latents"]),
            "expansion_factor": int(train["n_latents"]) // int(train["d_in"]),
            "k": int(train["k"]),
            "epochs": int(train["epochs"]),
            "n_train_tokens": int(train["n_train_tokens"]),
            "train_r2": round(float(train["train_r2"]), 4),
            "train_cosine": round(float(train["train_cosine"]), 4),
            "train_dead_latent_frac": float(train["train_dead_latent_frac"]),
            "train_l0_mean": round(float(train["train_l0_mean"]), 2),
        },
        "ouro_halt_native_eval": {
            "n_eval_boards": int(native["n_eval_boards"]),
            "n_eval_tokens": int(native["n_eval_tokens"]),
            "r2": round(float(native["reconstruction"]["r2"]), 4),
            "cosine": round(float(native["reconstruction"]["cosine"]), 4),
            "relative_l2": round(float(native["reconstruction"]["relative_l2"]), 4),
            "dead_latent_frac": float(native["dead_latent_frac"]),
            "l0_mean": round(float(native["l0_mean"]), 2),
        },
        "platos_key_1m_mup_to_ouro": {
            "method": str(pk["method"]),
            "d_donor": int(pk["d_donor"]),
            "d_recipient": int(pk["d_recipient"]),
            "scale": round(float(pk["scale"]), 6),
            "fit_r2": round(float(pk["fit_r2"]), 4),
            "fit_cosine": round(float(pk["fit_cosine"]), 4),
            "eval_state_r2": round(float(pk["eval_state_r2"]), 4),
            "eval_state_cosine": round(float(pk["eval_state_cosine"]), 4),
            "orthogonality_error": float(pk["orthogonality_error"]),
            "ortho_verified_le_1e12": bool(pk["ortho_verified_le_1e12"]),
        },
        "reconstruction_transfer": {
            "ouro_native_r2": round(ouro_r2, 4),
            "platos_key_r2": round(plato_r2, 4),
            "platos_key_native_space_r2": round(float(rec["platos_key_native_space_r2"]), 4),
            "native_r2_retention_pct": round(native_retention_pct, 2),
            "platos_key_cosine": round(float(rec["platos_key_cosine"]), 4),
            "platos_key_dead_latent_frac": float(rec["platos_key_dead_latent_frac"]),
            "platos_key_l0_mean": round(float(rec["platos_key_l0_mean"]), 4),
            "unaligned_r2": round(float(rec["unaligned_r2"]), 4),
            "unaligned_cosine": round(float(rec["unaligned_cosine"]), 4),
            "unaligned_dead_latent_frac": float(rec["unaligned_dead_latent_frac"]),
            "haar5_r2_mean": round(float(rec["haar5_r2_mean"]), 4),
            "haar5_r2_std": round(float(rec["haar5_r2_std"]), 4),
            "haar5_cosine_mean": round(float(rec["haar5_cosine_mean"]), 4),
            "haar5_dead_latent_frac_mean": float(rec["haar5_dead_latent_frac_mean"]),
            "delta_r2_plato_minus_unaligned": round(
                float(rec["delta_r2_plato_minus_unaligned"]), 4
            ),
            "delta_r2_plato_minus_haar": round(float(rec["delta_r2_plato_minus_haar"]), 4),
        },
        "concept_auroc_transfer": concept_transfer,
        "significant_concept_count": sum(
            1 for v in concept_transfer.values() if v["statistically_significant_mw_p05"]
        ),
        "total_concepts": len(concept_transfer),
        "all_concepts_beat_unaligned_and_haar": all(
            v["delta_plato_minus_unaligned"] > 0.0 and v["delta_plato_minus_haar"] > 0.0
            for v in concept_transfer.values()
        ),
        "zero_dead_latents_platos_key": float(rec["platos_key_dead_latent_frac"]) == 0.0,
    }


def run_interp54_analysis(
    *,
    phase34_summary_path: Path,
    strict_integrity_check: bool = True,
) -> dict[str, Any]:
    """Run the deterministic INTERP #54 audit on the Phase 34 summary JSON."""
    raw = json.loads(phase34_summary_path.read_text(encoding="utf-8"))
    meta_raw = raw.get("metadata", {})
    ds_raw = meta_raw.get("dataset", {})

    part_a = analyze_cross_arch_safety_steering(phase34_summary=raw)
    part_b = analyze_universal_safety_sae_transfer(phase34_summary=raw)

    overlap_fen4 = int(ds_raw.get("overlap_fen4", 0))
    overlap_place = int(ds_raw.get("overlap_placement", 0))
    zero_eval_calib_overlap = overlap_fen4 == 0 and overlap_place == 0
    zero_sae_train_overlap = bool(part_b["sae_training_dataset"]["zero_overlap_verified"])
    all_ortho = bool(
        part_a["platos_key_50m_ouro_to_mup"]["all_ortho_verified"]
        and part_b["platos_key_1m_mup_to_ouro"]["ortho_verified_le_1e12"]
    )

    if strict_integrity_check:
        if not zero_eval_calib_overlap:
            raise ValueError(
                f"Eval/calib overlap detected: fen4={overlap_fen4}, placement={overlap_place}"
            )
        if not zero_sae_train_overlap:
            raise ValueError("SAE training dataset overlaps with eval/calib splits.")
        if not all_ortho:
            raise ValueError("Plato's Key orthogonality tolerance (> 1e-12) violated.")

    return {
        "study_id": "INTERP_54",
        "phase": "Phase 34",
        "study_name": str(raw.get("study", "phase34_sota_safety_steering_sae")),
        "metadata": {
            "stockfish_version": str(meta_raw.get("stockfish_version", "Stockfish 17.1")),
            "stockfish_depth": int(meta_raw.get("stockfish_depth", 12)),
            "blunder_threshold_cp": float(meta_raw.get("blunder_threshold_cp", 100.0)),
            "good_move_threshold_cp": float(meta_raw.get("good_move_threshold_cp", 50.0)),
            "sharp_gap_threshold_cp": float(meta_raw.get("sharp_gap_threshold_cp", 150.0)),
            "seed": int(meta_raw.get("seed", 33)),
            "dataset": {
                "source_pgn": str(ds_raw.get("source_pgn", "")),
                "n_eval": int(ds_raw.get("n_eval", part_a["n_eval"])),
                "eval_phase_counts": ds_raw.get("eval_phase_counts", {}),
                "n_calib": int(ds_raw.get("n_calib", part_a["n_calib"])),
                "calib_phase_counts": ds_raw.get("calib_phase_counts", {}),
                "n_sae_train": int(part_b["sae_training_dataset"]["n_train"]),
                "overlap_fen4": overlap_fen4,
                "overlap_placement": overlap_place,
                "sae_train_overlap_fen4": int(
                    part_b["sae_training_dataset"]["overlap_with_eval_and_calib_fen4"]
                ),
                "sae_train_overlap_placement": int(
                    part_b["sae_training_dataset"]["overlap_with_eval_and_calib_placement"]
                ),
            },
        },
        "part_a_cross_arch_safety_steering": part_a,
        "part_b_universal_safety_sae": part_b,
        "integrity": {
            "zero_eval_calib_overlap": zero_eval_calib_overlap,
            "zero_sae_train_overlap": zero_sae_train_overlap,
            "all_platos_key_ortho_verified": all_ortho,
            "max_ortho_err": max(
                float(part_a["platos_key_50m_ouro_to_mup"]["max_ortho_err"]),
                float(part_b["platos_key_1m_mup_to_ouro"]["orthogonality_error"]),
            ),
        },
    }


def build_interp54_markdown_report(summary: dict[str, Any]) -> str:
    """Render a concise markdown summary of INTERP #54."""
    meta = summary["metadata"]
    ds = meta["dataset"]
    pa = summary["part_a_cross_arch_safety_steering"]
    pb = summary["part_b_universal_safety_sae"]
    integ = summary["integrity"]

    cal_r4 = pa["v_safe_calibration"]["by_tap"]["r4"]
    cal_r8 = pa["v_safe_calibration"]["by_tap"]["r8"]
    pk50_r4 = pa["platos_key_50m_ouro_to_mup"]["r4"]
    pk50_r8 = pa["platos_key_50m_ouro_to_mup"]["r8"]
    ca_r8 = pa["cross_arch_r8_directional_highlights"]
    hv_in = pa["honest_verdict"]["in_architecture"]
    hv_cr = pa["honest_verdict"]["cross_architecture"]

    sae_arch = pb["sae_architecture_and_training"]
    rec = pb["reconstruction_transfer"]
    ct = pb["concept_auroc_transfer"]
    ic = ct["in_check"]
    ep = ct["piece_en_prise"]
    st = ct["sharp_tactical_position"]
    mb = ct["model_blunder"]

    return "\n".join(
        [
            "# INTERP #54 — Phase 34 Seal: Universal Cross-Architecture Top-K Safety SAE & Zero-Shot Safety Steering Audit",
            "",
            (
                f"- **Integrity & Splits (`{meta['stockfish_version']} d={meta['stockfish_depth']}`):** "
                f"`N_calib = {ds['n_calib']}`, `N_eval = {ds['n_eval']}`, `N_sae_train = {ds['n_sae_train']}` "
                f"(`0` FEN4 & placement overlap, `max_ortho_err = {integ['max_ortho_err']:.3e}`)."
            ),
            (
                f"- **Part B — Universal Cross-Arch Top-K Safety SAE (`{sae_arch['d_in']} -> {sae_arch['n_latents']}, k={sae_arch['k']}`):** "
                f"Trained on `loop_1m_ouro_halt` (`train R^2 = {sae_arch['train_r2']:.4f}`, "
                f"native eval `R^2 = {rec['ouro_native_r2']:.4f}`), zero-shot Plato's Key transfer from "
                f"`loop_1m_mup_scaled` achieves **`R^2 = {rec['platos_key_r2']:.4f}`** "
                f"(**`{rec['native_r2_retention_pct']:.1f}%`** native retention, "
                f"`cos = {rec['platos_key_cosine']:.4f}`, **`{rec['platos_key_dead_latent_frac'] * 100:.1f}%`** dead latents) "
                f"vs. Unaligned `{rec['unaligned_r2']:.4f}` (`{rec['unaligned_dead_latent_frac'] * 100:.2f}%` dead) "
                f"and 5-seed Haar `{rec['haar5_r2_mean']:.4f}`."
            ),
            (
                f"- **Part B — Zero-Shot Monosemantic Concept Transfer (Exact Feature IDs):** "
                f"`#{ic['feature_id']} in_check` **`{ic['platos_key_auroc']:.4f}`** (`p = {ic['platos_key_mw_p']:.3g}`, vs. Unaligned `{ic['unaligned_auroc']:.2f}` / Haar `{ic['haar5_auroc_mean']:.4f}`); "
                f"`#{ep['feature_id']} piece_en_prise` **`{ep['platos_key_auroc']:.4f}`** (`p = {ep['platos_key_mw_p']:.3g}`, vs. `{ep['unaligned_auroc']:.2f}` / `{ep['haar5_auroc_mean']:.4f}`); "
                f"`#{st['feature_id']} sharp_tactical_position` **`{st['platos_key_auroc']:.4f}`** (`p = {st['platos_key_mw_p']:.4g}`, vs. `{st['unaligned_auroc']:.2f}` / `{st['haar5_auroc_mean']:.4f}`); "
                f"`#{mb['feature_id']} model_blunder` `{mb['platos_key_auroc']:.4f}` (`p = {mb['platos_key_mw_p']:.4g}` n.s. on `{mb['n_mup_blunders']}` blunders, vs. `{mb['unaligned_auroc']:.2f}` / `{mb['haar5_auroc_mean']:.4f}`)."
            ),
            (
                f"- **Part A — Safety Direction & Zero-Shot Cross-Arch Steering (`ouro_halt -> loop_50m_mup_scaled`):** "
                f"`v_safe` calib blunder AUROC `{cal_r4['calib_blunder_auroc']:.4f}` (`r=4`) / `{cal_r8['calib_blunder_auroc']:.4f}` (`r=8`); "
                f"Plato's Key `eval R^2` `{pk50_r4['eval_r2']:.4f}` (`r=4`) / `{pk50_r8['eval_r2']:.4f}` (`r=8`). "
                f"Cross-arch `r=8` (`beta = 0 -> 0.05 -> 0.15 -> 0.30`) lowers ACPL monotonically "
                f"`{' -> '.join(f'{x:.2f}' for x in ca_r8['acpl_trajectory_0_to_030'])} cp` "
                f"and blunders `{'% -> '.join(f'{x:.2f}' for x in ca_r8['blunder_rate_trajectory_0_to_030'])}%` "
                f"vs. negative-`beta` `-0.15` harm (`{ca_r8['negative_beta_neg015_acpl_cp']:.2f} cp`) and Haar control "
                f"(`{ca_r8['best_beta_030_haar5_acpl_mean']:.2f} cp`), but **honest statistical verdict** is "
                f"`{hv_cr['verdict']}` (cross-arch Wilcoxon `p = {hv_cr['best_wilcoxon_p_vs_control']:.4g}` vs. Haar / "
                f"`p = {hv_cr['best_wilcoxon_p_vs_unsteered']:.4g}` vs. unsteered; in-arch `{hv_in['verdict']}` "
                f"`p = {hv_in['best_wilcoxon_p_vs_unsteered']:.4g}` / `{hv_in['best_wilcoxon_p_vs_control']:.4g}`) "
                f"due to `<= {hv_cr['max_move_flip_rate_pct']:.2f}%` move flips under spatially-uniform steering on `N={ds['n_eval']}`."
            ),
        ]
    )
