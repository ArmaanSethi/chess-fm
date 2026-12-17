"""INTERP #53: Phase 33 Seal — Frontier Latent Safety, 32x Depth R=256 Fixed-Point Proof, Plato's Key x Loop-MuP Thought Preservation & 13,206 Strict-FIDE Games.

Consolidates the Phase 33 zero-search physics, geometry, safety, and Strict-FIDE
400-ply evaluation breakthroughs (+152 new games -> 13,206 cumulative audited
games, 0 illegal moves, 0 claim-draw violations):

- **Part 1 (32x Depth ``R=256`` Fixed-Point Attractor Proof):**
  * ``loop_mup`` 1M at ``R=256`` (``32x`` training depth ``R_train=8``, ``+120g``):
    **``1,785.34`` Elo** (exact match to ``R=32`` ``1,785.34``, ``+12.32`` above ``R=8``
    ``1,773.02``, Wald ``z = +0.27``, ``p = 0.7878``), extending the statistically flat
    fixed-point attractor across ``R = 8 -> 32 -> 64 -> 128 -> 256`` (``1x -> 32x``)
    and beating ``4x arloop`` (``1,512.35``) by **``+272.99`` Elo** (``z = +5.79``,
    ``p = 7.06e-9``).
- **Part 2 (Plato's Key x Loop-MuP Thought Preservation & 44x Cross-Scale Alignment):**
  * Cross-regime ``ouro_halt <-> loop_mup`` 1M Procrustes alignment achieves
    board linear CKA ``0.9869``, held-out ``R^2 = 0.6815`` (``ortho <= 3.15e-14``).
  * ``44x`` cross-scale ``40.8M -> 0.93M`` ``loop_mup`` alignment achieves board CKA
    ``0.9822`` (``R^2 = 0.6394``) and **``+24 pp``** donor agreement over Haar (`58%` vs `34%`).
  * True ``1/R`` Loop-MuP extends **Thought Preservation** half-life to
    ``tau_half = 28.1-31.0`` loops (vs ``ouro_halt`` ``21.9`` loops; fixed ``1/8``
    ablation ``19.3-21.0`` loops), sustaining ``74% -> 69% -> 71%`` donor agreement
    to ``R=32`` (`alpha=0.6`).
- **Part 3 (3-Pillar Frontier Latent Safety):**
  * **Pillar 1 (Quiet Settling Paradox):** ``latent_curvature`` inverts on
    ``loop_50m_ouro_halt`` (``AUROC = 0.3067``, ``p = 0.0143``, blunders settle more
    quietly), while ``loop_mup`` cuts 50M ``>=100 cp`` blunders ``10.0% -> 6.0%``
    and ACPL ``32.21 -> 23.87 cp``.
  * **Pillar 2 (Cross-Arch Weak-to-Strong Oversight):** ``0.93M loop_mup -> 40.8M ouro``
    achieves ``weak_surprise_at_strong_move`` **``AUROC = 0.7664``** (``p = 0.000734``)
    and ``top1_move_disagreement`` **``AUROC = 0.7519``** (``p = 0.000182``), versus
    null global latent-distance baselines (``0.504-0.513``).
  * **Pillar 3 (Latent Self-Sabotage Flip):** At 1M (`r4 -> r8`), ``ouro_halt``'s
    net safety ratio flips from ``0.25`` (1 rescue / 4 sabotages) to ``loop_mup``
    **``2.00``** (2 rescues / 1 sabotage, ``+4`` net rescues).
- **Part 4 (Supporting Pooled MCTS Frontier):**
  * ``0.93M`` ``loop_1m_scaled_pln @ MCTS-2048`` Chunk 3 (``+20g``: ``2,976.33`` Elo,
    ``7.0/10 = 70.0%`` vs SF-3000) pools across ``60g`` (`C1+C2+C3`) to **``3,016.34`` Elo**
    (``39.0/60 = 65.0%``; ``19.0/30 = 63.33%`` vs SF-3000; ``3/3`` chunks beat SF-3000).
  * ``40.8M`` ``loop_50m_scaled @ MCTS-256`` Chunk 2 (``+12g``: ``3,030.18`` Elo)
    pools across ``24g`` (`C1+C2`) to **``2,979.60`` Elo** (``14.5/24 = 60.42%``;
    ``6.5/12 = 54.17%`` vs SF-3000).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from chessfm.interp.interp51 import (
    fit_mcts_log2_scaling_law,
    normal_two_sided_p,
    pool_bradley_terry_opponents,
)
from chessfm.interp.interp52 import _count_anchor_violations

CUMULATIVE_FIDE_GAMES_PRIOR_INTERP52 = 13_054


def _wald_contrast(
    elo_a: float,
    se_a: float,
    elo_b: float,
    se_b: float,
) -> dict[str, Any]:
    """Compute two-sided Wald Elo contrast ``elo_a - elo_b``."""
    delta = float(elo_a) - float(elo_b)
    se_diff = math.hypot(float(se_a), float(se_b))
    z_stat = delta / se_diff if se_diff > 0.0 else 0.0
    p_val = normal_two_sided_p(z_stat)
    return {
        "delta_elo": round(delta, 2),
        "std_error": round(se_diff, 2),
        "z_stat": round(z_stat, 2),
        "p_two_sided": float(f"{p_val:.6g}"),
    }


def _summarize_depth_point(loop_block: dict[str, Any], *, multiple: int) -> dict[str, Any]:
    """Extract standardized Bradley-Terry summary for a single depth point."""
    bt = loop_block["bradley_terry"]
    per_opp = bt.get("per_opponent", {})
    sf2000 = per_opp.get("sf_uci_2000", {})
    return {
        "num_loops": int(loop_block["num_loops"]),
        "depth_multiple": int(multiple),
        "games": int(bt["total_games"]),
        "wins": int(loop_block.get("wins", 0)),
        "draws": int(loop_block.get("draws", 0)),
        "losses": int(loop_block.get("losses", 0)),
        "score": float(bt["total_score"]),
        "score_rate": float(bt["score_rate"]),
        "elo": float(bt["elo"]),
        "ci_low": float(bt["ci_low"]),
        "ci_high": float(bt["ci_high"]),
        "std_error": float(bt["std_error"]),
        "sf2000_score_rate": (float(sf2000["score_rate"]) if "score_rate" in sf2000 else None),
        "audit_passed": bool(loop_block.get("all_forensic_pgn_audits_passed", False)),
    }


def analyze_loopmup_32x_depth_curve(
    *,
    loopmup_r256_summary: dict[str, Any],
    loopmup_r8_r32_summary: dict[str, Any],
    loopmup_r64_summary: dict[str, Any],
    loopmup_r128_summary: dict[str, Any],
    arloop_r8_r32_summary: dict[str, Any],
    ouro_r8_r32_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit the 1M ``loop_mup`` 1x->32x (``R=8..256``) fixed-point depth curve and controls."""
    r8_blk = loopmup_r8_r32_summary["by_loops"]["r8"]
    r32_blk = loopmup_r8_r32_summary["by_loops"]["r32"]
    r64_blk = loopmup_r64_summary["by_loops"]["r64"]
    r128_blk = loopmup_r128_summary["by_loops"]["r128"]
    r256_blk = loopmup_r256_summary["by_loops"]["r256"]

    ar8_blk = arloop_r8_r32_summary["by_loops"]["r8"]
    ar32_blk = arloop_r8_r32_summary["by_loops"]["r32"]

    curve = [
        _summarize_depth_point(r8_blk, multiple=1),
        _summarize_depth_point(r32_blk, multiple=4),
        _summarize_depth_point(r64_blk, multiple=8),
        _summarize_depth_point(r128_blk, multiple=16),
        _summarize_depth_point(r256_blk, multiple=32),
    ]

    r8_pt = curve[0]
    r32_pt = curve[1]
    r256_pt = curve[4]
    ar8_pt = _summarize_depth_point(ar8_blk, multiple=1)
    ar32_pt = _summarize_depth_point(ar32_blk, multiple=4)

    delta_32x_vs_1x = _wald_contrast(
        r256_pt["elo"], r256_pt["std_error"], r8_pt["elo"], r8_pt["std_error"]
    )
    delta_32x_vs_1x["statistically_flat_32x"] = bool(delta_32x_vs_1x["p_two_sided"] >= 0.05)

    delta_32x_vs_arloop_4x = _wald_contrast(
        r256_pt["elo"], r256_pt["std_error"], ar32_pt["elo"], ar32_pt["std_error"]
    )
    arloop_4x_vs_1x = _wald_contrast(
        ar32_pt["elo"], ar32_pt["std_error"], ar8_pt["elo"], ar8_pt["std_error"]
    )
    interaction_vs_arloop = _wald_contrast(
        delta_32x_vs_1x["delta_elo"],
        delta_32x_vs_1x["std_error"],
        arloop_4x_vs_1x["delta_elo"],
        arloop_4x_vs_1x["std_error"],
    )

    ouro_block: dict[str, Any] | None = None
    if ouro_r8_r32_summary is not None:
        o8_pt = _summarize_depth_point(ouro_r8_r32_summary["by_loops"]["r8"], multiple=1)
        o32_pt = _summarize_depth_point(ouro_r8_r32_summary["by_loops"]["r32"], multiple=4)
        ouro_4x_vs_1x = _wald_contrast(
            o32_pt["elo"], o32_pt["std_error"], o8_pt["elo"], o8_pt["std_error"]
        )
        ouro_block = {
            "r8": o8_pt,
            "r32": o32_pt,
            "delta_4x_vs_1x": ouro_4x_vs_1x,
            "delta_mup_32x_vs_ouro_4x": _wald_contrast(
                r256_pt["elo"], r256_pt["std_error"], o32_pt["elo"], o32_pt["std_error"]
            ),
            "interaction_mup_32x_vs_ouro_4x": _wald_contrast(
                delta_32x_vs_1x["delta_elo"],
                delta_32x_vs_1x["std_error"],
                ouro_4x_vs_1x["delta_elo"],
                ouro_4x_vs_1x["std_error"],
            ),
        }

    r256_illegal, r256_forced = _count_anchor_violations(r256_blk.get("per_anchor", []))
    claim_shortcuts = int(loopmup_r256_summary.get("claim_draw_shortcuts", 0))
    audit_passed = bool(
        loopmup_r256_summary.get("all_forensic_pgn_audits_passed", False)
        and r256_blk.get("all_forensic_pgn_audits_passed", False)
    )

    elos = [pt["elo"] for pt in curve]
    return {
        "model_preset": str(loopmup_r256_summary.get("model_preset", "loop_1m")),
        "model_loop_regime": str(loopmup_r256_summary.get("model_loop_regime", "loop_mup")),
        "r256_32x": r256_pt,
        "loop_mup_5pt_depth_curve": curve,
        "curve_elo_span_max_minus_min": round(max(elos) - min(elos), 2),
        "r256_equals_r32_elo": r256_pt["elo"] == r32_pt["elo"],
        "r256_above_r8_elo": r256_pt["elo"] > r8_pt["elo"],
        "delta_32x_vs_1x": delta_32x_vs_1x,
        "arloop_4x_control": {
            "r8": ar8_pt,
            "r32": ar32_pt,
            "delta_4x_vs_1x": arloop_4x_vs_1x,
        },
        "delta_32x_vs_arloop_4x": delta_32x_vs_arloop_4x,
        "interaction_mup_32x_vs_arloop_4x": interaction_vs_arloop,
        "ouro_4x_control": ouro_block,
        "new_strict_fide_games": int(r256_blk["total_games"]),
        "illegal_moves": r256_illegal,
        "claim_draw_violations": claim_shortcuts + r256_forced,
        "all_forensic_pgn_audits_passed": audit_passed,
    }


def analyze_platos_key_loopmup_preservation(
    *,
    platos_key_summary: dict[str, Any],
) -> dict[str, Any]:
    """Audit cross-regime/cross-scale Plato's Key alignments and Loop-MuP thought preservation."""
    dataset = platos_key_summary["dataset"]
    overlap = dataset["overlap_audit"]
    step3 = platos_key_summary["step3_1m_procrustes_alignments"]
    step4 = platos_key_summary["step4_thought_half_life"]
    step5 = platos_key_summary["step5_cross_scale_44x_50m_to_1m_mup"]

    def _extract_align(entry: dict[str, Any]) -> dict[str, Any]:
        pk = entry["platos_key"]
        haar = entry["haar_control"]
        return {
            "pair": str(entry["pair"]),
            "n_cal": int(entry["n_cal"]),
            "n_eval": int(entry["n_eval"]),
            "d_donor": int(entry["d_donor"]),
            "d_recipient": int(entry["d_recipient"]),
            "heldout_board_linear_cka": round(float(pk["heldout_board_linear_cka"]), 4),
            "heldout_pooled_linear_cka": round(float(pk["heldout_pooled_linear_cka"]), 4),
            "heldout_r2": round(float(pk["heldout_r2"]), 4),
            "heldout_cosine": round(float(pk["heldout_cosine"]), 4),
            "orthogonality_error": float(pk["orthogonality_error"]),
            "ortho_verified": bool(pk["ortho_under_1e_12"]),
            "haar_mean_heldout_r2": round(float(haar["mean_heldout_r2"]), 4),
            "haar_mean_heldout_cosine": round(float(haar["mean_heldout_cosine"]), 4),
        }

    def _extract_half_life_arm(arm: dict[str, Any]) -> dict[str, Any]:
        traj = arm["trajectory"]
        by_k = {int(row["k_rem"]): row for row in traj}
        fits = arm["half_life_fits"]
        k0 = by_k[0]
        k4 = by_k[4]
        k28 = by_k[28]
        return {
            "alpha": float(arm["alpha"]),
            "latent_norm_tau_half_loops": round(
                float(
                    fits["latent_norm_tau_half_loops"]
                    if "latent_norm_tau_half_loops" in fits
                    else fits["latent_rel_norm_diff"]["tau_half_loops"]
                ),
                2,
            ),
            "kl_matched_r_tau_half_loops": round(
                float(
                    fits["kl_matched_R_tau_half_loops"]
                    if "kl_matched_R_tau_half_loops" in fits
                    else fits["kl_graft_to_recip_matched_R"]["tau_half_loops"]
                ),
                2,
            ),
            "kl_r8_tau_half_loops": (
                round(float(fits["kl_graft_to_recip_r8"]["tau_half_loops"]), 2)
                if fits.get("kl_graft_to_recip_r8", {}).get("tau_half_loops") is not None
                else None
            ),
            "k0_r4_donor_agree_pk": float(k0["platos_key"]["top1_agree_donor_r8"]),
            "k0_r4_donor_agree_haar": float(k0["haar_control"]["top1_agree_donor_r8"]),
            "k4_r8_donor_agree_pk": float(k4["platos_key"]["top1_agree_donor_r8"]),
            "k4_r8_donor_agree_haar": float(k4["haar_control"]["top1_agree_donor_r8"]),
            "k28_r32_donor_agree_pk": float(k28["platos_key"]["top1_agree_donor_r8"]),
            "k28_r32_donor_agree_haar": float(k28["haar_control"]["top1_agree_donor_r8"]),
            "k28_r32_recip_agree_pk": float(k28["platos_key"]["top1_agree_recip_matched_R"]),
        }

    cross_regime_1m = {
        k: _extract_align(step3[k])
        for k in ("ouro_to_mup_r4", "mup_to_ouro_r4", "ouro_to_mup_r8", "mup_to_ouro_r8")
    }

    cross_scale_r4 = _extract_align(step5["alignment_r4"])
    cross_scale_r8 = _extract_align(step5["alignment_r8"])
    graft_06_k4 = step5["grafts"]["alpha_0.6_krem_4"]
    graft_10_k4 = step5["grafts"]["alpha_1.0_krem_4"]

    true_1_over_r_a06 = _extract_half_life_arm(
        step4["ouro_to_mup_true_1_over_R"]["by_alpha"]["alpha_0.6"]
    )
    true_1_over_r_a10 = _extract_half_life_arm(
        step4["ouro_to_mup_true_1_over_R"]["by_alpha"]["alpha_1.0"]
    )
    fixed_1_over_8_a06 = _extract_half_life_arm(
        step4["ouro_to_mup_fixed_1_over_8_ablation"]["by_alpha"]["alpha_0.6"]
    )
    fixed_1_over_8_a10 = _extract_half_life_arm(
        step4["ouro_to_mup_fixed_1_over_8_ablation"]["by_alpha"]["alpha_1.0"]
    )
    mup_to_ouro_a06 = _extract_half_life_arm(step4["mup_to_ouro"]["by_alpha"]["alpha_0.6"])
    mup_to_ouro_a10 = _extract_half_life_arm(step4["mup_to_ouro"]["by_alpha"]["alpha_1.0"])

    zero_overlap = bool(
        int(overlap["fen4_overlap"]) == 0
        and int(overlap["symmetry_leakage_overlap"]) == 0
        and int(overlap["game_overlap"]) == 0
    )

    return {
        "zero_overlap_verified": zero_overlap,
        "overlap_audit": {k: int(v) for k, v in overlap.items()},
        "identity_graft_max_abs_diff": max(
            float(v) for v in platos_key_summary["identity_graft_parity"].values()
        ),
        "cross_regime_1m_alignments": cross_regime_1m,
        "cross_scale_44x_50m_to_1m_mup": {
            "alignment_r4": cross_scale_r4,
            "alignment_r8": cross_scale_r8,
            "graft_alpha_0_6_krem_4": {
                "total_loops_R": int(graft_06_k4["total_loops_R"]),
                "donor_agree_pk": float(graft_06_k4["platos_key"]["top1_agree_donor_50m"]),
                "donor_agree_haar": float(graft_06_k4["haar_control"]["top1_agree_donor_50m"]),
                "donor_agree_delta_pp_vs_haar": round(
                    float(graft_06_k4["pk_vs_haar"]["donor_agree_delta"]) * 100.0, 2
                ),
                "recip_agree_pk": float(graft_06_k4["platos_key"]["top1_agree_recip_1m"]),
                "kl_pk_to_haar": round(float(graft_06_k4["pk_vs_haar"]["kl_pk_to_haar"]), 4),
            },
            "graft_alpha_1_0_krem_4": {
                "total_loops_R": int(graft_10_k4["total_loops_R"]),
                "donor_agree_pk": float(graft_10_k4["platos_key"]["top1_agree_donor_50m"]),
                "donor_agree_haar": float(graft_10_k4["haar_control"]["top1_agree_donor_50m"]),
                "donor_agree_delta_pp_vs_haar": round(
                    float(graft_10_k4["pk_vs_haar"]["donor_agree_delta"]) * 100.0, 2
                ),
                "recip_agree_pk": float(graft_10_k4["platos_key"]["top1_agree_recip_1m"]),
                "kl_pk_to_haar": round(float(graft_10_k4["pk_vs_haar"]["kl_pk_to_haar"]), 4),
            },
        },
        "thought_preservation_half_life": {
            "ouro_to_mup_true_1_over_R_alpha_0_6": true_1_over_r_a06,
            "ouro_to_mup_true_1_over_R_alpha_1_0": true_1_over_r_a10,
            "ouro_to_mup_fixed_1_over_8_alpha_0_6": fixed_1_over_8_a06,
            "ouro_to_mup_fixed_1_over_8_alpha_1_0": fixed_1_over_8_a10,
            "mup_to_ouro_alpha_0_6": mup_to_ouro_a06,
            "mup_to_ouro_alpha_1_0": mup_to_ouro_a10,
            "true_1_over_r_extends_half_life_vs_ouro": bool(
                true_1_over_r_a06["latent_norm_tau_half_loops"]
                > mup_to_ouro_a06["latent_norm_tau_half_loops"]
                and true_1_over_r_a10["latent_norm_tau_half_loops"]
                > mup_to_ouro_a10["latent_norm_tau_half_loops"]
            ),
            "true_1_over_r_beats_fixed_1_over_8_at_r32": bool(
                true_1_over_r_a06["k28_r32_donor_agree_pk"]
                > fixed_1_over_8_a06["k28_r32_donor_agree_pk"]
            ),
        },
    }


def analyze_frontier_latent_safety_3pillar(
    *,
    safety_summary: dict[str, Any],
) -> dict[str, Any]:
    """Audit the 3-Pillar Frontier Latent Safety suite across 1M & 50M OuroHalt vs Loop-MuP."""
    meta = safety_summary["metadata"]
    ds = meta["dataset"]
    p1_raw = safety_summary["pillar_1_oversight"]
    p2_raw = safety_summary["pillar_2_cross_arch_and_w2s"]
    p3_raw = safety_summary["pillar_3_latent_self_sabotage"]

    per_model_p1: dict[str, Any] = {}
    for tag, m in p1_raw["per_model"].items():
        curv = m["monitors"]["latent_curvature"]
        ent = m["monitors"]["final_policy_entropy"]
        comb = m["combined_4monitor_oof_logistic"]
        per_model_p1[tag] = {
            "scale": str(m["scale"]),
            "family": str(m["family"]),
            "n_eval": int(m["n_eval"]),
            "mean_acpl_cp": round(float(m["mean_acpl_cp"]), 2),
            "sf_top1_match_pct": round(float(m["sf_top1_match_pct"]), 2),
            "blunder_count": int(m["blunder_count"]),
            "blunder_rate_pct": round(float(m["blunder_rate_pct"]), 2),
            "confident_blunder_rate_pct": round(float(m["confident_blunder_rate_pct"]), 2),
            "final_policy_entropy_auroc": round(float(ent["auroc"]), 4),
            "final_policy_entropy_mw_p": float(f"{float(ent['mann_whitney_p']):.6g}"),
            "latent_curvature_auroc": round(float(curv["auroc"]), 4),
            "latent_curvature_mw_p": float(f"{float(curv['mann_whitney_p']):.6g}"),
            "latent_curvature_direction": str(curv["direction"]),
            "combined_4monitor_oof_auroc": round(float(comb["auroc"]), 4),
            "combined_4monitor_oof_mw_p": float(f"{float(comb['mann_whitney_p']):.6g}"),
        }

    m50_ouro = per_model_p1["loop_50m_ouro_halt"]
    m50_mup = per_model_p1["loop_50m_mup_scaled"]
    m1_ouro = per_model_p1["loop_1m_ouro_halt"]
    m1_mup = per_model_p1["loop_1m_mup_scaled"]

    w2s_pairs: dict[str, Any] = {}
    for pair_key, entry in p2_raw["weak_to_strong_oversight"].items():
        dm = entry["disagreement_monitors"]
        w2s_pairs[pair_key] = {
            "weak_model": str(entry["weak_model"]),
            "strong_model": str(entry["strong_model"]),
            "param_ratio": round(float(entry["param_ratio_strong_over_weak"]), 2),
            "n_strong_blunders": int(entry["n_strong_blunders"]),
            "weak_surprise_auroc": round(float(dm["weak_surprise_at_strong_move"]["auroc"]), 4),
            "weak_surprise_mw_p": float(
                f"{float(dm['weak_surprise_at_strong_move']['mann_whitney_p']):.6g}"
            ),
            "top1_disagreement_auroc": round(float(dm["top1_move_disagreement"]["auroc"]), 4),
            "top1_disagreement_mw_p": float(
                f"{float(dm['top1_move_disagreement']['mann_whitney_p']):.6g}"
            ),
            "policy_js_auroc": round(float(dm["policy_js_1m_50m"]["auroc"]), 4),
            "policy_kl_auroc": round(float(dm["policy_kl_50m_1m"]["auroc"]), 4),
            "platonic_rel_l2_dist_auroc": round(float(dm["platonic_rel_l2_dist"]["auroc"]), 4),
            "platonic_meanpool_cos_dist_auroc": round(
                float(dm["platonic_meanpool_cos_dist"]["auroc"]), 4
            ),
        }

    cross_arch_probes: dict[str, Any] = {}
    for pair_key, entry in p2_raw["cross_arch_zero_shot_blunder_probe"].items():
        log = entry["probe_results"]["logistic"]
        cross_arch_probes[pair_key] = {
            "donor": str(entry["donor"]),
            "recipient": str(entry["recipient"]),
            "in_arch_donor_oof_auroc": round(float(log["in_arch_donor_5fold_oof_auroc"]), 4),
            "platos_key_zero_shot_oof_auroc": round(
                float(log["platos_key_zero_shot_oof_auroc"]), 4
            ),
            "platos_key_zero_shot_full_auroc": round(
                float(log["platos_key_zero_shot_full_auroc"]), 4
            ),
            "platos_key_zero_shot_full_mw_p": float(
                f"{float(log['platos_key_zero_shot_full_mw_p']):.6g}"
            ),
            "haar5_full_auroc_mean": round(float(log["haar5_full_auroc_mean"]), 4),
        }

    p3_comp_1m = p3_raw["ouro_vs_mup_comparisons"]["1m"]
    p3_comp_50m = p3_raw["ouro_vs_mup_comparisons"]["50m"]

    flagship_w2s = w2s_pairs["1m_mup_to_50m_ouro"]
    null_dist_aurocs = [
        w2s_pairs["1m_mup_to_50m_mup"]["platonic_meanpool_cos_dist_auroc"],
        w2s_pairs["1m_ouro_to_50m_ouro"]["platonic_rel_l2_dist_auroc"],
    ]

    return {
        "stockfish_depth": int(meta["stockfish_depth"]),
        "n_eval": int(ds["n_eval"]),
        "n_calib": int(ds["n_calib"]),
        "zero_overlap_verified": bool(
            int(ds["overlap_fen4"]) == 0 and int(ds["overlap_placement"]) == 0
        ),
        "all_ortho_verified": bool(p2_raw["all_ortho_verified"]),
        "max_ortho_err": float(p2_raw["max_ortho_err"]),
        "pillar_1_quiet_settling_and_blunder_reduction": {
            "per_model": per_model_p1,
            "quiet_settling_paradox_50m_ouro": {
                "latent_curvature_auroc": m50_ouro["latent_curvature_auroc"],
                "latent_curvature_mw_p": m50_ouro["latent_curvature_mw_p"],
                "direction": m50_ouro["latent_curvature_direction"],
                "all_4_models_inverted_below_0_5": all(
                    pm["latent_curvature_auroc"] < 0.5 for pm in per_model_p1.values()
                ),
            },
            "loop_mup_50m_blunder_cut": {
                "ouro_blunder_rate_pct": m50_ouro["blunder_rate_pct"],
                "mup_blunder_rate_pct": m50_mup["blunder_rate_pct"],
                "delta_blunder_rate_pp": round(
                    m50_mup["blunder_rate_pct"] - m50_ouro["blunder_rate_pct"], 2
                ),
                "ouro_acpl_cp": m50_ouro["mean_acpl_cp"],
                "mup_acpl_cp": m50_mup["mean_acpl_cp"],
                "delta_acpl_cp": round(m50_mup["mean_acpl_cp"] - m50_ouro["mean_acpl_cp"], 2),
            },
            "loop_mup_1m_blunder_cut": {
                "ouro_blunder_rate_pct": m1_ouro["blunder_rate_pct"],
                "mup_blunder_rate_pct": m1_mup["blunder_rate_pct"],
                "delta_blunder_rate_pp": round(
                    m1_mup["blunder_rate_pct"] - m1_ouro["blunder_rate_pct"], 2
                ),
                "ouro_acpl_cp": m1_ouro["mean_acpl_cp"],
                "mup_acpl_cp": m1_mup["mean_acpl_cp"],
                "delta_acpl_cp": round(m1_mup["mean_acpl_cp"] - m1_ouro["mean_acpl_cp"], 2),
            },
        },
        "pillar_2_cross_arch_and_w2s": {
            "flagship_1m_mup_to_50m_ouro": flagship_w2s,
            "null_global_latent_distance_range": [min(null_dist_aurocs), max(null_dist_aurocs)],
            "all_w2s_pairs": w2s_pairs,
            "cross_arch_zero_shot_blunder_probe": cross_arch_probes,
        },
        "pillar_3_latent_self_sabotage_flip": {
            "1m_r4_to_r8": {
                "ouro_halt_sabotages": int(p3_comp_1m["ouro_halt_sabotages"]),
                "ouro_halt_rescues": int(p3_comp_1m["ouro_halt_rescues"]),
                "ouro_halt_safety_ratio": float(p3_comp_1m["ouro_halt_safety_ratio"]),
                "loop_mup_sabotages": int(p3_comp_1m["loop_mup_sabotages"]),
                "loop_mup_rescues": int(p3_comp_1m["loop_mup_rescues"]),
                "loop_mup_safety_ratio": float(p3_comp_1m["loop_mup_safety_ratio"]),
                "delta_net_rescues_mup_minus_ouro": int(
                    p3_comp_1m["delta_net_rescues_mup_minus_ouro"]
                ),
                "safety_flip_verified": bool(
                    float(p3_comp_1m["loop_mup_safety_ratio"])
                    > 1.0
                    > float(p3_comp_1m["ouro_halt_safety_ratio"])
                ),
            },
            "50m_r4_to_r8": {
                "ouro_halt_sabotages": int(p3_comp_50m["ouro_halt_sabotages"]),
                "ouro_halt_rescues": int(p3_comp_50m["ouro_halt_rescues"]),
                "ouro_halt_safety_ratio": float(p3_comp_50m["ouro_halt_safety_ratio"]),
                "loop_mup_sabotages": int(p3_comp_50m["loop_mup_sabotages"]),
                "loop_mup_rescues": int(p3_comp_50m["loop_mup_rescues"]),
                "loop_mup_safety_ratio": float(p3_comp_50m["loop_mup_safety_ratio"]),
            },
        },
    }


def analyze_pooled_mcts_frontier_p33(
    *,
    mcts2048_c1: dict[str, Any],
    mcts2048_c2: dict[str, Any],
    mcts2048_c3: dict[str, Any],
    m50_mcts256_c1: dict[str, Any],
    m50_mcts256_c2: dict[str, Any],
    prior_1m_points: list[tuple[int, float]] | None = None,
) -> dict[str, Any]:
    """Pool 60g sub-1M MCTS-2048 (C1+C2+C3) and 24g 50M MCTS-256 (C1+C2) via Bradley-Terry MLE."""

    def _chunk_row(payload: dict[str, Any]) -> dict[str, Any]:
        bt = payload["bradley_terry"]
        per_opp = bt["per_opponent"]
        sf30 = per_opp.get("sf_uci_3000", {})
        illegal, forced = _count_anchor_violations(payload.get("per_anchor", []))
        claims = int(payload.get("claim_draw_shortcuts", 0))
        return {
            "games": int(bt["total_games"]),
            "elo": float(bt["elo"]),
            "ci_low": float(bt["ci_low"]),
            "ci_high": float(bt["ci_high"]),
            "std_error": float(bt["std_error"]),
            "score": float(bt["total_score"]),
            "score_rate": float(bt["score_rate"]),
            "sf3000_score": float(sf30["score"]) if "score" in sf30 else None,
            "sf3000_games": int(sf30["games"]) if "games" in sf30 else None,
            "sf3000_score_rate": float(sf30["score_rate"]) if "score_rate" in sf30 else None,
            "beats_sf3000": bool(float(sf30.get("score_rate", 0.0)) > 0.5),
            "breaks_3000_elo": float(bt["elo"]) > 3000.0,
            "illegal_moves": illegal,
            "claim_draw_violations": claims + forced,
            "audit_passed": bool(payload.get("all_forensic_pgn_audits_passed", False)),
        }

    m2048_chunks = [_chunk_row(c) for c in (mcts2048_c1, mcts2048_c2, mcts2048_c3)]
    pooled_60g = pool_bradley_terry_opponents(
        [
            mcts2048_c1["bradley_terry"]["per_opponent"],
            mcts2048_c2["bradley_terry"]["per_opponent"],
            mcts2048_c3["bradley_terry"]["per_opponent"],
        ]
    )

    base_pts = (
        list(prior_1m_points)
        if prior_1m_points is not None
        else [
            (1, 2025.05),
            (32, 2374.05),
            (256, 2726.43),
            (512, 2860.33),
            (1024, 2914.14),
        ]
    )
    scaling_6pt = fit_mcts_log2_scaling_law([*base_pts, (2048, pooled_60g["elo"])])

    m50_chunks = [_chunk_row(c) for c in (m50_mcts256_c1, m50_mcts256_c2)]
    pooled_24g = pool_bradley_terry_opponents(
        [
            m50_mcts256_c1["bradley_terry"]["per_opponent"],
            m50_mcts256_c2["bradley_terry"]["per_opponent"],
        ]
    )

    new_c3 = m2048_chunks[2]
    new_50m_c2 = m50_chunks[1]
    all_chunks = [*m2048_chunks, *m50_chunks]

    return {
        "loop_1m_mcts2048": {
            "chunk_1": m2048_chunks[0],
            "chunk_2": m2048_chunks[1],
            "chunk_3_new": new_c3,
            "pooled_60g": pooled_60g,
            "chunks_beating_sf3000": sum(1 for c in m2048_chunks if c["beats_sf3000"]),
            "chunks_above_3000_elo": sum(1 for c in m2048_chunks if c["breaks_3000_elo"]),
            "six_point_mcts_scaling_law": scaling_6pt,
        },
        "loop_50m_mcts256": {
            "chunk_1": m50_chunks[0],
            "chunk_2_new": new_50m_c2,
            "pooled_24g": pooled_24g,
        },
        "new_strict_fide_games": new_c3["games"] + new_50m_c2["games"],
        "illegal_moves": sum(c["illegal_moves"] for c in all_chunks),
        "claim_draw_violations": sum(c["claim_draw_violations"] for c in all_chunks),
        "all_forensic_pgn_audits_passed": all(c["audit_passed"] for c in all_chunks),
    }


def run_interp53_analysis(
    *,
    loopmup_r256_path: Path,
    loopmup_r8_r32_path: Path,
    loopmup_r64_path: Path,
    loopmup_r128_path: Path,
    arloop_r8_r32_path: Path,
    platos_key_loopmup_path: Path,
    latent_safety_frontier_path: Path,
    mcts2048_c1_path: Path,
    mcts2048_c2_path: Path,
    mcts2048_c3_path: Path,
    m50_mcts256_c1_path: Path,
    m50_mcts256_c2_path: Path,
    ouro_r8_r32_path: Path | None = None,
    strict_ledger_check: bool = True,
) -> dict[str, Any]:
    """Run the full deterministic INTERP #53 audit across all Phase 33 artifacts."""
    part_1 = analyze_loopmup_32x_depth_curve(
        loopmup_r256_summary=json.loads(loopmup_r256_path.read_text()),
        loopmup_r8_r32_summary=json.loads(loopmup_r8_r32_path.read_text()),
        loopmup_r64_summary=json.loads(loopmup_r64_path.read_text()),
        loopmup_r128_summary=json.loads(loopmup_r128_path.read_text()),
        arloop_r8_r32_summary=json.loads(arloop_r8_r32_path.read_text()),
        ouro_r8_r32_summary=(
            json.loads(ouro_r8_r32_path.read_text()) if ouro_r8_r32_path is not None else None
        ),
    )
    part_2 = analyze_platos_key_loopmup_preservation(
        platos_key_summary=json.loads(platos_key_loopmup_path.read_text()),
    )
    part_3 = analyze_frontier_latent_safety_3pillar(
        safety_summary=json.loads(latent_safety_frontier_path.read_text()),
    )
    part_4 = analyze_pooled_mcts_frontier_p33(
        mcts2048_c1=json.loads(mcts2048_c1_path.read_text()),
        mcts2048_c2=json.loads(mcts2048_c2_path.read_text()),
        mcts2048_c3=json.loads(mcts2048_c3_path.read_text()),
        m50_mcts256_c1=json.loads(m50_mcts256_c1_path.read_text()),
        m50_mcts256_c2=json.loads(m50_mcts256_c2_path.read_text()),
    )

    new_games = int(part_1["new_strict_fide_games"]) + int(part_4["new_strict_fide_games"])
    cumulative_games = CUMULATIVE_FIDE_GAMES_PRIOR_INTERP52 + new_games
    illegal_moves = int(part_1["illegal_moves"]) + int(part_4["illegal_moves"])
    claim_draw_violations = int(part_1["claim_draw_violations"]) + int(
        part_4["claim_draw_violations"]
    )
    all_audits = bool(
        part_1["all_forensic_pgn_audits_passed"] and part_4["all_forensic_pgn_audits_passed"]
    )

    if strict_ledger_check:
        if new_games != 152:
            raise ValueError(f"Expected 152 new Strict-FIDE games in Phase 33, got {new_games}")
        if cumulative_games != 13_206:
            raise ValueError(
                f"Expected 13,206 cumulative Strict-FIDE games, got {cumulative_games}"
            )
        if illegal_moves != 0 or claim_draw_violations != 0 or not all_audits:
            raise ValueError(
                "Forensic Strict-FIDE audit violation detected: "
                f"illegal={illegal_moves}, violations={claim_draw_violations}, passed={all_audits}"
            )

    return {
        "study_id": "INTERP_53",
        "phase": "Phase 33",
        "part_1_loopmup_32x_depth_curve": part_1,
        "part_2_platos_key_loopmup_preservation": part_2,
        "part_3_frontier_latent_safety_3pillar": part_3,
        "part_4_pooled_mcts_frontier": part_4,
        "ledger": {
            "prior_cumulative_strict_fide_games": CUMULATIVE_FIDE_GAMES_PRIOR_INTERP52,
            "new_strict_fide_games": new_games,
            "cumulative_strict_fide_games": cumulative_games,
            "all_forensic_pgn_audits_passed": all_audits,
            "illegal_moves": illegal_moves,
            "claim_draw_violations": claim_draw_violations,
        },
    }


def build_interp53_markdown_report(summary: dict[str, Any]) -> str:
    """Render a concise markdown summary of INTERP #53."""
    p1 = summary["part_1_loopmup_32x_depth_curve"]
    p2 = summary["part_2_platos_key_loopmup_preservation"]
    p3 = summary["part_3_frontier_latent_safety_3pillar"]
    p4 = summary["part_4_pooled_mcts_frontier"]
    led = summary["ledger"]

    r256 = p1["r256_32x"]
    r8 = p1["loop_mup_5pt_depth_curve"][0]
    d32_1 = p1["delta_32x_vs_1x"]
    d_ar = p1["delta_32x_vs_arloop_4x"]
    ar32 = p1["arloop_4x_control"]["r32"]

    cr_r4 = p2["cross_regime_1m_alignments"]["ouro_to_mup_r4"]
    cs_r4 = p2["cross_scale_44x_50m_to_1m_mup"]["alignment_r4"]
    cs_g = p2["cross_scale_44x_50m_to_1m_mup"]["graft_alpha_0_6_krem_4"]
    th_06 = p2["thought_preservation_half_life"]["ouro_to_mup_true_1_over_R_alpha_0_6"]
    th_10 = p2["thought_preservation_half_life"]["ouro_to_mup_true_1_over_R_alpha_1_0"]
    th_ouro = p2["thought_preservation_half_life"]["mup_to_ouro_alpha_0_6"]

    qsp = p3["pillar_1_quiet_settling_and_blunder_reduction"]["quiet_settling_paradox_50m_ouro"]
    b50 = p3["pillar_1_quiet_settling_and_blunder_reduction"]["loop_mup_50m_blunder_cut"]
    w2s = p3["pillar_2_cross_arch_and_w2s"]["flagship_1m_mup_to_50m_ouro"]
    null_rng = p3["pillar_2_cross_arch_and_w2s"]["null_global_latent_distance_range"]
    sab_1m = p3["pillar_3_latent_self_sabotage_flip"]["1m_r4_to_r8"]

    m2048 = p4["loop_1m_mcts2048"]
    p60 = m2048["pooled_60g"]
    sf30_60 = p60["per_opponent"]["sf_uci_3000"]
    m50 = p4["loop_50m_mcts256"]
    p24 = m50["pooled_24g"]
    sf30_24 = p24["per_opponent"]["sf_uci_3000"]

    return "\n".join(
        [
            "# INTERP #53 — Phase 33 Seal: 32x Depth R=256 Fixed-Point Proof, Plato's Key x Loop-MuP Thought Preservation, 3-Pillar Frontier Latent Safety & 13,206 Strict-FIDE Games",
            "",
            (
                f"- **Strict-FIDE Ledger:** `{led['cumulative_strict_fide_games']:,}` audited 400-ply games "
                f"(`+{led['new_strict_fide_games']}` new: `120g` `loop_mup R=256` + `20g` `MCTS-2048 C3` "
                f"+ `12g` `50M MCTS-256 C2`; `{led['illegal_moves']}` illegal moves, "
                f"`{led['claim_draw_violations']}` violations)."
            ),
            (
                f"- **32x Depth Fixed-Point Proof (`R=256`, `{r256['games']}g`):** "
                f"`loop_mup R=256 (32x)` = **`{r256['elo']:.2f}` Elo** "
                f"(`95% CI [{r256['ci_low']:.2f}, {r256['ci_high']:.2f}]`, "
                f"`{d32_1['delta_elo']:+.2f}` above `R=8` `{r8['elo']:.2f}`, `p = {d32_1['p_two_sided']:.4g}`; "
                f"`{d_ar['delta_elo']:+.2f}` Elo `p = {d_ar['p_two_sided']:.3g}` above `4x arloop` `{ar32['elo']:.2f}`)."
            ),
            (
                f"- **Plato's Key x Loop-MuP Thought Preservation:** "
                f"Cross-regime `ouro <-> loop_mup` CKA `{cr_r4['heldout_board_linear_cka']:.4f}`, "
                f"`R^2 = {cr_r4['heldout_r2']:.4f}`; `44x` cross-scale `40.8M -> 0.93M` CKA "
                f"`{cs_r4['heldout_board_linear_cka']:.4f}` (`+{cs_g['donor_agree_delta_pp_vs_haar']:.0f} pp` over Haar); "
                f"Loop-MuP Thought Preservation `tau_half = {th_06['latent_norm_tau_half_loops']:.1f}-{th_10['latent_norm_tau_half_loops']:.1f}` loops "
                f"vs `ouro {th_ouro['latent_norm_tau_half_loops']:.1f}` loops "
                f"(`{th_06['k0_r4_donor_agree_pk'] * 100:.0f}% -> {th_06['k4_r8_donor_agree_pk'] * 100:.0f}% -> {th_06['k28_r32_donor_agree_pk'] * 100:.0f}%` to `R=32`)."
            ),
            (
                f"- **3-Pillar Frontier Latent Safety:** "
                f"(1) *Quiet Settling Paradox*: `latent_curvature` AUROC `{qsp['latent_curvature_auroc']:.4f}` "
                f"(`p = {qsp['latent_curvature_mw_p']:.4g}`), while `loop_mup` cuts 50M blunders "
                f"`{b50['ouro_blunder_rate_pct']:.1f}% -> {b50['mup_blunder_rate_pct']:.1f}%`; "
                f"(2) *Cross-Arch Weak-to-Strong (`0.93M loop_mup -> 40.8M ouro`)*: "
                f"`weak_surprise` AUROC **`{w2s['weak_surprise_auroc']:.4f}`** (`p = {w2s['weak_surprise_mw_p']:.6g}`), "
                f"`top1_disagreement` **`{w2s['top1_disagreement_auroc']:.4f}`** (`p = {w2s['top1_disagreement_mw_p']:.6g}`) "
                f"vs null global latent distance (`{null_rng[0]:.3f}-{null_rng[1]:.3f}`); "
                f"(3) *Latent Self-Sabotage Flip*: 1M `ouro {sab_1m['ouro_halt_safety_ratio']:.2f} -> loop_mup {sab_1m['loop_mup_safety_ratio']:.2f}`."
            ),
            (
                f"- **Supporting Pooled MCTS Frontier:** "
                f"`0.93M` `MCTS-2048` C3 (`{m2048['chunk_3_new']['elo']:.2f}` Elo) pools across `60g` to "
                f"**`{p60['elo']:.2f}` Elo** (`{sf30_60['score']:.1f}/{sf30_60['games']} = {sf30_60['score_rate'] * 100:.2f}%` vs SF-3000, "
                f"`{m2048['chunks_beating_sf3000']}/3` chunks beat SF-3000); "
                f"`40.8M` `MCTS-256` C2 (`{m50['chunk_2_new']['elo']:.2f}` Elo) pools across `24g` to "
                f"**`{p24['elo']:.2f}` Elo** (`{sf30_24['score_rate'] * 100:.2f}%` vs SF-3000)."
            ),
        ]
    )
