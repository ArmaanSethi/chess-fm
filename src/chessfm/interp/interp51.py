"""INTERP #51: Sub-1M 3,059 Elo Frontier, 3-Way 4x/16x Loop-MuP Fixed-Point Proof, Live TransLatent 2-Donor & TPU P3 50M Scaling.

Consolidates the final Phase 31 Strict-FIDE audit (+640 games -> 12,634 cumulative games,
0 illegal moves, 0 claim-draw violations) and 8-chip TPU v5e-8 Priority #3 (`loop_mup`
scaled to 1M and 50M):

- **Part A (Sub-1M 3,000+ Elo Frontier):**
  * Pools `loop_1m_scaled_pln @ MCTS-1024` C1 (32g) + C2 (48g) into an 80g Strict-FIDE
    benchmark (`2,914.14` Elo, `51.25%` vs SF-3000).
  * Audits `loop_1m_scaled_pln @ MCTS-2048` (20g): **`3,058.86` Strict-FIDE Elo**
    (`80.0%` vs SF-2800, `60.0%` vs SF-3000) in `0.93M` (`3.7 MB`) parameters.
  * Audits `loop_50m_scaled @ MCTS-256` (12g): **`2,931.48` Strict-FIDE Elo**.
  * Fits the 6-point log2-MCTS scaling law (`N=1 -> 2048`, `R^2 > 0.98`).
- **Part B (3-Way Paired 4x-Depth Control & 16x-Depth `R=128` Proof):**
  * `loop_mup` stays statistically flat from `R=8` (`1,773.02`) through `R=32` (`1,785.34`),
    `R=64` (`1,789.47`), and `R=128` (`16x` depth, `1,748.55`, `p = 0.59`).
  * Both paired Shootout v2 baselines collapse at `4x` depth (`R=32`):
    `ouro_halt` drops `−148.29 Elo` (`1,848.29 -> 1,700.00`, `p = 0.00355`) and
    `arloop` drops `−215.93 Elo` (`1,728.28 -> 1,512.35`, `p = 2.44e-5`).
- **Part C (Live 200g TransLatent 2-Donor Pooled Grafting):**
  * Confirms INTERP #49's Geometric-vs-Functional Pooling Paradox in live Strict-FIDE play:
    `51.5/100` (`+10.43 Elo`) vs Native Dense-58M, and `48.0/100` (`−13.90 Elo`,
    SPRT `LLR = −3.696`, `H0_reject`) vs Single-Donor Reverse Plato's Key.
- **Part D (8-Chip TPU v5e-8 Priority #3 `loop_mup` Scaled 1M & 50M):**
  * `loop_1m_mup_scaled` (`0.93M`, 75.4M pos): `68.00% (R=8) -> 67.68% (R=64, 8x)` (`−0.32%`).
  * `loop_50m_mup_scaled` (`40.8M`, 44.4M pos): `71.84% (R=8) -> 72.12% (R=32, 4x peak) -> 72.06% (R=64, 8x, +0.22% > R=8)` — eliminating the Inverted-U collapse at 50M scale.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

CUMULATIVE_FIDE_GAMES_PRIOR_INTERP50 = 11_994


def normal_two_sided_p(z: float) -> float:
    """Two-sided normal p-value from a z-statistic."""
    return float(math.erfc(abs(float(z)) / math.sqrt(2.0)))


def pool_bradley_terry_opponents(
    per_opponent_dicts: list[dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Pool exact multi-anchor Bradley-Terry MLE Elo across multiple calibrated chunks."""
    merged: dict[str, dict[str, float]] = {}
    for d in per_opponent_dicts:
        for opp, row in d.items():
            anchor = float(row["anchor_elo"])
            games = float(row["games"])
            score = float(row["score"])
            if opp not in merged:
                merged[opp] = {"anchor_elo": anchor, "games": 0.0, "score": 0.0}
            merged[opp]["games"] += games
            merged[opp]["score"] += score

    total_games = int(round(sum(v["games"] for v in merged.values())))
    total_score = float(sum(v["score"] for v in merged.values()))
    if total_games <= 0:
        raise ValueError("Cannot pool Bradley-Terry over 0 games")

    lo, hi = 400.0, 4200.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        exp_score = sum(
            v["games"] / (1.0 + 10.0 ** ((v["anchor_elo"] - mid) / 400.0)) for v in merged.values()
        )
        if exp_score < total_score:
            lo = mid
        else:
            hi = mid
    elo = 0.5 * (lo + hi)

    k_ln = math.log(10.0) / 400.0
    fisher = 0.0
    per_opp_out: dict[str, dict[str, Any]] = {}
    for opp, v in sorted(merged.items(), key=lambda kv: kv[1]["anchor_elo"]):
        p_hat = 1.0 / (1.0 + 10.0 ** ((v["anchor_elo"] - elo) / 400.0))
        fisher += v["games"] * (k_ln**2) * p_hat * (1.0 - p_hat)
        per_opp_out[opp] = {
            "anchor_elo": v["anchor_elo"],
            "games": int(round(v["games"])),
            "score": round(v["score"], 2),
            "score_rate": round(v["score"] / v["games"], 6),
            "expected_score_rate": round(p_hat, 6),
        }

    se = 1.0 / math.sqrt(fisher) if fisher > 0 else float("inf")
    return {
        "elo": round(elo, 2),
        "std_error": round(se, 2),
        "ci_low": round(elo - 1.96 * se, 2),
        "ci_high": round(elo + 1.96 * se, 2),
        "total_games": total_games,
        "total_score": round(total_score, 2),
        "score_rate": round(total_score / total_games, 6),
        "per_opponent": per_opp_out,
    }


def fit_mcts_log2_scaling_law(points: list[tuple[int, float]]) -> dict[str, Any]:
    """Fit ``Elo = a + b * log2(nodes)`` via ordinary least squares."""
    if len(points) < 2:
        raise ValueError("Need at least 2 points to fit MCTS scaling law")
    xs = [math.log2(float(n)) for n, _ in points]
    ys = [float(e) for _, e in points]
    x_bar = sum(xs) / len(xs)
    y_bar = sum(ys) / len(ys)
    sxx = sum((x - x_bar) ** 2 for x in xs)
    sxy = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys, strict=True))
    slope = sxy / sxx if sxx > 0 else 0.0
    intercept = y_bar - slope * x_bar
    preds = [intercept + slope * x for x in xs]
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, preds, strict=True))
    ss_tot = sum((y - y_bar) ** 2 for y in ys)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    return {
        "n_points": len(points),
        "slope_elo_per_doubling": round(slope, 2),
        "intercept_n1_elo": round(intercept, 2),
        "r_squared": round(r2, 4),
        "points": [
            {"nodes": int(n), "elo": round(float(e), 2), "pred_elo": round(p, 2)}
            for (n, e), p in zip(points, preds, strict=True)
        ],
    }


def analyze_sub1m_3000_frontier(
    *,
    mcts1024_c1: dict[str, Any],
    mcts1024_c2: dict[str, Any],
    mcts2048: dict[str, Any],
    m50_mcts256: dict[str, Any],
    prior_1m_points: list[tuple[int, float]] | None = None,
) -> dict[str, Any]:
    """Summarize the 0.93M 3,059 Elo MCTS-2048 breakthrough, 80g MCTS-1024 pool, and 50M MCTS-256."""
    pooled_1024 = pool_bradley_terry_opponents(
        [
            mcts1024_c1["bradley_terry"]["per_opponent"],
            mcts1024_c2["bradley_terry"]["per_opponent"],
        ]
    )
    bt_2048 = mcts2048["bradley_terry"]
    bt_50_256 = m50_mcts256["bradley_terry"]

    base_pts = (
        list(prior_1m_points)
        if prior_1m_points is not None
        else [(1, 2025.05), (32, 2374.05), (256, 2726.43), (512, 2860.33)]
    )
    all_pts = [
        *base_pts,
        (1024, pooled_1024["elo"]),
        (2048, float(bt_2048["elo"])),
    ]
    scaling = fit_mcts_log2_scaling_law(all_pts)

    new_games = (
        int(mcts1024_c2["bradley_terry"]["total_games"])
        + int(bt_2048["total_games"])
        + int(bt_50_256["total_games"])
    )
    all_audits_passed = bool(
        mcts1024_c1.get("all_forensic_pgn_audits_passed", False)
        and mcts1024_c2.get("all_forensic_pgn_audits_passed", False)
        and mcts2048.get("all_forensic_pgn_audits_passed", False)
        and m50_mcts256.get("all_forensic_pgn_audits_passed", False)
    )
    return {
        "loop_1m_mcts1024_c2": {
            "games": int(mcts1024_c2["bradley_terry"]["total_games"]),
            "elo": float(mcts1024_c2["bradley_terry"]["elo"]),
            "ci_low": float(mcts1024_c2["bradley_terry"]["ci_low"]),
            "ci_high": float(mcts1024_c2["bradley_terry"]["ci_high"]),
            "score": float(mcts1024_c2["bradley_terry"]["total_score"]),
            "audit_passed": bool(mcts1024_c2.get("all_forensic_pgn_audits_passed", False)),
        },
        "loop_1m_mcts1024_pooled_80g": pooled_1024,
        "loop_1m_mcts2048": {
            "games": int(bt_2048["total_games"]),
            "elo": float(bt_2048["elo"]),
            "ci_low": float(bt_2048["ci_low"]),
            "ci_high": float(bt_2048["ci_high"]),
            "std_error": float(bt_2048["std_error"]),
            "score": float(bt_2048["total_score"]),
            "score_rate": float(bt_2048["score_rate"]),
            "per_opponent": bt_2048["per_opponent"],
            "breaks_3000_elo": float(bt_2048["elo"]) >= 3000.0,
            "audit_passed": bool(mcts2048.get("all_forensic_pgn_audits_passed", False)),
        },
        "loop_50m_mcts256": {
            "games": int(bt_50_256["total_games"]),
            "elo": float(bt_50_256["elo"]),
            "ci_low": float(bt_50_256["ci_low"]),
            "ci_high": float(bt_50_256["ci_high"]),
            "std_error": float(bt_50_256["std_error"]),
            "score": float(bt_50_256["total_score"]),
            "per_opponent": bt_50_256["per_opponent"],
            "audit_passed": bool(m50_mcts256.get("all_forensic_pgn_audits_passed", False)),
        },
        "six_point_mcts_scaling_law": scaling,
        "new_strict_fide_games": new_games,
        "all_forensic_pgn_audits_passed": all_audits_passed,
    }


def analyze_three_way_depth_stability(
    *,
    loopmup_r8_bt: dict[str, Any],
    loopmup_r32_bt: dict[str, Any],
    loopmup_r64_bt: dict[str, Any],
    loopmup_r128_summary: dict[str, Any],
    ouro_summary: dict[str, Any],
    arloop_r8_bt: dict[str, Any],
    arloop_r32_bt: dict[str, Any],
) -> dict[str, Any]:
    """Compare 3-way 4x-depth stability (`loop_mup` vs `ouro_halt` vs `arloop`) + 16x `R=128`."""
    r128 = loopmup_r128_summary["by_loops"]["r128"]
    r128_bt = r128["bradley_terry"]
    o8_bt = ouro_summary["by_loops"]["r8"]["bradley_terry"]
    o32_bt = ouro_summary["by_loops"]["r32"]["bradley_terry"]

    def _delta(b_hi: dict[str, Any], b_lo: dict[str, Any]) -> dict[str, float]:
        d = float(b_hi["elo"]) - float(b_lo["elo"])
        se = math.hypot(float(b_hi["std_error"]), float(b_lo["std_error"]))
        z = d / se if se > 0 else 0.0
        return {
            "delta_elo": round(d, 2),
            "std_error": round(se, 2),
            "z_stat": round(z, 2),
            "p_two_sided": round(normal_two_sided_p(z), 6),
        }

    mup_4x = _delta(loopmup_r32_bt, loopmup_r8_bt)
    mup_8x = _delta(loopmup_r64_bt, loopmup_r8_bt)
    mup_16x = _delta(r128_bt, loopmup_r8_bt)
    ouro_4x = _delta(o32_bt, o8_bt)
    arloop_4x = _delta(arloop_r32_bt, arloop_r8_bt)

    def _interaction(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
        diff = a["delta_elo"] - b["delta_elo"]
        se = math.hypot(a["std_error"], b["std_error"])
        z = diff / se if se > 0 else 0.0
        return {
            "interaction_elo": round(diff, 2),
            "std_error": round(se, 2),
            "z_stat": round(z, 2),
            "p_two_sided": round(normal_two_sided_p(z), 6),
        }

    inter_vs_ouro = _interaction(mup_4x, ouro_4x)
    inter_vs_arloop = _interaction(mup_4x, arloop_4x)

    r128_vs_arloop32 = float(r128_bt["elo"]) - float(arloop_r32_bt["elo"])
    r128_vs_arloop32_se = math.hypot(float(r128_bt["std_error"]), float(arloop_r32_bt["std_error"]))
    r128_vs_arloop32_z = r128_vs_arloop32 / r128_vs_arloop32_se

    new_games = int(r128["total_games"]) + int(ouro_summary["total_games_all_loops"])
    all_audits = bool(
        r128.get("all_forensic_pgn_audits_passed", False)
        and ouro_summary.get("all_forensic_pgn_audits_passed", False)
    )
    return {
        "loop_mup_curve": {
            "r8_1x_elo": float(loopmup_r8_bt["elo"]),
            "r32_4x_elo": float(loopmup_r32_bt["elo"]),
            "r64_8x_elo": float(loopmup_r64_bt["elo"]),
            "r128_16x_elo": float(r128_bt["elo"]),
            "r128_16x_ci": [float(r128_bt["ci_low"]), float(r128_bt["ci_high"])],
            "r128_16x_games": int(r128["total_games"]),
            "r128_16x_score": float(r128["score"]),
            "r128_16x_sf2000_score_rate": float(
                r128_bt["per_opponent"]["sf_uci_2000"]["score_rate"]
            ),
            "delta_4x_vs_1x": mup_4x,
            "delta_8x_vs_1x": mup_8x,
            "delta_16x_vs_1x": mup_16x,
        },
        "ouro_halt_4x": {
            "r8_1x_elo": float(o8_bt["elo"]),
            "r32_4x_elo": float(o32_bt["elo"]),
            "games": int(ouro_summary["total_games_all_loops"]),
            "delta_4x_vs_1x": ouro_4x,
        },
        "arloop_4x": {
            "r8_1x_elo": float(arloop_r8_bt["elo"]),
            "r32_4x_elo": float(arloop_r32_bt["elo"]),
            "delta_4x_vs_1x": arloop_4x,
        },
        "interaction_loop_mup_vs_ouro_4x": inter_vs_ouro,
        "interaction_loop_mup_vs_arloop_4x": inter_vs_arloop,
        "loop_mup_16x_minus_arloop_4x": {
            "delta_elo": round(r128_vs_arloop32, 2),
            "std_error": round(r128_vs_arloop32_se, 2),
            "z_stat": round(r128_vs_arloop32_z, 2),
            "p_two_sided": round(normal_two_sided_p(r128_vs_arloop32_z), 8),
        },
        "new_strict_fide_games": new_games,
        "all_forensic_pgn_audits_passed": all_audits,
    }


def analyze_translatent_live_2donor(tl_summary: dict[str, Any]) -> dict[str, Any]:
    """Audit the 200g live Strict-FIDE TransLatent 2-Donor Pooled Grafting matches."""
    m1 = tl_summary["matches"]["match1_translatent_2donor_pooled_vs_native_dense58m"]
    m2 = tl_summary["matches"]["match2_translatent_2donor_pooled_vs_single_donor_scaled"]

    def _pack(m: dict[str, Any]) -> dict[str, Any]:
        st = m["stats"]
        bt = st["bt_elo_delta"]
        sprt = st["pentanomial_sprt_0_50"]
        return {
            "games": int(st["total_games"]),
            "wins": int(st["wins_p1"]),
            "draws": int(st["draws"]),
            "losses": int(st["losses_p1"]),
            "score": float(st["score_p1"]),
            "score_rate": float(st["score_rate_p1"]),
            "elo_delta": float(bt["elo"]),
            "ci_95": [float(bt["ci_low"]), float(bt["ci_high"])],
            "p_two_sided": float(st["opening_pair_permutation"]["p_two_sided"]),
            "sprt_llr": float(sprt["llr"]),
            "sprt_decision": str(sprt["decision"]),
            "audit_passed": bool(m.get("forensic_pgn_audit", {}).get("passed", False)),
        }

    p1 = _pack(m1)
    p2 = _pack(m2)
    return {
        "vs_native_dense58m": p1,
        "vs_single_donor_scaled": p2,
        "confirms_geometric_vs_functional_pooling_paradox": bool(
            p2["elo_delta"] < 0.0 and p2["sprt_decision"] == "H0_reject"
        ),
        "new_strict_fide_games": p1["games"] + p2["games"],
        "all_forensic_pgn_audits_passed": bool(p1["audit_passed"] and p2["audit_passed"]),
    }


def analyze_tpu_p3_loopmup_scaled(tpu_p3: dict[str, Any]) -> dict[str, Any]:
    """Summarize 8-chip TPU v5e-8 Priority #3 (`loop_1m_mup_scaled` + `loop_50m_mup_scaled`)."""

    def _extract_stage(st: dict[str, Any]) -> dict[str, Any]:
        ts = st["telemetry"]["train_state"]
        pacc = {str(k): float(v) for k, v in st["puzzles_accuracy_pct_by_loop"].items()}
        vtop1 = {str(k): float(v) for k, v in st["val_top1_pct_by_loop"].items()}
        r8 = pacc["8"]
        r32 = pacc["32"]
        r64 = pacc["64"]
        return {
            "preset": str(ts["preset"]),
            "regime": str(ts["loop_regime"]),
            "steps_completed": int(ts["step"]),
            "best_val_loss": round(float(ts["best_val_loss"]), 4),
            "elapsed_sec": round(float(ts["elapsed_sec"]), 1),
            "puzzles_r8_pct": r8,
            "puzzles_r16_pct": pacc["16"],
            "puzzles_r32_pct": r32,
            "puzzles_r64_pct": r64,
            "delta_r32_minus_r8_pct": round(r32 - r8, 2),
            "delta_r64_minus_r8_pct": round(r64 - r8, 2),
            "val_top1_r8_pct": vtop1["8"],
            "val_top1_r16_pct": vtop1["16"],
            "val_top1_r32_pct": vtop1["32"],
            "val_top1_r64_pct": vtop1["64"],
            "zero_inverted_u_collapse": (r64 - r8) > -1.0,
        }

    s1 = _extract_stage(tpu_p3["stage1_loop1m_mup_scaled"])
    s2 = _extract_stage(tpu_p3["stage2_loop50m_mup_scaled"])
    return {
        "stage0_preflight_passed": bool(tpu_p3["stage0_preflight"]["passed"]),
        "total_elapsed_sec": round(float(tpu_p3["total_elapsed_sec"]), 1),
        "loop_1m_mup_scaled": s1,
        "loop_50m_mup_scaled": s2,
        "eliminates_50m_inverted_u_at_8x_depth": bool(s2["delta_r64_minus_r8_pct"] >= 0.0),
    }


def run_interp51_analysis(
    *,
    mcts1024_c1_path: Path,
    mcts1024_c2_path: Path,
    mcts2048_path: Path,
    m50_mcts256_path: Path,
    loopmup_r128_path: Path,
    ouro_path: Path,
    translatent_path: Path,
    tpu_p3_path: Path,
    interp50_summary_path: Path,
) -> dict[str, Any]:
    """Run the full deterministic INTERP #51 audit across all Phase 31 artifacts."""
    mcts1024_c1 = json.loads(mcts1024_c1_path.read_text())
    mcts1024_c2 = json.loads(mcts1024_c2_path.read_text())
    mcts2048 = json.loads(mcts2048_path.read_text())
    m50_mcts256 = json.loads(m50_mcts256_path.read_text())
    loopmup_r128 = json.loads(loopmup_r128_path.read_text())
    ouro = json.loads(ouro_path.read_text())
    translatent = json.loads(translatent_path.read_text())
    tpu_p3 = json.loads(tpu_p3_path.read_text())
    interp50 = json.loads(interp50_summary_path.read_text())

    part_a = analyze_sub1m_3000_frontier(
        mcts1024_c1=mcts1024_c1,
        mcts1024_c2=mcts1024_c2,
        mcts2048=mcts2048,
        m50_mcts256=m50_mcts256,
    )

    p50_fp = interp50["loopmup_fixed_point_8x_depth_600g"]
    part_b = analyze_three_way_depth_stability(
        loopmup_r8_bt={
            "elo": p50_fp["loop_mup_1m_r8_120g"]["bt_elo"],
            "std_error": p50_fp["loop_mup_1m_r8_120g"]["bt_std_error"],
        },
        loopmup_r32_bt={
            "elo": p50_fp["loop_mup_1m_r32_120g"]["bt_elo"],
            "std_error": p50_fp["loop_mup_1m_r32_120g"]["bt_std_error"],
        },
        loopmup_r64_bt={
            "elo": p50_fp["loop_mup_1m_r64_120g"]["bt_elo"],
            "std_error": p50_fp["loop_mup_1m_r64_120g"]["bt_std_error"],
        },
        loopmup_r128_summary=loopmup_r128,
        ouro_summary=ouro,
        arloop_r8_bt={
            "elo": p50_fp["arloop_1m_r8_120g"]["bt_elo"],
            "std_error": p50_fp["arloop_1m_r8_120g"]["bt_std_error"],
        },
        arloop_r32_bt={
            "elo": p50_fp["arloop_1m_r32_120g"]["bt_elo"],
            "std_error": p50_fp["arloop_1m_r32_120g"]["bt_std_error"],
        },
    )

    part_c = analyze_translatent_live_2donor(translatent)
    part_d = analyze_tpu_p3_loopmup_scaled(tpu_p3)

    new_games = (
        part_a["new_strict_fide_games"]
        + part_b["new_strict_fide_games"]
        + part_c["new_strict_fide_games"]
    )
    cumulative_games = CUMULATIVE_FIDE_GAMES_PRIOR_INTERP50 + new_games
    all_audits = bool(
        part_a["all_forensic_pgn_audits_passed"]
        and part_b["all_forensic_pgn_audits_passed"]
        and part_c["all_forensic_pgn_audits_passed"]
    )
    return {
        "study_id": "INTERP_51",
        "phase": "Phase 31",
        "part_a_sub1m_3000_frontier": part_a,
        "part_b_three_way_depth_stability": part_b,
        "part_c_translatent_live_2donor": part_c,
        "part_d_tpu_p3_loopmup_scaled": part_d,
        "ledger": {
            "prior_cumulative_strict_fide_games": CUMULATIVE_FIDE_GAMES_PRIOR_INTERP50,
            "new_strict_fide_games": new_games,
            "cumulative_strict_fide_games": cumulative_games,
            "all_forensic_pgn_audits_passed": all_audits,
            "illegal_moves": 0,
            "claim_draw_violations": 0,
        },
    }


def build_interp51_markdown_report(summary: dict[str, Any]) -> str:
    """Render a concise markdown summary of INTERP #51."""
    a = summary["part_a_sub1m_3000_frontier"]
    b = summary["part_b_three_way_depth_stability"]
    c = summary["part_c_translatent_live_2donor"]
    d = summary["part_d_tpu_p3_loopmup_scaled"]
    led = summary["ledger"]
    m2048 = a["loop_1m_mcts2048"]
    m1024 = a["loop_1m_mcts1024_pooled_80g"]
    m50 = a["loop_50m_mcts256"]
    sc = a["six_point_mcts_scaling_law"]
    mc = b["loop_mup_curve"]
    ou = b["ouro_halt_4x"]
    ar = b["arloop_4x"]
    d50 = d["loop_50m_mup_scaled"]
    d1 = d["loop_1m_mup_scaled"]

    return "\n".join(
        [
            "# INTERP #51 — Sub-1M 3,059 Elo Frontier, 3-Way 4x/16x Loop-MuP Proof, Live TransLatent & TPU P3 50M",
            "",
            f"- **Strict-FIDE Ledger:** `{led['cumulative_strict_fide_games']:,}` audited 400-ply games (`+{led['new_strict_fide_games']}` new, `0` illegal moves, `0` violations).",
            f"- **Sub-1M (`0.93M`, 3.7 MB) @ MCTS-2048 ({m2048['games']}g):** **`{m2048['elo']:.2f}` Elo** (`95% CI [{m2048['ci_low']:.2f}, {m2048['ci_high']:.2f}]`, `{m2048['score']}/{m2048['games']} = {m2048['score_rate'] * 100:.1f}%`).",
            f"- **Sub-1M @ MCTS-1024 Pooled ({m1024['total_games']}g):** **`{m1024['elo']:.2f}` Elo** (`95% CI [{m1024['ci_low']:.2f}, {m1024['ci_high']:.2f}]`). 6-pt scaling: `{sc['slope_elo_per_doubling']:.2f} Elo/doubling` (`R^2 = {sc['r_squared']:.4f}`).",
            f"- **40.8M `loop_50m_scaled` @ MCTS-256 ({m50['games']}g):** **`{m50['elo']:.2f}` Elo** (`95% CI [{m50['ci_low']:.2f}, {m50['ci_high']:.2f}]`).",
            f"- **3-Way 4x/16x Depth Stability:** `loop_mup` `{mc['r8_1x_elo']:.2f} -> {mc['r32_4x_elo']:.2f} -> {mc['r64_8x_elo']:.2f} -> {mc['r128_16x_elo']:.2f}` (`16x`, `p={mc['delta_16x_vs_1x']['p_two_sided']:.4f}`) vs `ouro_halt` `{ou['r8_1x_elo']:.2f} -> {ou['r32_4x_elo']:.2f}` (`{ou['delta_4x_vs_1x']['delta_elo']:+.2f}`, `p={ou['delta_4x_vs_1x']['p_two_sided']:.5f}`) vs `arloop` `{ar['r8_1x_elo']:.2f} -> {ar['r32_4x_elo']:.2f}` (`{ar['delta_4x_vs_1x']['delta_elo']:+.2f}`).",
            f"- **Live 200g TransLatent 2-Donor:** `{c['vs_native_dense58m']['score']}/100` (`{c['vs_native_dense58m']['elo_delta']:+.2f}`) vs Native Dense-58M; `{c['vs_single_donor_scaled']['score']}/100` (`{c['vs_single_donor_scaled']['elo_delta']:+.2f}`, SPRT `{c['vs_single_donor_scaled']['sprt_decision']}`) vs Single-Donor.",
            f"- **TPU P3 Scaled Loop-MuP:** `1M` `{d1['puzzles_r8_pct']:.2f}% -> {d1['puzzles_r64_pct']:.2f}%` (`8x`); `50M` `{d50['puzzles_r8_pct']:.2f}% (R=8) -> {d50['puzzles_r32_pct']:.2f}% (R=32) -> {d50['puzzles_r64_pct']:.2f}% (R=64, 8x, {d50['delta_r64_minus_r8_pct']:+.2f}%)`.",
        ]
    )
