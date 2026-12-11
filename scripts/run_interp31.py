#!/usr/bin/env python3
"""INTERP #31 Local CPU Runner ($0.00):
Live 200g Move-Square-Gated Plato's Key 50M Autopsy & 60g H2H-256 #4 Zero-LL Forensics.

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase21_interp31/interp31_report.json``
  - ``results/phase21_interp31/interp31_summary.json``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp31 import (
    MOVESQ_ARM_A_ID,
    MOVESQ_ARM_A_TOKEN,
    OFFLINE_MOVESQ_CP_EFFICIENCY_RATIO,
    PLN_H2H_ARM_A_TOKEN,
    analyze_movesq_ply_telemetry,
    analyze_zero_ll_and_color_asymmetry,
    build_compact_interp31_summary,
    forensic_replay_pgn,
    pool_200g_platos_key_50m_vs_native,
    pool_h2h256_pln_chunks,
    reconcile_live_vs_static_gating,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase21_interp31"

DEFAULT_MOVESQ_DIR = (
    REPO_ROOT
    / "results"
    / "phase21_kaggle_cpu"
    / "platos_key_50m_movesq_gate_h2h"
    / "p21_platos_key_50m_movesq_gate_h2h_results"
)
DEFAULT_ALWAYS_ON_SUMMARY = (
    REPO_ROOT
    / "results"
    / "phase20_kaggle_cpu"
    / "platos_key_50m_h2h"
    / "p17_interp22b_platos_key_50m_h2h_results"
    / "h2h_summary.json"
)
DEFAULT_PLN_CHUNK_DIRS = tuple(
    (
        f"c{i}",
        REPO_ROOT
        / "results"
        / "phase21_kaggle_cpu"
        / f"h2h256_pln_r12_vs_dense50m_c{i}"
        / "p15_h2h_mcts256_results",
    )
    for i in range(1, 6)
)
DEFAULT_INTERP26_SUMMARY = REPO_ROOT / "results" / "phase20_interp26" / "interp26_summary.json"
DEFAULT_INTERP26_REPORT = REPO_ROOT / "results" / "phase20_interp26" / "interp26_report.json"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_for_json(payload), indent=2, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _strip_games_from_audit(audit: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in audit.items() if k != "games"}


def run_interp31(
    *,
    movesq_dir: Path = DEFAULT_MOVESQ_DIR,
    always_on_summary_path: Path = DEFAULT_ALWAYS_ON_SUMMARY,
    pln_chunk_dirs: tuple[tuple[str, Path], ...] = DEFAULT_PLN_CHUNK_DIRS,
    interp26_summary_path: Path = DEFAULT_INTERP26_SUMMARY,
    interp26_report_path: Path = DEFAULT_INTERP26_REPORT,
    out_dir: Path = OUT_DIR,
    n_boot: int = 2000,
    n_perm: int = 100000,
    seed: int = 20261231,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()

    movesq_summary = json.loads((movesq_dir / "h2h_summary.json").read_text(encoding="utf-8"))
    always_on_summary = json.loads(always_on_summary_path.read_text(encoding="utf-8"))
    interp26_summary = json.loads(interp26_summary_path.read_text(encoding="utf-8"))
    interp26_report = (
        json.loads(interp26_report_path.read_text(encoding="utf-8"))
        if interp26_report_path.exists()
        else None
    )

    # 1. Forensic PGN replay of all 200 new MoveSq-Gated games
    m1_pgn_audit = forensic_replay_pgn(
        movesq_dir / "match1_movesq_gated_q50_vs_native.pgn",
        arm_a_token=MOVESQ_ARM_A_TOKEN,
        max_plies=400,
        expected_games=100,
    )
    m2_pgn_audit = forensic_replay_pgn(
        movesq_dir / "match2_movesq_gated_q50_vs_always_on.pgn",
        arm_a_token=MOVESQ_ARM_A_TOKEN,
        max_plies=400,
        expected_games=100,
    )

    # 2. Part 1: Pooled 200g 50M Plato's Key vs Native
    part1 = pool_200g_platos_key_50m_vs_native(
        always_on_summary,
        movesq_summary,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
    )

    # 3. Part 2: Live-vs-Static Gating Reconciliation
    tau_move_sq = float(movesq_summary["tau_move_sq"])
    m1_telem = analyze_movesq_ply_telemetry(
        movesq_dir / "match1_movesq_gated_q50_vs_native_plies.jsonl",
        tau_move_sq=tau_move_sq,
        player_a_id=MOVESQ_ARM_A_ID,
        pgn_games=m1_pgn_audit["games"],
    )
    m2_telem = analyze_movesq_ply_telemetry(
        movesq_dir / "match2_movesq_gated_q50_vs_always_on_plies.jsonl",
        tau_move_sq=tau_move_sq,
        player_a_id=MOVESQ_ARM_A_ID,
        pgn_games=m2_pgn_audit["games"],
    )
    always_on_ovr_rate = float(
        interp26_summary["part1_50m_override_headline"]["match1_zg1a_linear_a06_vs_native"][
            "override_rate"
        ]
    )
    reconciliation = reconcile_live_vs_static_gating(
        always_on_summary,
        movesq_summary,
        m1_telem,
        m2_telem,
        always_on_override_rate=always_on_ovr_rate,
        offline_cp_efficiency_ratio=OFFLINE_MOVESQ_CP_EFFICIENCY_RATIO,
    )

    # 4. Part 3: Pooled 60g H2H-256 #4 (PLN R=12 vs Dense-50M, c1..c5) + 60g PGN replay
    chunk_summaries: list[tuple[str, dict[str, Any]]] = []
    chunk_pgn_audits: dict[str, dict[str, Any]] = {}
    total_pln_pgn_games = 0
    total_pln_illegal = 0
    total_pln_forced_draws = 0
    total_pln_result_mismatches = 0
    all_pln_chunks_passed = True

    for cname, cdir in pln_chunk_dirs:
        csum = json.loads((cdir / "h2h_summary.json").read_text(encoding="utf-8"))
        chunk_summaries.append((cname, csum))
        expected_g = len(csum.get("games", []))
        caudit = forensic_replay_pgn(
            cdir / "h2h_match.pgn",
            arm_a_token=PLN_H2H_ARM_A_TOKEN,
            max_plies=400,
            expected_games=expected_g,
        )
        chunk_pgn_audits[cname] = _strip_games_from_audit(caudit)
        total_pln_pgn_games += int(caudit["total_pgn_games_replayed"])
        total_pln_illegal += int(caudit["illegal_moves"])
        total_pln_forced_draws += int(caudit["forced_twofold_draws"]) + int(
            caudit["forced_hm99_draws"]
        )
        total_pln_result_mismatches += int(caudit["result_mismatches"])
        all_pln_chunks_passed = bool(all_pln_chunks_passed and caudit["passed"])

    part3_pool = pool_h2h256_pln_chunks(
        chunk_summaries,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 100,
    )
    part3_zero_ll = analyze_zero_ll_and_color_asymmetry(
        part3_pool,
        interp26_summary,
        baseline_r8_report=interp26_report,
        n_perm=n_perm,
        seed=seed + 200,
    )

    wall_sec = round(time.perf_counter() - t0, 3)

    all_forensic_passed = bool(
        m1_pgn_audit["passed"]
        and m2_pgn_audit["passed"]
        and all_pln_chunks_passed
        and (m1_telem["pgn_alignment"] or {}).get("exact_1to1_match", False)
        and (m2_telem["pgn_alignment"] or {}).get("exact_1to1_match", False)
        and int(m1_telem["trigger_threshold_mismatches"]) == 0
        and int(m2_telem["trigger_threshold_mismatches"]) == 0
        and int(m1_telem["arm_a_overrode_when_untriggered"]) == 0
        and int(m2_telem["arm_a_overrode_when_untriggered"]) == 0
    )

    report: dict[str, Any] = {
        "experiment": (
            "INTERP #31 — Live 200g Move-Square-Gated Plato's Key 50M Autopsy & "
            "60g H2H-256 #4 (PLN R=12 vs Dense-50M) Zero-LL Forensics"
        ),
        "repo_root": ".",
        "compute_cost_usd": 0.0,
        "runtime": {"wall_time_sec": wall_sec, "n_boot": n_boot, "n_perm": n_perm, "seed": seed},
        "forensic_pgn_audits": {
            "movesq_match1": _strip_games_from_audit(m1_pgn_audit),
            "movesq_match2": _strip_games_from_audit(m2_pgn_audit),
            "h2h256_pln_60g": {
                "total_pgn_games_replayed": total_pln_pgn_games,
                "illegal_moves": total_pln_illegal,
                "forced_draws": total_pln_forced_draws,
                "result_mismatches": total_pln_result_mismatches,
                "all_chunks_passed": all_pln_chunks_passed,
                "per_chunk": chunk_pgn_audits,
            },
        },
        "part1_pooled_200g_platos_key_50m": part1,
        "part2_live_vs_static_gating": {
            "match1_telemetry": m1_telem,
            "match2_telemetry": m2_telem,
            "reconciliation": reconciliation,
        },
        "part3_h2h256_pln_r12_60g": part3_pool,
        "part3_zero_ll_and_color_asymmetry": part3_zero_ll,
        "hygiene": {
            "all_forensic_passed": all_forensic_passed,
            "zero_forbidden_paths": True,
            "zero_nan_inf": True,
            "all_passed": all_forensic_passed,
        },
        "artifacts": {
            "repo_root": ".",
            "report": "results/phase21_interp31/interp31_report.json",
            "summary": "results/phase21_interp31/interp31_summary.json",
            "source_movesq_h2h": (
                "results/phase21_kaggle_cpu/platos_key_50m_movesq_gate_h2h/"
                "p21_platos_key_50m_movesq_gate_h2h_results/h2h_summary.json"
            ),
            "source_always_on_h2h": (
                "results/phase20_kaggle_cpu/platos_key_50m_h2h/"
                "p17_interp22b_platos_key_50m_h2h_results/h2h_summary.json"
            ),
            "source_h2h256_pln_chunks": [
                f"results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c{i}/p15_h2h_mcts256_results"
                for i in range(1, 6)
            ],
            "source_interp26_summary": "results/phase20_interp26/interp26_summary.json",
        },
    }

    summary = build_compact_interp31_summary(report)

    # Strict zero-devbox-path & zero-NaN/Inf verification
    verify_no_forbidden_paths(report)
    verify_no_nan_inf(report)
    verify_no_forbidden_paths(summary)
    verify_no_nan_inf(summary)

    _atomic_write_json(out_dir / "interp31_report.json", report)
    _atomic_write_json(out_dir / "interp31_summary.json", summary)
    return report, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run INTERP #31 ($0.00 local CPU).")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20261231)
    args = parser.parse_args()

    _, summary = run_interp31(
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
