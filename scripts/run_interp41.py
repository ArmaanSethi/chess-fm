#!/usr/bin/env python3
"""INTERP #41 Local CPU Runner ($0.00):
Full 600-Game Forensic Closure of Phase 26 Live Strict-FIDE Wins:
  1. 600/600 Strict-FIDE PGN Forensic Replay -> 8,362 Cumulative Games, 0 Violations
  2. Pooled 200g loop_50m_scaled (40.8M) vs Dense-58M (58.2M) (pairs 0..99)
  3. Pooled 200g Zero-Donor loop_1m_scaled_pln (0.93M) vs prod_loop_1m (pairs 0..99)
  4. 200g Early-Drip r=2,4 (k_rem*=4) 3-Way Causal Ablation + Pooled 300g 50M Procrustes

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase26_interp41/interp41_report.json``
  - ``results/phase26_interp41/interp41_summary.json``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp41 import (
    analyze_early_drip_and_3way_ablation,
    analyze_tpu_p1b_pooled_400g,
    build_compact_interp41_summary,
    build_strict_fide_ledger_verification_interp41,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase26_interp41"

DEFAULT_TPU_PART1_DIR = (
    REPO_ROOT
    / "results"
    / "phase26_kaggle_cpu"
    / "tpu_p1b_live_h2h_200g"
    / "p25_tpu_p1b_live_h2h_200g_results"
)
DEFAULT_TPU_PART2_DIR = (
    REPO_ROOT
    / "results"
    / "phase26_kaggle_cpu"
    / "tpu_p1b_live_h2h_part2_200g"
    / "p26_tpu_p1b_live_h2h_part2_200g_results"
)
DEFAULT_EARLY_DRIP_DIR = (
    REPO_ROOT
    / "results"
    / "phase26_kaggle_cpu"
    / "early_platonic_drip_r24_50m"
    / "p25_early_platonic_drip_r24_50m_results"
)
DEFAULT_SUSTAINED_DRIP_DIR = (
    REPO_ROOT
    / "results"
    / "phase24_kaggle_cpu"
    / "sustained_platonic_drip_50m"
    / "p24_sustained_platonic_drip_50m_results"
)
DEFAULT_ALWAYS_ON_DIR = (
    REPO_ROOT
    / "results"
    / "phase20_kaggle_cpu"
    / "platos_key_50m_h2h"
    / "p17_interp22b_platos_key_50m_h2h_results"
)
DEFAULT_MOVESQ_DIR = (
    REPO_ROOT
    / "results"
    / "phase21_kaggle_cpu"
    / "platos_key_50m_movesq_gate_h2h"
    / "p21_platos_key_50m_movesq_gate_h2h_results"
)
DEFAULT_INTERP31_SUMMARY = REPO_ROOT / "results" / "phase21_interp31" / "interp31_summary.json"
DEFAULT_INTERP37_SUMMARY = REPO_ROOT / "results" / "phase24_interp37" / "interp37_summary.json"


def run_interp41(
    *,
    tpu_part1_dir: Path = DEFAULT_TPU_PART1_DIR,
    tpu_part2_dir: Path = DEFAULT_TPU_PART2_DIR,
    early_drip_dir: Path = DEFAULT_EARLY_DRIP_DIR,
    sustained_drip_dir: Path = DEFAULT_SUSTAINED_DRIP_DIR,
    always_on_dir: Path = DEFAULT_ALWAYS_ON_DIR,
    movesq_dir: Path = DEFAULT_MOVESQ_DIR,
    interp31_summary: Path = DEFAULT_INTERP31_SUMMARY,
    interp37_summary: Path = DEFAULT_INTERP37_SUMMARY,
    out_dir: Path = OUT_DIR,
    seed: int = 20261241,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full INTERP #41 forensic analysis and write sanitized JSON reports."""
    t0 = time.perf_counter()

    tpu_400g = analyze_tpu_p1b_pooled_400g(
        part1_dir=tpu_part1_dir,
        part2_dir=tpu_part2_dir,
        seed=seed,
    )
    drip_and_pool = analyze_early_drip_and_3way_ablation(
        early_drip_dir=early_drip_dir,
        sustained_drip_dir=sustained_drip_dir,
        always_on_dir=always_on_dir,
        movesq_dir=movesq_dir,
        interp31_summary_path=interp31_summary,
        interp37_summary_path=interp37_summary,
        seed=seed,
    )
    ledger = build_strict_fide_ledger_verification_interp41(
        tpu_400g_forensic=tpu_400g["forensic_totals_400g"],
        early_drip_200g_forensic=drip_and_pool["early_drip_200g"]["forensic_totals_200g"],
    )

    wall_sec = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "schema_version": "interp41_v1",
        "analysis": "INTERP #41",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": wall_sec,
        "strict_fide_ledger": ledger,
        "tpu_p1b_pooled_400g": tpu_400g,
        "early_drip_200g": drip_and_pool["early_drip_200g"],
        "three_way_drip_ablation": drip_and_pool["three_way_drip_ablation"],
        "pooled_300g_50m_procrustes": drip_and_pool["pooled_300g_50m_procrustes"],
    }
    summary = build_compact_interp41_summary(report)

    report_clean = sanitize_for_json(report)
    summary_clean = sanitize_for_json(summary)

    # Hygiene checks before writing
    for name, obj in (("report", report_clean), ("summary", summary_clean)):
        bad_paths = verify_no_forbidden_paths(obj)
        if bad_paths:
            raise RuntimeError(f"Forbidden path leaked in {name}: {bad_paths}")
        bad_nums = verify_no_nan_inf(obj)
        if bad_nums:
            raise RuntimeError(f"NaN/Inf leaked in {name}: {bad_nums}")

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "interp41_report.json"
    summary_path = out_dir / "interp41_summary.json"
    report_path.write_text(
        json.dumps(report_clean, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    summary_path.write_text(
        json.dumps(summary_clean, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    return report_clean, summary_clean


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run INTERP #41 Phase 26 600-Game Forensic Closure"
    )
    parser.add_argument("--tpu-part1-dir", type=Path, default=DEFAULT_TPU_PART1_DIR)
    parser.add_argument("--tpu-part2-dir", type=Path, default=DEFAULT_TPU_PART2_DIR)
    parser.add_argument("--early-drip-dir", type=Path, default=DEFAULT_EARLY_DRIP_DIR)
    parser.add_argument("--sustained-drip-dir", type=Path, default=DEFAULT_SUSTAINED_DRIP_DIR)
    parser.add_argument("--always-on-dir", type=Path, default=DEFAULT_ALWAYS_ON_DIR)
    parser.add_argument("--movesq-dir", type=Path, default=DEFAULT_MOVESQ_DIR)
    parser.add_argument("--interp31-summary", type=Path, default=DEFAULT_INTERP31_SUMMARY)
    parser.add_argument("--interp37-summary", type=Path, default=DEFAULT_INTERP37_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=20261241)
    args = parser.parse_args()

    _, summary = run_interp41(
        tpu_part1_dir=args.tpu_part1_dir,
        tpu_part2_dir=args.tpu_part2_dir,
        early_drip_dir=args.early_drip_dir,
        sustained_drip_dir=args.sustained_drip_dir,
        always_on_dir=args.always_on_dir,
        movesq_dir=args.movesq_dir,
        interp31_summary=args.interp31_summary,
        interp37_summary=args.interp37_summary,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
