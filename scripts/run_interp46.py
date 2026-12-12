#!/usr/bin/env python3
"""INTERP #46 Local CPU Runner ($0.00):
400-Game New Strict-FIDE Closure (10,342 -> 10,742 Audited Strict-FIDE Games):
  1. 200g Complete 1,200g 2x3 Double-Scale Live Inverted-U Latent Depth Law:
     ``loop_1m_scaled_pln`` (0.93M, zero-donor) @ R=4 N=1 SF-17.1 (1600..2400), paired with
     already-audited 0.93M R=8/16 (INTERP #43/#44) and 40.8M R=4/8/16 (INTERP #45/#43/#44)
     baselines (no double-counting in ledger).
  2. 200g Apples-to-Apples Dense-58M vs Loop-50M-Scaled SF-17.1 Transitivity Closure:
     ``Dense-58M`` (58.2M) @ N=1 SF-17.1 (2000..2800), contrasted against Loop-50M-Scaled
     (40.8M N=1), Loop-1M-Scaled-PLN (0.93M MCTS-32 & MCTS-256), and the direct 200g live
     H2H baseline (INTERP #41).
  3. Cumulative Strict-FIDE Ledger Verification:
     10,342 + 400 = 10,742 games, 0 violations.

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase29_interp46/interp46_report.json``
  - ``results/phase29_interp46/interp46_summary.json``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp46 import (
    analyze_dense58m_vs_loop50m_sf171_transitivity_200g,
    analyze_double_scale_inverted_u_2x3_200g,
    build_compact_interp46_summary,
    build_strict_fide_ledger_verification_interp46,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase29_interp46"

DEFAULT_LOOP1M_R4_DIR = (
    REPO_ROOT / "results" / "phase28_loop1m_scaled_r4_sf" / "p28_loop1m_scaled_r4_sf_results"
)
DEFAULT_DENSE58M_N1_DIR = (
    REPO_ROOT / "results" / "phase29_dense58m_n1_sf171_elo" / "p29_dense58m_n1_sf171_elo_results"
)
DEFAULT_INTERP41_SUMMARY_PATH = REPO_ROOT / "results" / "phase26_interp41" / "interp41_summary.json"
DEFAULT_INTERP43_SUMMARY_PATH = REPO_ROOT / "results" / "phase27_interp43" / "interp43_summary.json"
DEFAULT_INTERP44_SUMMARY_PATH = REPO_ROOT / "results" / "phase28_interp44" / "interp44_summary.json"
DEFAULT_INTERP45_SUMMARY_PATH = REPO_ROOT / "results" / "phase28_interp45" / "interp45_summary.json"


def run_interp46(
    *,
    loop1m_r4_dir: Path = DEFAULT_LOOP1M_R4_DIR,
    dense58m_n1_dir: Path = DEFAULT_DENSE58M_N1_DIR,
    interp41_summary_path: Path = DEFAULT_INTERP41_SUMMARY_PATH,
    interp43_summary_path: Path = DEFAULT_INTERP43_SUMMARY_PATH,
    interp44_summary_path: Path = DEFAULT_INTERP44_SUMMARY_PATH,
    interp45_summary_path: Path = DEFAULT_INTERP45_SUMMARY_PATH,
    out_dir: Path = OUT_DIR,
    seed: int = 20261246,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full INTERP #46 forensic analysis and write sanitized JSON reports."""
    t0 = time.perf_counter()

    inv_u_2x3 = analyze_double_scale_inverted_u_2x3_200g(
        loop1m_r4_dir=loop1m_r4_dir,
        interp43_summary_path=interp43_summary_path,
        interp44_summary_path=interp44_summary_path,
        interp45_summary_path=interp45_summary_path,
        seed=seed,
    )
    dense_trans = analyze_dense58m_vs_loop50m_sf171_transitivity_200g(
        dense58m_n1_dir=dense58m_n1_dir,
        interp41_summary_path=interp41_summary_path,
        interp43_summary_path=interp43_summary_path,
        interp45_summary_path=interp45_summary_path,
        seed=seed,
    )
    ledger = build_strict_fide_ledger_verification_interp46(
        loop1m_r4_200g_forensic=inv_u_2x3["forensic_totals_200g"],
        dense58m_n1_200g_forensic=dense_trans["forensic_totals_200g"],
    )

    wall_sec = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "schema_version": "interp46_v1",
        "analysis": "INTERP #46",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": wall_sec,
        "strict_fide_ledger": ledger,
        "double_scale_inverted_u_2x3_200g": inv_u_2x3,
        "dense58m_vs_loop50m_sf171_transitivity_200g": dense_trans,
    }
    summary = build_compact_interp46_summary(report)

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
    report_path = out_dir / "interp46_report.json"
    summary_path = out_dir / "interp46_summary.json"
    report_path.write_text(
        json.dumps(report_clean, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    summary_path.write_text(
        json.dumps(summary_clean, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    return report_clean, summary_clean


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run INTERP #46 400-Game New Strict-FIDE Closure (10,742g Ledger): "
            "1,200g 2x3 Double-Scale Inverted-U Depth Law + Dense-58M vs Loop-50M Transitivity"
        )
    )
    parser.add_argument("--loop1m-r4-dir", type=Path, default=DEFAULT_LOOP1M_R4_DIR)
    parser.add_argument("--dense58m-n1-dir", type=Path, default=DEFAULT_DENSE58M_N1_DIR)
    parser.add_argument("--interp41-summary-path", type=Path, default=DEFAULT_INTERP41_SUMMARY_PATH)
    parser.add_argument("--interp43-summary-path", type=Path, default=DEFAULT_INTERP43_SUMMARY_PATH)
    parser.add_argument("--interp44-summary-path", type=Path, default=DEFAULT_INTERP44_SUMMARY_PATH)
    parser.add_argument("--interp45-summary-path", type=Path, default=DEFAULT_INTERP45_SUMMARY_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=20261246)
    args = parser.parse_args()

    _, summary = run_interp46(
        loop1m_r4_dir=args.loop1m_r4_dir,
        dense58m_n1_dir=args.dense58m_n1_dir,
        interp41_summary_path=args.interp41_summary_path,
        interp43_summary_path=args.interp43_summary_path,
        interp44_summary_path=args.interp44_summary_path,
        interp45_summary_path=args.interp45_summary_path,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
