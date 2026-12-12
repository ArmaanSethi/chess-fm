#!/usr/bin/env python3
"""INTERP #42 Local CPU Runner ($0.00):
200-Game MCTS-Search & Scale-Boundary Forensic Closure:
  1. Pooled 100g Root-Grafted Plato's Key MCTS-32 (C1 pairs 0..24 + C2 pairs 25..49)
     and MCTS-32 lookahead absorption vs N=1 baselines (INTERP #31 & INTERP #41)
  2. 100g 50M Platonic Safety CB MCTS-16 (50g vs Uniform-MCTS4 + 50g vs Entropy-CB)
     and Capability-Gap Scaling Law vs 1M 400g Triple Lock (INTERP #39 & INTERP #28)
  3. Cumulative Strict-FIDE Ledger Verification: 8,362 + 200 = 8,562 games, 0 violations

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase27_interp42/interp42_report.json``
  - ``results/phase27_interp42/interp42_summary.json``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp42 import (
    analyze_50m_safety_cb_mcts16_100g,
    analyze_root_graft_mcts32_pooled_100g,
    build_compact_interp42_summary,
    build_strict_fide_ledger_verification_interp42,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase27_interp42"

DEFAULT_C1_DIR = (
    REPO_ROOT
    / "results"
    / "phase24_root_graft_mcts32_c1"
    / "p24_root_graft_platos_mcts32_c1_results"
)
DEFAULT_C2_DIR = (
    REPO_ROOT
    / "results"
    / "phase24_root_graft_mcts32_c2"
    / "p24_root_graft_platos_mcts32_c2_results"
)
DEFAULT_CB50M_DIR = (
    REPO_ROOT / "results" / "phase25_safety_cb_mcts16_50m" / "p25_platonic_cb_mcts16_50m_results"
)
DEFAULT_INTERP28_SUMMARY = REPO_ROOT / "results" / "phase20_interp28" / "interp28_summary.json"
DEFAULT_INTERP31_SUMMARY = REPO_ROOT / "results" / "phase21_interp31" / "interp31_summary.json"
DEFAULT_INTERP39_SUMMARY = REPO_ROOT / "results" / "phase25_interp39" / "interp39_summary.json"
DEFAULT_INTERP41_SUMMARY = REPO_ROOT / "results" / "phase26_interp41" / "interp41_summary.json"


def run_interp42(
    *,
    c1_dir: Path = DEFAULT_C1_DIR,
    c2_dir: Path = DEFAULT_C2_DIR,
    cb50m_dir: Path = DEFAULT_CB50M_DIR,
    interp28_summary: Path = DEFAULT_INTERP28_SUMMARY,
    interp31_summary: Path = DEFAULT_INTERP31_SUMMARY,
    interp39_summary: Path = DEFAULT_INTERP39_SUMMARY,
    interp41_summary: Path = DEFAULT_INTERP41_SUMMARY,
    out_dir: Path = OUT_DIR,
    seed: int = 20261242,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full INTERP #42 forensic analysis and write sanitized JSON reports."""
    t0 = time.perf_counter()

    root_graft_100g = analyze_root_graft_mcts32_pooled_100g(
        c1_dir=c1_dir,
        c2_dir=c2_dir,
        interp31_summary_path=interp31_summary,
        interp41_summary_path=interp41_summary,
        seed=seed,
    )
    safety_cb_50m_100g = analyze_50m_safety_cb_mcts16_100g(
        cb50m_dir=cb50m_dir,
        interp39_summary_path=interp39_summary,
        interp28_summary_path=interp28_summary,
        seed=seed,
    )
    ledger = build_strict_fide_ledger_verification_interp42(
        root_graft_100g_forensic=root_graft_100g["forensic_totals_100g"],
        safety_cb_50m_100g_forensic=safety_cb_50m_100g["forensic_totals_100g"],
    )

    wall_sec = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "schema_version": "interp42_v1",
        "analysis": "INTERP #42",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": wall_sec,
        "strict_fide_ledger": ledger,
        "root_graft_mcts32_100g": root_graft_100g,
        "safety_cb_50m_100g": safety_cb_50m_100g,
    }
    summary = build_compact_interp42_summary(report)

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
    report_path = out_dir / "interp42_report.json"
    summary_path = out_dir / "interp42_summary.json"
    report_path.write_text(
        json.dumps(report_clean, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    summary_path.write_text(
        json.dumps(summary_clean, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    return report_clean, summary_clean


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run INTERP #42 200-Game MCTS-Search & Scale-Boundary Forensic Closure"
    )
    parser.add_argument("--c1-dir", type=Path, default=DEFAULT_C1_DIR)
    parser.add_argument("--c2-dir", type=Path, default=DEFAULT_C2_DIR)
    parser.add_argument("--cb50m-dir", type=Path, default=DEFAULT_CB50M_DIR)
    parser.add_argument("--interp28-summary", type=Path, default=DEFAULT_INTERP28_SUMMARY)
    parser.add_argument("--interp31-summary", type=Path, default=DEFAULT_INTERP31_SUMMARY)
    parser.add_argument("--interp39-summary", type=Path, default=DEFAULT_INTERP39_SUMMARY)
    parser.add_argument("--interp41-summary", type=Path, default=DEFAULT_INTERP41_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=20261242)
    args = parser.parse_args()

    _, summary = run_interp42(
        c1_dir=args.c1_dir,
        c2_dir=args.c2_dir,
        cb50m_dir=args.cb50m_dir,
        interp28_summary=args.interp28_summary,
        interp31_summary=args.interp31_summary,
        interp39_summary=args.interp39_summary,
        interp41_summary=args.interp41_summary,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
