#!/usr/bin/env python3
"""INTERP #44 Local CPU Runner ($0.00):
500-Game New Strict-FIDE Closure Crossing 10,000 Audited Strict-FIDE Games (10,022g):
  1. Pooled 100g Champion MCTS-32 H2H (C1 pairs 0..24 + C2 pairs 25..49):
     ``loop_50m_scaled`` (40.8M, R=8, MCTS-32) vs ``Dense-58M`` (58.2M, MCTS-32),
     0 pair overlap, Strict-FIDE replay, turnaround vs prior Loop-50M MCTS-256 (-88.74 Elo)
  2. 400g Live ``R=8 -> R=16`` Latent Extrapolation 2x2 Matrix:
     200g ``loop_50m_scaled`` R=16 (SF 2000..2800) + 200g ``loop_1m_scaled_pln`` R=16
     (SF 1600..2400), paired against already-audited INTERP #43 R=8 baselines (not
     double-counted), contrasting latent extrapolation vs MCTS-32 explicit search (+349 Elo)
  3. Cumulative Strict-FIDE Ledger Verification:
     9,522 + 500 = 10,022 games, 0 violations — 10,000-GAME MILESTONE!

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase28_interp44/interp44_report.json``
  - ``results/phase28_interp44/interp44_summary.json``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp44 import (
    analyze_champion_mcts32_pooled_100g,
    analyze_r8_to_r16_extrapolation_2x2_400g,
    build_compact_interp44_summary,
    build_strict_fide_ledger_verification_interp44,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase28_interp44"

DEFAULT_CHAMPION_C1_DIR = (
    REPO_ROOT
    / "results"
    / "phase26_loop50m_scaled_vs_dense_mcts32_c1"
    / "p26_loop50m_scaled_vs_dense58m_mcts32_results"
)
DEFAULT_CHAMPION_C2_DIR = (
    REPO_ROOT
    / "results"
    / "phase27_loop50m_scaled_mcts32_c2"
    / "p27_loop50m_scaled_vs_dense58m_mcts32_c2_results"
)
DEFAULT_LOOP50M_R16_DIR = (
    REPO_ROOT / "results" / "phase27_loop50m_scaled_r16_sf" / "p27_loop50m_scaled_r16_sf_results"
)
DEFAULT_LOOP1M_R16_DIR = (
    REPO_ROOT / "results" / "phase28_loop1m_scaled_r16_sf" / "p28_loop1m_scaled_r16_sf_results"
)
DEFAULT_INTERP43_SUMMARY_PATH = REPO_ROOT / "results" / "phase27_interp43" / "interp43_summary.json"


def run_interp44(
    *,
    c1_dir: Path = DEFAULT_CHAMPION_C1_DIR,
    c2_dir: Path = DEFAULT_CHAMPION_C2_DIR,
    loop50m_r16_dir: Path = DEFAULT_LOOP50M_R16_DIR,
    loop1m_r16_dir: Path = DEFAULT_LOOP1M_R16_DIR,
    interp43_summary_path: Path = DEFAULT_INTERP43_SUMMARY_PATH,
    out_dir: Path = OUT_DIR,
    seed: int = 20261244,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full INTERP #44 forensic analysis and write sanitized JSON reports."""
    t0 = time.perf_counter()

    champion_100g = analyze_champion_mcts32_pooled_100g(
        c1_dir=c1_dir,
        c2_dir=c2_dir,
        seed=seed,
    )
    extrap_400g = analyze_r8_to_r16_extrapolation_2x2_400g(
        loop50m_r16_dir=loop50m_r16_dir,
        loop1m_r16_dir=loop1m_r16_dir,
        interp43_summary_path=interp43_summary_path,
        seed=seed,
    )
    ledger = build_strict_fide_ledger_verification_interp44(
        champion_mcts32_100g_forensic=champion_100g["forensic_totals_100g"],
        extrapolation_400g_forensic=extrap_400g["forensic_totals_400g"],
    )

    wall_sec = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "schema_version": "interp44_v1",
        "analysis": "INTERP #44",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": wall_sec,
        "strict_fide_ledger": ledger,
        "champion_mcts32_pooled_100g": champion_100g,
        "r8_to_r16_extrapolation_2x2_400g": extrap_400g,
    }
    summary = build_compact_interp44_summary(report)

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
    report_path = out_dir / "interp44_report.json"
    summary_path = out_dir / "interp44_summary.json"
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
            "Run INTERP #44 500-Game New Strict-FIDE Closure (10,022g Milestone): "
            "Pooled 100g Champion MCTS-32 H2H + 400g R=8->R=16 Extrapolation 2x2 Matrix"
        )
    )
    parser.add_argument("--c1-dir", type=Path, default=DEFAULT_CHAMPION_C1_DIR)
    parser.add_argument("--c2-dir", type=Path, default=DEFAULT_CHAMPION_C2_DIR)
    parser.add_argument("--loop50m-r16-dir", type=Path, default=DEFAULT_LOOP50M_R16_DIR)
    parser.add_argument("--loop1m-r16-dir", type=Path, default=DEFAULT_LOOP1M_R16_DIR)
    parser.add_argument("--interp43-summary-path", type=Path, default=DEFAULT_INTERP43_SUMMARY_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=20261244)
    args = parser.parse_args()

    _, summary = run_interp44(
        c1_dir=args.c1_dir,
        c2_dir=args.c2_dir,
        loop50m_r16_dir=args.loop50m_r16_dir,
        loop1m_r16_dir=args.loop1m_r16_dir,
        interp43_summary_path=args.interp43_summary_path,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
