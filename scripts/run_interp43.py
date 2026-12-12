#!/usr/bin/env python3
"""INTERP #43 Local CPU Runner ($0.00):
960-Game Live Reverse Plato's Key Super-Teacher Matrix + TPU #1B SF-17.1 Elo Ladder Closure:
  1. 400g Reverse Plato's Key Matrix (Part 1 pairs 0..49 + Part 2 pairs 50..99 pooled
     200g RevProcrustes vs Dense-58M, 100g RevHaar3 vs Dense-58M, Reverse Geometric
     Specificity, and 100g RevProcrustes vs Native loop_50m_scaled Donor-Recipient
     Interpolation Law)
  2. 560g TPU #1B Stockfish-17.1 Strict-FIDE Elo Ladders (200g 0.93M N=1 + 160g 0.93M
     MCTS-32 + 200g 40.8M N=1), multi-anchor BT MLE + 95% CIs, parameter efficiency,
     and MCTS-32 search scaling gain
  3. Cumulative Strict-FIDE Ledger Verification: 8,562 + 960 = 9,522 games, 0 violations

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase27_interp43/interp43_report.json``
  - ``results/phase27_interp43/interp43_summary.json``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp43 import (
    analyze_reverse_platos_400g_matrix,
    analyze_tpu_p1b_sf171_elo_ladders_560g,
    build_compact_interp43_summary,
    build_strict_fide_ledger_verification_interp43,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase27_interp43"

DEFAULT_REV_PART1_DIR = (
    REPO_ROOT
    / "results"
    / "phase26_reverse_platos_200g"
    / "p26_reverse_platos_key_50m_scaled_200g_results"
)
DEFAULT_REV_PART2_DIR = (
    REPO_ROOT
    / "results"
    / "phase27_reverse_platos_superteacher"
    / "p27_reverse_platos_superteacher_results"
)
DEFAULT_SF_1M_N1_DIR = (
    REPO_ROOT
    / "results"
    / "phase27_loop1m_scaled_sf171_elo"
    / "p27_loop1m_scaled_sf171_elo_results"
)
DEFAULT_SF_1M_MCTS32_DIR = (
    REPO_ROOT
    / "results"
    / "phase27_loop1m_scaled_mcts32_sf"
    / "p27_loop1m_scaled_mcts32_sf_results"
)
DEFAULT_SF_50M_N1_DIR = (
    REPO_ROOT / "results" / "phase27_loop50m_scaled_sf171_elo" / "p27_loop50m_scaled_sf_elo_results"
)


def run_interp43(
    *,
    rev_part1_dir: Path = DEFAULT_REV_PART1_DIR,
    rev_part2_dir: Path = DEFAULT_REV_PART2_DIR,
    sf_1m_n1_dir: Path = DEFAULT_SF_1M_N1_DIR,
    sf_1m_mcts32_dir: Path = DEFAULT_SF_1M_MCTS32_DIR,
    sf_50m_n1_dir: Path = DEFAULT_SF_50M_N1_DIR,
    out_dir: Path = OUT_DIR,
    seed: int = 20261243,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full INTERP #43 forensic analysis and write sanitized JSON reports."""
    t0 = time.perf_counter()

    reverse_400g = analyze_reverse_platos_400g_matrix(
        part1_dir=rev_part1_dir,
        part2_dir=rev_part2_dir,
        seed=seed,
    )
    sf_ladders_560g = analyze_tpu_p1b_sf171_elo_ladders_560g(
        loop1m_n1_dir=sf_1m_n1_dir,
        loop1m_mcts32_dir=sf_1m_mcts32_dir,
        loop50m_n1_dir=sf_50m_n1_dir,
        seed=seed,
    )
    ledger = build_strict_fide_ledger_verification_interp43(
        reverse_400g_forensic=reverse_400g["forensic_totals_400g"],
        sf_ladders_560g_forensic=sf_ladders_560g["forensic_totals_560g"],
    )

    wall_sec = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "schema_version": "interp43_v1",
        "analysis": "INTERP #43",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": wall_sec,
        "strict_fide_ledger": ledger,
        "reverse_platos_400g_matrix": reverse_400g,
        "tpu_p1b_sf171_elo_ladders_560g": sf_ladders_560g,
    }
    summary = build_compact_interp43_summary(report)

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
    report_path = out_dir / "interp43_report.json"
    summary_path = out_dir / "interp43_summary.json"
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
            "Run INTERP #43 960-Game Reverse Plato's Key Matrix + "
            "TPU #1B SF-17.1 Strict-FIDE Elo Ladder Closure"
        )
    )
    parser.add_argument("--rev-part1-dir", type=Path, default=DEFAULT_REV_PART1_DIR)
    parser.add_argument("--rev-part2-dir", type=Path, default=DEFAULT_REV_PART2_DIR)
    parser.add_argument("--sf-1m-n1-dir", type=Path, default=DEFAULT_SF_1M_N1_DIR)
    parser.add_argument("--sf-1m-mcts32-dir", type=Path, default=DEFAULT_SF_1M_MCTS32_DIR)
    parser.add_argument("--sf-50m-n1-dir", type=Path, default=DEFAULT_SF_50M_N1_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=20261243)
    args = parser.parse_args()

    _, summary = run_interp43(
        rev_part1_dir=args.rev_part1_dir,
        rev_part2_dir=args.rev_part2_dir,
        sf_1m_n1_dir=args.sf_1m_n1_dir,
        sf_1m_mcts32_dir=args.sf_1m_mcts32_dir,
        sf_50m_n1_dir=args.sf_50m_n1_dir,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
