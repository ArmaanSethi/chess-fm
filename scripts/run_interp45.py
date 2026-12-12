#!/usr/bin/env python3
"""INTERP #45 Local CPU Runner ($0.00):
320-Game New Strict-FIDE Closure (10,022 -> 10,342 Audited Strict-FIDE Games):
  1. 120g Sub-1M Super-GM Search Scaling Law:
     ``loop_1m_scaled_pln`` (0.93M, zero-donor) @ MCTS-256 SF-17.1 (2400/2600/2800),
     exact log-linear search scaling law ``Elo(N) = a + b * log2(N)`` across N in {1, 32, 256},
     parameter efficiency ``Elo / log10(P)``, and contrast vs 40.8M N=1.
  2. 200g 40.8M 3-Point Live Inverted-U Latent Depth Curve:
     ``loop_50m_scaled`` (40.8M) @ R=4 N=1 SF-17.1 (2000..2800), paired with already-audited
     R=8 (INTERP #43) and R=16 (INTERP #44) baselines (no double-counting).
  3. Cumulative Strict-FIDE Ledger Verification:
     10,022 + 320 = 10,342 games, 0 violations.

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase28_interp45/interp45_report.json``
  - ``results/phase28_interp45/interp45_summary.json``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp45 import (
    analyze_50m_inverted_u_latent_depth_200g,
    analyze_sub1m_supergm_search_scaling_120g,
    build_compact_interp45_summary,
    build_strict_fide_ledger_verification_interp45,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase28_interp45"

DEFAULT_LOOP1M_MCTS256_DIR = (
    REPO_ROOT
    / "results"
    / "phase27_loop1m_scaled_mcts256_sf"
    / "p27_loop1m_scaled_mcts256_sf_results"
)
DEFAULT_LOOP50M_R4_DIR = (
    REPO_ROOT / "results" / "phase28_loop50m_scaled_r4_sf" / "p28_loop50m_scaled_r4_sf_results"
)
DEFAULT_INTERP43_SUMMARY_PATH = REPO_ROOT / "results" / "phase27_interp43" / "interp43_summary.json"
DEFAULT_INTERP44_SUMMARY_PATH = REPO_ROOT / "results" / "phase28_interp44" / "interp44_summary.json"


def run_interp45(
    *,
    loop1m_mcts256_dir: Path = DEFAULT_LOOP1M_MCTS256_DIR,
    loop50m_r4_dir: Path = DEFAULT_LOOP50M_R4_DIR,
    interp43_summary_path: Path = DEFAULT_INTERP43_SUMMARY_PATH,
    interp44_summary_path: Path = DEFAULT_INTERP44_SUMMARY_PATH,
    out_dir: Path = OUT_DIR,
    seed: int = 20261245,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full INTERP #45 forensic analysis and write sanitized JSON reports."""
    t0 = time.perf_counter()

    sub1m_120g = analyze_sub1m_supergm_search_scaling_120g(
        loop1m_mcts256_dir=loop1m_mcts256_dir,
        interp43_summary_path=interp43_summary_path,
        seed=seed,
    )
    inv_u_200g = analyze_50m_inverted_u_latent_depth_200g(
        loop50m_r4_dir=loop50m_r4_dir,
        interp43_summary_path=interp43_summary_path,
        interp44_summary_path=interp44_summary_path,
        seed=seed,
    )
    ledger = build_strict_fide_ledger_verification_interp45(
        sub1m_mcts256_120g_forensic=sub1m_120g["forensic_totals_120g"],
        loop50m_r4_200g_forensic=inv_u_200g["forensic_totals_200g"],
    )

    wall_sec = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "schema_version": "interp45_v1",
        "analysis": "INTERP #45",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": wall_sec,
        "strict_fide_ledger": ledger,
        "sub1m_supergm_search_scaling_120g": sub1m_120g,
        "loop50m_inverted_u_latent_depth_200g": inv_u_200g,
    }
    summary = build_compact_interp45_summary(report)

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
    report_path = out_dir / "interp45_report.json"
    summary_path = out_dir / "interp45_summary.json"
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
            "Run INTERP #45 320-Game New Strict-FIDE Closure (10,342g Ledger): "
            "0.93M Super-GM Search Scaling Law (120g) + 40.8M 3-Point Inverted-U Curve (200g)"
        )
    )
    parser.add_argument("--loop1m-mcts256-dir", type=Path, default=DEFAULT_LOOP1M_MCTS256_DIR)
    parser.add_argument("--loop50m-r4-dir", type=Path, default=DEFAULT_LOOP50M_R4_DIR)
    parser.add_argument("--interp43-summary-path", type=Path, default=DEFAULT_INTERP43_SUMMARY_PATH)
    parser.add_argument("--interp44-summary-path", type=Path, default=DEFAULT_INTERP44_SUMMARY_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=20261245)
    args = parser.parse_args()

    _, summary = run_interp45(
        loop1m_mcts256_dir=args.loop1m_mcts256_dir,
        loop50m_r4_dir=args.loop50m_r4_dir,
        interp43_summary_path=args.interp43_summary_path,
        interp44_summary_path=args.interp44_summary_path,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
