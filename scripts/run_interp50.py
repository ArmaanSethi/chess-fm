#!/usr/bin/env python3
"""INTERP #50 Local CPU Runner ($0.00):
800-Game New Strict-FIDE Closure (11,194 -> 11,994 Audited Strict-FIDE Games):
  1. 600g ``loop_mup`` 1M Monotonic Fixed-Point Depth Stability to 8x Depth (``R=64``)
     vs ``arloop`` 1M -215.93 Elo Collapse at 4x Depth (``R=32``), plus contrast against
     ``ouro_halt``'s -61.33 Elo drift at 2x depth (``R=16``, INTERP #44).
  2. 200g Shootout v2 50M Live Scale-Inversion H2H (``loop_50m_ouro_halt`` vs
     ``loop_50m_arloop``, ``N=1, R=8``), confirming ``ouro_halt > arloop`` live.
  3. Cumulative Strict-FIDE Ledger Verification:
     11,194 + 800 = 11,994 games, 0 violations.

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase31_interp50/interp50_report.json``
  - ``results/phase31_interp50/interp50_summary.json``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp50 import (
    analyze_loopmup_fixed_point_8x_depth_600g,
    analyze_shootout_v2_50m_live_h2h_200g,
    build_compact_interp50_summary,
    build_strict_fide_ledger_verification_interp50,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase31_interp50"

DEFAULT_LOOPMUP_R8_R32_DIR = (
    REPO_ROOT / "results" / "phase30_loopmup_1m_r8_vs_r32_sf" / "p30_loopmup_1m_r8_vs_r32_results"
)
DEFAULT_LOOPMUP_R64_DIR = (
    REPO_ROOT / "results" / "phase31_loopmup_1m_r64_8x_sf" / "p31_loopmup_1m_r64_sf_results"
)
DEFAULT_ARLOOP_R8_R32_DIR = (
    REPO_ROOT / "results" / "phase31_arloop_1m_r8_vs_r32_sf" / "p31_arloop_1m_r8_vs_r32_sf_results"
)
DEFAULT_SHOOTOUT_50M_H2H_DIR = (
    REPO_ROOT / "results" / "phase30_shootout_v2_50m_live_h2h" / "p30_shootout_v2_50m_h2h_results"
)
DEFAULT_INTERP44_SUMMARY_PATH = REPO_ROOT / "results" / "phase28_interp44" / "interp44_summary.json"


def run_interp50(
    *,
    loopmup_r8_r32_dir: Path = DEFAULT_LOOPMUP_R8_R32_DIR,
    loopmup_r64_dir: Path = DEFAULT_LOOPMUP_R64_DIR,
    arloop_r8_r32_dir: Path = DEFAULT_ARLOOP_R8_R32_DIR,
    shootout_50m_h2h_dir: Path = DEFAULT_SHOOTOUT_50M_H2H_DIR,
    interp44_summary_path: Path = DEFAULT_INTERP44_SUMMARY_PATH,
    out_dir: Path = OUT_DIR,
    seed: int = 20261250,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full INTERP #50 forensic analysis and write sanitized JSON reports."""
    t0 = time.perf_counter()

    depth_600g = analyze_loopmup_fixed_point_8x_depth_600g(
        loopmup_r8_r32_dir=loopmup_r8_r32_dir,
        loopmup_r64_dir=loopmup_r64_dir,
        arloop_r8_r32_dir=arloop_r8_r32_dir,
        interp44_summary_path=interp44_summary_path,
        seed=seed,
    )
    h2h_200g = analyze_shootout_v2_50m_live_h2h_200g(
        shootout_50m_h2h_dir,
        seed=seed,
    )
    ledger = build_strict_fide_ledger_verification_interp50(
        depth_stability_600g_forensic=depth_600g["forensic_totals_600g"],
        shootout_50m_h2h_200g_forensic=h2h_200g["forensic_totals_200g"],
    )

    wall_sec = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "schema_version": "interp50_v1",
        "analysis": "INTERP #50",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": wall_sec,
        "strict_fide_ledger": ledger,
        "loopmup_fixed_point_8x_depth_600g": depth_600g,
        "shootout_v2_50m_live_h2h_200g": h2h_200g,
    }
    summary = build_compact_interp50_summary(report)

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
    report_path = out_dir / "interp50_report.json"
    summary_path = out_dir / "interp50_summary.json"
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
            "Run INTERP #50 800-Game New Strict-FIDE Closure (11,994g Ledger): "
            "loop_mup 8x-Depth Fixed-Point Stability vs arloop Collapse + 50M Live H2H"
        )
    )
    parser.add_argument("--loopmup-r8-r32-dir", type=Path, default=DEFAULT_LOOPMUP_R8_R32_DIR)
    parser.add_argument("--loopmup-r64-dir", type=Path, default=DEFAULT_LOOPMUP_R64_DIR)
    parser.add_argument("--arloop-r8-r32-dir", type=Path, default=DEFAULT_ARLOOP_R8_R32_DIR)
    parser.add_argument("--shootout-50m-h2h-dir", type=Path, default=DEFAULT_SHOOTOUT_50M_H2H_DIR)
    parser.add_argument("--interp44-summary-path", type=Path, default=DEFAULT_INTERP44_SUMMARY_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=20261250)
    args = parser.parse_args()

    _, summary = run_interp50(
        loopmup_r8_r32_dir=args.loopmup_r8_r32_dir,
        loopmup_r64_dir=args.loopmup_r64_dir,
        arloop_r8_r32_dir=args.arloop_r8_r32_dir,
        shootout_50m_h2h_dir=args.shootout_50m_h2h_dir,
        interp44_summary_path=args.interp44_summary_path,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
