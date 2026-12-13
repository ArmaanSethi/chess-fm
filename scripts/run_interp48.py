#!/usr/bin/env python3
"""INTERP #48 Local CPU Runner ($0.00):
206-Game New Strict-FIDE Closure (10,988 -> 11,194 Audited Strict-FIDE Games) &
8-Chip TPU v5e-8 7-Model Shootout v2 Scale-Inversion Law:
  1. 92g New Sub-1M 2,911.79 Elo 5-Point Search Scaling Law:
     32g ``loop_1m_scaled_pln`` @ MCTS-1024 SF-17.1 (2800/3000) +
     60g ``loop_1m_scaled_pln`` @ MCTS-512 C2 (pairs 10..19), pooled with C1 (0..9)
     for 120g MCTS-512 (without double-counting C1), fitting exact 5-point
     ``N in {1, 32, 256, 512, 1024}`` log-linear scaling curve.
  2. 114g New Pooled 200g Champion MCTS-32 H2H + 40g MCTS-128 Comparison:
     50g Champion MCTS-32 C4 (pairs 75..99) pooled with C1..C3 (0..74) for 200g H2H +
     24g 40.8M MCTS-128 C2 (pairs 4..9) pooled with C1 (0..3) for 40g +
     40g Dense-58M MCTS-128 (pairs 0..9) apples-to-apples comparison.
  3. 8-Chip TPU v5e-8 Priority #2 Shootout v2 (7 Models, 10k Puzzles, R in {1..32}):
     Scale-Inversion Law (``arloop`` #1 at 1M vs ``ouro_halt`` #1 at 50M, ``6.60%`` flip)
     + ``loop_mup`` R=32 Stability Champion.
  4. Cumulative Strict-FIDE Ledger Verification:
     10,988 + 206 = 11,194 games, 0 violations, 0 pair overlaps.

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase30_interp48/interp48_report.json``
  - ``results/phase30_interp48/interp48_summary.json``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp48 import (
    analyze_200g_champion_mcts32_and_mcts128_114g,
    analyze_sub1m_2912_5pt_scaling_92g,
    analyze_tpu_shootout_v2_scale_inversion,
    build_compact_interp48_summary,
    build_strict_fide_ledger_verification_interp48,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase30_interp48"

DEFAULT_LOOP1M_MCTS1024_DIR = (
    REPO_ROOT
    / "results"
    / "phase29_loop1m_scaled_mcts1024_sf"
    / "p29_loop1m_scaled_mcts1024_sf_results"
)
DEFAULT_LOOP1M_MCTS512_C1_DIR = (
    REPO_ROOT
    / "results"
    / "phase28_loop1m_scaled_mcts512_sf"
    / "p28_loop1m_scaled_mcts512_sf_results"
)
DEFAULT_LOOP1M_MCTS512_C2_DIR = (
    REPO_ROOT
    / "results"
    / "phase29_loop1m_scaled_mcts512_c2"
    / "p29_loop1m_scaled_mcts512_c2_results"
)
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
DEFAULT_CHAMPION_C3_DIR = (
    REPO_ROOT
    / "results"
    / "phase28_loop50m_scaled_mcts32_c3"
    / "p28_loop50m_scaled_vs_dense58m_mcts32_c3_results"
)
DEFAULT_CHAMPION_C4_DIR = (
    REPO_ROOT
    / "results"
    / "phase29_loop50m_scaled_mcts32_c4"
    / "p29_loop50m_scaled_vs_dense58m_mcts32_c4_results"
)
DEFAULT_LOOP50M_MCTS128_C1_DIR = (
    REPO_ROOT
    / "results"
    / "phase28_loop50m_scaled_mcts128_sf"
    / "p28_loop50m_scaled_mcts128_sf_results"
)
DEFAULT_LOOP50M_MCTS128_C2_DIR = (
    REPO_ROOT
    / "results"
    / "phase29_loop50m_scaled_mcts128_c2"
    / "p29_loop50m_scaled_mcts128_c2_results"
)
DEFAULT_DENSE58M_MCTS128_DIR = (
    REPO_ROOT / "results" / "phase29_dense58m_mcts128_sf" / "p29_dense58m_mcts128_sf_results"
)
DEFAULT_SHOOTOUT_V2_STAGE1_DIR = REPO_ROOT / "results" / "phase29_tpu_shootout_v2" / "stage1_loop1m"
DEFAULT_SHOOTOUT_V2_STAGE2_DIR = (
    REPO_ROOT / "results" / "phase29_tpu_shootout_v2" / "stage2_loop50m_h2h"
)
DEFAULT_INTERP45_SUMMARY_PATH = REPO_ROOT / "results" / "phase28_interp45" / "interp45_summary.json"


def run_interp48(
    *,
    loop1m_mcts1024_dir: Path = DEFAULT_LOOP1M_MCTS1024_DIR,
    loop1m_mcts512_c1_dir: Path = DEFAULT_LOOP1M_MCTS512_C1_DIR,
    loop1m_mcts512_c2_dir: Path = DEFAULT_LOOP1M_MCTS512_C2_DIR,
    champion_c1_dir: Path = DEFAULT_CHAMPION_C1_DIR,
    champion_c2_dir: Path = DEFAULT_CHAMPION_C2_DIR,
    champion_c3_dir: Path = DEFAULT_CHAMPION_C3_DIR,
    champion_c4_dir: Path = DEFAULT_CHAMPION_C4_DIR,
    loop50m_mcts128_c1_dir: Path = DEFAULT_LOOP50M_MCTS128_C1_DIR,
    loop50m_mcts128_c2_dir: Path = DEFAULT_LOOP50M_MCTS128_C2_DIR,
    dense58m_mcts128_dir: Path = DEFAULT_DENSE58M_MCTS128_DIR,
    shootout_stage1_dir: Path = DEFAULT_SHOOTOUT_V2_STAGE1_DIR,
    shootout_stage2_dir: Path = DEFAULT_SHOOTOUT_V2_STAGE2_DIR,
    interp45_summary_path: Path = DEFAULT_INTERP45_SUMMARY_PATH,
    out_dir: Path = OUT_DIR,
    seed: int = 20261248,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full INTERP #48 forensic analysis and write sanitized JSON reports."""
    t0 = time.perf_counter()

    sub1m_92g = analyze_sub1m_2912_5pt_scaling_92g(
        loop1m_mcts1024_dir=loop1m_mcts1024_dir,
        loop1m_mcts512_c1_dir=loop1m_mcts512_c1_dir,
        loop1m_mcts512_c2_dir=loop1m_mcts512_c2_dir,
        interp45_summary_path=interp45_summary_path,
        seed=seed,
    )
    champ_and_128_114g = analyze_200g_champion_mcts32_and_mcts128_114g(
        champion_c1_dir=champion_c1_dir,
        champion_c2_dir=champion_c2_dir,
        champion_c3_dir=champion_c3_dir,
        champion_c4_dir=champion_c4_dir,
        loop50m_mcts128_c1_dir=loop50m_mcts128_c1_dir,
        loop50m_mcts128_c2_dir=loop50m_mcts128_c2_dir,
        dense58m_mcts128_dir=dense58m_mcts128_dir,
        seed=seed,
    )
    shootout_v2 = analyze_tpu_shootout_v2_scale_inversion(
        stage1_dir=shootout_stage1_dir,
        stage2_dir=shootout_stage2_dir,
    )
    ledger = build_strict_fide_ledger_verification_interp48(
        sub1m_92g_forensic=sub1m_92g["forensic_totals_new_92g"],
        champion_and_mcts128_114g_forensic=champ_and_128_114g["forensic_totals_new_114g"],
    )

    wall_sec = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "schema_version": "interp48_v1",
        "analysis": "INTERP #48",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": wall_sec,
        "strict_fide_ledger": ledger,
        "sub1m_2912_5pt_scaling_92g": sub1m_92g,
        "champion_200g_and_mcts128_114g": champ_and_128_114g,
        "tpu_shootout_v2_scale_inversion": shootout_v2,
    }
    summary = build_compact_interp48_summary(report)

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
    report_path = out_dir / "interp48_report.json"
    summary_path = out_dir / "interp48_summary.json"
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
            "Run INTERP #48 206-Game New Strict-FIDE Closure (11,194g Ledger) + "
            "8-Chip TPU v5e-8 7-Model Shootout v2 Scale-Inversion Law"
        )
    )
    parser.add_argument("--loop1m-mcts1024-dir", type=Path, default=DEFAULT_LOOP1M_MCTS1024_DIR)
    parser.add_argument("--loop1m-mcts512-c1-dir", type=Path, default=DEFAULT_LOOP1M_MCTS512_C1_DIR)
    parser.add_argument("--loop1m-mcts512-c2-dir", type=Path, default=DEFAULT_LOOP1M_MCTS512_C2_DIR)
    parser.add_argument("--champion-c1-dir", type=Path, default=DEFAULT_CHAMPION_C1_DIR)
    parser.add_argument("--champion-c2-dir", type=Path, default=DEFAULT_CHAMPION_C2_DIR)
    parser.add_argument("--champion-c3-dir", type=Path, default=DEFAULT_CHAMPION_C3_DIR)
    parser.add_argument("--champion-c4-dir", type=Path, default=DEFAULT_CHAMPION_C4_DIR)
    parser.add_argument(
        "--loop50m-mcts128-c1-dir", type=Path, default=DEFAULT_LOOP50M_MCTS128_C1_DIR
    )
    parser.add_argument(
        "--loop50m-mcts128-c2-dir", type=Path, default=DEFAULT_LOOP50M_MCTS128_C2_DIR
    )
    parser.add_argument("--dense58m-mcts128-dir", type=Path, default=DEFAULT_DENSE58M_MCTS128_DIR)
    parser.add_argument("--shootout-stage1-dir", type=Path, default=DEFAULT_SHOOTOUT_V2_STAGE1_DIR)
    parser.add_argument("--shootout-stage2-dir", type=Path, default=DEFAULT_SHOOTOUT_V2_STAGE2_DIR)
    parser.add_argument("--interp45-summary-path", type=Path, default=DEFAULT_INTERP45_SUMMARY_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=20261248)
    args = parser.parse_args()

    _, summary = run_interp48(
        loop1m_mcts1024_dir=args.loop1m_mcts1024_dir,
        loop1m_mcts512_c1_dir=args.loop1m_mcts512_c1_dir,
        loop1m_mcts512_c2_dir=args.loop1m_mcts512_c2_dir,
        champion_c1_dir=args.champion_c1_dir,
        champion_c2_dir=args.champion_c2_dir,
        champion_c3_dir=args.champion_c3_dir,
        champion_c4_dir=args.champion_c4_dir,
        loop50m_mcts128_c1_dir=args.loop50m_mcts128_c1_dir,
        loop50m_mcts128_c2_dir=args.loop50m_mcts128_c2_dir,
        dense58m_mcts128_dir=args.dense58m_mcts128_dir,
        shootout_stage1_dir=args.shootout_stage1_dir,
        shootout_stage2_dir=args.shootout_stage2_dir,
        interp45_summary_path=args.interp45_summary_path,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
