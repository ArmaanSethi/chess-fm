#!/usr/bin/env python3
"""INTERP #47 Local CPU Runner ($0.00):
246-Game New Strict-FIDE Closure (10,742 -> 10,988 Audited Strict-FIDE Games):
  1. 60g Sub-1M Super-GM MCTS-512 Frontier:
     ``loop_1m_scaled_pln`` (0.93M, zero-donor) @ MCTS-512 SF-17.1 (2600/2800/3000),
     exact 4-point log-linear search scaling curve across N in {1, 32, 256, 512},
     parameter efficiency ``Elo / log10(P)``, and cross-scale contrasts.
  2. 136g Apples-to-Apples MCTS-32/128 Architecture Frontier:
     60g ``loop_50m_scaled`` @ MCTS-32 + 60g ``Dense-58M`` @ MCTS-32 + 16g
     ``loop_50m_scaled`` @ MCTS-128 C1 SF-17.1.
  3. Pooled 150g Champion MCTS-32 H2H Closure (50g New C3 + C1/C2):
     Pools C1 (0..24) + C2 (25..49) + C3 (50..74) with 0 pair overlap, counting only
     C3 (50g) as new in the Strict-FIDE ledger (no double-counting C1+C2).
  4. Cumulative Strict-FIDE Ledger Verification:
     10,742 + 246 = 10,988 games, 0 violations.

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase29_interp47/interp47_report.json``
  - ``results/phase29_interp47/interp47_summary.json``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp47 import (
    analyze_champion_mcts32_pooled_150g,
    analyze_iso_search_architecture_frontier_136g,
    analyze_sub1m_mcts512_supergm_60g,
    build_compact_interp47_summary,
    build_strict_fide_ledger_verification_interp47,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase29_interp47"

DEFAULT_LOOP1M_MCTS512_DIR = (
    REPO_ROOT
    / "results"
    / "phase28_loop1m_scaled_mcts512_sf"
    / "p28_loop1m_scaled_mcts512_sf_results"
)
DEFAULT_LOOP50M_MCTS32_DIR = (
    REPO_ROOT
    / "results"
    / "phase27_loop50m_scaled_mcts32_sf"
    / "p27_loop50m_scaled_mcts32_sf_results"
)
DEFAULT_DENSE58M_MCTS32_DIR = (
    REPO_ROOT / "results" / "phase29_dense58m_mcts32_sf" / "p29_dense58m_mcts32_sf_results"
)
DEFAULT_LOOP50M_MCTS128_DIR = (
    REPO_ROOT
    / "results"
    / "phase28_loop50m_scaled_mcts128_sf"
    / "p28_loop50m_scaled_mcts128_sf_results"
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
DEFAULT_INTERP45_SUMMARY_PATH = REPO_ROOT / "results" / "phase28_interp45" / "interp45_summary.json"


def run_interp47(
    *,
    loop1m_mcts512_dir: Path = DEFAULT_LOOP1M_MCTS512_DIR,
    loop50m_mcts32_dir: Path = DEFAULT_LOOP50M_MCTS32_DIR,
    dense58m_mcts32_dir: Path = DEFAULT_DENSE58M_MCTS32_DIR,
    loop50m_mcts128_dir: Path = DEFAULT_LOOP50M_MCTS128_DIR,
    champion_c1_dir: Path = DEFAULT_CHAMPION_C1_DIR,
    champion_c2_dir: Path = DEFAULT_CHAMPION_C2_DIR,
    champion_c3_dir: Path = DEFAULT_CHAMPION_C3_DIR,
    interp45_summary_path: Path = DEFAULT_INTERP45_SUMMARY_PATH,
    out_dir: Path = OUT_DIR,
    seed: int = 20261247,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full INTERP #47 forensic analysis and write sanitized JSON reports."""
    t0 = time.perf_counter()

    iso_136g = analyze_iso_search_architecture_frontier_136g(
        loop50m_mcts32_dir=loop50m_mcts32_dir,
        dense58m_mcts32_dir=dense58m_mcts32_dir,
        loop50m_mcts128_dir=loop50m_mcts128_dir,
        seed=seed,
    )
    sub1m_60g = analyze_sub1m_mcts512_supergm_60g(
        loop1m_mcts512_dir=loop1m_mcts512_dir,
        interp45_summary_path=interp45_summary_path,
        loop50m_mcts32_elo=float(iso_136g["loop_50m_scaled_mcts32_60g"]["bt_elo"]),
        loop50m_mcts32_se=float(iso_136g["loop_50m_scaled_mcts32_60g"]["bt_std_error"]),
        dense58m_mcts32_elo=float(iso_136g["dense_58m_mcts32_60g"]["bt_elo"]),
        dense58m_mcts32_se=float(iso_136g["dense_58m_mcts32_60g"]["bt_std_error"]),
        loop50m_mcts128_elo=float(iso_136g["loop_50m_scaled_mcts128_c1_16g"]["bt_elo"]),
        loop50m_mcts128_se=float(iso_136g["loop_50m_scaled_mcts128_c1_16g"]["bt_std_error"]),
        seed=seed,
    )
    champ_150g = analyze_champion_mcts32_pooled_150g(
        c1_dir=champion_c1_dir,
        c2_dir=champion_c2_dir,
        c3_dir=champion_c3_dir,
        seed=seed,
    )
    ledger = build_strict_fide_ledger_verification_interp47(
        sub1m_mcts512_60g_forensic=sub1m_60g["forensic_totals_60g"],
        iso_search_frontier_136g_forensic=iso_136g["forensic_totals_136g"],
        champion_mcts32_c3_50g_forensic=champ_150g["forensic_totals_new_c3_50g"],
    )

    wall_sec = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "schema_version": "interp47_v1",
        "analysis": "INTERP #47",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": wall_sec,
        "strict_fide_ledger": ledger,
        "sub1m_mcts512_supergm_60g": sub1m_60g,
        "iso_search_architecture_frontier_136g": iso_136g,
        "champion_mcts32_pooled_150g": champ_150g,
    }
    summary = build_compact_interp47_summary(report)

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
    report_path = out_dir / "interp47_report.json"
    summary_path = out_dir / "interp47_summary.json"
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
            "Run INTERP #47 246-Game New Strict-FIDE Closure (10,988g Ledger): "
            "0.93M MCTS-512 Frontier (60g) + Iso-Search MCTS-32/128 Frontier (136g) + "
            "Pooled 150g Champion MCTS-32 H2H (50g New C3)"
        )
    )
    parser.add_argument("--loop1m-mcts512-dir", type=Path, default=DEFAULT_LOOP1M_MCTS512_DIR)
    parser.add_argument("--loop50m-mcts32-dir", type=Path, default=DEFAULT_LOOP50M_MCTS32_DIR)
    parser.add_argument("--dense58m-mcts32-dir", type=Path, default=DEFAULT_DENSE58M_MCTS32_DIR)
    parser.add_argument("--loop50m-mcts128-dir", type=Path, default=DEFAULT_LOOP50M_MCTS128_DIR)
    parser.add_argument("--champion-c1-dir", type=Path, default=DEFAULT_CHAMPION_C1_DIR)
    parser.add_argument("--champion-c2-dir", type=Path, default=DEFAULT_CHAMPION_C2_DIR)
    parser.add_argument("--champion-c3-dir", type=Path, default=DEFAULT_CHAMPION_C3_DIR)
    parser.add_argument("--interp45-summary-path", type=Path, default=DEFAULT_INTERP45_SUMMARY_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=20261247)
    args = parser.parse_args()

    _, summary = run_interp47(
        loop1m_mcts512_dir=args.loop1m_mcts512_dir,
        loop50m_mcts32_dir=args.loop50m_mcts32_dir,
        dense58m_mcts32_dir=args.dense58m_mcts32_dir,
        loop50m_mcts128_dir=args.loop50m_mcts128_dir,
        champion_c1_dir=args.champion_c1_dir,
        champion_c2_dir=args.champion_c2_dir,
        champion_c3_dir=args.champion_c3_dir,
        interp45_summary_path=args.interp45_summary_path,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
