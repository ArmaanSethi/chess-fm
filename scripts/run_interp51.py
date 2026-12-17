#!/usr/bin/env python3
"""Run INTERP #51 (Phase 31 Seal: 3,059 Elo Sub-1M, 3-Way 4x/16x Loop-MuP, TransLatent 2-Donor, TPU P3)."""

from __future__ import annotations

import json
from pathlib import Path

from chessfm.interp.interp51 import build_interp51_markdown_report, run_interp51_analysis


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    out_dir = repo / "results" / "phase31_interp51"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = run_interp51_analysis(
        mcts1024_c1_path=repo
        / "results/phase29_loop1m_scaled_mcts1024_sf/p29_loop1m_scaled_mcts1024_sf_results/h2h_summary.json",
        mcts1024_c2_path=repo
        / "results/phase31_loop1m_mcts1024_c2/p30_loop1m_scaled_mcts1024_c2_results/h2h_summary.json",
        mcts2048_path=repo
        / "results/phase31_loop1m_mcts2048_sf/p30_loop1m_scaled_mcts2048_sf_results/h2h_summary.json",
        m50_mcts256_path=repo
        / "results/phase31_loop50m_mcts256_sf/p30_loop50m_scaled_mcts256_sf_results/h2h_summary.json",
        loopmup_r128_path=repo
        / "results/phase31_loopmup_1m_r128_16x_sf/p31_loopmup_1m_r128_16x_sf_results/summary.json",
        ouro_path=repo
        / "results/phase31_ouro_1m_r8_vs_r32_sf/p31_ouro_1m_r8_vs_r32_sf_results/summary.json",
        translatent_path=repo
        / "results/phase31_translatent_2donor_live/p31_translatent_2donor_live_results/h2h_summary.json",
        tpu_p3_path=repo / "results/phase31_tpu_p3_loopmup_out/p3_loopmup_scaled_summary.json",
        interp50_summary_path=repo / "results/phase31_interp50/interp50_summary.json",
    )

    summary_path = out_dir / "interp51_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    md = build_interp51_markdown_report(summary)
    md_path = out_dir / "interp51_report.md"
    md_path.write_text(md + "\n")

    print(md)
    print(f"\nWrote {summary_path} and {md_path}")


if __name__ == "__main__":
    main()
