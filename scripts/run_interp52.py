#!/usr/bin/env python3
"""Run INTERP #52 (Phase 32 Seal: 40g 3,037.21 Elo Sub-1M Replication, 1M/50M Scaled Loop-MuP Live Proof)."""

from __future__ import annotations

import json
from pathlib import Path

from chessfm.interp.interp52 import build_interp52_markdown_report, run_interp52_analysis


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    out_dir = repo / "results" / "phase32_interp52"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = run_interp52_analysis(
        mcts2048_c1_path=repo
        / "results/phase31_loop1m_mcts2048_sf/p30_loop1m_scaled_mcts2048_sf_results/h2h_summary.json",
        mcts2048_c2_path=repo
        / "results/phase32_loop1m_mcts2048_c2/p32_loop1m_mcts2048_c2_results/h2h_summary.json",
        loopmup_1m_path=repo
        / "results/phase32_loop1m_mup_scaled_r8_vs_r32/p30_loopmup_1m_r8_vs_r32_results/summary.json",
        loopmup_50m_path=repo
        / "results/phase32_loop50m_mup_scaled_r8_vs_r32/p30_loopmup_1m_r8_vs_r32_results/summary.json",
    )

    summary_path = out_dir / "interp52_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    md = build_interp52_markdown_report(summary)
    md_path = out_dir / "interp52_report.md"
    md_path.write_text(md + "\n")

    print(md)
    print(f"\nWrote {summary_path} and {md_path}")


if __name__ == "__main__":
    main()
