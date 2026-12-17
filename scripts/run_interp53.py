#!/usr/bin/env python3
"""Run INTERP #53 (Phase 33 Seal: 32x Depth R=256, Plato's Key x Loop-MuP, 3-Pillar Latent Safety & 13,206g FIDE)."""

from __future__ import annotations

import json
from pathlib import Path

from chessfm.interp.interp53 import build_interp53_markdown_report, run_interp53_analysis


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    out_dir = repo / "results" / "phase33_interp53"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = run_interp53_analysis(
        loopmup_r256_path=repo
        / "results/phase33_loopmup_1m_r256_32x_sf/p33_loopmup_1m_r256_32x_sf_results/summary.json",
        loopmup_r8_r32_path=repo
        / "results/phase30_loopmup_1m_r8_vs_r32_sf/p30_loopmup_1m_r8_vs_r32_results/summary.json",
        loopmup_r64_path=repo
        / "results/phase31_loopmup_1m_r64_8x_sf/p31_loopmup_1m_r64_sf_results/summary.json",
        loopmup_r128_path=repo
        / "results/phase31_loopmup_1m_r128_16x_sf/p31_loopmup_1m_r128_16x_sf_results/summary.json",
        arloop_r8_r32_path=repo
        / "results/phase31_arloop_1m_r8_vs_r32_sf/p31_arloop_1m_r8_vs_r32_sf_results/summary.json",
        ouro_r8_r32_path=repo
        / "results/phase31_ouro_1m_r8_vs_r32_sf/p31_ouro_1m_r8_vs_r32_sf_results/summary.json",
        platos_key_loopmup_path=repo / "results/phase33_platos_key_loopmup/summary.json",
        latent_safety_frontier_path=repo / "results/phase33_latent_safety_frontier/summary.json",
        mcts2048_c1_path=repo
        / "results/phase31_loop1m_mcts2048_sf/p30_loop1m_scaled_mcts2048_sf_results/h2h_summary.json",
        mcts2048_c2_path=repo
        / "results/phase32_loop1m_mcts2048_c2/p32_loop1m_mcts2048_c2_results/h2h_summary.json",
        mcts2048_c3_path=repo
        / "results/phase33_loop1m_mcts2048_c3/p33_loop1m_mcts2048_c3_results/h2h_summary.json",
        m50_mcts256_c1_path=repo
        / "results/phase31_loop50m_mcts256_sf/p30_loop50m_scaled_mcts256_sf_results/h2h_summary.json",
        m50_mcts256_c2_path=repo
        / "results/phase33_loop50m_mcts256_c2/p33_loop50m_mcts256_c2_results/h2h_summary.json",
    )

    summary_path = out_dir / "interp53_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    md = build_interp53_markdown_report(summary)
    md_path = out_dir / "interp53_report.md"
    md_path.write_text(md + "\n")

    print(md)
    print(f"\nWrote {summary_path} and {md_path}")


if __name__ == "__main__":
    main()
