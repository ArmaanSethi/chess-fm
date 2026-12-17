#!/usr/bin/env python3
"""Run INTERP #54 (Phase 34 Seal: Universal Cross-Arch Top-K Safety SAE & Zero-Shot Safety Steering)."""

from __future__ import annotations

import json
from pathlib import Path

from chessfm.interp.interp54 import build_interp54_markdown_report, run_interp54_analysis


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    out_dir = repo / "results" / "phase34_interp54"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = run_interp54_analysis(
        phase34_summary_path=repo / "results/phase34_sota_safety_steering_sae/summary.json",
    )

    summary_path = out_dir / "interp54_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = build_interp54_markdown_report(summary)
    md_path = out_dir / "interp54_report.md"
    md_path.write_text(md + "\n", encoding="utf-8")

    print(md)
    print(f"\nWrote {summary_path} and {md_path}")


if __name__ == "__main__":
    main()
