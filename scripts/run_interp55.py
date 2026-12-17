#!/usr/bin/env python3
"""Run INTERP #55 (Phase 35 Seal: Latent Sandbagging Elicitation & Causal SAE Double-Dissociation)."""

from __future__ import annotations

import json
from pathlib import Path

from chessfm.interp.interp55 import build_interp55_markdown_report, run_interp55_analysis


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    out_dir = repo / "results" / "phase35_interp55"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = run_interp55_analysis(
        phase35_summary_path=repo / "results/phase35_sandbagging_and_sae_causal/summary.json",
    )

    summary_path = out_dir / "interp55_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = build_interp55_markdown_report(summary)
    md_path = out_dir / "interp55_report.md"
    md_path.write_text(md + "\n", encoding="utf-8")

    print(md)
    print(f"\nWrote {summary_path} and {md_path}")


if __name__ == "__main__":
    main()
