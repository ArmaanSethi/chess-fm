"""Run INTERP #23 — Unified Explicit-CoT vs. Silent-Latent Harmonized Audit.

Zero-GPU, zero-Stockfish pure-data synthesis that ingests raw audited JSON
artifacts on disk, machine-verifies 1-to-1 raw JSON traceability for every
non-null metric cell, computes pairwise efficiency and localization sparsity
ratios, and writes:
  - ``results/phase17_interp23/interp23_track_comparison.json``
  - ``results/phase17_interp23/interp23_summary.json``
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from chessfm.interp.interp23 import (
    build_interp23_summary,
    compute_efficiency_ratios,
    extract_harmonized_rows_from_repo,
    render_markdown_comparison_table,
    validate_traceability_manifest,
)

DEFAULT_PAIRWISE_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("t1_qwen3_4b_e3b_sharp_wdl", "t2_loopchess_1m_fp32_r8"),
    ("t1_qwen3_4b_e3b_sharp_wdl", "t2_loopchess_1m_onnx_q8q4_r8"),
    ("t1_qwen3_4b_e3b_sharp_wdl", "t2_loopchess_50m_base_r8"),
    ("t1_qwen3_4b_e3b_sharp_wdl", "t2_loopchess_50m_pln_r12"),
    ("t1_qwen3_4b_e3b_sharp_wdl", "t2_dense_scale_50m"),
    ("t1_qwen3_4b_e2a_sft", "t2_loopchess_50m_base_r8"),
    ("t1_qwen3_4b_e0_grpo_s2_think_on", "t2_loopchess_50m_base_r8"),
    ("t1_qwen3_4b_e0_grpo_s2_think_on", "t2_loopchess_1m_fp32_r8"),
    ("t2_loopchess_50m_base_r8", "t2_dense_scale_50m"),
    ("t2_loopchess_50m_base_r8", "t2_loopchess_1m_fp32_r8"),
    ("t2_loopchess_50m_pln_r12", "t2_loopchess_50m_base_r8"),
)


def _get_git_sha(repo_root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:  # noqa: BLE001
        return None


def run_interp23(
    repo_root: Path,
    output_dir: Path,
    *,
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Execute full INTERP #23 ingestion, traceability audit, and JSON emission."""
    rows, localization_synthesis = extract_harmonized_rows_from_repo(repo_root)
    traceability_report = validate_traceability_manifest(
        rows,
        repo_root=repo_root,
        verify_on_disk=True,
        tol=tol,
    )
    if not traceability_report["passed"]:
        err_preview = "\n".join(f"  - {e}" for e in traceability_report["errors"][:20])
        raise RuntimeError(
            f"INTERP #23 traceability verification FAILED with {traceability_report['error_count']} error(s):\n"
            f"{err_preview}"
        )

    row_by_id = {r["row_id"]: r for r in rows}
    baseline_acpl = row_by_id["t1_qwen3_4b_base_think_off"]["metrics"]["constrained_acpl_cp"]

    pairwise: list[dict[str, Any]] = []
    for ref_id, cand_id in DEFAULT_PAIRWISE_COMPARISONS:
        pairwise.append(
            compute_efficiency_ratios(
                row_by_id[ref_id],
                row_by_id[cand_id],
                baseline_acpl_cp=baseline_acpl,
            )
        )

    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    metadata = {
        "generated_at_utc": now_utc,
        "git_sha": _get_git_sha(repo_root),
        "repo_root": str(repo_root),
        "baseline_acpl_cp_row": "t1_qwen3_4b_base_think_off",
        "baseline_acpl_cp": baseline_acpl,
    }

    summary = build_interp23_summary(
        rows,
        pairwise,
        traceability_report,
        localization_synthesis=localization_synthesis,
        metadata=metadata,
    )

    comparison_payload = {
        "experiment": summary["experiment"],
        "gap_closed": summary["gap_closed"],
        "generated_at_utc": now_utc,
        "git_sha": metadata["git_sha"],
        "compute_cost_usd": 0.0,
        "traceability_audit": traceability_report,
        "rows": rows,
        "pairwise_efficiency_ratios": pairwise,
        "localization_synthesis": localization_synthesis,
        "markdown_table": render_markdown_comparison_table(rows),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    comp_path = output_dir / "interp23_track_comparison.json"
    summary_path = output_dir / "interp23_summary.json"
    comp_path.write_text(json.dumps(comparison_payload, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return {
        "comparison_path": str(comp_path),
        "summary_path": str(summary_path),
        "traceability_report": traceability_report,
        "summary": summary,
        "markdown_table": comparison_payload["markdown_table"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run INTERP #23 Track 1 vs Track 2 harmonized audit (zero GPU / zero Stockfish)."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root containing results/, web/data/, and docs/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/phase17_interp23"),
        help="Output directory for interp23_track_comparison.json and interp23_summary.json.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    out_dir = args.output_dir if args.output_dir.is_absolute() else (repo_root / args.output_dir)

    result = run_interp23(repo_root, out_dir)
    tr = result["traceability_report"]
    print(
        f"[INTERP #23] Traceability PASSED: {tr['verified_on_disk_refs']} on-disk refs verified "
        f"({tr['raw_json_cells']} raw_json, {tr['derived_cells']} derived, "
        f"{tr['audited_doc_cells']} audited_doc, {tr['not_measured_cells']} not_measured, "
        f"{tr['not_applicable_cells']} not_applicable)."
    )
    print(f"[INTERP #23] Wrote {result['comparison_path']}")
    print(f"[INTERP #23] Wrote {result['summary_path']}")
    print()
    print(result["markdown_table"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
