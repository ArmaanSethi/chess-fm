"""Upload a split WebGPU ONNX bundle to Hugging Face Hub outside git.

Keeps binary `.onnx` weights strictly out of GitHub history while enabling
one-command publishing to Hugging Face Hub for `web/loopchess.html`.

Examples:
    # Preview files and target paths without network access:
    venv/bin/python scripts/upload_onnx_hf.py \\
        --bundle-dir results/stage_d/prod_loop_50m_onnx \\
        --repo-id ArmaanSethi/loopchess-50m-onnx \\
        --path-in-repo q4f16 \\
        --dry-run

    # Upload (reads HF_TOKEN from environment — never hardcode tokens!):
    HF_TOKEN=hf_... venv/bin/python scripts/upload_onnx_hf.py \\
        --bundle-dir results/stage_d/prod_loop_50m_onnx \\
        --repo-id ArmaanSethi/loopchess-50m-onnx \\
        --path-in-repo q4f16
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

REQUIRED_GRAPHS = ("prelude", "core_step", "coda")
OPTIONAL_GRAPHS = ("halt_gate",)


def discover_bundle_files(bundle_dir: Path) -> tuple[dict[str, Any], list[Path]]:
    """Validate `webgpu_manifest.json` and return `(manifest, ordered_files_to_upload)`."""
    manifest_path = bundle_dir / "webgpu_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing required manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    graphs = manifest.get("graphs")
    if not isinstance(graphs, dict):
        raise ValueError(f"Invalid manifest (missing 'graphs' dict): {manifest_path}")

    files: list[Path] = [manifest_path]
    for graph_key in REQUIRED_GRAPHS:
        meta = graphs.get(graph_key)
        if not isinstance(meta, dict) or not meta.get("file"):
            raise ValueError(f"Manifest missing required graph entry '{graph_key}'")
        graph_path = bundle_dir / str(meta["file"])
        if not graph_path.is_file():
            raise FileNotFoundError(
                f"Manifest references '{meta['file']}' for '{graph_key}', "
                f"but file does not exist: {graph_path}"
            )
        files.append(graph_path)

    for graph_key in OPTIONAL_GRAPHS:
        meta = graphs.get(graph_key)
        if isinstance(meta, dict) and meta.get("file"):
            graph_path = bundle_dir / str(meta["file"])
            if graph_path.is_file():
                files.append(graph_path)

    # Also include export_report.json if present for reproducibility.
    report_path = bundle_dir / "export_report.json"
    if report_path.is_file():
        files.append(report_path)

    return manifest, files


def build_upload_plan(
    bundle_dir: Path,
    repo_id: str,
    path_in_repo: str = "",
) -> dict[str, Any]:
    """Build a deterministic upload plan for dry-run inspection or execution."""
    manifest, files = discover_bundle_files(bundle_dir)
    prefix = path_in_repo.strip("/")
    entries: list[dict[str, Any]] = []
    total_bytes = 0

    for local_path in files:
        size = local_path.stat().st_size
        total_bytes += size
        remote_path = f"{prefix}/{local_path.name}" if prefix else local_path.name
        entries.append(
            {
                "local_path": str(local_path),
                "remote_path": remote_path,
                "size_bytes": size,
                "size_mb": round(size / (1024 * 1024), 4),
            }
        )

    base_url = f"https://huggingface.co/{repo_id}/resolve/main"
    if prefix:
        base_url = f"{base_url}/{prefix}"

    return {
        "repo_id": repo_id,
        "path_in_repo": prefix,
        "quant": manifest.get("quant_applied") or manifest.get("quant"),
        "d_model": manifest.get("d_model"),
        "has_halt_gate": "halt_gate" in manifest.get("graphs", {}),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 4),
        "browser_base_url": base_url,
        "files": entries,
    }


def upload_bundle(
    plan: dict[str, Any],
    *,
    commit_message: str,
    private: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute the upload plan via `huggingface_hub.HfApi` (or print plan on `--dry-run`)."""
    if dry_run:
        return {"status": "dry_run", **plan}

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN environment variable is required for upload (never hardcode tokens). "
            "Pass --dry-run to preview without credentials."
        )

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to upload. Install via: pip install huggingface-hub"
        ) from exc

    api = HfApi(token=token)
    api.create_repo(
        repo_id=plan["repo_id"],
        repo_type="model",
        private=private,
        exist_ok=True,
    )

    for entry in plan["files"]:
        api.upload_file(
            path_or_fileobj=entry["local_path"],
            path_in_repo=entry["remote_path"],
            repo_id=plan["repo_id"],
            repo_type="model",
            commit_message=commit_message,
        )

    return {"status": "uploaded", **plan}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload a split LoopChess WebGPU ONNX bundle to Hugging Face Hub."
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        required=True,
        help="Directory containing webgpu_manifest.json and split .onnx files.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Target Hugging Face model repo (e.g. ArmaanSethi/loopchess-1m-onnx).",
    )
    parser.add_argument(
        "--path-in-repo",
        type=str,
        default="",
        help="Optional subdirectory inside repo (e.g. fp16 or q4f16).",
    )
    parser.add_argument(
        "--commit-message",
        type=str,
        default="Upload split LoopChess WebGPU ONNX bundle",
        help="Commit message on Hugging Face Hub.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create repo as private if it does not yet exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate bundle and print upload plan JSON without uploading.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    plan = build_upload_plan(
        bundle_dir=args.bundle_dir,
        repo_id=args.repo_id,
        path_in_repo=args.path_in_repo,
    )
    result = upload_bundle(
        plan,
        commit_message=args.commit_message,
        private=args.private,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
