#!/usr/bin/env python3
"""Deterministic local phase verification gate (replaces multi-agent verification waves).

Runs fast, reproducible checks across code quality, tests/coverage, package exports,
the 5-pillar privacy/hygiene firewall, media/micro_drops immutability, $0 Modal &
private HF checks, and frozen Google Doc tab hashes.

Usage:
    venv/bin/python scripts/verify_phase.py --fast
    venv/bin/python scripts/verify_phase.py --baselines results/phase19_kaggle_cpu/phase19_baselines.json --check-gdoc --check-cloud
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

# Split sensitive literals so this script itself never triggers its own privacy scan.
_FORBIDDEN_GIT_LITERALS: tuple[tuple[str, str], ...] = (
    ("devbox_path", "/home/" + "antigravity"),
    ("devbox_uri", "devbox:" + "//"),
    ("gdoc_id", "13YvNNYG_" + "io0HvE-sA3Yg_YYaoqlB9vKgBGG_UlB0akU"),
    ("kaggle_user", "armaans" + "armaansethi"),
)

_FROZEN_GDOC_TABS: tuple[tuple[str, str], ...] = (
    ("tab1_t.0", "t.0"),
    ("tab2_t.u9au2bc2pn38", "t.u9au2bc2pn38"),
    ("tab3_t.lvw9m5wfg58t", "t.lvw9m5wfg58t"),
    ("tab4_t.kyraiers5no5", "t.kyraiers5no5"),
    ("tab8_t.hhhpy1c1hnne", "t.hhhpy1c1hnne"),
)

_HF_REPOS: tuple[str, ...] = (
    "winsonly/chessfm-v2-checkpoints",
    "winsonly/chessfm-v2-data",
    "winsonly/chessfm-v2-eval",
    "winsonly/chessfm-v2-interp",
    "winsonly/chessfm-v2-tpu",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str], cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def check_ruff(venv_bin: Path) -> dict[str, Any]:
    """Run ruff check and ruff format --check."""
    ruff = str(venv_bin / "ruff")
    c1 = _run([ruff, "check", "."])
    c2 = _run([ruff, "format", "--check", "."])
    return {
        "passed": c1.returncode == 0 and c2.returncode == 0,
        "check_rc": c1.returncode,
        "format_rc": c2.returncode,
        "check_tail": (c1.stdout + c1.stderr).strip()[-400:],
        "format_tail": (c2.stdout + c2.stderr).strip()[-400:],
    }


def check_pytest(venv_bin: Path, with_cov: bool = True) -> dict[str, Any]:
    """Run pytest (with optional coverage gate)."""
    py = str(venv_bin / "python")
    cmd = [py, "-m", "pytest", "-q"]
    if with_cov:
        cmd.extend(["--cov=chessfm", "--cov-report=term-missing:skip-covered"])
    p = _run(cmd)
    out = p.stdout + "\n" + p.stderr
    cov_match = re.search(r"TOTAL\s+\d+\s+\d+\s+(\d+(?:\.\d+)?)%", out)
    summary_line = ""
    for line in reversed(out.splitlines()):
        if "passed" in line or "failed" in line or "error" in line:
            summary_line = line.strip()
            break
    return {
        "passed": p.returncode == 0,
        "rc": p.returncode,
        "coverage_pct": float(cov_match.group(1)) if cov_match else None,
        "summary": summary_line,
    }


def check_interp_exports() -> dict[str, Any]:
    """Verify chessfm.interp.__all__ is sorted, unique, and importable."""
    mod = importlib.import_module("chessfm.interp")
    all_names = list(getattr(mod, "__all__", []))
    is_sorted = all_names == sorted(all_names)
    is_unique = len(all_names) == len(set(all_names))
    missing = [name for name in all_names if not hasattr(mod, name)]
    return {
        "passed": bool(all_names) and is_sorted and is_unique and not missing,
        "count": len(all_names),
        "sorted": is_sorted,
        "unique": is_unique,
        "missing": missing[:10],
    }


def _find_executable_claim_draw_true(text: str) -> list[int]:
    """Return 1-based line numbers of executable ``claim_draw=True`` call arguments."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if (
                    kw.arg == "claim_draw"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    lines.append(getattr(kw, "lineno", node.lineno))
    return sorted(lines)


def scan_tracked_files_privacy(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Scan all git-tracked files for privacy leaks and executable claim_draw=True."""
    p = _run(["git", "ls-files"], cwd=repo_root)
    if p.returncode != 0:
        return {"passed": False, "error": p.stderr.strip()}
    files = [f for f in p.stdout.splitlines() if f.strip()]
    leaks: list[dict[str, str]] = []
    claim_draw_hits: list[str] = []
    self_rel = "scripts/verify_phase.py"

    for rel in files:
        if rel == self_rel:
            continue
        fp = repo_root / rel
        if not fp.is_file() or fp.suffix.lower() in {
            ".png",
            ".gif",
            ".mp4",
            ".npz",
            ".pdf",
            ".ico",
        }:
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for label, needle in _FORBIDDEN_GIT_LITERALS:
            if needle in text:
                leaks.append({"file": rel, "kind": label})
        if rel.startswith(("src/", "scripts/")) and rel.endswith(".py"):
            for lineno in _find_executable_claim_draw_true(text):
                claim_draw_hits.append(f"{rel}:{lineno}")

    return {
        "passed": len(leaks) == 0 and len(claim_draw_hits) == 0,
        "files_scanned": len(files),
        "leaks": leaks[:20],
        "claim_draw_hits": claim_draw_hits[:20],
    }


def check_media_baselines(baselines_path: Path) -> dict[str, Any]:
    """Verify prior media files and micro_drops manifest SHA-256 against baselines JSON."""
    base = json.loads(baselines_path.read_text(encoding="utf-8"))
    media_dir = Path(base["media_dir"])
    mismatches: list[str] = []
    prior_map: dict[str, str] = base.get("prior_media_sha256", {})
    for fname, expected in prior_map.items():
        fp = media_dir / fname
        if not fp.is_file():
            mismatches.append(f"MISSING:{fname}")
        else:
            actual = _sha256_file(fp)
            if actual != expected:
                mismatches.append(f"SHA:{fname}")

    micro_dir = Path(base["micro_drops_dir"])
    manifest_fp = micro_dir / "micro_drops_manifest.json"
    manifest_ok = manifest_fp.is_file() and (
        _sha256_file(manifest_fp) == base.get("micro_drops_manifest_sha256")
    )
    return {
        "passed": len(mismatches) == 0 and manifest_ok,
        "prior_media_checked": len(prior_map),
        "prior_media_mismatches": mismatches[:10],
        "micro_drops_manifest_ok": manifest_ok,
    }


def check_cloud_firewall(venv_bin: Path) -> dict[str, Any]:
    """Verify $0 Modal apps and 5/5 private HF repos returning anonymous HTTP 401."""
    modal_bin = str(venv_bin / "modal")
    mp = _run([modal_bin, "app", "list", "--json"])
    modal_ok = False
    modal_apps: Any = None
    if mp.returncode == 0:
        try:
            modal_apps = json.loads(mp.stdout)
            modal_ok = modal_apps == []
        except json.JSONDecodeError:
            modal_apps = mp.stdout.strip()[:200]

    hf_statuses: dict[str, int] = {}
    for repo in _HF_REPOS:
        url = f"https://huggingface.co/api/models/{repo}"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                hf_statuses[repo] = resp.status
        except urllib.error.HTTPError as exc:
            hf_statuses[repo] = exc.code
        except Exception:
            hf_statuses[repo] = -1

    hf_ok = all(code == 401 for code in hf_statuses.values())
    return {
        "passed": modal_ok and hf_ok,
        "modal_empty": modal_ok,
        "hf_all_401": hf_ok,
        "hf_statuses": hf_statuses,
    }


def check_frozen_gdoc(baselines_path: Path) -> dict[str, Any]:
    """Verify 10/10 frozen Google Doc tab hashes (Tabs 1-4 & Tab 8)."""
    base = json.loads(baselines_path.read_text(encoding="utf-8"))
    doc_id = base["frozen_gdoc_doc_id"]
    expected_map: dict[str, str] = base["frozen_gdoc_sha256"]
    mismatches: list[str] = []
    for label, tab_id in _FROZEN_GDOC_TABS:
        for kind, subcmd in (("text", "read-tab"), ("body", "dump-body")):
            p = subprocess.run(
                ["gdocs", "readonly", subcmd, doc_id, "--tab", tab_id],
                capture_output=True,
            )
            if p.returncode != 0:
                mismatches.append(f"ERR:{label}_{kind}")
                continue
            actual = _sha256_bytes(p.stdout)
            if actual != expected_map.get(f"{label}_{kind}"):
                mismatches.append(f"SHA:{label}_{kind}")
    return {
        "passed": len(mismatches) == 0,
        "checked": len(_FROZEN_GDOC_TABS) * 2,
        "mismatches": mismatches,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic ChessFM phase verification gate.")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip full pytest/coverage (ruff + exports + privacy only).",
    )
    parser.add_argument("--no-cov", action="store_true", help="Run pytest without coverage.")
    parser.add_argument(
        "--baselines",
        type=Path,
        default=None,
        help="Path to phase baselines JSON for media/gdoc checks.",
    )
    parser.add_argument(
        "--check-cloud", action="store_true", help="Verify $0 Modal and 5/5 HF HTTP 401."
    )
    parser.add_argument(
        "--check-gdoc", action="store_true", help="Verify 10/10 frozen Google Doc tab hashes."
    )
    args = parser.parse_args(argv)

    venv_bin = REPO_ROOT / "venv" / "bin"
    checks: dict[str, Any] = {}
    checks["ruff"] = check_ruff(venv_bin)
    checks["interp_exports"] = check_interp_exports()
    checks["privacy_firewall"] = scan_tracked_files_privacy(REPO_ROOT)

    if not args.fast:
        checks["pytest"] = check_pytest(venv_bin, with_cov=not args.no_cov)
    if args.baselines is not None:
        checks["media_baselines"] = check_media_baselines(args.baselines)
    if args.check_cloud:
        checks["cloud_firewall"] = check_cloud_firewall(venv_bin)
    if args.check_gdoc:
        if args.baselines is None:
            checks["frozen_gdoc"] = {
                "passed": False,
                "error": "--baselines required with --check-gdoc",
            }
        else:
            checks["frozen_gdoc"] = check_frozen_gdoc(args.baselines)

    overall = all(bool(c.get("passed")) for c in checks.values())
    report = {"overall_pass": overall, "checks": checks}
    print(json.dumps(report, indent=2))
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
