#!/usr/bin/env python3
"""INTERP #36 Local CPU Runner ($0.00):
Full Forensic & Mechanistic Analysis of the 400-Game Live ``PLN R=12`` Plato's Key Matrix
+ 40-Game Pooled ``PLN R=12 vs Base R=8`` MCTS-256 H2H Closure + SF-17.1 ``d=10`` Autopsy.

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase23_interp36/interp36_report.json``
  - ``results/phase23_interp36/interp36_summary.json``
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import chess
import chess.engine

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp32 import CP_CLIP, parse_h2h_pgns
from chessfm.interp.interp36 import (
    PLAYER_TOKEN_BASE_H2H,
    PLAYER_TOKEN_PLN_H2H,
    analyze_400g_pln_platos_key_matrix,
    analyze_h2h256_pln_vs_base_40g,
    build_compact_interp36_summary,
    build_strict_fide_ledger_verification,
    run_sf171_autopsy_40g,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase23_interp36"
CACHE_DIR = OUT_DIR / "cache"

DEFAULT_R8_VS_R4_DIR = (
    REPO_ROOT
    / "results"
    / "phase23_kaggle_cpu"
    / "platos_key_pln_r8_vs_r4_h2h"
    / "p23_platos_key_pln_r8_vs_r4_h2h_results"
)
DEFAULT_R8_DENSE_HAAR_DIR = (
    REPO_ROOT
    / "results"
    / "phase23_kaggle_cpu"
    / "platos_key_pln_r8_dense_haar_h2h"
    / "p23_platos_key_pln_r8_vs_dense_and_haar_h2h_results"
)
DEFAULT_H2H_CHUNK_DIRS: tuple[tuple[str, Path], ...] = (
    (
        "c1",
        REPO_ROOT
        / "results"
        / "phase23_kaggle_cpu"
        / "h2h256_pln_r12_vs_base_r8_c1"
        / "p15_h2h_mcts256_results",
    ),
    (
        "c2",
        REPO_ROOT
        / "results"
        / "phase22_kaggle_cpu"
        / "h2h256_pln_r12_vs_base_r8_c2"
        / "p15_h2h_mcts256_results",
    ),
    (
        "c3",
        REPO_ROOT
        / "results"
        / "phase23_kaggle_cpu"
        / "h2h256_pln_r12_vs_base_r8_c3"
        / "p15_h2h_mcts256_results",
    ),
    (
        "c4",
        REPO_ROOT
        / "results"
        / "phase23_kaggle_cpu"
        / "h2h256_pln_r12_vs_base_r8_c4"
        / "p15_h2h_mcts256_results",
    ),
    (
        "c5",
        REPO_ROOT
        / "results"
        / "phase23_kaggle_cpu"
        / "h2h256_pln_r12_vs_base_r8_c5"
        / "p15_h2h_mcts256_results",
    ),
)
DEFAULT_INTERP34_SUMMARY = REPO_ROOT / "results" / "phase22_interp34" / "interp34_summary.json"

SEED_SF_CACHE_REL_PATHS: tuple[str, ...] = (
    "results/phase23_interp35/cache/sf171_d10_fen4_cache.json",
    "results/phase22_interp34/cache/sf171_d10_fen4_cache.json",
    "results/phase22_interp33/cache/sf171_d10_fen4_cache.json",
    "results/phase22_interp32/cache/sf171_d10_fen4_cache.json",
    "results/phase20_interp26/cache/sf171_d10_fen4_cache.json",
    "results/phase19_interp25/cache/sf171_d10_fen4_cache.json",
    "results/phase18_interp24/cache/sf171_d10_fen4_cache.json",
    "results/phase17_interp21/cache/sf171_d10_fen4_cache.json",
    "results/phase16_interp20/cache/sf171_d10_fen4_cache.json",
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_for_json(payload), indent=2, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _resolve_sf171_binary(cli_sf_bin: str | None) -> Path:
    if cli_sf_bin and cli_sf_bin.strip():
        return Path(cli_sf_bin.strip())
    env_bin = os.environ.get("CHESSFM_SF171_BIN", "").strip()
    if env_bin:
        return Path(env_bin)
    candidates = (
        Path(tempfile.gettempdir())
        / "stockfish_17_1"
        / "stockfish"
        / "stockfish-ubuntu-x86-64-avx2",
        REPO_ROOT
        / "results"
        / "phase5_onnx_parity"
        / "sf171_bin"
        / "extracted"
        / "stockfish"
        / "stockfish-ubuntu-x86-64-avx2",
        REPO_ROOT / "bin" / "stockfish-17.1",
    )
    for cand in candidates:
        if cand.exists():
            return cand
    found = shutil.which("stockfish")
    if found:
        return Path(found)
    raise FileNotFoundError("Stockfish 17.1 binary not found.")


def _detect_sf_version(sf_bin: Path) -> str:
    eng = chess.engine.SimpleEngine.popen_uci(str(sf_bin))
    try:
        name = str(eng.id.get("name", ""))
        if "17.1" not in name:
            raise RuntimeError(f"Expected Stockfish 17.1, got {name!r}")
        return name
    finally:
        eng.quit()


def _sf_eval_chunk(args: tuple[str, int, int, list[tuple[str, str]]]) -> dict[str, float]:
    sf_bin, depth, hash_mb, items = args
    eng = chess.engine.SimpleEngine.popen_uci(sf_bin)
    try:
        name = str(eng.id.get("name", ""))
        if "17.1" not in name:
            raise RuntimeError(f"Expected Stockfish 17.1, got {name!r}")
        eng.configure({"Threads": 1, "Hash": int(hash_mb)})
        out: dict[str, float] = {}
        limit = chess.engine.Limit(depth=int(depth))
        for fen4, full_fen in items:
            board = chess.Board(full_fen)
            if board.is_checkmate():
                out[fen4] = -CP_CLIP if board.turn == chess.WHITE else CP_CLIP
                continue
            if board.is_stalemate() or board.is_insufficient_material():
                out[fen4] = 0.0
                continue
            info = eng.analyse(board, limit)
            score = info["score"].white()
            cp = score.score(mate_score=int(CP_CLIP))
            out[fen4] = float(max(-CP_CLIP, min(CP_CLIP, float(cp if cp is not None else 0.0))))
        return out
    finally:
        eng.quit()


def _load_seed_sf_cache(local_cache_path: Path) -> dict[str, float]:
    cache: dict[str, float] = {}
    for rel in SEED_SF_CACHE_REL_PATHS:
        p = REPO_ROOT / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            for k, v in raw.items():
                cache[str(k)] = float(v)
    if local_cache_path.exists():
        raw = json.loads(local_cache_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            cache[str(k)] = float(v)
    return cache


def _evaluate_missing_fens(
    unique_fens: dict[str, str],
    sf_cache: dict[str, float],
    local_cache_path: Path,
    *,
    sf_bin: Path,
    depth: int,
    workers: int,
    hash_mb: int = 32,
    checkpoint_batch: int = 2000,
) -> dict[str, int]:
    missing = [(k, v) for k, v in unique_fens.items() if k not in sf_cache]
    n_total = len(unique_fens)
    n_cached = n_total - len(missing)
    print(
        f"[INTERP #36] SF17.1 d={depth}: {n_total} unique FEN4s, "
        f"{n_cached} cached, {len(missing)} to eval (workers={workers})",
        flush=True,
    )
    if not missing:
        return {"total_unique_fen4s": n_total, "cache_hits": n_cached, "newly_evaluated": 0}

    t0 = time.perf_counter()
    newly_evaluated: dict[str, float] = {}
    if local_cache_path.exists():
        raw = json.loads(local_cache_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            newly_evaluated[str(k)] = float(v)

    done = 0
    for start in range(0, len(missing), checkpoint_batch):
        batch = missing[start : start + checkpoint_batch]
        if workers <= 1 or len(batch) < 8:
            part = _sf_eval_chunk((str(sf_bin), depth, hash_mb, batch))
            sf_cache.update(part)
            newly_evaluated.update(part)
        else:
            n_chunks = min(workers * 4, len(batch))
            chunks = [batch[i::n_chunks] for i in range(n_chunks) if batch[i::n_chunks]]
            tasks = [(str(sf_bin), depth, hash_mb, c) for c in chunks]
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for part in ex.map(_sf_eval_chunk, tasks):
                    sf_cache.update(part)
                    newly_evaluated.update(part)
        done += len(batch)
        _atomic_write_json(local_cache_path, newly_evaluated)
        elapsed = time.perf_counter() - t0
        rate = done / max(elapsed, 1e-6)
        print(
            f"[INTERP #36] Evaluated {done}/{len(missing)} FEN4s ({rate:.1f} pos/s, {elapsed:.1f}s)",
            flush=True,
        )

    return {
        "total_unique_fen4s": n_total,
        "cache_hits": n_cached,
        "newly_evaluated": len(missing),
    }


def run_interp36(
    *,
    r8_vs_r4_dir: Path = DEFAULT_R8_VS_R4_DIR,
    r8_dense_haar_dir: Path = DEFAULT_R8_DENSE_HAAR_DIR,
    h2h_chunk_dirs: tuple[tuple[str, Path], ...] = DEFAULT_H2H_CHUNK_DIRS,
    interp34_summary_path: Path = DEFAULT_INTERP34_SUMMARY,
    out_dir: Path = OUT_DIR,
    sf_bin: Path | None = None,
    sf_depth: int = 10,
    workers: int = 2,
    n_boot: int = 2000,
    n_perm: int = 100000,
    seed: int = 20261236,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()

    interp34_summary = (
        json.loads(interp34_summary_path.read_text(encoding="utf-8"))
        if interp34_summary_path.exists()
        else None
    )

    print("[INTERP #36] Part 1: 400g Live PLN R=12 Plato's Key Matrix Forensics...", flush=True)
    pln_matrix = analyze_400g_pln_platos_key_matrix(
        r8_vs_r4_dir=r8_vs_r4_dir,
        r8_dense_haar_dir=r8_dense_haar_dir,
        interp34_summary=interp34_summary,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
    )

    print("[INTERP #36] Part 2a: 40g Pooled H2H-256 #5 (PLN R=12 vs Base R=8)...", flush=True)
    h2h_40g = analyze_h2h256_pln_vs_base_40g(
        h2h_chunk_dirs,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 500,
    )

    print("[INTERP #36] Part 2b: SF-17.1 d=10 Autopsy on 40 H2H-256 #5 games...", flush=True)
    resolved_sf_bin = _resolve_sf171_binary(str(sf_bin) if sf_bin else None)
    sf_engine_name = _detect_sf_version(resolved_sf_bin)
    pgn_paths = [cdir / "h2h_match.pgn" for _cid, cdir in h2h_chunk_dirs]
    parsed_games, unique_fens = parse_h2h_pgns(
        pgn_paths,
        arm_a_token=PLAYER_TOKEN_PLN_H2H,
        arm_b_token=PLAYER_TOKEN_BASE_H2H,
    )
    local_cache_path = out_dir / "cache" / "sf171_d10_fen4_cache.json"
    sf_cache = _load_seed_sf_cache(local_cache_path)
    sf_cache_stats = _evaluate_missing_fens(
        unique_fens,
        sf_cache,
        local_cache_path,
        sf_bin=resolved_sf_bin,
        depth=sf_depth,
        workers=workers,
    )
    sf_autopsy = run_sf171_autopsy_40g(
        parsed_games,
        sf_cache,
        n_boot=n_boot,
        seed=seed + 600,
    )
    sf_autopsy["sf_cache_stats"] = sf_cache_stats

    print("[INTERP #36] Part 3: Cumulative Strict-FIDE Ledger Verification...", flush=True)
    ledger = build_strict_fide_ledger_verification(
        matrix_forensic_totals=pln_matrix["forensic_totals"],
        h2h_forensic_totals=h2h_40g["forensic_totals"],
    )

    elapsed = time.perf_counter() - t0
    report: dict[str, Any] = {
        "schema_version": "interp36_v1",
        "repo_root": ".",
        "elapsed_seconds": round(float(elapsed), 3),
        "sf_engine": sf_engine_name,
        "sf_depth": int(sf_depth),
        "pln_400g_matrix": pln_matrix,
        "h2h256_pln_vs_base_40g": h2h_40g,
        "sf_autopsy_40g": sf_autopsy,
        "strict_fide_ledger": ledger,
    }
    summary = build_compact_interp36_summary(report)

    # Anti-cheating / hygiene gates: 0 devbox paths, 0 NaN/Inf
    for name, obj in (("report", report), ("summary", summary)):
        path_violations = verify_no_forbidden_paths(obj)
        if path_violations:
            raise RuntimeError(f"Forbidden path in {name}: {path_violations[:3]}")
        nan_violations = verify_no_nan_inf(obj)
        if nan_violations:
            raise RuntimeError(f"NaN/Inf in {name}: {nan_violations[:3]}")

    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(out_dir / "interp36_report.json", report)
    _atomic_write_json(out_dir / "interp36_summary.json", summary)
    print(f"[INTERP #36] Done in {elapsed:.1f}s -> {out_dir}", flush=True)
    return report, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run INTERP #36 local CPU forensic & SF autopsy.")
    parser.add_argument("--sf-bin", type=str, default=None, help="Path to Stockfish 17.1 binary.")
    parser.add_argument("--sf-depth", type=int, default=10, help="Stockfish evaluation depth.")
    parser.add_argument("--workers", type=int, default=2, help="Parallel SF worker processes.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory.")
    args = parser.parse_args()

    run_interp36(
        out_dir=args.out_dir,
        sf_bin=Path(args.sf_bin) if args.sf_bin else None,
        sf_depth=args.sf_depth,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
