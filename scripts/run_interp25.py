#!/usr/bin/env python3
"""INTERP #25 Local CPU Runner ($0.00): Live Stockfish 17.1 d=10 Mechanistic Autopsy of 300g Plato's Key 1M H2H.

Evaluates every pre-move FEN4, played post-move FEN4, and counterfactual ``m_native`` post-move
FEN4 (on all ``2,050`` overridden plies across all ``300`` games / ``24,213`` plies) using
Stockfish 17.1 ``depth=10`` on local CPU (``OMP_NUM_THREADS=2``, ``2`` workers, ``$0.00`` spend),
reusing prior ``sf171_d10_fen4_cache.json`` files as read-only warm seeds.

Emits sanitized, zero-devbox-path, zero-NaN JSON reports to ``results/phase19_interp25/``:
  - ``results/phase19_interp25/interp25_report.json``
  - ``results/phase19_interp25/interp25_summary.json``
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

from chessfm.interp.interp20 import CP_CLIP
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp25 import (
    DEFAULT_INTERP18A_STATIC,
    MATCH_1_ID,
    MATCH_2_ID,
    MATCH_3_ID,
    MATCH_ORDER,
    TAU_H_CALIB,
    build_compact_interp25_summary,
    collect_unique_sf_fens,
    parse_match_pgn_and_telemetry,
    run_interp25_autopsy,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase19_interp25"
CACHE_DIR = OUT_DIR / "cache"

# Read-only seed caches from prior INTERP phases (never mutated)
SEED_SF_CACHES: tuple[Path, ...] = (
    REPO_ROOT / "results" / "phase16_interp20" / "cache" / "sf171_d10_fen4_cache.json",
    REPO_ROOT / "results" / "phase17_interp21" / "cache" / "sf171_d10_fen4_cache.json",
    REPO_ROOT / "results" / "phase18_interp24" / "cache" / "sf171_d10_fen4_cache.json",
)

RAW_DIR_REL = (
    "results/phase19_kaggle_cpu/raw_interp22a_platos_key_1m_h2h/"
    "p17_interp22a_platos_key_1m_h2h_results"
)
MATCH_FILES_REL: dict[str, tuple[str, str]] = {
    MATCH_1_ID: (
        f"{RAW_DIR_REL}/match1_zg1b_entropy_slerp_vs_native.pgn",
        f"{RAW_DIR_REL}/match1_zg1b_entropy_slerp_vs_native_plies.jsonl",
    ),
    MATCH_2_ID: (
        f"{RAW_DIR_REL}/match2_random_gated_slerp_vs_native.pgn",
        f"{RAW_DIR_REL}/match2_random_gated_slerp_vs_native_plies.jsonl",
    ),
    MATCH_3_ID: (
        f"{RAW_DIR_REL}/match3_haar_entropy_slerp_vs_native.pgn",
        f"{RAW_DIR_REL}/match3_haar_entropy_slerp_vs_native_plies.jsonl",
    ),
}

REL_H2H_AUDIT = "results/phase19_kaggle_cpu/interp22a_platos_key_1m_h2h_audit.json"
REL_INTERP18_SUMMARY = "results/phase15_interp18/interp18_summary.json"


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
    """Worker evaluating ``(fen4, full_fen)`` positions with Stockfish 17.1."""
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


def _evaluate_sf_fens(
    unique_fens: dict[str, str],
    cache_path: Path,
    *,
    sf_bin: Path,
    depth: int,
    workers: int,
    hash_mb: int,
    checkpoint_batch: int = 4000,
) -> tuple[dict[str, float], dict[str, int]]:
    eval_map: dict[str, float] = {}
    seed_hits = 0
    for seed_path in SEED_SF_CACHES:
        if seed_path.exists():
            raw = json.loads(seed_path.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if k in unique_fens and k not in eval_map:
                    eval_map[str(k)] = float(v)
                    seed_hits += 1
    local_hits = 0
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            if k in unique_fens and k not in eval_map:
                local_hits += 1
            eval_map[str(k)] = float(v)

    missing = [(k, v) for k, v in unique_fens.items() if k not in eval_map]
    print(
        f"[INTERP #25] SF17.1 d={depth}: {len(unique_fens)} unique non-terminal FEN4s "
        f"(seed_hits={seed_hits}, local_cache_hits={local_hits}, to_eval={len(missing)})",
        flush=True,
    )
    if missing:
        t0 = time.perf_counter()
        done = 0
        for start in range(0, len(missing), checkpoint_batch):
            batch = missing[start : start + checkpoint_batch]
            if workers <= 1 or len(batch) < 64:
                eval_map.update(_sf_eval_chunk((str(sf_bin), depth, hash_mb, batch)))
            else:
                n_chunks = max(workers * 4, 8)
                chunk_size = max(1, (len(batch) + n_chunks - 1) // n_chunks)
                tasks = [
                    (str(sf_bin), depth, hash_mb, batch[i : i + chunk_size])
                    for i in range(0, len(batch), chunk_size)
                ]
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    for res in ex.map(_sf_eval_chunk, tasks):
                        eval_map.update(res)
            done += len(batch)
            elapsed = time.perf_counter() - t0
            rate = done / max(elapsed, 1e-6)
            eta = (len(missing) - done) / max(rate, 1e-6)
            _atomic_write_json(cache_path, eval_map)
            print(
                f"[INTERP #25] SF17.1 d={depth} {done}/{len(missing)} "
                f"({rate:.1f} pos/s, elapsed={elapsed:.1f}s, eta={eta:.1f}s)",
                flush=True,
            )

    stats = {
        "unique_nonterminal_fen4s": len(unique_fens),
        "seed_cache_hits": seed_hits,
        "local_cache_hits": local_hits,
        "newly_evaluated": len(missing),
    }
    return eval_map, stats


def _load_interp18a_static() -> dict[str, float]:
    p = REPO_ROOT / REL_INTERP18_SUMMARY
    if not p.exists():
        return dict(DEFAULT_INTERP18A_STATIC)
    raw = json.loads(p.read_text(encoding="utf-8"))
    hl = raw["part18a_highlights"]
    c_proc_nat = hl["paired_contrasts"]["platonic_1m_slerp_a04_vs_loop1m_base_r8"]["cp_loss"]
    c_proc_haar = hl["paired_contrasts"]["platonic_1m_slerp_a04_vs_haar_1m_ctrl_a04"]["cp_loss"]
    nat_acpl = float(c_proc_nat["mean_b"])
    proc_acpl = float(c_proc_nat["mean_a"])
    haar_acpl = float(c_proc_haar["mean_b"])
    return {
        "n_positions": float(hl["n_positions"]),
        "native_loop_1m_acpl": nat_acpl,
        "platonic_1m_slerp_a04_acpl": proc_acpl,
        "haar_1m_ctrl_a04_acpl": haar_acpl,
        "procrustes_minus_native_cp": float(c_proc_nat["delta_a_minus_b"]),
        "procrustes_minus_haar_cp": float(c_proc_haar["delta_a_minus_b"]),
        "haar_minus_native_cp": float(haar_acpl - nat_acpl),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run INTERP #25 Stockfish 17.1 d=10 Mechanistic Autopsy of 300g Plato's Key 1M H2H."
    )
    parser.add_argument("--sf-bin", type=str, default=None, help="Path to Stockfish 17.1 binary.")
    parser.add_argument(
        "--depth", type=int, default=10, help="Stockfish search depth (default: 10)."
    )
    parser.add_argument("--workers", type=int, default=2, help="Parallel SF workers (default: 2).")
    parser.add_argument("--hash-mb", type=int, default=64, help="Stockfish hash per worker in MB.")
    parser.add_argument(
        "--n-boot", type=int, default=2000, help="Bootstrap resamples (default: 2000)."
    )
    parser.add_argument(
        "--n-perm", type=int, default=10000, help="Permutation draws (default: 10000)."
    )
    parser.add_argument("--seed", type=int, default=2026, help="Master RNG seed.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    sf_bin = _resolve_sf171_binary(args.sf_bin)
    sf_version = _detect_sf_version(sf_bin)
    print(
        f"[INTERP #25] Using engine: {sf_version} (depth={args.depth}, workers={args.workers})",
        flush=True,
    )

    # Load audit metadata (for tau_h_calib and H2H headline numbers)
    h2h_audit_path = REPO_ROOT / REL_H2H_AUDIT
    h2h_audit = (
        json.loads(h2h_audit_path.read_text(encoding="utf-8")) if h2h_audit_path.exists() else None
    )
    tau_h = (
        float(h2h_audit["transform_orthogonality_audit"]["tau_h_calib"])
        if h2h_audit is not None
        else TAU_H_CALIB
    )

    games_by_match: dict[str, Any] = {}
    telemetry_by_match: dict[str, Any] = {}
    alignment_audits: dict[str, Any] = {}
    for mid in MATCH_ORDER:
        pgn_rel, jsonl_rel = MATCH_FILES_REL[mid]
        g_list, t_map, a_aud = parse_match_pgn_and_telemetry(
            REPO_ROOT / pgn_rel,
            REPO_ROOT / jsonl_rel,
            match_id=mid,
            tau_h=tau_h,
        )
        if not a_aud["all_checks_passed"]:
            raise RuntimeError(f"Alignment check failed for {mid}: {a_aud}")
        games_by_match[mid] = g_list
        telemetry_by_match[mid] = t_map
        alignment_audits[mid] = a_aud
        print(
            f"[INTERP #25] Parsed {mid}: games={a_aud['games_parsed']}, "
            f"plies={a_aud['pgn_total_plies']}, all_checks_passed=True",
            flush=True,
        )

    unique_fens = collect_unique_sf_fens(games_by_match, telemetry_by_match)
    cache_path = CACHE_DIR / "sf171_d10_fen4_cache.json"
    eval_map, sf_cache_stats = _evaluate_sf_fens(
        unique_fens,
        cache_path,
        sf_bin=sf_bin,
        depth=int(args.depth),
        workers=int(args.workers),
        hash_mb=int(args.hash_mb),
    )

    interp18a_static = _load_interp18a_static()
    report = run_interp25_autopsy(
        games_by_match,
        telemetry_by_match,
        alignment_audits,
        eval_map,
        stockfish_version=sf_version,
        stockfish_depth=int(args.depth),
        tau_h=tau_h,
        interp18a_static=interp18a_static,
        match_h2h_audit=h2h_audit,
        n_boot=int(args.n_boot),
        n_perm=int(args.n_perm),
        seed=int(args.seed),
    )
    wall_sec = round(time.perf_counter() - t_start, 2)
    report["runtime"] = {
        "wall_time_sec": wall_sec,
        "workers": int(args.workers),
        "sf_cache_stats": sf_cache_stats,
    }
    report["artifacts"] = {
        "report": "results/phase19_interp25/interp25_report.json",
        "summary": "results/phase19_interp25/interp25_summary.json",
        "sf_cache": "results/phase19_interp25/cache/sf171_d10_fen4_cache.json",
        "source_h2h_audit": REL_H2H_AUDIT,
        "source_interp18_summary": REL_INTERP18_SUMMARY,
    }

    summary = build_compact_interp25_summary(report)
    summary["runtime"] = report["runtime"]
    summary["artifacts"] = report["artifacts"]

    # Strict 5-Pillar hygiene gates before writing to disk
    for name, payload in (("report", report), ("summary", summary)):
        path_v = verify_no_forbidden_paths(payload)
        nan_v = verify_no_nan_inf(payload)
        if path_v:
            raise RuntimeError(f"Forbidden devbox path(s) in {name}: {path_v}")
        if nan_v:
            raise RuntimeError(f"NaN/Inf value(s) in {name}: {nan_v}")
    if int(report["totals"]["missing_sf_fens"]) != 0:
        raise RuntimeError(
            f"Expected 0 missing SF FEN4s, got {report['totals']['missing_sf_fens']}"
        )

    _atomic_write_json(OUT_DIR / "interp25_report.json", report)
    _atomic_write_json(OUT_DIR / "interp25_summary.json", summary)

    print(
        f"\n[INTERP #25] COMPLETE in {wall_sec:.2f}s (missing_sf_fens=0, hygiene_passed=True)",
        flush=True,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
