#!/usr/bin/env python3
"""INTERP #26 Local CPU Runner ($0.00): Live 200-Game Plato's Key 50M SF17.1 d=10 Autopsy + 84g H2H-256 #3 Closure.

Evaluates every pre-move FEN4, played post-move FEN4, and counterfactual ``m_native`` post-move
FEN4 across the 200 strict-FIDE 50M Plato's Key games (``15,166`` plies) using Stockfish 17.1
``depth=10`` on local CPU (``$0.00`` spend), reusing prior ``sf171_d10_fen4_cache.json`` files as
read-only warm seeds and computing/caching native ``LoopChess-50M (R=8)`` policy predictions.

Also performs full strict-FIDE PGN forensic replay across the 200g 50M Plato's Key matches and
H2H-256 #3 chunks ``c1..c5`` (including ``c5`` 20g), pools ``c1..c5`` deduplicated by ``pair_idx``
(84 games), and emits sanitized, zero-devbox-path, zero-NaN JSON reports to
``results/phase20_interp26/``:
  - ``results/phase20_interp26/interp26_report.json``
  - ``results/phase20_interp26/interp26_summary.json``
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
import numpy as np

from chessfm.interp.interp20 import CP_CLIP
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp26 import (
    H2H256_ARM_A_TOKEN,
    MATCH50M_1_ID,
    MATCH50M_2_ID,
    MATCH50M_ORDER,
    audit_fitted_transforms_npz,
    audit_h2h_pgn_forensic,
    build_compact_interp26_summary,
    collect_unique_arm_a_pre_fens,
    collect_unique_sf_fens_50m,
    parse_50m_match_pgn_and_telemetry,
    run_interp26_analysis,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase20_interp26"
CACHE_DIR = OUT_DIR / "cache"

# Read-only seed caches from prior INTERP phases (never mutated)
SEED_SF_CACHES: tuple[Path, ...] = (
    REPO_ROOT / "results" / "phase16_interp20" / "cache" / "sf171_d10_fen4_cache.json",
    REPO_ROOT / "results" / "phase17_interp21" / "cache" / "sf171_d10_fen4_cache.json",
    REPO_ROOT / "results" / "phase18_interp24" / "cache" / "sf171_d10_fen4_cache.json",
    REPO_ROOT / "results" / "phase19_interp25" / "cache" / "sf171_d10_fen4_cache.json",
)

RAW_50M_DIR_REL = (
    "results/phase20_kaggle_cpu/platos_key_50m_h2h/p17_interp22b_platos_key_50m_h2h_results"
)
MATCH50M_FILES_REL: dict[str, tuple[str, str]] = {
    MATCH50M_1_ID: (
        f"{RAW_50M_DIR_REL}/match1_zg1a_linear_a06_vs_native.pgn",
        f"{RAW_50M_DIR_REL}/match1_zg1a_linear_a06_vs_native_plies.jsonl",
    ),
    MATCH50M_2_ID: (
        f"{RAW_50M_DIR_REL}/match2_haar_linear_a06_vs_native.pgn",
        f"{RAW_50M_DIR_REL}/match2_haar_linear_a06_vs_native_plies.jsonl",
    ),
}
REL_50M_H2H_SUMMARY = f"{RAW_50M_DIR_REL}/h2h_summary.json"
REL_50M_TRANSFORMS = f"{RAW_50M_DIR_REL}/fitted_transforms.npz"
REL_INTERP25_SUMMARY = "results/phase19_interp25/interp25_summary.json"
REL_LOOP50M_CKPT = "checkpoints/prod_loop_50m/loop_50m.safetensors"

H2H256_CHUNKS_REL: tuple[tuple[str, str], ...] = (
    (
        "c1",
        "results/phase16_kaggle_cpu/harvest_p16_h2h256_loop50m_r8_vs_dense50m_c1/"
        "p14_h2h_mcts256_results/h2h_summary.json",
    ),
    (
        "c2",
        "results/phase18_kaggle_cpu/raw_h2h256_c2/p14_h2h_mcts256_results/h2h_summary.json",
    ),
    (
        "c3",
        "results/phase18_kaggle_cpu/raw_h2h256_c3/p14_h2h_mcts256_results/h2h_summary.json",
    ),
    (
        "c4",
        "results/phase19_kaggle_cpu/raw_h2h256_c4/p14_h2h_mcts256_results/h2h_summary.json",
    ),
    (
        "c5",
        "results/phase20_kaggle_cpu/h2h256_loop50m_r8_vs_dense50m_c5/"
        "p14_h2h_mcts256_results/h2h_summary.json",
    ),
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
        f"[INTERP #26] SF17.1 d={depth}: {len(unique_fens)} unique non-terminal FEN4s "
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
                f"[INTERP #26] SF17.1 d={depth} {done}/{len(missing)} "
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


def _compute_or_load_native_policy_cache(
    unique_arm_a_fens: dict[str, str],
    cache_path: Path,
    *,
    ckpt_path: Path,
    batch_size: int = 32,
    num_threads: int = 2,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Load or compute native ``LoopChess-50M (R=8)`` argmax move & Shannon policy entropy."""
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            cache[str(k)] = {
                "native_move_uci": str(v["native_move_uci"]),
                "policy_entropy": float(v["policy_entropy"]),
            }

    todo = [(f4, full) for f4, full in unique_arm_a_fens.items() if f4 not in cache]
    cached_hits = len(unique_arm_a_fens) - len(todo)
    print(
        f"[INTERP #26] LoopChess-50M R=8 native policy: {len(unique_arm_a_fens)} unique Arm A FEN4s "
        f"(cache_hits={cached_hits}, to_eval={len(todo)})",
        flush=True,
    )
    if todo:
        import torch
        from safetensors.torch import load_file

        from chessfm.chess_transformer.board_encoding import encode_fen_mode0
        from chessfm.chess_transformer.config import get_config
        from chessfm.chess_transformer.looped_model import LoopChessTransformer
        from chessfm.chess_transformer.move_vocab import IDX_TO_MOVE, legal_move_mask, unflip_move

        torch.set_num_threads(int(num_threads))
        cfg = get_config("loop_50m")
        model = LoopChessTransformer(cfg)
        model.load_state_dict(load_file(str(ckpt_path)))
        model.eval()

        t0 = time.perf_counter()
        done = 0
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            x = torch.from_numpy(
                np.stack([encode_fen_mode0(full, flip_if_black=True) for _, full in batch])
            )
            with torch.no_grad():
                out = model(x, num_loops=8)
            logits = (
                (out.policy_logits if hasattr(out, "policy_logits") else out["policy_logits"])
                .numpy()
                .astype(np.float64)
            )
            for i, (f4, full) in enumerate(batch):
                bd = chess.Board(full)
                mask = legal_move_mask(bd)
                row_l = logits[i].copy()
                row_l[~mask] = -1e9
                best_idx = int(np.argmax(row_l))
                pred = unflip_move(IDX_TO_MOVE[best_idx], bd.turn == chess.BLACK)
                legal_l = logits[i][mask]
                legal_l = legal_l - np.max(legal_l)
                ex = np.exp(legal_l)
                probs = ex / np.sum(ex)
                ent = float(-np.sum(probs * np.log(np.maximum(probs, 1e-30))))
                cache[f4] = {"native_move_uci": pred, "policy_entropy": ent}
            done += len(batch)
            if done % 256 == 0 or done == len(todo):
                _atomic_write_json(cache_path, cache)
                el = time.perf_counter() - t0
                rate = done / max(el, 1e-6)
                eta = (len(todo) - done) / max(rate, 1e-6)
                print(
                    f"[INTERP #26] Loop-50M R=8 {done}/{len(todo)} "
                    f"({rate:.2f} pos/s, el={el:.1f}s, eta={eta:.1f}s)",
                    flush=True,
                )

    stats = {
        "unique_arm_a_fen4s": len(unique_arm_a_fens),
        "cache_hits": cached_hits,
        "newly_evaluated": len(todo),
    }
    return cache, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run INTERP #26: 200g Plato's Key 50M SF17.1 d=10 Autopsy + 84g H2H-256 #3 Closure."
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
        f"[INTERP #26] Using engine: {sf_version} (depth={args.depth}, workers={args.workers})",
        flush=True,
    )

    # 1. Audit fitted_transforms.npz orthogonality
    transforms_audit = audit_fitted_transforms_npz(REPO_ROOT / REL_50M_TRANSFORMS)
    if not transforms_audit["all_passed"]:
        raise RuntimeError(f"Transform orthogonality audit failed: {transforms_audit}")

    # 2. Parse & forensically audit 200g 50M Plato's Key PGNs + JSONLs
    games_by_match: dict[str, Any] = {}
    telemetry_by_match: dict[str, Any] = {}
    alignment_audits: dict[str, Any] = {}
    for mid in MATCH50M_ORDER:
        pgn_rel, jsonl_rel = MATCH50M_FILES_REL[mid]
        g_list, t_map, a_aud = parse_50m_match_pgn_and_telemetry(
            REPO_ROOT / pgn_rel,
            REPO_ROOT / jsonl_rel,
            match_id=mid,
        )
        if not a_aud["all_checks_passed"]:
            raise RuntimeError(f"Alignment/forensic check failed for {mid}: {a_aud}")
        games_by_match[mid] = g_list
        telemetry_by_match[mid] = t_map
        alignment_audits[mid] = a_aud
        print(
            f"[INTERP #26] Parsed {mid}: games={a_aud['games_parsed']}, "
            f"plies={a_aud['pgn_total_plies']}, all_checks_passed=True",
            flush=True,
        )

    # 3. Load/compute native LoopChess-50M (R=8) policy & entropy for Arm A pre-move FEN4s
    unique_arm_a_fens = collect_unique_arm_a_pre_fens(games_by_match)
    native_cache_path = CACHE_DIR / "loop50m_native_r8_cache.json"
    native_policy_map, native_cache_stats = _compute_or_load_native_policy_cache(
        unique_arm_a_fens,
        native_cache_path,
        ckpt_path=REPO_ROOT / REL_LOOP50M_CKPT,
    )

    # 4. Collect unique FEN4s (pre, played post, counterfactual native post) & run SF17.1 d=10
    unique_sf_fens = collect_unique_sf_fens_50m(games_by_match, native_policy_map)
    sf_cache_path = CACHE_DIR / "sf171_d10_fen4_cache.json"
    eval_map, sf_cache_stats = _evaluate_sf_fens(
        unique_sf_fens,
        sf_cache_path,
        sf_bin=sf_bin,
        depth=int(args.depth),
        workers=int(args.workers),
        hash_mb=int(args.hash_mb),
    )

    # 5. Load H2H-256 #3 chunks (c1..c5) + forensic PGN replay audits
    h2h256_chunks: list[tuple[str, dict[str, Any]]] = []
    h2h256_pgn_audits: dict[str, dict[str, Any]] = {}
    for cname, rel_path in H2H256_CHUNKS_REL:
        s_path = REPO_ROOT / rel_path
        h2h256_chunks.append((cname, json.loads(s_path.read_text(encoding="utf-8"))))
        pgn_path = s_path.parent / "h2h_match.pgn"
        if pgn_path.exists():
            pgn_aud = audit_h2h_pgn_forensic(pgn_path, arm_a_token=H2H256_ARM_A_TOKEN)
            if not pgn_aud["passed"]:
                raise RuntimeError(f"H2H-256 PGN forensic audit failed for {cname}: {pgn_aud}")
            h2h256_pgn_audits[cname] = pgn_aud
            print(
                f"[INTERP #26] H2H-256 {cname} PGN audit: games={pgn_aud['games_replayed']}, "
                f"W/D/L={pgn_aud['wins_a']}/{pgn_aud['draws']}/{pgn_aud['losses_a']}, passed=True",
                flush=True,
            )

    # 6. Load reference summaries (50M H2H summary + 1M INTERP #25 summary)
    h2h_50m_summary = json.loads((REPO_ROOT / REL_50M_H2H_SUMMARY).read_text(encoding="utf-8"))
    interp25_path = REPO_ROOT / REL_INTERP25_SUMMARY
    interp25_summary = (
        json.loads(interp25_path.read_text(encoding="utf-8")) if interp25_path.exists() else None
    )

    # 7. Run end-to-end INTERP #26 analysis
    report = run_interp26_analysis(
        games_by_match,
        telemetry_by_match,
        alignment_audits,
        eval_map,
        native_policy_map,
        h2h_50m_summary=h2h_50m_summary,
        transforms_audit=transforms_audit,
        interp25_summary=interp25_summary,
        h2h256_chunks=h2h256_chunks,
        h2h256_pgn_audits=h2h256_pgn_audits,
        stockfish_version=sf_version,
        stockfish_depth=int(args.depth),
        n_boot=int(args.n_boot),
        n_perm=int(args.n_perm),
        seed=int(args.seed),
    )

    wall_sec = round(time.perf_counter() - t_start, 2)
    report["runtime"] = {
        "wall_time_sec": wall_sec,
        "workers": int(args.workers),
        "native_policy_cache_stats": native_cache_stats,
        "sf_cache_stats": sf_cache_stats,
    }
    report["artifacts"] = {
        "repo_root": ".",
        "report": "results/phase20_interp26/interp26_report.json",
        "summary": "results/phase20_interp26/interp26_summary.json",
        "sf_cache": "results/phase20_interp26/cache/sf171_d10_fen4_cache.json",
        "native_policy_cache": "results/phase20_interp26/cache/loop50m_native_r8_cache.json",
        "source_50m_h2h_summary": REL_50M_H2H_SUMMARY,
        "source_interp25_summary": REL_INTERP25_SUMMARY,
        "source_h2h256_chunks": {cname: rel for cname, rel in H2H256_CHUNKS_REL},
    }

    summary = build_compact_interp26_summary(report)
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
    if int(report["totals"]["missing_native_policy_fens"]) != 0:
        raise RuntimeError(
            f"Expected 0 missing native policy FEN4s, got {report['totals']['missing_native_policy_fens']}"
        )

    _atomic_write_json(OUT_DIR / "interp26_report.json", report)
    _atomic_write_json(OUT_DIR / "interp26_summary.json", summary)

    print(
        f"\n[INTERP #26] COMPLETE in {wall_sec:.2f}s (missing_sf_fens=0, hygiene_passed=True)",
        flush=True,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
