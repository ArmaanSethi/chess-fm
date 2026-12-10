#!/usr/bin/env python3
"""INTERP #20 Local CPU Runner: Forensic PGN Non-Transitivity & Blunder-Anatomy Autopsy.

Replays all audited Strict-FIDE 400-ply ``MCTS-64`` PGN pools (``344`` core games
across H2H #2 ``PLN-R12 vs Base-R8``, H2H #1 ``Base-R8 vs Dense-58M``, and both
``80g`` Stockfish 17.1 ladders, plus the ``80g`` ``Dense-58M`` Stockfish 17.1
transitivity comparator = ``424`` total games), evaluates every unique non-terminal
position with Stockfish 17.1 ``depth=10`` (``FEN4``-cached, ``2`` local CPU workers,
``$0.00`` spend), and writes sanitized JSON artifacts to ``results/phase16_interp20/``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import chess
import chess.engine

from chessfm.interp.interp20 import (
    CP_CLIP,
    collect_unique_nonterminal_fens,
    parse_pgn_files,
    run_interp20_forensic_analysis,
    verify_no_forbidden_paths,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase16_interp20"
CACHE_PATH = OUT_DIR / "cache" / "sf171_d10_fen4_cache.json"

POOL_SPECS: dict[str, dict[str, Any]] = {
    "h2h_pln_vs_base": {
        "focus_matcher": "loop_50m_pln",
        "relative_pgns": [
            "results/phase14_kaggle_cpu/harvest_p14_h2h64_pln_r12_vs_base_r8_c1/p9_h2h_mcts64_results/h2h_match.pgn",
            "results/phase15_kaggle_cpu/harvest_p15_h2h64_pln_r12_vs_base_r8_c2/p9_h2h_mcts64_results/h2h_match.pgn",
            "results/phase15_kaggle_cpu/harvest_p15_h2h64_pln_r12_vs_base_r8_c3/p9_h2h_mcts64_results/h2h_match.pgn",
            "results/phase15_kaggle_cpu/harvest_p15_h2h64_pln_r12_vs_base_r8_c4/p9_h2h_mcts64_results/h2h_match.pgn",
            "results/phase15_kaggle_cpu/harvest_p15_h2h64_pln_r12_vs_base_r8_c5/p9_h2h_mcts64_results/h2h_match.pgn",
        ],
    },
    "h2h_loop_vs_dense": {
        "focus_matcher": "loop_50m-R8",
        "relative_pgns": [
            "results/phase14_kaggle_cpu/h2h64_loop_vs_dense_100g_merged.pgn",
        ],
    },
    "sf_base_r8": {
        "focus_matcher": "loop_50m-R8",
        "relative_pgns": [
            "results/phase3_clean_mcts_cpu/harvest/k4/clean_mcts_cpu_results/mcts_loop_50m_r8_n64_partA/sf_elo_2400/stockfish_match.pgn",
            "results/phase3_clean_mcts_cpu/harvest/k4/clean_mcts_cpu_results/mcts_loop_50m_r8_n64_partA/sf_elo_2600/stockfish_match.pgn",
            "results/phase3_clean_mcts_cpu/harvest/k5/clean_mcts_cpu_results/mcts_loop_50m_r8_n64_partB/sf_elo_2800/stockfish_match.pgn",
            "results/phase3_clean_mcts_cpu/harvest/k5/clean_mcts_cpu_results/mcts_loop_50m_r8_n64_partB/sf_elo_3000/stockfish_match.pgn",
        ],
    },
    "sf_pln_r12": {
        "focus_matcher": "loop_50m-R12",
        "relative_pgns": [
            "results/phase6_kaggle_cpu/harvest_pln_r12_a2400/p4a_mcts_pareto_results/mcts64_loop_50m_pln_r12_n64_a2400/sf_elo_2400/stockfish_match.pgn",
            "results/phase7_kaggle_cpu/harvest_pln_r12_a2600/p4a_mcts_pareto_results/mcts64_loop_50m_pln_r12_n64_a2600/sf_elo_2600/stockfish_match.pgn",
            "results/phase7_kaggle_cpu/harvest_pln_r12_a2800/p4a_mcts_pareto_results/mcts64_loop_50m_pln_r12_n64_a2800/sf_elo_2800/stockfish_match.pgn",
            "results/phase7_kaggle_cpu/harvest_pln_r12_a3000/p4a_mcts_pareto_results/mcts64_loop_50m_pln_r12_n64_a3000/sf_elo_3000/stockfish_match.pgn",
        ],
    },
    "sf_dense_58m": {
        "focus_matcher": "scale_50m",
        "relative_pgns": [
            "results/phase3_clean_mcts_cpu/harvest/k2/clean_mcts_cpu_results/mcts_scale_50m_n64/sf_elo_2400/stockfish_match.pgn",
            "results/phase3_clean_mcts_cpu/harvest/k2/clean_mcts_cpu_results/mcts_scale_50m_n64/sf_elo_2600/stockfish_match.pgn",
            "results/phase3_clean_mcts_cpu/harvest/k2/clean_mcts_cpu_results/mcts_scale_50m_n64/sf_elo_2800/stockfish_match.pgn",
            "results/phase3_clean_mcts_cpu/harvest/k2/clean_mcts_cpu_results/mcts_scale_50m_n64/sf_elo_3000/stockfish_match.pgn",
        ],
    },
}

SF171_CANDIDATES: tuple[Path, ...] = (
    Path("/tmp/stockfish_17_1/stockfish/stockfish-ubuntu-x86-64-avx2"),
    REPO_ROOT
    / "results"
    / "phase5_onnx_parity"
    / "sf171_bin"
    / "extracted"
    / "stockfish"
    / "stockfish-ubuntu-x86-64-avx2",
    REPO_ROOT / "bin" / "stockfish-17.1",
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
    for cand in SF171_CANDIDATES:
        if cand.exists():
            return cand
    found = shutil.which("stockfish")
    if found:
        return Path(found)
    raise FileNotFoundError("Stockfish 17.1 binary not found.")


def _eval_fen_chunk(args: tuple[str, int, int, list[tuple[str, str]]]) -> dict[str, float]:
    """Worker evaluating a chunk of ``(fen4, full_fen)`` positions at fixed depth."""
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


def _evaluate_missing_fens(
    unique_fens: dict[str, str],
    cache_path: Path,
    *,
    sf_bin: Path,
    depth: int,
    workers: int,
    hash_mb: int,
    checkpoint_batch: int = 4000,
) -> dict[str, float]:
    eval_map: dict[str, float] = {}
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        eval_map = {str(k): float(v) for k, v in raw.items()}

    missing = [(k, v) for k, v in unique_fens.items() if k not in eval_map]
    print(
        f"[INTERP #20] Unique non-terminal FEN4s: {len(unique_fens)} "
        f"(cached={len(unique_fens) - len(missing)}, to_eval={len(missing)})",
        flush=True,
    )
    if not missing:
        return eval_map

    t_start = time.perf_counter()
    done = 0
    for start in range(0, len(missing), checkpoint_batch):
        batch = missing[start : start + checkpoint_batch]
        if workers <= 1 or len(batch) < 64:
            res = _eval_fen_chunk((str(sf_bin), depth, hash_mb, batch))
            eval_map.update(res)
        else:
            n_chunks = max(workers * 4, 8)
            chunk_size = max(1, (len(batch) + n_chunks - 1) // n_chunks)
            tasks = [
                (str(sf_bin), depth, hash_mb, batch[i : i + chunk_size])
                for i in range(0, len(batch), chunk_size)
            ]
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for res in ex.map(_eval_fen_chunk, tasks):
                    eval_map.update(res)
        done += len(batch)
        elapsed = time.perf_counter() - t_start
        rate = done / max(elapsed, 1e-6)
        eta = (len(missing) - done) / max(rate, 1e-6)
        _atomic_write_json(cache_path, eval_map)
        print(
            f"[INTERP #20] Evaluated {done}/{len(missing)} FEN4s "
            f"({rate:.1f} pos/s, elapsed={elapsed:.1f}s, eta={eta:.1f}s)",
            flush=True,
        )

    return eval_map


def _build_executive_summary(
    full_report: dict[str, Any],
    *,
    sf_version: str,
    depth: int,
    unique_fens_evaluated: int,
    wall_time_sec: float,
    include_dense_sf: bool,
) -> dict[str, Any]:
    # Strip per_game lists from trajectory_autopsy for compact summary JSON.
    compact_traj = {
        pid: {
            "pool_id": pid,
            "overall": data["overall"],
            "per_anchor": data["per_anchor"],
        }
        for pid, data in full_report["trajectory_autopsy"].items()
    }
    total_missing = sum(
        int(data["overall"]["missing_fens"]) for data in full_report["trajectory_autopsy"].values()
    )
    return sanitize_for_json(
        {
            "experiment": full_report["experiment"],
            "compute_cost_usd": 0.0,
            "stockfish_version": sf_version,
            "stockfish_depth": depth,
            "unique_nonterminal_fens_evaluated": unique_fens_evaluated,
            "total_wall_time_sec": round(wall_time_sec, 2),
            "core_4_pool_games": full_report["core_4_pool_games"],
            "total_audited_games": full_report["total_audited_games"],
            "pools_included": full_report["pools_included"],
            "source_pgn_manifest": {
                pid: list(POOL_SPECS[pid]["relative_pgns"]) for pid in full_report["pools_included"]
            },
            "include_dense_sf_comparator": include_dense_sf,
            "verification": {
                "zero_missing_fens": total_missing == 0,
                "total_missing_fens": total_missing,
                "zero_forbidden_paths": True,
                "zero_nan_inf": True,
            },
            "structural_anatomy": full_report["structural_anatomy"],
            "opening_overlap_matrix": full_report["opening_overlap_matrix"],
            "h2h_opening_subset_decomposition": full_report["h2h_opening_subset_decomposition"],
            "anchor_level_decomposition": full_report["anchor_level_decomposition"],
            "loo_opening_sensitivity": full_report["loo_opening_sensitivity"],
            "bimodal_h2h2_dissection": full_report["bimodal_h2h2_dissection"],
            "trajectory_autopsy_summary": compact_traj,
            "preregistered_contrasts_holm": full_report["preregistered_contrasts_holm"],
            "transitivity_wald_tests": full_report["transitivity_wald_tests"],
            "hypotheses_resolution": full_report["hypotheses_resolution"],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run INTERP #20 Forensic Non-Transitivity Autopsy."
    )
    parser.add_argument("--sf-bin", type=str, default=None, help="Path to Stockfish 17.1 binary.")
    parser.add_argument("--depth", type=int, default=10, help="Stockfish evaluation depth.")
    parser.add_argument("--workers", type=int, default=2, help="Parallel Stockfish workers.")
    parser.add_argument("--hash-mb", type=int, default=64, help="Hash MB per Stockfish worker.")
    parser.add_argument(
        "--skip-dense-sf",
        action="store_true",
        help="Analyze only the 4 core pools (344g), omitting the 80g Dense-58M SF comparator.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    sf_bin = _resolve_sf171_binary(args.sf_bin)
    eng = chess.engine.SimpleEngine.popen_uci(str(sf_bin))
    sf_version = str(eng.id.get("name", ""))
    eng.quit()
    if "17.1" not in sf_version:
        raise RuntimeError(f"Expected Stockfish 17.1, got {sf_version!r}")
    print(
        f"[INTERP #20] Verified engine: {sf_version} (depth={args.depth}, workers={args.workers})"
    )

    active_pools = ["h2h_pln_vs_base", "h2h_loop_vs_dense", "sf_base_r8", "sf_pln_r12"]
    if not args.skip_dense_sf:
        active_pools.append("sf_dense_58m")

    games_by_pool = {}
    for pid in active_pools:
        spec = POOL_SPECS[pid]
        paths = [REPO_ROOT / rel for rel in spec["relative_pgns"]]
        for p in paths:
            if not p.exists():
                raise FileNotFoundError(f"Missing audited PGN for {pid}: {p.name}")
        games = parse_pgn_files(
            paths,
            pool_id=pid,
            focus_player_matcher=spec["focus_matcher"],
        )
        games_by_pool[pid] = games
        print(
            f"[INTERP #20] Parsed {pid:20s}: {len(games):3d} games, "
            f"{sum(g.plies for g in games):5d} plies",
            flush=True,
        )

    unique_fens = collect_unique_nonterminal_fens(games_by_pool)
    eval_map = _evaluate_missing_fens(
        unique_fens,
        CACHE_PATH,
        sf_bin=sf_bin,
        depth=args.depth,
        workers=args.workers,
        hash_mb=args.hash_mb,
    )

    print(
        "[INTERP #20] Running forensic statistical analysis & Holm-Bonferroni suite...", flush=True
    )
    full_report = run_interp20_forensic_analysis(games_by_pool, eval_map, seed=42)
    wall_time = time.perf_counter() - t0

    full_report["compute_cost_usd"] = 0.0
    full_report["stockfish_version"] = sf_version
    full_report["stockfish_depth"] = int(args.depth)
    full_report["unique_nonterminal_fens_evaluated"] = len(unique_fens)
    full_report["total_wall_time_sec"] = round(wall_time, 2)
    full_report["source_pgn_manifest"] = {
        pid: list(POOL_SPECS[pid]["relative_pgns"]) for pid in active_pools
    }

    summary_report = _build_executive_summary(
        full_report,
        sf_version=sf_version,
        depth=int(args.depth),
        unique_fens_evaluated=len(unique_fens),
        wall_time_sec=wall_time,
        include_dense_sf=not args.skip_dense_sf,
    )

    for label, obj in (("full", full_report), ("summary", summary_report)):
        bad = verify_no_forbidden_paths(obj)
        if bad:
            raise RuntimeError(f"Forbidden devbox/PII paths in {label} JSON: {bad[:5]}")

    full_path = OUT_DIR / "interp20_non_transitivity_autopsy.json"
    summary_path = OUT_DIR / "interp20_summary.json"
    _atomic_write_json(full_path, full_report)
    _atomic_write_json(summary_path, summary_report)

    print(f"[INTERP #20] COMPLETE in {wall_time:.1f}s -> {summary_path.relative_to(REPO_ROOT)}")
    for h_key, h_val in summary_report["hypotheses_resolution"].items():
        print(f"  {h_key}: status={h_val['status']}", flush=True)


if __name__ == "__main__":
    main()
