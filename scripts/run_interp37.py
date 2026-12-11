#!/usr/bin/env python3
"""INTERP #37 Local CPU Runner ($0.00):
Forensic & Mechanistic Closure of the 600-Game Phase 24 Frontier Suite:
  1. Live Platonic Safety CB MCTS-32 (200g) + SF d=10 MultiPV=2 Tactical-Danger Audit
  2. Bidirectional Reverse Plato's Key (Loop-50M -> Dense-58M L12, 200g) vs Forward (200g)
  3. Sustained Platonic Drip (r=2,4,6,8, alpha=0.20, 200g) vs Single-Shot ZG-1A
  4. 600/600 Strict-FIDE PGN Replay -> 7,562 Cumulative Games, 0 Violations

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase24_interp37/interp37_report.json``
  - ``results/phase24_interp37/interp37_summary.json``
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

from chessfm.config import STOCKFISH_PATHS
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp32 import CP_CLIP
from chessfm.interp.interp37 import (
    SAFETY_CB_MATCH_1,
    SAFETY_CB_MATCH_2,
    analyze_bidirectional_asymmetry_200g,
    analyze_safety_cb_200g,
    analyze_sustained_drip_200g,
    build_compact_interp37_summary,
    build_strict_fide_ledger_verification_interp37,
    extract_stratified_cb_plies,
    summarize_sf_cb_trigger_audit,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase24_interp37"
CACHE_DIR = OUT_DIR / "cache"

DEFAULT_SAFETY_CB_DIR = (
    REPO_ROOT
    / "results"
    / "phase24_kaggle_cpu"
    / "platonic_safety_cb_mcts32_1m"
    / "p24_platonic_safety_cb_mcts32_1m_results"
)
DEFAULT_REVERSE_DIR = (
    REPO_ROOT
    / "results"
    / "phase24_kaggle_cpu"
    / "reverse_platos_key_looptodense"
    / "p24_reverse_platos_key_loop50m_to_dense58m_results"
)
DEFAULT_DRIP_DIR = (
    REPO_ROOT
    / "results"
    / "phase24_kaggle_cpu"
    / "sustained_platonic_drip_50m"
    / "p24_sustained_platonic_drip_50m_results"
)
DEFAULT_FORWARD_DIR = (
    REPO_ROOT
    / "results"
    / "phase20_kaggle_cpu"
    / "platos_key_50m_h2h"
    / "p17_interp22b_platos_key_50m_h2h_results"
)


def resolve_stockfish_binary(explicit: str | None = None) -> str:
    """Locate a working Stockfish UCI binary."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    candidates.extend(STOCKFISH_PATHS)
    for cand in candidates:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
        found = shutil.which(cand)
        if found:
            return found
    raise FileNotFoundError(f"Stockfish binary not found in {candidates}")


def _clip_score(score_obj: chess.engine.PovScore, turn: chess.Color) -> float:
    raw = score_obj.pov(turn).score(mate_score=int(CP_CLIP))
    if raw is None:
        return 0.0
    return float(max(-CP_CLIP, min(CP_CLIP, raw)))


def _eval_ply_chunk(
    args: tuple[str, int, list[dict[str, Any]]],
) -> tuple[str, list[dict[str, Any]]]:
    """Worker: evaluate a chunk of CB plies with Stockfish d=10 MultiPV=2 + post-move CPL."""
    sf_path, depth, chunk = args
    engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    engine.configure({"Threads": 1, "Hash": 32})
    engine_name = str(engine.id.get("name", "Stockfish"))
    out: list[dict[str, Any]] = []
    try:
        for row in chunk:
            board = chess.Board(row["fen_before"])
            turn = board.turn
            n_legal = board.legal_moves.count()
            infos = engine.analyse(
                board,
                chess.engine.Limit(depth=depth),
                multipv=min(2, max(1, n_legal)),
            )
            if isinstance(infos, dict):
                infos = [infos]
            pv1_cp = _clip_score(infos[0]["score"], turn)
            pv1_moves = infos[0].get("pv", [])
            best_move_uci = pv1_moves[0].uci() if pv1_moves else ""
            if len(infos) >= 2:
                pv2_cp = _clip_score(infos[1]["score"], turn)
                tactical_gap_cp = max(0.0, float(pv1_cp - pv2_cp))
            else:
                pv2_cp = pv1_cp
                tactical_gap_cp = 0.0

            played_uci = str(row["move_uci"])
            played_best = bool(played_uci == best_move_uci)
            if played_best:
                after_cp = pv1_cp
                cpl = 0.0
            else:
                b_after = board.copy(stack=False)
                b_after.push_uci(played_uci)
                if b_after.is_game_over():
                    if b_after.is_checkmate():
                        after_cp = float(CP_CLIP)
                    else:
                        after_cp = 0.0
                else:
                    info_after = engine.analyse(
                        b_after,
                        chess.engine.Limit(depth=depth),
                        multipv=1,
                    )
                    if isinstance(info_after, list):
                        info_after = info_after[0]
                    after_cp = _clip_score(info_after["score"], turn)
                cpl = max(0.0, float(pv1_cp - after_cp))

            enriched = dict(row)
            enriched.update(
                {
                    "n_legal_moves": int(n_legal),
                    "pv1_cp": float(pv1_cp),
                    "pv2_cp": float(pv2_cp),
                    "tactical_gap_cp": float(tactical_gap_cp),
                    "best_move_uci": best_move_uci,
                    "played_best": played_best,
                    "after_cp": float(after_cp),
                    "cpl": float(cpl),
                }
            )
            out.append(enriched)
    finally:
        engine.quit()
    return engine_name, out


def run_sf_cb_trigger_audit(
    safety_cb_dir: Path,
    *,
    sf_binary: str,
    depth: int = 10,
    n_per_bucket: int = 80,
    workers: int = 2,
    cache_path: Path | None = None,
    seed: int = 20261237,
) -> dict[str, Any]:
    """Run (or load cached) stratified Stockfish d=10 MultiPV=2 audit of Safety CB triggers."""
    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if int(cached.get("depth", -1)) == int(depth) and int(
            cached.get("n_per_bucket", -1)
        ) == int(n_per_bucket):
            return summarize_sf_cb_trigger_audit(
                cached["cohorts"],
                engine_name=str(cached.get("engine_name", "Stockfish")),
                depth=depth,
                seed=seed,
            )

    cohort_specs = [
        (
            "match1_platonic_cb",
            safety_cb_dir / f"{SAFETY_CB_MATCH_1}.pgn",
            safety_cb_dir / f"{SAFETY_CB_MATCH_1}_plies.jsonl",
            "platonic_cb_mcts32_1m",
            seed + 100,
        ),
        (
            "match1_entropy_cb",
            safety_cb_dir / f"{SAFETY_CB_MATCH_1}.pgn",
            safety_cb_dir / f"{SAFETY_CB_MATCH_1}_plies.jsonl",
            "entropy_cb_mcts32_1m",
            seed + 200,
        ),
        (
            "match2_platonic_cb",
            safety_cb_dir / f"{SAFETY_CB_MATCH_2}.pgn",
            safety_cb_dir / f"{SAFETY_CB_MATCH_2}_plies.jsonl",
            "platonic_cb_mcts32_1m",
            seed + 300,
        ),
    ]

    all_tasks: list[dict[str, Any]] = []
    for cname, pgn_p, jsonl_p, pid, cseed in cohort_specs:
        sampled = extract_stratified_cb_plies(
            pgn_p,
            jsonl_p,
            player_id=pid,
            n_triggered=n_per_bucket,
            n_untriggered=n_per_bucket,
            seed=cseed,
        )
        for item in sampled:
            item["cohort"] = cname
            all_tasks.append(item)

    n_workers = max(1, min(int(workers), len(all_tasks)))
    chunks: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
    for i, item in enumerate(all_tasks):
        chunks[i % n_workers].append(item)

    engine_name = "Stockfish"
    evaluated_all: list[dict[str, Any]] = []
    if n_workers == 1:
        engine_name, evaluated_all = _eval_ply_chunk((sf_binary, depth, all_tasks))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for ename, chunk_out in pool.map(
                _eval_ply_chunk,
                [(sf_binary, depth, ch) for ch in chunks if ch],
            ):
                engine_name = ename
                evaluated_all.extend(chunk_out)

    cohorts_out: dict[str, list[dict[str, Any]]] = {c[0]: [] for c in cohort_specs}
    for row in evaluated_all:
        cohorts_out[str(row["cohort"])].append(row)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_payload = sanitize_for_json(
            {
                "engine_name": engine_name,
                "depth": int(depth),
                "n_per_bucket": int(n_per_bucket),
                "cohorts": cohorts_out,
            }
        )
        cache_path.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")

    return summarize_sf_cb_trigger_audit(
        cohorts_out,
        engine_name=engine_name,
        depth=depth,
        seed=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run INTERP #37 Phase 24 600-Game Forensic Closure"
    )
    parser.add_argument("--safety-cb-dir", type=Path, default=DEFAULT_SAFETY_CB_DIR)
    parser.add_argument("--reverse-dir", type=Path, default=DEFAULT_REVERSE_DIR)
    parser.add_argument("--drip-dir", type=Path, default=DEFAULT_DRIP_DIR)
    parser.add_argument("--forward-dir", type=Path, default=DEFAULT_FORWARD_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--sf-binary", type=str, default=None)
    parser.add_argument("--sf-depth", type=int, default=10)
    parser.add_argument("--sf-n-per-bucket", type=int, default=80)
    parser.add_argument("--sf-workers", type=int, default=2)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("[INTERP #37] 1/4 Analyzing Live Platonic Safety CB MCTS-32 (200g)...")
    safety_cb = analyze_safety_cb_200g(args.safety_cb_dir)

    print("[INTERP #37] 2/4 Running Stockfish d=10 MultiPV=2 CB Tactical-Danger Audit...")
    sf_bin = resolve_stockfish_binary(args.sf_binary)
    sf_audit = run_sf_cb_trigger_audit(
        args.safety_cb_dir,
        sf_binary=sf_bin,
        depth=args.sf_depth,
        n_per_bucket=args.sf_n_per_bucket,
        workers=args.sf_workers,
        cache_path=cache_dir / "sf_cb_trigger_audit.json",
    )

    print(
        "[INTERP #37] 3/4 Analyzing Bidirectional Reverse Plato's Key Asymmetry (200g vs 200g)..."
    )
    reverse_asym = analyze_bidirectional_asymmetry_200g(args.reverse_dir, args.forward_dir)

    print("[INTERP #37] 4/4 Analyzing Sustained Platonic Drip vs Single-Shot (200g)...")
    sustained_drip = analyze_sustained_drip_200g(args.drip_dir, args.forward_dir)

    ledger = build_strict_fide_ledger_verification_interp37(
        safety_cb_forensic=safety_cb["forensic_totals"],
        reverse_forensic=reverse_asym["forensic_totals_reverse_200g"],
        drip_forensic=sustained_drip["forensic_totals_drip_200g"],
    )

    wall_sec = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "analysis": "INTERP #37",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": wall_sec,
        "strict_fide_ledger": ledger,
        "safety_cb_200g": safety_cb,
        "sf_cb_trigger_audit": sf_audit,
        "reverse_asymmetry_200g": reverse_asym,
        "sustained_drip_200g": sustained_drip,
    }
    summary = build_compact_interp37_summary(report)
    summary["wall_sec"] = wall_sec

    report_clean = sanitize_for_json(report)
    summary_clean = sanitize_for_json(summary)

    # Zero-devbox-path and zero-NaN/Inf verification
    for name, obj in (("interp37_report", report_clean), ("interp37_summary", summary_clean)):
        fp = verify_no_forbidden_paths(obj)
        if fp:
            raise RuntimeError(f"Forbidden paths in {name}: {fp}")
        nf = verify_no_nan_inf(obj)
        if nf:
            raise RuntimeError(f"NaN/Inf values in {name}: {nf}")

    report_path = args.out_dir / "interp37_report.json"
    summary_path = args.out_dir / "interp37_summary.json"
    report_path.write_text(json.dumps(report_clean, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary_clean, indent=2), encoding="utf-8")

    print(
        f"[INTERP #37] Done in {wall_sec:.2f}s | "
        f"Ledger={ledger['cumulative_strict_fide_games']}g "
        f"({ledger['cumulative_violations']} violations, passed={ledger['passed']})"
    )


if __name__ == "__main__":
    main()
