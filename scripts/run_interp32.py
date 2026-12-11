#!/usr/bin/env python3
"""INTERP #32 Local CPU Runner ($0.00): Mechanistic Cause of Neural Chess Non-Transitivity.

Runs:
1. Stockfish-17.1 ``d=10`` Move-Quality, Phase & First-Blunder Autopsy across:
   - 60g ``PLN R=12 vs Dense-50M`` (5 chunks)
   - 84g ``Base R=8 vs Dense-50M`` (5 chunks)
   (144 direct MCTS-256 strict-FIDE games total)
2. Phase-stratified ``N=300`` contested live-game Value-Head Calibration &
   1-Node Policy Quality Probe comparing ``Dense-58M``, ``Loop-50M R=8``,
   and ``Loop-50M PLN R=12``.

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase22_interp32/interp32_report.json``
  - ``results/phase22_interp32/interp32_summary.json``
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
import torch

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.interp.interp22 import default_checkpoint_specs, load_checkpoint_from_spec
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp30 import decode_top1_legal_move
from chessfm.interp.interp32 import (
    CP_CLIP,
    analyze_match_autopsy,
    build_compact_interp32_summary,
    canonical_fen4,
    compare_pln_vs_base_autopsies,
    evaluate_value_and_policy_probe,
    hl_gauss_logits_to_expected_score,
    parse_h2h_pgns,
    sample_phase_stratified_contested_positions,
    wdl_logits_to_expected_score,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase22_interp32"
CACHE_DIR = OUT_DIR / "cache"

PLN_PGN_REL_PATHS: tuple[str, ...] = (
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c1/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c2/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c3/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c4/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c5/p15_h2h_mcts256_results/h2h_match.pgn",
)

BASE_PGN_REL_PATHS: tuple[str, ...] = (
    "results/phase16_kaggle_cpu/harvest_p16_h2h256_loop50m_r8_vs_dense50m_c1/p14_h2h_mcts256_results/h2h_match.pgn",
    "results/phase18_kaggle_cpu/raw_h2h256_c2/p14_h2h_mcts256_results/h2h_match.pgn",
    "results/phase18_kaggle_cpu/raw_h2h256_c3/p14_h2h_mcts256_results/h2h_match.pgn",
    "results/phase19_kaggle_cpu/raw_h2h256_c4/p14_h2h_mcts256_results/h2h_match.pgn",
    "results/phase20_kaggle_cpu/h2h256_loop50m_r8_vs_dense50m_c5/p14_h2h_mcts256_results/h2h_match.pgn",
)

SEED_SF_CACHE_REL_PATHS: tuple[str, ...] = (
    "results/phase20_interp26/cache/sf171_d10_fen4_cache.json",
    "results/phase19_interp25/cache/sf171_d10_fen4_cache.json",
    "results/phase18_interp24/cache/sf171_d10_fen4_cache.json",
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
    """Worker evaluating ``(fen4, full_fen)`` positions with Stockfish 17.1 (White POV cp)."""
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
    sf_cache: dict[str, float],
    local_cache_path: Path,
    *,
    sf_bin: Path,
    depth: int,
    workers: int,
    hash_mb: int = 32,
    checkpoint_batch: int = 3000,
    label: str = "all",
) -> int:
    missing = [(k, v) for k, v in unique_fens.items() if k not in sf_cache]
    print(
        f"[INTERP #32] SF17.1 d={depth} ({label}): {len(unique_fens)} unique FEN4s, "
        f"{len(unique_fens) - len(missing)} cached, {len(missing)} to eval (workers={workers})",
        flush=True,
    )
    if not missing:
        return 0
    t0 = time.perf_counter()
    done = 0
    newly_evaluated: dict[str, float] = {}
    for start in range(0, len(missing), checkpoint_batch):
        batch = missing[start : start + checkpoint_batch]
        if workers <= 1 or len(batch) < 64:
            res = _sf_eval_chunk((str(sf_bin), depth, hash_mb, batch))
            sf_cache.update(res)
            newly_evaluated.update(res)
        else:
            n_chunks = max(workers * 4, 8)
            chunk_size = max(1, (len(batch) + n_chunks - 1) // n_chunks)
            tasks = [
                (str(sf_bin), depth, hash_mb, batch[i : i + chunk_size])
                for i in range(0, len(batch), chunk_size)
            ]
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for res in ex.map(_sf_eval_chunk, tasks):
                    sf_cache.update(res)
                    newly_evaluated.update(res)
        done += len(batch)
        elapsed = time.perf_counter() - t0
        rate = done / max(elapsed, 1e-6)
        eta = (len(missing) - done) / max(rate, 1e-6)
        existing_local = (
            json.loads(local_cache_path.read_text(encoding="utf-8"))
            if local_cache_path.exists()
            else {}
        )
        existing_local.update(newly_evaluated)
        _atomic_write_json(local_cache_path, existing_local)
        print(
            f"[INTERP #32] SF17.1 d={depth} ({label}) {done}/{len(missing)} "
            f"({rate:.1f} pos/s, elapsed={elapsed:.1f}s, eta={eta:.1f}s)",
            flush=True,
        )
    return len(missing)


def _run_model_1node_probe(
    model_id: str,
    num_loops: int | None,
    x_tensor: torch.Tensor,
    positions: list[dict[str, Any]],
    *,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run 1-node forward passes on ``positions`` and extract WDL, HL-Gauss, and Top-1 move."""
    specs = {s.model_id: s for s in default_checkpoint_specs()}
    t0 = time.perf_counter()
    model = load_checkpoint_from_spec(specs[model_id], REPO_ROOT, device="cpu", strict=True)
    wdl_chunks: list[np.ndarray] = []
    hl_chunks: list[np.ndarray] = []
    pol_chunks: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, x_tensor.shape[0], batch_size):
            xb = x_tensor[start : start + batch_size]
            out = model(xb) if num_loops is None else model(xb, num_loops=int(num_loops))
            wdl_chunks.append(out["wdl_logits"].detach().cpu().float().numpy())
            hl_chunks.append(out["hl_gauss_logits"].detach().cpu().float().numpy())
            pol_chunks.append(out["policy_logits"].detach().cpu().float().numpy())
    del model

    wdl_logits = np.concatenate(wdl_chunks, axis=0)
    hl_logits = np.concatenate(hl_chunks, axis=0)
    pol_logits = np.concatenate(pol_chunks, axis=0)

    wdl_expected = wdl_logits_to_expected_score(wdl_logits)
    hl_expected = hl_gauss_logits_to_expected_score(hl_logits)

    top1_moves: list[str] = []
    post_fens: dict[str, str] = {}
    post_fen4_list: list[str] = []
    for i, pos in enumerate(positions):
        board = chess.Board(str(pos["full_fen"]))
        mv_uci = decode_top1_legal_move(pol_logits[i], board, flipped=True)
        top1_moves.append(mv_uci)
        board.push(chess.Move.from_uci(mv_uci))
        pf_full = board.fen()
        pf4 = canonical_fen4(pf_full)
        post_fen4_list.append(pf4)
        if pf4 not in post_fens:
            post_fens[pf4] = pf_full

    print(
        f"[INTERP #32] Model {model_id} (loops={num_loops}) evaluated on N={len(positions)} "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return {
        "wdl_expected": wdl_expected,
        "hl_expected": hl_expected,
        "top1_moves_uci": top1_moves,
        "post_fen4_list": post_fen4_list,
        "post_fens": post_fens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run INTERP #32 local CPU analysis ($0.00).")
    parser.add_argument("--sf-depth", type=int, default=10)
    parser.add_argument("--sf-workers", type=int, default=2)
    parser.add_argument("--sf-hash-mb", type=int, default=32)
    parser.add_argument("--sf-bin", type=str, default=None)
    parser.add_argument("--n-probe", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=32)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(int(args.num_threads))

    sf_bin = _resolve_sf171_binary(args.sf_bin)
    sf_version = _detect_sf_version(sf_bin)
    print(f"[INTERP #32] Using Stockfish: {sf_version}", flush=True)

    # 1. Parse all 144 H2H-256 games (60g PLN + 84g Base)
    pln_paths = [REPO_ROOT / p for p in PLN_PGN_REL_PATHS]
    base_paths = [REPO_ROOT / p for p in BASE_PGN_REL_PATHS]

    pln_games, pln_fens = parse_h2h_pgns(
        pln_paths, arm_a_token="loop_50m_pln", arm_b_token="scale_50m"
    )
    base_games, base_fens = parse_h2h_pgns(
        base_paths, arm_a_token="loop_50m-R8", arm_b_token="scale_50m"
    )
    print(
        f"[INTERP #32] Parsed PGNs: PLN={len(pln_games)}g ({len(pln_fens)} unique FEN4s), "
        f"Base={len(base_games)}g ({len(base_fens)} unique FEN4s)",
        flush=True,
    )

    # 2. Warm-seed SF 17.1 d=10 cache from prior runs + local cache
    sf_cache: dict[str, float] = {}
    seed_hits_by_file: dict[str, int] = {}
    for rel in SEED_SF_CACHE_REL_PATHS:
        p = REPO_ROOT / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            added = 0
            for k, v in raw.items():
                if k not in sf_cache:
                    sf_cache[str(k)] = float(v)
                    added += 1
            seed_hits_by_file[rel] = added

    local_cache_path = CACHE_DIR / "sf171_d10_fen4_cache.json"
    if local_cache_path.exists():
        raw = json.loads(local_cache_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            sf_cache[str(k)] = float(v)

    all_match_fens: dict[str, str] = {}
    all_match_fens.update(pln_fens)
    all_match_fens.update(base_fens)

    n_new_match_evals = _evaluate_missing_fens(
        all_match_fens,
        sf_cache,
        local_cache_path,
        sf_bin=sf_bin,
        depth=int(args.sf_depth),
        workers=int(args.sf_workers),
        hash_mb=int(args.sf_hash_mb),
        label="144g_matches",
    )

    # 3. Part 1: SF-17.1 d=10 Move-Quality, Phase, & First-Blunder Autopsy
    pln_autopsy = analyze_match_autopsy(
        pln_games,
        sf_cache,
        arm_a_name="Loop-50M PLN (R=12, MCTS-256)",
        arm_b_name="Dense-50M (scale_50m, MCTS-256)",
        n_boot=int(args.n_boot),
        seed=int(args.seed),
    )
    base_autopsy = analyze_match_autopsy(
        base_games,
        sf_cache,
        arm_a_name="Loop-50M Base (R=8, MCTS-256)",
        arm_b_name="Dense-50M (scale_50m, MCTS-256)",
        n_boot=int(args.n_boot),
        seed=int(args.seed) + 1000,
    )
    pln_vs_base_cmp = compare_pln_vs_base_autopsies(pln_autopsy, base_autopsy)

    # 4. Part 2: N=300 Phase-Stratified Contested Live-Game Value-Head & 1-Node Policy Probe
    probe_positions = sample_phase_stratified_contested_positions(
        pln_games,
        sf_cache,
        n_total=int(args.n_probe),
        seed=int(args.seed),
    )
    x_probe = torch.from_numpy(
        np.stack([encode_fen_mode0(str(p["full_fen"])) for p in probe_positions], axis=0)
    ).float()

    model_runs = {
        "dense_58m": _run_model_1node_probe(
            "prod_scale_50m", None, x_probe, probe_positions, batch_size=int(args.batch_size)
        ),
        "loop_50m_base_r8": _run_model_1node_probe(
            "prod_loop_50m", 8, x_probe, probe_positions, batch_size=int(args.batch_size)
        ),
        "loop_50m_pln_r12": _run_model_1node_probe(
            "prod_loop_50m_pln", 12, x_probe, probe_positions, batch_size=int(args.batch_size)
        ),
    }

    # Evaluate missing post-move FEN4s for the 1-node policy top-1 moves
    post_move_fens: dict[str, str] = {}
    for mrun in model_runs.values():
        post_move_fens.update(mrun["post_fens"])

    n_new_probe_evals = _evaluate_missing_fens(
        post_move_fens,
        sf_cache,
        local_cache_path,
        sf_bin=sf_bin,
        depth=int(args.sf_depth),
        workers=int(args.sf_workers),
        hash_mb=int(args.sf_hash_mb),
        label="300pos_1node_policy",
    )

    model_predictions: dict[str, dict[str, Any]] = {}
    for mkey, mrun in model_runs.items():
        cp_losses = np.empty(len(probe_positions), dtype=np.float64)
        for i, pos in enumerate(probe_positions):
            sign = 1.0 if bool(pos["turn_is_white"]) else -1.0
            v_before_m = max(-CP_CLIP, min(CP_CLIP, sign * float(pos["sf_cp_white"])))
            pf4 = mrun["post_fen4_list"][i]
            v_after_m = max(-CP_CLIP, min(CP_CLIP, sign * float(sf_cache[pf4])))
            cp_losses[i] = max(0.0, v_before_m - v_after_m)
        model_predictions[mkey] = {
            "wdl_expected": mrun["wdl_expected"],
            "hl_expected": mrun["hl_expected"],
            "top1_cp_loss": cp_losses,
        }

    probe_results = evaluate_value_and_policy_probe(
        probe_positions,
        model_predictions,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
    )

    elapsed_total = time.perf_counter() - t_start
    report: dict[str, Any] = {
        "schema_version": "interp32_v1",
        "repo_root": ".",
        "elapsed_seconds": float(elapsed_total),
        "stockfish": {
            "version": sf_version,
            "depth": int(args.sf_depth),
            "cp_clip": float(CP_CLIP),
            "new_match_fen_evals": int(n_new_match_evals),
            "new_probe_postmove_evals": int(n_new_probe_evals),
            "seed_cache_loaded_entries": seed_hits_by_file,
        },
        "inputs": {
            "pln_60g_pgns": list(PLN_PGN_REL_PATHS),
            "base_84g_pgns": list(BASE_PGN_REL_PATHS),
            "checkpoints": {
                "dense_58m": "checkpoints/prod_scale_50m/scale_50m.safetensors",
                "loop_50m_base_r8": "checkpoints/prod_loop_50m/loop_50m.safetensors",
                "loop_50m_pln_r12": "checkpoints/prod_loop_50m_pln/loop_50m_pln.safetensors",
            },
        },
        "pln_60g_autopsy": pln_autopsy,
        "base_84g_autopsy": base_autopsy,
        "pln_vs_base_comparison": pln_vs_base_cmp,
        "value_and_policy_probe_300": probe_results,
    }
    summary = build_compact_interp32_summary(report)

    # Strict sanitization & zero-leakage verification
    report_clean = sanitize_for_json(report)
    summary_clean = sanitize_for_json(summary)
    verify_no_forbidden_paths(report_clean)
    verify_no_forbidden_paths(summary_clean)
    verify_no_nan_inf(report_clean)
    verify_no_nan_inf(summary_clean)

    report_path = OUT_DIR / "interp32_report.json"
    summary_path = OUT_DIR / "interp32_summary.json"
    _atomic_write_json(report_path, report_clean)
    _atomic_write_json(summary_path, summary_clean)

    print(
        f"[INTERP #32] DONE in {elapsed_total:.1f}s -> {report_path.relative_to(REPO_ROOT)}, "
        f"{summary_path.relative_to(REPO_ROOT)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
