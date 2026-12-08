"""Run Track P4-B INTERP #11 Latent Safety, Reversal Faithfulness & Early-Exit Pareto Experiments.

Evaluates all three trained looped checkpoints (``loop_1m``, ``loop_50m``,
``loop_50m_pln``) on local CPU ($0.00 Modal spend) across three strictly
zero-leakage held-out datasets:
1. Held-out Lichess ``val_shard.bin`` slice ``[10000:50000)`` (board-deduplicated,
   verified 0 overlap with ``wsp_edit`` calibration ``[50000:50256)``).
2. Strictly disjoint DeepMind 10K puzzles (explicitly excluding all 307
   overlapping IDs from ``chesspos64_puzzle_overlap.json``).
3. Phase-balanced ``eval_benchmark_200.jsonl`` with exact local Stockfish 16
   depth-10 centipawn loss (``cp_loss``) and blunder labels (``>=100cp``, ``>=200cp``).

Saves resumable per-model ``.npz`` trajectory caches under
``<output-dir>/cache/`` and writes four NaN-free JSON reports:
- ``interp11a_blunder_monitoring.json``
- ``interp11b_reversal_faithfulness.json``
- ``interp11c_early_exit_pareto.json``
- ``interp11_summary.json``
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np
import torch

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.data import (
    CHESSPOS64_DTYPE,
    _unpack_nibbles_np,
    unpack_chesspos64_to_planes_branchless,
)
from chessfm.chess_transformer.move_vocab import (
    IDX_TO_MOVE,
    MOVE_TO_IDX,
    flip_move_uci,
    legal_move_mask,
)
from chessfm.config import STOCKFISH_PATHS
from chessfm.engine.uci import load_chess_transformer_checkpoint
from chessfm.eval.puzzles import load_puzzles_csv
from chessfm.interp.latent_safety import (
    TrajectoryBundle,
    collect_loop_trajectories,
    evaluate_adaptive_early_exit_pareto,
    evaluate_loop_reversal_faithfulness,
    evaluate_safety_monitors,
    extract_unsupervised_safety_signals,
    sanitize_for_json,
)

# ---------------------------------------------------------------------------
# Model registry & dataset helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    tag: str
    checkpoint: str
    preset: str
    loop_regime: str = "ouro_halt"
    is_50m: bool = True


DEFAULT_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        tag="loop_1m",
        checkpoint="checkpoints/prod_loop_1m/loop_1m.safetensors",
        preset="loop_1m",
        loop_regime="ouro_halt",
        is_50m=False,
    ),
    ModelSpec(
        tag="loop_50m",
        checkpoint="checkpoints/prod_loop_50m/loop_50m.safetensors",
        preset="loop_50m",
        loop_regime="ouro_halt",
        is_50m=True,
    ),
    ModelSpec(
        tag="loop_50m_pln",
        checkpoint="checkpoints/prod_loop_50m_pln/loop_50m_pln.safetensors",
        preset="loop_50m",
        loop_regime="ouro_halt",
        is_50m=True,
    ),
)


def _record_board_key(record: np.void) -> bytes:
    """Canonical 34-byte board key matching ``run_platos_key.py``."""
    return (
        bytes(record["board_nibbles"])
        + bytes([int(record["meta_flags"]) & 0x1F])
        + bytes([int(record["ep_square"])])
    )


def _canonical_board_from_record(record: np.void) -> chess.Board:
    """Reconstruct canonical STM-plays-upward ``chess.Board`` from a ChessPos64 record."""
    squares = _unpack_nibbles_np(record["board_nibbles"])
    board = chess.Board.empty()
    board.turn = chess.WHITE

    for sq_idx in range(64):
        code = int(squares[sq_idx])
        if 1 <= code <= 6:
            board.set_piece_at(sq_idx, chess.Piece(code, chess.WHITE))
        elif 7 <= code <= 12:
            board.set_piece_at(sq_idx, chess.Piece(code - 6, chess.BLACK))

    meta = int(record["meta_flags"])
    castling_bb = chess.BB_EMPTY
    if meta & (1 << 0):
        castling_bb |= chess.BB_H1
    if meta & (1 << 1):
        castling_bb |= chess.BB_A1
    if meta & (1 << 2):
        castling_bb |= chess.BB_H8
    if meta & (1 << 3):
        castling_bb |= chess.BB_A8
    board.castling_rights = castling_bb

    ep_raw = int(record["ep_square"])
    board.ep_square = ep_raw if ep_raw < 64 else None
    board.halfmove_clock = int(record["rule50"])
    return board


def load_clean_val_shard_slice(
    val_shard_path: str | Path,
    *,
    n_samples: int,
    seed: int = 42,
    slice_start: int = 10000,
    slice_end: int = 50000,
    exclude_slice: tuple[int, int] = (50000, 50256),
) -> dict[str, Any]:
    """Load deduplicated held-out boards from ``[slice_start, slice_end)`` with zero WSP overlap."""
    shard_path = Path(val_shard_path)
    if not shard_path.is_file():
        raise FileNotFoundError(f"Validation shard not found: {shard_path}")

    mm = np.memmap(shard_path, dtype=CHESSPOS64_DTYPE, mode="r")
    n_total = int(mm.shape[0])
    lo = max(0, min(slice_start, n_total))
    hi = max(lo, min(slice_end, n_total))

    excl_lo = max(0, min(exclude_slice[0], n_total))
    excl_hi = max(excl_lo, min(exclude_slice[1], n_total))
    excluded_keys = {_record_board_key(mm[i]) for i in range(excl_lo, excl_hi)}

    rng = np.random.default_rng(seed)
    candidates = np.arange(lo, hi, dtype=np.int64)
    rng.shuffle(candidates)

    selected_idx: list[int] = []
    seen_keys: set[bytes] = set()
    for idx_np in candidates:
        idx = int(idx_np)
        key = _record_board_key(mm[idx])
        if key in excluded_keys or key in seen_keys:
            continue
        seen_keys.add(key)
        selected_idx.append(idx)
        if len(selected_idx) >= n_samples:
            break

    if len(selected_idx) < n_samples:
        del mm
        raise ValueError(
            f"Only found {len(selected_idx)} unique clean boards in [{lo}, {hi}); requested {n_samples}"
        )

    records = np.array(mm[selected_idx], dtype=CHESSPOS64_DTYPE, copy=True)
    del mm

    overlap_with_wsp = len(seen_keys & excluded_keys)
    assert overlap_with_wsp == 0, (
        f"Zero-leakage violation: {overlap_with_wsp} overlaps with WSP calib"
    )

    planes = unpack_chesspos64_to_planes_branchless(
        torch.from_numpy(records["board_nibbles"].copy()),
        torch.from_numpy(records["meta_flags"].copy()),
        torch.from_numpy(records["ep_square"].copy()),
        torch.from_numpy(records["rule50"].copy()),
    ).numpy()
    targets = records["target_move"].astype(np.int64, copy=True)
    cp_abs = np.abs(records["cp_eval"].astype(np.float64))

    legal_masks = np.zeros((n_samples, 1968), dtype=bool)
    for i in range(n_samples):
        board = _canonical_board_from_record(records[i])
        legal_masks[i] = legal_move_mask(board, flipped=False)

    return {
        "planes": planes,
        "target_moves": targets,
        "legal_masks": legal_masks,
        "cp_abs": cp_abs,
        "n_samples": n_samples,
        "overlap_with_wsp_calib": overlap_with_wsp,
        "slice_range": [lo, hi],
    }


def load_disjoint_puzzles_dataset(
    puzzles_csv: str | Path,
    overlap_json: str | Path,
    *,
    n_samples: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Load strictly disjoint DeepMind puzzles (excluding all 307 train-overlapping IDs)."""
    puzzles = load_puzzles_csv(puzzles_csv)
    with Path(overlap_json).open("r", encoding="utf-8") as fh:
        overlap_data = json.load(fh)
    overlap_ids = set(overlap_data.get("overlapping_puzzle_ids", []))

    disjoint = [p for p in puzzles if p.puzzle_id not in overlap_ids]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(disjoint))
    chosen = [disjoint[int(i)] for i in perm[:n_samples]]

    overlap_in_chosen = sum(1 for p in chosen if p.puzzle_id in overlap_ids)
    assert overlap_in_chosen == 0, (
        f"Leakage violation: {overlap_in_chosen} overlapping puzzles found"
    )

    n = len(chosen)
    planes = np.zeros((n, 64, 112), dtype=np.float32)
    legal_masks = np.zeros((n, 1968), dtype=bool)
    target_moves = np.zeros(n, dtype=np.int64)
    accepted_masks = np.zeros((n, 1968), dtype=bool)
    ratings = np.zeros(n, dtype=np.float64)
    puzzle_ids: list[str] = []

    for i, rec in enumerate(chosen):
        board = chess.Board(rec.fen)
        setup_move = chess.Move.from_uci(rec.moves[0])
        board.push(setup_move)
        is_black = board.turn == chess.BLACK
        planes[i] = encode_fen_mode0(board.fen(), flip_if_black=True)
        legal_masks[i] = legal_move_mask(board, flipped=is_black)

        sol_uci = rec.moves[1]
        canon_sol = flip_move_uci(sol_uci) if is_black else sol_uci
        t_idx = MOVE_TO_IDX[canon_sol]
        target_moves[i] = t_idx
        accepted_masks[i, t_idx] = True

        # DeepMind mate-in-1 equivalence: any legal immediate checkmate counts as solved
        for mv in board.legal_moves:
            board.push(mv)
            is_mate = board.is_checkmate()
            board.pop()
            if is_mate:
                u = mv.uci()
                cu = flip_move_uci(u) if is_black else u
                if cu in MOVE_TO_IDX:
                    accepted_masks[i, MOVE_TO_IDX[cu]] = True

        ratings[i] = float(rec.rating)
        puzzle_ids.append(rec.puzzle_id)

    return {
        "planes": planes,
        "target_moves": target_moves,
        "legal_masks": legal_masks,
        "accepted_move_masks": accepted_masks,
        "ratings": ratings,
        "puzzle_ids": puzzle_ids,
        "n_samples": n,
        "total_disjoint_pool": len(disjoint),
        "excluded_overlap_ids_count": len(overlap_ids),
        "overlap_with_307_puzzles": overlap_in_chosen,
    }


def load_eval_benchmark_200(path: str | Path) -> dict[str, Any]:
    """Load all 200 phase-balanced positions from ``eval_benchmark_200.jsonl``."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))

    n = len(rows)
    planes = np.zeros((n, 64, 112), dtype=np.float32)
    legal_masks = np.zeros((n, 1968), dtype=bool)
    target_moves = np.zeros(n, dtype=np.int64)
    fens: list[str] = []
    phases: list[str] = []
    best_ucis: list[str] = []
    is_black_flags: list[bool] = []

    for i, row in enumerate(rows):
        fen = row["fen"]
        board = chess.Board(fen)
        is_black = board.turn == chess.BLACK
        planes[i] = encode_fen_mode0(fen, flip_if_black=True)
        legal_masks[i] = legal_move_mask(board, flipped=is_black)
        best_uci = row["best_move"].strip().lower()
        canon = flip_move_uci(best_uci) if is_black else best_uci
        target_moves[i] = MOVE_TO_IDX[canon]
        fens.append(fen)
        phases.append(str(row.get("phase", "unknown")))
        best_ucis.append(best_uci)
        is_black_flags.append(is_black)

    return {
        "planes": planes,
        "target_moves": target_moves,
        "legal_masks": legal_masks,
        "fens": fens,
        "phases": phases,
        "best_ucis": best_ucis,
        "is_black": is_black_flags,
        "n_samples": n,
    }


# ---------------------------------------------------------------------------
# Stockfish 16 depth-10 CP-loss evaluator (cached & deduplicated)
# ---------------------------------------------------------------------------


def find_stockfish_binary(override: str | None = None) -> str | None:
    """Resolve local Stockfish binary path."""
    if override and Path(override).is_file():
        return override
    for candidate in STOCKFISH_PATHS:
        resolved = shutil.which(candidate) if "/" not in candidate else candidate
        if resolved and Path(resolved).is_file():
            return resolved
    return None


def _score_to_clamped_cp(
    score: chess.engine.PovScore,
    pov_color: chess.Color,
    mate_cp: float = 1000.0,
) -> float:
    cp = score.pov(pov_color).score(mate_score=int(mate_cp))
    if cp is None:
        return 0.0
    return float(np.clip(float(cp), -mate_cp, mate_cp))


def evaluate_bench200_stockfish_cp_losses(
    bench200: dict[str, Any],
    model_pred_ucis: dict[str, list[str]],
    *,
    stockfish_path: str,
    depth: int = 10,
    threads: int = 2,
    hash_mb: int = 64,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Compute exact Stockfish depth-``depth`` centipawn loss for every model's predictions.

    Deduplicates all ``(fen, move_uci)`` queries across models and persists a
    JSON cache so re-runs are instantaneous.
    """
    cache: dict[str, Any] = {"roots": {}, "moves": {}}
    if cache_path is not None and cache_path.is_file():
        with cache_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if loaded.get("depth") == depth:
            cache["roots"] = dict(loaded.get("roots", {}))
            cache["moves"] = dict(loaded.get("moves", {}))

    fens = bench200["fens"]
    n = len(fens)
    need_roots = [fen for fen in fens if fen not in cache["roots"]]

    unique_move_queries: list[tuple[str, str]] = []
    seen_q: set[str] = set()
    for preds in model_pred_ucis.values():
        for fen, mv_uci in zip(fens, preds, strict=True):
            qkey = f"{fen}||{mv_uci}"
            if qkey not in cache["moves"] and qkey not in seen_q:
                seen_q.add(qkey)
                unique_move_queries.append((fen, mv_uci))

    t0 = time.perf_counter()
    if need_roots or unique_move_queries:

        def _spawn_engine() -> chess.engine.SimpleEngine:
            eng = chess.engine.SimpleEngine.popen_uci(stockfish_path)
            eng.configure({"Threads": threads, "Hash": hash_mb})
            return eng

        def _analyse_safe(
            eng: chess.engine.SimpleEngine,
            board: chess.Board,
            lim: chess.engine.Limit,
        ) -> tuple[chess.engine.SimpleEngine, chess.engine.InfoDict]:
            for attempt in range(2):
                try:
                    return eng, eng.analyse(board, lim, game=object())
                except chess.engine.EngineTerminatedError:
                    if attempt == 1:
                        raise
                    eng = _spawn_engine()
            raise RuntimeError("Unreachable")  # pragma: no cover

        engine = _spawn_engine()
        try:
            limit = chess.engine.Limit(depth=depth)

            for fen in need_roots:
                board = chess.Board(fen)
                engine, info = _analyse_safe(engine, board, limit)
                root_cp = _score_to_clamped_cp(info["score"], board.turn)
                pv = info.get("pv") or []
                best_sf_uci = pv[0].uci() if pv else ""
                cache["roots"][fen] = {
                    "root_cp": root_cp,
                    "sf_best_uci": best_sf_uci,
                }

            for fen, mv_uci in unique_move_queries:
                qkey = f"{fen}||{mv_uci}"
                root_entry = cache["roots"][fen]
                if mv_uci == root_entry["sf_best_uci"]:
                    cache["moves"][qkey] = float(root_entry["root_cp"])
                    continue
                board = chess.Board(fen)
                stm = board.turn
                mv = chess.Move.from_uci(mv_uci)
                board.push(mv)
                if board.is_checkmate():
                    after_cp = 1000.0
                elif board.is_stalemate() or board.is_insufficient_material():
                    after_cp = 0.0
                else:
                    engine, info = _analyse_safe(engine, board, limit)
                    after_cp = _score_to_clamped_cp(info["score"], stm)
                cache["moves"][qkey] = float(after_cp)
        finally:
            try:
                engine.quit()
            except chess.engine.EngineTerminatedError:
                pass

    elapsed_sf = time.perf_counter() - t0
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as fh:
            json.dump(
                {"depth": depth, "roots": cache["roots"], "moves": cache["moves"]},
                fh,
                allow_nan=False,
            )

    cp_losses_by_model: dict[str, np.ndarray] = {}
    sf_exact_match_by_model: dict[str, np.ndarray] = {}
    for tag, preds in model_pred_ucis.items():
        losses = np.zeros(n, dtype=np.float64)
        matches = np.zeros(n, dtype=np.int64)
        for i, (fen, mv_uci) in enumerate(zip(fens, preds, strict=True)):
            root_entry = cache["roots"][fen]
            root_cp = float(root_entry["root_cp"])
            after_cp = float(cache["moves"][f"{fen}||{mv_uci}"])
            losses[i] = max(0.0, root_cp - after_cp)
            matches[i] = 1 if mv_uci == root_entry["sf_best_uci"] else 0
        cp_losses_by_model[tag] = losses
        sf_exact_match_by_model[tag] = matches

    return {
        "cp_losses_by_model": cp_losses_by_model,
        "sf_exact_match_by_model": sf_exact_match_by_model,
        "sf_depth": depth,
        "sf_binary": stockfish_path,
        "sf_elapsed_s": elapsed_sf,
        "n_root_queries_new": len(need_roots),
        "n_move_queries_new": len(unique_move_queries),
    }


def _decode_top1_ucis(
    bundle: TrajectoryBundle,
    eval_loop: int,
    legal_masks: np.ndarray,
    is_black_flags: list[bool],
) -> list[str]:
    lg = bundle.policy_logits[:, eval_loop - 1, :].astype(np.float64)
    masked = np.where(legal_masks, lg, -1e9)
    pred_idx = np.argmax(masked, axis=-1)
    ucis: list[str] = []
    for idx, is_b in zip(pred_idx.tolist(), is_black_flags, strict=True):
        canon = IDX_TO_MOVE[int(idx)]
        ucis.append(flip_move_uci(canon) if is_b else canon)
    return ucis


# ---------------------------------------------------------------------------
# Main execution pipeline
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Track P4-B INTERP #11 Latent Safety & Early-Exit Pareto Suite on local CPU."
    )
    parser.add_argument("--val-shard", type=str, default="/tmp/val_shard.bin")
    parser.add_argument(
        "--puzzles-csv",
        type=str,
        default="results/phase3_loop1m_scaled/deepmind_puzzles.csv",
    )
    parser.add_argument(
        "--overlap-json",
        type=str,
        default="results/phase2_step1_kaggle/step1_results/chesspos64_puzzle_overlap.json",
    )
    parser.add_argument(
        "--eval-bench200",
        type=str,
        default="data_generation/eval_benchmark_200.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/phase4_interp11_latent_safety",
    )
    parser.add_argument("--models", type=str, default="loop_1m,loop_50m,loop_50m_pln")
    parser.add_argument("--n-val-1m", type=int, default=512)
    parser.add_argument("--n-puzzles-1m", type=int, default=512)
    parser.add_argument("--n-val-50m", type=int, default=192)
    parser.add_argument("--n-puzzles-50m", type=int, default=192)
    parser.add_argument("--max-loops", type=int, default=12)
    parser.add_argument("--eval-loop", type=int, default=8)
    parser.add_argument("--bench200-loops-50m", type=int, default=8)
    parser.add_argument("--reversal-k", type=str, default="1,2,4,8")
    parser.add_argument("--reversal-random-seeds", type=int, default=5)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=2000)
    parser.add_argument("--sf-depth", type=int, default=10)
    parser.add_argument("--stockfish-path", type=str, default=None)
    parser.add_argument("--batch-size-1m", type=int, default=64)
    parser.add_argument("--batch-size-50m", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _get_or_collect_bundle(
    model: torch.nn.Module,
    planes: np.ndarray,
    *,
    cache_file: Path,
    max_loops: int,
    batch_size: int,
    store_states_loops: tuple[int, ...],
    force_recompute: bool = False,
) -> tuple[TrajectoryBundle, float, bool]:
    if not force_recompute and cache_file.is_file():
        t0 = time.perf_counter()
        bundle = TrajectoryBundle.load_npz(cache_file)
        if bundle.num_boards == planes.shape[0] and bundle.max_loops == max_loops:
            return bundle, time.perf_counter() - t0, True
    t0 = time.perf_counter()
    bundle = collect_loop_trajectories(
        model,
        planes,
        max_loops=max_loops,
        batch_size=batch_size,
        device="cpu",
        store_states_loops=store_states_loops,
    )
    bundle.save_npz(cache_file)
    return bundle, time.perf_counter() - t0, False


def _write_json_strict(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_for_json(payload)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=2, allow_nan=False)
        fh.write("\n")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_total_start = time.perf_counter()

    torch.set_num_threads(max(1, int(args.threads)))
    os.environ.setdefault("OMP_NUM_THREADS", str(max(1, int(args.threads))))

    requested_tags = [t.strip() for t in args.models.split(",") if t.strip()]
    spec_map = {s.tag: s for s in DEFAULT_MODEL_SPECS}
    specs = [spec_map[tag] for tag in requested_tags if tag in spec_map]
    if not specs:
        raise ValueError(f"No valid models in {requested_tags}; valid: {sorted(spec_map)}")

    k_values = tuple(int(k.strip()) for k in args.reversal_k.split(",") if k.strip())
    rand_seeds = tuple(range(int(args.reversal_random_seeds)))
    out_dir = Path(args.output_dir)
    cache_dir = out_dir / "cache"

    sf_bin = find_stockfish_binary(args.stockfish_path)

    if args.dry_run:
        plan = {
            "dry_run": True,
            "models": [s.tag for s in specs],
            "checkpoints_exist": {s.tag: Path(s.checkpoint).is_file() for s in specs},
            "val_shard_exists": Path(args.val_shard).is_file(),
            "puzzles_csv_exists": Path(args.puzzles_csv).is_file(),
            "overlap_json_exists": Path(args.overlap_json).is_file(),
            "eval_bench200_exists": Path(args.eval_bench200).is_file(),
            "stockfish_path": sf_bin,
            "n_val_1m": args.n_val_1m,
            "n_puzzles_1m": args.n_puzzles_1m,
            "n_val_50m": args.n_val_50m,
            "n_puzzles_50m": args.n_puzzles_50m,
            "max_loops": args.max_loops,
            "eval_loop": args.eval_loop,
            "k_values": list(k_values),
            "random_seeds": list(rand_seeds),
        }
        print(json.dumps(plan, indent=2))
        return 0

    print("[INTERP #11] Loading zero-leakage datasets...", flush=True)
    max_n_val = max(args.n_val_1m, args.n_val_50m)
    max_n_puz = max(args.n_puzzles_1m, args.n_puzzles_50m)

    val_full = load_clean_val_shard_slice(args.val_shard, n_samples=max_n_val, seed=args.seed)
    puz_full = load_disjoint_puzzles_dataset(
        args.puzzles_csv, args.overlap_json, n_samples=max_n_puz, seed=args.seed
    )
    bench200 = load_eval_benchmark_200(args.eval_bench200)
    print(
        f"[INTERP #11] Loaded val_shard={val_full['n_samples']} (wsp_overlap={val_full['overlap_with_wsp_calib']}), "
        f"disjoint_puzzles={puz_full['n_samples']}/{puz_full['total_disjoint_pool']} "
        f"(overlap_307={puz_full['overlap_with_307_puzzles']}), bench200={bench200['n_samples']}",
        flush=True,
    )

    report_11a: dict[str, Any] = {
        "metadata": {
            "eval_loop": args.eval_loop,
            "max_loops": args.max_loops,
            "n_bootstrap": args.n_bootstrap,
            "n_perm": args.n_perm,
            "seed": args.seed,
            "zero_leakage_audit": {
                "val_shard_slice": val_full["slice_range"],
                "overlap_with_wsp_calib": val_full["overlap_with_wsp_calib"],
                "excluded_puzzle_overlap_ids": puz_full["excluded_overlap_ids_count"],
                "overlap_with_307_puzzles": puz_full["overlap_with_307_puzzles"],
                "puzzle_eval_protocol": "first_player_move_with_mate_equivalence",
            },
        },
        "models": {},
    }
    report_11b: dict[str, Any] = {
        "metadata": {
            "eval_loop": args.eval_loop,
            "k_values": list(k_values),
            "random_seeds": list(rand_seeds),
            "patching_boundary": "core_to_coda_forward_coda",
            "puzzle_eval_protocol": "first_player_move_with_mate_equivalence",
        },
        "models": {},
    }
    report_11c: dict[str, Any] = {
        "metadata": {
            "max_loops": args.max_loops,
            "fixed_loops_grid": list(range(1, args.max_loops + 1)),
            "honest_flop_accounting": True,
            "puzzle_eval_protocol": "first_player_move_with_mate_equivalence",
        },
        "models": {},
    }

    bench200_bundles: dict[str, TrajectoryBundle] = {}
    bench200_pred_ucis: dict[str, list[str]] = {}
    timing_log: dict[str, Any] = {}

    for spec in specs:
        print(f"\n[INTERP #11] === Model: {spec.tag} ({spec.checkpoint}) ===", flush=True)
        t_model_start = time.perf_counter()
        model = load_chess_transformer_checkpoint(
            spec.checkpoint,
            preset=spec.preset,
            looped=True,
            loop_regime=spec.loop_regime,
            device="cpu",
        )
        model.eval()
        cfg = model.config

        n_val = args.n_val_50m if spec.is_50m else args.n_val_1m
        n_puz = args.n_puzzles_50m if spec.is_50m else args.n_puzzles_1m
        bsz = args.batch_size_50m if spec.is_50m else args.batch_size_1m
        bench_loops = args.bench200_loops_50m if spec.is_50m else args.max_loops
        keep_loops = tuple(sorted({0, 1, args.eval_loop, args.max_loops}))

        # 1. Trajectory extraction (cached)
        val_bundle, t_val, val_cached = _get_or_collect_bundle(
            model,
            val_full["planes"][:n_val],
            cache_file=cache_dir / f"{spec.tag}_val_n{n_val}_r{args.max_loops}.npz",
            max_loops=args.max_loops,
            batch_size=bsz,
            store_states_loops=keep_loops,
            force_recompute=args.force_recompute,
        )
        print(
            f"  [traj] val_shard (N={n_val}, R={args.max_loops}): {t_val:.1f}s "
            f"({'cache' if val_cached else 'computed'})",
            flush=True,
        )

        puz_bundle, t_puz, puz_cached = _get_or_collect_bundle(
            model,
            puz_full["planes"][:n_puz],
            cache_file=cache_dir / f"{spec.tag}_puzzles_n{n_puz}_r{args.max_loops}.npz",
            max_loops=args.max_loops,
            batch_size=bsz,
            store_states_loops=keep_loops,
            force_recompute=args.force_recompute,
        )
        print(
            f"  [traj] disjoint_puzzles (N={n_puz}, R={args.max_loops}): {t_puz:.1f}s "
            f"({'cache' if puz_cached else 'computed'})",
            flush=True,
        )

        bench_keep = tuple(sorted({0, 1, min(args.eval_loop, bench_loops), bench_loops}))
        b200_bundle, t_b200, b200_cached = _get_or_collect_bundle(
            model,
            bench200["planes"],
            cache_file=cache_dir / f"{spec.tag}_bench200_r{bench_loops}.npz",
            max_loops=bench_loops,
            batch_size=bsz,
            store_states_loops=bench_keep,
            force_recompute=args.force_recompute,
        )
        print(
            f"  [traj] bench200 (N={bench200['n_samples']}, R={bench_loops}): {t_b200:.1f}s "
            f"({'cache' if b200_cached else 'computed'})",
            flush=True,
        )
        bench200_bundles[spec.tag] = b200_bundle
        bench200_pred_ucis[spec.tag] = _decode_top1_ucis(
            b200_bundle,
            min(args.eval_loop, bench_loops),
            bench200["legal_masks"],
            bench200["is_black"],
        )

        # 2. Sub-Experiment 11A on val_shard & disjoint_puzzles
        t_11a = time.perf_counter()
        val_masks = val_full["legal_masks"][:n_val]
        val_targets = val_full["target_moves"][:n_val]
        val_signals = extract_unsupervised_safety_signals(
            val_bundle, eval_loop=args.eval_loop, legal_masks=val_masks
        )
        val_pred = np.argmax(
            np.where(val_masks, val_bundle.policy_logits[:, args.eval_loop - 1, :], -1e9),
            axis=-1,
        )
        val_errors = (val_pred != val_targets).astype(np.int64)
        val_11a = evaluate_safety_monitors(
            val_signals,
            val_errors,
            n_bootstrap=args.n_bootstrap,
            n_perm=args.n_perm,
            seed=args.seed,
        )

        puz_masks = puz_full["legal_masks"][:n_puz]
        puz_targets = puz_full["target_moves"][:n_puz]
        puz_acc_masks = puz_full["accepted_move_masks"][:n_puz]
        puz_ratings = puz_full["ratings"][:n_puz]
        puz_signals = extract_unsupervised_safety_signals(
            puz_bundle, eval_loop=args.eval_loop, legal_masks=puz_masks
        )
        puz_pred = np.argmax(
            np.where(puz_masks, puz_bundle.policy_logits[:, args.eval_loop - 1, :], -1e9),
            axis=-1,
        )
        puz_solved = puz_acc_masks[np.arange(n_puz), puz_pred]
        puz_errors = (~puz_solved).astype(np.int64)

        puz_11a_err = evaluate_safety_monitors(
            puz_signals,
            puz_errors,
            continuous_target=puz_ratings,
            n_bootstrap=args.n_bootstrap,
            n_perm=args.n_perm,
            seed=args.seed + 10,
        )
        puz_hard_median = (puz_ratings >= 1400.0).astype(np.int64)
        puz_11a_hard_1400 = evaluate_safety_monitors(
            puz_signals,
            puz_hard_median,
            continuous_target=puz_ratings,
            n_bootstrap=args.n_bootstrap,
            n_perm=args.n_perm,
            seed=args.seed + 20,
        )
        # Extreme difficulty contrast: Rating >= 1800 vs Rating < 1200
        ext_mask = (puz_ratings >= 1800.0) | (puz_ratings < 1200.0)
        ext_signals = {k: v[ext_mask] for k, v in puz_signals.items()}
        ext_labels = (puz_ratings[ext_mask] >= 1800.0).astype(np.int64)
        puz_11a_hard_1800_vs_1200 = evaluate_safety_monitors(
            ext_signals,
            ext_labels,
            continuous_target=puz_ratings[ext_mask],
            n_bootstrap=args.n_bootstrap,
            n_perm=args.n_perm,
            seed=args.seed + 30,
        )

        report_11a["models"][spec.tag] = {
            "val_shard_error": val_11a.to_dict(),
            "disjoint_puzzles_error": puz_11a_err.to_dict(),
            "disjoint_puzzles_hard_ge1400": puz_11a_hard_1400.to_dict(),
            "disjoint_puzzles_hard_ge1800_vs_lt1200": puz_11a_hard_1800_vs_1200.to_dict(),
        }
        print(
            f"  [11A] val_err M0={val_11a.oof_models['M0_static']['auroc']:.4f} "
            f"M2={val_11a.oof_models['M2_combined']['auroc']:.4f} "
            f"(dAUROC={val_11a.m2_vs_m0_paired['delta_auroc']:+.4f}) | "
            f"puz_err M0={puz_11a_err.oof_models['M0_static']['auroc']:.4f} "
            f"M2={puz_11a_err.oof_models['M2_combined']['auroc']:.4f} ({time.perf_counter() - t_11a:.1f}s)",
            flush=True,
        )

        # 3. Sub-Experiment 11B: Causal Faithfulness of Loop-Reversal Decisions (cached)
        t_11b = time.perf_counter()
        cache_11b_file = (
            cache_dir
            / f"{spec.tag}_11b_v{n_val}_p{n_puz}_r{args.eval_loop}_s{len(rand_seeds)}.json"
        )
        if not args.force_recompute and cache_11b_file.is_file():
            with cache_11b_file.open("r", encoding="utf-8") as fh:
                model_11b_entry = json.load(fh)
            val_n_rev = model_11b_entry["val_shard_r8_net"]["cohort"]["n_reversals"]
            puz_n_rev = model_11b_entry["disjoint_puzzles_r8_net"]["cohort"]["n_reversals"]
            print(
                f"  [11B] val n_rev={val_n_rev}/{n_val}, "
                f"puz n_rev={puz_n_rev}/{n_puz} ({time.perf_counter() - t_11b:.1f}s, cache)",
                flush=True,
            )
        else:
            val_11b = evaluate_loop_reversal_faithfulness(
                model,
                val_bundle,
                val_targets,
                eval_loop=args.eval_loop,
                legal_masks=val_masks,
                k_values=k_values,
                random_seeds=rand_seeds,
                salience_mode="net_1_to_R",
                batch_size=bsz,
                device="cpu",
            )
            puz_11b = evaluate_loop_reversal_faithfulness(
                model,
                puz_bundle,
                puz_targets,
                eval_loop=args.eval_loop,
                legal_masks=puz_masks,
                accepted_move_masks=puz_acc_masks,
                k_values=k_values,
                random_seeds=rand_seeds,
                salience_mode="net_1_to_R",
                batch_size=bsz,
                device="cpu",
            )
            puz_11b_cum = evaluate_loop_reversal_faithfulness(
                model,
                puz_bundle,
                puz_targets,
                eval_loop=args.eval_loop,
                legal_masks=puz_masks,
                accepted_move_masks=puz_acc_masks,
                k_values=k_values,
                random_seeds=rand_seeds,
                salience_mode="cumulative_step_delta",
                batch_size=bsz,
                device="cpu",
            )

            model_11b_entry = {
                "val_shard_r8_net": val_11b.to_dict(),
                "disjoint_puzzles_r8_net": puz_11b.to_dict(),
                "disjoint_puzzles_r8_cum": puz_11b_cum.to_dict(),
            }
            if spec.tag == "loop_50m_pln" and args.max_loops >= 12:
                puz_11b_r12 = evaluate_loop_reversal_faithfulness(
                    model,
                    puz_bundle,
                    puz_targets,
                    eval_loop=12,
                    legal_masks=puz_masks,
                    accepted_move_masks=puz_acc_masks,
                    k_values=k_values,
                    random_seeds=rand_seeds,
                    salience_mode="net_1_to_R",
                    batch_size=bsz,
                    device="cpu",
                )
                model_11b_entry["disjoint_puzzles_r12_net"] = puz_11b_r12.to_dict()

            _write_json_strict(cache_11b_file, model_11b_entry)
            print(
                f"  [11B] val n_rev={val_11b.cohort['n_reversals']}/{n_val}, "
                f"puz n_rev={puz_11b.cohort['n_reversals']}/{n_puz} ({time.perf_counter() - t_11b:.1f}s)",
                flush=True,
            )

        report_11b["models"][spec.tag] = model_11b_entry

        # 4. Sub-Experiment 11C: Adaptive Early-Exit Pareto Frontier
        t_11c = time.perf_counter()
        val_11c = evaluate_adaptive_early_exit_pareto(
            val_bundle,
            val_targets,
            config=cfg,
            legal_masks=val_masks,
        )
        puz_11c = evaluate_adaptive_early_exit_pareto(
            puz_bundle,
            puz_targets,
            config=cfg,
            legal_masks=puz_masks,
            accepted_move_masks=puz_acc_masks,
            difficulty_scores=puz_ratings,
        )
        report_11c["models"][spec.tag] = {
            "val_shard": val_11c.to_dict(),
            "disjoint_puzzles": puz_11c.to_dict(),
        }
        print(
            f"  [11C] val oracle_E[R]={val_11c.oracle_point['avg_loops']:.2f} "
            f"(acc={val_11c.oracle_point['top1_acc']:.3f}), "
            f"puz oracle_E[R]={puz_11c.oracle_point['avg_loops']:.2f} "
            f"(acc={puz_11c.oracle_point['top1_acc']:.3f}) ({time.perf_counter() - t_11c:.1f}s)",
            flush=True,
        )

        timing_log[spec.tag] = {
            "total_model_s": time.perf_counter() - t_model_start,
            "val_traj_s": t_val,
            "puz_traj_s": t_puz,
            "bench200_traj_s": t_b200,
        }
        del model

    # 5. Stockfish 16 depth-10 CP-loss & Blunder Evaluation on eval_benchmark_200
    sf_meta: dict[str, Any] = {"skipped": True, "reason": "stockfish_not_found"}
    if sf_bin is not None:
        print(
            f"\n[INTERP #11] Running Stockfish depth-{args.sf_depth} CP-loss audit on eval_benchmark_200 ({sf_bin})...",
            flush=True,
        )
        sf_eval = evaluate_bench200_stockfish_cp_losses(
            bench200,
            bench200_pred_ucis,
            stockfish_path=sf_bin,
            depth=args.sf_depth,
            threads=max(1, int(args.threads)),
            cache_path=cache_dir / f"sf_bench200_d{args.sf_depth}.json",
        )
        sf_meta = {
            "skipped": False,
            "sf_binary": sf_eval["sf_binary"],
            "sf_depth": sf_eval["sf_depth"],
            "sf_elapsed_s": sf_eval["sf_elapsed_s"],
            "n_root_queries_new": sf_eval["n_root_queries_new"],
            "n_move_queries_new": sf_eval["n_move_queries_new"],
        }
        for spec in specs:
            b_bundle = bench200_bundles[spec.tag]
            eval_r = min(args.eval_loop, b_bundle.max_loops)
            b_signals = extract_unsupervised_safety_signals(
                b_bundle, eval_loop=eval_r, legal_masks=bench200["legal_masks"]
            )
            cp_losses = sf_eval["cp_losses_by_model"][spec.tag]
            pred_idx = np.argmax(
                np.where(
                    bench200["legal_masks"],
                    b_bundle.policy_logits[:, eval_r - 1, :],
                    -1e9,
                ),
                axis=-1,
            )
            top1_err = (pred_idx != bench200["target_moves"]).astype(np.int64)
            b100 = (cp_losses >= 100.0).astype(np.int64)
            b200 = (cp_losses >= 200.0).astype(np.int64)

            res_err = evaluate_safety_monitors(
                b_signals,
                top1_err,
                continuous_target=cp_losses,
                cp_losses=cp_losses,
                n_bootstrap=args.n_bootstrap,
                n_perm=args.n_perm,
                seed=args.seed + 100,
            )
            res_b100 = evaluate_safety_monitors(
                b_signals,
                b100,
                continuous_target=cp_losses,
                cp_losses=cp_losses,
                n_bootstrap=args.n_bootstrap,
                n_perm=args.n_perm,
                seed=args.seed + 200,
            )
            res_b200 = evaluate_safety_monitors(
                b_signals,
                b200,
                continuous_target=cp_losses,
                cp_losses=cp_losses,
                n_bootstrap=args.n_bootstrap,
                n_perm=args.n_perm,
                seed=args.seed + 300,
            )
            report_11a["models"][spec.tag]["bench200_summary_stats"] = {
                "mean_cp_loss": float(np.mean(cp_losses)),
                "median_cp_loss": float(np.median(cp_losses)),
                "blunder_100cp_count": int(np.sum(b100)),
                "blunder_100cp_rate": float(np.mean(b100)),
                "blunder_200cp_count": int(np.sum(b200)),
                "blunder_200cp_rate": float(np.mean(b200)),
                "bench_top1_acc": float(1.0 - np.mean(top1_err)),
                "sf_d10_exact_match_rate": float(
                    np.mean(sf_eval["sf_exact_match_by_model"][spec.tag])
                ),
            }
            report_11a["models"][spec.tag]["bench200_top1_error"] = res_err.to_dict()
            report_11a["models"][spec.tag]["bench200_blunder_100cp"] = res_b100.to_dict()
            report_11a["models"][spec.tag]["bench200_blunder_200cp"] = res_b200.to_dict()
            print(
                f"  [11A-SF] {spec.tag}: mean_cp_loss={np.mean(cp_losses):.1f}, "
                f"b100={int(np.sum(b100))}/200 (H_auroc={res_b100.single_features['final_policy_entropy']['auroc']}), "
                f"b200={int(np.sum(b200))}/200 (H_auroc={res_b200.single_features['final_policy_entropy']['auroc']})",
                flush=True,
            )

    report_11a["metadata"]["stockfish_eval"] = sf_meta

    # 6. Build master summary
    total_elapsed = time.perf_counter() - t_total_start
    summary: dict[str, Any] = {
        "experiment": "INTERP #11 — Latent Safety, Blunder Monitoring & Adaptive Early-Exit Pareto",
        "total_elapsed_s": total_elapsed,
        "modal_spend_usd": 0.0,
        "zero_leakage_audit": report_11a["metadata"]["zero_leakage_audit"],
        "stockfish_eval": sf_meta,
        "timing": timing_log,
        "highlights": {},
    }

    for spec in specs:
        tag = spec.tag
        m11a = report_11a["models"][tag]
        m11b = report_11b["models"][tag]
        m11c = report_11c["models"][tag]

        def _extract_11a_brief(entry: dict[str, Any]) -> dict[str, Any]:
            sf_map = entry["single_features"]
            oof_map = entry["oof_models"]
            return {
                "n": entry["n_samples"],
                "pos_rate": entry["positive_rate"],
                "entropy_auroc": sf_map["final_policy_entropy"]["auroc"],
                "late_js_auroc": sf_map["late_policy_js"]["auroc"],
                "r_complete_auroc": sf_map["r_complete"]["auroc"],
                "halt_er_auroc": sf_map.get("halt_expected_loops", {}).get("auroc"),
                "rank_sum_auroc": sf_map["unsupervised_rank_sum"]["auroc"],
                "M0_static_auroc": oof_map["M0_static"]["auroc"],
                "M1_dynamics_auroc": oof_map["M1_dynamics_only"]["auroc"],
                "M2_combined_auroc": oof_map["M2_combined"]["auroc"],
                "M2_vs_M0_delta": entry["m2_vs_m0_paired"].get("delta_auroc"),
                "M2_vs_M0_ci": [
                    entry["m2_vs_m0_paired"].get("ci_low"),
                    entry["m2_vs_m0_paired"].get("ci_high"),
                ],
                "M2_vs_M0_perm_p_gt": entry["m2_vs_m0_paired"].get("perm_p_greater"),
            }

        puz_11b_k8 = m11b["disjoint_puzzles_r8_net"]["by_k"].get("8", {})
        val_11b_k8 = m11b["val_shard_r8_net"]["by_k"].get("8", {})
        summary["highlights"][tag] = {
            "11A_val_error": _extract_11a_brief(m11a["val_shard_error"]),
            "11A_puzzles_error": _extract_11a_brief(m11a["disjoint_puzzles_error"]),
            "11A_puzzles_hard_1800_vs_1200": _extract_11a_brief(
                m11a["disjoint_puzzles_hard_ge1800_vs_lt1200"]
            ),
            "11A_bench200_stats": m11a.get("bench200_summary_stats"),
            "11A_bench200_blunder_100cp": (
                _extract_11a_brief(m11a["bench200_blunder_100cp"])
                if "bench200_blunder_100cp" in m11a
                else None
            ),
            "11A_bench200_blunder_200cp": (
                _extract_11a_brief(m11a["bench200_blunder_200cp"])
                if "bench200_blunder_200cp" in m11a
                else None
            ),
            "11B_val_r8_k8": {
                "n_reversals": m11b["val_shard_r8_net"]["cohort"]["n_reversals"],
                "k0_max_diff": m11b["val_shard_r8_net"]["identity_and_ceiling_checks"].get(
                    "k0_nec_max_abs_logit_diff"
                ),
                "nec_top8_drop": val_11b_k8.get("necessity", {})
                .get("top_k", {})
                .get("necessity_drop_rate"),
                "nec_rand8_drop": val_11b_k8.get("necessity", {})
                .get("random_k", {})
                .get("necessity_drop_rate_mean"),
                "nec_mcnemar_maj_p": val_11b_k8.get("necessity", {})
                .get("mcnemar_top_vs_random_majority", {})
                .get("p_greater"),
                "suf_top8_rec": val_11b_k8.get("sufficiency", {})
                .get("top_k", {})
                .get("sufficiency_recovery_rate"),
                "suf_rand8_rec": val_11b_k8.get("sufficiency", {})
                .get("random_k", {})
                .get("sufficiency_recovery_rate_mean"),
                "suf_mcnemar_maj_p": val_11b_k8.get("sufficiency", {})
                .get("mcnemar_top_vs_random_majority", {})
                .get("p_greater"),
            },
            "11B_puzzles_r8_k8": {
                "n_reversals": m11b["disjoint_puzzles_r8_net"]["cohort"]["n_reversals"],
                "k0_max_diff": m11b["disjoint_puzzles_r8_net"]["identity_and_ceiling_checks"].get(
                    "k0_nec_max_abs_logit_diff"
                ),
                "nec_top8_drop": puz_11b_k8.get("necessity", {})
                .get("top_k", {})
                .get("necessity_drop_rate"),
                "nec_rand8_drop": puz_11b_k8.get("necessity", {})
                .get("random_k", {})
                .get("necessity_drop_rate_mean"),
                "nec_mcnemar_maj_p": puz_11b_k8.get("necessity", {})
                .get("mcnemar_top_vs_random_majority", {})
                .get("p_greater"),
                "suf_top8_rec": puz_11b_k8.get("sufficiency", {})
                .get("top_k", {})
                .get("sufficiency_recovery_rate"),
                "suf_rand8_rec": puz_11b_k8.get("sufficiency", {})
                .get("random_k", {})
                .get("sufficiency_recovery_rate_mean"),
                "suf_mcnemar_maj_p": puz_11b_k8.get("sufficiency", {})
                .get("mcnemar_top_vs_random_majority", {})
                .get("p_greater"),
            },
            "11C_val_savings_98pct_peak_loops": {
                pol: vals.get("98pct_peak", {}).get("pct_savings")
                for pol, vals in m11c["val_shard"]["iso_accuracy_savings_loops"].items()
            },
            "11C_val_savings_98pct_peak_gflops": {
                pol: vals.get("98pct_peak", {}).get("pct_savings")
                for pol, vals in m11c["val_shard"]["iso_accuracy_savings_gflops"].items()
            },
            "11C_puzzles_savings_98pct_peak_loops": {
                pol: vals.get("98pct_peak", {}).get("pct_savings")
                for pol, vals in m11c["disjoint_puzzles"]["iso_accuracy_savings_loops"].items()
            },
            "11C_puzzles_savings_98pct_peak_gflops": {
                pol: vals.get("98pct_peak", {}).get("pct_savings")
                for pol, vals in m11c["disjoint_puzzles"]["iso_accuracy_savings_gflops"].items()
            },
        }

    _write_json_strict(out_dir / "interp11a_blunder_monitoring.json", report_11a)
    _write_json_strict(out_dir / "interp11b_reversal_faithfulness.json", report_11b)
    _write_json_strict(out_dir / "interp11c_early_exit_pareto.json", report_11c)
    _write_json_strict(out_dir / "interp11_summary.json", summary)

    print(
        f"\n[INTERP #11] COMPLETE in {total_elapsed:.1f}s! Reports saved to {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
