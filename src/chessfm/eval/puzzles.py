"""DeepMind 10,000-Puzzle Evaluator, ChessPos64 Overlap Auditor & CLI.

Implements the exact DeepMind Searchless-Chess / Lichess tactical puzzle protocol:
- Even plies (0, 2, ...): opponent setup / reply auto-moves pushed onto the board.
- Odd plies (1, 3, ...): model selects a legal UCI move in ply-synchronous batches.
- Exact UCI match advances the puzzle; any alternative legal move that delivers
  immediate checkmate counts as SOLVED; any other mismatch terminates the puzzle
  immediately as FAILED (subsequent plies are never queried).

Also provides:
- Atomic puzzle CSV download & schema validation (`download_deepmind_puzzles`,
  `load_puzzles_csv`).
- Exact 34-byte canonical `ChessPos64` board-key overlap auditing against `.bin`
  training shards (`build_puzzle_position_keys`, `audit_chesspos64_puzzle_overlap`)
  so reports transparently expose both overall and strictly-disjoint accuracy.
- Pure-NumPy safeguarded 1D logistic MLE (`estimate_puzzle_elo`) solving for the
  50%-solve-rate puzzle Elo rating and empirical logistic slope.
- Dense, Looped (`R`-sweep), AMP (`none`/`fp16`/`bf16`), FP16 parity-check, and
  optional MCTS puzzle predictors + `chessfm-eval-puzzles` CLI.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import inspect
import json
import math
import os
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import chess
import numpy as np
import torch
import torch.nn as nn

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.data import (
    CHESSPOS64_SIZE,
    NO_EP_SQUARE,
    NUM_SQUARES,
    _flip_square_vertical,
    _pack_nibbles,
)
from chessfm.chess_transformer.move_vocab import (
    IDX_TO_MOVE,
    flip_move_uci,
    legal_move_mask,
)
from chessfm.engine.mcts import (
    BatchedMCTSEngine,
    MCTSConfig,
    PyTorchInferenceBackend,
    _resolve_amp_dtype,
)
from chessfm.engine.uci import load_chess_transformer_checkpoint, resolve_torch_device

DEEPMIND_PUZZLES_URL: str = "https://storage.googleapis.com/searchless_chess/data/puzzles.csv"
DEFAULT_PUZZLES_CSV: Path = Path("results/deepmind_puzzles.csv")
DEFAULT_RATING_BANDS: tuple[tuple[int, int], ...] = (
    (0, 399),
    (400, 799),
    (800, 1199),
    (1200, 1599),
    (1600, 1999),
    (2000, 2399),
    (2400, 2799),
    (2800, 3199),
)
REQUIRED_CSV_COLUMNS: tuple[str, ...] = ("PuzzleId", "Rating", "FEN", "Moves")
CHESSPOS64_KEY_BYTES: int = 34
_META_BOARD_IDENTITY_MASK: int = 0x1F
_LOG10_OVER_400: float = math.log(10.0) / 400.0
_ELO_CLAMP_MARGIN: float = 800.0


@dataclass(frozen=True)
class PuzzleRecord:
    """Single tactical puzzle from the DeepMind / Lichess puzzle benchmark."""

    puzzle_id: str
    rating: int
    fen: str
    moves: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.puzzle_id or not isinstance(self.puzzle_id, str):
            raise ValueError("puzzle_id must be a non-empty string")
        if not self.fen or not isinstance(self.fen, str):
            raise ValueError(f"Invalid FEN for puzzle {self.puzzle_id!r}")
        norm_moves = tuple(m.strip().lower() for m in self.moves if m.strip())
        if len(norm_moves) < 2 or len(norm_moves) % 2 != 0:
            raise ValueError(
                f"Puzzle {self.puzzle_id!r} must have an even number of moves (>= 2), "
                f"got {len(norm_moves)}"
            )
        object.__setattr__(self, "rating", int(self.rating))
        object.__setattr__(self, "moves", norm_moves)


def _validate_puzzles_csv_file(path: Path) -> int:
    """Validate required CSV columns and ensure at least one data row exists."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        missing = [col for col in REQUIRED_CSV_COLUMNS if col not in fieldnames]
        if missing:
            raise ValueError(
                f"Puzzles CSV {path} is missing required columns {missing}; found {fieldnames}"
            )
        row_count = 0
        for _ in reader:
            row_count += 1
        if row_count < 1:
            raise ValueError(f"Puzzles CSV {path} contains 0 data rows")
        return row_count


def download_deepmind_puzzles(
    dest_path: str | Path = DEFAULT_PUZZLES_CSV,
    *,
    url: str = DEEPMIND_PUZZLES_URL,
    force: bool = False,
    timeout: float = 60.0,
) -> Path:
    """Atomically download and validate the DeepMind 10,000-puzzle CSV."""
    dest = Path(dest_path)
    if dest.is_file() and not force:
        _validate_puzzles_csv_file(dest)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.tmp")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, tmp_path.open("wb") as out_fh:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                out_fh.write(chunk)
        _validate_puzzles_csv_file(tmp_path)
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return dest


def load_puzzles_csv(
    path: str | Path,
    *,
    limit: int | None = None,
    min_rating: int | None = None,
    max_rating: int | None = None,
) -> list[PuzzleRecord]:
    """Load and validate puzzles from a DeepMind / Lichess CSV file."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Puzzles CSV not found: {csv_path}")
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")

    records: list[PuzzleRecord] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        missing = [col for col in REQUIRED_CSV_COLUMNS if col not in fieldnames]
        if missing:
            raise ValueError(
                f"Puzzles CSV {csv_path} is missing required columns {missing}; found {fieldnames}"
            )

        for row_idx, row in enumerate(reader):
            if limit is not None and len(records) >= limit:
                break
            try:
                rating = int(str(row["Rating"]).strip())
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid Rating {row.get('Rating')!r} at row {row_idx} in {csv_path}"
                ) from exc

            if min_rating is not None and rating < min_rating:
                continue
            if max_rating is not None and rating > max_rating:
                continue

            puzzle_id = str(row["PuzzleId"]).strip()
            fen = str(row["FEN"]).strip()
            moves = tuple(str(row["Moves"]).strip().split())

            # Validate FEN parses cleanly via python-chess
            try:
                chess.Board(fen)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid FEN {fen!r} for puzzle {puzzle_id!r} at row {row_idx}"
                ) from exc

            records.append(PuzzleRecord(puzzle_id=puzzle_id, rating=rating, fen=fen, moves=moves))

    return records


def encode_board_chesspos64_key(
    board: chess.Board,
    *,
    legal_ep_only: bool = True,
) -> bytes:
    """Encode a ``chess.Board`` into the canonical 34-byte ``ChessPos64`` position key.

    Matches bytes ``0:34`` of ``CHESSPOS64_DTYPE`` (``board_nibbles[32]`` +
    ``meta_flags[1] & 0x1F`` + ``ep_square[1]``). When ``legal_ep_only=True``
    (default), pseudo-legal en-passant squares are normalized to ``NO_EP_SQUARE``
    (``255``); when ``legal_ep_only=False``, raw ``board.ep_square`` is preserved
    to match shards packed from raw FENs by ``pack_lichess_shards.py``.
    """
    is_black = board.turn == chess.BLACK
    squares = np.zeros(NUM_SQUARES, dtype=np.uint8)
    for sq, piece in board.piece_map().items():
        dst_sq = _flip_square_vertical(sq) if is_black else sq
        offset = 0 if piece.color == board.turn else 6
        squares[dst_sq] = offset + piece.piece_type

    nibbles = _pack_nibbles(squares)

    if is_black:
        own_k = board.has_kingside_castling_rights(chess.BLACK)
        own_q = board.has_queenside_castling_rights(chess.BLACK)
        opp_k = board.has_kingside_castling_rights(chess.WHITE)
        opp_q = board.has_queenside_castling_rights(chess.WHITE)
    else:
        own_k = board.has_kingside_castling_rights(chess.WHITE)
        own_q = board.has_queenside_castling_rights(chess.WHITE)
        opp_k = board.has_kingside_castling_rights(chess.BLACK)
        opp_q = board.has_queenside_castling_rights(chess.BLACK)

    meta_flags = (
        (int(own_k) << 0)
        | (int(own_q) << 1)
        | (int(opp_k) << 2)
        | (int(opp_q) << 3)
        | (int(is_black) << 4)
    )

    if board.ep_square is not None and (not legal_ep_only or board.has_legal_en_passant()):
        ep_sq = _flip_square_vertical(board.ep_square) if is_black else board.ep_square
    else:
        ep_sq = NO_EP_SQUARE

    return nibbles.tobytes() + bytes((meta_flags, ep_sq))


def build_puzzle_position_keys(
    puzzles: Sequence[PuzzleRecord],
    *,
    player_plies_only: bool = True,
) -> dict[bytes, set[str]]:
    """Build mapping from canonical 34-byte ``ChessPos64`` board keys to puzzle IDs.

    When ``player_plies_only=True`` (default), indexes every odd-ply position
    where the model must move. When ``False``, indexes all pre-move positions
    along every puzzle line (both opponent and player turns). Whenever a position
    has a pseudo-legal en-passant square (``board.ep_square is not None`` and
    ``not board.has_legal_en_passant()``), both the legal-EP-normalized key and
    the raw pseudo-legal EP key are indexed (mirroring ``train_jax.py``) so
    overlap auditing catches both legal-EP and raw-EP shards.
    """
    key_to_ids: dict[bytes, set[str]] = {}

    def _add_key(key: bytes, puzzle_id: str) -> None:
        bucket = key_to_ids.get(key)
        if bucket is None:
            key_to_ids[key] = {puzzle_id}
        else:
            bucket.add(puzzle_id)

    for rec in puzzles:
        board = chess.Board(rec.fen)
        for ply, uci in enumerate(rec.moves):
            is_player_ply = (ply % 2) == 1
            if is_player_ply or not player_plies_only:
                _add_key(encode_board_chesspos64_key(board, legal_ep_only=True), rec.puzzle_id)
                if board.ep_square is not None and not board.has_legal_en_passant():
                    _add_key(encode_board_chesspos64_key(board, legal_ep_only=False), rec.puzzle_id)
            board.push_uci(uci)
    return key_to_ids


def discover_chesspos64_shards(
    shards_dir: str | Path,
    *,
    exclude_val: bool = True,
) -> list[Path]:
    """Discover ``.bin`` ``ChessPos64`` shard files under ``shards_dir``."""
    root = Path(shards_dir)
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"Shards directory not found: {root}")
    all_bins = sorted(root.rglob("*.bin"))
    if exclude_val:
        train_bins = [p for p in all_bins if p.name != "val_shard.bin"]
        if train_bins:
            return train_bins
    return all_bins


def audit_chesspos64_puzzle_overlap(
    puzzles: Sequence[PuzzleRecord],
    shard_paths: Sequence[str | Path],
    *,
    chunk_records: int = 250_000,
    player_plies_only: bool = True,
) -> dict[str, Any]:
    """Stream-scan ``ChessPos64`` ``.bin`` shards for exact overlap with puzzle positions.

    Uses a lossless 8-byte ``uint64`` prefix filter via ``np.searchsorted`` before
    exact 34-byte canonical key comparison (masking byte 32 with ``0x1F`` so
    overlap detection is invariant to ``repetition`` and ``has_soft`` bits).
    """
    if chunk_records <= 0:
        raise ValueError(f"chunk_records must be positive, got {chunk_records}")

    key_to_ids = build_puzzle_position_keys(puzzles, player_plies_only=player_plies_only)
    overlapping_ids: set[str] = set()
    total_scanned = 0
    shards_scanned = 0

    if not key_to_ids:
        return {
            "total_puzzles": len(puzzles),
            "unique_puzzle_keys": 0,
            "overlapping_puzzle_ids": [],
            "overlapping_puzzle_count": 0,
            "overlap_pct": 0.0,
            "total_shard_positions_scanned": 0,
            "shards_scanned": 0,
        }

    prefix_u64 = np.unique(
        np.fromiter(
            (int.from_bytes(k[:8], byteorder="little", signed=False) for k in key_to_ids),
            dtype=np.uint64,
            count=len(key_to_ids),
        )
    )
    chunk_bytes = int(chunk_records) * CHESSPOS64_SIZE

    for raw_path in shard_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"ChessPos64 shard not found: {path}")
        file_size = path.stat().st_size
        if file_size % CHESSPOS64_SIZE != 0:
            raise ValueError(
                f"Shard {path} size ({file_size} B) is not a multiple of {CHESSPOS64_SIZE} bytes"
            )
        shards_scanned += 1
        if file_size == 0:
            continue

        with path.open("rb") as fh:
            while True:
                buf = fh.read(chunk_bytes)
                if not buf:
                    break
                n_rec = len(buf) // CHESSPOS64_SIZE
                total_scanned += n_rec
                raw = np.frombuffer(buf, dtype=np.uint8).reshape(n_rec, CHESSPOS64_SIZE)
                chunk_prefixes = np.ascontiguousarray(raw[:, :8]).view("<u8").ravel()

                idx = np.searchsorted(prefix_u64, chunk_prefixes)
                in_bounds = idx < prefix_u64.size
                matched = np.zeros(n_rec, dtype=bool)
                matched[in_bounds] = prefix_u64[idx[in_bounds]] == chunk_prefixes[in_bounds]

                cand_rows = np.flatnonzero(matched)
                for r_idx in cand_rows:
                    row_bytes = bytearray(raw[r_idx, :CHESSPOS64_KEY_BYTES].tobytes())
                    row_bytes[32] &= _META_BOARD_IDENTITY_MASK
                    pids = key_to_ids.get(bytes(row_bytes))
                    if pids is not None:
                        overlapping_ids.update(pids)

    total_puzzles = len(puzzles)
    sorted_ids = sorted(overlapping_ids)
    overlap_pct = (100.0 * len(sorted_ids) / total_puzzles) if total_puzzles > 0 else 0.0
    return {
        "total_puzzles": total_puzzles,
        "unique_puzzle_keys": len(key_to_ids),
        "overlapping_puzzle_ids": sorted_ids,
        "overlapping_puzzle_count": len(sorted_ids),
        "overlap_pct": round(overlap_pct, 4),
        "total_shard_positions_scanned": total_scanned,
        "shards_scanned": shards_scanned,
    }


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid for float64 NumPy arrays."""
    z_clip = np.clip(z, -60.0, 60.0)
    return np.where(
        z_clip >= 0.0,
        1.0 / (1.0 + np.exp(-z_clip)),
        np.exp(z_clip) / (1.0 + np.exp(z_clip)),
    )


def estimate_puzzle_elo(
    ratings: Sequence[int | float],
    solved: Sequence[bool | int | float],
    *,
    elo_slope: float = _LOG10_OVER_400,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Estimate 50%-solve-rate puzzle Elo via exact safeguarded 1D logistic MLE.

    Maximizes the strictly concave 1D Elo logistic log-likelihood:
        ``p_i(mu) = 1 / (1 + exp(-elo_slope * (mu - r_i)))``
    via safeguarded Newton-Raphson with bracketed bisection fallback. When all
    puzzles are solved or all failed, applies a monotonicity-preserving boundary
    smoothing ``0.5 / (N + 1)`` so ``mu(0/N) < mu(1/N) <= ... < mu(N/N)`` holds
    for every rating distribution.

    Also estimates the empirical logistic slope ``k > 0`` at ``mu`` via
    safeguarded 1D concave Newton-Raphson with weak Gaussian regularization
    around ``elo_slope``.
    """
    if len(ratings) != len(solved):
        raise ValueError(
            f"ratings and solved must have equal length, got {len(ratings)} vs {len(solved)}"
        )
    if elo_slope <= 0.0 or not math.isfinite(elo_slope):
        raise ValueError(f"elo_slope must be positive and finite, got {elo_slope!r}")

    n = len(ratings)
    if n == 0:
        return {
            "elo": None,
            "slope": None,
            "elo_scale_slope": round(float(elo_slope), 8),
            "n_puzzles": 0,
            "solved_count": 0,
            "converged": False,
            "regularized": False,
        }

    r = np.asarray(ratings, dtype=np.float64)
    y_raw = np.asarray(solved, dtype=np.float64)
    if not np.all(np.isfinite(r)):
        raise ValueError("All puzzle ratings must be finite")
    if np.any((y_raw < 0.0) | (y_raw > 1.0)) or not np.all(np.isfinite(y_raw)):
        raise ValueError("All solved outcomes must lie in [0, 1]")

    solved_sum = float(np.sum(y_raw))
    solved_count = int(round(solved_sum))
    regularized = solved_sum <= 0.0 or solved_sum >= float(n)
    if solved_sum <= 0.0:
        y = np.full(n, 0.5 / (n + 1.0), dtype=np.float64)
    elif solved_sum >= float(n):
        y = np.full(n, 1.0 - 0.5 / (n + 1.0), dtype=np.float64)
    else:
        y = y_raw

    target_sum = float(np.sum(y))
    lo = float(np.min(r)) - _ELO_CLAMP_MARGIN
    hi = float(np.max(r)) + _ELO_CLAMP_MARGIN
    # Expand bracket if needed so root is guaranteed inside [lo, hi]
    for _ in range(12):
        if float(np.sum(_sigmoid_np(elo_slope * (lo - r)))) > target_sum:
            lo -= _ELO_CLAMP_MARGIN
        elif float(np.sum(_sigmoid_np(elo_slope * (hi - r)))) < target_sum:
            hi += _ELO_CLAMP_MARGIN
        else:
            break

    mu = float(np.mean(r))
    mu = max(lo, min(hi, mu))
    converged = False
    for _ in range(max_iter):
        p = _sigmoid_np(elo_slope * (mu - r))
        grad = float(elo_slope * np.sum(y - p))
        if abs(grad) < tol:
            converged = True
            break
        if grad > 0.0:
            lo = max(lo, mu)
        else:
            hi = min(hi, mu)
        hess = float(-(elo_slope**2) * np.sum(p * (1.0 - p)))
        if hess < -1e-18:
            candidate = mu - grad / hess
        else:
            candidate = 0.5 * (lo + hi)
        if not (lo < candidate < hi):
            candidate = 0.5 * (lo + hi)
        step = abs(candidate - mu)
        mu = candidate
        if step < tol or (hi - lo) < tol:
            converged = True
            break

    # Step 2: Safeguarded 1D concave Newton-Raphson for empirical logistic slope k > 0
    x = mu - r
    prior_lam = 1_000.0
    k_lo, k_hi = 1e-5, 0.1
    k = float(elo_slope)
    for _ in range(max_iter):
        p_k = _sigmoid_np(k * x)
        g_k = float(np.sum((y - p_k) * x) - prior_lam * (k - elo_slope))
        if abs(g_k) < tol:
            break
        if g_k > 0.0:
            k_lo = max(k_lo, k)
        else:
            k_hi = min(k_hi, k)
        h_k = float(-np.sum(p_k * (1.0 - p_k) * (x * x)) - prior_lam)
        cand_k = k - g_k / h_k if h_k < -1e-18 else 0.5 * (k_lo + k_hi)
        if not (k_lo < cand_k < k_hi):
            cand_k = 0.5 * (k_lo + k_hi)
        if abs(cand_k - k) < tol or (k_hi - k_lo) < tol:
            k = cand_k
            break
        k = cand_k

    return {
        "elo": round(float(mu), 2),
        "slope": round(float(k), 8),
        "elo_scale_slope": round(float(elo_slope), 8),
        "n_puzzles": n,
        "solved_count": solved_count,
        "converged": converged,
        "regularized": regularized,
    }


def _aggregate_rating_bands(
    puzzles: Sequence[PuzzleRecord],
    solved_flags: Sequence[bool],
    rating_bands: Sequence[tuple[int, int]] = DEFAULT_RATING_BANDS,
) -> dict[str, dict[str, Any]]:
    """Aggregate puzzle solve counts and accuracy into rating bands."""
    counts: dict[str, list[int]] = {f"{lo}-{hi}": [0, 0] for lo, hi in rating_bands}
    other = [0, 0]

    for rec, is_solved in zip(puzzles, solved_flags, strict=True):
        placed = False
        for lo, hi in rating_bands:
            if lo <= rec.rating <= hi:
                label = f"{lo}-{hi}"
                counts[label][1] += 1
                if is_solved:
                    counts[label][0] += 1
                placed = True
                break
        if not placed:
            other[1] += 1
            if is_solved:
                other[0] += 1

    result: dict[str, dict[str, Any]] = {}
    for label, (s_cnt, t_cnt) in counts.items():
        acc = (s_cnt / t_cnt) if t_cnt > 0 else 0.0
        result[label] = {
            "solved": s_cnt,
            "total": t_cnt,
            "accuracy": round(acc, 6),
            "accuracy_pct": round(acc * 100.0, 4),
        }
    if other[1] > 0:
        acc = other[0] / other[1]
        result["other"] = {
            "solved": other[0],
            "total": other[1],
            "accuracy": round(acc, 6),
            "accuracy_pct": round(acc * 100.0, 4),
        }
    return result


@dataclass
class _ActivePuzzleState:
    index: int
    board: chess.Board
    moves: tuple[str, ...]
    ply: int = 0


def evaluate_puzzles_batched(
    puzzles: Sequence[PuzzleRecord],
    predict_batch_fn: Callable[[list[chess.Board]], list[chess.Move]],
    *,
    batch_size: int = 256,
    rating_bands: Sequence[tuple[int, int]] = DEFAULT_RATING_BANDS,
    exclude_ids: set[str] | None = None,
    save_per_puzzle: bool = False,
) -> dict[str, Any]:
    """Evaluate puzzles using DeepMind's exact ply-synchronous batched protocol.

    Protocol per puzzle:
    - Even ply (0, 2, ...): opponent auto-move ``moves[ply]`` is pushed onto the board.
    - Odd ply (1, 3, ...): ``predict_batch_fn`` predicts a legal move for all active
      boards in chunks of ``batch_size``.
      - Exact UCI match -> push move and continue (SOLVED when all plies complete).
      - Different legal move -> push move; if ``board.is_checkmate()`` -> SOLVED;
        else -> FAILED immediately (remaining plies are not queried).
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    n_total = len(puzzles)
    solved_flags: list[bool] = [False] * n_total
    first_move_ok: list[bool] = [False] * n_total
    total_player_plies_evaluated = 0

    t0 = time.perf_counter()
    active: list[_ActivePuzzleState] = [
        _ActivePuzzleState(index=i, board=chess.Board(rec.fen), moves=rec.moves, ply=0)
        for i, rec in enumerate(puzzles)
    ]

    while active:
        # 1. Advance every active puzzle through the opponent auto-move (even ply)
        for state in active:
            state.board.push_uci(state.moves[state.ply])
            state.ply += 1

        # 2. Batch-predict all active player-turn boards in chunks of batch_size
        predictions: list[chess.Move | str] = []
        for start in range(0, len(active), batch_size):
            chunk_boards = [st.board for st in active[start : start + batch_size]]
            chunk_preds = predict_batch_fn(chunk_boards)
            if len(chunk_preds) != len(chunk_boards):
                raise ValueError(
                    f"predict_batch_fn returned {len(chunk_preds)} moves for "
                    f"{len(chunk_boards)} boards"
                )
            predictions.extend(chunk_preds)
            total_player_plies_evaluated += len(chunk_boards)

        # 3. Score predictions and retain only surviving unfinished puzzles
        next_active: list[_ActivePuzzleState] = []
        for state, raw_pred in zip(active, predictions, strict=True):
            pred_move = chess.Move.from_uci(raw_pred) if isinstance(raw_pred, str) else raw_pred
            if pred_move not in state.board.legal_moves:
                continue

            expected_uci = state.moves[state.ply]
            is_first_ply = state.ply == 1
            pred_uci = pred_move.uci()

            state.board.push(pred_move)
            if pred_uci == expected_uci:
                if is_first_ply:
                    first_move_ok[state.index] = True
                state.ply += 1
                if state.ply >= len(state.moves) or state.board.is_checkmate():
                    solved_flags[state.index] = True
                else:
                    next_active.append(state)
            elif state.board.is_checkmate():
                if is_first_ply:
                    first_move_ok[state.index] = True
                solved_flags[state.index] = True
            # Else: wrong non-mating move -> immediate FAIL (not added to next_active)

        active = next_active

    elapsed = max(1e-6, time.perf_counter() - t0)
    solved_count = sum(solved_flags)
    first_ok_count = sum(first_move_ok)
    accuracy = (solved_count / n_total) if n_total > 0 else 0.0
    first_move_acc = (first_ok_count / n_total) if n_total > 0 else 0.0

    ratings = [rec.rating for rec in puzzles]
    result: dict[str, Any] = {
        "total_puzzles": n_total,
        "solved_count": solved_count,
        "accuracy": round(accuracy, 6),
        "accuracy_pct": round(accuracy * 100.0, 4),
        "first_move_accuracy": round(first_move_acc, 6),
        "total_player_plies_evaluated": total_player_plies_evaluated,
        "elapsed_sec": round(elapsed, 4),
        "plies_per_sec": round(total_player_plies_evaluated / elapsed, 2),
        "by_rating_band": _aggregate_rating_bands(puzzles, solved_flags, rating_bands),
        "estimated_puzzle_elo": estimate_puzzle_elo(ratings, solved_flags),
    }

    if exclude_ids is not None:
        disjoint_indices = [i for i, rec in enumerate(puzzles) if rec.puzzle_id not in exclude_ids]
        d_puzzles = [puzzles[i] for i in disjoint_indices]
        d_solved = [solved_flags[i] for i in disjoint_indices]
        d_first = [first_move_ok[i] for i in disjoint_indices]
        d_total = len(d_puzzles)
        d_solved_count = sum(d_solved)
        d_acc = (d_solved_count / d_total) if d_total > 0 else 0.0
        d_first_acc = (sum(d_first) / d_total) if d_total > 0 else 0.0
        result["disjoint_subset"] = {
            "total_puzzles": d_total,
            "excluded_count": n_total - d_total,
            "solved_count": d_solved_count,
            "accuracy": round(d_acc, 6),
            "accuracy_pct": round(d_acc * 100.0, 4),
            "first_move_accuracy": round(d_first_acc, 6),
            "by_rating_band": _aggregate_rating_bands(d_puzzles, d_solved, rating_bands),
            "estimated_puzzle_elo": estimate_puzzle_elo([p.rating for p in d_puzzles], d_solved),
        }

    if save_per_puzzle:
        result["per_puzzle_solved"] = {
            rec.puzzle_id: bool(is_s) for rec, is_s in zip(puzzles, solved_flags, strict=True)
        }

    return result


def make_torch_puzzle_predictor(
    model: nn.Module,
    *,
    device: str | torch.device | None = None,
    num_loops: int | None = None,
    batch_size: int = 256,
    amp_dtype: str = "none",
) -> Callable[[list[chess.Board]], list[chess.Move]]:
    """Build a batched greedy-argmax puzzle move predictor for dense/looped PyTorch models.

    Handles Black-to-move vertical board canonicalization and ``flip_move_uci``
    unflipping, optional CUDA AMP autocast (casting policy logits back to
    ``float32`` before legal-move masking and argmax), and ``num_loops`` routing.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    _, torch_amp_dtype = _resolve_amp_dtype(amp_dtype)
    model.eval()

    if device is None:
        try:
            target_device = next(model.parameters()).device
        except StopIteration:
            target_device = torch.device("cpu")
    else:
        target_device = resolve_torch_device(device)

    accepts_num_loops = "num_loops" in inspect.signature(model.forward).parameters

    def _predict_batch(boards: list[chess.Board]) -> list[chess.Move]:
        if not boards:
            return []

        moves_out: list[chess.Move] = []
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=torch_amp_dtype)
            if (torch_amp_dtype is not None and target_device.type == "cuda")
            else contextlib.nullcontext()
        )

        with torch.inference_mode():
            for start in range(0, len(boards), batch_size):
                chunk = boards[start : start + batch_size]
                encoded = np.stack(
                    [encode_fen_mode0(b.fen(), flip_if_black=True) for b in chunk], axis=0
                )
                masks = np.stack([legal_move_mask(b, flipped=True) for b in chunk], axis=0)

                x = torch.from_numpy(encoded).to(device=target_device, dtype=torch.float32)
                mask_t = torch.from_numpy(masks).to(device=target_device, dtype=torch.bool)

                with autocast_ctx:
                    if accepts_num_loops and num_loops is not None:
                        outputs = model(x, num_loops=num_loops)
                    else:
                        outputs = model(x)

                # Always mask & argmax in FP32 to avoid half-precision ties/overflow
                policy_logits = outputs["policy_logits"].float()
                masked_logits = policy_logits.masked_fill(~mask_t, -float("inf"))
                pred_indices = masked_logits.argmax(dim=-1).cpu().tolist()

                for board, idx in zip(chunk, pred_indices, strict=True):
                    uci = IDX_TO_MOVE[int(idx)]
                    if board.turn == chess.BLACK:
                        uci = flip_move_uci(uci)
                    moves_out.append(chess.Move.from_uci(uci))

        return moves_out

    return _predict_batch


def make_mcts_puzzle_predictor(
    engine: BatchedMCTSEngine,
    *,
    nodes: int | None = None,
    search_mode: Literal["auto", "gumbel", "puct"] | None = None,
    clear_tt: bool = True,
) -> Callable[[list[chess.Board]], list[chess.Move]]:
    """Build a puzzle move predictor backed by :class:`BatchedMCTSEngine`."""

    def _predict_batch(boards: list[chess.Board]) -> list[chess.Move]:
        moves_out: list[chess.Move] = []
        for board in boards:
            if clear_tt:
                engine.tt.clear()
            res = engine.search(board, nodes=nodes, search_mode=search_mode)
            moves_out.append(res.best_move)
        return moves_out

    return _predict_batch


def check_amp_parity(
    model: nn.Module,
    puzzles: Sequence[PuzzleRecord],
    *,
    device: str | torch.device,
    num_loops: int | None = None,
    batch_size: int = 64,
    amp_dtype: str = "fp16",
    max_positions: int = 200,
    min_top1_agreement: float = 0.995,
    max_kl: float = 1e-4,
) -> dict[str, Any]:
    """Compare FP32 vs AMP (``fp16``/``bf16``) top-1 move agreement and policy KL.

    Evaluates up to ``max_positions`` ply-1 puzzle positions to verify that
    mixed-precision inference matches FP32 before trusting large-scale sweeps.
    """
    amp_norm, torch_amp_dtype = _resolve_amp_dtype(amp_dtype)
    target_device = resolve_torch_device(device)
    model.eval()
    accepts_num_loops = "num_loops" in inspect.signature(model.forward).parameters

    boards: list[chess.Board] = []
    for rec in puzzles[: max(0, int(max_positions))]:
        board = chess.Board(rec.fen)
        board.push_uci(rec.moves[0])
        boards.append(board)

    if not boards:
        return {
            "positions_checked": 0,
            "amp_dtype": amp_norm,
            "device": str(target_device),
            "effective_amp_active": False,
            "top1_agreement": 1.0,
            "mean_policy_kl": 0.0,
            "max_logit_abs_diff": 0.0,
            "min_top1_agreement": min_top1_agreement,
            "max_kl": max_kl,
            "passed": True,
            "kl_passed": True,
        }

    effective_amp = torch_amp_dtype is not None and target_device.type == "cuda"
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch_amp_dtype)
        if effective_amp
        else contextlib.nullcontext()
    )

    agree_count = 0
    kl_sum = 0.0
    max_diff = 0.0

    with torch.inference_mode():
        for start in range(0, len(boards), max(1, int(batch_size))):
            chunk = boards[start : start + max(1, int(batch_size))]
            encoded = np.stack(
                [encode_fen_mode0(b.fen(), flip_if_black=True) for b in chunk], axis=0
            )
            masks = np.stack([legal_move_mask(b, flipped=True) for b in chunk], axis=0)

            x = torch.from_numpy(encoded).to(device=target_device, dtype=torch.float32)
            mask_t = torch.from_numpy(masks).to(device=target_device, dtype=torch.bool)

            if accepts_num_loops and num_loops is not None:
                out_fp32 = model(x, num_loops=num_loops)
                with amp_ctx:
                    out_amp = model(x, num_loops=num_loops)
            else:
                out_fp32 = model(x)
                with amp_ctx:
                    out_amp = model(x)

            logits_fp32 = out_fp32["policy_logits"].float()
            logits_amp = out_amp["policy_logits"].float()

            legal_diffs = (logits_fp32 - logits_amp).abs().masked_fill(~mask_t, 0.0)
            max_diff = max(max_diff, float(legal_diffs.max().item()))

            m_fp32 = logits_fp32.masked_fill(~mask_t, -float("inf"))
            m_amp = logits_amp.masked_fill(~mask_t, -float("inf"))

            top1_fp32 = m_fp32.argmax(dim=-1)
            top1_amp = m_amp.argmax(dim=-1)
            agree_count += int((top1_fp32 == top1_amp).sum().item())

            log_p = torch.log_softmax(m_fp32, dim=-1)
            log_q = torch.log_softmax(m_amp, dim=-1)
            p = torch.exp(log_p)
            kl_vec = torch.where(mask_t, p * (log_p - log_q), torch.zeros_like(p)).sum(dim=-1)
            kl_sum += float(kl_vec.sum().item())

    n_checked = len(boards)
    top1_agreement = agree_count / n_checked
    mean_kl = kl_sum / n_checked
    return {
        "positions_checked": n_checked,
        "amp_dtype": amp_norm,
        "device": str(target_device),
        "effective_amp_active": effective_amp,
        "top1_agreement": round(top1_agreement, 6),
        "mean_policy_kl": round(mean_kl, 10),
        "max_logit_abs_diff": round(max_diff, 6),
        "min_top1_agreement": min_top1_agreement,
        "max_kl": max_kl,
        "passed": top1_agreement >= min_top1_agreement,
        "kl_passed": mean_kl <= max_kl,
    }


def parse_loop_list(loops_arg: str) -> list[int]:
    """Parse a comma-separated list of positive integer loop counts."""
    values: list[int] = []
    for raw in loops_arg.split(","):
        tok = raw.strip()
        if not tok:
            continue
        val = int(tok)
        if val <= 0:
            raise ValueError(f"Loop count must be positive, got {val}")
        if val not in values:
            values.append(val)
    if not values:
        raise ValueError(f"Expected at least one positive integer in {loops_arg!r}")
    return values


def evaluate_model_on_puzzles(
    model: nn.Module,
    puzzles: Sequence[PuzzleRecord],
    *,
    device: str | torch.device,
    loops: Sequence[int] | None = None,
    batch_size: int = 256,
    amp_dtype: str = "none",
    exclude_ids: set[str] | None = None,
    save_per_puzzle: bool = False,
    checkpoint_path: str | Path | None = None,
    preset: str | None = None,
    overlap_audit: dict[str, Any] | None = None,
    fp16_parity_check: bool = False,
    mcts_nodes: int = 1,
    mcts_batch_size: int = 16,
    mcts_search_mode: Literal["auto", "gumbel", "puct"] = "auto",
    mcts_gumbel_m: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a dense or looped ChessTransformer across one or more loop counts."""
    amp_norm, _ = _resolve_amp_dtype(amp_dtype)
    target_device = resolve_torch_device(device)
    cfg = getattr(model, "config", None)
    is_looped = bool(getattr(cfg, "is_looped", False))
    loop_regime = str(getattr(cfg, "loop_regime", "none"))
    param_count = sum(p.numel() for p in model.parameters())

    if is_looped:
        if loops is not None and len(loops) > 0:
            eval_loops = [int(r) for r in loops]
        else:
            eval_loops = [int(getattr(cfg, "default_loops", 1))]
    else:
        eval_loops = [1]

    fp16_parity: dict[str, Any] | None = None
    if fp16_parity_check:
        parity_dtype = amp_norm if amp_norm != "none" else "fp16"
        fp16_parity = check_amp_parity(
            model,
            puzzles,
            device=target_device,
            num_loops=(eval_loops[0] if is_looped else None),
            batch_size=min(64, max(1, batch_size)),
            amp_dtype=parity_dtype,
        )

    results_by_loop: dict[str, dict[str, Any]] = {}
    for r in eval_loops:
        eff_loops = r if is_looped else None
        if mcts_nodes > 1:
            backend = PyTorchInferenceBackend(
                model,
                device=target_device,
                num_loops=eff_loops,
                amp_dtype=amp_norm,
            )
            mcts_engine = BatchedMCTSEngine(
                backend=backend,
                config=MCTSConfig(
                    nodes=int(mcts_nodes),
                    batch_size=max(1, int(mcts_batch_size)),
                    search_mode=mcts_search_mode,
                    gumbel_m=max(1, int(mcts_gumbel_m)),
                    gumbel_noise=False,
                    seed=seed,
                ),
            )
            predictor = make_mcts_puzzle_predictor(mcts_engine)
        else:
            predictor = make_torch_puzzle_predictor(
                model,
                device=target_device,
                num_loops=eff_loops,
                batch_size=batch_size,
                amp_dtype=amp_norm,
            )

        results_by_loop[str(r)] = evaluate_puzzles_batched(
            puzzles,
            predictor,
            batch_size=batch_size,
            exclude_ids=exclude_ids,
            save_per_puzzle=save_per_puzzle,
        )

    return {
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
        "preset": preset if preset is not None else getattr(cfg, "name", None),
        "is_looped": is_looped,
        "loop_regime": loop_regime,
        "param_count": param_count,
        "device": str(target_device),
        "amp_dtype": amp_norm,
        "mcts_nodes": int(mcts_nodes),
        "dataset_url": DEEPMIND_PUZZLES_URL,
        "total_puzzles": len(puzzles),
        "evaluated_loops": eval_loops,
        "overlap_audit": overlap_audit,
        "fp16_parity": fp16_parity,
        "accuracy_by_loop": {k: v["accuracy"] for k, v in results_by_loop.items()},
        "accuracy_pct_by_loop": {k: v["accuracy_pct"] for k, v in results_by_loop.items()},
        "puzzle_elo_by_loop": {
            k: v["estimated_puzzle_elo"]["elo"] for k, v in results_by_loop.items()
        },
        "results_by_loop": results_by_loop,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``chessfm-eval-puzzles``."""
    parser = argparse.ArgumentParser(
        description="Evaluate ChessFM v2 models on DeepMind's 10,000-puzzle tactical benchmark."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to .safetensors or .pt ChessTransformer checkpoint",
    )
    parser.add_argument(
        "--preset",
        type=str,
        required=True,
        help="ChessTransformer configuration preset (e.g. scale_50m, loop_50m, loop_1m)",
    )
    parser.add_argument(
        "--looped",
        action="store_true",
        help="Instantiate LoopChessTransformer (auto-enabled for looped presets)",
    )
    parser.add_argument(
        "--loop-regime",
        type=str,
        default=None,
        help="Optional loop regime override (ouro_halt, huginn_dory, mor_expert_choice, uploop_loopres)",
    )
    parser.add_argument(
        "--loops",
        type=str,
        default=None,
        help="Comma-separated recurrent loop counts R (e.g. '1,2,4,8,16,32'; forced to [1] for dense)",
    )
    parser.add_argument(
        "--puzzles-csv",
        type=Path,
        default=DEFAULT_PUZZLES_CSV,
        help=f"Path to DeepMind puzzles CSV (default: {DEFAULT_PUZZLES_CSV})",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Automatically download DeepMind puzzles.csv if --puzzles-csv is missing",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of puzzles to evaluate (useful for smoke tests)",
    )
    parser.add_argument(
        "--min-rating",
        type=int,
        default=None,
        help="Optional minimum puzzle Elo rating filter (inclusive)",
    )
    parser.add_argument(
        "--max-rating",
        type=int,
        default=None,
        help="Optional maximum puzzle Elo rating filter (inclusive)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for ply-synchronous neural puzzle inference (default: 256)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device (auto, cpu, cuda, mps)",
    )
    parser.add_argument(
        "--amp-dtype",
        choices=("none", "fp16", "bf16"),
        default="none",
        help="Mixed precision autocast dtype on CUDA (none, fp16, bf16; default: none)",
    )
    parser.add_argument(
        "--overlap-shards-dir",
        type=Path,
        default=None,
        help="Optional directory of ChessPos64 .bin shards to audit exact train/puzzle overlap",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON report path",
    )
    parser.add_argument(
        "--save-per-puzzle",
        action="store_true",
        help="Include compact per-puzzle solved boolean map in JSON report",
    )
    parser.add_argument(
        "--fp16-parity-check",
        action="store_true",
        help="Verify AMP vs FP32 top-1 agreement >= 0.995 on up to 200 ply-1 puzzle positions",
    )
    parser.add_argument(
        "--nodes",
        type=int,
        default=1,
        help="Optional MCTS node budget per ply (default: 1 = fast batched 0-search)",
    )
    parser.add_argument(
        "--mcts-batch-size",
        type=int,
        default=16,
        help="MCTS neural evaluation batch size when --nodes > 1 (default: 16)",
    )
    parser.add_argument(
        "--search-mode",
        choices=("auto", "gumbel", "puct"),
        default="auto",
        help="MCTS search mode when --nodes > 1 (default: auto)",
    )
    parser.add_argument(
        "--gumbel-m",
        type=int,
        default=16,
        help="Top-m root candidates for Gumbel Sequential Halving when --nodes > 1 (default: 16)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Console entry point for ``chessfm-eval-puzzles``."""
    args = parse_args(argv)
    csv_path = Path(args.puzzles_csv)
    if args.download and not csv_path.is_file():
        download_deepmind_puzzles(csv_path)

    puzzles = load_puzzles_csv(
        csv_path,
        limit=args.limit,
        min_rating=args.min_rating,
        max_rating=args.max_rating,
    )

    overlap_audit: dict[str, Any] | None = None
    exclude_ids: set[str] | None = None
    if args.overlap_shards_dir is not None:
        shard_paths = discover_chesspos64_shards(args.overlap_shards_dir)
        overlap_audit = audit_chesspos64_puzzle_overlap(puzzles, shard_paths)
        exclude_ids = set(overlap_audit["overlapping_puzzle_ids"])

    target_device = resolve_torch_device(args.device)
    model = load_chess_transformer_checkpoint(
        args.checkpoint,
        preset=args.preset,
        looped=args.looped,
        loop_regime=args.loop_regime,
        device=target_device,
        strict=True,
    )
    loop_counts = parse_loop_list(args.loops) if args.loops is not None else None

    report = evaluate_model_on_puzzles(
        model,
        puzzles,
        device=target_device,
        loops=loop_counts,
        batch_size=args.batch_size,
        amp_dtype=args.amp_dtype,
        exclude_ids=exclude_ids,
        save_per_puzzle=args.save_per_puzzle,
        checkpoint_path=args.checkpoint,
        preset=args.preset,
        overlap_audit=overlap_audit,
        fp16_parity_check=args.fp16_parity_check,
        mcts_nodes=args.nodes,
        mcts_batch_size=args.mcts_batch_size,
        mcts_search_mode=args.search_mode,
        mcts_gumbel_m=args.gumbel_m,
        seed=args.seed,
    )

    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
