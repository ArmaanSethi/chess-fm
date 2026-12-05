#!/usr/bin/env python3
"""Fast pure-Python Lichess -> ChessPos64 shard packer + Kaggle Private Dataset publisher.

Streams ``Lichess/chess-position-evaluations`` from Hugging Face (or local Parquet files),
deduplicates adjacent/windowed duplicate FENs keeping the highest ``(depth, knodes)`` row,
encodes each position directly into the 64-byte ``ChessPos64`` binary layout without
calling ``python-chess`` in the hot loop, validates every shard with Gate D2
(``write_shard_atomic``), and writes Kaggle ``dataset-metadata.json`` so the 156M-position
(9.984 GB) dataset can be uploaded directly to Kaggle's free 214.75 GB Private Datasets.

Examples
--------
Smoke pack 5,000 real streamed Lichess positions locally:
    venv/bin/python scripts/pack_lichess_shards.py \\
        --output-dir /tmp/chesspos64_smoke \\
        --max-positions 5000 --shard-size 5000

Full 156M-position pack (156 x 1M = 9.984 GB) + upload to Kaggle Private Dataset:
    venv/bin/python scripts/pack_lichess_shards.py \\
        --output-dir /tmp/chesspos64_156m \\
        --max-positions 156000000 --shard-size 1000000 \\
        --kaggle-dataset <your-kaggle-username>/chessfm-chesspos64-156m \\
        --upload-kaggle
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import subprocess
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from chessfm.chess_transformer.data import (
    CHESSPOS64_DTYPE,
    NO_EP_SQUARE,
    PAD_MOVE_IDX,
    UNLABELED_MLH,
    WDL_SCALE,
    write_shard_atomic,
)
from chessfm.chess_transformer.move_vocab import MOVE_TO_IDX, flip_move_uci
from chessfm.coach.classifier import win_prob_from_cp

# Piece ASCII -> (is_white, piece_type 1..6 matching chess.PAWN..chess.KING)
_PIECE_MAP: dict[str, tuple[bool, int]] = {
    "P": (True, 1),
    "N": (True, 2),
    "B": (True, 3),
    "R": (True, 4),
    "Q": (True, 5),
    "K": (True, 6),
    "p": (False, 1),
    "n": (False, 2),
    "b": (False, 3),
    "r": (False, 4),
    "q": (False, 5),
    "k": (False, 6),
}

_FILE_TO_IDX = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7}
_MATE_CP = 10_000
_PARQUET_COLS = ["fen", "line", "depth", "knodes", "cp", "mate"]


def cp_and_mate_to_stm_eval_wdl(
    cp: int | float | None,
    mate: int | float | None,
    is_black_turn: bool,
) -> tuple[int, int, int]:
    """Convert White-POV Lichess ``(cp, mate)`` into STM-POV ``(cp_clamped, w_u16, d_u16)``.

    Uses ``win_prob_from_cp`` for win/loss expectation and a smooth draw bell peaked
    at ``cp = 0`` (max draw probability ~0.40, decaying exponentially with ``|cp|``)
    so quantized ``w_u16 + d_u16 <= 65535`` always holds.
    """
    if mate is not None and not (isinstance(mate, float) and math.isnan(mate)):
        mate_i = int(mate)
        cp_white = _MATE_CP if mate_i > 0 else -_MATE_CP
    elif cp is not None and not (isinstance(cp, float) and math.isnan(cp)):
        cp_white = int(round(float(cp)))
    else:
        cp_white = 0

    cp_stm = -cp_white if is_black_turn else cp_white
    cp_clamped = max(-32767, min(32767, cp_stm))

    if abs(cp_clamped) >= _MATE_CP:
        w_prob = 1.0 if cp_clamped > 0 else 0.0
        d_prob = 0.0
    else:
        # win_prob_from_cp always returns percentage in [0.0, 100.0]
        expected_score = max(0.0, min(1.0, float(win_prob_from_cp(float(cp_clamped))) / 100.0))
        # Draw probability peaks at 0.40 in equal positions and decays smoothly
        d_prob = 0.40 * math.exp(-abs(cp_clamped) / 250.0)
        d_prob = max(0.0, min(d_prob, 2.0 * min(expected_score, 1.0 - expected_score)))
        w_prob = max(0.0, min(1.0, expected_score - 0.5 * d_prob))

    w_u16 = max(0, min(WDL_SCALE, int(round(w_prob * WDL_SCALE))))
    d_u16 = max(0, min(WDL_SCALE - w_u16, int(round(d_prob * WDL_SCALE))))
    return cp_clamped, w_u16, d_u16


def _encode_fields_to_chesspos64(
    fen: Any,
    line: Any,
    depth_raw: Any,
    cp_raw: Any,
    mate_raw: Any,
    out_arr: np.ndarray,
    idx: int,
    source_id: int = 0,
) -> bool:
    """Encode raw Lichess fields directly into ``out_arr[idx]`` with ``bytearray(32)`` nibbles."""
    if not isinstance(fen, str) or not isinstance(line, str) or not line:
        return False

    parts = fen.split()
    if len(parts) < 4:
        return False
    placement, turn_str, castling, ep_str = parts[0], parts[1], parts[2], parts[3]
    is_black = turn_str == "b"
    if not is_black and turn_str != "w":
        return False

    # Parse target move + up to 4 PV continuation moves
    moves = line.split()
    if not moves:
        return False
    target_uci = moves[0].lower()
    canon_target = flip_move_uci(target_uci) if is_black else target_uci
    target_idx = MOVE_TO_IDX.get(canon_target)
    if target_idx is None:
        return False

    # Parse 8x8 board placement into STM-POV nibbles (0=empty, 1..6=own, 7..12=opp)
    squares = bytearray(64)
    rank = 7
    file_i = 0
    own_kings = 0
    opp_kings = 0

    for ch in placement:
        if ch == "/":
            if file_i != 8:
                return False
            rank -= 1
            file_i = 0
            if rank < 0:
                return False
        elif "1" <= ch <= "8":
            file_i += ord(ch) - 48
            if file_i > 8:
                return False
        else:
            info = _PIECE_MAP.get(ch)
            if info is None or file_i >= 8:
                return False
            piece_is_white, piece_type = info
            sq = (rank << 3) | file_i
            dst_sq = (sq ^ 56) if is_black else sq
            is_own = piece_is_white != is_black
            code = piece_type if is_own else (piece_type + 6)
            if piece_type == 1 and (dst_sq < 8 or dst_sq >= 56):
                return False
            if piece_type == 6:
                if is_own:
                    own_kings += 1
                else:
                    opp_kings += 1
            squares[dst_sq] = code
            file_i += 1

    if rank != 0 or file_i != 8 or own_kings != 1 or opp_kings != 1:
        return False

    # Pack 64 square codes -> 32 nibble bytes via bytearray (avoids 32 NumPy scalar writes)
    nib = bytearray(32)
    for i in range(32):
        nib[i] = (squares[2 * i] & 0x0F) | ((squares[2 * i + 1] & 0x0F) << 4)
    out_arr["board_nibbles"][idx] = np.frombuffer(nib, dtype=np.uint8)

    # Castling + meta flags
    if is_black:
        own_k = "k" in castling
        own_q = "q" in castling
        opp_k = "K" in castling
        opp_q = "Q" in castling
    else:
        own_k = "K" in castling
        own_q = "Q" in castling
        opp_k = "k" in castling
        opp_q = "q" in castling

    out_arr["meta_flags"][idx] = (
        (int(own_k) << 0)
        | (int(own_q) << 1)
        | (int(opp_k) << 2)
        | (int(opp_q) << 3)
        | (int(is_black) << 4)
    )

    # En-passant square
    if ep_str != "-" and len(ep_str) == 2 and ep_str[0] in _FILE_TO_IDX and "1" <= ep_str[1] <= "8":
        ep_raw = ((ord(ep_str[1]) - 49) << 3) | _FILE_TO_IDX[ep_str[0]]
        out_arr["ep_square"][idx] = (ep_raw ^ 56) if is_black else ep_raw
    else:
        out_arr["ep_square"][idx] = NO_EP_SQUARE

    # Halfmove clock (rule50) and MLH
    rule50 = 0
    if len(parts) >= 5 and parts[4].isdigit():
        rule50 = min(int(parts[4]), 150)
    out_arr["rule50"][idx] = rule50
    out_arr["mlh_plies"][idx] = UNLABELED_MLH

    # Target move & PV continuation moves (stored in root STM POV)
    out_arr["target_move"][idx] = target_idx
    pv_arr = out_arr["pv_moves"][idx]
    pv_arr[:] = PAD_MOVE_IDX
    for pv_i, mv in enumerate(moves[1:5]):
        canon_pv = flip_move_uci(mv.lower()) if is_black else mv.lower()
        pv_idx = MOVE_TO_IDX.get(canon_pv)
        if pv_idx is None:
            break
        pv_arr[pv_i] = pv_idx

    # Eval + WDL
    cp_clamped, w_u16, d_u16 = cp_and_mate_to_stm_eval_wdl(cp_raw, mate_raw, is_black)
    out_arr["wdl_wd"][idx, 0] = w_u16
    out_arr["wdl_wd"][idx, 1] = d_u16
    out_arr["cp_eval"][idx] = cp_clamped

    depth_u8 = min(max(int(depth_raw), 0), 255) if depth_raw is not None else 20
    out_arr["depth_and_src"][idx, 0] = depth_u8
    out_arr["depth_and_src"][idx, 1] = min(max(int(source_id), 0), 255)

    out_arr["soft_top2_moves"][idx, :] = PAD_MOVE_IDX
    out_arr["soft_probs_u8"][idx, 0] = 255
    out_arr["soft_probs_u8"][idx, 1] = 0
    out_arr["soft_probs_u8"][idx, 2] = 0

    epd_key = f"{placement} {turn_str} {castling} {ep_str}"
    digest = hashlib.sha256(epd_key.encode("ascii")).digest()
    out_arr["game_hash_3b"][idx, 0] = digest[0]
    out_arr["game_hash_3b"][idx, 1] = digest[1]
    out_arr["game_hash_3b"][idx, 2] = digest[2]
    return True


def fast_encode_lichess_row(
    row: dict[str, Any],
    out_arr: np.ndarray,
    idx: int,
    source_id: int = 0,
) -> bool:
    """Encode one Lichess evaluation row directly into ``out_arr[idx]`` without python-chess.

    Returns ``True`` if the row is valid and written, or ``False`` if malformed/skipped.
    """
    return _encode_fields_to_chesspos64(
        fen=row.get("fen"),
        line=row.get("line"),
        depth_raw=row.get("depth"),
        cp_raw=row.get("cp"),
        mate_raw=row.get("mate"),
        out_arr=out_arr,
        idx=idx,
        source_id=source_id,
    )


def iter_deduped_best_rows(
    rows: Iterable[dict[str, Any]],
    min_depth: int = 10,
    dedup_window: int = 16,
) -> Iterator[dict[str, Any]]:
    """Deduplicate consecutive/adjacent Lichess MultiPV rows keeping highest ``(depth, knodes)``."""
    best_by_fen: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
    order: deque[str] = deque()

    for row in rows:
        depth = int(row.get("depth") or 0)
        if depth < min_depth:
            continue
        fen = row.get("fen")
        if not isinstance(fen, str) or not fen:
            continue
        knodes = int(row.get("knodes") or 0)
        score = (depth, knodes)
        existing = best_by_fen.get(fen)
        if existing is None:
            best_by_fen[fen] = (score, row)
            order.append(fen)
            if len(order) > dedup_window:
                evict_fen = order.popleft()
                _, best_row = best_by_fen.pop(evict_fen)
                yield best_row
        elif score > existing[0]:
            best_by_fen[fen] = (score, row)

    for fen in order:
        _, best_row = best_by_fen.pop(fen)
        yield best_row


def write_kaggle_dataset_metadata(
    output_dir: str | Path,
    dataset_slug: str,
    title: str = "ChessFM v2 ChessPos64 Shards (156M Lichess Evals)",
) -> Path:
    """Write ``dataset-metadata.json`` required by ``kaggle datasets create/version``."""
    out_path = Path(output_dir) / "dataset-metadata.json"
    meta = {
        "title": title,
        "id": dataset_slug,
        "licenses": [{"name": "CC0-1.0"}],
    }
    out_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_path


def pack_rows_to_shards(
    rows: Iterable[dict[str, Any]],
    output_dir: str | Path,
    *,
    max_positions: int = 156_000_000,
    shard_size: int = 1_000_000,
    min_depth: int = 10,
    start_shard: int = 0,
    source_id: int = 0,
) -> dict[str, Any]:
    """Pack streamed Lichess rows into Gate-D2 verified ``ChessPos64`` binary shards."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    buf = np.zeros(shard_size, dtype=CHESSPOS64_DTYPE)
    buf_idx = 0
    shard_idx = start_shard
    total_written = 0
    total_skipped = 0
    manifests: list[dict[str, Any]] = []
    t0 = time.monotonic()

    for row in iter_deduped_best_rows(rows, min_depth=min_depth):
        if total_written >= max_positions:
            break
        ok = fast_encode_lichess_row(row, buf, buf_idx, source_id=source_id)
        if not ok:
            total_skipped += 1
            continue
        buf_idx += 1
        total_written += 1

        if buf_idx == shard_size:
            shard_path = out_root / f"shard_{shard_idx:03d}.bin"
            # write_shard_atomic validates Gate D2 once and raises ValueError on failure.
            manifest = write_shard_atomic(buf[:buf_idx], shard_path)
            manifest["valid"] = True
            manifests.append(manifest)
            elapsed = max(1e-6, time.monotonic() - t0)
            print(
                f"Committed {shard_path.name}: {buf_idx:,} rows "
                f"(valid=True, total={total_written:,}, "
                f"rate={total_written / elapsed:,.0f} pos/s)",
                flush=True,
            )
            shard_idx += 1
            buf_idx = 0

    if buf_idx > 0:
        shard_path = out_root / f"shard_{shard_idx:03d}.bin"
        manifest = write_shard_atomic(buf[:buf_idx], shard_path)
        manifest["valid"] = True
        manifests.append(manifest)
        elapsed = max(1e-6, time.monotonic() - t0)
        print(
            f"Committed {shard_path.name}: {buf_idx:,} rows "
            f"(valid=True, total={total_written:,}, "
            f"rate={total_written / elapsed:,.0f} pos/s)",
            flush=True,
        )

    elapsed_total = time.monotonic() - t0
    summary = {
        "output_dir": str(out_root),
        "num_shards": len(manifests),
        "total_positions": total_written,
        "total_skipped": total_skipped,
        "total_bytes": sum(int(m["byte_size"]) for m in manifests),
        "elapsed_seconds": round(elapsed_total, 2),
        "positions_per_second": round(total_written / max(1e-6, elapsed_total), 1),
        "all_valid": all(bool(m.get("valid", True)) for m in manifests),
    }
    (out_root / "pack_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


# ---------------------------------------------------------------------------
# Parallel Row-Group Parquet Packer (Fixes B2–B6)
# ---------------------------------------------------------------------------


def _select_deduped_indices(
    fens: list[Any],
    depths: list[Any],
    knodes_list: list[Any],
    dedup_window: int = 64,
) -> list[int]:
    """Columnar windowed FEN pre-dedup returning surviving row indices in order."""
    best_by_fen: dict[str, tuple[tuple[int, int], int]] = {}
    order: deque[str] = deque()
    kept: list[int] = []

    for i, fen in enumerate(fens):
        if not isinstance(fen, str) or not fen:
            continue
        depth = int(depths[i] or 0)
        knodes = int(knodes_list[i] or 0)
        score = (depth, knodes)
        existing = best_by_fen.get(fen)
        if existing is None:
            best_by_fen[fen] = (score, i)
            order.append(fen)
            if len(order) > dedup_window:
                evict_fen = order.popleft()
                _, best_idx = best_by_fen.pop(evict_fen)
                kept.append(best_idx)
        elif score > existing[0]:
            best_by_fen[fen] = (score, i)

    for fen in order:
        _, best_idx = best_by_fen.pop(fen)
        kept.append(best_idx)
    return kept


def encode_parquet_row_group(
    parquet_path: str,
    rg_idx: int,
    min_depth: int = 10,
    dedup_window: int = 64,
    source_id: int = 0,
) -> tuple[np.ndarray, int, str | None, str | None]:
    """Picklable worker: C++ depth filter + columnar pre-dedup + ChessPos64 encode for 1 row group."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    table = pf.read_row_group(rg_idx, columns=_PARQUET_COLS)
    if table.num_rows == 0:
        return np.zeros(0, dtype=CHESSPOS64_DTYPE), 0, None, None

    # C++ Arrow filter: depth >= min_depth (handles nulls safely)
    depth_mask = pc.fill_null(pc.greater_equal(table["depth"], min_depth), False)
    table = table.filter(depth_mask)
    if table.num_rows == 0:
        return np.zeros(0, dtype=CHESSPOS64_DTYPE), 0, None, None

    # Columnar pre-dedup on (fen, depth, knodes) BEFORE touching line/cp/mate
    fens = table["fen"].to_pylist()
    depths = table["depth"].to_pylist()
    knodes = table["knodes"].to_pylist()
    kept_indices = _select_deduped_indices(fens, depths, knodes, dedup_window=dedup_window)
    if not kept_indices:
        return np.zeros(0, dtype=CHESSPOS64_DTYPE), 0, None, None

    sub = table.take(kept_indices)
    sub_fens = sub["fen"].to_pylist()
    sub_lines = sub["line"].to_pylist()
    sub_depths = sub["depth"].to_pylist()
    sub_cps = sub["cp"].to_pylist()
    sub_mates = sub["mate"].to_pylist()

    n_kept = len(sub_fens)
    out = np.zeros(n_kept, dtype=CHESSPOS64_DTYPE)
    written = 0
    skipped = 0
    first_fen: str | None = None
    last_fen: str | None = None

    for fen, line, d_val, cp_val, mate_val in zip(
        sub_fens, sub_lines, sub_depths, sub_cps, sub_mates, strict=True
    ):
        ok = _encode_fields_to_chesspos64(
            fen=fen,
            line=line,
            depth_raw=d_val,
            cp_raw=cp_val,
            mate_raw=mate_val,
            out_arr=out,
            idx=written,
            source_id=source_id,
        )
        if ok:
            if first_fen is None:
                first_fen = fen
            last_fen = fen
            written += 1
        else:
            skipped += 1

    return np.ascontiguousarray(out[:written], dtype=CHESSPOS64_DTYPE), skipped, first_fen, last_fen


def _cleanup_downloaded_parquet(local_path: str, cache_dir: str | None) -> None:
    """Remove a downloaded Parquet file and its underlying HF cache blob if inside ``cache_dir``."""
    try:
        real_path = os.path.realpath(local_path)
        if os.path.lexists(local_path):
            os.unlink(local_path)
        if real_path != local_path and os.path.exists(real_path):
            if cache_dir is None:
                os.unlink(real_path)
            else:
                cache_real = os.path.realpath(cache_dir)
                if real_path.startswith(cache_real + os.sep):
                    os.unlink(real_path)
    except OSError:
        pass


def pack_val_shard_from_parquet(
    parquet_path: str | Path,
    val_dir: str | Path,
    *,
    val_positions: int = 100_000,
    min_depth: int = 10,
    source_id: int = 0,
) -> dict[str, Any]:
    """Pack a held-out, symmetry-deduplicated Gate D1/D2 validation shard ``val_shard.bin``."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from chessfm.chess_transformer.board_encoding import canonical_leakage_keys

    val_root = Path(val_dir)
    val_root.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(str(parquet_path))

    buf = np.zeros(val_positions, dtype=CHESSPOS64_DTYPE)
    written = 0
    skipped = 0
    seen_sym_keys: set[str] = set()

    for rg_idx in range(pf.num_row_groups):
        if written >= val_positions:
            break
        table = pf.read_row_group(rg_idx, columns=_PARQUET_COLS)
        if table.num_rows == 0:
            continue
        depth_mask = pc.fill_null(pc.greater_equal(table["depth"], min_depth), False)
        table = table.filter(depth_mask)
        if table.num_rows == 0:
            continue

        fens = table["fen"].to_pylist()
        depths = table["depth"].to_pylist()
        knodes = table["knodes"].to_pylist()
        kept_indices = _select_deduped_indices(fens, depths, knodes, dedup_window=64)
        if not kept_indices:
            continue
        sub = table.take(kept_indices)
        for fen, line, d_val, cp_val, mate_val in zip(
            sub["fen"].to_pylist(),
            sub["line"].to_pylist(),
            sub["depth"].to_pylist(),
            sub["cp"].to_pylist(),
            sub["mate"].to_pylist(),
            strict=True,
        ):
            if written >= val_positions:
                break
            try:
                keys = canonical_leakage_keys(fen)
            except ValueError:
                skipped += 1
                continue
            if any(k in seen_sym_keys for k in keys):
                continue
            ok = _encode_fields_to_chesspos64(
                fen=fen,
                line=line,
                depth_raw=d_val,
                cp_raw=cp_val,
                mate_raw=mate_val,
                out_arr=buf,
                idx=written,
                source_id=source_id,
            )
            if ok:
                seen_sym_keys.update(keys)
                written += 1
            else:
                skipped += 1

    if written == 0:
        raise ValueError(f"No valid validation positions found in {parquet_path}")
    val_path = val_root / "val_shard.bin"
    manifest = write_shard_atomic(buf[:written], val_path)
    manifest["valid"] = True
    manifest["val_path"] = str(val_path)
    manifest["total_skipped"] = skipped
    print(
        f"Committed held-out validation shard {val_path}: {written:,} rows (valid=True)", flush=True
    )
    return manifest


def pack_parquet_files_parallel(
    parquet_items: Sequence[str],
    output_dir: str | Path,
    *,
    max_positions: int = 156_000_000,
    shard_size: int = 1_000_000,
    min_depth: int = 10,
    start_shard: int = 0,
    source_id: int = 0,
    workers: int = 1,
    dedup_window: int = 64,
    uniform_per_file: bool = True,
    cleanup_parquet: bool = False,
    cache_dir: str | None = None,
    downloader: Callable[[str], str] | None = None,
    on_shard_commit: Callable[[int], None] | None = None,
    commit_every: int = 25,
) -> dict[str, Any]:
    """Pack Parquet files in parallel across row groups with optional background prefetch & cleanup.

    Args:
        parquet_items: Sequence of local Parquet paths (when ``downloader is None``) or
            remote keys resolved via ``downloader(item) -> local_path``.
        uniform_per_file: When True and ``len(parquet_items) > 1``, computes a uniform
            per-file quota ``ceil(remaining / files_left)`` with automatic remainder
            carry-over so all files contribute evenly and total hits ``max_positions``.
        cleanup_parquet: Delete downloaded Parquet file right after its row groups finish.
    """
    import pyarrow.parquet as pq

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)

    eff_workers = max(1, int(workers))
    buf = np.zeros(shard_size, dtype=CHESSPOS64_DTYPE)
    buf_idx = 0
    shard_idx = start_shard
    total_written = 0
    total_skipped = 0
    manifests: list[dict[str, Any]] = []
    t0 = time.monotonic()

    def _flush_shard() -> None:
        nonlocal buf_idx, shard_idx
        if buf_idx <= 0:
            return
        shard_path = out_root / f"shard_{shard_idx:03d}.bin"
        manifest = write_shard_atomic(buf[:buf_idx], shard_path)
        manifest["valid"] = True
        manifests.append(manifest)
        elapsed = max(1e-6, time.monotonic() - t0)
        print(
            f"Committed {shard_path.name}: {buf_idx:,} rows "
            f"(valid=True, total={total_written:,}, "
            f"rate={total_written / elapsed:,.0f} pos/s)",
            flush=True,
        )
        shard_idx += 1
        buf_idx = 0
        if on_shard_commit is not None and commit_every > 0 and len(manifests) % commit_every == 0:
            on_shard_commit(len(manifests))

    def _append_records(recs: np.ndarray, take_limit: int) -> int:
        nonlocal buf_idx, total_written
        n_avail = min(len(recs), take_limit)
        if n_avail <= 0:
            return 0
        offset = 0
        while offset < n_avail:
            space = shard_size - buf_idx
            chunk = min(space, n_avail - offset)
            buf[buf_idx : buf_idx + chunk] = recs[offset : offset + chunk]
            buf_idx += chunk
            offset += chunk
            total_written += chunk
            if buf_idx == shard_size:
                _flush_shard()
        return n_avail

    n_files = len(parquet_items)
    if n_files == 0:
        raise ValueError("parquet_items must be non-empty")

    proc_pool = (
        ProcessPoolExecutor(
            max_workers=eff_workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
        if eff_workers > 1
        else None
    )
    prefetch_pool = ThreadPoolExecutor(max_workers=1) if downloader is not None else None
    next_download_fut = None
    try:
        next_download_fut = (
            prefetch_pool.submit(downloader, parquet_items[0])
            if (prefetch_pool is not None and downloader is not None)
            else None
        )

        for f_idx, item in enumerate(parquet_items):
            if total_written >= max_positions:
                break

            if next_download_fut is not None:
                local_pq = next_download_fut.result()
                if f_idx + 1 < n_files and downloader is not None and prefetch_pool is not None:
                    next_download_fut = prefetch_pool.submit(downloader, parquet_items[f_idx + 1])
                else:
                    next_download_fut = None
            else:
                local_pq = item

            files_left = n_files - f_idx
            remaining_total = max_positions - total_written
            file_quota = (
                math.ceil(remaining_total / files_left)
                if (uniform_per_file and n_files > 1)
                else remaining_total
            )
            file_written = 0
            prev_last_fen: str | None = None

            try:
                num_rgs = pq.ParquetFile(local_pq).num_row_groups
                rg_cursor = 0
                batch_span = max(eff_workers, 1)

                while (
                    rg_cursor < num_rgs
                    and file_written < file_quota
                    and total_written < max_positions
                ):
                    rg_batch = list(range(rg_cursor, min(rg_cursor + batch_span, num_rgs)))
                    rg_cursor += len(rg_batch)

                    if proc_pool is not None:
                        futures = [
                            proc_pool.submit(
                                encode_parquet_row_group,
                                local_pq,
                                rg_i,
                                min_depth,
                                dedup_window,
                                source_id,
                            )
                            for rg_i in rg_batch
                        ]
                        rg_results = [f.result() for f in futures]
                    else:
                        rg_results = [
                            encode_parquet_row_group(
                                local_pq, rg_i, min_depth, dedup_window, source_id
                            )
                            for rg_i in rg_batch
                        ]

                    for recs, skipped, first_fen, last_fen in rg_results:
                        total_skipped += skipped
                        if len(recs) == 0:
                            continue
                        # Cross-row-group boundary dedup
                        if prev_last_fen is not None and first_fen == prev_last_fen:
                            recs = recs[1:]
                        if last_fen is not None:
                            prev_last_fen = last_fen
                        if len(recs) == 0:
                            continue
                        take_cap = min(file_quota - file_written, max_positions - total_written)
                        added = _append_records(recs, take_cap)
                        file_written += added
                        if file_written >= file_quota or total_written >= max_positions:
                            break
            finally:
                if cleanup_parquet:
                    _cleanup_downloaded_parquet(local_pq, cache_dir)
    finally:
        if next_download_fut is not None and not next_download_fut.cancel():
            try:
                leftover_pq = next_download_fut.result()
            except Exception:
                leftover_pq = None
            if cleanup_parquet and leftover_pq:
                _cleanup_downloaded_parquet(leftover_pq, cache_dir)
        if proc_pool is not None:
            proc_pool.shutdown(wait=True)
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=True)

    _flush_shard()
    if on_shard_commit is not None:
        on_shard_commit(len(manifests))

    elapsed_total = time.monotonic() - t0
    total_shards_all = len(manifests)
    total_positions_all = total_written
    total_bytes_all = sum(int(m["byte_size"]) for m in manifests)
    if start_shard > 0:
        all_manifest_paths = sorted(out_root.glob("shard_*.bin.manifest.json"))
        if len(all_manifest_paths) >= len(manifests):
            agg_positions = 0
            agg_bytes = 0
            for mp in all_manifest_paths:
                m_data = json.loads(mp.read_text(encoding="utf-8"))
                agg_positions += int(m_data["num_records"])
                agg_bytes += int(m_data["byte_size"])
            total_shards_all = len(all_manifest_paths)
            total_positions_all = agg_positions
            total_bytes_all = agg_bytes

    summary = {
        "output_dir": str(out_root),
        "num_shards": total_shards_all,
        "total_positions": total_positions_all,
        "run_shards": len(manifests),
        "run_positions": total_written,
        "total_skipped": total_skipped,
        "total_bytes": total_bytes_all,
        "elapsed_seconds": round(elapsed_total, 2),
        "positions_per_second": round(total_written / max(1e-6, elapsed_total), 1),
        "all_valid": all(bool(m.get("valid", True)) for m in manifests),
        "workers": eff_workers,
    }
    (out_root / "pack_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def upload_to_kaggle_dataset(
    output_dir: str | Path,
    dataset_slug: str,
    *,
    is_new: bool = True,
    message: str = "Upload verified ChessPos64 shards",
    dry_run: bool = False,
) -> list[str]:
    """Create or version a Kaggle Private Dataset containing the packed shards."""
    write_kaggle_dataset_metadata(output_dir, dataset_slug)
    if is_new:
        cmd = ["kaggle", "datasets", "create", "-p", str(output_dir), "--dir-mode", "zip"]
    else:
        cmd = [
            "kaggle",
            "datasets",
            "version",
            "-p",
            str(output_dir),
            "-m",
            message,
            "--dir-mode",
            "zip",
        ]
    print(f">>> {' '.join(cmd)}", flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True)
    return cmd


def iter_hf_parquet_rows(
    dataset_id: str,
    *,
    parquet_start: int = 0,
    parquet_end: int | None = None,
    batch_size: int = 65_536,
    cache_dir: str | None = None,
    cleanup_parquet: bool = False,
) -> Iterator[dict[str, Any]]:
    """Yield Lichess rows from HF Parquet files using ``pyarrow.parquet`` (zero GIL-teardown crash)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    all_files = sorted(
        f
        for f in HfApi().list_repo_files(dataset_id, repo_type="dataset")
        if f.endswith(".parquet")
    )
    selected = all_files[parquet_start:parquet_end]
    for rel_path in selected:
        local_pq = hf_hub_download(
            repo_id=dataset_id,
            filename=rel_path,
            repo_type="dataset",
            cache_dir=cache_dir,
        )
        try:
            pf = pq.ParquetFile(local_pq)
            for batch in pf.iter_batches(batch_size=batch_size, columns=_PARQUET_COLS):
                col_lists = [batch.column(i).to_pylist() for i in range(len(_PARQUET_COLS))]
                for fen, line, depth, knodes, cp, mate in zip(*col_lists, strict=True):
                    yield {
                        "fen": fen,
                        "line": line,
                        "depth": depth,
                        "knodes": knodes,
                        "cp": cp,
                        "mate": mate,
                    }
        finally:
            if cleanup_parquet:
                _cleanup_downloaded_parquet(local_pq, cache_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream Lichess evaluations -> verified ChessPos64 binary shards (+ Kaggle upload)."
    )
    parser.add_argument(
        "--dataset",
        default="Lichess/chess-position-evaluations",
        help="Hugging Face dataset ID (default: Lichess/chess-position-evaluations)",
    )
    parser.add_argument(
        "--local-parquets",
        nargs="+",
        default=None,
        help="Optional local Parquet files instead of downloading from Hugging Face",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Destination directory for shard_XXX.bin + Gate D2 manifests",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=156_000_000,
        help="Maximum deduplicated positions to pack (default: 156,000,000 = 9.984 GB)",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=1_000_000,
        help="Records per shard (default: 1,000,000 = 64 MB/shard)",
    )
    parser.add_argument(
        "--min-depth",
        type=int,
        default=10,
        help="Minimum Stockfish search depth to include (default: 10)",
    )
    parser.add_argument(
        "--parquet-start",
        type=int,
        default=0,
        help="First HF parquet shard index to download (default: 0)",
    )
    parser.add_argument(
        "--parquet-end",
        type=int,
        default=None,
        help="Exclusive end HF parquet shard index (default: None = all, or N-1 when --val-positions > 0)",
    )
    parser.add_argument(
        "--start-shard",
        type=int,
        default=0,
        help="Initial shard index for output filenames shard_XXX.bin (default: 0)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of ProcessPoolExecutor row-group workers (default: 1; use 14 on 16-core Modal CPU)",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional ephemeral cache directory for downloaded Parquet files (e.g. /tmp/pq_cache)",
    )
    parser.add_argument(
        "--cleanup-parquet",
        action="store_true",
        help="Delete each downloaded Parquet file immediately after packing its row groups",
    )
    parser.add_argument(
        "--uniform-per-file",
        action="store_true",
        help="Distribute quota uniformly across Parquet files with automatic remainder carry-over",
    )
    parser.add_argument(
        "--val-positions",
        type=int,
        default=0,
        help="Optional held-out validation shard size packed from the final Parquet file (e.g. 100000)",
    )
    parser.add_argument(
        "--val-dir",
        default="",
        help="Destination directory for held-out val_shard.bin when --val-positions > 0",
    )
    parser.add_argument(
        "--kaggle-dataset",
        default="",
        help="Optional Kaggle dataset slug (owner/slug) for dataset-metadata.json / upload",
    )
    parser.add_argument(
        "--upload-kaggle",
        action="store_true",
        help="Upload packed output directory to Kaggle Private Dataset after packing",
    )
    parser.add_argument(
        "--kaggle-version",
        action="store_true",
        help="Use `kaggle datasets version` instead of `create` when updating an existing dataset",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned actions without streaming or uploading",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.upload_kaggle and not args.kaggle_dataset:
        raise ValueError("--upload-kaggle requires --kaggle-dataset <owner>/<slug>")
    if args.val_positions > 0 and not args.val_dir:
        raise ValueError("--val-positions > 0 requires --val-dir <path>")
    if args.dry_run:
        est_gb = (args.max_positions * 64) / 1e9
        print(
            f"[DRY-RUN] Would pack up to {args.max_positions:,} positions "
            f"({est_gb:.3f} GB, shard_size={args.shard_size:,}, workers={args.workers}) "
            f"from {args.dataset} into {args.output_dir} "
            f"(val_positions={args.val_positions:,}, kaggle={args.kaggle_dataset or 'none'})",
            flush=True,
        )
        return {"dry_run": True, "est_gb": round(est_gb, 3)}

    val_manifest: dict[str, Any] | None = None
    if args.local_parquets:
        all_local = list(args.local_parquets)
        if args.val_positions > 0 and len(all_local) >= 2:
            train_files = all_local[:-1]
            val_pq = all_local[-1]
        else:
            train_files = all_local
            val_pq = all_local[-1] if args.val_positions > 0 else None

        val_shares_train = val_pq is not None and val_pq in train_files
        summary = pack_parquet_files_parallel(
            train_files,
            args.output_dir,
            max_positions=args.max_positions,
            shard_size=args.shard_size,
            min_depth=args.min_depth,
            start_shard=args.start_shard,
            workers=args.workers,
            uniform_per_file=args.uniform_per_file,
            cleanup_parquet=(args.cleanup_parquet and not val_shares_train),
            cache_dir=args.cache_dir,
            downloader=None,
        )
        if args.val_positions > 0 and val_pq is not None:
            try:
                val_manifest = pack_val_shard_from_parquet(
                    val_pq,
                    args.val_dir,
                    val_positions=args.val_positions,
                    min_depth=args.min_depth,
                )
            finally:
                if args.cleanup_parquet:
                    _cleanup_downloaded_parquet(val_pq, args.cache_dir)
    else:
        from huggingface_hub import HfApi, hf_hub_download

        all_files = sorted(
            f
            for f in HfApi().list_repo_files(args.dataset, repo_type="dataset")
            if f.endswith(".parquet")
        )
        val_rel_path: str | None = None
        if args.val_positions > 0 and len(all_files) >= 2:
            val_rel_path = all_files[-1]
            default_end = len(all_files) - 1
        else:
            default_end = len(all_files)

        end_idx = args.parquet_end if args.parquet_end is not None else default_end
        selected_files = all_files[args.parquet_start : end_idx]

        def _download_hf(rel_path: str) -> str:
            return hf_hub_download(
                repo_id=args.dataset,
                filename=rel_path,
                repo_type="dataset",
                cache_dir=args.cache_dir,
            )

        summary = pack_parquet_files_parallel(
            selected_files,
            args.output_dir,
            max_positions=args.max_positions,
            shard_size=args.shard_size,
            min_depth=args.min_depth,
            start_shard=args.start_shard,
            workers=args.workers,
            uniform_per_file=args.uniform_per_file,
            cleanup_parquet=args.cleanup_parquet,
            cache_dir=args.cache_dir,
            downloader=_download_hf,
        )
        if args.val_positions > 0 and val_rel_path is not None:
            local_val_pq = _download_hf(val_rel_path)
            try:
                val_manifest = pack_val_shard_from_parquet(
                    local_val_pq,
                    args.val_dir,
                    val_positions=args.val_positions,
                    min_depth=args.min_depth,
                )
            finally:
                if args.cleanup_parquet:
                    _cleanup_downloaded_parquet(local_val_pq, args.cache_dir)

    if val_manifest is not None:
        summary["val_manifest"] = val_manifest
    if args.kaggle_dataset:
        write_kaggle_dataset_metadata(args.output_dir, args.kaggle_dataset)
    if args.upload_kaggle:
        upload_to_kaggle_dataset(
            args.output_dir,
            args.kaggle_dataset,
            is_new=not args.kaggle_version,
        )
    return summary


if __name__ == "__main__":  # pragma: no cover
    main()
