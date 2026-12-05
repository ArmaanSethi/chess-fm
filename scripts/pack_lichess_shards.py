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
import subprocess
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from chessfm.chess_transformer.data import (
    CHESSPOS64_DTYPE,
    NO_EP_SQUARE,
    PAD_MOVE_IDX,
    UNLABELED_MLH,
    WDL_SCALE,
    validate_shard,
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


def fast_encode_lichess_row(
    row: dict[str, Any],
    out_arr: np.ndarray,
    idx: int,
    source_id: int = 0,
) -> bool:
    """Encode one Lichess evaluation row directly into ``out_arr[idx]`` without python-chess.

    Returns ``True`` if the row is valid and written, or ``False`` if malformed/skipped.
    """
    fen = row.get("fen")
    line = row.get("line")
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

    # Pack 64 square codes -> 32 nibble bytes
    nibbles = out_arr["board_nibbles"][idx]
    for i in range(32):
        nibbles[i] = (squares[2 * i] & 0x0F) | ((squares[2 * i + 1] & 0x0F) << 4)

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
    cp_clamped, w_u16, d_u16 = cp_and_mate_to_stm_eval_wdl(row.get("cp"), row.get("mate"), is_black)
    out_arr["wdl_wd"][idx, 0] = w_u16
    out_arr["wdl_wd"][idx, 1] = d_u16
    out_arr["cp_eval"][idx] = cp_clamped

    depth_raw = row.get("depth")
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


def iter_deduped_best_rows(
    rows: Iterable[dict[str, Any]],
    min_depth: int = 10,
    dedup_window: int = 16,
) -> Iterator[dict[str, Any]]:
    """Deduplicate consecutive/adjacent Lichess MultiPV rows keeping highest ``(depth, knodes)``."""
    best_by_fen: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
    order: list[str] = []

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
                evict_fen = order.pop(0)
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
            write_shard_atomic(buf[:buf_idx], shard_path)
            manifest = validate_shard(shard_path)
            manifests.append(manifest)
            elapsed = max(1e-6, time.monotonic() - t0)
            print(
                f"Committed {shard_path.name}: {buf_idx:,} rows "
                f"(valid={manifest['valid']}, total={total_written:,}, "
                f"rate={total_written / elapsed:,.0f} pos/s)",
                flush=True,
            )
            shard_idx += 1
            buf_idx = 0

    if buf_idx > 0:
        shard_path = out_root / f"shard_{shard_idx:03d}.bin"
        write_shard_atomic(buf[:buf_idx], shard_path)
        manifest = validate_shard(shard_path)
        manifests.append(manifest)
        elapsed = max(1e-6, time.monotonic() - t0)
        print(
            f"Committed {shard_path.name}: {buf_idx:,} rows "
            f"(valid={manifest['valid']}, total={total_written:,}, "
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
        "all_valid": all(bool(m.get("valid", False)) for m in manifests),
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
    cols = ["fen", "line", "depth", "knodes", "cp", "mate"]
    for rel_path in selected:
        local_pq = hf_hub_download(
            repo_id=dataset_id,
            filename=rel_path,
            repo_type="dataset",
            cache_dir=cache_dir,
        )
        pf = pq.ParquetFile(local_pq)
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
            col_lists = [batch.column(i).to_pylist() for i in range(len(cols))]
            for fen, line, depth, knodes, cp, mate in zip(*col_lists, strict=True):
                yield {
                    "fen": fen,
                    "line": line,
                    "depth": depth,
                    "knodes": knodes,
                    "cp": cp,
                    "mate": mate,
                }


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
        help="Exclusive end HF parquet shard index (default: None = all)",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional Hugging Face cache directory for downloaded Parquet files",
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
    if args.dry_run:
        est_gb = (args.max_positions * 64) / 1e9
        print(
            f"[DRY-RUN] Would pack up to {args.max_positions:,} positions "
            f"({est_gb:.3f} GB, shard_size={args.shard_size:,}) from {args.dataset} "
            f"into {args.output_dir} (kaggle={args.kaggle_dataset or 'none'})",
            flush=True,
        )
        return {"dry_run": True, "est_gb": round(est_gb, 3)}

    rows = iter_hf_parquet_rows(
        args.dataset,
        parquet_start=args.parquet_start,
        parquet_end=args.parquet_end,
        cache_dir=args.cache_dir,
    )
    summary = pack_rows_to_shards(
        rows,
        args.output_dir,
        max_positions=args.max_positions,
        shard_size=args.shard_size,
        min_depth=args.min_depth,
    )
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
