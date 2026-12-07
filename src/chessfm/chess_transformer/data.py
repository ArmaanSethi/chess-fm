"""ChessPos64 binary dataset format, atomic shards, R2 streaming, and PyTorch Dataset.

Implements the exact 64-byte cache-line-aligned ``ChessPos64`` record layout
(Spec 6.1), Gate D2 shard integrity validation & atomic commit protocol,
zero-disk HTTP Range streaming via ``R2RangeRingBuffer`` (for Kaggle TPU /
constrained-disk environments), and zero-copy ``np.memmap`` PyTorch Dataset.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import chess
import numpy as np

if TYPE_CHECKING:
    import torch
    from torch.utils.data import Dataset as _TorchDataset
else:
    try:
        import torch
        from torch.utils.data import Dataset as _TorchDataset
    except ModuleNotFoundError:  # pragma: no cover - lightweight CPU/JAX environments without torch
        torch = None  # type: ignore[assignment]
        _TorchDataset = object

from chessfm.coach.classifier import _LICHESS_CP_COEFF

# ---------------------------------------------------------------------------
# Exact 64-byte ChessPos64 binary record layout (Spec 6.1)
# ---------------------------------------------------------------------------

CHESSPOS64_SIZE = 64
VOCAB_SIZE = 1968
PAD_MOVE_IDX = 65535
NO_EP_SQUARE = 255
UNLABELED_MLH = 255
WDL_SCALE = 65535
NUM_SQUARES = 64
NUM_PLANES = 112

CHESSPOS64_DTYPE = np.dtype(
    [
        ("board_nibbles", "<u1", (32,)),  # offset  0, size 32
        ("meta_flags", "<u1"),  # offset 32, size  1
        ("ep_square", "<u1"),  # offset 33, size  1
        ("rule50", "<u1"),  # offset 34, size  1
        ("mlh_plies", "<u1"),  # offset 35, size  1
        ("target_move", "<u2"),  # offset 36, size  2
        ("pv_moves", "<u2", (4,)),  # offset 38, size  8
        ("wdl_wd", "<u2", (2,)),  # offset 46, size  4
        ("cp_eval", "<i2"),  # offset 50, size  2
        ("depth_and_src", "<u1", (2,)),  # offset 52, size  2
        ("soft_top2_moves", "<u2", (2,)),  # offset 54, size  4
        ("soft_probs_u8", "<u1", (3,)),  # offset 58, size  3
        ("game_hash_3b", "<u1", (3,)),  # offset 61, size  3
    ],
    align=False,
)

if CHESSPOS64_DTYPE.itemsize != CHESSPOS64_SIZE:  # pragma: no cover - static invariant
    raise RuntimeError(f"CHESSPOS64_DTYPE must be 64 bytes, got {CHESSPOS64_DTYPE.itemsize}")

# Piece type mapping in chess.PieceType: PAWN=1, KNIGHT=2, BISHOP=3, ROOK=4, QUEEN=5, KING=6
# Nibble encoding: 0=empty, 1..6=own P..K, 7..12=opp P..K
_OWN_PIECE_OFFSET = 0
_OPP_PIECE_OFFSET = 6


def _get_move_vocab() -> tuple[dict[str, int], tuple[str, ...], Callable[[str], str]]:
    """Lazily import canonical move vocabulary from ``move_vocab``."""
    from chessfm.chess_transformer.move_vocab import IDX_TO_MOVE, MOVE_TO_IDX, flip_move_uci

    return MOVE_TO_IDX, IDX_TO_MOVE, flip_move_uci


def _flip_square_vertical(sq: int) -> int:
    """Mirror square vertically (rank r -> 7 - r, preserving file a..h)."""
    return sq ^ 56


def _pack_nibbles(squares: np.ndarray) -> np.ndarray:
    """Pack 64 square codes (0..12) into 32 uint8 bytes (low=even, high=odd)."""
    sq = np.asarray(squares, dtype=np.uint8)
    low = sq[0::2] & 0x0F
    high = (sq[1::2] & 0x0F) << 4
    return (low | high).astype(np.uint8)


def _unpack_nibbles_np(board_nibbles: np.ndarray) -> np.ndarray:
    """Unpack ``(..., 32)`` uint8 nibbles into ``(..., 64)`` uint8 square codes."""
    arr = np.asarray(board_nibbles, dtype=np.uint8)
    out = np.empty((*arr.shape[:-1], 64), dtype=np.uint8)
    out[..., 0::2] = arr & 0x0F
    out[..., 1::2] = (arr >> 4) & 0x0F
    return out


def _encode_uci_to_idx(
    uci: str,
    is_black_turn: bool,
    move_to_idx: dict[str, int],
    flip_fn: Callable[[str], str],
) -> int:
    """Flip a UCI move to STM POV if needed and map to its 0..1967 index."""
    canonical_uci = flip_fn(uci) if is_black_turn else uci
    if canonical_uci not in move_to_idx:
        raise ValueError(f"Unknown UCI move {uci!r} (canonical {canonical_uci!r})")
    return move_to_idx[canonical_uci]


def encode_position_to_chesspos64(
    fen: str,
    target_move_uci: str,
    cp_eval: int = 0,
    wdl: tuple[float, float, float] = (0.34, 0.33, 0.33),
    mlh_plies: int = UNLABELED_MLH,
    pv_moves: Sequence[str] = (),
    depth: int = 20,
    source_id: int = 0,
    soft_top2: Sequence[str] = (),
    soft_probs: tuple[int, int, int] = (255, 0, 0),
    repetition: int = 0,
    cp_from_white: bool = True,
) -> np.ndarray:
    """Encode a chess position and labels into a length-1 ``CHESSPOS64_DTYPE`` array.

    Vertically flips board squares, castling rights, en-passant square, and UCI moves
    to side-to-move (STM) POV when Black is to move. When ``cp_from_white=True`` and
    Black is to move, ``cp_eval`` is negated into STM POV.
    """
    move_to_idx, _, flip_fn = _get_move_vocab()
    board = chess.Board(fen)
    is_black = board.turn == chess.BLACK

    # 1. Board nibbles (64 squares, vertically flipped to STM POV)
    squares = np.zeros(NUM_SQUARES, dtype=np.uint8)
    for sq, piece in board.piece_map().items():
        dst_sq = _flip_square_vertical(sq) if is_black else sq
        offset = _OWN_PIECE_OFFSET if piece.color == board.turn else _OPP_PIECE_OFFSET
        squares[dst_sq] = offset + piece.piece_type  # 1..6 own, 7..12 opp

    # 2. Meta flags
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

    rep_clamped = min(max(int(repetition), 0), 2)
    has_soft = bool(len(soft_top2) > 0 or soft_probs[1] > 0 or soft_probs[2] > 0)
    meta_flags = (
        (int(own_k) << 0)
        | (int(own_q) << 1)
        | (int(opp_k) << 2)
        | (int(opp_q) << 3)
        | (int(is_black) << 4)
        | (rep_clamped << 5)
        | (int(has_soft) << 7)
    )

    # 3. En-passant, rule50, MLH
    if board.ep_square is not None:
        ep_sq = _flip_square_vertical(board.ep_square) if is_black else board.ep_square
    else:
        ep_sq = NO_EP_SQUARE
    rule50 = min(max(int(board.halfmove_clock), 0), 150)
    mlh_val = UNLABELED_MLH if (mlh_plies < 0 or mlh_plies >= UNLABELED_MLH) else int(mlh_plies)

    # 4. Target move (verify legal in the given position)
    parsed_move = chess.Move.from_uci(target_move_uci)
    if parsed_move not in board.legal_moves:
        raise ValueError(f"Illegal target_move_uci {target_move_uci!r} for FEN {fen!r}")
    target_idx = _encode_uci_to_idx(target_move_uci, is_black, move_to_idx, flip_fn)

    # 5. PV continuation moves (stored in root STM POV; 65535 = pad)
    pv_arr = np.full(4, PAD_MOVE_IDX, dtype=np.uint16)
    for i, mv in enumerate(pv_moves[:4]):
        if mv:
            pv_arr[i] = _encode_uci_to_idx(mv, is_black, move_to_idx, flip_fn)

    # 6. WDL quantized to uint16 [0, 65535] guaranteeing W + D <= 65535
    w_prob, d_prob, l_prob = float(wdl[0]), float(wdl[1]), float(wdl[2])
    total_wdl = w_prob + d_prob + l_prob
    if total_wdl <= 0.0:
        raise ValueError(f"WDL probabilities must sum to a positive value, got {wdl}")
    w_norm = max(0.0, w_prob / total_wdl)
    d_norm = max(0.0, d_prob / total_wdl)
    w_u16 = min(WDL_SCALE, int(round(w_norm * WDL_SCALE)))
    d_u16 = min(WDL_SCALE - w_u16, int(round(d_norm * WDL_SCALE)))

    # 7. Centipawn eval in STM POV
    cp_stm = -int(cp_eval) if (cp_from_white and is_black) else int(cp_eval)
    cp_clamped = max(-32767, min(32767, cp_stm))

    # 8. Depth, source, soft labels, and 24-bit position hash
    depth_u8 = min(max(int(depth), 0), 255)
    src_u8 = min(max(int(source_id), 0), 255)

    soft_moves_arr = np.full(2, PAD_MOVE_IDX, dtype=np.uint16)
    for i, mv in enumerate(soft_top2[:2]):
        if mv:
            soft_moves_arr[i] = _encode_uci_to_idx(mv, is_black, move_to_idx, flip_fn)

    sp = [min(max(int(v), 0), 255) for v in soft_probs[:3]]
    while len(sp) < 3:
        sp.append(0)
    soft_probs_arr = np.asarray(sp, dtype=np.uint8)

    digest = hashlib.sha256(board.epd().encode("utf-8")).digest()
    hash_3b = np.frombuffer(digest[:3], dtype=np.uint8)

    rec = np.zeros(1, dtype=CHESSPOS64_DTYPE)
    rec["board_nibbles"][0] = _pack_nibbles(squares)
    rec["meta_flags"][0] = meta_flags
    rec["ep_square"][0] = ep_sq
    rec["rule50"][0] = rule50
    rec["mlh_plies"][0] = mlh_val
    rec["target_move"][0] = target_idx
    rec["pv_moves"][0] = pv_arr
    rec["wdl_wd"][0] = (w_u16, d_u16)
    rec["cp_eval"][0] = cp_clamped
    rec["depth_and_src"][0] = (depth_u8, src_u8)
    rec["soft_top2_moves"][0] = soft_moves_arr
    rec["soft_probs_u8"][0] = soft_probs_arr
    rec["game_hash_3b"][0] = hash_3b
    return rec


def decode_chesspos64_record(record: np.ndarray | np.void) -> dict[str, Any]:
    """Decode a single ``CHESSPOS64_DTYPE`` record (scalar or length-1 array) into a dict."""
    _, idx_to_move, _ = _get_move_vocab()
    row = record[0] if isinstance(record, np.ndarray) else record

    squares = _unpack_nibbles_np(row["board_nibbles"])
    meta = int(row["meta_flags"])
    castling_rights = (
        bool(meta & (1 << 0)),
        bool(meta & (1 << 1)),
        bool(meta & (1 << 2)),
        bool(meta & (1 << 3)),
    )
    orig_side_to_move = int((meta >> 4) & 1)
    repetition = int((meta >> 5) & 0x3)
    has_soft_labels = bool((meta >> 7) & 1)

    ep_raw = int(row["ep_square"])
    ep_square = None if ep_raw == NO_EP_SQUARE else ep_raw

    mlh_raw = int(row["mlh_plies"])
    mlh_plies = None if mlh_raw == UNLABELED_MLH else mlh_raw

    target_idx = int(row["target_move"])
    target_uci = idx_to_move[target_idx] if 0 <= target_idx < len(idx_to_move) else ""

    pv_indices = [int(v) for v in row["pv_moves"] if int(v) != PAD_MOVE_IDX]
    pv_ucis = [idx_to_move[i] for i in pv_indices if 0 <= i < len(idx_to_move)]

    w_u16 = int(row["wdl_wd"][0])
    d_u16 = int(row["wdl_wd"][1])
    l_u16 = WDL_SCALE - w_u16 - d_u16
    wdl = (w_u16 / WDL_SCALE, d_u16 / WDL_SCALE, l_u16 / WDL_SCALE)

    soft_top2_indices = [int(v) for v in row["soft_top2_moves"] if int(v) != PAD_MOVE_IDX]
    soft_probs_raw = tuple(int(v) for v in row["soft_probs_u8"])
    soft_probs_norm = tuple(v / 255.0 for v in soft_probs_raw)

    return {
        "board_squares": squares,
        "castling_rights": castling_rights,
        "orig_side_to_move": orig_side_to_move,
        "repetition": repetition,
        "has_soft_labels": has_soft_labels,
        "ep_square": ep_square,
        "rule50": int(row["rule50"]),
        "mlh_plies": mlh_plies,
        "target_move": target_idx,
        "target_move_uci": target_uci,
        "pv_moves": pv_indices,
        "pv_moves_uci": pv_ucis,
        "wdl": wdl,
        "cp_eval": int(row["cp_eval"]),
        "depth": int(row["depth_and_src"][0]),
        "source_id": int(row["depth_and_src"][1]),
        "soft_top2_moves": soft_top2_indices,
        "soft_probs_u8": soft_probs_raw,
        "soft_probs": soft_probs_norm,
        "game_hash_hex": bytes(row["game_hash_3b"]).hex(),
    }


# ---------------------------------------------------------------------------
# Gate D2 Shard Validation & Atomic Write Protocol
# ---------------------------------------------------------------------------


def validate_shard(path: str | Path) -> dict[str, Any]:
    """Validate a ``ChessPos64`` binary shard against Gate D2 integrity invariants.

    Checks:
    1. Exact 64-byte multiple and non-empty file.
    2. Zero all-zero boards.
    3. Exact 1 own King (code 6) and 1 opponent King (code 12) per board.
    4. Zero pawns (codes 1 or 7) on rank 1 (squares 0..7) or rank 8 (squares 56..63).
    5. All ``target_move`` indices strictly ``< 1968``.
    6. All non-padding ``pv_moves`` strictly ``< 1968``.
    7. ``W + D <= 65535`` so ``W + D + L == 1.0`` exactly.
    8. Computes SHA-256 checksum and summary distribution statistics.
    """
    shard_path = Path(path)
    errors: list[str] = []

    if not shard_path.exists():
        return {"valid": False, "path": str(shard_path), "errors": ["Shard file does not exist"]}

    byte_size = shard_path.stat().st_size
    if byte_size == 0:
        return {
            "valid": False,
            "path": str(shard_path),
            "byte_size": 0,
            "num_records": 0,
            "errors": ["Shard file is empty"],
        }
    if byte_size % CHESSPOS64_SIZE != 0:
        return {
            "valid": False,
            "path": str(shard_path),
            "byte_size": byte_size,
            "num_records": 0,
            "errors": [f"Shard size {byte_size} is not a multiple of {CHESSPOS64_SIZE} bytes"],
        }

    # Streaming SHA-256
    hasher = hashlib.sha256()
    with shard_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hasher.update(chunk)
    sha256 = hasher.hexdigest()

    records = np.memmap(shard_path, dtype=CHESSPOS64_DTYPE, mode="r")
    num_records = int(records.shape[0])

    squares = _unpack_nibbles_np(records["board_nibbles"])  # (N, 64)
    zero_boards = int(np.sum(np.all(squares == 0, axis=1)))
    if zero_boards > 0:
        errors.append(f"Found {zero_boards} all-zero boards")

    own_kings = np.sum(squares == 6, axis=1)
    opp_kings = np.sum(squares == 12, axis=1)
    invalid_king_boards = int(np.sum((own_kings != 1) | (opp_kings != 1)))
    if invalid_king_boards > 0:
        errors.append(f"Found {invalid_king_boards} boards without exact 1 WK + 1 BK")

    rank1 = squares[:, 0:8]
    rank8 = squares[:, 56:64]
    rank18_pawns = np.any((rank1 == 1) | (rank1 == 7), axis=1) | np.any(
        (rank8 == 1) | (rank8 == 7), axis=1
    )
    rank18_pawn_boards = int(np.sum(rank18_pawns))
    if rank18_pawn_boards > 0:
        errors.append(f"Found {rank18_pawn_boards} boards with pawns on rank 1 or rank 8")

    target_moves = records["target_move"]
    invalid_target_moves = int(np.sum(target_moves >= VOCAB_SIZE))
    if invalid_target_moves > 0:
        errors.append(f"Found {invalid_target_moves} target_move indices >= {VOCAB_SIZE}")

    pv_moves = records["pv_moves"]
    invalid_pv_moves = int(np.sum((pv_moves != PAD_MOVE_IDX) & (pv_moves >= VOCAB_SIZE)))
    if invalid_pv_moves > 0:
        errors.append(f"Found {invalid_pv_moves} non-pad pv_moves >= {VOCAB_SIZE}")

    wdl_sum = records["wdl_wd"][:, 0].astype(np.uint32) + records["wdl_wd"][:, 1].astype(np.uint32)
    invalid_wdl = int(np.sum(wdl_sum > WDL_SCALE))
    if invalid_wdl > 0:
        errors.append(f"Found {invalid_wdl} records with W + D > {WDL_SCALE}")

    cp_vals = records["cp_eval"].astype(np.float64)
    depth_vals = records["depth_and_src"][:, 0].astype(np.float64)

    return {
        "valid": len(errors) == 0,
        "path": str(shard_path),
        "byte_size": byte_size,
        "num_records": num_records,
        "sha256": sha256,
        "zero_boards": zero_boards,
        "invalid_king_boards": invalid_king_boards,
        "rank18_pawn_boards": rank18_pawn_boards,
        "invalid_target_moves": invalid_target_moves,
        "invalid_pv_moves": invalid_pv_moves,
        "invalid_wdl": invalid_wdl,
        "stats": {
            "mean_cp": float(np.mean(cp_vals)),
            "std_cp": float(np.std(cp_vals)),
            "mean_depth": float(np.mean(depth_vals)),
        },
        "errors": errors,
    }


def write_shard_atomic(records: np.ndarray, path: str | Path) -> dict[str, Any]:
    """Atomically write, validate (Gate D2), manifest, and commit a ``ChessPos64`` shard.

    Writes to ``<path>.tmp``, validates all Gate D2 invariants, writes
    ``<path>.manifest.json``, and atomically replaces ``<path>`` via ``os.replace``.
    """
    arr = np.ascontiguousarray(records, dtype=CHESSPOS64_DTYPE)
    if arr.ndim != 1 or arr.shape[0] == 0:
        raise ValueError("records must be a non-empty 1D CHESSPOS64_DTYPE array")

    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{target_path}.tmp")
    manifest_path = Path(f"{target_path}.manifest.json")

    with tmp_path.open("wb") as fh:
        fh.write(arr.tobytes())
        fh.flush()
        os.fsync(fh.fileno())

    report = validate_shard(tmp_path)
    if not report["valid"]:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"Gate D2 shard validation failed: {'; '.join(report['errors'])}")

    manifest = {
        "format": "ChessPos64",
        "record_bytes": CHESSPOS64_SIZE,
        "shard_file": target_path.name,
        "num_records": report["num_records"],
        "byte_size": report["byte_size"],
        "sha256": report["sha256"],
        "stats": report["stats"],
    }
    tmp_manifest = Path(f"{manifest_path}.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    os.replace(tmp_path, target_path)
    return manifest


# ---------------------------------------------------------------------------
# Zero-Disk HTTP Range Streaming Ring Buffer (R2 / S3 / GCS)
# ---------------------------------------------------------------------------


def _default_http_range_fetcher(url: str, start: int, end: int) -> bytes:
    """Fetch inclusive HTTP byte range ``[start, end]`` via stdlib urllib."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


class R2RangeRingBuffer:
    """Bounded host-RAM ring buffer streaming ``ChessPos64`` shards via HTTP Range requests.

    Writes **0 bytes** to local disk (ideal for Kaggle TPU v5e-8's 20 GB disk cap)
    and supports block-granularity shuffling plus an injectable ``range_fetcher`` for
    deterministic offline unit testing.
    """

    def __init__(
        self,
        shard_urls: Sequence[str],
        shard_sizes: Sequence[int],
        buffer_records: int = 65536,
        block_bytes: int = 65536,
        range_fetcher: Callable[[str, int, int], bytes] | None = None,
        seed: int = 42,
    ) -> None:
        if len(shard_urls) == 0 or len(shard_urls) != len(shard_sizes):
            raise ValueError("shard_urls and shard_sizes must be non-empty and equal length")
        if buffer_records <= 0:
            raise ValueError("buffer_records must be positive")
        if block_bytes <= 0 or block_bytes % CHESSPOS64_SIZE != 0:
            raise ValueError(f"block_bytes must be a positive multiple of {CHESSPOS64_SIZE}")
        for size in shard_sizes:
            if size <= 0 or size % CHESSPOS64_SIZE != 0:
                raise ValueError(
                    f"Each shard size must be a positive multiple of {CHESSPOS64_SIZE}"
                )

        self.shard_urls = tuple(shard_urls)
        self.shard_sizes = tuple(int(s) for s in shard_sizes)
        self.buffer_records = int(buffer_records)
        self.block_bytes = int(block_bytes)
        self.block_records = self.block_bytes // CHESSPOS64_SIZE
        self._fetcher = range_fetcher or _default_http_range_fetcher
        self._rng = np.random.default_rng(seed)

        self._buffer = np.zeros(self.buffer_records, dtype=CHESSPOS64_DTYPE)
        self._write_pos = 0
        self._valid_records = 0
        self._bytes_fetched = 0
        self._blocks_fetched = 0

        # Precompute block descriptors (shard_idx, start_byte, end_byte_inclusive)
        self._blocks: list[tuple[int, int, int]] = []
        for s_idx, total_bytes in enumerate(self.shard_sizes):
            offset = 0
            while offset < total_bytes:
                end_exclusive = min(offset + self.block_bytes, total_bytes)
                self._blocks.append((s_idx, offset, end_exclusive - 1))
                offset = end_exclusive

        self._block_order = self._rng.permutation(len(self._blocks))
        self._block_cursor = 0

    @property
    def capacity_bytes(self) -> int:
        return self.buffer_records * CHESSPOS64_SIZE

    @property
    def records_loaded(self) -> int:
        return self._valid_records

    @property
    def bytes_fetched(self) -> int:
        return self._bytes_fetched

    @property
    def disk_bytes_written(self) -> int:
        return 0

    def _next_block_descriptor(self) -> tuple[int, int, int]:
        if self._block_cursor >= len(self._block_order):
            self._block_order = self._rng.permutation(len(self._blocks))
            self._block_cursor = 0
        desc = self._blocks[int(self._block_order[self._block_cursor])]
        self._block_cursor += 1
        return desc

    def fill_next_block(self) -> int:
        """Fetch one block via HTTP Range and write it into the ring buffer with wrap-around."""
        shard_idx, start_b, end_b = self._next_block_descriptor()
        expected_bytes = end_b - start_b + 1
        raw = self._fetcher(self.shard_urls[shard_idx], start_b, end_b)
        if len(raw) != expected_bytes:
            raise OSError(
                f"Range fetch for {self.shard_urls[shard_idx]} [{start_b}-{end_b}] "
                f"returned {len(raw)} bytes, expected {expected_bytes}"
            )
        if len(raw) % CHESSPOS64_SIZE != 0:
            raise ValueError(f"Fetched block size {len(raw)} is not a multiple of 64 bytes")

        recs = np.frombuffer(raw, dtype=CHESSPOS64_DTYPE)
        n = recs.shape[0]
        self._bytes_fetched += len(raw)
        self._blocks_fetched += 1

        # Write into ring buffer, wrapping cleanly at buffer_records boundary
        written = 0
        while written < n:
            space = self.buffer_records - self._write_pos
            chunk = min(space, n - written)
            self._buffer[self._write_pos : self._write_pos + chunk] = recs[
                written : written + chunk
            ]
            self._write_pos = (self._write_pos + chunk) % self.buffer_records
            written += chunk

        self._valid_records = min(self.buffer_records, self._valid_records + n)
        return n

    def prefill(self, num_blocks: int | None = None) -> int:
        """Prefill the ring buffer up to capacity or ``num_blocks`` blocks."""
        if num_blocks is None:
            needed = max(1, (self.buffer_records + self.block_records - 1) // self.block_records)
        else:
            needed = max(1, int(num_blocks))
        total = 0
        for _ in range(needed):
            total += self.fill_next_block()
        return total

    def sample_batch(self, batch_size: int, refresh_blocks: int = 0) -> np.ndarray:
        """Sample ``batch_size`` records from the ring buffer, optionally refreshing blocks."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self._valid_records == 0:
            self.prefill(num_blocks=1)
        for _ in range(refresh_blocks):
            self.fill_next_block()

        indices = self._rng.integers(0, self._valid_records, size=batch_size)
        return np.ascontiguousarray(self._buffer[indices], dtype=CHESSPOS64_DTYPE)

    def iter_batches(
        self,
        batch_size: int,
        num_batches: int,
        refresh_every: int = 4,
    ) -> Iterator[np.ndarray]:
        """Yield ``num_batches`` batches while streaming fresh blocks into the ring buffer."""
        if self._valid_records == 0:
            self.prefill()
        for step in range(num_batches):
            if refresh_every > 0 and step > 0 and step % refresh_every == 0:
                self.fill_next_block()
            yield self.sample_batch(batch_size)


# ---------------------------------------------------------------------------
# Vectorized Unpacking & PyTorch Dataset
# ---------------------------------------------------------------------------


def _unpack_to_planes_tensor(
    board_nibbles: torch.Tensor,
    meta_flags: torch.Tensor,
    ep_square: torch.Tensor,
    rule50: torch.Tensor,
) -> torch.Tensor:
    """Unpack batched ``ChessPos64`` fields into ``(B, 64, 112)`` float32 Mode-0 planes.

    Delegates to ``chessfm.chess_transformer.board_encoding.unpack_chesspos64_to_planes``
    when available, with an exact Spec-3 fallback so ``data.py`` stays self-contained.
    """
    try:
        from chessfm.chess_transformer.board_encoding import unpack_chesspos64_to_planes

        return unpack_chesspos64_to_planes(board_nibbles, meta_flags, ep_square, rule50)
    except ImportError:
        pass

    bsz = board_nibbles.shape[0]
    device = board_nibbles.device
    planes = torch.zeros((bsz, NUM_SQUARES, NUM_PLANES), dtype=torch.float32, device=device)

    squares = torch.empty((bsz, NUM_SQUARES), dtype=torch.long, device=device)
    squares[:, 0::2] = (board_nibbles & 0x0F).to(torch.long)
    squares[:, 1::2] = ((board_nibbles >> 4) & 0x0F).to(torch.long)

    # Channels 0..11: own P..K (codes 1..6) and opp P..K (codes 7..12)
    for piece_code in range(1, 13):
        planes[:, :, piece_code - 1] = (squares == piece_code).to(torch.float32)

    # Channel 12: En-passant target square
    valid_ep = ep_square < NUM_SQUARES
    if torch.any(valid_ep):
        b_idx = torch.nonzero(valid_ep, as_tuple=False).squeeze(-1)
        ep_idx = ep_square[b_idx].to(torch.long)
        planes[b_idx, ep_idx, 12] = 1.0

    # Channels 13..96: Mode 0 copies current ply 0..11 across 7 history slots
    curr_pieces = planes[:, :, 0:12]
    for h_slot in range(7):
        start_c = 13 + h_slot * 12
        planes[:, :, start_c : start_c + 12] = curr_pieces

    # Channels 97..104: repetition planes remain 0.0 in Mode 0
    # Channels 105..108: 4 castling rights (own_K, own_Q, opp_K, opp_Q)
    meta_i = meta_flags.to(torch.long)
    for bit in range(4):
        flag = ((meta_i >> bit) & 1).to(torch.float32).view(bsz, 1)
        planes[:, :, 105 + bit] = flag

    # Channel 109: original_side_to_move
    planes[:, :, 109] = ((meta_i >> 4) & 1).to(torch.float32).view(bsz, 1)
    # Channel 110: normalized rule50
    planes[:, :, 110] = (rule50.to(torch.float32).clamp(0.0, 100.0) / 100.0).view(bsz, 1)
    # Channel 111: history_valid_mask = 0.0 for Mode 0
    return planes


def _cp_to_win_prob_01_np(cp: np.ndarray) -> np.ndarray:
    """Vectorized NumPy conversion of centipawns to win probability in ``[0.0, 1.0]``."""
    cp_f64 = np.asarray(cp, dtype=np.float64)
    exponent = np.clip(-_LICHESS_CP_COEFF * cp_f64, -500.0, 500.0)
    prob = 0.5 + 0.5 * (2.0 / (1.0 + np.exp(exponent)) - 1.0)
    prob = np.where(cp_f64 > 30000.0, 1.0, prob)
    prob = np.where(cp_f64 < -30000.0, 0.0, prob)
    return np.clip(prob, 0.0, 1.0).astype(np.float32)


def unpack_chesspos64_to_planes_branchless(
    board_nibbles: torch.Tensor,
    meta_flags: torch.Tensor,
    ep_square: torch.Tensor,
    rule50: torch.Tensor,
) -> torch.Tensor:
    """Branchless, GPU-sync-free unpack of ``ChessPos64`` fields to ``(B, 64, 112)`` float32 planes."""
    if board_nibbles.ndim != 2 or board_nibbles.shape[1] != 32:
        raise ValueError(f"Expected board_nibbles shape (B, 32), got {tuple(board_nibbles.shape)}")

    bsz = board_nibbles.shape[0]
    device = board_nibbles.device

    raw = board_nibbles.to(torch.long)
    squares = torch.stack((raw & 0x0F, (raw >> 4) & 0x0F), dim=-1).reshape(bsz, NUM_SQUARES)
    planes = torch.zeros((bsz, NUM_SQUARES, NUM_PLANES), dtype=torch.float32, device=device)

    piece_codes = torch.arange(1, 13, device=device, dtype=torch.long).view(1, 1, 12)
    cur_pieces = (squares.unsqueeze(-1) == piece_codes).to(torch.float32)
    planes[:, :, 0:12] = cur_pieces

    # Channel 12: branchless en-passant scatter (zero host-device sync)
    ep = ep_square.to(torch.long)
    has_ep = (ep < NUM_SQUARES).to(torch.float32).unsqueeze(1)
    ep_safe = ep.clamp(0, NUM_SQUARES - 1).unsqueeze(1)
    planes[:, :, 12].scatter_(1, ep_safe, has_ep)

    # Channels 13..96: Mode 0 copies current pieces into all 7 history slots
    planes[:, :, 13:97] = cur_pieces.repeat(1, 1, 7)

    # Channels 97..98: repetition count bits 5..6
    flags = meta_flags.to(torch.long)
    rep_count = (flags >> 5) & 0x03
    planes[:, :, 97] = (rep_count >= 1).to(torch.float32).unsqueeze(-1)
    planes[:, :, 98] = (rep_count >= 2).to(torch.float32).unsqueeze(-1)

    # Channels 105..108: 4 castling rights (own_K, own_Q, opp_K, opp_Q)
    for bit in range(4):
        planes[:, :, 105 + bit] = ((flags >> bit) & 1).to(torch.float32).unsqueeze(-1)

    # Channel 109: original_side_to_move (bit 4)
    planes[:, :, 109] = ((flags >> 4) & 1).to(torch.float32).unsqueeze(-1)
    # Channel 110: normalized rule50
    planes[:, :, 110] = (rule50.to(torch.float32).clamp(0.0, 100.0) / 100.0).unsqueeze(-1)
    # Channel 111: history_valid_mask = 0.0 for Mode 0
    return planes


def _unpack_targets_from_records(arr: np.ndarray) -> dict[str, torch.Tensor]:
    """Extract target tensors from a contiguous 1D ``CHESSPOS64_DTYPE`` array."""
    w = arr["wdl_wd"][:, 0].astype(np.float32) / WDL_SCALE
    d = arr["wdl_wd"][:, 1].astype(np.float32) / WDL_SCALE
    loss_p = np.clip(1.0 - w - d, 0.0, 1.0)
    wdl = np.stack([w, d, loss_p], axis=-1)

    cp = arr["cp_eval"].astype(np.float32)
    win_prob = _cp_to_win_prob_01_np(cp)
    mlh_mask = arr["mlh_plies"] != UNLABELED_MLH

    return {
        "target_move": torch.from_numpy(arr["target_move"].astype(np.int64)),
        "wdl_targets": torch.from_numpy(wdl),
        "win_prob_01": torch.from_numpy(win_prob),
        "cp_eval": torch.from_numpy(cp),
        "mlh_plies": torch.from_numpy(arr["mlh_plies"].astype(np.int64)),
        "mlh_mask": torch.from_numpy(mlh_mask),
        "pv_moves": torch.from_numpy(arr["pv_moves"].astype(np.int64)),
        "has_soft_labels": torch.from_numpy(((arr["meta_flags"] >> 7) & 1).astype(bool)),
        "soft_top2_moves": torch.from_numpy(arr["soft_top2_moves"].astype(np.int64)),
        "soft_probs": torch.from_numpy(arr["soft_probs_u8"].astype(np.float32) / 255.0),
    }


def unpack_records_to_raw_tensors(
    records: np.ndarray,
    *,
    pin_memory: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Pack a 1D ``CHESSPOS64_DTYPE`` batch into compact raw input tensors for GPU unpacking.

    Transfers only ``35 B/pos`` (uint8 nibbles + flags + ep + rule50) instead of
    ``28.6 KB/pos`` unpacked float32 planes, eliminating >99% of host-to-device bandwidth.
    """
    arr = np.ascontiguousarray(records, dtype=CHESSPOS64_DTYPE)
    raw_inputs: dict[str, torch.Tensor] = {
        "board_nibbles": torch.from_numpy(arr["board_nibbles"].copy()),
        "meta_flags": torch.from_numpy(arr["meta_flags"].copy()),
        "ep_square": torch.from_numpy(arr["ep_square"].copy()),
        "rule50": torch.from_numpy(arr["rule50"].copy()),
    }
    targets = _unpack_targets_from_records(arr)
    if pin_memory and torch.cuda.is_available():
        raw_inputs = {k: v.pin_memory() for k, v in raw_inputs.items()}
        targets = {k: v.pin_memory() for k, v in targets.items()}
    return raw_inputs, targets


def unpack_raw_batch_on_device(
    raw_inputs: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Move compact raw tensors to ``device`` and unpack ``(B, 64, 112)`` planes directly on-device."""
    nibbles = raw_inputs["board_nibbles"].to(device, non_blocking=True)
    meta = raw_inputs["meta_flags"].to(device, non_blocking=True)
    ep = raw_inputs["ep_square"].to(device, non_blocking=True)
    rule50 = raw_inputs["rule50"].to(device, non_blocking=True)
    x_planes = unpack_chesspos64_to_planes_branchless(nibbles, meta, ep, rule50)
    dev_targets = {k: v.to(device, non_blocking=True) for k, v in targets.items()}
    return x_planes, dev_targets


def unpack_records_batch(
    records: np.ndarray,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Vectorized unpack of a 1D ``CHESSPOS64_DTYPE`` batch into ``(x_planes, targets_dict)``."""
    arr = np.ascontiguousarray(records, dtype=CHESSPOS64_DTYPE)
    nibbles = torch.from_numpy(arr["board_nibbles"].copy())
    meta = torch.from_numpy(arr["meta_flags"].copy())
    ep = torch.from_numpy(arr["ep_square"].copy())
    rule50 = torch.from_numpy(arr["rule50"].copy())

    x_planes = _unpack_to_planes_tensor(nibbles, meta, ep, rule50)
    targets = _unpack_targets_from_records(arr)
    return x_planes, targets


class ChessPos64Dataset(_TorchDataset):
    """Zero-copy ``np.memmap`` PyTorch Dataset over one or more ``ChessPos64`` shards."""

    def __init__(self, shard_paths: str | Path | Sequence[str | Path]) -> None:
        if isinstance(shard_paths, (str, Path)):
            paths = [Path(shard_paths)]
        else:
            paths = [Path(p) for p in shard_paths]
        if not paths:
            raise ValueError("At least one shard path is required")

        self.shard_paths = tuple(paths)
        self._memmaps: list[np.memmap] = []
        self._cum_lengths: list[int] = []
        total = 0
        for p in self.shard_paths:
            mm = np.memmap(p, dtype=CHESSPOS64_DTYPE, mode="r")
            self._memmaps.append(mm)
            total += int(mm.shape[0])
            self._cum_lengths.append(total)
        self._total = total

    def __len__(self) -> int:
        return self._total

    def _locate(self, index: int) -> tuple[int, int]:
        if index < 0:
            index += self._total
        if index < 0 or index >= self._total:
            raise IndexError(f"Index {index} out of range for dataset of size {self._total}")
        prev = 0
        for shard_idx, cum in enumerate(self._cum_lengths):
            if index < cum:
                return shard_idx, index - prev
            prev = cum
        raise IndexError(index)  # pragma: no cover

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        shard_idx, local_idx = self._locate(index)
        rec = np.array(self._memmaps[shard_idx][local_idx : local_idx + 1], dtype=CHESSPOS64_DTYPE)
        x_planes, targets = unpack_records_batch(rec)
        squeezed_targets = {k: v.squeeze(0) for k, v in targets.items()}
        return x_planes.squeeze(0), squeezed_targets


def load_puzzle_exclude_keys_csv(csv_path: str | Path) -> set[bytes]:
    """Load all 34-byte canonical ``ChessPos64`` board keys from a DeepMind/Lichess puzzle CSV.

    Indexes every ply (both opponent setup and player moves, with both legal-EP and
    raw pseudo-legal EP variants) so training shards can strictly exclude all puzzle
    positions (0.00% overlap).
    """
    from chessfm.eval.puzzles import build_puzzle_position_keys, load_puzzles_csv

    puzzles = load_puzzles_csv(csv_path)
    return set(build_puzzle_position_keys(puzzles, player_plies_only=False).keys())


class FastShardBatchLoader:
    """High-throughput memmap block-buffered ``ChessPos64`` batch loader.

    Replaces per-sample Python ``DataLoader`` indexing (which allocates a 1.25 GB
    ``randperm`` over 156M records and bottlenecks H100 at ~1,050 pos/s) with
    sequential OS-friendly memmap block reads, deterministic O(1)-size Gate K3
    cursor state (``get_state`` / ``set_state``), optional background prefetching,
    optional 34-byte canonical board-key exclusion (e.g. DeepMind 10K puzzles),
    and optional compact raw-tensor mode (``unpack_on_device=True``).
    """

    def __init__(
        self,
        shard_paths: str | Path | Sequence[str | Path],
        batch_size: int,
        *,
        seed: int = 42,
        shuffle: bool = True,
        block_records: int = 16_384,
        unpack_on_device: bool = True,
        prefetch_batches: int = 0,
        pin_memory: bool = False,
        infinite: bool = True,
        exclude_board_keys: set[bytes] | Sequence[bytes] | None = None,
    ) -> None:
        if isinstance(shard_paths, (str, Path)):
            paths = [Path(shard_paths)]
        else:
            paths = [Path(p) for p in shard_paths]
        if not paths:
            raise ValueError("At least one shard path is required")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if block_records <= 0:
            raise ValueError(f"block_records must be positive, got {block_records}")
        if prefetch_batches < 0:
            raise ValueError(f"prefetch_batches must be non-negative, got {prefetch_batches}")

        self.shard_paths = tuple(paths)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.block_records = int(block_records)
        self.unpack_on_device = bool(unpack_on_device)
        self.prefetch_batches = int(prefetch_batches)
        self.pin_memory = bool(pin_memory)
        self.infinite = bool(infinite)

        self._exclude_key_set: set[bytes] | None = None
        self._exclude_prefix_u64: np.ndarray | None = None
        self.excluded_records_count: int = 0
        if exclude_board_keys:
            key_set = set(exclude_board_keys)
            for k in key_set:
                if len(k) != 34:
                    raise ValueError(f"Expected 34-byte canonical board key, got {len(k)} bytes")
            self._exclude_key_set = key_set
            self._exclude_prefix_u64 = np.unique(
                np.fromiter(
                    (int.from_bytes(k[:8], byteorder="little", signed=False) for k in key_set),
                    dtype=np.uint64,
                    count=len(key_set),
                )
            )

        self._memmaps: list[np.memmap] = []
        self._blocks: list[tuple[int, int, int]] = []
        total = 0
        for p in self.shard_paths:
            mm = np.memmap(p, dtype=CHESSPOS64_DTYPE, mode="r")
            n = int(mm.shape[0])
            if n == 0:
                continue
            self._memmaps.append(mm)
            total += n
            pos = 0
            while pos < n:
                end = min(pos + self.block_records, n)
                self._blocks.append((len(self._memmaps) - 1, pos, end))
                pos = end
        if total == 0:
            raise ValueError("All provided ChessPos64 shards are empty")
        self._total = total

        # Deterministic producer cursor state
        self._epoch: int = -1
        self._block_order: np.ndarray = np.arange(len(self._blocks), dtype=np.int64)
        self._block_cursor: int = 0
        self._in_block_cursor: int = 0
        self._current_block_data: np.ndarray | None = None
        self._steps_yielded: int = 0

        # Committed cursor state (matches the last batch returned to the caller, even with prefetch)
        self._committed_state: dict[str, Any] = self._snapshot_producer_state()

        # Optional background prefetch thread state
        self._prefetch_queue: queue.Queue[Any] | None = None
        self._prefetch_stop: threading.Event | None = None
        self._prefetch_thread: threading.Thread | None = None

    def __len__(self) -> int:
        return self._total

    def _filter_excluded_records(self, raw_slice: np.ndarray) -> np.ndarray:
        """Drop any records whose canonical 34-byte board key is in ``_exclude_key_set``."""
        if self._exclude_key_set is None or self._exclude_prefix_u64 is None or len(raw_slice) == 0:
            return raw_slice
        n_rec = int(raw_slice.shape[0])
        raw_u8 = raw_slice.view(np.uint8).reshape(n_rec, CHESSPOS64_SIZE)
        prefixes = np.ascontiguousarray(raw_u8[:, :8]).view("<u8").ravel()
        idx = np.searchsorted(self._exclude_prefix_u64, prefixes)
        in_bounds = idx < self._exclude_prefix_u64.size
        cand_mask = np.zeros(n_rec, dtype=bool)
        cand_mask[in_bounds] = self._exclude_prefix_u64[idx[in_bounds]] == prefixes[in_bounds]
        cand_rows = np.flatnonzero(cand_mask)
        if cand_rows.size == 0:
            return raw_slice

        keep_mask = np.ones(n_rec, dtype=bool)
        dropped = 0
        for r_idx in cand_rows:
            key_bytes = bytearray(raw_u8[r_idx, :34].tobytes())
            key_bytes[32] &= 0x1F
            if bytes(key_bytes) in self._exclude_key_set:
                keep_mask[r_idx] = False
                dropped += 1
        if dropped > 0:
            self.excluded_records_count += dropped
            return np.ascontiguousarray(raw_slice[keep_mask], dtype=CHESSPOS64_DTYPE)
        return raw_slice

    def _snapshot_producer_state(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "epoch": int(self._epoch),
            "block_cursor": int(self._block_cursor),
            "in_block_cursor": int(self._in_block_cursor),
            "steps_yielded": int(self._steps_yielded),
        }

    def get_state(self) -> dict[str, Any]:
        """Return a tiny, JSON/pickle-safe cursor dict for Gate K3 bit-exact resume."""
        return dict(self._committed_state)

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore deterministic cursor state and reset any active prefetch queue."""
        self.close()
        self.seed = int(state.get("seed", self.seed))
        self._epoch = int(state.get("epoch", -1))
        self._block_cursor = int(state.get("block_cursor", 0))
        self._in_block_cursor = int(state.get("in_block_cursor", 0))
        self._steps_yielded = int(state.get("steps_yielded", 0))
        self._current_block_data = None

        if self._epoch >= 0:
            self._block_order = self._make_block_order(self._epoch)
        else:
            self._block_order = np.arange(len(self._blocks), dtype=np.int64)
        self._committed_state = self._snapshot_producer_state()

    def _make_block_order(self, epoch: int) -> np.ndarray:
        n_blocks = len(self._blocks)
        if not self.shuffle:
            return np.arange(n_blocks, dtype=np.int64)
        rng = np.random.default_rng(self.seed + epoch * 1_000_003)
        return rng.permutation(n_blocks).astype(np.int64)

    def _load_current_block(self) -> np.ndarray:
        if self._epoch < 0 or self._block_cursor >= len(self._block_order):
            if not self.infinite and self._epoch >= 0:
                raise StopIteration
            self._epoch += 1
            self._block_order = self._make_block_order(self._epoch)
            self._block_cursor = 0
            self._in_block_cursor = 0
            self._current_block_data = None

        if self._current_block_data is None:
            b_idx = int(self._block_order[self._block_cursor])
            shard_idx, start_rec, end_rec = self._blocks[b_idx]
            raw_slice = np.array(
                self._memmaps[shard_idx][start_rec:end_rec], dtype=CHESSPOS64_DTYPE
            )
            if self._exclude_key_set is not None:
                raw_slice = self._filter_excluded_records(raw_slice)
            if self.shuffle and len(raw_slice) > 1:
                rng = np.random.default_rng((self.seed, self._epoch, self._block_cursor))
                raw_slice = raw_slice[rng.permutation(len(raw_slice))]
            self._current_block_data = raw_slice
        return self._current_block_data

    def _draw_records_batch(self) -> np.ndarray:
        chunks: list[np.ndarray] = []
        remaining = self.batch_size
        while remaining > 0:
            try:
                block = self._load_current_block()
            except StopIteration:
                if chunks:
                    break
                raise
            avail = len(block) - self._in_block_cursor
            if avail <= 0:
                self._block_cursor += 1
                self._in_block_cursor = 0
                self._current_block_data = None
                continue
            take = min(remaining, avail)
            chunks.append(block[self._in_block_cursor : self._in_block_cursor + take])
            self._in_block_cursor += take
            remaining -= take
            if self._in_block_cursor >= len(block):
                self._block_cursor += 1
                self._in_block_cursor = 0
                self._current_block_data = None

        self._steps_yielded += 1
        if len(chunks) == 1:
            return np.ascontiguousarray(chunks[0], dtype=CHESSPOS64_DTYPE)
        return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=CHESSPOS64_DTYPE)

    def _format_records(
        self, recs: np.ndarray
    ) -> tuple[torch.Tensor | dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        if self.unpack_on_device:
            return unpack_records_to_raw_tensors(recs, pin_memory=self.pin_memory)
        x_planes, targets = unpack_records_batch(recs)
        if self.pin_memory and torch.cuda.is_available():
            x_planes = x_planes.pin_memory()
            targets = {k: v.pin_memory() for k, v in targets.items()}
        return x_planes, targets

    def _start_prefetch(self) -> None:
        if self._prefetch_thread is not None and self._prefetch_thread.is_alive():
            return
        q: queue.Queue[Any] = queue.Queue(maxsize=self.prefetch_batches)
        stop_ev = threading.Event()
        self._prefetch_queue = q
        self._prefetch_stop = stop_ev

        def _worker() -> None:
            try:
                while not stop_ev.is_set():
                    try:
                        recs = self._draw_records_batch()
                    except StopIteration:
                        while not stop_ev.is_set():
                            try:
                                q.put(("STOP", None), timeout=0.05)
                                break
                            except queue.Full:
                                continue
                        return
                    formatted = self._format_records(recs)
                    state_snap = self._snapshot_producer_state()
                    while not stop_ev.is_set():
                        try:
                            q.put(("BATCH", (formatted, state_snap)), timeout=0.05)
                            break
                        except queue.Full:
                            continue
            except Exception as exc:  # pragma: no cover - defensive worker propagation
                try:
                    q.put(("ERR", exc), timeout=0.2)
                except queue.Full:
                    pass

        t = threading.Thread(target=_worker, name="chesspos64-prefetch", daemon=True)
        self._prefetch_thread = t
        t.start()

    def close(self) -> None:
        """Stop any background prefetch worker cleanly."""
        if self._prefetch_stop is not None:
            self._prefetch_stop.set()
        if self._prefetch_queue is not None:
            while True:
                try:
                    self._prefetch_queue.get_nowait()
                except queue.Empty:
                    break
        if self._prefetch_thread is not None and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=2.0)
        self._prefetch_thread = None
        self._prefetch_queue = None
        self._prefetch_stop = None

    def next_batch(
        self,
    ) -> tuple[torch.Tensor | dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Return the next formatted batch and advance committed Gate K3 state."""
        if self.prefetch_batches > 0:
            self._start_prefetch()
            assert self._prefetch_queue is not None
            kind, payload = self._prefetch_queue.get()
            if kind == "STOP":
                self.close()
                raise StopIteration
            if kind == "ERR":  # pragma: no cover
                self.close()
                raise payload
            batch, state_snap = payload
            self._committed_state = state_snap
            return batch

        recs = self._draw_records_batch()
        batch = self._format_records(recs)
        self._committed_state = self._snapshot_producer_state()
        return batch

    def __iter__(
        self,
    ) -> Iterator[tuple[torch.Tensor | dict[str, torch.Tensor], dict[str, torch.Tensor]]]:
        return self

    def __next__(
        self,
    ) -> tuple[torch.Tensor | dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        return self.next_batch()

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass
