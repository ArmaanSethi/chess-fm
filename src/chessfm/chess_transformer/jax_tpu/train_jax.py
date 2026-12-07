"""JAX/Flax + Optax Muon TPU v5e-8 / TRC trainer & pure-NumPy safetensors parity converter.

Supports both Dense (``ChessTransformer``) and Looped (``LoopChess-50M`` across
``ouro_halt``, ``huginn_dory``, ``mor_expert_choice``, and ``uploop_loopres``)
architectures using 8-chip ``jax.shard_map`` SPMD data parallelism, true BF16
compute with FP32 master weights, ``nn.remat`` activation checkpointing, full
5-head multi-task + Ouro deep supervision loss, Moonlight Muon + Gate K4 AdamW +
in-JIT QK-Clip, block-buffered prefetched shard streaming, and lossless
multi-session auto-resume.

Zero ``torch`` imports occur anywhere in this module; all ``jax`` / ``flax`` /
``optax`` imports are guarded/lazy so pure-NumPy weight conversion, schema
unpacking, and ``.safetensors`` parity work identically on CPU-only environments.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import inspect
import json
import math
import os
import queue
import re
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file as safetensors_load_np
from safetensors.numpy import save_file as safetensors_save_np

# ---------------------------------------------------------------------------
# Lazy / Optional Dependency Guards
# ---------------------------------------------------------------------------

HAS_JAX: bool = importlib.util.find_spec("jax") is not None
HAS_FLAX: bool = importlib.util.find_spec("flax") is not None
HAS_OPTAX: bool = importlib.util.find_spec("optax") is not None

_FLAX_IDX_RE = re.compile(
    r"\b(prelude_blocks|core_blocks|coda_blocks|blocks|prelude|core|coda)_(\d+)\b"
)
_PT_IDX_RE = re.compile(
    r"\b(prelude_blocks|core_blocks|coda_blocks|blocks|prelude|core|coda)\.(\d+)\b"
)
_EMBEDDING_SEGMENTS = frozenset(
    {"pos_emb", "piece_emb", "meta_emb", "loop_embed", "embedding", "emb"}
)

# ---------------------------------------------------------------------------
# Pure-NumPy ChessPos64 Binary Record Schema & Constants (Zero-Torch)
# ---------------------------------------------------------------------------

CHESSPOS64_SIZE: int = 64
VOCAB_SIZE: int = 1968
PAD_MOVE_IDX: int = 65535
NO_EP_SQUARE: int = 255
UNLABELED_MLH: int = 255
WDL_SCALE: int = 65535
NUM_SQUARES: int = 64
NUM_PLANES: int = 112
_LICHESS_CP_COEFF: float = 0.00368208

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

# Exact 34-byte canonical position key: board_nibbles[32] + (meta_flags & 0x1F)[1] + ep_square[1].
# Structured big-endian integer fields guarantee exact lexicographic ordering and equality
# in np.sort / np.searchsorted without NUL-byte truncation or hash collisions.
_KEY34_DTYPE = np.dtype([("w0", ">u8"), ("w1", ">u8"), ("w2", ">u8"), ("w3", ">u8"), ("w4", ">u2")])
if _KEY34_DTYPE.itemsize != 34:  # pragma: no cover - static invariant
    raise RuntimeError(f"_KEY34_DTYPE must be 34 bytes, got {_KEY34_DTYPE.itemsize}")

_VEC_ERF = np.frompyfunc(math.erf, 1, 1)


def board_to_chesspos64_key(board: Any, *, legal_ep_only: bool = False) -> bytes:
    """Encode a ``chess.Board`` into its exact 34-byte canonical ``ChessPos64`` board key.

    Matches ``ChessPos64`` record bytes ``0:34`` (``board_nibbles[32] + (meta_flags & 0x1F) +
    ep_square[1]``) with vertical flip to STM POV when Black is to move, masking out
    repetition/soft-label bits so puzzle positions match training shards regardless of
    auxiliary flags. When ``legal_ep_only=True``, strips pseudo-legal en-passant squares
    to match ``chess.Board.fen()`` normalization. Imports ``chess`` lazily and never
    imports ``torch``.
    """
    import chess

    is_black = board.turn == chess.BLACK
    squares = np.zeros(NUM_SQUARES, dtype=np.uint8)
    for sq, piece in board.piece_map().items():
        dst_sq = (sq ^ 56) if is_black else sq
        offset = 0 if piece.color == board.turn else 6
        squares[dst_sq] = offset + piece.piece_type

    nibbles = ((squares[0::2] & 0x0F) | ((squares[1::2] & 0x0F) << 4)).astype(np.uint8)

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
    ep_raw = board.ep_square
    if ep_raw is not None and (not legal_ep_only or board.has_legal_en_passant()):
        ep_sq = (ep_raw ^ 56) if is_black else ep_raw
    else:
        ep_sq = NO_EP_SQUARE

    key_bytes = bytearray(34)
    key_bytes[0:32] = nibbles.tobytes()
    key_bytes[32] = meta_flags & 0x1F
    key_bytes[33] = ep_sq & 0xFF
    return bytes(key_bytes)


def records_to_chesspos64_keys(records: np.ndarray) -> np.ndarray:
    """Extract vectorized 34-byte canonical keys (``_KEY34_DTYPE``) from ``CHESSPOS64_DTYPE`` records."""
    arr = np.ascontiguousarray(records, dtype=CHESSPOS64_DTYPE)
    n = int(arr.shape[0])
    if n == 0:
        return np.empty((0,), dtype=_KEY34_DTYPE)
    raw_u8 = arr.view(np.uint8).reshape(n, CHESSPOS64_SIZE)
    keys_u8 = np.ascontiguousarray(raw_u8[:, :34].copy())
    keys_u8[:, 32] &= np.uint8(0x1F)
    return keys_u8.view(_KEY34_DTYPE).ravel()


def _keys_bytes_to_sorted_array(keys: Sequence[bytes] | set[bytes]) -> np.ndarray:
    """Convert raw 34-byte canonical keys into a sorted unique ``_KEY34_DTYPE`` array."""
    unique_keys = sorted(set(keys))
    if not unique_keys:
        return np.empty((0,), dtype=_KEY34_DTYPE)
    for k in unique_keys:
        if len(k) != 34:
            raise ValueError(f"Expected 34-byte canonical ChessPos64 key, got {len(k)} bytes")
    buf = b"".join(unique_keys)
    arr = np.frombuffer(buf, dtype=_KEY34_DTYPE).copy()
    arr.sort()
    return arr


def load_puzzle_exclude_keys_from_csv(csv_path: str | Path) -> np.ndarray:
    """Load all 34-byte canonical ``ChessPos64`` keys along every puzzle line in a puzzles CSV.

    Supports DeepMind / Lichess ``puzzles.csv`` schemas (``FEN`` and optional ``Moves`` columns).
    Includes the initial FEN and every board state reached along ``Moves`` (both raw and
    legal-EP-normalized keys when a pseudo-legal en-passant square is present) to guarantee
    0.00% train/puzzle overlap. Never imports ``torch``.
    """
    import chess

    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Puzzle exclusion CSV does not exist: {path}")

    def _add_board_keys(board: Any, dst: set[bytes]) -> None:
        dst.add(board_to_chesspos64_key(board, legal_ep_only=False))
        if board.ep_square is not None and not board.has_legal_en_passant():
            dst.add(board_to_chesspos64_key(board, legal_ep_only=True))

    keys: set[bytes] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "FEN" not in reader.fieldnames:
            raise ValueError(f"Puzzle CSV {path} must contain a 'FEN' column")
        for row in reader:
            fen = (row.get("FEN") or "").strip()
            if not fen:
                continue
            board = chess.Board(fen)
            _add_board_keys(board, keys)
            moves_raw = (row.get("Moves") or "").strip()
            if moves_raw:
                for uci in moves_raw.split():
                    move = chess.Move.from_uci(uci)
                    if move not in board.legal_moves:
                        break
                    board.push(move)
                    _add_board_keys(board, keys)

    return _keys_bytes_to_sorted_array(keys)


def _require_jax_stack() -> tuple[Any, Any, Any, Any]:
    """Lazily import ``(jax, jnp, flax.linen, optax)`` or raise a clear ImportError."""
    if not (HAS_JAX and HAS_FLAX and HAS_OPTAX):
        missing = [
            name
            for name, ok in (("jax", HAS_JAX), ("flax", HAS_FLAX), ("optax", HAS_OPTAX))
            if not ok
        ]
        raise ImportError(
            f"JAX TPU training requires {', '.join(missing)}. "
            "Install JAX/Flax/Optax on a TPU VM or Kaggle TPU v5e-8 runtime."
        )
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    import optax

    return jax, jnp, nn, optax


# ---------------------------------------------------------------------------
# Pure-NumPy & On-TPU JAX ChessPos64 Unpackers + HL-Gauss Targets
# ---------------------------------------------------------------------------


def pack_records_for_device(records: np.ndarray) -> dict[str, np.ndarray]:
    """Extract compact typed arrays (~62 B/pos) from ``CHESSPOS64_DTYPE`` records.

    Sending compact uint8/uint16/int16 fields to TPU instead of expanded float32
    ``(B, 64, 112)`` planes cuts host-to-device bandwidth by ~460x (127 KB vs
    58.7 MB per 2048-position batch).
    """
    arr = np.ascontiguousarray(records, dtype=CHESSPOS64_DTYPE)
    return {
        "board_nibbles": np.ascontiguousarray(arr["board_nibbles"], dtype=np.uint8),
        "meta_flags": np.ascontiguousarray(arr["meta_flags"], dtype=np.uint8),
        "ep_square": np.ascontiguousarray(arr["ep_square"], dtype=np.uint8),
        "rule50": np.ascontiguousarray(arr["rule50"], dtype=np.uint8),
        "target_move": np.ascontiguousarray(arr["target_move"], dtype=np.int32),
        "wdl_wd": np.ascontiguousarray(arr["wdl_wd"], dtype=np.uint16),
        "cp_eval": np.ascontiguousarray(arr["cp_eval"], dtype=np.int16),
        "mlh_plies": np.ascontiguousarray(arr["mlh_plies"], dtype=np.uint8),
        "pv_moves": np.ascontiguousarray(arr["pv_moves"], dtype=np.int32),
    }


def unpack_chesspos64_numpy(
    board_nibbles: np.ndarray,
    meta_flags: np.ndarray,
    ep_square: np.ndarray,
    rule50: np.ndarray,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Pure-NumPy vectorized unpacker bit-exact with ``board_encoding.unpack_chesspos64_to_planes``."""
    nibbles = np.asarray(board_nibbles, dtype=np.uint8)
    if nibbles.ndim != 2 or nibbles.shape[1] != 32:
        raise ValueError(f"Expected board_nibbles shape (B, 32), got {nibbles.shape}")
    bsz = nibbles.shape[0]
    raw = nibbles.astype(np.int32)
    low = raw & 0x0F
    high = (raw >> 4) & 0x0F
    squares = np.stack((low, high), axis=-1).reshape(bsz, NUM_SQUARES)

    piece_codes = np.arange(1, 13, dtype=np.int32)[None, None, :]
    cur_pieces = (squares[:, :, None] == piece_codes).astype(dtype)  # (B, 64, 12)

    ep = np.asarray(ep_square, dtype=np.int32)
    sq_idx = np.arange(NUM_SQUARES, dtype=np.int32)[None, :]
    ep_plane = ((ep[:, None] < NUM_SQUARES) & (sq_idx == ep[:, None])).astype(dtype)[:, :, None]

    hist_pieces = np.tile(cur_pieces, (1, 1, 7))  # (B, 64, 84) -> channels 13..96

    flags = np.asarray(meta_flags, dtype=np.int32)
    rep_count = (flags >> 5) & 0x03
    rep1 = np.broadcast_to((rep_count >= 1).astype(dtype)[:, None, None], (bsz, NUM_SQUARES, 1))
    rep2 = np.broadcast_to((rep_count >= 2).astype(dtype)[:, None, None], (bsz, NUM_SQUARES, 1))

    zeros_99_104 = np.zeros((bsz, NUM_SQUARES, 6), dtype=dtype)

    castle_shifts = np.arange(4, dtype=np.int32)[None, :]
    castling = ((flags[:, None] >> castle_shifts) & 1).astype(dtype)[:, None, :]
    castling = np.broadcast_to(castling, (bsz, NUM_SQUARES, 4))

    orig_stm = np.broadcast_to(
        ((flags >> 4) & 1).astype(dtype)[:, None, None], (bsz, NUM_SQUARES, 1)
    )
    r50 = (np.clip(np.asarray(rule50, dtype=np.float32), 0.0, 100.0) / 100.0).astype(dtype)
    r50_plane = np.broadcast_to(r50[:, None, None], (bsz, NUM_SQUARES, 1))
    hist_mask = np.zeros((bsz, NUM_SQUARES, 1), dtype=dtype)

    return np.concatenate(
        (
            cur_pieces,
            ep_plane,
            hist_pieces,
            rep1,
            rep2,
            zeros_99_104,
            castling,
            orig_stm,
            r50_plane,
            hist_mask,
        ),
        axis=-1,
    )


def cp_to_win_prob_01_np(cp_eval: np.ndarray) -> np.ndarray:
    """Pure-NumPy vectorized centipawn-to-win-probability matching ``heads.cp_to_win_prob_01``."""
    cp_f = np.asarray(cp_eval, dtype=np.float32)
    exponent = np.clip(-_LICHESS_CP_COEFF * cp_f, -80.0, 80.0)
    prob = 0.5 + 0.5 * (2.0 / (1.0 + np.exp(exponent)) - 1.0)
    prob = np.where(cp_f > 30000.0, 1.0, prob)
    prob = np.where(cp_f < -30000.0, 0.0, prob)
    return np.clip(prob, 0.0, 1.0).astype(np.float32)


def hl_gauss_targets_np(
    win_prob_01: np.ndarray,
    num_bins: int = 128,
    sigma: float = 0.75 / 128,
) -> np.ndarray:
    """Pure-NumPy HL-Gauss categorical targets matching ``heads.hl_gauss_targets``."""
    y = np.clip(np.asarray(win_prob_01, dtype=np.float32), 0.0, 1.0)[..., None]
    edges = np.linspace(0.0, 1.0, num_bins + 1, dtype=np.float32)
    denom = float(sigma) * math.sqrt(2.0)
    erf_vals = _VEC_ERF((edges - y) / denom).astype(np.float32)
    cdf = 0.5 * (1.0 + erf_vals)
    probs = np.maximum(cdf[..., 1:] - cdf[..., :-1], 0.0)
    return (probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-12)).astype(np.float32)


def unpack_chesspos64_jax(
    board_nibbles: Any,
    meta_flags: Any,
    ep_square: Any,
    rule50: Any,
    dtype: Any = None,
) -> Any:
    """On-TPU JAX vectorized unpacker bit-exact with ``board_encoding.unpack_chesspos64_to_planes``."""
    _, jnp, _, _ = _require_jax_stack()
    out_dtype = jnp.bfloat16 if dtype is None else dtype

    bsz = board_nibbles.shape[0]
    raw = board_nibbles.astype(jnp.int32)
    low = raw & 0x0F
    high = (raw >> 4) & 0x0F
    squares = jnp.stack((low, high), axis=-1).reshape((bsz, NUM_SQUARES))

    piece_codes = jnp.arange(1, 13, dtype=jnp.int32)[None, None, :]
    cur_pieces = (squares[:, :, None] == piece_codes).astype(out_dtype)  # (B, 64, 12)

    ep = ep_square.astype(jnp.int32)
    sq_idx = jnp.arange(NUM_SQUARES, dtype=jnp.int32)[None, :]
    ep_plane = ((ep[:, None] < NUM_SQUARES) & (sq_idx == ep[:, None])).astype(out_dtype)[:, :, None]

    hist_pieces = jnp.tile(cur_pieces, (1, 1, 7))  # (B, 64, 84)

    flags = meta_flags.astype(jnp.int32)
    rep_count = (flags >> 5) & 0x03
    rep1 = jnp.broadcast_to(
        (rep_count >= 1).astype(out_dtype)[:, None, None], (bsz, NUM_SQUARES, 1)
    )
    rep2 = jnp.broadcast_to(
        (rep_count >= 2).astype(out_dtype)[:, None, None], (bsz, NUM_SQUARES, 1)
    )

    zeros_99_104 = jnp.zeros((bsz, NUM_SQUARES, 6), dtype=out_dtype)

    castle_shifts = jnp.arange(4, dtype=jnp.int32)[None, :]
    castling = ((flags[:, None] >> castle_shifts) & 1).astype(out_dtype)[:, None, :]
    castling = jnp.broadcast_to(castling, (bsz, NUM_SQUARES, 4))

    orig_stm = jnp.broadcast_to(
        ((flags >> 4) & 1).astype(out_dtype)[:, None, None], (bsz, NUM_SQUARES, 1)
    )
    r50 = (jnp.clip(rule50.astype(jnp.float32), 0.0, 100.0) / 100.0).astype(out_dtype)
    r50_plane = jnp.broadcast_to(r50[:, None, None], (bsz, NUM_SQUARES, 1))
    hist_mask = jnp.zeros((bsz, NUM_SQUARES, 1), dtype=out_dtype)

    return jnp.concatenate(
        (
            cur_pieces,
            ep_plane,
            hist_pieces,
            rep1,
            rep2,
            zeros_99_104,
            castling,
            orig_stm,
            r50_plane,
            hist_mask,
        ),
        axis=-1,
    )


def cp_to_win_prob_01_jax(cp_eval: Any) -> Any:
    """Vectorized JAX centipawn-to-win-probability matching ``heads.cp_to_win_prob_01``."""
    _, jnp, _, _ = _require_jax_stack()
    cp_f = cp_eval.astype(jnp.float32)
    exponent = jnp.clip(-_LICHESS_CP_COEFF * cp_f, -80.0, 80.0)
    prob = 0.5 + 0.5 * (2.0 / (1.0 + jnp.exp(exponent)) - 1.0)
    prob = jnp.where(cp_f > 30000.0, 1.0, prob)
    prob = jnp.where(cp_f < -30000.0, 0.0, prob)
    return jnp.clip(prob, 0.0, 1.0)


def hl_gauss_targets_jax(
    win_prob_01: Any,
    num_bins: int = 128,
    sigma: float = 0.75 / 128,
) -> Any:
    """Vectorized JAX HL-Gauss categorical targets matching ``heads.hl_gauss_targets``."""
    jax, jnp, _, _ = _require_jax_stack()
    y = jnp.clip(win_prob_01.astype(jnp.float32), 0.0, 1.0)[..., None]
    edges = jnp.linspace(0.0, 1.0, num_bins + 1, dtype=jnp.float32)
    denom = float(sigma) * math.sqrt(2.0)
    cdf = 0.5 * (1.0 + jax.scipy.special.erf((edges - y) / denom))
    probs = jnp.maximum(cdf[..., 1:] - cdf[..., :-1], 0.0)
    return probs / jnp.maximum(jnp.sum(probs, axis=-1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class JAXTrainConfig:
    """Configuration for JAX/Flax TPU v5e-8 / Google TRC ChessTransformer training."""

    model_preset: str = "scale_50m"
    looped_mode: bool = False
    loop_regime: str | None = None
    mor_schedule: tuple[int, ...] = (64, 64, 32, 32, 16, 16, 8, 8)
    global_batch_size: int = 2048
    lr_muon: float = 0.02
    lr_adamw: float = 3e-4
    min_lr_ratio: float = 0.0
    weight_decay: float = 0.01
    qk_clip_tau: float = 100.0
    total_steps: int = 100_000
    warmup_steps: int = 1_000
    cooldown_steps: int = 10_000
    data_dir: str | None = None
    val_dir: str | None = None
    val_shards: int = 1
    shard_urls: tuple[str, ...] = ()
    shard_sizes: tuple[int, ...] = ()
    ring_buffer_records: int = 2_097_152
    block_bytes: int = 4_194_304
    output_dir: str = "checkpoints/jax_tpu"
    export_safetensors_path: str | None = None
    export_ref_logits_path: str | None = None
    session_budget_hours: float = 8.2
    save_every: int = 2_000
    log_every: int = 100
    eval_every: int = 2_000
    eval_batches: int = 32
    export_only: bool = False
    checkpoint_path: str | None = None
    reset_step: bool = False
    grad_accum_steps: int = 1
    exclude_puzzles_csv: str | None = None
    fp32_embed_and_heads: bool | None = None
    seed: int = 42
    bfloat16: bool = True
    use_remat: bool = True

    def __post_init__(self) -> None:
        if self.global_batch_size <= 0:
            raise ValueError("global_batch_size must be positive")
        if self.grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps must be positive")
        if self.total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if self.warmup_steps < 0 or self.cooldown_steps < 0:
            raise ValueError("warmup_steps and cooldown_steps must be non-negative")
        if self.ring_buffer_records <= 0:
            raise ValueError("ring_buffer_records must be positive")
        if self.save_every <= 0:
            raise ValueError("save_every must be positive")
        if self.log_every <= 0:
            raise ValueError("log_every must be positive")
        if self.eval_every <= 0:
            raise ValueError("eval_every must be positive")
        if self.val_shards < 0:
            raise ValueError("val_shards must be non-negative")
        if self.qk_clip_tau <= 0.0:
            raise ValueError("qk_clip_tau must be positive")


# ---------------------------------------------------------------------------
# Pure-NumPy Flax <-> PyTorch Weight Parity & Safetensors Export
# ---------------------------------------------------------------------------


def _flatten_param_tree(tree: Mapping[str, Any], prefix: str = "") -> dict[str, np.ndarray]:
    """Flatten a nested Flax pytree or flat mapping into ``{dot_key: np.ndarray}``."""
    flat: dict[str, np.ndarray] = {}
    for key, val in tree.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(val, Mapping):
            flat.update(_flatten_param_tree(val, full_key))
        else:
            flat[full_key] = np.asarray(val)
    return flat


def unflatten_flax_params(
    flat_dict: Mapping[str, Any],
    *,
    wrap_params: bool = True,
) -> dict[str, Any]:
    """Unflatten a dot-separated Flax parameter dict into a nested Flax ``{'params': ...}`` tree.

    Handles both unprefixed keys (``'embedder.proj.kernel'``) and already-prefixed
    keys (``'params.embedder.proj.kernel'``) without double-wrapping ``'params'``.
    """
    nested: dict[str, Any] = {}
    for raw_key, val in flat_dict.items():
        key = str(raw_key)
        if wrap_params and not key.startswith("params."):
            key = f"params.{key}"
        parts = key.split(".")
        cursor = nested
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[part] = nxt
            cursor = nxt
        cursor[parts[-1]] = val
    return nested


def _is_embedding_key(pt_key_without_suffix: str) -> bool:
    parts = pt_key_without_suffix.split(".")
    return len(parts) > 0 and parts[-1] in _EMBEDDING_SEGMENTS


def flax_to_pytorch_state_dict(flax_params: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Convert Flax parameter dict (flat or nested) into PyTorch ``state_dict`` layout.

    Handles:
    - Stripping optional top-level ``params.`` wrapper.
    - Renaming indexed modules ``blocks_0`` / ``prelude_blocks_0`` / ``core_blocks_0`` /
      ``coda_blocks_0`` to PyTorch dot notation ``blocks.0`` / etc.
    - Transposing 2D linear ``.kernel`` ``(in, out)`` -> ``.weight`` ``(out, in)``.
    - Mapping ``.embedding`` -> ``.weight`` and 1D ``.scale`` -> ``.weight`` without transpose.
    - Preserving biases and 3D+ tensors (e.g., ``spatial_unshared`` ``(64, d, 68)``) identically.
    """
    flat = _flatten_param_tree(flax_params)
    pt_state: dict[str, np.ndarray] = {}

    for raw_key, arr in flat.items():
        key = raw_key[7:] if raw_key.startswith("params.") else raw_key
        key = _FLAX_IDX_RE.sub(r"\1.\2", key)

        if key.endswith(".kernel"):
            pt_key = key[: -len(".kernel")] + ".weight"
            if arr.ndim == 2:
                pt_arr = np.ascontiguousarray(arr.T)
            else:
                pt_arr = np.ascontiguousarray(arr)
        elif key.endswith(".embedding"):
            pt_key = key[: -len(".embedding")] + ".weight"
            pt_arr = np.ascontiguousarray(arr)
        elif key.endswith(".scale"):
            pt_key = key[: -len(".scale")] + ".weight"
            pt_arr = np.ascontiguousarray(arr)
        else:
            pt_key = key
            pt_arr = np.ascontiguousarray(arr)

        pt_state[pt_key] = pt_arr

    return pt_state


def pytorch_to_flax_state_dict(pt_state: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Exact inverse of ``flax_to_pytorch_state_dict`` converting PyTorch weights to Flax layout.

    Maps:
    - ``blocks.0`` / ``prelude_blocks.0`` / ``core_blocks.0`` / ``coda_blocks.0`` -> underscore form.
    - 1D ``.weight`` -> ``.scale`` (no transpose).
    - 2D embedding ``.weight`` (e.g., ``pos_emb.weight``, ``loop_embed.weight``) -> ``.embedding``.
    - 2D linear ``.weight`` ``(out, in)`` -> ``.kernel`` ``(in, out)`` (transposed).
    - Biases and 3D+ tensors preserved identically.
    """
    flax_state: dict[str, np.ndarray] = {}

    for raw_key, val in pt_state.items():
        arr = np.asarray(val)
        key = _PT_IDX_RE.sub(r"\1_\2", raw_key)

        if key.endswith(".weight"):
            stem = key[: -len(".weight")]
            if arr.ndim == 1:
                flax_key = stem + ".scale"
                flax_arr = np.ascontiguousarray(arr)
            elif arr.ndim == 2 and _is_embedding_key(stem):
                flax_key = stem + ".embedding"
                flax_arr = np.ascontiguousarray(arr)
            elif arr.ndim == 2:
                flax_key = stem + ".kernel"
                flax_arr = np.ascontiguousarray(arr.T)
            else:
                flax_key = key
                flax_arr = np.ascontiguousarray(arr)
        else:
            flax_key = key
            flax_arr = np.ascontiguousarray(arr)

        flax_state[flax_key] = flax_arr

    return flax_state


def export_flax_to_safetensors(
    flax_params: Mapping[str, Any],
    output_path: str | Path,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Export Flax parameters to a PyTorch-compatible ``.safetensors`` file atomically."""
    pt_state = flax_to_pytorch_state_dict(flax_params)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{target}.tmp")
    meta = {"format": "pt", "source": "chessfm.jax_tpu"}
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})
    safetensors_save_np(pt_state, str(tmp_path), metadata=meta)
    os.replace(tmp_path, target)
    return target


def load_safetensors_metadata(path: str | Path) -> dict[str, str]:
    """Read string metadata header from a ``.safetensors`` file without loading tensors."""
    with safe_open(str(Path(path)), framework="numpy") as handle:
        meta = handle.metadata()
    return dict(meta) if meta else {}


def load_safetensors_as_flax(path: str | Path) -> dict[str, np.ndarray]:
    """Load a PyTorch-layout ``.safetensors`` file and convert back to flat Flax layout."""
    pt_state = safetensors_load_np(str(Path(path)))
    return pytorch_to_flax_state_dict(pt_state)


def _match_template_tree(
    loaded: Mapping[str, Any],
    template: Mapping[str, Any],
    *,
    path: str = "",
    to_jax: Callable[[np.ndarray, Any], Any] | None = None,
) -> dict[str, Any]:
    """Validate keys/shapes against ``template`` and cast leaf arrays to match template dtype."""
    loaded_keys = set(loaded.keys())
    template_keys = set(template.keys())
    missing = sorted(template_keys - loaded_keys)
    extra = sorted(loaded_keys - template_keys)
    if missing or extra:
        prefix = f"{path}." if path else ""
        raise ValueError(
            f"Checkpoint parameter tree mismatch at {prefix or '<root>'}: "
            f"missing={missing[:5]}, unexpected={extra[:5]}"
        )
    out: dict[str, Any] = {}
    for key, tmpl_val in template.items():
        sub_path = f"{path}.{key}" if path else str(key)
        load_val = loaded[key]
        if isinstance(tmpl_val, Mapping):
            if not isinstance(load_val, Mapping):
                raise ValueError(f"Expected subtree dict at {sub_path}, got {type(load_val)}")
            out[key] = _match_template_tree(load_val, tmpl_val, path=sub_path, to_jax=to_jax)
        else:
            arr = np.asarray(load_val)
            if tuple(arr.shape) != tuple(tmpl_val.shape):
                raise ValueError(
                    f"Shape mismatch at {sub_path}: checkpoint {tuple(arr.shape)} != "
                    f"model {tuple(tmpl_val.shape)}"
                )
            if to_jax is not None:
                out[key] = to_jax(arr, tmpl_val.dtype)
            else:
                out[key] = arr.astype(np.float32, copy=False)
    return out


def load_safetensors_as_flax_tree(
    path: str | Path,
    template_params: Mapping[str, Any] | None = None,
    *,
    as_jax: bool = False,
) -> dict[str, Any]:
    """Load a ``.safetensors`` file into a nested Flax ``{'params': ...}`` tree.

    When ``template_params`` is given, verifies exact tree structure and leaf shapes
    (preventing ``ScopeParamNotFoundError`` on resume) and casts leaves to FP32/template dtype.
    """
    flat = load_safetensors_as_flax(path)
    nested = unflatten_flax_params(flat, wrap_params=True)
    to_jax: Callable[[np.ndarray, Any], Any] | None = None
    if as_jax:
        _, jnp, _, _ = _require_jax_stack()

        def _convert(arr: np.ndarray, dtype: Any) -> Any:
            return jnp.asarray(arr, dtype=dtype)

        to_jax = _convert

    if template_params is not None:
        return _match_template_tree(nested, template_params, to_jax=to_jax)

    if to_jax is not None:

        def _cast_rec(node: Any) -> Any:
            if isinstance(node, Mapping):
                return {k: _cast_rec(v) for k, v in node.items()}
            return to_jax(np.asarray(node), np.float32)

        return _cast_rec(nested)
    return nested


# ---------------------------------------------------------------------------
# Parameter Partitioning Helper (Gate K4: Muon vs AdamW Decay vs AdamW NoDecay)
# ---------------------------------------------------------------------------

_NON_MUON_TOKENS: tuple[str, ...] = (
    "embed",
    "pos_emb",
    "heads.",
    "policy_head",
    "value_head",
    "mlh_head",
    "pv_head",
    "shared_smolgen",
    "_owned_smolgen_proj",
    "norm",
    "bias",
    "router",
    "halting",
    "gab",
    "static_bias",
    "loop_res_scales",
    "loop_embed",
    "alpha",
)

_HEAD_DECAY_TOKENS: tuple[str, ...] = (
    "heads.",
    "policy_head",
    "value_head",
    "mlh_head",
    "pv_head",
)


def classify_param_group(key: str, shape: tuple[int, ...]) -> str:
    """Classify a parameter path into Gate-K4 groups: ``'muon'``, ``'adamw_decay'``, or ``'adamw_nodecay'``.

    Matches PyTorch ``muon.py:build_hybrid_optimizer`` 1:1:
    - ``'muon'``: 2D hidden Transformer matrices (``qkv_proj``, ``o_proj``, ``w_gate``,
      ``w_up``, ``w_down``, ``input_injector.proj``, large Smolgen ``min(shape) > 256``).
    - ``'adamw_decay'``: Output head weight tensors (``heads.*``, ``ndim >= 2``) -> WD=0.01.
    - ``'adamw_nodecay'``: 1D norms/biases, embeddings, small/shared Smolgen, halting/router
      gates, geometric bias tables, loop scales -> WD=0.0.
    """
    lower = key.lower()
    if len(shape) == 2 and not any(tok in lower for tok in _NON_MUON_TOKENS):
        if "smolgen" in lower and min(shape) <= 256:
            return "adamw_nodecay"
        return "muon"
    if len(shape) >= 2 and any(tok in lower for tok in _HEAD_DECAY_TOKENS):
        return "adamw_decay"
    return "adamw_nodecay"


def classify_param_for_optimizer(key: str, shape: tuple[int, ...]) -> str:
    """Classify a flattened parameter path into ``'muon'`` or ``'adamw'`` (backward-compatible helper)."""
    return "muon" if classify_param_group(key, shape) == "muon" else "adamw"


# ---------------------------------------------------------------------------
# Lazy JAX/Flax Model, Optimizer & Sharded TPU Trainer
# ---------------------------------------------------------------------------


def build_flax_chess_transformer(
    model_config: Any,
    looped_mode: bool = False,
    *,
    compute_dtype: Any = None,
    use_remat: bool | None = None,
) -> Any:
    """Construct a Flax Linen Dense or Looped ChessTransformer with 1:1 PyTorch parameter parity.

    Uses ``compute_dtype`` (default ``jnp.bfloat16``) for activations/matmuls while keeping
    all master parameters in ``jnp.float32``, applies depth-scaled residual init matching
    ``model.py:110-112``, and checkpoints recurrent/coda blocks with ``nn.remat`` so
    ``LoopChess-50M`` (52 effective layers @ bs=256/chip) fits comfortably in 16 GB TPU v5e HBM.
    """
    jax, jnp, nn, _ = _require_jax_stack()

    from chessfm.chess_transformer.move_vocab import (
        MOVE_FROM_SQ,
        MOVE_PROMO_SLOT,
        MOVE_TO_SQ,
    )

    c_dtype = jnp.bfloat16 if compute_dtype is None else compute_dtype
    p_dtype = jnp.float32
    fp32_eh = bool(getattr(model_config, "fp32_embed_and_heads", False))
    embed_head_dtype = jnp.float32 if fp32_eh else c_dtype
    is_looped = bool(looped_mode or getattr(model_config, "loop_regime", "none") != "none")
    remat_enabled = is_looped if use_remat is None else bool(use_remat)

    # Precomputed static 64x64 relative offset indices for GeometricAttentionBias
    _sq = np.arange(64, dtype=np.int32)
    _ranks = _sq // 8
    _files = _sq % 8
    _dr_idx_np = (_ranks[:, None] - _ranks[None, :]) + 7
    _df_idx_np = (_files[:, None] - _files[None, :]) + 7

    class FlaxRMSNorm(nn.Module):
        dim: int
        eps: float = 1e-6
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(self, x: Any) -> Any:
            scale = self.param("scale", nn.initializers.ones, (self.dim,), self.param_dtype)
            x_f32 = x.astype(jnp.float32)
            rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + self.eps)
            return (x_f32 * rms * scale.astype(jnp.float32)).astype(self.dtype)

    class FlaxDualModeBoardEmbedder(nn.Module):
        d_model: int
        seq_len: int = 64
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(self, x: Any) -> Any:
            h = nn.Dense(
                self.d_model,
                use_bias=False,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="proj",
            )(x.astype(self.dtype))
            pos_emb = nn.Embed(
                self.seq_len,
                self.d_model,
                embedding_init=nn.initializers.normal(stddev=0.02),
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="pos_emb",
            )(jnp.arange(x.shape[1], dtype=jnp.int32))
            return h + pos_emb[None, :, :]

    class FlaxSharedSmolgenProj(nn.Module):
        """Returns the shared ``(d_p, seq_len^2)`` kernel array directly for ``nn.remat`` safety."""

        d_p: int
        out_features: int
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(self) -> Any:
            return self.param(
                "kernel",
                nn.initializers.lecun_normal(),
                (self.d_p, self.out_features),
                self.param_dtype,
            )

    class FlaxSwiGLU(nn.Module):
        d_model: int
        d_ff: int
        residual_std: float = 0.02
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(self, x: Any) -> Any:
            gate = nn.silu(
                nn.Dense(
                    self.d_ff,
                    use_bias=False,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    name="w_gate",
                )(x)
            )
            up = nn.Dense(
                self.d_ff,
                use_bias=False,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="w_up",
            )(x)
            return nn.Dense(
                self.d_model,
                use_bias=False,
                kernel_init=nn.initializers.normal(stddev=self.residual_std),
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="w_down",
            )(gate * up)

    class FlaxSmolgenBias(nn.Module):
        n_heads: int
        c_h: int
        d_g: int
        d_p: int
        seq_len_full: int = 64
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(
            self,
            x: Any,
            shared_kernel: Any,
            active_indices: Any | None = None,
        ) -> Any:
            bsz, cur_seq, _ = x.shape
            z = nn.Dense(
                self.c_h,
                use_bias=False,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="compress",
            )(x)
            if cur_seq < self.seq_len_full:
                if active_indices is not None:
                    board_z = jnp.zeros((bsz, self.seq_len_full, self.c_h), dtype=z.dtype)
                    b_idx = jnp.arange(bsz)[:, None]
                    z = board_z.at[b_idx, active_indices].set(z)
                else:
                    pad = jnp.zeros((bsz, self.seq_len_full - cur_seq, self.c_h), dtype=z.dtype)
                    z = jnp.concatenate([z, pad], axis=1)
            z_flat = z.reshape((bsz, self.seq_len_full * self.c_h))
            g = FlaxRMSNorm(self.d_g, dtype=self.dtype, param_dtype=self.param_dtype, name="norm1")(
                nn.silu(
                    nn.Dense(
                        self.d_g,
                        use_bias=False,
                        dtype=self.dtype,
                        param_dtype=self.param_dtype,
                        name="fc1",
                    )(z_flat)
                )
            )
            p = FlaxRMSNorm(
                self.n_heads * self.d_p,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="norm2",
            )(
                nn.silu(
                    nn.Dense(
                        self.n_heads * self.d_p,
                        use_bias=False,
                        dtype=self.dtype,
                        param_dtype=self.param_dtype,
                        name="fc2",
                    )(g)
                )
            )
            p = p.reshape((bsz, self.n_heads, self.d_p))
            bias = jnp.matmul(p, shared_kernel.astype(p.dtype))
            bias = bias.reshape((bsz, self.n_heads, self.seq_len_full, self.seq_len_full))
            if cur_seq < self.seq_len_full:
                if active_indices is not None:
                    b_idx = jnp.arange(bsz)[:, None, None, None]
                    h_idx = jnp.arange(self.n_heads)[None, :, None, None]
                    row_idx = active_indices[:, None, :, None]
                    col_idx = active_indices[:, None, None, :]
                    return bias[b_idx, h_idx, row_idx, col_idx]
                return bias[:, :, :cur_seq, :cur_seq]
            return bias

    class FlaxGeometricAttentionBias(nn.Module):
        n_heads: int
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(self, seq_len: int = 64, active_indices: Any | None = None) -> Any:
            rel_table = jnp.asarray(
                self.param(
                    "rel_table", nn.initializers.zeros, (self.n_heads, 15, 15), self.param_dtype
                ),
                dtype=self.dtype,
            )
            dr = jnp.asarray(_dr_idx_np, dtype=jnp.int32)
            df = jnp.asarray(_df_idx_np, dtype=jnp.int32)
            bias_3d = rel_table[:, dr, df]  # (H, 64, 64)
            if active_indices is not None:
                h_idx = jnp.arange(self.n_heads)[None, :, None, None]
                row_idx = active_indices[:, None, :, None]
                col_idx = active_indices[:, None, None, :]
                return bias_3d[h_idx, row_idx, col_idx]
            bias = bias_3d[None, :, :, :]
            if seq_len < 64:
                return bias[:, :, :seq_len, :seq_len]
            return bias

    class FlaxStaticBias64(nn.Module):
        n_heads: int
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(self, seq_len: int = 64, active_indices: Any | None = None) -> Any:
            bias = jnp.asarray(
                self.param(
                    "bias", nn.initializers.zeros, (1, self.n_heads, 64, 64), self.param_dtype
                ),
                dtype=self.dtype,
            )
            if active_indices is not None:
                h_idx = jnp.arange(self.n_heads)[None, :, None, None]
                row_idx = active_indices[:, None, :, None]
                col_idx = active_indices[:, None, None, :]
                return bias[0][h_idx, row_idx, col_idx]
            if seq_len < 64:
                return bias[:, :, :seq_len, :seq_len]
            return bias

    class FlaxChessBlock(nn.Module):
        d_model: int
        n_heads: int
        d_ff: int
        c_h: int
        d_g: int
        d_p: int
        use_qk_norm: bool = True
        bias_type: str = "smolgen"
        layer_depth: int = 16
        seq_len_full: int = 64
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(
            self,
            x: Any,
            shared_kernel: Any = None,
            active_indices: Any | None = None,
        ) -> tuple[Any, Any]:
            bsz, seq_len, _ = x.shape
            d_head = self.d_model // self.n_heads
            residual_std = 0.02 / math.sqrt(2.0 * max(1, self.layer_depth))

            h = FlaxRMSNorm(
                self.d_model, dtype=self.dtype, param_dtype=self.param_dtype, name="norm1"
            )(x)
            qkv = nn.Dense(
                3 * self.d_model,
                use_bias=False,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="qkv_proj",
            )(h)
            qkv = qkv.reshape((bsz, seq_len, 3, self.n_heads, d_head))
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            q = jnp.swapaxes(q, 1, 2)
            k = jnp.swapaxes(k, 1, 2)
            v = jnp.swapaxes(v, 1, 2)

            if self.use_qk_norm:
                q = FlaxRMSNorm(
                    d_head, dtype=self.dtype, param_dtype=self.param_dtype, name="q_norm"
                )(q)
                k = FlaxRMSNorm(
                    d_head, dtype=self.dtype, param_dtype=self.param_dtype, name="k_norm"
                )(k)

            raw_scores = jnp.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(d_head)
            max_attn_logit = jax.lax.stop_gradient(jnp.max(raw_scores.astype(jnp.float32)))

            scores = raw_scores
            if self.bias_type in ("smolgen", "smolgen_gab"):
                bias = FlaxSmolgenBias(
                    self.n_heads,
                    self.c_h,
                    self.d_g,
                    self.d_p,
                    seq_len_full=self.seq_len_full,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    name="smolgen",
                )(h, shared_kernel, active_indices=active_indices)
                if self.bias_type == "smolgen_gab":
                    bias = bias + FlaxGeometricAttentionBias(
                        self.n_heads, dtype=self.dtype, param_dtype=self.param_dtype, name="gab"
                    )(seq_len=seq_len, active_indices=active_indices)
                scores = scores + bias.astype(scores.dtype)
            elif self.bias_type == "gab":
                bias = FlaxGeometricAttentionBias(
                    self.n_heads, dtype=self.dtype, param_dtype=self.param_dtype, name="gab"
                )(seq_len=seq_len, active_indices=active_indices)
                scores = scores + bias.astype(scores.dtype)
            elif self.bias_type == "bias64":
                bias = FlaxStaticBias64(
                    self.n_heads,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    name="static_bias",
                )(seq_len=seq_len, active_indices=active_indices)
                scores = scores + bias.astype(scores.dtype)

            attn = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(x.dtype)
            out = jnp.einsum("bhij,bhjd->bhid", attn, v)
            out = jnp.swapaxes(out, 1, 2).reshape((bsz, seq_len, self.d_model))
            x = x + nn.Dense(
                self.d_model,
                use_bias=False,
                kernel_init=nn.initializers.normal(stddev=residual_std),
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="o_proj",
            )(out)

            h2 = FlaxRMSNorm(
                self.d_model, dtype=self.dtype, param_dtype=self.param_dtype, name="norm2"
            )(x)
            x = x + FlaxSwiGLU(
                self.d_model,
                self.d_ff,
                residual_std=residual_std,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="ffn",
            )(h2)
            return x, max_attn_logit

    class FlaxSpatialUnsharedPolicyHead(nn.Module):
        d_model: int
        num_moves: int
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(self, h: Any) -> Any:
            weight = self.param(
                "weight",
                nn.initializers.normal(stddev=0.02),
                (64, self.d_model, 68),
                self.param_dtype,
            )
            bias = self.param("bias", nn.initializers.zeros, (64, 68), self.param_dtype)
            h_cast = h.astype(self.dtype)
            raw = jnp.einsum("bsd,sdk->bsk", h_cast, weight.astype(self.dtype)) + bias.astype(
                self.dtype
            )

            from_idx = jnp.asarray(MOVE_FROM_SQ[: self.num_moves], dtype=jnp.int32)
            to_idx = jnp.asarray(MOVE_TO_SQ[: self.num_moves], dtype=jnp.int32)
            promo_raw = jnp.asarray(MOVE_PROMO_SLOT[: self.num_moves], dtype=jnp.int32)
            is_promo = promo_raw >= 0
            promo_slot = jnp.where(is_promo, 64 + promo_raw, 0)

            base = raw[:, from_idx, to_idx]
            promo_bonus = raw[:, from_idx, promo_slot]
            return base + jnp.where(is_promo[None, :], promo_bonus, jnp.zeros_like(promo_bonus))

    class FlaxLc0AttentionPolicyHead(nn.Module):
        d_model: int
        d_policy: int
        num_moves: int
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(self, h: Any) -> Any:
            h_cast = h.astype(self.dtype)
            q = nn.Dense(
                self.d_policy,
                use_bias=False,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="q_proj",
            )(h_cast)
            k = nn.Dense(
                self.d_policy,
                use_bias=False,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="k_proj",
            )(h_cast)
            pair_logits = jnp.matmul(q, jnp.swapaxes(k, -2, -1)) * (self.d_policy**-0.5)
            promo_logits = nn.Dense(
                4,
                use_bias=True,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="promo_proj",
            )(h_cast)

            from_idx = jnp.asarray(MOVE_FROM_SQ[: self.num_moves], dtype=jnp.int32)
            to_idx = jnp.asarray(MOVE_TO_SQ[: self.num_moves], dtype=jnp.int32)
            promo_raw = jnp.asarray(MOVE_PROMO_SLOT[: self.num_moves], dtype=jnp.int32)
            is_promo = promo_raw >= 0
            promo_piece = jnp.where(is_promo, promo_raw, 0)

            base = pair_logits[:, from_idx, to_idx]
            promo_bonus = promo_logits[:, to_idx, promo_piece]
            return base + jnp.where(is_promo[None, :], promo_bonus, jnp.zeros_like(promo_bonus))

    class FlaxHLGaussWDLValueHead(nn.Module):
        hl_gauss_bins: int
        compress_dim: int = 32
        trunk_dim: int = 256
        seq_len: int = 64
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(self, h: Any) -> tuple[Any, Any, Any]:
            bsz = h.shape[0]
            z = nn.Dense(
                self.compress_dim,
                use_bias=False,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="compress",
            )(h).reshape((bsz, self.seq_len * self.compress_dim))
            v_gate = nn.silu(
                nn.Dense(
                    self.trunk_dim,
                    use_bias=False,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    name="w_gate",
                )(z)
            )
            v_up = nn.Dense(
                self.trunk_dim,
                use_bias=False,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="w_up",
            )(z)
            v_down = nn.Dense(
                self.trunk_dim,
                use_bias=False,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="w_down",
            )(v_gate * v_up)
            trunk = FlaxRMSNorm(
                self.trunk_dim, dtype=self.dtype, param_dtype=self.param_dtype, name="norm"
            )(v_down)
            hl_gauss_logits = nn.Dense(
                self.hl_gauss_bins,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="hl_gauss_proj",
            )(trunk)
            wdl_logits = nn.Dense(
                3,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="wdl_proj",
            )(trunk)
            return hl_gauss_logits, wdl_logits, trunk

    class FlaxMovesLeftHead(nn.Module):
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(self, trunk: Any) -> Any:
            return nn.Dense(1, dtype=self.dtype, param_dtype=self.param_dtype, name="proj")(trunk)

    class FlaxMultiPlyPVHead(nn.Module):
        pv_horizon: int = 3
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(self, h: Any) -> Any:
            bsz, seq_len, _ = h.shape
            out = nn.Dense(
                self.pv_horizon * 2,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="proj",
            )(h)
            out = out.reshape((bsz, seq_len, self.pv_horizon, 2))
            return jnp.transpose(out, (0, 2, 3, 1))

    class FlaxLearnedHaltingGate(nn.Module):
        """Matches PyTorch ``heads.py:199-254`` verbatim: RMSNorm BEFORE mean, geometric halt_probs."""

        d_model: int
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(self, stacked_states: Any) -> tuple[Any, Any]:
            # stacked_states: (B, R, 64, d_model)
            normed = FlaxRMSNorm(
                self.d_model, dtype=self.dtype, param_dtype=self.param_dtype, name="norm"
            )(stacked_states)
            pooled = jnp.mean(normed, axis=-2)  # (B, R, d_model)
            hazards = jax.nn.sigmoid(
                nn.Dense(1, dtype=self.dtype, param_dtype=self.param_dtype, name="proj")(
                    pooled
                ).astype(jnp.float32)
            ).squeeze(-1)  # (B, R)

            bsz, n_loops = hazards.shape
            remaining = jnp.ones((bsz,), dtype=jnp.float32)
            halt_list: list[Any] = []
            surv_list: list[Any] = []
            for r in range(n_loops):
                if r == n_loops - 1:
                    p_halt = remaining
                    next_rem = jnp.zeros_like(remaining)
                else:
                    h_r = hazards[:, r]
                    p_halt = remaining * h_r
                    next_rem = remaining * (1.0 - h_r)
                halt_list.append(p_halt)
                surv_list.append(next_rem)
                remaining = next_rem
            return jnp.stack(halt_list, axis=1), jnp.stack(surv_list, axis=1)

    class FlaxLoopInputInjector(nn.Module):
        """Supports ``concat``, ``ortho_inj``, and ``dory_ngpt`` matching ``looped_model.py:145-183``."""

        d_model: int
        injection_type: str = "concat"
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(self, h: Any, e: Any) -> Any:
            if self.injection_type == "concat":
                return nn.Dense(
                    self.d_model,
                    use_bias=False,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    name="proj",
                )(jnp.concatenate([h, e], axis=-1))

            alpha = self.param(
                "alpha",
                lambda _k, shape, dt: jnp.full(shape, 0.25, dtype=dt),
                (self.d_model,),
                self.param_dtype,
            )
            if self.injection_type == "ortho_inj":
                h_f32 = h.astype(jnp.float32)
                h_unit = (
                    h_f32
                    * jax.lax.rsqrt(
                        jnp.maximum(jnp.sum(jnp.square(h_f32), axis=-1, keepdims=True), 1e-12)
                    )
                ).astype(h.dtype)
                dot = jnp.sum(e * h_unit, axis=-1, keepdims=True)
                e_orth = e - dot * h_unit
                proj = nn.Dense(
                    self.d_model,
                    use_bias=False,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    name="proj",
                )(e_orth)
                return h + alpha.astype(h.dtype) * proj

            # dory_ngpt: L2-normalized additive spherical reinjection
            h_f32 = h.astype(jnp.float32)
            e_f32 = e.astype(jnp.float32)
            h_norm = h_f32 * jax.lax.rsqrt(
                jnp.maximum(jnp.sum(jnp.square(h_f32), axis=-1, keepdims=True), 1e-12)
            )
            e_norm = e_f32 * jax.lax.rsqrt(
                jnp.maximum(jnp.sum(jnp.square(e_f32), axis=-1, keepdims=True), 1e-12)
            )
            alpha_c = jnp.clip(alpha.astype(jnp.float32), 0.0, 1.0)
            mixed = h_norm + alpha_c * (e_norm - h_norm)
            mixed_norm = mixed * jax.lax.rsqrt(
                jnp.maximum(jnp.sum(jnp.square(mixed), axis=-1, keepdims=True), 1e-12)
            )
            return mixed_norm.astype(h.dtype)

    class FlaxChessHeads(nn.Module):
        d_model: int
        num_policy_moves: int
        hl_gauss_bins: int
        pv_horizon: int = 3
        policy_head_type: str = "spatial_unshared"
        d_policy: int = 128
        value_compress_dim: int = 32
        value_trunk_dim: int = 256
        seq_len: int = 64
        dtype: Any = c_dtype
        param_dtype: Any = p_dtype

        @nn.compact
        def __call__(self, h: Any) -> dict[str, Any]:
            if self.policy_head_type == "lc0_attn":
                policy_logits = FlaxLc0AttentionPolicyHead(
                    self.d_model,
                    self.d_policy,
                    self.num_policy_moves,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    name="policy_head",
                )(h)
            else:
                policy_logits = FlaxSpatialUnsharedPolicyHead(
                    self.d_model,
                    self.num_policy_moves,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    name="policy_head",
                )(h)
            hl_gauss_logits, wdl_logits, trunk = FlaxHLGaussWDLValueHead(
                self.hl_gauss_bins,
                compress_dim=self.value_compress_dim,
                trunk_dim=self.value_trunk_dim,
                seq_len=self.seq_len,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="value_head",
            )(h)
            mlh = FlaxMovesLeftHead(
                dtype=self.dtype, param_dtype=self.param_dtype, name="mlh_head"
            )(trunk)
            pv_logits = FlaxMultiPlyPVHead(
                self.pv_horizon, dtype=self.dtype, param_dtype=self.param_dtype, name="pv_head"
            )(h)
            return {
                "policy_logits": policy_logits,
                "hl_gauss_logits": hl_gauss_logits,
                "wdl_logits": wdl_logits,
                "mlh": mlh,
                "pv_logits": pv_logits,
            }

    block_cls: Any = nn.remat(FlaxChessBlock) if remat_enabled else FlaxChessBlock

    class FlaxChessTransformer(nn.Module):
        cfg: Any

        @nn.compact
        def __call__(
            self,
            x: Any,
            *,
            return_all_loops: bool = False,
            train: bool = False,
        ) -> dict[str, Any]:
            del return_all_loops, train
            d_policy = (
                self.cfg.policy_head_dim
                if getattr(self.cfg, "policy_head_dim", None) is not None
                else self.cfg.smolgen_d_p
            )
            value_compress_dim = int(getattr(self.cfg, "value_compress_dim", 32))
            value_trunk_dim = int(getattr(self.cfg, "value_trunk_dim", 256))

            h = FlaxDualModeBoardEmbedder(
                self.cfg.d_model,
                self.cfg.seq_len,
                dtype=embed_head_dtype,
                param_dtype=p_dtype,
                name="embedder",
            )(x).astype(c_dtype)
            bias_type = getattr(self.cfg, "bias_type", "smolgen")
            shared_kernel = (
                FlaxSharedSmolgenProj(
                    self.cfg.smolgen_d_p,
                    self.cfg.seq_len * self.cfg.seq_len,
                    param_dtype=p_dtype,
                    name="shared_smolgen_proj",
                )()
                if bias_type in ("smolgen", "smolgen_gab")
                else None
            )

            block_max_logits: dict[str, Any] = {}
            overall_max = jnp.asarray(0.0, dtype=jnp.float32)
            for i in range(self.cfg.n_layers):
                bname = f"blocks_{i}"
                h, b_max = block_cls(
                    d_model=self.cfg.d_model,
                    n_heads=self.cfg.n_heads,
                    d_ff=self.cfg.d_ff,
                    c_h=self.cfg.smolgen_c_h,
                    d_g=self.cfg.smolgen_d_g,
                    d_p=self.cfg.smolgen_d_p,
                    use_qk_norm=self.cfg.use_qk_norm,
                    bias_type=bias_type,
                    layer_depth=self.cfg.n_layers,
                    seq_len_full=self.cfg.seq_len,
                    dtype=c_dtype,
                    param_dtype=p_dtype,
                    name=bname,
                )(h, shared_kernel)
                block_max_logits[bname] = b_max
                overall_max = jnp.maximum(overall_max, b_max)

            h = FlaxRMSNorm(
                self.cfg.d_model,
                dtype=embed_head_dtype,
                param_dtype=p_dtype,
                name="final_norm",
            )(h.astype(embed_head_dtype))
            outputs = FlaxChessHeads(
                self.cfg.d_model,
                self.cfg.num_policy_moves,
                self.cfg.hl_gauss_bins,
                self.cfg.pv_horizon,
                policy_head_type=getattr(self.cfg, "policy_head_type", "spatial_unshared"),
                d_policy=d_policy,
                value_compress_dim=value_compress_dim,
                value_trunk_dim=value_trunk_dim,
                seq_len=self.cfg.seq_len,
                dtype=embed_head_dtype,
                param_dtype=p_dtype,
                name="heads",
            )(h)
            outputs["max_attn_logit"] = overall_max
            outputs["block_max_attn_logits"] = block_max_logits
            return outputs

    class FlaxLoopChessTransformer(nn.Module):
        """Flax LoopChess with ``setup()`` + ``nn.scan`` + ``nn.remat`` & 1:1 PyTorch key parity."""

        cfg: Any

        def setup(self) -> None:
            bias_type = getattr(self.cfg, "bias_type", "smolgen")
            total_depth = max(self.cfg.n_prelude + self.cfg.n_core + self.cfg.n_coda, 1)
            d_policy = (
                self.cfg.policy_head_dim
                if getattr(self.cfg, "policy_head_dim", None) is not None
                else self.cfg.smolgen_d_p
            )
            value_compress_dim = int(getattr(self.cfg, "value_compress_dim", 32))
            value_trunk_dim = int(getattr(self.cfg, "value_trunk_dim", 256))
            regime = getattr(self.cfg, "loop_regime", "ouro_halt")
            # For scanned regimes, nn.remat wraps the entire loop iteration inside nn.scan;
            # for shape-varying mor_expert_choice, remat wraps individual blocks.
            loop_block_cls: Any = block_cls if regime == "mor_expert_choice" else FlaxChessBlock

            self.embedder = FlaxDualModeBoardEmbedder(
                self.cfg.d_model,
                self.cfg.seq_len,
                dtype=embed_head_dtype,
                param_dtype=p_dtype,
                name="embedder",
            )
            self.shared_smolgen_proj = (
                FlaxSharedSmolgenProj(
                    self.cfg.smolgen_d_p,
                    self.cfg.seq_len * self.cfg.seq_len,
                    param_dtype=p_dtype,
                    name="shared_smolgen_proj",
                )
                if bias_type in ("smolgen", "smolgen_gab")
                else None
            )
            self.prelude_blocks = [
                block_cls(
                    d_model=self.cfg.d_model,
                    n_heads=self.cfg.n_heads,
                    d_ff=self.cfg.d_ff,
                    c_h=self.cfg.smolgen_c_h,
                    d_g=self.cfg.smolgen_d_g,
                    d_p=self.cfg.smolgen_d_p,
                    use_qk_norm=self.cfg.use_qk_norm,
                    bias_type=bias_type,
                    layer_depth=total_depth,
                    seq_len_full=self.cfg.seq_len,
                    dtype=c_dtype,
                    param_dtype=p_dtype,
                    name=f"prelude_blocks_{i}",
                )
                for i in range(self.cfg.n_prelude)
            ]
            self.core_blocks = [
                loop_block_cls(
                    d_model=self.cfg.d_model,
                    n_heads=self.cfg.n_heads,
                    d_ff=self.cfg.d_ff,
                    c_h=self.cfg.smolgen_c_h,
                    d_g=self.cfg.smolgen_d_g,
                    d_p=self.cfg.smolgen_d_p,
                    use_qk_norm=self.cfg.use_qk_norm,
                    bias_type=bias_type,
                    layer_depth=total_depth,
                    seq_len_full=self.cfg.seq_len,
                    dtype=c_dtype,
                    param_dtype=p_dtype,
                    name=f"core_blocks_{i}",
                )
                for i in range(self.cfg.n_core)
            ]
            self.coda_blocks = [
                loop_block_cls(
                    d_model=self.cfg.d_model,
                    n_heads=self.cfg.n_heads,
                    d_ff=self.cfg.d_ff,
                    c_h=self.cfg.smolgen_c_h,
                    d_g=self.cfg.smolgen_d_g,
                    d_p=self.cfg.smolgen_d_p,
                    use_qk_norm=self.cfg.use_qk_norm,
                    bias_type=bias_type,
                    layer_depth=total_depth,
                    seq_len_full=self.cfg.seq_len,
                    dtype=c_dtype,
                    param_dtype=p_dtype,
                    name=f"coda_blocks_{i}",
                )
                for i in range(self.cfg.n_coda)
            ]
            self.final_norm = FlaxRMSNorm(
                self.cfg.d_model,
                dtype=embed_head_dtype,
                param_dtype=p_dtype,
                name="final_norm",
            )
            self.heads = FlaxChessHeads(
                self.cfg.d_model,
                self.cfg.num_policy_moves,
                self.cfg.hl_gauss_bins,
                self.cfg.pv_horizon,
                policy_head_type=getattr(self.cfg, "policy_head_type", "spatial_unshared"),
                d_policy=d_policy,
                value_compress_dim=value_compress_dim,
                value_trunk_dim=value_trunk_dim,
                seq_len=self.cfg.seq_len,
                dtype=embed_head_dtype,
                param_dtype=p_dtype,
                name="heads",
            )
            self.mor_router = (
                nn.Dense(1, dtype=c_dtype, param_dtype=p_dtype, name="mor_router")
                if regime == "mor_expert_choice"
                else None
            )
            self.halting_gate = (
                FlaxLearnedHaltingGate(
                    self.cfg.d_model,
                    dtype=embed_head_dtype,
                    param_dtype=p_dtype,
                    name="halting_gate",
                )
                if regime == "ouro_halt"
                else None
            )
            self.input_injector = (
                FlaxLoopInputInjector(
                    self.cfg.d_model,
                    injection_type=getattr(self.cfg, "injection_type", "concat"),
                    dtype=c_dtype,
                    param_dtype=p_dtype,
                    name="input_injector",
                )
                if regime == "huginn_dory"
                else None
            )
            self.loop_res_scales = (
                self.param(
                    "loop_res_scales",
                    nn.initializers.ones,
                    (self.cfg.max_loops, self.cfg.d_model),
                    p_dtype,
                )
                if regime == "uploop_loopres"
                else None
            )
            self.loop_embed = (
                nn.Embed(
                    self.cfg.max_loops,
                    self.cfg.d_model,
                    embedding_init=nn.initializers.zeros,
                    dtype=c_dtype,
                    param_dtype=p_dtype,
                    name="loop_embed",
                )
                if regime == "uploop_loopres"
                else None
            )

        def _get_shared_kernel(self) -> Any:
            return self.shared_smolgen_proj() if self.shared_smolgen_proj is not None else None

        def _run_core_blocks_pure(
            self,
            h_state: Any,
            shared_kernel: Any,
            active_indices: Any | None = None,
        ) -> tuple[Any, Any]:
            cur = h_state
            max_list: list[Any] = []
            for blk in self.core_blocks:
                cur, b_max = blk(cur, shared_kernel, active_indices=active_indices)
                max_list.append(b_max)
            core_maxes = (
                jnp.stack(max_list, axis=0) if max_list else jnp.zeros((0,), dtype=jnp.float32)
            )
            return cur, core_maxes

        def _run_coda_pure(
            self,
            h_state: Any,
            shared_kernel: Any,
        ) -> tuple[dict[str, Any], Any]:
            cur_c = h_state
            max_list: list[Any] = []
            for cblk in self.coda_blocks:
                cur_c, c_max = cblk(cur_c, shared_kernel)
                max_list.append(c_max)
            coda_maxes = (
                jnp.stack(max_list, axis=0) if max_list else jnp.zeros((0,), dtype=jnp.float32)
            )
            h_head = self.final_norm(cur_c.astype(embed_head_dtype))
            return self.heads(h_head), coda_maxes

        def __call__(
            self,
            x: Any,
            *,
            return_all_loops: bool = False,
            train: bool = False,
        ) -> dict[str, Any]:
            bsz = x.shape[0]
            regime = getattr(self.cfg, "loop_regime", "ouro_halt")

            h = self.embedder(x).astype(c_dtype)
            shared_kernel = self._get_shared_kernel()

            block_max_logits: dict[str, Any] = {}
            overall_max = jnp.asarray(0.0, dtype=jnp.float32)

            for i, pblk in enumerate(self.prelude_blocks):
                bname = f"prelude_blocks_{i}"
                h, b_max = pblk(h, shared_kernel)
                block_max_logits[bname] = b_max
                overall_max = jnp.maximum(overall_max, b_max)

            e = h
            schedule = (
                self.cfg.mor_schedule
                if regime == "mor_expert_choice" and self.cfg.mor_schedule
                else (64,) * self.cfg.default_loops
            )
            r_total = len(schedule)
            detach_before = (
                r_total - self.cfg.bptt_k
                if (train and regime == "huginn_dory" and r_total > self.cfg.bptt_k)
                else 0
            )
            eval_each_loop = bool(return_all_loops and regime == "ouro_halt")

            # Use direct Python unroll ONLY during parameter initialization (so every
            # submodule in setup() initializes directly in self's scope) or for
            # shape-varying mor_expert_choice schedules.
            if self.is_initializing() or regime == "mor_expert_choice":
                loop_states: list[Any] = []
                loop_outputs: list[dict[str, Any]] = []
                core_max_acc: Any | None = None
                coda_max_acc: Any | None = None

                for loop_idx, k_r in enumerate(schedule):
                    if regime == "huginn_dory" and self.input_injector is not None:
                        cur = self.input_injector(h, e)
                        h, step_core_maxes = self._run_core_blocks_pure(cur, shared_kernel)
                    elif regime == "mor_expert_choice" and self.mor_router is not None:
                        scores = jax.nn.sigmoid(
                            self.mor_router(h).squeeze(-1).astype(jnp.float32)
                        ).astype(h.dtype)
                        if k_r >= 64:
                            cur, step_core_maxes = self._run_core_blocks_pure(h, shared_kernel)
                            h = h + (cur - h) * scores[..., None]
                        else:
                            top_scores, top_idx = jax.lax.top_k(scores, int(k_r))
                            gates = top_scores[..., None]
                            batch_idx = jnp.arange(bsz)[:, None]
                            active = h[batch_idx, top_idx]
                            cur, step_core_maxes = self._run_core_blocks_pure(
                                active, shared_kernel, active_indices=top_idx
                            )
                            h = h.at[batch_idx, top_idx].add(gates * (cur - active))
                    elif (
                        regime == "uploop_loopres"
                        and self.loop_res_scales is not None
                        and self.loop_embed is not None
                    ):
                        r_clamped = min(loop_idx, self.cfg.max_loops - 1)
                        h_in = (
                            h
                            + self.loop_embed(jnp.asarray(r_clamped, dtype=jnp.int32))[
                                None, None, :
                            ]
                        )
                        cur, step_core_maxes = self._run_core_blocks_pure(h_in, shared_kernel)
                        scale = jnp.asarray(self.loop_res_scales, dtype=h.dtype)[r_clamped][
                            None, None, :
                        ]
                        h = h + scale * (cur - h)
                    else:
                        h, step_core_maxes = self._run_core_blocks_pure(h, shared_kernel)

                    core_max_acc = (
                        step_core_maxes
                        if core_max_acc is None
                        else jnp.maximum(core_max_acc, step_core_maxes)
                    )
                    if detach_before > 0 and loop_idx == detach_before - 1:
                        h = jax.lax.stop_gradient(h)
                    loop_states.append(h)
                    if eval_each_loop:
                        out_r, step_coda_maxes = self._run_coda_pure(h, shared_kernel)
                        coda_max_acc = (
                            step_coda_maxes
                            if coda_max_acc is None
                            else jnp.maximum(coda_max_acc, step_coda_maxes)
                        )
                        loop_outputs.append(out_r)

                if loop_outputs:
                    outputs = dict(loop_outputs[-1])
                    outputs["loop_outputs"] = loop_outputs
                else:
                    outputs, coda_max_acc = self._run_coda_pure(h, shared_kernel)

                if core_max_acc is not None:
                    for i in range(self.cfg.n_core):
                        block_max_logits[f"core_blocks_{i}"] = core_max_acc[i]
                        overall_max = jnp.maximum(overall_max, core_max_acc[i])
                if coda_max_acc is not None:
                    for i in range(self.cfg.n_coda):
                        block_max_logits[f"coda_blocks_{i}"] = coda_max_acc[i]
                        overall_max = jnp.maximum(overall_max, coda_max_acc[i])

                if regime == "ouro_halt" and self.halting_gate is not None:
                    stacked_states = jnp.stack(loop_states, axis=1).astype(embed_head_dtype)
                    halt_probs, _ = self.halting_gate(stacked_states)
                    outputs["halt_probs"] = halt_probs

                outputs["max_attn_logit"] = overall_max
                outputs["block_max_attn_logits"] = block_max_logits
                return outputs

            # Scanned + rematerialized recurrent core execution (eliminates R-way HLO
            # unrolling and host-RAM OOM on TPU v5e-8 while preserving exact param keys).
            def _make_scan(step_fn: Any) -> Any:
                target = nn.remat(step_fn, prevent_cse=False) if remat_enabled else step_fn
                return nn.scan(
                    target,
                    variable_broadcast="params",
                    split_rngs={"params": False},
                    in_axes=0,
                    out_axes=0,
                )

            coda_max_per_block: Any
            if regime == "huginn_dory" and self.input_injector is not None:

                def _huginn_step(
                    mdl: FlaxLoopChessTransformer,
                    carry: tuple[Any, Any],
                    _step_x: Any,
                ) -> tuple[tuple[Any, Any], Any]:
                    h_cur, e_cur = carry
                    sk = mdl._get_shared_kernel()
                    cur = mdl.input_injector(h_cur, e_cur)
                    h_next, core_maxes = mdl._run_core_blocks_pure(cur, sk)
                    return (h_next, e_cur), core_maxes

                huginn_scan = _make_scan(_huginn_step)
                if detach_before > 0:
                    (h_mid, _), cm1 = huginn_scan(
                        self, (h, e), jnp.arange(detach_before, dtype=jnp.int32)
                    )
                    h_mid = jax.lax.stop_gradient(h_mid)
                    (h, _), cm2 = huginn_scan(
                        self, (h_mid, e), jnp.arange(detach_before, r_total, dtype=jnp.int32)
                    )
                    core_max_per_block = jnp.maximum(jnp.max(cm1, axis=0), jnp.max(cm2, axis=0))
                else:
                    (h, _), cm_all = huginn_scan(self, (h, e), jnp.arange(r_total, dtype=jnp.int32))
                    core_max_per_block = jnp.max(cm_all, axis=0)
                outputs, coda_max_per_block = self._run_coda_pure(h, shared_kernel)

            elif (
                regime == "uploop_loopres"
                and self.loop_res_scales is not None
                and self.loop_embed is not None
            ):

                def _uploop_step(
                    mdl: FlaxLoopChessTransformer,
                    h_cur: Any,
                    r_clamped: Any,
                ) -> tuple[Any, Any]:
                    sk = mdl._get_shared_kernel()
                    h_in = h_cur + mdl.loop_embed(r_clamped)[None, None, :]
                    cur, core_maxes = mdl._run_core_blocks_pure(h_in, sk)
                    scale = jnp.asarray(mdl.loop_res_scales, dtype=h_cur.dtype)[r_clamped][
                        None, None, :
                    ]
                    h_next = h_cur + scale * (cur - h_cur)
                    return h_next, core_maxes

                xs_r = jnp.minimum(jnp.arange(r_total, dtype=jnp.int32), self.cfg.max_loops - 1)
                h, cm_all = _make_scan(_uploop_step)(self, h, xs_r)
                core_max_per_block = jnp.max(cm_all, axis=0)
                outputs, coda_max_per_block = self._run_coda_pure(h, shared_kernel)

            else:
                # ouro_halt / default recurrent scan
                xs_steps = jnp.arange(r_total, dtype=jnp.int32)
                if eval_each_loop:

                    def _ouro_step_with_coda(
                        mdl: FlaxLoopChessTransformer,
                        h_cur: Any,
                        _step_x: Any,
                    ) -> tuple[Any, tuple[Any, Any, Any, dict[str, Any]]]:
                        sk = mdl._get_shared_kernel()
                        h_next, core_maxes = mdl._run_core_blocks_pure(h_cur, sk)
                        out_r, coda_maxes = mdl._run_coda_pure(h_next, sk)
                        return h_next, (h_next, core_maxes, coda_maxes, out_r)

                    h, (scanned_h, cm_all, coda_all, scanned_out) = _make_scan(
                        _ouro_step_with_coda
                    )(self, h, xs_steps)
                    core_max_per_block = jnp.max(cm_all, axis=0)
                    coda_max_per_block = jnp.max(coda_all, axis=0)
                    outputs = {k: v[-1] for k, v in scanned_out.items()}
                    outputs["loop_outputs"] = scanned_out
                else:

                    def _ouro_step_no_coda(
                        mdl: FlaxLoopChessTransformer,
                        h_cur: Any,
                        _step_x: Any,
                    ) -> tuple[Any, tuple[Any, Any]]:
                        sk = mdl._get_shared_kernel()
                        h_next, core_maxes = mdl._run_core_blocks_pure(h_cur, sk)
                        return h_next, (h_next, core_maxes)

                    h, (scanned_h, cm_all) = _make_scan(_ouro_step_no_coda)(self, h, xs_steps)
                    core_max_per_block = jnp.max(cm_all, axis=0)
                    outputs, coda_max_per_block = self._run_coda_pure(h, shared_kernel)

                if regime == "ouro_halt" and self.halting_gate is not None:
                    stacked_states = jnp.swapaxes(scanned_h, 0, 1).astype(embed_head_dtype)
                    halt_probs, _ = self.halting_gate(stacked_states)
                    outputs["halt_probs"] = halt_probs

            for i in range(self.cfg.n_core):
                block_max_logits[f"core_blocks_{i}"] = core_max_per_block[i]
                overall_max = jnp.maximum(overall_max, core_max_per_block[i])
            for i in range(self.cfg.n_coda):
                block_max_logits[f"coda_blocks_{i}"] = coda_max_per_block[i]
                overall_max = jnp.maximum(overall_max, coda_max_per_block[i])

            outputs["max_attn_logit"] = overall_max
            outputs["block_max_attn_logits"] = block_max_logits
            return outputs

    if is_looped:
        return FlaxLoopChessTransformer(model_config)
    return FlaxChessTransformer(model_config)


def _scale_by_moonlight_muon(
    jax: Any,
    jnp: Any,
    optax: Any,
    *,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    eps: float = 1e-7,
) -> Any:
    """Pure-JAX Moonlight Muon (5-step BF16 Newton-Schulz via ``fori_loop`` + RMS scaling)."""

    def init_fn(params: Any) -> Any:
        return jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.bfloat16), params)

    def _orth_2d(g: Any) -> Any:
        if g.ndim != 2:
            return g.astype(jnp.float32)
        m, n = g.shape
        x = g.astype(jnp.bfloat16)
        tall = m > n
        if tall:
            x = x.T
        norm = jnp.linalg.norm(x.astype(jnp.float32)).astype(jnp.bfloat16)
        x = x / (norm + jnp.asarray(eps, dtype=jnp.bfloat16))
        a = jnp.asarray(3.4445, dtype=jnp.bfloat16)
        b = jnp.asarray(-4.7750, dtype=jnp.bfloat16)
        c = jnp.asarray(2.0315, dtype=jnp.bfloat16)

        def _ns_body(_i: Any, cur_x: Any) -> Any:
            gram = cur_x @ cur_x.T
            poly = b * gram + c * (gram @ gram)
            return a * cur_x + poly @ cur_x

        lax_mod = getattr(jax, "lax", None)
        if lax_mod is not None and hasattr(lax_mod, "fori_loop"):
            x = lax_mod.fori_loop(0, ns_steps, _ns_body, x)
        else:
            for _ in range(ns_steps):
                x = _ns_body(0, x)

        if tall:
            x = x.T
        rms_scale = 0.2 * math.sqrt(max(m, n))
        return x.astype(jnp.float32) * rms_scale

    def update_fn(updates: Any, state: Any, params: Any = None) -> tuple[Any, Any]:
        del params

        def _update_buf(g: Any, buf: Any) -> Any:
            return (momentum * buf.astype(jnp.float32) + g.astype(jnp.float32)).astype(jnp.bfloat16)

        def _update_orth(g: Any, new_buf: Any) -> Any:
            g_f32 = g.astype(jnp.float32)
            b_f32 = new_buf.astype(jnp.float32)
            g_eff = (g_f32 + momentum * b_f32) if nesterov else b_f32
            return _orth_2d(g_eff)

        new_state = jax.tree_util.tree_map(_update_buf, updates, state)
        new_updates = jax.tree_util.tree_map(_update_orth, updates, new_state)
        return new_updates, new_state

    return optax.GradientTransformation(init_fn, update_fn)


def _build_wsd_schedule_fn(
    config: JAXTrainConfig,
    base_lr: float,
    jnp: Any,
    start_step_offset: int = 0,
) -> Callable[[Any], Any]:
    """Warmup-Stable-Cosine-Cooldown WSD learning rate schedule."""
    decay_start = max(config.warmup_steps, config.total_steps - config.cooldown_steps)

    def schedule_fn(step: Any) -> Any:
        s = step.astype(jnp.float32) + float(start_step_offset)
        warm = (s + 1.0) / max(1.0, float(config.warmup_steps))
        progress = jnp.clip(
            (s - float(decay_start)) / max(1.0, float(config.cooldown_steps)), 0.0, 1.0
        )
        cool = config.min_lr_ratio + (1.0 - config.min_lr_ratio) * 0.5 * (
            1.0 + jnp.cos(jnp.pi * progress)
        )
        mult = jnp.where(
            s < float(config.warmup_steps),
            warm,
            jnp.where(s < float(decay_start), 1.0, cool),
        )
        return base_lr * mult

    return schedule_fn


def build_jax_optimizer(
    config: JAXTrainConfig,
    params: Any,
    *,
    start_step_offset: int = 0,
) -> Any:
    """Build Gate-K4 optimizer: global grad clip + 3-group Moonlight Muon / AdamW."""
    jax, jnp, _, optax = _require_jax_stack()

    muon_lr = _build_wsd_schedule_fn(config, config.lr_muon, jnp, start_step_offset)
    adamw_lr = _build_wsd_schedule_fn(config, config.lr_adamw, jnp, start_step_offset)

    # Always use pure BF16-momentum Moonlight Muon chained directly inside our outer
    # optax.multi_transform (never nesting full hybrid optax.contrib.muon) so that
    # Optax MaskedNode partitioning, BF16 momentum memory, and PyTorch muon.py parity
    # are guaranteed across all Optax versions.
    muon_tx = optax.chain(
        _scale_by_moonlight_muon(jax, jnp, optax, momentum=0.95, nesterov=True, ns_steps=5),
        optax.add_decayed_weights(config.weight_decay),
        optax.scale_by_learning_rate(muon_lr),
    )

    adamw_decay_tx = optax.adamw(
        learning_rate=adamw_lr, b1=0.9, b2=0.95, weight_decay=config.weight_decay
    )
    adamw_nodecay_tx = optax.adamw(learning_rate=adamw_lr, b1=0.9, b2=0.95, weight_decay=0.0)

    def _label_tree(tree: Any, path: str = "") -> Any:
        if isinstance(tree, Mapping):
            return {k: _label_tree(v, f"{path}.{k}" if path else str(k)) for k, v in tree.items()}
        return classify_param_group(path, tuple(tree.shape))

    labels = _label_tree(params)
    return optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.multi_transform(
            {
                "muon": muon_tx,
                "adamw_decay": adamw_decay_tx,
                "adamw_nodecay": adamw_nodecay_tx,
            },
            labels,
        ),
    )


def _compute_multitask_loss_jax(
    out: Mapping[str, Any],
    batch: Mapping[str, Any],
    *,
    hl_gauss_bins: int,
    hl_gauss_sigma: float,
    mlh_max_plies: int,
    pv_horizon: int,
    move_from_sq: Any,
    move_to_sq: Any,
    jax: Any,
    jnp: Any,
    optax: Any,
    lambda_hl: float = 0.5,
    lambda_wdl: float = 0.25,
    lambda_mlh: float = 0.05,
    lambda_pv: float = 0.20,
    pv_gamma: float = 0.7,
    ouro_beta: float = 0.01,
) -> tuple[Any, dict[str, Any]]:
    """Compute exact 5-head multi-task (+ Ouro deep supervision) loss in FP32."""
    target_move = batch["target_move"].astype(jnp.int32)
    wdl_wd = batch["wdl_wd"].astype(jnp.float32) / float(WDL_SCALE)
    w_p = wdl_wd[:, 0]
    d_p = wdl_wd[:, 1]
    l_p = jnp.clip(1.0 - w_p - d_p, 0.0, 1.0)
    wdl_targets = jnp.stack((w_p, d_p, l_p), axis=-1)

    win_prob_01 = cp_to_win_prob_01_jax(batch["cp_eval"])
    hl_targets = hl_gauss_targets_jax(win_prob_01, num_bins=hl_gauss_bins, sigma=hl_gauss_sigma)

    mlh_plies = batch["mlh_plies"].astype(jnp.int32)
    valid_mlh = (mlh_plies >= 0) & (mlh_plies < UNLABELED_MLH)
    mlh_valid_count = jnp.maximum(jnp.sum(valid_mlh.astype(jnp.float32)), 1.0)
    target_mlh = jnp.log1p(jnp.clip(mlh_plies.astype(jnp.float32), 0.0, float(mlh_max_plies)))

    pv_moves = batch["pv_moves"].astype(jnp.int32)

    def _single_head_losses(head_out: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
        pol_logits = head_out["policy_logits"].astype(jnp.float32)
        pol_loss = jnp.mean(
            optax.softmax_cross_entropy_with_integer_labels(pol_logits, target_move)
        )

        hl_lp = jax.nn.log_softmax(head_out["hl_gauss_logits"].astype(jnp.float32), axis=-1)
        hl_loss = jnp.mean(-jnp.sum(hl_targets * hl_lp, axis=-1))

        wdl_lp = jax.nn.log_softmax(head_out["wdl_logits"].astype(jnp.float32), axis=-1)
        wdl_loss = jnp.mean(-jnp.sum(wdl_targets * wdl_lp, axis=-1))

        pred_mlh = head_out["mlh"].astype(jnp.float32).squeeze(-1)
        diff = jnp.abs(pred_mlh - target_mlh)
        smooth_l1 = jnp.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)
        mlh_loss = jnp.sum(jnp.where(valid_mlh, smooth_l1, 0.0)) / mlh_valid_count

        pv_logits = head_out["pv_logits"].astype(jnp.float32)  # (B, K, 2, 64)
        horizon = min(pv_horizon, pv_moves.shape[1])
        pv_loss = jnp.asarray(0.0, dtype=jnp.float32)
        for k in range(horizon):
            moves_k = pv_moves[:, k]
            valid_k = (moves_k >= 0) & (moves_k < VOCAB_SIZE)
            valid_k_count = jnp.maximum(jnp.sum(valid_k.astype(jnp.float32)), 1.0)
            safe_idx = jnp.where(valid_k, moves_k, 0)
            loss_from = optax.softmax_cross_entropy_with_integer_labels(
                pv_logits[:, k, 0, :], move_from_sq[safe_idx]
            )
            loss_to = optax.softmax_cross_entropy_with_integer_labels(
                pv_logits[:, k, 1, :], move_to_sq[safe_idx]
            )
            pv_k_mean = (
                jnp.sum(jnp.where(valid_k, 0.5 * (loss_from + loss_to), 0.0)) / valid_k_count
            )
            pv_loss = pv_loss + (pv_gamma**k) * pv_k_mean

        total_scalar = (
            pol_loss
            + lambda_hl * hl_loss
            + lambda_wdl * wdl_loss
            + lambda_mlh * mlh_loss
            + lambda_pv * pv_loss
        )
        comps = {
            "pol_loss": pol_loss,
            "hl_loss": hl_loss,
            "wdl_loss": wdl_loss,
            "mlh_loss": mlh_loss,
            "pv_loss": pv_loss,
        }
        return total_scalar, comps

    if "loop_outputs" in out and "halt_probs" in out:
        loop_outputs = out["loop_outputs"]
        if isinstance(loop_outputs, Mapping):
            losses_r, comps_r = jax.lax.map(_single_head_losses, loop_outputs)
            last_comps = {k: v[-1] for k, v in comps_r.items()}
        else:
            per_loop_losses: list[Any] = []
            last_comps = {}
            for out_r in loop_outputs:
                l_r, comps_r = _single_head_losses(out_r)
                per_loop_losses.append(l_r)
                last_comps = comps_r
            losses_r = jnp.stack(per_loop_losses, axis=-1)  # (R,)
        probs = jnp.clip(out["halt_probs"].astype(jnp.float32), 1e-8, 1.0)
        probs = probs / jnp.sum(probs, axis=-1, keepdims=True)
        expected_loss = jnp.mean(jnp.sum(probs * losses_r[None, :], axis=-1))
        entropy = -jnp.mean(jnp.sum(probs * jnp.log(probs), axis=-1))
        total_loss = expected_loss - ouro_beta * entropy
        r_idx = jnp.arange(1, probs.shape[-1] + 1, dtype=jnp.float32)[None, :]
        mean_loops = jnp.mean(jnp.sum(probs * r_idx, axis=-1))
        comps = last_comps
    else:
        total_loss, comps = _single_head_losses(out)
        mean_loops = jnp.asarray(1.0, dtype=jnp.float32)

    final_pol = out["policy_logits"].astype(jnp.float32)
    top1 = jnp.mean((jnp.argmax(final_pol, axis=-1) == target_move).astype(jnp.float32))
    top5_idx = jax.lax.top_k(final_pol, 5)[1]
    top5 = jnp.mean(jnp.any(top5_idx == target_move[:, None], axis=-1).astype(jnp.float32))

    metrics = {
        "loss": total_loss,
        "pol_loss": comps["pol_loss"],
        "hl_loss": comps["hl_loss"],
        "wdl_loss": comps["wdl_loss"],
        "mlh_loss": comps["mlh_loss"],
        "pv_loss": comps["pv_loss"],
        "top1": top1,
        "top5": top5,
        "mean_loops": mean_loops,
        "max_attn_logit": out.get("max_attn_logit", jnp.asarray(0.0, dtype=jnp.float32)),
        "block_max_attn_logits": out.get("block_max_attn_logits", {}),
    }
    return total_loss, metrics


def _get_shard_map(jax: Any) -> Any:
    """Resolve ``jax.shard_map`` (JAX >= 0.8) with fallback to ``jax.experimental.shard_map``."""
    if hasattr(jax, "shard_map"):
        return jax.shard_map
    from jax.experimental.shard_map import shard_map

    return shard_map


def make_sharded_train_step(
    model: Any,
    tx: Any,
    mesh: Any,
    *,
    model_cfg: Any = None,
    compute_dtype: Any = None,
    qk_clip_tau: float = 100.0,
    grad_accum_steps: int = 1,
) -> Any:
    """Create a 8-chip SPMD ``shard_map`` + ``jit`` TPU training step with on-TPU unpack, grad accum & QK-Clip."""
    if grad_accum_steps <= 0:
        raise ValueError(f"grad_accum_steps must be positive, got {grad_accum_steps}")
    jax, jnp, _, optax = _require_jax_stack()
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    from chessfm.chess_transformer.move_vocab import MOVE_FROM_SQ, MOVE_TO_SQ

    shard_map_fn = _get_shard_map(jax)
    c_dtype = jnp.bfloat16 if compute_dtype is None else compute_dtype
    unpack_dtype = (
        jnp.float32 if bool(getattr(model_cfg, "fp32_embed_and_heads", False)) else c_dtype
    )
    hl_bins = int(getattr(model_cfg, "hl_gauss_bins", 128))
    hl_sigma = float(getattr(model_cfg, "hl_gauss_sigma", 0.75 / 128))
    mlh_max = int(getattr(model_cfg, "mlh_max_plies", 200))
    pv_h = int(getattr(model_cfg, "pv_horizon", 3))
    from_sq_np = np.asarray(MOVE_FROM_SQ, dtype=np.int32)
    to_sq_np = np.asarray(MOVE_TO_SQ, dtype=np.int32)
    accum_steps = int(grad_accum_steps)

    def _local_step(params: Any, opt_state: Any, batch: Mapping[str, Any]) -> Any:
        from_sq_arr = jnp.asarray(from_sq_np)
        to_sq_arr = jnp.asarray(to_sq_np)

        def _micro_grad(micro_batch: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
            x = unpack_chesspos64_jax(
                micro_batch["board_nibbles"],
                micro_batch["meta_flags"],
                micro_batch["ep_square"],
                micro_batch["rule50"],
                dtype=unpack_dtype,
            )

            def loss_fn(p: Any) -> tuple[Any, dict[str, Any]]:
                out = model.apply(p, x, return_all_loops=True, train=True)
                return _compute_multitask_loss_jax(
                    out,
                    micro_batch,
                    hl_gauss_bins=hl_bins,
                    hl_gauss_sigma=hl_sigma,
                    mlh_max_plies=mlh_max,
                    pv_horizon=pv_h,
                    move_from_sq=from_sq_arr,
                    move_to_sq=to_sq_arr,
                    jax=jax,
                    jnp=jnp,
                    optax=optax,
                )

            (_, aux_micro), g_micro = jax.value_and_grad(loss_fn, has_aux=True)(params)
            return g_micro, aux_micro

        if accum_steps == 1:
            grads, aux = _micro_grad(batch)
        else:
            b_local = int(batch["board_nibbles"].shape[0])
            if b_local % accum_steps != 0:
                raise ValueError(
                    f"Per-device batch size ({b_local}) must be divisible by "
                    f"grad_accum_steps ({accum_steps})"
                )
            b_micro = b_local // accum_steps
            micro_batches = {
                k: v.reshape((accum_steps, b_micro, *v.shape[1:])) for k, v in batch.items()
            }
            init_grads = jax.tree_util.tree_map(jnp.zeros_like, params)

            def _accum_body(
                grad_acc: Any, micro_b: Mapping[str, Any]
            ) -> tuple[Any, dict[str, Any]]:
                g_micro, aux_micro = _micro_grad(micro_b)
                return jax.tree_util.tree_map(jnp.add, grad_acc, g_micro), aux_micro

            grad_sum, aux_stacked = jax.lax.scan(_accum_body, init_grads, micro_batches)
            inv_accum = jnp.asarray(1.0 / float(accum_steps), dtype=jnp.float32)
            grads = jax.tree_util.tree_map(lambda g: g * inv_accum.astype(g.dtype), grad_sum)
            aux = {
                k: (
                    jax.tree_util.tree_map(lambda a: jnp.max(a, axis=0), v)
                    if k in ("block_max_attn_logits", "max_attn_logit")
                    else jnp.mean(v, axis=0)
                )
                for k, v in aux_stacked.items()
            }

        grads = jax.lax.pmean(grads, axis_name="data")

        block_max = jax.lax.pmax(aux["block_max_attn_logits"], axis_name="data")
        max_attn = jax.lax.pmax(aux["max_attn_logit"], axis_name="data")
        scalar_metrics = {
            k: jax.lax.pmean(v, axis_name="data")
            for k, v in aux.items()
            if k not in ("block_max_attn_logits", "max_attn_logit")
        }
        scalar_metrics["max_attn_logit"] = max_attn

        updates, new_opt_state = tx.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)

        if qk_clip_tau > 0.0 and block_max and isinstance(new_params, Mapping):
            p_root = dict(new_params["params"])
            for bname, s_max in block_max.items():
                if (
                    bname in p_root
                    and isinstance(p_root[bname], Mapping)
                    and "qkv_proj" in p_root[bname]
                    and "kernel" in p_root[bname]["qkv_proj"]
                ):
                    blk_dict = dict(p_root[bname])
                    qkv_dict = dict(blk_dict["qkv_proj"])
                    kernel = qkv_dict["kernel"]
                    qk_cols = (2 * kernel.shape[1]) // 3
                    gamma = jnp.where(
                        s_max > qk_clip_tau,
                        jnp.sqrt(qk_clip_tau / jnp.maximum(s_max, qk_clip_tau)),
                        1.0,
                    ).astype(kernel.dtype)
                    qkv_dict["kernel"] = kernel.at[:, :qk_cols].multiply(gamma)
                    blk_dict["qkv_proj"] = qkv_dict
                    p_root[bname] = blk_dict
            new_params = {**new_params, "params": p_root}

        return new_params, new_opt_state, scalar_metrics

    shmap_kwargs: dict[str, Any] = {
        "mesh": mesh,
        "in_specs": (P(), P(), P("data")),
        "out_specs": (P(), P(), P()),
    }
    try:
        if "check_vma" in inspect.signature(shard_map_fn).parameters:
            shmap_kwargs["check_vma"] = False
    except (TypeError, ValueError):
        pass

    rep_sharding = NamedSharding(mesh, P())
    data_sharding = NamedSharding(mesh, P("data"))
    return jax.jit(
        shard_map_fn(_local_step, **shmap_kwargs),
        in_shardings=(rep_sharding, rep_sharding, data_sharding),
        out_shardings=(rep_sharding, rep_sharding, rep_sharding),
        donate_argnums=(0, 1),
    )


def make_sharded_eval_step(
    model: Any,
    mesh: Any,
    *,
    model_cfg: Any = None,
    compute_dtype: Any = None,
) -> Any:
    """Create an 8-chip SPMD ``shard_map`` + ``jit`` validation evaluation step."""
    jax, jnp, _, optax = _require_jax_stack()
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    from chessfm.chess_transformer.move_vocab import MOVE_FROM_SQ, MOVE_TO_SQ

    shard_map_fn = _get_shard_map(jax)
    c_dtype = jnp.bfloat16 if compute_dtype is None else compute_dtype
    unpack_dtype = (
        jnp.float32 if bool(getattr(model_cfg, "fp32_embed_and_heads", False)) else c_dtype
    )
    hl_bins = int(getattr(model_cfg, "hl_gauss_bins", 128))
    hl_sigma = float(getattr(model_cfg, "hl_gauss_sigma", 0.75 / 128))
    mlh_max = int(getattr(model_cfg, "mlh_max_plies", 200))
    pv_h = int(getattr(model_cfg, "pv_horizon", 3))
    from_sq_np = np.asarray(MOVE_FROM_SQ, dtype=np.int32)
    to_sq_np = np.asarray(MOVE_TO_SQ, dtype=np.int32)

    def _local_eval(params: Any, batch: Mapping[str, Any]) -> dict[str, Any]:
        from_sq_arr = jnp.asarray(from_sq_np)
        to_sq_arr = jnp.asarray(to_sq_np)
        x = unpack_chesspos64_jax(
            batch["board_nibbles"],
            batch["meta_flags"],
            batch["ep_square"],
            batch["rule50"],
            dtype=unpack_dtype,
        )
        out = model.apply(params, x, return_all_loops=False, train=False)
        _, aux = _compute_multitask_loss_jax(
            out,
            batch,
            hl_gauss_bins=hl_bins,
            hl_gauss_sigma=hl_sigma,
            mlh_max_plies=mlh_max,
            pv_horizon=pv_h,
            move_from_sq=from_sq_arr,
            move_to_sq=to_sq_arr,
            jax=jax,
            jnp=jnp,
            optax=optax,
        )
        return {
            k: jax.lax.pmean(v, axis_name="data")
            for k, v in aux.items()
            if k not in ("block_max_attn_logits", "max_attn_logit")
        }

    shmap_kwargs: dict[str, Any] = {
        "mesh": mesh,
        "in_specs": (P(), P("data")),
        "out_specs": P(),
    }
    try:
        if "check_vma" in inspect.signature(shard_map_fn).parameters:
            shmap_kwargs["check_vma"] = False
    except (TypeError, ValueError):
        pass

    rep_sharding = NamedSharding(mesh, P())
    data_sharding = NamedSharding(mesh, P("data"))
    return jax.jit(
        shard_map_fn(_local_eval, **shmap_kwargs),
        in_shardings=(rep_sharding, data_sharding),
        out_shardings=rep_sharding,
    )


class LocalShardBatchIterator:
    """Sequential block-buffered RAM ring iterator over local/mounted ``ChessPos64`` shards.

    Designed for Kaggle Private Datasets mounted read-only under ``/kaggle/input/...``
    (214.75 GB free quota, 0 bytes written to ``/kaggle/working``) or local NVMe SSDs.
    Replaces scattered per-step random seeks across 156 FUSE files with contiguous
    4 MB block reads into a host RAM ring buffer, and supports held-out validation
    shards with zero overlap against training shards.
    """

    def __init__(
        self,
        data_dir: str | Path,
        seed: int = 42,
        start_step: int = 0,
        *,
        val_shards: int = 0,
        val_dir: str | Path | None = None,
        ring_buffer_records: int = 2_097_152,
        block_records: int = 65_536,
        exclude_puzzles_csv: str | Path | None = None,
        exclude_keys: np.ndarray | Sequence[bytes] | set[bytes] | None = None,
    ) -> None:
        if val_shards < 0:
            raise ValueError(f"val_shards must be non-negative, got {val_shards}")
        if ring_buffer_records <= 0 or block_records <= 0:
            raise ValueError("ring_buffer_records and block_records must be positive")

        root = Path(data_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"ChessPos64 data_dir does not exist: {root}")
        all_paths = sorted(root.glob("*.bin"))
        if not all_paths:
            raise FileNotFoundError(f"No *.bin ChessPos64 shards found in {root}")

        val_paths: list[Path] = []
        if val_dir is not None:
            v_root = Path(val_dir)
            if v_root.is_file():
                val_paths = [v_root]
            elif v_root.is_dir():
                val_paths = sorted(v_root.glob("*.bin"))
            else:
                raise FileNotFoundError(f"ChessPos64 val_dir does not exist: {v_root}")
            train_paths = [
                p for p in all_paths if p.resolve() not in {v.resolve() for v in val_paths}
            ]
        else:
            named_val = [p for p in all_paths if p.name.startswith("val_")]
            non_val = [p for p in all_paths if not p.name.startswith("val_")]
            if named_val and non_val:
                train_paths = non_val
                val_paths = named_val
            elif val_shards > 0 and len(all_paths) > val_shards:
                train_paths = all_paths[:-val_shards]
                val_paths = all_paths[-val_shards:]
            else:
                train_paths = all_paths
                val_paths = []

        if not train_paths:
            raise ValueError(f"No training shards left in {root} after validation split")

        self.shard_paths: tuple[Path, ...] = tuple(train_paths)
        self.train_shard_paths: tuple[Path, ...] = self.shard_paths
        self.val_shard_paths: tuple[Path, ...] = tuple(val_paths)

        self._mmaps: list[np.memmap[Any, Any]] = [
            np.memmap(p, dtype=CHESSPOS64_DTYPE, mode="r") for p in self.train_shard_paths
        ]
        self._lengths: np.ndarray = np.array([len(m) for m in self._mmaps], dtype=np.int64)
        self.total_records: int = int(np.sum(self._lengths))
        if self.total_records <= 0:
            raise ValueError(f"All training shards in {root} are empty")

        self._val_mmaps: list[np.memmap[Any, Any]] = [
            np.memmap(p, dtype=CHESSPOS64_DTYPE, mode="r") for p in self.val_shard_paths
        ]
        self.val_total_records: int = int(sum(len(m) for m in self._val_mmaps))

        self._rng = np.random.default_rng(int(seed) + int(start_step))
        self.disk_bytes_written: int = 0
        self.excluded_records_dropped: int = 0

        # Optional on-the-fly 34-byte canonical ChessPos64 key exclusion (e.g., DeepMind 10K puzzles)
        exclude_arrays: list[np.ndarray] = []
        if exclude_puzzles_csv is not None and str(exclude_puzzles_csv).strip():
            exclude_arrays.append(load_puzzle_exclude_keys_from_csv(exclude_puzzles_csv))
        if exclude_keys is not None:
            if isinstance(exclude_keys, np.ndarray) and exclude_keys.dtype == _KEY34_DTYPE:
                exclude_arrays.append(np.sort(exclude_keys.ravel()))
            else:
                exclude_arrays.append(_keys_bytes_to_sorted_array(exclude_keys))
        if exclude_arrays:
            combined = (
                np.concatenate(exclude_arrays) if len(exclude_arrays) > 1 else exclude_arrays[0]
            )
            self._exclude_keys_sorted: np.ndarray | None = (
                np.unique(combined) if len(combined) > 0 else None
            )
        else:
            self._exclude_keys_sorted = None

        # Build contiguous block descriptors across training shards for sequential reads
        self._block_records: int = max(1, min(int(block_records), self.total_records))
        self._blocks: list[tuple[int, int, int]] = []
        for sid, length in enumerate(self._lengths.tolist()):
            pos = 0
            while pos < length:
                end = min(length, pos + self._block_records)
                self._blocks.append((sid, pos, end))
                pos = end
        self._block_order = self._rng.permutation(len(self._blocks))
        self._block_cursor = 0

        self._ring_capacity: int = max(1, min(int(ring_buffer_records), self.total_records))
        self._ring: np.ndarray = np.empty(self._ring_capacity, dtype=CHESSPOS64_DTYPE)
        self._ring_valid: int = 0
        self._ring_write_pos: int = 0

    def _filter_excluded_records(self, chunk_arr: np.ndarray) -> np.ndarray:
        if self._exclude_keys_sorted is None or len(chunk_arr) == 0:
            return chunk_arr
        keys = records_to_chesspos64_keys(chunk_arr)
        sorted_exc = self._exclude_keys_sorted
        idx = np.searchsorted(sorted_exc, keys)
        idx_clipped = np.minimum(idx, len(sorted_exc) - 1)
        matched = (idx < len(sorted_exc)) & (sorted_exc[idx_clipped] == keys)
        n_dropped = int(np.sum(matched))
        if n_dropped > 0:
            self.excluded_records_dropped += n_dropped
            return np.ascontiguousarray(chunk_arr[~matched], dtype=CHESSPOS64_DTYPE)
        return chunk_arr

    def _fill_next_block(self) -> int:
        attempts = 0
        max_attempts = len(self._blocks)
        while attempts < max_attempts:
            if self._block_cursor >= len(self._block_order):
                self._block_order = self._rng.permutation(len(self._blocks))
                self._block_cursor = 0
            sid, start, end = self._blocks[int(self._block_order[self._block_cursor])]
            self._block_cursor += 1
            attempts += 1
            chunk_arr = np.asarray(self._mmaps[sid][start:end], dtype=CHESSPOS64_DTYPE)
            chunk_arr = self._filter_excluded_records(chunk_arr)
            n = int(chunk_arr.shape[0])
            if n == 0:
                continue
            written = 0
            while written < n:
                space = self._ring_capacity - self._ring_write_pos
                take = min(space, n - written)
                self._ring[self._ring_write_pos : self._ring_write_pos + take] = chunk_arr[
                    written : written + take
                ]
                self._ring_write_pos = (self._ring_write_pos + take) % self._ring_capacity
                written += take
            self._ring_valid = min(self._ring_capacity, self._ring_valid + n)
            return n
        if self._ring_valid == 0:
            raise ValueError(
                "All training shard records were excluded by exclude_puzzles_csv / exclude_keys."
            )
        return 0

    def _prefill_ring(self) -> None:
        blocks_needed = max(
            1,
            min(
                len(self._blocks),
                (self._ring_capacity + self._block_records - 1) // self._block_records,
            ),
        )
        for _ in range(blocks_needed):
            self._fill_next_block()
            if self._ring_valid >= self._ring_capacity:
                break

    def iter_batches(
        self,
        batch_size: int,
        num_steps: int,
        *,
        refresh_every: int | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield ``num_steps`` shuffled ``CHESSPOS64_DTYPE`` batches from the RAM ring buffer."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if num_steps <= 0:
            return
        eff_refresh = (
            max(1, self._block_records // batch_size)
            if refresh_every is None
            else int(refresh_every)
        )
        if self._ring_valid == 0:
            self._prefill_ring()
        for step in range(num_steps):
            if eff_refresh > 0 and step > 0 and step % eff_refresh == 0:
                self._fill_next_block()
            indices = self._rng.integers(0, self._ring_valid, size=batch_size, dtype=np.int64)
            yield np.ascontiguousarray(self._ring[indices], dtype=CHESSPOS64_DTYPE)

    def iter_val_batches(
        self,
        batch_size: int,
        max_batches: int = 32,
    ) -> Iterator[np.ndarray]:
        """Yield up to ``max_batches`` deterministic non-overlapping validation batches."""
        if batch_size <= 0 or max_batches <= 0 or not self._val_mmaps:
            return
        yielded = 0
        for mm in self._val_mmaps:
            n = len(mm)
            pos = 0
            while pos + batch_size <= n and yielded < max_batches:
                yield np.ascontiguousarray(mm[pos : pos + batch_size], dtype=CHESSPOS64_DTYPE)
                pos += batch_size
                yielded += 1
            if yielded >= max_batches:
                return


class _PureNumpyR2RingBuffer:
    """Zero-torch HTTP Range ring buffer for R2/GCS streaming without importing ``data.py``."""

    def __init__(
        self,
        shard_urls: Sequence[str],
        shard_sizes: Sequence[int],
        buffer_records: int = 524_288,
        block_bytes: int = 4_194_304,
        seed: int = 42,
        exclude_puzzles_csv: str | Path | None = None,
    ) -> None:
        if exclude_puzzles_csv is not None and str(exclude_puzzles_csv).strip():
            raise ValueError("exclude_puzzles_csv is only supported for LocalShardBatchIterator")
        if not shard_urls:
            raise ValueError("shard_urls must be non-empty")
        if len(shard_sizes) != len(shard_urls):
            raise ValueError("shard_sizes must match shard_urls length")
        self.shard_urls = tuple(shard_urls)
        self.buffer_records = int(buffer_records)
        self.block_records = max(1, int(block_bytes) // CHESSPOS64_SIZE)
        self.disk_bytes_written = 0
        self._rng = np.random.default_rng(int(seed))
        self._buffer = np.empty(self.buffer_records, dtype=CHESSPOS64_DTYPE)
        self._valid_records = 0
        self._write_pos = 0
        self._blocks: list[tuple[int, int, int]] = []
        block_b = self.block_records * CHESSPOS64_SIZE
        for sid, size in enumerate(shard_sizes):
            usable = (int(size) // CHESSPOS64_SIZE) * CHESSPOS64_SIZE
            pos = 0
            while pos < usable:
                end = min(usable, pos + block_b) - 1
                self._blocks.append((sid, pos, end))
                pos = end + 1
        self._block_order = self._rng.permutation(len(self._blocks))
        self._block_cursor = 0

    def _fill_next_block(self) -> int:
        if self._block_cursor >= len(self._block_order):
            self._block_order = self._rng.permutation(len(self._blocks))
            self._block_cursor = 0
        sid, start_b, end_b = self._blocks[int(self._block_order[self._block_cursor])]
        self._block_cursor += 1
        req = urllib.request.Request(
            self.shard_urls[sid], headers={"Range": f"bytes={start_b}-{end_b}"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
        recs = np.frombuffer(raw, dtype=CHESSPOS64_DTYPE)
        n = int(recs.shape[0])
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

    def prefill(self) -> None:
        needed = max(1, (self.buffer_records + self.block_records - 1) // self.block_records)
        for _ in range(min(needed, len(self._blocks))):
            self._fill_next_block()

    def iter_batches(
        self, batch_size: int, num_steps: int, *, refresh_every: int | None = None
    ) -> Iterator[np.ndarray]:
        eff_refresh = (
            max(1, self.block_records // max(1, batch_size))
            if refresh_every is None
            else int(refresh_every)
        )
        if self._valid_records == 0:
            self.prefill()
        for step in range(num_steps):
            if eff_refresh > 0 and step > 0 and step % eff_refresh == 0:
                self._fill_next_block()
            idx = self._rng.integers(0, self._valid_records, size=batch_size, dtype=np.int64)
            yield np.ascontiguousarray(self._buffer[idx], dtype=CHESSPOS64_DTYPE)

    def iter_val_batches(self, batch_size: int, max_batches: int = 32) -> Iterator[np.ndarray]:
        del batch_size, max_batches
        return iter(())


class _PrefetchDeviceLoader:
    """Background producer thread packing compact batches and asynchronously staging to TPU."""

    def __init__(
        self,
        raw_iter: Iterator[np.ndarray],
        stage_fn: Callable[[dict[str, np.ndarray]], Any],
        maxsize: int = 4,
    ) -> None:
        self._raw_iter = raw_iter
        self._stage_fn = stage_fn
        self._q: queue.Queue[Any] = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._sentinel = object()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            for raw_batch in self._raw_iter:
                if self._stop.is_set():
                    break
                staged = self._stage_fn(pack_records_for_device(raw_batch))
                while not self._stop.is_set():
                    try:
                        self._q.put(staged, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # pragma: no cover - background thread error propagation
            self._error = exc
        finally:
            while True:
                try:
                    self._q.put(self._sentinel, timeout=0.1)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        try:
                            self._q.get_nowait()
                        except queue.Empty:
                            pass

    def __iter__(self) -> Iterator[Any]:
        try:
            while True:
                item = self._q.get()
                if item is self._sentinel:
                    if self._error is not None:
                        raise self._error
                    break
                yield item
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _save_opt_state_atomic(path: Path, opt_state: Any, jax: Any) -> None:
    from flax import serialization

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    raw_bytes = serialization.to_bytes(jax.device_get(opt_state))
    tmp.write_bytes(raw_bytes)
    os.replace(tmp, path)


def _export_ref_logits(
    *,
    model_cfg: Any,
    params: Any,
    looped_mode: bool,
    output_path: str | Path,
    jax: Any,
    jnp: Any,
) -> str:
    """Export deterministic FP32 reference forward logits for Gate K6 PyTorch KL verification."""
    ref_model = build_flax_chess_transformer(
        model_cfg, looped_mode=looped_mode, compute_dtype=jnp.float32, use_remat=False
    )
    rng_np = np.random.default_rng(2026)
    x_ref = rng_np.standard_normal((2, 64, model_cfg.input_channels)).astype(np.float32)
    host_params = jax.device_get(params)
    matmul_ctx_fn = getattr(jax, "default_matmul_precision", None)
    precision_ctx = (
        matmul_ctx_fn("highest") if callable(matmul_ctx_fn) else contextlib.nullcontext()
    )
    with precision_ctx:
        out = ref_model.apply(host_params, jnp.asarray(x_ref), return_all_loops=False, train=False)
    is_looped = bool(looped_mode or getattr(model_cfg, "loop_regime", "none") != "none")
    payload: dict[str, Any] = {
        "seed": 2026,
        "rng_backend": "numpy",
        "matmul_precision": "highest",
        "preset": model_cfg.name,
        "looped": is_looped,
        "loop_regime": getattr(model_cfg, "loop_regime", "none"),
        "input_shape": list(x_ref.shape),
        "input_tensor": x_ref.tolist(),
        "policy_logits": np.asarray(
            jax.device_get(out["policy_logits"]), dtype=np.float32
        ).tolist(),
        "wdl_logits": np.asarray(jax.device_get(out["wdl_logits"]), dtype=np.float32).tolist(),
        "hl_gauss_logits": np.asarray(
            jax.device_get(out["hl_gauss_logits"]), dtype=np.float32
        ).tolist(),
        "mlh": np.asarray(jax.device_get(out["mlh"]), dtype=np.float32).tolist(),
    }
    if is_looped:
        payload["num_loops"] = int(model_cfg.default_loops)
    if "halt_probs" in out:
        payload["halt_probs"] = np.asarray(
            jax.device_get(out["halt_probs"]), dtype=np.float32
        ).tolist()
    target = Path(output_path)
    _write_json_atomic(target, payload)
    return str(target)


def run_jax_training(config: JAXTrainConfig) -> dict[str, Any]:
    """Train on TPU from either local/Kaggle Private Dataset ``--data-dir`` or R2 streaming."""
    jax, jnp, _, _ = _require_jax_stack()
    from flax import serialization
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from chessfm.chess_transformer.config import get_config

    cfg_overrides: dict[str, Any] = {}
    if config.loop_regime:
        cfg_overrides["loop_regime"] = config.loop_regime
    if config.fp32_embed_and_heads is not None:
        cfg_overrides["fp32_embed_and_heads"] = bool(config.fp32_embed_and_heads)
    model_cfg = get_config(config.model_preset, **cfg_overrides)
    is_looped = bool(config.looped_mode or getattr(model_cfg, "loop_regime", "none") != "none")
    compute_dtype = jnp.bfloat16 if config.bfloat16 else jnp.float32

    model = build_flax_chess_transformer(
        model_cfg,
        looped_mode=is_looped,
        compute_dtype=compute_dtype,
        use_remat=config.use_remat and is_looped,
    )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = out_dir / "latest.safetensors"
    best_ckpt = out_dir / "best.safetensors"
    latest_opt_file = out_dir / "latest_opt_state.msgpack"
    state_file = out_dir / "train_state.json"
    metrics_jsonl = out_dir / "metrics.jsonl"

    rng = jax.random.PRNGKey(config.seed)
    init_dtype = (
        jnp.float32 if bool(getattr(model_cfg, "fp32_embed_and_heads", False)) else compute_dtype
    )
    dummy_x = jnp.zeros((1, 64, model_cfg.input_channels), dtype=init_dtype)
    params = model.init(rng, dummy_x)
    if hasattr(params, "unfreeze"):
        params = params.unfreeze()

    start_step = 0
    best_val_loss = float("inf")
    resume_src: Path | None = None
    if config.checkpoint_path and Path(config.checkpoint_path).is_file():
        resume_src = Path(config.checkpoint_path)
    elif latest_ckpt.is_file():
        resume_src = latest_ckpt

    if resume_src is not None:
        params = load_safetensors_as_flax_tree(resume_src, template_params=params, as_jax=True)
        if config.reset_step:
            start_step = 0
            best_val_loss = float("inf")
            print(
                f"[resume] Warm-started weights from {resume_src} with --reset-step "
                "(fresh optimizer & WSD schedule from step 0)",
                flush=True,
            )
        else:
            for cand_state in (resume_src.parent / "train_state.json", state_file):
                if cand_state.is_file():
                    try:
                        saved_state = json.loads(cand_state.read_text(encoding="utf-8"))
                        start_step = int(saved_state.get("step", 0))
                        if (
                            "best_val_loss" in saved_state
                            and saved_state["best_val_loss"] is not None
                        ):
                            best_val_loss = float(saved_state["best_val_loss"])
                        break
                    except (OSError, ValueError, TypeError):
                        continue
            if start_step == 0:
                try:
                    meta = load_safetensors_metadata(resume_src)
                    start_step = int(meta.get("step", 0))
                except (OSError, ValueError, TypeError):
                    start_step = 0
            print(
                f"[resume] Loaded weights from {resume_src} (start_step={start_step}, "
                f"best_val_loss={best_val_loss:.4f})",
                flush=True,
            )

    has_data_source = bool(config.data_dir) or bool(config.shard_urls)
    is_export_only = config.export_only or (
        bool(config.export_safetensors_path) and not has_data_source
    )
    if is_export_only:
        exported_path = None
        if config.export_safetensors_path:
            exported_path = str(
                export_flax_to_safetensors(
                    jax.device_get(params),
                    config.export_safetensors_path,
                    metadata={
                        "preset": config.model_preset,
                        "looped": str(is_looped),
                        "loop_regime": str(getattr(model_cfg, "loop_regime", "none")),
                        "step": str(start_step),
                    },
                )
            )
        ref_logits_path = None
        if config.export_ref_logits_path:
            ref_logits_path = _export_ref_logits(
                model_cfg=model_cfg,
                params=params,
                looped_mode=is_looped,
                output_path=config.export_ref_logits_path,
                jax=jax,
                jnp=jnp,
            )
        return {
            "final_step": start_step,
            "final_loss": float("nan"),
            "disk_bytes_written_by_ring": 0,
            "exported_safetensors": exported_path,
            "exported_ref_logits": ref_logits_path,
        }

    devices = jax.devices()
    num_devices = len(devices)
    min_batch_divisor = num_devices * config.grad_accum_steps
    if config.global_batch_size % min_batch_divisor != 0:
        raise ValueError(
            f"global_batch_size ({config.global_batch_size}) must be divisible by "
            f"num_devices * grad_accum_steps ({num_devices} * {config.grad_accum_steps} = "
            f"{min_batch_divisor})"
        )
    mesh = Mesh(np.array(devices), axis_names=("data",))
    rep_sharding = NamedSharding(mesh, P())
    data_sharding = NamedSharding(mesh, P("data"))

    # Restore optimizer state if available and not --reset-step; else offset WSD schedule
    opt_state_src: Path | None = None
    if resume_src is not None and not config.reset_step:
        for cand_opt in (resume_src.parent / "latest_opt_state.msgpack", latest_opt_file):
            if cand_opt.is_file():
                opt_state_src = cand_opt
                break

    if opt_state_src is not None:
        tx = build_jax_optimizer(config, params, start_step_offset=0)
        opt_state = tx.init(params)
        try:
            opt_state = serialization.from_bytes(opt_state, opt_state_src.read_bytes())
            print(f"[resume] Restored optimizer state from {opt_state_src}", flush=True)
        except Exception as exc:
            print(
                f"[resume] Warning: failed to restore opt_state ({exc}); falling back to "
                f"weights-only resume with LR offset={start_step}",
                flush=True,
            )
            tx = build_jax_optimizer(config, params, start_step_offset=start_step)
            opt_state = tx.init(params)
    else:
        tx = build_jax_optimizer(config, params, start_step_offset=start_step)
        opt_state = tx.init(params)

    params = jax.device_put(params, rep_sharding)
    opt_state = jax.device_put(opt_state, rep_sharding)

    step_fn = make_sharded_train_step(
        model,
        tx,
        mesh,
        model_cfg=model_cfg,
        compute_dtype=compute_dtype,
        qk_clip_tau=config.qk_clip_tau,
        grad_accum_steps=config.grad_accum_steps,
    )
    eval_fn = make_sharded_eval_step(
        model,
        mesh,
        model_cfg=model_cfg,
        compute_dtype=compute_dtype,
    )

    remaining_steps = max(0, config.total_steps - start_step)
    batch_source: Any
    if config.data_dir:
        batch_source = LocalShardBatchIterator(
            config.data_dir,
            seed=config.seed,
            start_step=start_step,
            val_shards=config.val_shards,
            val_dir=config.val_dir,
            ring_buffer_records=config.ring_buffer_records,
            block_records=max(1, config.block_bytes // CHESSPOS64_SIZE),
            exclude_puzzles_csv=config.exclude_puzzles_csv,
        )
        micro_per_chip = config.global_batch_size // (num_devices * config.grad_accum_steps)
        exc_msg = (
            f", puzzle_exclude_keys={len(batch_source._exclude_keys_sorted):,}"
            if batch_source._exclude_keys_sorted is not None
            else ""
        )
        print(
            f"[data] Mounted {len(batch_source.train_shard_paths)} train shards "
            f"({batch_source.total_records:,} pos) + {len(batch_source.val_shard_paths)} val shards "
            f"({batch_source.val_total_records:,} pos) on {num_devices} devices "
            f"(bs={config.global_batch_size}, grad_accum={config.grad_accum_steps}, "
            f"micro={micro_per_chip}/chip{exc_msg})",
            flush=True,
        )
    else:
        batch_source = _PureNumpyR2RingBuffer(
            shard_urls=config.shard_urls,
            shard_sizes=config.shard_sizes,
            buffer_records=config.ring_buffer_records,
            block_bytes=config.block_bytes,
            seed=config.seed + start_step,
            exclude_puzzles_csv=config.exclude_puzzles_csv,
        )
        batch_source.prefill()

    def _stage_batch(packed: dict[str, np.ndarray]) -> dict[str, Any]:
        return {k: jax.device_put(v, data_sharding) for k, v in packed.items()}

    def _run_validation(cur_params: Any, step_num: int) -> dict[str, float] | None:
        acc: dict[str, list[float]] = {
            "loss": [],
            "pol_loss": [],
            "hl_loss": [],
            "wdl_loss": [],
            "top1": [],
            "top5": [],
        }
        for raw_val in batch_source.iter_val_batches(
            config.global_batch_size, max_batches=config.eval_batches
        ):
            staged_val = _stage_batch(pack_records_for_device(raw_val))
            val_m = jax.device_get(eval_fn(cur_params, staged_val))
            for k in acc:
                if k in val_m:
                    acc[k].append(float(val_m[k]))
        if not acc["loss"]:
            return None
        summary = {f"val_{k}": float(np.mean(v)) for k, v in acc.items() if v}
        print(
            f"[val] step={step_num} val_loss={summary['val_loss']:.4f} "
            f"val_pol={summary['val_pol_loss']:.4f} val_hl={summary['val_hl_loss']:.4f} "
            f"val_wdl={summary['val_wdl_loss']:.4f} val_top1={summary['val_top1'] * 100:.2f}% "
            f"val_top5={summary['val_top5'] * 100:.2f}%",
            flush=True,
        )
        return summary

    def _save_resumable(
        cur_params: Any,
        cur_opt_state: Any,
        step_num: int,
        last_loss: float,
        *,
        stopped_budget: bool,
        elapsed_sec: float,
    ) -> None:
        export_flax_to_safetensors(
            jax.device_get(cur_params),
            latest_ckpt,
            metadata={
                "preset": config.model_preset,
                "looped": str(is_looped),
                "loop_regime": str(getattr(model_cfg, "loop_regime", "none")),
                "step": str(step_num),
            },
        )
        _save_opt_state_atomic(latest_opt_file, cur_opt_state, jax)
        _write_json_atomic(
            state_file,
            {
                "step": step_num,
                "total_steps": config.total_steps,
                "loss": last_loss,
                "best_val_loss": None if math.isinf(best_val_loss) else best_val_loss,
                "preset": config.model_preset,
                "looped": is_looped,
                "loop_regime": getattr(model_cfg, "loop_regime", "none"),
                "stopped_for_budget": stopped_budget,
                "elapsed_sec": round(elapsed_sec, 2),
                "seed": config.seed,
            },
        )

    muon_lr_fn = _build_wsd_schedule_fn(config, config.lr_muon, np, start_step_offset=0)
    t0 = time.monotonic()
    t_log = t0
    steps_since_log = 0
    budget_seconds = config.session_budget_hours * 3600.0
    final_loss = float("nan")
    current_step = start_step
    stopped_for_budget = False
    last_metrics_dev: dict[str, Any] | None = None

    prefetcher = _PrefetchDeviceLoader(
        batch_source.iter_batches(config.global_batch_size, remaining_steps),
        _stage_batch,
        maxsize=4,
    )
    try:
        for staged_batch in prefetcher:
            params, opt_state, last_metrics_dev = step_fn(params, opt_state, staged_batch)
            current_step += 1
            steps_since_log += 1

            now = time.monotonic()
            hit_budget = (now - t0) >= budget_seconds
            is_log = (
                current_step % config.log_every == 0
                or current_step == config.total_steps
                or hit_budget
            )
            is_eval = current_step % config.eval_every == 0 or current_step == config.total_steps
            is_save = current_step % config.save_every == 0

            if is_log and last_metrics_dev is not None:
                m_host = {k: float(v) for k, v in jax.device_get(last_metrics_dev).items()}
                final_loss = m_host["loss"]
                dt = max(time.monotonic() - t_log, 1e-6)
                sps = steps_since_log / dt
                pps = sps * config.global_batch_size
                elapsed_h = (time.monotonic() - t0) / 3600.0
                lr_now = float(muon_lr_fn(np.asarray(current_step, dtype=np.float32)))
                loop_str = (
                    f" mean_loops={m_host['mean_loops']:.2f}"
                    if getattr(model_cfg, "loop_regime", "none") == "ouro_halt"
                    else ""
                )
                print(
                    f"[train] step={current_step}/{config.total_steps} "
                    f"loss={m_host['loss']:.4f} pol={m_host['pol_loss']:.4f} "
                    f"hl={m_host['hl_loss']:.4f} wdl={m_host['wdl_loss']:.4f} "
                    f"top1={m_host['top1'] * 100:.2f}% max_attn={m_host['max_attn_logit']:.1f}"
                    f"{loop_str} lr_muon={lr_now:.5f} steps/s={sps:.2f} "
                    f"pos/s={pps:,.0f} elapsed_h={elapsed_h:.3f}",
                    flush=True,
                )
                with metrics_jsonl.open("a", encoding="utf-8") as mf:
                    mf.write(
                        json.dumps(
                            {
                                "step": current_step,
                                **m_host,
                                "lr_muon": lr_now,
                                "steps_per_sec": round(sps, 3),
                                "pos_per_sec": round(pps, 1),
                                "elapsed_sec": round(time.monotonic() - t0, 2),
                            }
                        )
                        + "\n"
                    )
                t_log = time.monotonic()
                steps_since_log = 0

            if is_eval:
                val_summary = _run_validation(params, current_step)
                if val_summary is not None:
                    with metrics_jsonl.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps({"step": current_step, **val_summary}) + "\n")
                    if val_summary["val_loss"] < best_val_loss:
                        best_val_loss = val_summary["val_loss"]
                        export_flax_to_safetensors(
                            jax.device_get(params),
                            best_ckpt,
                            metadata={
                                "preset": config.model_preset,
                                "looped": str(is_looped),
                                "loop_regime": str(getattr(model_cfg, "loop_regime", "none")),
                                "step": str(current_step),
                                "val_loss": f"{best_val_loss:.6f}",
                            },
                        )

            if is_save:
                if math.isnan(final_loss) and last_metrics_dev is not None:
                    final_loss = float(jax.device_get(last_metrics_dev["loss"]))
                _save_resumable(
                    params,
                    opt_state,
                    current_step,
                    final_loss,
                    stopped_budget=False,
                    elapsed_sec=time.monotonic() - t0,
                )

            if hit_budget:
                stopped_for_budget = True
                break
    finally:
        prefetcher.close()

    if math.isnan(final_loss) and last_metrics_dev is not None:
        final_loss = float(jax.device_get(last_metrics_dev["loss"]))

    # Always persist latest resumable checkpoint + optimizer state at session end
    _save_resumable(
        params,
        opt_state,
        current_step,
        final_loss,
        stopped_budget=stopped_for_budget,
        elapsed_sec=time.monotonic() - t0,
    )

    exported_path = None
    if config.export_safetensors_path:
        exported_path = str(
            export_flax_to_safetensors(
                jax.device_get(params),
                config.export_safetensors_path,
                metadata={
                    "preset": config.model_preset,
                    "looped": str(is_looped),
                    "loop_regime": str(getattr(model_cfg, "loop_regime", "none")),
                    "step": str(current_step),
                },
            )
        )

    ref_logits_path = None
    if config.export_ref_logits_path:
        ref_logits_path = _export_ref_logits(
            model_cfg=model_cfg,
            params=params,
            looped_mode=is_looped,
            output_path=config.export_ref_logits_path,
            jax=jax,
            jnp=jnp,
        )

    return {
        "final_step": current_step,
        "final_loss": final_loss,
        "best_val_loss": None if math.isinf(best_val_loss) else best_val_loss,
        "stopped_for_budget": stopped_for_budget,
        "disk_bytes_written_by_ring": batch_source.disk_bytes_written,
        "exported_safetensors": exported_path,
        "exported_ref_logits": ref_logits_path,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Dense/Looped ChessTransformer on TPU v5e-8 / TRC with JAX/Flax + Muon"
    )
    parser.add_argument("--preset", default="scale_50m")
    parser.add_argument("--looped", action="store_true", dest="looped_mode")
    parser.add_argument(
        "--loop-regime",
        default=None,
        choices=["none", "ouro_halt", "huginn_dory", "mor_expert_choice", "uploop_loopres"],
        help="Optional loop_regime override (defaults to the preset's native loop_regime)",
    )
    parser.add_argument(
        "--global-batch-size",
        "--batch-size",
        dest="global_batch_size",
        type=int,
        default=2048,
    )
    parser.add_argument("--lr-muon", type=float, default=0.02)
    parser.add_argument("--lr-adamw", type=float, default=3e-4)
    parser.add_argument("--qk-clip-tau", type=float, default=100.0)
    parser.add_argument(
        "--total-steps",
        "--steps",
        dest="total_steps",
        type=int,
        default=100_000,
    )
    parser.add_argument("--warmup-steps", type=int, default=1_000)
    parser.add_argument("--cooldown-steps", type=int, default=10_000)
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Local or Kaggle mounted directory (/kaggle/input/...) containing ChessPos64 *.bin shards",
    )
    parser.add_argument(
        "--val-dir",
        default=None,
        help="Optional directory or file path for held-out validation ChessPos64 shard(s)",
    )
    parser.add_argument(
        "--val-shards",
        type=int,
        default=1,
        help="Number of trailing shards in --data-dir to reserve for validation when --val-dir is unset",
    )
    parser.add_argument("--shard-url", action="append", default=[], dest="shard_urls")
    parser.add_argument("--shard-size", action="append", type=int, default=[], dest="shard_sizes")
    parser.add_argument(
        "--r2-base-url",
        default="",
        help="Base URL for streaming shards shard_000.bin..shard_{N-1}.bin",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=0,
        help="Number of streaming shards to expand from --r2-base-url",
    )
    parser.add_argument("--ring-buffer-records", type=int, default=2_097_152)
    parser.add_argument("--output-dir", default="checkpoints/jax_tpu")
    parser.add_argument(
        "--save-every",
        type=int,
        default=2_000,
        help="Save resumable latest.safetensors + opt_state every N steps (default: 2000)",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=100,
        help="Host-sync & log training telemetry every N steps (default: 100)",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=2_000,
        help="Evaluate held-out validation loss & top-1/top-5 accuracy every N steps (default: 2000)",
    )
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument(
        "--session-budget-hours",
        type=float,
        default=8.2,
        help="Wall-clock session budget in hours (default: 8.2 for Kaggle 9h limit)",
    )
    parser.add_argument("--export-safetensors", default=None)
    parser.add_argument(
        "--export-ref-logits",
        default=None,
        help="Optional JSON path to save deterministic FP32 reference logits for Gate K6 parity",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        dest="export_only",
        help="Skip training and export weights directly to --export-safetensors",
    )
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Optional checkpoint path (.safetensors) to load before training or exporting",
    )
    parser.add_argument(
        "--reset-step",
        action="store_true",
        dest="reset_step",
        help="Warm-start weights from --checkpoint-path with a fresh optimizer & WSD schedule from step 0",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Microbatch gradient accumulation steps via jax.lax.scan inside each TPU step (default: 1)",
    )
    parser.add_argument(
        "--exclude-puzzles-csv",
        default=None,
        help="Optional puzzles.csv path; drops any training ChessPos64 record matching a puzzle position on the fly",
    )
    parser.add_argument(
        "--fp32-embed-heads",
        action="store_true",
        default=None,
        dest="fp32_embed_and_heads",
        help="Force FP32 embeddings, final_norm, output heads, and halting gate (defaults to preset config)",
    )
    parser.add_argument("--no-remat", action="store_false", dest="use_remat")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not args.shard_urls and args.r2_base_url and args.num_shards > 0:
        base = args.r2_base_url.rstrip("/")
        args.shard_urls = [f"{base}/shard_{idx:03d}.bin" for idx in range(args.num_shards)]
    return args


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    cfg = JAXTrainConfig(
        model_preset=args.preset,
        looped_mode=args.looped_mode,
        loop_regime=args.loop_regime,
        global_batch_size=args.global_batch_size,
        lr_muon=args.lr_muon,
        lr_adamw=args.lr_adamw,
        qk_clip_tau=args.qk_clip_tau,
        total_steps=args.total_steps,
        warmup_steps=args.warmup_steps,
        cooldown_steps=args.cooldown_steps,
        data_dir=args.data_dir,
        val_dir=args.val_dir,
        val_shards=args.val_shards,
        shard_urls=tuple(args.shard_urls),
        shard_sizes=tuple(args.shard_sizes),
        ring_buffer_records=args.ring_buffer_records,
        output_dir=args.output_dir,
        export_safetensors_path=args.export_safetensors,
        export_ref_logits_path=args.export_ref_logits,
        session_budget_hours=args.session_budget_hours,
        save_every=args.save_every,
        log_every=args.log_every,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        export_only=args.export_only,
        checkpoint_path=args.checkpoint_path,
        reset_step=args.reset_step,
        grad_accum_steps=args.grad_accum_steps,
        exclude_puzzles_csv=args.exclude_puzzles_csv,
        fp32_embed_and_heads=args.fp32_embed_and_heads,
        use_remat=args.use_remat,
        seed=args.seed,
    )
    return run_jax_training(cfg)


if __name__ == "__main__":  # pragma: no cover
    main()
