"""Dual-mode 112-plane board encoding, vertical canonicalization, and GPU nibble unpacking.

Implements the Lc0-compatible 64x112 per-square feature layout:
- Channels 0..12:   Current ply t=0 (6 own pieces, 6 opponent pieces, 1 en-passant square)
- Channels 13..96:  7 past history plies (t=-1..-7, 12 piece planes each in current POV)
- Channels 97..104: 8 binary repetition-count planes
- Channels 105..111: 4 castling rights (own_K, own_Q, opp_K, opp_Q), original_side_to_move,
                     normalized halfmove clock min(h, 100)/100, and history_valid_mask.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import chess
import numpy as np

if TYPE_CHECKING:
    import torch
else:
    try:
        import torch
    except ModuleNotFoundError:  # pragma: no cover - lightweight CPU/JAX environments without torch
        torch = None  # type: ignore[assignment]

NUM_SQUARES: int = 64
NUM_PLANES: int = 112

# Piece letter -> (color_is_black: int, piece_type_idx: 0..5 for P,N,B,R,Q,K)
_FEN_PIECE_MAP: dict[str, tuple[int, int]] = {
    "P": (0, 0),
    "N": (0, 1),
    "B": (0, 2),
    "R": (0, 3),
    "Q": (0, 4),
    "K": (0, 5),
    "p": (1, 0),
    "n": (1, 1),
    "b": (1, 2),
    "r": (1, 3),
    "q": (1, 4),
    "k": (1, 5),
}

_FILE_TO_IDX: dict[str, int] = {c: i for i, c in enumerate("abcdefgh")}
_IDX_TO_FILE: str = "abcdefgh"

# Precomputed square permutation for vertical rank flip: sq -> (7 - rank) * 8 + file = sq ^ 56
_VFLIP_SQ_PERM: np.ndarray = np.array([sq ^ 56 for sq in range(NUM_SQUARES)], dtype=np.int64)


def _fill_piece_planes_from_placement(
    placement: str,
    out: np.ndarray,
    channel_offset: int,
    do_flip: bool,
) -> None:
    """Populate 12 piece planes (6 own + 6 opp) directly from a FEN placement string."""
    rank = 7
    file_idx = 0
    for ch in placement:
        if ch == "/":
            rank -= 1
            file_idx = 0
        elif "1" <= ch <= "8":
            file_idx += ord(ch) - ord("0")
        else:
            piece_info = _FEN_PIECE_MAP.get(ch)
            if piece_info is None:
                raise ValueError(f"Invalid piece character {ch!r} in FEN placement {placement!r}")
            is_black_piece, ptype = piece_info
            sq = rank * 8 + file_idx
            if do_flip:
                sq ^= 56
                # When flipped to Black POV, Black pieces are own (0..5) and White are opp (6..11).
                plane = ptype if is_black_piece else (6 + ptype)
            else:
                plane = (6 + ptype) if is_black_piece else ptype
            out[sq, channel_offset + plane] = 1.0
            file_idx += 1


def _fill_piece_planes_from_board(
    board: chess.Board,
    out: np.ndarray,
    channel_offset: int,
    do_flip: bool,
) -> None:
    """Populate 12 piece planes from a ``chess.Board`` in the requested POV."""
    own_color = chess.BLACK if do_flip else chess.WHITE
    for sq, piece in board.piece_map().items():
        target_sq = (sq ^ 56) if do_flip else sq
        ptype = piece.piece_type - 1  # PAWN=1..KING=6 -> 0..5
        plane = ptype if piece.color == own_color else (6 + ptype)
        out[target_sq, channel_offset + plane] = 1.0


def encode_fen_mode0(fen: str, flip_if_black: bool = True) -> np.ndarray:
    """Encode a single FEN position into ``(64, 112)`` float32 Mode-0 planes.

    Pure NumPy/string implementation with zero ``python-chess`` calls in the hot
    path. Copies current-ply piece planes ``0..11`` across all 7 history slots
    ``13..96``, zeroes repetition planes ``97..104``, and sets ``history_valid_mask``
    (channel ``111``) to ``0.0``.
    """
    parts = fen.strip().split()
    if len(parts) < 4:
        raise ValueError(f"FEN must have at least 4 fields, got: {fen!r}")

    placement, stm, castling, ep = parts[0], parts[1], parts[2], parts[3]
    halfmove = int(parts[4]) if len(parts) >= 5 else 0

    is_black = stm == "b"
    do_flip = flip_if_black and is_black

    planes = np.zeros((NUM_SQUARES, NUM_PLANES), dtype=np.float32)

    # Channels 0..11: current ply pieces
    _fill_piece_planes_from_placement(placement, planes, 0, do_flip)

    # Channel 12: en-passant target square
    if ep != "-" and len(ep) == 2:
        f_idx = _FILE_TO_IDX.get(ep[0])
        r_idx = int(ep[1]) - 1
        if f_idx is not None and 0 <= r_idx < 8:
            ep_sq = r_idx * 8 + f_idx
            if do_flip:
                ep_sq ^= 56
            planes[ep_sq, 12] = 1.0

    # Channels 13..96: Mode 0 copies ply t=0 pieces into all 7 history slots
    cur_pieces = planes[:, 0:12]
    for k in range(7):
        start = 13 + k * 12
        planes[:, start : start + 12] = cur_pieces

    # Channels 97..104: repetition planes remain 0.0 in Mode 0

    # Channels 105..108: castling rights (own_K, own_Q, opp_K, opp_Q)
    if do_flip:
        rights = ("k" in castling, "q" in castling, "K" in castling, "Q" in castling)
    else:
        rights = ("K" in castling, "Q" in castling, "k" in castling, "q" in castling)
    for i, has_right in enumerate(rights):
        if has_right:
            planes[:, 105 + i] = 1.0

    # Channel 109: original_side_to_move (0.0 for White, 1.0 for Black)
    if is_black:
        planes[:, 109] = 1.0

    # Channel 110: normalized halfmove clock
    planes[:, 110] = float(min(max(halfmove, 0), 100)) / 100.0

    # Channel 111: history_valid_mask = 0.0 for Mode 0
    return planes


def _board_rep_key(board: chess.Board) -> str:
    """4-field FEN key used for repetition counting."""
    return " ".join(board.fen().split()[:4])


def encode_history_mode1(
    boards: Sequence[chess.Board],
    flip_if_black: bool = True,
    history_dropout_p: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Encode an up-to-8-ply chronological board history into ``(64, 112)`` float32 planes.

    ``boards[-1]`` is the current position (``t = 0``), ``boards[-2]`` is ``t = -1``,
    and so on. All historical plies are oriented into the current side-to-move POV.
    When ``history_dropout_p > 0``, randomly drops back to Mode 0 single-FEN encoding.
    """
    if not boards:
        raise ValueError("boards must contain at least one chess.Board")

    cur = boards[-1]
    if history_dropout_p > 0.0:
        generator = rng if rng is not None else np.random.default_rng()
        if float(generator.random()) < history_dropout_p:
            return encode_fen_mode0(cur.fen(), flip_if_black=flip_if_black)

    is_black = cur.turn == chess.BLACK
    do_flip = flip_if_black and is_black

    planes = np.zeros((NUM_SQUARES, NUM_PLANES), dtype=np.float32)

    # Current ply t=0 pieces (channels 0..11)
    _fill_piece_planes_from_board(cur, planes, 0, do_flip)

    # Channel 12: en-passant target square
    if cur.ep_square is not None:
        ep_sq = (cur.ep_square ^ 56) if do_flip else cur.ep_square
        planes[ep_sq, 12] = 1.0

    # Channels 13..96: past 7 plies in current POV (missing plies remain zero)
    n_boards = len(boards)
    for k in range(1, min(8, n_boards)):
        past_board = boards[n_boards - 1 - k]
        _fill_piece_planes_from_board(past_board, planes, 13 + (k - 1) * 12, do_flip)

    # Channels 97..104: repetition counts across the sequence
    # Plane 97: current position seen >= 2 times (seen_once before)
    # Plane 98: current position seen >= 3 times (seen_twice before)
    # Planes 99..104: historical plies t=-1..-6 seen >= 2 times up to that ply
    counts: dict[str, int] = {}
    ply_counts: list[int] = []
    for b in boards:
        key = _board_rep_key(b)
        c = counts.get(key, 0) + 1
        counts[key] = c
        ply_counts.append(c)

    cur_count = ply_counts[-1]
    if cur_count >= 2:
        planes[:, 97] = 1.0
    if cur_count >= 3:
        planes[:, 98] = 1.0
    for k in range(1, min(7, n_boards)):
        if ply_counts[n_boards - 1 - k] >= 2:
            planes[:, 98 + k] = 1.0

    # Channels 105..108: castling rights (own_K, own_Q, opp_K, opp_Q)
    own_color = chess.BLACK if do_flip else chess.WHITE
    opp_color = not own_color
    rights = (
        cur.has_kingside_castling_rights(own_color),
        cur.has_queenside_castling_rights(own_color),
        cur.has_kingside_castling_rights(opp_color),
        cur.has_queenside_castling_rights(opp_color),
    )
    for i, has_right in enumerate(rights):
        if has_right:
            planes[:, 105 + i] = 1.0

    # Channel 109: original_side_to_move
    if is_black:
        planes[:, 109] = 1.0

    # Channel 110: normalized halfmove clock
    planes[:, 110] = float(min(max(cur.halfmove_clock, 0), 100)) / 100.0

    # Channel 111: history_valid_mask = 1.0 for Mode 1
    planes[:, 111] = 1.0
    return planes


def vertical_flip_board_tensor(x: np.ndarray) -> np.ndarray:
    """Vertically flip a ``(..., 64, 112)`` board tensor across ranks and swap piece colors.

    Mirrors ranks ``r -> 7 - r`` (preserving files ``a..h``), swaps own/opponent piece
    planes across current and all 7 history plies, and swaps castling rights
    ``(own_K, own_Q) <-> (opp_K, opp_Q)``. Preserves channel 109 (``original_side_to_move``)
    unchanged so unflipped Black-to-move tensors map directly to flipped Black-to-move tensors.
    """
    if x.ndim < 2 or x.shape[-2:] != (NUM_SQUARES, NUM_PLANES):
        raise ValueError(f"Expected shape (..., 64, 112), got {x.shape}")

    flipped = x[..., _VFLIP_SQ_PERM, :].copy()

    # Swap own (0..5) and opponent (6..11) planes for t=0 and all 7 history slots
    for start in (0, 13, 25, 37, 49, 61, 73, 85):
        own_slice = flipped[..., start : start + 6].copy()
        flipped[..., start : start + 6] = flipped[..., start + 6 : start + 12]
        flipped[..., start + 6 : start + 12] = own_slice

    # Swap castling rights (105, 106) <-> (107, 108)
    own_castle = flipped[..., 105:107].copy()
    flipped[..., 105:107] = flipped[..., 107:109]
    flipped[..., 107:109] = own_castle

    return flipped


def unpack_chesspos64_to_planes(
    board_nibbles: torch.Tensor,
    meta_flags: torch.Tensor,
    ep_square: torch.Tensor,
    rule50: torch.Tensor,
) -> torch.Tensor:
    """Vectorized PyTorch unpacker from ``ChessPos64`` fields to ``(B, 64, 112)`` float32 planes.

    Args:
        board_nibbles: ``(B, 32)`` uint8 tensor; low nibble = even square, high nibble = odd square.
            Values: ``0`` empty, ``1..6`` own ``P,N,B,R,Q,K``, ``7..12`` opp ``P,N,B,R,Q,K``.
        meta_flags: ``(B,)`` uint8 tensor; bits ``0..3`` castling, bit ``4`` orig_side_to_move,
            bits ``5..6`` repetition count (0..2), bit ``7`` has_soft_labels.
        ep_square: ``(B,)`` uint8 tensor; ``0..63`` or ``255`` for none.
        rule50: ``(B,)`` uint8 tensor; halfmove clock ``0..150``.

    Returns:
        ``(B, 64, 112)`` float32 tensor on the same device as ``board_nibbles``.
    """
    if board_nibbles.ndim != 2 or board_nibbles.shape[1] != 32:
        raise ValueError(f"Expected board_nibbles shape (B, 32), got {tuple(board_nibbles.shape)}")

    batch_size = board_nibbles.shape[0]
    device = board_nibbles.device

    raw = board_nibbles.to(torch.long)
    low = raw & 0x0F
    high = (raw >> 4) & 0x0F
    # Interleave even and odd squares -> (B, 64)
    squares = torch.stack((low, high), dim=-1).reshape(batch_size, NUM_SQUARES)

    planes = torch.zeros((batch_size, NUM_SQUARES, NUM_PLANES), dtype=torch.float32, device=device)

    # One-hot decode piece codes 1..12 into channels 0..11
    piece_codes = torch.arange(1, 13, device=device, dtype=torch.long).view(1, 1, 12)
    cur_pieces = (squares.unsqueeze(-1) == piece_codes).to(torch.float32)  # (B, 64, 12)
    planes[:, :, 0:12] = cur_pieces

    # Channel 12: en-passant square
    ep = ep_square.to(torch.long)
    has_ep = ep < NUM_SQUARES
    if bool(has_ep.any()):
        batch_idx = torch.nonzero(has_ep, as_tuple=False).squeeze(-1)
        planes[batch_idx, ep[batch_idx], 12] = 1.0

    # Channels 13..96: Mode 0 copies current pieces into all 7 history slots
    planes[:, :, 13:97] = cur_pieces.repeat(1, 1, 7)

    # Channels 97..98: repetition count bits 5..6
    flags = meta_flags.to(torch.long)
    rep_count = (flags >> 5) & 0x03
    planes[:, :, 97] = (rep_count >= 1).to(torch.float32).unsqueeze(-1)
    planes[:, :, 98] = (rep_count >= 2).to(torch.float32).unsqueeze(-1)

    # Channels 105..108: castling bits 0..3
    for i in range(4):
        planes[:, :, 105 + i] = ((flags >> i) & 1).to(torch.float32).unsqueeze(-1)

    # Channel 109: original_side_to_move (bit 4)
    planes[:, :, 109] = ((flags >> 4) & 1).to(torch.float32).unsqueeze(-1)

    # Channel 110: normalized halfmove clock
    r50 = torch.clamp(rule50.to(torch.float32), min=0.0, max=100.0) / 100.0
    planes[:, :, 110] = r50.unsqueeze(-1)

    # Channel 111: history_valid_mask = 0.0 (Mode 0)
    return planes


def _vflip_fen_4field(placement: str, stm: str, castling: str, ep: str) -> str:
    """Vertically flip a 4-field FEN (mirror ranks, swap colors, preserve files)."""
    ranks = placement.split("/")
    flipped_placement = "/".join(r.swapcase() for r in reversed(ranks))
    flipped_stm = "w" if stm == "b" else "b"
    if castling == "-":
        flipped_castling = "-"
    else:
        swapped = castling.swapcase()
        flipped_castling = "".join(c for c in "KQkq" if c in swapped) or "-"
    if ep != "-" and len(ep) == 2:
        flipped_ep = f"{ep[0]}{9 - int(ep[1])}"
    else:
        flipped_ep = "-"
    return f"{flipped_placement} {flipped_stm} {flipped_castling} {flipped_ep}"


def _hmirror_fen_4field(placement: str, stm: str, castling: str, ep: str) -> str:
    """Horizontally mirror a 4-field FEN (files a..h <-> h..a); only valid when castling == '-'."""
    ranks = placement.split("/")
    mirrored_placement = "/".join(r[::-1] for r in ranks)
    if ep != "-" and len(ep) == 2 and ep[0] in _FILE_TO_IDX:
        mirrored_file = _IDX_TO_FILE[7 - _FILE_TO_IDX[ep[0]]]
        mirrored_ep = f"{mirrored_file}{ep[1]}"
    else:
        mirrored_ep = "-"
    return f"{mirrored_placement} {stm} {castling} {mirrored_ep}"


def canonical_leakage_keys(fen: str) -> set[str]:
    """Return all symmetry-equivalent 4-field FEN keys for Gate D1 train/val leakage checks.

    Always includes the normalized 4-field FEN and its vertical color-flip. When
    neither side has castling rights (``castling == '-'``), also includes the
    horizontal file-mirror of both positions.
    """
    parts = fen.strip().split()
    if len(parts) < 4:
        raise ValueError(f"FEN must have at least 4 fields, got: {fen!r}")
    placement, stm, castling, ep = parts[0], parts[1], parts[2], parts[3]
    if castling != "-":
        castling = "".join(c for c in "KQkq" if c in castling) or "-"

    base = f"{placement} {stm} {castling} {ep}"
    vflipped = _vflip_fen_4field(placement, stm, castling, ep)
    keys = {base, vflipped}

    if castling == "-":
        keys.add(_hmirror_fen_4field(placement, stm, castling, ep))
        vp, vs, vc, ve = vflipped.split()
        keys.add(_hmirror_fen_4field(vp, vs, vc, ve))

    return keys
