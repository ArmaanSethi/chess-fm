"""Deterministic 1,968-move UCI action vocabulary and vertical-flip bijections.

Matches the DeepMind ChessBench / Erik Schluntz bi-directional UCI superset:
- 1,792 non-promotion 4-character moves (all queen-ray and knight-hop pairs)
-   +88 White pawn promotions (22 rank 7->8 push/capture pairs x 4 pieces)
-   +88 Black pawn promotions (22 rank 2->1 push/capture pairs x 4 pieces)
= 1,968 total moves.

When Black-to-move boards are vertically flipped (rank r -> 7 - r, preserving
files a..h), all legal moves lie within the first 1,880 indices.
"""

from __future__ import annotations

import hashlib

import chess
import numpy as np

VOCAB_SIZE: int = 1968
CANONICAL_ACTIVE_SIZE: int = 1880
LC0_COMPACT_SIZE: int = 1858

_FILES = "abcdefgh"
_RANKS = "12345678"
_PROMO_PIECES = ("q", "r", "b", "n")
_PROMO_TO_SLOT = {"q": 0, "r": 1, "b": 2, "n": 3}

_QUEEN_DIRS = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)
_KNIGHT_OFFSETS = (
    (-2, -1),
    (-2, 1),
    (-1, -2),
    (-1, 2),
    (1, -2),
    (1, 2),
    (2, -1),
    (2, 1),
)


def _sq_name(rank: int, file: int) -> str:
    return f"{_FILES[file]}{_RANKS[rank]}"


def _build_vocabulary() -> tuple[str, ...]:
    non_promo: list[str] = []
    for from_sq in range(64):
        r1, f1 = divmod(from_sq, 8)
        src = _sq_name(r1, f1)
        destinations: set[int] = set()
        for dr, df in _QUEEN_DIRS:
            for step in range(1, 8):
                r2, f2 = r1 + dr * step, f1 + df * step
                if 0 <= r2 < 8 and 0 <= f2 < 8:
                    destinations.add(r2 * 8 + f2)
                else:
                    break
        for dr, df in _KNIGHT_OFFSETS:
            r2, f2 = r1 + dr, f1 + df
            if 0 <= r2 < 8 and 0 <= f2 < 8:
                destinations.add(r2 * 8 + f2)
        for to_sq in sorted(destinations):
            r2, f2 = divmod(to_sq, 8)
            non_promo.append(f"{src}{_sq_name(r2, f2)}")

    white_promos: list[str] = []
    for f1 in range(8):
        src = _sq_name(6, f1)
        for df in (-1, 0, 1):
            f2 = f1 + df
            if 0 <= f2 < 8:
                dst = _sq_name(7, f2)
                for p in _PROMO_PIECES:
                    white_promos.append(f"{src}{dst}{p}")

    black_promos: list[str] = []
    for f1 in range(8):
        src = _sq_name(1, f1)
        for df in (-1, 0, 1):
            f2 = f1 + df
            if 0 <= f2 < 8:
                dst = _sq_name(0, f2)
                for p in _PROMO_PIECES:
                    black_promos.append(f"{src}{dst}{p}")

    vocab = tuple(non_promo + white_promos + black_promos)
    if len(vocab) != VOCAB_SIZE:
        raise RuntimeError(f"Expected {VOCAB_SIZE} UCI moves, built {len(vocab)}")
    return vocab


IDX_TO_MOVE: tuple[str, ...] = _build_vocabulary()
MOVE_TO_IDX: dict[str, int] = {uci: idx for idx, uci in enumerate(IDX_TO_MOVE)}

# Indices corresponding to Lc0's 1,858 compact action space:
# 1,792 non-promo moves + 66 White underpromotions (n, b, r); queen promotions
# share the 4-char rank 7->8 slot.
LC0_COMPACT_INDICES: tuple[int, ...] = tuple(
    idx
    for idx in range(CANONICAL_ACTIVE_SIZE)
    if not (len(IDX_TO_MOVE[idx]) == 5 and IDX_TO_MOVE[idx][4] == "q")
)

# Precomputed square/promotion decompositions for vectorized policy & PV heads.
MOVE_FROM_SQ: tuple[int, ...] = tuple(
    (int(uci[1]) - 1) * 8 + (_FILES.index(uci[0])) for uci in IDX_TO_MOVE
)
MOVE_TO_SQ: tuple[int, ...] = tuple(
    (int(uci[3]) - 1) * 8 + (_FILES.index(uci[2])) for uci in IDX_TO_MOVE
)
MOVE_PROMO_SLOT: tuple[int, ...] = tuple(
    _PROMO_TO_SLOT[uci[4]] if len(uci) == 5 else -1 for uci in IDX_TO_MOVE
)


def flip_move_uci(uci: str) -> str:
    """Vertically flip a UCI move string (rank ``r -> 7 - r``, preserving files ``a..h``).

    Preserves any 5th promotion character (``q/r/b/n``) unchanged. Satisfies the
    exact involution ``flip_move_uci(flip_move_uci(m)) == m``.
    """
    if len(uci) not in (4, 5):
        raise ValueError(f"Invalid UCI move string: {uci!r}")
    r1 = str(9 - int(uci[1]))
    r2 = str(9 - int(uci[3]))
    return f"{uci[0]}{r1}{uci[2]}{r2}{uci[4:]}"


def unflip_move(uci: str, is_black_turn: bool) -> str:
    """Map a canonical side-to-move UCI move back to board coordinates."""
    return flip_move_uci(uci) if is_black_turn else uci


def legal_move_mask(board: chess.Board, flipped: bool = True) -> np.ndarray:
    """Return a boolean mask of shape ``(1968,)`` marking all legal moves.

    When ``flipped=True`` and ``board.turn == chess.BLACK``, legal moves are
    vertically flipped into canonical side-to-move-plays-upward coordinates.
    """
    mask = np.zeros(VOCAB_SIZE, dtype=bool)
    should_flip = flipped and (board.turn == chess.BLACK)
    for move in board.legal_moves:
        uci = move.uci()
        if should_flip:
            uci = flip_move_uci(uci)
        mask[MOVE_TO_IDX[uci]] = True
    return mask


def vocab_sha256() -> str:
    """Return the deterministic SHA-256 hex digest of the ordered 1,968-move vocabulary."""
    payload = "\n".join(IDX_TO_MOVE).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
