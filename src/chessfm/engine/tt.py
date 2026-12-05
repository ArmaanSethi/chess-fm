"""Path-aware Zobrist transposition table for ChessFM MCTS search.

Caches neural network evaluations keyed by ``chess.polyglot.zobrist_hash(board)``
with O(1) LRU eviction, while enforcing a path-aware repetition guard so
transpositions never mask 2-fold/3-fold repetition draws along the active search
or game path.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

import chess
import chess.polyglot
import numpy as np

DRAW_WDL: tuple[float, float, float] = (0.0, 1.0, 0.0)


@dataclass
class TTEntry:
    """Cached neural evaluation and search statistics for a chess position."""

    policy_priors: dict[str, float] = field(default_factory=dict)
    wdl: tuple[float, float, float] = DRAW_WDL
    mlh: float = 0.0
    visits: int = 0
    value_sum: float = 0.0
    is_repetition_draw: bool = False


class TranspositionTable:
    """Bounded-capacity Zobrist-keyed transposition table with LRU eviction.

    Enforces a path-aware repetition guard in :meth:`lookup`: whenever the
    queried board's Zobrist hash already appears in ``path_hashes`` (at least
    ``repetition_threshold`` times), :meth:`lookup` overrides any cached
    evaluation and returns an exact draw ``(0.0, 1.0, 0.0)`` so transpositions
    can never hide repetition draws.
    """

    # Approximate memory footprint per entry used by ``from_hash_mb``.
    BYTES_PER_ENTRY_ESTIMATE: int = 512

    def __init__(self, max_entries: int = 65_536) -> None:
        if max_entries <= 0:
            raise ValueError(f"max_entries must be positive, got {max_entries}")
        self.max_entries = int(max_entries)
        self._table: OrderedDict[int, TTEntry] = OrderedDict()
        self.hits: int = 0
        self.misses: int = 0
        self.repetition_overrides: int = 0

    @classmethod
    def from_hash_mb(cls, hash_mb: int) -> TranspositionTable:
        """Construct a table sized approximately to ``hash_mb`` megabytes."""
        mb = max(1, int(hash_mb))
        max_entries = max(128, (mb * 1024 * 1024) // cls.BYTES_PER_ENTRY_ESTIMATE)
        return cls(max_entries=max_entries)

    @staticmethod
    def board_hash(board: chess.Board) -> int:
        """Return the canonical Polyglot Zobrist hash for ``board``."""
        return int(chess.polyglot.zobrist_hash(board))

    @staticmethod
    def _is_path_repetition(
        key: int,
        path_hashes: Collection[int] | None,
        repetition_threshold: int,
    ) -> bool:
        if not path_hashes or repetition_threshold <= 0:
            return False
        if isinstance(path_hashes, Mapping):
            return int(path_hashes.get(key, 0)) >= repetition_threshold
        if isinstance(path_hashes, (set, frozenset)):
            return key in path_hashes
        count = 0
        for h in path_hashes:
            if h == key:
                count += 1
                if count >= repetition_threshold:
                    return True
        return False

    def lookup(
        self,
        board: chess.Board,
        path_hashes: Collection[int] | None = None,
        *,
        repetition_threshold: int = 1,
    ) -> TTEntry | None:
        """Look up ``board`` in the table with path-aware repetition protection.

        Args:
            board: Position to query.
            path_hashes: Zobrist hashes of ancestor positions along the active
                game/search path (excluding ``board`` itself).
            repetition_threshold: Minimum number of prior occurrences in
                ``path_hashes`` that trigger a repetition draw override. Default
                ``1`` triggers on 2-fold repetition in search.

        Returns:
            A :class:`TTEntry` with exact draw WDL ``(0.0, 1.0, 0.0)`` if the
            position repeats along ``path_hashes``; otherwise the cached
            :class:`TTEntry` on hit, or ``None`` on miss.
        """
        key = self.board_hash(board)
        if self._is_path_repetition(key, path_hashes, repetition_threshold):
            self.repetition_overrides += 1
            cached = self._table.get(key)
            priors = dict(cached.policy_priors) if cached is not None else {}
            return TTEntry(
                policy_priors=priors,
                wdl=DRAW_WDL,
                mlh=0.0,
                visits=1,
                value_sum=0.0,
                is_repetition_draw=True,
            )

        entry = self._table.get(key)
        if entry is None:
            self.misses += 1
            return None

        self._table.move_to_end(key)
        self.hits += 1
        return entry

    def store(
        self,
        board: chess.Board,
        policy_priors: Mapping[str, float] | np.ndarray,
        wdl: tuple[float, float, float],
        mlh: float,
        visits: int = 1,
        value_sum: float = 0.0,
    ) -> TTEntry:
        """Insert or update an entry for ``board``, evicting LRU if at capacity."""
        key = self.board_hash(board)
        if isinstance(policy_priors, Mapping):
            priors_dict = {str(k): float(v) for k, v in policy_priors.items()}
        else:
            priors_dict = {}

        entry = TTEntry(
            policy_priors=priors_dict,
            wdl=(float(wdl[0]), float(wdl[1]), float(wdl[2])),
            mlh=float(mlh),
            visits=int(visits),
            value_sum=float(value_sum),
            is_repetition_draw=False,
        )
        self._table[key] = entry
        self._table.move_to_end(key)
        while len(self._table) > self.max_entries:
            self._table.popitem(last=False)
        return entry

    def clear(self) -> None:
        """Remove all cached entries and reset counters."""
        self._table.clear()
        self.hits = 0
        self.misses = 0
        self.repetition_overrides = 0

    def __len__(self) -> int:
        return len(self._table)

    def __contains__(self, board: chess.Board) -> bool:
        return self.board_hash(board) in self._table

    def stats(self) -> dict[str, int | float]:
        """Return table occupancy and hit/miss statistics."""
        total = self.hits + self.misses
        return {
            "size": len(self._table),
            "max_entries": self.max_entries,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / total) if total > 0 else 0.0,
            "repetition_overrides": self.repetition_overrides,
        }
