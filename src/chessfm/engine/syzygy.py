"""Syzygy endgame tablebase prober with graceful auto-disable.

Provides exact WDL and DTZ lookups via ``chess.syzygy.open_tablebase`` when
tablebase files are present, and cleanly disables itself (``available == False``)
when ``path`` is ``None``, missing, or contains no ``.rtbw``/``.rtbz`` files.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import chess
import chess.syzygy


class SyzygyProber:
    """Thin wrapper over ``chess.syzygy.Tablebase`` for MCTS terminal cutoffs."""

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        max_pieces: int = 6,
    ) -> None:
        self.path: Path | None = Path(path) if path else None
        self.max_pieces: int = max(2, int(max_pieces))
        self._tablebase: chess.syzygy.Tablebase | None = None
        self.available: bool = False

        if self.path is not None and self.path.exists() and self.path.is_dir():
            has_tb_files = any(
                child.suffix.lower() in {".rtbw", ".rtbz"} for child in self.path.iterdir()
            )
            if has_tb_files:
                try:
                    self._tablebase = chess.syzygy.open_tablebase(str(self.path))
                    self.available = True
                except OSError:
                    self._tablebase = None
                    self.available = False

    def _can_probe(self, board: chess.Board) -> bool:
        return (
            self.available
            and self._tablebase is not None
            and not board.castling_rights
            and board.occupied.bit_count() <= self.max_pieces
        )

    def probe_wdl(self, board: chess.Board) -> tuple[float, float, float] | None:
        """Probe exact WDL ``(win, draw, loss)`` from side-to-move perspective.

        Cursed wins (``+1``) and blessed losses (``-1``) are mapped to exact
        draws ``(0.0, 1.0, 0.0)`` under the 50-move rule. Returns ``None`` if
        unavailable or if the position is outside tablebase coverage.
        """
        if not self._can_probe(board) or self._tablebase is None:
            return None
        try:
            wdl_val = self._tablebase.probe_wdl(board)
        except (KeyError, chess.syzygy.MissingTableError, OSError):
            return None

        if wdl_val >= 2:
            return (1.0, 0.0, 0.0)
        if wdl_val <= -2:
            return (0.0, 0.0, 1.0)
        return (0.0, 1.0, 0.0)

    def probe_dtz(self, board: chess.Board) -> int | None:
        """Probe exact distance-to-zeroing (DTZ) in plies, or ``None``."""
        if not self._can_probe(board) or self._tablebase is None:
            return None
        try:
            return int(self._tablebase.probe_dtz(board))
        except (KeyError, chess.syzygy.MissingTableError, OSError):
            return None

    def close(self) -> None:
        """Release underlying tablebase file handles."""
        if self._tablebase is not None:
            self._tablebase.close()
            self._tablebase = None
        self.available = False

    def __enter__(self) -> SyzygyProber:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
