"""Strict FIDE actual-rule chess match termination helpers.

Replaces python-chess's claim-draw mode (which calls
``can_claim_threefold_repetition()`` and ``can_claim_fifty_moves()`` and
prematurely forces ``1/2-1/2`` draws when the side-to-move merely has a legal
repeating or 50th-quiet move, even with mate-in-1 on the board).
"""

from __future__ import annotations

from collections.abc import Iterable

import chess

DEFAULT_MATCH_MAX_PLIES: int = 400  # 200 full moves


def is_strict_game_over(board: chess.Board) -> bool:
    """Return True iff ``board`` has reached an actual FIDE terminal state.

    Checks ONLY:
    - Automatic terminals via ``board.is_game_over(claim_draw=False)``
      (checkmate, stalemate, insufficient material, 75-move, 5-fold).
    - Actual 3-fold repetition already on the board (``board.is_repetition(3)``).
    - Actual 50-move rule already reached (``board.is_fifty_moves()``).

    Never invokes claim-draw mode / ``can_claim_threefold_repetition()`` /
    ``can_claim_fifty_moves()``.
    """
    return board.is_game_over(claim_draw=False) or board.is_repetition(3) or board.is_fifty_moves()


def strict_game_outcome(
    board: chess.Board,
    *,
    max_plies_termination: str = "max_plies_cap",
) -> tuple[str, str]:
    """Return ``(result_str, termination_name)`` under strict actual-rule FIDE semantics.

    Precedence:
    1. ``board.outcome(claim_draw=False)`` -> ``checkmate``, ``stalemate``,
       ``insufficient_material``, ``seventyfive_moves``, ``fivefold_repetition``.
       (Guarantees checkmate always takes precedence over 50/75-move draws.)
    2. ``board.is_repetition(3)`` -> ``("1/2-1/2", "threefold_repetition_actual")``.
    3. ``board.is_fifty_moves()`` -> ``("1/2-1/2", "fifty_move_rule")``.
    4. Otherwise (ply cap reached) -> ``("1/2-1/2", max_plies_termination)``.
    """
    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        return outcome.result(), outcome.termination.name.lower()
    if board.is_repetition(3):
        return "1/2-1/2", "threefold_repetition_actual"
    if board.is_fifty_moves():
        return "1/2-1/2", "fifty_move_rule"
    return "1/2-1/2", max_plies_termination


def summarize_terminations(terminations: Iterable[str]) -> dict[str, int]:
    """Return a deterministic sorted count mapping of termination names."""
    counts: dict[str, int] = {}
    for term in terminations:
        key = str(term)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))
