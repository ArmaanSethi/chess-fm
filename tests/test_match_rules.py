"""Deterministic regression tests for strict FIDE actual-rule match termination."""

from __future__ import annotations

import chess
import pytest

import chessfm.eval as chessfm_eval
from chessfm.eval.match_rules import (
    DEFAULT_MATCH_MAX_PLIES,
    is_strict_game_over,
    strict_game_outcome,
    summarize_terminations,
)

# Reproducer extracted directly from Round 2.1 of the Phase 2 MCTS-64 Stockfish 3000 PGN:
# White king oscillates f1-e1-f1 while Black queen steps d4-d8-d4-d7. After 7 plies,
# Black has a legal repeating move (d7d4 -> 3-fold) AND mate-in-1 (d7d1#).
SMOKING_GUN_START_FEN = "8/8/6p1/p7/P2q4/5k2/8/5K2 w - - 0 77"
SMOKING_GUN_PREFIX_MOVES = ("f1e1", "d4d8", "e1f1", "d8d4", "f1e1", "d4d7", "e1f1")


def test_smoking_gun_twofold_mate_in_one_does_not_draw() -> None:
    """A legal repeating move must NEVER preempt a winning move or mate-in-1."""
    board = chess.Board(SMOKING_GUN_START_FEN)
    for uci in SMOKING_GUN_PREFIX_MOVES:
        board.push_uci(uci)
        assert is_strict_game_over(board) is False

    # Negative controls proving python-chess's claim_draw=True footgun fires here:
    assert board.can_claim_threefold_repetition() is True
    assert board.is_game_over(claim_draw=True) is True
    assert board.is_repetition(3) is False
    assert is_strict_game_over(board) is False

    # Branch A: Black delivers mate-in-1 (Qd7-d1#) -> genuine 0-1 checkmate.
    mate_board = board.copy(stack=True)
    mate_board.push_uci("d7d1")
    assert is_strict_game_over(mate_board) is True
    assert strict_game_outcome(mate_board) == ("0-1", "checkmate")

    # Branch B: Black chooses the repeating move (Qd7-d4) -> genuine actual 3-fold draw.
    rep_board = board.copy(stack=True)
    rep_board.push_uci("d7d4")
    assert rep_board.is_repetition(3) is True
    assert is_strict_game_over(rep_board) is True
    assert strict_game_outcome(rep_board) == ("1/2-1/2", "threefold_repetition_actual")

    # Mirrored White-to-move position: White has mate-in-1 (Qd2-d8#) alongside
    # a claimable 3-fold repetition move (Qd2-d5).
    mirrored = chess.Board("5k2/8/5K2/p2Q4/P7/6P1/8/8 b - - 0 77")
    for uci in ("f8e8", "d5d1", "e8f8", "d1d5", "f8e8", "d5d2", "e8f8"):
        mirrored.push_uci(uci)
        assert is_strict_game_over(mirrored) is False
    assert mirrored.can_claim_threefold_repetition() is True
    assert mirrored.is_game_over(claim_draw=True) is True
    assert is_strict_game_over(mirrored) is False

    mirrored.push_uci("d2d8")
    assert is_strict_game_over(mirrored) is True
    assert strict_game_outcome(mirrored) == ("1-0", "checkmate")


def test_hm99_claimable_fifty_move_with_mate_in_one_does_not_draw() -> None:
    """At halfmove_clock=99, claim_draw=True prematurely draws even with mate-in-1."""
    board = chess.Board("6k1/5ppp/8/8/8/8/8/3R2K1 w - - 99 60")

    # Negative controls for python-chess's claim_draw=True footgun:
    assert board.can_claim_fifty_moves() is True
    assert board.is_game_over(claim_draw=True) is True
    assert board.is_fifty_moves() is False
    assert is_strict_game_over(board) is False

    # Delivering checkmate on the 100th halfmove MUST score checkmate (FIDE Art. 5.1.1).
    board.push_uci("d1d8")
    assert board.is_checkmate() is True
    assert is_strict_game_over(board) is True
    assert strict_game_outcome(board) == ("1-0", "checkmate")


def test_actual_threefold_repetition_triggers_draw() -> None:
    """3-fold repetition triggers only after the 3rd occurrence is actually played."""
    board = chess.Board()
    seven_plies = ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1")
    for uci in seven_plies:
        board.push_uci(uci)
        assert is_strict_game_over(board) is False

    # Negative control: ply 7 is claimable, NOT actual 3-fold.
    assert board.can_claim_threefold_repetition() is True
    assert board.is_game_over(claim_draw=True) is True
    assert is_strict_game_over(board) is False

    # 8th ply actually reaches the starting position for the 3rd time.
    board.push_uci("f6g8")
    assert board.is_repetition(3) is True
    assert is_strict_game_over(board) is True
    assert strict_game_outcome(board) == ("1/2-1/2", "threefold_repetition_actual")


def test_actual_fifty_move_rule_triggers_draw() -> None:
    """50-move rule triggers only once halfmove_clock reaches 100 on the board."""
    board = chess.Board("4k3/8/8/8/8/8/8/4K2R w - - 99 60")
    assert board.can_claim_fifty_moves() is True
    assert is_strict_game_over(board) is False

    board.push_uci("h1h2")
    assert board.halfmove_clock == 100
    assert board.is_fifty_moves() is True
    assert is_strict_game_over(board) is True
    assert strict_game_outcome(board) == ("1/2-1/2", "fifty_move_rule")


def test_automatic_terminations_and_max_plies_cap() -> None:
    """Verify all automatic FIDE terminals and the max-plies cap fallback."""
    assert DEFAULT_MATCH_MAX_PLIES == 400

    # Checkmate (1-0)
    cm_white = chess.Board("6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1")
    cm_white.push_uci("d1d8")
    assert is_strict_game_over(cm_white) is True
    assert strict_game_outcome(cm_white) == ("1-0", "checkmate")

    # Checkmate (0-1, Fool's mate)
    cm_black = chess.Board()
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        cm_black.push_uci(uci)
    assert is_strict_game_over(cm_black) is True
    assert strict_game_outcome(cm_black) == ("0-1", "checkmate")

    # Stalemate
    stalemate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert is_strict_game_over(stalemate) is True
    assert strict_game_outcome(stalemate) == ("1/2-1/2", "stalemate")

    # Insufficient material (K vs K)
    insuff = chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    assert is_strict_game_over(insuff) is True
    assert strict_game_outcome(insuff) == ("1/2-1/2", "insufficient_material")

    # 75-move automatic rule
    sfive = chess.Board("4k3/8/8/8/8/8/8/4K2R w - - 149 90")
    sfive.push_uci("h1h2")
    assert is_strict_game_over(sfive) is True
    assert strict_game_outcome(sfive) == ("1/2-1/2", "seventyfive_moves")

    # 5-fold automatic repetition (16 plies -> 5th occurrence of starting board)
    fivefold = chess.Board()
    for _ in range(4):
        for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
            fivefold.push_uci(uci)
    assert fivefold.is_fivefold_repetition() is True
    assert is_strict_game_over(fivefold) is True
    assert strict_game_outcome(fivefold) == ("1/2-1/2", "fivefold_repetition")

    # Non-terminal board fallback -> max_plies_cap (or custom label)
    ongoing = chess.Board()
    assert is_strict_game_over(ongoing) is False
    assert strict_game_outcome(ongoing) == ("1/2-1/2", "max_plies_cap")
    assert strict_game_outcome(ongoing, max_plies_termination="custom_cap") == (
        "1/2-1/2",
        "custom_cap",
    )


def test_summarize_terminations_deterministic_sorted() -> None:
    """summarize_terminations returns deterministic key-sorted counts."""
    counts = summarize_terminations(
        [
            "threefold_repetition_actual",
            "checkmate",
            "stalemate",
            "checkmate",
            "fifty_move_rule",
            "checkmate",
        ]
    )
    assert list(counts.keys()) == [
        "checkmate",
        "fifty_move_rule",
        "stalemate",
        "threefold_repetition_actual",
    ]
    assert counts == {
        "checkmate": 3,
        "fifty_move_rule": 1,
        "stalemate": 1,
        "threefold_repetition_actual": 1,
    }
    assert summarize_terminations([]) == {}


def test_eval_package_lazy_reexports() -> None:
    """chessfm.eval lazily re-exports match_rules helpers without eager import warnings."""
    assert chessfm_eval.DEFAULT_MATCH_MAX_PLIES == 400
    assert chessfm_eval.is_strict_game_over is is_strict_game_over
    assert chessfm_eval.strict_game_outcome is strict_game_outcome
    assert chessfm_eval.summarize_terminations is summarize_terminations
    with pytest.raises(AttributeError):
        _ = chessfm_eval.nonexistent_attr  # type: ignore[attr-defined]
