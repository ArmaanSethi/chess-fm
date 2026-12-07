"""4-Tier Evaluation Suite for ChessFM."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chessfm.eval.match_rules import (
        DEFAULT_MATCH_MAX_PLIES,
        is_strict_game_over,
        strict_game_outcome,
        summarize_terminations,
    )
    from chessfm.eval.suite import (
        evaluate_board_probes,
        evaluate_coaching_faithfulness,
        evaluate_static_positions,
        generate_board_probes,
        run_demo_suite,
        summarize_paired_match,
    )

_MATCH_RULES_EXPORTS = frozenset(
    {
        "DEFAULT_MATCH_MAX_PLIES",
        "is_strict_game_over",
        "strict_game_outcome",
        "summarize_terminations",
    }
)
_SUITE_EXPORTS = frozenset(
    {
        "evaluate_board_probes",
        "evaluate_coaching_faithfulness",
        "evaluate_static_positions",
        "generate_board_probes",
        "run_demo_suite",
        "summarize_paired_match",
    }
)

__all__ = [
    "DEFAULT_MATCH_MAX_PLIES",
    "evaluate_board_probes",
    "evaluate_coaching_faithfulness",
    "evaluate_static_positions",
    "generate_board_probes",
    "is_strict_game_over",
    "run_demo_suite",
    "strict_game_outcome",
    "summarize_paired_match",
    "summarize_terminations",
]


def __getattr__(name: str) -> Any:
    """Lazily re-export eval helpers so ``python -m chessfm.eval.suite`` stays warning-free."""
    if name in _SUITE_EXPORTS:
        suite = import_module("chessfm.eval.suite")
        return getattr(suite, name)
    if name in _MATCH_RULES_EXPORTS:
        match_rules = import_module("chessfm.eval.match_rules")
        return getattr(match_rules, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
