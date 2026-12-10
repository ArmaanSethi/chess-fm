"""Unit tests for scripts/verify_phase.py deterministic verification helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "verify_phase.py"


def _load_verify_phase():
    spec = importlib.util.spec_from_file_location("verify_phase", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_find_executable_claim_draw_true_ignores_docstrings_and_comments() -> None:
    vp = _load_verify_phase()
    src = '''"""We never pass claim_draw=True here."""
# claim_draw=True is banned
def ok(board):
    return board.is_game_over(claim_draw=False)
'''
    assert vp._find_executable_claim_draw_true(src) == []


def test_find_executable_claim_draw_true_catches_call_keyword() -> None:
    vp = _load_verify_phase()
    src = """def bad(board):
    return board.is_game_over(claim_draw=True)
"""
    assert vp._find_executable_claim_draw_true(src) == [2]


def test_check_interp_exports_passes() -> None:
    vp = _load_verify_phase()
    res = vp.check_interp_exports()
    assert res["passed"] is True
    assert res["sorted"] is True
    assert res["unique"] is True
    assert res["count"] >= 305
