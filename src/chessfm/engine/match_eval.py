"""Fastchess match runner command builder and Pentanomial SPRT analytics.

Provides:
- :class:`FastchessConfig` and :func:`build_fastchess_cmd` for paired reversed-
  color opening matches with logistic SPRT stopping.
- :func:`parse_fastchess_output` for extracting W/D/L, pentanomial counts
  ``(LL, LD, DD+WL, WD, WW)``, Elo difference, LLR, and SPRT verdict.
- :func:`compute_sprt_bounds` and :func:`compute_pentanomial_llr` for exact
  statistical validation of engine strength gains.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

_SCORE_RE = re.compile(
    r"Score of .+? vs .+?:\s*(\d+)\s*-\s*(\d+)\s*-\s*(\d+)\s*\[([0-9.]+)\]\s*(\d+)"
)
_ELO_RE = re.compile(
    r"Elo difference:\s*([+-]?(?:\d+(?:\.\d+)?|inf|nan))\s*\+/-\s*([+-]?(?:\d+(?:\.\d+)?|inf|nan))",
    re.IGNORECASE,
)
_PTNML_RE = re.compile(r"Ptnml\(0-2\):\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)")
_SPRT_RE = re.compile(
    r"SPRT:\s*llr\s*([+-]?\d+(?:\.\d+)?)\s*\([^)]*\),\s*lbound\s*([+-]?\d+(?:\.\d+)?),\s*ubound\s*([+-]?\d+(?:\.\d+)?)(.*)",
    re.IGNORECASE,
)


@dataclass
class FastchessConfig:
    """Configuration for a ``fastchess`` head-to-head SPRT or fixed-round match."""

    fastchess_bin: str = "fastchess"
    engine1_cmd: str = "chessfm-uci"
    engine1_name: str = "ChessFM"
    engine1_options: dict[str, str] = field(default_factory=dict)
    engine2_cmd: str = "stockfish"
    engine2_name: str = "Stockfish"
    engine2_options: dict[str, str] = field(default_factory=dict)
    tc: str | None = "10+0.1"
    nodes: int | None = None
    openings_file: str | None = None
    openings_format: str = "epd"
    openings_order: str = "random"
    concurrency: int = 4
    rounds: int = 500
    repeat: bool = True
    recover: bool = True
    pgnout: str | None = None
    sprt_elo0: float | None = 0.0
    sprt_elo1: float | None = 10.0
    sprt_alpha: float = 0.05
    sprt_beta: float = 0.05
    sprt_model: str = "logistic"


def _engine_args(cmd: str, name: str, options: dict[str, str]) -> list[str]:
    args = ["-engine", f"cmd={cmd}", f"name={name}"]
    for key, val in options.items():
        args.append(f"option.{key}={val}")
    return args


def build_fastchess_cmd(config: FastchessConfig) -> list[str]:
    """Build a ``fastchess`` CLI command list from ``config``."""
    cmd: list[str] = [config.fastchess_bin]
    cmd.extend(_engine_args(config.engine1_cmd, config.engine1_name, config.engine1_options))
    cmd.extend(_engine_args(config.engine2_cmd, config.engine2_name, config.engine2_options))

    each_args = ["-each", "proto=uci"]
    if config.nodes is not None:
        each_args.append(f"nodes={int(config.nodes)}")
    elif config.tc:
        each_args.append(f"tc={config.tc}")
    cmd.extend(each_args)

    cmd.extend(["-rounds", str(int(config.rounds))])
    cmd.extend(["-concurrency", str(max(1, int(config.concurrency)))])

    if config.repeat:
        cmd.append("-repeat")
    if config.recover:
        cmd.append("-recover")

    if config.openings_file:
        cmd.extend(
            [
                "-openings",
                f"file={config.openings_file}",
                f"format={config.openings_format}",
                f"order={config.openings_order}",
            ]
        )

    if config.sprt_elo0 is not None and config.sprt_elo1 is not None:
        cmd.extend(
            [
                "-sprt",
                f"elo0={config.sprt_elo0}",
                f"elo1={config.sprt_elo1}",
                f"alpha={config.sprt_alpha}",
                f"beta={config.sprt_beta}",
                f"model={config.sprt_model}",
            ]
        )

    if config.pgnout:
        cmd.extend(["-pgnout", f"file={config.pgnout}"])

    return cmd


def compute_sprt_bounds(alpha: float = 0.05, beta: float = 0.05) -> tuple[float, float]:
    """Compute Wald SPRT ``(lower_bound, upper_bound)`` for error rates ``alpha, beta``."""
    if not (0.0 < alpha < 1.0) or not (0.0 < beta < 1.0):
        raise ValueError(f"alpha and beta must be in (0, 1), got alpha={alpha}, beta={beta}")
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)
    return (lower, upper)


def _elo_to_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def compute_pentanomial_llr(
    ll: int,
    ld: int,
    dd_wl: int,
    wd: int,
    ww: int,
    elo0: float,
    elo1: float,
) -> float:
    """Compute the logistic Pentanomial SPRT log-likelihood ratio (LLR).

    Uses the 5 paired-game outcome buckets ``(LL, LD, DD+WL, WD, WW)`` with
    pair scores ``(0.0, 0.25, 0.5, 0.75, 1.0)`` and the generalized normal /
    Fishtest logistic pentanomial approximation.
    """
    counts = (int(ll), int(ld), int(dd_wl), int(wd), int(ww))
    if any(c < 0 for c in counts):
        raise ValueError(f"Pentanomial counts must be non-negative, got {counts}")
    n_pairs = sum(counts)
    if n_pairs == 0:
        return 0.0

    # Regularize empty buckets minimally to avoid degenerate zero variance.
    scores = (0.0, 0.25, 0.5, 0.75, 1.0)
    reg_counts = [c if c > 0 else 0.5 for c in counts]
    reg_total = sum(reg_counts)
    probs = [c / reg_total for c in reg_counts]

    mu = sum(p * s for p, s in zip(probs, scores, strict=True))
    var = sum(p * (s - mu) ** 2 for p, s in zip(probs, scores, strict=True))
    var = max(var, 1e-9)

    mu0 = _elo_to_score(elo0)
    mu1 = _elo_to_score(elo1)
    return 0.5 * n_pairs * math.log((var + (mu - mu0) ** 2) / (var + (mu - mu1) ** 2))


def _parse_float(token: str) -> float | None:
    try:
        val = float(token)
    except ValueError:
        return None
    if math.isnan(val):
        return None
    return val


def parse_fastchess_output(stdout: str) -> dict[str, Any]:
    """Parse ``fastchess`` stdout into structured W/D/L, pentanomial, Elo, and SPRT metrics."""
    result: dict[str, Any] = {
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "games": 0,
        "score_rate": 0.0,
        "pentanomial": None,
        "elo_diff": None,
        "elo_error": None,
        "llr": None,
        "lbound": None,
        "ubound": None,
        "sprt_status": None,
    }

    score_matches = list(_SCORE_RE.finditer(stdout))
    if score_matches:
        m = score_matches[-1]
        wins = int(m.group(1))
        losses = int(m.group(2))
        draws = int(m.group(3))
        games = int(m.group(5))
        result["wins"] = wins
        result["losses"] = losses
        result["draws"] = draws
        result["games"] = games
        result["score_rate"] = ((wins + 0.5 * draws) / games) if games > 0 else 0.0

    elo_matches = list(_ELO_RE.finditer(stdout))
    if elo_matches:
        m = elo_matches[-1]
        result["elo_diff"] = _parse_float(m.group(1))
        result["elo_error"] = _parse_float(m.group(2))

    ptnml_matches = list(_PTNML_RE.finditer(stdout))
    if ptnml_matches:
        m = ptnml_matches[-1]
        result["pentanomial"] = tuple(int(m.group(i)) for i in range(1, 6))

    sprt_matches = list(_SPRT_RE.finditer(stdout))
    if sprt_matches:
        m = sprt_matches[-1]
        result["llr"] = float(m.group(1))
        result["lbound"] = float(m.group(2))
        result["ubound"] = float(m.group(3))
        tail = m.group(4).lower()
        if "h1" in tail and "accepted" in tail:
            result["sprt_status"] = "H1"
        elif "h0" in tail and "accepted" in tail:
            result["sprt_status"] = "H0"
        elif result["llr"] >= result["ubound"]:
            result["sprt_status"] = "H1"
        elif result["llr"] <= result["lbound"]:
            result["sprt_status"] = "H0"
        else:
            result["sprt_status"] = "running"

    return result
