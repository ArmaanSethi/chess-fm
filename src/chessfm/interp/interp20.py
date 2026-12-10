"""INTERP #20: Forensic PGN Non-Transitivity & Blunder-Anatomy Autopsy.

Closes NeurIPS Area Chair Gap ``G2`` by dissecting why ``LoopChess-50M-PLN (R=12)``
leads ``LoopChess-50M Base (R=8)`` by ``+73.36`` Elo on Stockfish 17.1 ``2400–3000``
anchors at ``MCTS-64`` yet ties dead-even in direct Strict-FIDE ``MCTS-64`` H2H #2
(``34W-15D-35L``, ``Delta Elo = -4.14``, ``p_two = 1.0000``), whereas ``Dense-58M``
beats ``Base (R=8)`` transitively across BOTH Stockfish ladders (``+133.99`` Elo)
and direct H2H #1 (``+138.99`` Elo, ``p_two = 7e-5``).

All statistical and forensic routines in this module are pure, deterministic,
float64-based, and accept precomputed Stockfish 17.1 centipawn lookups keyed by
canonical 4-field FEN so the entire analysis pipeline is 100% unit-testable
without spawning external engines.
"""

from __future__ import annotations

import io
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import chess
import chess.pgn
import numpy as np

from chessfm.data_generation.phase_sampler import GamePhase
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import holm_bonferroni_adjust

CP_CLIP: float = 1000.0
MATERIAL_PLY_CHECKPOINTS: tuple[int, ...] = (20, 40, 60, 80)
PHASES: tuple[GamePhase, GamePhase, GamePhase] = ("opening", "middlegame", "endgame")
CONTESTED_EVAL_CAP: float = 300.0

_MINOR_MAJOR_TYPES: tuple[chess.PieceType, ...] = (
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
)
_PIECE_CP_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}
_ANCHOR_ELO_RE = re.compile(r"(?:Elo\s+|elo_)(\d{3,4})")


# ---------------------------------------------------------------------------
# Low-level chess & FEN helpers
# ---------------------------------------------------------------------------


def canonical_fen4(fen: str) -> str:
    """Return canonical 4-field FEN (placement, side-to-move, castling, ep)."""
    parts = fen.strip().split()
    if len(parts) < 4:
        raise ValueError(f"Expected FEN with at least 4 fields, got {fen!r}")
    return " ".join(parts[:4])


def classify_board_phase(board: chess.Board) -> GamePhase:
    """Classify a ``chess.Board`` into opening / middlegame / endgame.

    Matches :func:`chessfm.data_generation.phase_sampler.classify_game_phase`
    identically while avoiding repeated FEN string re-parsing during game replay.
    """
    minor_major = sum(
        len(board.pieces(piece_type, color))
        for piece_type in _MINOR_MAJOR_TYPES
        for color in (chess.WHITE, chess.BLACK)
    )
    kings = len(board.pieces(chess.KING, chess.WHITE)) + len(board.pieces(chess.KING, chess.BLACK))
    non_pawn_pieces = minor_major + kings
    queens = len(board.pieces(chess.QUEEN, chess.WHITE)) + len(
        board.pieces(chess.QUEEN, chess.BLACK)
    )

    if non_pawn_pieces <= 6 or (queens == 0 and minor_major <= 6):
        return "endgame"
    if board.fullmove_number <= 10 and minor_major >= 10:
        return "opening"
    return "middlegame"


def board_piece_counts(board: chess.Board) -> tuple[int, int]:
    """Return ``(non_pawn_pieces, total_pieces)`` on ``board``."""
    total = len(board.piece_map())
    pawns = len(board.pieces(chess.PAWN, chess.WHITE)) + len(board.pieces(chess.PAWN, chess.BLACK))
    return (total - pawns, total)


def material_balance_cp(board: chess.Board, pov_color: chess.Color) -> int:
    """Compute standard material balance in centipawns from ``pov_color`` POV."""
    total = 0
    for piece_type, value in _PIECE_CP_VALUES.items():
        if value == 0:
            continue
        own = len(board.pieces(piece_type, pov_color))
        opp = len(board.pieces(piece_type, not pov_color))
        total += (own - opp) * value
    return int(total)


def classify_strict_fide_termination(
    board: chess.Board,
    plies: int,
    *,
    max_plies: int = 400,
) -> str:
    """Classify final game termination under strict FIDE rules."""
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient_material"
    if board.is_fifty_moves():
        return "fifty_move_rule"
    if board.is_repetition(3):
        return "threefold_repetition_actual"
    if plies >= max_plies:
        return "max_plies_cap"
    return "other"


def parse_anchor_elo(name: str) -> int | None:
    """Extract integer Stockfish anchor Elo from a player header or path."""
    match = _ANCHOR_ELO_RE.search(name)
    return int(match.group(1)) if match else None


def parse_pair_index(headers: Mapping[str, str]) -> int | None:
    """Extract zero-based opening pair index from PGN headers."""
    raw_pair = headers.get("PairIndex", "").strip()
    if raw_pair.isdigit():
        return int(raw_pair)
    raw_round = headers.get("Round", "").strip()
    if "." in raw_round:
        head = raw_round.split(".", 1)[0]
        if head.isdigit() and int(head) >= 1:
            return int(head) - 1
    return None


def score_from_result(result: str, focus_color: Literal["white", "black"]) -> float:
    """Convert PGN result string into focus player's numeric score."""
    if result == "1-0":
        return 1.0 if focus_color == "white" else 0.0
    if result == "0-1":
        return 0.0 if focus_color == "white" else 1.0
    if result == "1/2-1/2":
        return 0.5
    raise ValueError(f"Unsupported PGN result string: {result!r}")


# ---------------------------------------------------------------------------
# PGN parsing & representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedGame:
    """Immutable, replayed record of one strict-FIDE chess game."""

    pool_id: str
    game_id: str
    white: str
    black: str
    focus_player: str
    opponent: str
    focus_color: Literal["white", "black"]
    result_str: str
    focus_score: float
    termination: str
    anchor_elo: int | None
    pair_index: int | None
    opening_fen4: str
    eco: str
    plies: int
    final_phase: GamePhase
    final_non_pawn_pieces: int
    final_total_pieces: int
    material_at_plies: dict[int, int | None]
    fen4_trajectory: tuple[str, ...]
    phase_trajectory: tuple[GamePhase, ...]
    moves_uci: tuple[str, ...]
    mover_is_focus: tuple[bool, ...]
    terminal_eval_white: float | None


def parse_pgn_stream(
    stream: io.TextIOBase,
    *,
    pool_id: str,
    focus_player_matcher: str,
    anchor_elo_override: int | None = None,
    max_plies: int = 400,
    start_index: int = 0,
) -> list[ParsedGame]:
    """Parse and strictly replay all PGN games from ``stream``."""
    parsed: list[ParsedGame] = []
    idx = start_index
    while True:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        headers = game.headers
        white = str(headers.get("White", "")).strip()
        black = str(headers.get("Black", "")).strip()
        white_match = focus_player_matcher in white
        black_match = focus_player_matcher in black
        if white_match == black_match:
            raise ValueError(
                f"Ambiguous focus player matcher {focus_player_matcher!r} for "
                f"White={white!r}, Black={black!r} in pool {pool_id!r}"
            )
        focus_color: Literal["white", "black"] = "white" if white_match else "black"
        focus_player = white if white_match else black
        opponent = black if white_match else white
        focus_chess_color = chess.WHITE if focus_color == "white" else chess.BLACK

        result_str = str(headers.get("Result", "")).strip()
        focus_score = score_from_result(result_str, focus_color)
        anchor_elo = (
            anchor_elo_override if anchor_elo_override is not None else parse_anchor_elo(opponent)
        )
        pair_index = parse_pair_index(headers)
        eco = str(headers.get("ECO", "")).strip()

        board = game.board()
        fen4_list: list[str] = [canonical_fen4(board.fen())]
        phase_list: list[GamePhase] = [classify_board_phase(board)]
        moves_uci: list[str] = []
        mover_is_focus: list[bool] = []
        material_at: dict[int, int | None] = {cp: None for cp in MATERIAL_PLY_CHECKPOINTS}

        ply = 0
        for move in game.mainline_moves():
            if move not in board.legal_moves:
                raise ValueError(f"Illegal move {move.uci()} at ply {ply} in {pool_id}:{idx}")
            mover_is_focus.append(board.turn == focus_chess_color)
            moves_uci.append(move.uci())
            board.push(move)
            ply += 1
            fen4_list.append(canonical_fen4(board.fen()))
            phase_list.append(classify_board_phase(board))
            if ply in material_at:
                material_at[ply] = material_balance_cp(board, focus_chess_color)

        termination = classify_strict_fide_termination(board, ply, max_plies=max_plies)
        terminal_eval_white: float | None = None
        if board.is_checkmate():
            # Side to move is checkmated -> the opposite side delivered mate.
            terminal_eval_white = -CP_CLIP if board.turn == chess.WHITE else CP_CLIP
        elif termination in {
            "stalemate",
            "insufficient_material",
            "fifty_move_rule",
            "threefold_repetition_actual",
        }:
            terminal_eval_white = 0.0

        final_non_pawn, final_total = board_piece_counts(board)
        anchor_tag = f"a{anchor_elo}" if anchor_elo is not None else "h2h"
        parsed.append(
            ParsedGame(
                pool_id=pool_id,
                game_id=f"{pool_id}:{anchor_tag}:g{idx}",
                white=white,
                black=black,
                focus_player=focus_player,
                opponent=opponent,
                focus_color=focus_color,
                result_str=result_str,
                focus_score=focus_score,
                termination=termination,
                anchor_elo=anchor_elo,
                pair_index=pair_index,
                opening_fen4=fen4_list[0],
                eco=eco,
                plies=ply,
                final_phase=phase_list[-1],
                final_non_pawn_pieces=final_non_pawn,
                final_total_pieces=final_total,
                material_at_plies=material_at,
                fen4_trajectory=tuple(fen4_list),
                phase_trajectory=tuple(phase_list),
                moves_uci=tuple(moves_uci),
                mover_is_focus=tuple(mover_is_focus),
                terminal_eval_white=terminal_eval_white,
            )
        )
        idx += 1
    return parsed


def parse_pgn_files(
    paths: Sequence[Path | str],
    *,
    pool_id: str,
    focus_player_matcher: str,
    max_plies: int = 400,
) -> list[ParsedGame]:
    """Load and strictly replay all PGN games across one or more files."""
    games: list[ParsedGame] = []
    for raw_path in paths:
        path = Path(raw_path)
        anchor_override = parse_anchor_elo(str(path))
        with path.open("r", encoding="utf-8") as handle:
            batch = parse_pgn_stream(
                handle,
                pool_id=pool_id,
                focus_player_matcher=focus_player_matcher,
                anchor_elo_override=anchor_override,
                max_plies=max_plies,
                start_index=len(games),
            )
        games.extend(batch)
    return games


def collect_unique_nonterminal_fens(
    games_by_pool: Mapping[str, Sequence[ParsedGame]],
) -> dict[str, str]:
    """Collect unique non-terminal ``fen4 -> representative_full_fen`` across pools.

    Replays each game's move sequence only up to non-terminal positions so the
    Stockfish runner evaluates every distinct board state exactly once.
    """
    unique: dict[str, str] = {}
    for games in games_by_pool.values():
        for game in games:
            n_states = len(game.fen4_trajectory)
            # Final state needs SF only if it is NOT a deterministic strict-FIDE terminal state.
            limit = n_states - 1 if game.terminal_eval_white is not None else n_states
            for idx in range(limit):
                fen4 = game.fen4_trajectory[idx]
                if fen4 not in unique:
                    unique[fen4] = f"{fen4} 0 1"
    return unique


# ---------------------------------------------------------------------------
# Pure float64 statistical primitives
# ---------------------------------------------------------------------------


def exact_fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's test p-value for a 2x2 table ``[[a, b], [c, d]]``."""
    if min(a, b, c, d) < 0:
        raise ValueError(f"2x2 table counts must be non-negative, got {(a, b, c, d)}")
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    if n == 0 or r1 == 0 or r2 == 0 or c1 == 0 or c1 == n:
        return 1.0

    denom = math.comb(n, c1)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)

    def _prob(x: int) -> float:
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / denom

    p_obs = _prob(a)
    tol = 1.0 + 1e-12
    total = sum(_prob(x) for x in range(lo, hi + 1) if _prob(x) <= p_obs * tol)
    return float(min(1.0, max(0.0, total)))


def exact_binomial_two_sided(k: int, n: int, p0: float = 0.5) -> float:
    """Exact two-sided binomial p-value for ``k`` successes in ``n`` trials."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    if not (0.0 <= p0 <= 1.0):
        raise ValueError(f"p0 must be in [0, 1], got {p0}")
    if n == 0:
        return 1.0

    def _pmf(x: int) -> float:
        return math.comb(n, x) * (p0**x) * ((1.0 - p0) ** (n - x))

    p_obs = _pmf(k)
    tol = 1.0 + 1e-12
    total = sum(_pmf(x) for x in range(n + 1) if _pmf(x) <= p_obs * tol)
    return float(min(1.0, max(0.0, total)))


def bootstrap_diff_ci(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
    paired: bool = False,
) -> dict[str, float]:
    """Deterministic percentile bootstrap 95% CI for ``mean(x) - mean(y)``."""
    ax = np.asarray(x, dtype=np.float64).ravel()
    ay = np.asarray(y, dtype=np.float64).ravel()
    if ax.size == 0 or ay.size == 0:
        return {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std_error": 0.0}
    if paired and ax.size != ay.size:
        raise ValueError(f"Paired bootstrap requires equal lengths, got {ax.size} vs {ay.size}")

    obs = float(np.mean(ax) - np.mean(ay))
    rng = np.random.default_rng(seed)
    if paired:
        diffs = ax - ay
        idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
        samples = np.mean(diffs[idx], axis=1)
    else:
        idx_x = rng.integers(0, ax.size, size=(n_boot, ax.size))
        idx_y = rng.integers(0, ay.size, size=(n_boot, ay.size))
        samples = np.mean(ax[idx_x], axis=1) - np.mean(ay[idx_y], axis=1)

    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {
        "diff": obs,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "std_error": float(np.std(samples, ddof=1)) if n_boot > 1 else 0.0,
    }


def bootstrap_proportion_ci(
    successes: int,
    total: int,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Deterministic 2K bootstrap 95% CI for a binomial proportion."""
    if total <= 0:
        return {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rate = successes / total
    rng = np.random.default_rng(seed)
    draws = rng.binomial(total, rate, size=n_boot) / float(total)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"rate": float(rate), "ci_low": float(lo), "ci_high": float(hi)}


def permutation_diff_pvalue(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    n_perm: int = 10000,
    seed: int = 42,
    paired: bool = False,
) -> float:
    """Two-sided permutation test p-value for ``mean(x) - mean(y)``."""
    ax = np.asarray(x, dtype=np.float64).ravel()
    ay = np.asarray(y, dtype=np.float64).ravel()
    if ax.size == 0 or ay.size == 0:
        return 1.0
    if paired and ax.size != ay.size:
        raise ValueError(f"Paired permutation requires equal lengths, got {ax.size} vs {ay.size}")

    obs = abs(float(np.mean(ax) - np.mean(ay)))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)

    if paired:
        diffs = ax - ay
        n = diffs.size
        if n <= 12:
            # Exact sign-flip enumeration for small N.
            signs = np.array(
                [
                    [(1.0 if (mask >> bit) & 1 else -1.0) for bit in range(n)]
                    for mask in range(1 << n)
                ],
                dtype=np.float64,
            )
            perm_stats = np.abs(np.mean(signs * diffs[None, :], axis=1))
            return float(np.mean(perm_stats >= obs - 1e-12))
        signs = rng.choice((-1.0, 1.0), size=(n_perm, n))
        perm_stats = np.abs(np.mean(signs * diffs[None, :], axis=1))
        return float((int(np.sum(perm_stats >= obs - 1e-12)) + 1) / (n_perm + 1))

    combined = np.concatenate([ax, ay])
    nx = ax.size
    total_sum = float(np.sum(combined))
    ny = ay.size
    exceed = 0
    for _ in range(n_perm):
        perm = rng.permutation(combined)
        sx = float(np.sum(perm[:nx]))
        sy = total_sum - sx
        if abs((sx / nx) - (sy / ny)) >= obs - 1e-12:
            exceed += 1
    return float((exceed + 1) / (n_perm + 1))


def bradley_terry_anchor_elo(
    anchor_scores: Mapping[int, tuple[float, int]],
    *,
    scale: float = 400.0,
) -> float:
    """Compute 1D logistic MLE Elo against fixed Stockfish anchors."""
    items = [
        (float(elo), float(score), int(n)) for elo, (score, n) in anchor_scores.items() if n > 0
    ]
    if not items:
        raise ValueError("anchor_scores must contain at least one anchor with games > 0")
    total_games = sum(n for _, _, n in items)
    total_score = sum(s for _, s, _ in items)
    # Regularize boundary 0% or 100% scores with Jeffreys +0.5/+1.0 pseudo-game.
    if total_score <= 0.0 or total_score >= total_games:
        adj_items = [(elo, s + 0.5 / len(items), n + 1.0 / len(items)) for elo, s, n in items]
    else:
        adj_items = [(elo, s, float(n)) for elo, s, n in items]

    ln10_over_scale = math.log(10.0) / scale
    r = sum(elo * n for elo, _, n in adj_items) / sum(n for _, _, n in adj_items)
    for _ in range(60):
        grad = 0.0
        hess = 0.0
        for elo, s, n in adj_items:
            z = (r - elo) * ln10_over_scale
            p = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))
            grad += (s - n * p) * ln10_over_scale
            hess -= n * p * (1.0 - p) * (ln10_over_scale**2)
        if abs(hess) < 1e-15:
            break
        step = grad / hess
        r -= step
        if abs(step) < 1e-9:
            break
    return float(r)


def wald_discrepancy_test(
    elo_indirect: float,
    se_indirect: float,
    elo_direct: float,
    se_direct: float,
) -> dict[str, float]:
    """Wald z-test comparing indirect SF-anchor Elo gap vs direct H2H Elo gap."""
    diff = float(elo_direct - elo_indirect)
    se_comb = math.hypot(float(se_indirect), float(se_direct))
    if se_comb <= 0.0:
        return {"discrepancy_elo": diff, "se_combined": 0.0, "z_stat": 0.0, "p_two": 1.0}
    z = diff / se_comb
    p_two = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return {
        "discrepancy_elo": diff,
        "se_combined": float(se_comb),
        "z_stat": float(z),
        "p_two": p_two,
    }


def _summary_stats(values: Sequence[float]) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "n": 0,
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "q25": 0.0,
            "q75": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


# ---------------------------------------------------------------------------
# 1. Structural Game Anatomy (instant, all 344+ games)
# ---------------------------------------------------------------------------


def compute_pentanomial(games: Sequence[ParsedGame]) -> dict[str, int]:
    """Compute paired-opening pentanomial counts ``LL/LD/WL_DD/WD/WW``."""
    by_key: dict[tuple[int | None, str], list[float]] = {}
    for g in games:
        by_key.setdefault((g.anchor_elo, g.opening_fen4), []).append(g.focus_score)
    counts = {"LL": 0, "LD": 0, "WL_DD": 0, "WD": 0, "WW": 0}
    for scores in by_key.values():
        if len(scores) != 2:
            continue
        total = scores[0] + scores[1]
        if total == 0.0:
            counts["LL"] += 1
        elif total == 0.5:
            counts["LD"] += 1
        elif total == 1.0:
            counts["WL_DD"] += 1
        elif total == 1.5:
            counts["WD"] += 1
        elif total == 2.0:
            counts["WW"] += 1
    return counts


def compute_structural_anatomy(
    games: Sequence[ParsedGame],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute full structural game anatomy for a game pool."""
    n = len(games)
    if n == 0:
        raise ValueError("Cannot compute structural anatomy on empty game list")

    wins = sum(1 for g in games if g.focus_score == 1.0)
    draws = sum(1 for g in games if g.focus_score == 0.5)
    losses = sum(1 for g in games if g.focus_score == 0.0)
    total_score = sum(g.focus_score for g in games)

    white_scores = [g.focus_score for g in games if g.focus_color == "white"]
    black_scores = [g.focus_score for g in games if g.focus_color == "black"]
    white_rate = float(np.mean(white_scores)) if white_scores else 0.0
    black_rate = float(np.mean(black_scores)) if black_scores else 0.0
    color_perm_p = permutation_diff_pvalue(
        white_scores, black_scores, n_perm=5000, seed=seed, paired=False
    )

    term_counts = Counter(g.termination for g in games)
    final_phase_counts = Counter(g.final_phase for g in games)
    endgame_reached = sum(1 for g in games if "endgame" in g.phase_trajectory)

    phase_plies: dict[str, list[int]] = {ph: [] for ph in PHASES}
    for g in games:
        # Count moves played from each game phase (exclude terminal board state).
        c = Counter(g.phase_trajectory[:-1])
        for ph in PHASES:
            phase_plies[ph].append(int(c.get(ph, 0)))

    outcome_buckets: dict[str, list[ParsedGame]] = {
        "win": [g for g in games if g.focus_score == 1.0],
        "draw": [g for g in games if g.focus_score == 0.5],
        "loss": [g for g in games if g.focus_score == 0.0],
    }

    material_checkpoints: dict[str, Any] = {}
    for ply_cp in MATERIAL_PLY_CHECKPOINTS:
        vals = [
            g.material_at_plies[ply_cp] for g in games if g.material_at_plies[ply_cp] is not None
        ]
        by_out = {
            k: _summary_stats(
                [
                    g.material_at_plies[ply_cp]
                    for g in grp
                    if g.material_at_plies[ply_cp] is not None
                ]
            )
            for k, grp in outcome_buckets.items()
        }
        material_checkpoints[f"ply_{ply_cp}"] = {
            "overall": _summary_stats(vals),
            "alive_fraction": float(len(vals) / n),
            "by_outcome": by_out,
        }

    per_anchor: dict[str, Any] = {}
    anchors = sorted({g.anchor_elo for g in games if g.anchor_elo is not None})
    for anchor in anchors:
        sub = [g for g in games if g.anchor_elo == anchor]
        a_wins = sum(1 for g in sub if g.focus_score == 1.0)
        a_draws = sum(1 for g in sub if g.focus_score == 0.5)
        a_losses = sum(1 for g in sub if g.focus_score == 0.0)
        a_score = sum(g.focus_score for g in sub)
        per_anchor[str(anchor)] = {
            "games": len(sub),
            "wins": a_wins,
            "draws": a_draws,
            "losses": a_losses,
            "score": float(a_score),
            "score_rate": float(a_score / len(sub)),
            "mean_plies": float(np.mean([g.plies for g in sub])),
            "checkmate_pct": float(
                100.0 * sum(1 for g in sub if g.termination == "checkmate") / len(sub)
            ),
            "endgame_reach_rate": float(
                sum(1 for g in sub if "endgame" in g.phase_trajectory) / len(sub)
            ),
            "pentanomial": compute_pentanomial(sub),
        }

    return {
        "pool_id": games[0].pool_id,
        "total_games": n,
        "unique_openings": len({g.opening_fen4 for g in games}),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": float(total_score),
        "score_rate": float(total_score / n),
        "color_asymmetry": {
            "white_games": len(white_scores),
            "black_games": len(black_scores),
            "white_score_rate": white_rate,
            "black_score_rate": black_rate,
            "white_minus_black": float(white_rate - black_rate),
            "perm_p_two": color_perm_p,
        },
        "game_length_plies": {
            "overall": _summary_stats([g.plies for g in games]),
            "by_outcome": {
                k: _summary_stats([g.plies for g in grp]) for k, grp in outcome_buckets.items()
            },
        },
        "termination_counts": dict(sorted(term_counts.items())),
        "checkmate_pct": float(100.0 * term_counts.get("checkmate", 0) / n),
        "draw_pct": float(100.0 * draws / n),
        "termination_phase": {
            ph: {
                "count": int(final_phase_counts.get(ph, 0)),
                "fraction": float(final_phase_counts.get(ph, 0) / n),
            }
            for ph in PHASES
        },
        "endgame_reach_count": endgame_reached,
        "endgame_reach_rate": float(endgame_reached / n),
        "plies_per_phase": {ph: _summary_stats(phase_plies[ph]) for ph in PHASES},
        "final_non_pawn_pieces": {
            "overall": _summary_stats([g.final_non_pawn_pieces for g in games]),
            "by_outcome": {
                k: _summary_stats([g.final_non_pawn_pieces for g in grp])
                for k, grp in outcome_buckets.items()
            },
        },
        "material_balance_focus_cp": material_checkpoints,
        "pentanomial": compute_pentanomial(games),
        "per_anchor": per_anchor,
    }


# ---------------------------------------------------------------------------
# 2. Stockfish Trajectory Blunder & Winning-Advantage Conversion Autopsy
# ---------------------------------------------------------------------------


def _phase_bucket_template() -> dict[str, float | int]:
    return {
        "plies": 0,
        "contested_plies": 0,
        "sum_cp_loss_all": 0.0,
        "sum_cp_loss_contested": 0.0,
        "blunders_100_all": 0,
        "blunders_150_all": 0,
        "blunders_300_all": 0,
        "blunders_100_contested": 0,
        "blunders_150_contested": 0,
        "blunders_300_contested": 0,
    }


def _finalize_phase_bucket(bucket: Mapping[str, float | int]) -> dict[str, float | int]:
    n_all = int(bucket["plies"])
    n_con = int(bucket["contested_plies"])
    return {
        "plies": n_all,
        "contested_plies": n_con,
        "acpl_all": float(bucket["sum_cp_loss_all"]) / n_all if n_all > 0 else 0.0,
        "acpl_contested": float(bucket["sum_cp_loss_contested"]) / n_con if n_con > 0 else 0.0,
        "blunders_100_all": int(bucket["blunders_100_all"]),
        "blunders_150_all": int(bucket["blunders_150_all"]),
        "blunders_300_all": int(bucket["blunders_300_all"]),
        "blunders_100_contested": int(bucket["blunders_100_contested"]),
        "blunders_150_contested": int(bucket["blunders_150_contested"]),
        "blunders_300_contested": int(bucket["blunders_300_contested"]),
        "blunder_150_rate_all": int(bucket["blunders_150_all"]) / n_all if n_all > 0 else 0.0,
        "blunder_300_rate_all": int(bucket["blunders_300_all"]) / n_all if n_all > 0 else 0.0,
        "blunder_150_rate_contested": (
            int(bucket["blunders_150_contested"]) / n_con if n_con > 0 else 0.0
        ),
        "blunder_300_rate_contested": (
            int(bucket["blunders_300_contested"]) / n_con if n_con > 0 else 0.0
        ),
    }


def analyze_game_trajectory(
    game: ParsedGame,
    eval_white_by_fen4: Mapping[str, float],
    *,
    cp_clip: float = CP_CLIP,
    contested_cap: float = CONTESTED_EVAL_CAP,
) -> dict[str, Any]:
    """Run full move-by-move Stockfish blunder & conversion autopsy on one game."""
    n_states = len(game.fen4_trajectory)
    eval_white: list[float] = []
    missing_fens = 0
    for idx, fen4 in enumerate(game.fen4_trajectory):
        if idx == n_states - 1 and game.terminal_eval_white is not None:
            val = float(game.terminal_eval_white)
        elif fen4 in eval_white_by_fen4:
            val = float(eval_white_by_fen4[fen4])
        else:
            missing_fens += 1
            val = eval_white[-1] if eval_white else 0.0
        eval_white.append(max(-cp_clip, min(cp_clip, val)))

    focus_sign = 1.0 if game.focus_color == "white" else -1.0
    eval_focus = [focus_sign * v for v in eval_white]

    first_contested_150: dict[str, Any] | None = None
    first_contested_300: dict[str, Any] | None = None
    first_decisive_150: dict[str, Any] | None = None
    first_decisive_300: dict[str, Any] | None = None

    actor_stats: dict[str, dict[str, dict[str, float | int]]] = {
        "focus": {
            "overall": _phase_bucket_template(),
            **{ph: _phase_bucket_template() for ph in PHASES},
        },
        "opponent": {
            "overall": _phase_bucket_template(),
            **{ph: _phase_bucket_template() for ph in PHASES},
        },
    }

    for ply_idx in range(game.plies):
        is_focus = game.mover_is_focus[ply_idx]
        actor = "focus" if is_focus else "opponent"
        mover_sign = focus_sign if is_focus else -focus_sign
        v_before = mover_sign * eval_white[ply_idx]
        v_after = mover_sign * eval_white[ply_idx + 1]
        cp_loss = max(0.0, v_before - v_after)
        phase = game.phase_trajectory[ply_idx]
        contested = abs(v_before) <= contested_cap

        for bucket_key in ("overall", phase):
            b = actor_stats[actor][bucket_key]
            b["plies"] = int(b["plies"]) + 1
            b["sum_cp_loss_all"] = float(b["sum_cp_loss_all"]) + cp_loss
            if cp_loss >= 100.0:
                b["blunders_100_all"] = int(b["blunders_100_all"]) + 1
            if cp_loss >= 150.0:
                b["blunders_150_all"] = int(b["blunders_150_all"]) + 1
            if cp_loss >= 300.0:
                b["blunders_300_all"] = int(b["blunders_300_all"]) + 1
            if contested:
                b["contested_plies"] = int(b["contested_plies"]) + 1
                b["sum_cp_loss_contested"] = float(b["sum_cp_loss_contested"]) + cp_loss
                if cp_loss >= 100.0:
                    b["blunders_100_contested"] = int(b["blunders_100_contested"]) + 1
                if cp_loss >= 150.0:
                    b["blunders_150_contested"] = int(b["blunders_150_contested"]) + 1
                if cp_loss >= 300.0:
                    b["blunders_300_contested"] = int(b["blunders_300_contested"]) + 1

        event = {
            "ply": ply_idx + 1,
            "actor": actor,
            "phase": phase,
            "move_uci": game.moves_uci[ply_idx],
            "v_before_mover_cp": float(v_before),
            "v_after_mover_cp": float(v_after),
            "cp_loss": float(cp_loss),
        }
        if first_contested_150 is None and contested and cp_loss >= 150.0:
            first_contested_150 = event
        if first_contested_300 is None and contested and cp_loss >= 300.0:
            first_contested_300 = event
        if (
            first_decisive_150 is None
            and v_before >= -100.0
            and cp_loss >= 150.0
            and v_after <= -150.0
        ):
            first_decisive_150 = event
        if (
            first_decisive_300 is None
            and v_before >= -100.0
            and cp_loss >= 300.0
            and v_after <= -200.0
        ):
            first_decisive_300 = event

    # Winning-advantage conversion & endgame conversion.
    # Evaluate across non-terminal + terminal states (exclude final checkmate spike for "reached"
    # only if the player never had >= +200 before delivering checkmate, wait: delivering checkmate
    # IS a win so including eval_focus[:-1] cleanly measures reaching a winning advantage BEFORE
    # the terminal mate move!).
    pre_terminal_focus = eval_focus[:-1] if len(eval_focus) > 1 else eval_focus
    max_focus_adv = float(max(pre_terminal_focus))
    min_focus_adv = float(min(pre_terminal_focus))

    endgame_indices = [
        i for i in range(len(pre_terminal_focus)) if game.phase_trajectory[i] == "endgame"
    ]
    endgame_reached = len(endgame_indices) > 0
    endgame_entry_focus_cp = float(eval_focus[endgame_indices[0]]) if endgame_reached else None
    endgame_max_focus = (
        float(max(eval_focus[i] for i in endgame_indices)) if endgame_reached else None
    )
    endgame_min_focus = (
        float(min(eval_focus[i] for i in endgame_indices)) if endgame_reached else None
    )

    def _blunderer_lost(ev: Mapping[str, Any] | None) -> bool | None:
        if ev is None or game.focus_score == 0.5:
            return None
        if ev["actor"] == "focus":
            return game.focus_score == 0.0
        return game.focus_score == 1.0

    return {
        "game_id": game.game_id,
        "pool_id": game.pool_id,
        "anchor_elo": game.anchor_elo,
        "pair_index": game.pair_index,
        "opening_fen4": game.opening_fen4,
        "focus_color": game.focus_color,
        "focus_score": game.focus_score,
        "termination": game.termination,
        "plies": game.plies,
        "final_phase": game.final_phase,
        "missing_fens": missing_fens,
        "opening_eval_focus_cp": float(eval_focus[0]),
        "opening_abs_eval_cp": float(abs(eval_white[0])),
        "max_focus_adv_cp": max_focus_adv,
        "max_opponent_adv_cp": float(-min_focus_adv),
        "focus_reached_200": max_focus_adv >= 200.0,
        "focus_reached_300": max_focus_adv >= 300.0,
        "opponent_reached_200": (-min_focus_adv) >= 200.0,
        "opponent_reached_300": (-min_focus_adv) >= 300.0,
        "endgame_reached": endgame_reached,
        "endgame_entry_focus_cp": endgame_entry_focus_cp,
        "focus_reached_endgame_200": (endgame_max_focus is not None and endgame_max_focus >= 200.0),
        "opponent_reached_endgame_200": (
            endgame_min_focus is not None and (-endgame_min_focus) >= 200.0
        ),
        "first_contested_blunder_150": first_contested_150,
        "first_contested_blunder_300": first_contested_300,
        "first_decisive_blunder_150": first_decisive_150,
        "first_decisive_blunder_300": first_decisive_300,
        "first_decisive_150_blunderer_lost": _blunderer_lost(first_decisive_150),
        "first_decisive_300_blunderer_lost": _blunderer_lost(first_decisive_300),
        "actor_raw_buckets": actor_stats,
        "actor_metrics": {
            actor: {k: _finalize_phase_bucket(v) for k, v in buckets.items()}
            for actor, buckets in actor_stats.items()
        },
    }


def _aggregate_first_blunder(
    trajectories: Sequence[Mapping[str, Any]],
    key: str,
) -> dict[str, Any]:
    focus_n = 0
    opp_n = 0
    none_n = 0
    by_phase: dict[str, dict[str, int]] = {ph: {"focus": 0, "opponent": 0} for ph in PHASES}
    concordance_hits = 0
    concordance_total = 0

    for t in trajectories:
        ev = t[key]
        if ev is None:
            none_n += 1
            continue
        actor = ev["actor"]
        phase = ev["phase"]
        if actor == "focus":
            focus_n += 1
            by_phase[phase]["focus"] += 1
        else:
            opp_n += 1
            by_phase[phase]["opponent"] += 1
        if t["focus_score"] != 0.5:
            concordance_total += 1
            lost = (t["focus_score"] == 0.0) if actor == "focus" else (t["focus_score"] == 1.0)
            if lost:
                concordance_hits += 1

    attributed = focus_n + opp_n
    return {
        "focus_first": focus_n,
        "opponent_first": opp_n,
        "no_blunder_game": none_n,
        "attributed_games": attributed,
        "focus_share": float(focus_n / attributed) if attributed > 0 else 0.0,
        "opponent_share": float(opp_n / attributed) if attributed > 0 else 0.0,
        "exact_binomial_p_two": exact_binomial_two_sided(focus_n, attributed, 0.5),
        "first_blunderer_lost_hits": concordance_hits,
        "first_blunderer_lost_decisive_n": concordance_total,
        "first_blunderer_lost_rate": (
            float(concordance_hits / concordance_total) if concordance_total > 0 else 0.0
        ),
        "by_phase": {
            ph: {
                "focus": by_phase[ph]["focus"],
                "opponent": by_phase[ph]["opponent"],
                "total": by_phase[ph]["focus"] + by_phase[ph]["opponent"],
                "exact_binomial_p_two": exact_binomial_two_sided(
                    by_phase[ph]["focus"],
                    by_phase[ph]["focus"] + by_phase[ph]["opponent"],
                    0.5,
                ),
            }
            for ph in PHASES
        },
    }


def _aggregate_conversion(
    trajectories: Sequence[Mapping[str, Any]],
    flag_key: str,
    *,
    actor: Literal["focus", "opponent"],
    seed: int = 42,
) -> dict[str, Any]:
    reached = [t for t in trajectories if t[flag_key]]
    n_reached = len(reached)
    if actor == "focus":
        n_won = sum(1 for t in reached if t["focus_score"] == 1.0)
        n_drawn = sum(1 for t in reached if t["focus_score"] == 0.5)
        n_lost = sum(1 for t in reached if t["focus_score"] == 0.0)
    else:
        n_won = sum(1 for t in reached if t["focus_score"] == 0.0)
        n_drawn = sum(1 for t in reached if t["focus_score"] == 0.5)
        n_lost = sum(1 for t in reached if t["focus_score"] == 1.0)
    ci = bootstrap_proportion_ci(n_won, n_reached, n_boot=2000, seed=seed)
    return {
        "n_reached": n_reached,
        "reach_rate": float(n_reached / len(trajectories)) if trajectories else 0.0,
        "n_won": n_won,
        "n_drawn": n_drawn,
        "n_lost": n_lost,
        "n_squandered": n_drawn + n_lost,
        "conversion_rate": ci["rate"],
        "conversion_ci95": [ci["ci_low"], ci["ci_high"]],
        "squander_rate": float((n_drawn + n_lost) / n_reached) if n_reached > 0 else 0.0,
        "squander_to_draw_rate": float(n_drawn / n_reached) if n_reached > 0 else 0.0,
        "squander_to_loss_rate": float(n_lost / n_reached) if n_reached > 0 else 0.0,
    }


def aggregate_pool_trajectories(
    games: Sequence[ParsedGame],
    eval_white_by_fen4: Mapping[str, float],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Analyze and aggregate Stockfish trajectories across a pool of games."""
    if not games:
        raise ValueError("Cannot aggregate trajectories for an empty pool")

    trajectories = [analyze_game_trajectory(g, eval_white_by_fen4) for g in games]

    def _summarize_subset(sub: Sequence[Mapping[str, Any]], sub_seed: int) -> dict[str, Any]:
        combined_raw: dict[str, dict[str, dict[str, float | int]]] = {
            "focus": {
                "overall": _phase_bucket_template(),
                **{ph: _phase_bucket_template() for ph in PHASES},
            },
            "opponent": {
                "overall": _phase_bucket_template(),
                **{ph: _phase_bucket_template() for ph in PHASES},
            },
        }
        for t in sub:
            for actor in ("focus", "opponent"):
                for key in ("overall", *PHASES):
                    dst = combined_raw[actor][key]
                    src = t["actor_raw_buckets"][actor][key]
                    for field in dst:
                        dst[field] = dst[field] + src[field]

        return {
            "n_games": len(sub),
            "total_plies": int(sum(t["plies"] for t in sub)),
            "missing_fens": int(sum(t["missing_fens"] for t in sub)),
            "first_blunder": {
                "contested_150": _aggregate_first_blunder(sub, "first_contested_blunder_150"),
                "contested_300": _aggregate_first_blunder(sub, "first_contested_blunder_300"),
                "decisive_150": _aggregate_first_blunder(sub, "first_decisive_blunder_150"),
                "decisive_300": _aggregate_first_blunder(sub, "first_decisive_blunder_300"),
            },
            "winning_conversion": {
                "focus_200cp": _aggregate_conversion(
                    sub, "focus_reached_200", actor="focus", seed=sub_seed + 1
                ),
                "opponent_200cp": _aggregate_conversion(
                    sub, "opponent_reached_200", actor="opponent", seed=sub_seed + 2
                ),
                "focus_300cp": _aggregate_conversion(
                    sub, "focus_reached_300", actor="focus", seed=sub_seed + 3
                ),
                "opponent_300cp": _aggregate_conversion(
                    sub, "opponent_reached_300", actor="opponent", seed=sub_seed + 4
                ),
                "focus_endgame_200cp": _aggregate_conversion(
                    sub, "focus_reached_endgame_200", actor="focus", seed=sub_seed + 5
                ),
                "opponent_endgame_200cp": _aggregate_conversion(
                    sub, "opponent_reached_endgame_200", actor="opponent", seed=sub_seed + 6
                ),
            },
            "actor_move_quality": {
                actor: {k: _finalize_phase_bucket(v) for k, v in buckets.items()}
                for actor, buckets in combined_raw.items()
            },
        }

    overall = _summarize_subset(trajectories, seed)
    anchors = sorted({t["anchor_elo"] for t in trajectories if t["anchor_elo"] is not None})
    per_anchor = {
        str(anchor): _summarize_subset(
            [t for t in trajectories if t["anchor_elo"] == anchor], seed + int(anchor)
        )
        for anchor in anchors
    }

    # Lightweight per-game summaries (omit nested raw buckets).
    compact_games = [{k: v for k, v in t.items() if k != "actor_raw_buckets"} for t in trajectories]

    return {
        "pool_id": games[0].pool_id,
        "overall": overall,
        "per_anchor": per_anchor,
        "per_game": compact_games,
    }


# ---------------------------------------------------------------------------
# 3. Opening-Overlap, Anchor Decomposition, LOO Sensitivity & Bimodal Dissection
# ---------------------------------------------------------------------------


def compute_loo_sf_ladder_sensitivity(
    games: Sequence[ParsedGame],
) -> dict[str, Any]:
    """Leave-one-opening-out Bradley-Terry Elo & score sensitivity on SF ladder."""
    openings = sorted({g.opening_fen4 for g in games})
    if len(openings) < 2:
        raise ValueError("LOO sensitivity requires at least 2 distinct openings")

    def _bt_for_subset(sub: Sequence[ParsedGame]) -> tuple[float, float]:
        by_anchor: dict[int, list[float]] = {}
        for g in sub:
            if g.anchor_elo is None:
                raise ValueError("LOO SF ladder sensitivity requires anchor_elo on every game")
            by_anchor.setdefault(g.anchor_elo, []).append(g.focus_score)
        anchor_map = {a: (float(sum(vs)), len(vs)) for a, vs in by_anchor.items()}
        return (
            bradley_terry_anchor_elo(anchor_map),
            float(sum(g.focus_score for g in sub) / len(sub)),
        )

    full_elo, full_score_rate = _bt_for_subset(games)
    loo_elos: list[float] = []
    per_opening_records: list[dict[str, Any]] = []
    for idx, op in enumerate(openings):
        held_out = [g for g in games if g.opening_fen4 == op]
        kept = [g for g in games if g.opening_fen4 != op]
        elo_drop, sr_drop = _bt_for_subset(kept)
        loo_elos.append(elo_drop)
        per_opening_records.append(
            {
                "opening_idx": idx,
                "opening_fen4": op,
                "games_in_opening": len(held_out),
                "score_in_opening": float(sum(g.focus_score for g in held_out)),
                "score_rate_in_opening": float(
                    sum(g.focus_score for g in held_out) / len(held_out)
                ),
                "loo_bt_elo": elo_drop,
                "elo_leverage": float(full_elo - elo_drop),
                "loo_score_rate": sr_drop,
            }
        )

    arr = np.asarray(loo_elos, dtype=np.float64)
    k = len(loo_elos)
    mean_loo = float(np.mean(arr))
    jackknife_se = float(math.sqrt(((k - 1) / k) * float(np.sum((arr - mean_loo) ** 2))))
    return {
        "pool_id": games[0].pool_id,
        "n_openings": k,
        "full_bt_elo": full_elo,
        "full_score_rate": full_score_rate,
        "loo_bt_elo_min": float(np.min(arr)),
        "loo_bt_elo_max": float(np.max(arr)),
        "loo_bt_elo_range": float(np.max(arr) - np.min(arr)),
        "jackknife_se_elo": jackknife_se,
        "per_opening": per_opening_records,
    }


def _group_pair_scores(games: Sequence[ParsedGame]) -> dict[str, list[float]]:
    by_op: dict[str, list[float]] = {}
    for g in games:
        by_op.setdefault(g.opening_fen4, []).append(g.focus_score)
    return by_op


def compute_h2h_opening_subset_comparison(
    h2h_games: Sequence[ParsedGame],
    sf_openings: Iterable[str],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare H2H score on SF-shared openings vs non-SF disjoint openings."""
    sf_set = set(sf_openings)
    shared = [g for g in h2h_games if g.opening_fen4 in sf_set]
    disjoint = [g for g in h2h_games if g.opening_fen4 not in sf_set]

    shared_pairs = [float(np.mean(v)) for v in _group_pair_scores(shared).values()]
    disjoint_pairs = [float(np.mean(v)) for v in _group_pair_scores(disjoint).values()]

    shared_wins = sum(1 for g in shared if g.focus_score == 1.0)
    shared_losses = sum(1 for g in shared if g.focus_score == 0.0)
    disj_wins = sum(1 for g in disjoint if g.focus_score == 1.0)
    disj_losses = sum(1 for g in disjoint if g.focus_score == 0.0)

    return {
        "pool_id": h2h_games[0].pool_id if h2h_games else "",
        "shared_with_sf": {
            "n_openings": len(shared_pairs),
            "n_games": len(shared),
            "score": float(sum(g.focus_score for g in shared)),
            "score_rate": float(sum(g.focus_score for g in shared) / len(shared))
            if shared
            else 0.0,
            "wins": shared_wins,
            "draws": sum(1 for g in shared if g.focus_score == 0.5),
            "losses": shared_losses,
            "pentanomial": compute_pentanomial(shared),
        },
        "disjoint_from_sf": {
            "n_openings": len(disjoint_pairs),
            "n_games": len(disjoint),
            "score": float(sum(g.focus_score for g in disjoint)),
            "score_rate": (
                float(sum(g.focus_score for g in disjoint) / len(disjoint)) if disjoint else 0.0
            ),
            "wins": disj_wins,
            "draws": sum(1 for g in disjoint if g.focus_score == 0.5),
            "losses": disj_losses,
            "pentanomial": compute_pentanomial(disjoint),
        },
        "shared_minus_disjoint": {
            "bootstrap_pair_ci95": bootstrap_diff_ci(
                shared_pairs, disjoint_pairs, n_boot=2000, seed=seed, paired=False
            ),
            "pair_perm_p_two": permutation_diff_pvalue(
                shared_pairs, disjoint_pairs, n_perm=10000, seed=seed, paired=False
            ),
            "decisive_fisher_p_two": exact_fisher_two_sided(
                shared_wins, shared_losses, disj_wins, disj_losses
            ),
        },
    }


def compute_anchor_level_comparison(
    sf_a_games: Sequence[ParsedGame],
    sf_b_games: Sequence[ParsedGame],
    *,
    label_a: str,
    label_b: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two SF MCTS-64 ladders anchor-by-anchor on matched openings."""
    anchors = sorted(
        {g.anchor_elo for g in sf_a_games if g.anchor_elo is not None}
        & {g.anchor_elo for g in sf_b_games if g.anchor_elo is not None}
    )
    per_anchor: dict[str, Any] = {}
    raw_pvals: dict[str, float] = {}

    total_a = sum(g.focus_score for g in sf_a_games)
    total_b = sum(g.focus_score for g in sf_b_games)
    total_diff = total_a - total_b

    for anchor in anchors:
        sub_a = [g for g in sf_a_games if g.anchor_elo == anchor]
        sub_b = [g for g in sf_b_games if g.anchor_elo == anchor]
        pa = _group_pair_scores(sub_a)
        pb = _group_pair_scores(sub_b)
        common_ops = sorted(set(pa) & set(pb))
        vec_a = [float(np.mean(pa[op])) for op in common_ops]
        vec_b = [float(np.mean(pb[op])) for op in common_ops]

        score_a = float(sum(g.focus_score for g in sub_a))
        score_b = float(sum(g.focus_score for g in sub_b))
        wins_a = sum(1 for g in sub_a if g.focus_score == 1.0)
        nonwins_a = len(sub_a) - wins_a
        wins_b = sum(1 for g in sub_b if g.focus_score == 1.0)
        nonwins_b = len(sub_b) - wins_b

        perm_p = permutation_diff_pvalue(
            vec_a, vec_b, n_perm=10000, seed=seed + anchor, paired=True
        )
        fisher_p = exact_fisher_two_sided(wins_a, nonwins_a, wins_b, nonwins_b)
        boot = bootstrap_diff_ci(vec_a, vec_b, n_boot=2000, seed=seed + anchor, paired=True)

        key = f"sf_{anchor}"
        raw_pvals[key] = perm_p
        per_anchor[key] = {
            "anchor_elo": anchor,
            "n_common_openings": len(common_ops),
            f"{label_a}_score": score_a,
            f"{label_a}_games": len(sub_a),
            f"{label_a}_score_rate": score_a / len(sub_a),
            f"{label_b}_score": score_b,
            f"{label_b}_games": len(sub_b),
            f"{label_b}_score_rate": score_b / len(sub_b),
            "score_diff": float(score_a - score_b),
            "share_of_total_score_diff": (
                float((score_a - score_b) / total_diff) if abs(total_diff) > 1e-12 else 0.0
            ),
            "score_rate_diff_ci95": boot,
            "paired_opening_perm_p_two": perm_p,
            "win_rate_fisher_p_two": fisher_p,
        }

    holm = holm_bonferroni_adjust(raw_pvals)
    for key, p_adj in holm.items():
        per_anchor[key]["paired_opening_p_holm"] = p_adj

    return {
        "label_a": label_a,
        "label_b": label_b,
        f"{label_a}_total_score": float(total_a),
        f"{label_b}_total_score": float(total_b),
        "total_score_diff": float(total_diff),
        "per_anchor": per_anchor,
    }


def compute_bimodal_sweep_dissection(
    h2h_trajectories: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Dissect bimodal H2H opening-pair sweeps (``WW`` vs ``LL`` vs ``mixed``)."""
    by_op: dict[str, list[Mapping[str, Any]]] = {}
    for t in h2h_trajectories:
        by_op.setdefault(str(t["opening_fen4"]), []).append(t)

    buckets: dict[str, list[Mapping[str, Any]]] = {"WW": [], "LL": [], "mixed": []}
    pair_counts = {"WW": 0, "LL": 0, "mixed": 0}
    for games in by_op.values():
        if len(games) != 2:
            continue
        tot = games[0]["focus_score"] + games[1]["focus_score"]
        if tot == 2.0:
            label = "WW"
        elif tot == 0.0:
            label = "LL"
        else:
            label = "mixed"
        pair_counts[label] += 1
        buckets[label].extend(games)

    def _describe(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n_games": 0}
        dec150 = _aggregate_first_blunder(sub, "first_decisive_blunder_150")
        return {
            "n_games": len(sub),
            "mean_plies": float(np.mean([g["plies"] for g in sub])),
            "median_plies": float(np.median([g["plies"] for g in sub])),
            "endgame_reach_rate": float(sum(1 for g in sub if g["endgame_reached"]) / len(sub)),
            "mean_opening_abs_eval_cp": float(np.mean([g["opening_abs_eval_cp"] for g in sub])),
            "first_decisive_150_by_phase": {ph: dec150["by_phase"][ph]["total"] for ph in PHASES},
            "first_decisive_150_endgame_share": (
                float(dec150["by_phase"]["endgame"]["total"] / dec150["attributed_games"])
                if dec150["attributed_games"] > 0
                else 0.0
            ),
        }

    ww = buckets["WW"]
    ll = buckets["LL"]
    ww_eg = sum(1 for g in ww if g["endgame_reached"])
    ll_eg = sum(1 for g in ll if g["endgame_reached"])

    return {
        "pair_counts": pair_counts,
        "buckets": {k: _describe(v) for k, v in buckets.items()},
        "ww_vs_ll_tests": {
            "plies_diff_ci95": bootstrap_diff_ci(
                [g["plies"] for g in ww],
                [g["plies"] for g in ll],
                n_boot=2000,
                seed=seed,
                paired=False,
            ),
            "plies_perm_p_two": permutation_diff_pvalue(
                [g["plies"] for g in ww],
                [g["plies"] for g in ll],
                n_perm=10000,
                seed=seed,
                paired=False,
            ),
            "endgame_reach_fisher_p_two": exact_fisher_two_sided(
                ww_eg, len(ww) - ww_eg, ll_eg, len(ll) - ll_eg
            ),
        },
    }


# ---------------------------------------------------------------------------
# 4. Full End-to-End INTERP #20 Forensic Orchestrator
# ---------------------------------------------------------------------------


def verify_no_forbidden_paths(payload: Any) -> list[str]:
    """Recursively verify that no devbox/PII absolute paths appear in ``payload``."""
    violations: list[str] = []
    forbidden = ("/home/", "/Users/", "/tmp/")

    def _walk(obj: Any, trail: str) -> None:
        if isinstance(obj, str):
            for prefix in forbidden:
                if prefix in obj:
                    violations.append(f"{trail}: contains {prefix!r}")
        elif isinstance(obj, Mapping):
            for k, v in obj.items():
                _walk(v, f"{trail}.{k}")
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                _walk(v, f"{trail}[{i}]")

    _walk(payload, "root")
    return violations


def run_interp20_forensic_analysis(
    games_by_pool: Mapping[str, Sequence[ParsedGame]],
    eval_white_by_fen4: Mapping[str, float],
    *,
    sf_indirect_pln_vs_base: tuple[float, float] = (73.36, 50.94),
    h2h_direct_pln_vs_base: tuple[float, float] = (-4.14, 38.92),
    sf_indirect_dense_vs_base: tuple[float, float] = (133.99, 48.35),
    h2h_direct_dense_vs_base: tuple[float, float] = (138.99, 33.33),
    seed: int = 42,
) -> dict[str, Any]:
    """Run the complete INTERP #20 forensic non-transitivity autopsy.

    Required pools in ``games_by_pool``:
    - ``h2h_pln_vs_base`` (focus = ``PLN-R12``, opp = ``Base-R8``)
    - ``h2h_loop_vs_dense`` (focus = ``Base-R8``, opp = ``Dense-58M``)
    - ``sf_base_r8`` (focus = ``Base-R8``, opp = ``Stockfish 17.1``)
    - ``sf_pln_r12`` (focus = ``PLN-R12``, opp = ``Stockfish 17.1``)
    Optional 5th comparator pool:
    - ``sf_dense_58m`` (focus = ``Dense-58M``, opp = ``Stockfish 17.1``)
    """
    required = ("h2h_pln_vs_base", "h2h_loop_vs_dense", "sf_base_r8", "sf_pln_r12")
    for req in required:
        if req not in games_by_pool or not games_by_pool[req]:
            raise ValueError(f"Missing required non-empty pool: {req!r}")

    structural = {
        pid: compute_structural_anatomy(games, seed=seed + idx * 17)
        for idx, (pid, games) in enumerate(games_by_pool.items())
    }
    trajectories = {
        pid: aggregate_pool_trajectories(games, eval_white_by_fen4, seed=seed + idx * 31)
        for idx, (pid, games) in enumerate(games_by_pool.items())
    }

    # Opening overlap matrix across all pools.
    opening_sets = {pid: {g.opening_fen4 for g in games} for pid, games in games_by_pool.items()}
    overlap_matrix = {
        p1: {p2: len(opening_sets[p1] & opening_sets[p2]) for p2 in games_by_pool}
        for p1 in games_by_pool
    }

    sf_openings = opening_sets["sf_base_r8"] | opening_sets["sf_pln_r12"]
    h2h2_subset = compute_h2h_opening_subset_comparison(
        games_by_pool["h2h_pln_vs_base"], sf_openings, seed=seed + 101
    )
    h2h1_subset = compute_h2h_opening_subset_comparison(
        games_by_pool["h2h_loop_vs_dense"], sf_openings, seed=seed + 102
    )

    anchor_pln_vs_base = compute_anchor_level_comparison(
        games_by_pool["sf_pln_r12"],
        games_by_pool["sf_base_r8"],
        label_a="pln_r12",
        label_b="base_r8",
        seed=seed + 200,
    )
    anchor_dense_vs_base = (
        compute_anchor_level_comparison(
            games_by_pool["sf_dense_58m"],
            games_by_pool["sf_base_r8"],
            label_a="dense_58m",
            label_b="base_r8",
            seed=seed + 300,
        )
        if "sf_dense_58m" in games_by_pool and games_by_pool["sf_dense_58m"]
        else None
    )

    loo_sensitivity: dict[str, Any] = {
        "sf_base_r8": compute_loo_sf_ladder_sensitivity(games_by_pool["sf_base_r8"]),
        "sf_pln_r12": compute_loo_sf_ladder_sensitivity(games_by_pool["sf_pln_r12"]),
    }
    if "sf_dense_58m" in games_by_pool and games_by_pool["sf_dense_58m"]:
        loo_sensitivity["sf_dense_58m"] = compute_loo_sf_ladder_sensitivity(
            games_by_pool["sf_dense_58m"]
        )

    # Paired LOO gap (PLN - Base) across the 10 shared SF openings.
    pln_loo_map = {
        r["opening_fen4"]: r["loo_bt_elo"] for r in loo_sensitivity["sf_pln_r12"]["per_opening"]
    }
    base_loo_map = {
        r["opening_fen4"]: r["loo_bt_elo"] for r in loo_sensitivity["sf_base_r8"]["per_opening"]
    }
    shared_loo_ops = sorted(set(pln_loo_map) & set(base_loo_map))
    loo_gap_vals = [pln_loo_map[op] - base_loo_map[op] for op in shared_loo_ops]
    loo_gap_arr = np.asarray(loo_gap_vals, dtype=np.float64)
    loo_sensitivity["pln_minus_base_loo_gap"] = {
        "n_shared_openings": len(shared_loo_ops),
        "full_gap_elo": float(
            loo_sensitivity["sf_pln_r12"]["full_bt_elo"]
            - loo_sensitivity["sf_base_r8"]["full_bt_elo"]
        ),
        "loo_gap_min_elo": float(np.min(loo_gap_arr)) if loo_gap_arr.size else 0.0,
        "loo_gap_max_elo": float(np.max(loo_gap_arr)) if loo_gap_arr.size else 0.0,
        "loo_gap_range_elo": (
            float(np.max(loo_gap_arr) - np.min(loo_gap_arr)) if loo_gap_arr.size else 0.0
        ),
    }

    bimodal_h2h2 = compute_bimodal_sweep_dissection(
        trajectories["h2h_pln_vs_base"]["per_game"], seed=seed + 400
    )

    # Pre-registered contrast family with Holm-Bonferroni correction.
    t_h2h2 = trajectories["h2h_pln_vs_base"]["overall"]
    t_h2h1 = trajectories["h2h_loop_vs_dense"]["overall"]
    t_sf_pln = trajectories["sf_pln_r12"]["overall"]
    t_sf_base = trajectories["sf_base_r8"]["overall"]

    def _conv_fisher(c1: Mapping[str, Any], c2: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "rate_a": c1["conversion_rate"],
            "n_a": f"{c1['n_won']}/{c1['n_reached']}",
            "rate_b": c2["conversion_rate"],
            "n_b": f"{c2['n_won']}/{c2['n_reached']}",
            "diff": float(c1["conversion_rate"] - c2["conversion_rate"]),
            "p_two": exact_fisher_two_sided(
                int(c1["n_won"]),
                int(c1["n_squandered"]),
                int(c2["n_won"]),
                int(c2["n_squandered"]),
            ),
        }

    # Extract per-game contested ACPL vectors for paired/unpaired permutation tests.
    def _game_acpl(per_game: Sequence[Mapping[str, Any]], actor: str, phase: str) -> list[float]:
        return [
            float(g["actor_metrics"][actor][phase]["acpl_contested"])
            for g in per_game
            if int(g["actor_metrics"][actor][phase]["contested_plies"]) > 0
        ]

    h2h2_pg = trajectories["h2h_pln_vs_base"]["per_game"]
    h2h1_pg = trajectories["h2h_loop_vs_dense"]["per_game"]
    sf_pln_pg = trajectories["sf_pln_r12"]["per_game"]
    sf_base_pg = trajectories["sf_base_r8"]["per_game"]

    contrasts: dict[str, dict[str, Any]] = {
        "sf_2400_pln_vs_base_score": {
            "description": "PLN-R12 vs Base-R8 paired-opening score on SF 2400 anchor",
            "diff": float(anchor_pln_vs_base["per_anchor"]["sf_2400"]["score_diff"]),
            "p_two": float(
                anchor_pln_vs_base["per_anchor"]["sf_2400"]["paired_opening_perm_p_two"]
            ),
            "fisher_win_p_two": float(
                anchor_pln_vs_base["per_anchor"]["sf_2400"]["win_rate_fisher_p_two"]
            ),
        },
        "sf_conversion_200cp_pln_vs_base": {
            "description": "Winning-advantage (>=+200cp) conversion rate: PLN-R12 vs Base-R8 on SF ladders",
            **_conv_fisher(
                t_sf_pln["winning_conversion"]["focus_200cp"],
                t_sf_base["winning_conversion"]["focus_200cp"],
            ),
        },
        "sf_endgame_conversion_200cp_pln_vs_base": {
            "description": "Endgame winning-advantage (>=+200cp) conversion: PLN-R12 vs Base-R8 on SF ladders",
            **_conv_fisher(
                t_sf_pln["winning_conversion"]["focus_endgame_200cp"],
                t_sf_base["winning_conversion"]["focus_endgame_200cp"],
            ),
        },
        "h2h2_conversion_200cp_pln_vs_base": {
            "description": "Winning-advantage (>=+200cp) conversion rate: PLN-R12 vs Base-R8 in H2H #2",
            **_conv_fisher(
                t_h2h2["winning_conversion"]["focus_200cp"],
                t_h2h2["winning_conversion"]["opponent_200cp"],
            ),
        },
        "h2h2_first_decisive_150_pln_vs_base": {
            "description": "First decisive blunder (>=150cp) attribution in H2H #2 (PLN vs Base)",
            "pln_first": int(t_h2h2["first_blunder"]["decisive_150"]["focus_first"]),
            "base_first": int(t_h2h2["first_blunder"]["decisive_150"]["opponent_first"]),
            "pln_share": float(t_h2h2["first_blunder"]["decisive_150"]["focus_share"]),
            "p_two": float(t_h2h2["first_blunder"]["decisive_150"]["exact_binomial_p_two"]),
        },
        "h2h1_first_decisive_150_base_vs_dense": {
            "description": "First decisive blunder (>=150cp) attribution in H2H #1 (Base-R8 vs Dense-58M)",
            "base_first": int(t_h2h1["first_blunder"]["decisive_150"]["focus_first"]),
            "dense_first": int(t_h2h1["first_blunder"]["decisive_150"]["opponent_first"]),
            "base_share": float(t_h2h1["first_blunder"]["decisive_150"]["focus_share"]),
            "p_two": float(t_h2h1["first_blunder"]["decisive_150"]["exact_binomial_p_two"]),
        },
        "h2h1_conversion_200cp_base_vs_dense": {
            "description": "Winning-advantage (>=+200cp) conversion rate: Base-R8 vs Dense-58M in H2H #1",
            **_conv_fisher(
                t_h2h1["winning_conversion"]["focus_200cp"],
                t_h2h1["winning_conversion"]["opponent_200cp"],
            ),
        },
        "h2h2_sf_shared_vs_disjoint_openings": {
            "description": "H2H #2 PLN score rate on SF-shared openings vs non-SF disjoint openings",
            "shared_rate": float(h2h2_subset["shared_with_sf"]["score_rate"]),
            "disjoint_rate": float(h2h2_subset["disjoint_from_sf"]["score_rate"]),
            "diff": float(
                h2h2_subset["shared_with_sf"]["score_rate"]
                - h2h2_subset["disjoint_from_sf"]["score_rate"]
            ),
            "p_two": float(h2h2_subset["shared_minus_disjoint"]["pair_perm_p_two"]),
        },
        "h2h2_contested_acpl_pln_vs_base": {
            "description": "H2H #2 per-game contested ACPL (PLN-R12 minus Base-R8)",
            **bootstrap_diff_ci(
                [g["actor_metrics"]["focus"]["overall"]["acpl_contested"] for g in h2h2_pg],
                [g["actor_metrics"]["opponent"]["overall"]["acpl_contested"] for g in h2h2_pg],
                n_boot=2000,
                seed=seed + 501,
                paired=True,
            ),
            "p_two": permutation_diff_pvalue(
                [g["actor_metrics"]["focus"]["overall"]["acpl_contested"] for g in h2h2_pg],
                [g["actor_metrics"]["opponent"]["overall"]["acpl_contested"] for g in h2h2_pg],
                n_perm=10000,
                seed=seed + 501,
                paired=True,
            ),
        },
        "h2h1_contested_acpl_base_vs_dense": {
            "description": "H2H #1 per-game contested ACPL (Base-R8 minus Dense-58M)",
            **bootstrap_diff_ci(
                [g["actor_metrics"]["focus"]["overall"]["acpl_contested"] for g in h2h1_pg],
                [g["actor_metrics"]["opponent"]["overall"]["acpl_contested"] for g in h2h1_pg],
                n_boot=2000,
                seed=seed + 502,
                paired=True,
            ),
            "p_two": permutation_diff_pvalue(
                [g["actor_metrics"]["focus"]["overall"]["acpl_contested"] for g in h2h1_pg],
                [g["actor_metrics"]["opponent"]["overall"]["acpl_contested"] for g in h2h1_pg],
                n_perm=10000,
                seed=seed + 502,
                paired=True,
            ),
        },
        "sf_contested_acpl_pln_vs_base": {
            "description": "SF MCTS-64 ladders per-game contested ACPL (PLN-R12 minus Base-R8)",
            **bootstrap_diff_ci(
                _game_acpl(sf_pln_pg, "focus", "overall"),
                _game_acpl(sf_base_pg, "focus", "overall"),
                n_boot=2000,
                seed=seed + 503,
                paired=False,
            ),
            "p_two": permutation_diff_pvalue(
                _game_acpl(sf_pln_pg, "focus", "overall"),
                _game_acpl(sf_base_pg, "focus", "overall"),
                n_perm=10000,
                seed=seed + 503,
                paired=False,
            ),
        },
        "sf_2400_opp_blunder_rate_pln_vs_base": {
            "description": "SF 2400 opponent contested >=150cp blunder rate in PLN vs Base games",
            "pln_opp_rate": float(
                trajectories["sf_pln_r12"]["per_anchor"]["2400"]["actor_move_quality"]["opponent"][
                    "overall"
                ]["blunder_150_rate_contested"]
            ),
            "base_opp_rate": float(
                trajectories["sf_base_r8"]["per_anchor"]["2400"]["actor_move_quality"]["opponent"][
                    "overall"
                ]["blunder_150_rate_contested"]
            ),
            "p_two": exact_fisher_two_sided(
                int(
                    trajectories["sf_pln_r12"]["per_anchor"]["2400"]["actor_move_quality"][
                        "opponent"
                    ]["overall"]["blunders_150_contested"]
                ),
                int(
                    trajectories["sf_pln_r12"]["per_anchor"]["2400"]["actor_move_quality"][
                        "opponent"
                    ]["overall"]["contested_plies"]
                )
                - int(
                    trajectories["sf_pln_r12"]["per_anchor"]["2400"]["actor_move_quality"][
                        "opponent"
                    ]["overall"]["blunders_150_contested"]
                ),
                int(
                    trajectories["sf_base_r8"]["per_anchor"]["2400"]["actor_move_quality"][
                        "opponent"
                    ]["overall"]["blunders_150_contested"]
                ),
                int(
                    trajectories["sf_base_r8"]["per_anchor"]["2400"]["actor_move_quality"][
                        "opponent"
                    ]["overall"]["contested_plies"]
                )
                - int(
                    trajectories["sf_base_r8"]["per_anchor"]["2400"]["actor_move_quality"][
                        "opponent"
                    ]["overall"]["blunders_150_contested"]
                ),
            ),
        },
    }

    holm_map = holm_bonferroni_adjust({k: float(v["p_two"]) for k, v in contrasts.items()})
    for k, p_adj in holm_map.items():
        contrasts[k]["p_holm"] = p_adj

    # Transitivity Wald tests.
    transitivity = {
        "pln_vs_base": {
            "indirect_sf_elo_diff": sf_indirect_pln_vs_base[0],
            "indirect_sf_se": sf_indirect_pln_vs_base[1],
            "direct_h2h_elo_diff": h2h_direct_pln_vs_base[0],
            "direct_h2h_se": h2h_direct_pln_vs_base[1],
            "wald_discrepancy": wald_discrepancy_test(
                sf_indirect_pln_vs_base[0],
                sf_indirect_pln_vs_base[1],
                h2h_direct_pln_vs_base[0],
                h2h_direct_pln_vs_base[1],
            ),
        },
        "dense_vs_base": {
            "indirect_sf_elo_diff": sf_indirect_dense_vs_base[0],
            "indirect_sf_se": sf_indirect_dense_vs_base[1],
            "direct_h2h_elo_diff": h2h_direct_dense_vs_base[0],
            "direct_h2h_se": h2h_direct_dense_vs_base[1],
            "wald_discrepancy": wald_discrepancy_test(
                sf_indirect_dense_vs_base[0],
                sf_indirect_dense_vs_base[1],
                h2h_direct_dense_vs_base[0],
                h2h_direct_dense_vs_base[1],
            ),
        },
    }

    # Structured quantitative resolution of Hypotheses H0–H3.
    sf2400_share = float(anchor_pln_vs_base["per_anchor"]["sf_2400"]["share_of_total_score_diff"])
    wald_p = float(transitivity["pln_vs_base"]["wald_discrepancy"]["p_two"])
    sf_conv_diff = float(contrasts["sf_conversion_200cp_pln_vs_base"]["diff"])
    h2h2_conv_diff = float(contrasts["h2h2_conversion_200cp_pln_vs_base"]["diff"])
    h2_shared_diff = float(contrasts["h2h2_sf_shared_vs_disjoint_openings"]["diff"])
    h2_p = float(contrasts["h2h2_sf_shared_vs_disjoint_openings"]["p_two"])
    sf2400_opp_bl_pln = float(
        trajectories["sf_pln_r12"]["per_anchor"]["2400"]["actor_move_quality"]["opponent"][
            "overall"
        ]["blunder_150_rate_contested"]
    )
    h2h2_opp_bl_rate = float(
        t_h2h2["actor_move_quality"]["opponent"]["overall"]["blunder_150_rate_contested"]
    )

    hypotheses_resolution = {
        "H0_finite_sample_and_sf2400_leverage": {
            "status": "supported"
            if (wald_p >= 0.05 and sf2400_share >= 0.5)
            else "partially_supported",
            "wald_discrepancy_z": transitivity["pln_vs_base"]["wald_discrepancy"]["z_stat"],
            "wald_discrepancy_p_two": wald_p,
            "sf2400_share_of_total_sf_gap": sf2400_share,
            "sf2400_pln_score": anchor_pln_vs_base["per_anchor"]["sf_2400"]["pln_r12_score"],
            "sf2400_base_score": anchor_pln_vs_base["per_anchor"]["sf_2400"]["base_r8_score"],
            "sf2600_pln_score": anchor_pln_vs_base["per_anchor"]["sf_2600"]["pln_r12_score"],
            "sf2600_base_score": anchor_pln_vs_base["per_anchor"]["sf_2600"]["base_r8_score"],
            "loo_gap_range_elo": loo_sensitivity["pln_minus_base_loo_gap"]["loo_gap_range_elo"],
        },
        "H1_mirror_match_conversion_and_blunder_anatomy": {
            "status": (
                "supported"
                if (
                    contrasts["sf_conversion_200cp_pln_vs_base"]["p_two"] < 0.05
                    and contrasts["h2h2_conversion_200cp_pln_vs_base"]["p_two"] >= 0.05
                )
                else "partially_supported"
                if (sf_conv_diff > 0.05 and abs(h2h2_conv_diff) < abs(sf_conv_diff))
                else "falsified_or_null"
            ),
            "sf_conversion_200cp_diff_pln_minus_base": sf_conv_diff,
            "sf_conversion_200cp_p_two": contrasts["sf_conversion_200cp_pln_vs_base"]["p_two"],
            "h2h2_conversion_200cp_diff_pln_minus_base": h2h2_conv_diff,
            "h2h2_conversion_200cp_p_two": contrasts["h2h2_conversion_200cp_pln_vs_base"]["p_two"],
            "h2h2_first_decisive_150_pln_vs_base": {
                "pln": contrasts["h2h2_first_decisive_150_pln_vs_base"]["pln_first"],
                "base": contrasts["h2h2_first_decisive_150_pln_vs_base"]["base_first"],
                "p_two": contrasts["h2h2_first_decisive_150_pln_vs_base"]["p_two"],
            },
            "h2h1_transitivity_control_first_decisive_150_base_vs_dense": {
                "base": contrasts["h2h1_first_decisive_150_base_vs_dense"]["base_first"],
                "dense": contrasts["h2h1_first_decisive_150_base_vs_dense"]["dense_first"],
                "p_two": contrasts["h2h1_first_decisive_150_base_vs_dense"]["p_two"],
                "p_holm": contrasts["h2h1_first_decisive_150_base_vs_dense"]["p_holm"],
            },
        },
        "H2_opening_pool_reuse_generalization": {
            "status": "supported"
            if (h2_shared_diff > 0.1 and h2_p < 0.05)
            else "falsified_or_minor",
            "sf_openings_shared_in_h2h2": h2h2_subset["shared_with_sf"]["n_openings"],
            "h2h2_shared_score_rate": h2h2_subset["shared_with_sf"]["score_rate"],
            "h2h2_disjoint_score_rate": h2h2_subset["disjoint_from_sf"]["score_rate"],
            "shared_minus_disjoint_diff": h2_shared_diff,
            "pair_perm_p_two": h2_p,
            "sf_pln_loo_range_elo": loo_sensitivity["sf_pln_r12"]["loo_bt_elo_range"],
            "sf_base_loo_range_elo": loo_sensitivity["sf_base_r8"]["loo_bt_elo_range"],
        },
        "H3_opponent_blunder_regime_asymmetry": {
            "status": (
                "supported"
                if (h2h2_opp_bl_rate > 0.0 and sf2400_opp_bl_pln / h2h2_opp_bl_rate >= 1.5)
                else "inconclusive"
            ),
            "sf2400_opponent_contested_blunder_150_rate_vs_pln": sf2400_opp_bl_pln,
            "sf2400_opponent_contested_blunder_150_rate_vs_base": float(
                trajectories["sf_base_r8"]["per_anchor"]["2400"]["actor_move_quality"]["opponent"][
                    "overall"
                ]["blunder_150_rate_contested"]
            ),
            "h2h2_base_contested_blunder_150_rate": h2h2_opp_bl_rate,
            "h2h2_pln_contested_blunder_150_rate": float(
                t_h2h2["actor_move_quality"]["focus"]["overall"]["blunder_150_rate_contested"]
            ),
            "sf2400_to_h2h2_blunder_rate_ratio": (
                float(sf2400_opp_bl_pln / h2h2_opp_bl_rate) if h2h2_opp_bl_rate > 0.0 else 0.0
            ),
        },
    }

    core_4_games = sum(len(games_by_pool[pid]) for pid in required)
    total_games = sum(len(v) for v in games_by_pool.values())
    payload = sanitize_for_json(
        {
            "experiment": "INTERP #20 — Forensic PGN Non-Transitivity & Blunder-Anatomy Autopsy",
            "core_4_pool_games": core_4_games,
            "total_audited_games": total_games,
            "pools_included": list(games_by_pool.keys()),
            "structural_anatomy": structural,
            "opening_overlap_matrix": overlap_matrix,
            "h2h_opening_subset_decomposition": {
                "h2h_pln_vs_base": h2h2_subset,
                "h2h_loop_vs_dense": h2h1_subset,
            },
            "anchor_level_decomposition": {
                "pln_r12_vs_base_r8": anchor_pln_vs_base,
                "dense_58m_vs_base_r8": anchor_dense_vs_base,
            },
            "loo_opening_sensitivity": loo_sensitivity,
            "bimodal_h2h2_dissection": bimodal_h2h2,
            "trajectory_autopsy": trajectories,
            "preregistered_contrasts_holm": contrasts,
            "transitivity_wald_tests": transitivity,
            "hypotheses_resolution": hypotheses_resolution,
        }
    )
    return payload
