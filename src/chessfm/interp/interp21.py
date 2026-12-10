"""INTERP #21: Direct Move-Level Circuit-Breaker PGN Micro-Audit (Closing Gap G4).

Eliminates the 0-degrees-of-freedom objection to Phase 10 (``INTERP #13A``) — where
a 3-parameter competing-risks survival model ``(b_eff, q_16, q_64)`` was calibrated
to 3 aggregate Phase 5 H2H match scores — by directly micro-auditing the live
Phase 5 Strict-FIDE Circuit-Breaker H2H PGNs (``M1: CB-64 vs Rand-64``,
``M2: CB-16 vs Rand-16``, ``M3: CB-64 vs Always-16``).

Core methodological insight (Unconfounded ``m_raw`` Counterfactual):
Because ``LoopChess-1M`` (``928K`` FP32, ``R=8``, ``nodes=1``) is deterministic,
for EVERY live pre-move position ``x`` across all 6 player arms we know BOTH:
  - ``m_raw(x)``: the exact ``nodes=1`` move that WOULD have been played without MCTS,
  - ``m_played(x)``: the actual move played in the live game by ``CB-64``, ``Rand-64``,
    ``CB-16``, ``Rand-16``, or ``Always-16``, AND
  - ``|V_8(x) - V_1(x)|`` vs ``tau_30 = 0.04883419300345476`` (exact CB trigger mask).

Scoring ``(x, m_raw(x), m_played(x))`` with Stockfish 17.1 ``depth=10`` yields direct,
position-matched, zero-confounding micro-measurements of:
  1. ``b_raw``: live-game ``nodes=1`` blunder rate (contested & per-total-ply),
  2. ``r_emp``, lift, Fisher ``p_two``, and AUROC of ``|V_8 - V_1|`` and ``H(p_8)``,
     plus explicit selection-confounding diagnostics on triggered played moves,
  3. ``q_16_emp`` and ``q_64_emp`` (both gross rescue ``q_gross``, blunder introduction
     ``h_intro``, and net hazard reduction ``q_net``), directly testing triggered vs
     non-triggered/random rescue asymmetry and non-triggered positional drift,
  4. Direct ``MCTS-4`` counterfactual ``q_4_emp`` for prospective ``CB-64 vs Always-4``
     prediction prior to live matches,
  5. **Zero-Fit Out-of-Sample Competing-Risks Predictions** (0 parameters fit to macro
     match outcomes!) comparing micro-predicted vs observed Phase 5 H2H scores, Elo
     deltas, draw rates, and the exact crossover curve ``r*(q_low) = q_low / q_64``,
  6. Stockfish ``d=10`` vs ``d=12`` depth-sensitivity agreement audit, and
  7. Pre-registered contrast suite with exact ``p_one``/``p_two``, 2K bootstrap 95%
     CIs, and Holm-Bonferroni correction.

All statistical and forensic routines are pure, float64-based, deterministic, and
100% unit-testable without spawning Stockfish or loading neural checkpoints.
"""

from __future__ import annotations

import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import chess
import chess.pgn
import numpy as np

from chessfm.data_generation.phase_sampler import GamePhase
from chessfm.interp.interp13 import (
    _competing_risks_match_outcome,
    _score_to_elo_delta,
    calibrate_analytical_recall_model,
)
from chessfm.interp.interp20 import (
    CP_CLIP,
    bootstrap_diff_ci,
    bootstrap_proportion_ci,
    canonical_fen4,
    classify_board_phase,
    classify_strict_fide_termination,
    exact_fisher_two_sided,
    parse_pair_index,
    score_from_result,
)
from chessfm.interp.latent_safety import (
    _fast_binary_auroc,
    bootstrap_auroc_ci,
    sanitize_for_json,
)
from chessfm.interp.loop_dynamics import spearman_rank_correlation
from chessfm.interp.platos_key import holm_bonferroni_adjust
from chessfm.interp.zero_grad_lab import paired_permutation_diff_pvalue

TAU_30_PREREG: float = 0.04883419300345476
CONTESTED_EVAL_CAP_CP: float = 300.0
PRIMARY_BLUNDER_THRESHOLDS_CP: tuple[float, ...] = (100.0, 150.0, 200.0, 300.0)

# Phase 5 logged exact telemetry constants (1,200g strict-FIDE harvest manifests)
PHASE5_LOGGED_P_RAND_M1: float = 5128.0 / 16817.0  # 0.3049295356
PHASE5_LOGGED_P_RAND_M2: float = 5298.0 / 16870.0  # 0.3140486070
PHASE5_LOGGED_CB_ESC_M1: float = 5323.0 / 16839.0  # 0.3161114080
PHASE5_LOGGED_CB_ESC_M2: float = 5295.0 / 16872.0  # 0.3138335704
PHASE5_LOGGED_CB_ESC_M3: float = 5810.0 / 17792.0  # 0.3265512590

MatchId = Literal["M1_CB64_vs_Rand64", "M2_CB16_vs_Rand16", "M3_CB64_vs_Always16"]
ArmSlot = Literal[
    "m1_cb64",
    "m1_rand64",
    "m2_cb16",
    "m2_rand16",
    "m3_cb64",
    "m3_always16",
]


@dataclass(frozen=True)
class CBMatchSpec:
    """Metadata specification for one Phase 5 Circuit-Breaker H2H match pool."""

    match_id: MatchId
    p1_label: str
    p2_label: str
    p1_arm: ArmSlot
    p2_arm: ArmSlot
    p1_search_nodes: int
    p2_search_nodes: int
    p1_mode: Literal["cb", "random", "always"]
    p2_mode: Literal["cb", "random", "always"]
    relative_pgn: str


PHASE5_MATCH_SPECS: dict[MatchId, CBMatchSpec] = {
    "M1_CB64_vs_Rand64": CBMatchSpec(
        match_id="M1_CB64_vs_Rand64",
        p1_label="ChessFM-v2-ArmC-CB-MCTS64",
        p2_label="ChessFM-v2-ArmD-Rand-MCTS64",
        p1_arm="m1_cb64",
        p2_arm="m1_rand64",
        p1_search_nodes=64,
        p2_search_nodes=64,
        p1_mode="cb",
        p2_mode="random",
        relative_pgn="results/phase5_cb_h2h_200op/harvest/p5a_cb_h2h_results/match1_c_vs_d.pgn",
    ),
    "M2_CB16_vs_Rand16": CBMatchSpec(
        match_id="M2_CB16_vs_Rand16",
        p1_label="ChessFM-v2-ArmA-CB-MCTS16",
        p2_label="ChessFM-v2-ArmB-Rand-MCTS16",
        p1_arm="m2_cb16",
        p2_arm="m2_rand16",
        p1_search_nodes=16,
        p2_search_nodes=16,
        p1_mode="cb",
        p2_mode="random",
        relative_pgn="results/phase5_cb_h2h_200op/harvest/p5a_cb_h2h_results/match2_a_vs_b.pgn",
    ),
    "M3_CB64_vs_Always16": CBMatchSpec(
        match_id="M3_CB64_vs_Always16",
        p1_label="ChessFM-v2-ArmC-CB-MCTS64",
        p2_label="ChessFM-v2-Always-MCTS16",
        p1_arm="m3_cb64",
        p2_arm="m3_always16",
        p1_search_nodes=64,
        p2_search_nodes=16,
        p1_mode="cb",
        p2_mode="always",
        relative_pgn=(
            "results/phase5_cb_h2h_vs_always16/harvest/"
            "p5a_cb_h2h_vs_always16_results/match_c_vs_always16.pgn"
        ),
    ),
}


@dataclass(frozen=True)
class ParsedCBGame:
    """Immutable strict-FIDE replay of one Phase 5 Circuit-Breaker H2H game."""

    match_id: MatchId
    game_id: str
    pair_index: int
    white: str
    black: str
    p1_color: Literal["white", "black"]
    p1_arm: ArmSlot
    p2_arm: ArmSlot
    result_str: str
    p1_score: float
    termination: str
    opening_fen4: str
    plies: int
    fen4_trajectory: tuple[str, ...]
    phase_trajectory: tuple[GamePhase, ...]
    moves_uci: tuple[str, ...]
    mover_arms: tuple[ArmSlot, ...]
    mover_colors: tuple[Literal["white", "black"], ...]
    terminal_eval_white: float | None


@dataclass(frozen=True)
class Loop1MInferenceRow:
    """Precomputed FP32 ``LoopChess-1M`` (``R=8``) inference telemetry for one FEN4."""

    wdl_swing: float
    entropy_r8: float
    m_raw_uci: str
    post_raw_fen4: str
    post_raw_terminal_eval_white: float | None


@dataclass(frozen=True)
class PlyMicroRecord:
    """Complete move-level forensic record for one live-game ply."""

    match_id: MatchId
    game_id: str
    pair_index: int
    ply_index: int
    arm: ArmSlot
    arm_mode: Literal["cb", "random", "always"]
    search_nodes: int
    mover_color: Literal["white", "black"]
    phase: GamePhase
    pre_fen4: str
    m_played_uci: str
    m_raw_uci: str
    is_override: bool
    wdl_swing: float
    entropy_r8: float
    cb_triggered: bool
    eval_pre_stm: float
    eval_after_played_stm: float
    eval_after_raw_stm: float
    cp_loss_played: float
    cp_loss_raw: float
    is_contested: bool


@dataclass(frozen=True)
class CounterfactualMCTSRow:
    """Counterfactual MCTS evaluation row on a sampled live pre-move position."""

    pre_fen4: str
    cb_triggered: bool
    eval_pre_stm: float
    cp_loss_raw: float
    cp_loss_mcts: float
    m_raw_uci: str
    m_mcts_uci: str


@dataclass(frozen=True)
class DepthSensitivityRow:
    """Matched Stockfish ``depth=10`` vs ``depth=12`` evaluation row for one ply."""

    pre_fen4: str
    arm: ArmSlot
    cb_triggered: bool
    cp_loss_raw_d10: float
    cp_loss_played_d10: float
    cp_loss_raw_d12: float
    cp_loss_played_d12: float


# ---------------------------------------------------------------------------
# 1. Strict-FIDE PGN Parsing & Subset Representativeness
# ---------------------------------------------------------------------------


def _terminal_eval_white_for_board(
    board: chess.Board,
    *,
    plies: int = 0,
    max_plies: int = 400,
) -> float | None:
    """Return exact terminal white-POV eval for strict-FIDE terminal states, else None."""
    if board.is_checkmate():
        return -CP_CLIP if board.turn == chess.WHITE else CP_CLIP
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.is_fifty_moves()
        or board.is_repetition(3)
    ):
        return 0.0
    if plies >= max_plies:
        return None
    return None


def parse_phase5_cb_pgn_stream(
    stream: io.TextIOBase,
    *,
    spec: CBMatchSpec,
    max_openings: int | None = None,
    max_plies: int = 400,
) -> list[ParsedCBGame]:
    """Strictly replay a Phase 5 Circuit-Breaker PGN stream with zero ``claim_draw=True``."""
    games: list[ParsedCBGame] = []
    idx = 0
    while True:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        headers = game.headers
        white = str(headers.get("White", "")).strip()
        black = str(headers.get("Black", "")).strip()
        pair_index = parse_pair_index(headers)
        if pair_index is None:
            pair_index = idx // 2

        if max_openings is not None and pair_index >= int(max_openings):
            idx += 1
            continue

        if white == spec.p1_label and black == spec.p2_label:
            p1_color: Literal["white", "black"] = "white"
        elif white == spec.p2_label and black == spec.p1_label:
            p1_color = "black"
        else:
            raise ValueError(
                f"Unexpected player labels in {spec.match_id}: White={white!r}, Black={black!r}"
            )

        result_str = str(headers.get("Result", "")).strip()
        p1_score = score_from_result(result_str, p1_color)

        board = game.board()
        fen4_list: list[str] = [canonical_fen4(board.fen())]
        phase_list: list[GamePhase] = [classify_board_phase(board)]
        moves_uci: list[str] = []
        mover_arms: list[ArmSlot] = []
        mover_colors: list[Literal["white", "black"]] = []

        ply = 0
        for move in game.mainline_moves():
            if move not in board.legal_moves:
                raise ValueError(f"Illegal move {move.uci()} at ply {ply} in {spec.match_id}:{idx}")
            turn_color: Literal["white", "black"] = (
                "white" if board.turn == chess.WHITE else "black"
            )
            mover_colors.append(turn_color)
            mover_arms.append(spec.p1_arm if turn_color == p1_color else spec.p2_arm)
            moves_uci.append(move.uci())
            board.push(move)
            ply += 1
            fen4_list.append(canonical_fen4(board.fen()))
            phase_list.append(classify_board_phase(board))

        termination = classify_strict_fide_termination(board, ply, max_plies=max_plies)
        terminal_eval = _terminal_eval_white_for_board(board, plies=ply, max_plies=max_plies)

        games.append(
            ParsedCBGame(
                match_id=spec.match_id,
                game_id=f"{spec.match_id}:p{pair_index:03d}:g{idx:03d}",
                pair_index=pair_index,
                white=white,
                black=black,
                p1_color=p1_color,
                p1_arm=spec.p1_arm,
                p2_arm=spec.p2_arm,
                result_str=result_str,
                p1_score=p1_score,
                termination=termination,
                opening_fen4=fen4_list[0],
                plies=ply,
                fen4_trajectory=tuple(fen4_list),
                phase_trajectory=tuple(phase_list),
                moves_uci=tuple(moves_uci),
                mover_arms=tuple(mover_arms),
                mover_colors=tuple(mover_colors),
                terminal_eval_white=terminal_eval,
            )
        )
        idx += 1
    return games


def parse_phase5_cb_pgn_file(
    path: Path | str,
    *,
    spec: CBMatchSpec,
    max_openings: int | None = None,
    max_plies: int = 400,
) -> list[ParsedCBGame]:
    """Load and replay a Phase 5 Circuit-Breaker PGN file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return parse_phase5_cb_pgn_stream(
            handle,
            spec=spec,
            max_openings=max_openings,
            max_plies=max_plies,
        )


def collect_unique_pre_move_fens(
    games_by_match: Mapping[MatchId, Sequence[ParsedCBGame]],
) -> dict[str, str]:
    """Collect unique pre-move ``fen4 -> full_fen`` across all audited games."""
    unique: dict[str, str] = {}
    for games in games_by_match.values():
        for game in games:
            for fen4 in game.fen4_trajectory[:-1]:
                if fen4 not in unique:
                    unique[fen4] = f"{fen4} 0 1"
    return unique


def collect_unique_sf_fens(
    games_by_match: Mapping[MatchId, Sequence[ParsedCBGame]],
    loop1m_map: Mapping[str, Loop1MInferenceRow],
) -> dict[str, str]:
    """Collect every non-terminal trajectory and counterfactual ``m_raw`` FEN4 needing SF."""
    unique: dict[str, str] = {}
    for games in games_by_match.values():
        for game in games:
            n_states = len(game.fen4_trajectory)
            limit = n_states - 1 if game.terminal_eval_white is not None else n_states
            for idx in range(limit):
                fen4 = game.fen4_trajectory[idx]
                if fen4 not in unique:
                    unique[fen4] = f"{fen4} 0 1"
            for ply_i, pre_fen4 in enumerate(game.fen4_trajectory[:-1]):
                row = loop1m_map.get(pre_fen4)
                if row is None:
                    continue
                if row.m_raw_uci != game.moves_uci[ply_i]:
                    if row.post_raw_terminal_eval_white is None and row.post_raw_fen4 not in unique:
                        unique[row.post_raw_fen4] = f"{row.post_raw_fen4} 0 1"
    return unique


def summarize_match_macro(games: Sequence[ParsedCBGame]) -> dict[str, Any]:
    """Compute exact macro WDL, score rate, Elo delta, draw rate, and plies/player."""
    n = len(games)
    if n == 0:
        raise ValueError("Cannot summarize empty game list")
    wins = sum(1 for g in games if g.p1_score == 1.0)
    draws = sum(1 for g in games if g.p1_score == 0.5)
    losses = sum(1 for g in games if g.p1_score == 0.0)
    score = sum(g.p1_score for g in games)
    score_rate = score / float(n)
    draw_rate = draws / float(n)
    mean_total_plies = float(np.mean([g.plies for g in games]))
    return {
        "n_games": n,
        "n_openings": len({g.pair_index for g in games}),
        "wins_p1": wins,
        "draws": draws,
        "losses_p1": losses,
        "score_p1": float(score),
        "score_rate_p1": float(score_rate),
        "elo_delta_p1": _score_to_elo_delta(score_rate),
        "draw_rate": float(draw_rate),
        "mean_total_plies": mean_total_plies,
        "mean_plies_per_player": mean_total_plies / 2.0,
    }


def verify_subset_macro_representativeness(
    all_games_by_match: Mapping[MatchId, Sequence[ParsedCBGame]],
    subset_games_by_match: Mapping[MatchId, Sequence[ParsedCBGame]],
) -> dict[str, Any]:
    """Verify whether the pre-registered K-opening subset represents the full 200-opening triad."""
    per_match: dict[str, Any] = {}
    for match_id, full_games in all_games_by_match.items():
        sub_games = subset_games_by_match[match_id]
        full_m = summarize_match_macro(full_games)
        sub_m = summarize_match_macro(sub_games)
        score_diff = sub_m["score_rate_p1"] - full_m["score_rate_p1"]
        # Hypergeometric SE of subset mean around finite population mean
        n_sub = sub_m["n_games"]
        n_full = full_m["n_games"]
        pop_scores = np.array([g.p1_score for g in full_games], dtype=np.float64)
        pop_var = float(np.var(pop_scores, ddof=1)) if n_full > 1 else 0.0
        fpc = max(0.0, (n_full - n_sub) / float(max(n_full - 1, 1)))
        se_diff = math.sqrt(pop_var * fpc / float(max(n_sub, 1)))
        z_stat = score_diff / se_diff if se_diff > 1e-12 else 0.0
        p_two = float(math.erfc(abs(z_stat) / math.sqrt(2.0))) if se_diff > 1e-12 else 1.0
        per_match[match_id] = {
            "full_200op": full_m,
            "audited_subset": sub_m,
            "coverage_fraction": float(sub_m["n_openings"] / max(full_m["n_openings"], 1)),
            "score_rate_diff_subset_minus_full": float(score_diff),
            "elo_diff_subset_minus_full": float(sub_m["elo_delta_p1"] - full_m["elo_delta_p1"]),
            "draw_rate_diff_subset_minus_full": float(sub_m["draw_rate"] - full_m["draw_rate"]),
            "finite_pop_z": float(z_stat),
            "finite_pop_p_two": p_two,
        }
    return sanitize_for_json(per_match)


# ---------------------------------------------------------------------------
# 2. Move-Level Micro-Record Construction & Phase 5 Fidelity Audit
# ---------------------------------------------------------------------------


_ARM_META: dict[ArmSlot, tuple[Literal["cb", "random", "always"], int]] = {
    "m1_cb64": ("cb", 64),
    "m1_rand64": ("random", 64),
    "m2_cb16": ("cb", 16),
    "m2_rand16": ("random", 16),
    "m3_cb64": ("cb", 64),
    "m3_always16": ("always", 16),
}


def build_ply_micro_records(
    games_by_match: Mapping[MatchId, Sequence[ParsedCBGame]],
    loop1m_map: Mapping[str, Loop1MInferenceRow],
    eval_white_by_fen4: Mapping[str, float],
    *,
    tau_30: float = TAU_30_PREREG,
    contested_cap_cp: float = CONTESTED_EVAL_CAP_CP,
) -> tuple[list[PlyMicroRecord], dict[str, Any]]:
    """Build complete ply-level micro-audit records and verify exact Phase 5 fidelity."""
    records: list[PlyMicroRecord] = []
    missing_loop1m = 0
    missing_sf = 0

    cb_nontrig_total: dict[str, int] = {"m1_cb64": 0, "m2_cb16": 0, "m3_cb64": 0}
    cb_nontrig_exact_match: dict[str, int] = {"m1_cb64": 0, "m2_cb16": 0, "m3_cb64": 0}
    cb_trig_total: dict[str, int] = {"m1_cb64": 0, "m2_cb16": 0, "m3_cb64": 0}
    cb_trig_override: dict[str, int] = {"m1_cb64": 0, "m2_cb16": 0, "m3_cb64": 0}
    arm_total_plies: dict[str, int] = {k: 0 for k in _ARM_META}

    for match_id, games in games_by_match.items():
        for game in games:
            n_plies = game.plies
            for ply_i in range(n_plies):
                pre_fen4 = game.fen4_trajectory[ply_i]
                post_played_fen4 = game.fen4_trajectory[ply_i + 1]
                arm = game.mover_arms[ply_i]
                arm_mode, search_nodes = _ARM_META[arm]
                mover_color = game.mover_colors[ply_i]
                sign = 1.0 if mover_color == "white" else -1.0

                lrow = loop1m_map.get(pre_fen4)
                if lrow is None:
                    missing_loop1m += 1
                    continue

                eval_pre_w = eval_white_by_fen4.get(pre_fen4)
                if ply_i == n_plies - 1 and game.terminal_eval_white is not None:
                    eval_played_w: float | None = game.terminal_eval_white
                else:
                    eval_played_w = eval_white_by_fen4.get(post_played_fen4)

                m_played = game.moves_uci[ply_i]
                is_override = m_played != lrow.m_raw_uci
                if not is_override:
                    eval_raw_w = eval_played_w
                elif lrow.post_raw_terminal_eval_white is not None:
                    eval_raw_w = lrow.post_raw_terminal_eval_white
                else:
                    eval_raw_w = eval_white_by_fen4.get(lrow.post_raw_fen4)

                if eval_pre_w is None or eval_played_w is None or eval_raw_w is None:
                    missing_sf += 1
                    continue

                eval_pre_stm = float(sign * eval_pre_w)
                eval_played_stm = float(sign * eval_played_w)
                eval_raw_stm = float(sign * eval_raw_w)
                cp_loss_played = float(max(0.0, eval_pre_stm - eval_played_stm))
                cp_loss_raw = float(max(0.0, eval_pre_stm - eval_raw_stm))
                cb_triggered = bool(lrow.wdl_swing >= float(tau_30))
                is_contested = bool(abs(eval_pre_stm) <= float(contested_cap_cp))

                arm_total_plies[arm] += 1
                if arm in cb_nontrig_total:
                    if cb_triggered:
                        cb_trig_total[arm] += 1
                        if is_override:
                            cb_trig_override[arm] += 1
                    else:
                        cb_nontrig_total[arm] += 1
                        if not is_override:
                            cb_nontrig_exact_match[arm] += 1

                records.append(
                    PlyMicroRecord(
                        match_id=match_id,
                        game_id=game.game_id,
                        pair_index=game.pair_index,
                        ply_index=ply_i,
                        arm=arm,
                        arm_mode=arm_mode,
                        search_nodes=search_nodes,
                        mover_color=mover_color,
                        phase=game.phase_trajectory[ply_i],
                        pre_fen4=pre_fen4,
                        m_played_uci=m_played,
                        m_raw_uci=lrow.m_raw_uci,
                        is_override=is_override,
                        wdl_swing=float(lrow.wdl_swing),
                        entropy_r8=float(lrow.entropy_r8),
                        cb_triggered=cb_triggered,
                        eval_pre_stm=eval_pre_stm,
                        eval_after_played_stm=eval_played_stm,
                        eval_after_raw_stm=eval_raw_stm,
                        cp_loss_played=cp_loss_played,
                        cp_loss_raw=cp_loss_raw,
                        is_contested=is_contested,
                    )
                )

    logged_rates = {
        "m1_cb64": PHASE5_LOGGED_CB_ESC_M1,
        "m2_cb16": PHASE5_LOGGED_CB_ESC_M2,
        "m3_cb64": PHASE5_LOGGED_CB_ESC_M3,
    }
    cb_fidelity_by_arm: dict[str, Any] = {}
    total_nt = 0
    total_nt_match = 0
    for arm_key in ("m1_cb64", "m2_cb16", "m3_cb64"):
        n_arm = arm_total_plies[arm_key]
        n_tr = cb_trig_total[arm_key]
        n_nt = cb_nontrig_total[arm_key]
        n_nt_ok = cb_nontrig_exact_match[arm_key]
        total_nt += n_nt
        total_nt_match += n_nt_ok
        trig_rate = n_tr / float(n_arm) if n_arm > 0 else 0.0
        cb_fidelity_by_arm[arm_key] = {
            "total_plies": n_arm,
            "triggered_plies": n_tr,
            "empirical_trigger_rate": float(trig_rate),
            "phase5_logged_trigger_rate": float(logged_rates[arm_key]),
            "trigger_rate_diff_vs_logged": float(trig_rate - logged_rates[arm_key]),
            "triggered_override_count": cb_trig_override[arm_key],
            "triggered_override_rate": (
                float(cb_trig_override[arm_key] / n_tr) if n_tr > 0 else 0.0
            ),
            "nontriggered_plies": n_nt,
            "nontriggered_exact_m_raw_matches": n_nt_ok,
            "nontriggered_exact_match_rate": float(n_nt_ok / n_nt) if n_nt > 0 else 1.0,
        }

    fidelity_audit = sanitize_for_json(
        {
            "tau_30_prereg": float(tau_30),
            "total_records_built": len(records),
            "total_contested_records": sum(1 for r in records if r.is_contested),
            "missing_loop1m_fens": missing_loop1m,
            "missing_sf_fens": missing_sf,
            "nontriggered_cb_total_plies": total_nt,
            "nontriggered_cb_exact_matches": total_nt_match,
            "nontriggered_cb_exact_match_rate": (
                float(total_nt_match / total_nt) if total_nt > 0 else 1.0
            ),
            "exact_reproduction_passed": (
                missing_loop1m == 0 and missing_sf == 0 and total_nt_match == total_nt
            ),
            "per_cb_arm": cb_fidelity_by_arm,
        }
    )
    return records, fidelity_audit


# ---------------------------------------------------------------------------
# 3. Live-Game Monitor Micro-Stats & Selection-Confounding Audit
# ---------------------------------------------------------------------------


def _bootstrap_ratio_ci(
    num_a: int,
    den_a: int,
    num_b: int,
    den_b: int,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap 95% CI for ratio ``(num_a / den_a) / (num_b / den_b)``."""
    if den_a <= 0 or den_b <= 0 or num_b <= 0:
        return {"ratio": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    pa = num_a / float(den_a)
    pb = num_b / float(den_b)
    point = pa / pb
    rng = np.random.default_rng(seed)
    da = rng.binomial(den_a, pa, size=n_boot) / float(den_a)
    db = np.maximum(rng.binomial(den_b, pb, size=n_boot) / float(den_b), 1e-12)
    ratios = da / db
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"ratio": float(point), "ci_low": float(lo), "ci_high": float(hi)}


def compute_monitor_micro_stats(
    records: Sequence[PlyMicroRecord],
    *,
    blunder_threshold_cp: float = 150.0,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact unconfounded live-game ``b_raw``, ``r_emp``, lift, AUROC, & confounding audit.

    Evaluates ``m_raw`` across ALL contested plies (regardless of which arm moved),
    providing zero-confounding estimates of ``b_raw`` and ``|V_8 - V_1| >= tau_30``
    monitor recall, plus an explicit comparison against naive played-move blunder
    rates on triggered vs non-triggered CB plies (selection-confounding diagnostic).
    """
    n_all = len(records)
    if n_all == 0:
        raise ValueError("Cannot compute monitor micro-stats on empty records")

    contested = [r for r in records if r.is_contested]
    n_con = len(contested)
    if n_con == 0:
        raise ValueError("No contested records available for monitor micro-stats")

    thr = float(blunder_threshold_cp)
    is_raw_bl = np.array([r.cp_loss_raw >= thr for r in contested], dtype=bool)
    is_trig = np.array([r.cb_triggered for r in contested], dtype=bool)
    swings = np.array([r.wdl_swing for r in contested], dtype=np.float64)
    entropies = np.array([r.entropy_r8 for r in contested], dtype=np.float64)

    n_bl = int(np.sum(is_raw_bl))
    n_trig = int(np.sum(is_trig))
    n_nontrig = n_con - n_trig

    # 2x2 table: triggered (row 1) vs non-triggered (row 2), blunder (col 1) vs non-blunder (col 2)
    a_tb = int(np.sum(is_trig & is_raw_bl))
    b_tnb = int(np.sum(is_trig & ~is_raw_bl))
    c_ntb = int(np.sum(~is_trig & is_raw_bl))
    d_ntnb = int(np.sum(~is_trig & ~is_raw_bl))

    b_raw_con = bootstrap_proportion_ci(n_bl, n_con, n_boot=n_boot, seed=seed)
    b_raw_per_total_ply = bootstrap_proportion_ci(n_bl, n_all, n_boot=n_boot, seed=seed + 1)
    p_trig_con = bootstrap_proportion_ci(n_trig, n_con, n_boot=n_boot, seed=seed + 2)
    r_emp = bootstrap_proportion_ci(a_tb, n_bl, n_boot=n_boot, seed=seed + 3)

    rate_given_trig = bootstrap_proportion_ci(a_tb, n_trig, n_boot=n_boot, seed=seed + 4)
    rate_given_nontrig = bootstrap_proportion_ci(c_ntb, n_nontrig, n_boot=n_boot, seed=seed + 5)

    lift_trig_over_nontrig = _bootstrap_ratio_ci(
        a_tb, n_trig, c_ntb, n_nontrig, n_boot=n_boot, seed=seed + 6
    )
    lift_vs_random = float(r_emp["rate"] / p_trig_con["rate"]) if p_trig_con["rate"] > 0 else 0.0
    fisher_p_two = exact_fisher_two_sided(a_tb, b_tnb, c_ntb, d_ntnb)

    # One-sided enrichment check (triggered blunder rate > non-triggered blunder rate)
    p_bl_tr = rate_given_trig["rate"]
    p_bl_nt = rate_given_nontrig["rate"]
    fisher_p_one = (
        float(fisher_p_two / 2.0) if p_bl_tr >= p_bl_nt else float(1.0 - fisher_p_two / 2.0)
    )

    # Binary AUROC of continuous signals on live contested plies
    y_bin = is_raw_bl.astype(np.int64)
    auroc_wdl = _fast_binary_auroc(swings, y_bin)
    auroc_wdl_ci = bootstrap_auroc_ci(swings, y_bin, n_bootstrap=n_boot, seed=seed + 10)
    auroc_ent = _fast_binary_auroc(entropies, y_bin)
    auroc_ent_ci = bootstrap_auroc_ci(entropies, y_bin, n_bootstrap=n_boot, seed=seed + 11)

    # Deduplicated-by-FEN4 check (ensures repeated early opening/middlegame states don't bias r_emp)
    seen_f4: set[str] = set()
    dedup_rows: list[PlyMicroRecord] = []
    for r in contested:
        if r.pre_fen4 not in seen_f4:
            seen_f4.add(r.pre_fen4)
            dedup_rows.append(r)
    d_bl = np.array([r.cp_loss_raw >= thr for r in dedup_rows], dtype=bool)
    d_tr = np.array([r.cb_triggered for r in dedup_rows], dtype=bool)
    d_a = int(np.sum(d_tr & d_bl))
    d_b = int(np.sum(d_tr & ~d_bl))
    d_c = int(np.sum(~d_tr & d_bl))
    d_d = int(np.sum(~d_tr & ~d_bl))
    dedup_n_bl = int(np.sum(d_bl))
    dedup_n_tr = int(np.sum(d_tr))
    dedup_p_tr = dedup_n_tr / float(len(dedup_rows)) if dedup_rows else 0.0
    dedup_r_emp = d_a / float(dedup_n_bl) if dedup_n_bl > 0 else 0.0

    # Selection-confounding diagnostic on CB arms (comparing NAIVE played blunder rate on
    # triggered vs non-triggered plies against the TRUE raw blunder rate on the same plies!)
    selection_confounding: dict[str, Any] = {}
    for arm_group, arm_set in (
        ("cb64_pooled", {"m1_cb64", "m3_cb64"}),
        ("cb16_m2", {"m2_cb16"}),
    ):
        sub = [r for r in contested if r.arm in arm_set]
        tr_sub = [r for r in sub if r.cb_triggered]
        nt_sub = [r for r in sub if not r.cb_triggered]
        n_tr_s = len(tr_sub)
        n_nt_s = len(nt_sub)
        tr_raw_bl = sum(1 for r in tr_sub if r.cp_loss_raw >= thr)
        tr_play_bl = sum(1 for r in tr_sub if r.cp_loss_played >= thr)
        nt_raw_bl = sum(1 for r in nt_sub if r.cp_loss_raw >= thr)
        nt_play_bl = sum(1 for r in nt_sub if r.cp_loss_played >= thr)
        naive_tr_rate = tr_play_bl / float(n_tr_s) if n_tr_s > 0 else 0.0
        naive_nt_rate = nt_play_bl / float(n_nt_s) if n_nt_s > 0 else 0.0
        true_tr_raw_rate = tr_raw_bl / float(n_tr_s) if n_tr_s > 0 else 0.0
        selection_confounding[arm_group] = {
            "n_triggered_contested": n_tr_s,
            "n_nontriggered_contested": n_nt_s,
            "triggered_raw_blunder_rate": float(true_tr_raw_rate),
            "triggered_played_blunder_rate": float(naive_tr_rate),
            "nontriggered_raw_blunder_rate": float(nt_raw_bl / float(n_nt_s))
            if n_nt_s > 0
            else 0.0,
            "nontriggered_played_blunder_rate": float(naive_nt_rate),
            "naive_played_diff_trig_minus_nontrig": float(naive_tr_rate - naive_nt_rate),
            "true_within_triggered_reduction_raw_minus_played": float(
                true_tr_raw_rate - naive_tr_rate
            ),
            "selection_confounding_present": bool(
                naive_tr_rate >= naive_nt_rate and true_tr_raw_rate > naive_tr_rate
            ),
        }

    # Breakdown by game phase (opening / middlegame / endgame)
    by_phase: dict[str, Any] = {}
    for ph in ("opening", "middlegame", "endgame"):
        p_sub = [r for r in contested if r.phase == ph]
        if not p_sub:
            by_phase[ph] = {"n_contested": 0, "b_raw": 0.0, "p_trig": 0.0, "r_emp": 0.0}
            continue
        p_bl = [r for r in p_sub if r.cp_loss_raw >= thr]
        p_tr = [r for r in p_sub if r.cb_triggered]
        p_tb = sum(1 for r in p_bl if r.cb_triggered)
        by_phase[ph] = {
            "n_contested": len(p_sub),
            "n_raw_blunders": len(p_bl),
            "b_raw": float(len(p_bl) / len(p_sub)),
            "p_trig": float(len(p_tr) / len(p_sub)),
            "r_emp": float(p_tb / len(p_bl)) if p_bl else 0.0,
        }

    return sanitize_for_json(
        {
            "blunder_threshold_cp": thr,
            "n_total_plies": n_all,
            "n_contested_plies": n_con,
            "contested_fraction": float(n_con / n_all),
            "n_raw_blunders_contested": n_bl,
            "b_raw_contested": b_raw_con,
            "b_raw_contested_per_total_ply": b_raw_per_total_ply,
            "p_trig_contested": p_trig_con,
            "r_emp": r_emp,
            "blunder_rate_when_triggered": rate_given_trig,
            "blunder_rate_when_nontriggered": rate_given_nontrig,
            "lift_trig_over_nontrig": lift_trig_over_nontrig,
            "lift_vs_random": float(lift_vs_random),
            "contingency_2x2": {
                "trig_blunder": a_tb,
                "trig_nonblunder": b_tnb,
                "nontrig_blunder": c_ntb,
                "nontrig_nonblunder": d_ntnb,
            },
            "fisher_p_one": fisher_p_one,
            "fisher_p_two": fisher_p_two,
            "auroc_wdl_swing": {
                "point": auroc_wdl,
                "ci95_low": auroc_wdl_ci["ci_low"],
                "ci95_high": auroc_wdl_ci["ci_high"],
            },
            "auroc_entropy_r8": {
                "point": auroc_ent,
                "ci95_low": auroc_ent_ci["ci_low"],
                "ci95_high": auroc_ent_ci["ci_high"],
            },
            "deduplicated_unique_fen4_check": {
                "n_unique_contested_fen4": len(dedup_rows),
                "n_raw_blunders": dedup_n_bl,
                "b_raw": float(dedup_n_bl / len(dedup_rows)) if dedup_rows else 0.0,
                "p_trig": float(dedup_p_tr),
                "r_emp": float(dedup_r_emp),
                "lift_vs_random": float(dedup_r_emp / dedup_p_tr) if dedup_p_tr > 0 else 0.0,
                "fisher_p_two": exact_fisher_two_sided(d_a, d_b, d_c, d_d),
            },
            "selection_confounding_diagnostic": selection_confounding,
            "by_phase": by_phase,
        }
    )


# ---------------------------------------------------------------------------
# 4. Counterfactual Rescue Rates q_16, q_64, q_4 & Asymmetry Tests
# ---------------------------------------------------------------------------


def _rescue_block_from_pairs(
    cp_raw: np.ndarray,
    cp_played: np.ndarray,
    *,
    blunder_threshold_cp: float,
    n_boot: int,
    n_perm: int,
    seed: int,
    scale_by_p_rand: float | None = None,
) -> dict[str, Any]:
    """Compute exact gross rescue ``q_gross``, harm ``h_intro``, net ``q_net``, & paired CP gain."""
    n = int(cp_raw.size)
    if n == 0:
        return {
            "n_plies": 0,
            "n_raw_blunders": 0,
            "n_played_blunders": 0,
            "n_rescued": 0,
            "n_introduced": 0,
            "q_gross": {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0},
            "h_intro": {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0},
            "q_net": {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0},
            "cp_saved_all": {
                "diff": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "p_one": 1.0,
                "p_two": 1.0,
            },
            "cp_saved_on_blunders": {
                "diff": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "p_one": 1.0,
                "p_two": 1.0,
            },
        }

    thr = float(blunder_threshold_cp)
    raw_bl = cp_raw >= thr
    play_bl = cp_played >= thr
    n_raw_bl = int(np.sum(raw_bl))
    n_play_bl = int(np.sum(play_bl))
    n_raw_safe = n - n_raw_bl
    n_rescued = int(np.sum(raw_bl & ~play_bl))
    n_introduced = int(np.sum(~raw_bl & play_bl))

    div = float(scale_by_p_rand) if scale_by_p_rand is not None else 1.0
    if div <= 0.0 or div > 1.0:
        raise ValueError(f"scale_by_p_rand must be in (0, 1], got {div}")

    q_gross_raw = bootstrap_proportion_ci(n_rescued, n_raw_bl, n_boot=n_boot, seed=seed)
    h_intro_raw = bootstrap_proportion_ci(n_introduced, n_raw_safe, n_boot=n_boot, seed=seed + 1)

    # Bootstrap paired net blunder reduction: q_net = (sum(raw_bl) - sum(play_bl)) / sum(raw_bl)
    rng = np.random.default_rng(seed + 2)
    if n_raw_bl > 0:
        q_net_pt = (n_raw_bl - n_play_bl) / float(n_raw_bl)
        rb_f = raw_bl.astype(np.float64)
        pb_f = play_bl.astype(np.float64)
        idx = rng.integers(0, n, size=(n_boot, n))
        rb_b = np.sum(rb_f[idx], axis=1)
        pb_b = np.sum(pb_f[idx], axis=1)
        valid = rb_b > 0.0
        net_samples = np.where(valid, (rb_b - pb_b) / np.maximum(rb_b, 1.0), 0.0) / div
        q_net_lo, q_net_hi = np.percentile(net_samples, [2.5, 97.5])
        q_net_obj = {
            "rate": float(q_net_pt / div),
            "ci_low": float(q_net_lo),
            "ci_high": float(q_net_hi),
        }
    else:
        q_net_obj = {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    q_gross_obj = {
        "rate": float(q_gross_raw["rate"] / div),
        "ci_low": float(q_gross_raw["ci_low"] / div),
        "ci_high": float(q_gross_raw["ci_high"] / div),
    }
    h_intro_obj = {
        "rate": float(h_intro_raw["rate"] / div),
        "ci_low": float(h_intro_raw["ci_low"] / div),
        "ci_high": float(h_intro_raw["ci_high"] / div),
    }

    # Paired CP saved = mean(cp_raw - cp_played) > 0 means search improved moves
    boot_all = bootstrap_diff_ci(cp_raw, cp_played, n_boot=n_boot, seed=seed + 3, paired=True)
    perm_all = paired_permutation_diff_pvalue(
        cp_played, cp_raw, n_permutations=n_perm, seed=seed + 4
    )
    cp_saved_all = {
        "mean_cp_raw": float(np.mean(cp_raw)),
        "mean_cp_played": float(np.mean(cp_played)),
        "diff": float(boot_all["diff"] / div),
        "ci_low": float(boot_all["ci_low"] / div),
        "ci_high": float(boot_all["ci_high"] / div),
        "p_one": float(perm_all["p_one_sided_less"]),
        "p_two": float(perm_all["p_two_sided"]),
    }

    if n_raw_bl > 0:
        bl_raw = cp_raw[raw_bl]
        bl_play = cp_played[raw_bl]
        boot_bl = bootstrap_diff_ci(bl_raw, bl_play, n_boot=n_boot, seed=seed + 5, paired=True)
        perm_bl = paired_permutation_diff_pvalue(
            bl_play, bl_raw, n_permutations=n_perm, seed=seed + 6
        )
        cp_saved_bl = {
            "mean_cp_raw": float(np.mean(bl_raw)),
            "mean_cp_played": float(np.mean(bl_play)),
            "diff": float(boot_bl["diff"] / div),
            "ci_low": float(boot_bl["ci_low"] / div),
            "ci_high": float(boot_bl["ci_high"] / div),
            "p_one": float(perm_bl["p_one_sided_less"]),
            "p_two": float(perm_bl["p_two_sided"]),
        }
    else:
        cp_saved_bl = {
            "mean_cp_raw": 0.0,
            "mean_cp_played": 0.0,
            "diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_one": 1.0,
            "p_two": 1.0,
        }

    return {
        "n_plies": n,
        "n_raw_blunders": n_raw_bl,
        "n_played_blunders": n_play_bl,
        "n_rescued": n_rescued,
        "n_introduced": n_introduced,
        "b_raw_subset": float(n_raw_bl / n),
        "b_played_subset": float(n_play_bl / n),
        "scaled_by_p_rand": float(div) if scale_by_p_rand is not None else None,
        "q_gross": q_gross_obj,
        "h_intro": h_intro_obj,
        "q_net": q_net_obj,
        "cp_saved_all": cp_saved_all,
        "cp_saved_on_blunders": cp_saved_bl,
    }


def _extract_cp_arrays(rows: Sequence[PlyMicroRecord]) -> tuple[np.ndarray, np.ndarray]:
    if not rows:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return (
        np.array([r.cp_loss_raw for r in rows], dtype=np.float64),
        np.array([r.cp_loss_played for r in rows], dtype=np.float64),
    )


def compute_rescue_micro_stats(
    records: Sequence[PlyMicroRecord],
    *,
    blunder_threshold_cp: float = 150.0,
    p_rand_m1: float = PHASE5_LOGGED_P_RAND_M1,
    p_rand_m2: float = PHASE5_LOGGED_P_RAND_M2,
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure exact live-game ``q_64``, ``q_16``, rescue asymmetry, & non-triggered drift."""
    contested = [r for r in records if r.is_contested]
    thr = float(blunder_threshold_cp)

    groups: dict[str, tuple[list[PlyMicroRecord], float | None]] = {
        "cb64_triggered_pooled": (
            [r for r in contested if r.arm in {"m1_cb64", "m3_cb64"} and r.cb_triggered],
            None,
        ),
        "cb64_triggered_m1": (
            [r for r in contested if r.arm == "m1_cb64" and r.cb_triggered],
            None,
        ),
        "cb64_triggered_m3": (
            [r for r in contested if r.arm == "m3_cb64" and r.cb_triggered],
            None,
        ),
        "cb16_triggered_m2": (
            [r for r in contested if r.arm == "m2_cb16" and r.cb_triggered],
            None,
        ),
        "always16_all": (
            [r for r in contested if r.arm == "m3_always16"],
            None,
        ),
        "always16_cb_triggered": (
            [r for r in contested if r.arm == "m3_always16" and r.cb_triggered],
            None,
        ),
        "always16_cb_nontriggered": (
            [r for r in contested if r.arm == "m3_always16" and not r.cb_triggered],
            None,
        ),
        "rand64_unbiased_all": (
            [r for r in contested if r.arm == "m1_rand64"],
            float(p_rand_m1),
        ),
        "rand64_unbiased_cb_triggered": (
            [r for r in contested if r.arm == "m1_rand64" and r.cb_triggered],
            float(p_rand_m1),
        ),
        "rand64_unbiased_cb_nontriggered": (
            [r for r in contested if r.arm == "m1_rand64" and not r.cb_triggered],
            float(p_rand_m1),
        ),
        "rand16_unbiased_all": (
            [r for r in contested if r.arm == "m2_rand16"],
            float(p_rand_m2),
        ),
    }

    arms_out: dict[str, Any] = {}
    for idx_g, (name, (sub_rows, p_scale)) in enumerate(groups.items()):
        cp_r, cp_p = _extract_cp_arrays(sub_rows)
        arms_out[name] = _rescue_block_from_pairs(
            cp_r,
            cp_p,
            blunder_threshold_cp=thr,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 100 * idx_g,
            scale_by_p_rand=p_scale,
        )

    # Direct Rescue Asymmetry & Comparison Tests (Fisher exact on direct 100%-searched sets)
    def _fisher_rescue_diff(g_a: dict[str, Any], g_b: dict[str, Any]) -> dict[str, Any]:
        ra, na = int(g_a["n_rescued"]), int(g_a["n_raw_blunders"])
        rb, nb = int(g_b["n_rescued"]), int(g_b["n_raw_blunders"])
        p_two = exact_fisher_two_sided(ra, max(0, na - ra), rb, max(0, nb - rb))
        qa = float(g_a["q_gross"]["rate"])
        qb = float(g_b["q_gross"]["rate"])
        p_one = float(p_two / 2.0) if qa >= qb else float(1.0 - p_two / 2.0)
        return {
            "q_gross_a": qa,
            "q_gross_b": qb,
            "diff_a_minus_b": float(qa - qb),
            "q_net_a": float(g_a["q_net"]["rate"]),
            "q_net_b": float(g_b["q_net"]["rate"]),
            "q_net_diff_a_minus_b": float(g_a["q_net"]["rate"] - g_b["q_net"]["rate"]),
            "n_blunders_a": na,
            "n_blunders_b": nb,
            "fisher_p_one": p_one,
            "fisher_p_two": p_two,
        }

    # Unbiased comparison of q_64(CB-64 triggered) vs q_64(Rand-64 all, 1/p_rand estimator)
    q64_cb = arms_out["cb64_triggered_pooled"]
    q64_rand = arms_out["rand64_unbiased_all"]
    q16_cb = arms_out["cb16_triggered_m2"]
    q16_a_tr = arms_out["always16_cb_triggered"]
    q16_a_nt = arms_out["always16_cb_nontriggered"]

    asymmetry_tests = {
        "always16_triggered_vs_nontriggered": _fisher_rescue_diff(q16_a_tr, q16_a_nt),
        "cb64_triggered_vs_cb16_triggered": _fisher_rescue_diff(q64_cb, q16_cb),
        "cb64_triggered_vs_always16_triggered": _fisher_rescue_diff(q64_cb, q16_a_tr),
        "cb64_triggered_vs_always16_all": _fisher_rescue_diff(q64_cb, arms_out["always16_all"]),
        "cb64_triggered_vs_rand64_unbiased": {
            "q_gross_cb64_trig": float(q64_cb["q_gross"]["rate"]),
            "q_gross_rand64_unbiased": float(q64_rand["q_gross"]["rate"]),
            "q_gross_diff": float(q64_cb["q_gross"]["rate"] - q64_rand["q_gross"]["rate"]),
            "q_net_cb64_trig": float(q64_cb["q_net"]["rate"]),
            "q_net_rand64_unbiased": float(q64_rand["q_net"]["rate"]),
            "q_net_diff": float(q64_cb["q_net"]["rate"] - q64_rand["q_net"]["rate"]),
        },
    }

    # Non-triggered positional drift on Always-16 (small non-blunder plies where CB-64 uses nodes=1!)
    a16_nt_nonbl = [
        r
        for r in contested
        if r.arm == "m3_always16" and (not r.cb_triggered) and r.cp_loss_raw < thr
    ]
    if a16_nt_nonbl:
        nt_raw = np.array([r.cp_loss_raw for r in a16_nt_nonbl], dtype=np.float64)
        nt_play = np.array([r.cp_loss_played for r in a16_nt_nonbl], dtype=np.float64)
        boot_nt = bootstrap_diff_ci(nt_raw, nt_play, n_boot=n_boot, seed=seed + 900, paired=True)
        perm_nt = paired_permutation_diff_pvalue(
            nt_play, nt_raw, n_permutations=n_perm, seed=seed + 901
        )
        nontrig_drift = {
            "n_plies": len(a16_nt_nonbl),
            "mean_cp_loss_raw": float(np.mean(nt_raw)),
            "mean_cp_loss_played_mcts16": float(np.mean(nt_play)),
            "mean_cp_saved_per_ply": float(boot_nt["diff"]),
            "ci95_low": float(boot_nt["ci_low"]),
            "ci95_high": float(boot_nt["ci_high"]),
            "p_one": float(perm_nt["p_one_sided_less"]),
            "p_two": float(perm_nt["p_two_sided"]),
        }
    else:
        nontrig_drift = {
            "n_plies": 0,
            "mean_cp_loss_raw": 0.0,
            "mean_cp_loss_played_mcts16": 0.0,
            "mean_cp_saved_per_ply": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "p_one": 1.0,
            "p_two": 1.0,
        }

    # Direct micro r* = q_16 / q_64 estimates (both gross and net!)
    q64_g = float(q64_cb["q_gross"]["rate"])
    q64_n = float(q64_cb["q_net"]["rate"])
    q16_all_g = float(arms_out["always16_all"]["q_gross"]["rate"])
    q16_all_n = float(arms_out["always16_all"]["q_net"]["rate"])
    q16_tr_g = float(q16_cb["q_gross"]["rate"])
    q16_tr_n = float(q16_cb["q_net"]["rate"])

    r_star_micro = {
        "r_star_gross_always16_over_cb64": float(q16_all_g / q64_g) if q64_g > 1e-9 else None,
        "r_star_net_always16_over_cb64": float(q16_all_n / q64_n) if q64_n > 1e-9 else None,
        "r_star_gross_cb16_over_cb64_matched_trig": (
            float(q16_tr_g / q64_g) if q64_g > 1e-9 else None
        ),
        "r_star_net_cb16_over_cb64_matched_trig": (
            float(q16_tr_n / q64_n) if q64_n > 1e-9 else None
        ),
    }

    return sanitize_for_json(
        {
            "blunder_threshold_cp": thr,
            "arms": arms_out,
            "asymmetry_tests": asymmetry_tests,
            "always16_nontriggered_positional_drift": nontrig_drift,
            "r_star_micro": r_star_micro,
        }
    )


def _prevalence_weighted_q_net(
    n_rescued: int,
    n_blunders: int,
    n_introduced: int,
    n_safe: int,
    b_pop: float,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    """Compute exact stratified case-control prevalence-weighted ``q_net`` + 95% CI.

    In a case-control sample (e.g., 300 blunders + 300 non-blunders), raw sample
    counts overweight blunders relative to the true live-game prevalence ``b_pop``.
    The exact population net blunder reduction is:
        ``q_net_pop = q_gross - h_intro * (1 - b_pop) / b_pop``.
    """
    if n_blunders <= 0 or b_pop <= 0.0 or b_pop >= 1.0:
        return {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    qg = n_rescued / float(n_blunders)
    hi = (n_introduced / float(n_safe)) if n_safe > 0 else 0.0
    odds = (1.0 - float(b_pop)) / float(b_pop)
    point = qg - hi * odds
    rng = np.random.default_rng(seed)
    qg_draws = rng.binomial(n_blunders, qg, size=n_boot) / float(n_blunders)
    if n_safe > 0:
        hi_draws = rng.binomial(n_safe, hi, size=n_boot) / float(n_safe)
    else:
        hi_draws = np.zeros(n_boot, dtype=np.float64)
    samples = qg_draws - hi_draws * odds
    lo, hi_ci = np.percentile(samples, [2.5, 97.5])
    return {"rate": float(point), "ci_low": float(lo), "ci_high": float(hi_ci)}


def compute_counterfactual_mcts_rescue(
    rows: Sequence[CounterfactualMCTSRow],
    *,
    blunder_threshold_cp: float = 150.0,
    population_blunder_rate: float | None = None,
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute direct counterfactual ``MCTS-N`` rescue ``q_gross``, ``h_intro``, and ``q_net``.

    When ``population_blunder_rate`` (``b_pop``) is provided for a case-control
    sample, also computes the exact prevalence-weighted net blunder reduction
    ``q_net_prevalence_weighted = q_gross - h_intro * (1 - b_pop) / b_pop`` with
    stratified 2K bootstrap 95% CI.
    """
    if not rows:
        return {
            "n_total_positions": 0,
            "overall": None,
            "cb_triggered": None,
            "cb_nontriggered": None,
        }

    thr = float(blunder_threshold_cp)
    subsets = {
        "overall": list(rows),
        "cb_triggered": [r for r in rows if r.cb_triggered],
        "cb_nontriggered": [r for r in rows if not r.cb_triggered],
    }
    out: dict[str, Any] = {
        "blunder_threshold_cp": thr,
        "n_total_positions": len(rows),
        "population_blunder_rate_used": (
            float(population_blunder_rate) if population_blunder_rate is not None else None
        ),
        "override_rate": float(np.mean([r.m_mcts_uci != r.m_raw_uci for r in rows])),
    }
    for i, (key, sub) in enumerate(subsets.items()):
        raw_arr = np.array([r.cp_loss_raw for r in sub], dtype=np.float64)
        mcts_arr = np.array([r.cp_loss_mcts for r in sub], dtype=np.float64)
        blk = _rescue_block_from_pairs(
            raw_arr,
            mcts_arr,
            blunder_threshold_cp=thr,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 50 * i,
        )
        if population_blunder_rate is not None:
            n_safe = int(blk["n_plies"]) - int(blk["n_raw_blunders"])
            blk["q_net_prevalence_weighted"] = _prevalence_weighted_q_net(
                int(blk["n_rescued"]),
                int(blk["n_raw_blunders"]),
                int(blk["n_introduced"]),
                n_safe,
                float(population_blunder_rate),
                n_boot=n_boot,
                seed=seed + 50 * i + 25,
            )
        out[key] = blk
    return sanitize_for_json(out)


# ---------------------------------------------------------------------------
# 5. Zero-Fit Out-of-Sample Competing-Risks Predictor & r*(q_low) Curve
# ---------------------------------------------------------------------------


def predict_zero_fit_competing_risks(
    *,
    b_per_ply: float,
    r_emp: float,
    q_16_all: float,
    q_16_trig: float,
    q_64_all: float,
    q_64_trig: float,
    p_rand_m1: float,
    p_rand_m2: float,
    plies_m1: float,
    plies_m2: float,
    plies_m3: float,
    observed_macro: Mapping[MatchId, Mapping[str, float]],
    q_4_all: float | None = None,
    q_low_grid: Sequence[float] | None = None,
    use_heterogeneous_rescue: bool = True,
) -> dict[str, Any]:
    """Zero-Fit out-of-sample competing-risks prediction (0 parameters fit to macro outcomes).

    Plugs purely micro-measured ``(b_per_ply, r_emp, q_16, q_64)`` directly into
    :func:`_competing_risks_match_outcome` to predict all 3 Phase 5 H2H matches
    (``M1``, ``M2``, ``M3``) plus prospective ``M4: CB-64 vs Always-MCTS-4``, and
    generates the exact critical recall curve ``r*(q_low) = q_low / q_64_trig``.
    """
    b = float(b_per_ply)
    r = float(np.clip(r_emp, 0.0, 1.0))
    q64_t = float(np.clip(q_64_trig, 1e-6, 1.0))
    q64_a = float(np.clip(q_64_all, 1e-6, 1.0)) if use_heterogeneous_rescue else q64_t
    q16_t = float(np.clip(q_16_trig, 0.0, 1.0))
    q16_a = float(np.clip(q_16_all, 0.0, 1.0)) if use_heterogeneous_rescue else q16_t

    match_specs: list[tuple[MatchId, float, float, float, float, float]] = [
        ("M1_CB64_vs_Rand64", r, q64_t, float(p_rand_m1), q64_a, float(plies_m1)),
        ("M2_CB16_vs_Rand16", r, q16_t, float(p_rand_m2), q16_a, float(plies_m2)),
        ("M3_CB64_vs_Always16", r, q64_t, 1.0, q16_a, float(plies_m3)),
    ]

    predictions: dict[str, Any] = {}
    score_errs: list[float] = []
    elo_errs: list[float] = []
    draw_errs: list[float] = []
    sign_matches = 0

    for mid, r1, q1, r2, q2, l_p in match_specs:
        pred = _competing_risks_match_outcome(
            r_arm1=r1,
            q_arm1=q1,
            r_arm2=r2,
            q_arm2=q2,
            plies_per_player=l_p,
            blunder_rate=b,
            use_discrete_survival=True,
        )
        obs = observed_macro[mid]
        obs_s = float(obs["score_rate_p1"])
        obs_e = float(obs["elo_delta_p1"])
        obs_d = float(obs["draw_rate"])
        s_err = float(pred["expected_score"] - obs_s)
        e_err = float(pred["elo_delta"] - obs_e)
        d_err = float(pred["p_draw"] - obs_d)
        score_errs.append(s_err)
        elo_errs.append(e_err)
        draw_errs.append(d_err)
        if (pred["expected_score"] - 0.5) * (obs_s - 0.5) > 0.0:
            sign_matches += 1
        predictions[mid] = {
            "observed_score": obs_s,
            "predicted_score": float(pred["expected_score"]),
            "score_residual": s_err,
            "observed_elo": obs_e,
            "predicted_elo": float(pred["elo_delta"]),
            "elo_residual": e_err,
            "observed_draw_rate": obs_d,
            "predicted_draw_rate": float(pred["p_draw"]),
            "draw_residual": d_err,
            "lambda_arm1": float(pred["lambda_arm1"]),
            "lambda_arm2": float(pred["lambda_arm2"]),
        }

    # Prospective M4: CB-64 vs Always-MCTS-4 prediction
    prospective_m4: dict[str, Any] | None = None
    if q_4_all is not None:
        q4_a = float(np.clip(q_4_all, 0.0, 1.0))
        pred_m4 = _competing_risks_match_outcome(
            r_arm1=r,
            q_arm1=q64_t,
            r_arm2=1.0,
            q_arm2=q4_a,
            plies_per_player=float(plies_m3),
            blunder_rate=b,
            use_discrete_survival=True,
        )
        r_star_m4 = float(q4_a / q64_t)
        prospective_m4 = {
            "match_id": "M4_CB64_vs_Always4_prospective",
            "q_4_all": q4_a,
            "q_64_trig": q64_t,
            "r_emp": r,
            "r_star_mcts4": r_star_m4,
            "cb64_exceeds_r_star": bool(r > r_star_m4),
            "predicted_score": float(pred_m4["expected_score"]),
            "predicted_elo": float(pred_m4["elo_delta"]),
            "predicted_draw_rate": float(pred_m4["p_draw"]),
            "lambda_cb64": float(pred_m4["lambda_arm1"]),
            "lambda_always4": float(pred_m4["lambda_arm2"]),
        }

    # Exact out-of-sample crossover curve r*(q_low) = q_low / q_64_trig
    grid = list(q_low_grid) if q_low_grid is not None else [round(0.05 * k, 2) for k in range(21)]
    r_star_curve: list[dict[str, float | bool]] = []
    for ql in grid:
        ql_f = float(np.clip(ql, 0.0, 1.0))
        pred_vs_low = _competing_risks_match_outcome(
            r_arm1=r,
            q_arm1=q64_t,
            r_arm2=1.0,
            q_arm2=ql_f,
            plies_per_player=float(plies_m3),
            blunder_rate=b,
            use_discrete_survival=True,
        )
        r_star_val = float(ql_f / q64_t)
        r_star_curve.append(
            {
                "q_low": ql_f,
                "r_star": r_star_val,
                "cb64_wins_at_r_emp": bool(r > r_star_val),
                "predicted_score_at_r_emp": float(pred_vs_low["expected_score"]),
                "predicted_elo_at_r_emp": float(pred_vs_low["elo_delta"]),
            }
        )

    score_rmse = float(math.sqrt(float(np.mean(np.square(score_errs)))))
    score_mae = float(np.mean(np.abs(score_errs)))
    elo_rmse = float(math.sqrt(float(np.mean(np.square(elo_errs)))))
    elo_mae = float(np.mean(np.abs(elo_errs)))
    draw_rmse = float(math.sqrt(float(np.mean(np.square(draw_errs)))))

    return sanitize_for_json(
        {
            "n_fitted_macro_parameters": 0,
            "use_heterogeneous_rescue": bool(use_heterogeneous_rescue),
            "micro_inputs": {
                "b_per_ply": b,
                "r_emp": r,
                "q_16_all": q16_a,
                "q_16_trig": q16_t,
                "q_64_all": q64_a,
                "q_64_trig": q64_t,
                "r_star_always16": float(q16_a / q64_t),
                "p_rand_m1": float(p_rand_m1),
                "p_rand_m2": float(p_rand_m2),
                "plies_m1": float(plies_m1),
                "plies_m2": float(plies_m2),
                "plies_m3": float(plies_m3),
            },
            "phase5_triad_predictions": predictions,
            "aggregate_fit_metrics": {
                "sign_agreement_count": sign_matches,
                "sign_agreement_total": 3,
                "score_rmse": score_rmse,
                "score_mae": score_mae,
                "elo_rmse": elo_rmse,
                "elo_mae": elo_mae,
                "draw_rmse": draw_rmse,
            },
            "prospective_m4_cb64_vs_always4": prospective_m4,
            "r_star_curve": r_star_curve,
        }
    )


# ---------------------------------------------------------------------------
# 6. Depth Sensitivity Spot Audit (d=10 vs d=12)
# ---------------------------------------------------------------------------


def _cohens_kappa_binary(a: np.ndarray, b: np.ndarray) -> float:
    """Compute binary Cohen's kappa between two boolean arrays."""
    n = int(a.size)
    if n == 0:
        return 0.0
    p_obs = float(np.mean(a == b))
    p_a1 = float(np.mean(a))
    p_b1 = float(np.mean(b))
    p_exp = p_a1 * p_b1 + (1.0 - p_a1) * (1.0 - p_b1)
    if abs(1.0 - p_exp) < 1e-12:
        return 1.0 if abs(p_obs - 1.0) < 1e-12 else 0.0
    return float((p_obs - p_exp) / (1.0 - p_exp))


def compute_depth_sensitivity_agreement(
    rows: Sequence[DepthSensitivityRow],
    *,
    blunder_threshold_cp: float = 150.0,
) -> dict[str, Any]:
    """Quantify Stockfish ``d=10`` vs ``d=12`` agreement on blunder & rescue labels."""
    n = len(rows)
    if n == 0:
        return {"n_positions": 0}
    thr = float(blunder_threshold_cp)
    raw10 = np.array([r.cp_loss_raw_d10 for r in rows], dtype=np.float64)
    raw12 = np.array([r.cp_loss_raw_d12 for r in rows], dtype=np.float64)
    play10 = np.array([r.cp_loss_played_d10 for r in rows], dtype=np.float64)
    play12 = np.array([r.cp_loss_played_d12 for r in rows], dtype=np.float64)

    bl10 = raw10 >= thr
    bl12 = raw12 >= thr
    bl_agree = float(np.mean(bl10 == bl12))
    bl_kappa = _cohens_kappa_binary(bl10, bl12)

    both_bl = bl10 & bl12
    n_both_bl = int(np.sum(both_bl))
    if n_both_bl > 0:
        resc10 = play10[both_bl] < thr
        resc12 = play12[both_bl] < thr
        resc_agree = float(np.mean(resc10 == resc12))
        resc_kappa = _cohens_kappa_binary(resc10, resc12)
    else:
        resc_agree = 1.0
        resc_kappa = 0.0

    sp_raw, sp_p = spearman_rank_correlation(raw10, raw12)
    mae_raw = float(np.mean(np.abs(raw12 - raw10)))
    median_abs_diff = float(np.median(np.abs(raw12 - raw10)))

    return sanitize_for_json(
        {
            "blunder_threshold_cp": thr,
            "n_positions": n,
            "blunder_label_agreement": bl_agree,
            "blunder_cohens_kappa": bl_kappa,
            "d10_blunder_count": int(np.sum(bl10)),
            "d12_blunder_count": int(np.sum(bl12)),
            "both_blunder_count": n_both_bl,
            "rescue_label_agreement_on_shared_blunders": resc_agree,
            "rescue_cohens_kappa": resc_kappa,
            "spearman_r_cp_loss_raw": float(sp_raw),
            "spearman_p_cp_loss_raw": float(sp_p),
            "mae_cp_loss_raw": mae_raw,
            "median_abs_diff_cp_loss_raw": median_abs_diff,
        }
    )


# ---------------------------------------------------------------------------
# 7. Master INTERP #21 Orchestrator + Holm-Bonferroni Pre-Registered Suite
# ---------------------------------------------------------------------------


def run_interp21_microaudit(
    all_games_by_match: Mapping[MatchId, Sequence[ParsedCBGame]],
    subset_games_by_match: Mapping[MatchId, Sequence[ParsedCBGame]],
    loop1m_map: Mapping[str, Loop1MInferenceRow],
    eval_white_by_fen4: Mapping[str, float],
    *,
    mcts4_rows: Sequence[CounterfactualMCTSRow] | None = None,
    depth12_rows: Sequence[DepthSensitivityRow] | None = None,
    tau_30: float = TAU_30_PREREG,
    contested_cap_cp: float = CONTESTED_EVAL_CAP_CP,
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the complete INTERP #21 Move-Level Circuit-Breaker PGN Micro-Audit."""
    subset_rep = verify_subset_macro_representativeness(all_games_by_match, subset_games_by_match)
    records, fidelity_audit = build_ply_micro_records(
        subset_games_by_match,
        loop1m_map,
        eval_white_by_fen4,
        tau_30=tau_30,
        contested_cap_cp=contested_cap_cp,
    )

    monitor_by_thr: dict[str, Any] = {}
    rescue_by_thr: dict[str, Any] = {}
    mcts4_by_thr: dict[str, Any] = {}
    depth12_by_thr: dict[str, Any] = {}

    for idx_t, thr in enumerate(PRIMARY_BLUNDER_THRESHOLDS_CP):
        t_key = f"cp_{int(thr)}"
        monitor_by_thr[t_key] = compute_monitor_micro_stats(
            records,
            blunder_threshold_cp=thr,
            n_boot=n_boot,
            seed=seed + 1000 * idx_t,
        )
        rescue_by_thr[t_key] = compute_rescue_micro_stats(
            records,
            blunder_threshold_cp=thr,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 1000 * idx_t + 500,
        )
        if mcts4_rows:
            b_pop_thr = float(monitor_by_thr[t_key]["b_raw_contested"]["rate"])
            mcts4_by_thr[t_key] = compute_counterfactual_mcts_rescue(
                mcts4_rows,
                blunder_threshold_cp=thr,
                population_blunder_rate=b_pop_thr,
                n_boot=n_boot,
                n_perm=n_perm,
                seed=seed + 1000 * idx_t + 800,
            )
        if depth12_rows:
            depth12_by_thr[t_key] = compute_depth_sensitivity_agreement(
                depth12_rows,
                blunder_threshold_cp=thr,
            )

    # Full 200-opening observed macro summary (and K-opening subset summary)
    obs_full: dict[MatchId, dict[str, float]] = {
        mid: {
            "score_rate_p1": float(subset_rep[mid]["full_200op"]["score_rate_p1"]),
            "elo_delta_p1": float(subset_rep[mid]["full_200op"]["elo_delta_p1"]),
            "draw_rate": float(subset_rep[mid]["full_200op"]["draw_rate"]),
            "plies_per_player": float(subset_rep[mid]["full_200op"]["mean_plies_per_player"]),
        }
        for mid in ("M1_CB64_vs_Rand64", "M2_CB16_vs_Rand16", "M3_CB64_vs_Always16")
    }
    obs_sub: dict[MatchId, dict[str, float]] = {
        mid: {
            "score_rate_p1": float(subset_rep[mid]["audited_subset"]["score_rate_p1"]),
            "elo_delta_p1": float(subset_rep[mid]["audited_subset"]["elo_delta_p1"]),
            "draw_rate": float(subset_rep[mid]["audited_subset"]["draw_rate"]),
            "plies_per_player": float(subset_rep[mid]["audited_subset"]["mean_plies_per_player"]),
        }
        for mid in ("M1_CB64_vs_Rand64", "M2_CB16_vs_Rand16", "M3_CB64_vs_Always16")
    }

    # Zero-fit out-of-sample predictions across thresholds & rescue definitions (net vs gross)
    zero_fit_models: dict[str, Any] = {}
    for thr_key in ("cp_150", "cp_200", "cp_300"):
        mon = monitor_by_thr[thr_key]
        resc = rescue_by_thr[thr_key]
        b_ply = float(mon["b_raw_contested_per_total_ply"]["rate"])
        if b_ply <= 0.0 or b_ply >= 1.0:
            continue
        r_emp_val = float(mon["r_emp"]["rate"])
        for q_kind in ("q_net", "q_gross"):
            q64_t = float(resc["arms"]["cb64_triggered_pooled"][q_kind]["rate"])
            q64_a = float(resc["arms"]["rand64_unbiased_all"][q_kind]["rate"])
            q16_t = float(resc["arms"]["cb16_triggered_m2"][q_kind]["rate"])
            q16_a = float(resc["arms"]["always16_all"][q_kind]["rate"])
            q4_a: float | None = None
            if thr_key in mcts4_by_thr and mcts4_by_thr[thr_key].get("overall") is not None:
                m4_ov_blk = mcts4_by_thr[thr_key]["overall"]
                if q_kind == "q_net" and "q_net_prevalence_weighted" in m4_ov_blk:
                    q4_a = float(m4_ov_blk["q_net_prevalence_weighted"]["rate"])
                else:
                    q4_a = float(m4_ov_blk[q_kind]["rate"])

            for target_label, obs_target in (
                ("vs_full_200op", obs_full),
                ("vs_audited_subset", obs_sub),
            ):
                model_key = f"{thr_key}_{q_kind}_{target_label}"
                zero_fit_models[model_key] = predict_zero_fit_competing_risks(
                    b_per_ply=b_ply,
                    r_emp=r_emp_val,
                    q_16_all=q16_a,
                    q_16_trig=q16_t,
                    q_64_all=q64_a if q64_a > 0.0 else q64_t,
                    q_64_trig=max(q64_t, 1e-6),
                    p_rand_m1=PHASE5_LOGGED_P_RAND_M1,
                    p_rand_m2=PHASE5_LOGGED_P_RAND_M2,
                    plies_m1=obs_target["M1_CB64_vs_Rand64"]["plies_per_player"],
                    plies_m2=obs_target["M2_CB16_vs_Rand16"]["plies_per_player"],
                    plies_m3=obs_target["M3_CB64_vs_Always16"]["plies_per_player"],
                    observed_macro=obs_target,
                    q_4_all=q4_a,
                    use_heterogeneous_rescue=True,
                )

    # Phase 10 INTERP #13A fitted comparator (for side-by-side G4 resolution audit)
    phase10_fitted = calibrate_analytical_recall_model()

    # Pre-registered contrast suite with Holm-Bonferroni correction
    m150 = monitor_by_thr["cp_150"]
    m200 = monitor_by_thr["cp_200"]
    r150 = rescue_by_thr["cp_150"]

    contrasts: dict[str, dict[str, Any]] = {
        "C1_monitor_blunder_enrichment_150cp": {
            "description": "Live-game raw blunder rate (>=150 cp) higher on CB-triggered vs non-triggered contested plies",
            "effect": float(
                m150["blunder_rate_when_triggered"]["rate"]
                - m150["blunder_rate_when_nontriggered"]["rate"]
            ),
            "lift": float(m150["lift_trig_over_nontrig"]["ratio"]),
            "lift_ci95": [
                m150["lift_trig_over_nontrig"]["ci_low"],
                m150["lift_trig_over_nontrig"]["ci_high"],
            ],
            "p_one": float(m150["fisher_p_one"]),
            "p_two": float(m150["fisher_p_two"]),
        },
        "C2_monitor_blunder_enrichment_200cp": {
            "description": "Live-game raw blunder rate (>=200 cp) higher on CB-triggered vs non-triggered contested plies",
            "effect": float(
                m200["blunder_rate_when_triggered"]["rate"]
                - m200["blunder_rate_when_nontriggered"]["rate"]
            ),
            "lift": float(m200["lift_trig_over_nontrig"]["ratio"]),
            "lift_ci95": [
                m200["lift_trig_over_nontrig"]["ci_low"],
                m200["lift_trig_over_nontrig"]["ci_high"],
            ],
            "p_one": float(m200["fisher_p_one"]),
            "p_two": float(m200["fisher_p_two"]),
        },
        "C3_mcts64_rescue_cp_saved_150cp": {
            "description": "Paired CP saved by MCTS-64 on CB-64 triggered raw blunders (>=150 cp)",
            "effect": float(r150["arms"]["cb64_triggered_pooled"]["cp_saved_on_blunders"]["diff"]),
            "ci95": [
                r150["arms"]["cb64_triggered_pooled"]["cp_saved_on_blunders"]["ci_low"],
                r150["arms"]["cb64_triggered_pooled"]["cp_saved_on_blunders"]["ci_high"],
            ],
            "p_one": float(r150["arms"]["cb64_triggered_pooled"]["cp_saved_on_blunders"]["p_one"]),
            "p_two": float(r150["arms"]["cb64_triggered_pooled"]["cp_saved_on_blunders"]["p_two"]),
        },
        "C4_mcts16_rescue_cp_saved_150cp": {
            "description": "Paired CP saved by MCTS-16 on Always-16 raw blunders (>=150 cp)",
            "effect": float(r150["arms"]["always16_all"]["cp_saved_on_blunders"]["diff"]),
            "ci95": [
                r150["arms"]["always16_all"]["cp_saved_on_blunders"]["ci_low"],
                r150["arms"]["always16_all"]["cp_saved_on_blunders"]["ci_high"],
            ],
            "p_one": float(r150["arms"]["always16_all"]["cp_saved_on_blunders"]["p_one"]),
            "p_two": float(r150["arms"]["always16_all"]["cp_saved_on_blunders"]["p_two"]),
        },
        "C5_q64_vs_q16_on_cb_triggered_150cp": {
            "description": "Gross rescue rate gap q_64(CB-64 trig) - q_16(CB-16 trig) on >=150 cp blunders",
            "effect": float(
                r150["asymmetry_tests"]["cb64_triggered_vs_cb16_triggered"]["diff_a_minus_b"]
            ),
            "p_one": float(
                r150["asymmetry_tests"]["cb64_triggered_vs_cb16_triggered"]["fisher_p_one"]
            ),
            "p_two": float(
                r150["asymmetry_tests"]["cb64_triggered_vs_cb16_triggered"]["fisher_p_two"]
            ),
        },
        "C6_q16_triggered_vs_nontriggered_always16_150cp": {
            "description": "Rescue asymmetry q_16(CB-trig) - q_16(non-trig) on Always-16 >=150 cp blunders",
            "effect": float(
                r150["asymmetry_tests"]["always16_triggered_vs_nontriggered"]["diff_a_minus_b"]
            ),
            "p_one": float(
                r150["asymmetry_tests"]["always16_triggered_vs_nontriggered"]["fisher_p_one"]
            ),
            "p_two": float(
                r150["asymmetry_tests"]["always16_triggered_vs_nontriggered"]["fisher_p_two"]
            ),
        },
        "C7_always16_nontriggered_positional_drift": {
            "description": "Paired CP saved by Always-16 on non-triggered non-blunder plies (<150 cp)",
            "effect": float(
                r150["always16_nontriggered_positional_drift"]["mean_cp_saved_per_ply"]
            ),
            "ci95": [
                r150["always16_nontriggered_positional_drift"]["ci95_low"],
                r150["always16_nontriggered_positional_drift"]["ci95_high"],
            ],
            "p_one": float(r150["always16_nontriggered_positional_drift"]["p_one"]),
            "p_two": float(r150["always16_nontriggered_positional_drift"]["p_two"]),
        },
    }

    if "cp_150" in mcts4_by_thr and mcts4_by_thr["cp_150"].get("overall") is not None:
        m4_ov = mcts4_by_thr["cp_150"]["overall"]
        contrasts["C8_mcts4_rescue_cp_saved_150cp"] = {
            "description": "Paired CP saved by counterfactual MCTS-4 on sampled live raw blunders (>=150 cp)",
            "effect": float(m4_ov["cp_saved_on_blunders"]["diff"]),
            "ci95": [
                m4_ov["cp_saved_on_blunders"]["ci_low"],
                m4_ov["cp_saved_on_blunders"]["ci_high"],
            ],
            "p_one": float(m4_ov["cp_saved_on_blunders"]["p_one"]),
            "p_two": float(m4_ov["cp_saved_on_blunders"]["p_two"]),
        }
        q64_c = r150["arms"]["cb64_triggered_pooled"]
        r64, n64 = int(q64_c["n_rescued"]), int(q64_c["n_raw_blunders"])
        r4, n4 = int(m4_ov["n_rescued"]), int(m4_ov["n_raw_blunders"])
        p_two_64_4 = exact_fisher_two_sided(r64, max(0, n64 - r64), r4, max(0, n4 - r4))
        q64_r = float(q64_c["q_gross"]["rate"])
        q4_r = float(m4_ov["q_gross"]["rate"])
        p_one_64_4 = float(p_two_64_4 / 2.0) if q64_r >= q4_r else float(1.0 - p_two_64_4 / 2.0)
        contrasts["C9_q64_cb_vs_q4_counterfactual_150cp"] = {
            "description": "Gross rescue rate gap q_64(CB-64 trig) - q_4(counterfactual) on >=150 cp blunders",
            "effect": float(q64_r - q4_r),
            "p_one": p_one_64_4,
            "p_two": p_two_64_4,
        }

    p_two_map = {k: float(v["p_two"]) for k, v in contrasts.items()}
    p_one_map = {k: float(v["p_one"]) for k, v in contrasts.items()}
    holm_two = holm_bonferroni_adjust(p_two_map)
    holm_one = holm_bonferroni_adjust(p_one_map)
    for k, entry in contrasts.items():
        entry["p_one_holm"] = float(holm_one[k])
        entry["p_two_holm"] = float(holm_two[k])
        entry["significant_holm_two_005"] = bool(holm_two[k] < 0.05)

    return sanitize_for_json(
        {
            "experiment": "INTERP_21_cb_pgn_microaudit",
            "gap_closed": "G4_zero_dof_competing_risks_micro_validation",
            "tau_30_prereg": float(tau_30),
            "contested_eval_cap_cp": float(contested_cap_cp),
            "subset_representativeness": subset_rep,
            "phase5_fidelity_audit": fidelity_audit,
            "monitor_micro_stats": monitor_by_thr,
            "rescue_micro_stats": rescue_by_thr,
            "mcts4_counterfactual": mcts4_by_thr,
            "depth_sensitivity_d10_vs_d12": depth12_by_thr,
            "zero_fit_competing_risks": zero_fit_models,
            "phase10_interp13a_fitted_comparator": phase10_fitted,
            "preregistered_contrasts_holm": contrasts,
        }
    )
