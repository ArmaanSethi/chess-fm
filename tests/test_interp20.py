"""Unit tests for INTERP #20: Forensic PGN Non-Transitivity & Blunder-Anatomy Autopsy."""

from __future__ import annotations

import io
import math
from pathlib import Path

import chess
import pytest

from chessfm.data_generation.phase_sampler import classify_game_phase
from chessfm.interp.interp20 import (
    CP_CLIP,
    ParsedGame,
    aggregate_pool_trajectories,
    analyze_game_trajectory,
    board_piece_counts,
    bootstrap_diff_ci,
    bootstrap_proportion_ci,
    bradley_terry_anchor_elo,
    canonical_fen4,
    classify_board_phase,
    classify_strict_fide_termination,
    collect_unique_nonterminal_fens,
    compute_anchor_level_comparison,
    compute_bimodal_sweep_dissection,
    compute_h2h_opening_subset_comparison,
    compute_loo_sf_ladder_sensitivity,
    compute_pentanomial,
    compute_structural_anatomy,
    exact_binomial_two_sided,
    exact_fisher_two_sided,
    material_balance_cp,
    parse_anchor_elo,
    parse_pair_index,
    parse_pgn_files,
    parse_pgn_stream,
    permutation_diff_pvalue,
    run_interp20_forensic_analysis,
    score_from_result,
    verify_no_forbidden_paths,
    wald_discrepancy_test,
)

# ---------------------------------------------------------------------------
# Synthetic PGN builders
# ---------------------------------------------------------------------------

_FOOLS_MATE_MOVES = "1. f3 e5 2. g4 Qh4# 0-1"
_SCHOLARS_MATE_MOVES = "1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0"
_THREEFOLD_DRAW_MOVES = "1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8 1/2-1/2"
# Endgame starting FEN (R+K vs K) where White delivers quick mate or stalemates.
_ENDGAME_MATE_FEN = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 40"
_ENDGAME_MATE_MOVES = "40. Ra8# 1-0"
_STALEMATE_FEN = "7k/8/5K2/6Q1/8/8/8/8 w - - 0 50"
_STALEMATE_MOVES = "50. Qg6 1/2-1/2"
_INSUFFICIENT_TRUE_FEN = "7k/8/8/8/8/6K1/6n1/7N w - - 0 60"
_INSUFFICIENT_TRUE_MOVES = "60. Kxg2 1/2-1/2"


def _make_pgn(
    *,
    white: str,
    black: str,
    result: str,
    moves: str,
    fen: str | None = None,
    pair_index: int | None = 0,
    round_str: str = "1.1",
) -> str:
    lines = [
        '[Event "Test Event"]',
        f'[Round "{round_str}"]',
        f'[White "{white}"]',
        f'[Black "{black}"]',
        f'[Result "{result}"]',
    ]
    if pair_index is not None:
        lines.append(f'[PairIndex "{pair_index}"]')
    if fen is not None:
        lines.append('[SetUp "1"]')
        lines.append(f'[FEN "{fen}"]')
    return "\n".join(lines) + "\n\n" + moves + "\n\n"


def _make_long_game_moves(plies: int = 24) -> str:
    """Legal reversible knight dance lasting ``plies`` half-moves (avoiding 3-fold)."""
    # Use a mix of pawn advances and knight moves to reach >= 24 plies without threefold.
    board = chess.Board()
    san_list: list[str] = []
    uci_seq = [
        "e2e4",
        "e7e5",
        "g1f3",
        "b8c6",
        "f1b5",
        "a7a6",
        "b5a4",
        "g8f6",
        "e1g1",
        "f8e7",
        "f1e1",
        "b7b5",
        "a4b3",
        "d7d6",
        "c2c3",
        "e8g8",
        "h2h3",
        "c6a5",
        "b3c2",
        "c7c5",
        "d2d4",
        "d8c7",
        "b1d2",
        "c5d4",
        "c3d4",
        "a5c6",
    ]
    for uci in uci_seq[:plies]:
        mv = chess.Move.from_uci(uci)
        san_list.append(board.san(mv))
        board.push(mv)
    # Format with move numbers
    out = []
    for i in range(0, len(san_list), 2):
        mnum = i // 2 + 1
        if i + 1 < len(san_list):
            out.append(f"{mnum}. {san_list[i]} {san_list[i + 1]}")
        else:
            out.append(f"{mnum}. {san_list[i]}")
    return " ".join(out) + " 1/2-1/2"


# ---------------------------------------------------------------------------
# 1. Low-level chess & FEN helper tests
# ---------------------------------------------------------------------------


def test_canonical_fen4_and_validation() -> None:
    fen = chess.STARTING_FEN
    assert canonical_fen4(fen) == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"
    with pytest.raises(ValueError, match="at least 4 fields"):
        canonical_fen4("invalid fen")


def test_classify_board_phase_matches_phase_sampler() -> None:
    fens = [
        chess.STARTING_FEN,
        "rnb2rk1/pp2pp1p/2p2npb/8/4P3/3N1P2/PPPN2PP/R1BK1B1R b - - 2 9",
        "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2NBPN2/PPP2PPP/R1BQ1RK1 w - - 0 12",
        _ENDGAME_MATE_FEN,
        "4k3/8/8/8/8/8/4P3/4K3 w - - 0 45",
        "r4rk1/pp3ppp/8/8/8/8/PP3PPP/R4RK1 w - - 0 25",
    ]
    for fen in fens:
        b = chess.Board(fen)
        assert classify_board_phase(b) == classify_game_phase(fen)


def test_piece_counts_and_material_balance() -> None:
    board = chess.Board()
    assert board_piece_counts(board) == (16, 32)
    assert material_balance_cp(board, chess.WHITE) == 0
    assert material_balance_cp(board, chess.BLACK) == 0

    # White up a rook (+500 cp)
    b2 = chess.Board(_ENDGAME_MATE_FEN)
    assert material_balance_cp(b2, chess.WHITE) == 500
    assert material_balance_cp(b2, chess.BLACK) == -500


def test_strict_fide_terminations() -> None:
    # Checkmate
    b_mate = chess.Board(_ENDGAME_MATE_FEN)
    b_mate.push_san("Ra8#")
    assert classify_strict_fide_termination(b_mate, 1) == "checkmate"

    # Stalemate
    b_stale = chess.Board(_STALEMATE_FEN)
    b_stale.push_san("Qg6")
    assert classify_strict_fide_termination(b_stale, 1) == "stalemate"

    # Insufficient material (K+N vs K)
    b_insuff = chess.Board(_INSUFFICIENT_TRUE_FEN)
    b_insuff.push_san("Kxg2")
    assert classify_strict_fide_termination(b_insuff, 1) == "insufficient_material"

    # Fifty-move rule
    b_50 = chess.Board("4k3/8/8/8/8/8/4R3/4K3 w - - 100 80")
    assert classify_strict_fide_termination(b_50, 120) == "fifty_move_rule"

    # Threefold repetition
    b_rep = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"):
        b_rep.push_uci(uci)
    assert classify_strict_fide_termination(b_rep, 8) == "threefold_repetition_actual"

    # Max plies cap & non-terminal
    b_open = chess.Board()
    assert classify_strict_fide_termination(b_open, 400, max_plies=400) == "max_plies_cap"
    assert classify_strict_fide_termination(b_open, 10, max_plies=400) == "other"


def test_header_parsers_and_scores() -> None:
    assert parse_anchor_elo("Stockfish 17.1 (Elo 2400)") == 2400
    assert parse_anchor_elo("sf_elo_2800/stockfish_match.pgn") == 2800
    assert parse_anchor_elo("ChessFM-v2-loop_50m-R8-N64") is None

    assert parse_pair_index({"PairIndex": "7", "Round": "1.1"}) == 7
    assert parse_pair_index({"Round": "4.2"}) == 3
    assert parse_pair_index({"Round": "?"}) is None

    assert score_from_result("1-0", "white") == 1.0
    assert score_from_result("1-0", "black") == 0.0
    assert score_from_result("0-1", "white") == 0.0
    assert score_from_result("0-1", "black") == 1.0
    assert score_from_result("1/2-1/2", "white") == 0.5
    with pytest.raises(ValueError, match="Unsupported PGN result"):
        score_from_result("*", "white")


# ---------------------------------------------------------------------------
# 2. Statistical primitive tests
# ---------------------------------------------------------------------------


def test_exact_fisher_and_binomial() -> None:
    # Identical rows -> p = 1.0
    assert exact_fisher_two_sided(10, 10, 10, 10) == pytest.approx(1.0)
    # 20-0 vs 13-7 (SF 2400 win-rate style): strongly significant
    p_sig = exact_fisher_two_sided(20, 0, 13, 7)
    assert 0.0 < p_sig < 0.01
    # Degenerate zero-total row/col -> 1.0
    assert exact_fisher_two_sided(0, 0, 5, 5) == 1.0
    with pytest.raises(ValueError, match="non-negative"):
        exact_fisher_two_sided(-1, 2, 3, 4)

    assert exact_binomial_two_sided(5, 10, 0.5) == pytest.approx(1.0)
    assert exact_binomial_two_sided(0, 0, 0.5) == 1.0
    assert exact_binomial_two_sided(10, 10, 0.5) == pytest.approx(2.0 / 1024.0)
    with pytest.raises(ValueError, match="Invalid binomial"):
        exact_binomial_two_sided(11, 10)
    with pytest.raises(ValueError, match="p0 must be"):
        exact_binomial_two_sided(1, 2, 1.5)


def test_bootstrap_permutation_bt_and_wald() -> None:
    x = [1.0, 1.0, 1.0, 0.8, 0.9, 1.0]
    y = [0.1, 0.2, 0.0, 0.1, 0.0, 0.2]
    b_unp = bootstrap_diff_ci(x, y, n_boot=500, seed=7, paired=False)
    b_pair = bootstrap_diff_ci(x, y, n_boot=500, seed=7, paired=True)
    assert b_unp["diff"] > 0.7 and b_unp["ci_low"] > 0.5
    assert b_pair["diff"] == pytest.approx(b_unp["diff"])
    assert bootstrap_diff_ci([], y)["diff"] == 0.0
    with pytest.raises(ValueError, match="equal lengths"):
        bootstrap_diff_ci([1.0, 2.0], [1.0], paired=True)

    bp = bootstrap_proportion_ci(16, 20, n_boot=500, seed=7)
    assert bp["rate"] == pytest.approx(0.8)
    assert bp["ci_low"] < 0.8 < bp["ci_high"]
    assert bootstrap_proportion_ci(0, 0)["rate"] == 0.0

    # Small paired N uses exact sign-flip enumeration (2^6 = 64 -> p = 2/64 = 0.03125)
    assert permutation_diff_pvalue(x, y, paired=True) == pytest.approx(2.0 / 64.0)
    # Larger paired N uses Monte Carlo
    assert permutation_diff_pvalue(x * 3, y * 3, n_perm=500, seed=7, paired=True) < 0.01
    # Unpaired permutation
    assert permutation_diff_pvalue(x, y, n_perm=500, seed=7, paired=False) < 0.01
    # Identical arrays -> p = 1.0
    assert permutation_diff_pvalue([1.0, 2.0], [1.0, 2.0], paired=True) == 1.0
    assert permutation_diff_pvalue([], [1.0]) == 1.0
    with pytest.raises(ValueError, match="equal lengths"):
        permutation_diff_pvalue([1.0, 2.0], [1.0], paired=True)

    # Bradley-Terry MLE sanity check against Phase 15 sealed PLN-R12 MCTS-64 (2681.83)
    pln_bt = bradley_terry_anchor_elo(
        {2400: (20.0, 20), 2600: (12.0, 20), 2800: (3.5, 20), 3000: (3.0, 20)}
    )
    assert pln_bt == pytest.approx(2681.83, abs=0.2)
    # Boundary 100% score regularizes cleanly without inf/NaN
    perfect_bt = bradley_terry_anchor_elo({2400: (20.0, 20)})
    assert math.isfinite(perfect_bt) and perfect_bt > 2800.0
    with pytest.raises(ValueError, match="at least one anchor"):
        bradley_terry_anchor_elo({})

    # Wald discrepancy test
    w = wald_discrepancy_test(73.36, 50.94, -4.14, 38.92)
    assert w["discrepancy_elo"] == pytest.approx(-77.5)
    assert w["se_combined"] == pytest.approx(math.hypot(50.94, 38.92))
    assert 0.1 < w["p_two"] < 0.3
    assert wald_discrepancy_test(10.0, 0.0, 20.0, 0.0)["p_two"] == 1.0


# ---------------------------------------------------------------------------
# 3. PGN parsing, structural anatomy, and trajectory autopsy tests
# ---------------------------------------------------------------------------


def test_parse_pgn_stream_and_files(tmp_path: Path) -> None:
    pgn_text = _make_pgn(
        white="ChessFM-v2-loop_50m_pln-R12-N64",
        black="ChessFM-v2-loop_50m-R8-N64",
        result="1-0",
        moves=_SCHOLARS_MATE_MOVES,
        pair_index=0,
        round_str="1.1",
    ) + _make_pgn(
        white="ChessFM-v2-loop_50m-R8-N64",
        black="ChessFM-v2-loop_50m_pln-R12-N64",
        result="1/2-1/2",
        moves=_make_long_game_moves(24),
        pair_index=0,
        round_str="1.2",
    )
    pgn_file = tmp_path / "test_match.pgn"
    pgn_file.write_text(pgn_text, encoding="utf-8")

    games = parse_pgn_files([pgn_file], pool_id="h2h_test", focus_player_matcher="loop_50m_pln")
    assert len(games) == 2
    assert games[0].focus_color == "white"
    assert games[0].focus_score == 1.0
    assert games[0].termination == "checkmate"
    assert games[0].terminal_eval_white == CP_CLIP
    assert games[0].material_at_plies[20] is None

    assert games[1].focus_color == "black"
    assert games[1].focus_score == 0.5
    assert games[1].plies == 24
    assert games[1].material_at_plies[20] == 0  # equal material at ply 20

    # Ambiguous matcher fails fast
    with pytest.raises(ValueError, match="Ambiguous focus player"):
        parse_pgn_stream(
            io.StringIO(pgn_text),
            pool_id="bad",
            focus_player_matcher="ChessFM-v2",
        )


def test_analyze_game_trajectory_first_blunder_and_conversion() -> None:
    # Scholar's mate: 1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6?? 4. Qxf7#
    pgn_text = _make_pgn(
        white="ChessFM-v2-loop_50m_pln-R12-N64",
        black="ChessFM-v2-loop_50m-R8-N64",
        result="1-0",
        moves=_SCHOLARS_MATE_MOVES,
        pair_index=0,
    )
    game = parse_pgn_stream(
        io.StringIO(pgn_text), pool_id="h2h_test", focus_player_matcher="loop_50m_pln"
    )[0]

    # Craft deterministic white-POV evaluations along the 8 board states (7 plies + start):
    # ply 0..5 near 0 cp; after 3... Nf6?? (state 6) White is +900 cp; state 7 is checkmate (+1000).
    evals = {
        game.fen4_trajectory[0]: 20.0,
        game.fen4_trajectory[1]: 20.0,
        game.fen4_trajectory[2]: 15.0,
        game.fen4_trajectory[3]: 0.0,
        game.fen4_trajectory[4]: 10.0,
        game.fen4_trajectory[5]: 10.0,
        game.fen4_trajectory[6]: 900.0,
    }
    traj = analyze_game_trajectory(game, evals)
    assert traj["missing_fens"] == 0
    assert traj["focus_reached_200"] is True
    assert traj["focus_reached_300"] is True
    assert traj["opponent_reached_200"] is False

    # Opponent (Black) made the first contested & decisive blunder on ply 6 (3... Nf6??)
    fb150 = traj["first_decisive_blunder_150"]
    assert fb150 is not None
    assert fb150["actor"] == "opponent"
    assert fb150["ply"] == 6
    assert fb150["cp_loss"] == pytest.approx(890.0)
    assert traj["first_decisive_150_blunderer_lost"] is True

    # Also verify missing FEN fallback works gracefully without crashing.
    traj_missing = analyze_game_trajectory(game, {})
    assert traj_missing["missing_fens"] == 7


# ---------------------------------------------------------------------------
# 4. End-to-end INTERP #20 forensic analysis test (all 5 pools + guards)
# ---------------------------------------------------------------------------


def _build_synthetic_pool_games(
    *,
    pool_id: str,
    focus_name: str,
    opp_name_fn,
    openings: list[tuple[str, str, str]],
    results_per_pair: list[tuple[str, str]],
    anchors: list[int | None],
) -> list[ParsedGame]:
    buf = io.StringIO()
    idx = 0
    for anchor in anchors:
        opp = opp_name_fn(anchor)
        for pair_i, ((fen, moves_w, moves_b), (res1, res2)) in enumerate(
            zip(openings, results_per_pair, strict=True)
        ):
            # Game 1: focus is White
            buf.write(
                _make_pgn(
                    white=focus_name,
                    black=opp,
                    result=res1,
                    moves=moves_w,
                    fen=fen,
                    pair_index=pair_i,
                    round_str=f"{pair_i + 1}.1",
                )
            )
            # Game 2: focus is Black
            buf.write(
                _make_pgn(
                    white=opp,
                    black=focus_name,
                    result=res2,
                    moves=moves_b,
                    fen=fen,
                    pair_index=pair_i,
                    round_str=f"{pair_i + 1}.2",
                )
            )
            idx += 2
    buf.seek(0)
    return parse_pgn_stream(buf, pool_id=pool_id, focus_player_matcher=focus_name)


def test_end_to_end_forensic_analysis_and_guards() -> None:
    # 3 distinct legal openings (2 shared with SF, 1 disjoint for H2H)
    op0 = (None, _SCHOLARS_MATE_MOVES, _FOOLS_MATE_MOVES)
    op1_ll = (
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "1... e5 2. f3 d6 3. g4 Qh4# 0-1",
        "1... e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0",
    )
    op_endgame_mix = (_ENDGAME_MATE_FEN, _ENDGAME_MATE_MOVES, _ENDGAME_MATE_MOVES)

    # Pool 1: H2H #2 (PLN vs Base): 1 WW pair (op0), 1 LL pair (op1_ll), 1 mixed pair (endgame)
    h2h_pln_base = _build_synthetic_pool_games(
        pool_id="h2h_pln_vs_base",
        focus_name="ChessFM-v2-loop_50m_pln-R12-N64",
        opp_name_fn=lambda _: "ChessFM-v2-loop_50m-R8-N64",
        openings=[op0, op1_ll, op_endgame_mix],
        results_per_pair=[("1-0", "0-1"), ("0-1", "1-0"), ("1-0", "1-0")],
        anchors=[None],
    )
    # Pool 2: H2H #1 (Base vs Dense): Base loses op1_ll (LL), wins op0 (WW), splits endgame
    h2h_loop_dense = _build_synthetic_pool_games(
        pool_id="h2h_loop_vs_dense",
        focus_name="ChessFM-v2-loop_50m-R8-N64",
        opp_name_fn=lambda _: "ChessFM-v2-scale_50m-N64",
        openings=[op1_ll, op0, op_endgame_mix],
        results_per_pair=[("0-1", "1-0"), ("1-0", "0-1"), ("1-0", "1-0")],
        anchors=[None],
    )

    sf_anchors = [2400, 2600]
    sf_base = _build_synthetic_pool_games(
        pool_id="sf_base_r8",
        focus_name="ChessFM-v2-loop_50m-R8-N64",
        opp_name_fn=lambda a: f"Stockfish 17.1 (Elo {a})",
        openings=[op0, op_endgame_mix],
        results_per_pair=[("1-0", "0-1"), ("1-0", "1-0")],
        anchors=sf_anchors,
    )
    sf_pln = _build_synthetic_pool_games(
        pool_id="sf_pln_r12",
        focus_name="ChessFM-v2-loop_50m-R12-N64",
        opp_name_fn=lambda a: f"Stockfish 17.1 (Elo {a})",
        openings=[op0, op_endgame_mix],
        results_per_pair=[("1-0", "0-1"), ("1-0", "1-0")],
        anchors=sf_anchors,
    )
    sf_dense = _build_synthetic_pool_games(
        pool_id="sf_dense_58m",
        focus_name="ChessFM-v2-scale_50m-N64",
        opp_name_fn=lambda a: f"Stockfish 17.1 (Elo {a})",
        openings=[op0, op_endgame_mix],
        results_per_pair=[("1-0", "0-1"), ("1-0", "1-0")],
        anchors=sf_anchors,
    )

    games_by_pool = {
        "h2h_pln_vs_base": h2h_pln_base,
        "h2h_loop_vs_dense": h2h_loop_dense,
        "sf_base_r8": sf_base,
        "sf_pln_r12": sf_pln,
        "sf_dense_58m": sf_dense,
    }

    unique_fens = collect_unique_nonterminal_fens(games_by_pool)
    assert len(unique_fens) > 0
    # Synthetic eval map: 0 cp for non-endgame, +500 cp for endgame start FEN
    eval_map = {
        fen4: (500.0 if fen4 == canonical_fen4(_ENDGAME_MATE_FEN) else 0.0) for fen4 in unique_fens
    }

    report = run_interp20_forensic_analysis(games_by_pool, eval_map, seed=42)
    assert report["core_4_pool_games"] == 28
    assert report["total_audited_games"] == 36
    assert verify_no_forbidden_paths(report) == []

    # Check structural anatomy, overlap, bimodal, LOO, Holm, and H0-H3 keys
    assert report["opening_overlap_matrix"]["sf_base_r8"]["sf_pln_r12"] == 2
    assert report["bimodal_h2h2_dissection"]["pair_counts"] == {"WW": 1, "LL": 1, "mixed": 1}
    assert report["loo_opening_sensitivity"]["sf_base_r8"]["n_openings"] == 2
    assert report["anchor_level_decomposition"]["dense_58m_vs_base_r8"] is not None
    assert set(report["hypotheses_resolution"].keys()) == {
        "H0_finite_sample_and_sf2400_leverage",
        "H1_mirror_match_conversion_and_blunder_anatomy",
        "H2_opening_pool_reuse_generalization",
        "H3_opponent_blunder_regime_asymmetry",
    }
    for contrast in report["preregistered_contrasts_holm"].values():
        assert 0.0 <= contrast["p_two"] <= 1.0
        assert 0.0 <= contrast["p_holm"] <= 1.0
        assert contrast["p_holm"] >= contrast["p_two"] - 1e-12

    # Forbidden path detector catches devbox paths
    bad_hits = verify_no_forbidden_paths({"ok": "results/a.json", "bad": ["/home/user/x"]})
    assert len(bad_hits) == 1


def test_error_guards() -> None:
    with pytest.raises(ValueError, match="empty game list"):
        compute_structural_anatomy([])
    with pytest.raises(ValueError, match="empty pool"):
        aggregate_pool_trajectories([], {})
    with pytest.raises(ValueError, match="at least 2 distinct openings"):
        compute_loo_sf_ladder_sensitivity([])
    with pytest.raises(ValueError, match="Missing required non-empty pool"):
        run_interp20_forensic_analysis({}, {})

    # Single-game / non-paired pentanomial & subset edge checks
    pgn = _make_pgn(
        white="ChessFM-v2-loop_50m-R8-N64",
        black="Stockfish 17.1 (Elo 2400)",
        result="1/2-1/2",
        moves=_THREEFOLD_DRAW_MOVES,
        pair_index=0,
    )
    g = parse_pgn_stream(io.StringIO(pgn), pool_id="p", focus_player_matcher="loop_50m-R8")
    assert compute_pentanomial(g) == {"LL": 0, "LD": 0, "WL_DD": 0, "WD": 0, "WW": 0}
    sub = compute_h2h_opening_subset_comparison(g, set())
    assert sub["shared_with_sf"]["n_games"] == 0
    assert sub["disjoint_from_sf"]["n_games"] == 1
    comp = compute_anchor_level_comparison(g, g, label_a="a", label_b="b")
    assert comp["total_score_diff"] == 0.0
    bim = compute_bimodal_sweep_dissection([])
    assert bim["buckets"]["WW"]["n_games"] == 0
