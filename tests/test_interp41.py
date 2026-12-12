"""Unit and forensic contract tests for INTERP #41 (Phase 26 600-Game Closure)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp41 import (
    DRIP_MATCH_1,
    DRIP_MATCH_2,
    EARLY_DRIP_MATCH_1,
    EARLY_DRIP_MATCH_2,
    EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES,
    FWD_MATCH_1,
    LABEL_EARLY_DRIP,
    LABEL_NATIVE_LOOP,
    LABEL_SINGLESHOT,
    MOVESQ_MATCH_1,
    ONLINE_PLATOS_KEY_1M_ELO,
    PRIOR_STRICT_FIDE_GAMES,
    TPU_MATCH_1,
    TPU_MATCH_2,
    analyze_early_drip_and_3way_ablation,
    analyze_tpu_p1b_pooled_400g,
    build_compact_interp41_summary,
    build_strict_fide_ledger_verification_interp41,
    compute_color_split,
    compute_termination_and_length_breakdown,
)


def _make_checkmate_game(
    *,
    pair_idx: int,
    round_str: str,
    white: str,
    black: str,
    white_wins: bool,
) -> tuple[chess.pgn.Game, list[str], str]:
    """Create a legal strict-FIDE checkmate PGN game (Scholar's or Fool's mate)."""
    game = chess.pgn.Game()
    game.headers["Event"] = "TestH2H"
    game.headers["Site"] = "UnitTest"
    game.headers["Round"] = round_str
    game.headers["PairIndex"] = str(pair_idx)
    game.headers["White"] = white
    game.headers["Black"] = black

    if white_wins:
        moves_uci = ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"]
        result = "1-0"
    else:
        moves_uci = ["f2f3", "e7e5", "g2g4", "d8h4"]
        result = "0-1"

    game.headers["Result"] = result
    game.headers["Termination"] = "checkmate"
    node = game
    board = chess.Board()
    for uci in moves_uci:
        mv = chess.Move.from_uci(uci)
        assert mv in board.legal_moves
        board.push(mv)
        node = node.add_variation(mv)
    assert board.is_checkmate()
    return game, moves_uci, result


def _write_synthetic_match_files(
    out_dir: Path,
    *,
    match_id: str,
    player_a_id: str,
    player_a_label: str,
    player_b_id: str,
    player_b_label: str,
    pair_indices: list[int],
    a_win_white_pairs: set[int],
    a_win_black_pairs: set[int],
    donor_calls_a: int = 0,
) -> dict[str, Any]:
    """Write matching PGN + per-ply JSONL files and return the h2h_summary match dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pgn_path = out_dir / f"{match_id}.pgn"
    jsonl_path = out_dir / f"{match_id}_plies.jsonl"

    pgn_chunks: list[str] = []
    jsonl_lines: list[str] = []
    games_meta: list[dict[str, Any]] = []
    pair_records: list[dict[str, Any]] = []

    for pidx in pair_indices:
        # Game 1: A plays White
        w1 = pidx in a_win_white_pairs
        g1, moves1, res1 = _make_checkmate_game(
            pair_idx=pidx,
            round_str=f"{pidx + 1}.1",
            white=player_a_label,
            black=player_b_label,
            white_wins=w1,
        )
        pgn_chunks.append(str(g1))
        s1 = 1.0 if w1 else 0.0
        for ply_i, uci in enumerate(moves1):
            is_a = ply_i % 2 == 0
            jsonl_lines.append(
                json.dumps(
                    {
                        "pair_idx": pidx,
                        "round": f"{pidx + 1}.1",
                        "ply": ply_i + 1,
                        "player_id": player_a_id if is_a else player_b_id,
                        "move_uci": uci,
                        "triggered": False,
                        "donor_calls": donor_calls_a if is_a else 0,
                        "elapsed_ms": 1.0,
                    }
                )
            )
        games_meta.append(
            {
                "match_id": match_id,
                "pair_idx": pidx,
                "round": f"{pidx + 1}.1",
                "opening_fen": chess.STARTING_FEN,
                "player_a_color": "white",
                "white": player_a_label,
                "black": player_b_label,
                "result": res1,
                "player_a_score": s1,
                "plies": len(moves1),
                "termination": "checkmate",
            }
        )

        # Game 2: A plays Black
        w2_for_a = pidx in a_win_black_pairs
        g2, moves2, res2 = _make_checkmate_game(
            pair_idx=pidx,
            round_str=f"{pidx + 1}.2",
            white=player_b_label,
            black=player_a_label,
            white_wins=(not w2_for_a),
        )
        pgn_chunks.append(str(g2))
        s2 = 1.0 if w2_for_a else 0.0
        for ply_i, uci in enumerate(moves2):
            is_a = ply_i % 2 == 1
            jsonl_lines.append(
                json.dumps(
                    {
                        "pair_idx": pidx,
                        "round": f"{pidx + 1}.2",
                        "ply": ply_i + 1,
                        "player_id": player_a_id if is_a else player_b_id,
                        "move_uci": uci,
                        "triggered": False,
                        "donor_calls": donor_calls_a if is_a else 0,
                        "elapsed_ms": 1.0,
                    }
                )
            )
        games_meta.append(
            {
                "match_id": match_id,
                "pair_idx": pidx,
                "round": f"{pidx + 1}.2",
                "opening_fen": chess.STARTING_FEN,
                "player_a_color": "black",
                "white": player_b_label,
                "black": player_a_label,
                "result": res2,
                "player_a_score": s2,
                "plies": len(moves2),
                "termination": "checkmate",
            }
        )
        pair_records.append(
            {
                "pair_idx": pidx,
                "opening_fen": chess.STARTING_FEN,
                "score_as_white": s1,
                "score_as_black": s2,
                "pair_score": s1 + s2,
            }
        )

    pgn_path.write_text("\n\n".join(pgn_chunks) + "\n", encoding="utf-8")
    jsonl_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

    return {
        "match_id": match_id,
        "title": f"Synthetic {match_id}",
        "player_a_id": player_a_id,
        "player_a_label": player_a_label,
        "player_b_id": player_b_id,
        "player_b_label": player_b_label,
        "completed_pair_indices": list(pair_indices),
        "remaining_pair_indices": [],
        "match_complete": True,
        "wall_sec": 1.0,
        "telemetry": {},
        "stats": {"bt_elo_delta": {"elo": 0.0}},
        "pair_records": pair_records,
        "games": games_meta,
    }


def test_compute_color_split_basic() -> None:
    games = [
        {"player_a_color": "white", "player_a_score": 1.0},
        {"player_a_color": "white", "player_a_score": 0.5},
        {"player_a_color": "black", "player_a_score": 0.0},
        {"player_a_color": "black", "player_a_score": 0.5},
    ]
    split = compute_color_split(games)
    assert split["white"]["games"] == 2
    assert split["white"]["wdl"] == "1-1-0"
    assert split["white"]["score"] == 1.5
    assert split["white"]["bt_elo"] > 0.0
    assert split["black"]["games"] == 2
    assert split["black"]["wdl"] == "0-1-1"
    assert split["black"]["score"] == 0.5
    assert split["black"]["bt_elo"] < 0.0
    assert split["white_minus_black_score"] == 1.0


def test_compute_termination_and_length_breakdown() -> None:
    games = [
        {"termination": "checkmate", "plies": 40, "player_a_score": 1.0},
        {"termination": "checkmate", "plies": 60, "player_a_score": 0.0},
        {"termination": "threefold_repetition_actual", "plies": 80, "player_a_score": 0.5},
        {"termination": "stalemate", "plies": 100, "player_a_score": 0.5},
    ]
    out = compute_termination_and_length_breakdown(games)
    assert out["total_games"] == 4
    assert out["checkmate_rate"] == 0.5
    assert out["threefold_rate"] == 0.25
    assert out["game_lengths"]["all"]["mean"] == 70.0
    assert out["game_lengths"]["decisive"]["mean"] == 50.0
    assert out["game_lengths"]["draws"]["mean"] == 90.0


def test_strict_fide_ledger_verification_pass_and_fail() -> None:
    tpu_ok = {
        "total_pgn_games_replayed": 400,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "part1_part2_pair_overlap": 0,
        "passed": True,
    }
    ed_ok = {
        "total_pgn_games_replayed": 200,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    res = build_strict_fide_ledger_verification_interp41(
        tpu_400g_forensic=tpu_ok,
        early_drip_200g_forensic=ed_ok,
    )
    assert res["prior_verified_games"] == PRIOR_STRICT_FIDE_GAMES
    assert res["cumulative_strict_fide_games"] == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES
    assert res["cumulative_violations"] == 0
    assert res["passed"] is True

    # Fail if any overlap is present
    tpu_overlap = dict(tpu_ok, part1_part2_pair_overlap=1)
    res_overlap = build_strict_fide_ledger_verification_interp41(
        tpu_400g_forensic=tpu_overlap,
        early_drip_200g_forensic=ed_ok,
    )
    assert res_overlap["passed"] is False

    # Fail if an illegal move occurs
    ed_bad = dict(ed_ok, illegal_moves=1, passed=False)
    res_bad = build_strict_fide_ledger_verification_interp41(
        tpu_400g_forensic=tpu_ok,
        early_drip_200g_forensic=ed_bad,
    )
    assert res_bad["cumulative_violations"] == 1
    assert res_bad["passed"] is False


def test_analyze_tpu_p1b_pooled_400g_synthetic(tmp_path: Path) -> None:
    p1_dir = tmp_path / "part1"
    p2_dir = tmp_path / "part2"
    pairs_p1 = list(range(50))
    pairs_p2 = list(range(50, 100))

    # Match 1: A wins 60% of White games and 52% of Black games -> positive Elo
    m1_p1 = _write_synthetic_match_files(
        p1_dir,
        match_id=TPU_MATCH_1,
        player_a_id="loop_50m_scaled",
        player_a_label="Loop50M-Scaled",
        player_b_id="dense_58m",
        player_b_label="Dense58M",
        pair_indices=pairs_p1,
        a_win_white_pairs=set(range(30)),
        a_win_black_pairs=set(range(26)),
    )
    m1_p2 = _write_synthetic_match_files(
        p2_dir,
        match_id=TPU_MATCH_1,
        player_a_id="loop_50m_scaled",
        player_a_label="Loop50M-Scaled",
        player_b_id="dense_58m",
        player_b_label="Dense58M",
        pair_indices=pairs_p2,
        a_win_white_pairs=set(range(50, 80)),
        a_win_black_pairs=set(range(50, 76)),
    )

    # Match 2: Zero-donor 1M wins 60% overall
    m2_p1 = _write_synthetic_match_files(
        p1_dir,
        match_id=TPU_MATCH_2,
        player_a_id="loop_1m_scaled_pln",
        player_a_label="Loop1M-PLN",
        player_b_id="prod_loop_1m",
        player_b_label="Native-Loop1M",
        pair_indices=pairs_p1,
        a_win_white_pairs=set(range(32)),
        a_win_black_pairs=set(range(28)),
    )
    m2_p2 = _write_synthetic_match_files(
        p2_dir,
        match_id=TPU_MATCH_2,
        player_a_id="loop_1m_scaled_pln",
        player_a_label="Loop1M-PLN",
        player_b_id="prod_loop_1m",
        player_b_label="Native-Loop1M",
        pair_indices=pairs_p2,
        a_win_white_pairs=set(range(50, 82)),
        a_win_black_pairs=set(range(50, 78)),
    )

    (p1_dir / "h2h_summary.json").write_text(
        json.dumps({"kernel_id": "test-p1", "matches": {TPU_MATCH_1: m1_p1, TPU_MATCH_2: m2_p1}}),
        encoding="utf-8",
    )
    (p2_dir / "h2h_summary.json").write_text(
        json.dumps({"kernel_id": "test-p2", "matches": {TPU_MATCH_1: m1_p2, TPU_MATCH_2: m2_p2}}),
        encoding="utf-8",
    )

    out = analyze_tpu_p1b_pooled_400g(p1_dir, p2_dir, seed=42)
    assert out["forensic_totals_400g"]["passed"] is True
    assert out["forensic_totals_400g"]["total_pgn_games_replayed"] == 400
    assert out["forensic_totals_400g"]["part1_part2_pair_overlap"] == 0

    h50 = out["loop50m_scaled_vs_dense58m_200g"]["headline"]
    assert h50["total_games"] == 200
    assert h50["score_a"] == 112.0
    assert h50["zero_donor_at_inference_verified"] is True
    assert h50["pair_disjoint_0_to_99_verified"] is True

    h1 = out["loop1m_scaled_pln_vs_prod1m_200g"]["headline"]
    assert h1["total_games"] == 200
    assert h1["score_a"] == 120.0
    expected_ret = round((h1["bt_elo"] / ONLINE_PLATOS_KEY_1M_ELO) * 100.0, 2)
    assert h1["online_platos_key_retention_pct"] == expected_ret


def test_analyze_early_drip_and_3way_ablation_synthetic(tmp_path: Path) -> None:
    pairs = list(range(50))
    ed_dir = tmp_path / "ed"
    sd_dir = tmp_path / "sd"
    ao_dir = tmp_path / "ao"
    ms_dir = tmp_path / "ms"

    # Early-Drip: 55/100 vs Native, 50/100 vs Single-Shot
    ed_m1 = _write_synthetic_match_files(
        ed_dir,
        match_id=EARLY_DRIP_MATCH_1,
        player_a_id="early_drip",
        player_a_label=LABEL_EARLY_DRIP,
        player_b_id="native",
        player_b_label=LABEL_NATIVE_LOOP,
        pair_indices=pairs,
        a_win_white_pairs=set(range(30)),
        a_win_black_pairs=set(range(25)),
        donor_calls_a=1,
    )
    ed_m2 = _write_synthetic_match_files(
        ed_dir,
        match_id=EARLY_DRIP_MATCH_2,
        player_a_id="early_drip",
        player_a_label=LABEL_EARLY_DRIP,
        player_b_id="singleshot",
        player_b_label=LABEL_SINGLESHOT,
        pair_indices=pairs,
        a_win_white_pairs=set(range(25)),
        a_win_black_pairs=set(range(25)),
        donor_calls_a=1,
    )
    (ed_dir / "h2h_summary.json").write_text(
        json.dumps(
            {
                "kernel_id": "test-ed",
                "drip_loops": [2, 4],
                "drip_alpha": 0.35,
                "matches": {EARLY_DRIP_MATCH_1: ed_m1, EARLY_DRIP_MATCH_2: ed_m2},
            }
        ),
        encoding="utf-8",
    )

    # Sustained Drip: 50/100 vs Native, 46/100 vs Single-Shot
    sd_m1 = _write_synthetic_match_files(
        sd_dir,
        match_id=DRIP_MATCH_1,
        player_a_id="sd",
        player_a_label="SD",
        player_b_id="native",
        player_b_label=LABEL_NATIVE_LOOP,
        pair_indices=pairs,
        a_win_white_pairs=set(range(25)),
        a_win_black_pairs=set(range(25)),
    )
    sd_m2 = _write_synthetic_match_files(
        sd_dir,
        match_id=DRIP_MATCH_2,
        player_a_id="sd",
        player_a_label="SD",
        player_b_id="ss",
        player_b_label=LABEL_SINGLESHOT,
        pair_indices=pairs,
        a_win_white_pairs=set(range(23)),
        a_win_black_pairs=set(range(23)),
    )
    (sd_dir / "h2h_summary.json").write_text(
        json.dumps({"matches": {DRIP_MATCH_1: sd_m1, DRIP_MATCH_2: sd_m2}}), encoding="utf-8"
    )

    # Always-On: 58/100 vs Native; MoveSq: 54/100 vs Native
    ao_m1 = _write_synthetic_match_files(
        ao_dir,
        match_id=FWD_MATCH_1,
        player_a_id="ao",
        player_a_label="AO",
        player_b_id="native",
        player_b_label=LABEL_NATIVE_LOOP,
        pair_indices=pairs,
        a_win_white_pairs=set(range(30)),
        a_win_black_pairs=set(range(28)),
    )
    (ao_dir / "h2h_summary.json").write_text(
        json.dumps({"matches": {FWD_MATCH_1: ao_m1}}), encoding="utf-8"
    )

    ms_m1 = _write_synthetic_match_files(
        ms_dir,
        match_id=MOVESQ_MATCH_1,
        player_a_id="ms",
        player_a_label="MS",
        player_b_id="native",
        player_b_label=LABEL_NATIVE_LOOP,
        pair_indices=pairs,
        a_win_white_pairs=set(range(28)),
        a_win_black_pairs=set(range(26)),
    )
    (ms_dir / "h2h_summary.json").write_text(
        json.dumps({"matches": {MOVESQ_MATCH_1: ms_m1}}), encoding="utf-8"
    )

    out = analyze_early_drip_and_3way_ablation(
        early_drip_dir=ed_dir,
        sustained_drip_dir=sd_dir,
        always_on_dir=ao_dir,
        movesq_dir=ms_dir,
        seed=42,
    )
    assert out["early_drip_200g"]["forensic_totals_200g"]["passed"] is True
    cc = out["three_way_drip_ablation"]["causal_contrasts"]
    assert cc["exact_parity_with_singleshot"] is True
    assert cc["k_rem_star_4_causal_hypothesis_confirmed"] is True
    assert cc["removing_r8_elo_gain_vs_native"] > 0.0

    p300 = out["pooled_300g_50m_procrustes"]["headline"]
    assert p300["total_games"] == 300
    assert p300["score_a"] == 58.0 + 54.0 + 55.0

    # Test compact summary builder & hygiene
    fake_report = {
        "wall_sec": 1.23,
        "strict_fide_ledger": {"cumulative_strict_fide_games": 8362, "passed": True},
        "tpu_p1b_pooled_400g": {
            "loop50m_scaled_vs_dense58m_200g": {"headline": {"bt_elo": 43.66}},
            "loop1m_scaled_pln_vs_prod1m_200g": {"headline": {"bt_elo": 45.42}},
        },
        "early_drip_200g": out["early_drip_200g"],
        "three_way_drip_ablation": out["three_way_drip_ablation"],
        "pooled_300g_50m_procrustes": out["pooled_300g_50m_procrustes"],
    }
    summary = build_compact_interp41_summary(fake_report)
    assert summary["repo_root"] == "."
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []


def test_real_interp41_artifacts_hygiene_and_ledger() -> None:
    """If INTERP #41 artifacts exist on disk, verify hygiene and key forensic invariants."""
    repo_root = Path(__file__).resolve().parents[1]
    summary_path = repo_root / "results" / "phase26_interp41" / "interp41_summary.json"
    report_path = repo_root / "results" / "phase26_interp41" / "interp41_report.json"
    if not summary_path.is_file() or not report_path.is_file():
        return

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert summary["repo_root"] == "."
    assert report["repo_root"] == "."
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_forbidden_paths(report) == []
    assert verify_no_nan_inf(summary) == []
    assert verify_no_nan_inf(report) == []

    ledger = summary["strict_fide_ledger"]
    assert ledger["passed"] is True
    assert ledger["cumulative_strict_fide_games"] == 8362
    assert ledger["cumulative_violations"] == 0
    assert ledger["part1_part2_pair_overlap"] == 0
    assert summary["loop1m_platonic_200g"]["sprt_0_50"]["decision"] == "H1_accepted"
    assert summary["pooled_300g_50m_procrustes"]["score_a"] == 164.5
