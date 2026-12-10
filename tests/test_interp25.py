"""Unit, integration, and 5-pillar hygiene tests for INTERP #25."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import numpy as np
import pytest

from chessfm.interp.interp20 import CP_CLIP, canonical_fen4
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp25 import (
    MATCH_1_ID,
    MATCH_2_ID,
    MATCH_3_ID,
    MATCH_META,
    MATCH_ORDER,
    TAU_H_CALIB,
    PlatosPlyRecord,
    PlyTelemetryRow,
    _exact_mcnemar_test,
    _one_sided_from_two_sided,
    _pearson_corr,
    _spearman_rank_corr,
    _terminal_eval_white,
    _two_sample_perm_test,
    analyze_game_trajectory,
    build_compact_interp25_summary,
    build_match_ply_records,
    collect_unique_sf_fens,
    compute_override_anatomy_block,
    parse_match_pgn_and_telemetry,
    run_interp25_autopsy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers to synthesize clean strict-FIDE 3-match PGN + JSONL + SF eval maps
# ---------------------------------------------------------------------------


def _write_synthetic_match(
    tmp_path: Path,
    match_id: str,
    *,
    entropy_vals_pair0: tuple[float, float] = (1.90, 2.10),
    entropy_vals_pair1: tuple[float, float] = (0.70, 0.90),
    override_moves: bool = True,
) -> tuple[Path, Path, dict[str, float]]:
    """Build a valid 4-game (2 opening pairs) strict-FIDE match with matching telemetry."""
    meta = MATCH_META[match_id]
    arm_a_header = f"ChessFM-v2-{meta['pgn_arm_a_token']}-a04-N1"
    arm_b_header = "ChessFM-v2-Native-Loop1M-R8-N1"
    player_a_id = str(meta["player_a_id"])
    player_b_id = str(meta["player_b_id"])
    is_ent_gated = bool(meta["entropy_gated"])

    # Distinct move lines for Match 3 so shared FEN4 eval_map cleanly separates Procrustes vs Haar
    if match_id == MATCH_3_ID:
        specs = [
            (
                0,
                "1.1",
                True,
                ["a2a3", "e7e5", "b2b3", "d7d5", "c2c3", "b8c6", "h2h3", "g8f6"],
                "0-1",
                "checkmate",
                [entropy_vals_pair0[0], entropy_vals_pair0[1], 1.85, 2.05],
            ),
            (
                0,
                "1.2",
                False,
                ["e2e4", "a7a6", "d2d4", "h7h6", "g1f3", "b7b6"],
                "0-1",
                "checkmate",
                [entropy_vals_pair0[0], entropy_vals_pair0[1], 1.92],
            ),
            (
                1,
                "2.1",
                True,
                ["g2g3", "d7d5", "f1g2", "e7e5", "h2h4", "g8f6", "b2b4", "f8d6"],
                "1/2-1/2",
                "threefold_repetition_actual",
                [entropy_vals_pair1[0], entropy_vals_pair1[1], 1.80, 1.95],
            ),
            (
                1,
                "2.2",
                False,
                ["c2c4", "g7g6", "b1c3", "f8g7", "g2g3", "h7h5", "f1g2", "a7a5"],
                "1/2-1/2",
                "threefold_repetition_actual",
                [entropy_vals_pair1[0], entropy_vals_pair1[1], 1.75, 1.88],
            ),
        ]
    else:
        specs = [
            # (pair_idx, round_str, white_is_a, moves_uci, result, term, ent_a_list)
            (
                0,
                "1.1",
                True,
                ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"],
                "1-0",
                "checkmate",
                [entropy_vals_pair0[0], entropy_vals_pair0[1], 1.85, 2.05],
            ),
            (
                0,
                "1.2",
                False,
                ["f2f3", "e7e5", "g2g4", "d8h4"],
                "0-1",
                "checkmate",
                [entropy_vals_pair0[0], entropy_vals_pair0[1]],
            ),
            (
                1,
                "2.1",
                True,
                ["d2d4", "d7d5", "c2c4", "e7e6", "g1f3", "g8f6", "b1c3", "f8e7", "c1f4", "e8g8"],
                "1/2-1/2",
                "threefold_repetition_actual",
                [entropy_vals_pair1[0], entropy_vals_pair1[1], 0.80, 1.95, 2.15],
            ),
            (
                1,
                "2.2",
                False,
                ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6"],
                "1/2-1/2",
                "threefold_repetition_actual",
                [entropy_vals_pair1[0], entropy_vals_pair1[1], 1.75, 0.65],
            ),
        ]

    pgn_path = tmp_path / f"{match_id}.pgn"
    jsonl_path = tmp_path / f"{match_id}_plies.jsonl"
    eval_map: dict[str, float] = {}

    pgn_chunks: list[str] = []
    jsonl_lines: list[str] = []

    for pair_idx, rnd, white_is_a, moves, res, term, ent_list in specs:
        g = chess.pgn.Game()
        g.headers["Event"] = f"Synthetic {match_id}"
        g.headers["Round"] = rnd
        g.headers["PairIndex"] = str(pair_idx)
        g.headers["White"] = arm_a_header if white_is_a else arm_b_header
        g.headers["Black"] = arm_b_header if white_is_a else arm_a_header
        g.headers["Result"] = res
        g.headers["Termination"] = term

        bd = chess.Board()
        node: chess.pgn.GameNode = g
        a_move_idx = 0

        for ply_i, mv_uci in enumerate(moves, start=1):
            mv = chess.Move.from_uci(mv_uci)
            is_white = bd.turn == chess.WHITE
            is_a = (is_white and white_is_a) or ((not is_white) and (not white_is_a))
            pre_f4 = canonical_fen4(bd.fen())
            if ply_i == len(moves) - 1 and res == "1-0":
                eval_map.setdefault(pre_f4, 260.0)
            elif ply_i == len(moves) - 1 and res == "0-1":
                eval_map.setdefault(pre_f4, -260.0)
            else:
                eval_map.setdefault(pre_f4, 20.0 if is_white else -20.0)

            ent_val: float | None = None
            trig = False
            native_uci = mv_uci
            move_changed = False

            if is_a:
                ent_val = float(ent_list[min(a_move_idx, len(ent_list) - 1)])
                a_move_idx += 1
                if is_ent_gated:
                    trig = ent_val >= TAU_H_CALIB
                else:
                    trig = True
                if trig and override_moves:
                    # Pick an alternative legal move that does not collide with startpos main lines
                    cands = sorted(m.uci() for m in bd.legal_moves if m.uci() != mv_uci)
                    alt = cands[-1] if match_id == MATCH_3_ID else cands[0]
                    if alt != mv_uci:
                        native_uci = alt
                        move_changed = True
                        bd_cf = bd.copy(stack=False)
                        bd_cf.push(chess.Move.from_uci(native_uci))
                        if _terminal_eval_white(bd_cf) is None:
                            cf_f4 = canonical_fen4(bd_cf.fen())
                            sign = 1.0 if is_white else -1.0
                            if match_id == MATCH_3_ID:
                                eval_map[cf_f4] = sign * 30.0
                            else:
                                eval_map[cf_f4] = sign * (-240.0)

            jsonl_lines.append(
                json.dumps(
                    {
                        "match_id": match_id,
                        "pair_idx": pair_idx,
                        "round": rnd,
                        "ply": ply_i,
                        "side_to_move": "w" if is_white else "b",
                        "player_id": player_a_id if is_a else player_b_id,
                        "triggered": trig,
                        "policy_entropy": ent_val,
                        "native_move_uci": native_uci,
                        "move_uci": mv_uci,
                        "move_changed": move_changed,
                        "donor_calls": 1 if trig else 0,
                        "elapsed_ms": 12.5,
                    }
                )
            )
            bd.push(mv)
            node = node.add_variation(mv)
            if _terminal_eval_white(bd) is None:
                post_f4 = canonical_fen4(bd.fen())
                sign = 1.0 if is_white else -1.0
                if match_id == MATCH_3_ID and move_changed:
                    eval_map[post_f4] = sign * (-220.0)
                else:
                    eval_map.setdefault(post_f4, sign * 15.0)

        pgn_chunks.append(str(g))

    pgn_path.write_text("\n\n".join(pgn_chunks) + "\n", encoding="utf-8")
    jsonl_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    return pgn_path, jsonl_path, eval_map


# ---------------------------------------------------------------------------
# 1. Strict 5-Pillar AST & Hygiene Tests
# ---------------------------------------------------------------------------


def test_zero_claim_draw_true_in_interp25_sources() -> None:
    """AST-verify zero ``claim_draw=True`` calls in interp25 module and runner."""
    targets = [
        REPO_ROOT / "src" / "chessfm" / "interp" / "interp25.py",
        REPO_ROOT / "scripts" / "run_interp25.py",
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "claim_draw":
                assert not (isinstance(node.value, ast.Constant) and node.value.value is True), (
                    f"Forbidden claim_draw=True found in {path.name}"
                )


def test_live_emitted_json_hygiene_if_present() -> None:
    """If live INTERP #25 reports exist, verify zero forbidden paths, zero NaN/Inf, 0 missing."""
    out_dir = REPO_ROOT / "results" / "phase19_interp25"
    for fname in ("interp25_report.json", "interp25_summary.json"):
        p = out_dir / fname
        if not p.exists():
            pytest.skip(f"{fname} not yet generated")
        data = json.loads(p.read_text(encoding="utf-8"))
        assert verify_no_forbidden_paths(data) == []
        assert verify_no_nan_inf(data) == []
        assert data["totals"]["missing_sf_fens"] == 0
        assert data["totals"]["claim_draw_true_count"] == 0


# ---------------------------------------------------------------------------
# 2. Pure Helper & Statistical Primitive Tests
# ---------------------------------------------------------------------------


def test_terminal_eval_white_and_small_stats_helpers() -> None:
    # Fool's mate: White is checkmated -> -CP_CLIP
    bd_w_mate = chess.Board()
    for u in ("f2f3", "e7e5", "g2g4", "d8h4"):
        bd_w_mate.push(chess.Move.from_uci(u))
    assert _terminal_eval_white(bd_w_mate) == -CP_CLIP

    # Scholar's mate: Black is checkmated -> +CP_CLIP
    bd_b_mate = chess.Board()
    for u in ("e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"):
        bd_b_mate.push(chess.Move.from_uci(u))
    assert _terminal_eval_white(bd_b_mate) == CP_CLIP

    # Insufficient material K vs K -> 0.0
    assert _terminal_eval_white(chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")) == 0.0
    # Non-terminal startpos -> None
    assert _terminal_eval_white(chess.Board()) is None

    # One-sided conversion
    assert _one_sided_from_two_sided(0.04, favorable=True) == pytest.approx(0.02)
    assert _one_sided_from_two_sided(0.04, favorable=False) == pytest.approx(0.98)

    # Exact McNemar edge cases
    mc0 = _exact_mcnemar_test(0, 0)
    assert mc0["n_discordant"] == 0 and mc0["p_two"] == 1.0
    mc_sig = _exact_mcnemar_test(12, 0)
    assert mc_sig["p_one_rescue_gt_harm"] == pytest.approx(2.0**-12)
    assert mc_sig["p_two"] == pytest.approx(2.0**-11)
    assert mc_sig["p_one_harm_gt_rescue"] == pytest.approx(1.0)

    # Two-sample permutation test (empty + clear separation)
    empty_res = _two_sample_perm_test([], [1.0, 2.0])
    assert empty_res["p_two"] == 1.0
    sep = _two_sample_perm_test(
        [100.0, 110.0, 120.0, 130.0], [-100.0, -90.0, -80.0, -70.0], n_perm=500, seed=7
    )
    assert sep["diff"] > 150.0
    assert sep["p_one_x_gt_y"] < 0.05
    assert sep["p_two"] < 0.05

    # Spearman and Pearson edge cases (ties, constant, short)
    assert _spearman_rank_corr(np.array([1.0]), np.array([1.0])) == 0.0
    assert _pearson_corr(np.array([1.0]), np.array([1.0])) == 0.0
    assert _spearman_rank_corr(np.array([2.0, 2.0, 2.0]), np.array([1.0, 2.0, 3.0])) == 0.0
    assert _pearson_corr(np.array([2.0, 2.0, 2.0]), np.array([1.0, 2.0, 3.0])) == 0.0
    assert (
        _spearman_rank_corr(np.array([1.0, 2.0, 2.0, 4.0]), np.array([10.0, 20.0, 25.0, 40.0]))
        > 0.9
    )
    assert _pearson_corr(np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])) == pytest.approx(
        -1.0
    )


def test_override_anatomy_empty_and_zero_collateral() -> None:
    empty = compute_override_anatomy_block([], n_boot=50, n_perm=50)
    assert empty["n_plies"] == 0
    assert empty["mean_delta_cp_override"] == 0.0

    # 2 overrides: both rescue a >=150cp blunder with 0 collateral harm
    rec = PlatosPlyRecord(
        match_id=MATCH_1_ID,
        game_id="g1",
        pair_idx=0,
        round_str="1.1",
        ply_idx=1,
        arm="grafted",
        mover_is_white=True,
        phase="middlegame",
        pre_fen4="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
        v_before_mover_cp=20.0,
        v_after_played_mover_cp=15.0,
        v_after_native_mover_cp=-200.0,
        is_contested=True,
        triggered=True,
        policy_entropy=1.8,
        native_move_uci="f2f3",
        played_move_uci="e2e4",
        overrode_move=True,
        cp_loss_native=220.0,
        cp_loss_played=5.0,
        delta_cp_override=215.0,
        delta_eval_raw=215.0,
        donor_calls=1,
        elapsed_ms=10.0,
    )
    blk = compute_override_anatomy_block([rec, rec], n_boot=100, n_perm=100, seed=11)
    assert blk["n_plies"] == 2
    assert blk["mean_delta_cp_override"] == pytest.approx(215.0)
    t150 = blk["thresholds"]["150cp"]
    assert t150["n_rescued"] == 2
    assert t150["n_collateral_injected"] == 0
    assert t150["rescue_to_collateral_ratio"] is None
    # 300cp threshold has 0 native blunders -> net_blunder_reduction_rate == 0.0
    assert blk["thresholds"]["300cp"]["net_blunder_reduction_rate"] == 0.0


# ---------------------------------------------------------------------------
# 3. Full End-to-End 3-Match Pipeline & Error Branch Tests
# ---------------------------------------------------------------------------


def test_full_interp25_pipeline_end_to_end(tmp_path: Path) -> None:
    games_by_match: dict[str, Any] = {}
    telemetry_by_match: dict[str, Any] = {}
    alignment_audits: dict[str, Any] = {}
    eval_map: dict[str, float] = {}

    for mid in MATCH_ORDER:
        pgn_p, jsonl_p, sub_eval = _write_synthetic_match(tmp_path, mid)
        eval_map.update(sub_eval)
        g_list, t_map, aud = parse_match_pgn_and_telemetry(pgn_p, jsonl_p, match_id=mid)
        assert aud["all_checks_passed"] is True
        games_by_match[mid] = g_list
        telemetry_by_match[mid] = t_map
        alignment_audits[mid] = aud

    unique_fens = collect_unique_sf_fens(games_by_match, telemetry_by_match)
    assert len(unique_fens) > 0
    # Ensure every collected FEN4 is present in eval_map
    for f4 in unique_fens:
        eval_map.setdefault(f4, 0.0)

    fake_h2h_audit = {
        "matches": {
            mid: {
                "score_p1": 57.0 if mid != MATCH_3_ID else 38.0,
                "score_rate_p1": 0.57 if mid != MATCH_3_ID else 0.38,
                "wins_p1": 35 if mid != MATCH_3_ID else 23,
                "draws": 44 if mid != MATCH_3_ID else 30,
                "losses_p1": 21 if mid != MATCH_3_ID else 47,
                "bt_elo_delta": {
                    "elo": 48.96 if mid != MATCH_3_ID else -85.04,
                    "ci_low": -3.0,
                    "ci_high": 100.0,
                },
                "pair_perm_p_two": 0.05,
                "sprt_0_50_llr": 2.0,
            }
            for mid in MATCH_ORDER
        }
    }

    report = run_interp25_autopsy(
        games_by_match,
        telemetry_by_match,
        alignment_audits,
        eval_map,
        interp18a_static={"procrustes_minus_native_cp": -5.73, "procrustes_minus_haar_cp": -16.85},
        match_h2h_audit=fake_h2h_audit,
        n_boot=200,
        n_perm=200,
        seed=99,
    )

    assert report["totals"]["total_matches"] == 3
    assert report["totals"]["total_games"] == 12
    assert report["totals"]["missing_sf_fens"] == 0
    assert report["totals"]["claim_draw_true_count"] == 0
    assert report["integrity_audits"]["hygiene_passed"] is True
    assert verify_no_forbidden_paths(report) == []
    assert verify_no_nan_inf(report) == []

    # Procrustes rescues (+delta_cp), Haar harms (-delta_cp)
    m1_delta = report["part1_override_anatomy"]["by_match"][MATCH_1_ID]["overrides_all"][
        "mean_delta_cp_override"
    ]
    m2_delta = report["part1_override_anatomy"]["by_match"][MATCH_2_ID]["overrides_all"][
        "mean_delta_cp_override"
    ]
    m3_delta = report["part1_override_anatomy"]["by_match"][MATCH_3_ID]["overrides_all"][
        "mean_delta_cp_override"
    ]
    assert m1_delta > 100.0
    assert m2_delta > 100.0
    assert m3_delta < -100.0

    # Match 2 stratification has both confident and uncertain zones + Q1..Q4
    p2 = report["part2_match2_confident_blunder_stratification"]
    assert p2["confident_zone"]["n_overrides"] > 0
    assert p2["uncertain_zone"]["n_overrides"] > 0
    assert set(p2["entropy_quartiles"].keys()) == {"Q1", "Q2", "Q3", "Q4"}
    assert p2["m2_uncertain_vs_m1_overrides"] is not None

    # Pre-registered Holm-Bonferroni suite has all 8 contrasts C1..C8 with valid adjusted p-values
    holm = report["preregistered_holm_suite"]
    assert holm["n_contrasts"] == 8
    for cid, c in holm["contrasts"].items():
        assert 0.0 <= c["p_two"] <= c["p_two_holm"] <= 1.0, cid
        assert 0.0 <= c["p_one"] <= c["p_one_holm"] <= 1.0, cid

    # Compact summary passes full hygiene
    summary = build_compact_interp25_summary(report)
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []
    assert summary["hygiene_passed"] is True
    assert set(summary["part1_override_headline"].keys()) == set(MATCH_ORDER)
    assert set(summary["part3_full_game_headline"].keys()) == set(MATCH_ORDER)


def test_error_and_mismatch_handling(tmp_path: Path) -> None:
    pgn_p, jsonl_p, eval_map = _write_synthetic_match(tmp_path, MATCH_1_ID)

    # Unknown match_id raises ValueError
    with pytest.raises(ValueError, match="Unknown match_id"):
        parse_match_pgn_and_telemetry(pgn_p, jsonl_p, match_id="invalid_match")

    # Ambiguous Arm A header raises ValueError
    bad_pgn = tmp_path / "ambig.pgn"
    bad_pgn.write_text(
        '[White "UnknownA"]\n[Black "UnknownB"]\n[Result "1-0"]\n\n1. e4 e5 1-0\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Ambiguous Arm A token"):
        parse_match_pgn_and_telemetry(bad_pgn, jsonl_p, match_id=MATCH_1_ID)

    # Corrupt telemetry flags trigger audit mismatch counters cleanly
    lines = [
        json.loads(ln) for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    # Duplicate first row, flip move_changed on an untriggered row, null entropy on an arm_a row, wrong move_uci
    corrupt = list(lines)
    corrupt.append(dict(lines[0]))  # duplicate key
    for row in corrupt:
        if row["player_id"] == MATCH_META[MATCH_1_ID]["player_a_id"]:
            row["policy_entropy"] = None
            row["triggered"] = False
            row["move_changed"] = True
            row["move_uci"] = "a2a3"
            row["player_id"] = "native_loop1m_r8"
            break
    corrupt_jsonl = tmp_path / "corrupt.jsonl"
    corrupt_jsonl.write_text("\n".join(json.dumps(r) for r in corrupt) + "\n", encoding="utf-8")
    _, _, aud_bad = parse_match_pgn_and_telemetry(pgn_p, corrupt_jsonl, match_id=MATCH_1_ID)
    assert aud_bad["all_checks_passed"] is False
    assert aud_bad["duplicate_jsonl_keys"] >= 1
    assert aud_bad["untriggered_overrides"] >= 1

    # Missing SF evals counted cleanly in build_match_ply_records and analyze_game_trajectory
    g_list, t_map, _ = parse_match_pgn_and_telemetry(pgn_p, jsonl_p, match_id=MATCH_1_ID)
    recs, r_aud = build_match_ply_records(g_list, t_map, {}, match_id=MATCH_1_ID)
    assert recs == []
    assert r_aud["missing_sf_total"] > 0

    traj_miss = analyze_game_trajectory(g_list[0], {})
    assert traj_miss["missing_fens"] > 0

    # Missing telemetry key raises KeyError in build_match_ply_records
    with pytest.raises(KeyError, match="Missing telemetry row"):
        build_match_ply_records(g_list, {}, eval_map, match_id=MATCH_1_ID)

    # Illegal counterfactual native move raises ValueError in collect_unique_sf_fens
    bad_t = dict(t_map)
    first_k = next(k for k, v in bad_t.items() if v.move_changed)
    orig = bad_t[first_k]
    bad_t[first_k] = PlyTelemetryRow(
        match_id=orig.match_id,
        pair_idx=orig.pair_idx,
        round_str=orig.round_str,
        ply=orig.ply,
        side_to_move=orig.side_to_move,
        player_id=orig.player_id,
        triggered=orig.triggered,
        policy_entropy=orig.policy_entropy,
        native_move_uci="a1h8",
        move_uci=orig.move_uci,
        move_changed=True,
        donor_calls=1,
        elapsed_ms=1.0,
    )
    with pytest.raises(ValueError, match="Illegal counterfactual native move"):
        collect_unique_sf_fens({MATCH_1_ID: g_list}, {MATCH_1_ID: bad_t})
