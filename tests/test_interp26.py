"""Unit, integration, and 5-pillar hygiene tests for INTERP #26."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import numpy as np
import pytest

from chessfm.interp.interp20 import canonical_fen4
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp25 import _terminal_eval_white
from chessfm.interp.interp26 import (
    H2H256_ARM_A_TOKEN,
    H2H256_ARM_B_TOKEN,
    MATCH50M_1_ID,
    MATCH50M_2_ID,
    MATCH50M_META,
    MATCH50M_ORDER,
    audit_fitted_transforms_npz,
    audit_h2h_pgn_forensic,
    build_50m_ply_records,
    build_compact_interp26_summary,
    collect_unique_arm_a_pre_fens,
    collect_unique_sf_fens_50m,
    compute_50m_cross_match_contrast,
    compute_50m_full_game_autopsy,
    compute_50m_match_override_anatomy,
    compute_cross_scale_1m_vs_50m_comparison,
    parse_50m_match_pgn_and_telemetry,
    pool_h2h256_chunks,
    run_interp26_analysis,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Synthetic strict-FIDE builders
# ---------------------------------------------------------------------------


def _write_synthetic_50m_match(
    tmp_path: Path,
    match_id: str,
) -> tuple[Path, Path, dict[str, float], dict[str, dict[str, Any]]]:
    """Synthesize a clean 4-game (2 color-balanced pairs) strict-FIDE 50M match."""
    meta = MATCH50M_META[match_id]
    arm_a_header = f"ChessFM-v2-{meta['pgn_arm_a_token']}-N1"
    arm_b_header = "ChessFM-v2-Native-Loop50M-R8-N1"
    player_a_id = str(meta["player_a_id"])
    player_b_id = str(meta["player_b_id"])

    # Fool's mate / Scholar's mate / 3-fold repetition so strict-FIDE board states match Result
    rep_moves = [
        "g1f3",
        "g8f6",
        "f3g1",
        "f6g8",
        "g1f3",
        "g8f6",
        "f3g1",
        "f6g8",
    ]
    rep_moves_alt = [
        "b1c3",
        "b8c6",
        "c3b1",
        "c6b8",
        "b1c3",
        "b8c6",
        "c3b1",
        "c6b8",
    ]
    if match_id == MATCH50M_1_ID:
        specs = [
            (0, "1.1", True, ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"], "1-0"),
            (0, "1.2", False, ["f2f3", "e7e5", "g2g4", "d8h4"], "0-1"),
            (1, "2.1", True, rep_moves, "1/2-1/2"),
            (1, "2.2", False, rep_moves_alt, "1/2-1/2"),
        ]
    else:
        specs = [
            (0, "1.1", True, ["f2f3", "e7e5", "g2g4", "d8h4"], "0-1"),
            (0, "1.2", False, ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"], "1-0"),
            (1, "2.1", True, rep_moves, "1/2-1/2"),
            (1, "2.2", False, rep_moves_alt, "1/2-1/2"),
        ]

    pgn_path = tmp_path / f"{match_id}.pgn"
    jsonl_path = tmp_path / f"{match_id}_plies.jsonl"
    eval_map: dict[str, float] = {}
    native_map: dict[str, dict[str, Any]] = {}

    pgn_chunks: list[str] = []
    jsonl_lines: list[str] = []
    ent_counter = 0

    for pair_idx, rnd, white_is_a, moves, res in specs:
        g = chess.pgn.Game()
        g.headers["Event"] = f"Synthetic {match_id}"
        g.headers["Round"] = rnd
        g.headers["PairIndex"] = str(pair_idx)
        g.headers["White"] = arm_a_header if white_is_a else arm_b_header
        g.headers["Black"] = arm_b_header if white_is_a else arm_a_header
        g.headers["Result"] = res

        bd = chess.Board()
        node: chess.pgn.GameNode = g

        for ply_i, mv_uci in enumerate(moves, start=1):
            mv = chess.Move.from_uci(mv_uci)
            is_white = bd.turn == chess.WHITE
            is_a = (is_white and white_is_a) or ((not is_white) and (not white_is_a))
            pre_f4 = canonical_fen4(bd.fen())
            eval_map.setdefault(pre_f4, 25.0 if is_white else -25.0)

            if is_a:
                ent_counter += 1
                ent_val = 0.5 + 0.25 * (ent_counter % 8)
                cands = sorted(m.uci() for m in bd.legal_moves if m.uci() != mv_uci)
                nat_uci = cands[0] if (cands and ent_counter % 2 == 1) else mv_uci
                native_map.setdefault(
                    pre_f4,
                    {"native_move_uci": nat_uci, "policy_entropy": ent_val},
                )
                nat_uci = str(native_map[pre_f4]["native_move_uci"])
                if nat_uci != mv_uci:
                    bd_cf = bd.copy(stack=False)
                    bd_cf.push(chess.Move.from_uci(nat_uci))
                    if _terminal_eval_white(bd_cf) is None:
                        cf_f4 = canonical_fen4(bd_cf.fen())
                        # Make Match 1 Procrustes rescue blunders, Match 2 Haar inject blunders
                        if match_id == MATCH50M_1_ID:
                            eval_map.setdefault(cf_f4, -220.0 if is_white else 220.0)
                        else:
                            eval_map.setdefault(cf_f4, 220.0 if is_white else -220.0)

            jsonl_lines.append(
                json.dumps(
                    {
                        "match_id": match_id,
                        "pair_idx": pair_idx,
                        "round": rnd,
                        "ply": ply_i,
                        "side_to_move": "w" if is_white else "b",
                        "player_id": player_a_id if is_a else player_b_id,
                        "triggered": is_a,
                        "move_uci": mv_uci,
                        "donor_calls": 1 if is_a else 0,
                        "elapsed_ms": 500.0,
                    }
                )
            )
            bd.push(mv)
            node = node.add_variation(mv)
            if _terminal_eval_white(bd) is None:
                p_f4 = canonical_fen4(bd.fen())
                if is_a and match_id == MATCH50M_1_ID:
                    eval_map.setdefault(p_f4, 40.0 if is_white else -40.0)
                elif is_a and match_id == MATCH50M_2_ID:
                    eval_map.setdefault(p_f4, -210.0 if is_white else 210.0)
                else:
                    eval_map.setdefault(p_f4, 15.0 if is_white else -15.0)

        pgn_chunks.append(str(g))

    pgn_path.write_text("\n\n".join(pgn_chunks) + "\n", encoding="utf-8")
    jsonl_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    return pgn_path, jsonl_path, eval_map, native_map


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def test_audit_fitted_transforms_npz_pass_and_fail(tmp_path: Path) -> None:
    d = 8
    eye = np.eye(d, dtype=np.float64)
    zeros = np.zeros(d, dtype=np.float64)
    one = np.array([1.0], dtype=np.float64)
    good = tmp_path / "good.npz"
    np.savez(
        good,
        platos_rotation=eye,
        platos_mu_donor=zeros,
        platos_mu_recipient=zeros,
        platos_scale=one,
        haar_101_rotation=eye,
        haar_101_mu_donor=zeros,
        haar_101_mu_recipient=zeros,
        haar_101_scale=one,
    )
    res_good = audit_fitted_transforms_npz(good)
    assert res_good["all_passed"] is True
    assert res_good["n_transforms_checked"] == 2

    bad = tmp_path / "bad.npz"
    np.savez(
        bad,
        platos_rotation=eye * 2.0,
        platos_mu_donor=zeros,
        platos_mu_recipient=zeros,
        platos_scale=one,
    )
    res_bad = audit_fitted_transforms_npz(bad)
    assert res_bad["all_passed"] is False


def test_parse_50m_match_and_override_anatomy(tmp_path: Path) -> None:
    pgn1, jsonl1, eval1, nat1 = _write_synthetic_50m_match(tmp_path, MATCH50M_1_ID)
    pgn2, jsonl2, eval2, nat2 = _write_synthetic_50m_match(tmp_path, MATCH50M_2_ID)

    g1, t1, a1 = parse_50m_match_pgn_and_telemetry(pgn1, jsonl1, match_id=MATCH50M_1_ID)
    g2, t2, a2 = parse_50m_match_pgn_and_telemetry(pgn2, jsonl2, match_id=MATCH50M_2_ID)
    assert a1["all_checks_passed"] is True
    assert a2["all_checks_passed"] is True
    assert a1["games_parsed"] == 4
    assert a1["illegal_moves"] == 0
    assert a1["forced_draws"] == 0

    with pytest.raises(ValueError, match="Unknown match_id"):
        parse_50m_match_pgn_and_telemetry(pgn1, jsonl1, match_id="invalid_match")

    games_by_match = {MATCH50M_1_ID: g1, MATCH50M_2_ID: g2}
    merged_nat = {**nat2, **nat1}

    arm_a_fens = collect_unique_arm_a_pre_fens(games_by_match)
    assert len(arm_a_fens) > 0
    sf_fens = collect_unique_sf_fens_50m(games_by_match, merged_nat)
    assert len(sf_fens) > 0

    recs1, raud1 = build_50m_ply_records(g1, t1, eval1, nat1, match_id=MATCH50M_1_ID)
    recs2, raud2 = build_50m_ply_records(g2, t2, eval2, nat2, match_id=MATCH50M_2_ID)
    assert raud1["missing_sf_total"] == 0
    assert raud2["missing_sf_total"] == 0
    assert raud1["missing_native_policy"] == 0

    ov1 = compute_50m_match_override_anatomy(
        recs1, match_id=MATCH50M_1_ID, n_boot=200, n_perm=500, seed=42
    )
    ov2 = compute_50m_match_override_anatomy(
        recs2, match_id=MATCH50M_2_ID, n_boot=200, n_perm=500, seed=43
    )
    assert ov1["overrides_all"]["mean_delta_cp_override"] > 0.0
    assert ov2["overrides_all"]["mean_delta_cp_override"] < 0.0
    assert set(ov1["overrides_by_entropy_quartile"].keys()) == {"Q1", "Q2", "Q3", "Q4"}

    contrast = compute_50m_cross_match_contrast(
        {MATCH50M_1_ID: recs1, MATCH50M_2_ID: recs2}, n_boot=200, n_perm=500, seed=99
    )
    assert contrast["ply_level"]["diff"] > 0.0

    fg1, _ = compute_50m_full_game_autopsy(
        g1, eval1, match_id=MATCH50M_1_ID, n_boot=200, n_perm=500, seed=77
    )
    assert fg1["n_games"] == 4
    assert fg1["missing_fens"] == 0


def test_audit_h2h_pgn_forensic(tmp_path: Path) -> None:
    g1 = chess.pgn.Game()
    g1.headers["PairIndex"] = "0"
    g1.headers["White"] = f"ChessFM-v2-{H2H256_ARM_A_TOKEN}"
    g1.headers["Black"] = f"ChessFM-v2-{H2H256_ARM_B_TOKEN}"
    g1.headers["Result"] = "0-1"
    node: chess.pgn.GameNode = g1
    for uci in ["f2f3", "e7e5", "g2g4", "d8h4"]:
        node = node.add_variation(chess.Move.from_uci(uci))

    g2 = chess.pgn.Game()
    g2.headers["PairIndex"] = "0"
    g2.headers["White"] = f"ChessFM-v2-{H2H256_ARM_B_TOKEN}"
    g2.headers["Black"] = f"ChessFM-v2-{H2H256_ARM_A_TOKEN}"
    g2.headers["Result"] = "0-1"
    node2: chess.pgn.GameNode = g2
    for uci in ["f2f3", "e7e5", "g2g4", "d8h4"]:
        node2 = node2.add_variation(chess.Move.from_uci(uci))

    pgn_path = tmp_path / "h2h.pgn"
    pgn_path.write_text(f"{g1}\n\n{g2}\n", encoding="utf-8")
    aud = audit_h2h_pgn_forensic(pgn_path)
    assert aud["passed"] is True
    assert aud["games_replayed"] == 2
    assert aud["wins_a"] == 1
    assert aud["losses_a"] == 1
    assert aud["illegal_moves"] == 0
    assert aud["forced_draws"] == 0


def test_pool_h2h256_chunks_dedup_and_sprt() -> None:
    chunk_a = {
        "claim_draw_true_count": 0,
        "stats": {"total_games": 4, "wins_p1": 0, "draws": 1, "losses_p1": 3, "score_p1": 0.5},
        "pair_records": [
            {
                "pair_idx": 0,
                "score_p1_as_white": 0.0,
                "score_p1_as_black": 0.0,
                "plies_w": 60,
                "plies_b": 70,
            },
            {
                "pair_idx": 1,
                "score_p1_as_white": 0.5,
                "score_p1_as_black": 0.0,
                "plies_w": 80,
                "plies_b": 90,
            },
        ],
    }
    # Deliberately include duplicate pair_idx=1 to test dedup
    chunk_b = {
        "claim_draw_true_count": 0,
        "stats": {"total_games": 4, "wins_p1": 1, "draws": 1, "losses_p1": 2, "score_p1": 1.5},
        "pair_records": [
            {
                "pair_idx": 1,
                "score_p1_as_white": 0.5,
                "score_p1_as_black": 0.0,
                "plies_w": 80,
                "plies_b": 90,
            },
            {
                "pair_idx": 2,
                "score_p1_as_white": 1.0,
                "score_p1_as_black": 0.0,
                "plies_w": 50,
                "plies_b": 50,
            },
        ],
    }
    pooled = pool_h2h256_chunks([("c1", chunk_a), ("c2", chunk_b)], n_boot=200, n_perm=500, seed=7)
    assert pooled["total_pairs"] == 3
    assert pooled["total_games"] == 6
    assert pooled["duplicate_pair_indices_dropped"] == [1]
    assert pooled["pentanomial"] == {"LL": 1, "LD": 1, "WL_DD": 1, "WD": 0, "WW": 0}
    assert pooled["wins_p1"] == 1
    assert pooled["draws"] == 1
    assert pooled["losses_p1"] == 4
    assert pooled["bt_elo_delta"]["elo"] < 0.0
    assert pooled["pentanomial_sprt_0_50"]["llr"] < 0.0


def test_end_to_end_interp26_report_and_hygiene(tmp_path: Path) -> None:
    pgn1, jsonl1, eval1, nat1 = _write_synthetic_50m_match(tmp_path, MATCH50M_1_ID)
    pgn2, jsonl2, eval2, nat2 = _write_synthetic_50m_match(tmp_path, MATCH50M_2_ID)
    g1, t1, a1 = parse_50m_match_pgn_and_telemetry(pgn1, jsonl1, match_id=MATCH50M_1_ID)
    g2, t2, a2 = parse_50m_match_pgn_and_telemetry(pgn2, jsonl2, match_id=MATCH50M_2_ID)

    # Use separate eval_maps? Build union ensuring all keys exist
    eval_union = {**eval2, **eval1}
    nat_union = {**nat2, **nat1}

    h2h_50m_mock = {
        "matches": {
            MATCH50M_1_ID: {
                "stats": {
                    "score_p1": 56.5,
                    "score_rate_p1": 0.565,
                    "wins_p1": 31,
                    "draws": 51,
                    "losses_p1": 18,
                    "pentanomial": {"LL": 1, "LD": 10, "WL_DD": 19, "WD": 15, "WW": 5},
                    "bt_elo_delta": {"elo": 45.42, "ci_low": -3.47, "ci_high": 92.55},
                    "opening_pair_permutation": {"p_two_sided": 0.085},
                    "pentanomial_sprt_0_50": {"llr": 1.7685, "decision": "inconclusive"},
                }
            },
            MATCH50M_2_ID: {
                "stats": {
                    "score_p1": 16.0,
                    "score_rate_p1": 0.16,
                    "wins_p1": 4,
                    "draws": 24,
                    "losses_p1": 72,
                    "pentanomial": {"LL": 30, "LD": 12, "WL_DD": 6, "WD": 2, "WW": 0},
                    "bt_elo_delta": {"elo": -288.06, "ci_low": -350.0, "ci_high": -220.0},
                    "opening_pair_permutation": {"p_two_sided": 0.0001},
                    "pentanomial_sprt_0_50": {"llr": -7.3574, "decision": "H0_accepted"},
                }
            },
        }
    }

    report = run_interp26_analysis(
        {MATCH50M_1_ID: g1, MATCH50M_2_ID: g2},
        {MATCH50M_1_ID: t1, MATCH50M_2_ID: t2},
        {MATCH50M_1_ID: a1, MATCH50M_2_ID: a2},
        eval_union,
        nat_union,
        h2h_50m_summary=h2h_50m_mock,
        n_boot=200,
        n_perm=500,
        seed=123,
    )
    summary = build_compact_interp26_summary(report)
    assert report["repo_root"] == "."
    assert summary["repo_root"] == "."
    assert report["integrity_audits"]["hygiene_passed"] is True
    assert verify_no_forbidden_paths(report) == []
    assert verify_no_nan_inf(report) == []
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []
    assert set(report["part1_50m_override_anatomy"]["by_match"].keys()) == set(MATCH50M_ORDER)

    # Also test cross-scale helper without interp25_summary
    cs = compute_cross_scale_1m_vs_50m_comparison(
        None,
        h2h_50m_mock,
        report["part1_50m_override_anatomy"]["by_match"],
        report["part2_50m_full_game_autopsy"],
    )
    assert cs["scale_1m"] is None
    assert cs["scale_50m"]["specificity_gap_elo_procrustes_minus_haar"] == pytest.approx(333.48)


def test_real_interp26_outputs_if_present() -> None:
    """Validate real generated INTERP #26 JSON reports when present on disk."""
    summary_path = REPO_ROOT / "results" / "phase20_interp26" / "interp26_summary.json"
    report_path = REPO_ROOT / "results" / "phase20_interp26" / "interp26_report.json"
    if not summary_path.exists():
        pytest.skip("INTERP #26 summary not yet generated")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert summary["repo_root"] == "."
    assert report["repo_root"] == "."
    assert summary["hygiene_passed"] is True
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []
    assert verify_no_forbidden_paths(report) == []
    assert verify_no_nan_inf(report) == []
    assert summary["totals"]["platos_50m_games"] == 200
    assert summary["totals"]["platos_50m_plies"] == 15166
    assert summary["totals"]["missing_sf_fens"] == 0
    assert summary["totals"]["missing_native_policy_fens"] == 0
    assert summary["totals"]["all_alignment_checks_passed"] is True
    assert summary["part4_h2h256_pooled_closure"]["total_games"] == 84
    assert summary["part4_h2h256_pooled_closure"]["total_pairs"] == 42
