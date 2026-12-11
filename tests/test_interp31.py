"""Unit tests for INTERP #31: Live 200g MoveSq-Gated Plato's Key 50M & 60g H2H-256 #4 Forensics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import chess
import chess.pgn
import pytest

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp31 import (
    ALWAYS_ON_MATCH1_ID,
    MOVESQ_ARM_A_ID,
    MOVESQ_MATCH1_ID,
    MOVESQ_MATCH2_ID,
    analyze_movesq_ply_telemetry,
    analyze_zero_ll_and_color_asymmetry,
    build_compact_interp31_summary,
    compute_pair_pool_statistics,
    exact_fisher_one_sided_less,
    exact_hypergeometric_pmf,
    exact_mcnemar_two_sided,
    forensic_replay_pgn,
    pool_200g_platos_key_50m_vs_native,
    pool_h2h256_pln_chunks,
    reconcile_live_vs_static_gating,
)


def _write_synthetic_pgn(path: Path, games_spec: list[dict[str, object]]) -> None:
    chunks: list[str] = []
    for spec in games_spec:
        g = chess.pgn.Game()
        g.headers["Event"] = "SyntheticTest"
        g.headers["White"] = str(spec["white"])
        g.headers["Black"] = str(spec["black"])
        g.headers["Result"] = str(spec["result"])
        g.headers["PairIndex"] = str(spec["pair_idx"])
        g.headers["Round"] = str(spec["round"])
        node = g
        board = g.board()
        for uci in spec["moves"]:  # type: ignore[union-attr]
            mv = chess.Move.from_uci(str(uci))
            assert mv in board.legal_moves
            board.push(mv)
            node = node.add_variation(mv)
        chunks.append(str(g))
    path.write_text("\n\n".join(chunks) + "\n", encoding="utf-8")


class TestExactDiscreteStats:
    def test_hypergeometric_and_fisher_zero_ll(self) -> None:
        # 30 pairs, 9 White losses, 14 Black losses -> P(LL = 0) = C(21,14) / C(30,14)
        expected = math.comb(21, 14) / math.comb(30, 14)
        assert exact_hypergeometric_pmf(0, 30, 14, 9) == pytest.approx(expected, rel=1e-12)
        assert exact_fisher_one_sided_less(0, 9, 14, 7) == pytest.approx(expected, rel=1e-12)
        # Out-of-range returns 0.0
        assert exact_hypergeometric_pmf(-1, 10, 5, 5) == 0.0
        assert exact_hypergeometric_pmf(6, 10, 5, 5) == 0.0

    def test_mcnemar_two_sided(self) -> None:
        assert exact_mcnemar_two_sided(0, 0) == 1.0
        assert exact_mcnemar_two_sided(5, 5) == pytest.approx(1.0)
        # 9 vs 14 discordant pairs
        p = exact_mcnemar_two_sided(9, 14)
        assert 0.35 < p < 0.45


class TestForensicReplayPgn:
    def test_valid_color_balanced_pgn_passes(self, tmp_path: Path) -> None:
        pgn_path = tmp_path / "valid.pgn"
        # Game 1: Fool's mate (0-1), Arm A as Black wins
        # Game 2: Threefold repetition (1/2-1/2), Arm A as White draws
        threefold_moves = [
            "g1f3",
            "g8f6",
            "f3g1",
            "f6g8",
            "g1f3",
            "g8f6",
            "f3g1",
            "f6g8",
        ]
        _write_synthetic_pgn(
            pgn_path,
            [
                {
                    "white": "Opponent",
                    "black": "ArmA-Token",
                    "result": "0-1",
                    "pair_idx": 0,
                    "round": "1.2",
                    "moves": ["f2f3", "e7e5", "g2g4", "d8h4"],
                },
                {
                    "white": "ArmA-Token",
                    "black": "Opponent",
                    "result": "1/2-1/2",
                    "pair_idx": 0,
                    "round": "1.1",
                    "moves": threefold_moves,
                },
            ],
        )
        audit = forensic_replay_pgn(pgn_path, arm_a_token="ArmA-Token", expected_games=2)
        assert audit["passed"] is True
        assert audit["total_pgn_games_replayed"] == 2
        assert audit["color_balanced"] is True
        assert audit["illegal_moves"] == 0
        assert audit["forced_twofold_draws"] == 0
        assert audit["result_mismatches"] == 0
        assert audit["termination_counts"] == {
            "checkmate": 1,
            "threefold_repetition_actual": 1,
        }

    def test_result_mismatch_and_forced_draw_detected(self, tmp_path: Path) -> None:
        pgn_path = tmp_path / "bad.pgn"
        _write_synthetic_pgn(
            pgn_path,
            [
                {
                    "white": "ArmA-Token",
                    "black": "Opponent",
                    "result": "1/2-1/2",
                    "pair_idx": 0,
                    "round": "1.1",
                    "moves": ["g1f3", "g8f6", "f3g1", "f6g8"],  # only twofold!
                },
                {
                    "white": "Opponent",
                    "black": "ArmA-Token",
                    "result": "1-0",  # wrong: Black delivered checkmate!
                    "pair_idx": 0,
                    "round": "1.2",
                    "moves": ["f2f3", "e7e5", "g2g4", "d8h4"],
                },
            ],
        )
        audit = forensic_replay_pgn(pgn_path, arm_a_token="ArmA-Token", expected_games=2)
        assert audit["passed"] is False
        assert audit["forced_twofold_draws"] == 1
        assert audit["result_mismatches"] == 2


class TestPoolingAndTelemetry:
    def test_pool_200g_platos_key_50m_vs_native(self) -> None:
        ao_pairs = [
            {
                "pair_idx": i,
                "score_p1_as_white": 1.0,
                "score_p1_as_black": 0.5,
                "plies_w": 80,
                "plies_b": 84,
            }
            for i in range(6)
        ]
        mq_pairs = [
            {
                "pair_idx": i,
                "score_p1_as_white": 0.5,
                "score_p1_as_black": 0.5,
                "plies_w": 76,
                "plies_b": 80,
            }
            for i in range(6)
        ]
        ao_sum = {"matches": {ALWAYS_ON_MATCH1_ID: {"pair_records": ao_pairs}}}
        mq_sum = {"matches": {MOVESQ_MATCH1_ID: {"pair_records": mq_pairs}}}

        res = pool_200g_platos_key_50m_vs_native(ao_sum, mq_sum, n_boot=200, n_perm=1000, seed=42)
        pooled = res["pooled"]
        assert pooled["total_pairs"] == 12
        assert pooled["total_games"] == 24
        assert pooled["wins_p1"] == 6
        assert pooled["draws"] == 18
        assert pooled["losses_p1"] == 0
        assert pooled["pentanomial"] == {"LL": 0, "LD": 0, "WL_DD": 6, "WD": 6, "WW": 0}
        assert res["shared_opening_arm_contrast"]["n_shared_openings"] == 6
        assert res["shared_opening_arm_contrast"]["diff_movesq_minus_always_on"] == pytest.approx(
            -0.25
        )

    def test_movesq_telemetry_and_reconciliation(self, tmp_path: Path) -> None:
        jsonl_path = tmp_path / "plies.jsonl"
        tau = 0.60
        rows = [
            {
                "pair_idx": 0,
                "round": "1.1",
                "ply": 1,
                "player_id": MOVESQ_ARM_A_ID,
                "triggered": True,
                "move_uci": "e2e4",
                "native_move_uci": "d2d4",
                "overrode_move": True,
                "d_plat_move_sq": 0.72,
                "donor_calls": 1,
                "elapsed_ms": 900.0,
            },
            {
                "pair_idx": 0,
                "round": "1.1",
                "ply": 2,
                "player_id": "native_loop50m_r8",
                "triggered": False,
                "move_uci": "e7e5",
                "native_move_uci": "e7e5",
                "overrode_move": False,
                "donor_calls": 0,
                "elapsed_ms": 600.0,
            },
            {
                "pair_idx": 0,
                "round": "1.1",
                "ply": 3,
                "player_id": MOVESQ_ARM_A_ID,
                "triggered": False,
                "move_uci": "g1f3",
                "native_move_uci": "g1f3",
                "overrode_move": False,
                "d_plat_move_sq": 0.51,
                "donor_calls": 1,
                "elapsed_ms": 800.0,
            },
        ]
        jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        pgn_games = [{"pair_idx": 0, "round": "1.1", "moves_uci": ["e2e4", "e7e5", "g1f3"]}]
        telem = analyze_movesq_ply_telemetry(
            jsonl_path, tau_move_sq=tau, player_a_id=MOVESQ_ARM_A_ID, pgn_games=pgn_games
        )
        assert telem["arm_a_moves"] == 2
        assert telem["arm_a_trigger_rate"] == pytest.approx(0.5)
        assert telem["arm_a_override_rate"] == pytest.approx(0.5)
        assert telem["arm_a_conditional_override_rate_given_triggered"] == pytest.approx(1.0)
        assert telem["trigger_threshold_mismatches"] == 0
        assert telem["arm_a_overrode_when_untriggered"] == 0
        assert telem["pgn_alignment"]["exact_1to1_match"] is True

        ao_sum = {
            "matches": {
                ALWAYS_ON_MATCH1_ID: {
                    "stats": {"bt_elo_delta": {"elo": 45.42}},
                    "forensic_pgn_audit": {
                        "total_pgn_games_replayed": 100,
                        "mean_plies": 83.0,
                        "termination_counts": {"checkmate": 49, "threefold_repetition_actual": 47},
                    },
                }
            }
        }
        mq_sum = {
            "tau_move_sq": tau,
            "calibration_and_procrustes_fit": {
                "gate_calibration": {
                    "retention_q": 0.5,
                    "override_d_move_sq_mean": 0.59,
                    "tau_move_sq_all_boards_q50": 0.615,
                }
            },
            "matches": {
                MOVESQ_MATCH1_ID: {
                    "stats": {"bt_elo_delta": {"elo": 31.35}},
                    "forensic_pgn_audit": {
                        "total_pgn_games_replayed": 100,
                        "mean_plies": 82.3,
                        "termination_counts": {"checkmate": 51, "threefold_repetition_actual": 44},
                    },
                },
                MOVESQ_MATCH2_ID: {
                    "stats": {
                        "score_p1": 48.0,
                        "bt_elo_delta": {"elo": -13.9},
                        "opening_pair_permutation": {"p_two_sided": 0.675},
                        "pentanomial_sprt_0_50": {"llr": -3.0, "decision": "H0_reject"},
                    },
                    "forensic_pgn_audit": {
                        "total_pgn_games_replayed": 100,
                        "mean_plies": 87.1,
                        "termination_counts": {"checkmate": 48, "threefold_repetition_actual": 40},
                    },
                },
            },
        }
        rec = reconcile_live_vs_static_gating(
            ao_sum, mq_sum, telem, telem, always_on_override_rate=0.117
        )
        assert rec["override_and_elo_reconciliation"][
            "observed_live_elo_retention_ratio"
        ] == pytest.approx(31.35 / 45.42)
        assert len(rec["reconciliation_mechanisms"]) == 3


class TestH2H256PlnAndZeroLL:
    def test_chunk_dedup_and_zero_ll_autopsy(self) -> None:
        # Build synthetic 30-pair dataset matching exact PLN R=12 marginals:
        # (0.5, 0.0) x 11, (0.0, 0.5) x 7, (0.5, 0.5) x 5, (1.0, 0.0) x 3,
        # (0.0, 1.0) x 2, (1.0, 0.5) x 1, (0.5, 1.0) x 1 -> LL=0, W_loss=9, B_loss=14
        specs = (
            [(0.5, 0.0)] * 11
            + [(0.0, 0.5)] * 7
            + [(0.5, 0.5)] * 5
            + [(1.0, 0.0)] * 3
            + [(0.0, 1.0)] * 2
            + [(1.0, 0.5)] * 1
            + [(0.5, 1.0)] * 1
        )
        assert len(specs) == 30
        pair_records = [
            {
                "pair_idx": i,
                "score_p1_as_white": sw,
                "score_p1_as_black": sb,
                "plies_w": 96,
                "plies_b": 100,
            }
            for i, (sw, sb) in enumerate(specs)
        ]
        games = []
        for pr in pair_records:
            games.append(
                {
                    "pair_idx": pr["pair_idx"],
                    "round": f"{pr['pair_idx'] + 1}.1",
                    "player_a_color": "white",
                    "result": "1/2-1/2",
                    "player_a_score": pr["score_p1_as_white"],
                    "plies": 96,
                    "termination": "threefold_repetition_actual",
                }
            )
            games.append(
                {
                    "pair_idx": pr["pair_idx"],
                    "round": f"{pr['pair_idx'] + 1}.2",
                    "player_a_color": "black",
                    "result": "1-0",
                    "player_a_score": pr["score_p1_as_black"],
                    "plies": 100,
                    "termination": "checkmate",
                }
            )

        # Duplicate pair_idx=0 across chunks to verify dedup
        c1 = {"pair_records": pair_records[:15], "games": games[:30], "stats": {"total_games": 30}}
        c2 = {
            "pair_records": [pair_records[0], *pair_records[15:]],
            "games": games[30:],
            "stats": {"total_games": 32},
        }
        pooled = pool_h2h256_pln_chunks([("c1", c1), ("c2", c2)], n_boot=200, n_perm=1000, seed=7)
        assert pooled["total_pairs"] == 30
        assert pooled["total_games"] == 60
        assert pooled["duplicate_pair_indices_dropped"] == [0]
        assert pooled["pentanomial"] == {"LL": 0, "LD": 18, "WL_DD": 10, "WD": 2, "WW": 0}
        assert pooled["pentanomial_sprt_0_50"]["decision"] == "H0_accepted"

        base_summary = {
            "part4_h2h256_pooled_closure": {
                "total_pairs": 42,
                "total_games": 84,
                "wins_p1": 15,
                "draws": 33,
                "losses_p1": 36,
                "score_rate_p1": 0.375,
                "pentanomial": {"LL": 7, "LD": 16, "WL_DD": 13, "WD": 3, "WW": 3},
                "bt_elo_delta": {"elo": -88.74, "ci_low": -149.16, "ci_high": -29.02},
                "pentanomial_sprt_0_50": {"llr": -4.88, "decision": "H0_accepted"},
            }
        }
        zll = analyze_zero_ll_and_color_asymmetry(pooled, base_summary, n_perm=1000, seed=9)
        cs = zll["pln_r12_color_split"]
        assert cs["white"]["wins"] == 4
        assert cs["white"]["draws"] == 17
        assert cs["white"]["losses"] == 9
        # Regression check: black draws must be 13, NOT shadowed by base_r8 draws (33)
        assert cs["black"]["wins"] == 3
        assert cs["black"]["draws"] == 13
        assert cs["black"]["losses"] == 14
        assert cs["wl_dd_breakdown"] == {"WL": 5, "DD": 5}

        anti = zll["within_pair_loss_anticorrelation"]
        assert anti["expected_ll_under_independence"] == pytest.approx(4.2, abs=1e-4)
        assert anti["exact_hypergeometric_p_ll_eq_0"] < 0.001
        assert anti["phi_correlation"] < -0.5

        dl_fisher = zll["pln_r12_vs_base_r8_comparison"]["double_loss_fisher_exact"]
        assert dl_fisher["pln_ll_fraction"] == "0/30"
        assert dl_fisher["base_r8_ll_fraction"] == "7/42"
        assert dl_fisher["p_two_sided"] < 0.05
        assert dl_fisher["significant_at_0_05"] is True

    def test_compact_summary_hygiene(self) -> None:
        stats = compute_pair_pool_statistics(
            [{"score_p1_as_white": 1.0, "score_p1_as_black": 0.5, "plies_w": 80, "plies_b": 80}],
            opponent_name="native",
            n_boot=50,
            n_perm=100,
            seed=1,
        )
        fake_report = {
            "experiment": "INTERP #31",
            "hygiene": {"all_passed": True},
            "forensic_pgn_audits": {
                "movesq_match1": {"passed": True},
                "movesq_match2": {"passed": True},
                "h2h256_pln_60g": {"all_chunks_passed": True},
            },
            "part1_pooled_200g_platos_key_50m": {"pooled": stats},
            "part2_live_vs_static_gating": {
                "match1_telemetry": {
                    "arm_a_trigger_rate": 0.7,
                    "arm_a_override_rate": 0.07,
                    "d_plat_move_sq_all": {"mean": 0.62},
                },
                "match2_telemetry": {
                    "arm_a_trigger_rate": 0.7,
                    "arm_a_override_rate": 0.066,
                    "d_plat_move_sq_all": {"mean": 0.62},
                },
                "reconciliation": {
                    "calibration_vs_live_distribution": {"tau_move_sq": 0.591},
                    "override_and_elo_reconciliation": {},
                    "termination_and_length_breakdown": {},
                },
            },
            "part3_h2h256_pln_r12_60g": {
                **stats,
                "chunks_included": ["c1"],
                "duplicate_pair_indices_dropped": [],
                "termination_summary": {"counts": {"checkmate": 2}, "mean_plies": 80.0},
            },
            "part3_zero_ll_and_color_asymmetry": {
                "pln_r12_color_split": {},
                "within_pair_loss_anticorrelation": {},
                "pln_r12_vs_base_r8_comparison": {
                    "double_loss_fisher_exact": {},
                    "draw_rate_fisher_p_two": 0.5,
                    "bt_elo_diff_pln_minus_base": -6.2,
                },
            },
            "artifacts": {"repo_root": "."},
        }
        summary = build_compact_interp31_summary(fake_report)
        assert summary["repo_root"] == "."
        verify_no_forbidden_paths(summary)
        verify_no_nan_inf(summary)
