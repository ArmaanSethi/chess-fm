"""Unit tests for INTERP #39 (TPU P1B Benchmark + Pooled 400g Safety CB Closure)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import numpy as np
import pytest

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp39 import (
    EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES,
    PRIOR_STRICT_FIDE_GAMES,
    PROBE_ARM_ORDER,
    analyze_interp39_probe_300,
    analyze_safety_cb_400g_closure,
    build_compact_interp39_summary,
    compare_model_arms,
    compute_gate_k6_parity_metrics,
    evaluate_single_model_arm,
    pool_platonic_vs_entropy_200g,
    summarize_tpu_training_and_eval,
)

# ---------------------------------------------------------------------------
# 1. Gate K6 parity & TPU summary tests
# ---------------------------------------------------------------------------


def test_gate_k6_parity_exact_and_near_match() -> None:
    rng = np.random.default_rng(7)
    ref_pol = rng.normal(size=(2, 1858))
    ref_wdl = rng.normal(size=(2, 3))
    ref_hl = rng.normal(size=(2, 128))
    ref_mlh = rng.normal(size=(2, 1))
    ref_halt = np.array([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2]], dtype=np.float64)

    ref_data = {
        "policy_logits": ref_pol.tolist(),
        "wdl_logits": ref_wdl.tolist(),
        "hl_gauss_logits": ref_hl.tolist(),
        "mlh": ref_mlh.tolist(),
        "halt_probs": ref_halt.tolist(),
        "num_loops": 8,
    }
    pt_outputs = {
        "policy_logits": ref_pol + 1e-6,
        "wdl_logits": ref_wdl - 2e-7,
        "hl_gauss_logits": ref_hl + 5e-7,
        "mlh": ref_mlh,
        "halt_probs": ref_halt,
    }
    res = compute_gate_k6_parity_metrics(
        pt_outputs,
        ref_data,
        checkpoint_rel="ckpt/best.safetensors",
        ref_logits_rel="ckpt/best_ref_logits.json",
        preset="loop_1m",
        param_count=928291,
        weights_finite=True,
    )
    assert res["passed"] is True
    assert res["top1_agreement"] == 1.0
    assert res["policy_kl"] < 1e-10
    assert res["max_abs_diff"] == pytest.approx(1e-6, rel=1e-3)
    assert res["ref_num_loops"] == 8
    assert res["param_count"] == 928291


def test_gate_k6_parity_detects_mismatch_and_nonfinite() -> None:
    ref_pol = np.zeros((2, 10), dtype=np.float64)
    ref_pol[0, 3] = 5.0
    ref_pol[1, 7] = 5.0
    pt_bad = ref_pol.copy()
    pt_bad[0, 1] = 10.0  # flips top-1 and causes large KL
    res = compute_gate_k6_parity_metrics(
        {"policy_logits": pt_bad},
        {"policy_logits": ref_pol.tolist(), "num_loops": 8},
        checkpoint_rel="ckpt/best.safetensors",
        ref_logits_rel="ckpt/ref.json",
        preset="loop_1m",
        param_count=100,
    )
    assert res["passed"] is False
    assert res["top1_agreement"] == 0.5
    assert res["policy_kl"] > 1.0

    pt_nan = ref_pol.copy()
    pt_nan[0, 0] = np.nan
    res_nan = compute_gate_k6_parity_metrics(
        {"policy_logits": pt_nan},
        {"policy_logits": ref_pol.tolist()},
        checkpoint_rel="ckpt/best.safetensors",
        ref_logits_rel="ckpt/ref.json",
        preset="loop_1m",
        param_count=100,
    )
    assert res_nan["passed"] is False
    assert res_nan["outputs_finite"] is False


def test_summarize_tpu_training_and_eval() -> None:
    session = {
        "commit_sha": "abc123",
        "total_elapsed_sec": 28000.0,
        "stage0_preflight_pytest": {"passed": True},
        "stage1_loop1m_scale_pln_eval": {
            "platonic_distill_enabled": True,
            "platonic_calibration": {"r_align": 8, "max_orthogonality_error": 3.3e-14},
            "stage_1a_scale": {
                "train_state": {
                    "step": 10127,
                    "best_val_loss": 3.89,
                    "platonic_weight": 0.25,
                    "platonic_kl_weight": 0.1,
                }
            },
            "stage_1b_pln": {
                "train_state": {
                    "step": 801,
                    "best_val_loss": 3.81,
                    "pln_min_loops": 4,
                    "pln_max_loops": 16,
                }
            },
        },
        "stage2_loop50m_scale_eval": {
            "stage_2a_scale": {
                "train_state": {
                    "step": 42000,
                    "total_steps": 42000,
                    "best_val_loss": 3.31,
                    "stopped_for_budget": False,
                },
                "last_pos_per_sec": 5957.0,
            }
        },
    }
    eval_1m = {
        "preset": "loop_1m",
        "compute_dtype": "float32",
        "num_tpu_devices": 8,
        "puzzles_total": 10000,
        "puzzles_accuracy_pct_by_loop": {"1": 48.38, "8": 68.39},
        "puzzles_elo_by_loop": {"1": 1391.5, "8": 1750.88},
        "val_top1_pct_by_loop": {"1": 39.43, "8": 49.145},
        "val_full_by_loop": {"8": {"num_positions": 100000, "top1_pct": 50.01, "top5_pct": 89.5}},
    }
    eval_50m = {
        "preset": "loop_50m",
        "compute_dtype": "bfloat16",
        "num_tpu_devices": 8,
        "puzzles_total": 10000,
        "puzzles_accuracy_pct_by_loop": {"1": 69.87, "8": 83.22},
        "puzzles_elo_by_loop": {"1": 1780.86, "8": 2090.76},
        "val_top1_pct_by_loop": {"1": 48.47, "8": 56.545},
        "val_full_by_loop": {
            "8": {"num_positions": 100000, "top1_pct": 56.701, "top5_pct": 92.814}
        },
    }
    out = summarize_tpu_training_and_eval(session, eval_1m, eval_50m)
    assert out["stage0_preflight_passed"] is True
    assert out["loop_1m_scaled_pln"]["eval"]["best_puzzle_loop"] == 8
    assert out["loop_1m_scaled_pln"]["eval"]["best_puzzle_elo"] == pytest.approx(1750.88)
    assert out["loop_50m_scaled"]["eval"]["best_puzzle_accuracy_pct"] == pytest.approx(83.22)
    verify_no_forbidden_paths(out)
    verify_no_nan_inf(out)


# ---------------------------------------------------------------------------
# 2. 300-position policy & value probe tests
# ---------------------------------------------------------------------------


def _make_synthetic_arm(
    n: int,
    *,
    acpl_base: float,
    brier_noise: float,
    sf_exp: np.ndarray,
    move_prefix: str,
    rng: np.random.Generator,
) -> dict[str, Any]:
    cp = np.clip(rng.normal(acpl_base, 15.0, size=n), 0.0, 500.0)
    wdl = np.clip(sf_exp + rng.normal(0.0, brier_noise, size=n), 0.0, 1.0)
    hl = np.clip(sf_exp + rng.normal(0.0, brier_noise * 0.9, size=n), 0.0, 1.0)
    moves = [f"{move_prefix}{i % 3}" for i in range(n)]
    return {
        "top1_cp_loss": cp,
        "top1_moves_uci": moves,
        "wdl_expected": wdl,
        "hl_expected": hl,
    }


def test_evaluate_and_compare_probe_300_synthetic() -> None:
    rng = np.random.default_rng(42)
    n = 60
    phases = ["opening"] * 20 + ["middlegame"] * 20 + ["endgame"] * 20
    sf_exp = rng.uniform(0.2, 0.8, size=n)
    positions = [
        {
            "phase": phases[i],
            "sf_win_prob_mover": float(sf_exp[i]),
            "sf_cp_mover": 150.0 if i % 3 == 0 else 20.0,
        }
        for i in range(n)
    ]

    arms = {
        "prod_loop_1m_r8": _make_synthetic_arm(
            n, acpl_base=110.0, brier_noise=0.18, sf_exp=sf_exp, move_prefix="a", rng=rng
        ),
        "loop_1m_scaled_pln_r8": _make_synthetic_arm(
            n, acpl_base=65.0, brier_noise=0.11, sf_exp=sf_exp, move_prefix="b", rng=rng
        ),
        "loop_1m_scaled_pln_r12": _make_synthetic_arm(
            n, acpl_base=64.0, brier_noise=0.11, sf_exp=sf_exp, move_prefix="b", rng=rng
        ),
        "prod_loop_50m_r8": _make_synthetic_arm(
            n, acpl_base=48.0, brier_noise=0.09, sf_exp=sf_exp, move_prefix="c", rng=rng
        ),
        "loop_50m_scaled_r8": _make_synthetic_arm(
            n, acpl_base=28.0, brier_noise=0.05, sf_exp=sf_exp, move_prefix="d", rng=rng
        ),
        "dense_58m": _make_synthetic_arm(
            n, acpl_base=36.0, brier_noise=0.07, sf_exp=sf_exp, move_prefix="e", rng=rng
        ),
    }

    single = evaluate_single_model_arm(
        arms["loop_50m_scaled_r8"]["top1_cp_loss"],
        arms["loop_50m_scaled_r8"]["top1_moves_uci"],
        arms["loop_50m_scaled_r8"]["wdl_expected"],
        arms["loop_50m_scaled_r8"]["hl_expected"],
        sf_exp,
        phases,
        critical_mask=[i % 3 == 0 for i in range(n)],
    )
    assert single["n_positions"] == n
    assert single["policy"]["critical_ge_100cp"]["n_plies"] == 20

    cmp = compare_model_arms(
        arms["loop_1m_scaled_pln_r8"],
        arms["prod_loop_1m_r8"],
        sf_exp,
        n_boot=200,
        n_perm=400,
        seed=7,
    )
    assert cmp["acpl_diff_a_minus_b"]["mean_diff_a_minus_b"] < -20.0
    assert cmp["acpl_diff_a_minus_b"]["perm_p_two_sided"] < 0.01
    assert cmp["wdl_brier_diff_a_minus_b"]["mean_diff_a_minus_b"] < 0.0

    probe = analyze_interp39_probe_300(arms, positions, n_boot=200, n_perm=400, seed=11)
    assert set(probe["arms"].keys()) == set(PROBE_ARM_ORDER)
    assert probe["loop50m_scaled_vs_baselines"]["beats_dense_58m_policy_acpl"] is True
    assert probe["loop50m_scaled_vs_baselines"]["beats_dense_58m_wdl_brier"] is True
    assert probe["loop50m_scaled_vs_baselines"]["gap_recovery_vs_dense_58m_pct"] > 100.0
    verify_no_nan_inf(probe)


# ---------------------------------------------------------------------------
# 3. Pooled 200g Platonic-CB vs Entropy-CB & 400g closure tests
# ---------------------------------------------------------------------------


def _make_pair_match(
    pair_indices: list[int],
    *,
    win_rate_pairs: float,
    match_id: str,
) -> dict[str, Any]:
    games: list[dict[str, Any]] = []
    for k, pidx in enumerate(pair_indices):
        win_pair = k < int(round(len(pair_indices) * win_rate_pairs))
        # Game 1: A is White; Game 2: A is Black
        games.append(
            {
                "pair_idx": pidx,
                "round": f"{pidx + 1}.1",
                "player_a_color": "white",
                "player_a_score": 1.0 if win_pair else 0.5,
                "plies": 40,
                "termination": "checkmate" if win_pair else "threefold_repetition_actual",
            }
        )
        games.append(
            {
                "pair_idx": pidx,
                "round": f"{pidx + 1}.2",
                "player_a_color": "black",
                "player_a_score": 0.5,
                "plies": 42,
                "termination": "threefold_repetition_actual",
            }
        )
    return {
        "match_id": match_id,
        "player_a_id": "platonic_cb",
        "player_b_id": "entropy_cb",
        "games": games,
    }


def test_pool_platonic_vs_entropy_200g_disjoint_and_overlap_guard() -> None:
    p24_m = _make_pair_match(list(range(50)), win_rate_pairs=0.4, match_id="m1")
    p25_m = _make_pair_match(list(range(50, 100)), win_rate_pairs=0.5, match_id="m1")
    tel = {
        "total_ply_rows": 4000,
        "arm_a_plies": 2000,
        "arm_b_plies": 2000,
        "arm_a_triggered": 400,
        "arm_b_triggered": 410,
        "arm_a_donor_calls": 2000,
        "arm_b_donor_calls": 0,
        "arm_a_total_nodes": 14400,
        "arm_b_total_nodes": 14800,
    }
    pooled = pool_platonic_vs_entropy_200g(p24_m, p25_m, tel, tel, n_boot=200, n_perm=1000, seed=9)
    assert pooled["n_pairs_pooled"] == 100
    assert pooled["n_games_pooled"] == 200
    assert pooled["contiguous_0_to_99"] is True
    assert pooled["pair_index_overlap"] == 0
    assert pooled["stats"]["bt_elo_delta"]["elo"] > 0.0
    assert pooled["telemetry"]["arm_a_mean_nodes_per_move"] == pytest.approx(7.2)

    # Overlap must raise ValueError
    with pytest.raises(ValueError, match="Opening-pair overlap"):
        pool_platonic_vs_entropy_200g(p24_m, p24_m, tel, tel, n_boot=50, n_perm=100)


def _write_synthetic_checkmate_match(
    out_dir: Path,
    *,
    match_id: str,
    pair_indices: list[int],
    player_a_label: str,
    player_b_label: str,
    player_a_id: str,
    player_b_id: str,
) -> dict[str, Any]:
    """Write a valid strict-FIDE Fool's Mate PGN + matching JSONL for fast unit tests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pgn_path = out_dir / f"{match_id}.pgn"
    jsonl_path = out_dir / f"{match_id}_plies.jsonl"

    # Fool's Mate: 1. f3 e5 2. g4 Qh4# -> 0-1 (Black wins in 4 plies)
    fools_moves = ["f2f3", "e7e5", "g2g4", "d8h4"]
    games_meta: list[dict[str, Any]] = []
    pgn_chunks: list[str] = []
    jsonl_lines: list[str] = []

    for pidx in pair_indices:
        for game_slot, a_is_white in ((1, True), (2, False)):
            round_str = f"{pidx + 1}.{game_slot}"
            g = chess.pgn.Game()
            g.headers["Event"] = "Test"
            g.headers["White"] = player_a_label if a_is_white else player_b_label
            g.headers["Black"] = player_b_label if a_is_white else player_a_label
            g.headers["Round"] = round_str
            g.headers["PairIndex"] = str(pidx)
            g.headers["Result"] = "0-1"

            node = g
            board = chess.Board()
            for ply_idx, uci in enumerate(fools_moves):
                mv = chess.Move.from_uci(uci)
                mover_is_white = board.turn == chess.WHITE
                mover_id = player_a_id if (mover_is_white == a_is_white) else player_b_id
                node = node.add_variation(mv)
                board.push(mv)
                jsonl_lines.append(
                    json.dumps(
                        {
                            "pair_idx": pidx,
                            "round": round_str,
                            "ply": ply_idx + 1,
                            "player_id": mover_id,
                            "move_uci": uci,
                            "triggered": ply_idx == 0,
                            "donor_calls": 1 if mover_id == player_a_id else 0,
                            "nodes": 32 if ply_idx == 0 else 1,
                            "elapsed_ms": 5.0,
                        }
                    )
                )
            pgn_chunks.append(str(g))
            games_meta.append(
                {
                    "pair_idx": pidx,
                    "round": round_str,
                    "player_a_color": "white" if a_is_white else "black",
                    "player_a_score": 0.0 if a_is_white else 1.0,
                    "plies": 4,
                    "termination": "checkmate",
                }
            )

    pgn_path.write_text("\n\n".join(pgn_chunks) + "\n", encoding="utf-8")
    jsonl_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    return {
        "match_id": match_id,
        "player_a_id": player_a_id,
        "player_b_id": player_b_id,
        "player_a_label": player_a_label,
        "player_b_label": player_b_label,
        "games": games_meta,
    }


def test_analyze_safety_cb_400g_closure_and_compact_summary(tmp_path: Path) -> None:
    p24_dir = tmp_path / "p24"
    p25_dir = tmp_path / "p25"
    p24_m1 = _write_synthetic_checkmate_match(
        p24_dir,
        match_id="match1_platonic_cb_vs_entropy_cb",
        pair_indices=list(range(50)),
        player_a_label="Platonic-CB",
        player_b_label="Entropy-CB",
        player_a_id="platonic_cb",
        player_b_id="entropy_cb",
    )
    p24_m2 = _write_synthetic_checkmate_match(
        p24_dir,
        match_id="match2_platonic_cb_vs_uniform_mcts8",
        pair_indices=list(range(50)),
        player_a_label="Platonic-CB",
        player_b_label="Uniform-MCTS8",
        player_a_id="platonic_cb",
        player_b_id="uniform_mcts8",
    )
    p25_m1 = _write_synthetic_checkmate_match(
        p25_dir,
        match_id="match1_platonic_cb_vs_entropy_cb",
        pair_indices=list(range(50, 100)),
        player_a_label="Platonic-CB",
        player_b_label="Entropy-CB",
        player_a_id="platonic_cb",
        player_b_id="entropy_cb",
    )
    p25_m2 = _write_synthetic_checkmate_match(
        p25_dir,
        match_id="match2_platonic_cb_vs_haar_cb",
        pair_indices=list(range(50, 100)),
        player_a_label="Platonic-CB",
        player_b_label="Haar-CB",
        player_a_id="platonic_cb",
        player_b_id="haar_cb",
    )

    p24_summary = {"matches": {p24_m1["match_id"]: p24_m1, p24_m2["match_id"]: p24_m2}}
    p25_summary = {"matches": {p25_m1["match_id"]: p25_m1, p25_m2["match_id"]: p25_m2}}

    closure = analyze_safety_cb_400g_closure(
        p24_summary=p24_summary,
        p24_dir=p24_dir,
        p25_summary=p25_summary,
        p25_dir=p25_dir,
        seed=99,
    )
    ledger = closure["strict_fide_ledger"]
    assert ledger["prior_games"] == PRIOR_STRICT_FIDE_GAMES
    assert ledger["new_phase25_games"] == 200
    assert ledger["cumulative_strict_fide_games"] == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES
    assert ledger["cumulative_violations"] == 0
    assert ledger["matches_expected_7762"] is True

    # Build a full synthetic report and verify compact summary builder
    rng = np.random.default_rng(123)
    n = 30
    phases = ["opening"] * 10 + ["middlegame"] * 10 + ["endgame"] * 10
    sf_exp = rng.uniform(0.2, 0.8, size=n)
    positions = [{"phase": phases[i], "sf_win_prob_mover": float(sf_exp[i])} for i in range(n)]
    arms = {
        k: _make_synthetic_arm(
            n, acpl_base=40.0, brier_noise=0.1, sf_exp=sf_exp, move_prefix=k[0], rng=rng
        )
        for k in PROBE_ARM_ORDER
    }
    probe = analyze_interp39_probe_300(arms, positions, n_boot=100, n_perm=200, seed=5)
    report = {
        "schema_version": "interp39_v1",
        "repo_root": ".",
        "tpu_k6_parity": {
            "loop_1m_scaled_pln": {
                "passed": True,
                "param_count": 928291,
                "max_abs_diff": 2.67e-5,
                "policy_kl": 1.1e-11,
                "top1_agreement": 1.0,
                "ref_logits": "best_ref_logits.json",
            },
            "loop_50m_scaled": {
                "passed": True,
                "param_count": 40821387,
                "max_abs_diff": 1.78e-4,
                "policy_kl": 1.2e-10,
                "top1_agreement": 1.0,
                "ref_logits": "best_ref_logits.json",
            },
        },
        "tpu_training_and_eval": {
            "loop_1m_scaled_pln": {
                "eval": {
                    "best_puzzle_loop": 8,
                    "best_puzzle_accuracy_pct": 68.39,
                    "best_puzzle_elo": 1750.88,
                }
            },
            "loop_50m_scaled": {
                "eval": {
                    "best_puzzle_loop": 8,
                    "best_puzzle_accuracy_pct": 83.22,
                    "best_puzzle_elo": 2090.76,
                }
            },
        },
        "probe_300": probe,
        "safety_cb_400g": closure,
    }
    summary = build_compact_interp39_summary(report)
    assert summary["repo_root"] == "."
    assert summary["safety_cb_400g"]["strict_fide_ledger"]["cumulative_strict_fide_games"] == 7762
    verify_no_nan_inf(summary)
    verify_no_forbidden_paths(summary)
