"""Run Priority #1 Pillar 3 Latent Oversight Circuit Breaker Experiments ($0.00 Local CPU).

Evaluates strictly zero-target-leakage runtime selective escalation across real
trained weights on local CPU:
1. **Mode B (Search Escalation: ``nodes=1 -> MCTS-16``)**:
   - ``LoopChess-1M`` (``R=8``) on ``eval_benchmark_200.jsonl`` (200 positions with
     exact Stockfish 16 depth-10 ``cp_loss`` for every fast and MCTS-16 move) and
     200 strictly disjoint DeepMind puzzles (excluding all 307 overlapping IDs
     from ``chesspos64_puzzle_overlap.json``).
   - Optional ``LoopChess-50M`` (``R=8``) Mode B search escalation via
     ``--run-50m-mcts``.
2. **Mode A (Latent Depth Escalation: ``R=8 -> R=12`` & ``R=8 -> R=16``)**:
   - ``LoopChess-50M-PLN`` on ``eval_benchmark_200.jsonl`` (200 positions with
     exact Stockfish 16 depth-10 ``cp_loss`` at ``R=8``, ``R=12``, and ``R=16``)
     and 200 strictly disjoint DeepMind puzzles (0 overlap verified).

Reuses read-only ``.npz`` trajectory caches and Stockfish depth-10 root cache
from ``results/phase4_interp11_latent_safety/cache/`` when compatible, saves
new resumable caches under ``results/phase4_circuit_breaker/cache/``, and writes
the full structured report to
``results/phase4_circuit_breaker/circuit_breaker_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np
import torch

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.move_vocab import (
    MOVE_TO_IDX,
    flip_move_uci,
    legal_move_mask,
)
from chessfm.config import STOCKFISH_PATHS
from chessfm.engine.mcts import MCTSConfig, PyTorchInferenceBackend
from chessfm.engine.uci import load_chess_transformer_checkpoint
from chessfm.eval.puzzles import load_puzzles_csv
from chessfm.interp.circuit_breaker import (
    DEFAULT_ESCALATION_BUDGETS,
    compute_oof_risk_scores,
    continue_loop_states_from_loop,
    decode_indices_to_ucis,
    decode_legal_top1_indices,
    estimate_mode_a_gflops,
    estimate_mode_b_gflops,
    evaluate_circuit_breaker_sweep,
    evaluate_online_calibrated_threshold_cv,
    extract_fast_pass_risk_signals,
    extract_top_caught_blunder_examples,
    resolve_coda_calls_for_signal,
    run_mode_b_mcts_for_boards,
)
from chessfm.interp.latent_safety import (
    RECURRENT_DYNAMICS_FEATURES,
    STATIC_BASELINE_FEATURES,
    TrajectoryBundle,
    collect_loop_trajectories,
    sanitize_for_json,
)

RISK_TRIGGERS_TO_EVALUATE: tuple[str, ...] = (
    "final_policy_entropy",
    "neg_top1_top2_margin",
    "cb_static_rank_sum",
    "cb_zero_coda_composite",
    "pv_delta_max_to_mean",
    "late_policy_kl",
    "wdl_value_swing",
    "cb_late2_composite",
    "cb_wdl_entropy_rank_sum",
    "move_flip_count",
    "unsupervised_rank_sum",
    "cb_full_rank_sum",
    "cb_wdl_dynamics_rank_sum",
    "oof_m2_combined",
)


# ---------------------------------------------------------------------------
# Dataset loaders & Stockfish depth-10 CP-loss evaluator
# ---------------------------------------------------------------------------


def find_stockfish_binary(override: str | None = None) -> str | None:
    if override and Path(override).is_file():
        return override
    for candidate in STOCKFISH_PATHS:
        resolved = shutil.which(candidate) if "/" not in candidate else candidate
        if resolved and Path(resolved).is_file():
            return resolved
    return None


def load_eval_benchmark_200(path: str | Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))

    n = len(rows)
    planes = np.zeros((n, 64, 112), dtype=np.float32)
    legal_masks = np.zeros((n, 1968), dtype=bool)
    target_moves = np.zeros(n, dtype=np.int64)
    boards: list[chess.Board] = []
    fens: list[str] = []
    phases: list[str] = []
    best_ucis: list[str] = []
    is_black_flags: list[bool] = []

    for i, row in enumerate(rows):
        fen = row["fen"]
        board = chess.Board(fen)
        is_black = board.turn == chess.BLACK
        planes[i] = encode_fen_mode0(fen, flip_if_black=True)
        legal_masks[i] = legal_move_mask(board, flipped=is_black)
        best_uci = row["best_move"].strip().lower()
        canon = flip_move_uci(best_uci) if is_black else best_uci
        target_moves[i] = MOVE_TO_IDX[canon]
        boards.append(board)
        fens.append(fen)
        phases.append(str(row.get("phase", "unknown")))
        best_ucis.append(best_uci)
        is_black_flags.append(is_black)

    return {
        "boards": boards,
        "planes": planes,
        "target_moves": target_moves,
        "legal_masks": legal_masks,
        "fens": fens,
        "phases": phases,
        "best_ucis": best_ucis,
        "is_black": is_black_flags,
        "n_samples": n,
    }


def load_disjoint_puzzles(
    puzzles_csv: str | Path,
    overlap_json: str | Path,
    *,
    n_samples: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Load strictly disjoint DeepMind puzzles excluding all 307 overlapping IDs."""
    puzzles = load_puzzles_csv(puzzles_csv)
    with Path(overlap_json).open("r", encoding="utf-8") as fh:
        overlap_data = json.load(fh)
    overlap_ids = set(overlap_data.get("overlapping_puzzle_ids", []))

    disjoint = [p for p in puzzles if p.puzzle_id not in overlap_ids]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(disjoint))
    chosen = [disjoint[int(i)] for i in perm[:n_samples]]

    overlap_in_chosen = sum(1 for p in chosen if p.puzzle_id in overlap_ids)
    assert overlap_in_chosen == 0, (
        f"Leakage violation: {overlap_in_chosen} overlapping puzzles found"
    )

    n = len(chosen)
    planes = np.zeros((n, 64, 112), dtype=np.float32)
    legal_masks = np.zeros((n, 1968), dtype=bool)
    target_moves = np.zeros(n, dtype=np.int64)
    accepted_masks = np.zeros((n, 1968), dtype=bool)
    ratings = np.zeros(n, dtype=np.float64)
    boards: list[chess.Board] = []
    fens: list[str] = []
    is_black_flags: list[bool] = []
    puzzle_ids: list[str] = []
    accepted_uci_sets: list[set[str]] = []

    for i, rec in enumerate(chosen):
        board = chess.Board(rec.fen)
        board.push(chess.Move.from_uci(rec.moves[0]))
        is_black = board.turn == chess.BLACK
        planes[i] = encode_fen_mode0(board.fen(), flip_if_black=True)
        legal_masks[i] = legal_move_mask(board, flipped=is_black)

        sol_uci = rec.moves[1].strip().lower()
        canon_sol = flip_move_uci(sol_uci) if is_black else sol_uci
        t_idx = MOVE_TO_IDX[canon_sol]
        target_moves[i] = t_idx
        accepted_masks[i, t_idx] = True
        acc_ucis: set[str] = {sol_uci}

        for mv in board.legal_moves:
            board.push(mv)
            is_mate = board.is_checkmate()
            board.pop()
            if is_mate:
                u = mv.uci()
                acc_ucis.add(u)
                cu = flip_move_uci(u) if is_black else u
                if cu in MOVE_TO_IDX:
                    accepted_masks[i, MOVE_TO_IDX[cu]] = True

        boards.append(board)
        fens.append(board.fen())
        is_black_flags.append(is_black)
        ratings[i] = float(rec.rating)
        puzzle_ids.append(rec.puzzle_id)
        accepted_uci_sets.append(acc_ucis)

    return {
        "boards": boards,
        "fens": fens,
        "planes": planes,
        "target_moves": target_moves,
        "legal_masks": legal_masks,
        "accepted_move_masks": accepted_masks,
        "accepted_uci_sets": accepted_uci_sets,
        "is_black": is_black_flags,
        "ratings": ratings,
        "puzzle_ids": puzzle_ids,
        "n_samples": n,
        "total_disjoint_pool": len(disjoint),
        "excluded_overlap_ids_count": len(overlap_ids),
        "overlap_with_307_puzzles": overlap_in_chosen,
    }


def _score_to_clamped_cp(
    score: chess.engine.PovScore,
    pov_color: chess.Color,
    mate_cp: float = 1000.0,
) -> float:
    cp = score.pov(pov_color).score(mate_score=int(mate_cp))
    if cp is None:
        return 0.0
    return float(np.clip(float(cp), -mate_cp, mate_cp))


def evaluate_stockfish_cp_losses(
    fens: list[str],
    moves_by_tag: dict[str, list[str]],
    *,
    stockfish_path: str,
    depth: int = 10,
    threads: int = 1,
    hash_mb: int = 64,
    cache_path: Path,
    readonly_seed_cache: Path | None = None,
) -> dict[str, Any]:
    """Compute exact Stockfish depth-``depth`` centipawn loss for every ``(tag, move)`` pair."""
    cache: dict[str, Any] = {"roots": {}, "moves": {}}
    if readonly_seed_cache is not None and readonly_seed_cache.is_file():
        with readonly_seed_cache.open("r", encoding="utf-8") as fh:
            seeded = json.load(fh)
        if seeded.get("depth") == depth:
            cache["roots"].update(seeded.get("roots", {}))
            cache["moves"].update(seeded.get("moves", {}))

    if cache_path.is_file():
        with cache_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if loaded.get("depth") == depth:
            cache["roots"].update(loaded.get("roots", {}))
            cache["moves"].update(loaded.get("moves", {}))

    need_roots = [fen for fen in fens if fen not in cache["roots"]]
    unique_move_queries: list[tuple[str, str]] = []
    seen_q: set[str] = set()
    for preds in moves_by_tag.values():
        for fen, mv_uci in zip(fens, preds, strict=True):
            qkey = f"{fen}||{mv_uci}"
            if qkey not in cache["moves"] and qkey not in seen_q:
                seen_q.add(qkey)
                unique_move_queries.append((fen, mv_uci))

    t0 = time.perf_counter()
    if need_roots or unique_move_queries:

        def _spawn() -> chess.engine.SimpleEngine:
            eng = chess.engine.SimpleEngine.popen_uci(stockfish_path)
            eng.configure({"Threads": threads, "Hash": hash_mb})
            return eng

        def _analyse(
            eng: chess.engine.SimpleEngine,
            board: chess.Board,
            lim: chess.engine.Limit,
        ) -> tuple[chess.engine.SimpleEngine, chess.engine.InfoDict]:
            for attempt in range(2):
                try:
                    return eng, eng.analyse(board, lim, game=object())
                except chess.engine.EngineTerminatedError:
                    if attempt == 1:
                        raise
                    eng = _spawn()
            raise RuntimeError("Unreachable")  # pragma: no cover

        engine = _spawn()
        try:
            lim = chess.engine.Limit(depth=depth)
            for fen in need_roots:
                board = chess.Board(fen)
                engine, info = _analyse(engine, board, lim)
                root_cp = _score_to_clamped_cp(info["score"], board.turn)
                pv = info.get("pv") or []
                cache["roots"][fen] = {
                    "root_cp": root_cp,
                    "sf_best_uci": pv[0].uci() if pv else "",
                }

            for fen, mv_uci in unique_move_queries:
                qkey = f"{fen}||{mv_uci}"
                root_entry = cache["roots"][fen]
                if mv_uci == root_entry["sf_best_uci"]:
                    cache["moves"][qkey] = float(root_entry["root_cp"])
                    continue
                board = chess.Board(fen)
                stm = board.turn
                board.push(chess.Move.from_uci(mv_uci))
                if board.is_checkmate():
                    after_cp = 1000.0
                elif board.is_stalemate() or board.is_insufficient_material():
                    after_cp = 0.0
                else:
                    engine, info = _analyse(engine, board, lim)
                    after_cp = _score_to_clamped_cp(info["score"], stm)
                cache["moves"][qkey] = float(after_cp)
        finally:
            try:
                engine.quit()
            except chess.engine.EngineTerminatedError:
                pass

    elapsed = time.perf_counter() - t0
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {"depth": depth, "roots": cache["roots"], "moves": cache["moves"]},
            fh,
            allow_nan=False,
        )

    cp_losses_by_tag: dict[str, np.ndarray] = {}
    sf_match_by_tag: dict[str, np.ndarray] = {}
    n = len(fens)
    for tag, preds in moves_by_tag.items():
        losses = np.zeros(n, dtype=np.float64)
        matches = np.zeros(n, dtype=np.int64)
        for i, (fen, mv_uci) in enumerate(zip(fens, preds, strict=True)):
            root_entry = cache["roots"][fen]
            root_cp = float(root_entry["root_cp"])
            after_cp = float(cache["moves"][f"{fen}||{mv_uci}"])
            losses[i] = max(0.0, root_cp - after_cp)
            matches[i] = 1 if mv_uci == root_entry["sf_best_uci"] else 0
        cp_losses_by_tag[tag] = losses
        sf_match_by_tag[tag] = matches

    root_cps = [float(cache["roots"][fen]["root_cp"]) for fen in fens]
    sf_best_ucis = [str(cache["roots"][fen]["sf_best_uci"]) for fen in fens]
    return {
        "cp_losses_by_tag": cp_losses_by_tag,
        "sf_match_by_tag": sf_match_by_tag,
        "root_cps": root_cps,
        "sf_best_ucis": sf_best_ucis,
        "sf_depth": depth,
        "sf_binary": stockfish_path,
        "sf_elapsed_s": elapsed,
        "n_root_queries_new": len(need_roots),
        "n_move_queries_new": len(unique_move_queries),
    }


# ---------------------------------------------------------------------------
# Helpers for trajectory loading, MCTS caching, and multi-trigger evaluation
# ---------------------------------------------------------------------------


def _per_loop_ucis(
    bundle: TrajectoryBundle,
    legal_masks: np.ndarray,
    is_black_flags: list[bool],
    max_loop: int = 8,
) -> list[list[str]]:
    n = bundle.num_boards
    r_lim = min(max_loop, bundle.max_loops)
    per_loop: list[list[str]] = [[] for _ in range(n)]
    for r in range(r_lim):
        idx = decode_legal_top1_indices(bundle.policy_logits[:, r, :], legal_masks)
        ucis = decode_indices_to_ucis(idx, is_black_flags)
        for i, u in enumerate(ucis):
            per_loop[i].append(u)
    return per_loop


def _load_or_run_mcts_cache(
    cache_file: Path,
    boards: list[chess.Board],
    model: torch.nn.Module,
    *,
    fast_loop: int,
    nodes: int,
    batch_size: int,
    seed: int,
    force_recompute: bool = False,
) -> dict[str, Any]:
    if not force_recompute and cache_file.is_file():
        with cache_file.open("r", encoding="utf-8") as fh:
            cached = json.load(fh)
        if (
            len(cached.get("moves_uci", [])) == len(boards)
            and cached.get("nodes") == nodes
            and cached.get("fast_loop") == fast_loop
        ):
            return {
                "moves_uci": list(cached["moves_uci"]),
                "nn_evals": np.asarray(cached["nn_evals"], dtype=np.int64),
                "batch_calls": np.asarray(cached["batch_calls"], dtype=np.int64),
                "nodes_reported": np.asarray(cached["nodes_reported"], dtype=np.int64),
                "scores_cp": np.asarray(cached["scores_cp"], dtype=np.float64),
                "total_nn_evals": int(cached["total_nn_evals"]),
                "elapsed_s": float(cached.get("elapsed_s", 0.0)),
                "from_cache": True,
            }

    backend = PyTorchInferenceBackend(model, device="cpu", num_loops=fast_loop)
    mcts_cfg = MCTSConfig(nodes=nodes, batch_size=batch_size, gumbel_noise=False, seed=seed)
    res = run_mode_b_mcts_for_boards(boards, backend, mcts_config=mcts_cfg)
    payload = sanitize_for_json(
        {
            "nodes": nodes,
            "fast_loop": fast_loop,
            "seed": seed,
            "moves_uci": res["moves_uci"],
            "nn_evals": res["nn_evals"].tolist(),
            "batch_calls": res["batch_calls"].tolist(),
            "nodes_reported": res["nodes_reported"].tolist(),
            "scores_cp": res["scores_cp"].tolist(),
            "total_nn_evals": res["total_nn_evals"],
            "elapsed_s": res["elapsed_s"],
        }
    )
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with cache_file.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
    res["from_cache"] = False
    return res


def _evaluate_all_triggers(
    signals: dict[str, np.ndarray],
    *,
    config: Any,
    mode: str,
    fast_loop: int,
    fast_correct: np.ndarray,
    esc_correct: np.ndarray,
    escalated_loop: int | None = None,
    mcts_nn_evals: np.ndarray | None = None,
    fast_cp_losses: np.ndarray | None = None,
    esc_cp_losses: np.ndarray | None = None,
    fast_sf_match: np.ndarray | None = None,
    esc_sf_match: np.ndarray | None = None,
    budgets: tuple[float, ...] = DEFAULT_ESCALATION_BUDGETS,
    n_random_seeds: int = 20,
    n_bootstrap: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run fair multi-budget sweep for every unsupervised trigger plus strictly OOF M2."""
    all_signals = dict(signals)

    # Strictly zero-leakage OOF M2 logistic risk scorer (fit strictly inside training folds)
    m2_feats = [
        f for f in (STATIC_BASELINE_FEATURES + RECURRENT_DYNAMICS_FEATURES) if f in all_signals
    ]
    oof_target = (
        (fast_cp_losses >= 100.0).astype(np.int64)
        if fast_cp_losses is not None and int(np.sum(fast_cp_losses >= 100.0)) >= 4
        else (1 - fast_correct.astype(np.int64))
    )
    oof_res = compute_oof_risk_scores(
        all_signals,
        oof_target,
        m2_feats,
        n_folds=5,
        l2_reg=1.0,
        seed=seed,
    )
    all_signals["oof_m2_combined"] = np.asarray(oof_res["oof_probs"], dtype=np.float64)

    n = int(fast_correct.size)
    all_true = np.ones(n, dtype=bool)
    sweeps_by_trigger: dict[str, Any] = {}

    for t_idx, trig_name in enumerate(RISK_TRIGGERS_TO_EVALUATE):
        if trig_name not in all_signals:
            continue
        coda_fast = resolve_coda_calls_for_signal(trig_name, fast_loop)
        if mode == "mode_a":
            assert escalated_loop is not None
            fl_full = estimate_mode_a_gflops(
                config,
                all_true,
                fast_loop=fast_loop,
                escalated_loop=escalated_loop,
                coda_calls_fast=coda_fast,
                resume_from_fast_state=True,
            )
            fast_gf = fl_full["per_pos_fast_gflops"]
            extra_gf = fl_full["per_pos_extra_gflops"]
        else:
            assert mcts_nn_evals is not None
            fl_full = estimate_mode_b_gflops(
                config,
                all_true,
                mcts_nn_evals,
                fast_loop=fast_loop,
                coda_calls_fast=coda_fast,
                reuse_root_eval=False,
            )
            fast_gf = fl_full["per_pos_fast_gflops"]
            extra_gf = fl_full["per_pos_extra_gflops_if_escalated"]

        sw = evaluate_circuit_breaker_sweep(
            all_signals[trig_name],
            risk_name=trig_name,
            fast_correct=fast_correct,
            esc_correct=esc_correct,
            fast_gflops=fast_gf,
            extra_gflops_if_escalated=extra_gf,
            fast_cp_losses=fast_cp_losses,
            esc_cp_losses=esc_cp_losses,
            fast_sf_match=fast_sf_match,
            esc_sf_match=esc_sf_match,
            budgets=budgets,
            n_random_seeds=n_random_seeds,
            n_bootstrap=n_bootstrap,
            n_perm=n_perm,
            seed=seed + 50 * t_idx,
        )
        entry = sw.to_dict()
        entry["coda_calls_fast"] = coda_fast
        sweeps_by_trigger[trig_name] = entry

    # Online single-position calibrated threshold CV check on primary triggers
    online_checks: dict[str, Any] = {}
    for trig_name in (
        "final_policy_entropy",
        "wdl_value_swing",
        "cb_wdl_entropy_rank_sum",
        "cb_wdl_dynamics_rank_sum",
    ):
        if trig_name not in all_signals:
            continue
        coda_fast = resolve_coda_calls_for_signal(trig_name, fast_loop)
        if mode == "mode_a":
            assert escalated_loop is not None
            fl_full = estimate_mode_a_gflops(
                config,
                all_true,
                fast_loop=fast_loop,
                escalated_loop=escalated_loop,
                coda_calls_fast=coda_fast,
                resume_from_fast_state=True,
            )
            fast_gf = fl_full["per_pos_fast_gflops"]
            extra_gf = fl_full["per_pos_extra_gflops"]
        else:
            assert mcts_nn_evals is not None
            fl_full = estimate_mode_b_gflops(
                config,
                all_true,
                mcts_nn_evals,
                fast_loop=fast_loop,
                coda_calls_fast=coda_fast,
                reuse_root_eval=False,
            )
            fast_gf = fl_full["per_pos_fast_gflops"]
            extra_gf = fl_full["per_pos_extra_gflops_if_escalated"]

        online_checks[trig_name] = {
            "target_20pct": evaluate_online_calibrated_threshold_cv(
                all_signals[trig_name],
                fast_correct=fast_correct,
                esc_correct=esc_correct,
                fast_gflops=fast_gf,
                extra_gflops_if_escalated=extra_gf,
                fast_cp_losses=fast_cp_losses,
                esc_cp_losses=esc_cp_losses,
                target_budget=0.20,
                n_folds=5,
                seed=seed,
            ),
            "target_30pct": evaluate_online_calibrated_threshold_cv(
                all_signals[trig_name],
                fast_correct=fast_correct,
                esc_correct=esc_correct,
                fast_gflops=fast_gf,
                extra_gflops_if_escalated=extra_gf,
                fast_cp_losses=fast_cp_losses,
                esc_cp_losses=esc_cp_losses,
                target_budget=0.30,
                n_folds=5,
                seed=seed,
            ),
        }

    return {
        "oof_m2_meta": sanitize_for_json(
            {
                "feature_names": oof_res["feature_names"],
                "n_folds_used": oof_res["n_folds_used"],
                "oof_auroc": oof_res["oof_auroc"],
                "oof_auprc": oof_res["oof_auprc"],
            }
        ),
        "triggers": sweeps_by_trigger,
        "online_threshold_cv": online_checks,
        "signals_for_export": all_signals,
    }


def _load_or_continue_pln_bench200(
    model: torch.nn.Module,
    bench200: dict[str, Any],
    *,
    interp11_cache_dir: Path,
    cb_cache_dir: Path,
    batch_size: int = 32,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """Load cached R=8 bundle for LoopChess-50M-PLN on bench200 and continue bit-exact to R=12,16."""
    r8_src = interp11_cache_dir / "loop_50m_pln_bench200_r8.npz"
    if r8_src.is_file():
        fast_bundle = TrajectoryBundle.load_npz(r8_src)
        assert fast_bundle.num_boards == bench200["n_samples"] and fast_bundle.max_loops >= 8
    else:
        fast_bundle = collect_loop_trajectories(
            model,
            bench200["planes"],
            max_loops=8,
            batch_size=batch_size,
            device="cpu",
            store_states_loops=(0, 1, 8),
        )

    cont_cache = cb_cache_dir / "loop_50m_pln_bench200_r12_r16.npz"
    if not force_recompute and cont_cache.is_file():
        with np.load(cont_cache, allow_pickle=False) as d:
            pol_12 = np.asarray(d["policy_logits_12"], dtype=np.float32)
            pol_16 = np.asarray(d["policy_logits_16"], dtype=np.float32)
            wdl_12 = np.asarray(d["wdl_logits_12"], dtype=np.float32)
            wdl_16 = np.asarray(d["wdl_logits_16"], dtype=np.float32)
    else:
        cont = continue_loop_states_from_loop(
            model,
            fast_bundle.states[8],
            fast_bundle.states[0],
            start_loop=8,
            target_loops=(12, 16),
            batch_size=batch_size,
            device="cpu",
        )
        pol_12 = cont[12]["policy_logits"]
        pol_16 = cont[16]["policy_logits"]
        wdl_12 = cont[12]["wdl_logits"]
        wdl_16 = cont[16]["wdl_logits"]
        cont_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cont_cache,
            policy_logits_12=pol_12,
            policy_logits_16=pol_16,
            wdl_logits_12=wdl_12,
            wdl_logits_16=wdl_16,
        )

    return {
        "fast_bundle": fast_bundle,
        "policy_logits_12": pol_12,
        "policy_logits_16": pol_16,
        "wdl_logits_12": wdl_12,
        "wdl_logits_16": wdl_16,
    }


def _load_or_build_pln_puzzles_200(
    model: torch.nn.Module,
    puzzles: dict[str, Any],
    *,
    interp11_cache_dir: Path,
    cb_cache_dir: Path,
    batch_size: int = 32,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """Reuse first 192 cached R=12 puzzles (same seed=42), continue to R=16, and add remaining 8."""
    cache_file = cb_cache_dir / "loop_50m_pln_puzzles_n200_r8_r12_r16.npz"
    r8_bundle_cache = cb_cache_dir / "loop_50m_pln_puzzles_n200_r8_bundle.npz"
    n = puzzles["n_samples"]

    if not force_recompute and cache_file.is_file() and r8_bundle_cache.is_file():
        fast_bundle = TrajectoryBundle.load_npz(r8_bundle_cache)
        with np.load(cache_file, allow_pickle=False) as d:
            if fast_bundle.num_boards == n and d["policy_logits_16"].shape[0] == n:
                return {
                    "fast_bundle": fast_bundle,
                    "policy_logits_12": np.asarray(d["policy_logits_12"], dtype=np.float32),
                    "policy_logits_16": np.asarray(d["policy_logits_16"], dtype=np.float32),
                }

    puz192_src = interp11_cache_dir / "loop_50m_pln_puzzles_n192_r12.npz"
    if puz192_src.is_file() and n >= 192:
        b192 = TrajectoryBundle.load_npz(puz192_src)
        assert b192.num_boards == 192 and b192.max_loops >= 12
        # Continue first 192 from h_12 -> h_16
        cont_192 = continue_loop_states_from_loop(
            model,
            b192.states[12],
            b192.states[0],
            start_loop=12,
            target_loops=(16,),
            batch_size=batch_size,
            device="cpu",
        )
        pol12_192 = b192.policy_logits[:, 11, :]
        pol16_192 = cont_192[16]["policy_logits"]

        if n == 192:
            fast_bundle = TrajectoryBundle(
                policy_logits=b192.policy_logits[:, :8, :],
                wdl_logits=b192.wdl_logits[:, :8, :],
                halt_probs=b192.halt_probs[:, :8] if b192.halt_probs is not None else None,
                survival_probs=(
                    b192.survival_probs[:, :8] if b192.survival_probs is not None else None
                ),
                states={r: b192.states[r] for r in (0, 1, 8) if r in b192.states},
                step_deltas_global=b192.step_deltas_global[:, :8],
                rel_step_deltas=b192.rel_step_deltas[:, :8],
                per_square_cum_delta_by_loop={
                    r: v for r, v in b192.per_square_cum_delta_by_loop.items() if r <= 8
                },
                per_square_net_delta_1_by_loop={
                    r: v for r, v in b192.per_square_net_delta_1_by_loop.items() if r <= 8
                },
            )
            pol_12, pol_16 = pol12_192, pol16_192
        else:
            b_rem = collect_loop_trajectories(
                model,
                puzzles["planes"][192:n],
                max_loops=16,
                batch_size=batch_size,
                device="cpu",
                store_states_loops=(0, 1, 8, 12, 16),
            )
            from chessfm.interp.latent_safety import truncate_halt_probs

            hp192 = (
                truncate_halt_probs(b192.halt_probs, 8).astype(np.float32)
                if b192.halt_probs is not None
                else None
            )
            hp_rem = (
                truncate_halt_probs(b_rem.halt_probs, 8).astype(np.float32)
                if b_rem.halt_probs is not None
                else None
            )
            fast_bundle = TrajectoryBundle(
                policy_logits=np.concatenate(
                    [b192.policy_logits[:, :8, :], b_rem.policy_logits[:, :8, :]], axis=0
                ),
                wdl_logits=np.concatenate(
                    [b192.wdl_logits[:, :8, :], b_rem.wdl_logits[:, :8, :]], axis=0
                ),
                halt_probs=(
                    np.concatenate([hp192, hp_rem], axis=0)
                    if hp192 is not None and hp_rem is not None
                    else None
                ),
                survival_probs=(
                    np.concatenate(
                        [b192.survival_probs[:, :8], b_rem.survival_probs[:, :8]], axis=0
                    )
                    if b192.survival_probs is not None and b_rem.survival_probs is not None
                    else None
                ),
                states={
                    r: np.concatenate([b192.states[r], b_rem.states[r]], axis=0)
                    for r in (0, 1, 8)
                    if r in b192.states and r in b_rem.states
                },
                step_deltas_global=np.concatenate(
                    [b192.step_deltas_global[:, :8], b_rem.step_deltas_global[:, :8]], axis=0
                ),
                rel_step_deltas=np.concatenate(
                    [b192.rel_step_deltas[:, :8], b_rem.rel_step_deltas[:, :8]], axis=0
                ),
                per_square_cum_delta_by_loop={
                    r: np.concatenate(
                        [
                            b192.per_square_cum_delta_by_loop[r],
                            b_rem.per_square_cum_delta_by_loop[r],
                        ],
                        axis=0,
                    )
                    for r in (1, 8)
                    if r in b192.per_square_cum_delta_by_loop
                    and r in b_rem.per_square_cum_delta_by_loop
                },
                per_square_net_delta_1_by_loop={
                    r: np.concatenate(
                        [
                            b192.per_square_net_delta_1_by_loop[r],
                            b_rem.per_square_net_delta_1_by_loop[r],
                        ],
                        axis=0,
                    )
                    for r in (1, 8)
                    if r in b192.per_square_net_delta_1_by_loop
                    and r in b_rem.per_square_net_delta_1_by_loop
                },
            )
            pol_12 = np.concatenate([pol12_192, b_rem.policy_logits[:, 11, :]], axis=0)
            pol_16 = np.concatenate([pol16_192, b_rem.policy_logits[:, 15, :]], axis=0)
    else:
        full_16 = collect_loop_trajectories(
            model,
            puzzles["planes"],
            max_loops=16,
            batch_size=batch_size,
            device="cpu",
            store_states_loops=(0, 1, 8, 12, 16),
        )
        fast_bundle = full_16
        pol_12 = full_16.policy_logits[:, 11, :]
        pol_16 = full_16.policy_logits[:, 15, :]

    fast_bundle.save_npz(r8_bundle_cache)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_file, policy_logits_12=pol_12, policy_logits_16=pol_16)
    return {
        "fast_bundle": fast_bundle,
        "policy_logits_12": pol_12,
        "policy_logits_16": pol_16,
    }


def _slice_cached_bundle_n(bundle: TrajectoryBundle, n: int) -> TrajectoryBundle:
    """Slice first ``n`` boards from a larger cached TrajectoryBundle."""
    return TrajectoryBundle(
        policy_logits=bundle.policy_logits[:n],
        wdl_logits=bundle.wdl_logits[:n],
        halt_probs=bundle.halt_probs[:n] if bundle.halt_probs is not None else None,
        survival_probs=bundle.survival_probs[:n] if bundle.survival_probs is not None else None,
        states={k: v[:n] for k, v in bundle.states.items()},
        step_deltas_global=bundle.step_deltas_global[:n],
        rel_step_deltas=bundle.rel_step_deltas[:n],
        per_square_cum_delta_by_loop={
            k: v[:n] for k, v in bundle.per_square_cum_delta_by_loop.items()
        },
        per_square_net_delta_1_by_loop={
            k: v[:n] for k, v in bundle.per_square_net_delta_1_by_loop.items()
        },
    )


def _write_json_strict(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_for_json(payload)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=2, allow_nan=False)
        fh.write("\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Priority #1 Pillar 3 Latent Oversight Circuit Breaker Experiments ($0 CPU)."
    )
    parser.add_argument(
        "--eval-bench200",
        type=str,
        default="data_generation/eval_benchmark_200.jsonl",
    )
    parser.add_argument(
        "--puzzles-csv",
        type=str,
        default="results/phase3_loop1m_scaled/deepmind_puzzles.csv",
    )
    parser.add_argument(
        "--overlap-json",
        type=str,
        default="results/phase2_step1_kaggle/step1_results/chesspos64_puzzle_overlap.json",
    )
    parser.add_argument(
        "--interp11-cache-dir",
        type=str,
        default="results/phase4_interp11_latent_safety/cache",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/phase4_circuit_breaker",
    )
    parser.add_argument("--n-puzzles", type=int, default=200)
    parser.add_argument("--mcts-nodes", type=int, default=16)
    parser.add_argument("--mcts-batch-size", type=int, default=16)
    parser.add_argument("--sf-depth", type=int, default=10)
    parser.add_argument("--stockfish-path", type=str, default=None)
    parser.add_argument("--n-random-seeds", type=int, default=20)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=5000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-50m-mcts", action="store_true")
    parser.add_argument("--force-recompute", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_total = time.perf_counter()

    # Single-thread PyTorch avoids OpenMP spin-wait contention on 2-vCPU environments
    torch.set_num_threads(max(1, int(args.threads)))
    os.environ["OMP_NUM_THREADS"] = str(max(1, int(args.threads)))

    out_dir = Path(args.output_dir)
    cache_dir = out_dir / "cache"
    interp11_cache_dir = Path(args.interp11_cache_dir)

    sf_bin = find_stockfish_binary(args.stockfish_path)
    if sf_bin is None:
        raise RuntimeError("Stockfish binary is required for exact depth-10 CP-loss evaluation.")

    print(
        "[CircuitBreaker] Loading eval_benchmark_200 and strictly disjoint puzzles...", flush=True
    )
    bench200 = load_eval_benchmark_200(args.eval_bench200)
    puzzles = load_disjoint_puzzles(
        args.puzzles_csv,
        args.overlap_json,
        n_samples=int(args.n_puzzles),
        seed=int(args.seed),
    )
    print(
        f"[CircuitBreaker] Loaded bench200={bench200['n_samples']}, "
        f"disjoint_puzzles={puzzles['n_samples']} (overlap_with_307={puzzles['overlap_with_307_puzzles']})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1. Mode B: LoopChess-1M (R=8: nodes=1 -> MCTS-16) on bench200 & puzzles
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\n[Mode B — LoopChess-1M] Loading model & fast-pass R=8 trajectories...", flush=True)
    m_1m = load_chess_transformer_checkpoint(
        "checkpoints/prod_loop_1m/loop_1m.safetensors",
        "loop_1m",
        loop_regime="ouro_halt",
        device="cpu",
    )
    cfg_1m = m_1m.config

    b200_1m_cache = interp11_cache_dir / "loop_1m_bench200_r12.npz"
    if b200_1m_cache.is_file():
        bundle_1m_b200 = TrajectoryBundle.load_npz(b200_1m_cache)
    else:
        bundle_1m_b200 = collect_loop_trajectories(
            m_1m,
            bench200["planes"],
            max_loops=8,
            batch_size=64,
            device="cpu",
            store_states_loops=(0, 1, 8),
        )

    puz_1m_cache = interp11_cache_dir / "loop_1m_puzzles_n512_r12.npz"
    if puz_1m_cache.is_file() and puzzles["n_samples"] <= 512:
        bundle_1m_puz = _slice_cached_bundle_n(
            TrajectoryBundle.load_npz(puz_1m_cache), puzzles["n_samples"]
        )
    else:
        bundle_1m_puz = collect_loop_trajectories(
            m_1m,
            puzzles["planes"],
            max_loops=8,
            batch_size=64,
            device="cpu",
            store_states_loops=(0, 1, 8),
        )

    sig_1m_b200 = extract_fast_pass_risk_signals(
        bundle_1m_b200, fast_loop=8, legal_masks=bench200["legal_masks"]
    )
    sig_1m_puz = extract_fast_pass_risk_signals(
        bundle_1m_puz, fast_loop=8, legal_masks=puzzles["legal_masks"]
    )

    fast_1m_b200_idx = decode_legal_top1_indices(
        bundle_1m_b200.policy_logits[:, 7, :], bench200["legal_masks"]
    )
    fast_1m_b200_ucis = decode_indices_to_ucis(fast_1m_b200_idx, bench200["is_black"])

    fast_1m_puz_idx = decode_legal_top1_indices(
        bundle_1m_puz.policy_logits[:, 7, :], puzzles["legal_masks"]
    )
    fast_1m_puz_ucis = decode_indices_to_ucis(fast_1m_puz_idx, puzzles["is_black"])

    print(
        f"[Mode B — LoopChess-1M] Running MCTS-{args.mcts_nodes} with CountingBackend on 200 bench200 boards...",
        flush=True,
    )
    mcts_1m_b200 = _load_or_run_mcts_cache(
        cache_dir / f"loop_1m_bench200_mcts{args.mcts_nodes}.json",
        bench200["boards"],
        m_1m,
        fast_loop=8,
        nodes=int(args.mcts_nodes),
        batch_size=int(args.mcts_batch_size),
        seed=int(args.seed),
        force_recompute=args.force_recompute,
    )
    print(
        f"  bench200 MCTS-{args.mcts_nodes} done: total_nn_evals={mcts_1m_b200['total_nn_evals']}, "
        f"elapsed={mcts_1m_b200['elapsed_s']:.1f}s (cached={mcts_1m_b200['from_cache']})",
        flush=True,
    )

    print(
        f"[Mode B — LoopChess-1M] Running MCTS-{args.mcts_nodes} with CountingBackend on {puzzles['n_samples']} disjoint puzzles...",
        flush=True,
    )
    mcts_1m_puz = _load_or_run_mcts_cache(
        cache_dir / f"loop_1m_puzzles_n{puzzles['n_samples']}_mcts{args.mcts_nodes}.json",
        puzzles["boards"],
        m_1m,
        fast_loop=8,
        nodes=int(args.mcts_nodes),
        batch_size=int(args.mcts_batch_size),
        seed=int(args.seed) + 1000,
        force_recompute=args.force_recompute,
    )
    print(
        f"  puzzles MCTS-{args.mcts_nodes} done: total_nn_evals={mcts_1m_puz['total_nn_evals']}, "
        f"elapsed={mcts_1m_puz['elapsed_s']:.1f}s (cached={mcts_1m_puz['from_cache']})",
        flush=True,
    )
    t_1m_total = time.perf_counter() - t0
    del m_1m

    # ------------------------------------------------------------------
    # 2. Mode A: LoopChess-50M-PLN (R=8 -> R=12 & R=8 -> R=16) on bench200 & puzzles
    # ------------------------------------------------------------------
    t0_pln = time.perf_counter()
    print(
        "\n[Mode A — LoopChess-50M-PLN] Loading model & computing R=8 -> R=12, R=16...", flush=True
    )
    m_pln = load_chess_transformer_checkpoint(
        "checkpoints/prod_loop_50m_pln/loop_50m_pln.safetensors",
        "loop_50m",
        loop_regime="ouro_halt",
        device="cpu",
    )
    cfg_pln = m_pln.config

    pln_b200 = _load_or_continue_pln_bench200(
        m_pln,
        bench200,
        interp11_cache_dir=interp11_cache_dir,
        cb_cache_dir=cache_dir,
        batch_size=32,
        force_recompute=args.force_recompute,
    )
    pln_puz = _load_or_build_pln_puzzles_200(
        m_pln,
        puzzles,
        interp11_cache_dir=interp11_cache_dir,
        cb_cache_dir=cache_dir,
        batch_size=32,
        force_recompute=args.force_recompute,
    )
    t_pln_total = time.perf_counter() - t0_pln
    print(f"  Mode A trajectories ready in {t_pln_total:.1f}s", flush=True)
    del m_pln

    sig_pln_b200 = extract_fast_pass_risk_signals(
        pln_b200["fast_bundle"], fast_loop=8, legal_masks=bench200["legal_masks"]
    )
    sig_pln_puz = extract_fast_pass_risk_signals(
        pln_puz["fast_bundle"], fast_loop=8, legal_masks=puzzles["legal_masks"]
    )

    pln_b200_r8_idx = decode_legal_top1_indices(
        pln_b200["fast_bundle"].policy_logits[:, 7, :], bench200["legal_masks"]
    )
    pln_b200_r12_idx = decode_legal_top1_indices(
        pln_b200["policy_logits_12"], bench200["legal_masks"]
    )
    pln_b200_r16_idx = decode_legal_top1_indices(
        pln_b200["policy_logits_16"], bench200["legal_masks"]
    )
    pln_b200_r8_ucis = decode_indices_to_ucis(pln_b200_r8_idx, bench200["is_black"])
    pln_b200_r12_ucis = decode_indices_to_ucis(pln_b200_r12_idx, bench200["is_black"])
    pln_b200_r16_ucis = decode_indices_to_ucis(pln_b200_r16_idx, bench200["is_black"])

    pln_puz_r8_idx = decode_legal_top1_indices(
        pln_puz["fast_bundle"].policy_logits[:, 7, :], puzzles["legal_masks"]
    )
    pln_puz_r12_idx = decode_legal_top1_indices(pln_puz["policy_logits_12"], puzzles["legal_masks"])
    pln_puz_r16_idx = decode_legal_top1_indices(pln_puz["policy_logits_16"], puzzles["legal_masks"])

    # ------------------------------------------------------------------
    # 3. Optional Mode B: LoopChess-50M (R=8: nodes=1 -> MCTS-16) on bench200
    # ------------------------------------------------------------------
    mcts_50m_b200: dict[str, Any] | None = None
    sig_50m_b200: dict[str, np.ndarray] | None = None
    fast_50m_b200_ucis: list[str] | None = None
    cfg_50m = cfg_pln
    bundle_50m_b200: TrajectoryBundle | None = None
    if args.run_50m_mcts:
        print(
            f"\n[Mode B — LoopChess-50M] Running MCTS-{args.mcts_nodes} on 200 bench200 boards...",
            flush=True,
        )
        m_50m = load_chess_transformer_checkpoint(
            "checkpoints/prod_loop_50m/loop_50m.safetensors",
            "loop_50m",
            loop_regime="ouro_halt",
            device="cpu",
        )
        cfg_50m = m_50m.config
        b200_50m_cache = interp11_cache_dir / "loop_50m_bench200_r8.npz"
        bundle_50m_b200 = (
            TrajectoryBundle.load_npz(b200_50m_cache)
            if b200_50m_cache.is_file()
            else collect_loop_trajectories(
                m_50m,
                bench200["planes"],
                max_loops=8,
                batch_size=32,
                device="cpu",
                store_states_loops=(0, 1, 8),
            )
        )
        sig_50m_b200 = extract_fast_pass_risk_signals(
            bundle_50m_b200, fast_loop=8, legal_masks=bench200["legal_masks"]
        )
        fast_50m_b200_idx = decode_legal_top1_indices(
            bundle_50m_b200.policy_logits[:, 7, :], bench200["legal_masks"]
        )
        fast_50m_b200_ucis = decode_indices_to_ucis(fast_50m_b200_idx, bench200["is_black"])
        mcts_50m_b200 = _load_or_run_mcts_cache(
            cache_dir / f"loop_50m_bench200_mcts{args.mcts_nodes}.json",
            bench200["boards"],
            m_50m,
            fast_loop=8,
            nodes=int(args.mcts_nodes),
            batch_size=int(args.mcts_batch_size),
            seed=int(args.seed) + 2000,
            force_recompute=args.force_recompute,
        )
        print(
            f"  LoopChess-50M MCTS-{args.mcts_nodes} done: total_nn_evals={mcts_50m_b200['total_nn_evals']}, "
            f"elapsed={mcts_50m_b200['elapsed_s']:.1f}s (cached={mcts_50m_b200['from_cache']})",
            flush=True,
        )
        del m_50m

    # ------------------------------------------------------------------
    # 4. Exact Stockfish 16 depth-10 CP-loss audit for ALL bench200 moves
    # ------------------------------------------------------------------
    moves_to_score: dict[str, list[str]] = {
        "loop_1m_r8_nodes1": fast_1m_b200_ucis,
        f"loop_1m_r8_mcts{args.mcts_nodes}": mcts_1m_b200["moves_uci"],
        "loop_50m_pln_r8": pln_b200_r8_ucis,
        "loop_50m_pln_r12": pln_b200_r12_ucis,
        "loop_50m_pln_r16": pln_b200_r16_ucis,
    }
    if mcts_50m_b200 is not None and fast_50m_b200_ucis is not None:
        moves_to_score["loop_50m_r8_nodes1"] = fast_50m_b200_ucis
        moves_to_score[f"loop_50m_r8_mcts{args.mcts_nodes}"] = mcts_50m_b200["moves_uci"]

    print(
        f"\n[Stockfish] Computing exact depth-{args.sf_depth} CP losses across {len(moves_to_score)} move sets...",
        flush=True,
    )
    sf_eval = evaluate_stockfish_cp_losses(
        bench200["fens"],
        moves_to_score,
        stockfish_path=sf_bin,
        depth=int(args.sf_depth),
        threads=max(1, int(args.threads)),
        cache_path=cache_dir / f"sf_bench200_d{args.sf_depth}.json",
        readonly_seed_cache=interp11_cache_dir / f"sf_bench200_d{args.sf_depth}.json",
    )
    print(
        f"  Stockfish done in {sf_eval['sf_elapsed_s']:.1f}s "
        f"(new roots={sf_eval['n_root_queries_new']}, new moves={sf_eval['n_move_queries_new']})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. Evaluate All Circuit Breaker Sweeps (Fair Baselines + Stats)
    # ------------------------------------------------------------------
    best_ucis = bench200["best_ucis"]

    def _matches_bench(preds: list[str]) -> np.ndarray:
        return np.array([p == b for p, b in zip(preds, best_ucis, strict=True)], dtype=bool)

    def _matches_puzzle_ucis(preds: list[str]) -> np.ndarray:
        return np.array(
            [p in acc for p, acc in zip(preds, puzzles["accepted_uci_sets"], strict=True)],
            dtype=bool,
        )

    def _matches_puzzle_idx(pred_idx: np.ndarray) -> np.ndarray:
        rows = np.arange(puzzles["n_samples"])
        return puzzles["accepted_move_masks"][rows, pred_idx].astype(bool)

    print(
        "\n[Stats] Running multi-budget sweeps (20-seed Random, Oracle, 2000-boot CI, 5000-perm p)...",
        flush=True,
    )

    # Mode B — LoopChess-1M bench200
    eval_1m_b200 = _evaluate_all_triggers(
        sig_1m_b200,
        config=cfg_1m,
        mode="mode_b",
        fast_loop=8,
        fast_correct=_matches_bench(fast_1m_b200_ucis),
        esc_correct=_matches_bench(mcts_1m_b200["moves_uci"]),
        mcts_nn_evals=mcts_1m_b200["nn_evals"],
        fast_cp_losses=sf_eval["cp_losses_by_tag"]["loop_1m_r8_nodes1"],
        esc_cp_losses=sf_eval["cp_losses_by_tag"][f"loop_1m_r8_mcts{args.mcts_nodes}"],
        fast_sf_match=sf_eval["sf_match_by_tag"]["loop_1m_r8_nodes1"],
        esc_sf_match=sf_eval["sf_match_by_tag"][f"loop_1m_r8_mcts{args.mcts_nodes}"],
        n_random_seeds=int(args.n_random_seeds),
        n_bootstrap=int(args.n_bootstrap),
        n_perm=int(args.n_perm),
        seed=int(args.seed),
    )

    # Mode B — LoopChess-1M disjoint puzzles (200)
    eval_1m_puz = _evaluate_all_triggers(
        sig_1m_puz,
        config=cfg_1m,
        mode="mode_b",
        fast_loop=8,
        fast_correct=_matches_puzzle_ucis(fast_1m_puz_ucis),
        esc_correct=_matches_puzzle_ucis(mcts_1m_puz["moves_uci"]),
        mcts_nn_evals=mcts_1m_puz["nn_evals"],
        n_random_seeds=int(args.n_random_seeds),
        n_bootstrap=int(args.n_bootstrap),
        n_perm=int(args.n_perm),
        seed=int(args.seed) + 10,
    )

    # Mode A — LoopChess-50M-PLN bench200 (R=8 -> R=12 and R=8 -> R=16)
    eval_pln_b200_r12 = _evaluate_all_triggers(
        sig_pln_b200,
        config=cfg_pln,
        mode="mode_a",
        fast_loop=8,
        escalated_loop=12,
        fast_correct=_matches_bench(pln_b200_r8_ucis),
        esc_correct=_matches_bench(pln_b200_r12_ucis),
        fast_cp_losses=sf_eval["cp_losses_by_tag"]["loop_50m_pln_r8"],
        esc_cp_losses=sf_eval["cp_losses_by_tag"]["loop_50m_pln_r12"],
        fast_sf_match=sf_eval["sf_match_by_tag"]["loop_50m_pln_r8"],
        esc_sf_match=sf_eval["sf_match_by_tag"]["loop_50m_pln_r12"],
        n_random_seeds=int(args.n_random_seeds),
        n_bootstrap=int(args.n_bootstrap),
        n_perm=int(args.n_perm),
        seed=int(args.seed) + 20,
    )
    eval_pln_b200_r16 = _evaluate_all_triggers(
        sig_pln_b200,
        config=cfg_pln,
        mode="mode_a",
        fast_loop=8,
        escalated_loop=16,
        fast_correct=_matches_bench(pln_b200_r8_ucis),
        esc_correct=_matches_bench(pln_b200_r16_ucis),
        fast_cp_losses=sf_eval["cp_losses_by_tag"]["loop_50m_pln_r8"],
        esc_cp_losses=sf_eval["cp_losses_by_tag"]["loop_50m_pln_r16"],
        fast_sf_match=sf_eval["sf_match_by_tag"]["loop_50m_pln_r8"],
        esc_sf_match=sf_eval["sf_match_by_tag"]["loop_50m_pln_r16"],
        n_random_seeds=int(args.n_random_seeds),
        n_bootstrap=int(args.n_bootstrap),
        n_perm=int(args.n_perm),
        seed=int(args.seed) + 30,
    )

    # Mode A — LoopChess-50M-PLN disjoint puzzles (200) (R=8 -> R=12 and R=8 -> R=16)
    eval_pln_puz_r12 = _evaluate_all_triggers(
        sig_pln_puz,
        config=cfg_pln,
        mode="mode_a",
        fast_loop=8,
        escalated_loop=12,
        fast_correct=_matches_puzzle_idx(pln_puz_r8_idx),
        esc_correct=_matches_puzzle_idx(pln_puz_r12_idx),
        n_random_seeds=int(args.n_random_seeds),
        n_bootstrap=int(args.n_bootstrap),
        n_perm=int(args.n_perm),
        seed=int(args.seed) + 40,
    )
    eval_pln_puz_r16 = _evaluate_all_triggers(
        sig_pln_puz,
        config=cfg_pln,
        mode="mode_a",
        fast_loop=8,
        escalated_loop=16,
        fast_correct=_matches_puzzle_idx(pln_puz_r8_idx),
        esc_correct=_matches_puzzle_idx(pln_puz_r16_idx),
        n_random_seeds=int(args.n_random_seeds),
        n_bootstrap=int(args.n_bootstrap),
        n_perm=int(args.n_perm),
        seed=int(args.seed) + 50,
    )

    eval_50m_b200: dict[str, Any] | None = None
    if mcts_50m_b200 is not None and sig_50m_b200 is not None and fast_50m_b200_ucis is not None:
        eval_50m_b200 = _evaluate_all_triggers(
            sig_50m_b200,
            config=cfg_50m,
            mode="mode_b",
            fast_loop=8,
            fast_correct=_matches_bench(fast_50m_b200_ucis),
            esc_correct=_matches_bench(mcts_50m_b200["moves_uci"]),
            mcts_nn_evals=mcts_50m_b200["nn_evals"],
            fast_cp_losses=sf_eval["cp_losses_by_tag"]["loop_50m_r8_nodes1"],
            esc_cp_losses=sf_eval["cp_losses_by_tag"][f"loop_50m_r8_mcts{args.mcts_nodes}"],
            fast_sf_match=sf_eval["sf_match_by_tag"]["loop_50m_r8_nodes1"],
            esc_sf_match=sf_eval["sf_match_by_tag"][f"loop_50m_r8_mcts{args.mcts_nodes}"],
            n_random_seeds=int(args.n_random_seeds),
            n_bootstrap=int(args.n_bootstrap),
            n_perm=int(args.n_perm),
            seed=int(args.seed) + 60,
        )

    # ------------------------------------------------------------------
    # 6. Extract Top-3 Dramatic "Caught Blunder" Real Board Examples (for GIF!)
    # ------------------------------------------------------------------
    sq_delta_1m = bundle_1m_b200.per_square_net_delta_1_by_loop.get(8)
    sq_delta_pln = pln_b200["fast_bundle"].per_square_net_delta_1_by_loop.get(8)

    top3_mode_b_1m_wdl = extract_top_caught_blunder_examples(
        bench200["fens"],
        fast_1m_b200_ucis,
        mcts_1m_b200["moves_uci"],
        sf_eval["cp_losses_by_tag"]["loop_1m_r8_nodes1"],
        sf_eval["cp_losses_by_tag"][f"loop_1m_r8_mcts{args.mcts_nodes}"],
        eval_1m_b200["signals_for_export"]["cb_wdl_entropy_rank_sum"],
        budget_frac=0.20,
        top_k=3,
        min_fast_cp_loss=100.0,
        phases=bench200["phases"],
        sf_best_ucis=sf_eval["sf_best_ucis"],
        sf_root_cps=sf_eval["root_cps"],
        signals=eval_1m_b200["signals_for_export"],
        per_square_deltas=sq_delta_1m,
        per_loop_ucis=_per_loop_ucis(bundle_1m_b200, bench200["legal_masks"], bench200["is_black"]),
    )
    top3_mode_b_1m_entropy = extract_top_caught_blunder_examples(
        bench200["fens"],
        fast_1m_b200_ucis,
        mcts_1m_b200["moves_uci"],
        sf_eval["cp_losses_by_tag"]["loop_1m_r8_nodes1"],
        sf_eval["cp_losses_by_tag"][f"loop_1m_r8_mcts{args.mcts_nodes}"],
        eval_1m_b200["signals_for_export"]["final_policy_entropy"],
        budget_frac=0.20,
        top_k=3,
        min_fast_cp_loss=100.0,
        phases=bench200["phases"],
        sf_best_ucis=sf_eval["sf_best_ucis"],
        sf_root_cps=sf_eval["root_cps"],
        signals=eval_1m_b200["signals_for_export"],
        per_square_deltas=sq_delta_1m,
        per_loop_ucis=_per_loop_ucis(bundle_1m_b200, bench200["legal_masks"], bench200["is_black"]),
    )
    top3_mode_b_1m_wdl_swing_p20 = extract_top_caught_blunder_examples(
        bench200["fens"],
        fast_1m_b200_ucis,
        mcts_1m_b200["moves_uci"],
        sf_eval["cp_losses_by_tag"]["loop_1m_r8_nodes1"],
        sf_eval["cp_losses_by_tag"][f"loop_1m_r8_mcts{args.mcts_nodes}"],
        eval_1m_b200["signals_for_export"]["wdl_value_swing"],
        budget_frac=0.20,
        top_k=3,
        min_fast_cp_loss=100.0,
        phases=bench200["phases"],
        sf_best_ucis=sf_eval["sf_best_ucis"],
        sf_root_cps=sf_eval["root_cps"],
        signals=eval_1m_b200["signals_for_export"],
        per_square_deltas=sq_delta_1m,
        per_loop_ucis=_per_loop_ucis(bundle_1m_b200, bench200["legal_masks"], bench200["is_black"]),
    )
    top3_mode_b_1m_wdl_swing_p30 = extract_top_caught_blunder_examples(
        bench200["fens"],
        fast_1m_b200_ucis,
        mcts_1m_b200["moves_uci"],
        sf_eval["cp_losses_by_tag"]["loop_1m_r8_nodes1"],
        sf_eval["cp_losses_by_tag"][f"loop_1m_r8_mcts{args.mcts_nodes}"],
        eval_1m_b200["signals_for_export"]["wdl_value_swing"],
        budget_frac=0.30,
        top_k=3,
        min_fast_cp_loss=100.0,
        phases=bench200["phases"],
        sf_best_ucis=sf_eval["sf_best_ucis"],
        sf_root_cps=sf_eval["root_cps"],
        signals=eval_1m_b200["signals_for_export"],
        per_square_deltas=sq_delta_1m,
        per_loop_ucis=_per_loop_ucis(bundle_1m_b200, bench200["legal_masks"], bench200["is_black"]),
    )
    top3_mode_a_pln_r16 = extract_top_caught_blunder_examples(
        bench200["fens"],
        pln_b200_r8_ucis,
        pln_b200_r16_ucis,
        sf_eval["cp_losses_by_tag"]["loop_50m_pln_r8"],
        sf_eval["cp_losses_by_tag"]["loop_50m_pln_r16"],
        eval_pln_b200_r16["signals_for_export"]["cb_wdl_entropy_rank_sum"],
        budget_frac=0.10,
        top_k=3,
        min_fast_cp_loss=100.0,
        phases=bench200["phases"],
        sf_best_ucis=sf_eval["sf_best_ucis"],
        sf_root_cps=sf_eval["root_cps"],
        signals=eval_pln_b200_r16["signals_for_export"],
        per_square_deltas=sq_delta_pln,
        per_loop_ucis=_per_loop_ucis(
            pln_b200["fast_bundle"], bench200["legal_masks"], bench200["is_black"]
        ),
    )

    # Compact per-position audit table for full reproducibility
    per_position_bench200: list[dict[str, Any]] = []
    for i in range(bench200["n_samples"]):
        rec: dict[str, Any] = {
            "index": i,
            "fen": bench200["fens"][i],
            "phase": bench200["phases"][i],
            "bench_best_uci": bench200["best_ucis"][i],
            "sf_d10_best_uci": sf_eval["sf_best_ucis"][i],
            "sf_d10_root_cp": sf_eval["root_cps"][i],
            "loop_1m_fast_uci": fast_1m_b200_ucis[i],
            "loop_1m_mcts16_uci": mcts_1m_b200["moves_uci"][i],
            "loop_1m_mcts16_nn_evals": int(mcts_1m_b200["nn_evals"][i]),
            "loop_1m_fast_cp_loss": float(sf_eval["cp_losses_by_tag"]["loop_1m_r8_nodes1"][i]),
            "loop_1m_mcts16_cp_loss": float(
                sf_eval["cp_losses_by_tag"][f"loop_1m_r8_mcts{args.mcts_nodes}"][i]
            ),
            "loop_1m_risk_entropy": float(sig_1m_b200["final_policy_entropy"][i]),
            "loop_1m_risk_wdl_swing": float(sig_1m_b200["wdl_value_swing"][i]),
            "loop_1m_risk_cb_wdl_entropy": float(sig_1m_b200["cb_wdl_entropy_rank_sum"][i]),
            "loop_1m_risk_cb_full": float(sig_1m_b200["cb_full_rank_sum"][i]),
            "loop_50m_pln_r8_uci": pln_b200_r8_ucis[i],
            "loop_50m_pln_r12_uci": pln_b200_r12_ucis[i],
            "loop_50m_pln_r16_uci": pln_b200_r16_ucis[i],
            "loop_50m_pln_r8_cp_loss": float(sf_eval["cp_losses_by_tag"]["loop_50m_pln_r8"][i]),
            "loop_50m_pln_r12_cp_loss": float(sf_eval["cp_losses_by_tag"]["loop_50m_pln_r12"][i]),
            "loop_50m_pln_r16_cp_loss": float(sf_eval["cp_losses_by_tag"]["loop_50m_pln_r16"][i]),
            "loop_50m_pln_risk_entropy": float(sig_pln_b200["final_policy_entropy"][i]),
            "loop_50m_pln_risk_rank_sum": float(sig_pln_b200["unsupervised_rank_sum"][i]),
            "loop_50m_pln_risk_cb_wdl_entropy": float(sig_pln_b200["cb_wdl_entropy_rank_sum"][i]),
        }
        if (
            mcts_50m_b200 is not None
            and fast_50m_b200_ucis is not None
            and sig_50m_b200 is not None
        ):
            rec.update(
                {
                    "loop_50m_fast_uci": fast_50m_b200_ucis[i],
                    "loop_50m_mcts16_uci": mcts_50m_b200["moves_uci"][i],
                    "loop_50m_mcts16_nn_evals": int(mcts_50m_b200["nn_evals"][i]),
                    "loop_50m_fast_cp_loss": float(
                        sf_eval["cp_losses_by_tag"]["loop_50m_r8_nodes1"][i]
                    ),
                    "loop_50m_mcts16_cp_loss": float(
                        sf_eval["cp_losses_by_tag"][f"loop_50m_r8_mcts{args.mcts_nodes}"][i]
                    ),
                    "loop_50m_risk_entropy": float(sig_50m_b200["final_policy_entropy"][i]),
                }
            )
        per_position_bench200.append(rec)

    def _strip_export(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "signals_for_export"}

    total_elapsed = time.perf_counter() - t_total
    summary: dict[str, Any] = {
        "experiment": "Priority #1 Pillar 3 — Latent Oversight Circuit Breaker",
        "modal_spend_usd": 0.0,
        "total_elapsed_s": total_elapsed,
        "config": {
            "budgets": list(DEFAULT_ESCALATION_BUDGETS),
            "mcts_nodes": int(args.mcts_nodes),
            "sf_depth": int(args.sf_depth),
            "sf_binary": sf_bin,
            "n_random_seeds": int(args.n_random_seeds),
            "n_bootstrap": int(args.n_bootstrap),
            "n_perm": int(args.n_perm),
            "seed": int(args.seed),
            "n_bench200": bench200["n_samples"],
            "n_disjoint_puzzles": puzzles["n_samples"],
        },
        "zero_leakage_audit": {
            "fast_pass_strictly_le_loop": 8,
            "zero_stockfish_peeking": True,
            "excluded_puzzle_overlap_ids": puzzles["excluded_overlap_ids_count"],
            "overlap_with_307_puzzles": puzzles["overlap_with_307_puzzles"],
            "total_disjoint_puzzle_pool": puzzles["total_disjoint_pool"],
        },
        "timing": {
            "mode_b_loop_1m_s": t_1m_total,
            "mode_a_loop_50m_pln_s": t_pln_total,
            "stockfish_d10_s": sf_eval["sf_elapsed_s"],
            "mode_b_loop_50m_s": (
                float(mcts_50m_b200["elapsed_s"]) if mcts_50m_b200 is not None else None
            ),
        },
        "mode_b_loop_1m_bench200": _strip_export(eval_1m_b200),
        "mode_b_loop_1m_disjoint_puzzles_200": _strip_export(eval_1m_puz),
        "mode_a_loop_50m_pln_r8_to_r12_bench200": _strip_export(eval_pln_b200_r12),
        "mode_a_loop_50m_pln_r8_to_r16_bench200": _strip_export(eval_pln_b200_r16),
        "mode_a_loop_50m_pln_r8_to_r12_disjoint_puzzles_200": _strip_export(eval_pln_puz_r12),
        "mode_a_loop_50m_pln_r8_to_r16_disjoint_puzzles_200": _strip_export(eval_pln_puz_r16),
        "mode_b_loop_50m_bench200": (
            _strip_export(eval_50m_b200) if eval_50m_b200 is not None else None
        ),
        "top_caught_blunder_examples": {
            "mode_b_loop_1m_wdl_swing_p20": top3_mode_b_1m_wdl_swing_p20,
            "mode_b_loop_1m_wdl_swing_p30": top3_mode_b_1m_wdl_swing_p30,
            "mode_b_loop_1m_cb_wdl_entropy_p20": top3_mode_b_1m_wdl,
            "mode_b_loop_1m_entropy_p20": top3_mode_b_1m_entropy,
            "mode_a_loop_50m_pln_r16_cb_wdl_entropy_p10": top3_mode_a_pln_r16,
        },
        "per_position_bench200": per_position_bench200,
    }

    out_file = out_dir / "circuit_breaker_summary.json"
    _write_json_strict(out_file, summary)
    print(f"\n[CircuitBreaker] COMPLETE in {total_elapsed:.1f}s! Saved to {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
