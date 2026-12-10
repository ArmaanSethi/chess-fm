#!/usr/bin/env python3
"""INTERP #24 Local CPU Runner ($0.00): Live CB-64 vs Always-4 Micro-Closure & MCTS-256 Autopsy.

Executes both parts on local CPU (``OMP_NUM_THREADS=2``, ``2`` workers, ``$0.00`` spend):
  1. **Part 24A**: Live ``200g`` ``INTERP #21B`` (``CB-64 vs Always-4``, ``18,332`` plies)
     telemetry audit, exact FP32 ``LoopChess-1M`` (``928K``, ``R=8``) + Stockfish 17.1
     ``depth=10`` micro-closure (``b_live``, ``r_live``, ``q_4_live``, ``q_64_live``,
     ``r*_live``), and complete ``1,400g`` 4-Match Circuit-Breaker Elo-per-GFLOP Frontier.
  2. **Part 24B**: ``206g`` Super-GM ``MCTS-256`` Non-Transitivity Autopsy (``46g`` Direct
     ``H2H-256 #3`` + ``80g`` Sealed ``Loop-50M R=8`` ``SF-256`` + ``80g`` Sealed
     ``Dense-58M`` ``SF-256``) & Leave-One-Opening-Out (LOO) Opening Jackknife (Gap G5).

Writes sanitized JSON reports (zero devbox paths, zero NaN/Inf, zero missing FEN4s) to
``results/phase18_interp24/``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np

from chessfm.interp.interp20 import (
    CP_CLIP,
    canonical_fen4,
    collect_unique_nonterminal_fens,
    parse_pgn_files,
)
from chessfm.interp.interp21 import TAU_30_PREREG, Loop1MInferenceRow
from chessfm.interp.interp24 import (
    CircuitBreakerMatchSpec,
    build_compact_interp24_summary,
    build_m4_micro_records,
    collect_m4_unique_pre_fens,
    collect_m4_unique_sf_fens,
    compute_four_match_frontier,
    compute_m4_live_micro_closure,
    parse_m4_pgn_and_telemetry,
    run_interp24b_mcts256_autopsy,
    verify_no_forbidden_paths,
    verify_no_nan_inf,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase18_interp24"
CACHE_DIR = OUT_DIR / "cache"
CKPT_LOOP_1M = REPO_ROOT / "checkpoints" / "prod_loop_1m" / "loop_1m.safetensors"

# Read-only seed caches from prior INTERP phases (never mutated)
SEED_SF_CACHES: tuple[Path, ...] = (
    REPO_ROOT / "results" / "phase16_interp20" / "cache" / "sf171_d10_fen4_cache.json",
    REPO_ROOT / "results" / "phase17_interp21" / "cache" / "sf171_d10_fen4_cache.json",
)
SEED_LOOP1M_CACHES: tuple[Path, ...] = (
    REPO_ROOT / "results" / "phase17_interp21" / "cache" / "loop1m_r8_fen4_cache.json",
)

# Relative paths for Part 24A inputs
REL_M4_PGN = (
    "results/phase18_kaggle_cpu/raw_interp21b_cb64_vs_always4/"
    "p17_interp21b_cb64_vs_always4_results/h2h_match.pgn"
)
REL_M4_TELEMETRY = (
    "results/phase18_kaggle_cpu/raw_interp21b_cb64_vs_always4/"
    "p17_interp21b_cb64_vs_always4_results/per_ply_telemetry.jsonl"
)
REL_M4_AUDIT = "results/phase18_kaggle_cpu/interp21b_cb64_vs_always4_audit.json"
REL_INTERP21_SUMMARY = "results/phase17_interp21/interp21_summary.json"
REL_P5_M12_SUMMARY = (
    "results/phase5_cb_h2h_200op/harvest/p5a_cb_h2h_results/p5a_cb_h2h_summary.json"
)
REL_P5_M3_SUMMARY = (
    "results/phase5_cb_h2h_vs_always16/harvest/"
    "p5a_cb_h2h_vs_always16_results/p5a_cb_h2h_vs_always16_summary.json"
)

# Relative paths for Part 24B MCTS-256 pools (206 games total)
MCTS256_POOL_SPECS: dict[str, dict[str, Any]] = {
    "h2h256_loop_vs_dense": {
        "focus_matcher": "loop_50m",
        "relative_pgns": [
            "results/phase18_kaggle_cpu/h2h256_loop_vs_dense_merged.pgn",
        ],
    },
    "sf256_loop_r8": {
        "focus_matcher": "loop_50m",
        "relative_pgns": [
            "results/phase4_mcts256_pareto/harvest/loop50m_mcts256/a2600/p4a_mcts_pareto_results/mcts256_loop_50m_r8_n256_a2600/sf_elo_2600/stockfish_match.pgn",
            "results/phase4_mcts256_pareto/harvest/loop50m_mcts256/a2800/p4a_mcts_pareto_results/mcts256_loop_50m_r8_n256_a2800/sf_elo_2800/stockfish_match.pgn",
            "results/phase6_kaggle_cpu/harvest_a2800_topup/p4a_mcts_pareto_results/mcts256_loop_50m_r8_n256_a2800_topup/sf_elo_2800/stockfish_match.pgn",
            "results/phase4_mcts256_pareto/harvest/loop50m_mcts256/a3000/p4a_mcts_pareto_results/mcts256_loop_50m_r8_n256_a3000/sf_elo_3000/stockfish_match.pgn",
            "results/phase6_kaggle_cpu/harvest_a3000_topup/p4a_mcts_pareto_results/mcts256_loop_50m_r8_n256_a3000_topup/sf_elo_3000/stockfish_match.pgn",
            "results/phase6_kaggle_cpu/harvest_a3190/p4a_mcts_pareto_results/mcts256_loop_50m_r8_n256_a3190/sf_elo_3190/stockfish_match.pgn",
            "results/phase7_kaggle_cpu/harvest_a3190_topup/p4a_mcts_pareto_results/mcts256_loop_50m_r8_n256_a3190_topup/sf_elo_3190/stockfish_match.pgn",
        ],
    },
    "sf256_dense_58m": {
        "focus_matcher": "scale_50m",
        "relative_pgns": [
            "results/phase4_mcts256_pareto/harvest/scale50m_mcts256/a2600/p4a_mcts_pareto_results/mcts256_scale_50m_n256_a2600/sf_elo_2600/stockfish_match.pgn",
            "results/phase4_mcts256_pareto/harvest/scale50m_mcts256/a2800/p4a_mcts_pareto_results/mcts256_scale_50m_n256_a2800/sf_elo_2800/stockfish_match.pgn",
            "results/phase4_mcts256_pareto/harvest/scale50m_mcts256/a3000/p4a_mcts_pareto_results/mcts256_scale_50m_n256_a3000/sf_elo_3000/stockfish_match.pgn",
            "results/phase4_mcts256_pareto/harvest/scale50m_mcts256/a3190/p4a_mcts_pareto_results/mcts256_scale_50m_n256_a3190/sf_elo_3190/stockfish_match.pgn",
        ],
    },
}

REL_H2H256_AUDIT = "results/phase18_kaggle_cpu/h2h256_loop_vs_dense_audit.json"
REL_LOOP256_AUDIT = "results/phase7_kaggle_cpu/loop50m_mcts256_80g_sealed_audit.json"
REL_DENSE256_AUDIT = "results/phase4_mcts256_pareto/harvest/scale50m_mcts256/scale50m_mcts256_80g_forensic_audit.json"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_for_json(payload), indent=2, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _resolve_sf171_binary(cli_sf_bin: str | None) -> Path:
    if cli_sf_bin and cli_sf_bin.strip():
        return Path(cli_sf_bin.strip())
    env_bin = os.environ.get("CHESSFM_SF171_BIN", "").strip()
    if env_bin:
        return Path(env_bin)
    candidates = (
        Path(tempfile.gettempdir())
        / "stockfish_17_1"
        / "stockfish"
        / "stockfish-ubuntu-x86-64-avx2",
        REPO_ROOT
        / "results"
        / "phase5_onnx_parity"
        / "sf171_bin"
        / "extracted"
        / "stockfish"
        / "stockfish-ubuntu-x86-64-avx2",
        REPO_ROOT / "bin" / "stockfish-17.1",
    )
    for cand in candidates:
        if cand.exists():
            return cand
    found = shutil.which("stockfish")
    if found:
        return Path(found)
    raise FileNotFoundError("Stockfish 17.1 binary not found.")


def _loop1m_worker(args: tuple[str, int, list[tuple[str, str]]]) -> dict[str, list[Any]]:
    """Worker computing exact FP32 LoopChess-1M R=8 (wdl_swing, entropy_r8, m_raw, post_raw)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch

    from chessfm.chess_transformer.board_encoding import encode_fen_mode0
    from chessfm.chess_transformer.move_vocab import MOVE_TO_IDX, flip_move_uci
    from chessfm.engine.uci import load_chess_transformer_checkpoint

    ckpt_path, batch_size, items = args
    torch.set_num_threads(1)
    model = load_chess_transformer_checkpoint(ckpt_path, device="cpu", preset="loop_1m")
    model.eval()

    out: dict[str, list[Any]] = {}
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            full_fens = [full_f for _, full_f in chunk]
            boards = [chess.Board(full_f) for full_f in full_fens]
            x = torch.from_numpy(
                np.stack([encode_fen_mode0(full_f) for full_f in full_fens], axis=0)
            ).float()

            e = model.forward_prelude(x)
            h = model.forward_core_step(e, e, loop_idx=0, total_loops=8)
            out1 = model.forward_coda(h)
            for li in range(1, 8):
                h = model.forward_core_step(h, e, loop_idx=li, total_loops=8)
            out8 = model.forward_coda(h)

            w1 = torch.softmax(out1["wdl_logits"].float(), dim=-1).numpy().astype(np.float64)
            w8 = torch.softmax(out8["wdl_logits"].float(), dim=-1).numpy().astype(np.float64)
            ev1 = w1[:, 0] + 0.5 * w1[:, 1]
            ev8 = w8[:, 0] + 0.5 * w8[:, 1]
            swings = np.abs(ev8 - ev1)
            pol8 = out8["policy_logits"].float().numpy().astype(np.float64)

            for bi, ((fen4, _), bd) in enumerate(zip(chunk, boards, strict=True)):
                is_b = bd.turn == chess.BLACK
                legal_moves = list(bd.legal_moves)
                logits_list: list[float] = []
                best_logit = -1e30
                best_move: chess.Move | None = None
                for mv in legal_moves:
                    u = mv.uci()
                    key = flip_move_uci(u) if is_b else u
                    idx = MOVE_TO_IDX.get(key, -1)
                    val = float(pol8[bi, idx]) if idx >= 0 else -1e9
                    logits_list.append(val)
                    if val > best_logit:
                        best_logit = val
                        best_move = mv
                assert best_move is not None
                l_arr = np.asarray(logits_list, dtype=np.float64)
                l_shift = l_arr - np.max(l_arr)
                exp_l = np.exp(l_shift)
                probs = exp_l / np.maximum(np.sum(exp_l), 1e-300)
                log_p = l_shift - np.log(np.maximum(np.sum(exp_l), 1e-300))
                ent = float(max(0.0, -np.sum(np.where(probs > 1e-30, probs * log_p, 0.0))))

                bd.push(best_move)
                post_f4 = canonical_fen4(bd.fen())
                term_eval: float | None = None
                if bd.is_checkmate():
                    term_eval = -CP_CLIP if bd.turn == chess.WHITE else CP_CLIP
                elif bd.is_stalemate() or bd.is_insufficient_material():
                    term_eval = 0.0

                out[fen4] = [
                    float(swings[bi]),
                    ent,
                    best_move.uci(),
                    post_f4,
                    term_eval,
                ]
    return out


def _evaluate_loop1m_fens(
    unique_pre_fens: dict[str, str],
    cache_path: Path,
    *,
    ckpt_path: Path,
    workers: int,
    batch_size: int = 128,
    checkpoint_batch: int = 4096,
) -> dict[str, Loop1MInferenceRow]:
    raw_cache: dict[str, list[Any]] = {}
    for seed_path in SEED_LOOP1M_CACHES:
        if seed_path.exists():
            seed_data = json.loads(seed_path.read_text(encoding="utf-8"))
            for k, v in seed_data.items():
                if k in unique_pre_fens:
                    raw_cache[str(k)] = v
    if cache_path.exists():
        raw_cache.update(json.loads(cache_path.read_text(encoding="utf-8")))

    missing = [(k, v) for k, v in unique_pre_fens.items() if k not in raw_cache]
    print(
        f"[INTERP #24] LoopChess-1M pre-move FEN4s: {len(unique_pre_fens)} "
        f"(cached={len(unique_pre_fens) - len(missing)}, to_eval={len(missing)})",
        flush=True,
    )
    if missing:
        t0 = time.perf_counter()
        done = 0
        for start in range(0, len(missing), checkpoint_batch):
            batch = missing[start : start + checkpoint_batch]
            if workers <= 1 or len(batch) < 128:
                raw_cache.update(_loop1m_worker((str(ckpt_path), batch_size, batch)))
            else:
                chunk_size = max(1, (len(batch) + workers - 1) // workers)
                tasks = [
                    (str(ckpt_path), batch_size, batch[i : i + chunk_size])
                    for i in range(0, len(batch), chunk_size)
                ]
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    for res in ex.map(_loop1m_worker, tasks):
                        raw_cache.update(res)
            done += len(batch)
            elapsed = time.perf_counter() - t0
            rate = done / max(elapsed, 1e-6)
            eta = (len(missing) - done) / max(rate, 1e-6)
            _atomic_write_json(cache_path, raw_cache)
            print(
                f"[INTERP #24] Loop1M {done}/{len(missing)} "
                f"({rate:.1f} pos/s, elapsed={elapsed:.1f}s, eta={eta:.1f}s)",
                flush=True,
            )

    return {
        fen4: Loop1MInferenceRow(
            wdl_swing=float(vals[0]),
            entropy_r8=float(vals[1]),
            m_raw_uci=str(vals[2]),
            post_raw_fen4=str(vals[3]),
            post_raw_terminal_eval_white=(float(vals[4]) if vals[4] is not None else None),
        )
        for fen4, vals in raw_cache.items()
        if fen4 in unique_pre_fens
    }


def _sf_eval_chunk(args: tuple[str, int, int, list[tuple[str, str]]]) -> dict[str, float]:
    """Worker evaluating ``(fen4, full_fen)`` positions with Stockfish 17.1."""
    sf_bin, depth, hash_mb, items = args
    eng = chess.engine.SimpleEngine.popen_uci(sf_bin)
    try:
        name = str(eng.id.get("name", ""))
        if "17.1" not in name:
            raise RuntimeError(f"Expected Stockfish 17.1, got {name!r}")
        eng.configure({"Threads": 1, "Hash": int(hash_mb)})
        out: dict[str, float] = {}
        limit = chess.engine.Limit(depth=int(depth))
        for fen4, full_fen in items:
            board = chess.Board(full_fen)
            if board.is_checkmate():
                out[fen4] = -CP_CLIP if board.turn == chess.WHITE else CP_CLIP
                continue
            if board.is_stalemate() or board.is_insufficient_material():
                out[fen4] = 0.0
                continue
            info = eng.analyse(board, limit)
            score = info["score"].white()
            cp = score.score(mate_score=int(CP_CLIP))
            out[fen4] = float(max(-CP_CLIP, min(CP_CLIP, float(cp if cp is not None else 0.0))))
        return out
    finally:
        eng.quit()


def _evaluate_sf_fens(
    unique_fens: dict[str, str],
    cache_path: Path,
    *,
    sf_bin: Path,
    depth: int,
    workers: int,
    hash_mb: int,
    tag: str,
    checkpoint_batch: int = 4000,
) -> dict[str, float]:
    eval_map: dict[str, float] = {}
    for seed_path in SEED_SF_CACHES:
        if seed_path.exists():
            raw = json.loads(seed_path.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if k in unique_fens:
                    eval_map[str(k)] = float(v)
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            eval_map[str(k)] = float(v)

    missing = [(k, v) for k, v in unique_fens.items() if k not in eval_map]
    print(
        f"[INTERP #24] SF17.1 d={depth} ({tag}): {len(unique_fens)} FEN4s "
        f"(cached={len(unique_fens) - len(missing)}, to_eval={len(missing)})",
        flush=True,
    )
    if not missing:
        return eval_map

    t0 = time.perf_counter()
    done = 0
    for start in range(0, len(missing), checkpoint_batch):
        batch = missing[start : start + checkpoint_batch]
        if workers <= 1 or len(batch) < 64:
            eval_map.update(_sf_eval_chunk((str(sf_bin), depth, hash_mb, batch)))
        else:
            n_chunks = max(workers * 4, 8)
            chunk_size = max(1, (len(batch) + n_chunks - 1) // n_chunks)
            tasks = [
                (str(sf_bin), depth, hash_mb, batch[i : i + chunk_size])
                for i in range(0, len(batch), chunk_size)
            ]
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for res in ex.map(_sf_eval_chunk, tasks):
                    eval_map.update(res)
        done += len(batch)
        elapsed = time.perf_counter() - t0
        rate = done / max(elapsed, 1e-6)
        eta = (len(missing) - done) / max(rate, 1e-6)
        _atomic_write_json(cache_path, eval_map)
        print(
            f"[INTERP #24] SF17.1 ({tag}) {done}/{len(missing)} "
            f"({rate:.1f} pos/s, elapsed={elapsed:.1f}s, eta={eta:.1f}s)",
            flush=True,
        )

    return eval_map


def _load_four_match_specs() -> list[CircuitBreakerMatchSpec]:
    s12 = json.loads((REPO_ROOT / REL_P5_M12_SUMMARY).read_text(encoding="utf-8"))
    s3 = json.loads((REPO_ROOT / REL_P5_M3_SUMMARY).read_text(encoding="utf-8"))
    m4 = json.loads((REPO_ROOT / REL_M4_AUDIT).read_text(encoding="utf-8"))

    m1 = s12["match1_c_vs_d"]
    m2 = s12["match2_a_vs_b"]
    m3_d = s3["match_c_vs_always16"]

    def _from_p5(mid: str, label: str, d: dict[str, Any]) -> CircuitBreakerMatchSpec:
        bt = d["logistic_elo_diff_p1_minus_p2"]
        perm = d["opening_pair_sign_flip_permutation"]
        t1 = d["player1_telemetry"]
        t2 = d["player2_telemetry"]
        n_games = int(d["total_games"])
        mean_plies_p = float((int(t1["total_moves"]) + int(t2["total_moves"])) / (2.0 * n_games))
        return CircuitBreakerMatchSpec(
            match_id=mid,
            label=label,
            arm1_name=str(d["player1"]),
            arm2_name=str(d["player2"]),
            n_games=n_games,
            n_pairs=int(d["completed_pairs"]),
            wins_p1=int(d["wins_p1"]),
            draws=int(d["draws"]),
            losses_p1=int(d["losses_p1"]),
            score_p1=float(d["score_p1"]),
            score_rate_p1=float(d["score_rate_p1"]),
            elo_delta=float(bt["elo"]),
            elo_ci_low=float(bt["ci_low"]),
            elo_ci_high=float(bt["ci_high"]),
            elo_se=float(bt["std_error"]),
            pair_perm_p_one=float(perm["p_one_sided"]),
            pair_perm_p_two=float(perm["p_two_sided"]),
            arm1_gflops_per_move=float(t1["empirical_gflops_per_move_p4a"]),
            arm2_gflops_per_move=float(t2["empirical_gflops_per_move_p4a"]),
            arm1_nn_evals_per_move=float(t1["mean_nn_evals_per_move"]),
            arm2_nn_evals_per_move=float(t2["mean_nn_evals_per_move"]),
            mean_plies_per_player=mean_plies_p,
        )

    m4_bt = m4["bt_elo_delta"]
    m4_t = m4["telemetry_audit"]
    m4_spec = CircuitBreakerMatchSpec(
        match_id="M4_CB64_vs_Always4",
        label="CB-64 vs Always-MCTS-4 (Prospective Crossover)",
        arm1_name=str(m4["player_a"]),
        arm2_name=str(m4["player_b"]),
        n_games=int(m4["total_games"]),
        n_pairs=int(m4["total_pairs"]),
        wins_p1=int(m4["wins_p1"]),
        draws=int(m4["draws"]),
        losses_p1=int(m4["losses_p1"]),
        score_p1=float(m4["score_p1"]),
        score_rate_p1=float(m4["score_rate_p1"]),
        elo_delta=float(m4_bt["elo"]),
        elo_ci_low=float(m4_bt["ci_low"]),
        elo_ci_high=float(m4_bt["ci_high"]),
        elo_se=float(m4_bt["std_error"]),
        pair_perm_p_one=float(m4["pair_perm_p_one"]),
        pair_perm_p_two=float(m4["pair_perm_p_two"]),
        arm1_gflops_per_move=float(m4_t["cb64"]["empirical_gflops_per_move"]),
        arm2_gflops_per_move=float(m4_t["always4"]["empirical_gflops_per_move"]),
        arm1_nn_evals_per_move=float(m4_t["cb64"]["mean_nn_evals_per_move"]),
        arm2_nn_evals_per_move=float(m4_t["always4"]["mean_nn_evals_per_move"]),
        mean_plies_per_player=float(m4["pgn_replay_audit"]["mean_plies"] / 2.0),
    )

    return [
        _from_p5("M1_CB64_vs_Rand64", "CB-64 vs Random-64 (Iso-FLOP)", m1),
        _from_p5("M2_CB16_vs_Rand16", "CB-16 vs Random-16 (Iso-FLOP)", m2),
        _from_p5("M3_CB64_vs_Always16", "CB-64 vs Always-MCTS-16 (Uniform)", m3_d),
        m4_spec,
    ]


REL_INTERP21_FULL = "results/phase17_interp21/interp21_cb_microaudit.json"


def _extract_interp21_counterfactual_q4(
    interp21_summary: dict[str, Any],
    interp21_full: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    zf = interp21_summary["zero_fit_vs_observed_summary"]
    cf_full = (interp21_full or {}).get("mcts4_counterfactual", {})
    out: dict[str, dict[str, float]] = {}
    for thr_key, net_key, gross_key in (
        ("cp_150", "cp_150_q_net_vs_full_200op", "cp_150_q_gross_vs_full_200op"),
        ("cp_200", "cp_200_q_net_vs_full_200op", None),
        ("cp_300", "cp_300_q_net_vs_full_200op", None),
    ):
        if net_key not in zf:
            continue
        m4n = zf[net_key]["prospective_m4_cb64_vs_always4"]
        if thr_key in cf_full and "overall" in cf_full[thr_key]:
            q4_gross = float(cf_full[thr_key]["overall"]["q_gross"]["rate"])
        elif gross_key and gross_key in zf:
            q4_gross = float(zf[gross_key]["prospective_m4_cb64_vs_always4"]["q_4_all"])
        elif thr_key == "cp_200" and "headline_micro_metrics_200cp" in interp21_summary:
            q4_gross = float(
                interp21_summary["headline_micro_metrics_200cp"]["q_4_counterfactual_gross"]["rate"]
            )
        else:
            q4_gross = float(m4n["q_4_all"])
        out[thr_key] = {
            "q_4_net": float(m4n["q_4_all"]),
            "q_4_gross": q4_gross,
            "r_star_net": float(m4n["r_star_mcts4"]),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run INTERP #24 (Part 24A Live CB-64 vs Always-4 + Part 24B 206g MCTS-256 Autopsy)."
    )
    parser.add_argument("--sf-bin", type=str, default=None, help="Path to Stockfish 17.1 binary.")
    parser.add_argument("--depth", type=int, default=10, help="Stockfish evaluation depth.")
    parser.add_argument("--workers", type=int, default=2, help="Parallel CPU workers.")
    parser.add_argument("--hash-mb", type=int, default=64, help="Hash MB per Stockfish worker.")
    parser.add_argument(
        "--m4-openings",
        type=int,
        default=100,
        help="Number of paired openings of INTERP #21B (max 100 = 200 games).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    sf_bin = _resolve_sf171_binary(args.sf_bin)
    eng = chess.engine.SimpleEngine.popen_uci(str(sf_bin))
    sf_version = str(eng.id.get("name", ""))
    eng.quit()
    if "17.1" not in sf_version:
        raise RuntimeError(f"Expected Stockfish 17.1, got {sf_version!r}")
    print(
        f"[INTERP #24] Verified engine: {sf_version} "
        f"(depth={args.depth}, workers={args.workers}, m4_openings={args.m4_openings})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Part 24A: 4-Match 1,400g Frontier + Live 200g INTERP #21B Closure
    # ------------------------------------------------------------------
    interp21_summary = json.loads((REPO_ROOT / REL_INTERP21_SUMMARY).read_text(encoding="utf-8"))
    m4_audit = json.loads((REPO_ROOT / REL_M4_AUDIT).read_text(encoding="utf-8"))
    match_specs = _load_four_match_specs()
    part24a_frontier = compute_four_match_frontier(
        match_specs, interp21_summary["zero_fit_vs_observed_summary"]
    )

    max_op = int(args.m4_openings) if args.m4_openings < 100 else None
    m4_games, m4_tel, m4_tel_audit = parse_m4_pgn_and_telemetry(
        REPO_ROOT / REL_M4_PGN,
        REPO_ROOT / REL_M4_TELEMETRY,
        max_openings=max_op,
        tau_30=TAU_30_PREREG,
    )
    print(
        f"[INTERP #24A] Parsed M4: {len(m4_games)} games, "
        f"{m4_tel_audit['total_plies_parsed']} plies, "
        f"join_mismatches={m4_tel_audit['join_mismatches']}, "
        f"threshold_mismatches={m4_tel_audit['trigger_threshold_mismatches']}",
        flush=True,
    )

    m4_pre_fens = collect_m4_unique_pre_fens(m4_games)
    loop1m_map = _evaluate_loop1m_fens(
        m4_pre_fens,
        CACHE_DIR / "loop1m_r8_fen4_cache.json",
        ckpt_path=CKPT_LOOP_1M,
        workers=args.workers,
    )
    m4_sf_fens = collect_m4_unique_sf_fens(m4_games, loop1m_map)

    # ------------------------------------------------------------------
    # Part 24B: Parse all 206 Super-GM MCTS-256 games
    # ------------------------------------------------------------------
    games_256: dict[str, list[Any]] = {}
    for pid, spec in MCTS256_POOL_SPECS.items():
        paths = [REPO_ROOT / rel for rel in spec["relative_pgns"]]
        for p in paths:
            if not p.exists():
                raise FileNotFoundError(f"Missing audited PGN for {pid}: {p.name}")
        games_256[pid] = parse_pgn_files(
            paths, pool_id=pid, focus_player_matcher=spec["focus_matcher"]
        )
        print(
            f"[INTERP #24B] Parsed {pid:22s}: {len(games_256[pid]):3d} games, "
            f"{sum(g.plies for g in games_256[pid]):5d} plies",
            flush=True,
        )
    fens_256 = collect_unique_nonterminal_fens(games_256)

    # Evaluate combined unique SF 17.1 d=10 FEN4s in one unified cache
    combined_sf_fens = dict(m4_sf_fens)
    combined_sf_fens.update(fens_256)
    sf_eval_map = _evaluate_sf_fens(
        combined_sf_fens,
        CACHE_DIR / "sf171_d10_fen4_cache.json",
        sf_bin=sf_bin,
        depth=args.depth,
        workers=args.workers,
        hash_mb=args.hash_mb,
        tag="24A+24B",
    )

    # Build Part 24A live micro records & closure
    m4_records, m4_fidelity = build_m4_micro_records(
        m4_games, m4_tel, loop1m_map, sf_eval_map, tau_30=TAU_30_PREREG
    )
    interp21_full_path = REPO_ROOT / REL_INTERP21_FULL
    interp21_full = (
        json.loads(interp21_full_path.read_text(encoding="utf-8"))
        if interp21_full_path.exists()
        else None
    )
    cf_q4 = _extract_interp21_counterfactual_q4(interp21_summary, interp21_full)
    m4_bt = m4_audit["bt_elo_delta"]
    part24a_micro = compute_m4_live_micro_closure(
        m4_records,
        observed_m4_score=float(m4_audit["score_rate_p1"]),
        observed_m4_elo=float(m4_bt["elo"]),
        observed_m4_elo_se=float(m4_bt["std_error"]),
        observed_m4_draw_rate=float(m4_audit["draws"] / m4_audit["total_games"]),
        mean_plies_per_player=float(m4_audit["pgn_replay_audit"]["mean_plies"] / 2.0),
        interp21_counterfactual_q4=cf_q4,
        seed=42,
    )

    # Run Part 24B 206g Super-GM MCTS-256 autopsy
    h2h256_audit = json.loads((REPO_ROOT / REL_H2H256_AUDIT).read_text(encoding="utf-8"))
    loop256_audit = json.loads((REPO_ROOT / REL_LOOP256_AUDIT).read_text(encoding="utf-8"))
    dense256_audit = json.loads((REPO_ROOT / REL_DENSE256_AUDIT).read_text(encoding="utf-8"))

    part24b_autopsy = run_interp24b_mcts256_autopsy(
        games_256,
        sf_eval_map,
        h2h_bt_elo=(
            float(h2h256_audit["bt_elo_delta"]["elo"]),
            float(h2h256_audit["bt_elo_delta"]["std_error"]),
        ),
        sf_loop_bt_elo=(
            float(loop256_audit["bradley_terry"]["elo"]),
            float(loop256_audit["bradley_terry"]["std_error"]),
        ),
        sf_dense_bt_elo=(
            float(dense256_audit["bradley_terry"]["elo"]),
            float(dense256_audit["bradley_terry"]["std_error"]),
        ),
        seed=42,
    )

    wall_time = time.perf_counter() - t0
    source_manifest = {
        "part24a": {
            "m4_pgn": REL_M4_PGN,
            "m4_telemetry_jsonl": REL_M4_TELEMETRY,
            "m4_audit": REL_M4_AUDIT,
            "interp21_summary": REL_INTERP21_SUMMARY,
            "phase5_m1_m2_summary": REL_P5_M12_SUMMARY,
            "phase5_m3_summary": REL_P5_M3_SUMMARY,
        },
        "part24b": {pid: list(spec["relative_pgns"]) for pid, spec in MCTS256_POOL_SPECS.items()},
    }

    summary_report = build_compact_interp24_summary(
        part24a_frontier=part24a_frontier,
        part24a_telemetry_audit=m4_tel_audit,
        part24a_fidelity=m4_fidelity,
        part24a_micro_closure=part24a_micro,
        part24b_autopsy=part24b_autopsy,
        sf_version=sf_version,
        depth=int(args.depth),
        unique_fens_24a_loop1m=len(m4_pre_fens),
        unique_fens_24a_sf=len(m4_sf_fens),
        unique_fens_24b_sf=len(fens_256),
        wall_time_sec=wall_time,
        source_manifest=source_manifest,
    )

    full_report = sanitize_for_json(
        {
            **summary_report,
            "part24b_mcts256_non_transitivity_and_loo_jackknife": part24b_autopsy,
        }
    )

    for label, payload in (("full", full_report), ("summary", summary_report)):
        bad_p = verify_no_forbidden_paths(payload)
        if bad_p:
            raise RuntimeError(f"Forbidden paths in {label} JSON: {bad_p[:5]}")
        bad_n = verify_no_nan_inf(payload)
        if bad_n:
            raise RuntimeError(f"Non-finite floats in {label} JSON: {bad_n[:5]}")

    full_path = OUT_DIR / "interp24_report.json"
    summary_path = OUT_DIR / "interp24_summary.json"
    _atomic_write_json(full_path, full_report)
    _atomic_write_json(summary_path, summary_report)

    print(
        f"[INTERP #24] COMPLETE in {wall_time:.1f}s -> "
        f"{summary_path.relative_to(REPO_ROOT)} & {full_path.relative_to(REPO_ROOT)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
