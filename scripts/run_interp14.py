#!/usr/bin/env python3
"""INTERP #14 Local CPU Experiment Runner (Option A — Part 14A + Part 14B).

Executes the Phase 11 INTERP #14 mechanistic investigation on local 2-vCPU CPU
(``torch.set_num_threads(2)``, ``$0.00`` spend) following ``INTERP #13B``'s
falsification of static root WDL calibration:

- **Part 14A — Off-Distribution Depth 2–4 Interior Tree-Leaf WDL Calibration:**
  Collects real depth 2–4 non-terminal rollout leaves from BOTH ``Base R=8`` and
  ``PLN R=12`` Gumbel ``MCTS-64`` trees on phase-stratified ``bench200`` roots
  (``N=32``: ``8`` opening / ``18`` middlegame / ``6`` endgame via
  :func:`select_phase_stratified_indices`), audits 0 overlap against ``bench200``
  roots, ``/tmp/val_shard.bin`` (``100K``), and DeepMind ``10K`` puzzles (``307``
  train-overlapping + full ``10K``), builds a symmetric ``N_leaves = 800`` leaf
  pool, evaluates ALL 3 models (``Base R=8``, ``PLN R=8`` tapped free from
  ``forward_trajectory(num_loops=12)``, and ``PLN R=12``) against verified
  **Stockfish 17.1 ``UCI_ShowWDL depth=12``**, and computes stratified calibration
  + paired permutation / bootstrap / Holm statistics.
- **Part 14B — Paired Gumbel MCTS Move Centipawn Loss & Blunder Rate:**
  Runs exact paired ``nodes=1`` (``N=200``), ``MCTS-16`` (``N=200``), and
  ``MCTS-64`` (``N=32`` phase-stratified) for both ``Base R=8`` and ``PLN R=12``
  with canonical match-harness Gumbel MCTS hyperparameters, verifies FP32 root
  parity (``< 1e-4``) and independent uncached ``MCTS-16`` bit-exactness on
  ``>= 5`` roots, scores all chosen moves with verified **Stockfish 17.1
  ``depth=12``**, and reports clamped CP-loss, raw median/IQR, blunder rates
  (``>=100cp`` / ``>=300cp``), SF 17.1 Top-1 match rate, within-model search
  gains, and Difference-in-Differences search-gain contrasts.

Outputs under ``results/phase11_interp14/``:
- ``interp14a_tree_leaf_calibration.json``
- ``interp14b_paired_mcts_bench200.json``
- ``interp14_summary.json``
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

# Cap BLAS/OpenMP threads BEFORE importing numpy/torch on 2-vCPU VM
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import chess
import chess.engine
import numpy as np
import torch

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.data import CHESSPOS64_DTYPE
from chessfm.chess_transformer.move_vocab import legal_move_mask
from chessfm.engine.mcts import BatchedMCTSEngine, MCTSConfig, PyTorchInferenceBackend
from chessfm.engine.uci import load_chess_transformer_checkpoint
from chessfm.eval.puzzles import load_puzzles_csv
from chessfm.interp.interp14 import (
    CachedInferenceBackend,
    LeafRecordingMCTSEngine,
    build_balanced_leaf_pool,
    canonical_fen4,
    compute_move_cp_loss_metrics,
    evaluate_interp14a_leaf_calibration,
    evaluate_interp14b_search_comparison,
    select_phase_stratified_indices,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import encode_board_chesspos64_key

# ---------------------------------------------------------------------------
# Verified Paths & Constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase11_interp14"
CACHE_DIR = OUT_DIR / "cache"

BENCH200_JSONL = REPO_ROOT / "data_generation" / "eval_benchmark_200.jsonl"
PUZZLES_CSV = REPO_ROOT / "results" / "phase3_loop1m_scaled" / "deepmind_puzzles.csv"
OVERLAP_JSON = (
    REPO_ROOT
    / "results"
    / "phase2_step1_kaggle"
    / "step1_results"
    / "chesspos64_puzzle_overlap.json"
)
VAL_SHARD = Path("/tmp/val_shard.bin")

CKPT_LOOP_50M = REPO_ROOT / "checkpoints" / "prod_loop_50m" / "loop_50m.safetensors"
CKPT_LOOP_50M_PLN = REPO_ROOT / "checkpoints" / "prod_loop_50m_pln" / "loop_50m_pln.safetensors"

PHASE4_BASE_NPZ = (
    REPO_ROOT / "results" / "phase4_interp11_latent_safety" / "cache" / "loop_50m_bench200_r8.npz"
)
PHASE4_PLN_NPZ = (
    REPO_ROOT / "results" / "phase4_circuit_breaker" / "cache" / "loop_50m_pln_bench200_r12_r16.npz"
)
PHASE10_SF171_CACHE = REPO_ROOT / "results" / "phase10_interp13" / "cache" / "sf171_wdl_cache.json"

DEFAULT_SF171_BIN = (
    REPO_ROOT
    / "results"
    / "phase5_onnx_parity"
    / "sf171_bin"
    / "extracted"
    / "stockfish"
    / "stockfish-ubuntu-x86-64-avx2"
)


def _resolve_sf171_binary() -> Path:
    env_bin = os.environ.get("CHESSFM_SF171_BIN", "").strip()
    if env_bin:
        return Path(env_bin)
    return DEFAULT_SF171_BIN


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(sanitize_for_json(payload), indent=2), encoding="utf-8")
    tmp.replace(path)


def _gumbel_mcts_config(nodes: int) -> MCTSConfig:
    return MCTSConfig(
        nodes=int(nodes),
        search_mode="auto",
        batch_size=16,
        c_puct_init=1.5,
        gumbel_m=16,
        gumbel_noise=False,
        seed=42,
        use_tt=True,
    )


def _verify_and_open_sf171(
    sf_bin: Path, *, threads: int = 2, hash_mb: int = 64
) -> tuple[chess.engine.SimpleEngine, str]:
    if not sf_bin.exists():
        raise FileNotFoundError(f"Verified Stockfish 17.1 binary not found at {sf_bin}")
    engine = chess.engine.SimpleEngine.popen_uci(str(sf_bin))
    sf_name = str(engine.id.get("name", ""))
    if "17.1" not in sf_name:
        engine.quit()
        raise RuntimeError(f"HARD ABORT: Expected Stockfish 17.1, got {sf_name!r} from {sf_bin}!")
    engine.configure({"Threads": int(threads), "Hash": int(hash_mb)})
    return engine, sf_name


def _canonical_stm_fen4(board: chess.Board) -> str:
    b = board.mirror() if board.turn == chess.BLACK else board
    return canonical_fen4(b.fen())


def _load_bench200() -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in BENCH200_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 200:
        raise RuntimeError(f"Expected 200 bench200 rows, got {len(rows)}")
    return rows


def _verify_root_fp32_parity(
    model_tag: str,
    root_boards: list[chess.Board],
    cached_backend: CachedInferenceBackend,
) -> dict[str, Any]:
    """Verify FP32 root policy_probs & wdl_probs against Phase 4 bench200 caches (< 1e-4)."""
    if model_tag == "base_r8":
        z = np.load(PHASE4_BASE_NPZ)
        ref_pol_logits = z["policy_logits"][:, 7, :].astype(np.float32)
        ref_wdl_logits = z["wdl_logits"][:, 7, :].astype(np.float32)
        ref_path = str(PHASE4_BASE_NPZ)
    elif model_tag == "pln_r12":
        z = np.load(PHASE4_PLN_NPZ)
        ref_pol_logits = z["policy_logits_12"].astype(np.float32)
        ref_wdl_logits = z["wdl_logits_12"].astype(np.float32)
        ref_path = str(PHASE4_PLN_NPZ)
    else:
        raise ValueError(f"Unknown model_tag for parity check: {model_tag!r}")

    masks = np.stack(
        [legal_move_mask(b, flipped=(b.turn == chess.BLACK)) for b in root_boards], axis=0
    )
    pol_t = torch.from_numpy(ref_pol_logits).float()
    mask_t = torch.from_numpy(masks).bool()
    has_legal = mask_t.any(dim=-1, keepdim=True)
    ref_pol_probs = torch.softmax(pol_t.masked_fill(~mask_t, -1e9), dim=-1)
    ref_pol_probs = torch.where(has_legal, ref_pol_probs, torch.zeros_like(ref_pol_probs)).numpy()
    ref_wdl_probs = torch.softmax(torch.from_numpy(ref_wdl_logits).float(), dim=-1).numpy()

    fresh_pol = np.empty_like(ref_pol_probs)
    fresh_wdl = np.empty_like(ref_wdl_probs)
    for i, b in enumerate(root_boards):
        entry = cached_backend.get_cached(canonical_fen4(b.fen()))
        assert entry is not None, f"Missing cached root {i}"
        fresh_pol[i] = entry[0]
        fresh_wdl[i] = entry[1]

    pol_max_diff = float(
        np.max(np.abs(fresh_pol.astype(np.float64) - ref_pol_probs.astype(np.float64)))
    )
    wdl_max_diff = float(
        np.max(np.abs(fresh_wdl.astype(np.float64) - ref_wdl_probs.astype(np.float64)))
    )
    print(
        f"  [Parity {model_tag}] vs {Path(ref_path).name}: "
        f"pol_prob_max_abs_diff={pol_max_diff:.3e}, wdl_prob_max_abs_diff={wdl_max_diff:.3e}",
        flush=True,
    )
    if pol_max_diff >= 1e-4 or wdl_max_diff >= 1e-4:
        raise RuntimeError(
            f"FP32 root parity violation for {model_tag}: "
            f"pol_diff={pol_max_diff:.3e}, wdl_diff={wdl_max_diff:.3e}"
        )
    return {
        "reference_cache": ref_path,
        "policy_prob_max_abs_diff": pol_max_diff,
        "wdl_prob_max_abs_diff": wdl_max_diff,
        "threshold": 1e-4,
        "passed": True,
    }


def _collect_phase0_children_for_root(
    board: chess.Board,
    policy_row: np.ndarray,
    *,
    gumbel_m: int = 16,
    nodes_budget: int = 16,
) -> list[chess.Board]:
    """Identify the exact Phase-0 Gumbel child boards evaluated under ``gumbel_noise=False``."""
    legal_moves = list(board.legal_moves)
    if len(legal_moves) <= 1 or nodes_budget <= 1:
        return []
    priors = BatchedMCTSEngine._extract_legal_priors(board, policy_row)
    logits = {mv: math.log(max(priors.get(mv.uci(), 0.0), 1e-12)) for mv in legal_moves}
    m_top = min(max(1, gumbel_m), len(legal_moves))
    candidates = sorted(legal_moves, key=lambda mv: logits[mv], reverse=True)[:m_top]
    remaining = max(0, nodes_budget - 1)
    planned = candidates[:remaining]
    children: list[chess.Board] = []
    for mv in planned:
        child = board.copy(stack=False)
        child.push(mv)
        if not child.is_game_over():
            children.append(child)
    return children


def run_model_mcts_stage(
    *,
    model_tag: str,
    ckpt_path: Path,
    num_loops: int,
    bench_rows: list[dict[str, Any]],
    mcts16_indices: list[int],
    mcts64_indices: list[int],
    cache_path: Path,
    t_run_start: float,
    max_seconds: float | None = None,
    n_uncached_verify: int = 5,
    batch_size: int = 16,
    mcts16_chunk_roots: int = 20,
) -> tuple[dict[str, Any], bool]:
    """Run nodes=1, MCTS-64 (+ free MCTS-16), uncached verify, and remaining MCTS-16.

    Returns ``(state, completed)``. When ``max_seconds`` is set and reached
    between atomic checkpoints, returns ``(state, False)`` cleanly for resume.
    """
    state: dict[str, Any] = {
        "model_tag": model_tag,
        "checkpoint": str(ckpt_path),
        "num_loops": int(num_loops),
        "nodes1": {},
        "mcts16": {},
        "mcts64": {},
        "leaves_d24_by_root": {},
        "parity": None,
        "uncached_verify_per_root": {},
        "uncached_verify": None,
    }
    if cache_path.exists():
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        if loaded.get("model_tag") == model_tag and int(loaded.get("num_loops", -1)) == int(
            num_loops
        ):
            state.update(loaded)
            state.setdefault("uncached_verify_per_root", {})

    verify_roots = mcts64_indices[: max(5, int(n_uncached_verify))]
    need_nodes1 = [i for i in range(len(bench_rows)) if str(i) not in state["nodes1"]]
    need_mcts64 = [
        i
        for i in mcts64_indices
        if str(i) not in state["mcts64"]
        or str(i) not in state["leaves_d24_by_root"]
        or str(i) not in state["mcts16"]
    ]
    need_verify_roots = [i for i in verify_roots if str(i) not in state["uncached_verify_per_root"]]
    need_mcts16_rem = [
        i for i in mcts16_indices if i not in set(mcts64_indices) and str(i) not in state["mcts16"]
    ]
    need_parity = state.get("parity") is None

    if (
        not need_nodes1
        and not need_mcts64
        and not need_verify_roots
        and not need_mcts16_rem
        and not need_parity
        and state.get("uncached_verify") is not None
    ):
        print(f"[{model_tag}] Reusing complete MCTS cache from {cache_path}", flush=True)
        return state, True

    def _budget_exceeded() -> bool:
        return (
            max_seconds is not None
            and max_seconds > 0
            and (time.perf_counter() - t_run_start) >= max_seconds
        )

    t_model0 = time.perf_counter()
    print(
        f"[{model_tag}] Loading {ckpt_path.name} (num_loops={num_loops}, threads={torch.get_num_threads()})...",
        flush=True,
    )
    model = load_chess_transformer_checkpoint(
        str(ckpt_path), preset="loop_50m", looped=True, device="cpu", strict=True
    )
    model.eval()
    raw_backend = PyTorchInferenceBackend(
        model, device="cpu", num_loops=num_loops, amp_dtype="none"
    )
    cached_backend = CachedInferenceBackend(raw_backend)

    root_boards = [chess.Board(r["fen"]) for r in bench_rows]

    # Step 1: Precompute all 200 roots only when parity or nodes=1 still needed
    if need_parity or need_nodes1:
        t0 = time.perf_counter()
        n_roots_eval = cached_backend.precompute(root_boards, batch_size=batch_size)
        print(
            f"[{model_tag}] Precomputed {n_roots_eval} roots (bs={batch_size}) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        if need_parity:
            state["parity"] = _verify_root_fp32_parity(model_tag, root_boards, cached_backend)
        if need_nodes1:
            cfg1 = _gumbel_mcts_config(1)
            for i in need_nodes1:
                eng1 = BatchedMCTSEngine(cached_backend, cfg1)
                res1 = eng1.search(root_boards[i])
                state["nodes1"][str(i)] = {
                    "best_move_uci": res1.best_move.uci(),
                    "wdl": list(res1.wdl),
                    "score_cp": float(res1.score_cp),
                    "nodes": int(res1.nodes),
                }
        _atomic_write_json(cache_path, state)
        print(f"[{model_tag}] Completed parity + nodes=1 on {len(bench_rows)} roots.", flush=True)

    # Step 2: MCTS-64 on phase-stratified subset (+ immediate FREE MCTS-16 + inline verify on first 5!)
    cfg16 = _gumbel_mcts_config(16)
    cfg64 = _gumbel_mcts_config(64)
    verify_set = set(verify_roots)

    if need_mcts64 or need_verify_roots:
        t64 = time.perf_counter()
        work_64 = sorted(set(need_mcts64) | set(need_verify_roots))
        print(
            f"[{model_tag}] Running MCTS-64 + free MCTS-16 + leaf collection on "
            f"{len(work_64)}/{len(mcts64_indices)} phase-stratified roots...",
            flush=True,
        )
        for pos_idx, root_i in enumerate(work_64, start=1):
            if _budget_exceeded():
                print(
                    f"[{model_tag}] Soft time budget ({max_seconds:.0f}s) reached before root {root_i}; "
                    "checkpoint saved.",
                    flush=True,
                )
                del model
                return state, False

            evals_before = cached_backend.total_nn_evals
            rec_eng = LeafRecordingMCTSEngine(cached_backend, cfg64)
            res64, leaves = rec_eng.search_and_collect_leaves(
                root_boards[root_i], root_idx=root_i, nodes=64, min_depth=2, max_depth=4
            )
            new_evals = cached_backend.total_nn_evals - evals_before

            # Immediate MCTS-16 on the exact same warm CachedInferenceBackend -> 0 extra NN evals!
            ev_pre_16 = cached_backend.total_nn_evals
            res16 = BatchedMCTSEngine(cached_backend, cfg16).search(root_boards[root_i])
            extra_16 = cached_backend.total_nn_evals - ev_pre_16
            if extra_16 != 0:
                raise RuntimeError(
                    f"Expected 0 extra NN evals for MCTS-16 after MCTS-64 on root {root_i}, got {extra_16}"
                )

            state["mcts64"][str(root_i)] = {
                "best_move_uci": res64.best_move.uci(),
                "pv_uci": [m.uci() for m in res64.pv],
                "wdl": list(res64.wdl),
                "score_cp": float(res64.score_cp),
                "nodes": int(res64.nodes),
                "new_nn_evals": int(new_evals),
                "n_raw_leaves_d24": len(leaves),
            }
            state["mcts16"][str(root_i)] = {
                "best_move_uci": res16.best_move.uci(),
                "pv_uci": [m.uci() for m in res16.pv],
                "wdl": list(res16.wdl),
                "score_cp": float(res16.score_cp),
                "nodes": int(res16.nodes),
            }
            state["leaves_d24_by_root"][str(root_i)] = leaves

            # Independent fresh uncached MCTS-16 bit-exactness verification on the first 5 roots
            if root_i in verify_set and str(root_i) not in state["uncached_verify_per_root"]:
                res_fresh = BatchedMCTSEngine(raw_backend, cfg16).search(root_boards[root_i])
                wdl_diff = float(
                    np.max(
                        np.abs(
                            np.asarray(res16.wdl, dtype=np.float64)
                            - np.asarray(res_fresh.wdl, dtype=np.float64)
                        )
                    )
                )
                exact_match = res16.best_move.uci() == res_fresh.best_move.uci()
                state["uncached_verify_per_root"][str(root_i)] = {
                    "root_idx": int(root_i),
                    "cached_move": res16.best_move.uci(),
                    "fresh_uncached_move": res_fresh.best_move.uci(),
                    "exact_move_match": bool(exact_match),
                    "post_mcts64_extra_nn_evals": int(extra_16),
                    "wdl_max_abs_diff": wdl_diff,
                }
                if not exact_match or wdl_diff >= 1e-4:
                    raise RuntimeError(
                        f"Cached vs uncached MCTS-16 mismatch on {model_tag} root {root_i}: "
                        f"cached={res16.best_move.uci()} fresh={res_fresh.best_move.uci()} diff={wdl_diff:.3e}"
                    )

            _atomic_write_json(cache_path, state)
            dt = time.perf_counter() - t64
            eta = (dt / pos_idx) * (len(work_64) - pos_idx)
            print(
                f"  [{model_tag} MCTS-64+16] {pos_idx}/{len(work_64)} root={root_i} "
                f"m64={res64.best_move.uci()} m16={res16.best_move.uci()} "
                f"evals={new_evals} leaves_d24={len(leaves)} elapsed={dt:.1f}s (eta={eta:.0f}s)",
                flush=True,
            )

    # Finalize uncached_verify summary once all verify_roots are complete
    if all(str(r) in state["uncached_verify_per_root"] for r in verify_roots):
        rows_ver = [state["uncached_verify_per_root"][str(r)] for r in verify_roots]
        state["uncached_verify"] = {
            "n_roots_verified": len(rows_ver),
            "all_exact_move_match": all(bool(r["exact_move_match"]) for r in rows_ver),
            "all_zero_extra_evals_post_mcts64": all(
                int(r["post_mcts64_extra_nn_evals"]) == 0 for r in rows_ver
            ),
            "max_wdl_abs_diff": max(float(r["wdl_max_abs_diff"]) for r in rows_ver),
            "per_root": rows_ver,
        }
        _atomic_write_json(cache_path, state)

    # Step 3: Remaining MCTS-16 roots in atomic 20-root chunks (batched at bs=16!)
    still_need_16 = [i for i in mcts16_indices if str(i) not in state["mcts16"]]
    if still_need_16:
        t16 = time.perf_counter()
        total_chunks = (len(still_need_16) + mcts16_chunk_roots - 1) // mcts16_chunk_roots
        print(
            f"[{model_tag}] Running remaining MCTS-16 on {len(still_need_16)} roots in "
            f"{total_chunks} atomic chunks of {mcts16_chunk_roots} roots (bs={batch_size})...",
            flush=True,
        )
        for c_idx, start in enumerate(range(0, len(still_need_16), mcts16_chunk_roots), start=1):
            if _budget_exceeded():
                print(
                    f"[{model_tag}] Soft time budget ({max_seconds:.0f}s) reached before MCTS-16 chunk "
                    f"{c_idx}/{total_chunks}; checkpoint saved ({len(state['mcts16'])}/{len(mcts16_indices)} done).",
                    flush=True,
                )
                del model
                return state, False

            chunk_roots = still_need_16[start : start + mcts16_chunk_roots]
            cached_backend.precompute([root_boards[i] for i in chunk_roots], batch_size=batch_size)
            chunk_children: list[chess.Board] = []
            for i in chunk_roots:
                entry = cached_backend.get_cached(canonical_fen4(root_boards[i].fen()))
                assert entry is not None
                chunk_children.extend(
                    _collect_phase0_children_for_root(
                        root_boards[i], entry[0], gumbel_m=16, nodes_budget=16
                    )
                )
            n_ch_eval = cached_backend.precompute(chunk_children, batch_size=batch_size)

            for i in chunk_roots:
                res16 = BatchedMCTSEngine(cached_backend, cfg16).search(root_boards[i])
                state["mcts16"][str(i)] = {
                    "best_move_uci": res16.best_move.uci(),
                    "pv_uci": [m.uci() for m in res16.pv],
                    "wdl": list(res16.wdl),
                    "score_cp": float(res16.score_cp),
                    "nodes": int(res16.nodes),
                }
            _atomic_write_json(cache_path, state)
            dt = time.perf_counter() - t16
            done_roots = min(start + mcts16_chunk_roots, len(still_need_16))
            eta = (dt / max(done_roots, 1)) * (len(still_need_16) - done_roots)
            print(
                f"  [{model_tag} MCTS-16 chunk {c_idx}/{total_chunks}] "
                f"{len(state['mcts16'])}/{len(mcts16_indices)} total roots done "
                f"(+{n_ch_eval} child evals, elapsed={dt:.1f}s, eta={eta:.0f}s)",
                flush=True,
            )

    state["cache_stats_last_session"] = cached_backend.stats()
    state["wall_time_last_session_sec"] = float(time.perf_counter() - t_model0)
    _atomic_write_json(cache_path, state)
    del model
    return state, True


def build_local_overlap_sets(bench_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Load exact local overlap-audit sets (bench200, val_shard 100K, DeepMind 10K puzzles)."""
    t0 = time.perf_counter()
    bench_raw_fen4s = {canonical_fen4(r["fen"]) for r in bench_rows}
    bench_stm_fen4s = {_canonical_stm_fen4(chess.Board(r["fen"])) for r in bench_rows}

    # All 100,000 records in /tmp/val_shard.bin via exact 34-byte canonical keys
    val_keys_34b: set[bytes] = set()
    n_val_records = 0
    if VAL_SHARD.exists():
        mm = np.memmap(VAL_SHARD, dtype=CHESSPOS64_DTYPE, mode="r")
        n_val_records = int(mm.shape[0])
        nibbles = mm["board_nibbles"]
        meta = (mm["meta_flags"].astype(np.uint8) & np.uint8(0x1F)).reshape(-1, 1)
        ep = mm["ep_square"].astype(np.uint8).reshape(-1, 1)
        packed = np.concatenate([nibbles, meta, ep], axis=1)  # (N, 34) uint8
        packed_contig = np.ascontiguousarray(packed)
        raw_bytes = packed_contig.tobytes()
        val_keys_34b = {raw_bytes[i : i + 34] for i in range(0, len(raw_bytes), 34)}
        del mm

    # DeepMind 10K puzzles + 307 train-overlapping IDs (all pre-move FEN4 + 34-byte keys)
    all_puzzles = load_puzzles_csv(PUZZLES_CSV)
    ov_data = json.loads(OVERLAP_JSON.read_text(encoding="utf-8"))
    overlap_307_ids = {str(pid) for pid in ov_data.get("overlapping_puzzle_ids", [])}

    puz_10k_keys_34b: set[bytes] = set()
    puz_307_keys_34b: set[bytes] = set()
    puz_10k_fen4s: set[str] = set()
    puz_307_fen4s: set[str] = set()

    for p in all_puzzles:
        bd = chess.Board(p.fen)
        is_307 = p.puzzle_id in overlap_307_ids
        # Record initial puzzle FEN + every pre-move ply along puzzle solution
        for ply_i, mv_uci in enumerate(p.moves):
            f4 = canonical_fen4(bd.fen())
            k34 = encode_board_chesspos64_key(bd, legal_ep_only=True)
            puz_10k_fen4s.add(f4)
            puz_10k_keys_34b.add(k34)
            if is_307:
                puz_307_fen4s.add(f4)
                puz_307_keys_34b.add(k34)
            mv = chess.Move.from_uci(mv_uci)
            if mv not in bd.legal_moves:
                break
            bd.push(mv)
            if ply_i == len(p.moves) - 1:
                f4_end = canonical_fen4(bd.fen())
                k34_end = encode_board_chesspos64_key(bd, legal_ep_only=True)
                puz_10k_fen4s.add(f4_end)
                puz_10k_keys_34b.add(k34_end)
                if is_307:
                    puz_307_fen4s.add(f4_end)
                    puz_307_keys_34b.add(k34_end)

    print(
        f"[Overlap Sets] Loaded bench200={len(bench_raw_fen4s)}, "
        f"val_shard={n_val_records} ({len(val_keys_34b)} unique 34b keys), "
        f"puzzles_10k={len(all_puzzles)} ({len(puz_10k_keys_34b)} keys, "
        f"307-train-ov={len(puz_307_keys_34b)} keys) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return {
        "bench_raw_fen4s": bench_raw_fen4s,
        "bench_stm_fen4s": bench_stm_fen4s,
        "val_keys_34b": val_keys_34b,
        "n_val_records": n_val_records,
        "puz_10k_keys_34b": puz_10k_keys_34b,
        "puz_307_keys_34b": puz_307_keys_34b,
        "puz_10k_fen4s": puz_10k_fen4s,
        "puz_307_fen4s": puz_307_fen4s,
        "n_puzzles_10k": len(all_puzzles),
        "n_puzzles_307_overlap": len(overlap_307_ids),
    }


def filter_candidate_leaves_against_local_sets(
    leaves: list[dict[str, Any]],
    overlap_sets: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter out any candidate leaf hitting local val/puzzle sets before balanced sampling."""
    kept: list[dict[str, Any]] = []
    counts = {
        "hit_bench200_stm": 0,
        "hit_val_shard_100k": 0,
        "hit_puzzles_307_train_ov": 0,
        "hit_puzzles_10k": 0,
    }
    for lv in leaves:
        bd = chess.Board(lv["fen"])
        stm_f4 = _canonical_stm_fen4(bd)
        f4 = canonical_fen4(lv["fen"])
        k34 = encode_board_chesspos64_key(bd, legal_ep_only=True)
        hit = False
        if stm_f4 in overlap_sets["bench_stm_fen4s"]:
            counts["hit_bench200_stm"] += 1
            hit = True
        if k34 in overlap_sets["val_keys_34b"]:
            counts["hit_val_shard_100k"] += 1
            hit = True
        if k34 in overlap_sets["puz_307_keys_34b"] or f4 in overlap_sets["puz_307_fen4s"]:
            counts["hit_puzzles_307_train_ov"] += 1
            hit = True
        if k34 in overlap_sets["puz_10k_keys_34b"] or f4 in overlap_sets["puz_10k_fen4s"]:
            counts["hit_puzzles_10k"] += 1
            hit = True
        if not hit:
            kept.append(lv)
    return kept, counts


def audit_selected_leaves_disjointness(
    selected_leaves: list[dict[str, Any]],
    overlap_sets: dict[str, Any],
    *,
    pre_filter_counts: dict[str, Any],
) -> dict[str, Any]:
    """Programmatically assert 0 overlap and 0 terminal boards in the final selected leaf pool."""
    ov_bench_raw = 0
    ov_bench_stm = 0
    ov_val_34b = 0
    ov_puz_307 = 0
    ov_puz_10k = 0
    n_terminal = 0
    seen_f4: set[str] = set()

    for lv in selected_leaves:
        f4 = canonical_fen4(lv["fen"])
        seen_f4.add(f4)
        bd = chess.Board(lv["fen"])
        if bd.is_game_over():
            n_terminal += 1
        stm_f4 = _canonical_stm_fen4(bd)
        k34 = encode_board_chesspos64_key(bd, legal_ep_only=True)
        if f4 in overlap_sets["bench_raw_fen4s"]:
            ov_bench_raw += 1
        if stm_f4 in overlap_sets["bench_stm_fen4s"]:
            ov_bench_stm += 1
        if k34 in overlap_sets["val_keys_34b"]:
            ov_val_34b += 1
        if k34 in overlap_sets["puz_307_keys_34b"] or f4 in overlap_sets["puz_307_fen4s"]:
            ov_puz_307 += 1
        if k34 in overlap_sets["puz_10k_keys_34b"] or f4 in overlap_sets["puz_10k_fen4s"]:
            ov_puz_10k += 1

    assert len(seen_f4) == len(selected_leaves), "Duplicate FEN4 in selected leaf pool!"
    assert n_terminal == 0, f"Terminal leaves detected: {n_terminal}"
    assert ov_bench_raw == 0, f"bench200 raw overlap: {ov_bench_raw}"
    assert ov_bench_stm == 0, f"bench200 STM overlap: {ov_bench_stm}"
    assert ov_val_34b == 0, f"val_shard 100K overlap: {ov_val_34b}"
    assert ov_puz_307 == 0, f"puzzles 307 train-overlap hit: {ov_puz_307}"
    assert ov_puz_10k == 0, f"puzzles 10K overlap: {ov_puz_10k}"

    return {
        "n_selected_leaves": len(selected_leaves),
        "n_unique_fen4": len(seen_f4),
        "n_terminal_leaves": int(n_terminal),
        "overlap_vs_bench200_raw_fen4": int(ov_bench_raw),
        "overlap_vs_bench200_stm_fen4": int(ov_bench_stm),
        "overlap_vs_val_shard_100k_key34": int(ov_val_34b),
        "overlap_vs_deepmind_307_train_overlapping": int(ov_puz_307),
        "overlap_vs_deepmind_10k_all_plies": int(ov_puz_10k),
        "local_audit_scope": (
            f"Audited against all 200 bench200 roots (raw + STM-mirrored FEN4), "
            f"all {overlap_sets['n_val_records']} ChessPos64 records in /tmp/val_shard.bin "
            f"(exact 34-byte canonical keys), and all {overlap_sets['n_puzzles_10k']} DeepMind "
            f"puzzles (all plies + all {overlap_sets['n_puzzles_307_overlap']} train-overlapping "
            f"puzzle IDs). Note: full 156M ChessPos64 pretraining shards reside on Kaggle/HF "
            f"and are not on local disk."
        ),
        "pre_sampling_candidate_filter_counts": pre_filter_counts,
    }


def evaluate_leaves_wdl_all_3_models(
    selected_leaves: list[dict[str, Any]],
    *,
    cache_base_path: Path,
    cache_pln_path: Path,
    batch_size: int = 16,
    t_run_start: float | None = None,
    max_seconds: float | None = None,
) -> dict[str, np.ndarray] | None:
    """Compute FP32 WDL logits on all selected leaves for Base R=8, PLN R=8, and PLN R=12.

    Taps BOTH ``PLN R=8`` and ``PLN R=12`` from a single ``forward_trajectory(num_loops=12)``
    pass via ``forward_coda(traj["states"][8])`` at zero extra core-loop FLOPs.
    """
    n = len(selected_leaves)
    fen4_sig = [lv["fen4"] for lv in selected_leaves]
    planes = np.stack(
        [encode_fen_mode0(lv["fen"], flip_if_black=True) for lv in selected_leaves], axis=0
    ).astype(np.float32)

    # 1. Base R=8
    wdl_base: np.ndarray | None = None
    if cache_base_path.exists():
        z = np.load(cache_base_path, allow_pickle=False)
        if z["wdl_logits"].shape == (n, 3) and list(z["fen4s"].tolist()) == fen4_sig:
            wdl_base = z["wdl_logits"].astype(np.float32)
            print(f"[Leaf WDL] Reusing cached Base R=8 logits ({wdl_base.shape})", flush=True)

    if wdl_base is None:
        if (
            t_run_start is not None
            and max_seconds is not None
            and max_seconds > 0
            and (time.perf_counter() - t_run_start) >= max_seconds * 0.45
        ):
            return None
        t0 = time.perf_counter()
        print(
            f"[Leaf WDL] Running Base R=8 forward on N={n} leaves (bs={batch_size})...", flush=True
        )
        model = load_chess_transformer_checkpoint(
            str(CKPT_LOOP_50M), preset="loop_50m", looped=True, device="cpu", strict=True
        )
        model.eval()
        wdl_base = np.empty((n, 3), dtype=np.float32)
        n_batches = (n + batch_size - 1) // batch_size
        with torch.inference_mode():
            for b_idx, start in enumerate(range(0, n, batch_size), start=1):
                end = min(start + batch_size, n)
                xb = torch.from_numpy(planes[start:end])
                out = model(xb, num_loops=8)
                wdl_base[start:end] = out["wdl_logits"].float().cpu().numpy()
                if b_idx % 10 == 0 or b_idx == n_batches:
                    dt = time.perf_counter() - t0
                    print(
                        f"  [Base R=8 leaves] {end}/{n} elapsed={dt:.1f}s ({dt / end * 1000:.0f} ms/pos)",
                        flush=True,
                    )
        del model
        cache_base_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_base_path, wdl_logits=wdl_base, fen4s=np.asarray(fen4_sig))

    # 2. PLN R=8 & PLN R=12 in a single forward_trajectory(num_loops=12) pass
    wdl_pln8: np.ndarray | None = None
    wdl_pln12: np.ndarray | None = None
    if cache_pln_path.exists():
        z = np.load(cache_pln_path, allow_pickle=False)
        if z["wdl_logits_r12"].shape == (n, 3) and list(z["fen4s"].tolist()) == fen4_sig:
            wdl_pln8 = z["wdl_logits_r8"].astype(np.float32)
            wdl_pln12 = z["wdl_logits_r12"].astype(np.float32)
            print(
                f"[Leaf WDL] Reusing cached PLN R=8 & R=12 logits ({wdl_pln12.shape})", flush=True
            )

    if wdl_pln8 is None or wdl_pln12 is None:
        if (
            t_run_start is not None
            and max_seconds is not None
            and max_seconds > 0
            and (time.perf_counter() - t_run_start) >= max_seconds * 0.40
        ):
            return None
        t0 = time.perf_counter()
        print(
            f"[Leaf WDL] Running single-pass PLN R=12 (tapping R=8 + R=12) on N={n} leaves "
            f"(bs={batch_size})...",
            flush=True,
        )
        model = load_chess_transformer_checkpoint(
            str(CKPT_LOOP_50M_PLN), preset="loop_50m", looped=True, device="cpu", strict=True
        )
        model.eval()
        wdl_pln8 = np.empty((n, 3), dtype=np.float32)
        wdl_pln12 = np.empty((n, 3), dtype=np.float32)
        n_batches = (n + batch_size - 1) // batch_size
        with torch.inference_mode():
            for b_idx, start in enumerate(range(0, n, batch_size), start=1):
                end = min(start + batch_size, n)
                xb = torch.from_numpy(planes[start:end])
                out12, traj = model.forward_trajectory(
                    xb, num_loops=12, compute_all_loop_outputs=False
                )
                out8 = model.forward_coda(traj["states"][8])
                wdl_pln8[start:end] = out8["wdl_logits"].float().cpu().numpy()
                wdl_pln12[start:end] = out12["wdl_logits"].float().cpu().numpy()
                if b_idx % 10 == 0 or b_idx == n_batches:
                    dt = time.perf_counter() - t0
                    print(
                        f"  [PLN R=8/12 leaves] {end}/{n} elapsed={dt:.1f}s ({dt / end * 1000:.0f} ms/pos)",
                        flush=True,
                    )
        del model
        cache_pln_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_pln_path,
            wdl_logits_r8=wdl_pln8,
            wdl_logits_r12=wdl_pln12,
            fen4s=np.asarray(fen4_sig),
        )

    return {
        "base_r8": wdl_base,
        "pln_r8": wdl_pln8,
        "pln_r12": wdl_pln12,
    }


def score_leaves_with_sf171(
    selected_leaves: list[dict[str, Any]],
    *,
    sf_bin: Path,
    cache_path: Path,
    depth: int = 12,
    threads: int = 2,
    hash_mb: int = 64,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Evaluate selected leaves with verified Stockfish 17.1 ``UCI_ShowWDL depth=depth``."""
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if "17.1" in str(raw.get("sf_version", "")) and int(raw.get("depth", -1)) == int(depth):
            cache = dict(raw.get("positions", {}))

    missing: list[tuple[str, str]] = []
    seen: set[str] = set()
    for lv in selected_leaves:
        f4 = lv["fen4"]
        if f4 not in cache and f4 not in seen:
            seen.add(f4)
            missing.append((f4, lv["fen"]))

    engine, sf_name = _verify_and_open_sf171(sf_bin, threads=threads, hash_mb=hash_mb)
    try:
        if missing:
            t0 = time.perf_counter()
            print(
                f"[SF 17.1 Leaves] Running {sf_name} UCI_ShowWDL depth={depth} on "
                f"{len(missing)}/{len(selected_leaves)} leaves...",
                flush=True,
            )
            for idx, (f4, fen) in enumerate(missing, start=1):
                board = chess.Board(fen)
                info = engine.analyse(
                    board,
                    chess.engine.Limit(depth=int(depth)),
                    info=chess.engine.INFO_ALL,
                    game=object(),
                )
                score_stm = info["score"].pov(board.turn)
                wdl = score_stm.wdl()
                w, d, l_val = int(wdl.wins), int(wdl.draws), int(wdl.losses)
                total = max(w + d + l_val, 1)
                cp_val = score_stm.score(mate_score=10_000)
                pv = info.get("pv", [])
                cache[f4] = {
                    "sf_version": sf_name,
                    "depth": int(depth),
                    "wdl_per_mille": [w, d, l_val],
                    "wdl_probs": [w / total, d / total, l_val / total],
                    "wdl_ev": float((w + 0.5 * d) / total),
                    "cp_stm": float(cp_val if cp_val is not None else 0.0),
                    "is_mate": bool(score_stm.is_mate()),
                    "mate_in": int(score_stm.mate()) if score_stm.is_mate() else None,
                    "best_move_uci": pv[0].uci() if pv else "",
                }
                if idx % 100 == 0 or idx == len(missing):
                    dt = time.perf_counter() - t0
                    print(
                        f"  [SF 17.1 Leaves] {idx}/{len(missing)} elapsed={dt:.1f}s "
                        f"({dt / idx * 1000:.1f} ms/pos)",
                        flush=True,
                    )
                    _atomic_write_json(
                        cache_path,
                        {
                            "sf_version": sf_name,
                            "sf_binary": str(sf_bin),
                            "depth": int(depth),
                            "threads": int(threads),
                            "hash_mb": int(hash_mb),
                            "n_positions": len(cache),
                            "positions": cache,
                        },
                    )
        else:
            print(
                f"[SF 17.1 Leaves] Verified {sf_name}; reusing all {len(selected_leaves)} cached leaves.",
                flush=True,
            )
    finally:
        engine.quit()

    return cache, sf_name


def score_selected_moves_with_sf171(
    bench_rows: list[dict[str, Any]],
    move_sets: dict[str, dict[int, str]],
    *,
    sf_bin: Path,
    root_sf171_cache: dict[str, dict[str, Any]],
    move_cache_path: Path,
    depth: int = 12,
    threads: int = 2,
    hash_mb: int = 64,
    mate_clip_cp: float = 1000.0,
) -> tuple[dict[str, dict[int, dict[str, Any]]], str]:
    """Score every chosen move against verified SF 17.1 ``depth=12`` (deduped by after-move FEN4)."""
    after_cache: dict[str, dict[str, Any]] = {}
    if move_cache_path.exists():
        raw = json.loads(move_cache_path.read_text(encoding="utf-8"))
        if "17.1" in str(raw.get("sf_version", "")) and int(raw.get("depth", -1)) == int(depth):
            after_cache = dict(raw.get("after_positions", {}))

    # Collect all unique non-terminal after-move FEN4 boards not matching SF Top-1
    pending: list[tuple[str, str]] = []
    seen_after: set[str] = set()
    for _cond, idx_to_uci in move_sets.items():
        for root_i, mv_uci in idx_to_uci.items():
            root_fen = bench_rows[root_i]["fen"]
            root_sf = root_sf171_cache[root_fen]
            if mv_uci == root_sf["best_move_uci"]:
                continue
            bd = chess.Board(root_fen)
            mv = chess.Move.from_uci(mv_uci)
            if mv not in bd.legal_moves:
                raise RuntimeError(f"Illegal move {mv_uci!r} for root {root_i} ({root_fen})!")
            bd.push(mv)
            if bd.is_game_over():
                continue
            after_f4 = canonical_fen4(bd.fen())
            if after_f4 not in after_cache and after_f4 not in seen_after:
                seen_after.add(after_f4)
                pending.append((after_f4, bd.fen()))

    engine, sf_name = _verify_and_open_sf171(sf_bin, threads=threads, hash_mb=hash_mb)
    try:
        if pending:
            t0 = time.perf_counter()
            print(
                f"[SF 17.1 Moves] Evaluating {len(pending)} unique after-move boards at depth={depth}...",
                flush=True,
            )
            for idx, (after_f4, after_fen) in enumerate(pending, start=1):
                bd = chess.Board(after_fen)
                info = engine.analyse(
                    bd,
                    chess.engine.Limit(depth=int(depth)),
                    info=chess.engine.INFO_ALL,
                    game=object(),
                )
                # Store from after-board's side-to-move POV (opponent of mover!)
                score_opp = info["score"].pov(bd.turn)
                cp_opp = score_opp.score(mate_score=10_000)
                after_cache[after_f4] = {
                    "sf_version": sf_name,
                    "depth": int(depth),
                    "cp_after_stm": float(cp_opp if cp_opp is not None else 0.0),
                    "is_mate": bool(score_opp.is_mate()),
                    "mate_in": int(score_opp.mate()) if score_opp.is_mate() else None,
                }
                if idx % 100 == 0 or idx == len(pending):
                    dt = time.perf_counter() - t0
                    print(
                        f"  [SF 17.1 Moves] {idx}/{len(pending)} elapsed={dt:.1f}s "
                        f"({dt / idx * 1000:.1f} ms/pos)",
                        flush=True,
                    )
                    _atomic_write_json(
                        move_cache_path,
                        {
                            "sf_version": sf_name,
                            "sf_binary": str(sf_bin),
                            "depth": int(depth),
                            "threads": int(threads),
                            "hash_mb": int(hash_mb),
                            "n_after_positions": len(after_cache),
                            "after_positions": after_cache,
                        },
                    )
        else:
            print(
                f"[SF 17.1 Moves] Verified {sf_name}; reusing all {len(after_cache)} cached after-move evals.",
                flush=True,
            )
    finally:
        engine.quit()

    scored: dict[str, dict[int, dict[str, Any]]] = {}
    for cond, idx_to_uci in move_sets.items():
        scored[cond] = {}
        for root_i, mv_uci in idx_to_uci.items():
            root_fen = bench_rows[root_i]["fen"]
            root_sf = root_sf171_cache[root_fen]
            root_cp_raw = float(root_sf["cp_stm"])
            root_cp_clip = float(np.clip(root_cp_raw, -mate_clip_cp, mate_clip_cp))
            sf_best = str(root_sf["best_move_uci"])
            is_sf_match = bool(mv_uci == sf_best)

            if is_sf_match:
                after_cp_raw = root_cp_raw
                after_cp_clip = root_cp_clip
            else:
                bd = chess.Board(root_fen)
                bd.push(chess.Move.from_uci(mv_uci))
                if bd.is_checkmate():
                    after_cp_raw = 10_000.0
                    after_cp_clip = mate_clip_cp
                elif bd.is_stalemate() or bd.is_insufficient_material() or bd.halfmove_clock >= 100:
                    after_cp_raw = 0.0
                    after_cp_clip = 0.0
                else:
                    after_f4 = canonical_fen4(bd.fen())
                    # Mover's POV is the negation of opponent's (after-board STM) POV
                    after_cp_raw = -float(after_cache[after_f4]["cp_after_stm"])
                    after_cp_clip = float(np.clip(after_cp_raw, -mate_clip_cp, mate_clip_cp))

            cp_loss_clip = max(0.0, root_cp_clip - after_cp_clip)
            cp_loss_raw = max(0.0, root_cp_raw - after_cp_raw)
            scored[cond][root_i] = {
                "move_uci": mv_uci,
                "sf171_best_uci": sf_best,
                "sf_best_match": is_sf_match,
                "root_cp_raw": root_cp_raw,
                "root_cp_clamped": root_cp_clip,
                "after_cp_raw": after_cp_raw,
                "after_cp_clamped": after_cp_clip,
                "cp_loss_clamped": cp_loss_clip,
                "cp_loss_raw": cp_loss_raw,
            }
    return scored, sf_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run INTERP #14 (Part 14A + 14B) on local CPU.")
    parser.add_argument(
        "--n-mcts16", type=int, default=200, help="Number of bench200 roots for MCTS-16."
    )
    parser.add_argument(
        "--n-mcts64", type=int, default=32, help="Number of phase-stratified roots for MCTS-64."
    )
    parser.add_argument(
        "--max-leaves", type=int, default=800, help="Target balanced depth 2-4 leaf pool size."
    )
    parser.add_argument("--sf-depth", type=int, default=12, help="Stockfish 17.1 evaluation depth.")
    parser.add_argument("--n-perm", type=int, default=10_000, help="Paired permutation resamples.")
    parser.add_argument("--n-boot", type=int, default=2_000, help="Paired bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=2026, help="Master deterministic seed.")
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Optional soft wall-clock budget (seconds) for clean atomic checkpoint pause/resume.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    max_sec: float | None = float(args.max_seconds) if args.max_seconds > 0 else None

    # Enforce strict 2-thread local CPU policy
    torch.set_num_threads(2)
    n_threads = int(torch.get_num_threads())
    assert n_threads == 2, f"Expected torch.get_num_threads() == 2, got {n_threads}"
    print(f"[INTERP #14] Starting Option A run (torch_num_threads={n_threads})", flush=True)

    sf_bin = _resolve_sf171_binary()
    # Early Stockfish 17.1 sanity check BEFORE spending CPU minutes on MCTS
    sf_eng, sf_name_verified = _verify_and_open_sf171(sf_bin, threads=2, hash_mb=64)
    sf_eng.quit()
    print(f"[INTERP #14] Verified Stockfish binary: {sf_name_verified} ({sf_bin})", flush=True)

    # Load bench200 & reuse verified Phase 10 SF 17.1 root evals
    bench_rows = _load_bench200()
    phases_all = [str(r["phase"]) for r in bench_rows]

    sf10_raw = json.loads(PHASE10_SF171_CACHE.read_text(encoding="utf-8"))
    if "17.1" not in str(sf10_raw.get("sf_version", "")) or int(sf10_raw.get("depth", -1)) != int(
        args.sf_depth
    ):
        raise RuntimeError(
            f"Phase 10 SF cache mismatch: version={sf10_raw.get('sf_version')}, "
            f"depth={sf10_raw.get('depth')}"
        )
    root_sf171_cache: dict[str, dict[str, Any]] = dict(sf10_raw["positions"])
    missing_roots = [r["fen"] for r in bench_rows if r["fen"] not in root_sf171_cache]
    if missing_roots:
        raise RuntimeError(
            f"Expected 200/200 bench200 roots in Phase 10 SF 17.1 cache, missing {len(missing_roots)}"
        )

    mcts16_indices = [
        int(i) for i in select_phase_stratified_indices(phases_all, args.n_mcts16, seed=args.seed)
    ]
    mcts64_indices = [
        int(i) for i in select_phase_stratified_indices(phases_all, args.n_mcts64, seed=args.seed)
    ]
    mcts64_phase_counts = {
        p: sum(1 for i in mcts64_indices if phases_all[i] == p) for p in sorted(set(phases_all))
    }
    print(
        f"[INTERP #14] Root subsets: nodes=1 (N=200), MCTS-16 (N={len(mcts16_indices)}), "
        f"MCTS-64 (N={len(mcts64_indices)}, phases={mcts64_phase_counts})",
        flush=True,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Stage 1: MCTS Rollouts & Leaf Collection for Base R=8 and PLN R=12
    # ------------------------------------------------------------------
    base_state, base_done = run_model_mcts_stage(
        model_tag="base_r8",
        ckpt_path=CKPT_LOOP_50M,
        num_loops=8,
        bench_rows=bench_rows,
        mcts16_indices=mcts16_indices,
        mcts64_indices=mcts64_indices,
        cache_path=CACHE_DIR / "mcts_base_r8.json",
        t_run_start=t_start,
        max_seconds=max_sec,
    )
    if not base_done:
        print("[CHECKPOINT_PAUSE] Stage 1a (base_r8) paused cleanly; re-run to resume.", flush=True)
        return

    pln_state, pln_done = run_model_mcts_stage(
        model_tag="pln_r12",
        ckpt_path=CKPT_LOOP_50M_PLN,
        num_loops=12,
        bench_rows=bench_rows,
        mcts16_indices=mcts16_indices,
        mcts64_indices=mcts64_indices,
        cache_path=CACHE_DIR / "mcts_pln_r12.json",
        t_run_start=t_start,
        max_seconds=max_sec,
    )
    if not pln_done:
        print("[CHECKPOINT_PAUSE] Stage 1b (pln_r12) paused cleanly; re-run to resume.", flush=True)
        return

    # ------------------------------------------------------------------
    # Stage 2: Build Balanced Symmetric Depth 2-4 Leaf Pool & Overlap Audit
    # ------------------------------------------------------------------
    t_pool0 = time.perf_counter()
    overlap_sets = build_local_overlap_sets(bench_rows)

    raw_base_leaves: list[dict[str, Any]] = []
    raw_pln_leaves: list[dict[str, Any]] = []
    for i in mcts64_indices:
        raw_base_leaves.extend(base_state["leaves_d24_by_root"][str(i)])
        raw_pln_leaves.extend(pln_state["leaves_d24_by_root"][str(i)])

    filt_base_leaves, filt_base_counts = filter_candidate_leaves_against_local_sets(
        raw_base_leaves, overlap_sets
    )
    filt_pln_leaves, filt_pln_counts = filter_candidate_leaves_against_local_sets(
        raw_pln_leaves, overlap_sets
    )

    selected_leaves, leaf_pool_summary = build_balanced_leaf_pool(
        filt_base_leaves,
        filt_pln_leaves,
        root_fen4s=overlap_sets["bench_raw_fen4s"],
        max_leaves=int(args.max_leaves),
        min_depth=2,
        max_depth=4,
        seed=int(args.seed),
    )
    disjointness_audit = audit_selected_leaves_disjointness(
        selected_leaves,
        overlap_sets,
        pre_filter_counts={
            "base_raw_d24_leaves": len(raw_base_leaves),
            "pln_raw_d24_leaves": len(raw_pln_leaves),
            "base_filtered_hits": filt_base_counts,
            "pln_filtered_hits": filt_pln_counts,
        },
    )
    _atomic_write_json(
        CACHE_DIR / "leaf_pool_d24.json",
        {
            "pool_summary": leaf_pool_summary,
            "disjointness_audit": disjointness_audit,
            "leaves": selected_leaves,
        },
    )
    print(
        f"[Leaf Pool] Selected N={len(selected_leaves)} balanced depth 2-4 leaves in "
        f"{time.perf_counter() - t_pool0:.1f}s: "
        f"{leaf_pool_summary['selected_distribution']['by_depth']} | "
        f"{leaf_pool_summary['selected_distribution']['by_source_tree']} | "
        f"{leaf_pool_summary['selected_distribution']['by_stratum']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 3: Part 14A — Evaluate Base R=8, PLN R=8, PLN R=12 + SF 17.1 on Leaves
    # ------------------------------------------------------------------
    t_14a0 = time.perf_counter()
    leaf_logits = evaluate_leaves_wdl_all_3_models(
        selected_leaves,
        cache_base_path=CACHE_DIR / "leaf_logits_base_r8.npz",
        cache_pln_path=CACHE_DIR / "leaf_logits_pln_r8_r12.npz",
        batch_size=16,
        t_run_start=t_start,
        max_seconds=max_sec,
    )
    if leaf_logits is None:
        print("[CHECKPOINT_PAUSE] Stage 3 (leaf WDL) paused cleanly; re-run to resume.", flush=True)
        return
    sf_leaf_cache, sf_leaf_name = score_leaves_with_sf171(
        selected_leaves,
        sf_bin=sf_bin,
        cache_path=CACHE_DIR / "sf171_leaf_wdl_cache.json",
        depth=int(args.sf_depth),
        threads=2,
        hash_mb=64,
    )

    sf_wdl_arr = np.asarray(
        [sf_leaf_cache[lv["fen4"]]["wdl_probs"] for lv in selected_leaves], dtype=np.float64
    )
    sf_cp_arr = np.asarray(
        [sf_leaf_cache[lv["fen4"]]["cp_stm"] for lv in selected_leaves], dtype=np.float64
    )

    part14a_eval = evaluate_interp14a_leaf_calibration(
        leaf_logits,
        sf_wdl_arr,
        sf_cp_arr,
        selected_leaves,
        contrasts=(("pln_r12", "base_r8"), ("pln_r8", "base_r8"), ("pln_r12", "pln_r8")),
        n_bins=10,
        cp_clip=1000.0,
        n_permutations=int(args.n_perm),
        n_bootstrap=int(args.n_boot),
        seed=int(args.seed),
    )

    part14a_payload = {
        "experiment": "INTERP #14A — Off-Distribution Depth 2-4 MCTS Interior Tree-Leaf WDL Calibration",
        "stockfish_17_1_verified": sf_leaf_name,
        "sf_depth": int(args.sf_depth),
        "torch_num_threads": n_threads,
        "mcts64_root_indices": mcts64_indices,
        "mcts64_phase_counts": mcts64_phase_counts,
        "leaf_pool_summary": leaf_pool_summary,
        "disjointness_audit": disjointness_audit,
        "evaluation": part14a_eval,
        "wall_time_sec": float(time.perf_counter() - t_14a0),
    }
    _atomic_write_json(OUT_DIR / "interp14a_tree_leaf_calibration.json", part14a_payload)
    print(f"[INTERP #14A] Saved {OUT_DIR / 'interp14a_tree_leaf_calibration.json'}", flush=True)

    # ------------------------------------------------------------------
    # Stage 4: Part 14B — Score All MCTS Moves with SF 17.1 & Run Paired Analysis
    # ------------------------------------------------------------------
    t_14b0 = time.perf_counter()
    move_sets: dict[str, dict[int, str]] = {
        "base_r8_nodes1": {i: base_state["nodes1"][str(i)]["best_move_uci"] for i in range(200)},
        "pln_r12_nodes1": {i: pln_state["nodes1"][str(i)]["best_move_uci"] for i in range(200)},
        "base_r8_mcts16": {
            i: base_state["mcts16"][str(i)]["best_move_uci"] for i in mcts16_indices
        },
        "pln_r12_mcts16": {i: pln_state["mcts16"][str(i)]["best_move_uci"] for i in mcts16_indices},
        "base_r8_mcts64": {
            i: base_state["mcts64"][str(i)]["best_move_uci"] for i in mcts64_indices
        },
        "pln_r12_mcts64": {i: pln_state["mcts64"][str(i)]["best_move_uci"] for i in mcts64_indices},
    }
    scored_moves, sf_moves_name = score_selected_moves_with_sf171(
        bench_rows,
        move_sets,
        sf_bin=sf_bin,
        root_sf171_cache=root_sf171_cache,
        move_cache_path=CACHE_DIR / "sf171_move_cploss_cache.json",
        depth=int(args.sf_depth),
        threads=2,
        hash_mb=64,
        mate_clip_cp=1000.0,
    )

    # Panel 1: Full N=200 (or n_mcts16) paired comparison — nodes=1 & MCTS-16
    p16_losses_clip = {
        cond: [scored_moves[cond][i]["cp_loss_clamped"] for i in mcts16_indices]
        for cond in ("base_r8_nodes1", "pln_r12_nodes1", "base_r8_mcts16", "pln_r12_mcts16")
    }
    p16_losses_raw = {
        cond: [scored_moves[cond][i]["cp_loss_raw"] for i in mcts16_indices]
        for cond in ("base_r8_nodes1", "pln_r12_nodes1", "base_r8_mcts16", "pln_r12_mcts16")
    }
    p16_sf_match = {
        cond: [1.0 if scored_moves[cond][i]["sf_best_match"] else 0.0 for i in mcts16_indices]
        for cond in ("base_r8_nodes1", "pln_r12_nodes1", "base_r8_mcts16", "pln_r12_mcts16")
    }
    p16_phases = [phases_all[i] for i in mcts16_indices]

    panel_200 = evaluate_interp14b_search_comparison(
        p16_losses_clip,
        p16_sf_match,
        primary_contrasts=(
            ("pln_r12_nodes1", "base_r8_nodes1"),
            ("pln_r12_mcts16", "base_r8_mcts16"),
            ("pln_r12_mcts16", "pln_r12_nodes1"),
            ("base_r8_mcts16", "base_r8_nodes1"),
        ),
        did_contrasts=(
            (
                "did_mcts16_gain_pln_vs_base",
                "pln_r12_mcts16",
                "pln_r12_nodes1",
                "base_r8_mcts16",
                "base_r8_nodes1",
            ),
        ),
        phases=p16_phases,
        n_permutations=int(args.n_perm),
        n_bootstrap=int(args.n_boot),
        seed=int(args.seed),
    )
    panel_200_raw_summary = {
        cond: {
            k: v
            for k, v in compute_move_cp_loss_metrics(
                p16_losses_raw[cond], p16_sf_match[cond]
            ).items()
            if k != "per_position"
        }
        for cond in p16_losses_raw
    }

    # Panel 2: Phase-stratified N=32 paired comparison — nodes=1, MCTS-16, and MCTS-64
    p64_conds = (
        "base_r8_nodes1",
        "pln_r12_nodes1",
        "base_r8_mcts16",
        "pln_r12_mcts16",
        "base_r8_mcts64",
        "pln_r12_mcts64",
    )
    p64_losses_clip = {
        cond: [scored_moves[cond][i]["cp_loss_clamped"] for i in mcts64_indices]
        for cond in p64_conds
    }
    p64_losses_raw = {
        cond: [scored_moves[cond][i]["cp_loss_raw"] for i in mcts64_indices] for cond in p64_conds
    }
    p64_sf_match = {
        cond: [1.0 if scored_moves[cond][i]["sf_best_match"] else 0.0 for i in mcts64_indices]
        for cond in p64_conds
    }
    p64_phases = [phases_all[i] for i in mcts64_indices]

    panel_32 = evaluate_interp14b_search_comparison(
        p64_losses_clip,
        p64_sf_match,
        primary_contrasts=(
            ("pln_r12_nodes1", "base_r8_nodes1"),
            ("pln_r12_mcts16", "base_r8_mcts16"),
            ("pln_r12_mcts64", "base_r8_mcts64"),
            ("pln_r12_mcts64", "pln_r12_nodes1"),
            ("base_r8_mcts64", "base_r8_nodes1"),
            ("pln_r12_mcts64", "pln_r12_mcts16"),
            ("base_r8_mcts64", "base_r8_mcts16"),
        ),
        did_contrasts=(
            (
                "did_mcts16_gain_pln_vs_base",
                "pln_r12_mcts16",
                "pln_r12_nodes1",
                "base_r8_mcts16",
                "base_r8_nodes1",
            ),
            (
                "did_mcts64_gain_pln_vs_base",
                "pln_r12_mcts64",
                "pln_r12_nodes1",
                "base_r8_mcts64",
                "base_r8_nodes1",
            ),
        ),
        phases=p64_phases,
        n_permutations=int(args.n_perm),
        n_bootstrap=int(args.n_boot),
        seed=int(args.seed) + 50_000,
    )
    panel_32_raw_summary = {
        cond: {
            k: v
            for k, v in compute_move_cp_loss_metrics(
                p64_losses_raw[cond], p64_sf_match[cond]
            ).items()
            if k != "per_position"
        }
        for cond in p64_losses_raw
    }

    part14b_payload = {
        "experiment": "INTERP #14B — Paired Gumbel MCTS-16 & MCTS-64 Move CP-Loss & Blunder Rate on bench200",
        "stockfish_17_1_verified": sf_moves_name,
        "sf_depth": int(args.sf_depth),
        "cp_clip_range": [-1000.0, 1000.0],
        "torch_num_threads": n_threads,
        "mcts_config": {
            "search_mode": "auto",
            "batch_size": 16,
            "c_puct_init": 1.5,
            "gumbel_m": 16,
            "gumbel_noise": False,
            "seed": 42,
            "use_tt": True,
        },
        "mcts16_indices": mcts16_indices,
        "mcts64_indices": mcts64_indices,
        "mcts64_phase_counts": mcts64_phase_counts,
        "panel_full_n200_nodes1_mcts16": panel_200,
        "panel_full_n200_raw_unclipped_summary": panel_200_raw_summary,
        "panel_stratified_n32_nodes1_mcts16_mcts64": panel_32,
        "panel_stratified_n32_raw_unclipped_summary": panel_32_raw_summary,
        "wall_time_sec": float(time.perf_counter() - t_14b0),
    }
    _atomic_write_json(OUT_DIR / "interp14b_paired_mcts_bench200.json", part14b_payload)
    print(f"[INTERP #14B] Saved {OUT_DIR / 'interp14b_paired_mcts_bench200.json'}", flush=True)

    # ------------------------------------------------------------------
    # Stage 5: Executive Summary + Full Anti-Cheating Verification Manifest
    # ------------------------------------------------------------------
    total_wall = float(time.perf_counter() - t_start)
    ov14a = part14a_eval["overall"]
    c14a_main = ov14a["contrasts"]["pln_r12_vs_base_r8"]["metrics"]
    cc14a_main = ov14a["correlation_contrasts"]["pln_r12_vs_base_r8"]

    ov200 = panel_200["overall"]
    ov32 = panel_32["overall"]

    summary_payload = {
        "experiment": "INTERP #14 — Tree-Search Leaf Evaluation & Depth-Calibration Test (Option A)",
        "design_option": "Option A (N=200 nodes=1 & MCTS-16 + phase-stratified N=32 MCTS-64 + N_leaves=800 depth 2-4)",
        "stockfish_17_1_verified": sf_name_verified,
        "stockfish_binary": str(sf_bin),
        "sf_depth": int(args.sf_depth),
        "torch_num_threads": n_threads,
        "wall_time_total_sec": total_wall,
        "verification": {
            "fp32_root_parity": {
                "base_r8": base_state["parity"],
                "pln_r12": pln_state["parity"],
            },
            "cached_vs_uncached_mcts16": {
                "base_r8": base_state["uncached_verify"],
                "pln_r12": pln_state["uncached_verify"],
            },
            "disjointness_audit": disjointness_audit,
        },
        "part14a_highlights": {
            "n_leaves": int(ov14a["n_samples"]),
            "leaf_pool_distribution": leaf_pool_summary["selected_distribution"],
            "models_overall": {
                m: {
                    "brier_wdl_3class": ov14a["models"][m]["brier_wdl_3class"],
                    "brier_expected_score": ov14a["models"][m]["brier_expected_score"],
                    "ece": ov14a["models"][m]["ece"],
                    "mae_expected_score": ov14a["models"][m]["mae_expected_score"],
                    "spearman_r_wdl": ov14a["models"][m]["spearman_r_wdl"],
                    "pearson_r_wdl": ov14a["models"][m]["pearson_r_wdl"],
                    "spearman_r_cp_clipped": ov14a["models"][m]["spearman_r_cp_clipped"],
                    "pearson_r_cp_clipped": ov14a["models"][m]["pearson_r_cp_clipped"],
                }
                for m in ("base_r8", "pln_r8", "pln_r12")
            },
            "pln_r12_vs_base_r8_overall": {
                "brier_wdl_3class": c14a_main["brier_wdl_3class"],
                "brier_expected_score": c14a_main["brier_expected_score"],
                "abs_err_ev": c14a_main["abs_err_ev"],
                "delta_spearman_r_wdl": cc14a_main["delta_spearman_r_wdl"],
                "delta_pearson_r_wdl": cc14a_main["delta_pearson_r_wdl"],
            },
            "pln_r12_vs_base_r8_by_depth": {
                d: {
                    "n_samples": part14a_eval["by_depth"][d]["n_samples"],
                    "brier_wdl_3class": part14a_eval["by_depth"][d]["contrasts"][
                        "pln_r12_vs_base_r8"
                    ]["metrics"]["brier_wdl_3class"],
                    "abs_err_ev": part14a_eval["by_depth"][d]["contrasts"]["pln_r12_vs_base_r8"][
                        "metrics"
                    ]["abs_err_ev"],
                }
                for d in ("2", "3", "4")
                if part14a_eval["by_depth"][d]["n_samples"] > 0
            },
            "pln_r12_vs_base_r8_by_tactical_stratum": {
                s: {
                    "n_samples": part14a_eval["by_tactical_stratum"][s]["n_samples"],
                    "brier_wdl_3class": part14a_eval["by_tactical_stratum"][s]["contrasts"][
                        "pln_r12_vs_base_r8"
                    ]["metrics"]["brier_wdl_3class"],
                    "abs_err_ev": part14a_eval["by_tactical_stratum"][s]["contrasts"][
                        "pln_r12_vs_base_r8"
                    ]["metrics"]["abs_err_ev"],
                }
                for s in ("quiet", "tactical_all", "sacrifice_or_imbalance")
                if part14a_eval["by_tactical_stratum"][s]["n_samples"] > 0
            },
        },
        "part14b_highlights": {
            "full_n200_conditions": ov200["conditions"],
            "full_n200_contrasts": {
                k: {
                    "cp_loss": v["metrics"]["cp_loss"],
                    "is_blunder_100cp": v["metrics"]["is_blunder_100cp"],
                    "sf_best_match": v["metrics"]["sf_best_match"],
                }
                for k, v in ov200["contrasts"].items()
            },
            "full_n200_did_mcts16": {
                k: {
                    "cp_loss": v["metrics"]["cp_loss"],
                    "is_blunder_100cp": v["metrics"]["is_blunder_100cp"],
                    "sf_best_match": v["metrics"]["sf_best_match"],
                }
                for k, v in ov200["did_contrasts"].items()
            },
            "stratified_n32_conditions": ov32["conditions"],
            "stratified_n32_contrasts": {
                k: {
                    "cp_loss": v["metrics"]["cp_loss"],
                    "is_blunder_100cp": v["metrics"]["is_blunder_100cp"],
                    "sf_best_match": v["metrics"]["sf_best_match"],
                }
                for k, v in ov32["contrasts"].items()
            },
            "stratified_n32_did": {
                k: {
                    "cp_loss": v["metrics"]["cp_loss"],
                    "is_blunder_100cp": v["metrics"]["is_blunder_100cp"],
                    "sf_best_match": v["metrics"]["sf_best_match"],
                }
                for k, v in ov32["did_contrasts"].items()
            },
        },
        "artifacts": {
            "interp14a": str(OUT_DIR / "interp14a_tree_leaf_calibration.json"),
            "interp14b": str(OUT_DIR / "interp14b_paired_mcts_bench200.json"),
            "summary": str(OUT_DIR / "interp14_summary.json"),
        },
    }
    _atomic_write_json(OUT_DIR / "interp14_summary.json", summary_payload)
    print(
        f"[INTERP #14] COMPLETE in {total_wall / 60.0:.2f} min! "
        f"Saved {OUT_DIR / 'interp14_summary.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
