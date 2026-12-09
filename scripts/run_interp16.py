#!/usr/bin/env python3
"""INTERP #16 Local CPU Experiment Runner (Weight vs Depth R=8->R=12 & Policy-Ranking Audit).

Executes Phase 13 INTERP #16 on local 2-vCPU CPU (``torch.set_num_threads(2)``,
FP32, ``$0.00`` spend) to causally decompose ``PLN``'s structural policy-ranking
advantage discovered in ``INTERP #15``:

- **Part 16A — Weight vs Depth (``R=8 -> R=12``) Causal Decomposition:**
  Evaluates ``Base R=8``, ``PLN R=8``, ``PLN R=12``, ``(PLN R=8 Pol, Base R=8 Val)``,
  and ``(PLN R=12 Pol, Base R=8 Val)`` inside canonical Gumbel ``MCTS-64`` (``N=32``)
  and nested phase-stratified ``MCTS-16`` (``N=100``, ``32/32`` strict inclusion),
  verifying exact ``< 1e-12`` telescoping identities for both Full-Model and
  Policy-Isolated tracks against verified **Stockfish 17.1 ``depth=12``**.
- **Part 16B-i — Structural Move-Ranking Audit:**
  Measures Stockfish-best move rank, MRR, Top-1/3/5 shifts, and motif
  (``check > capture > quiet``) breakdowns across ``Base R=8``, ``PLN R=8``,
  ``PLN R=12``, and ``Blend50`` on roots (``N=32``, discordant ``PP != BB`` subset,
  ``N=100``, ``N=200``) AND depth 1-4 interior MCTS nodes (Gumbel Phase-0 depth-1
  children + Phase 11 ``N=800`` balanced depth 2-4 leaves).
- **Part 16B-ii — Zero-Gradient 50/50 Policy-Logit Blend:**
  Evaluates ``0.5*Base_R8 + 0.5*PLN_R12`` policy priors across all 3 value pairings
  (``Base Val``, ``PLN12 Val``, ``50/50 Blended Val``) inside ``MCTS-64`` (``N=32``)
  and ``MCTS-16`` (``N=100``) vs BOTH pure ``Base R=8`` and pure ``PLN R=12``.

Stockfish 17.1 binary resolution order (zero hardcoded environment-specific paths):
``--sf-bin`` CLI flag -> ``CHESSFM_SF171_BIN`` env var -> repo-relative fallback
-> ``shutil.which("stockfish")``. Fails fast if ``"17.1"`` is not in UCI ``id name``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import time
from collections.abc import Sequence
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

from chessfm.engine.mcts import BatchedMCTSEngine, MCTSConfig
from chessfm.engine.uci import load_chess_transformer_checkpoint
from chessfm.interp.interp14 import (
    canonical_fen4,
    compute_move_cp_loss_metrics,
    select_phase_stratified_indices,
)
from chessfm.interp.interp15 import (
    CachedRawModelBackend,
    PyTorchRawLogitBackend,
    SwappedPolicyValueBackend,
    canonical_fen5,
    policy_probs_from_raw_logits,
    select_phase_stratified_superset_indices,
)
from chessfm.interp.interp16 import (
    CANONICAL_BLEND_VARIANTS,
    CANONICAL_DECOMP_CELLS,
    BlendedPolicyValueBackend,
    classify_move_motif,
    collect_depth1_children_for_roots,
    compute_sf_best_move_ranks,
    evaluate_interp16a_weight_vs_depth,
    evaluate_interp16b_move_ranking_audit,
    evaluate_interp16b_policy_blend,
)
from chessfm.interp.latent_safety import sanitize_for_json

# ---------------------------------------------------------------------------
# Repo-Relative Paths & Constants (Privacy-Clean: Zero Environment UUIDs)
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase13_interp16"
CACHE_DIR = OUT_DIR / "cache"

BENCH200_JSONL = REPO_ROOT / "data_generation" / "eval_benchmark_200.jsonl"
CKPT_LOOP_50M = REPO_ROOT / "checkpoints" / "prod_loop_50m" / "loop_50m.safetensors"
CKPT_LOOP_50M_PLN = REPO_ROOT / "checkpoints" / "prod_loop_50m_pln" / "loop_50m_pln.safetensors"

PHASE4_BASE_NPZ = (
    REPO_ROOT / "results" / "phase4_interp11_latent_safety" / "cache" / "loop_50m_bench200_r8.npz"
)
PHASE4_PLN8_NPZ = (
    REPO_ROOT
    / "results"
    / "phase4_interp11_latent_safety"
    / "cache"
    / "loop_50m_pln_bench200_r8.npz"
)
PHASE4_PLN12_NPZ = (
    REPO_ROOT / "results" / "phase4_circuit_breaker" / "cache" / "loop_50m_pln_bench200_r12_r16.npz"
)

PHASE10_SF171_CACHE = REPO_ROOT / "results" / "phase10_interp13" / "cache" / "sf171_wdl_cache.json"
PHASE11_CACHE_DIR = REPO_ROOT / "results" / "phase11_interp14" / "cache"
PHASE11_LEAF_POOL = PHASE11_CACHE_DIR / "leaf_pool_d24.json"
PHASE11_SF171_LEAF_CACHE = PHASE11_CACHE_DIR / "sf171_leaf_wdl_cache.json"

PHASE12_CACHE_DIR = REPO_ROOT / "results" / "phase12_interp15" / "cache"
PHASE12_RAW_BASE_NPZ = PHASE12_CACHE_DIR / "raw_cache_base_r8.npz"
PHASE12_RAW_PLN12_NPZ = PHASE12_CACHE_DIR / "raw_cache_pln_r12.npz"
PHASE12_MCTS_STATE = PHASE12_CACHE_DIR / "mcts_results_state.json"
PHASE12_SF_MOVE_CACHE = PHASE12_CACHE_DIR / "sf171_move_cploss_cache.json"

REPO_FALLBACK_SF171_BINS: tuple[Path, ...] = (
    REPO_ROOT
    / "results"
    / "phase5_onnx_parity"
    / "sf171_bin"
    / "extracted"
    / "stockfish"
    / "stockfish-ubuntu-x86-64-avx2",
    REPO_ROOT / "bin" / "stockfish-17.1",
)


def _resolve_sf171_binary(cli_sf_bin: str | None) -> Path:
    """Resolve Stockfish 17.1 strictly from CLI, env var, repo fallback, or PATH."""
    if cli_sf_bin and cli_sf_bin.strip():
        return Path(cli_sf_bin.strip())
    env_bin = os.environ.get("CHESSFM_SF171_BIN", "").strip()
    if env_bin:
        return Path(env_bin)
    for candidate in REPO_FALLBACK_SF171_BINS:
        if candidate.exists():
            return candidate
    which_bin = shutil.which("stockfish")
    if which_bin:
        return Path(which_bin)
    raise FileNotFoundError(
        "Stockfish 17.1 binary not found. Pass --sf-bin or set CHESSFM_SF171_BIN."
    )


def _verify_and_open_sf171(
    sf_bin: Path, *, threads: int = 2, hash_mb: int = 64
) -> tuple[chess.engine.SimpleEngine, str]:
    if not sf_bin.exists():
        raise FileNotFoundError(f"Stockfish binary does not exist: {sf_bin}")
    engine = chess.engine.SimpleEngine.popen_uci(str(sf_bin))
    sf_name = str(engine.id.get("name", ""))
    if "17.1" not in sf_name:
        engine.quit()
        raise RuntimeError(f"HARD ABORT: Expected Stockfish 17.1, got {sf_name!r}")
    engine.configure({"Threads": int(threads), "Hash": int(hash_mb)})
    return engine, sf_name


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


def _load_bench200() -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in BENCH200_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 200:
        raise RuntimeError(f"Expected 200 bench200 rows, got {len(rows)}")
    return rows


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


def _verify_root_fp32_parity(
    model_tag: str,
    root_indices: Sequence[int],
    root_boards: Sequence[chess.Board],
    raw_cache: CachedRawModelBackend,
) -> dict[str, Any]:
    """Verify FP32 root policy_probs & wdl_probs against Phase 4 bench200 caches (< 1e-4)."""
    if model_tag == "base_r8":
        with np.load(PHASE4_BASE_NPZ) as z:
            ref_pol_logits = z["policy_logits"][root_indices, 7, :].astype(np.float32)
            ref_wdl_logits = z["wdl_logits"][root_indices, 7, :].astype(np.float32)
        ref_name = PHASE4_BASE_NPZ.name
    elif model_tag == "pln_r8":
        with np.load(PHASE4_PLN8_NPZ) as z:
            ref_pol_logits = z["policy_logits"][root_indices, 7, :].astype(np.float32)
            ref_wdl_logits = z["wdl_logits"][root_indices, 7, :].astype(np.float32)
        ref_name = PHASE4_PLN8_NPZ.name
    elif model_tag == "pln_r12":
        with np.load(PHASE4_PLN12_NPZ) as z:
            ref_pol_logits = z["policy_logits_12"][root_indices].astype(np.float32)
            ref_wdl_logits = z["wdl_logits_12"][root_indices].astype(np.float32)
        ref_name = PHASE4_PLN12_NPZ.name
    else:
        raise ValueError(f"Unknown model_tag: {model_tag!r}")

    selected_boards = [root_boards[i] for i in root_indices]
    ref_pol_probs = policy_probs_from_raw_logits(ref_pol_logits, selected_boards, temperature=1.0)
    ref_wdl_probs = torch.softmax(torch.from_numpy(ref_wdl_logits).float(), dim=-1).numpy()

    fresh_logits = np.empty_like(ref_pol_logits)
    fresh_wdl = np.empty_like(ref_wdl_probs)
    for k, b in enumerate(selected_boards):
        entry = raw_cache.get_cached(canonical_fen5(b.fen()))
        assert entry is not None, f"Missing cached root {root_indices[k]} for {model_tag}"
        fresh_logits[k] = entry[0]
        fresh_wdl[k] = entry[1]

    fresh_pol_probs = policy_probs_from_raw_logits(fresh_logits, selected_boards, temperature=1.0)
    logit_max_diff = float(
        np.max(np.abs(fresh_logits.astype(np.float64) - ref_pol_logits.astype(np.float64)))
    )
    pol_max_diff = float(
        np.max(np.abs(fresh_pol_probs.astype(np.float64) - ref_pol_probs.astype(np.float64)))
    )
    wdl_max_diff = float(
        np.max(np.abs(fresh_wdl.astype(np.float64) - ref_wdl_probs.astype(np.float64)))
    )
    print(
        f"  [Parity {model_tag}] vs {ref_name} (N={len(root_indices)}): "
        f"pol_prob_diff={pol_max_diff:.3e}, wdl_prob_diff={wdl_max_diff:.3e}, "
        f"raw_logit_diff={logit_max_diff:.3e}",
        flush=True,
    )
    if pol_max_diff >= 1e-4 or wdl_max_diff >= 1e-4:
        raise RuntimeError(
            f"FP32 root parity violation for {model_tag}: "
            f"pol_diff={pol_max_diff:.3e}, wdl_diff={wdl_max_diff:.3e}"
        )
    return {
        "reference_cache": ref_name,
        "n_roots_checked": len(root_indices),
        "policy_prob_max_abs_diff": pol_max_diff,
        "wdl_prob_max_abs_diff": wdl_max_diff,
        "policy_logit_max_abs_diff": logit_max_diff,
        "threshold": 1e-4,
        "passed": True,
    }


def _replay_and_verify_phase12_cells(
    root_boards: Sequence[chess.Board],
    mcts16_indices: Sequence[int],
    mcts64_indices: Sequence[int],
    base_cache: CachedRawModelBackend,
    pln12_cache: CachedRawModelBackend,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Replay BB, PP, PB from warm Phase 12 raw caches (0 NN evals) & assert 100% parity."""
    p12 = json.loads(PHASE12_MCTS_STATE.read_text(encoding="utf-8"))
    assert base_cache.raw_backend is None and pln12_cache.raw_backend is None

    # Map INTERP #16 cell names -> INTERP #15 cell names & backend factories
    cell_map: tuple[tuple[str, str, Any], ...] = (
        (
            "base_r8",
            "base_pol_base_val",
            SwappedPolicyValueBackend(base_cache, base_cache, mlh_source="value"),
        ),
        (
            "pln_r12",
            "pln_pol_pln_val",
            SwappedPolicyValueBackend(pln12_cache, pln12_cache, mlh_source="value"),
        ),
        (
            "pln_r12_pol_base_r8_val",
            "pln_pol_base_val",
            SwappedPolicyValueBackend(pln12_cache, base_cache, mlh_source="value"),
        ),
    )

    ev_b0, ev_p0 = base_cache.total_nn_evals, pln12_cache.total_nn_evals
    checks: dict[str, Any] = {}
    all_passed = True

    for budget_name, nodes, indices, p12_key, state_key in (
        ("mcts16", 16, mcts16_indices, "mcts16_swap", "mcts16_decomp"),
        ("mcts64", 64, mcts64_indices, "mcts64_swap", "mcts64_decomp"),
    ):
        cfg = _gumbel_mcts_config(nodes)
        for c16, c15, backend in cell_map:
            n_match = 0
            max_wdl_diff = 0.0
            mismatches: list[int] = []
            for idx in indices:
                res = BatchedMCTSEngine(backend, cfg).search(root_boards[idx])
                entry = {
                    "best_move_uci": res.best_move.uci(),
                    "pv_uci": [m.uci() for m in res.pv],
                    "wdl": list(res.wdl),
                    "score_cp": float(res.score_cp),
                    "nodes": int(res.nodes),
                }
                state[state_key][c16][str(idx)] = entry

                ref = p12[p12_key][c15][str(idx)]
                wdl_diff = float(
                    np.max(
                        np.abs(
                            np.asarray(entry["wdl"], dtype=np.float64)
                            - np.asarray(ref["wdl"], dtype=np.float64)
                        )
                    )
                )
                max_wdl_diff = max(max_wdl_diff, wdl_diff)
                if entry["best_move_uci"] == str(ref["best_move_uci"]) and wdl_diff < 1e-6:
                    n_match += 1
                else:
                    mismatches.append(int(idx))

            passed = len(mismatches) == 0
            if not passed:
                all_passed = False
            checks[f"{budget_name}_{c16}_vs_{c15}"] = {
                "n_checked": len(indices),
                "n_exact_match": n_match,
                "exact_match_rate": float(n_match / max(len(indices), 1)),
                "max_wdl_abs_diff": max_wdl_diff,
                "mismatches": mismatches,
                "passed": passed,
            }

    extra_evals = (base_cache.total_nn_evals - ev_b0) + (pln12_cache.total_nn_evals - ev_p0)
    if extra_evals != 0 or not all_passed:
        raise RuntimeError(
            f"Phase 12 replay parity FAILED: all_passed={all_passed}, extra_evals={extra_evals}, "
            f"checks={checks}"
        )

    print(
        f"  [Phase 12 Replay Parity] 100% EXACT across BB/PP/PB on MCTS-16 (N={len(mcts16_indices)}) "
        f"& MCTS-64 (N={len(mcts64_indices)}) with 0 new NN evals!",
        flush=True,
    )
    return {
        "reference_state": PHASE12_MCTS_STATE.name,
        "extra_nn_evals": int(extra_evals),
        "checks": checks,
        "passed": True,
    }


def _score_selected_moves_with_sf171(
    bench_rows: list[dict[str, Any]],
    move_sets: dict[str, dict[int, str]],
    *,
    sf_bin: Path,
    root_sf171_cache: dict[str, dict[str, Any]],
    move_cache_path: Path,
    seed_cache_path: Path | None,
    depth: int = 12,
    threads: int = 2,
    hash_mb: int = 64,
    mate_clip_cp: float = 1000.0,
) -> tuple[dict[str, dict[int, dict[str, Any]]], str, dict[str, int]]:
    """Score every chosen move with verified SF 17.1 ``depth=12`` (seeding from Phase 12)."""
    after_cache: dict[str, dict[str, Any]] = {}
    seeded_count = 0

    for src_path in (seed_cache_path, move_cache_path):
        if src_path is not None and src_path.exists():
            raw = json.loads(src_path.read_text(encoding="utf-8"))
            if "17.1" in str(raw.get("sf_version", "")) and int(raw.get("depth", -1)) == int(depth):
                before = len(after_cache)
                after_cache.update(raw.get("after_positions", {}))
                if src_path == seed_cache_path:
                    seeded_count = len(after_cache) - before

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
    n_newly_scored = len(pending)
    try:
        if pending:
            t0 = time.perf_counter()
            print(
                f"[SF 17.1 Moves] Evaluating {len(pending)} newly selected after-move boards "
                f"at depth={depth} (seeded {seeded_count} from Phase 12)...",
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
                score_opp = info["score"].pov(bd.turn)
                cp_opp = score_opp.score(mate_score=10_000)
                after_cache[after_f4] = {
                    "sf_version": sf_name,
                    "depth": int(depth),
                    "cp_after_stm": float(cp_opp if cp_opp is not None else 0.0),
                    "is_mate": bool(score_opp.is_mate()),
                    "mate_in": int(score_opp.mate()) if score_opp.is_mate() else None,
                }
                if idx % 50 == 0 or idx == len(pending):
                    dt = time.perf_counter() - t0
                    print(
                        f"  [SF 17.1 Moves] {idx}/{len(pending)} elapsed={dt:.1f}s "
                        f"({dt / idx * 1000:.1f} ms/pos)",
                        flush=True,
                    )
        else:
            print(
                f"[SF 17.1 Moves] Verified {sf_name}; all after-move boards hit cache "
                f"({len(after_cache)} entries, seeded {seeded_count}).",
                flush=True,
            )
    finally:
        engine.quit()

    # Privacy-clean cache write (record sf_version & depth, zero local paths!)
    _atomic_write_json(
        move_cache_path,
        {
            "sf_version": sf_name,
            "depth": int(depth),
            "threads": int(threads),
            "hash_mb": int(hash_mb),
            "n_after_positions": len(after_cache),
            "after_positions": after_cache,
        },
    )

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

    stats = {
        "seeded_from_phase12": int(seeded_count),
        "newly_scored_live": int(n_newly_scored),
        "total_cached_after_positions": int(len(after_cache)),
    }
    return scored, sf_name, stats


def _score_depth1_best_moves_with_sf171(
    depth1_records: Sequence[dict[str, Any]],
    *,
    sf_bin: Path,
    cache_path: Path,
    known_best_by_fen4: dict[str, str],
    depth: int = 12,
    threads: int = 2,
    hash_mb: int = 64,
) -> tuple[dict[str, str], str, dict[str, int]]:
    """Compute verified Stockfish 17.1 ``depth=12`` best moves for depth-1 children."""
    pos_cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if "17.1" in str(raw.get("sf_version", "")) and int(raw.get("depth", -1)) == int(depth):
            pos_cache.update(raw.get("positions", {}))

    pending: list[tuple[str, str]] = []
    seen_f4: set[str] = set()
    n_reused_known = 0
    for rec in depth1_records:
        f4 = str(rec["fen4"])
        if f4 in pos_cache:
            continue
        if f4 in known_best_by_fen4:
            pos_cache[f4] = {
                "sf_version": "Stockfish 17.1",
                "depth": int(depth),
                "best_move_uci": str(known_best_by_fen4[f4]),
            }
            n_reused_known += 1
            continue
        if f4 not in seen_f4:
            seen_f4.add(f4)
            pending.append((f4, str(rec["fen"])))

    engine, sf_name = _verify_and_open_sf171(sf_bin, threads=threads, hash_mb=hash_mb)
    n_newly_scored = len(pending)
    try:
        if pending:
            t0 = time.perf_counter()
            print(
                f"[SF 17.1 Depth-1] Evaluating {len(pending)} depth-1 child boards at depth={depth}...",
                flush=True,
            )
            for idx, (f4, fen) in enumerate(pending, start=1):
                bd = chess.Board(fen)
                info = engine.analyse(
                    bd,
                    chess.engine.Limit(depth=int(depth)),
                    info=chess.engine.INFO_ALL,
                    game=object(),
                )
                pv = info.get("pv", [])
                if not pv:
                    raise RuntimeError(f"Empty PV from Stockfish on depth-1 board {fen!r}")
                best_uci = pv[0].uci()
                score_stm = info["score"].pov(bd.turn)
                cp_stm = score_stm.score(mate_score=10_000)
                pos_cache[f4] = {
                    "sf_version": sf_name,
                    "depth": int(depth),
                    "best_move_uci": best_uci,
                    "cp_stm": float(cp_stm if cp_stm is not None else 0.0),
                    "is_mate": bool(score_stm.is_mate()),
                }
                if idx % 100 == 0 or idx == len(pending):
                    dt = time.perf_counter() - t0
                    print(
                        f"  [SF 17.1 Depth-1] {idx}/{len(pending)} elapsed={dt:.1f}s "
                        f"({dt / idx * 1000:.1f} ms/pos)",
                        flush=True,
                    )
        else:
            print(
                f"[SF 17.1 Depth-1] Verified {sf_name}; all {len(depth1_records)} depth-1 boards hit cache.",
                flush=True,
            )
    finally:
        engine.quit()

    _atomic_write_json(
        cache_path,
        {
            "sf_version": sf_name,
            "depth": int(depth),
            "threads": int(threads),
            "hash_mb": int(hash_mb),
            "n_positions": len(pos_cache),
            "positions": pos_cache,
        },
    )

    best_map = {
        str(rec["fen4"]): str(pos_cache[str(rec["fen4"])]["best_move_uci"])
        for rec in depth1_records
    }
    stats = {
        "n_depth1_records": len(depth1_records),
        "reused_from_existing_sf171_caches": int(n_reused_known),
        "newly_scored_live": int(n_newly_scored),
        "total_cached": len(pos_cache),
    }
    return best_map, sf_name, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run INTERP #16 (Weight vs Depth R=8->R=12 & Policy-Ranking/Blend) on local CPU."
    )
    parser.add_argument(
        "--n-mcts16", type=int, default=100, help="Nested superset size for MCTS-16."
    )
    parser.add_argument(
        "--n-mcts64", type=int, default=32, help="Phase-stratified subset size for MCTS-64."
    )
    parser.add_argument("--sf-depth", type=int, default=12, help="Stockfish 17.1 depth.")
    parser.add_argument(
        "--sf-bin",
        type=str,
        default="",
        help="Optional explicit path to Stockfish 17.1 binary (overrides CHESSFM_SF171_BIN).",
    )
    parser.add_argument("--n-perm", type=int, default=10_000, help="Paired permutation resamples.")
    parser.add_argument("--n-boot", type=int, default=2_000, help="Paired bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=2026, help="Master deterministic seed.")
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Optional soft wall-clock budget (seconds) for atomic pause/resume.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    max_sec: float | None = float(args.max_seconds) if args.max_seconds > 0 else None

    def _budget_exceeded() -> bool:
        return max_sec is not None and (time.perf_counter() - t_start) >= max_sec

    torch.set_num_threads(2)
    n_threads = int(torch.get_num_threads())
    assert n_threads == 2, f"Expected torch.get_num_threads() == 2, got {n_threads}"

    sf_bin = _resolve_sf171_binary(args.sf_bin)
    sf_eng, sf_name_verified = _verify_and_open_sf171(sf_bin, threads=2, hash_mb=64)
    sf_eng.quit()
    print(
        f"[INTERP #16] Starting local CPU run (torch_num_threads={n_threads}, "
        f"sf={sf_name_verified}, depth={args.sf_depth})",
        flush=True,
    )

    bench_rows = _load_bench200()
    phases_all = [str(r["phase"]) for r in bench_rows]
    root_boards = [chess.Board(r["fen"]) for r in bench_rows]

    sf10_raw = json.loads(PHASE10_SF171_CACHE.read_text(encoding="utf-8"))
    if "17.1" not in str(sf10_raw.get("sf_version", "")) or int(sf10_raw.get("depth", -1)) != int(
        args.sf_depth
    ):
        raise RuntimeError(
            f"Phase 10 SF cache mismatch: version={sf10_raw.get('sf_version')}, "
            f"depth={sf10_raw.get('depth')}"
        )
    root_sf171_cache: dict[str, dict[str, Any]] = dict(sf10_raw["positions"])

    mcts64_indices = [
        int(i) for i in select_phase_stratified_indices(phases_all, args.n_mcts64, seed=args.seed)
    ]
    mcts16_indices = [
        int(i)
        for i in select_phase_stratified_superset_indices(
            phases_all, mcts64_indices, args.n_mcts16, seed=args.seed
        )
    ]
    assert set(mcts64_indices).issubset(set(mcts16_indices)), "Nested superset invariant failed!"
    mcts64_phase_counts = {
        p: sum(1 for i in mcts64_indices if phases_all[i] == p) for p in sorted(set(phases_all))
    }
    mcts16_phase_counts = {
        p: sum(1 for i in mcts16_indices if phases_all[i] == p) for p in sorted(set(phases_all))
    }
    print(
        f"[INTERP #16] Root sets: MCTS-64 N={len(mcts64_indices)} ({mcts64_phase_counts}) "
        f"subset of MCTS-16 N={len(mcts16_indices)} ({mcts16_phase_counts})",
        flush=True,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    base_npz_path = CACHE_DIR / "raw_cache_base_r8.npz"
    pln8_npz_path = CACHE_DIR / "raw_cache_pln_r8.npz"
    pln12_npz_path = CACHE_DIR / "raw_cache_pln_r12.npz"
    state_path = CACHE_DIR / "mcts_results_state.json"

    state: dict[str, Any] = {
        "mcts64_indices": mcts64_indices,
        "mcts16_indices": mcts16_indices,
        "fp32_root_parity": {},
        "phase12_parity": {},
        "nodes1": {"base_r8": {}, "pln_r8": {}, "pln_r12": {}},
        "mcts16_decomp": {c: {} for c in CANONICAL_DECOMP_CELLS},
        "mcts64_decomp": {c: {} for c in CANONICAL_DECOMP_CELLS},
        "mcts16_blend": {v: {} for v in CANONICAL_BLEND_VARIANTS},
        "mcts64_blend": {v: {} for v in CANONICAL_BLEND_VARIANTS},
        "stage_timings_sec": {},
    }
    if state_path.exists():
        loaded = json.loads(state_path.read_text(encoding="utf-8"))
        if (
            loaded.get("mcts64_indices") == mcts64_indices
            and loaded.get("mcts16_indices") == mcts16_indices
        ):
            state.update(loaded)
            for tag in ("base_r8", "pln_r8", "pln_r12"):
                state["nodes1"].setdefault(tag, {})
            for c in CANONICAL_DECOMP_CELLS:
                state["mcts16_decomp"].setdefault(c, {})
                state["mcts64_decomp"].setdefault(c, {})
            for v in CANONICAL_BLEND_VARIANTS:
                state["mcts16_blend"].setdefault(v, {})
                state["mcts64_blend"].setdefault(v, {})

    # Initialize persistent FEN5 raw caches (seeding read-only from Phase 12 on first run)
    base_cache = CachedRawModelBackend(raw_backend=None)
    pln8_cache = CachedRawModelBackend(raw_backend=None)
    pln12_cache = CachedRawModelBackend(raw_backend=None)

    if base_npz_path.exists():
        n_b = base_cache.load_npz(base_npz_path)
        print(f"[Cache] Loaded {n_b} Base R=8 entries from {base_npz_path.name}", flush=True)
    else:
        n_b = base_cache.load_npz(PHASE12_RAW_BASE_NPZ)
        base_cache.save_npz(base_npz_path)
        print(
            f"[Cache] Seeded {n_b} Base R=8 entries read-only from Phase 12 -> {base_npz_path.name}",
            flush=True,
        )

    if pln8_npz_path.exists():
        n_p8 = pln8_cache.load_npz(pln8_npz_path)
        print(f"[Cache] Loaded {n_p8} PLN R=8 entries from {pln8_npz_path.name}", flush=True)

    if pln12_npz_path.exists():
        n_p12 = pln12_cache.load_npz(pln12_npz_path)
        print(f"[Cache] Loaded {n_p12} PLN R=12 entries from {pln12_npz_path.name}", flush=True)
    else:
        n_p12 = pln12_cache.load_npz(PHASE12_RAW_PLN12_NPZ)
        pln12_cache.save_npz(pln12_npz_path)
        print(
            f"[Cache] Seeded {n_p12} PLN R=12 entries read-only from Phase 12 -> {pln12_npz_path.name}",
            flush=True,
        )

    # Lean RAM model management: share ONE pln_model instance for both R=8 and R=12!
    models_loaded: dict[str, torch.nn.Module] = {}

    def _attach_base() -> None:
        if base_cache.raw_backend is not None:
            return
        print(f"[Model] Loading Base R=8 ({CKPT_LOOP_50M.name})...", flush=True)
        m = load_chess_transformer_checkpoint(
            str(CKPT_LOOP_50M), preset="loop_50m", looped=True, device="cpu", strict=True
        )
        m.eval()
        models_loaded["base"] = m
        base_cache.raw_backend = PyTorchRawLogitBackend(
            m, device="cpu", num_loops=8, amp_dtype="none"
        )

    def _detach_base() -> None:
        base_cache.raw_backend = None
        if "base" in models_loaded:
            del models_loaded["base"]
            gc.collect()

    def _attach_pln(*, attach_r8: bool = True, attach_r12: bool = True) -> None:
        if "pln" not in models_loaded:
            print(f"[Model] Loading shared PLN model ({CKPT_LOOP_50M_PLN.name})...", flush=True)
            m = load_chess_transformer_checkpoint(
                str(CKPT_LOOP_50M_PLN), preset="loop_50m", looped=True, device="cpu", strict=True
            )
            m.eval()
            models_loaded["pln"] = m
        m = models_loaded["pln"]
        if attach_r8 and pln8_cache.raw_backend is None:
            pln8_cache.raw_backend = PyTorchRawLogitBackend(
                m, device="cpu", num_loops=8, amp_dtype="none"
            )
        if attach_r12 and pln12_cache.raw_backend is None:
            pln12_cache.raw_backend = PyTorchRawLogitBackend(
                m, device="cpu", num_loops=12, amp_dtype="none"
            )

    def _detach_pln() -> None:
        pln8_cache.raw_backend = None
        pln12_cache.raw_backend = None
        if "pln" in models_loaded:
            del models_loaded["pln"]
            gc.collect()

    # ------------------------------------------------------------------
    # Stage 0: Roots (N=100) + FP32 Parity (ALL 3 Models) + Phase 12 Replay Parity
    # ------------------------------------------------------------------
    t_s0 = time.perf_counter()
    selected_root_boards = [root_boards[i] for i in mcts16_indices]

    missing_base_roots = [
        b for b in selected_root_boards if base_cache.get_cached(canonical_fen5(b.fen())) is None
    ]
    if missing_base_roots:
        _attach_base()
        n_new = base_cache.precompute(missing_base_roots, batch_size=16)
        base_cache.save_npz(base_npz_path)
        _detach_base()
        print(
            f"[Stage 0] Precomputed {n_new} Base R=8 roots -> cache={len(base_cache)}", flush=True
        )

    missing_pln8_roots = [
        b for b in selected_root_boards if pln8_cache.get_cached(canonical_fen5(b.fen())) is None
    ]
    missing_pln12_roots = [
        b for b in selected_root_boards if pln12_cache.get_cached(canonical_fen5(b.fen())) is None
    ]
    if missing_pln8_roots or missing_pln12_roots:
        _detach_base()
        _attach_pln(attach_r8=bool(missing_pln8_roots), attach_r12=bool(missing_pln12_roots))
        if missing_pln8_roots:
            n_new = pln8_cache.precompute(missing_pln8_roots, batch_size=16)
            pln8_cache.save_npz(pln8_npz_path)
            print(
                f"[Stage 0] Precomputed {n_new} PLN R=8 roots -> cache={len(pln8_cache)}",
                flush=True,
            )
        if missing_pln12_roots:
            n_new = pln12_cache.precompute(missing_pln12_roots, batch_size=16)
            pln12_cache.save_npz(pln12_npz_path)
            print(
                f"[Stage 0] Precomputed {n_new} PLN R=12 roots -> cache={len(pln12_cache)}",
                flush=True,
            )
        _detach_pln()

    # Verify < 1e-4 FP32 root parity for ALL THREE models vs Phase 4 caches
    state["fp32_root_parity"]["base_r8"] = _verify_root_fp32_parity(
        "base_r8", mcts16_indices, root_boards, base_cache
    )
    state["fp32_root_parity"]["pln_r8"] = _verify_root_fp32_parity(
        "pln_r8", mcts16_indices, root_boards, pln8_cache
    )
    state["fp32_root_parity"]["pln_r12"] = _verify_root_fp32_parity(
        "pln_r12", mcts16_indices, root_boards, pln12_cache
    )

    # Verify 100% Phase 12 replay parity on BB, PP, PB (0 NN evals)
    if not state.get("phase12_parity", {}).get("passed", False):
        state["phase12_parity"] = _replay_and_verify_phase12_cells(
            root_boards, mcts16_indices, mcts64_indices, base_cache, pln12_cache, state
        )

    # Compute nodes=1 baselines on mcts16_indices for all 3 models (0 extra NN evals)
    cfg1 = _gumbel_mcts_config(1)
    for tag, cache_obj in (
        ("base_r8", base_cache),
        ("pln_r8", pln8_cache),
        ("pln_r12", pln12_cache),
    ):
        for i in mcts16_indices:
            if str(i) not in state["nodes1"][tag]:
                r1 = BatchedMCTSEngine(cache_obj, cfg1).search(root_boards[i])
                state["nodes1"][tag][str(i)] = {
                    "best_move_uci": r1.best_move.uci(),
                    "wdl": list(r1.wdl),
                    "score_cp": float(r1.score_cp),
                    "nodes": int(r1.nodes),
                }

    state["stage_timings_sec"]["stage0_roots_and_parity"] = float(time.perf_counter() - t_s0)
    _atomic_write_json(state_path, state)
    print(
        f"[Stage 0] Complete in {state['stage_timings_sec']['stage0_roots_and_parity']:.1f}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 1: Pre-batch Union of MCTS-16 Phase-0 Children (bs=16)
    # ------------------------------------------------------------------
    t_s1 = time.perf_counter()
    union_children_by_fen5: dict[str, chess.Board] = {}
    for i in mcts16_indices:
        b = root_boards[i]
        e_b = base_cache.get_cached(canonical_fen5(b.fen()))
        e_p8 = pln8_cache.get_cached(canonical_fen5(b.fen()))
        e_p12 = pln12_cache.get_cached(canonical_fen5(b.fen()))
        assert e_b is not None and e_p8 is not None and e_p12 is not None
        blend_logits = (np.float32(0.5) * e_b[0]) + (np.float32(0.5) * e_p12[0])
        for raw_row in (e_b[0], e_p8[0], e_p12[0], blend_logits):
            pol_row = policy_probs_from_raw_logits(raw_row[None, :], [b], temperature=1.0)[0]
            for ch in _collect_phase0_children_for_root(b, pol_row, gumbel_m=16, nodes_budget=16):
                union_children_by_fen5.setdefault(canonical_fen5(ch.fen()), ch)

    union_children = list(union_children_by_fen5.values())
    print(
        f"[Stage 1] Exact union of MCTS-16 Phase-0 children across Base/PLN8/PLN12/Blend50 "
        f"(N={len(mcts16_indices)} roots): {len(union_children)} unique FEN5 boards",
        flush=True,
    )

    def _prebatch_missing(
        tag: str,
        cache_obj: CachedRawModelBackend,
        npz_path: Path,
        boards_pool: Sequence[chess.Board],
        attach_fn: Any,
        detach_other: Any,
        *,
        stage_label: str,
        chunk_sz: int = 160,
    ) -> bool:
        """Precompute missing boards in chunks; return False if paused on budget."""
        missing = [b for b in boards_pool if cache_obj.get_cached(canonical_fen5(b.fen())) is None]
        if not missing:
            print(
                f"  [{stage_label} {tag}] All {len(boards_pool)} boards already cached.",
                flush=True,
            )
            return True
        detach_other()
        attach_fn()
        t_m = time.perf_counter()
        done = 0
        for start in range(0, len(missing), chunk_sz):
            if _budget_exceeded():
                cache_obj.save_npz(npz_path)
                print(
                    f"[CHECKPOINT_PAUSE] {stage_label} ({tag}) paused at {done}/{len(missing)}; "
                    f"re-run to resume.",
                    flush=True,
                )
                return False
            chunk = missing[start : start + chunk_sz]
            cache_obj.precompute(chunk, batch_size=16)
            done += len(chunk)
            cache_obj.save_npz(npz_path)
            dt = time.perf_counter() - t_m
            eta = (dt / max(done, 1)) * (len(missing) - done)
            print(
                f"  [{stage_label} {tag}] {done}/{len(missing)} boards "
                f"({dt / max(done, 1) * 1000:.0f} ms/pos, elapsed={dt:.1f}s, eta={eta:.0f}s)",
                flush=True,
            )
        return True

    for tag, cache_obj, npz_path, attach_fn, detach_other in (
        ("base_r8", base_cache, base_npz_path, _attach_base, _detach_pln),
        (
            "pln_r8",
            pln8_cache,
            pln8_npz_path,
            lambda: _attach_pln(attach_r8=True, attach_r12=False),
            _detach_base,
        ),
        (
            "pln_r12",
            pln12_cache,
            pln12_npz_path,
            lambda: _attach_pln(attach_r8=False, attach_r12=True),
            _detach_base,
        ),
    ):
        ok = _prebatch_missing(
            tag,
            cache_obj,
            npz_path,
            union_children,
            attach_fn,
            detach_other,
            stage_label="Stage 1",
        )
        if not ok:
            return

    state["stage_timings_sec"]["stage1_prebatch_mcts16_children"] = float(
        time.perf_counter() - t_s1
    )
    _atomic_write_json(state_path, state)
    print(
        f"[Stage 1] Complete in {state['stage_timings_sec']['stage1_prebatch_mcts16_children']:.1f}s "
        f"(base={len(base_cache)}, pln8={len(pln8_cache)}, pln12={len(pln12_cache)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 2: All New MCTS-16 (N=100) Rollouts (PLN R=8, PB8, 3x Blend50)
    # ------------------------------------------------------------------
    t_s2 = time.perf_counter()
    cfg16 = _gumbel_mcts_config(16)

    new_m16_decomp = ("pln_r8", "pln_r8_pol_base_r8_val")
    need_s2 = any(
        str(i) not in state["mcts16_decomp"][c] for c in new_m16_decomp for i in mcts16_indices
    ) or any(
        str(i) not in state["mcts16_blend"][v]
        for v in CANONICAL_BLEND_VARIANTS
        for i in mcts16_indices
    )
    if need_s2:
        _attach_base()
        _attach_pln(attach_r8=True, attach_r12=True)

        m16_backends_decomp = {
            "pln_r8": pln8_cache,
            "pln_r8_pol_base_r8_val": SwappedPolicyValueBackend(
                pln8_cache, base_cache, mlh_source="value"
            ),
        }
        for cell in new_m16_decomp:
            missing_i = [i for i in mcts16_indices if str(i) not in state["mcts16_decomp"][cell]]
            if not missing_i:
                continue
            ev_b0, ev_p80 = base_cache.total_nn_evals, pln8_cache.total_nn_evals
            backend = m16_backends_decomp[cell]
            for i in missing_i:
                res = BatchedMCTSEngine(backend, cfg16).search(root_boards[i])
                state["mcts16_decomp"][cell][str(i)] = {
                    "best_move_uci": res.best_move.uci(),
                    "pv_uci": [m.uci() for m in res.pv],
                    "wdl": list(res.wdl),
                    "score_cp": float(res.score_cp),
                    "nodes": int(res.nodes),
                }
            print(
                f"  [Stage 2 MCTS-16 {cell}] {len(mcts16_indices)} roots done "
                f"(+base={base_cache.total_nn_evals - ev_b0}, +pln8={pln8_cache.total_nn_evals - ev_p80})",
                flush=True,
            )

        m16_backends_blend = {
            "blend50_pol_base_val": BlendedPolicyValueBackend(
                base_cache, pln12_cache, policy_weight_a=0.5, value_source="a"
            ),
            "blend50_pol_pln12_val": BlendedPolicyValueBackend(
                base_cache, pln12_cache, policy_weight_a=0.5, value_source="b"
            ),
            "blend50_pol_blend50_val": BlendedPolicyValueBackend(
                base_cache, pln12_cache, policy_weight_a=0.5, value_source="blend"
            ),
        }
        for v_key in CANONICAL_BLEND_VARIANTS:
            missing_i = [i for i in mcts16_indices if str(i) not in state["mcts16_blend"][v_key]]
            if not missing_i:
                continue
            ev_b0, ev_p120 = base_cache.total_nn_evals, pln12_cache.total_nn_evals
            backend = m16_backends_blend[v_key]
            for i in missing_i:
                res = BatchedMCTSEngine(backend, cfg16).search(root_boards[i])
                state["mcts16_blend"][v_key][str(i)] = {
                    "best_move_uci": res.best_move.uci(),
                    "pv_uci": [m.uci() for m in res.pv],
                    "wdl": list(res.wdl),
                    "score_cp": float(res.score_cp),
                    "nodes": int(res.nodes),
                }
            print(
                f"  [Stage 2 MCTS-16 {v_key}] {len(mcts16_indices)} roots done "
                f"(+base={base_cache.total_nn_evals - ev_b0}, +pln12={pln12_cache.total_nn_evals - ev_p120})",
                flush=True,
            )

        base_cache.save_npz(base_npz_path)
        pln8_cache.save_npz(pln8_npz_path)
        pln12_cache.save_npz(pln12_npz_path)

    state["stage_timings_sec"]["stage2_mcts16_all_runs"] = float(time.perf_counter() - t_s2)
    _atomic_write_json(state_path, state)
    print(
        f"[Stage 2] Complete in {state['stage_timings_sec']['stage2_mcts16_all_runs']:.1f}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 3: Part 16A MCTS-64 (N=32) — PLN R=8 & (PLN R=8 Pol, Base R=8 Val)
    # ------------------------------------------------------------------
    t_s3 = time.perf_counter()
    cfg64 = _gumbel_mcts_config(64)

    # 3a: Pure PLN R=8 (only 1 model in RAM!)
    missing_p8_64 = [i for i in mcts64_indices if str(i) not in state["mcts64_decomp"]["pln_r8"]]
    if missing_p8_64:
        _detach_base()
        _attach_pln(attach_r8=True, attach_r12=False)
        t_c = time.perf_counter()
        print(
            f"  [Stage 3 MCTS-64 pln_r8] Running {len(missing_p8_64)}/{len(mcts64_indices)} roots...",
            flush=True,
        )
        for pos_k, root_i in enumerate(missing_p8_64, start=1):
            if _budget_exceeded():
                pln8_cache.save_npz(pln8_npz_path)
                _atomic_write_json(state_path, state)
                print(
                    f"[CHECKPOINT_PAUSE] Stage 3 (pln_r8) paused before root {root_i}; re-run to resume.",
                    flush=True,
                )
                return
            ev_p80 = pln8_cache.total_nn_evals
            res = BatchedMCTSEngine(pln8_cache, cfg64).search(root_boards[root_i])
            state["mcts64_decomp"]["pln_r8"][str(root_i)] = {
                "best_move_uci": res.best_move.uci(),
                "pv_uci": [m.uci() for m in res.pv],
                "wdl": list(res.wdl),
                "score_cp": float(res.score_cp),
                "nodes": int(res.nodes),
                "new_pln8_evals": int(pln8_cache.total_nn_evals - ev_p80),
            }
            if pos_k % 4 == 0 or pos_k == len(missing_p8_64):
                pln8_cache.save_npz(pln8_npz_path)
                _atomic_write_json(state_path, state)
                dt = time.perf_counter() - t_c
                eta = (dt / pos_k) * (len(missing_p8_64) - pos_k)
                print(
                    f"    [pln_r8] {pos_k}/{len(missing_p8_64)} root={root_i} "
                    f"move={res.best_move.uci()} (+p8={pln8_cache.total_nn_evals - ev_p80}, "
                    f"elapsed={dt:.1f}s, eta={eta:.0f}s)",
                    flush=True,
                )

    # 3b: Policy-Isolated (PLN R=8 Pol, Base R=8 Val)
    missing_pb8_64 = [
        i for i in mcts64_indices if str(i) not in state["mcts64_decomp"]["pln_r8_pol_base_r8_val"]
    ]
    if missing_pb8_64:
        _attach_base()
        _attach_pln(attach_r8=True, attach_r12=False)
        pb8_backend = SwappedPolicyValueBackend(pln8_cache, base_cache, mlh_source="value")
        t_c = time.perf_counter()
        print(
            f"  [Stage 3 MCTS-64 pln_r8_pol_base_r8_val] Running "
            f"{len(missing_pb8_64)}/{len(mcts64_indices)} roots...",
            flush=True,
        )
        for pos_k, root_i in enumerate(missing_pb8_64, start=1):
            if _budget_exceeded():
                base_cache.save_npz(base_npz_path)
                pln8_cache.save_npz(pln8_npz_path)
                _atomic_write_json(state_path, state)
                print(
                    f"[CHECKPOINT_PAUSE] Stage 3 (pln_r8_pol_base_r8_val) paused before root "
                    f"{root_i}; re-run to resume.",
                    flush=True,
                )
                return
            ev_b0, ev_p80 = base_cache.total_nn_evals, pln8_cache.total_nn_evals
            res = BatchedMCTSEngine(pb8_backend, cfg64).search(root_boards[root_i])
            state["mcts64_decomp"]["pln_r8_pol_base_r8_val"][str(root_i)] = {
                "best_move_uci": res.best_move.uci(),
                "pv_uci": [m.uci() for m in res.pv],
                "wdl": list(res.wdl),
                "score_cp": float(res.score_cp),
                "nodes": int(res.nodes),
                "new_base_evals": int(base_cache.total_nn_evals - ev_b0),
                "new_pln8_evals": int(pln8_cache.total_nn_evals - ev_p80),
            }
            if pos_k % 4 == 0 or pos_k == len(missing_pb8_64):
                base_cache.save_npz(base_npz_path)
                pln8_cache.save_npz(pln8_npz_path)
                _atomic_write_json(state_path, state)
                dt = time.perf_counter() - t_c
                eta = (dt / pos_k) * (len(missing_pb8_64) - pos_k)
                print(
                    f"    [pln_r8_pol_base_r8_val] {pos_k}/{len(missing_pb8_64)} root={root_i} "
                    f"move={res.best_move.uci()} (+b={base_cache.total_nn_evals - ev_b0}, "
                    f"+p8={pln8_cache.total_nn_evals - ev_p80}, elapsed={dt:.1f}s, eta={eta:.0f}s)",
                    flush=True,
                )

    state["stage_timings_sec"]["stage3_mcts64_weight_vs_depth"] = float(time.perf_counter() - t_s3)
    _atomic_write_json(state_path, state)
    print(
        f"[Stage 3] Complete in {state['stage_timings_sec']['stage3_mcts64_weight_vs_depth']:.1f}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 4: Part 16B-ii MCTS-64 (N=32) — Zero-Gradient 50/50 Blend (3 Value Sources)
    # ------------------------------------------------------------------
    t_s4 = time.perf_counter()
    need_s4 = any(
        str(i) not in state["mcts64_blend"][v]
        for v in CANONICAL_BLEND_VARIANTS
        for i in mcts64_indices
    )
    if need_s4:
        _attach_base()
        _attach_pln(attach_r8=False, attach_r12=True)
        m64_blend_backends = {
            "blend50_pol_base_val": BlendedPolicyValueBackend(
                base_cache, pln12_cache, policy_weight_a=0.5, value_source="a"
            ),
            "blend50_pol_pln12_val": BlendedPolicyValueBackend(
                base_cache, pln12_cache, policy_weight_a=0.5, value_source="b"
            ),
            "blend50_pol_blend50_val": BlendedPolicyValueBackend(
                base_cache, pln12_cache, policy_weight_a=0.5, value_source="blend"
            ),
        }
        for v_key in CANONICAL_BLEND_VARIANTS:
            missing_i = [i for i in mcts64_indices if str(i) not in state["mcts64_blend"][v_key]]
            if not missing_i:
                print(f"  [Stage 4 MCTS-64 {v_key}] Already complete.", flush=True)
                continue
            t_c = time.perf_counter()
            backend = m64_blend_backends[v_key]
            print(
                f"  [Stage 4 MCTS-64 {v_key}] Running {len(missing_i)}/{len(mcts64_indices)} roots "
                f"(warm base={len(base_cache)}, pln12={len(pln12_cache)})...",
                flush=True,
            )
            for pos_k, root_i in enumerate(missing_i, start=1):
                if _budget_exceeded():
                    base_cache.save_npz(base_npz_path)
                    pln12_cache.save_npz(pln12_npz_path)
                    _atomic_write_json(state_path, state)
                    print(
                        f"[CHECKPOINT_PAUSE] Stage 4 ({v_key}) paused before root {root_i}; "
                        f"re-run to resume.",
                        flush=True,
                    )
                    return
                ev_b0, ev_p120 = base_cache.total_nn_evals, pln12_cache.total_nn_evals
                res = BatchedMCTSEngine(backend, cfg64).search(root_boards[root_i])
                state["mcts64_blend"][v_key][str(root_i)] = {
                    "best_move_uci": res.best_move.uci(),
                    "pv_uci": [m.uci() for m in res.pv],
                    "wdl": list(res.wdl),
                    "score_cp": float(res.score_cp),
                    "nodes": int(res.nodes),
                    "new_base_evals": int(base_cache.total_nn_evals - ev_b0),
                    "new_pln12_evals": int(pln12_cache.total_nn_evals - ev_p120),
                }
                if pos_k % 8 == 0 or pos_k == len(missing_i):
                    base_cache.save_npz(base_npz_path)
                    pln12_cache.save_npz(pln12_npz_path)
                    _atomic_write_json(state_path, state)
                    dt = time.perf_counter() - t_c
                    eta = (dt / pos_k) * (len(missing_i) - pos_k)
                    print(
                        f"    [{v_key}] {pos_k}/{len(missing_i)} root={root_i} "
                        f"move={res.best_move.uci()} (+b={base_cache.total_nn_evals - ev_b0}, "
                        f"+p12={pln12_cache.total_nn_evals - ev_p120}, elapsed={dt:.1f}s, eta={eta:.0f}s)",
                        flush=True,
                    )

    state["stage_timings_sec"]["stage4_mcts64_policy_blend"] = float(time.perf_counter() - t_s4)
    _atomic_write_json(state_path, state)
    print(
        f"[Stage 4] Complete in {state['stage_timings_sec']['stage4_mcts64_policy_blend']:.1f}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 5: Depth 1-4 Cache Top-Up + SF 17.1 depth=12 + Full Stats & JSONs
    # ------------------------------------------------------------------
    t_s5 = time.perf_counter()

    # 5a. Build Depth-1 children (union across Base R=8, PLN R=8, PLN R=12) + load Depth 2-4 pool
    m64_boards = [root_boards[i] for i in mcts64_indices]
    m64_base_logits = np.stack(
        [base_cache.get_cached(canonical_fen5(b.fen()))[0] for b in m64_boards],  # type: ignore[index]
        axis=0,
    )
    m64_pln8_logits = np.stack(
        [pln8_cache.get_cached(canonical_fen5(b.fen()))[0] for b in m64_boards],  # type: ignore[index]
        axis=0,
    )
    m64_pln12_logits = np.stack(
        [pln12_cache.get_cached(canonical_fen5(b.fen()))[0] for b in m64_boards],  # type: ignore[index]
        axis=0,
    )
    depth1_records = collect_depth1_children_for_roots(
        m64_boards,
        [m64_base_logits, m64_pln8_logits, m64_pln12_logits],
        root_indices=mcts64_indices,
        model_names=["base_r8", "pln_r8", "pln_r12"],
        gumbel_m=16,
        nodes_budget=16,
    )

    leaf_pool_raw = json.loads(PHASE11_LEAF_POOL.read_text(encoding="utf-8"))
    leaf_d24_records: list[dict[str, Any]] = list(leaf_pool_raw["leaves"])
    sf11_leaf_raw = json.loads(PHASE11_SF171_LEAF_CACHE.read_text(encoding="utf-8"))
    if "17.1" not in str(sf11_leaf_raw.get("sf_version", "")) or int(
        sf11_leaf_raw.get("depth", -1)
    ) != int(args.sf_depth):
        raise RuntimeError(
            f"Phase 11 SF leaf cache mismatch: version={sf11_leaf_raw.get('sf_version')}, "
            f"depth={sf11_leaf_raw.get('depth')}"
        )
    leaf_sf171_positions: dict[str, dict[str, Any]] = dict(sf11_leaf_raw["positions"])

    interior_boards_all = [chess.Board(r["fen"]) for r in depth1_records] + [
        chess.Board(r["fen"]) for r in leaf_d24_records
    ]
    print(
        f"[Stage 5] Topping up raw caches for {len(depth1_records)} depth-1 children + "
        f"{len(leaf_d24_records)} depth 2-4 leaves ({len(interior_boards_all)} total interior nodes)...",
        flush=True,
    )

    for tag, cache_obj, npz_path, attach_fn, detach_other in (
        ("base_r8", base_cache, base_npz_path, _attach_base, _detach_pln),
        (
            "pln_r8",
            pln8_cache,
            pln8_npz_path,
            lambda: _attach_pln(attach_r8=True, attach_r12=False),
            _detach_base,
        ),
        (
            "pln_r12",
            pln12_cache,
            pln12_npz_path,
            lambda: _attach_pln(attach_r8=False, attach_r12=True),
            _detach_base,
        ),
    ):
        ok = _prebatch_missing(
            tag,
            cache_obj,
            npz_path,
            interior_boards_all,
            attach_fn,
            detach_other,
            stage_label="Stage 5",
        )
        if not ok:
            return

    # Free ALL PyTorch models before Stockfish 17.1 & statistical computation
    _detach_base()
    _detach_pln()

    # 5b. Score ALL selected moves across Part 16A & Part 16B-ii with verified SF 17.1 depth=12
    move_sets: dict[str, dict[int, str]] = {
        f"nodes1_{tag}": {i: state["nodes1"][tag][str(i)]["best_move_uci"] for i in mcts16_indices}
        for tag in ("base_r8", "pln_r8", "pln_r12")
    }
    for cell in CANONICAL_DECOMP_CELLS:
        move_sets[f"mcts16_{cell}"] = {
            i: state["mcts16_decomp"][cell][str(i)]["best_move_uci"] for i in mcts16_indices
        }
        move_sets[f"mcts64_{cell}"] = {
            i: state["mcts64_decomp"][cell][str(i)]["best_move_uci"] for i in mcts64_indices
        }
    for v_key in CANONICAL_BLEND_VARIANTS:
        move_sets[f"mcts16_{v_key}"] = {
            i: state["mcts16_blend"][v_key][str(i)]["best_move_uci"] for i in mcts16_indices
        }
        move_sets[f"mcts64_{v_key}"] = {
            i: state["mcts64_blend"][v_key][str(i)]["best_move_uci"] for i in mcts64_indices
        }

    scored_moves, sf_moves_name, sf_move_stats = _score_selected_moves_with_sf171(
        bench_rows,
        move_sets,
        sf_bin=sf_bin,
        root_sf171_cache=root_sf171_cache,
        move_cache_path=CACHE_DIR / "sf171_move_cploss_cache.json",
        seed_cache_path=PHASE12_SF_MOVE_CACHE if PHASE12_SF_MOVE_CACHE.exists() else None,
        depth=int(args.sf_depth),
        threads=2,
        hash_mb=64,
        mate_clip_cp=1000.0,
    )

    # 5c. Score Depth-1 children with verified SF 17.1 depth=12 for exact best_move_uci
    known_best_by_fen4: dict[str, str] = {}
    for fen_full, entry in root_sf171_cache.items():
        known_best_by_fen4[canonical_fen4(fen_full)] = str(entry["best_move_uci"])
    for f4, entry in leaf_sf171_positions.items():
        known_best_by_fen4[str(f4)] = str(entry["best_move_uci"])

    depth1_best_by_fen4, sf_d1_name, sf_d1_stats = _score_depth1_best_moves_with_sf171(
        depth1_records,
        sf_bin=sf_bin,
        cache_path=CACHE_DIR / "sf171_depth1_bestmove_cache.json",
        known_best_by_fen4=known_best_by_fen4,
        depth=int(args.sf_depth),
        threads=2,
        hash_mb=64,
    )
    assert sf_moves_name == sf_d1_name

    # ------------------------------------------------------------------
    # Part 16A Evaluation: MCTS-64 (N=32) & MCTS-16 (N=100)
    # ------------------------------------------------------------------
    def _build_16a_panel(
        budget_prefix: str, indices: Sequence[int], panel_seed: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cp_clip = {
            c: [scored_moves[f"{budget_prefix}_{c}"][i]["cp_loss_clamped"] for i in indices]
            for c in CANONICAL_DECOMP_CELLS
        }
        cp_raw = {
            c: [scored_moves[f"{budget_prefix}_{c}"][i]["cp_loss_raw"] for i in indices]
            for c in CANONICAL_DECOMP_CELLS
        }
        sf_m = {
            c: [
                1.0 if scored_moves[f"{budget_prefix}_{c}"][i]["sf_best_match"] else 0.0
                for i in indices
            ]
            for c in CANONICAL_DECOMP_CELLS
        }
        mv_map = {
            c: [scored_moves[f"{budget_prefix}_{c}"][i]["move_uci"] for i in indices]
            for c in CANONICAL_DECOMP_CELLS
        }
        n1_cp = {
            tag: [scored_moves[f"nodes1_{tag}"][i]["cp_loss_clamped"] for i in indices]
            for tag in ("base_r8", "pln_r8", "pln_r12")
        }
        n1_sf = {
            tag: [
                1.0 if scored_moves[f"nodes1_{tag}"][i]["sf_best_match"] else 0.0 for i in indices
            ]
            for tag in ("base_r8", "pln_r8", "pln_r12")
        }
        panel_eval = evaluate_interp16a_weight_vs_depth(
            cp_clip,
            sf_m,
            mv_map,
            phases=[phases_all[i] for i in indices],
            nodes1_cp_losses=n1_cp,
            nodes1_sf_match=n1_sf,
            n_permutations=int(args.n_perm),
            n_bootstrap=int(args.n_boot),
            seed=panel_seed,
        )
        raw_summary = {
            c: {
                k: v
                for k, v in compute_move_cp_loss_metrics(cp_raw[c], sf_m[c]).items()
                if k != "per_position"
            }
            for c in CANONICAL_DECOMP_CELLS
        }
        return panel_eval, raw_summary

    eval_16a_m64, raw_16a_m64 = _build_16a_panel("mcts64", mcts64_indices, int(args.seed))
    eval_16a_m16, raw_16a_m16 = _build_16a_panel("mcts16", mcts16_indices, int(args.seed) + 100_000)

    # ------------------------------------------------------------------
    # Part 16B-ii Evaluation: Zero-Gradient 50/50 Policy Blend
    # ------------------------------------------------------------------
    def _build_16b_blend_panel(
        budget_prefix: str, indices: Sequence[int], panel_seed: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cp_clip = {
            v: [scored_moves[f"{budget_prefix}_{v}"][i]["cp_loss_clamped"] for i in indices]
            for v in CANONICAL_BLEND_VARIANTS
        }
        cp_raw = {
            v: [scored_moves[f"{budget_prefix}_{v}"][i]["cp_loss_raw"] for i in indices]
            for v in CANONICAL_BLEND_VARIANTS
        }
        sf_m = {
            v: [
                1.0 if scored_moves[f"{budget_prefix}_{v}"][i]["sf_best_match"] else 0.0
                for i in indices
            ]
            for v in CANONICAL_BLEND_VARIANTS
        }
        mv_map = {
            v: [scored_moves[f"{budget_prefix}_{v}"][i]["move_uci"] for i in indices]
            for v in CANONICAL_BLEND_VARIANTS
        }
        base_cp = [scored_moves[f"{budget_prefix}_base_r8"][i]["cp_loss_clamped"] for i in indices]
        base_sf = [
            1.0 if scored_moves[f"{budget_prefix}_base_r8"][i]["sf_best_match"] else 0.0
            for i in indices
        ]
        base_mv = [scored_moves[f"{budget_prefix}_base_r8"][i]["move_uci"] for i in indices]
        pln_cp = [scored_moves[f"{budget_prefix}_pln_r12"][i]["cp_loss_clamped"] for i in indices]
        pln_sf = [
            1.0 if scored_moves[f"{budget_prefix}_pln_r12"][i]["sf_best_match"] else 0.0
            for i in indices
        ]
        pln_mv = [scored_moves[f"{budget_prefix}_pln_r12"][i]["move_uci"] for i in indices]

        panel_eval = evaluate_interp16b_policy_blend(
            cp_clip,
            sf_m,
            mv_map,
            base_cp_losses=base_cp,
            base_sf_match=base_sf,
            base_moves=base_mv,
            pln_cp_losses=pln_cp,
            pln_sf_match=pln_sf,
            pln_moves=pln_mv,
            phases=[phases_all[i] for i in indices],
            n_permutations=int(args.n_perm),
            n_bootstrap=int(args.n_boot),
            seed=panel_seed,
        )
        raw_summary = {
            v: {
                k: v_val
                for k, v_val in compute_move_cp_loss_metrics(cp_raw[v], sf_m[v]).items()
                if k != "per_position"
            }
            for v in CANONICAL_BLEND_VARIANTS
        }
        return panel_eval, raw_summary

    eval_16b_blend_m64, raw_16b_blend_m64 = _build_16b_blend_panel(
        "mcts64", mcts64_indices, int(args.seed) + 200_000
    )
    eval_16b_blend_m16, raw_16b_blend_m16 = _build_16b_blend_panel(
        "mcts16", mcts16_indices, int(args.seed) + 300_000
    )

    # ------------------------------------------------------------------
    # Part 16B-i Evaluation: Structural Move-Ranking Audit (Roots & Depth 1-4)
    # ------------------------------------------------------------------
    def _extract_cached_logits(
        boards_seq: Sequence[chess.Board],
    ) -> dict[str, np.ndarray]:
        l_base = np.stack(
            [base_cache.get_cached(canonical_fen5(b.fen()))[0] for b in boards_seq],  # type: ignore[index]
            axis=0,
        ).astype(np.float32)
        l_pln8 = np.stack(
            [pln8_cache.get_cached(canonical_fen5(b.fen()))[0] for b in boards_seq],  # type: ignore[index]
            axis=0,
        ).astype(np.float32)
        l_pln12 = np.stack(
            [pln12_cache.get_cached(canonical_fen5(b.fen()))[0] for b in boards_seq],  # type: ignore[index]
            axis=0,
        ).astype(np.float32)
        l_blend50 = (np.float32(0.5) * l_base) + (np.float32(0.5) * l_pln12)
        return {
            "base_r8": l_base,
            "pln_r8": l_pln8,
            "pln_r12": l_pln12,
            "blend50": l_blend50,
        }

    # Discordant MCTS-64 roots (PP != BB) & strict rescues (cp_loss(PP) < cp_loss(BB))
    discordant_m64_indices = [
        i
        for i in mcts64_indices
        if scored_moves["mcts64_pln_r12"][i]["move_uci"]
        != scored_moves["mcts64_base_r8"][i]["move_uci"]
    ]
    rescued_m64_indices = [
        i
        for i in discordant_m64_indices
        if scored_moves["mcts64_pln_r12"][i]["cp_loss_clamped"]
        < scored_moves["mcts64_base_r8"][i]["cp_loss_clamped"] - 1e-12
    ]
    discordant_set = set(discordant_m64_indices)
    rescued_set = set(rescued_m64_indices)

    # Panel 1: MCTS-64 N=32 roots (stratified by discordant vs concordant)
    m64_sf_best = [
        str(root_sf171_cache[bench_rows[i]["fen"]]["best_move_uci"]) for i in mcts64_indices
    ]
    m64_logits_map = _extract_cached_logits(m64_boards)
    m64_strata = [
        "discordant_roots" if i in discordant_set else "concordant_roots" for i in mcts64_indices
    ]
    ranking_roots_m64_n32 = evaluate_interp16b_move_ranking_audit(
        m64_boards,
        m64_logits_map,
        m64_sf_best,
        strata=m64_strata,
        n_permutations=int(args.n_perm),
        n_bootstrap=int(args.n_boot),
        seed=int(args.seed) + 400_000,
    )

    # Per-root diagnostic table for the discordant MCTS-64 roots
    m64_ranks_by_model = {
        m: compute_sf_best_move_ranks(m64_boards, m64_logits_map[m], m64_sf_best)["per_position"][
            "rank"
        ]
        for m in ("base_r8", "pln_r8", "pln_r12", "blend50")
    }
    discordant_root_details: list[dict[str, Any]] = []
    for local_pos, root_i in enumerate(mcts64_indices):
        if root_i not in discordant_set:
            continue
        b = root_boards[root_i]
        sf_mv = m64_sf_best[local_pos]
        discordant_root_details.append(
            {
                "root_idx": int(root_i),
                "phase": str(phases_all[root_i]),
                "sf_best_uci": sf_mv,
                "sf_best_motif": classify_move_motif(b, sf_mv),
                "is_strict_pln12_rescue": bool(root_i in rescued_set),
                "moves": {
                    c: scored_moves[f"mcts64_{c}"][root_i]["move_uci"]
                    for c in (*CANONICAL_DECOMP_CELLS, *CANONICAL_BLEND_VARIANTS)
                },
                "cp_loss_clamped": {
                    c: float(scored_moves[f"mcts64_{c}"][root_i]["cp_loss_clamped"])
                    for c in (*CANONICAL_DECOMP_CELLS, *CANONICAL_BLEND_VARIANTS)
                },
                "root_sf_best_rank": {
                    m: int(m64_ranks_by_model[m][local_pos])
                    for m in ("base_r8", "pln_r8", "pln_r12", "blend50")
                },
            }
        )

    # Panel 2: Strict rescued roots subset (N=7)
    rescued_boards = [root_boards[i] for i in rescued_m64_indices]
    rescued_sf_best = [
        str(root_sf171_cache[bench_rows[i]["fen"]]["best_move_uci"]) for i in rescued_m64_indices
    ]
    ranking_roots_rescued = (
        evaluate_interp16b_move_ranking_audit(
            rescued_boards,
            _extract_cached_logits(rescued_boards),
            rescued_sf_best,
            n_permutations=int(args.n_perm),
            n_bootstrap=int(args.n_boot),
            seed=int(args.seed) + 450_000,
        )
        if rescued_boards
        else {"n_positions": 0}
    )

    # Panel 3: MCTS-16 N=100 roots (all live-cached)
    m16_boards = [root_boards[i] for i in mcts16_indices]
    m16_sf_best = [
        str(root_sf171_cache[bench_rows[i]["fen"]]["best_move_uci"]) for i in mcts16_indices
    ]
    ranking_roots_m16_n100 = evaluate_interp16b_move_ranking_audit(
        m16_boards,
        _extract_cached_logits(m16_boards),
        m16_sf_best,
        n_permutations=int(args.n_perm),
        n_bootstrap=int(args.n_boot),
        seed=int(args.seed) + 500_000,
    )

    # Panel 4: Full bench200 N=200 roots (using verified <1e-4 FP32 Phase 4 caches for all 200 roots,
    # overlaid with live raw_cache entries on the 100 mcts16_indices)
    with np.load(PHASE4_BASE_NPZ) as zb:
        n200_base = zb["policy_logits"][:, 7, :].astype(np.float32).copy()
    with np.load(PHASE4_PLN8_NPZ) as zp8:
        n200_pln8 = zp8["policy_logits"][:, 7, :].astype(np.float32).copy()
    with np.load(PHASE4_PLN12_NPZ) as zp12:
        n200_pln12 = zp12["policy_logits_12"].astype(np.float32).copy()
    for i in mcts16_indices:
        f5 = canonical_fen5(root_boards[i].fen())
        n200_base[i] = base_cache.get_cached(f5)[0]  # type: ignore[index]
        n200_pln8[i] = pln8_cache.get_cached(f5)[0]  # type: ignore[index]
        n200_pln12[i] = pln12_cache.get_cached(f5)[0]  # type: ignore[index]
    n200_blend50 = (np.float32(0.5) * n200_base) + (np.float32(0.5) * n200_pln12)
    n200_sf_best = [str(root_sf171_cache[r["fen"]]["best_move_uci"]) for r in bench_rows]
    ranking_roots_bench200 = evaluate_interp16b_move_ranking_audit(
        root_boards,
        {
            "base_r8": n200_base,
            "pln_r8": n200_pln8,
            "pln_r12": n200_pln12,
            "blend50": n200_blend50,
        },
        n200_sf_best,
        n_permutations=int(args.n_perm),
        n_bootstrap=int(args.n_boot),
        seed=int(args.seed) + 550_000,
    )

    # Panel 5: Interior MCTS Depth 1-4 Nodes (Depth 1 + Phase 11 Depth 2-4 balanced pool)
    d1_boards = [chess.Board(r["fen"]) for r in depth1_records]
    d1_sf_best = [depth1_best_by_fen4[str(r["fen4"])] for r in depth1_records]
    d1_depths = [1] * len(depth1_records)
    d1_strata = [
        "from_discordant_roots" if int(r["root_idx"]) in discordant_set else "from_concordant_roots"
        for r in depth1_records
    ]

    d24_boards = [chess.Board(r["fen"]) for r in leaf_d24_records]
    d24_sf_best = [
        str(leaf_sf171_positions[str(r["fen4"])]["best_move_uci"]) for r in leaf_d24_records
    ]
    d24_depths = [int(r["depth"]) for r in leaf_d24_records]
    d24_strata = [
        "from_discordant_roots" if int(r["root_idx"]) in discordant_set else "from_concordant_roots"
        for r in leaf_d24_records
    ]

    all_interior_boards = d1_boards + d24_boards
    all_interior_sf_best = d1_sf_best + d24_sf_best
    all_interior_depths = d1_depths + d24_depths
    all_interior_strata = d1_strata + d24_strata

    ranking_interior_d1_to_d4 = evaluate_interp16b_move_ranking_audit(
        all_interior_boards,
        _extract_cached_logits(all_interior_boards),
        all_interior_sf_best,
        depths=all_interior_depths,
        strata=all_interior_strata,
        n_permutations=int(args.n_perm),
        n_bootstrap=int(args.n_boot),
        seed=int(args.seed) + 600_000,
    )
    ranking_interior_d2_to_d4 = evaluate_interp16b_move_ranking_audit(
        d24_boards,
        _extract_cached_logits(d24_boards),
        d24_sf_best,
        depths=d24_depths,
        strata=d24_strata,
        n_permutations=int(args.n_perm),
        n_bootstrap=int(args.n_boot),
        seed=int(args.seed) + 700_000,
    )

    state["stage_timings_sec"]["stage5_sf_and_stats"] = float(time.perf_counter() - t_s5)
    total_wall = float(time.perf_counter() - t_start)

    mcts_config_meta = {
        "search_mode": "auto",
        "batch_size": 16,
        "c_puct_init": 1.5,
        "gumbel_m": 16,
        "gumbel_noise": False,
        "seed": 42,
        "use_tt": True,
        "mlh_source": "value",
    }

    telescoping_passed = bool(
        all(
            err < 1e-12
            for track in eval_16a_m64["overall"]["telescoping_identity_max_abs_err"].values()
            for err in track.values()
        )
        and all(
            err < 1e-12
            for track in eval_16a_m16["overall"]["telescoping_identity_max_abs_err"].values()
            for err in track.values()
        )
    )

    # Write Part 16A Artifact
    part16a_payload = {
        "experiment": "INTERP #16A — Weight vs Depth (R=8 -> R=12) Causal Decomposition Inside Gumbel MCTS",
        "stockfish_id": sf_moves_name,
        "stockfish_17_1_verified": sf_moves_name,
        "stockfish_depth": int(args.sf_depth),
        "cp_clip_range": [-1000.0, 1000.0],
        "torch_num_threads": n_threads,
        "mcts_config": mcts_config_meta,
        "mcts64_indices": mcts64_indices,
        "mcts64_phase_counts": mcts64_phase_counts,
        "mcts16_indices": mcts16_indices,
        "mcts16_phase_counts": mcts16_phase_counts,
        "nested_superset_verified": bool(set(mcts64_indices).issubset(set(mcts16_indices))),
        "telescoping_identity_passed": telescoping_passed,
        "panel_mcts64_n32": eval_16a_m64,
        "panel_mcts64_n32_raw_unclipped_summary": raw_16a_m64,
        "panel_mcts16_n100": eval_16a_m16,
        "panel_mcts16_n100_raw_unclipped_summary": raw_16a_m16,
        "sf_scoring_stats": sf_move_stats,
    }
    _atomic_write_json(OUT_DIR / "interp16a_weight_vs_depth_decomposition.json", part16a_payload)

    # Write Part 16B Artifact
    part16b_payload = {
        "experiment": "INTERP #16B — Structural Move-Ranking Audit (Roots & Depth 1-4) & Zero-Gradient 50/50 Policy-Logit Blend",
        "stockfish_id": sf_moves_name,
        "stockfish_17_1_verified": sf_moves_name,
        "stockfish_depth": int(args.sf_depth),
        "cp_clip_range": [-1000.0, 1000.0],
        "torch_num_threads": n_threads,
        "mcts_config": mcts_config_meta,
        "motif_precedence": "check > capture > quiet",
        "discordant_mcts64_root_indices": discordant_m64_indices,
        "rescued_mcts64_root_indices": rescued_m64_indices,
        "part16b_i_move_ranking_audit": {
            "roots_mcts64_n32": ranking_roots_m64_n32,
            "roots_mcts64_rescued": ranking_roots_rescued,
            "discordant_mcts64_root_details": discordant_root_details,
            "roots_mcts16_n100": ranking_roots_m16_n100,
            "roots_bench200_n200": ranking_roots_bench200,
            "interior_depth1_to_4": ranking_interior_d1_to_d4,
            "interior_depth2_to_4_leaf_pool": ranking_interior_d2_to_d4,
            "depth1_sf_scoring_stats": sf_d1_stats,
        },
        "part16b_ii_policy_blend": {
            "panel_mcts64_n32": eval_16b_blend_m64,
            "panel_mcts64_n32_raw_unclipped_summary": raw_16b_blend_m64,
            "panel_mcts16_n100": eval_16b_blend_m16,
            "panel_mcts16_n100_raw_unclipped_summary": raw_16b_blend_m16,
        },
        "sf_scoring_stats": sf_move_stats,
    }
    _atomic_write_json(OUT_DIR / "interp16b_move_ranking_and_policy_blend.json", part16b_payload)

    # Compact Executive Summary + Full Anti-Cheating Verification Manifest
    def _compact_16a(panel: dict[str, Any]) -> dict[str, Any]:
        ov = panel["overall"]
        return {
            "n_samples": ov["n_samples"],
            "cells": ov["cells"],
            "full_model_cp_loss": {
                k: v["metrics"]["cp_loss"]
                for k, v in ov["full_model_decomposition"].items()
                if isinstance(v, dict) and "metrics" in v
            },
            "full_model_shares_cp_loss": ov["full_model_decomposition"]["shares_of_total"][
                "cp_loss"
            ],
            "policy_isolated_cp_loss": {
                k: v["metrics"]["cp_loss"]
                for k, v in ov["policy_isolated_decomposition"].items()
                if isinstance(v, dict) and "metrics" in v
            },
            "policy_isolated_shares_cp_loss": ov["policy_isolated_decomposition"][
                "shares_of_total"
            ]["cp_loss"],
            "telescoping_identity_max_abs_err": ov["telescoping_identity_max_abs_err"],
            "move_agreement": ov["move_agreement"],
        }

    def _compact_blend(panel: dict[str, Any]) -> dict[str, Any]:
        ov = panel["overall"]
        return {
            "n_samples": ov["n_samples"],
            "references": ov["references"],
            "blend_variants": ov["blend_variants"],
            "contrasts_vs_base_cp_loss": {
                k: v["metrics"]["cp_loss"] for k, v in ov["contrasts_vs_base"].items()
            },
            "contrasts_vs_pln_cp_loss": {
                k: v["metrics"]["cp_loss"] for k, v in ov["contrasts_vs_pln"].items()
            },
            "best_blend_summary": ov["best_blend_summary"],
        }

    def _compact_ranking(audit: dict[str, Any]) -> dict[str, Any]:
        ov = audit["overall"]
        return {
            "n_positions": ov["n_positions"],
            "models": ov["models"],
            "contrasts_mrr": {
                k: {
                    "reciprocal_rank": v["metrics"]["reciprocal_rank"],
                    "top1": v["metrics"]["top1"],
                    "rank_shift": v["rank_shift"],
                }
                for k, v in ov["contrasts"].items()
            },
        }

    fp32_all_passed = bool(
        state["fp32_root_parity"]["base_r8"]["passed"]
        and state["fp32_root_parity"]["pln_r8"]["passed"]
        and state["fp32_root_parity"]["pln_r12"]["passed"]
    )
    summary_payload = {
        "experiment": "INTERP #16 — Weight vs Depth (R=8 -> R=12) Causal Decomposition & Policy-Ranking / Blend Rescue",
        "stockfish_id": sf_moves_name,
        "stockfish_17_1_verified": sf_moves_name,
        "stockfish_depth": int(args.sf_depth),
        "torch_num_threads": n_threads,
        "wall_time_total_sec": total_wall,
        "stage_timings_sec": state["stage_timings_sec"],
        "verification": {
            "fp32_root_parity": {
                "base_r8": state["fp32_root_parity"]["base_r8"],
                "pln_r8": state["fp32_root_parity"]["pln_r8"],
                "pln_r12": state["fp32_root_parity"]["pln_r12"],
                "passed": fp32_all_passed,
            },
            "phase12_parity": state["phase12_parity"],
            "nested_superset_32_in_100": {
                "n_mcts64": len(mcts64_indices),
                "n_mcts16": len(mcts16_indices),
                "mcts64_phase_counts": mcts64_phase_counts,
                "mcts16_phase_counts": mcts16_phase_counts,
                "strict_subset_passed": bool(set(mcts64_indices).issubset(set(mcts16_indices))),
            },
            "telescoping_identity_passed": telescoping_passed,
            "fen5_cache_telemetry": {
                "base_r8": base_cache.stats(),
                "pln_r8": pln8_cache.stats(),
                "pln_r12": pln12_cache.stats(),
                "n_depth1_children": len(depth1_records),
                "n_depth2_to_4_leaves": len(leaf_d24_records),
            },
            "sf_move_scoring_stats": sf_move_stats,
            "sf_depth1_scoring_stats": sf_d1_stats,
        },
        "part16a_highlights": {
            "mcts64_n32": _compact_16a(eval_16a_m64),
            "mcts16_n100": _compact_16a(eval_16a_m16),
        },
        "part16b_i_ranking_highlights": {
            "roots_mcts64_n32": _compact_ranking(ranking_roots_m64_n32),
            "roots_mcts16_n100": _compact_ranking(ranking_roots_m16_n100),
            "roots_bench200_n200": _compact_ranking(ranking_roots_bench200),
            "interior_depth1_to_4": _compact_ranking(ranking_interior_d1_to_d4),
            "interior_depth2_to_4": _compact_ranking(ranking_interior_d2_to_d4),
        },
        "part16b_ii_policy_blend_highlights": {
            "mcts64_n32": _compact_blend(eval_16b_blend_m64),
            "mcts16_n100": _compact_blend(eval_16b_blend_m16),
        },
        "artifacts": {
            "interp16a": "results/phase13_interp16/interp16a_weight_vs_depth_decomposition.json",
            "interp16b": "results/phase13_interp16/interp16b_move_ranking_and_policy_blend.json",
            "summary": "results/phase13_interp16/interp16_summary.json",
        },
    }
    _atomic_write_json(OUT_DIR / "interp16_summary.json", summary_payload)
    _atomic_write_json(state_path, state)
    print(
        f"[INTERP #16] COMPLETE in {total_wall / 60.0:.2f} min! "
        f"Saved results/phase13_interp16/interp16_summary.json",
        flush=True,
    )


if __name__ == "__main__":
    main()
