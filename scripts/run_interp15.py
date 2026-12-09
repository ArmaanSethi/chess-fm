#!/usr/bin/env python3
"""INTERP #15 Local CPU Experiment Runner (Part 15A 2x2 Swap + Part 15B Temperature).

Executes Phase 12 INTERP #15 on local 2-vCPU CPU (``torch.set_num_threads(2)``,
FP32, ``$0.00`` spend) to isolate the exact causal mechanism behind ``INTERP #14B``'s
Gumbel MCTS crossover between ``LoopChess-50M-PLN (R=12)`` and
``Base LoopChess-50M (R=8)``:

- **Part 15A — Exact 2x2 Policy x Value Causal Swap:**
  Evaluates ``(Base Pol, Base Val)``, ``(Base Pol, PLN Val)``,
  ``(PLN Pol, Base Val)``, and ``(PLN Pol, PLN Val)`` inside canonical Gumbel
  ``MCTS-64`` (exact Phase 11 ``N=32`` roots) and nested phase-stratified
  ``MCTS-16`` (``N=100``, ``25/55/20``, ``32/32`` strict inclusion), scoring every
  chosen move with verified **Stockfish 17.1 ``depth=12``**.
- **Part 15B — Zero-Gradient Policy Temperature Intervention:**
  Evaluates ``Base R=8`` across ``tau in {0.75, 0.85, 1.0, 1.15}`` inside Gumbel
  ``MCTS-64`` (``N=32``) and ``MCTS-16`` (``N=100``), verifies bit-exact
  ``tau=1.0 == BB`` parity, and logs both root and evaluated interior-node
  legal-policy entropy vs ``PLN R=12``.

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

from chessfm.chess_transformer.move_vocab import legal_move_mask
from chessfm.engine.mcts import BatchedMCTSEngine, MCTSConfig
from chessfm.engine.uci import load_chess_transformer_checkpoint
from chessfm.interp.interp14 import (
    canonical_fen4,
    compute_move_cp_loss_metrics,
    select_phase_stratified_indices,
)
from chessfm.interp.interp15 import (
    CANONICAL_SWAP_CELLS,
    CachedRawModelBackend,
    PyTorchRawLogitBackend,
    SwappedPolicyValueBackend,
    TemperatureScaledBackend,
    canonical_fen5,
    evaluate_interp15a_2x2_swap,
    evaluate_interp15b_temperature_sweep,
    policy_probs_from_raw_logits,
    select_phase_stratified_superset_indices,
)
from chessfm.interp.latent_safety import sanitize_for_json

# ---------------------------------------------------------------------------
# Repo-Relative Paths & Constants (Privacy-Clean: Zero Environment UUIDs)
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase12_interp15"
CACHE_DIR = OUT_DIR / "cache"

BENCH200_JSONL = REPO_ROOT / "data_generation" / "eval_benchmark_200.jsonl"
CKPT_LOOP_50M = REPO_ROOT / "checkpoints" / "prod_loop_50m" / "loop_50m.safetensors"
CKPT_LOOP_50M_PLN = REPO_ROOT / "checkpoints" / "prod_loop_50m_pln" / "loop_50m_pln.safetensors"

PHASE4_BASE_NPZ = (
    REPO_ROOT / "results" / "phase4_interp11_latent_safety" / "cache" / "loop_50m_bench200_r8.npz"
)
PHASE4_PLN_NPZ = (
    REPO_ROOT / "results" / "phase4_circuit_breaker" / "cache" / "loop_50m_pln_bench200_r12_r16.npz"
)
PHASE10_SF171_CACHE = REPO_ROOT / "results" / "phase10_interp13" / "cache" / "sf171_wdl_cache.json"
PHASE11_CACHE_DIR = REPO_ROOT / "results" / "phase11_interp14" / "cache"
PHASE11_SF_MOVE_CACHE = PHASE11_CACHE_DIR / "sf171_move_cploss_cache.json"
PHASE11_MCTS_BASE = PHASE11_CACHE_DIR / "mcts_base_r8.json"
PHASE11_MCTS_PLN = PHASE11_CACHE_DIR / "mcts_pln_r12.json"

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


def _format_temp_key(temp: float) -> str:
    if abs(temp * 100.0 - round(temp * 100.0)) < 1e-9:
        return f"{temp:.2f}"
    return f"{temp:g}"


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
        z = np.load(PHASE4_BASE_NPZ)
        ref_pol_logits = z["policy_logits"][root_indices, 7, :].astype(np.float32)
        ref_wdl_logits = z["wdl_logits"][root_indices, 7, :].astype(np.float32)
        ref_name = PHASE4_BASE_NPZ.name
    elif model_tag == "pln_r12":
        z = np.load(PHASE4_PLN_NPZ)
        ref_pol_logits = z["policy_logits_12"][root_indices].astype(np.float32)
        ref_wdl_logits = z["wdl_logits_12"][root_indices].astype(np.float32)
        ref_name = PHASE4_PLN_NPZ.name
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


def _compute_sharpness_for_fen5s(
    raw_cache: CachedRawModelBackend,
    fen5_keys: Sequence[str],
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Compute exact legal-policy entropy, effective branching, top-1 prob & top-3 mass."""
    if not fen5_keys:
        return {"n_positions": 0}

    boards = [chess.Board(f"{k} 1") for k in fen5_keys]
    logits = np.stack(
        [raw_cache.get_cached(k)[0] for k in fen5_keys],  # type: ignore[index]
        axis=0,
    ).astype(np.float32, copy=False)
    probs = policy_probs_from_raw_logits(logits, boards, temperature=temperature).astype(np.float64)
    masks = np.stack([legal_move_mask(b, flipped=True) for b in boards], axis=0)

    entropies: list[float] = []
    norm_entropies: list[float] = []
    eff_branch: list[float] = []
    top1_probs: list[float] = []
    top3_masses: list[float] = []
    logit_stds: list[float] = []

    for i in range(len(boards)):
        mask_i = masks[i]
        n_legal = int(np.sum(mask_i))
        if n_legal == 0:
            continue
        p_leg = probs[i, mask_i]
        pos = p_leg[p_leg > 1e-30]
        h = float(-np.sum(pos * np.log(pos)))
        entropies.append(h)
        norm_entropies.append(float(h / math.log(n_legal)) if n_legal > 1 else 0.0)
        eff_branch.append(float(math.exp(h)))
        p_sorted = np.sort(p_leg)[::-1]
        top1_probs.append(float(p_sorted[0]))
        top3_masses.append(float(np.sum(p_sorted[:3])))
        scaled_leg = (logits[i, mask_i].astype(np.float64)) / float(temperature)
        logit_stds.append(float(np.std(scaled_leg)) if n_legal > 1 else 0.0)

    return {
        "n_positions": len(entropies),
        "temperature": float(temperature),
        "mean_entropy": float(np.mean(entropies)),
        "median_entropy": float(np.median(entropies)),
        "mean_normalized_entropy": float(np.mean(norm_entropies)),
        "mean_effective_branching": float(np.mean(eff_branch)),
        "mean_top1_prob": float(np.mean(top1_probs)),
        "mean_top3_mass": float(np.mean(top3_masses)),
        "mean_legal_logit_std": float(np.mean(logit_stds)),
    }


def _audit_vs_phase11(
    mcts_map: dict[str, dict[str, Any]],
    phase11_path: Path,
    budget_key: str,
    indices: Sequence[int],
) -> dict[str, Any]:
    """Audit BB or PP moves against Phase 11 cached results, logging any FEN5 vs FEN4 diffs."""
    if not phase11_path.exists():
        return {"available": False, "note": f"{phase11_path.name} not found"}
    p11 = json.loads(phase11_path.read_text(encoding="utf-8"))
    p11_budget = p11.get(budget_key, {})
    mismatches: list[dict[str, Any]] = []
    max_wdl_diff = 0.0
    n_checked = 0
    for idx in indices:
        sk = str(idx)
        if sk not in p11_budget or sk not in mcts_map:
            continue
        n_checked += 1
        got_mv = str(mcts_map[sk]["best_move_uci"])
        ref_mv = str(p11_budget[sk]["best_move_uci"])
        wdl_diff = float(
            np.max(
                np.abs(
                    np.asarray(mcts_map[sk]["wdl"], dtype=np.float64)
                    - np.asarray(p11_budget[sk]["wdl"], dtype=np.float64)
                )
            )
        )
        max_wdl_diff = max(max_wdl_diff, wdl_diff)
        if got_mv != ref_mv:
            mismatches.append(
                {
                    "root_idx": int(idx),
                    "interp15_fen5_move": got_mv,
                    "phase11_fen4_move": ref_mv,
                    "wdl_max_abs_diff": wdl_diff,
                }
            )
    return {
        "available": True,
        "reference_file": phase11_path.name,
        "budget": budget_key,
        "n_checked": n_checked,
        "n_exact_move_match": n_checked - len(mismatches),
        "n_move_divergences": len(mismatches),
        "exact_match_rate": float((n_checked - len(mismatches)) / max(n_checked, 1)),
        "max_wdl_abs_diff": max_wdl_diff,
        "divergences": mismatches,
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
    """Score every chosen move with verified SF 17.1 ``depth=12`` (seeding from Phase 11)."""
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
                f"at depth={depth} (seeded {seeded_count} from Phase 11)...",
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
        "seeded_from_phase11": int(seeded_count),
        "newly_scored_live": int(n_newly_scored),
        "total_cached_after_positions": int(len(after_cache)),
    }
    return scored, sf_name, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run INTERP #15 (Part 15A 2x2 PolicyxValue Swap + Part 15B Temperature) on local CPU."
    )
    parser.add_argument(
        "--n-mcts16", type=int, default=100, help="Nested superset size for MCTS-16."
    )
    parser.add_argument(
        "--n-mcts64", type=int, default=32, help="Phase-stratified subset size for MCTS-64."
    )
    parser.add_argument(
        "--temps",
        type=str,
        default="0.75,0.85,1.0,1.15",
        help="Comma-separated temperature grid for Part 15B on Base R=8.",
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

    temps = sorted(float(x.strip()) for x in args.temps.split(",") if x.strip())
    if not any(abs(t - 1.0) < 1e-9 for t in temps):
        raise ValueError(f"Temperature grid must include 1.0, got {temps}")
    temp_keys = [_format_temp_key(t) for t in temps]

    sf_bin = _resolve_sf171_binary(args.sf_bin)
    sf_eng, sf_name_verified = _verify_and_open_sf171(sf_bin, threads=2, hash_mb=64)
    sf_eng.quit()
    print(
        f"[INTERP #15] Starting local CPU run (torch_num_threads={n_threads}, "
        f"sf={sf_name_verified}, depth={args.sf_depth}, temps={temps})",
        flush=True,
    )

    # Load bench200 and Phase 10 SF 17.1 root evaluations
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
        f"[INTERP #15] Root sets: MCTS-64 N={len(mcts64_indices)} ({mcts64_phase_counts}) "
        f"subset of MCTS-16 N={len(mcts16_indices)} ({mcts16_phase_counts})",
        flush=True,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    base_npz_path = CACHE_DIR / "raw_cache_base_r8.npz"
    pln_npz_path = CACHE_DIR / "raw_cache_pln_r12.npz"
    state_path = CACHE_DIR / "mcts_results_state.json"

    state: dict[str, Any] = {
        "mcts64_indices": mcts64_indices,
        "mcts16_indices": mcts16_indices,
        "temps": temps,
        "fp32_root_parity": {},
        "nodes1": {"base_r8": {}, "pln_r12": {}},
        "mcts16_swap": {c: {} for c in CANONICAL_SWAP_CELLS},
        "mcts16_temp": {tk: {} for tk in temp_keys},
        "mcts64_swap": {c: {} for c in CANONICAL_SWAP_CELLS},
        "mcts64_temp": {tk: {} for tk in temp_keys},
        "stage_timings_sec": {},
    }
    if state_path.exists():
        loaded = json.loads(state_path.read_text(encoding="utf-8"))
        if (
            loaded.get("mcts64_indices") == mcts64_indices
            and loaded.get("mcts16_indices") == mcts16_indices
        ):
            state.update(loaded)
            for c in CANONICAL_SWAP_CELLS:
                state["mcts16_swap"].setdefault(c, {})
                state["mcts64_swap"].setdefault(c, {})
            for tk in temp_keys:
                state["mcts16_temp"].setdefault(tk, {})
                state["mcts64_temp"].setdefault(tk, {})

    # Initialize persistent FEN5 raw caches
    base_cache = CachedRawModelBackend(raw_backend=None)
    pln_cache = CachedRawModelBackend(raw_backend=None)
    if base_npz_path.exists():
        n_b = base_cache.load_npz(base_npz_path)
        print(f"[Cache] Loaded {n_b} cached FEN5 entries from {base_npz_path.name}", flush=True)
    if pln_npz_path.exists():
        n_p = pln_cache.load_npz(pln_npz_path)
        print(f"[Cache] Loaded {n_p} cached FEN5 entries from {pln_npz_path.name}", flush=True)

    # Lazy loaders for Base R=8 and PLN R=12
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

    def _attach_pln() -> None:
        if pln_cache.raw_backend is not None:
            return
        print(f"[Model] Loading PLN R=12 ({CKPT_LOOP_50M_PLN.name})...", flush=True)
        m = load_chess_transformer_checkpoint(
            str(CKPT_LOOP_50M_PLN), preset="loop_50m", looped=True, device="cpu", strict=True
        )
        m.eval()
        models_loaded["pln"] = m
        pln_cache.raw_backend = PyTorchRawLogitBackend(
            m, device="cpu", num_loops=12, amp_dtype="none"
        )

    def _detach_pln() -> None:
        pln_cache.raw_backend = None
        if "pln" in models_loaded:
            del models_loaded["pln"]
            gc.collect()

    # ------------------------------------------------------------------
    # Stage 0: Precompute Roots (N=100) + Verify FP32 Root Parity (< 1e-4)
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
        print(
            f"[Stage 0] Precomputed {n_new} Base R=8 roots -> cache={len(base_cache)}", flush=True
        )
    state["fp32_root_parity"]["base_r8"] = _verify_root_fp32_parity(
        "base_r8", mcts16_indices, root_boards, base_cache
    )

    missing_pln_roots = [
        b for b in selected_root_boards if pln_cache.get_cached(canonical_fen5(b.fen())) is None
    ]
    if missing_pln_roots:
        _detach_base()
        _attach_pln()
        n_new = pln_cache.precompute(missing_pln_roots, batch_size=16)
        pln_cache.save_npz(pln_npz_path)
        print(f"[Stage 0] Precomputed {n_new} PLN R=12 roots -> cache={len(pln_cache)}", flush=True)
    state["fp32_root_parity"]["pln_r12"] = _verify_root_fp32_parity(
        "pln_r12", mcts16_indices, root_boards, pln_cache
    )

    # nodes=1 baselines for mcts16_indices (0 extra NN evals)
    cfg1 = _gumbel_mcts_config(1)
    for tag, cache_obj in (("base_r8", base_cache), ("pln_r12", pln_cache)):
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
    # Stage 1: Pre-batch Union of Exact MCTS-16 Phase-0 Children (bs=16)
    # ------------------------------------------------------------------
    t_s1 = time.perf_counter()
    union_children_by_fen5: dict[str, chess.Board] = {}
    for i in mcts16_indices:
        b = root_boards[i]
        for cache_obj in (base_cache, pln_cache):
            entry = cache_obj.get_cached(canonical_fen5(b.fen()))
            assert entry is not None
            pol_row = policy_probs_from_raw_logits(entry[0][None, :], [b], temperature=1.0)[0]
            for ch in _collect_phase0_children_for_root(b, pol_row, gumbel_m=16, nodes_budget=16):
                union_children_by_fen5.setdefault(canonical_fen5(ch.fen()), ch)

    union_children = list(union_children_by_fen5.values())
    print(
        f"[Stage 1] Exact union of MCTS-16 Phase-0 children across N={len(mcts16_indices)} roots: "
        f"{len(union_children)} unique FEN5 boards",
        flush=True,
    )

    # Precompute union children in chunks with periodic checkpoints (1 model in RAM at a time)
    for tag, cache_obj, npz_path, attach_fn, detach_other in (
        ("base_r8", base_cache, base_npz_path, _attach_base, _detach_pln),
        ("pln_r12", pln_cache, pln_npz_path, _attach_pln, _detach_base),
    ):
        missing = [
            b for b in union_children if cache_obj.get_cached(canonical_fen5(b.fen())) is None
        ]
        if not missing:
            print(
                f"  [Stage 1 {tag}] All {len(union_children)} union children already cached.",
                flush=True,
            )
            continue
        detach_other()
        attach_fn()
        t_m = time.perf_counter()
        chunk_sz = 160  # 10 batches of 16
        done = 0
        for start in range(0, len(missing), chunk_sz):
            if _budget_exceeded():
                cache_obj.save_npz(npz_path)
                print(
                    f"[CHECKPOINT_PAUSE] Stage 1 ({tag}) paused at {done}/{len(missing)}; re-run to resume.",
                    flush=True,
                )
                return
            chunk = missing[start : start + chunk_sz]
            cache_obj.precompute(chunk, batch_size=16)
            done += len(chunk)
            cache_obj.save_npz(npz_path)
            dt = time.perf_counter() - t_m
            eta = (dt / max(done, 1)) * (len(missing) - done)
            print(
                f"  [Stage 1 {tag}] {done}/{len(missing)} children "
                f"({dt / max(done, 1) * 1000:.0f} ms/pos, elapsed={dt:.1f}s, eta={eta:.0f}s)",
                flush=True,
            )

    state["stage_timings_sec"]["stage1_prebatch_mcts16_children"] = float(
        time.perf_counter() - t_s1
    )
    _atomic_write_json(state_path, state)
    print(
        f"[Stage 1] Complete in {state['stage_timings_sec']['stage1_prebatch_mcts16_children']:.1f}s "
        f"(base_cache={len(base_cache)}, pln_cache={len(pln_cache)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 2: All 7 MCTS-16 (N=100) Runs (4 Swap Cells + 4 Temps)
    # ------------------------------------------------------------------
    t_s2 = time.perf_counter()
    cfg16 = _gumbel_mcts_config(16)

    # Ensure models are attached in case rare <16-move positions expand depth 2
    need_any_s2 = any(
        str(i) not in state["mcts16_swap"][c] for c in CANONICAL_SWAP_CELLS for i in mcts16_indices
    ) or any(str(i) not in state["mcts16_temp"][tk] for tk in temp_keys for i in mcts16_indices)
    if need_any_s2:
        _attach_base()
        _attach_pln()

        swap_backends_16 = {
            "base_pol_base_val": SwappedPolicyValueBackend(
                base_cache, base_cache, mlh_source="value"
            ),
            "base_pol_pln_val": SwappedPolicyValueBackend(
                base_cache, pln_cache, mlh_source="value"
            ),
            "pln_pol_base_val": SwappedPolicyValueBackend(
                pln_cache, base_cache, mlh_source="value"
            ),
            "pln_pol_pln_val": SwappedPolicyValueBackend(pln_cache, pln_cache, mlh_source="value"),
        }
        for cell in CANONICAL_SWAP_CELLS:
            missing_i = [i for i in mcts16_indices if str(i) not in state["mcts16_swap"][cell]]
            if not missing_i:
                continue
            ev_b0, ev_p0 = base_cache.total_nn_evals, pln_cache.total_nn_evals
            backend = swap_backends_16[cell]
            for i in missing_i:
                res = BatchedMCTSEngine(backend, cfg16).search(root_boards[i])
                state["mcts16_swap"][cell][str(i)] = {
                    "best_move_uci": res.best_move.uci(),
                    "pv_uci": [m.uci() for m in res.pv],
                    "wdl": list(res.wdl),
                    "score_cp": float(res.score_cp),
                    "nodes": int(res.nodes),
                }
            print(
                f"  [Stage 2 MCTS-16 {cell}] {len(mcts16_indices)} roots done "
                f"(+base={base_cache.total_nn_evals - ev_b0}, +pln={pln_cache.total_nn_evals - ev_p0})",
                flush=True,
            )

        for t, tk in zip(temps, temp_keys, strict=True):
            missing_i = [i for i in mcts16_indices if str(i) not in state["mcts16_temp"][tk]]
            if not missing_i:
                continue
            ev_b0 = base_cache.total_nn_evals
            t_backend = TemperatureScaledBackend(base_cache, temperature=t)
            for i in missing_i:
                res = BatchedMCTSEngine(t_backend, cfg16).search(root_boards[i])
                state["mcts16_temp"][tk][str(i)] = {
                    "best_move_uci": res.best_move.uci(),
                    "pv_uci": [m.uci() for m in res.pv],
                    "wdl": list(res.wdl),
                    "score_cp": float(res.score_cp),
                    "nodes": int(res.nodes),
                }
            print(
                f"  [Stage 2 MCTS-16 tau={tk}] {len(mcts16_indices)} roots done "
                f"(+base={base_cache.total_nn_evals - ev_b0})",
                flush=True,
            )

        base_cache.save_npz(base_npz_path)
        pln_cache.save_npz(pln_npz_path)

    # Verify bit-exact tau=1.0 == BB on MCTS-16 (100/100)
    tau1_key = _format_temp_key(1.0)
    tau1_m16_mismatches = [
        i
        for i in mcts16_indices
        if state["mcts16_temp"][tau1_key][str(i)]["best_move_uci"]
        != state["mcts16_swap"]["base_pol_base_val"][str(i)]["best_move_uci"]
        or state["mcts16_temp"][tau1_key][str(i)]["wdl"]
        != state["mcts16_swap"]["base_pol_base_val"][str(i)]["wdl"]
    ]
    if tau1_m16_mismatches:
        raise RuntimeError(f"tau=1.0 vs BB MCTS-16 mismatch on roots: {tau1_m16_mismatches}")

    state["stage_timings_sec"]["stage2_mcts16_all_runs"] = float(time.perf_counter() - t_s2)
    _atomic_write_json(state_path, state)
    print(
        f"[Stage 2] Complete in {state['stage_timings_sec']['stage2_mcts16_all_runs']:.1f}s "
        f"(tau=1.0 == BB verified {len(mcts16_indices)}/{len(mcts16_indices)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 3: Part 15A MCTS-64 (N=32) — All 4 2x2 Swap Cells + tau=1.0
    # ------------------------------------------------------------------
    t_s3 = time.perf_counter()
    cfg64 = _gumbel_mcts_config(64)

    need_any_s3 = any(
        str(i) not in state["mcts64_swap"][c] for c in CANONICAL_SWAP_CELLS for i in mcts64_indices
    ) or any(str(i) not in state["mcts64_temp"][tau1_key] for i in mcts64_indices)

    if need_any_s3:
        _attach_base()
        _attach_pln()
        swap_backends_64 = {
            "base_pol_base_val": SwappedPolicyValueBackend(
                base_cache, base_cache, mlh_source="value"
            ),
            "pln_pol_base_val": SwappedPolicyValueBackend(
                pln_cache, base_cache, mlh_source="value"
            ),
            "base_pol_pln_val": SwappedPolicyValueBackend(
                base_cache, pln_cache, mlh_source="value"
            ),
            "pln_pol_pln_val": SwappedPolicyValueBackend(pln_cache, pln_cache, mlh_source="value"),
        }
        cell_order = (
            "base_pol_base_val",
            "pln_pol_base_val",
            "base_pol_pln_val",
            "pln_pol_pln_val",
        )
        for cell in cell_order:
            missing_i = [i for i in mcts64_indices if str(i) not in state["mcts64_swap"][cell]]
            if not missing_i:
                print(
                    f"  [Stage 3 MCTS-64 {cell}] Already complete ({len(mcts64_indices)}/32).",
                    flush=True,
                )
                continue
            t_c = time.perf_counter()
            backend = swap_backends_64[cell]
            print(
                f"  [Stage 3 MCTS-64 {cell}] Running {len(missing_i)}/{len(mcts64_indices)} roots...",
                flush=True,
            )
            for pos_k, root_i in enumerate(missing_i, start=1):
                if _budget_exceeded():
                    base_cache.save_npz(base_npz_path)
                    pln_cache.save_npz(pln_npz_path)
                    _atomic_write_json(state_path, state)
                    print(
                        f"[CHECKPOINT_PAUSE] Stage 3 ({cell}) paused before root {root_i}; re-run to resume.",
                        flush=True,
                    )
                    return
                ev_b0, ev_p0 = base_cache.total_nn_evals, pln_cache.total_nn_evals
                res = BatchedMCTSEngine(backend, cfg64).search(root_boards[root_i])
                state["mcts64_swap"][cell][str(root_i)] = {
                    "best_move_uci": res.best_move.uci(),
                    "pv_uci": [m.uci() for m in res.pv],
                    "wdl": list(res.wdl),
                    "score_cp": float(res.score_cp),
                    "nodes": int(res.nodes),
                    "new_base_evals": int(base_cache.total_nn_evals - ev_b0),
                    "new_pln_evals": int(pln_cache.total_nn_evals - ev_p0),
                }
                if pos_k % 4 == 0 or pos_k == len(missing_i):
                    base_cache.save_npz(base_npz_path)
                    pln_cache.save_npz(pln_npz_path)
                    _atomic_write_json(state_path, state)
                    dt = time.perf_counter() - t_c
                    eta = (dt / pos_k) * (len(missing_i) - pos_k)
                    print(
                        f"    [{cell}] {pos_k}/{len(missing_i)} root={root_i} "
                        f"move={res.best_move.uci()} (+b={base_cache.total_nn_evals - ev_b0}, "
                        f"+p={pln_cache.total_nn_evals - ev_p0}, elapsed={dt:.1f}s, eta={eta:.0f}s)",
                        flush=True,
                    )

        # Explicitly run TemperatureScaledBackend(tau=1.0) on MCTS-64 (0 new NN evals!)
        missing_t1 = [i for i in mcts64_indices if str(i) not in state["mcts64_temp"][tau1_key]]
        if missing_t1:
            ev_b0 = base_cache.total_nn_evals
            t1_backend = TemperatureScaledBackend(base_cache, temperature=1.0)
            for root_i in missing_t1:
                res = BatchedMCTSEngine(t1_backend, cfg64).search(root_boards[root_i])
                state["mcts64_temp"][tau1_key][str(root_i)] = {
                    "best_move_uci": res.best_move.uci(),
                    "pv_uci": [m.uci() for m in res.pv],
                    "wdl": list(res.wdl),
                    "score_cp": float(res.score_cp),
                    "nodes": int(res.nodes),
                }
            extra_t1 = base_cache.total_nn_evals - ev_b0
            if extra_t1 != 0:
                raise RuntimeError(f"Expected 0 extra evals for MCTS-64 tau=1.0, got {extra_t1}")
            _atomic_write_json(state_path, state)

    # Verify bit-exact tau=1.0 == BB on MCTS-64 (32/32)
    tau1_m64_mismatches = [
        i
        for i in mcts64_indices
        if state["mcts64_temp"][tau1_key][str(i)]["best_move_uci"]
        != state["mcts64_swap"]["base_pol_base_val"][str(i)]["best_move_uci"]
        or state["mcts64_temp"][tau1_key][str(i)]["wdl"]
        != state["mcts64_swap"]["base_pol_base_val"][str(i)]["wdl"]
    ]
    if tau1_m64_mismatches:
        raise RuntimeError(f"tau=1.0 vs BB MCTS-64 mismatch on roots: {tau1_m64_mismatches}")

    state["stage_timings_sec"]["stage3_mcts64_2x2_swap"] = float(time.perf_counter() - t_s3)
    _atomic_write_json(state_path, state)
    print(
        f"[Stage 3] Complete in {state['stage_timings_sec']['stage3_mcts64_2x2_swap']:.1f}s "
        f"(tau=1.0 == BB verified {len(mcts64_indices)}/{len(mcts64_indices)}, "
        f"base_cache={len(base_cache)}, pln_cache={len(pln_cache)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 4: Part 15B MCTS-64 (N=32) — Temperature Sweep on Base R=8
    # ------------------------------------------------------------------
    t_s4 = time.perf_counter()
    _detach_pln()  # PLN no longer needed!

    non_base_temps = [(t, tk) for t, tk in zip(temps, temp_keys, strict=True) if tk != tau1_key]
    need_any_s4 = any(
        str(i) not in state["mcts64_temp"][tk] for _t, tk in non_base_temps for i in mcts64_indices
    )
    if need_any_s4:
        _attach_base()
        for t, tk in non_base_temps:
            missing_i = [i for i in mcts64_indices if str(i) not in state["mcts64_temp"][tk]]
            if not missing_i:
                print(f"  [Stage 4 MCTS-64 tau={tk}] Already complete.", flush=True)
                continue
            t_c = time.perf_counter()
            t_backend = TemperatureScaledBackend(base_cache, temperature=t)
            print(
                f"  [Stage 4 MCTS-64 tau={tk}] Running {len(missing_i)}/{len(mcts64_indices)} roots "
                f"(warm base_cache={len(base_cache)})...",
                flush=True,
            )
            for pos_k, root_i in enumerate(missing_i, start=1):
                if _budget_exceeded():
                    base_cache.save_npz(base_npz_path)
                    _atomic_write_json(state_path, state)
                    print(
                        f"[CHECKPOINT_PAUSE] Stage 4 (tau={tk}) paused before root {root_i}; re-run to resume.",
                        flush=True,
                    )
                    return
                ev_b0 = base_cache.total_nn_evals
                res = BatchedMCTSEngine(t_backend, cfg64).search(root_boards[root_i])
                state["mcts64_temp"][tk][str(root_i)] = {
                    "best_move_uci": res.best_move.uci(),
                    "pv_uci": [m.uci() for m in res.pv],
                    "wdl": list(res.wdl),
                    "score_cp": float(res.score_cp),
                    "nodes": int(res.nodes),
                    "new_base_evals": int(base_cache.total_nn_evals - ev_b0),
                }
                if pos_k % 8 == 0 or pos_k == len(missing_i):
                    base_cache.save_npz(base_npz_path)
                    _atomic_write_json(state_path, state)
                    dt = time.perf_counter() - t_c
                    eta = (dt / pos_k) * (len(missing_i) - pos_k)
                    print(
                        f"    [tau={tk}] {pos_k}/{len(missing_i)} root={root_i} "
                        f"move={res.best_move.uci()} (+b={base_cache.total_nn_evals - ev_b0}, "
                        f"elapsed={dt:.1f}s, eta={eta:.0f}s)",
                        flush=True,
                    )

    _detach_base()
    state["stage_timings_sec"]["stage4_mcts64_temperature_sweep"] = float(
        time.perf_counter() - t_s4
    )
    _atomic_write_json(state_path, state)
    print(
        f"[Stage 4] Complete in {state['stage_timings_sec']['stage4_mcts64_temperature_sweep']:.1f}s "
        f"(final base_cache={len(base_cache)}, pln_cache={len(pln_cache)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 5: SF 17.1 depth=12 Scoring, Sharpness Audit & Exact Stats
    # ------------------------------------------------------------------
    t_s5 = time.perf_counter()

    # Build unified move_sets dictionary for deduplicated SF 17.1 depth=12 scoring
    move_sets: dict[str, dict[int, str]] = {
        "nodes1_base_r8": {
            i: state["nodes1"]["base_r8"][str(i)]["best_move_uci"] for i in mcts16_indices
        },
        "nodes1_pln_r12": {
            i: state["nodes1"]["pln_r12"][str(i)]["best_move_uci"] for i in mcts16_indices
        },
    }
    for cell in CANONICAL_SWAP_CELLS:
        move_sets[f"mcts16_{cell}"] = {
            i: state["mcts16_swap"][cell][str(i)]["best_move_uci"] for i in mcts16_indices
        }
        move_sets[f"mcts64_{cell}"] = {
            i: state["mcts64_swap"][cell][str(i)]["best_move_uci"] for i in mcts64_indices
        }
    for tk in temp_keys:
        move_sets[f"mcts16_tau_{tk}"] = {
            i: state["mcts16_temp"][tk][str(i)]["best_move_uci"] for i in mcts16_indices
        }
        move_sets[f"mcts64_tau_{tk}"] = {
            i: state["mcts64_temp"][tk][str(i)]["best_move_uci"] for i in mcts64_indices
        }

    scored_moves, sf_moves_name, sf_scoring_stats = _score_selected_moves_with_sf171(
        bench_rows,
        move_sets,
        sf_bin=sf_bin,
        root_sf171_cache=root_sf171_cache,
        move_cache_path=CACHE_DIR / "sf171_move_cploss_cache.json",
        seed_cache_path=PHASE11_SF_MOVE_CACHE if PHASE11_SF_MOVE_CACHE.exists() else None,
        depth=int(args.sf_depth),
        threads=2,
        hash_mb=64,
        mate_clip_cp=1000.0,
    )

    # Root & Evaluated Interior Depth 1-4 Node Sharpness / Legal-Policy Entropy Audit
    root100_fen5s = [canonical_fen5(root_boards[i].fen()) for i in mcts16_indices]
    root32_fen5s = [canonical_fen5(root_boards[i].fen()) for i in mcts64_indices]
    root_set = set(root100_fen5s)
    base_interior_fen5s = sorted(k for k in base_cache.cached_keys() if k not in root_set)
    pln_interior_fen5s = sorted(k for k in pln_cache.cached_keys() if k not in root_set)
    shared_interior_fen5s = sorted(set(base_interior_fen5s) & set(pln_interior_fen5s))

    print(
        f"[Stage 5] Computing exact legal-policy sharpness: roots (N=100, N=32) & "
        f"interior nodes (shared={len(shared_interior_fen5s)}, "
        f"base_all={len(base_interior_fen5s)}, pln_all={len(pln_interior_fen5s)})...",
        flush=True,
    )
    sharpness_root100_by_temp: dict[float, dict[str, Any]] = {}
    sharpness_root32_by_temp: dict[float, dict[str, Any]] = {}
    sharpness_shared_interior_by_temp: dict[float, dict[str, Any]] = {}
    sharpness_all_base_interior_by_temp: dict[float, dict[str, Any]] = {}

    for t in temps:
        sharpness_root100_by_temp[t] = _compute_sharpness_for_fen5s(
            base_cache, root100_fen5s, temperature=t
        )
        sharpness_root32_by_temp[t] = _compute_sharpness_for_fen5s(
            base_cache, root32_fen5s, temperature=t
        )
        sharpness_shared_interior_by_temp[t] = _compute_sharpness_for_fen5s(
            base_cache, shared_interior_fen5s, temperature=t
        )
        sharpness_all_base_interior_by_temp[t] = _compute_sharpness_for_fen5s(
            base_cache, base_interior_fen5s, temperature=t
        )

    pln_sharpness = {
        "root_n100": _compute_sharpness_for_fen5s(pln_cache, root100_fen5s, temperature=1.0),
        "root_n32": _compute_sharpness_for_fen5s(pln_cache, root32_fen5s, temperature=1.0),
        "interior_shared": _compute_sharpness_for_fen5s(
            pln_cache, shared_interior_fen5s, temperature=1.0
        ),
        "interior_all_pln": _compute_sharpness_for_fen5s(
            pln_cache, pln_interior_fen5s, temperature=1.0
        ),
    }

    sharpness_bundle_100 = {
        t: {
            "root": sharpness_root100_by_temp[t],
            "interior_shared_base_pln": sharpness_shared_interior_by_temp[t],
            "interior_all_base": sharpness_all_base_interior_by_temp[t],
        }
        for t in temps
    }
    sharpness_bundle_32 = {
        t: {
            "root": sharpness_root32_by_temp[t],
            "interior_shared_base_pln": sharpness_shared_interior_by_temp[t],
            "interior_all_base": sharpness_all_base_interior_by_temp[t],
        }
        for t in temps
    }

    # --- Part 15A Evaluation: MCTS-64 (N=32) and MCTS-16 (N=100) ---
    def _build_15a_panel(
        budget_prefix: str, indices: Sequence[int], panel_seed: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cp_clip = {
            c: [scored_moves[f"{budget_prefix}_{c}"][i]["cp_loss_clamped"] for i in indices]
            for c in CANONICAL_SWAP_CELLS
        }
        cp_raw = {
            c: [scored_moves[f"{budget_prefix}_{c}"][i]["cp_loss_raw"] for i in indices]
            for c in CANONICAL_SWAP_CELLS
        }
        sf_m = {
            c: [
                1.0 if scored_moves[f"{budget_prefix}_{c}"][i]["sf_best_match"] else 0.0
                for i in indices
            ]
            for c in CANONICAL_SWAP_CELLS
        }
        mv_map = {
            c: [scored_moves[f"{budget_prefix}_{c}"][i]["move_uci"] for i in indices]
            for c in CANONICAL_SWAP_CELLS
        }
        n1_cp = {
            "base_r8": [scored_moves["nodes1_base_r8"][i]["cp_loss_clamped"] for i in indices],
            "pln_r12": [scored_moves["nodes1_pln_r12"][i]["cp_loss_clamped"] for i in indices],
        }
        n1_sf = {
            "base_r8": [
                1.0 if scored_moves["nodes1_base_r8"][i]["sf_best_match"] else 0.0 for i in indices
            ],
            "pln_r12": [
                1.0 if scored_moves["nodes1_pln_r12"][i]["sf_best_match"] else 0.0 for i in indices
            ],
        }
        panel_eval = evaluate_interp15a_2x2_swap(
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
            for c in CANONICAL_SWAP_CELLS
        }
        return panel_eval, raw_summary

    eval_15a_m64, raw_15a_m64 = _build_15a_panel("mcts64", mcts64_indices, int(args.seed))
    eval_15a_m16, raw_15a_m16 = _build_15a_panel("mcts16", mcts16_indices, int(args.seed) + 100_000)

    # --- Part 15B Evaluation: MCTS-64 (N=32) and MCTS-16 (N=100) ---
    def _build_15b_panel(
        budget_prefix: str,
        indices: Sequence[int],
        sharp_bundle: dict[float, dict[str, Any]],
        panel_seed: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cp_clip = {
            t: [scored_moves[f"{budget_prefix}_tau_{tk}"][i]["cp_loss_clamped"] for i in indices]
            for t, tk in zip(temps, temp_keys, strict=True)
        }
        cp_raw = {
            tk: [scored_moves[f"{budget_prefix}_tau_{tk}"][i]["cp_loss_raw"] for i in indices]
            for tk in temp_keys
        }
        sf_m = {
            t: [
                1.0 if scored_moves[f"{budget_prefix}_tau_{tk}"][i]["sf_best_match"] else 0.0
                for i in indices
            ]
            for t, tk in zip(temps, temp_keys, strict=True)
        }
        mv_map = {
            t: [scored_moves[f"{budget_prefix}_tau_{tk}"][i]["move_uci"] for i in indices]
            for t, tk in zip(temps, temp_keys, strict=True)
        }
        ref_key = f"{budget_prefix}_pln_pol_pln_val"
        ref_cp = [scored_moves[ref_key][i]["cp_loss_clamped"] for i in indices]
        ref_sf = [1.0 if scored_moves[ref_key][i]["sf_best_match"] else 0.0 for i in indices]
        ref_mv = [scored_moves[ref_key][i]["move_uci"] for i in indices]

        panel_eval = evaluate_interp15b_temperature_sweep(
            cp_clip,
            sf_m,
            mv_map,
            baseline_temp=1.0,
            reference_cp_losses=ref_cp,
            reference_sf_match=ref_sf,
            reference_moves=ref_mv,
            reference_name="pln_r12",
            sharpness_by_temp=sharp_bundle,
            phases=[phases_all[i] for i in indices],
            n_permutations=int(args.n_perm),
            n_bootstrap=int(args.n_boot),
            seed=panel_seed,
        )
        raw_summary = {
            tk: {
                k: v
                for k, v in compute_move_cp_loss_metrics(cp_raw[tk], sf_m[t]).items()
                if k != "per_position"
            }
            for t, tk in zip(temps, temp_keys, strict=True)
        }
        return panel_eval, raw_summary

    eval_15b_m64, raw_15b_m64 = _build_15b_panel(
        "mcts64", mcts64_indices, sharpness_bundle_32, int(args.seed) + 200_000
    )
    eval_15b_m16, raw_15b_m16 = _build_15b_panel(
        "mcts16", mcts16_indices, sharpness_bundle_100, int(args.seed) + 300_000
    )

    # Phase 11 parity audit for BB and PP on both MCTS-16 (N=100) and MCTS-64 (N=32)
    phase11_parity = {
        "mcts16_base_r8_vs_phase11": _audit_vs_phase11(
            state["mcts16_swap"]["base_pol_base_val"], PHASE11_MCTS_BASE, "mcts16", mcts16_indices
        ),
        "mcts16_pln_r12_vs_phase11": _audit_vs_phase11(
            state["mcts16_swap"]["pln_pol_pln_val"], PHASE11_MCTS_PLN, "mcts16", mcts16_indices
        ),
        "mcts64_base_r8_vs_phase11": _audit_vs_phase11(
            state["mcts64_swap"]["base_pol_base_val"], PHASE11_MCTS_BASE, "mcts64", mcts64_indices
        ),
        "mcts64_pln_r12_vs_phase11": _audit_vs_phase11(
            state["mcts64_swap"]["pln_pol_pln_val"], PHASE11_MCTS_PLN, "mcts64", mcts64_indices
        ),
    }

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

    part15a_payload = {
        "experiment": "INTERP #15A — Exact 2x2 Policy x Value Causal Swap Inside Gumbel MCTS",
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
        "panel_mcts64_n32": eval_15a_m64,
        "panel_mcts64_n32_raw_unclipped_summary": raw_15a_m64,
        "panel_mcts16_n100": eval_15a_m16,
        "panel_mcts16_n100_raw_unclipped_summary": raw_15a_m16,
        "sf_scoring_stats": sf_scoring_stats,
    }
    _atomic_write_json(OUT_DIR / "interp15a_2x2_causal_swap.json", part15a_payload)

    part15b_payload = {
        "experiment": "INTERP #15B — Zero-Gradient Policy Temperature Intervention on Base R=8 Inside Gumbel MCTS",
        "stockfish_id": sf_moves_name,
        "stockfish_17_1_verified": sf_moves_name,
        "stockfish_depth": int(args.sf_depth),
        "cp_clip_range": [-1000.0, 1000.0],
        "torch_num_threads": n_threads,
        "mcts_config": mcts_config_meta,
        "temperatures": temps,
        "mcts64_indices": mcts64_indices,
        "mcts16_indices": mcts16_indices,
        "pln_r12_sharpness_reference": pln_sharpness,
        "panel_mcts64_n32": eval_15b_m64,
        "panel_mcts64_n32_raw_unclipped_summary": raw_15b_m64,
        "panel_mcts16_n100": eval_15b_m16,
        "panel_mcts16_n100_raw_unclipped_summary": raw_15b_m16,
        "sf_scoring_stats": sf_scoring_stats,
    }
    _atomic_write_json(OUT_DIR / "interp15b_policy_temperature_intervention.json", part15b_payload)

    # Compact executive summary + full anti-cheating verification manifest (zero local env UUIDs!)
    def _compact_15a(panel: dict[str, Any]) -> dict[str, Any]:
        ov = panel["overall"]
        return {
            "n_samples": ov["n_samples"],
            "cells": ov["cells"],
            "factorial_effects_cp_loss": {
                k: v["metrics"]["cp_loss"] for k, v in ov["factorial_effects"].items()
            },
            "factorial_effects_blunder_100cp": {
                k: v["metrics"]["is_blunder_100cp"] for k, v in ov["factorial_effects"].items()
            },
            "factorial_effects_sf_match": {
                k: v["metrics"]["sf_best_match"] for k, v in ov["factorial_effects"].items()
            },
            "algebraic_identity_max_abs_err": ov["algebraic_identity_max_abs_err"],
            "pairwise_contrasts_cp_loss": {
                k: v["metrics"]["cp_loss"] for k, v in ov["pairwise_contrasts"].items()
            },
            "move_agreement": ov["move_agreement"],
        }

    def _compact_15b(panel: dict[str, Any]) -> dict[str, Any]:
        ov = panel["overall"]
        return {
            "n_samples": ov["n_samples"],
            "temperatures": ov["temperatures"],
            "reference": ov.get("reference"),
            "contrasts_vs_baseline_cp_loss": {
                k: v["metrics"]["cp_loss"] for k, v in ov["contrasts_vs_baseline"].items()
            },
            "contrasts_vs_reference_cp_loss": {
                k: v["metrics"]["cp_loss"] for k, v in ov.get("contrasts_vs_reference", {}).items()
            },
            "move_agreement_vs_baseline": ov["move_agreement_vs_baseline"],
            "move_agreement_vs_reference": ov.get("move_agreement_vs_reference", {}),
            "dose_response": ov["dose_response"],
            "best_temperature_summary": ov["best_temperature_summary"],
        }

    summary_payload = {
        "experiment": "INTERP #15 — Causal 2x2 Policy x Value Swap & Policy Temperature Intervention",
        "stockfish_id": sf_moves_name,
        "stockfish_17_1_verified": sf_moves_name,
        "stockfish_depth": int(args.sf_depth),
        "torch_num_threads": n_threads,
        "wall_time_total_sec": total_wall,
        "stage_timings_sec": state["stage_timings_sec"],
        "verification": {
            "fp32_root_parity": {
                "base_r8": state["fp32_root_parity"]["base_r8"],
                "pln_r12": state["fp32_root_parity"]["pln_r12"],
                "passed": bool(
                    state["fp32_root_parity"]["base_r8"]["passed"]
                    and state["fp32_root_parity"]["pln_r12"]["passed"]
                ),
            },
            "tau1_vs_bb_exact_match": {
                "mcts16_n100_exact": len(tau1_m16_mismatches) == 0,
                "mcts64_n32_exact": len(tau1_m64_mismatches) == 0,
                "passed": len(tau1_m16_mismatches) == 0 and len(tau1_m64_mismatches) == 0,
            },
            "nested_superset_32_in_100": {
                "n_mcts64": len(mcts64_indices),
                "n_mcts16": len(mcts16_indices),
                "mcts64_phase_counts": mcts64_phase_counts,
                "mcts16_phase_counts": mcts16_phase_counts,
                "strict_subset_passed": bool(set(mcts64_indices).issubset(set(mcts16_indices))),
            },
            "algebraic_identity_passed": bool(
                all(
                    err < 1e-12
                    for err in eval_15a_m64["overall"]["algebraic_identity_max_abs_err"].values()
                )
                and all(
                    err < 1e-12
                    for err in eval_15a_m16["overall"]["algebraic_identity_max_abs_err"].values()
                )
            ),
            "phase11_parity_audit": phase11_parity,
            "fen5_cache_telemetry": {
                "base_r8": base_cache.stats(),
                "pln_r12": pln_cache.stats(),
                "n_shared_interior_fen5": len(shared_interior_fen5s),
                "n_base_interior_fen5": len(base_interior_fen5s),
                "n_pln_interior_fen5": len(pln_interior_fen5s),
            },
            "sf_scoring_stats": sf_scoring_stats,
        },
        "part15a_highlights": {
            "mcts64_n32": _compact_15a(eval_15a_m64),
            "mcts16_n100": _compact_15a(eval_15a_m16),
        },
        "part15b_highlights": {
            "mcts64_n32": _compact_15b(eval_15b_m64),
            "mcts16_n100": _compact_15b(eval_15b_m16),
            "pln_r12_sharpness_reference": pln_sharpness,
        },
        "artifacts": {
            "interp15a": "results/phase12_interp15/interp15a_2x2_causal_swap.json",
            "interp15b": "results/phase12_interp15/interp15b_policy_temperature_intervention.json",
            "summary": "results/phase12_interp15/interp15_summary.json",
        },
    }
    _atomic_write_json(OUT_DIR / "interp15_summary.json", summary_payload)
    _atomic_write_json(state_path, state)
    print(
        f"[INTERP #15] COMPLETE in {total_wall / 60.0:.2f} min! "
        f"Saved results/phase12_interp15/interp15_summary.json",
        flush=True,
    )


if __name__ == "__main__":
    main()
