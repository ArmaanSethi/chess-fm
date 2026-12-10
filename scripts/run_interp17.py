#!/usr/bin/env python3
"""INTERP #17 Local CPU Runner: Causal Module-Level Weight Surgery & Linear Weight Soups.

Executes Phase 14 Milestone M2 (INTERP #17) on local 2-vCPU CPU (``$0.00`` spend,
``OMP/MKL/OPENBLAS_NUM_THREADS=2``, ``torch.set_num_threads(2)``, genuine FP32)
across all 12 canonical iso-FLOP ``R=8`` models (2 references, 7 surgical grafts,
and 3 linear weight soups ``theta(lam) = (1 - lam) * Base + lam * PLN``):

- **Part 17A — Weight-Diff & Spectral Forensics (``Base <-> PLN``):**
  100% exact 5-group disjoint partition (``162`` tensors, ``40,821,387`` params,
  ``0`` leftovers, ``0`` overlaps) + 18 fine-grained submodules (Frobenius drift,
  relative drift, cosine similarity, top-5 singular values, Roy-Vetterli effective
  rank, and stable rank).
- **Part 17C-4 — Latent Trajectory Geometry (``bench200 N=200``):**
  Per-step velocity ``||h_t - h_{t-1}||_2`` (``t=1..8``), WSP contraction ratios,
  ``norm_growth_ratio``, exact centered Gram-matrix Linear CKA, cosine alignment,
  and relative L2 distance vs ``base_r8``.
- **Part 17C-1 — ``bench200`` ``nodes=1`` (``N=200`` paired roots, SF 17.1 ``depth=12``):**
  Mean SF CP loss, ``>=100 cp`` blunders, SF top-1 match, WDL Brier (3-class &
  expected score), ECE, Spearman ``r``, policy entropy, paired permutation + 2K
  bootstrap CI + Holm-Bonferroni vs ``base_r8`` and vs ``pln_r8``.
- **Part 17C-2 — Disjoint Lichess Tactics (``N=500``, ``puzzles_1k[:500]``, ``0/307`` overlap):**
  Exact full multi-ply solve accuracy & ply-1 accuracy, Wilson 95% CI, exact
  McNemar ``p_two``, paired permutation ``p_two``, and Holm-Bonferroni vs
  ``base_r8`` and vs ``pln_r8``.
- **Part 17C-3 — Paired Gumbel ``MCTS-64`` (``N=32``, exact Phase 12/13 indices & config):**
  Mean SF CP loss, ``>=100 cp`` blunders, SF top-1 match, exact paired permutation
  ``p_one``/``p_two``, 2K bootstrap CI, Holm-Bonferroni vs ``base_r8`` and ``pln_r8``,
  single-module localization, weight soups vs Phase 13 logit ``Blend50`` (``8.71875 cp``),
  and Pareto dominance analysis.

Uses exact FP32 trunk sharing (``< 1e-6`` verified at runtime) across the ``base``
trunk family (5 models) and ``base_pre_pln_core`` trunk family (2 models), with
atomic per-variant checkpointing and strict privacy sanitization (zero local paths
or environment UUIDs in output JSONs).
"""

from __future__ import annotations

import argparse
import gc
import json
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
from safetensors.torch import load_file

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.move_vocab import (
    IDX_TO_MOVE,
    MOVE_TO_IDX,
    flip_move_uci,
    legal_move_mask,
)
from chessfm.engine.mcts import BatchedMCTSEngine, MCTSConfig
from chessfm.engine.uci import load_chess_transformer_checkpoint
from chessfm.eval.puzzles import load_puzzles_csv
from chessfm.interp.interp14 import canonical_fen4, select_phase_stratified_indices
from chessfm.interp.interp15 import (
    CachedRawModelBackend,
    PyTorchRawLogitBackend,
    policy_probs_from_raw_logits,
)
from chessfm.interp.interp17 import (
    CANONICAL_INTERP17_VARIANTS,
    INTERP17_VARIANT_SPECS,
    CachedTrunkBackend,
    TrunkSharedReadoutBackend,
    build_interp17_variant_state_dict,
    compute_latent_geometry_from_deltas,
    compute_latent_geometry_metrics,
    compute_weight_diff_forensics,
    evaluate_interp17_mcts64_causal,
    evaluate_interp17_nodes1,
    evaluate_interp17_puzzles,
    validate_and_partition_state_dicts,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import (
    CanonicalPuzzlePlies,
    build_canonical_puzzle_plies,
    score_puzzle_predictions_exact,
)

# ---------------------------------------------------------------------------
# Repo-Relative Paths & Constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase14_interp17"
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

PUZZLES_CSV = REPO_ROOT / "results" / "phase3_loop1m_scaled" / "deepmind_puzzles.csv"
PUZZLE_OVERLAP_JSON = (
    REPO_ROOT
    / "results"
    / "phase2_step1_kaggle"
    / "step1_results"
    / "chesspos64_puzzle_overlap.json"
)
PHASE6_BASE_PUZZLE_H8_NPY = (
    REPO_ROOT / "results" / "phase6_zero_grad_lab" / "cache" / "loop_50m" / "puzzle_r8.npy"
)
PHASE10_PLN_PUZ1K_NPZ = (
    REPO_ROOT / "results" / "phase10_interp13" / "cache" / "puz1k_loop50m_pln_r8_r12.npz"
)
PHASE10_SF171_CACHE = REPO_ROOT / "results" / "phase10_interp13" / "cache" / "sf171_wdl_cache.json"

PHASE13_CACHE_DIR = REPO_ROOT / "results" / "phase13_interp16" / "cache"
PHASE13_RAW_BASE_NPZ = PHASE13_CACHE_DIR / "raw_cache_base_r8.npz"
PHASE13_RAW_PLN8_NPZ = PHASE13_CACHE_DIR / "raw_cache_pln_r8.npz"
PHASE13_MCTS_STATE = PHASE13_CACHE_DIR / "mcts_results_state.json"
PHASE13_SF_MOVE_CACHE = PHASE13_CACHE_DIR / "sf171_move_cploss_cache.json"

PHASE13_BLEND50_MCTS64_CP_LOSS = 8.71875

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


def _gumbel_mcts_config(nodes: int = 64) -> MCTSConfig:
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


def _load_disjoint_puzzles_500() -> tuple[CanonicalPuzzlePlies, dict[str, Any]]:
    all_puzzles = load_puzzles_csv(PUZZLES_CSV)
    ov_raw = json.loads(PUZZLE_OVERLAP_JSON.read_text(encoding="utf-8"))
    overlap_ids = set(ov_raw["overlapping_puzzle_ids"])
    disjoint_pool = [p for p in all_puzzles if p.puzzle_id not in overlap_ids]
    rng = np.random.default_rng(2026)
    chosen_idx = np.sort(rng.choice(len(disjoint_pool), size=1000, replace=False))
    puzzles_500 = [disjoint_pool[int(i)] for i in chosen_idx[:500]]
    n_overlap_checked = sum(1 for p in puzzles_500 if p.puzzle_id in overlap_ids)
    if n_overlap_checked != 0:
        raise RuntimeError(f"Train overlap detected in puzzles_500: {n_overlap_checked}")
    bundle = build_canonical_puzzle_plies(puzzles_500)
    meta = {
        "n_puzzles": int(bundle.num_puzzles),
        "n_player_plies": int(bundle.num_plies),
        "n_train_overlap": int(n_overlap_checked),
        "n_overlap_pool_excluded": int(len(overlap_ids)),
        "first_puzzle_id": str(puzzles_500[0].puzzle_id),
        "last_puzzle_id": str(puzzles_500[-1].puzzle_id),
        "split_definition": "puzzles_1k[:500] from seed=2026 disjoint pool of DeepMind 10K puzzles",
    }
    return bundle, meta


def _instantiate_variant_model(
    template_model: torch.nn.Module,
    base_sd: dict[str, torch.Tensor],
    pln_sd: dict[str, torch.Tensor],
    variant_name: str,
) -> torch.nn.Module:
    """Load exact variant state dict onto a fresh CPU FP32 LoopChessTransformer."""
    from chessfm.chess_transformer.looped_model import LoopChessTransformer

    model = LoopChessTransformer(template_model.config).eval()
    sd = build_interp17_variant_state_dict(base_sd, pln_sd, variant_name)
    model.load_state_dict(sd, strict=True)
    return model


def _decode_top1_legal_moves_uci(
    policy_logits: np.ndarray,
    boards: Sequence[chess.Board],
    legal_masks: np.ndarray,
) -> dict[int, str]:
    masked = np.where(legal_masks, policy_logits.astype(np.float32), -np.inf)
    top1_idx = np.argmax(masked, axis=-1)
    out: dict[int, str] = {}
    for i, b in enumerate(boards):
        canon_uci = IDX_TO_MOVE[int(top1_idx[i])]
        mv_uci = flip_move_uci(canon_uci) if b.turn == chess.BLACK else canon_uci
        out[i] = mv_uci
    return out


# ---------------------------------------------------------------------------
# Verification & Parity Checks
# ---------------------------------------------------------------------------


def _verify_runtime_fp32_and_trunk_parity(
    template_model: torch.nn.Module,
    base_sd: dict[str, torch.Tensor],
    pln_sd: dict[str, torch.Tensor],
    bench_boards: Sequence[chess.Board],
    bench_planes: np.ndarray,
    puzzle_bundle: CanonicalPuzzlePlies,
) -> dict[str, Any]:
    """Run strict live FP32 parity checks against Phase 4/6/10 caches and trunk-sharing."""
    print("[Verify] Checking live FP32 parity (<= 1e-4) and trunk-sharing (< 1e-6)...", flush=True)
    check_n = 16
    x_check = torch.from_numpy(bench_planes[:check_n]).float()
    boards_4 = list(bench_boards[:4])

    base_model = _instantiate_variant_model(template_model, base_sd, pln_sd, "base_r8")
    pln_model = _instantiate_variant_model(template_model, base_sd, pln_sd, "pln_r8")

    # 1. Live bench200[:16] parity vs Phase 4 NPZ caches
    root_checks: dict[str, Any] = {}
    for tag, model, npz_path in (
        ("base_r8", base_model, PHASE4_BASE_NPZ),
        ("pln_r8", pln_model, PHASE4_PLN8_NPZ),
    ):
        with torch.inference_mode():
            out, traj = model.forward_trajectory(x_check, num_loops=8)
        fresh_pol = out["policy_logits"].float().numpy()
        fresh_wdl = torch.softmax(out["wdl_logits"].float(), dim=-1).numpy()
        fresh_h8 = traj["states"][-1].float().numpy()

        with np.load(npz_path) as z:
            ref_pol = z["policy_logits"][:check_n, 7, :].astype(np.float32)
            ref_wdl = torch.softmax(
                torch.from_numpy(z["wdl_logits"][:check_n, 7, :].astype(np.float32)), dim=-1
            ).numpy()
            ref_h8 = z["state_8"][:check_n].astype(np.float32)

        fresh_probs = policy_probs_from_raw_logits(fresh_pol, bench_boards[:check_n])
        ref_probs = policy_probs_from_raw_logits(ref_pol, bench_boards[:check_n])
        pol_prob_diff = float(
            np.max(np.abs(fresh_probs.astype(np.float64) - ref_probs.astype(np.float64)))
        )
        wdl_prob_diff = float(
            np.max(np.abs(fresh_wdl.astype(np.float64) - ref_wdl.astype(np.float64)))
        )
        h8_diff = float(np.max(np.abs(fresh_h8.astype(np.float64) - ref_h8.astype(np.float64))))
        if pol_prob_diff >= 1e-4 or wdl_prob_diff >= 1e-4:
            raise RuntimeError(
                f"FP32 root parity FAILED for {tag}: pol={pol_prob_diff:.3e}, wdl={wdl_prob_diff:.3e}"
            )
        root_checks[tag] = {
            "reference_cache": npz_path.name,
            "n_checked": check_n,
            "policy_prob_max_abs_diff": pol_prob_diff,
            "wdl_prob_max_abs_diff": wdl_prob_diff,
            "state8_max_abs_diff": h8_diff,
            "passed": True,
        }
        print(
            f"  [Root Parity {tag}] pol_diff={pol_prob_diff:.2e}, wdl_diff={wdl_prob_diff:.2e}, "
            f"h8_diff={h8_diff:.2e} PASS",
            flush=True,
        )

    # 2. Exact FP32 trunk-sharing bit-identity (< 1e-6) for BOTH base & base_pre_pln_core families
    trunk_checks: dict[str, Any] = {}
    base_tc = CachedTrunkBackend(base_model, num_loops=8)
    graft_coda_m = _instantiate_variant_model(template_model, base_sd, pln_sd, "graft_coda")
    fp_c, fw_c, fm_c = PyTorchRawLogitBackend(graft_coda_m, num_loops=8).evaluate_raw_batch(
        boards_4
    )
    sp_c, sw_c, sm_c = TrunkSharedReadoutBackend(base_tc, graft_coda_m).evaluate_raw_batch(boards_4)
    diff_base_fam = float(
        max(
            np.max(np.abs(fp_c.astype(np.float64) - sp_c.astype(np.float64))),
            np.max(np.abs(fw_c.astype(np.float64) - sw_c.astype(np.float64))),
            np.max(np.abs(fm_c.astype(np.float64) - sm_c.astype(np.float64))),
        )
    )
    if diff_base_fam >= 1e-6:
        raise RuntimeError(f"Base trunk-sharing bit-identity FAILED: max_diff={diff_base_fam:.3e}")
    trunk_checks["base_family_graft_coda"] = {
        "n_boards": len(boards_4),
        "max_abs_diff": diff_base_fam,
        "threshold": 1e-6,
        "passed": True,
    }

    graft_core_m = _instantiate_variant_model(template_model, base_sd, pln_sd, "graft_core")
    graft_ccp_m = _instantiate_variant_model(template_model, base_sd, pln_sd, "graft_core_coda_pol")
    core_tc = CachedTrunkBackend(graft_core_m, num_loops=8)
    fp_k, fw_k, fm_k = PyTorchRawLogitBackend(graft_ccp_m, num_loops=8).evaluate_raw_batch(boards_4)
    sp_k, sw_k, sm_k = TrunkSharedReadoutBackend(core_tc, graft_ccp_m).evaluate_raw_batch(boards_4)
    diff_core_fam = float(
        max(
            np.max(np.abs(fp_k.astype(np.float64) - sp_k.astype(np.float64))),
            np.max(np.abs(fw_k.astype(np.float64) - sw_k.astype(np.float64))),
            np.max(np.abs(fm_k.astype(np.float64) - sm_k.astype(np.float64))),
        )
    )
    if diff_core_fam >= 1e-6:
        raise RuntimeError(f"Core trunk-sharing bit-identity FAILED: max_diff={diff_core_fam:.3e}")
    trunk_checks["base_pre_pln_core_family_graft_core_coda_pol"] = {
        "n_boards": len(boards_4),
        "max_abs_diff": diff_core_fam,
        "threshold": 1e-6,
        "passed": True,
    }
    print(
        f"  [Trunk Sharing] base_fam_diff={diff_base_fam:.2e}, core_fam_diff={diff_core_fam:.2e} "
        "(< 1e-6 PASS)",
        flush=True,
    )

    # 3. Puzzle cache parity: Phase 6 base puzzle_r8.npy[:8] & Phase 10 pln ply-1 logits[:8]
    puz_n = 8
    x_puz_base = torch.from_numpy(puzzle_bundle.board_planes[:puz_n]).float()
    with torch.inference_mode():
        fresh_puz_b = base_model(x_puz_base, num_loops=8)["policy_logits"].float().numpy()
    arr_h8 = np.load(PHASE6_BASE_PUZZLE_H8_NPY, mmap_mode="r")
    with torch.inference_mode():
        cached_puz_b = (
            base_model.forward_coda(torch.from_numpy(np.array(arr_h8[:puz_n], copy=True)).float())[
                "policy_logits"
            ]
            .float()
            .numpy()
        )
    base_puz_diff = float(
        np.max(np.abs(fresh_puz_b.astype(np.float64) - cached_puz_b.astype(np.float64)))
    )
    if base_puz_diff >= 1e-4:
        raise RuntimeError(f"Base puzzle_r8.npy cache parity FAILED: {base_puz_diff:.3e}")

    ply1_rows = puzzle_bundle.puzzle_ply_offsets[:puz_n]
    x_puz_pln = torch.from_numpy(puzzle_bundle.board_planes[ply1_rows]).float()
    with torch.inference_mode():
        fresh_puz_p = pln_model(x_puz_pln, num_loops=8)["policy_logits"].float().numpy()
    with np.load(PHASE10_PLN_PUZ1K_NPZ) as z:
        cached_puz_p = z["policy_logits_r8"][:puz_n].astype(np.float32)
    pln_puz_diff = float(
        np.max(np.abs(fresh_puz_p.astype(np.float64) - cached_puz_p.astype(np.float64)))
    )
    if pln_puz_diff >= 1e-4:
        raise RuntimeError(f"PLN puz1k cache parity FAILED: {pln_puz_diff:.3e}")
    print(
        f"  [Puzzle Cache Parity] base_h8_diff={base_puz_diff:.2e}, pln_ply1_diff={pln_puz_diff:.2e} "
        "(< 1e-4 PASS)",
        flush=True,
    )

    del base_model, pln_model, graft_coda_m, graft_core_m, graft_ccp_m, base_tc, core_tc
    gc.collect()
    return {
        "fp32_root_parity": root_checks,
        "trunk_sharing_bit_identity": trunk_checks,
        "puzzle_cache_parity": {
            "base_puzzle_r8_npy_max_logit_diff": base_puz_diff,
            "pln_puz1k_ply1_max_logit_diff": pln_puz_diff,
            "n_checked": puz_n,
            "threshold": 1e-4,
            "passed": True,
        },
    }


def _replay_and_verify_phase13_mcts64(
    bench_boards: Sequence[chess.Board],
    mcts64_indices: Sequence[int],
    mcts_state: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Replay base_r8 and pln_r8 MCTS-64 from Phase 13 raw caches (0 NN evals) & assert 32/32 parity."""
    p13 = json.loads(PHASE13_MCTS_STATE.read_text(encoding="utf-8"))
    cfg = _gumbel_mcts_config(64)
    checks: dict[str, Any] = {}

    for tag, npz_path in (
        ("base_r8", PHASE13_RAW_BASE_NPZ),
        ("pln_r8", PHASE13_RAW_PLN8_NPZ),
    ):
        raw_cache = CachedRawModelBackend(raw_backend=None)
        raw_cache.load_npz(npz_path)
        n_match = 0
        max_wdl_diff = 0.0
        mismatches: list[int] = []
        mcts_state.setdefault(tag, {})

        for idx in mcts64_indices:
            res = BatchedMCTSEngine(raw_cache, cfg).search(bench_boards[idx])
            entry = {
                "best_move_uci": res.best_move.uci(),
                "pv_uci": [m.uci() for m in res.pv],
                "wdl": [float(x) for x in res.wdl],
                "score_cp": float(res.score_cp),
                "nodes": int(res.nodes),
            }
            mcts_state[tag][str(idx)] = entry

            ref = p13["mcts64_decomp"][tag][str(idx)]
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

        if mismatches or raw_cache.total_nn_evals != 0:
            raise RuntimeError(
                f"Phase 13 MCTS-64 replay parity FAILED for {tag}: mismatches={mismatches}"
            )
        checks[tag] = {
            "reference_state": PHASE13_MCTS_STATE.name,
            "n_checked": len(mcts64_indices),
            "n_exact_match": n_match,
            "exact_match_rate": float(n_match / len(mcts64_indices)),
            "max_wdl_abs_diff": max_wdl_diff,
            "extra_nn_evals": int(raw_cache.total_nn_evals),
            "passed": True,
        }
        print(
            f"  [MCTS-64 Phase 13 Parity {tag}] {n_match}/{len(mcts64_indices)} exact, "
            f"max_wdl_diff={max_wdl_diff:.2e}, 0 NN evals PASS",
            flush=True,
        )

    return {"checks": checks, "passed": True}


# ---------------------------------------------------------------------------
# Stage 1: bench200 (N=200) Forward Passes + Latent Geometry (All 12 Models)
# ---------------------------------------------------------------------------


def _run_bench200_stage(
    template_model: torch.nn.Module,
    base_sd: dict[str, torch.Tensor],
    pln_sd: dict[str, torch.Tensor],
    bench_planes: np.ndarray,
    *,
    batch_size: int = 32,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]]]:
    """Compute/load exact FP32 bench200 outputs & latent geometry for all 12 models."""
    print("\n[Stage 1] bench200 (N=200) nodes=1 + Latent Geometry (12 models)...", flush=True)
    n_roots = int(bench_planes.shape[0])

    # Load base_r8 & pln_r8 directly from verified Phase 4 NPZs (0 full-trunk evals)
    with np.load(PHASE4_BASE_NPZ) as zb:
        base_h8 = zb["state_8"].astype(np.float32)
        base_gd = zb["step_deltas_global"].astype(np.float32)
        base_rd = zb["rel_step_deltas"].astype(np.float32)
        base_pol = zb["policy_logits"][:, 7, :].astype(np.float32)
        base_wdl = zb["wdl_logits"][:, 7, :].astype(np.float32)

    with np.load(PHASE4_PLN8_NPZ) as zp:
        pln_h8 = zp["state_8"].astype(np.float32)
        pln_gd = zp["step_deltas_global"].astype(np.float32)
        pln_rd = zp["rel_step_deltas"].astype(np.float32)
        pln_pol = zp["policy_logits"][:, 7, :].astype(np.float32)
        pln_wdl = zp["wdl_logits"][:, 7, :].astype(np.float32)

    outputs_by_var: dict[str, dict[str, np.ndarray]] = {
        "base_r8": {"policy_logits": base_pol, "wdl_logits": base_wdl},
        "pln_r8": {"policy_logits": pln_pol, "wdl_logits": pln_wdl},
    }
    geom_by_var: dict[str, dict[str, Any]] = {
        "base_r8": compute_latent_geometry_from_deltas(base_gd, base_rd, base_h8, base_h8),
        "pln_r8": compute_latent_geometry_from_deltas(pln_gd, pln_rd, pln_h8, base_h8),
    }

    # Helper to run coda-only from cached h_8 (exact FP32, ~9 ms/board!)
    def _eval_coda_only(var_name: str, h8_arr: np.ndarray) -> dict[str, np.ndarray]:
        cache_p = CACHE_DIR / f"bench200_{var_name}.npz"
        if cache_p.exists():
            with np.load(cache_p) as z:
                return {
                    "policy_logits": z["policy_logits"].astype(np.float32),
                    "wdl_logits": z["wdl_logits"].astype(np.float32),
                }
        model = _instantiate_variant_model(template_model, base_sd, pln_sd, var_name)
        pol_chunks: list[np.ndarray] = []
        wdl_chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, n_roots, batch_size):
                h_t = torch.from_numpy(h8_arr[start : start + batch_size]).float()
                out = model.forward_coda(h_t)
                pol_chunks.append(out["policy_logits"].float().numpy())
                wdl_chunks.append(out["wdl_logits"].float().numpy())
        pol_all = np.concatenate(pol_chunks, axis=0).astype(np.float32)
        wdl_all = np.concatenate(wdl_chunks, axis=0).astype(np.float32)
        tmp = cache_p.with_suffix(".tmp.npz")
        np.savez(tmp, policy_logits=pol_all, wdl_logits=wdl_all)
        tmp.replace(cache_p)
        del model
        gc.collect()
        return {"policy_logits": pol_all, "wdl_logits": wdl_all}

    # 1a. All 4 post-core grafts share exact Base h_8 (bit-identical states_0..8!)
    for var_name in ("graft_coda", "graft_policy_head", "graft_value_head", "graft_coda_pol"):
        t0 = time.perf_counter()
        outputs_by_var[var_name] = _eval_coda_only(var_name, base_h8)
        geom_by_var[var_name] = dict(geom_by_var["base_r8"])
        print(
            f"  [bench200] {var_name:<20s} (shared Base h_8) done in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )

    # 1b. Full-trunk representatives: graft_core (shared w/ graft_core_coda_pol!),
    #     graft_prelude, soup_025, soup_050, soup_075
    def _eval_full_trunk_bench200(
        var_name: str,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any], np.ndarray]:
        cache_p = CACHE_DIR / f"bench200_full_{var_name}.npz"
        if cache_p.exists():
            with np.load(cache_p) as z:
                pol = z["policy_logits"].astype(np.float32)
                wdl = z["wdl_logits"].astype(np.float32)
                h8 = z["state_8"].astype(np.float32)
                gd = z["global_deltas"].astype(np.float32)
                rd = z["relative_deltas"].astype(np.float32)
                sn = z["state_norms"].astype(np.float32)
            geom = compute_latent_geometry_from_deltas(gd, rd, h8, base_h8, state_norms=sn)
            return {"policy_logits": pol, "wdl_logits": wdl}, geom, h8

        t0 = time.perf_counter()
        model = _instantiate_variant_model(template_model, base_sd, pln_sd, var_name)
        pol_chunks: list[np.ndarray] = []
        wdl_chunks: list[np.ndarray] = []
        states_per_step: list[list[torch.Tensor]] = [[] for _ in range(9)]
        with torch.inference_mode():
            for start in range(0, n_roots, batch_size):
                x_t = torch.from_numpy(bench_planes[start : start + batch_size]).float()
                out, traj = model.forward_trajectory(x_t, num_loops=8)
                pol_chunks.append(out["policy_logits"].float().numpy())
                wdl_chunks.append(out["wdl_logits"].float().numpy())
                for step_i, st in enumerate(traj["states"]):
                    states_per_step[step_i].append(st.detach().cpu().float())

        pol_all = np.concatenate(pol_chunks, axis=0).astype(np.float32)
        wdl_all = np.concatenate(wdl_chunks, axis=0).astype(np.float32)
        full_states = [torch.cat(chunks, dim=0) for chunks in states_per_step]
        h8_all = full_states[-1].numpy().astype(np.float32)

        from chessfm.interp.loop_dynamics import compute_step_deltas

        d_res = compute_step_deltas(full_states)
        geom = compute_latent_geometry_metrics(full_states, base_h8)

        tmp = cache_p.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            policy_logits=pol_all,
            wdl_logits=wdl_all,
            state_8=h8_all,
            global_deltas=d_res["global_deltas"].detach().cpu().numpy().astype(np.float32),
            relative_deltas=d_res["relative_deltas"].detach().cpu().numpy().astype(np.float32),
            state_norms=d_res["state_norms"].detach().cpu().numpy().astype(np.float32),
        )
        tmp.replace(cache_p)
        dt = time.perf_counter() - t0
        print(
            f"  [bench200] {var_name:<20s} (full R=8) done in {dt:.1f}s "
            f"(CKA={geom['cka_vs_base_r8']:.4f}, r8/r1={geom['contraction_ratio_r8_over_r1_ratio_of_means']:.4f})",
            flush=True,
        )
        del model, full_states, states_per_step
        gc.collect()
        return {"policy_logits": pol_all, "wdl_logits": wdl_all}, geom, h8_all

    # Share base_pre_pln_core trunk between graft_core and graft_core_coda_pol!
    core_out, core_geom, core_h8 = _eval_full_trunk_bench200("graft_core")
    outputs_by_var["graft_core"] = core_out
    geom_by_var["graft_core"] = core_geom

    t0 = time.perf_counter()
    outputs_by_var["graft_core_coda_pol"] = _eval_coda_only("graft_core_coda_pol", core_h8)
    geom_by_var["graft_core_coda_pol"] = dict(core_geom)
    print(
        f"  [bench200] {'graft_core_coda_pol':<20s} (shared core h_8) done in "
        f"{time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    for var_name in ("graft_prelude", "soup_025", "soup_050", "soup_075"):
        v_out, v_geom, _ = _eval_full_trunk_bench200(var_name)
        outputs_by_var[var_name] = v_out
        geom_by_var[var_name] = v_geom

    return outputs_by_var, geom_by_var


# ---------------------------------------------------------------------------
# Stage 2: Disjoint Lichess Tactics (N=500, Exact Multi-Ply + Active Early-Stop)
# ---------------------------------------------------------------------------


def _score_active_puzzles_exact(
    bundle: CanonicalPuzzlePlies,
    eval_rows_fn: Any,
    *,
    cached_ply1_logits: np.ndarray | None = None,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact bit-identical active-batch multi-ply puzzle evaluator (zero approximation).

    Matches :func:`score_puzzle_predictions_exact` 100% bit-for-bit while skipping
    subsequent plies of puzzles that already failed or delivered checkmate on an
    earlier ply.
    """
    n_puzzles = bundle.num_puzzles
    offsets = bundle.puzzle_ply_offsets
    max_plies = int(np.max(bundle.player_ply_counts))

    solved_full = np.zeros(n_puzzles, dtype=bool)
    solved_ply1 = np.zeros(n_puzzles, dtype=bool)
    active_puzzles = np.arange(n_puzzles, dtype=np.int64)
    total_rows_evaluated = 0

    for ply_k in range(max_plies):
        if active_puzzles.size == 0:
            break
        # Filter to puzzles that actually have ply_k
        has_ply = (offsets[active_puzzles] + ply_k) < offsets[active_puzzles + 1]
        active_puzzles = active_puzzles[has_ply]
        if active_puzzles.size == 0:
            break

        rows = offsets[active_puzzles] + ply_k
        if ply_k == 0 and cached_ply1_logits is not None:
            logits = cached_ply1_logits.astype(np.float32, copy=False)
        else:
            logits = eval_rows_fn(rows, batch_size)
            total_rows_evaluated += int(rows.size)

        lmask = bundle.legal_masks[rows]
        has_any = np.any(lmask, axis=-1, keepdims=True)
        eff_mask = np.where(has_any, lmask, True)
        masked = np.where(eff_mask, logits.astype(np.float32), -np.inf)
        pred_idx = np.argmax(masked, axis=-1).astype(np.int64)

        is_exact = pred_idx == bundle.expected_move_idx[rows]
        is_mate = bundle.checkmate_move_masks[rows, pred_idx]
        ply_ok = is_exact | is_mate

        if ply_k == 0:
            solved_ply1[active_puzzles] = ply_ok

        # Checkmate solves immediately; reaching last ply with is_exact also solves
        is_last_ply = (rows + 1) == offsets[active_puzzles + 1]
        now_solved = is_mate | (is_exact & is_last_ply)
        solved_full[active_puzzles[now_solved]] = True

        # Only continue puzzles that matched exact move, didn't mate, and have more plies
        keep_going = is_exact & (~is_mate) & (~is_last_ply)
        active_puzzles = active_puzzles[keep_going]

    return solved_full, solved_ply1, total_rows_evaluated


def _run_puzzles500_stage(
    template_model: torch.nn.Module,
    base_sd: dict[str, torch.Tensor],
    pln_sd: dict[str, torch.Tensor],
    bundle: CanonicalPuzzlePlies,
    *,
    batch_size: int = 32,
    t_global: float = 0.0,
    max_seconds: float = 0.0,
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Run exact multi-ply N=500 disjoint tactics across all 12 models with atomic resume."""
    print(
        f"\n[Stage 2] Disjoint Lichess Tactics (N={bundle.num_puzzles}, "
        f"{bundle.num_plies} player plies, 12 models)...",
        flush=True,
    )
    state_path = CACHE_DIR / "puzzles500_state.json"
    state: dict[str, dict[str, Any]] = (
        json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    )

    # 2a. Base + 4 post-core grafts reuse Phase 6 puzzle_r8.npy[:1147] (~10s total for all 5!)
    base_puz_h8 = np.array(
        np.load(PHASE6_BASE_PUZZLE_H8_NPY, mmap_mode="r")[: bundle.num_plies],
        dtype=np.float32,
        copy=True,
    )
    for var_name in (
        "base_r8",
        "graft_coda",
        "graft_policy_head",
        "graft_value_head",
        "graft_coda_pol",
    ):
        if var_name in state:
            continue
        t0 = time.perf_counter()
        model = _instantiate_variant_model(template_model, base_sd, pln_sd, var_name)
        pol_chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, bundle.num_plies, batch_size):
                h_t = torch.from_numpy(base_puz_h8[start : start + batch_size]).float()
                pol_chunks.append(model.forward_coda(h_t)["policy_logits"].float().numpy())
        all_logits = np.concatenate(pol_chunks, axis=0)
        scored = score_puzzle_predictions_exact(all_logits, bundle)

        # Verify active-batch bit-identity on base_r8!
        if var_name == "base_r8":
            act_full, act_p1, _ = _score_active_puzzles_exact(
                bundle,
                lambda rows, _bs, _al=all_logits: _al[rows],
                batch_size=batch_size,
            )
            if not (
                np.array_equal(act_full, scored["solved_full"])
                and np.array_equal(act_p1, scored["solved_first_move"])
            ):
                raise RuntimeError("Active-batch puzzle evaluator mismatch vs exact scorer!")

        state[var_name] = {
            "solved_full": [bool(x) for x in scored["solved_full"]],
            "solved_ply1": [bool(x) for x in scored["solved_first_move"]],
            "n_plies_evaluated": int(bundle.num_plies),
            "trunk_mode": "cached_base_puzzle_r8_npy",
        }
        _atomic_write_json(state_path, state)
        print(
            f"  [Puzzles500] {var_name:<20s} full={int(np.sum(scored['solved_full'])):3d}/500 "
            f"({100.0 * float(np.mean(scored['solved_full'])):5.2f}%) "
            f"ply1={int(np.sum(scored['solved_first_move'])):3d}/500 "
            f"({time.perf_counter() - t0:.2f}s, cached Base h_8)",
            flush=True,
        )
        del model
        gc.collect()

    del base_puz_h8
    gc.collect()

    # 2b. pln_r8: reuse verified Phase 10 ply-1 logits[:500], run active ply 2+ (~380 plies!)
    if "pln_r8" not in state:
        t0 = time.perf_counter()
        with np.load(PHASE10_PLN_PUZ1K_NPZ) as zp:
            pln_ply1_logits = zp["policy_logits_r8"][: bundle.num_puzzles].astype(np.float32)
        pln_model = _instantiate_variant_model(template_model, base_sd, pln_sd, "pln_r8")

        def _eval_pln_rows(rows: np.ndarray, bs: int) -> np.ndarray:
            chunks: list[np.ndarray] = []
            with torch.inference_mode():
                for s in range(0, len(rows), bs):
                    x_t = torch.from_numpy(bundle.board_planes[rows[s : s + bs]]).float()
                    chunks.append(pln_model(x_t, num_loops=8)["policy_logits"].float().numpy())
            return np.concatenate(chunks, axis=0)

        s_full, s_p1, n_eval = _score_active_puzzles_exact(
            bundle, _eval_pln_rows, cached_ply1_logits=pln_ply1_logits, batch_size=batch_size
        )
        state["pln_r8"] = {
            "solved_full": [bool(x) for x in s_full],
            "solved_ply1": [bool(x) for x in s_p1],
            "n_plies_evaluated": int(n_eval),
            "trunk_mode": "cached_ply1_plus_active_full_r8",
        }
        _atomic_write_json(state_path, state)
        print(
            f"  [Puzzles500] {'pln_r8':<20s} full={int(np.sum(s_full)):3d}/500 "
            f"({100.0 * float(np.mean(s_full)):5.2f}%) ply1={int(np.sum(s_p1)):3d}/500 "
            f"({n_eval} live plies, {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        del pln_model
        gc.collect()

    # 2c. Shared base_pre_pln_core trunk for graft_core AND graft_core_coda_pol!
    if "graft_core" not in state or "graft_core_coda_pol" not in state:
        core_trunk_model = _instantiate_variant_model(template_model, base_sd, pln_sd, "graft_core")
        shared_row_h8: dict[int, np.ndarray] = {}

        def _get_core_h8_for_rows(rows: np.ndarray, bs: int) -> np.ndarray:
            missing = [int(r) for r in rows if int(r) not in shared_row_h8]
            if missing:
                with torch.inference_mode():
                    for s in range(0, len(missing), bs):
                        sub = missing[s : s + bs]
                        x_t = torch.from_numpy(bundle.board_planes[sub]).float()
                        e = core_trunk_model.forward_prelude(x_t)
                        h = e
                        for li in range(8):
                            h = core_trunk_model.forward_core_step(h, e, loop_idx=li, total_loops=8)
                        h_np = h.detach().cpu().float().numpy()
                        for k, row_i in enumerate(sub):
                            shared_row_h8[row_i] = np.ascontiguousarray(h_np[k], dtype=np.float32)
            return np.stack([shared_row_h8[int(r)] for r in rows], axis=0)

        for var_name in ("graft_core", "graft_core_coda_pol"):
            if var_name in state:
                continue
            t0 = time.perf_counter()
            readout_m = (
                core_trunk_model
                if var_name == "graft_core"
                else _instantiate_variant_model(template_model, base_sd, pln_sd, var_name)
            )
            trunk_before = len(shared_row_h8)

            def _eval_shared_core_rows(
                rows: np.ndarray, bs: int, _rm: torch.nn.Module = readout_m
            ) -> np.ndarray:
                h_arr = _get_core_h8_for_rows(rows, bs)
                chunks: list[np.ndarray] = []
                with torch.inference_mode():
                    for s in range(0, len(rows), bs):
                        h_t = torch.from_numpy(h_arr[s : s + bs]).float()
                        chunks.append(_rm.forward_coda(h_t)["policy_logits"].float().numpy())
                return np.concatenate(chunks, axis=0)

            s_full, s_p1, n_eval = _score_active_puzzles_exact(
                bundle, _eval_shared_core_rows, batch_size=batch_size
            )
            new_trunk = len(shared_row_h8) - trunk_before
            state[var_name] = {
                "solved_full": [bool(x) for x in s_full],
                "solved_ply1": [bool(x) for x in s_p1],
                "n_plies_evaluated": int(n_eval),
                "n_new_trunk_evals": int(new_trunk),
                "trunk_mode": "shared_base_pre_pln_core_active",
            }
            _atomic_write_json(state_path, state)
            print(
                f"  [Puzzles500] {var_name:<20s} full={int(np.sum(s_full)):3d}/500 "
                f"({100.0 * float(np.mean(s_full)):5.2f}%) ply1={int(np.sum(s_p1)):3d}/500 "
                f"({new_trunk} new trunk plies / {n_eval} readout, {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
            if var_name != "graft_core":
                del readout_m
                gc.collect()

        del core_trunk_model, shared_row_h8
        gc.collect()

    # 2d. Remaining 4 standalone full-trunk variants: graft_prelude, soup_025, soup_050, soup_075
    for var_name in ("graft_prelude", "soup_025", "soup_050", "soup_075"):
        if var_name in state:
            continue
        if max_seconds > 0 and (time.perf_counter() - t_global) >= max_seconds:
            print(
                f"  [PAUSE] Reached --max-seconds={max_seconds} before puzzle {var_name}.",
                flush=True,
            )
            return state, False
        t0 = time.perf_counter()
        model = _instantiate_variant_model(template_model, base_sd, pln_sd, var_name)

        def _eval_full_rows(rows: np.ndarray, bs: int, _m: torch.nn.Module = model) -> np.ndarray:
            chunks: list[np.ndarray] = []
            with torch.inference_mode():
                for s in range(0, len(rows), bs):
                    x_t = torch.from_numpy(bundle.board_planes[rows[s : s + bs]]).float()
                    chunks.append(_m(x_t, num_loops=8)["policy_logits"].float().numpy())
            return np.concatenate(chunks, axis=0)

        s_full, s_p1, n_eval = _score_active_puzzles_exact(
            bundle, _eval_full_rows, batch_size=batch_size
        )
        state[var_name] = {
            "solved_full": [bool(x) for x in s_full],
            "solved_ply1": [bool(x) for x in s_p1],
            "n_plies_evaluated": int(n_eval),
            "trunk_mode": "standalone_active_full_r8",
        }
        _atomic_write_json(state_path, state)
        print(
            f"  [Puzzles500] {var_name:<20s} full={int(np.sum(s_full)):3d}/500 "
            f"({100.0 * float(np.mean(s_full)):5.2f}%) ply1={int(np.sum(s_p1)):3d}/500 "
            f"({n_eval} live plies, {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        del model
        gc.collect()

    return state, True


# ---------------------------------------------------------------------------
# Stage 3: Paired MCTS-64 (N=32) Across All 12 Models with Exact Trunk Sharing
# ---------------------------------------------------------------------------


def _load_trunk_cache_npz(trunk_cache: CachedTrunkBackend, path: Path) -> int:
    if not path.exists():
        return 0
    with np.load(path, allow_pickle=False) as z:
        keys = [str(k) for k in z["keys"].tolist()]
        states = z["states"].astype(np.float32)
    for k, st in zip(keys, states, strict=True):
        trunk_cache.put_cached(k, st)
    return len(keys)


def _save_trunk_cache_npz(trunk_cache: CachedTrunkBackend, path: Path) -> None:
    if len(trunk_cache) == 0:
        return
    keys = list(trunk_cache._cache.keys())
    states = np.stack([trunk_cache._cache[k] for k in keys], axis=0).astype(np.float32)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, keys=np.asarray(keys, dtype=object).astype(str), states=states)
    tmp.replace(path)


def _run_mcts64_variant(
    var_name: str,
    backend: Any,
    bench_boards: Sequence[chess.Board],
    mcts64_indices: Sequence[int],
    mcts_state: dict[str, dict[str, Any]],
    mcts_state_path: Path,
    raw_cache_path: Path,
    *,
    t_global: float,
    max_seconds: float,
) -> tuple[dict[str, int], bool]:
    """Run Gumbel MCTS-64 (N=32) for one variant with persistent raw cache & atomic save."""
    mcts_state.setdefault(var_name, {})
    remaining = [idx for idx in mcts64_indices if str(idx) not in mcts_state[var_name]]
    if not remaining:
        return {"skipped_already_complete": 1, "new_roots": 0}, True

    cached_backend = CachedRawModelBackend(raw_backend=backend)
    if raw_cache_path.exists():
        cached_backend.load_npz(raw_cache_path)

    cfg = _gumbel_mcts_config(64)
    t0 = time.perf_counter()
    completed_all = True
    for pos_i, idx in enumerate(remaining, start=1):
        if max_seconds > 0 and (time.perf_counter() - t_global) >= max_seconds:
            _atomic_write_json(mcts_state_path, mcts_state)
            cached_backend.save_npz(raw_cache_path)
            print(
                f"  [PAUSE] Reached --max-seconds={max_seconds} during MCTS-64 {var_name} "
                f"({pos_i - 1}/{len(remaining)} new roots saved).",
                flush=True,
            )
            completed_all = False
            break
        res = BatchedMCTSEngine(cached_backend, cfg).search(bench_boards[idx])
        mcts_state[var_name][str(idx)] = {
            "best_move_uci": res.best_move.uci(),
            "pv_uci": [m.uci() for m in res.pv],
            "wdl": [float(x) for x in res.wdl],
            "score_cp": float(res.score_cp),
            "nodes": int(res.nodes),
        }
        if pos_i % 4 == 0 or pos_i == len(remaining):
            _atomic_write_json(mcts_state_path, mcts_state)
            cached_backend.save_npz(raw_cache_path)
            dt = time.perf_counter() - t0
            print(
                f"  [MCTS-64] {var_name:<20s} {pos_i:2d}/{len(remaining)} roots "
                f"(evals={cached_backend.total_nn_evals}, cache={len(cached_backend)}, {dt:.1f}s)",
                flush=True,
            )

    return cached_backend.stats(), completed_all


def _run_mcts64_stage(
    template_model: torch.nn.Module,
    base_sd: dict[str, torch.Tensor],
    pln_sd: dict[str, torch.Tensor],
    bench_boards: Sequence[chess.Board],
    mcts64_indices: Sequence[int],
    mcts_state: dict[str, dict[str, Any]],
    mcts_state_path: Path,
    *,
    t_global: float,
    max_seconds: float,
) -> tuple[dict[str, Any], bool]:
    """Run all 10 new variants on paired MCTS-64 (N=32) with exact FP32 trunk sharing."""
    print(
        "\n[Stage 3] Paired Gumbel MCTS-64 (N=32, 10 new variants + 2 verified refs)...", flush=True
    )
    telemetry: dict[str, Any] = {}

    # 3a. Shared Base trunk across all 4 post-core grafts!
    base_post_vars = ("graft_coda", "graft_policy_head", "graft_value_head", "graft_coda_pol")
    if any(
        any(str(idx) not in mcts_state.get(v, {}) for idx in mcts64_indices) for v in base_post_vars
    ):
        base_m = _instantiate_variant_model(template_model, base_sd, pln_sd, "base_r8")
        base_trunk_cache = CachedTrunkBackend(base_m, num_loops=8)
        base_trunk_path = CACHE_DIR / "trunk_cache_base.npz"
        n_loaded = _load_trunk_cache_npz(base_trunk_cache, base_trunk_path)
        if n_loaded:
            print(f"  [MCTS-64] Loaded {n_loaded} cached Base trunk states.", flush=True)
        for v in base_post_vars:
            if all(str(idx) in mcts_state.get(v, {}) for idx in mcts64_indices):
                continue
            readout_m = _instantiate_variant_model(template_model, base_sd, pln_sd, v)
            shared_b = TrunkSharedReadoutBackend(base_trunk_cache, readout_m, trunk_batch_size=32)
            stats_v, done_v = _run_mcts64_variant(
                v,
                shared_b,
                bench_boards,
                mcts64_indices,
                mcts_state,
                mcts_state_path,
                CACHE_DIR / f"raw_cache_{v}.npz",
                t_global=t_global,
                max_seconds=max_seconds,
            )
            telemetry[v] = stats_v
            _save_trunk_cache_npz(base_trunk_cache, base_trunk_path)
            del readout_m, shared_b
            gc.collect()
            if not done_v:
                del base_m, base_trunk_cache
                gc.collect()
                return telemetry, False
        telemetry["shared_trunk_base"] = base_trunk_cache.stats()
        print(
            f"  [MCTS-64 Base Trunk Shared] stats={base_trunk_cache.stats()}",
            flush=True,
        )
        del base_m, base_trunk_cache
        gc.collect()

    # 3b. Shared base_pre_pln_core trunk across graft_core AND graft_core_coda_pol!
    core_vars = ("graft_core", "graft_core_coda_pol")
    if any(any(str(idx) not in mcts_state.get(v, {}) for idx in mcts64_indices) for v in core_vars):
        core_m = _instantiate_variant_model(template_model, base_sd, pln_sd, "graft_core")
        core_trunk_cache = CachedTrunkBackend(core_m, num_loops=8)
        core_trunk_path = CACHE_DIR / "trunk_cache_base_pre_pln_core.npz"
        n_loaded = _load_trunk_cache_npz(core_trunk_cache, core_trunk_path)
        if n_loaded:
            print(
                f"  [MCTS-64] Loaded {n_loaded} cached base_pre_pln_core trunk states.", flush=True
            )
        for v in core_vars:
            if all(str(idx) in mcts_state.get(v, {}) for idx in mcts64_indices):
                continue
            readout_m = (
                core_m
                if v == "graft_core"
                else _instantiate_variant_model(template_model, base_sd, pln_sd, v)
            )
            shared_b = TrunkSharedReadoutBackend(core_trunk_cache, readout_m, trunk_batch_size=32)
            stats_v, done_v = _run_mcts64_variant(
                v,
                shared_b,
                bench_boards,
                mcts64_indices,
                mcts_state,
                mcts_state_path,
                CACHE_DIR / f"raw_cache_{v}.npz",
                t_global=t_global,
                max_seconds=max_seconds,
            )
            telemetry[v] = stats_v
            _save_trunk_cache_npz(core_trunk_cache, core_trunk_path)
            if v != "graft_core":
                del readout_m
            del shared_b
            gc.collect()
            if not done_v:
                del core_m, core_trunk_cache
                gc.collect()
                return telemetry, False
        telemetry["shared_trunk_base_pre_pln_core"] = core_trunk_cache.stats()
        print(
            f"  [MCTS-64 Core Trunk Shared] stats={core_trunk_cache.stats()}",
            flush=True,
        )
        del core_m, core_trunk_cache
        gc.collect()

    # 3c. Standalone full-trunk variants: soup_050, graft_prelude, soup_025, soup_075
    for v in ("soup_050", "graft_prelude", "soup_025", "soup_075"):
        if all(str(idx) in mcts_state.get(v, {}) for idx in mcts64_indices):
            continue
        model = _instantiate_variant_model(template_model, base_sd, pln_sd, v)
        raw_b = PyTorchRawLogitBackend(model, num_loops=8)
        stats_v, done_v = _run_mcts64_variant(
            v,
            raw_b,
            bench_boards,
            mcts64_indices,
            mcts_state,
            mcts_state_path,
            CACHE_DIR / f"raw_cache_{v}.npz",
            t_global=t_global,
            max_seconds=max_seconds,
        )
        telemetry[v] = stats_v
        del model, raw_b
        gc.collect()
        if not done_v:
            return telemetry, False

    return telemetry, True


# ---------------------------------------------------------------------------
# Stage 4: Verified Stockfish 17.1 (depth=12) Move Scoring
# ---------------------------------------------------------------------------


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
    """Score every chosen move with verified SF 17.1 ``depth=12`` (seeding from Phase 13)."""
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
                f"[SF 17.1 Moves] Scoring {len(pending)} newly selected after-move boards "
                f"at depth={depth} (seeded {seeded_count} from Phase 13)...",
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
                "root_cp_clamped": root_cp_clip,
                "after_cp_clamped": after_cp_clip,
                "cp_loss_clamped": cp_loss_clip,
                "cp_loss_raw": cp_loss_raw,
            }

    stats = {
        "seeded_from_phase13": int(seeded_count),
        "newly_scored_live": int(n_newly_scored),
        "total_cached_after_positions": int(len(after_cache)),
    }
    return scored, sf_name, stats


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run INTERP #17 end-to-end on local 2-vCPU CPU.")
    parser.add_argument("--sf-bin", type=str, default=None, help="Path to Stockfish 17.1 binary.")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for PyTorch & SF 17.1.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for CPU forward.")
    parser.add_argument("--sf-depth", type=int, default=12, help="Stockfish 17.1 analysis depth.")
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Optional soft wall-clock limit for resumable chunked runs (0 = unlimited).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(int(args.threads))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_global = time.perf_counter()

    sf_bin = _resolve_sf171_binary(args.sf_bin)
    # Fail fast if Stockfish 17.1 is unavailable or wrong version
    eng_check, sf_name_init = _verify_and_open_sf171(sf_bin, threads=args.threads)
    eng_check.quit()
    print(f"[Init] Verified {sf_name_init} | torch threads={torch.get_num_threads()}", flush=True)

    # Load state dicts & template model
    base_sd = load_file(str(CKPT_LOOP_50M), device="cpu")
    pln_sd = load_file(str(CKPT_LOOP_50M_PLN), device="cpu")
    partition = validate_and_partition_state_dicts(base_sd, pln_sd)
    print(
        f"[Init] Verified exact state-dict partition: {partition['total_tensors']} tensors, "
        f"{partition['total_params']:,} params, 0 leftovers, 0 overlaps.",
        flush=True,
    )
    template_model = load_chess_transformer_checkpoint(
        str(CKPT_LOOP_50M),
        preset="loop_50m",
        looped=True,
        loop_regime="ouro_halt",
        device="cpu",
        strict=True,
    )

    # Part 17A: Weight-Diff & Spectral Forensics (cached across resumed chunks)
    forensics_cache = CACHE_DIR / "part17a_forensics.json"
    if forensics_cache.exists():
        forensics = json.loads(forensics_cache.read_text(encoding="utf-8"))
        print("[Stage 0] Loaded cached Part 17A Weight-Diff & Spectral Forensics.", flush=True)
    else:
        t_17a = time.perf_counter()
        print(
            "\n[Stage 0] Computing Part 17A Weight-Diff & Spectral Forensics (162 tensors)...",
            flush=True,
        )
        forensics = compute_weight_diff_forensics(base_sd, pln_sd, top_k=5)
        _atomic_write_json(forensics_cache, forensics)
        print(
            f"  [Part 17A] Done in {time.perf_counter() - t_17a:.1f}s | "
            f"global ||dW||_F={forensics['global']['frobenius_diff']:.4f} "
            f"(rel={100 * forensics['global']['relative_drift']:.2f}%, "
            f"cos={forensics['global']['cosine_similarity']:.5f}) | "
            f"top group drift={forensics['ranked_groups_by_relative_drift'][0]} "
            f"({100 * forensics['by_group'][forensics['ranked_groups_by_relative_drift'][0]]['relative_drift']:.2f}%)",
            flush=True,
        )

    # Load bench200, root SF 17.1 WDL cache, and N=500 disjoint puzzles
    bench_rows = _load_bench200()
    bench_boards = [chess.Board(r["fen"]) for r in bench_rows]
    bench_planes = np.stack(
        [encode_fen_mode0(r["fen"], flip_if_black=True) for r in bench_rows], axis=0
    ).astype(np.float32)
    bench_legal_masks = np.stack([legal_move_mask(b, flipped=True) for b in bench_boards], axis=0)
    phases_all = [str(r["phase"]) for r in bench_rows]
    mcts64_indices = select_phase_stratified_indices(phases_all, 32, seed=2026)

    sf_root_raw = json.loads(PHASE10_SF171_CACHE.read_text(encoding="utf-8"))
    root_sf171_cache: dict[str, dict[str, Any]] = sf_root_raw["positions"]
    sf_wdl_probs = np.stack(
        [np.asarray(root_sf171_cache[r["fen"]]["wdl_probs"], dtype=np.float64) for r in bench_rows],
        axis=0,
    )
    sf_cp = np.asarray(
        [float(root_sf171_cache[r["fen"]]["cp_stm"]) for r in bench_rows], dtype=np.float64
    )
    sf_best_idx = np.asarray(
        [
            MOVE_TO_IDX[
                flip_move_uci(root_sf171_cache[r["fen"]]["best_move_uci"])
                if b.turn == chess.BLACK
                else root_sf171_cache[r["fen"]]["best_move_uci"]
            ]
            for r, b in zip(bench_rows, bench_boards, strict=True)
        ],
        dtype=np.int64,
    )

    puzzle_bundle, puzzle_meta = _load_disjoint_puzzles_500()
    print(
        f"[Init] Loaded bench200 (200 roots, N=32 MCTS-64) and puzzles_500 "
        f"({puzzle_meta['n_puzzles']} puzzles, {puzzle_meta['n_player_plies']} plies, "
        f"{puzzle_meta['n_train_overlap']} overlap).",
        flush=True,
    )

    # Strict runtime parity checks (persisted after first full live verification)
    verif_cache = CACHE_DIR / "verification_state.json"
    if verif_cache.exists():
        verification = json.loads(verif_cache.read_text(encoding="utf-8"))
        print("[Verify] Loaded verified live FP32 & trunk-sharing parity checks.", flush=True)
    else:
        verification = _verify_runtime_fp32_and_trunk_parity(
            template_model, base_sd, pln_sd, bench_boards, bench_planes, puzzle_bundle
        )
        _atomic_write_json(verif_cache, verification)

    # Stage 1: bench200 (N=200) nodes=1 + Latent Geometry
    bench_outputs, geom_by_var = _run_bench200_stage(
        template_model, base_sd, pln_sd, bench_planes, batch_size=args.batch_size
    )

    # Write Part 17A + 17C-4 JSON right away!
    interp17a_payload = {
        "experiment": "INTERP #17A — Weight-Diff & Spectral Forensics + Latent Trajectory Geometry",
        "models_compared": {
            "base": "LoopChess-50M (Base, R=8)",
            "pln": "LoopChess-50M-PLN (R=8)",
            "n_variants": len(CANONICAL_INTERP17_VARIANTS),
            "variants": {
                v: {
                    "kind": INTERP17_VARIANT_SPECS[v]["kind"],
                    "graft_groups": list(INTERP17_VARIANT_SPECS[v]["graft_groups"]),
                    "lam": INTERP17_VARIANT_SPECS[v]["lam"],
                    "trunk_family": INTERP17_VARIANT_SPECS[v]["trunk_family"],
                    "description": INTERP17_VARIANT_SPECS[v]["description"],
                }
                for v in CANONICAL_INTERP17_VARIANTS
            },
        },
        "verification": verification,
        "part17a_weight_diff_forensics": forensics,
        "part17c4_latent_geometry_bench200": {
            "n_roots": 200,
            "num_loops": 8,
            "variants": {v: geom_by_var[v] for v in CANONICAL_INTERP17_VARIANTS},
        },
    }
    _atomic_write_json(OUT_DIR / "interp17a_weight_diff_and_geometry.json", interp17a_payload)
    print("  [Saved] results/phase14_interp17/interp17a_weight_diff_and_geometry.json", flush=True)

    # Stage 2: Disjoint Lichess Tactics (N=500, exact multi-ply)
    puzzle_state, puz_done = _run_puzzles500_stage(
        template_model,
        base_sd,
        pln_sd,
        puzzle_bundle,
        batch_size=args.batch_size,
        t_global=t_global,
        max_seconds=float(args.max_seconds),
    )
    if not puz_done:
        print("[EXIT 0 — RESUMABLE] Stage 2 paused cleanly at --max-seconds.", flush=True)
        return

    # Stage 3: Paired MCTS-64 (N=32) + Phase 13 32/32 replay parity
    mcts_state_path = CACHE_DIR / "mcts64_state.json"
    mcts_state: dict[str, dict[str, Any]] = (
        json.loads(mcts_state_path.read_text(encoding="utf-8")) if mcts_state_path.exists() else {}
    )
    if "phase13_mcts64_replay_parity" not in verification:
        verification["phase13_mcts64_replay_parity"] = _replay_and_verify_phase13_mcts64(
            bench_boards, mcts64_indices, mcts_state
        )
        _atomic_write_json(verif_cache, verification)
        _atomic_write_json(mcts_state_path, mcts_state)

    mcts_telemetry, mcts_done = _run_mcts64_stage(
        template_model,
        base_sd,
        pln_sd,
        bench_boards,
        mcts64_indices,
        mcts_state,
        mcts_state_path,
        t_global=t_global,
        max_seconds=float(args.max_seconds),
    )
    if not mcts_done:
        print("[EXIT 0 — RESUMABLE] Stage 3 paused cleanly at --max-seconds.", flush=True)
        return

    # Stage 4: Score ALL nodes=1 (N=200) and MCTS-64 (N=32) moves with verified SF 17.1 depth=12
    print(
        "\n[Stage 4] Scoring all nodes=1 (N=200) and MCTS-64 (N=32) moves with SF 17.1...",
        flush=True,
    )
    all_move_sets: dict[str, dict[int, str]] = {}
    for v in CANONICAL_INTERP17_VARIANTS:
        all_move_sets[f"nodes1::{v}"] = _decode_top1_legal_moves_uci(
            bench_outputs[v]["policy_logits"], bench_boards, bench_legal_masks
        )
        all_move_sets[f"mcts64::{v}"] = {
            idx: str(mcts_state[v][str(idx)]["best_move_uci"]) for idx in mcts64_indices
        }

    scored_moves, sf_name_used, sf_stats = _score_selected_moves_with_sf171(
        bench_rows,
        all_move_sets,
        sf_bin=sf_bin,
        root_sf171_cache=root_sf171_cache,
        move_cache_path=CACHE_DIR / "sf171_move_cploss_cache.json",
        seed_cache_path=PHASE13_SF_MOVE_CACHE,
        depth=int(args.sf_depth),
        threads=int(args.threads),
    )

    # Aggregate Part 17C-1 (nodes=1) and Part 17C-2 (puzzles_500)
    n1_pol = {v: bench_outputs[v]["policy_logits"] for v in CANONICAL_INTERP17_VARIANTS}
    n1_wdl = {v: bench_outputs[v]["wdl_logits"] for v in CANONICAL_INTERP17_VARIANTS}
    n1_cp = {
        v: [scored_moves[f"nodes1::{v}"][i]["cp_loss_clamped"] for i in range(200)]
        for v in CANONICAL_INTERP17_VARIANTS
    }
    n1_match = {
        v: [scored_moves[f"nodes1::{v}"][i]["sf_best_match"] for i in range(200)]
        for v in CANONICAL_INTERP17_VARIANTS
    }
    nodes1_eval = evaluate_interp17_nodes1(
        n1_pol,
        n1_wdl,
        n1_cp,
        n1_match,
        sf_wdl_probs=sf_wdl_probs,
        sf_cp=sf_cp,
        legal_masks=bench_legal_masks,
        sf_best_idx=sf_best_idx,
        n_permutations=10_000,
        n_bootstrap=2_000,
        seed=2026,
    )

    puz_full = {v: puzzle_state[v]["solved_full"] for v in CANONICAL_INTERP17_VARIANTS}
    puz_ply1 = {v: puzzle_state[v]["solved_ply1"] for v in CANONICAL_INTERP17_VARIANTS}
    puzzles_eval = evaluate_interp17_puzzles(
        puz_full,
        puz_ply1,
        n_permutations=10_000,
        n_bootstrap=2_000,
        seed=2026,
    )

    interp17b_payload = {
        "experiment": "INTERP #17B — bench200 nodes=1 (N=200) & Disjoint Lichess Tactics (N=500)",
        "stockfish_oracle": {
            "sf_version": sf_name_used,
            "depth": int(args.sf_depth),
            "move_scoring_cache_stats": sf_stats,
        },
        "puzzle_split_audit": puzzle_meta,
        "part17c1_bench200_nodes1": nodes1_eval,
        "part17c2_disjoint_puzzles500": puzzles_eval,
    }
    _atomic_write_json(OUT_DIR / "interp17b_nodes1_and_puzzles.json", interp17b_payload)
    print("  [Saved] results/phase14_interp17/interp17b_nodes1_and_puzzles.json", flush=True)

    # Aggregate Part 17C-3 (MCTS-64 N=32 + Localization + Pareto Frontier)
    mcts_cp = {
        v: [scored_moves[f"mcts64::{v}"][idx]["cp_loss_clamped"] for idx in mcts64_indices]
        for v in CANONICAL_INTERP17_VARIANTS
    }
    mcts_match = {
        v: [scored_moves[f"mcts64::{v}"][idx]["sf_best_match"] for idx in mcts64_indices]
        for v in CANONICAL_INTERP17_VARIANTS
    }
    mcts64_eval = evaluate_interp17_mcts64_causal(
        mcts_cp,
        mcts_match,
        nodes1_summary=nodes1_eval["variants"],
        puzzles_summary=puzzles_eval["variants"],
        blend50_reference_cp_loss=PHASE13_BLEND50_MCTS64_CP_LOSS,
        n_permutations=10_000,
        n_bootstrap=2_000,
        seed=2026,
    )

    interp17c_payload = {
        "experiment": "INTERP #17C — Paired Gumbel MCTS-64 (N=32) Causal Grafts, Weight Soups & Pareto Frontier",
        "stockfish_oracle": {
            "sf_version": sf_name_used,
            "depth": int(args.sf_depth),
            "move_scoring_cache_stats": sf_stats,
        },
        "mcts64_config": {
            "n_roots": len(mcts64_indices),
            "bench200_indices": [int(i) for i in mcts64_indices],
            "nodes": 64,
            "search_mode": "auto",
            "batch_size": 16,
            "c_puct_init": 1.5,
            "gumbel_m": 16,
            "gumbel_noise": False,
            "seed": 42,
            "use_tt": True,
        },
        "verification": {
            "phase13_mcts64_replay_parity": verification["phase13_mcts64_replay_parity"],
            "mcts_cache_telemetry": mcts_telemetry,
        },
        "part17c3_mcts64_causal": mcts64_eval,
    }
    _atomic_write_json(OUT_DIR / "interp17c_mcts64_causal_graft_and_soup.json", interp17c_payload)
    print(
        "  [Saved] results/phase14_interp17/interp17c_mcts64_causal_graft_and_soup.json", flush=True
    )

    # Update interp17a with final phase13 replay parity in verification block too
    interp17a_payload["verification"] = verification
    _atomic_write_json(OUT_DIR / "interp17a_weight_diff_and_geometry.json", interp17a_payload)

    # Executive Summary JSON (compact 12-model scoreboard across all regimes)
    scoreboard: dict[str, dict[str, Any]] = {}
    for v in CANONICAL_INTERP17_VARIANTS:
        n1_v = nodes1_eval["variants"][v]
        p_v = puzzles_eval["variants"][v]
        m_v = mcts64_eval["variants"][v]
        g_v = geom_by_var[v]
        scoreboard[v] = {
            "kind": INTERP17_VARIANT_SPECS[v]["kind"],
            "graft_groups": list(INTERP17_VARIANT_SPECS[v]["graft_groups"]),
            "lam": INTERP17_VARIANT_SPECS[v]["lam"],
            "trunk_family": INTERP17_VARIANT_SPECS[v]["trunk_family"],
            "nodes1_mean_cp_loss": n1_v["mean_cp_loss"],
            "nodes1_blunder_rate_100cp": n1_v["blunder_rate_100cp"],
            "nodes1_sf_top1_match_rate": n1_v["sf_top1_match_rate"],
            "nodes1_brier_wdl_3class": n1_v["brier_wdl_3class"],
            "nodes1_brier_expected_score": n1_v["brier_expected_score"],
            "nodes1_ece": n1_v["ece"],
            "nodes1_spearman_r_wdl": n1_v["spearman_r_wdl"],
            "nodes1_entropy_mean": n1_v["entropy_mean"],
            "puzzles500_full_acc": p_v["full_solve_acc"],
            "puzzles500_n_solved_full": p_v["n_solved_full"],
            "puzzles500_ply1_acc": p_v["ply1_acc"],
            "mcts64_mean_cp_loss": m_v["mean_cp_loss"],
            "mcts64_n_blunders_100cp": m_v["n_blunders_100cp"],
            "mcts64_sf_top1_match_rate": m_v["sf_top1_match_rate"],
            "geom_cka_vs_base_r8": g_v["cka_vs_base_r8"],
            "geom_board_cosine_vs_base_r8": g_v["mean_board_cosine_vs_base_r8"],
            "geom_relative_l2_vs_base_r8": g_v["relative_l2_vs_base_r8"],
            "geom_contraction_r8_over_r1": g_v["contraction_ratio_r8_over_r1_ratio_of_means"],
            "geom_late_over_early": g_v["late_to_early_velocity_ratio_ratio_of_means"],
        }

    total_wall_s = time.perf_counter() - t_global
    summary_payload = {
        "experiment": "INTERP #17 — Causal Module-Level Weight Surgery & Zero-Gradient Weight-Space Merging",
        "iso_flop_loops": 8,
        "compute_cost_usd": 0.0,
        "wall_clock_seconds": round(total_wall_s, 2),
        "stockfish_oracle": {
            "sf_version": sf_name_used,
            "depth": int(args.sf_depth),
            "move_scoring_cache_stats": sf_stats,
        },
        "verification": verification,
        "part17a_group_drift_summary": {
            g: {
                "param_count": forensics["by_group"][g]["param_count"],
                "param_fraction": forensics["by_group"][g]["param_fraction"],
                "frobenius_diff": forensics["by_group"][g]["frobenius_diff"],
                "relative_drift": forensics["by_group"][g]["relative_drift"],
                "cosine_similarity": forensics["by_group"][g]["cosine_similarity"],
                "effective_rank_param_weighted": forensics["by_group"][g][
                    "effective_rank_param_weighted"
                ],
                "stable_rank_param_weighted": forensics["by_group"][g][
                    "stable_rank_param_weighted"
                ],
            }
            for g in forensics["by_group"]
        },
        "single_module_mcts64_attribution": mcts64_eval["single_module_attribution"],
        "soup_vs_phase13_logit_blend50": mcts64_eval["soup_vs_phase13_logit_blend50"],
        "pareto_frontiers": mcts64_eval["pareto_frontiers"],
        "ranked_by_mcts64_cp_loss": mcts64_eval["ranked_by_mcts64_cp_loss"],
        "scoreboard": scoreboard,
    }
    _atomic_write_json(OUT_DIR / "interp17_summary.json", summary_payload)
    print(f"\n[COMPLETE] INTERP #17 finished in {total_wall_s / 60.0:.2f} min!", flush=True)
    print("  [Saved] results/phase14_interp17/interp17_summary.json", flush=True)

    # Print compact 12-model scoreboard
    print(
        "\nVariant              | N1 CP  | WDL Br | Puz500 | MCTS64 | CKA   | r8/r1",
        flush=True,
    )
    print("-" * 76, flush=True)
    for v in CANONICAL_INTERP17_VARIANTS:
        s = scoreboard[v]
        print(
            f"{v:<20s} | {s['nodes1_mean_cp_loss']:6.2f} | {s['nodes1_brier_wdl_3class']:.4f} | "
            f"{100 * s['puzzles500_full_acc']:5.2f}% | {s['mcts64_mean_cp_loss']:6.2f} | "
            f"{s['geom_cka_vs_base_r8']:.3f} | {s['geom_contraction_r8_over_r1']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
