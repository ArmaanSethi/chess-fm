#!/usr/bin/env python3
"""INTERP #10-v2 Runner: Zero-Gradient Surgical WSP vs. Gradient PLN Fine-Tuning on LoopChess-50M.

Executes a strictly ``$0.00`` CPU-only, zero-gradient scientific comparison on real
``LoopChess-50M`` weights:

1. **Strict Disjoint Split Verification (0.00% overlap)**:
   - Calibration set: ``val_shard.bin[50000 : 50000 + calib_count]`` (``<= 256`` boards).
   - Held-out Eval Set 1: ``data_generation/eval_benchmark_200.jsonl`` (200 positions, legal-masked).
   - Held-out Eval Set 2: ``val_shard.bin[0 : eval_val_count]`` (disjoint held-out Lichess slice).
   - Asserts zero index overlap AND zero board-plane overlap between calibration and eval sets.
2. **Calibration-Only Zero-Gradient Selection**:
   - Extracts late-loop drift subspaces (``svd`` and ``contrast``) and halting-gate logits
     in ONE zero-gradient forward trace on the calibration slice (``torch.no_grad()``).
   - Screens strict ``< 0.2%`` surgical edits (Sparse-Channel Neuron Surgery and Ultra-Sparse
     Core RMSNorm Surgical Damping) plus Low-Rank SVD Projection ablations strictly on
     calibration boards (never peeking at eval sets).
   - Composes the winning ``< 0.2%`` core edit with closed-form Halt-Gate Surgery (513 params =
     0.00126%) and verifies exact total modified scalar entries ``< 0.2%`` via tensor diff.
3. **Controlled 3-Way Head-to-Head Evaluation (+ Ablations)**:
   - Evaluates Baseline ``LoopChess-50M``, Zero-Gradient Surgical WSP (``< 0.2%``), Low-Rank
     SVD Ablation, Halt-Gate-Only Ablation, and Gradient PLN Fine-Tune identically across
     ``R = 1, 2, 4, 8, 12, 16, 32, 64`` using single-pass multi-loop trajectories.
   - Supports stage-resumable caching (``--stage all|subspace|calibrate|eval_base|eval_wsp|
     eval_lowrank|eval_pln|summarize``) under ``<output_dir>/cache/``.
   - Writes structured summary JSON to ``results/phase2_wsp/wsp_vs_pln_summary.json``.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from chessfm.chess_transformer.board_encoding import encode_fen_mode0  # noqa: E402
from chessfm.chess_transformer.data import (  # noqa: E402
    CHESSPOS64_DTYPE,
    _unpack_targets_from_records,
    unpack_chesspos64_to_planes_branchless,
)
from chessfm.chess_transformer.move_vocab import (  # noqa: E402
    MOVE_TO_IDX,
    flip_move_uci,
    legal_move_mask,
)
from chessfm.engine.uci import load_chess_transformer_checkpoint  # noqa: E402
from chessfm.interp.wsp_edit import (  # noqa: E402
    DriftSubspaceResult,
    apply_core_norm_damping,
    apply_drift_projection_edit,
    apply_sparse_channel_drift_surgery,
    assert_disjoint_splits,
    compute_drift_subspaces_pair,
    compute_weight_edit_budget,
    edit_halt_gate_surgery,
    evaluate_loop_sweep_tensors,
    snapshot_state_dict,
)


def parse_loop_list(loops_str: str) -> list[int]:
    """Parse a comma-separated list of positive loop counts into sorted unique integers."""
    vals: list[int] = []
    for tok in loops_str.split(","):
        cleaned = tok.strip()
        if not cleaned:
            continue
        v = int(cleaned)
        if v < 1:
            raise ValueError(f"Loop count must be >= 1, got {v}")
        if v not in vals:
            vals.append(v)
    if not vals:
        raise ValueError(f"Empty loops string: {loops_str!r}")
    return sorted(vals)


def load_val_shard_slice(
    shard_path: str | Path,
    start: int,
    count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load ``[start : start + count]`` from a ``ChessPos64`` binary shard as FP32 planes + moves."""
    path = Path(shard_path)
    if not path.is_file():
        raise FileNotFoundError(f"Validation shard not found: {path}")
    mm = np.memmap(path, dtype=CHESSPOS64_DTYPE, mode="r")
    n_total = int(len(mm))
    end = min(n_total, int(start) + int(count))
    if start < 0 or end <= start:
        raise ValueError(f"Invalid slice [{start}, {end}) for shard length {n_total}")
    records = np.array(mm[start:end], dtype=CHESSPOS64_DTYPE, copy=True)
    del mm
    targets = _unpack_targets_from_records(records)
    planes = unpack_chesspos64_to_planes_branchless(
        torch.from_numpy(records["board_nibbles"].copy()),
        torch.from_numpy(records["meta_flags"].copy()),
        torch.from_numpy(records["ep_square"].copy()),
        torch.from_numpy(records["rule50"].copy()),
    ).float()
    return planes, targets["target_move"].long()


def load_bench200_tensors(
    bench_path: str | Path,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """Load ``eval_benchmark_200.jsonl`` matching Phase 1 / Track 2 canonical flipped encoding."""
    path = Path(bench_path)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark JSONL not found: {path}")

    planes_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    targets_list: list[int] = []
    fens: list[str] = []

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            fen = row.get("fen")
            best_move = row.get("best_move")
            if not fen or not best_move:
                continue
            board = chess.Board(fen)
            key = flip_move_uci(str(best_move)) if board.turn == chess.BLACK else str(best_move)
            best_idx = MOVE_TO_IDX.get(key)
            if best_idx is None:
                continue
            lmask = legal_move_mask(board, flipped=True)
            if not lmask[best_idx]:
                continue
            planes_list.append(encode_fen_mode0(fen, flip_if_black=True))
            masks_list.append(lmask)
            targets_list.append(int(best_idx))
            fens.append(str(fen))

    if not planes_list:
        raise ValueError(f"No valid positions loaded from {path}")

    planes = torch.from_numpy(np.stack(planes_list, axis=0)).float()
    masks = torch.from_numpy(np.stack(masks_list, axis=0)).bool()
    targets = torch.tensor(targets_list, dtype=torch.long)
    return planes, targets, masks, fens


def count_exact_board_plane_overlap(planes_a: torch.Tensor, planes_b: torch.Tensor) -> int:
    """Count exact piece-plane matches (first 12 piece channels) between two encoded board sets."""
    sig_a = {row.tobytes() for row in planes_a[:, :, :12].byte().cpu().numpy()}
    sig_b = [row.tobytes() for row in planes_b[:, :, :12].byte().cpu().numpy()]
    return sum(1 for s in sig_b if s in sig_a)


def _build_candidate_specs(
    base_model: nn.Module,
    drift_svd: DriftSubspaceResult,
    drift_contrast: DriftSubspaceResult,
    *,
    max_sparse_channels: int = 150,
    max_edit_pct: float = 0.2,
) -> list[tuple[str, str, Any]]:
    """Return the deterministic calibration candidate grid (strict <0.2% + low-rank ablations)."""
    n_core = len(base_model.core_blocks)
    return [
        (
            "sparse_svd_k1_proj_m150_l1.0",
            "strict_sparse",
            lambda: apply_sparse_channel_drift_surgery(
                base_model,
                drift_svd,
                num_channels=max_sparse_channels,
                damping_lambda=1.0,
                rank_k=1,
                ranking_mode="late_contrib",
                edit_mode="project",
                max_edit_pct=max_edit_pct,
            ),
        ),
        (
            "sparse_svd_k1_scale_m150_l0.5",
            "strict_sparse",
            lambda: apply_sparse_channel_drift_surgery(
                base_model,
                drift_svd,
                num_channels=max_sparse_channels,
                damping_lambda=0.5,
                rank_k=1,
                ranking_mode="late_contrib",
                edit_mode="scale",
                max_edit_pct=max_edit_pct,
            ),
        ),
        (
            "sparse_contrast_k1_proj_m150_l1.0",
            "strict_sparse",
            lambda: apply_sparse_channel_drift_surgery(
                base_model,
                drift_contrast,
                num_channels=max_sparse_channels,
                damping_lambda=1.0,
                rank_k=1,
                ranking_mode="selectivity",
                edit_mode="project",
                max_edit_pct=max_edit_pct,
            ),
        ),
        (
            "norm2_uniform_l0.05",
            "strict_sparse",
            lambda: apply_core_norm_damping(
                base_model,
                damping_lambda=0.05,
                drift_basis=None,
                target_norms=("norm2",),
            ),
        ),
        (
            "norm2_uniform_l0.10",
            "strict_sparse",
            lambda: apply_core_norm_damping(
                base_model,
                damping_lambda=0.10,
                drift_basis=None,
                target_norms=("norm2",),
            ),
        ),
        (
            "norm12_drift_k1_l0.10",
            "strict_sparse",
            lambda: apply_core_norm_damping(
                base_model,
                damping_lambda=0.10,
                drift_basis=drift_svd.basis[:, :1],
                target_norms=("norm1", "norm2"),
            ),
        ),
        (
            "lowrank_svd_last_ffn_k1_l0.5",
            "low_rank_ablation",
            lambda: apply_drift_projection_edit(
                base_model,
                drift_svd.basis,
                damping_lambda=0.5,
                rank_k=1,
                target_blocks=[-1],
                target_sublayers=("ffn",),
            ),
        ),
        (
            "lowrank_svd_all_both_k1_l0.3",
            "low_rank_ablation",
            lambda: apply_drift_projection_edit(
                base_model,
                drift_svd.basis,
                damping_lambda=0.3,
                rank_k=1,
                target_blocks=list(range(n_core)),
                target_sublayers=("o_proj", "ffn"),
            ),
        ),
        (
            "lowrank_contrast_all_both_k4_l0.3",
            "low_rank_ablation",
            lambda: apply_drift_projection_edit(
                base_model,
                drift_contrast.basis,
                damping_lambda=0.3,
                rank_k=min(4, int(drift_contrast.basis.shape[1])),
                target_blocks=list(range(n_core)),
                target_sublayers=("o_proj", "ffn"),
            ),
        ),
    ]


@torch.no_grad()
def select_best_wsp_on_calibration(
    base_model: nn.Module,
    calib_planes: torch.Tensor,
    calib_targets: torch.Tensor,
    *,
    drift_svd: DriftSubspaceResult,
    drift_contrast: DriftSubspaceResult,
    calib_loops: Sequence[int] = (8, 16, 32),
    halt_horizon: int = 16,
    max_sparse_channels: int = 150,
    max_edit_pct: float = 0.2,
    batch_size: int = 32,
    cache_path: Path | None = None,
    materialize_models: bool = True,
) -> dict[str, Any]:
    """Screen zero-gradient WSP candidates strictly on the calibration split.

    Evaluates strict ``< max_edit_pct`` surgical edits (Sparse-Channel Neuron Surgery and
    Ultra-Sparse Core RMSNorm Surgical Damping) plus Low-Rank SVD Projection ablations,
    selecting the winner strictly by calibration late-loop policy CE (with a stability guard
    against degrading ``R=8`` CE by more than +0.15). Supports incremental JSON caching.
    """
    sorted_loops = sorted(set(int(r) for r in calib_loops))
    r_anchor = 8 if 8 in sorted_loops else sorted_loops[0]
    late_eval_loops = [r for r in sorted_loops if r > r_anchor] or [sorted_loops[-1]]

    cached_data: dict[str, Any] = {}
    if cache_path is not None and cache_path.is_file():
        cached_data = json.loads(cache_path.read_text(encoding="utf-8"))

    if "calib_baseline" in cached_data:
        calib_baseline = cached_data["calib_baseline"]
        base_anchor_ce = float(calib_baseline["calib_anchor_ce"])
    else:
        base_eval = evaluate_loop_sweep_tensors(
            base_model,
            calib_planes,
            calib_targets,
            loops=sorted_loops,
            batch_size=batch_size,
            halt_horizon=halt_horizon,
            dynamics_horizon=max(sorted_loops),
        )
        base_anchor_ce = float(base_eval["results_by_loop"][str(r_anchor)]["policy_ce"])
        base_late_ce = float(
            np.mean([base_eval["results_by_loop"][str(r)]["policy_ce"] for r in late_eval_loops])
        )
        calib_baseline = {
            "anchor_loop": r_anchor,
            "late_loops": late_eval_loops,
            "calib_anchor_ce": round(base_anchor_ce, 6),
            "calib_late_mean_ce": round(base_late_ce, 6),
            "calib_norm_growth_ratio": base_eval["dynamics"]["norm_growth_ratio"],
            "calib_results_by_loop": base_eval["results_by_loop"],
        }
        cached_data["calib_baseline"] = calib_baseline
        cached_data.setdefault("candidates_by_name", {})
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cached_data, indent=2) + "\n", encoding="utf-8")

    specs = _build_candidate_specs(
        base_model,
        drift_svd,
        drift_contrast,
        max_sparse_channels=max_sparse_channels,
        max_edit_pct=max_edit_pct,
    )
    cand_cache: dict[str, dict[str, Any]] = cached_data.setdefault("candidates_by_name", {})
    all_candidates: list[dict[str, Any]] = []
    builders_by_name: dict[str, Any] = {}

    for name, family, builder in specs:
        builders_by_name[name] = builder
        if name in cand_cache:
            entry = cand_cache[name]
            print(
                f"  [calib-cached] {name:35s} | edited={entry['budget']['edited_pct']:.4f}% | "
                f"R{r_anchor}_CE={entry['calib_anchor_ce']:.3f} "
                f"late_CE={entry['calib_late_mean_ce']:.3f} "
                f"NGR={entry['calib_norm_growth_ratio']:.2f}",
                flush=True,
            )
        else:
            t0 = time.perf_counter()
            cand_model, meta = builder()
            ev = evaluate_loop_sweep_tensors(
                cand_model,
                calib_planes,
                calib_targets,
                loops=sorted_loops,
                batch_size=batch_size,
                halt_horizon=halt_horizon,
                dynamics_horizon=max(sorted_loops),
            )
            del cand_model
            gc.collect()
            anchor_ce = float(ev["results_by_loop"][str(r_anchor)]["policy_ce"])
            late_ce = float(
                np.mean([ev["results_by_loop"][str(r)]["policy_ce"] for r in late_eval_loops])
            )
            late_top1 = float(
                np.mean([ev["results_by_loop"][str(r)]["top1_acc"] for r in late_eval_loops])
            )
            anchor_penalty = max(0.0, (anchor_ce - base_anchor_ce) - 0.15) * 10.0
            score_ce = late_ce + anchor_penalty
            entry = {
                "name": name,
                "family": family,
                "calib_anchor_ce": round(anchor_ce, 6),
                "calib_late_mean_ce": round(late_ce, 6),
                "calib_late_mean_top1": round(late_top1, 6),
                "calib_score_ce": round(score_ce, 6),
                "calib_norm_growth_ratio": ev["dynamics"]["norm_growth_ratio"],
                "calib_results_by_loop": ev["results_by_loop"],
                "budget": meta["budget"],
                "meta": {k: v for k, v in meta.items() if k != "budget"},
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            cand_cache[name] = entry
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cached_data, indent=2) + "\n", encoding="utf-8")
            print(
                f"  [calib] {name:35s} | edited={meta['budget']['edited_pct']:.4f}% | "
                f"R{r_anchor}_CE={anchor_ce:.3f} late_CE={late_ce:.3f} "
                f"late_top1={late_top1 * 100:.1f}% NGR={ev['dynamics']['norm_growth_ratio']:.2f} "
                f"({entry['elapsed_sec']:.1f}s)",
                flush=True,
            )
        all_candidates.append(entry)

    sparse_cands = [c for c in all_candidates if c["family"] == "strict_sparse"]
    lowrank_cands = [c for c in all_candidates if c["family"] == "low_rank_ablation"]
    best_sparse_entry = min(sparse_cands, key=lambda c: c["calib_score_ce"])
    best_lowrank_entry = min(lowrank_cands, key=lambda c: c["calib_score_ce"])

    best_sparse_model = (
        builders_by_name[best_sparse_entry["name"]]()[0] if materialize_models else None
    )
    best_lowrank_model = (
        builders_by_name[best_lowrank_entry["name"]]()[0] if materialize_models else None
    )

    return {
        "calib_baseline": calib_baseline,
        "best_sparse_candidate": best_sparse_entry,
        "best_sparse_model": best_sparse_model,
        "best_lowrank_candidate": best_lowrank_entry,
        "best_lowrank_model": best_lowrank_model,
        "builders_by_name": builders_by_name,
        "all_candidates": all_candidates,
    }


def build_three_way_table(
    base_eval: dict[str, Any],
    wsp_eval: dict[str, Any],
    pln_eval: dict[str, Any],
    *,
    loops: Sequence[int],
) -> list[dict[str, Any]]:
    """Build a crisp per-loop 3-way comparison table (Baseline vs. WSP vs. Gradient PLN)."""
    rows: list[dict[str, Any]] = []
    for r in loops:
        k = str(r)
        b = base_eval["results_by_loop"][k]
        w = wsp_eval["results_by_loop"][k]
        p = pln_eval["results_by_loop"][k]

        wsp_delta_pp = round((w["top1_acc"] - b["top1_acc"]) * 100.0, 4)
        pln_delta_pp = round((p["top1_acc"] - b["top1_acc"]) * 100.0, 4)
        recovery_pct = (
            round(100.0 * wsp_delta_pp / pln_delta_pp, 2) if abs(pln_delta_pp) >= 0.05 else None
        )
        rows.append(
            {
                "R": int(r),
                "baseline_top1": b["top1_acc"],
                "wsp_top1": w["top1_acc"],
                "pln_top1": p["top1_acc"],
                "wsp_minus_base_top1_pp": wsp_delta_pp,
                "pln_minus_base_top1_pp": pln_delta_pp,
                "wsp_recovery_of_pln_pct": recovery_pct,
                "baseline_top5": b["top5_acc"],
                "wsp_top5": w["top5_acc"],
                "pln_top5": p["top5_acc"],
                "baseline_ce": b["policy_ce"],
                "wsp_ce": w["policy_ce"],
                "pln_ce": p["policy_ce"],
            }
        )
    return rows


@torch.no_grad()
def evaluate_halt_only_ablation(
    halt_model: nn.Module,
    base_eval: dict[str, Any],
    planes: torch.Tensor,
    *,
    halt_horizon: int = 16,
    batch_size: int = 32,
    verify_backbone_identity: bool = True,
) -> dict[str, Any]:
    """Evaluate Halt-Gate-Only ablation (reusing mathematically identical backbone policy/dynamics)."""
    n_eval = int(planes.shape[0])
    device = next(halt_model.parameters()).device
    halt_model.eval()
    halt_r = int(halt_horizon)

    halt_depth_sum = 0.0
    halt_prob_sum = np.zeros(halt_r, dtype=np.float64)
    mass_9_16_sum = 0.0
    mass_12_16_sum = 0.0

    for start in range(0, n_eval, max(1, batch_size)):
        xb = planes[start : min(n_eval, start + max(1, batch_size))].to(device)
        e = halt_model.forward_prelude(xb)
        h = e
        states: list[torch.Tensor] = []
        for step_idx in range(halt_r):
            h = halt_model.forward_core_step(h, e, loop_idx=step_idx)
            states.append(h)
        stacked = torch.stack(states, dim=1)
        hp, _ = halt_model.halting_gate(stacked)
        hp_f = hp.float()
        steps = torch.arange(1, halt_r + 1, device=hp_f.device, dtype=torch.float32).unsqueeze(0)
        halt_depth_sum += float((hp_f * steps).sum(dim=-1).sum().item())
        halt_prob_sum += hp_f.sum(dim=0).cpu().numpy()
        if halt_r > 8:
            mass_9_16_sum += float(hp_f[:, 8:].sum(dim=-1).sum().item())
        if halt_r > 11:
            mass_12_16_sum += float(hp_f[:, 11:].sum(dim=-1).sum().item())

    out = copy.deepcopy(base_eval)
    out["halting"] = {
        "halt_horizon": halt_r,
        "mean_halt_depth": round(halt_depth_sum / n_eval, 6),
        "mass_9_16": round(mass_9_16_sum / n_eval, 6),
        "mass_12_16": round(mass_12_16_sum / n_eval, 6),
        "mean_halt_probs": [round(float(v / n_eval), 5) for v in halt_prob_sum],
    }
    out["backbone_identical_to_baseline"] = bool(verify_backbone_identity)
    return out


def _save_drift_pair(
    path: Path, drift_svd: DriftSubspaceResult, drift_contrast: DriftSubspaceResult
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"svd": drift_svd, "contrast": drift_contrast}, path)


def _load_drift_pair(path: Path) -> tuple[DriftSubspaceResult, DriftSubspaceResult]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload["svd"], payload["contrast"]


def _combine_chunk_results(chunk_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine exact per-chunk ``evaluate_loop_sweep_tensors`` outputs via position-weighted sums."""
    if not chunk_results:
        raise ValueError("chunk_results must be non-empty.")
    total_pos = sum(int(c["num_positions"]) for c in chunk_results)
    evaluated_loops = list(chunk_results[0]["evaluated_loops"])

    results_by_loop: dict[str, dict[str, Any]] = {}
    for r in evaluated_loops:
        k = str(r)
        top1_sum = sum(
            c["results_by_loop"][k]["top1_acc"] * c["num_positions"] for c in chunk_results
        )
        top5_sum = sum(
            c["results_by_loop"][k]["top5_acc"] * c["num_positions"] for c in chunk_results
        )
        ce_sum = sum(
            c["results_by_loop"][k]["policy_ce"] * c["num_positions"] for c in chunk_results
        )
        results_by_loop[k] = {
            "num_loops": int(r),
            "num_positions": total_pos,
            "top1_acc": round(top1_sum / total_pos, 6),
            "top5_acc": round(top5_sum / total_pos, 6),
            "policy_ce": round(ce_sum / total_pos, 6),
        }

    dyn_r = int(chunk_results[0]["dynamics"]["dynamics_horizon"])
    ngr_sum = sum(c["dynamics"]["norm_growth_ratio"] * c["num_positions"] for c in chunk_results)
    delta_vecs = [
        np.asarray(c["dynamics"]["mean_step_deltas"], dtype=np.float64) * c["num_positions"]
        for c in chunk_results
    ]
    norm_vecs = [
        np.asarray(c["dynamics"]["mean_state_norms"], dtype=np.float64) * c["num_positions"]
        for c in chunk_results
    ]
    mean_deltas = (np.sum(delta_vecs, axis=0) / total_pos).tolist()
    mean_norms = (np.sum(norm_vecs, axis=0) / total_pos).tolist()
    late_slice = mean_deltas[8:] if len(mean_deltas) > 8 else mean_deltas
    dynamics = {
        "dynamics_horizon": dyn_r,
        "norm_growth_ratio": round(ngr_sum / total_pos, 6),
        "mean_late_step_delta": round(float(np.mean(late_slice)), 4),
        "final_step_delta": round(float(mean_deltas[-1]), 4),
        "mean_step_deltas": [round(float(v), 3) for v in mean_deltas],
        "mean_state_norms": [round(float(v), 3) for v in mean_norms],
    }

    halting: dict[str, Any] | None = None
    if chunk_results[0].get("halting") is not None:
        halt_r = int(chunk_results[0]["halting"]["halt_horizon"])
        hd_sum = sum(c["halting"]["mean_halt_depth"] * c["num_positions"] for c in chunk_results)
        m9_sum = sum(c["halting"]["mass_9_16"] * c["num_positions"] for c in chunk_results)
        m12_sum = sum(c["halting"]["mass_12_16"] * c["num_positions"] for c in chunk_results)
        hp_vecs = [
            np.asarray(c["halting"]["mean_halt_probs"], dtype=np.float64) * c["num_positions"]
            for c in chunk_results
        ]
        hp_mean = (np.sum(hp_vecs, axis=0) / total_pos).tolist()
        halting = {
            "halt_horizon": halt_r,
            "mean_halt_depth": round(hd_sum / total_pos, 6),
            "mass_9_16": round(m9_sum / total_pos, 6),
            "mass_12_16": round(m12_sum / total_pos, 6),
            "mean_halt_probs": [round(float(v), 5) for v in hp_mean],
        }

    return {
        "num_positions": total_pos,
        "evaluated_loops": evaluated_loops,
        "results_by_loop": results_by_loop,
        "halting": halting,
        "dynamics": dynamics,
    }


def _eval_dataset_chunked(
    label: str,
    dataset_tag: str,
    mdl: nn.Module,
    planes: torch.Tensor,
    targets: torch.Tensor,
    cache_dir: Path,
    *,
    eval_loops: list[int],
    batch_size: int,
    chunk_size: int = 64,
    legal_masks: torch.Tensor | None = None,
    chunk_budget: list[int] | None = None,
) -> dict[str, Any] | None:
    """Evaluate a dataset in resumable chunks of ``chunk_size`` boards with exact aggregation."""
    n_total = int(planes.shape[0])
    chunks_dir = cache_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunk_results: list[dict[str, Any]] = []

    for start in range(0, n_total, max(1, chunk_size)):
        end = min(n_total, start + max(1, chunk_size))
        chunk_file = chunks_dir / f"{dataset_tag}_{start:04d}_{end:04d}.json"
        if chunk_file.is_file():
            cached = json.loads(chunk_file.read_text(encoding="utf-8"))
            if cached.get("evaluated_loops") == eval_loops and cached.get("num_positions") == (
                end - start
            ):
                chunk_results.append(cached)
                continue

        if chunk_budget is not None and chunk_budget[0] <= 0:
            print(
                f"    [{label}] pausing before {dataset_tag} [{start}:{end}/{n_total}] "
                f"(max_new_chunks reached; cached chunks preserved)",
                flush=True,
            )
            return None

        t0 = time.perf_counter()
        sub_masks = legal_masks[start:end] if legal_masks is not None else None
        res = evaluate_loop_sweep_tensors(
            mdl,
            planes[start:end],
            targets[start:end],
            loops=eval_loops,
            batch_size=batch_size,
            halt_horizon=16,
            dynamics_horizon=min(32, max(eval_loops)),
            legal_masks=sub_masks,
        )
        chunk_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        chunk_results.append(res)
        if chunk_budget is not None:
            chunk_budget[0] -= 1
        print(
            f"    [{label}] {dataset_tag} [{start}:{end}/{n_total}] "
            f"R8={res['results_by_loop']['8']['top1_acc'] * 100:.1f}% "
            f"R32={res['results_by_loop']['32']['top1_acc'] * 100:.1f}% "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    return _combine_chunk_results(chunk_results)


def _eval_and_cache_pair(
    label: str,
    model_key: str,
    mdl: nn.Module,
    cache_dir: Path,
    *,
    bench_planes: torch.Tensor,
    bench_targets: torch.Tensor,
    bench_masks: torch.Tensor,
    eval_val_planes: torch.Tensor,
    eval_val_targets: torch.Tensor,
    eval_loops: list[int],
    batch_size: int,
    chunk_size: int = 64,
    chunk_budget: list[int] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    val_tag = f"n{len(eval_val_planes)}"
    cache_file = cache_dir / f"eval_{model_key}_{val_tag}.json"
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if (
            cached.get("eval_val_count") == len(eval_val_planes)
            and cached.get("evaluated_loops") == eval_loops
        ):
            print(f"  [eval-cached] {label:22s} loaded from {cache_file.name}", flush=True)
            return cached["bench200"], cached["val_shard"]

    t0 = time.perf_counter()
    b_res = _eval_dataset_chunked(
        label,
        f"{model_key}_bench200",
        mdl,
        bench_planes,
        bench_targets,
        cache_dir,
        eval_loops=eval_loops,
        batch_size=batch_size,
        chunk_size=chunk_size,
        legal_masks=bench_masks,
        chunk_budget=chunk_budget,
    )
    if b_res is None:
        return None, None
    v_res = _eval_dataset_chunked(
        label,
        f"{model_key}_val",
        mdl,
        eval_val_planes,
        eval_val_targets,
        cache_dir,
        eval_loops=eval_loops,
        batch_size=batch_size,
        chunk_size=chunk_size,
        legal_masks=None,
        chunk_budget=chunk_budget,
    )
    if v_res is None:
        return None, None
    elapsed = round(time.perf_counter() - t0, 2)
    cache_file.write_text(
        json.dumps(
            {
                "label": label,
                "eval_val_count": len(eval_val_planes),
                "evaluated_loops": eval_loops,
                "elapsed_sec": elapsed,
                "bench200": b_res,
                "val_shard": v_res,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"  [eval] {label:22s} done in {elapsed:.1f}s | "
        f"val R8={v_res['results_by_loop']['8']['top1_acc'] * 100:.2f}% "
        f"R16={v_res['results_by_loop']['16']['top1_acc'] * 100:.2f}% "
        f"R32={v_res['results_by_loop']['32']['top1_acc'] * 100:.2f}% "
        f"R64={v_res['results_by_loop']['64']['top1_acc'] * 100:.2f}% | "
        f"E[R]={v_res['halting']['mean_halt_depth']:.2f} "
        f"NGR={v_res['dynamics']['norm_growth_ratio']:.2f}",
        flush=True,
    )
    return b_res, v_res


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="INTERP #10-v2: Zero-Gradient Surgical WSP vs. Gradient PLN on LoopChess-50M"
    )
    parser.add_argument("--baseline-ckpt", default="checkpoints/prod_loop_50m/loop_50m.safetensors")
    parser.add_argument(
        "--pln-ckpt", default="checkpoints/prod_loop_50m_pln/loop_50m_pln.safetensors"
    )
    parser.add_argument("--val-shard", default="/tmp/val_shard.bin")
    parser.add_argument("--eval-bench200", default="data_generation/eval_benchmark_200.jsonl")
    parser.add_argument("--calib-start", type=int, default=50_000)
    parser.add_argument("--calib-count", type=int, default=256)
    parser.add_argument("--calib-screen-count", type=int, default=64)
    parser.add_argument("--eval-val-start", type=int, default=0)
    parser.add_argument("--eval-val-count", type=int, default=512)
    parser.add_argument("--loops", default="1,2,4,8,12,16,32,64")
    parser.add_argument("--calib-loops", default="8,16,32")
    parser.add_argument("--halt-temp-scale", type=float, default=0.35)
    parser.add_argument("--halt-target-depth", type=float, default=8.35)
    parser.add_argument("--max-sparse-channels", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--max-new-chunks", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output-dir", default="results/phase2_wsp")
    parser.add_argument(
        "--stage",
        default="all",
        choices=[
            "all",
            "subspace",
            "calibrate",
            "eval_base",
            "eval_wsp",
            "eval_lowrank",
            "eval_pln",
            "summarize",
        ],
    )
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    n_threads = max(1, int(args.threads))
    torch.set_num_threads(n_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    device = torch.device("cpu")
    eval_loops = parse_loop_list(args.loops)
    calib_loops = parse_loop_list(args.calib_loops)
    out_dir = Path(args.output_dir)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & verify strictly disjoint data splits (0.00% overlap)
    print("=== [1/5] Loading & Verifying Strictly Disjoint Splits ===", flush=True)
    disjoint_info = assert_disjoint_splits(
        (args.calib_start, args.calib_start + args.calib_count),
        (args.eval_val_start, args.eval_val_start + args.eval_val_count),
    )
    calib_planes, calib_targets = load_val_shard_slice(
        args.val_shard, args.calib_start, args.calib_count
    )
    eval_val_planes, eval_val_targets = load_val_shard_slice(
        args.val_shard, args.eval_val_start, args.eval_val_count
    )
    bench_planes, bench_targets, bench_masks, _ = load_bench200_tensors(args.eval_bench200)

    overlap_calib_val = count_exact_board_plane_overlap(calib_planes, eval_val_planes)
    overlap_calib_bench = count_exact_board_plane_overlap(calib_planes, bench_planes)
    disjoint_info["calib_vs_eval_val_plane_overlap"] = overlap_calib_val
    disjoint_info["calib_vs_bench200_plane_overlap"] = overlap_calib_bench
    if overlap_calib_val > 0 or overlap_calib_bench > 0:
        raise RuntimeError(
            f"Board-plane overlap detected: calib_vs_val={overlap_calib_val}, "
            f"calib_vs_bench200={overlap_calib_bench}"
        )
    print(
        f"  Disjoint verified: calib=[{args.calib_start}:{args.calib_start + args.calib_count}] "
        f"({len(calib_planes)} boards), eval_val=[{args.eval_val_start}:{args.eval_val_start + args.eval_val_count}] "
        f"({len(eval_val_planes)} boards), bench200={len(bench_planes)} boards | overlap=0",
        flush=True,
    )

    base_model = load_chess_transformer_checkpoint(
        args.baseline_ckpt,
        preset="loop_50m",
        looped=True,
        loop_regime="ouro_halt",
        device=device,
    )
    base_model.eval()
    base_state = snapshot_state_dict(base_model)

    # 2. Subspace extraction (cached single-pass for both SVD & Contrast)
    drift_cache = cache_dir / f"drift_pair_c{len(calib_planes)}.pt"
    if drift_cache.is_file():
        drift_svd, drift_contrast = _load_drift_pair(drift_cache)
        print(f"  [subspace-cached] loaded {drift_cache.name}", flush=True)
    else:
        print(
            f"=== [2/5] Extracting Calibration Drift Subspaces ({len(calib_planes)} boards) ===",
            flush=True,
        )
        t_sub = time.perf_counter()
        drift_svd, drift_contrast = compute_drift_subspaces_pair(
            base_model,
            calib_planes,
            rank_k=8,
            early_range=(0, 8),
            late_range=(8, 16),
            batch_size=args.batch_size,
        )
        _save_drift_pair(drift_cache, drift_svd, drift_contrast)
        print(
            f"  Subspaces extracted in {time.perf_counter() - t_sub:.1f}s | "
            f"SVD top-8 late={drift_svd.late_variance_explained * 100:.2f}% "
            f"({drift_svd.late_to_early_ratio:.2f}x) | "
            f"Contrast top-8 late={drift_contrast.late_variance_explained * 100:.2f}% "
            f"({drift_contrast.late_to_early_ratio:.2f}x)",
            flush=True,
        )
    if args.stage == "subspace":
        return {"stage": "subspace", "svd": drift_svd.summary_dict()}

    # 3. Calibration-only hyperparameter screening (incrementally cached!)
    n_screen = min(len(calib_planes), int(args.calib_screen_count))
    calib_cache = cache_dir / f"calib_screen_n{n_screen}.json"
    print(
        f"=== [3/5] Calibration-Only Candidate Selection ({n_screen} calib boards) ===",
        flush=True,
    )
    calib_sel = select_best_wsp_on_calibration(
        base_model,
        calib_planes[:n_screen],
        calib_targets[:n_screen],
        drift_svd=drift_svd,
        drift_contrast=drift_contrast,
        calib_loops=calib_loops,
        halt_horizon=16,
        max_sparse_channels=args.max_sparse_channels,
        max_edit_pct=0.2,
        batch_size=args.batch_size,
        cache_path=calib_cache,
        materialize_models=False,
    )
    builders_by_name = calib_sel["builders_by_name"]
    best_sparse_name = calib_sel["best_sparse_candidate"]["name"]
    best_lowrank_name = calib_sel["best_lowrank_candidate"]["name"]

    def _build_wsp_combined() -> tuple[nn.Module, dict[str, Any]]:
        sparse_model, _ = builders_by_name[best_sparse_name]()
        wsp_halt_cache = cache_dir / f"wsp_halt_info_n{n_screen}.json"
        if wsp_halt_cache.is_file():
            wsp_h_info = json.loads(wsp_halt_cache.read_text(encoding="utf-8"))
            comb_model, _ = edit_halt_gate_surgery(
                sparse_model,
                temp_scale=float(wsp_h_info["temp_scale"]),
                bias_shift=float(wsp_h_info["bias_shift"]),
                max_loops=16,
                inplace=True,
            )
        else:
            comb_model, wsp_h_info = edit_halt_gate_surgery(
                sparse_model,
                calib_planes=calib_planes[:n_screen],
                temp_scale=args.halt_temp_scale,
                target_mean_depth=args.halt_target_depth,
                max_loops=16,
                inplace=True,
            )
            wsp_halt_cache.write_text(json.dumps(wsp_h_info, indent=2) + "\n", encoding="utf-8")
        return comb_model, wsp_h_info

    # Verify combined WSP budget (< 0.2%) and cache halt info; keep peak RAM < 1.2 GB
    wsp_combined_model, wsp_halt_info = _build_wsp_combined()
    wsp_combined_budget = compute_weight_edit_budget(base_state, wsp_combined_model)
    if not wsp_combined_budget.within_0p2_pct_budget:
        raise RuntimeError(
            f"Combined WSP edit exceeded 0.2% budget: {wsp_combined_budget.edited_pct:.4f}%"
        )
    print(
        f"  Winner (<0.2%): {best_sparse_name} + Halt-Gate | "
        f"edited={wsp_combined_budget.edited_params:,}/{wsp_combined_budget.total_params:,} "
        f"({wsp_combined_budget.edited_pct:.5f}%)",
        flush=True,
    )
    if args.stage != "eval_wsp":
        del wsp_combined_model
        gc.collect()
    else:
        wsp_model_for_eval = wsp_combined_model

    lowrank_budget_dict = dict(calib_sel["best_lowrank_candidate"]["budget"])
    del base_state
    gc.collect()

    if args.stage == "calibrate":
        return {"stage": "calibrate", "combined_budget": wsp_combined_budget.to_dict()}

    # 4. Held-out evaluations (chunk-cached per chunk_size boards; <= 2 models in RAM!)
    chunk_budget = [int(args.max_new_chunks)] if int(args.max_new_chunks) > 0 else None

    if args.stage in ("all", "eval_base", "summarize"):
        bench_base, val_base = _eval_and_cache_pair(
            "Baseline (R_train=8)",
            "base",
            base_model,
            cache_dir,
            bench_planes=bench_planes,
            bench_targets=bench_targets,
            bench_masks=bench_masks,
            eval_val_planes=eval_val_planes,
            eval_val_targets=eval_val_targets,
            eval_loops=eval_loops,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            chunk_budget=chunk_budget,
        )
        if bench_base is None:
            return {"stage": args.stage, "paused": True}
        if args.stage == "eval_base":
            return {"stage": "eval_base", "val_shard": val_base}

    if args.stage in ("all", "eval_wsp", "summarize"):
        if args.stage != "eval_wsp":
            wsp_model_for_eval, _ = _build_wsp_combined()
        bench_wsp, val_wsp = _eval_and_cache_pair(
            "WSP (<0.2% 0-grad)",
            "wsp",
            wsp_model_for_eval,
            cache_dir,
            bench_planes=bench_planes,
            bench_targets=bench_targets,
            bench_masks=bench_masks,
            eval_val_planes=eval_val_planes,
            eval_val_targets=eval_val_targets,
            eval_loops=eval_loops,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            chunk_budget=chunk_budget,
        )
        del wsp_model_for_eval
        gc.collect()
        if bench_wsp is None:
            return {"stage": args.stage, "paused": True}
        if args.stage == "eval_wsp":
            return {"stage": "eval_wsp", "val_shard": val_wsp}

    if args.stage in ("all", "eval_lowrank", "summarize"):
        lowrank_model, _ = builders_by_name[best_lowrank_name]()
        bench_lowrank, val_lowrank = _eval_and_cache_pair(
            "WSP Low-Rank Ablation",
            "lowrank",
            lowrank_model,
            cache_dir,
            bench_planes=bench_planes,
            bench_targets=bench_targets,
            bench_masks=bench_masks,
            eval_val_planes=eval_val_planes,
            eval_val_targets=eval_val_targets,
            eval_loops=eval_loops,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            chunk_budget=chunk_budget,
        )
        del lowrank_model
        gc.collect()
        if bench_lowrank is None:
            return {"stage": args.stage, "paused": True}
        if args.stage == "eval_lowrank":
            return {"stage": "eval_lowrank", "val_shard": val_lowrank}

    # Exact Halt-Gate-Only ablation (run & cache while base_model is in RAM, before loading PLN!)
    halt_only_info: dict[str, Any] = {}
    if args.stage in ("all", "summarize"):
        halt_only_model, halt_only_info = edit_halt_gate_surgery(
            base_model,
            calib_logits=drift_svd.halt_logits,
            temp_scale=args.halt_temp_scale,
            target_mean_depth=args.halt_target_depth,
            max_loops=16,
        )
        halt_cache_file = cache_dir / f"eval_halt_only_n{len(eval_val_planes)}.json"
        if halt_cache_file.is_file():
            cached_h = json.loads(halt_cache_file.read_text(encoding="utf-8"))
            bench_halt_only = cached_h["bench200"]
            val_halt_only = cached_h["val_shard"]
            print(
                f"  [eval-cached] {'Halt-Gate-Only':22s} loaded from {halt_cache_file.name}",
                flush=True,
            )
        else:
            with torch.no_grad():
                diff_check = (
                    (
                        base_model(bench_planes[:4], num_loops=8)["policy_logits"]
                        - halt_only_model(bench_planes[:4], num_loops=8)["policy_logits"]
                    )
                    .abs()
                    .max()
                    .item()
                )
            if diff_check != 0.0:
                raise RuntimeError(f"Halt-gate-only edit altered policy logits by {diff_check}")
            bench_halt_only = evaluate_halt_only_ablation(
                halt_only_model,
                bench_base,
                bench_planes,
                halt_horizon=16,
                batch_size=args.batch_size,
            )
            val_halt_only = evaluate_halt_only_ablation(
                halt_only_model,
                val_base,
                eval_val_planes,
                halt_horizon=16,
                batch_size=args.batch_size,
            )
            halt_cache_file.write_text(
                json.dumps({"bench200": bench_halt_only, "val_shard": val_halt_only}, indent=2)
                + "\n",
                encoding="utf-8",
            )
        del halt_only_model
    del base_model
    gc.collect()

    if args.stage in ("all", "eval_pln", "summarize"):
        pln_model = load_chess_transformer_checkpoint(
            args.pln_ckpt,
            preset="loop_50m",
            looped=True,
            loop_regime="ouro_halt",
            device=device,
        )
        pln_model.eval()
        bench_pln, val_pln = _eval_and_cache_pair(
            "Gradient PLN (H100)",
            "pln",
            pln_model,
            cache_dir,
            bench_planes=bench_planes,
            bench_targets=bench_targets,
            bench_masks=bench_masks,
            eval_val_planes=eval_val_planes,
            eval_val_targets=eval_val_targets,
            eval_loops=eval_loops,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            chunk_budget=chunk_budget,
        )
        del pln_model
        gc.collect()
        if bench_pln is None:
            return {"stage": args.stage, "paused": True}
        if args.stage == "eval_pln":
            return {"stage": "eval_pln", "val_shard": val_pln}

    summary = {
        "experiment": "INTERP #10-v2: Zero-Gradient Surgical WSP vs. Gradient PLN on LoopChess-50M",
        "cost_usd": 0.0,
        "device": "cpu",
        "gradients_used": 0,
        "baseline_ckpt": str(args.baseline_ckpt),
        "pln_ckpt": str(args.pln_ckpt),
        "val_shard": str(args.val_shard),
        "eval_bench200": str(args.eval_bench200),
        "disjoint_split_verification": disjoint_info,
        "evaluated_loops": eval_loops,
        "drift_subspaces": {
            "svd": drift_svd.summary_dict(),
            "contrast": drift_contrast.summary_dict(),
        },
        "calibration_selection": {
            "calib_count_subspace": len(calib_planes),
            "calib_count_screening": n_screen,
            "calib_baseline": calib_sel["calib_baseline"],
            "selected_strict_sparse": calib_sel["best_sparse_candidate"],
            "selected_lowrank_ablation": calib_sel["best_lowrank_candidate"],
            "all_candidates": calib_sel["all_candidates"],
        },
        "edits": {
            "wsp_strict_combined": {
                "core_edit_name": calib_sel["best_sparse_candidate"]["name"],
                "halt_gate_edit": wsp_halt_info,
                "combined_budget": wsp_combined_budget.to_dict(),
            },
            "halt_gate_only_ablation": halt_only_info,
            "low_rank_svd_ablation": {
                "name": calib_sel["best_lowrank_candidate"]["name"],
                "budget": lowrank_budget_dict,
            },
        },
        "eval_benchmark_200": {
            "three_way_table": build_three_way_table(
                bench_base, bench_wsp, bench_pln, loops=eval_loops
            ),
            "baseline": bench_base,
            "wsp_strict_0p2pct": bench_wsp,
            "wsp_halt_only_ablation": bench_halt_only,
            "wsp_lowrank_ablation": bench_lowrank,
            "gradient_pln": bench_pln,
        },
        "eval_val_shard": {
            "slice": [args.eval_val_start, args.eval_val_start + len(eval_val_planes)],
            "num_positions": len(eval_val_planes),
            "three_way_table": build_three_way_table(val_base, val_wsp, val_pln, loops=eval_loops),
            "baseline": val_base,
            "wsp_strict_0p2pct": val_wsp,
            "wsp_halt_only_ablation": val_halt_only,
            "wsp_lowrank_ablation": val_lowrank,
            "gradient_pln": val_pln,
        },
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
    }

    out_path = out_dir / "wsp_vs_pln_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete INTERP #10-v2 report -> {out_path} ({summary['total_elapsed_sec']}s)")
    return summary


if __name__ == "__main__":
    main()
