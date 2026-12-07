#!/usr/bin/env python3
"""Controlled Before-vs-After Evaluation Suite for LoopChess-50M Randomized-Horizon (PLN) Fine-Tune.

Compares a baseline fixed-horizon ``LoopChess-50M`` checkpoint against a randomized-horizon
(PLN) fine-tuned checkpoint across four exact, oracle-verified benchmarks:

1. **Held-out ``val_shard.bin`` E7 Extrapolation Sweep** across ``R = 1, 2, 4, 8, 12, 16, 24, 32, 64``
   on ``20,000`` held-out Lichess positions (plus the exact Phase-1-matched ``2,048``-position slice),
   reporting policy ``top1_acc``, ``top3_acc``, ``top5_acc``, ``mean_policy_nll``, ``wdl_acc``,
   ``mean_wdl_loss``, and Ouro expected halting depth ``E[R]`` (using exact single-pass
   trajectory reuse verified against direct ``model(x, num_loops=r)``).
2. **``eval_benchmark_200.jsonl`` E7 Extrapolation Sweep** across ``R = 1, 2, 4, 8, 12, 16, 24, 32, 64``
   in exact FP32 (directly comparable to Phase 1 ``e7_loop_extrapolation.json``).
3. **DeepMind 10,000-Puzzle Tactical Benchmark** (exact-sequence match, any-checkmate counts,
   1D logistic MLE puzzle Elo, and overlap-disjoint reporting) across ``R = 1, 4, 8, 12, 16, 32``
   for the PLN model and ``R = 8, 16, 32`` for the baseline.
4. **Real-Weight Looped Mechanistic Interpretability Delta** (``INTERP #5-v2``, ``#6-v2``,
   ``#7a-v2``, ``#7b-v2``, ``#7c-v2``) across ``r = 1..32`` measuring fixed-point contraction
   ``||h_{r+1} - h_r||``, norm growth ratio, Virtual-Unrolling Jacobian transport profile,
   loop logit lens, and PV-square AUROC.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from chessfm.chess_transformer.data import (  # noqa: E402
    CHESSPOS64_DTYPE,
    _unpack_targets_from_records,
    unpack_chesspos64_to_planes_branchless,
)
from chessfm.engine.uci import load_chess_transformer_checkpoint, resolve_torch_device  # noqa: E402
from chessfm.eval.puzzles import (  # noqa: E402
    DEFAULT_PUZZLES_CSV,
    download_deepmind_puzzles,
    evaluate_model_on_puzzles,
    load_puzzles_csv,
)
from scripts.run_v2_eval_and_interp import (  # noqa: E402
    _write_json,
    load_eval_positions,
    parse_loop_list,
    run_e7_loop_extrapolation,
    run_loop_interp_v2,
)


def _halt_probs_from_hazards(hazards: torch.Tensor, num_steps: int) -> torch.Tensor:
    """Compute Ouro geometric halting distribution ``(B, num_steps)`` from per-step hazards."""
    h = hazards[:, :num_steps].float()
    batch_size = h.shape[0]
    remaining = torch.ones(batch_size, device=h.device, dtype=torch.float32)
    probs: list[torch.Tensor] = []
    for r in range(num_steps):
        if r == num_steps - 1:
            probs.append(remaining)
        else:
            p_r = remaining * h[:, r]
            probs.append(p_r)
            remaining = remaining * (1.0 - h[:, r])
    return torch.stack(probs, dim=1)


def run_single_pass_val_shard_sweep(
    model: nn.Module,
    val_shard_path: str | Path,
    *,
    loops: list[int],
    device: torch.device,
    max_positions: int = 20_000,
    batch_size: int = 256,
    amp_bf16: bool = True,
    verify_parity: bool = True,
) -> dict[str, Any]:
    """Evaluate all requested loop counts in ONE ``max(loops)`` core trajectory pass per batch.

    For ``ouro_halt`` / standard recurrent cores, ``h_r`` at loop ``r`` is independent of the
    total loop horizon ``R >= r``. Running ``max(loops)`` core steps once and evaluating
    ``forward_coda(h_r)`` at each requested ``r`` is mathematically identical to separate
    ``model(x, num_loops=r)`` calls while saving ~2.5x FLOPs.
    """
    shard_path = Path(val_shard_path)
    if not shard_path.is_file():
        raise FileNotFoundError(f"ChessPos64 validation shard not found: {shard_path}")

    sorted_loops = sorted(set(int(r) for r in loops))
    if not sorted_loops or sorted_loops[0] < 1:
        raise ValueError(f"Invalid loops: {loops!r}")
    max_r = sorted_loops[-1]
    loop_set = set(sorted_loops)

    mm = np.memmap(shard_path, dtype=CHESSPOS64_DTYPE, mode="r")
    n_total = int(len(mm))
    n_eval = min(int(max_positions), n_total)
    if n_eval <= 0:
        raise ValueError(f"Validation shard {shard_path} contains no records.")

    records = np.array(mm[:n_eval], dtype=CHESSPOS64_DTYPE, copy=True)
    del mm

    targets = _unpack_targets_from_records(records)
    board_nibbles = torch.from_numpy(records["board_nibbles"].copy())
    meta_flags = torch.from_numpy(records["meta_flags"].copy())
    ep_square = torch.from_numpy(records["ep_square"].copy())
    rule50 = torch.from_numpy(records["rule50"].copy())
    depths = records["depth_and_src"][:, 0].astype(np.float64)

    use_bf16 = bool(amp_bf16 and device.type == "cuda")
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else contextlib.nullcontext()
    )

    stats: dict[int, dict[str, float]] = {
        r: {
            "top1_hits": 0.0,
            "top3_hits": 0.0,
            "top5_hits": 0.0,
            "wdl_hits": 0.0,
            "policy_nll_sum": 0.0,
            "wdl_loss_sum": 0.0,
            "halt_depth_sum": 0.0,
            "halt_count": 0.0,
        }
        for r in sorted_loops
    }
    halt_prob_sums: dict[int, np.ndarray] = {
        r: np.zeros(r, dtype=np.float64) for r in sorted_loops if r <= 32
    }

    was_training = model.training
    model.eval()
    parity_max_diff: float | None = None
    t0 = time.perf_counter()

    try:
        has_halt_gate = getattr(model, "halting_gate", None) is not None
        with torch.inference_mode():
            for start in range(0, n_eval, max(1, batch_size)):
                end = min(n_eval, start + max(1, batch_size))
                xb = unpack_chesspos64_to_planes_branchless(
                    board_nibbles[start:end].to(device),
                    meta_flags[start:end].to(device),
                    ep_square[start:end].to(device),
                    rule50[start:end].to(device),
                )
                tb = targets["target_move"][start:end].to(device)
                wdl_t = targets["wdl_targets"][start:end].to(device)

                with autocast_ctx:
                    e = model.forward_prelude(xb)
                    h = e
                    states_after_core: list[torch.Tensor] = []
                    outputs_by_r: dict[int, dict[str, torch.Tensor]] = {}
                    for step_idx in range(max_r):
                        h = model.forward_core_step(h, e, loop_idx=step_idx)
                        r_num = step_idx + 1
                        if has_halt_gate:
                            states_after_core.append(h)
                        if r_num in loop_set:
                            outputs_by_r[r_num] = model.forward_coda(h)

                    hazards_all: torch.Tensor | None = None
                    if has_halt_gate and states_after_core:
                        stacked = torch.stack(states_after_core, dim=1)
                        hazards_all = model.halting_gate._hazard_from_state(stacked)

                # Runtime mathematical parity assertion on the very first batch
                if verify_parity and start == 0:
                    check_r = 8 if 8 in loop_set else sorted_loops[0]
                    with autocast_ctx:
                        ref_out = model(xb[: min(8, xb.shape[0])], num_loops=check_r)
                    got_logits = outputs_by_r[check_r]["policy_logits"][
                        : min(8, xb.shape[0])
                    ].float()
                    ref_logits = ref_out["policy_logits"].float()
                    parity_max_diff = float((got_logits - ref_logits).abs().max().item())
                    if parity_max_diff > 1e-3:
                        raise RuntimeError(
                            f"Single-pass vs direct forward parity mismatch at R={check_r}: "
                            f"max_abs_diff={parity_max_diff:.6f}"
                        )

                for r_num in sorted_loops:
                    out = outputs_by_r[r_num]
                    policy_logits = out["policy_logits"].float()
                    wdl_logits = out["wdl_logits"].float()

                    policy_nll = F.cross_entropy(policy_logits, tb, reduction="sum")
                    wdl_log_p = F.log_softmax(wdl_logits, dim=-1)
                    wdl_loss = -(wdl_t * wdl_log_p).sum()

                    k_max = min(5, policy_logits.shape[-1])
                    topk_idx = policy_logits.topk(k=k_max, dim=-1).indices
                    st = stats[r_num]
                    st["top1_hits"] += float((topk_idx[:, 0] == tb).sum().item())
                    st["top3_hits"] += float(
                        (topk_idx[:, : min(3, k_max)] == tb.unsqueeze(1)).any(dim=-1).sum().item()
                    )
                    st["top5_hits"] += float((topk_idx == tb.unsqueeze(1)).any(dim=-1).sum().item())
                    st["wdl_hits"] += float(
                        (wdl_logits.argmax(dim=-1) == wdl_t.argmax(dim=-1)).sum().item()
                    )
                    st["policy_nll_sum"] += float(policy_nll.item())
                    st["wdl_loss_sum"] += float(wdl_loss.item())

                    if hazards_all is not None:
                        hp = _halt_probs_from_hazards(hazards_all, r_num)
                        steps_vec = torch.arange(1, r_num + 1, device=hp.device, dtype=hp.dtype)
                        exp_r = (hp * steps_vec.unsqueeze(0)).sum(dim=-1)
                        st["halt_depth_sum"] += float(exp_r.sum().item())
                        st["halt_count"] += float(exp_r.numel())
                        if r_num in halt_prob_sums:
                            halt_prob_sums[r_num] += hp.sum(dim=0).cpu().numpy()
    finally:
        if was_training:
            model.train()

    total_elapsed = max(1e-6, time.perf_counter() - t0)
    results_by_loop: dict[str, dict[str, Any]] = {}
    for r_num in sorted_loops:
        st = stats[r_num]
        hc = st["halt_count"]
        entry: dict[str, Any] = {
            "num_loops": int(r_num),
            "num_positions": n_eval,
            "top1_acc": round(st["top1_hits"] / n_eval, 6),
            "top3_acc": round(st["top3_hits"] / n_eval, 6),
            "top5_acc": round(st["top5_hits"] / n_eval, 6),
            "mean_policy_nll": round(st["policy_nll_sum"] / n_eval, 6),
            "mean_wdl_loss": round(st["wdl_loss_sum"] / n_eval, 6),
            "wdl_acc": round(st["wdl_hits"] / n_eval, 6),
            "mean_halt_depth": (round(st["halt_depth_sum"] / hc, 6) if hc > 0 else None),
        }
        if r_num in halt_prob_sums and hc > 0:
            entry["mean_halt_probs"] = [round(float(v / hc), 5) for v in halt_prob_sums[r_num]]
        results_by_loop[str(r_num)] = entry

    return {
        "val_shard": str(shard_path),
        "num_shard_positions": n_total,
        "num_evaluated_positions": n_eval,
        "mean_search_depth": round(float(np.mean(depths)), 3),
        "amp_bf16": use_bf16,
        "single_pass_parity_max_abs_diff": parity_max_diff,
        "total_elapsed_sec": round(total_elapsed, 4),
        "evaluated_loops": sorted_loops,
        "results_by_loop": results_by_loop,
    }


def _summarize_delta_table(
    base_map: dict[str, dict[str, Any]],
    pln_map: dict[str, dict[str, Any]],
    loops: list[int],
    metric_key: str = "top1_acc",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in loops:
        k = str(r)
        if k not in base_map or k not in pln_map:
            continue
        b_val = base_map[k].get(metric_key)
        p_val = pln_map[k].get(metric_key)
        delta = (
            (round(float(p_val) - float(b_val), 6))
            if (b_val is not None and p_val is not None)
            else None
        )
        rows.append(
            {
                "R": int(r),
                "baseline": b_val,
                "pln": p_val,
                "delta": delta,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Controlled Before-vs-After Evaluation for LoopChess-50M PLN R>8 Fine-Tune"
    )
    parser.add_argument("--baseline-ckpt", required=True, help="Baseline loop_50m .safetensors")
    parser.add_argument("--pln-ckpt", required=True, help="Fine-tuned loop_50m_pln .safetensors")
    parser.add_argument("--preset", default="loop_50m")
    parser.add_argument("--loop-regime", default="ouro_halt")
    parser.add_argument("--val-shard", default="/vol/data/chesspos64/val_shard.bin")
    parser.add_argument("--val-max-positions", type=int, default=20_000)
    parser.add_argument("--eval-data", default="data_generation/eval_benchmark_200.jsonl")
    parser.add_argument("--puzzles-csv", default=str(DEFAULT_PUZZLES_CSV))
    parser.add_argument("--puzzles-limit", type=int, default=10_000)
    parser.add_argument("--loops", default="1,2,4,8,12,16,24,32,64")
    parser.add_argument("--puzzle-loops-pln", default="1,4,8,12,16,32")
    parser.add_argument("--puzzle-loops-base", default="8,16,32")
    parser.add_argument("--interp-loops", type=int, default=32)
    parser.add_argument("--interp-max-per-group", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--puzzle-batch-size", type=int, default=512)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-puzzles", action="store_true")
    parser.add_argument("--skip-interp", action="store_true")
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    device = resolve_torch_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_loops = parse_loop_list(args.loops)

    print(f"=== Loading Baseline: {args.baseline_ckpt} ===", flush=True)
    base_model = load_chess_transformer_checkpoint(
        args.baseline_ckpt,
        preset=args.preset,
        looped=True,
        loop_regime=args.loop_regime,
        device=device,
    )
    print(f"=== Loading PLN Fine-Tuned: {args.pln_ckpt} ===", flush=True)
    pln_model = load_chess_transformer_checkpoint(
        args.pln_ckpt,
        preset=args.preset,
        looped=True,
        loop_regime=args.loop_regime,
        device=device,
    )

    # 1. Held-out val_shard.bin E7 sweep (20k BF16 + 2,048 FP32 Phase-1-matched slice)
    print("\n=== [1/4] val_shard.bin E7 Sweep (20,000 pos BF16 + 2,048 pos FP32) ===", flush=True)
    val_20k_base = run_single_pass_val_shard_sweep(
        base_model,
        args.val_shard,
        loops=eval_loops,
        device=device,
        max_positions=args.val_max_positions,
        batch_size=args.batch_size,
        amp_bf16=True,
    )
    val_20k_pln = run_single_pass_val_shard_sweep(
        pln_model,
        args.val_shard,
        loops=eval_loops,
        device=device,
        max_positions=args.val_max_positions,
        batch_size=args.batch_size,
        amp_bf16=True,
    )
    val_2k_base_fp32 = run_single_pass_val_shard_sweep(
        base_model,
        args.val_shard,
        loops=eval_loops,
        device=device,
        max_positions=2048,
        batch_size=min(128, args.batch_size),
        amp_bf16=False,
    )
    val_2k_pln_fp32 = run_single_pass_val_shard_sweep(
        pln_model,
        args.val_shard,
        loops=eval_loops,
        device=device,
        max_positions=2048,
        batch_size=min(128, args.batch_size),
        amp_bf16=False,
    )
    val_compare = {
        "baseline_ckpt": str(args.baseline_ckpt),
        "pln_ckpt": str(args.pln_ckpt),
        "val_20k_bf16": {
            "baseline": val_20k_base,
            "pln": val_20k_pln,
            "top1_delta_by_loop": _summarize_delta_table(
                val_20k_base["results_by_loop"],
                val_20k_pln["results_by_loop"],
                eval_loops,
                "top1_acc",
            ),
            "nll_delta_by_loop": _summarize_delta_table(
                val_20k_base["results_by_loop"],
                val_20k_pln["results_by_loop"],
                eval_loops,
                "mean_policy_nll",
            ),
        },
        "val_2048_fp32": {
            "baseline": val_2k_base_fp32,
            "pln": val_2k_pln_fp32,
            "top1_delta_by_loop": _summarize_delta_table(
                val_2k_base_fp32["results_by_loop"],
                val_2k_pln_fp32["results_by_loop"],
                eval_loops,
                "top1_acc",
            ),
        },
    }
    _write_json(out_dir / "e7_val_shard_compare.json", val_compare)
    for row in val_compare["val_20k_bf16"]["top1_delta_by_loop"]:
        r = row["R"]
        b = row["baseline"] * 100.0
        p = row["pln"] * 100.0
        d = row["delta"] * 100.0
        eb = val_20k_base["results_by_loop"][str(r)]["mean_halt_depth"]
        ep = val_20k_pln["results_by_loop"][str(r)]["mean_halt_depth"]
        print(
            f"  val20k R={r:2d}: base={b:5.2f}% (E[R]={eb:.2f}) -> pln={p:5.2f}% (E[R]={ep:.2f}) | delta={d:+.2f} pp",
            flush=True,
        )

    # 2. eval_benchmark_200.jsonl E7 Sweep (FP32)
    print("\n=== [2/4] eval_benchmark_200.jsonl E7 Sweep (FP32) ===", flush=True)
    eval_positions = load_eval_positions(args.eval_data)
    b200_base = run_e7_loop_extrapolation(
        base_model, eval_positions, loops=eval_loops, device=device, batch_size=64
    )
    b200_pln = run_e7_loop_extrapolation(
        pln_model, eval_positions, loops=eval_loops, device=device, batch_size=64
    )
    b200_compare = {
        "eval_data": str(args.eval_data),
        "baseline": b200_base,
        "pln": b200_pln,
        "top1_delta_by_loop": _summarize_delta_table(
            b200_base["results_by_loop"], b200_pln["results_by_loop"], eval_loops, "top1_acc"
        ),
    }
    _write_json(out_dir / "e7_bench200_compare.json", b200_compare)
    for row in b200_compare["top1_delta_by_loop"]:
        print(
            f"  bench200 R={row['R']:2d}: base={row['baseline'] * 100:5.2f}% -> pln={row['pln'] * 100:5.2f}% | delta={row['delta'] * 100:+.2f} pp",
            flush=True,
        )

    # 3. DeepMind 10,000 Puzzles
    puzzles_compare: dict[str, Any] = {"skipped": True}
    if not args.skip_puzzles:
        print("\n=== [3/4] DeepMind 10,000 Puzzles Sweep ===", flush=True)
        csv_path = download_deepmind_puzzles(args.puzzles_csv)
        puzzles = load_puzzles_csv(
            csv_path, limit=(args.puzzles_limit if args.puzzles_limit > 0 else None)
        )
        amp_mode = "bf16" if device.type == "cuda" else "none"
        pln_p_loops = parse_loop_list(args.puzzle_loops_pln)
        base_p_loops = parse_loop_list(args.puzzle_loops_base)

        puz_pln = evaluate_model_on_puzzles(
            pln_model,
            puzzles,
            device=device,
            loops=pln_p_loops,
            batch_size=args.puzzle_batch_size,
            amp_dtype=amp_mode,
            checkpoint_path=args.pln_ckpt,
            preset=args.preset,
            fp16_parity_check=True,
        )
        puz_base = evaluate_model_on_puzzles(
            base_model,
            puzzles,
            device=device,
            loops=base_p_loops,
            batch_size=args.puzzle_batch_size,
            amp_dtype=amp_mode,
            checkpoint_path=args.baseline_ckpt,
            preset=args.preset,
            fp16_parity_check=False,
        )
        puzzles_compare = {
            "skipped": False,
            "puzzles_csv": str(csv_path),
            "total_puzzles": len(puzzles),
            "amp_dtype": amp_mode,
            "baseline": puz_base,
            "pln": puz_pln,
        }
        _write_json(out_dir / "deepmind_puzzles_compare.json", puzzles_compare)
        print("  PLN Puzzles:", puz_pln["accuracy_by_loop"], flush=True)
        print("  Base Puzzles:", puz_base["accuracy_by_loop"], flush=True)

    # 4. Real-Weight Looped Mechanistic Interpretability Delta (r = 1..32)
    interp_compare: dict[str, Any] = {"skipped": True}
    if not args.skip_interp:
        print(
            f"\n=== [4/4] Real-Weight Looped Mech Interp Delta (r=1..{args.interp_loops}) ===",
            flush=True,
        )
        interp_base = run_loop_interp_v2(
            base_model,
            eval_positions,
            device=device,
            num_loops=args.interp_loops,
            max_per_group=args.interp_max_per_group,
        )
        interp_pln = run_loop_interp_v2(
            pln_model,
            eval_positions,
            device=device,
            num_loops=args.interp_loops,
            max_per_group=args.interp_max_per_group,
        )
        interp_compare = {
            "skipped": False,
            "interp_loops": int(args.interp_loops),
            "max_per_group": int(args.interp_max_per_group),
            "baseline": interp_base,
            "pln": interp_pln,
            "delta_highlights": {
                "baseline_norm_growth_ratio": interp_base["interp_5_v2"]["mean_norm_growth_ratio"],
                "pln_norm_growth_ratio": interp_pln["interp_5_v2"]["mean_norm_growth_ratio"],
                "baseline_final_global_delta": interp_base["interp_5_v2"][
                    "mean_global_deltas_by_loop"
                ][-1],
                "pln_final_global_delta": interp_pln["interp_5_v2"]["mean_global_deltas_by_loop"][
                    -1
                ],
                "baseline_final_rel_delta": interp_base["interp_5_v2"][
                    "mean_relative_deltas_by_loop"
                ][-1],
                "pln_final_rel_delta": interp_pln["interp_5_v2"]["mean_relative_deltas_by_loop"][
                    -1
                ],
                "baseline_pv_auroc": interp_base["interp_7c_v2"]["primary_alignment"][
                    "pooled_auroc"
                ],
                "pln_pv_auroc": interp_pln["interp_7c_v2"]["primary_alignment"]["pooled_auroc"],
                "baseline_transport_horizon": interp_base["interp_6_v2"][
                    "effective_transport_horizon"
                ],
                "pln_transport_horizon": interp_pln["interp_6_v2"]["effective_transport_horizon"],
            },
        }
        _write_json(out_dir / "loop_interp_compare.json", interp_compare)
        print(
            "  Interp delta highlights:",
            json.dumps(interp_compare["delta_highlights"], indent=2),
            flush=True,
        )

    total_eval_sec = round(time.perf_counter() - t_all, 2)
    summary: dict[str, Any] = {
        "baseline_ckpt": str(args.baseline_ckpt),
        "pln_ckpt": str(args.pln_ckpt),
        "device": str(device),
        "total_eval_sec": total_eval_sec,
        "val_20k_top1_delta": val_compare["val_20k_bf16"]["top1_delta_by_loop"],
        "val_2048_fp32_top1_delta": val_compare["val_2048_fp32"]["top1_delta_by_loop"],
        "bench200_top1_delta": b200_compare["top1_delta_by_loop"],
        "puzzles_pln_accuracy_by_loop": (
            puzzles_compare["pln"]["accuracy_by_loop"] if not puzzles_compare["skipped"] else None
        ),
        "puzzles_base_accuracy_by_loop": (
            puzzles_compare["baseline"]["accuracy_by_loop"]
            if not puzzles_compare["skipped"]
            else None
        ),
        "interp_delta_highlights": (
            interp_compare["delta_highlights"] if not interp_compare["skipped"] else None
        ),
    }
    _write_json(out_dir / "pln_r8_summary.json", summary)
    print(
        f"\n=== PLN R>8 Comparison Complete in {total_eval_sec:.1f}s -> {out_dir} ===", flush=True
    )
    return summary


if __name__ == "__main__":  # pragma: no cover
    main()
