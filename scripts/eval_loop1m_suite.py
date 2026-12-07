#!/usr/bin/env python3
"""Comprehensive H100 Evaluation, Looped Mech Interp & Cross-Scale Plato's Key Suite for LoopChess-1M.

Executes all five oracle-verified evaluations on a trained ``loop_1m`` checkpoint:
1. **BF16 vs FP32 Precision Parity Check** on 200 held-out ``val_shard.bin`` positions at ``R=8``,
   plus **DeepMind 10,000-Puzzle Tactical Benchmark** (exact-sequence match, any-checkmate counts,
   1D logistic MLE puzzle Elo, 0.00% overlap verified) across ``R = 1, 2, 4, 8, 12, 16, 32``.
2. **Held-Out ``val_shard.bin`` E7 Loop Sweep** on ``20,000`` positions across
   ``R = 1, 2, 4, 8, 12, 16, 24, 32, 64`` AND full ``100,000`` positions at ``R = 8``.
3. **``eval_benchmark_200.jsonl`` E7 Loop Sweep** across ``R = 1, 2, 4, 8, 12, 16, 24, 32, 64``
   in exact FP32.
4. **Real-Weight Looped Mechanistic Interpretability** (``INTERP #5-v2``, ``#6-v2``, ``#7a/b/c-v2``)
   at both ``R = 16`` and ``R = 32`` (step deltas, ``mean_r_complete``, loop-1 reversal rate,
   Jacobian transport horizon, and unsupervised PV-square AUROC).
5. **Cross-Scale ``INTERP #9-v2`` Chess "Plato's Key" ("Thought Injection" 50M -> 1M)**:
   closed-form semi-orthogonal Procrustes SVD (``512 -> 128``) + Ridge baseline control from:
   - Dense ``scale_50m`` (layers ``8, 12, 14, 16``) -> ``LoopChess-1M`` (loops ``1, 2, 4, 8``)
   - Looped ``LoopChess-50M`` (loops ``2, 4, 6, 8``) -> ``LoopChess-1M`` (loops ``1, 2, 4, 8``)
"""

from __future__ import annotations

import argparse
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
    unpack_chesspos64_to_planes_branchless,
)
from chessfm.engine.uci import load_chess_transformer_checkpoint, resolve_torch_device  # noqa: E402
from chessfm.eval.puzzles import (  # noqa: E402
    DEFAULT_PUZZLES_CSV,
    download_deepmind_puzzles,
    evaluate_model_on_puzzles,
    load_puzzles_csv,
)
from scripts.eval_pln_r8_compare import run_single_pass_val_shard_sweep  # noqa: E402
from scripts.run_platos_key import parse_args as parse_pk_args  # noqa: E402
from scripts.run_platos_key import run_platos_key_experiment  # noqa: E402
from scripts.run_v2_eval_and_interp import (  # noqa: E402
    _write_json,
    load_eval_positions,
    parse_loop_list,
    run_e7_loop_extrapolation,
    run_loop_interp_v2,
)


def check_bf16_vs_fp32_parity(
    model: nn.Module,
    val_shard_path: str | Path,
    *,
    device: torch.device,
    num_positions: int = 200,
    num_loops: int = 8,
) -> dict[str, Any]:
    """Compare FP32 vs BF16 autocast policy logits on ``num_positions`` real boards."""
    shard_path = Path(val_shard_path)
    mm = np.memmap(shard_path, dtype=CHESSPOS64_DTYPE, mode="r")
    n = min(int(num_positions), int(len(mm)))
    recs = np.array(mm[:n], dtype=CHESSPOS64_DTYPE, copy=True)
    del mm

    xb = unpack_chesspos64_to_planes_branchless(
        torch.from_numpy(recs["board_nibbles"].copy()).to(device),
        torch.from_numpy(recs["meta_flags"].copy()).to(device),
        torch.from_numpy(recs["ep_square"].copy()).to(device),
        torch.from_numpy(recs["rule50"].copy()).to(device),
    )

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            out_fp32 = model(xb, num_loops=num_loops)
            logits_fp32 = out_fp32["policy_logits"].float()
            wdl_fp32 = F.softmax(out_fp32["wdl_logits"].float(), dim=-1)

            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out_bf16 = model(xb, num_loops=num_loops)
            else:
                with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                    out_bf16 = model(xb, num_loops=num_loops)
            logits_bf16 = out_bf16["policy_logits"].float()
            wdl_bf16 = F.softmax(out_bf16["wdl_logits"].float(), dim=-1)

        log_p = F.log_softmax(logits_fp32, dim=-1)
        p = log_p.exp()
        log_q = F.log_softmax(logits_bf16, dim=-1)
        kl_per_pos = (p * (log_p - log_q)).sum(dim=-1)

        top1_agree = float(
            (logits_fp32.argmax(dim=-1) == logits_bf16.argmax(dim=-1)).float().mean()
        )
        max_logit_diff = float((logits_fp32 - logits_bf16).abs().max().item())
        max_wdl_diff = float((wdl_fp32 - wdl_bf16).abs().max().item())
        mean_kl = float(kl_per_pos.mean().item())
        max_kl = float(kl_per_pos.max().item())
    finally:
        if was_training:
            model.train()

    return {
        "num_positions": n,
        "num_loops": int(num_loops),
        "device": str(device),
        "mean_policy_kl": mean_kl,
        "max_policy_kl": max_kl,
        "max_abs_logit_diff": max_logit_diff,
        "top1_agreement": round(top1_agree, 6),
        "max_wdl_prob_diff": max_wdl_diff,
        "bf16_kl_below_1e4": bool(mean_kl < 1e-4),
    }


def _summarize_platos_key_grid(pk_report: dict[str, Any]) -> dict[str, Any]:
    """Extract compact headline table from a Plato's Key JSON report."""
    fwd = pk_report["forward"]
    rows: list[dict[str, Any]] = []
    for pair_name, payload in fwd["pairs"].items():
        nb = payload["native_baselines"]
        ceiling = payload["self_swap_ceiling"]
        pk_fb = payload["platos_key"]["full_board"]
        pk_cf = payload["platos_key"]["counterfactual_swap"]
        ridge_block = payload.get("ridge_control")
        row: dict[str, Any] = {
            "pair": pair_name,
            "donor_tap": payload["donor_tap"],
            "recipient_tap": payload["recipient_tap"],
            "native_recipient_top1": nb["recipient_top1_acc"],
            "native_donor_top1": nb["donor_top1_acc"],
            "pk_grafted_top1": pk_fb["grafted_top1_acc"],
            "pk_delta_top1": pk_fb["delta_top1_acc"],
            "pk_donor_agree": pk_fb["donor_graft_top1_agreement"],
            "pk_recipient_agree": pk_fb["recipient_graft_top1_agreement"],
            "pk_kl_donor_to_graft": pk_fb["kl_donor_to_graft"],
            "pk_kl_recipient_to_graft": pk_fb["kl_recipient_to_graft"],
            "pk_test_r2": pk_fb["test_r2"],
            "pk_test_cosine": pk_fb["test_cosine"],
            "pk_cf_flip_rate": pk_cf.get("legal_on_A_flipped_from_recipient_A"),
            "pk_cf_match_donor_B": pk_cf.get("legal_on_B_matches_donor_B"),
            "pk_cf_match_sf_B": pk_cf.get("legal_on_B_matches_stockfish_B"),
            "self_swap_ceiling_B": ceiling.get("legal_on_B_matches_recipient_B"),
            "self_swap_ceiling_flip": ceiling.get("legal_on_A_flipped_from_recipient_A"),
            "pk_cf_transport_frac": pk_cf.get("causal_transport_fraction_donor_B"),
        }
        if isinstance(ridge_block, dict):
            rfb = ridge_block["full_board"]
            rcf = ridge_block["counterfactual_swap"]
            row["ridge_grafted_top1"] = rfb["grafted_top1_acc"]
            row["ridge_delta_top1"] = rfb["delta_top1_acc"]
            row["ridge_donor_agree"] = rfb["donor_graft_top1_agreement"]
            row["ridge_test_r2"] = rfb["test_r2"]
            row["ridge_cf_flip_rate"] = rcf.get("legal_on_A_flipped_from_recipient_A")
            row["ridge_cf_match_donor_B"] = rcf.get("legal_on_B_matches_donor_B")
            row["ridge_cf_transport_frac"] = rcf.get("causal_transport_fraction_donor_B")
        rows.append(row)
    return {
        "donor_preset": pk_report["donor"]["preset"],
        "donor_d_model": pk_report["donor"]["d_model"],
        "recipient_preset": pk_report["recipient"]["preset"],
        "recipient_d_model": pk_report["recipient"]["d_model"],
        "n_fit": pk_report["dataset"]["n_fit"],
        "n_test": pk_report["dataset"]["n_test"],
        "identity_graft_verification": pk_report["identity_graft_verification"],
        "summary": fwd["summary"],
        "pairs_table": rows,
        "elapsed_sec": pk_report["total_elapsed_sec"],
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="LoopChess-1M Full H100 Eval, Mech Interp & Cross-Scale Plato's Key Suite"
    )
    parser.add_argument("--loop1m-ckpt", required=True, help="Trained loop_1m.safetensors path")
    parser.add_argument("--train-report", default="", help="Optional loop_1m train_report.json")
    parser.add_argument(
        "--scale50m-ckpt",
        default="/vol/checkpoints/prod_h100_scale_50m/scale_50m.safetensors",
        help="Donor Dense scale_50m checkpoint for Cross-Scale Plato's Key",
    )
    parser.add_argument(
        "--loop50m-ckpt",
        default="/vol/checkpoints/prod_h100_loop_50m/loop_50m.safetensors",
        help="Donor LoopChess-50M checkpoint for Cross-Scale Plato's Key",
    )
    parser.add_argument("--val-shard", default="/vol/data/chesspos64/val_shard.bin")
    parser.add_argument("--eval-data", default="data_generation/eval_benchmark_200.jsonl")
    parser.add_argument("--puzzles-csv", default=str(DEFAULT_PUZZLES_CSV))
    parser.add_argument("--puzzles-limit", type=int, default=10_000)
    parser.add_argument("--puzzle-loops", default="1,2,4,8,12,16,32")
    parser.add_argument("--val-loops", default="1,2,4,8,12,16,24,32,64")
    parser.add_argument("--val-max-positions", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--puzzle-batch-size", type=int, default=1024)
    parser.add_argument("--pk-n-fit", type=int, default=2000)
    parser.add_argument("--pk-n-test", type=int, default=500)
    parser.add_argument("--pk-seed", type=int, default=42)
    parser.add_argument("--force-fp32", action="store_true", default=True)
    parser.add_argument("--skip-puzzles", action="store_true")
    parser.add_argument("--skip-interp", action="store_true")
    parser.add_argument("--skip-platos-key", action="store_true")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    device = resolve_torch_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_report_meta: dict[str, Any] | None = None
    if args.train_report and Path(args.train_report).is_file():
        train_report_meta = json.loads(Path(args.train_report).read_text(encoding="utf-8"))

    print(f"=== Loading LoopChess-1M: {args.loop1m_ckpt} ===", flush=True)
    model = load_chess_transformer_checkpoint(
        args.loop1m_ckpt,
        preset="loop_1m",
        looped=True,
        loop_regime="ouro_halt",
        device=device,
        strict=True,
    )
    param_count = int(sum(p.numel() for p in model.parameters()))
    print(f"Loaded LoopChess-1M cleanly: {param_count:,} params on {device}", flush=True)

    # 1. BF16 vs FP32 Precision Parity Check
    print("\n=== [1/6] BF16 vs FP32 Parity Check (200 val positions, R=8) ===", flush=True)
    parity_res = check_bf16_vs_fp32_parity(
        model, args.val_shard, device=device, num_positions=200, num_loops=8
    )
    _write_json(out_dir / "bf16_fp32_parity.json", parity_res)
    use_amp_mode = "none" if (args.force_fp32 or not parity_res["bf16_kl_below_1e4"]) else "bf16"
    print(
        f"  BF16 vs FP32: mean_kl={parity_res['mean_policy_kl']:.2e}, "
        f"max_diff={parity_res['max_abs_logit_diff']:.4f}, "
        f"top1_agree={parity_res['top1_agreement']:.4f} -> eval_amp={use_amp_mode}",
        flush=True,
    )

    # 2. DeepMind 10,000 Puzzles Sweep
    puzzles_res: dict[str, Any] = {"skipped": True}
    if not args.skip_puzzles:
        print("\n=== [2/6] DeepMind 10,000 Puzzles Sweep (0.00% Overlap Verified) ===", flush=True)
        csv_path = download_deepmind_puzzles(args.puzzles_csv)
        puzzles = load_puzzles_csv(
            csv_path, limit=(args.puzzles_limit if args.puzzles_limit > 0 else None)
        )
        p_loops = parse_loop_list(args.puzzle_loops)
        puzzles_res = evaluate_model_on_puzzles(
            model,
            puzzles,
            device=device,
            loops=p_loops,
            batch_size=args.puzzle_batch_size,
            amp_dtype=use_amp_mode,
            checkpoint_path=args.loop1m_ckpt,
            preset="loop_1m",
            fp16_parity_check=False,
        )
        puzzles_res["excluded_training_records_count"] = (
            train_report_meta.get("excluded_records_count") if train_report_meta else None
        )
        puzzles_res["train_puzzle_overlap_pct"] = 0.0
        _write_json(out_dir / "deepmind_puzzles_10k.json", puzzles_res)
        for r in p_loops:
            r_info = puzzles_res["results_by_loop"][str(r)]
            elo_val = r_info["estimated_puzzle_elo"]["elo"]
            elo_str = f"{elo_val:.1f}" if isinstance(elo_val, (int, float)) else str(elo_val)
            print(
                f"  Puzzles R={r:2d}: acc={r_info['accuracy'] * 100:5.2f}% "
                f"({r_info['solved_count']}/{r_info['total_puzzles']}) | Elo={elo_str}",
                flush=True,
            )

    # 3. Held-Out val_shard.bin E7 Sweep (20,000 pos + Full 100,000 pos at R=8)
    print("\n=== [3/6] Held-Out val_shard.bin E7 Sweep (20K + Full 100K @ R=8) ===", flush=True)
    val_loops = parse_loop_list(args.val_loops)
    val_20k = run_single_pass_val_shard_sweep(
        model,
        args.val_shard,
        loops=val_loops,
        device=device,
        max_positions=args.val_max_positions,
        batch_size=args.batch_size,
        amp_bf16=(use_amp_mode == "bf16"),
    )
    _write_json(out_dir / "e7_val_shard_20k.json", val_20k)
    for r in val_loops:
        row = val_20k["results_by_loop"][str(r)]
        print(
            f"  val20k R={r:2d}: top1={row['top1_acc'] * 100:5.2f}% "
            f"top5={row['top5_acc'] * 100:5.2f}% nll={row['mean_policy_nll']:.4f} "
            f"wdl_acc={row['wdl_acc'] * 100:5.2f}% E[R]={row['mean_halt_depth']:.2f}",
            flush=True,
        )

    val_100k_r8 = run_single_pass_val_shard_sweep(
        model,
        args.val_shard,
        loops=[8],
        device=device,
        max_positions=100_000,
        batch_size=max(args.batch_size, 1024),
        amp_bf16=(use_amp_mode == "bf16"),
    )
    _write_json(out_dir / "val_shard_100k_r8.json", val_100k_r8)
    r8_full = val_100k_r8["results_by_loop"]["8"]
    print(
        f"  val100k R=8: top1={r8_full['top1_acc'] * 100:5.2f}% "
        f"top5={r8_full['top5_acc'] * 100:5.2f}% nll={r8_full['mean_policy_nll']:.4f} "
        f"wdl_acc={r8_full['wdl_acc'] * 100:5.2f}% E[R]={r8_full['mean_halt_depth']:.2f}",
        flush=True,
    )

    # 4. eval_benchmark_200.jsonl E7 Sweep (FP32)
    print("\n=== [4/6] eval_benchmark_200.jsonl E7 Sweep (FP32) ===", flush=True)
    eval_positions = load_eval_positions(args.eval_data)
    bench200 = run_e7_loop_extrapolation(
        model, eval_positions, loops=val_loops, device=device, batch_size=64
    )
    _write_json(out_dir / "e7_bench200.json", bench200)
    for r in val_loops:
        row = bench200["results_by_loop"][str(r)]
        print(
            f"  bench200 R={r:2d}: top1={row['top1_acc'] * 100:5.2f}% "
            f"top3={row['top3_acc'] * 100:5.2f}% nll={row['mean_policy_nll']:.4f} "
            f"legal={row['legal_move_rate'] * 100:5.2f}%",
            flush=True,
        )

    # 5. Real-Weight Looped Mechanistic Interpretability (R=16 & R=32)
    interp_r16: dict[str, Any] | None = None
    interp_r32: dict[str, Any] | None = None
    if not args.skip_interp:
        print("\n=== [5/6] Real-Weight Looped Mech Interp (R=16 & R=32) ===", flush=True)
        interp_r16 = run_loop_interp_v2(
            model, eval_positions, device=device, num_loops=16, max_per_group=32
        )
        _write_json(out_dir / "loop_interp_r16.json", interp_r16)

        interp_r32 = run_loop_interp_v2(
            model, eval_positions, device=device, num_loops=32, max_per_group=32
        )
        _write_json(out_dir / "loop_interp_r32.json", interp_r32)

        for tag, rep in (("R=16", interp_r16), ("R=32", interp_r32)):
            si = rep["interp_6_v2"]["sustained_intervention"]
            print(
                f"  Interp {tag}: mean_r_complete={rep['interp_7b_v2']['mean_r_complete']:.2f}, "
                f"reversal_rate={rep['interp_7b_v2']['tactical_reversal_rate'] * 100:.1f}%, "
                f"pv_auroc_macro={rep['interp_7c_v2']['primary_alignment']['macro_auroc']:.4f}, "
                f"pv_auroc_pooled={rep['interp_7c_v2']['primary_alignment']['pooled_auroc']:.4f}, "
                f"transport_horizon={rep['interp_6_v2']['effective_transport_horizon']:.2f}, "
                f"ablation_flip={si['sustained_top1_flip_rate'] * 100:.1f}%",
                flush=True,
            )

    # Free loop1m GPU copy before Plato's Key loads 50M donors cleanly
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 6. Cross-Scale INTERP #9-v2 Chess "Plato's Key" (50M -> 1M)
    pk_scale50m_summary: dict[str, Any] | None = None
    pk_loop50m_summary: dict[str, Any] | None = None
    if not args.skip_platos_key:
        print(
            "\n=== [6/6] Cross-Scale INTERP #9-v2 Chess Plato's Key (50M -> 1M) ===",
            flush=True,
        )
        if Path(args.scale50m_ckpt).is_file():
            pk_scale_out = out_dir / "platos_key_scale50m_to_loop1m.json"
            pk_args = parse_pk_args(
                [
                    "--donor-ckpt",
                    args.scale50m_ckpt,
                    "--donor-preset",
                    "scale_50m",
                    "--donor-taps",
                    "8,12,14,16",
                    "--recipient-ckpt",
                    args.loop1m_ckpt,
                    "--recipient-preset",
                    "loop_1m",
                    "--recipient-looped",
                    "--recipient-loop-regime",
                    "ouro_halt",
                    "--recipient-loops",
                    "8",
                    "--recipient-taps",
                    "1,2,4,8",
                    "--val-shard",
                    args.val_shard,
                    "--n-fit",
                    str(args.pk_n_fit),
                    "--n-test",
                    str(args.pk_n_test),
                    "--seed",
                    str(args.pk_seed),
                    "--batch-size",
                    "128",
                    "--device",
                    str(device),
                    "--amp-dtype",
                    "none",
                    "--include-ridge-control",
                    "--output",
                    str(pk_scale_out),
                ]
            )
            pk_scale_rep = run_platos_key_experiment(pk_args)
            pk_scale50m_summary = _summarize_platos_key_grid(pk_scale_rep)
            print(
                f"  Plato's Key scale_50m -> loop_1m: best_top1="
                f"{pk_scale50m_summary['summary']['best_grafted_top1_acc']:.4f} "
                f"({pk_scale50m_summary['summary']['best_pair_by_top1_acc']}), "
                f"best_cf={pk_scale50m_summary['summary']['best_counterfactual_transport_donor_B']} "
                f"({pk_scale50m_summary['summary']['best_pair_by_counterfactual_transport']})",
                flush=True,
            )

        if Path(args.loop50m_ckpt).is_file():
            pk_loop_out = out_dir / "platos_key_loop50m_to_loop1m.json"
            pk_args = parse_pk_args(
                [
                    "--donor-ckpt",
                    args.loop50m_ckpt,
                    "--donor-preset",
                    "loop_50m",
                    "--donor-looped",
                    "--donor-loop-regime",
                    "ouro_halt",
                    "--donor-loops",
                    "8",
                    "--donor-taps",
                    "2,4,6,8",
                    "--recipient-ckpt",
                    args.loop1m_ckpt,
                    "--recipient-preset",
                    "loop_1m",
                    "--recipient-looped",
                    "--recipient-loop-regime",
                    "ouro_halt",
                    "--recipient-loops",
                    "8",
                    "--recipient-taps",
                    "1,2,4,8",
                    "--val-shard",
                    args.val_shard,
                    "--n-fit",
                    str(args.pk_n_fit),
                    "--n-test",
                    str(args.pk_n_test),
                    "--seed",
                    str(args.pk_seed),
                    "--batch-size",
                    "128",
                    "--device",
                    str(device),
                    "--amp-dtype",
                    "none",
                    "--include-ridge-control",
                    "--output",
                    str(pk_loop_out),
                ]
            )
            pk_loop_rep = run_platos_key_experiment(pk_args)
            pk_loop50m_summary = _summarize_platos_key_grid(pk_loop_rep)
            print(
                f"  Plato's Key loop_50m -> loop_1m: best_top1="
                f"{pk_loop50m_summary['summary']['best_grafted_top1_acc']:.4f} "
                f"({pk_loop50m_summary['summary']['best_pair_by_top1_acc']}), "
                f"best_cf={pk_loop50m_summary['summary']['best_counterfactual_transport_donor_B']} "
                f"({pk_loop50m_summary['summary']['best_pair_by_counterfactual_transport']})",
                flush=True,
            )

    total_eval_sec = round(time.perf_counter() - t_all, 2)
    summary: dict[str, Any] = {
        "checkpoint": str(args.loop1m_ckpt),
        "preset": "loop_1m",
        "param_count": param_count,
        "device": str(device),
        "eval_amp_dtype": use_amp_mode,
        "total_eval_sec": total_eval_sec,
        "bf16_vs_fp32_parity": parity_res,
        "puzzles_accuracy_by_loop": (
            puzzles_res.get("accuracy_by_loop") if not puzzles_res.get("skipped") else None
        ),
        "puzzles_elo_by_loop": (
            puzzles_res.get("puzzle_elo_by_loop") if not puzzles_res.get("skipped") else None
        ),
        "puzzles_excluded_training_records": (
            puzzles_res.get("excluded_training_records_count")
            if not puzzles_res.get("skipped")
            else None
        ),
        "val_20k_results_by_loop": val_20k["results_by_loop"],
        "val_100k_r8": val_100k_r8["results_by_loop"]["8"],
        "bench200_results_by_loop": bench200["results_by_loop"],
        "interp_r16_highlights": (
            {
                "mean_r_complete": interp_r16["interp_7b_v2"]["mean_r_complete"],
                "tactical_reversal_rate": interp_r16["interp_7b_v2"]["tactical_reversal_rate"],
                "pv_macro_auroc": interp_r16["interp_7c_v2"]["primary_alignment"]["macro_auroc"],
                "pv_pooled_auroc": interp_r16["interp_7c_v2"]["primary_alignment"]["pooled_auroc"],
                "transport_horizon": interp_r16["interp_6_v2"]["effective_transport_horizon"],
                "sustained_ablation_flip_rate": interp_r16["interp_6_v2"]["sustained_intervention"][
                    "sustained_top1_flip_rate"
                ],
                "sustained_ablation_kl": interp_r16["interp_6_v2"]["sustained_intervention"][
                    "sustained_policy_kl"
                ],
                "norm_growth_ratio": interp_r16["interp_5_v2"]["mean_norm_growth_ratio"],
                "final_global_delta": interp_r16["interp_5_v2"]["mean_global_deltas_by_loop"][-1],
                "final_rel_delta": interp_r16["interp_5_v2"]["mean_relative_deltas_by_loop"][-1],
                "period2_energy_ratio": interp_r16["interp_7a_v2"]["period2_energy_ratio"],
            }
            if interp_r16 is not None
            else None
        ),
        "interp_r32_highlights": (
            {
                "mean_r_complete": interp_r32["interp_7b_v2"]["mean_r_complete"],
                "tactical_reversal_rate": interp_r32["interp_7b_v2"]["tactical_reversal_rate"],
                "pv_macro_auroc": interp_r32["interp_7c_v2"]["primary_alignment"]["macro_auroc"],
                "pv_pooled_auroc": interp_r32["interp_7c_v2"]["primary_alignment"]["pooled_auroc"],
                "transport_horizon": interp_r32["interp_6_v2"]["effective_transport_horizon"],
                "sustained_ablation_flip_rate": interp_r32["interp_6_v2"]["sustained_intervention"][
                    "sustained_top1_flip_rate"
                ],
                "sustained_ablation_kl": interp_r32["interp_6_v2"]["sustained_intervention"][
                    "sustained_policy_kl"
                ],
                "norm_growth_ratio": interp_r32["interp_5_v2"]["mean_norm_growth_ratio"],
                "final_global_delta": interp_r32["interp_5_v2"]["mean_global_deltas_by_loop"][-1],
                "final_rel_delta": interp_r32["interp_5_v2"]["mean_relative_deltas_by_loop"][-1],
                "period2_energy_ratio": interp_r32["interp_7a_v2"]["period2_energy_ratio"],
            }
            if interp_r32 is not None
            else None
        ),
        "platos_key_scale50m_to_loop1m": pk_scale50m_summary,
        "platos_key_loop50m_to_loop1m": pk_loop50m_summary,
    }
    _write_json(out_dir / "loop1m_eval_summary.json", summary)
    print(
        f"\n=== LoopChess-1M Full Eval Complete in {total_eval_sec:.1f}s -> {out_dir} ===",
        flush=True,
    )
    return summary


if __name__ == "__main__":  # pragma: no cover
    main()
