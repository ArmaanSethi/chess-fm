#!/usr/bin/env python3
"""Resumable Kaggle TPU v5e-8 Notebook runner for ChessFM v2 Option A pretraining.

Designed for Kaggle's free ``TPU v5e-8`` quota (20 hrs/week, 9-hour ``Save & Run All``
sessions, 20 GB ``/kaggle/working`` disk cap) using Cloudflare R2 HTTP-range streaming
so binary ``ChessPos64`` shards consume 0 bytes on disk.

All command construction, disk-budget checks, and wall-time estimators are exposed as
pure helpers with zero JAX/Modal imports at module top level so CI can verify them on CPU.

Usage inside a Kaggle TPU v5e-8 Notebook cell (run via ``Save & Run All``):
    !python scripts/kaggle_tpu_train.py \\
        --preset scale_50m \\
        --r2-base-url https://<bucket>.r2.dev/chesspos64 \\
        --num-shards 16 \\
        --steps 10000 \\
        --batch-size 1024 \\
        --output-dir /kaggle/working/checkpoints \\
        --export-safetensors
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

VALID_PRESETS: tuple[str, ...] = (
    "scale_50m",
    "loop_50m",
    "loop_1m",
    "scale_150m",
    "loop_tiny_test",
)

DEFAULT_PRESET = "scale_50m"
DEFAULT_OUTPUT = "/kaggle/working/checkpoints"
DEFAULT_SESSION_BUDGET_HOURS = 8.5
SESSION_BUDGET_HOURS = 8.2  # Recommended Kaggle TPU v5e-8 budget under 9h hard cap
KAGGLE_WORKING_MAX_GB = 18.0
TPU_V5E8_PEAK_BF16_TFLOPS = 1576.0  # 8 chips x 197 TFLOPS BF16

# (GFLOPs per position, realized MFU on TPU v5e-8)
_PRESET_TPU_PROFILES: dict[str, tuple[float, float]] = {
    "scale_50m": (20.928, 0.40),
    "loop_50m": (50.10, 0.40),
    "loop_1m": (2.263, 0.15),
    "scale_150m": (62.784, 0.45),
    "loop_tiny_test": (0.50, 0.25),
}


def check_kaggle_disk_budget(
    output_dir: str | Path,
    max_gb: float = KAGGLE_WORKING_MAX_GB,
) -> dict[str, Any]:
    """Check current directory usage against Kaggle's ``/kaggle/working`` disk budget.

    Parameters
    ----------
    output_dir:
        Directory where checkpoints / exported weights are stored.
    max_gb:
        Maximum allowed usage in gigabytes (default ``18.0`` GB, leaving a 2 GB
        safety margin under Kaggle's 20 GB ``/kaggle/working`` limit).

    Returns
    -------
    dict[str, Any]
        Summary containing ``output_dir``, ``used_gb``, ``max_gb``,
        ``within_budget``, and filesystem ``free_gb``.
    """
    if max_gb <= 0.0:
        raise ValueError(f"max_gb must be positive, got {max_gb!r}")

    target = Path(output_dir)
    used_bytes = 0
    if target.exists():
        for root, _, files in os.walk(target):
            for fname in files:
                fpath = Path(root) / fname
                try:
                    used_bytes += fpath.stat().st_size
                except OSError:
                    continue

    probe = target if target.exists() else target.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free_bytes = shutil.disk_usage(probe).free if probe.exists() else 0

    bytes_per_gb = 1024.0**3
    used_gb = used_bytes / bytes_per_gb
    free_gb = free_bytes / bytes_per_gb

    return {
        "output_dir": str(target),
        "used_gb": round(used_gb, 4),
        "max_gb": float(max_gb),
        "within_budget": used_gb <= max_gb,
        "free_gb": round(free_gb, 4),
    }


def estimate_tpu_v5e8_wall_hours(preset: str, total_positions: int) -> float:
    """Estimate Kaggle ``TPU v5e-8`` BF16 wall-clock training hours for a preset.

    Uses the reconciled Option A compute profile (``1,576 TFLOPS`` BF16 peak;
    40% MFU for 50M dense/looped models and 45% MFU for 150M).
    """
    if preset not in _PRESET_TPU_PROFILES:
        raise ValueError(f"Unknown preset {preset!r}. Choose from: {', '.join(VALID_PRESETS)}")
    if total_positions < 0:
        raise ValueError(f"total_positions must be non-negative, got {total_positions!r}")
    if total_positions == 0:
        return 0.0

    gflops_per_pos, mfu = _PRESET_TPU_PROFILES[preset]
    effective_gflops_per_sec = TPU_V5E8_PEAK_BF16_TFLOPS * mfu * 1000.0
    total_seconds = (total_positions * gflops_per_pos) / effective_gflops_per_sec
    return total_seconds / 3600.0


def build_jax_train_cmd(
    *,
    preset: str = DEFAULT_PRESET,
    data_dir: str = "",
    val_dir: str = "",
    val_shards: int | None = None,
    r2_base_url: str = "",
    num_shards: int = 16,
    steps: int = 10000,
    batch_size: int = 1024,
    grad_accum_steps: int = 1,
    warmup_steps: int | None = None,
    cooldown_steps: int | None = None,
    lr_muon: float | None = None,
    lr_adamw: float | None = None,
    log_every: int | None = None,
    eval_every: int | None = None,
    output_dir: str = DEFAULT_OUTPUT,
    session_budget_hours: float = DEFAULT_SESSION_BUDGET_HOURS,
    looped: bool = False,
    loop_regime: str = "",
    checkpoint_path: str = "",
    reset_step: bool = False,
    exclude_puzzles_csv: str = "",
    save_every: int = 2000,
    export_safetensors_path: str = "",
    export_ref_logits_path: str = "",
    python_bin: str = sys.executable,
) -> list[str]:
    """Build the ``chessfm.chess_transformer.jax_tpu.train_jax`` CLI command."""
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Choose from: {', '.join(VALID_PRESETS)}")
    if num_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {num_shards!r}")
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps!r}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size!r}")
    if grad_accum_steps <= 0:
        raise ValueError(f"grad_accum_steps must be positive, got {grad_accum_steps!r}")
    if session_budget_hours <= 0.0:
        raise ValueError(f"session_budget_hours must be positive, got {session_budget_hours!r}")
    if save_every <= 0:
        raise ValueError(f"save_every must be positive, got {save_every!r}")

    cmd = [
        python_bin,
        "-m",
        "chessfm.chess_transformer.jax_tpu.train_jax",
        "--preset",
        preset,
        "--num-shards",
        str(num_shards),
        "--steps",
        str(steps),
        "--batch-size",
        str(batch_size),
        "--output-dir",
        str(output_dir),
        "--session-budget-hours",
        str(session_budget_hours),
        "--save-every",
        str(save_every),
    ]
    if grad_accum_steps > 1:
        cmd.extend(["--grad-accum-steps", str(grad_accum_steps)])
    if looped or preset.startswith("loop_"):
        cmd.append("--looped")
    if loop_regime:
        cmd.extend(["--loop-regime", loop_regime])
    if warmup_steps is not None:
        cmd.extend(["--warmup-steps", str(warmup_steps)])
    if cooldown_steps is not None:
        cmd.extend(["--cooldown-steps", str(cooldown_steps)])
    if lr_muon is not None:
        cmd.extend(["--lr-muon", str(lr_muon)])
    if lr_adamw is not None:
        cmd.extend(["--lr-adamw", str(lr_adamw)])
    if log_every is not None:
        cmd.extend(["--log-every", str(log_every)])
    if eval_every is not None:
        cmd.extend(["--eval-every", str(eval_every)])
    if data_dir:
        cmd.extend(["--data-dir", str(data_dir)])
    if val_dir:
        cmd.extend(["--val-dir", str(val_dir)])
    if val_shards is not None:
        cmd.extend(["--val-shards", str(val_shards)])
    if r2_base_url:
        cmd.extend(["--r2-base-url", r2_base_url])
    if checkpoint_path:
        cmd.extend(["--checkpoint-path", str(checkpoint_path)])
    if reset_step:
        cmd.append("--reset-step")
    if exclude_puzzles_csv:
        cmd.extend(["--exclude-puzzles-csv", str(exclude_puzzles_csv)])
    if export_safetensors_path:
        cmd.extend(["--export-safetensors", str(export_safetensors_path)])
    if export_ref_logits_path:
        cmd.extend(["--export-ref-logits", str(export_ref_logits_path)])
    return cmd


def build_export_cmd(
    *,
    preset: str = DEFAULT_PRESET,
    checkpoint_dir: str = DEFAULT_OUTPUT,
    output_path: str = "",
    python_bin: str = sys.executable,
) -> list[str]:
    """Build the JAX-to-safetensors parity export command for PyTorch/WebGPU handoff."""
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Choose from: {', '.join(VALID_PRESETS)}")

    resolved_output = output_path or str(Path(checkpoint_dir) / f"{preset}.safetensors")
    cmd = [
        python_bin,
        "-m",
        "chessfm.chess_transformer.jax_tpu.train_jax",
        "--preset",
        preset,
        "--output-dir",
        str(checkpoint_dir),
        "--export-safetensors",
        resolved_output,
    ]
    if preset.startswith("loop_"):
        cmd.append("--looped")
    return cmd


def _run_cmd(cmd: list[str], dry_run: bool = False) -> None:
    print(f">>> {' '.join(cmd)}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resumable Kaggle TPU v5e-8 runner for ChessFM v2 JAX/Flax pretraining."
    )
    parser.add_argument(
        "--preset",
        choices=list(VALID_PRESETS),
        default=DEFAULT_PRESET,
        help=f"Model architecture preset (default: {DEFAULT_PRESET})",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="",
        help="Local or Kaggle Private Dataset mount (/kaggle/input/...) containing ChessPos64 *.bin shards",
    )
    parser.add_argument(
        "--val-dir",
        type=str,
        default="",
        help="Optional directory or file path for held-out validation shard(s)",
    )
    parser.add_argument(
        "--val-shards",
        type=int,
        default=None,
        help="Optional number of trailing shards in --data-dir to reserve for validation",
    )
    parser.add_argument(
        "--r2-base-url",
        type=str,
        default="",
        help="Cloudflare R2 (or HTTP range) base URL hosting ChessPos64 shards",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=16,
        help="Number of streaming ChessPos64 shards (default: 16)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10000,
        help="Total optimizer steps for this session (default: 10000)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Global batch size across 8 TPU v5e chips (default: 1024)",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Microbatch gradient accumulation steps per TPU update (default: 1)",
    )
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--cooldown-steps", type=int, default=None)
    parser.add_argument("--lr-muon", type=float, default=None)
    parser.add_argument("--lr-adamw", type=float, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT,
        help=f"Checkpoint directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="",
        help="Optional .safetensors checkpoint to resume from (e.g. from prior Kaggle output dataset)",
    )
    parser.add_argument(
        "--reset-step",
        action="store_true",
        help="Warm-start weights from --checkpoint-path with a fresh optimizer & WSD schedule",
    )
    parser.add_argument(
        "--exclude-puzzles-csv",
        type=str,
        default="",
        help="Optional puzzles.csv path for on-the-fly 34-byte ChessPos64 puzzle exclusion",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=2000,
        help="Checkpoint save interval in steps (default: 2000)",
    )
    parser.add_argument(
        "--looped",
        action="store_true",
        help="Force looped recurrent mode (auto-enabled for loop_* presets)",
    )
    parser.add_argument(
        "--loop-regime",
        type=str,
        default="",
        choices=["", "none", "ouro_halt", "huginn_dory", "mor_expert_choice", "uploop_loopres"],
        help="Optional loop_regime override forwarded to train_jax.py",
    )
    parser.add_argument(
        "--export-safetensors",
        action="store_true",
        help="Export final checkpoint to .safetensors in-process for PyTorch/ONNX parity",
    )
    parser.add_argument(
        "--export-ref-logits",
        type=str,
        default="",
        help="Optional JSON path to save deterministic FP32 reference logits for Gate K6 parity",
    )
    parser.add_argument(
        "--session-budget-hours",
        type=float,
        default=DEFAULT_SESSION_BUDGET_HOURS,
        help=(
            f"Max wall-clock budget before graceful checkpoint exit "
            f"(default: {DEFAULT_SESSION_BUDGET_HOURS}h; Kaggle 9h cap recommended: {SESSION_BUDGET_HOURS}h)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved commands and estimates without executing training",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)

    budget = check_kaggle_disk_budget(out_dir, max_gb=KAGGLE_WORKING_MAX_GB)
    if not budget["within_budget"] and not args.dry_run:
        raise RuntimeError(
            f"Disk usage in {out_dir} ({budget['used_gb']:.2f} GB) exceeds Kaggle budget "
            f"({budget['max_gb']:.2f} GB). Prune older checkpoints before launching."
        )

    total_positions = args.steps * args.batch_size
    est_hours = estimate_tpu_v5e8_wall_hours(args.preset, total_positions)
    print(
        f"Kaggle TPU v5e-8 plan: preset={args.preset}, positions={total_positions:,}, "
        f"est_wall_hours={est_hours:.2f}h (session budget={args.session_budget_hours:.2f}h)",
        flush=True,
    )

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    export_path = str(out_dir / f"{args.preset}.safetensors") if args.export_safetensors else ""
    train_cmd = build_jax_train_cmd(
        preset=args.preset,
        data_dir=args.data_dir,
        val_dir=args.val_dir,
        val_shards=args.val_shards,
        r2_base_url=args.r2_base_url,
        num_shards=args.num_shards,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        warmup_steps=args.warmup_steps,
        cooldown_steps=args.cooldown_steps,
        lr_muon=args.lr_muon,
        lr_adamw=args.lr_adamw,
        log_every=args.log_every,
        eval_every=args.eval_every,
        output_dir=str(out_dir),
        session_budget_hours=args.session_budget_hours,
        looped=args.looped,
        loop_regime=args.loop_regime,
        checkpoint_path=args.checkpoint_path,
        reset_step=args.reset_step,
        exclude_puzzles_csv=args.exclude_puzzles_csv,
        save_every=args.save_every,
        export_safetensors_path=export_path,
        export_ref_logits_path=args.export_ref_logits,
    )
    _run_cmd(train_cmd, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
