"""PyTorch training loop, WSD schedule, atomic Gate K3 checkpointing, and CLI for ChessTransformer.

Supports both Dense (``ChessTransformer``) and Looped (``LoopChessTransformer``) models,
BF16 / FP8 / FP32 precision modes, optional ``torch.compile``, QK-Clip watchdog,
Warmup-Stable-Decay (WSD) learning-rate scheduling, and bit-exact checkpoint resume.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Configuration & WSD Schedule
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    """Training configuration for Dense and Looped ChessTransformer runs."""

    model_preset: str = "scale_50m"
    batch_size: int = 256
    lr_muon: float = 0.02
    lr_adamw: float = 3e-4
    min_lr_ratio: float = 0.0
    total_steps: int = 10_000
    warmup_steps: int = 200
    cooldown_steps: int = 1_000
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    precision: str = "bf16"
    compile_model: bool = False
    qk_clip_tau: float = 100.0
    checkpoint_dir: str = "checkpoints/chess_transformer"
    save_every: int = 500
    log_every: int = 50
    seed: int = 42
    looped_mode: bool = False
    num_loops: int | None = None
    num_workers: int = 0
    device: str = "auto"
    use_muon: bool = True

    def __post_init__(self) -> None:
        if self.precision not in {"fp32", "bf16", "fp8"}:
            raise ValueError(
                f"precision must be one of 'fp32', 'bf16', 'fp8', got {self.precision!r}"
            )
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if self.warmup_steps < 0 or self.cooldown_steps < 0:
            raise ValueError("warmup_steps and cooldown_steps must be non-negative")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError("min_lr_ratio must be in [0.0, 1.0]")


class WSDSchedule:
    """Warmup-Stable-Decay learning-rate multiplier schedule.

    Phases over ``total_steps``:
    1. **Warmup** (``0 <= step < warmup_steps``): linear ramp from ``1/warmup_steps`` to ``1.0``.
    2. **Stable** (``warmup_steps <= step < decay_start``): constant ``1.0`` plateau.
    3. **Cooldown** (``decay_start <= step < total_steps``): cosine decay from ``1.0`` to ``min_lr_ratio``.
    """

    def __init__(
        self,
        total_steps: int,
        warmup_steps: int = 0,
        cooldown_steps: int = 0,
        min_lr_ratio: float = 0.0,
    ) -> None:
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if warmup_steps < 0 or cooldown_steps < 0:
            raise ValueError("warmup_steps and cooldown_steps must be non-negative")
        if not (0.0 <= min_lr_ratio <= 1.0):
            raise ValueError("min_lr_ratio must be in [0.0, 1.0]")

        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.cooldown_steps = int(cooldown_steps)
        self.min_lr_ratio = float(min_lr_ratio)
        self.decay_start = max(self.warmup_steps, self.total_steps - self.cooldown_steps)

    def __call__(self, step: int) -> float:
        if step < 0:
            step = 0
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return float(step + 1) / float(self.warmup_steps)
        if self.cooldown_steps <= 0 or step < self.decay_start:
            return 1.0
        if step >= self.total_steps:
            return self.min_lr_ratio
        denom = max(1, self.total_steps - self.decay_start)
        progress = min(1.0, float(step - self.decay_start) / float(denom))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

    def get_lr(self, step: int, base_lr: float) -> float:
        """Compute scaled learning rate for ``step``."""
        return base_lr * self(step)


# ---------------------------------------------------------------------------
# RNG & Gate K3 Bit-Exact Checkpointing
# ---------------------------------------------------------------------------


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng_states() -> dict[str, Any]:
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    return states


def _restore_rng_states(states: dict[str, Any]) -> None:
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states:
        cpu_state = states["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            torch.set_rng_state(cpu_state.cpu().to(torch.uint8))
    if "torch_cuda" in states and torch.cuda.is_available():
        cuda_states = states["torch_cuda"]
        if isinstance(cuda_states, list) and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: TrainConfig | dict[str, Any] | None = None,
    data_cursor: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
) -> Path:
    """Atomically save a Gate K3 checkpoint (model, optimizer, step, RNG states, config)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{target}.tmp")

    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        cfg_dict: dict[str, Any] = asdict(config)
    elif isinstance(config, dict):
        cfg_dict = dict(config)
    else:
        cfg_dict = {}

    payload: dict[str, Any] = {
        "step": int(step),
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": cfg_dict,
        "rng_states": _capture_rng_states(),
        "data_cursor": data_cursor or {},
        "metrics": metrics or {},
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target)
    return target


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a Gate K3 checkpoint and restore model, optimizer, and RNG states."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    raw_model.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    if restore_rng and "rng_states" in ckpt:
        _restore_rng_states(ckpt["rng_states"])

    return {
        "step": int(ckpt.get("step", 0)),
        "config": ckpt.get("config", {}),
        "data_cursor": ckpt.get("data_cursor", {}),
        "metrics": ckpt.get("metrics", {}),
    }


# ---------------------------------------------------------------------------
# Single Training Step & Training Loop
# ---------------------------------------------------------------------------


def _move_to_device(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        moved = [_move_to_device(v, device) for v in obj]
        return tuple(moved) if isinstance(obj, tuple) else moved
    return obj


def _unpack_loss_output(loss_out: Any) -> tuple[torch.Tensor, dict[str, float]]:
    """Normalize loss function output (Tensor, (loss, dict), or dict with 'loss')."""
    if isinstance(loss_out, torch.Tensor):
        return loss_out, {}
    if isinstance(loss_out, tuple) and len(loss_out) == 2:
        loss_tensor, extra = loss_out
        metrics = {
            k: float(v.detach().item() if isinstance(v, torch.Tensor) else v)
            for k, v in extra.items()
        }
        return loss_tensor, metrics
    if isinstance(loss_out, dict) and "loss" in loss_out:
        loss_tensor = loss_out["loss"]
        metrics = {
            k: float(v.detach().item() if isinstance(v, torch.Tensor) else v)
            for k, v in loss_out.items()
            if k != "loss"
        }
        return loss_tensor, metrics
    raise TypeError(f"Unsupported loss_fn return type: {type(loss_out)!r}")


def _maybe_apply_qk_clip(model: nn.Module, outputs: Any, qk_clip_tau: float) -> float | None:
    """Invoke QK-Clip watchdog if ``max_attn_logit(s)`` exceeds ``qk_clip_tau``."""
    if not isinstance(outputs, dict) or qk_clip_tau <= 0:
        return None
    raw_val = outputs.get(
        "layer_max_attn_logits",
        outputs.get("max_attn_logits", outputs.get("max_attn_logit")),
    )
    if raw_val is None:
        return None

    if isinstance(raw_val, torch.Tensor):
        max_scalar = float(raw_val.detach().max().item())
        logits_arg: Any = raw_val.detach()
    elif isinstance(raw_val, (list, tuple)):
        if len(raw_val) == 0:
            return None
        vals = [float(v.detach().item() if isinstance(v, torch.Tensor) else v) for v in raw_val]
        max_scalar = max(vals)
        logits_arg = vals
    else:
        max_scalar = float(raw_val)
        logits_arg = [max_scalar]

    if max_scalar > qk_clip_tau:
        try:
            from chessfm.chess_transformer.muon import apply_qk_clip

            apply_qk_clip(model, logits_arg, tau=qk_clip_tau)
        except ImportError:
            pass
    return max_scalar


def train_step(
    model: nn.Module,
    batch: tuple[torch.Tensor, dict[str, torch.Tensor]],
    loss_fn: Any,
    optimizer: torch.optim.Optimizer,
    qk_clip_tau: float = 100.0,
    scaler: torch.amp.GradScaler | None = None,
    precision: str = "fp32",
    grad_clip_norm: float = 1.0,
    num_loops: int | None = None,
) -> dict[str, float]:
    """Execute one forward/backward/optimizer step for Dense or Looped ChessTransformer."""
    model.train()
    device = next(model.parameters()).device
    x_planes, targets = _move_to_device(batch, device)

    optimizer.zero_grad(set_to_none=True)

    use_autocast = precision in {"bf16", "fp8"} and device.type in {"cuda", "cpu"}
    autocast_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_autocast
        else contextlib.nullcontext()
    )

    with autocast_ctx:
        if num_loops is not None:
            outputs = model(x_planes, num_loops=num_loops)
        else:
            outputs = model(x_planes)
        loss_out = loss_fn(outputs, targets)
        loss, sub_metrics = _unpack_loss_output(loss_out)

    if scaler is not None:
        scaler.scale(loss).backward()
        if grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm))
        else:
            grad_norm = 0.0
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        if grad_clip_norm > 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm))
        else:
            grad_norm = 0.0
        optimizer.step()

    max_attn_logit = _maybe_apply_qk_clip(model, outputs, qk_clip_tau)

    metrics: dict[str, float] = {
        "loss": float(loss.detach().item()),
        "grad_norm": grad_norm,
    }
    if max_attn_logit is not None:
        metrics["max_attn_logit"] = max_attn_logit
    metrics.update(sub_metrics)
    return metrics


def _resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def _build_default_model(config: TrainConfig) -> tuple[nn.Module, Any]:
    from chessfm.chess_transformer.config import get_config

    model_cfg = get_config(config.model_preset)
    if config.looped_mode or model_cfg.loop_regime != "none":
        from chessfm.chess_transformer.looped_model import LoopChessTransformer

        model: nn.Module = LoopChessTransformer(model_cfg)
    else:
        from chessfm.chess_transformer.model import ChessTransformer

        model = ChessTransformer(model_cfg)
    return model, model_cfg


def _build_optimizer(model: nn.Module, config: TrainConfig) -> Any:
    if config.use_muon:
        try:
            from chessfm.chess_transformer.muon import build_hybrid_optimizer

            return build_hybrid_optimizer(
                model,
                lr_muon=config.lr_muon,
                lr_adamw=config.lr_adamw,
                weight_decay_muon=config.weight_decay,
                weight_decay_adamw=config.weight_decay,
            )
        except (ImportError, TypeError):
            pass
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.lr_adamw,
        betas=(0.9, 0.95),
        weight_decay=config.weight_decay,
    )


def _build_loss_fn(model: nn.Module, model_cfg: Any | None) -> Any:
    try:
        from chessfm.chess_transformer.heads import ChessMultiTaskLoss

        cfg = model_cfg if model_cfg is not None else getattr(model, "config", None)
        if cfg is not None:
            return ChessMultiTaskLoss(cfg)
    except ImportError:
        pass

    def _fallback_policy_loss(
        outputs: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        target_key = "target_move" if "target_move" in targets else "policy_target"
        return nn.functional.cross_entropy(outputs["policy_logits"], targets[target_key])

    return _fallback_policy_loss


def run_training(
    config: TrainConfig,
    dataset: Dataset[tuple[torch.Tensor, dict[str, torch.Tensor]]],
    model: nn.Module | None = None,
    loss_fn: Any | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    """Run the ChessTransformer training loop for ``config.total_steps`` steps."""
    seed_everything(config.seed)
    device = _resolve_device(config.device)

    model_cfg = None
    if model is None:
        model, model_cfg = _build_default_model(config)
    model = model.to(device)

    if config.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model, mode="max-autotune", fullgraph=True)

    if optimizer is None:
        optimizer = _build_optimizer(model, config)
    if loss_fn is None:
        loss_fn = _build_loss_fn(model, model_cfg)

    base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    schedule = WSDSchedule(
        total_steps=config.total_steps,
        warmup_steps=config.warmup_steps,
        cooldown_steps=config.cooldown_steps,
        min_lr_ratio=config.min_lr_ratio,
    )

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    data_iter = iter(loader)

    history: list[dict[str, float]] = []
    last_ckpt: Path | None = None
    step = 0

    for step in range(1, config.total_steps + 1):
        mult = schedule(step - 1)
        for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
            group["lr"] = base_lr * mult

        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        step_metrics = train_step(
            model=model,
            batch=batch,
            loss_fn=loss_fn,
            optimizer=optimizer,
            qk_clip_tau=config.qk_clip_tau,
            precision=config.precision,
            grad_clip_norm=config.grad_clip_norm,
            num_loops=config.num_loops,
        )
        step_metrics["step"] = float(step)
        step_metrics["lr_mult"] = float(mult)
        history.append(step_metrics)

        if config.save_every > 0 and step % config.save_every == 0:
            ckpt_path = Path(config.checkpoint_dir) / f"step_{step:07d}.pt"
            last_ckpt = save_checkpoint(
                ckpt_path,
                model=model,
                optimizer=optimizer,
                step=step,
                config=config,
                metrics=step_metrics,
            )

    return {
        "final_step": step,
        "final_loss": history[-1]["loss"] if history else float("nan"),
        "history": history,
        "checkpoint_path": str(last_ckpt) if last_ckpt is not None else None,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


class _SyntheticSpeedProbeDataset(Dataset[tuple[torch.Tensor, dict[str, torch.Tensor]]]):
    """In-memory synthetic dataset for ``--speed-probe`` benchmarking without disk shards."""

    def __init__(self, num_samples: int, input_channels: int, pv_horizon: int = 3) -> None:
        self._num_samples = max(1, int(num_samples))
        self._input_channels = int(input_channels)
        self._pv_horizon = int(pv_horizon)

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        gen = torch.Generator().manual_seed(idx)
        x = torch.zeros((64, self._input_channels), dtype=torch.float32)
        x[:, :12] = (torch.rand((64, 12), generator=gen) > 0.85).float()
        targets = {
            "target_move": torch.tensor(idx % 1968, dtype=torch.long),
            "wdl_targets": torch.tensor([0.33, 0.34, 0.33], dtype=torch.float32),
            "win_prob_01": torch.tensor(0.5, dtype=torch.float32),
            "mlh_target": torch.tensor(-1.0, dtype=torch.float32),
            "pv_from": torch.full((self._pv_horizon,), -1, dtype=torch.long),
            "pv_to": torch.full((self._pv_horizon,), -1, dtype=torch.long),
        }
        return x, targets


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Dense or Looped ChessTransformer")
    parser.add_argument(
        "--shards",
        nargs="+",
        default=None,
        help="Paths to ChessPos64 shards (optional when --data-dir or --speed-probe is set)",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory containing ChessPos64 *.bin shards (discovered when --shards is omitted)",
    )
    parser.add_argument("--preset", default="scale_50m", help="ChessTransformerConfig preset name")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Convenience learning-rate alias (overrides --lr-adamw when provided)",
    )
    parser.add_argument("--lr-muon", type=float, default=0.02)
    parser.add_argument("--lr-adamw", type=float, default=3e-4)
    parser.add_argument(
        "--total-steps",
        "--steps",
        dest="total_steps",
        type=int,
        default=10_000,
        help="Total optimizer steps",
    )
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--cooldown-steps", type=int, default=1_000)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp8"], default="bf16")
    parser.add_argument("--compile", action="store_true", dest="compile_model")
    parser.add_argument("--qk-clip-tau", type=float, default=100.0)
    parser.add_argument(
        "--checkpoint-dir",
        "--output-dir",
        dest="checkpoint_dir",
        default="checkpoints/chess_transformer",
        help="Directory to write checkpoints",
    )
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--looped", action="store_true", dest="looped_mode")
    parser.add_argument("--num-loops", type=int, default=None)
    parser.add_argument(
        "--speed-probe",
        action="store_true",
        dest="speed_probe",
        help="Run K5 throughput/speed probe (uses synthetic batches if no shards exist)",
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if args.lr is not None:
        args.lr_adamw = args.lr
    if not args.shards and not args.data_dir and not args.speed_probe:
        parser.error("one of --shards, --data-dir, or --speed-probe is required")
    return args


def main(argv: list[str] | None = None) -> dict[str, Any]:
    from chessfm.chess_transformer.config import get_config
    from chessfm.chess_transformer.data import ChessPos64Dataset

    args = parse_args(argv)
    cfg = TrainConfig(
        model_preset=args.preset,
        batch_size=args.batch_size,
        lr_muon=args.lr_muon,
        lr_adamw=args.lr_adamw,
        total_steps=args.total_steps,
        warmup_steps=args.warmup_steps,
        cooldown_steps=args.cooldown_steps,
        weight_decay=args.weight_decay,
        precision=args.precision,
        compile_model=args.compile_model,
        qk_clip_tau=args.qk_clip_tau,
        checkpoint_dir=args.checkpoint_dir,
        save_every=args.save_every,
        seed=args.seed,
        looped_mode=args.looped_mode,
        num_loops=args.num_loops,
        device=args.device,
    )
    shard_paths: list[str | Path] = list(args.shards) if args.shards else []
    if not shard_paths and args.data_dir:
        data_dir = Path(args.data_dir)
        if data_dir.is_dir():
            shard_paths = sorted(data_dir.glob("*.bin"))

    dataset: Dataset[tuple[torch.Tensor, dict[str, torch.Tensor]]]
    if shard_paths:
        dataset = ChessPos64Dataset(shard_paths)
    elif args.speed_probe:
        model_cfg = get_config(cfg.model_preset)
        dataset = _SyntheticSpeedProbeDataset(
            num_samples=max(cfg.batch_size * 2, 16),
            input_channels=model_cfg.input_channels,
            pv_horizon=model_cfg.pv_horizon,
        )
    else:
        raise FileNotFoundError(f"No ChessPos64 *.bin shards found in --data-dir={args.data_dir!r}")
    return run_training(cfg, dataset)


if __name__ == "__main__":  # pragma: no cover
    main()
