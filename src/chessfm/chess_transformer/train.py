"""PyTorch training loop, WSD schedule, atomic Gate K3 checkpointing, and CLI for ChessTransformer.

Supports both Dense (``ChessTransformer``) and Looped (``LoopChessTransformer``) models,
BF16 / FP8 / FP32 precision modes, optional ``torch.compile``, QK-Clip watchdog,
Warmup-Stable-Decay (WSD) learning-rate scheduling, and bit-exact checkpoint resume.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import random
import time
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

_GPU_BF16_PEAK_FLOPS: dict[str, float] = {
    "H100": 989e12,
    "H200": 989e12,
    "A100": 312e12,
    "L40S": 362e12,
    "L40": 181e12,
    "L4": 121e12,
    "A10G": 125e12,
    "T4": 65e12,
}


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
    compile_mode: str = "max-autotune-no-cudagraphs"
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
    optimizer_type: str = "muon"
    bias_type: str | None = None
    loop_regime: str | None = None
    injection_type: str | None = None
    resume_from: str | None = None
    init_from: str | None = None
    val_shards: tuple[str, ...] = ()
    val_every: int = 0
    val_batches: int = 20
    speed_probe: bool = False
    warmup_probe_steps: int | None = None
    report_out: str | None = None
    export_safetensors: str | None = None
    export_ref_logits: str | None = None
    metrics_jsonl: str | None = None
    max_wall_minutes: float | None = None
    cooldown_wall_minutes: float | None = None
    ouro_beta: float = 0.01
    deep_sup_weight: float = 0.0
    horizon_sampling: str = "fixed"
    min_train_loops: int | None = None
    max_train_loops: int | None = None
    pln_mean_loops: float | None = None
    pln_sigma: float = 0.45
    horizon_choices: tuple[int, ...] = ()
    exclude_puzzles_csv: str | None = None
    shard_start: int = 0
    unpack_on_device: bool = True
    prefetch_batches: int = 2

    def __post_init__(self) -> None:
        if self.precision not in {"fp32", "bf16", "fp8"}:
            raise ValueError(
                f"precision must be one of 'fp32', 'bf16', 'fp8', got {self.precision!r}"
            )
        if self.optimizer_type not in {"muon", "normuon", "adamw"}:
            raise ValueError(
                "optimizer_type must be one of 'muon', 'normuon', 'adamw', "
                f"got {self.optimizer_type!r}"
            )
        if not self.use_muon and self.optimizer_type == "muon":
            self.optimizer_type = "adamw"
        elif self.optimizer_type == "adamw":
            self.use_muon = False
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if self.warmup_steps < 0 or self.cooldown_steps < 0:
            raise ValueError("warmup_steps and cooldown_steps must be non-negative")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError("min_lr_ratio must be in [0.0, 1.0]")
        if self.horizon_sampling not in {"fixed", "uniform", "pln", "discrete_pln"}:
            raise ValueError(
                "horizon_sampling must be one of 'fixed', 'uniform', 'pln', 'discrete_pln', "
                f"got {self.horizon_sampling!r}"
            )
        if not (0.0 <= self.deep_sup_weight <= 1.0):
            raise ValueError("deep_sup_weight must be in [0.0, 1.0]")
        if self.min_train_loops is not None and self.min_train_loops < 1:
            raise ValueError("min_train_loops must be >= 1")
        if (
            self.min_train_loops is not None
            and self.max_train_loops is not None
            and self.max_train_loops < self.min_train_loops
        ):
            raise ValueError("max_train_loops must be >= min_train_loops")
        if self.pln_mean_loops is not None and self.pln_mean_loops <= 0.0:
            raise ValueError("pln_mean_loops must be positive")
        if self.pln_sigma < 0.0:
            raise ValueError("pln_sigma must be non-negative")
        if any(c < 1 for c in self.horizon_choices):
            raise ValueError("All horizon_choices must be >= 1")
        if self.shard_start < 0:
            raise ValueError("shard_start must be non-negative")
        if self.resume_from and self.init_from:
            raise ValueError("Specify at most one of resume_from or init_from, not both")
        if self.cooldown_wall_minutes is not None:
            if self.cooldown_wall_minutes <= 0.0:
                raise ValueError("cooldown_wall_minutes must be positive when specified")
            if (
                self.max_wall_minutes is not None
                and self.max_wall_minutes > 0.0
                and self.cooldown_wall_minutes >= self.max_wall_minutes
            ):
                raise ValueError(
                    "cooldown_wall_minutes must be strictly less than max_wall_minutes"
                )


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
        states["torch_cuda"] = [s.cpu().to(torch.uint8) for s in torch.cuda.get_rng_state_all()]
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
            torch.cuda.set_rng_state_all(
                [s.cpu().to(torch.uint8) if isinstance(s, torch.Tensor) else s for s in cuda_states]
            )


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


def load_initial_weights(
    path: str | Path,
    model: nn.Module,
    *,
    map_location: str | torch.device = "cpu",
) -> int:
    """Strictly load pretrained model weights from ``.safetensors`` or ``.pt`` for fine-tuning.

    Unlike :func:`load_checkpoint`, this initializes model parameters only (leaving step=0,
    optimizer state, WSD schedule, and data cursor fresh).
    """
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Initial weights file not found: {ckpt_path}")

    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    if ckpt_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(ckpt_path), device=str(map_location))
    else:
        payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        if isinstance(payload, dict) and "model_state_dict" in payload:
            state_dict = payload["model_state_dict"]
        elif isinstance(payload, dict):
            state_dict = payload
        else:
            raise TypeError(f"Unsupported checkpoint payload type: {type(payload)!r}")

    raw_model.load_state_dict(state_dict, strict=True)
    return len(state_dict)


def sample_training_horizon(
    config: TrainConfig,
    model_cfg: Any | None,
    generator: torch.Generator | None = None,
) -> int | None:
    """Sample a training loop count according to ``config.horizon_sampling``.

    Supports:
    - ``"fixed"``: preserves existing behavior (``config.num_loops``, or Huginn PLN when
      ``loop_regime == "huginn_dory"`` and ``num_loops is None``).
    - ``"uniform"``: uniform over ``config.horizon_choices`` (if provided) or
      ``[min_train_loops, max_train_loops]``.
    - ``"pln"``: Poisson-LogNormal draw in ``[min_train_loops, max_train_loops]``.
    - ``"discrete_pln"``: Poisson-LogNormal draw snapped to the nearest integer in
      ``config.horizon_choices`` (default ``(4, 8, 12, 16)``) so ``torch.compile``
      caches a tiny, bounded number of static graphs while keeping randomized-horizon
      supervision across ``1..R_train``.
    """
    is_looped = bool(
        config.looped_mode or (model_cfg is not None and getattr(model_cfg, "is_looped", False))
    )
    if not is_looped:
        return config.num_loops

    mode = config.horizon_sampling
    if mode == "fixed":
        if getattr(model_cfg, "loop_regime", None) == "huginn_dory" and config.num_loops is None:
            from chessfm.chess_transformer.looped_model import sample_pln_loops

            return sample_pln_loops(
                mean_loops=float(getattr(model_cfg, "default_loops", 8)),
                min_loops=1,
                max_loops=int(getattr(model_cfg, "max_loops", 16)),
                generator=generator,
            )
        return config.num_loops

    default_loops = int(getattr(model_cfg, "default_loops", 8))
    max_cfg_loops = int(getattr(model_cfg, "max_loops", 64))
    min_l = int(config.min_train_loops) if config.min_train_loops is not None else 4
    max_l = (
        int(config.max_train_loops)
        if config.max_train_loops is not None
        else min(16, max_cfg_loops)
    )
    max_l = max(min_l, min(max_l, max_cfg_loops))

    if mode == "uniform":
        if config.horizon_choices:
            idx = int(
                torch.randint(0, len(config.horizon_choices), (1,), generator=generator).item()
            )
            return int(config.horizon_choices[idx])
        return int(torch.randint(min_l, max_l + 1, (1,), generator=generator).item())

    from chessfm.chess_transformer.looped_model import sample_pln_loops

    mean_l = (
        float(config.pln_mean_loops)
        if config.pln_mean_loops is not None
        else float(max(default_loops, 0.5 * (min_l + max_l)))
    )
    raw = sample_pln_loops(
        mean_loops=mean_l,
        sigma=float(config.pln_sigma),
        min_loops=min_l,
        max_loops=max_l,
        generator=generator,
    )
    if mode == "pln":
        return int(raw)

    # discrete_pln: snap raw PLN draw to nearest allowed compiled graph horizon
    choices = config.horizon_choices if config.horizon_choices else (4, 8, 12, 16)
    snapped = min(choices, key=lambda c: (abs(c - raw), -c))
    return int(snapped)


def export_model_safetensors(model: nn.Module, output_path: str | Path) -> Path:
    """Atomically export model ``state_dict`` to a flat PyTorch-compatible ``.safetensors`` file."""
    from safetensors.torch import save_file

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{target}.tmp")
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    tensors = {k: v.detach().cpu().contiguous() for k, v in raw_model.state_dict().items()}
    save_file(tensors, str(tmp_path))
    os.replace(tmp_path, target)
    return target


def export_model_ref_logits(
    model: nn.Module,
    output_path: str | Path,
    *,
    num_loops: int | None = None,
    seed: int = 2026,
) -> Path:
    """Atomically export deterministic FP32 reference forward logits for Gate K6 verification."""
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    was_training = raw_model.training
    raw_model.eval()
    cfg = getattr(raw_model, "config", None)
    input_channels = int(getattr(cfg, "input_channels", 112))
    is_looped = bool(getattr(cfg, "is_looped", False))
    try:
        device = next(raw_model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    rng_np = np.random.default_rng(seed)
    x_ref = rng_np.standard_normal((2, 64, input_channels)).astype(np.float32)
    x_t = torch.from_numpy(x_ref).to(device=device, dtype=torch.float32)
    try:
        with torch.inference_mode():
            if is_looped:
                eff_loops = (
                    int(num_loops)
                    if num_loops is not None
                    else int(getattr(cfg, "default_loops", 8))
                )
                out = raw_model(x_t, num_loops=eff_loops)
            else:
                out = raw_model(x_t)
    finally:
        if was_training:
            raw_model.train()

    payload: dict[str, Any] = {
        "seed": int(seed),
        "rng_backend": "numpy",
        "preset": str(getattr(cfg, "name", "unknown")),
        "looped": is_looped,
        "loop_regime": str(getattr(cfg, "loop_regime", "none")),
        "input_shape": list(x_ref.shape),
        "input_tensor": x_ref.tolist(),
        "policy_logits": out["policy_logits"].detach().cpu().float().numpy().tolist(),
        "wdl_logits": out["wdl_logits"].detach().cpu().float().numpy().tolist(),
        "hl_gauss_logits": out["hl_gauss_logits"].detach().cpu().float().numpy().tolist(),
        "mlh": out["mlh"].detach().cpu().float().numpy().tolist(),
    }
    if is_looped:
        payload["num_loops"] = (
            int(num_loops) if num_loops is not None else int(getattr(cfg, "default_loops", 8))
        )
    if "halt_probs" in out and out["halt_probs"] is not None:
        payload["halt_probs"] = out["halt_probs"].detach().cpu().float().numpy().tolist()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{target}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, target)
    return target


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


def _unpack_loss_output_raw(loss_out: Any) -> tuple[torch.Tensor, dict[str, Any]]:
    """Normalize loss output WITHOUT triggering GPU->CPU ``.item()`` syncs."""
    if isinstance(loss_out, torch.Tensor):
        return loss_out, {}
    if isinstance(loss_out, tuple) and len(loss_out) == 2:
        loss_tensor, extra = loss_out
        return loss_tensor, dict(extra)
    if isinstance(loss_out, dict) and "loss" in loss_out:
        loss_tensor = loss_out["loss"]
        return loss_tensor, {k: v for k, v in loss_out.items() if k != "loss"}
    raise TypeError(f"Unsupported loss_fn return type: {type(loss_out)!r}")


def _unpack_loss_output(loss_out: Any) -> tuple[torch.Tensor, dict[str, float]]:
    """Normalize loss function output (Tensor, (loss, dict), or dict with 'loss')."""
    loss_tensor, raw_extra = _unpack_loss_output_raw(loss_out)
    metrics = {
        k: float(v.detach().item() if isinstance(v, torch.Tensor) else v)
        for k, v in raw_extra.items()
    }
    return loss_tensor, metrics


def _maybe_apply_qk_clip_with_count(
    model: nn.Module, outputs: Any, qk_clip_tau: float
) -> tuple[float | None, int]:
    """Invoke QK-Clip watchdog if ``max_attn_logit(s)`` exceeds ``qk_clip_tau``."""
    if not isinstance(outputs, dict) or qk_clip_tau <= 0:
        return None, 0
    raw_val = outputs.get(
        "layer_max_attn_logits",
        outputs.get("max_attn_logits", outputs.get("max_attn_logit")),
    )
    if raw_val is None:
        return None, 0

    if isinstance(raw_val, torch.Tensor):
        if raw_val.numel() == 0:
            return None, 0
        max_scalar = float(raw_val.detach().max().item())
        logits_arg: Any = raw_val.detach()
    elif isinstance(raw_val, (list, tuple)):
        if len(raw_val) == 0:
            return None, 0
        vals = [float(v.detach().item() if isinstance(v, torch.Tensor) else v) for v in raw_val]
        max_scalar = max(vals)
        logits_arg = vals
    else:
        max_scalar = float(raw_val)
        logits_arg = [max_scalar]

    clipped_count = 0
    if max_scalar > qk_clip_tau:
        try:
            from chessfm.chess_transformer.muon import apply_qk_clip

            clipped = apply_qk_clip(model, logits_arg, tau=qk_clip_tau)
            clipped_count = len(clipped)
        except ImportError:
            pass
    return max_scalar, clipped_count


def _apply_qk_clip_device_no_sync(
    model: nn.Module, outputs: Any, qk_clip_tau: float
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Apply branchless on-device QK-Clip without any CPU-GPU synchronization.

    Rescales each attention block's ``qkv_proj.weight[:qk_rows]`` (and bias if present)
    in-place by ``gamma = where(s_max > tau, sqrt(tau / clamp_min(s_max, tau)), 1.0)``
    and returns ``(max_logit_tensor, clipped_count_tensor)`` on-device.
    """
    if not isinstance(outputs, dict) or qk_clip_tau <= 0.0:
        return None, None
    raw_val = outputs.get(
        "layer_max_attn_logits",
        outputs.get("max_attn_logits", outputs.get("max_attn_logit")),
    )
    if raw_val is None:
        return None, None

    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    qkv_modules: list[nn.Linear] = [
        mod.qkv_proj
        for mod in raw_model.modules()
        if hasattr(mod, "qkv_proj") and isinstance(mod.qkv_proj, nn.Linear)
    ]
    ref_device = (
        qkv_modules[0].weight.device if qkv_modules else next(raw_model.parameters()).device
    )

    if isinstance(raw_val, torch.Tensor):
        if raw_val.numel() == 0:
            return None, None
        logits_t = raw_val.detach().reshape(-1).to(device=ref_device, dtype=torch.float32)
    elif isinstance(raw_val, (list, tuple)):
        if len(raw_val) == 0:
            return None, None
        if all(isinstance(v, torch.Tensor) for v in raw_val):
            logits_t = torch.stack(
                [v.detach().reshape(()).to(device=ref_device, dtype=torch.float32) for v in raw_val]
            )
        else:
            logits_t = torch.tensor(
                [float(v.detach().item() if isinstance(v, torch.Tensor) else v) for v in raw_val],
                dtype=torch.float32,
                device=ref_device,
            )
    else:
        logits_t = torch.tensor([float(raw_val)], dtype=torch.float32, device=ref_device)

    with torch.no_grad():
        tau_t = logits_t.new_tensor(float(qk_clip_tau))
        n_pairs = min(len(qkv_modules), int(logits_t.numel()))
        if n_pairs > 0:
            layer_logits = logits_t[:n_pairs]
            triggered = layer_logits > tau_t
            clipped_count_t = triggered.to(torch.int64).sum()
            gammas = torch.where(
                triggered,
                torch.sqrt(tau_t / layer_logits.clamp_min(tau_t)),
                torch.ones_like(layer_logits),
            )
            for idx in range(n_pairs):
                qkv_proj = qkv_modules[idx]
                qk_rows = (2 * qkv_proj.weight.shape[0]) // 3
                gamma_i = gammas[idx].to(device=qkv_proj.weight.device, dtype=qkv_proj.weight.dtype)
                qkv_proj.weight[:qk_rows].mul_(gamma_i)
                if qkv_proj.bias is not None:
                    qkv_proj.bias[:qk_rows].mul_(gamma_i)
        else:
            clipped_count_t = logits_t.new_zeros((), dtype=torch.int64)
        max_logit_t = logits_t.max()
    return max_logit_t, clipped_count_t


def _maybe_apply_qk_clip(model: nn.Module, outputs: Any, qk_clip_tau: float) -> float | None:
    """Invoke QK-Clip watchdog if ``max_attn_logit(s)`` exceeds ``qk_clip_tau``."""
    max_scalar, _ = _maybe_apply_qk_clip_with_count(model, outputs, qk_clip_tau)
    return max_scalar


def _prepare_batch_on_device(
    batch: tuple[torch.Tensor | dict[str, torch.Tensor], dict[str, torch.Tensor]],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Move a batch to ``device``, unpacking compact raw ``ChessPos64`` inputs on-device if needed."""
    x_raw, targets = batch
    if isinstance(x_raw, dict):
        from chessfm.chess_transformer.data import unpack_raw_batch_on_device

        return unpack_raw_batch_on_device(x_raw, targets, device)
    x_planes = _move_to_device(x_raw, device)
    dev_targets = _move_to_device(targets, device)
    return x_planes, dev_targets


def train_step(
    model: nn.Module,
    batch: tuple[torch.Tensor | dict[str, torch.Tensor], dict[str, torch.Tensor]],
    loss_fn: Any,
    optimizer: torch.optim.Optimizer,
    qk_clip_tau: float = 100.0,
    scaler: torch.amp.GradScaler | None = None,
    precision: str = "fp32",
    grad_clip_norm: float = 1.0,
    num_loops: int | None = None,
    *,
    ouro_beta: float = 0.01,
    deep_sup_weight: float = 0.0,
    sync_metrics: bool = True,
) -> dict[str, Any]:
    """Execute one forward/backward/optimizer step for Dense or Looped ChessTransformer."""
    model.train()
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    device = next(raw_model.parameters()).device
    x_planes, targets = _prepare_batch_on_device(batch, device)

    optimizer.zero_grad(set_to_none=True)

    use_autocast = precision in {"bf16", "fp8"} and device.type in {"cuda", "cpu"}
    autocast_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_autocast
        else contextlib.nullcontext()
    )

    raw_cfg = getattr(raw_model, "config", None)
    is_ouro = (
        getattr(raw_cfg, "loop_regime", None) == "ouro_halt"
        and getattr(raw_model, "halting_gate", None) is not None
    )

    with autocast_ctx:
        if is_ouro:
            if num_loops is not None:
                outputs = model(x_planes, num_loops=num_loops, return_loop_outputs=True)
            else:
                outputs = model(x_planes, return_loop_outputs=True)
        elif num_loops is not None:
            outputs = model(x_planes, num_loops=num_loops)
        else:
            outputs = model(x_planes)

        if (
            is_ouro
            and isinstance(outputs, dict)
            and "loop_outputs" in outputs
            and outputs.get("halt_probs") is not None
        ):
            from chessfm.chess_transformer.looped_model import compute_ouro_loss

            loop_losses: list[torch.Tensor] = []
            sub_raw: dict[str, Any] = {}
            for loop_out in outputs["loop_outputs"]:
                lo_loss, lo_sub = _unpack_loss_output_raw(loss_fn(loop_out, targets))
                loop_losses.append(lo_loss)
                sub_raw = lo_sub
            ouro_loss, ouro_metrics = compute_ouro_loss(
                loop_losses, outputs["halt_probs"], beta=ouro_beta
            )
            sub_raw = dict(sub_raw)
            sub_raw["ouro_expected_loss"] = ouro_metrics["expected_loss"]
            sub_raw["ouro_entropy"] = ouro_metrics["entropy"]
            sub_raw["ouro_mean_loops"] = ouro_metrics["mean_loops"]
            if deep_sup_weight > 0.0:
                mean_loop_loss = torch.stack(loop_losses).mean()
                final_loop_loss = loop_losses[-1]
                deep_sup_loss = 0.5 * mean_loop_loss + 0.5 * final_loop_loss
                loss = (1.0 - deep_sup_weight) * ouro_loss + deep_sup_weight * deep_sup_loss
                sub_raw["ouro_loss"] = ouro_loss.detach()
                sub_raw["deep_sup_loss"] = deep_sup_loss.detach()
                sub_raw["final_loop_loss"] = final_loop_loss.detach()
                sub_raw["mean_loop_loss"] = mean_loop_loss.detach()
            else:
                loss = ouro_loss
        else:
            loss_out = loss_fn(outputs, targets)
            loss, sub_raw = _unpack_loss_output_raw(loss_out)

    grad_norm_t: torch.Tensor | float = 0.0
    if scaler is not None:
        scaler.scale(loss).backward()
        if grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        if grad_clip_norm > 0:
            grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

    if not sync_metrics:
        max_logit_t, qk_clipped_t = _apply_qk_clip_device_no_sync(model, outputs, qk_clip_tau)
        if max_logit_t is None and isinstance(outputs, dict):
            raw_logit = outputs.get("max_attn_logit")
            if isinstance(raw_logit, torch.Tensor):
                max_logit_t = raw_logit.detach()
        return {
            "_loss_tensor": loss.detach(),
            "_max_logit_tensor": max_logit_t,
            "_qk_clip_count_tensor": qk_clipped_t,
        }

    max_attn_logit, qk_clipped = _maybe_apply_qk_clip_with_count(model, outputs, qk_clip_tau)
    grad_norm = float(
        grad_norm_t.detach().item() if isinstance(grad_norm_t, torch.Tensor) else grad_norm_t
    )
    metrics: dict[str, float] = {
        "loss": float(loss.detach().item()),
        "grad_norm": grad_norm,
    }
    if max_attn_logit is not None:
        metrics["max_attn_logit"] = max_attn_logit
    if qk_clipped > 0:
        metrics["qk_clip_triggered"] = float(qk_clipped)
    for k, v in sub_raw.items():
        metrics[k] = float(v.detach().item() if isinstance(v, torch.Tensor) else v)
    return metrics


def _resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def _detect_gpu_peak_bf16_flops(device: torch.device) -> tuple[str, float]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return "cpu", 0.0
    name = torch.cuda.get_device_name(device)
    upper = name.upper()
    for key, peak in _GPU_BF16_PEAK_FLOPS.items():
        if key in upper:
            return name, peak
    return name, 100e12


def _build_default_model(config: TrainConfig) -> tuple[nn.Module, Any]:
    from chessfm.chess_transformer.config import get_config

    overrides: dict[str, Any] = {}
    if config.bias_type is not None:
        overrides["bias_type"] = config.bias_type
    if config.loop_regime is not None:
        overrides["loop_regime"] = config.loop_regime
    if config.injection_type is not None:
        overrides["injection_type"] = config.injection_type

    model_cfg = get_config(config.model_preset, **overrides)
    if config.looped_mode or model_cfg.loop_regime != "none":
        from chessfm.chess_transformer.looped_model import LoopChessTransformer

        model: nn.Module = LoopChessTransformer(model_cfg)
    else:
        from chessfm.chess_transformer.model import ChessTransformer

        model = ChessTransformer(model_cfg)
    return model, model_cfg


def _build_optimizer(model: nn.Module, config: TrainConfig) -> Any:
    if config.optimizer_type in {"muon", "normuon"} and config.use_muon:
        try:
            from chessfm.chess_transformer.muon import build_hybrid_optimizer

            return build_hybrid_optimizer(
                model,
                lr_muon=config.lr_muon,
                lr_adamw=config.lr_adamw,
                weight_decay_muon=config.weight_decay,
                weight_decay_adamw=config.weight_decay,
                use_normuon=(config.optimizer_type == "normuon"),
            )
        except (ImportError, TypeError):
            pass
    params = list(model.parameters())
    adamw_kwargs: dict[str, Any] = {
        "lr": config.lr_adamw,
        "betas": (0.9, 0.95),
        "weight_decay": config.weight_decay,
    }
    if params and all(p.is_cuda and p.is_floating_point() for p in params):
        try:
            return torch.optim.AdamW(params, fused=True, **adamw_kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, **adamw_kwargs)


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


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    val_loader: Any,
    loss_fn: Any,
    device: torch.device,
    *,
    precision: str = "fp32",
    max_batches: int = 20,
    num_loops: int | None = None,
) -> dict[str, float]:
    """Evaluate validation loss, policy loss, top-1 move accuracy, and WDL loss."""
    was_training = model.training
    model.eval()
    use_autocast = precision in {"bf16", "fp8"} and device.type in {"cuda", "cpu"}
    autocast_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_autocast
        else contextlib.nullcontext()
    )

    total_loss = 0.0
    total_policy = 0.0
    total_wdl = 0.0
    total_correct = 0
    total_samples = 0
    batches_run = 0

    if hasattr(val_loader, "set_state"):
        val_loader.set_state(
            {
                "seed": getattr(val_loader, "seed", 42),
                "epoch": -1,
                "block_cursor": 0,
                "in_block_cursor": 0,
                "steps_yielded": 0,
            }
        )

    try:
        for batch in val_loader:
            if batches_run >= max_batches:
                break
            x_planes, targets = _prepare_batch_on_device(batch, device)
            with autocast_ctx:
                if num_loops is not None:
                    outputs = model(x_planes, num_loops=num_loops)
                else:
                    outputs = model(x_planes)
                loss_t, sub = _unpack_loss_output(loss_fn(outputs, targets))

            bsz = int(x_planes.shape[0])
            total_loss += float(loss_t.detach().item()) * bsz
            total_policy += float(sub.get("policy_loss", 0.0)) * bsz
            total_wdl += float(sub.get("wdl_loss", 0.0)) * bsz
            if "target_move" in targets and "policy_logits" in outputs:
                preds = outputs["policy_logits"].argmax(dim=-1)
                total_correct += int((preds == targets["target_move"].long()).sum().item())
            total_samples += bsz
            batches_run += 1
    finally:
        if was_training:
            model.train()

    denom = max(total_samples, 1)
    return {
        "val_loss": total_loss / denom,
        "val_policy_loss": total_policy / denom,
        "val_top1": total_correct / denom,
        "val_wdl_loss": total_wdl / denom,
        "val_samples": float(total_samples),
    }


def _estimate_ouro_adjusted_flops(model_cfg: Any, num_loops: int | None) -> float:
    from chessfm.chess_transformer.config import estimate_flops_per_pos

    base_flops = estimate_flops_per_pos(model_cfg, num_loops=num_loops, training=True)
    if getattr(model_cfg, "loop_regime", "none") != "ouro_halt":
        return base_flops
    loops = model_cfg.default_loops if num_loops is None else num_loops
    if loops <= 1:
        return base_flops
    d = model_cfg.d_model
    block_params = 4 * d * d + 3 * d * model_cfg.d_ff
    extra_coda_params = (loops - 1) * model_cfg.n_coda * block_params
    extra_coda_flops = 6.0 * float(extra_coda_params) * float(model_cfg.seq_len) * 1.09
    return base_flops + extra_coda_flops


def run_training(
    config: TrainConfig,
    dataset: Dataset[tuple[torch.Tensor, dict[str, torch.Tensor]]] | Any | None = None,
    model: nn.Module | None = None,
    loss_fn: Any | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    train_loader: Any | None = None,
    val_loader: Any | None = None,
) -> dict[str, Any]:
    """Run the ChessTransformer training loop for ``config.total_steps`` steps."""
    from chessfm.chess_transformer.data import FastShardBatchLoader

    seed_everything(config.seed)
    device = _resolve_device(config.device)
    if device.type == "cuda" and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    model_cfg = None
    if model is None:
        model, model_cfg = _build_default_model(config)
    else:
        model_cfg = getattr(model, "config", None)
    model = model.to(device)

    raw_model = model
    if config.init_from:
        n_loaded = load_initial_weights(config.init_from, raw_model, map_location="cpu")
        print(
            f"[init-from] Loaded {n_loaded} tensors strictly from {config.init_from}",
            flush=True,
        )

    is_dynamic_horizon = config.horizon_sampling != "fixed" or (
        getattr(model_cfg, "loop_regime", None) == "huginn_dory" and config.num_loops is None
    )

    if config.compile_model and hasattr(torch, "compile"):
        if hasattr(raw_model, "core_blocks"):
            # Compile each Transformer block in-place so state_dict keys stay 100%
            # unchanged and looped models never trigger multi-minute unrolled
            # fullgraph Inductor compilation hangs.
            for block_list_name in ("prelude_blocks", "core_blocks", "coda_blocks"):
                blocks = getattr(raw_model, block_list_name, None)
                if blocks is not None:
                    for blk in blocks:
                        blk.compile(mode=config.compile_mode)
            for mod_name in ("embedder", "heads"):
                submod = getattr(raw_model, mod_name, None)
                if submod is not None and hasattr(submod, "compile"):
                    submod.compile(mode=config.compile_mode)
            horizon_tag = "dynamic-horizon" if is_dynamic_horizon else "looped"
            print(
                f"[compile] Compiled prelude/core/coda blocks + embedder/heads in-place "
                f"(mode={config.compile_mode}) for {horizon_tag} training",
                flush=True,
            )
        else:
            model = torch.compile(model, mode=config.compile_mode, fullgraph=True)

    if optimizer is None:
        optimizer = _build_optimizer(model, config)
    if loss_fn is None:
        loss_fn = _build_loss_fn(raw_model, model_cfg)
    if isinstance(loss_fn, nn.Module):
        loss_fn = loss_fn.to(device)

    base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    schedule = WSDSchedule(
        total_steps=config.total_steps,
        warmup_steps=config.warmup_steps,
        cooldown_steps=config.cooldown_steps,
        min_lr_ratio=config.min_lr_ratio,
    )

    # Resolve loader: explicit train_loader > FastShardBatchLoader passed as dataset > DataLoader
    loader_obj: Any
    owned_fast_loader = False
    if train_loader is not None:
        loader_obj = train_loader
    elif isinstance(dataset, FastShardBatchLoader):
        loader_obj = dataset
    elif dataset is not None:
        loader_obj = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
    else:
        raise ValueError("Either dataset or train_loader must be provided to run_training")

    owned_val_loader = False
    if val_loader is None and config.val_shards:
        val_loader = FastShardBatchLoader(
            config.val_shards,
            batch_size=config.batch_size,
            seed=config.seed,
            shuffle=False,
            unpack_on_device=config.unpack_on_device,
            prefetch_batches=0,
            pin_memory=(device.type == "cuda"),
            infinite=False,
        )
        owned_val_loader = True

    start_step = 0
    if config.resume_from:
        meta = load_checkpoint(
            config.resume_from,
            model=model,
            optimizer=optimizer,
            restore_rng=True,
            map_location="cpu",
        )
        start_step = int(meta.get("step", 0))
        cursor = meta.get("data_cursor")
        if isinstance(cursor, dict) and cursor and hasattr(loader_obj, "set_state"):
            loader_obj.set_state(cursor)

    data_iter = iter(loader_obj)

    history: list[dict[str, float]] = []
    val_history: list[dict[str, float]] = []
    last_ckpt: Path | None = None
    step = start_step

    total_to_run = max(0, config.total_steps - start_step)
    if config.warmup_probe_steps is not None:
        warmup_probe = min(max(0, int(config.warmup_probe_steps)), max(0, total_to_run - 1))
    else:
        warmup_probe = min(20, max(1, total_to_run // 5)) if total_to_run > 2 else 0

    all_losses_finite = True
    all_finite_gpu = torch.tensor(True, device=device, dtype=torch.bool)
    max_attn_logit_seen = 0.0
    max_logit_gpu = torch.tensor(0.0, device=device, dtype=torch.float32)
    qk_clip_triggers = 0
    qk_clip_triggers_gpu = torch.tensor(0, device=device, dtype=torch.int64)
    last_synced_metrics: dict[str, float] = {}

    t_run_start = time.perf_counter()
    t_probe_start: float | None = None
    if warmup_probe == 0:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t_probe_start = time.perf_counter()

    metrics_jsonl_path = Path(config.metrics_jsonl) if config.metrics_jsonl else None
    if metrics_jsonl_path is not None:
        metrics_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        if not config.resume_from and metrics_jsonl_path.exists():
            metrics_jsonl_path.write_text("", encoding="utf-8")

    def _append_metrics_jsonl(record: dict[str, Any]) -> None:
        if metrics_jsonl_path is None:
            return
        with metrics_jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    best_val_loss = float("inf")
    best_safetensors_path: str | None = None
    latest_safetensors_path: str | None = None
    stopped_early_wall_budget = False
    wall_cooldown_triggered = False
    wall_cooldown_start_step: int | None = None
    effective_total_steps = int(config.total_steps)
    max_wall_sec = (
        float(config.max_wall_minutes) * 60.0
        if config.max_wall_minutes is not None and config.max_wall_minutes > 0.0
        else None
    )
    cooldown_wall_sec = (
        float(config.cooldown_wall_minutes) * 60.0
        if config.cooldown_wall_minutes is not None and config.cooldown_wall_minutes > 0.0
        else None
    )

    horizon_gen = torch.Generator(device="cpu").manual_seed(config.seed + 7919)
    horizon_histogram: dict[int, int] = {}

    steps_executed = 0
    try:
        for step in range(start_step + 1, config.total_steps + 1):
            mult = schedule(step - 1)
            for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
                group["lr"] = base_lr * mult

            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader_obj)
                batch = next(data_iter)

            step_num_loops = sample_training_horizon(config, model_cfg, generator=horizon_gen)
            if step_num_loops is not None:
                horizon_histogram[step_num_loops] = horizon_histogram.get(step_num_loops, 0) + 1

            should_log = (
                (config.log_every > 0 and step % config.log_every == 0)
                or step == effective_total_steps
                or (config.save_every > 0 and step % config.save_every == 0)
            )
            # On CPU syncing is free, so record every step to preserve full history;
            # on CUDA sync only on log/save/final steps to avoid per-step pipeline stalls.
            sync_this_step = (device.type != "cuda") or should_log

            step_out = train_step(
                model=model,
                batch=batch,
                loss_fn=loss_fn,
                optimizer=optimizer,
                qk_clip_tau=config.qk_clip_tau,
                precision=config.precision,
                grad_clip_norm=config.grad_clip_norm,
                num_loops=step_num_loops,
                ouro_beta=config.ouro_beta,
                deep_sup_weight=config.deep_sup_weight,
                sync_metrics=sync_this_step,
            )
            steps_executed += 1

            if sync_this_step:
                step_metrics: dict[str, float] = dict(step_out)
                step_metrics["step"] = float(step)
                step_metrics["lr_mult"] = float(mult)
                if step_num_loops is not None:
                    step_metrics["step_num_loops"] = float(step_num_loops)
                history.append(step_metrics)
                last_synced_metrics = step_metrics

                if not math.isfinite(step_metrics["loss"]):
                    all_losses_finite = False
                if "max_attn_logit" in step_metrics:
                    max_attn_logit_seen = max(max_attn_logit_seen, step_metrics["max_attn_logit"])
                if "qk_clip_triggered" in step_metrics:
                    qk_clip_triggers += int(step_metrics["qk_clip_triggered"])

                if should_log:
                    elapsed_so_far = max(1e-6, time.perf_counter() - t_run_start)
                    pos_s = (steps_executed * config.batch_size) / elapsed_so_far
                    loop_str = f" R={step_num_loops}" if step_num_loops is not None else ""
                    ouro_r_str = (
                        f" E[R]={step_metrics['ouro_mean_loops']:.2f}"
                        if "ouro_mean_loops" in step_metrics
                        else ""
                    )
                    print(
                        f"[step {step}/{config.total_steps}]{loop_str}{ouro_r_str} "
                        f"loss={step_metrics['loss']:.4f} "
                        f"policy={step_metrics.get('policy_loss', 0.0):.4f} "
                        f"wdl={step_metrics.get('wdl_loss', 0.0):.4f} "
                        f"mlh={step_metrics.get('mlh_loss', 0.0):.4f} "
                        f"pv={step_metrics.get('pv_loss', 0.0):.4f} "
                        f"lr_mult={mult:.4f} "
                        f"max_logit={step_metrics.get('max_attn_logit', 0.0):.2f} "
                        f"pos/s={pos_s:,.0f}",
                        flush=True,
                    )
                    _append_metrics_jsonl(
                        {
                            "event": "train",
                            "step": int(step),
                            "elapsed_sec": round(elapsed_so_far, 2),
                            "pos_per_sec": round(pos_s, 2),
                            **{k: float(v) for k, v in step_metrics.items()},
                        }
                    )
            else:
                loss_t = step_out.get("_loss_tensor")
                if isinstance(loss_t, torch.Tensor):
                    all_finite_gpu = all_finite_gpu & torch.isfinite(loss_t)
                logit_t = step_out.get("_max_logit_tensor")
                if isinstance(logit_t, torch.Tensor):
                    max_logit_gpu = torch.maximum(max_logit_gpu, logit_t.float())
                clip_t = step_out.get("_qk_clip_count_tensor")
                if isinstance(clip_t, torch.Tensor):
                    qk_clip_triggers_gpu = qk_clip_triggers_gpu + clip_t.to(
                        device=device, dtype=torch.int64
                    )

            if warmup_probe > 0 and steps_executed == warmup_probe:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                t_probe_start = time.perf_counter()

            elapsed_now = time.perf_counter() - t_run_start
            if (
                cooldown_wall_sec is not None
                and not wall_cooldown_triggered
                and step > config.warmup_steps
                and step < schedule.decay_start
                and elapsed_now >= cooldown_wall_sec
            ):
                probe_elapsed = max(1e-3, time.perf_counter() - (t_probe_start or t_run_start))
                probe_steps = max(1, steps_executed - warmup_probe)
                steps_per_sec_est = max(1e-3, float(probe_steps) / probe_elapsed)
                if max_wall_sec is not None:
                    # Leave a small buffer before max_wall_sec for final val + export
                    safety_buf = min(30.0, 0.15 * max(0.0, max_wall_sec - cooldown_wall_sec))
                    rem_sec = max(5.0, (max_wall_sec - safety_buf) - elapsed_now)
                    cd_steps = max(1, int(round(rem_sec * steps_per_sec_est)))
                else:
                    cd_steps = max(1, config.cooldown_steps)
                new_total = min(config.total_steps, step + cd_steps)
                if new_total < config.total_steps:
                    effective_total_steps = new_total
                    schedule = WSDSchedule(
                        total_steps=effective_total_steps,
                        warmup_steps=0,
                        cooldown_steps=max(1, effective_total_steps - step),
                        min_lr_ratio=config.min_lr_ratio,
                    )
                    wall_cooldown_triggered = True
                    wall_cooldown_start_step = int(step)
                    print(
                        f"[wall-cooldown] Elapsed {elapsed_now / 60.0:.2f}m >= "
                        f"{config.cooldown_wall_minutes:.2f}m at step {step}/{config.total_steps}; "
                        f"triggering smooth cosine cooldown over {effective_total_steps - step} steps "
                        f"(est {steps_per_sec_est:.1f} steps/s -> stop at step {effective_total_steps}).",
                        flush=True,
                    )

            hit_wall_budget = (
                max_wall_sec is not None
                and step < effective_total_steps
                and elapsed_now >= max_wall_sec
            )
            reached_effective_end = step >= effective_total_steps

            should_eval = (
                val_loader is not None
                and config.val_every > 0
                and (step % config.val_every == 0 or reached_effective_end or hit_wall_budget)
            )
            if should_eval:
                val_metrics = evaluate_validation(
                    model=model,
                    val_loader=val_loader,
                    loss_fn=loss_fn,
                    device=device,
                    precision=config.precision,
                    max_batches=config.val_batches,
                    num_loops=config.num_loops,
                )
                val_metrics["step"] = float(step)
                val_history.append(val_metrics)
                print(
                    f"[val step {step}/{effective_total_steps}] "
                    f"val_loss={val_metrics['val_loss']:.4f} "
                    f"val_policy={val_metrics['val_policy_loss']:.4f} "
                    f"val_top1={val_metrics['val_top1']:.4f} "
                    f"val_wdl={val_metrics['val_wdl_loss']:.4f}",
                    flush=True,
                )
                _append_metrics_jsonl(
                    {
                        "event": "val",
                        "step": int(step),
                        "elapsed_sec": round(time.perf_counter() - t_run_start, 2),
                        **{k: float(v) for k, v in val_metrics.items()},
                    }
                )
                if (
                    math.isfinite(val_metrics["val_loss"])
                    and val_metrics["val_loss"] < best_val_loss
                ):
                    best_val_loss = float(val_metrics["val_loss"])
                    if config.save_every > 0 or config.export_safetensors:
                        best_safetensors_path = str(
                            export_model_safetensors(
                                raw_model, Path(config.checkpoint_dir) / "best.safetensors"
                            )
                        )

            if (
                (config.save_every > 0 and step % config.save_every == 0)
                or hit_wall_budget
                or (reached_effective_end and wall_cooldown_triggered)
            ):
                ckpt_path = Path(config.checkpoint_dir) / f"step_{step:07d}.pt"
                cursor_state = loader_obj.get_state() if hasattr(loader_obj, "get_state") else {}
                last_ckpt = save_checkpoint(
                    ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    step=step,
                    config=config,
                    data_cursor=cursor_state,
                    metrics=last_synced_metrics,
                )
                latest_safetensors_path = str(
                    export_model_safetensors(
                        raw_model, Path(config.checkpoint_dir) / "latest.safetensors"
                    )
                )

            if hit_wall_budget or reached_effective_end:
                if hit_wall_budget or wall_cooldown_triggered:
                    stopped_early_wall_budget = step < config.total_steps
                    elapsed_min = (time.perf_counter() - t_run_start) / 60.0
                    reason = (
                        "completed wall-clock cosine cooldown"
                        if (wall_cooldown_triggered and reached_effective_end)
                        else f"reached max_wall_minutes={config.max_wall_minutes:.2f}"
                    )
                    print(
                        f"[wall-budget] {reason} (elapsed={elapsed_min:.2f}m) "
                        f"at step {step}/{config.total_steps}; "
                        f"saved checkpoints and stopping cleanly.",
                        flush=True,
                    )
                break
    finally:
        if owned_fast_loader and hasattr(loader_obj, "close"):
            loader_obj.close()
        if owned_val_loader and val_loader is not None and hasattr(val_loader, "close"):
            val_loader.close()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_gb = float(torch.cuda.max_memory_allocated(device)) / float(1024**3)
        all_losses_finite = all_losses_finite and bool(all_finite_gpu.item())
        max_attn_logit_seen = max(max_attn_logit_seen, float(max_logit_gpu.item()))
        qk_clip_triggers += int(qk_clip_triggers_gpu.item())
    else:
        peak_vram_gb = 0.0
        qk_clip_triggers += int(qk_clip_triggers_gpu.item())

    t_probe_end = time.perf_counter()
    if t_probe_start is None:
        t_probe_start = t_run_start
    elapsed_probe = max(1e-9, t_probe_end - t_probe_start)
    timed_steps = max(1, steps_executed - warmup_probe) if steps_executed > 0 else 0
    steps_per_sec = float(timed_steps) / elapsed_probe if timed_steps > 0 else 0.0
    pos_per_sec = steps_per_sec * float(config.batch_size)

    gpu_name, peak_bf16_flops = _detect_gpu_peak_bf16_flops(device)
    flops_per_pos = 0.0
    ouro_adj_flops = 0.0
    if model_cfg is not None:
        from chessfm.chess_transformer.config import estimate_flops_per_pos

        eff_loops = (
            config.num_loops
            if config.num_loops is not None
            else getattr(model_cfg, "default_loops", None)
        )
        flops_per_pos = estimate_flops_per_pos(model_cfg, num_loops=eff_loops, training=True)
        ouro_adj_flops = _estimate_ouro_adjusted_flops(model_cfg, num_loops=eff_loops)

    mfu_pct = (
        (flops_per_pos * pos_per_sec / peak_bf16_flops) * 100.0 if peak_bf16_flops > 0.0 else 0.0
    )
    ouro_adj_mfu_pct = (
        (ouro_adj_flops * pos_per_sec / peak_bf16_flops) * 100.0 if peak_bf16_flops > 0.0 else 0.0
    )

    param_count = int(sum(p.numel() for p in raw_model.parameters()))
    speed_probe_report: dict[str, Any] = {
        "preset": config.model_preset,
        "looped_mode": bool(
            config.looped_mode or (model_cfg is not None and model_cfg.loop_regime != "none")
        ),
        "loop_regime": getattr(model_cfg, "loop_regime", "none")
        if model_cfg is not None
        else "none",
        "bias_type": getattr(model_cfg, "bias_type", "unknown")
        if model_cfg is not None
        else "unknown",
        "optimizer_type": config.optimizer_type,
        "precision": config.precision,
        "compile_model": config.compile_model,
        "compile_mode": config.compile_mode,
        "batch_size": config.batch_size,
        "total_steps": config.total_steps,
        "warmup_probe_steps": warmup_probe,
        "timed_steps": timed_steps,
        "device": str(device),
        "gpu_name": gpu_name,
        "param_count": param_count,
        "elapsed_sec": round(elapsed_probe, 4),
        "steps_per_sec": round(steps_per_sec, 4),
        "pos_per_sec": round(pos_per_sec, 2),
        "flops_per_pos": flops_per_pos,
        "ouro_adjusted_flops_per_pos": ouro_adj_flops,
        "mfu_pct": round(mfu_pct, 3),
        "ouro_adjusted_mfu_pct": round(ouro_adj_mfu_pct, 3),
        "peak_vram_gb": round(peak_vram_gb, 4),
        "all_losses_finite": bool(all_losses_finite),
        "final_loss": float(last_synced_metrics.get("loss", float("nan"))),
        "policy_loss": float(last_synced_metrics.get("policy_loss", 0.0)),
        "hl_gauss_loss": float(last_synced_metrics.get("hl_gauss_loss", 0.0)),
        "wdl_loss": float(last_synced_metrics.get("wdl_loss", 0.0)),
        "mlh_loss": float(last_synced_metrics.get("mlh_loss", 0.0)),
        "pv_loss": float(last_synced_metrics.get("pv_loss", 0.0)),
        "max_attn_logit": round(max_attn_logit_seen, 4),
        "qk_clip_triggers": int(qk_clip_triggers),
        "val_shards_count": len(config.val_shards),
        "val_history": val_history,
        "final_val_loss": float(val_history[-1]["val_loss"]) if val_history else None,
        "final_val_policy_loss": float(val_history[-1]["val_policy_loss"]) if val_history else None,
        "final_val_top1": float(val_history[-1]["val_top1"]) if val_history else None,
        "final_val_wdl_loss": float(val_history[-1]["val_wdl_loss"]) if val_history else None,
        "final_step": int(step),
        "positions_seen": int(steps_executed * config.batch_size),
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
        "stopped_early_wall_budget": bool(stopped_early_wall_budget),
        "wall_cooldown_triggered": bool(wall_cooldown_triggered),
        "wall_cooldown_start_step": wall_cooldown_start_step,
        "effective_total_steps": int(effective_total_steps),
        "best_safetensors": best_safetensors_path,
        "latest_safetensors": latest_safetensors_path,
        "init_from": config.init_from,
        "horizon_sampling": config.horizon_sampling,
        "deep_sup_weight": float(config.deep_sup_weight),
        "ouro_beta": float(config.ouro_beta),
        "horizon_histogram": {str(k): int(v) for k, v in sorted(horizon_histogram.items())},
        "mean_train_loops": (
            round(
                sum(k * v for k, v in horizon_histogram.items())
                / max(1, sum(horizon_histogram.values())),
                4,
            )
            if horizon_histogram
            else None
        ),
        "excluded_records_count": int(getattr(loader_obj, "excluded_records_count", 0)),
    }

    exported_safetensors_path: str | None = None
    if config.export_safetensors:
        exported_safetensors_path = str(
            export_model_safetensors(raw_model, config.export_safetensors)
        )
        speed_probe_report["exported_safetensors"] = exported_safetensors_path

    exported_ref_logits_path: str | None = None
    if config.export_ref_logits:
        exported_ref_logits_path = str(
            export_model_ref_logits(raw_model, config.export_ref_logits, num_loops=config.num_loops)
        )
        speed_probe_report["exported_ref_logits"] = exported_ref_logits_path

    report_path_str: str | None = None
    if config.speed_probe or config.report_out:
        target_report = (
            Path(config.report_out)
            if config.report_out
            else Path(config.checkpoint_dir) / "speed_probe_report.json"
        )
        target_report.parent.mkdir(parents=True, exist_ok=True)
        tmp_rep = Path(f"{target_report}.tmp")
        tmp_rep.write_text(json.dumps(speed_probe_report, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_rep, target_report)
        report_path_str = str(target_report)
        print(
            f"[SPEED-PROBE] preset={config.model_preset} bs={config.batch_size} "
            f"steps/s={steps_per_sec:.2f} pos/s={pos_per_sec:,.0f} "
            f"mfu={mfu_pct:.2f}% (ouro_adj={ouro_adj_mfu_pct:.2f}%) "
            f"peak_vram={peak_vram_gb:.2f}GB finite={all_losses_finite} "
            f"max_logit={max_attn_logit_seen:.2f} qk_clips={qk_clip_triggers} "
            f"report={report_path_str}",
            flush=True,
        )

    return {
        "final_step": step,
        "final_loss": history[-1]["loss"] if history else float("nan"),
        "history": history,
        "val_history": val_history,
        "checkpoint_path": str(last_ckpt) if last_ckpt is not None else None,
        "speed_probe_report": speed_probe_report,
        "report_path": report_path_str,
        "exported_safetensors": exported_safetensors_path,
        "exported_ref_logits": exported_ref_logits_path,
        "best_safetensors": best_safetensors_path,
        "latest_safetensors": latest_safetensors_path,
        "stopped_early_wall_budget": stopped_early_wall_budget,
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
            "mlh_plies": torch.tensor(20 + (idx % 40), dtype=torch.long),
            "pv_moves": torch.tensor(
                [(idx + k + 1) % 1968 for k in range(self._pv_horizon)], dtype=torch.long
            ),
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
    parser.add_argument("--val-shards", nargs="+", default=None, help="Validation *.bin shards")
    parser.add_argument("--val-dir", default=None, help="Directory with validation *.bin shards")
    parser.add_argument(
        "--val-every",
        "--eval-every",
        dest="val_every",
        type=int,
        default=0,
        help="Run validation every N steps",
    )
    parser.add_argument("--val-batches", type=int, default=20, help="Validation batches per eval")
    parser.add_argument("--preset", default="scale_50m", help="ChessTransformerConfig preset name")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--optimizer",
        choices=["muon", "normuon", "adamw"],
        default="muon",
        help="Optimizer family (muon, normuon, or adamw)",
    )
    parser.add_argument(
        "--no-muon",
        action="store_true",
        dest="no_muon",
        help="Alias for --optimizer adamw",
    )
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
    parser.add_argument("--compile-mode", default="max-autotune-no-cudagraphs")
    parser.add_argument("--qk-clip-tau", type=float, default=100.0)
    parser.add_argument(
        "--checkpoint-dir",
        "--output-dir",
        dest="checkpoint_dir",
        default="checkpoints/chess_transformer",
        help="Directory to write checkpoints",
    )
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--looped", action="store_true", dest="looped_mode")
    parser.add_argument("--bias-type", default=None)
    parser.add_argument("--loop-regime", default=None)
    parser.add_argument("--injection-type", default=None)
    parser.add_argument("--num-loops", type=int, default=None)
    parser.add_argument(
        "--horizon-sampling",
        choices=["fixed", "uniform", "pln", "discrete_pln"],
        default="fixed",
        help="Training loop-horizon sampling strategy for looped models",
    )
    parser.add_argument("--min-train-loops", type=int, default=None)
    parser.add_argument("--max-train-loops", type=int, default=None)
    parser.add_argument("--pln-mean-loops", type=float, default=None)
    parser.add_argument("--pln-sigma", type=float, default=0.45)
    parser.add_argument(
        "--horizon-choices",
        default="",
        help="Optional comma-separated discrete loop horizons (e.g. '4,8,12,16') for discrete_pln/uniform",
    )
    parser.add_argument("--ouro-beta", type=float, default=0.01)
    parser.add_argument(
        "--deep-sup-weight",
        type=float,
        default=0.0,
        help="Auxiliary weight in [0, 1] mixing 0.5*mean(L_1..R)+0.5*L_R with Ouro halting loss",
    )
    parser.add_argument("--resume", default=None, help="Checkpoint path for Gate K3 exact resume")
    parser.add_argument(
        "--init-from",
        default=None,
        help="Initialize model weights strictly from .safetensors or .pt with fresh optimizer/schedule",
    )
    parser.add_argument(
        "--exclude-puzzles-csv",
        default=None,
        help="Optional DeepMind/Lichess puzzles CSV whose 34-byte board keys are excluded from training",
    )
    parser.add_argument(
        "--shard-start",
        type=int,
        default=0,
        help="Optional starting shard index when discovering shards from --data-dir",
    )
    parser.add_argument(
        "--report-out", default=None, help="Output path for JSON speed-probe report"
    )
    parser.add_argument("--warmup-probe-steps", type=int, default=None)
    parser.add_argument("--export-safetensors", default=None, help="Export final .safetensors path")
    parser.add_argument(
        "--export-ref-logits",
        default=None,
        help="Export deterministic FP32 reference forward logits JSON for Gate K6 verification",
    )
    parser.add_argument(
        "--metrics-jsonl",
        default=None,
        help="Optional JSONL path to stream train/val step telemetry",
    )
    parser.add_argument(
        "--max-wall-minutes",
        type=float,
        default=None,
        help="Graceful wall-clock budget cap in minutes (runs final eval + saves checkpoints before exiting)",
    )
    parser.add_argument(
        "--cooldown-wall-minutes",
        type=float,
        default=None,
        help="Optional wall-clock threshold in minutes to smoothly trigger WSD cosine cooldown before --max-wall-minutes",
    )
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
    if args.no_muon:
        args.optimizer = "adamw"
    if not args.shards and not args.data_dir and not args.speed_probe:
        parser.error("one of --shards, --data-dir, or --speed-probe is required")
    return args


def main(argv: list[str] | None = None) -> dict[str, Any]:
    from chessfm.chess_transformer.config import get_config
    from chessfm.chess_transformer.data import FastShardBatchLoader, load_puzzle_exclude_keys_csv

    args = parse_args(argv)
    val_shard_paths: list[str] = list(args.val_shards) if args.val_shards else []
    if not val_shard_paths and args.val_dir:
        vdir = Path(args.val_dir)
        if vdir.is_file():
            val_shard_paths = [str(vdir)]
        elif vdir.is_dir():
            if args.data_dir and vdir.resolve() == Path(args.data_dir).resolve():
                val_shard_paths = [str(p) for p in sorted(vdir.glob("val_*.bin"))]
            else:
                val_shard_paths = [str(p) for p in sorted(vdir.glob("*.bin"))]
    elif not val_shard_paths and not args.val_dir and args.data_dir:
        data_dir_path = Path(args.data_dir)
        if data_dir_path.is_dir():
            all_bins = sorted(data_dir_path.glob("*.bin"))
            named_val = [p for p in all_bins if p.name.startswith("val_")]
            non_val = [p for p in all_bins if not p.name.startswith("val_")]
            if named_val and non_val:
                val_shard_paths = [str(p) for p in named_val]

    horizon_choices: tuple[int, ...] = ()
    if args.horizon_choices:
        horizon_choices = tuple(
            int(tok.strip()) for tok in str(args.horizon_choices).split(",") if tok.strip()
        )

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
        compile_mode=args.compile_mode,
        qk_clip_tau=args.qk_clip_tau,
        checkpoint_dir=args.checkpoint_dir,
        save_every=args.save_every,
        log_every=args.log_every,
        num_workers=args.num_workers,
        seed=args.seed,
        looped_mode=args.looped_mode,
        num_loops=args.num_loops,
        device=args.device,
        use_muon=(args.optimizer != "adamw"),
        optimizer_type=args.optimizer,
        bias_type=args.bias_type,
        loop_regime=args.loop_regime,
        injection_type=args.injection_type,
        resume_from=args.resume,
        init_from=args.init_from,
        val_shards=tuple(val_shard_paths),
        val_every=args.val_every,
        val_batches=args.val_batches,
        speed_probe=args.speed_probe,
        warmup_probe_steps=args.warmup_probe_steps,
        report_out=args.report_out,
        export_safetensors=args.export_safetensors,
        export_ref_logits=args.export_ref_logits,
        metrics_jsonl=args.metrics_jsonl,
        max_wall_minutes=args.max_wall_minutes,
        cooldown_wall_minutes=args.cooldown_wall_minutes,
        ouro_beta=args.ouro_beta,
        deep_sup_weight=args.deep_sup_weight,
        horizon_sampling=args.horizon_sampling,
        min_train_loops=args.min_train_loops,
        max_train_loops=args.max_train_loops,
        pln_mean_loops=args.pln_mean_loops,
        pln_sigma=args.pln_sigma,
        horizon_choices=horizon_choices,
        exclude_puzzles_csv=args.exclude_puzzles_csv,
        shard_start=args.shard_start,
    )
    shard_paths: list[str | Path] = list(args.shards) if args.shards else []
    if not shard_paths and args.data_dir:
        data_dir = Path(args.data_dir)
        if data_dir.is_dir():
            val_resolved = {Path(p).resolve() for p in val_shard_paths}
            candidates = [
                p for p in sorted(data_dir.glob("*.bin")) if p.resolve() not in val_resolved
            ]
            non_val = [p for p in candidates if not p.name.startswith("val_")]
            shard_paths = non_val if non_val else candidates
            if cfg.shard_start > 0:
                if cfg.shard_start >= len(shard_paths):
                    raise ValueError(
                        f"--shard-start={cfg.shard_start} exceeds discovered shard count ({len(shard_paths)})"
                    )
                shard_paths = shard_paths[cfg.shard_start :]

    exclude_keys: set[bytes] | None = None
    if cfg.exclude_puzzles_csv:
        exclude_keys = load_puzzle_exclude_keys_csv(cfg.exclude_puzzles_csv)
        print(
            f"[puzzle-filter] Loaded {len(exclude_keys):,} canonical 34-byte board keys "
            f"from {cfg.exclude_puzzles_csv}",
            flush=True,
        )

    device = _resolve_device(cfg.device)
    if shard_paths:
        loader = FastShardBatchLoader(
            shard_paths,
            batch_size=cfg.batch_size,
            seed=cfg.seed,
            shuffle=True,
            unpack_on_device=cfg.unpack_on_device,
            prefetch_batches=cfg.prefetch_batches if device.type == "cuda" else 0,
            pin_memory=(device.type == "cuda"),
            infinite=True,
            exclude_board_keys=exclude_keys,
        )
        try:
            return run_training(cfg, train_loader=loader)
        finally:
            loader.close()
    elif args.speed_probe:
        model_cfg = get_config(cfg.model_preset)
        dataset = _SyntheticSpeedProbeDataset(
            num_samples=max(cfg.batch_size * 2, 16),
            input_channels=model_cfg.input_channels,
            pv_horizon=model_cfg.pv_horizon,
        )
        return run_training(cfg, dataset)
    else:
        raise FileNotFoundError(f"No ChessPos64 *.bin shards found in --data-dir={args.data_dir!r}")


if __name__ == "__main__":  # pragma: no cover
    main()
