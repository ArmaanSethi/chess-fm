"""ONNX and split WebGPU export wrappers for Dense and Looped Chess Transformers.

Supports:
- Lazy optional dependency detection (``HAS_ONNX``, ``HAS_ORT``) so this module
  imports and runs pure-PyTorch split equivalence verification cleanly even when
  ``onnx`` and ``onnxruntime`` are not installed.
- Pure PyTorch ``nn.Module`` export wrappers for split ``LoopChess-50M`` WebGPU
  deployment: :class:`PreludeExportWrapper`, :class:`CoreStepExportWrapper`,
  :class:`CodaExportWrapper`, and :class:`DenseExportWrapper`.
- :func:`verify_split_equivalence` proving ``coda(core^R(prelude(x), e))``
  matches ``loop_model(x, num_loops=R)`` with ``KL < 1e-6``.
- :func:`export_dense_onnx` and :func:`export_looped_split_onnx` with
  ``webgpu_manifest.json`` generation and quantized footprint estimates.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

HAS_ONNX: bool = importlib.util.find_spec("onnx") is not None
HAS_ORT: bool = importlib.util.find_spec("onnxruntime") is not None

_QUANT_BYTES_PER_PARAM: dict[str, float] = {
    "q4f16": 0.5 * 1.12,  # 4-bit weights + ~12% FP16 group scales
    "int4": 0.5 * 1.12,
    "int8": 1.0 * 1.05,
    "fp16": 2.0,
    "fp32": 4.0,
}


class PreludeExportWrapper(nn.Module):
    """ONNX export wrapper for ``LoopChessTransformer.forward_prelude``.

    Maps ``board_planes: (B, 64, C_in)`` -> ``e: (B, 64, d_model)``.
    """

    def __init__(self, loop_model: nn.Module) -> None:
        super().__init__()
        self.loop_model = loop_model

    def forward(self, board_planes: torch.Tensor) -> torch.Tensor:
        return self.loop_model.forward_prelude(board_planes)


class CoreStepExportWrapper(nn.Module):
    """ONNX export wrapper for a single recurrent core step.

    Maps ``(h_prev: (B, 64, d_model), e: (B, 64, d_model))`` -> ``h_next: (B, 64, d_model)``.
    """

    def __init__(self, loop_model: nn.Module, loop_idx: int = 0) -> None:
        super().__init__()
        self.loop_model = loop_model
        self.loop_idx = int(loop_idx)

    def forward(self, h_prev: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        return self.loop_model.forward_core_step(h_prev, e, loop_idx=self.loop_idx)


class CodaExportWrapper(nn.Module):
    """ONNX export wrapper for ``LoopChessTransformer.forward_coda``.

    Maps ``h_final: (B, 64, d_model)`` -> ``(policy_logits, wdl_logits, mlh)``.
    """

    def __init__(self, loop_model: nn.Module) -> None:
        super().__init__()
        self.loop_model = loop_model

    def forward(self, h_final: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.loop_model.forward_coda(h_final)
        return out["policy_logits"], out["wdl_logits"], out["mlh"]


class DenseExportWrapper(nn.Module):
    """ONNX export wrapper for dense ``ChessTransformer``.

    Maps ``board_planes: (B, 64, C_in)`` -> ``(policy_logits, wdl_logits, mlh)``.
    """

    def __init__(self, dense_model: nn.Module) -> None:
        super().__init__()
        self.dense_model = dense_model

    def forward(
        self, board_planes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.dense_model(board_planes)
        return out["policy_logits"], out["wdl_logits"], out["mlh"]


def _infer_model_dims(model: nn.Module) -> tuple[int, int]:
    """Infer ``(input_channels, d_model)`` from ``model.config`` with sensible defaults."""
    cfg = getattr(model, "config", None)
    input_channels = int(getattr(cfg, "input_channels", 112))
    d_model = int(getattr(cfg, "d_model", 512))
    return input_channels, d_model


def estimate_quantized_size(model: nn.Module, quant: str = "q4f16") -> dict[str, Any]:
    """Estimate serialized model size in bytes and megabytes for a target quantization."""
    q = quant.lower()
    if q not in _QUANT_BYTES_PER_PARAM:
        raise ValueError(
            f"Unsupported quant '{quant}'. Expected one of {sorted(_QUANT_BYTES_PER_PARAM)}."
        )
    param_count = sum(p.numel() for p in model.parameters())
    est_bytes = int(round(param_count * _QUANT_BYTES_PER_PARAM[q]))
    return {
        "quant": q,
        "param_count": param_count,
        "estimated_bytes": est_bytes,
        "estimated_mb": round(est_bytes / (1024 * 1024), 3),
    }


def verify_split_equivalence(
    loop_model: nn.Module,
    *,
    num_loops: int = 4,
    atol: float = 1e-5,
    batch_size: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify purely in PyTorch that split ``prelude -> core^R -> coda`` matches ``loop_model``.

    Checks exact tensor closeness (``atol``) across ``policy_logits``,
    ``wdl_logits``, and ``mlh``, plus policy KL divergence ``KL(p_ref || p_split) < 1e-6``
    and top-1 move agreement.
    """
    was_training = loop_model.training
    loop_model.eval()
    try:
        try:
            device = next(loop_model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

        input_channels, _ = _infer_model_dims(loop_model)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn((batch_size, 64, input_channels), generator=gen, dtype=torch.float32).to(
            device
        )

        prelude = PreludeExportWrapper(loop_model)
        coda = CodaExportWrapper(loop_model)

        with torch.inference_mode():
            ref_out = loop_model(x, num_loops=num_loops)

            e = prelude(x)
            h = e
            for r in range(num_loops):
                step_wrapper = CoreStepExportWrapper(loop_model, loop_idx=r)
                h = step_wrapper(h, e)
            split_policy, split_wdl, split_mlh = coda(h)

            ref_policy = ref_out["policy_logits"].float()
            ref_wdl = ref_out["wdl_logits"].float()
            ref_mlh = ref_out["mlh"].float()

            sp = split_policy.float()
            sw = split_wdl.float()
            sm = split_mlh.float()

            policy_diff = float((ref_policy - sp).abs().max().item())
            wdl_diff = float((ref_wdl - sw).abs().max().item())
            mlh_diff = float((ref_mlh - sm).abs().max().item())

            p_ref = F.softmax(ref_policy.double(), dim=-1).clamp(min=1e-12)
            log_p_split = F.log_softmax(sp.double(), dim=-1)
            kl = float((p_ref * (p_ref.log() - log_p_split)).sum(dim=-1).mean().item())
            kl = max(0.0, kl)

            top1_agree = float(
                (ref_policy.argmax(dim=-1) == sp.argmax(dim=-1)).float().mean().item()
            )

        passed = (
            policy_diff <= atol
            and wdl_diff <= atol
            and mlh_diff <= atol
            and kl < 1e-6
            and top1_agree == 1.0
        )
        return {
            "passed": passed,
            "num_loops": int(num_loops),
            "atol": float(atol),
            "policy_max_abs_diff": policy_diff,
            "wdl_max_abs_diff": wdl_diff,
            "mlh_max_abs_diff": mlh_diff,
            "policy_kl": kl,
            "top1_agreement": top1_agree,
        }
    finally:
        if was_training:
            loop_model.train()


def export_dense_onnx(
    dense_model: nn.Module,
    output_path: str | Path,
    *,
    opset: int = 17,
    quant: str = "fp16",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Export a dense ``ChessTransformer`` to a single ONNX file (or return dry-run plan)."""
    out_path = Path(output_path)
    input_channels, d_model = _infer_model_dims(dense_model)
    size_info = estimate_quantized_size(dense_model, quant=quant)

    manifest: dict[str, Any] = {
        "architecture": "dense_chess_transformer",
        "output_path": str(out_path),
        "opset": int(opset),
        "input_channels": input_channels,
        "d_model": d_model,
        "has_onnx": HAS_ONNX,
        "has_ort": HAS_ORT,
        "size_estimate": size_info,
        "exported": False,
    }

    if dry_run:
        manifest["reason"] = "dry_run"
        return manifest
    if not HAS_ONNX:
        manifest["reason"] = "onnx_not_installed"
        return manifest

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = DenseExportWrapper(dense_model).eval()
    dummy_x = torch.zeros((1, 64, input_channels), dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_x,),
        str(out_path),
        opset_version=int(opset),
        input_names=["board_planes"],
        output_names=["policy_logits", "wdl_logits", "mlh"],
        dynamic_axes={
            "board_planes": {0: "batch"},
            "policy_logits": {0: "batch"},
            "wdl_logits": {0: "batch"},
            "mlh": {0: "batch"},
        },
    )
    manifest["exported"] = True
    manifest["reason"] = "ok"
    return manifest


def export_looped_split_onnx(
    loop_model: nn.Module,
    output_dir: str | Path,
    *,
    opset: int = 17,
    quant: str = "q4f16",
    max_loops: int = 64,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Export ``LoopChess`` as 3 split ONNX graphs + ``webgpu_manifest.json``.

    Produces (or plans in dry-run / no-ONNX mode):
    - ``prelude.onnx``: ``(B, 64, C_in) -> e (B, 64, d_model)``
    - ``core_step.onnx``: ``(h_prev, e) -> h_next``
    - ``coda.onnx``: ``h_final -> (policy_logits, wdl_logits, mlh)``
    - ``webgpu_manifest.json``: metadata, FP16 recurrent state size, and
      quantized footprint estimates for ``q4f16``, ``int8``, and ``fp16``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    input_channels, d_model = _infer_model_dims(loop_model)

    prelude_path = out_dir / "prelude.onnx"
    core_path = out_dir / "core_step.onnx"
    coda_path = out_dir / "coda.onnx"
    manifest_path = out_dir / "webgpu_manifest.json"

    size_estimates = {
        q: estimate_quantized_size(loop_model, quant=q) for q in ("q4f16", "int8", "fp16")
    }
    state_bytes_fp16 = 64 * d_model * 2  # (1, 64, d_model) in FP16

    manifest: dict[str, Any] = {
        "architecture": "loop_chess_transformer_split",
        "opset": int(opset),
        "quant": quant.lower(),
        "max_loops": int(max_loops),
        "input_channels": input_channels,
        "d_model": d_model,
        "state_bytes_fp16": state_bytes_fp16,
        "state_bytes_fp16_with_e": state_bytes_fp16 * 2,
        "graphs": {
            "prelude": {
                "file": prelude_path.name,
                "inputs": {"board_planes": ["batch", 64, input_channels]},
                "outputs": {"e": ["batch", 64, d_model]},
            },
            "core_step": {
                "file": core_path.name,
                "inputs": {
                    "h_prev": ["batch", 64, d_model],
                    "e": ["batch", 64, d_model],
                },
                "outputs": {"h_next": ["batch", 64, d_model]},
            },
            "coda": {
                "file": coda_path.name,
                "inputs": {"h_final": ["batch", 64, d_model]},
                "outputs": {
                    "policy_logits": ["batch", 1968],
                    "wdl_logits": ["batch", 3],
                    "mlh": ["batch", 1],
                },
            },
        },
        "size_estimates": size_estimates,
        "selected_size_estimate": estimate_quantized_size(loop_model, quant=quant),
        "has_onnx": HAS_ONNX,
        "has_ort": HAS_ORT,
        "exported": False,
        "manifest_path": str(manifest_path),
    }

    if dry_run:
        manifest["reason"] = "dry_run"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    if not HAS_ONNX:
        manifest["reason"] = "onnx_not_installed"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    prelude_w = PreludeExportWrapper(loop_model).eval()
    core_w = CoreStepExportWrapper(loop_model, loop_idx=0).eval()
    coda_w = CodaExportWrapper(loop_model).eval()

    dummy_x = torch.zeros((1, 64, input_channels), dtype=torch.float32)
    dummy_h = torch.zeros((1, 64, d_model), dtype=torch.float32)

    torch.onnx.export(
        prelude_w,
        (dummy_x,),
        str(prelude_path),
        opset_version=int(opset),
        input_names=["board_planes"],
        output_names=["e"],
        dynamic_axes={"board_planes": {0: "batch"}, "e": {0: "batch"}},
    )
    torch.onnx.export(
        core_w,
        (dummy_h, dummy_h),
        str(core_path),
        opset_version=int(opset),
        input_names=["h_prev", "e"],
        output_names=["h_next"],
        dynamic_axes={"h_prev": {0: "batch"}, "e": {0: "batch"}, "h_next": {0: "batch"}},
    )
    torch.onnx.export(
        coda_w,
        (dummy_h,),
        str(coda_path),
        opset_version=int(opset),
        input_names=["h_final"],
        output_names=["policy_logits", "wdl_logits", "mlh"],
        dynamic_axes={
            "h_final": {0: "batch"},
            "policy_logits": {0: "batch"},
            "wdl_logits": {0: "batch"},
            "mlh": {0: "batch"},
        },
    )

    manifest["exported"] = True
    manifest["reason"] = "ok"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
