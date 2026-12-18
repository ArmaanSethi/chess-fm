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

import argparse
import importlib.util
import inspect
import json
import math
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HAS_ONNX: bool = importlib.util.find_spec("onnx") is not None
HAS_ORT: bool = importlib.util.find_spec("onnxruntime") is not None
HAS_ONNXSCRIPT: bool = importlib.util.find_spec("onnxscript") is not None

_EXTERNAL_DATA_THRESHOLD_BYTES: int = 1_500_000_000  # 1.5 GB protobuf threshold

_QUANT_BYTES_PER_PARAM: dict[str, float] = {
    "q4f16": 0.5 * 1.12,  # 4-bit weights + ~12% FP16 group scales
    "q4f16_hqq": 0.5 * 1.12,  # 4-bit HQQ weights + ~12% FP16 group scales
    "q8_core_q4_coda": 0.85 * 1.10,  # 8-bit prelude/core + 4-bit HQQ coda + INT32 gather
    "q8f16": 1.0 * 1.12,  # uniform 8-bit MatMulNBits weight-only + FP16 non-MatMul
    "q8f16_selective": 1.08 * 1.12,  # FP16 embedder/heads + 8-bit MatMulNBits blocks
    "int4": 0.5 * 1.12,
    "int8": 1.0 * 1.05,
    "fp16": 2.0,
    "fp32": 4.0,
}

_Q8_MATMUL_NBITS_MODES: frozenset[str] = frozenset({"q8f16", "q8f16_selective", "q8_core_q4_coda"})
_SENSITIVE_NODE_PATTERNS: tuple[str, ...] = ("/embedder/", "/heads/")
_MIN_ORT_VERSION_Q8_NBITS: str = "1.22.0"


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


class HaltGateExportWrapper(nn.Module):
    """ONNX export wrapper for ``LoopChessTransformer.halting_gate`` single-step hazard.

    Maps ``h_step: (B, 64, d_model)`` -> ``halt_hazard: (B, 1)``.
    """

    def __init__(self, loop_model: nn.Module) -> None:
        super().__init__()
        gate = getattr(loop_model, "halting_gate", None)
        if gate is None:
            raise ValueError("loop_model does not define a halting_gate module to export.")
        self.halting_gate = gate

    def forward(self, h_step: torch.Tensor) -> torch.Tensor:
        hazard, _ = self.halting_gate(h_step)
        return hazard


def _hazards_to_halt_probs(hazards: torch.Tensor) -> torch.Tensor:
    """Convert per-loop hazards ``(B, R)`` to normalized Ouro geometric ``halt_probs (B, R)``."""
    batch_size, num_steps = hazards.shape
    remaining = torch.ones(batch_size, device=hazards.device, dtype=hazards.dtype)
    halt_list: list[torch.Tensor] = []
    for r in range(num_steps):
        if r == num_steps - 1:
            halt_list.append(remaining)
            remaining = torch.zeros_like(remaining)
        else:
            h_r = hazards[:, r]
            halt_list.append(remaining * h_r)
            remaining = remaining * (1.0 - h_r)
    return torch.stack(halt_list, dim=1)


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


def _core_step_uses_e(loop_model: nn.Module) -> bool:
    """Return True iff ``loop_model.forward_core_step`` consumes the prelude embedding ``e``."""
    cfg = getattr(loop_model, "config", None)
    return (
        getattr(cfg, "loop_regime", None) == "huginn_dory"
        and getattr(loop_model, "input_injector", None) is not None
    )


def _read_onnx_input_names(onnx_path: Path) -> list[str] | None:
    """Read actual non-initializer graph input names from an exported ``.onnx`` file."""
    if not onnx_path.is_file():
        return None
    try:
        import onnx

        proto = onnx.load(str(onnx_path), load_external_data=False)
        initializers = {init.name for init in proto.graph.initializer}
        return [inp.name for inp in proto.graph.input if inp.name not in initializers]
    except Exception:
        return None


def _total_onnx_size_bytes(onnx_path: Path) -> int:
    """Return combined byte size of ``onnx_path`` plus any optional external data file."""
    total_bytes = onnx_path.stat().st_size if onnx_path.is_file() else 0
    for suffix in (f"{onnx_path.name}_data", f"{onnx_path.name}.data"):
        ext = onnx_path.parent / suffix
        if ext.is_file():
            total_bytes += ext.stat().st_size
    return total_bytes


def _torch_onnx_export(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    output_path: Path,
    *,
    opset: int,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
) -> None:
    """Export ``module`` with ``torch.onnx.export``, using ``dynamo=False`` when appropriate.

    PyTorch 2.5+ defaults to the Dynamo exporter (which requires ``onnxscript`` and
    prefers ``dynamic_shapes`` over ``dynamic_axes``). Passing ``dynamo=False`` when
    supported ensures legacy TorchScript export works cleanly with ``dynamic_axes``
    even when ``onnxscript`` is not installed.
    """
    kwargs: dict[str, Any] = {
        "opset_version": int(opset),
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
    }
    try:
        sig = inspect.signature(torch.onnx.export)
        if "dynamo" in sig.parameters:
            kwargs["dynamo"] = False
    except (TypeError, ValueError):
        pass

    try:
        torch.onnx.export(module, args, str(output_path), **kwargs)
    except TypeError:
        kwargs.pop("dynamo", None)
        torch.onnx.export(module, args, str(output_path), **kwargs)


def _convert_onnx_fp16(src_path: Path, dst_path: Path) -> bool:
    """Convert an ONNX graph to FP16 (keeping FP32 I/O types) if a converter is installed."""
    try:
        import onnx
    except ImportError:
        return False

    converter = None
    try:
        from onnxruntime.transformers.float16 import (
            convert_float_to_float16 as _ort_fp16,
        )

        converter = _ort_fp16
    except ImportError:
        try:
            from onnxconverter_common.float16 import (
                convert_float_to_float16 as _occ_fp16,
            )

            converter = _occ_fp16
        except ImportError:
            return False

    model_proto = onnx.load(str(src_path))
    fp16_proto = converter(model_proto, keep_io_types=True)
    use_external = src_path.stat().st_size > _EXTERNAL_DATA_THRESHOLD_BYTES
    onnx.save_model(fp16_proto, str(dst_path), save_as_external_data=use_external)
    return True


def _compact_int64_gather_indices(proto: Any, *, min_elements: int = 64) -> int:
    """Losslessly downcast constant ``INT64`` ``Gather`` index tables to ``INT32``.

    Inspects both ``proto.graph.initializer`` and ``Constant`` nodes whose tensors
    are exclusively consumed (directly or through ``Identity`` chains) as the
    ``indices`` input (slot 1) of ``Gather`` nodes and have at least ``min_elements``
    values within ``int32`` range. Clears ``proto.graph.value_info[:]`` whenever
    any tensor is compacted so ORT re-infers exact ``INT32`` types with 0.0 delta.

    Returns:
        Total payload bytes saved (``4 * num_elements`` per compacted tensor).
    """
    import onnx
    from onnx import numpy_helper

    graph = proto.graph
    graph_outputs = {out.name for out in graph.output}
    consumers: dict[str, list[tuple[str, int, tuple[str, ...]]]] = {}
    for node in graph.node:
        outs = tuple(node.output)
        for idx, inp_name in enumerate(node.input):
            if inp_name:
                consumers.setdefault(inp_name, []).append((node.op_type, idx, outs))

    def _is_gather_index_only(tensor_name: str, visited: set[str] | None = None) -> bool:
        if tensor_name in graph_outputs:
            return False
        seen = set() if visited is None else visited
        if tensor_name in seen:
            return False
        seen.add(tensor_name)
        uses = consumers.get(tensor_name)
        if not uses:
            return False
        for op_type, input_idx, outs in uses:
            if op_type == "Gather" and input_idx == 1:
                continue
            if op_type == "Identity" and input_idx == 0 and len(outs) == 1:
                if not _is_gather_index_only(outs[0], seen):
                    return False
                continue
            return False
        return True

    int32_min = -(2**31)
    int32_max = (2**31) - 1
    bytes_saved = 0

    for init in graph.initializer:
        if init.data_type != onnx.TensorProto.INT64:
            continue
        if not _is_gather_index_only(init.name):
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < min_elements:
            continue
        if int(arr.min()) < int32_min or int(arr.max()) > int32_max:
            continue
        compact = numpy_helper.from_array(arr.astype(np.int32), name=init.name)
        init.CopyFrom(compact)
        bytes_saved += int(arr.size) * 4

    for node in graph.node:
        if node.op_type != "Constant" or len(node.output) != 1:
            continue
        if not _is_gather_index_only(node.output[0]):
            continue
        for attr in node.attribute:
            if attr.name != "value" or attr.t.data_type != onnx.TensorProto.INT64:
                continue
            arr = numpy_helper.to_array(attr.t)
            if arr.size < min_elements:
                continue
            if int(arr.min()) < int32_min or int(arr.max()) > int32_max:
                continue
            compact = numpy_helper.from_array(arr.astype(np.int32), name=attr.t.name)
            attr.t.CopyFrom(compact)
            bytes_saved += int(arr.size) * 4

    if bytes_saved > 0:
        del graph.value_info[:]
    return bytes_saved


def _compact_onnx_file_gather_indices(onnx_path: Path, *, min_elements: int = 64) -> int:
    """Apply :func:`_compact_int64_gather_indices` in-place to an ONNX file on disk."""
    try:
        import onnx
    except ImportError:
        return 0
    if not onnx_path.is_file():
        return 0
    proto = onnx.load(str(onnx_path))
    bytes_saved = _compact_int64_gather_indices(proto, min_elements=min_elements)
    if bytes_saved > 0:
        tmp_path = onnx_path.with_name(f"{onnx_path.stem}.compact.tmp.onnx")
        use_external = onnx_path.stat().st_size > _EXTERNAL_DATA_THRESHOLD_BYTES
        try:
            onnx.save_model(proto, str(tmp_path), save_as_external_data=use_external)
            os.replace(tmp_path, onnx_path)
        finally:
            if tmp_path.is_file():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    return bytes_saved


def _find_sensitive_matmul_nodes(
    src_path: Path,
    *,
    patterns: Sequence[str] = _SENSITIVE_NODE_PATTERNS,
) -> list[str]:
    """Return ``MatMul`` / ``Gemm`` node names in ``src_path`` matching ``patterns``."""
    try:
        import onnx
    except ImportError:
        return []
    if not src_path.is_file():
        return []
    proto = onnx.load(str(src_path), load_external_data=False)
    matched: list[str] = []
    for node in proto.graph.node:
        if node.op_type in ("MatMul", "Gemm") and any(pat in node.name for pat in patterns):
            matched.append(node.name)
    return matched


def _quantize_onnx_4bit(
    src_path: Path,
    dst_path: Path,
    *,
    block_size: int = 32,
    accuracy_level: int = 4,
) -> None:
    """Quantize MatMul weights in ``src_path`` to 4-bit via ``MatMulNBitsQuantizer``."""
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    quantizer = MatMulNBitsQuantizer(
        model=str(src_path),
        block_size=int(block_size),
        is_symmetric=True,
        accuracy_level=int(accuracy_level),
    )
    quantizer.process()
    use_external = src_path.stat().st_size > _EXTERNAL_DATA_THRESHOLD_BYTES
    quantizer.model.save_model_to_file(
        str(dst_path),
        use_external_data_format=use_external,
    )


def _quantize_onnx_nbits(
    src_path: Path,
    dst_path: Path,
    *,
    bits: int = 8,
    block_size: int = 128,
    is_symmetric: bool = False,
    accuracy_level: int = 4,
    algo: str = "default",
    nodes_to_exclude: Sequence[str] | None = None,
) -> None:
    """Quantize MatMul weights via ``MatMulNBitsQuantizer`` with configurable precision.

    Supports ``bits`` in ``{4, 8}``, ``algo`` in ``{"default", "hqq"}``
    (``HQQWeightOnlyQuantConfig``), asymmetric/symmetric scales, and per-node
    exclusions (e.g. preserving ``/embedder/`` and ``/heads/`` in FP16).
    """
    if bits not in (4, 8):
        raise ValueError(f"Unsupported nbits={bits}; expected 4 or 8.")
    algo_norm = algo.lower()
    if algo_norm not in ("default", "hqq"):
        raise ValueError(f"Unsupported algo={algo!r}; expected 'default' or 'hqq'.")

    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    kwargs: dict[str, Any] = {
        "model": str(src_path),
        "bits": int(bits),
        "block_size": int(block_size),
        "is_symmetric": bool(is_symmetric),
        "accuracy_level": int(accuracy_level),
    }
    if nodes_to_exclude:
        kwargs["nodes_to_exclude"] = list(nodes_to_exclude)
    if algo_norm == "hqq":
        from onnxruntime.quantization.matmul_nbits_quantizer import HQQWeightOnlyQuantConfig

        kwargs["algo_config"] = HQQWeightOnlyQuantConfig(
            block_size=int(block_size),
            bits=int(bits),
        )

    quantizer = MatMulNBitsQuantizer(**kwargs)
    quantizer.process()
    use_external = src_path.stat().st_size > _EXTERNAL_DATA_THRESHOLD_BYTES
    quantizer.model.save_model_to_file(
        str(dst_path),
        use_external_data_format=use_external,
    )


def _quantize_onnx_int8(src_path: Path, dst_path: Path) -> None:
    """Apply dynamic INT8 weight quantization via ``onnxruntime.quantization``."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(src_path),
        model_output=str(dst_path),
        weight_type=QuantType.QUInt8,
    )


def quantize_onnx_file(
    onnx_path: str | Path,
    *,
    quant: str = "q4f16",
    block_size: int | None = None,
    accuracy_level: int = 4,
    compact_indices: bool | None = None,
    nodes_to_exclude: Sequence[str] | None = None,
    algo: str = "default",
    is_symmetric: bool | None = None,
) -> dict[str, Any]:
    """Post-process an exported FP32 ``.onnx`` file in-place to the requested quantization.

    Supports ``fp32``, ``fp16``, ``q4f16``, ``q4f16_hqq``, ``q8f16``,
    ``q8f16_selective``, ``q8_core_q4_coda``, ``int4``, and ``int8``. Always
    records the actual on-disk size (``actual_size_bytes``, ``actual_size_mb``)
    and the effective ``quant_applied`` string.
    """
    path = Path(onnx_path)
    q = quant.lower()
    if q not in _QUANT_BYTES_PER_PARAM:
        raise ValueError(
            f"Unsupported quant '{quant}'. Expected one of {sorted(_QUANT_BYTES_PER_PARAM)}."
        )

    if not path.is_file():
        return {
            "requested_quant": q,
            "quant_applied": "none",
            "fp16_converted": False,
            "int4_quantized": False,
            "actual_size_bytes": 0,
            "actual_size_mb": 0.0,
        }

    is_q8_mode = q in ("q8f16", "q8f16_selective", "q8_core_q4_coda")
    do_compact = (
        bool(compact_indices) if compact_indices is not None else (is_q8_mode or q == "q4f16_hqq")
    )
    eff_block_size = int(block_size) if block_size is not None else (128 if is_q8_mode else 32)
    gather_bytes_saved = 0

    if q == "fp32":
        if do_compact:
            gather_bytes_saved = _compact_onnx_file_gather_indices(path)
        n_bytes = _total_onnx_size_bytes(path)
        res_fp32: dict[str, Any] = {
            "requested_quant": q,
            "quant_applied": "fp32",
            "fp16_converted": False,
            "int4_quantized": False,
            "actual_size_bytes": n_bytes,
            "actual_size_mb": round(n_bytes / (1024 * 1024), 4),
        }
        if gather_bytes_saved > 0:
            res_fp32["gather_index_bytes_saved"] = gather_bytes_saved
        return res_fp32

    tmp_fp16 = path.with_name(f"{path.stem}.fp16.tmp.onnx")
    tmp_quant = path.with_name(f"{path.stem}.{q}.tmp.onnx")
    fp16_converted = False
    int4_quantized = False
    quant_applied = "fp32_fallback"
    warning: str | None = None

    try:
        if q == "fp16":
            try:
                if _convert_onnx_fp16(path, tmp_fp16):
                    os.replace(tmp_fp16, path)
                    fp16_converted = True
                    quant_applied = "fp16"
                else:
                    warning = "fp16_converter_unavailable"
            except Exception as exc:
                warning = f"fp16_conversion_failed: {exc}"

        elif q in ("q4f16", "int4"):
            working_src = path
            if q == "q4f16":
                try:
                    if _convert_onnx_fp16(path, tmp_fp16):
                        working_src = tmp_fp16
                        fp16_converted = True
                except Exception as exc:
                    warning = f"fp16_prepass_skipped: {exc}"

            try:
                if algo == "default" and not nodes_to_exclude and is_symmetric is None:
                    _quantize_onnx_4bit(
                        working_src,
                        tmp_quant,
                        block_size=eff_block_size,
                        accuracy_level=accuracy_level,
                    )
                else:
                    _quantize_onnx_nbits(
                        working_src,
                        tmp_quant,
                        bits=4,
                        block_size=eff_block_size,
                        is_symmetric=True if is_symmetric is None else bool(is_symmetric),
                        accuracy_level=accuracy_level,
                        algo=algo,
                        nodes_to_exclude=nodes_to_exclude,
                    )
                os.replace(tmp_quant, path)
                int4_quantized = True
                quant_applied = "q4f16" if fp16_converted else "int4_fp32"
            except ImportError:
                if fp16_converted and tmp_fp16.is_file():
                    os.replace(tmp_fp16, path)
                    quant_applied = "fp16_fallback"
                warning = "onnxruntime_matmul_nbits_unavailable"
            except Exception as exc:
                if fp16_converted and tmp_fp16.is_file():
                    os.replace(tmp_fp16, path)
                    quant_applied = "fp16_fallback"
                warning = f"int4_quantization_failed: {exc}"

        elif q == "q4f16_hqq":
            working_src = path
            try:
                if _convert_onnx_fp16(path, tmp_fp16):
                    working_src = tmp_fp16
                    fp16_converted = True
            except Exception as exc:
                warning = f"fp16_prepass_skipped: {exc}"

            try:
                _quantize_onnx_nbits(
                    working_src,
                    tmp_quant,
                    bits=4,
                    block_size=eff_block_size,
                    is_symmetric=False if is_symmetric is None else bool(is_symmetric),
                    accuracy_level=accuracy_level,
                    algo="hqq",
                    nodes_to_exclude=nodes_to_exclude,
                )
                os.replace(tmp_quant, path)
                int4_quantized = True
                quant_applied = "q4f16_hqq" if fp16_converted else "q4_hqq_fp32"
            except ImportError:
                if fp16_converted and tmp_fp16.is_file():
                    os.replace(tmp_fp16, path)
                    quant_applied = "fp16_fallback"
                warning = "onnxruntime_matmul_nbits_unavailable"
            except Exception as exc:
                if fp16_converted and tmp_fp16.is_file():
                    os.replace(tmp_fp16, path)
                    quant_applied = "fp16_fallback"
                warning = f"q4_hqq_quantization_failed: {exc}"

        elif is_q8_mode:
            working_src = path
            try:
                if _convert_onnx_fp16(path, tmp_fp16):
                    working_src = tmp_fp16
                    fp16_converted = True
            except Exception as exc:
                warning = f"fp16_prepass_skipped: {exc}"

            excl_list = list(nodes_to_exclude) if nodes_to_exclude else []
            if q == "q8f16_selective":
                for name in _find_sensitive_matmul_nodes(working_src):
                    if name not in excl_list:
                        excl_list.append(name)

            try:
                _quantize_onnx_nbits(
                    working_src,
                    tmp_quant,
                    bits=8,
                    block_size=eff_block_size,
                    is_symmetric=False if is_symmetric is None else bool(is_symmetric),
                    accuracy_level=accuracy_level,
                    algo=algo,
                    nodes_to_exclude=excl_list or None,
                )
                os.replace(tmp_quant, path)
                if q == "q8f16_selective":
                    quant_applied = "q8f16_selective" if fp16_converted else "q8_selective_fp32"
                else:
                    quant_applied = "q8f16" if fp16_converted else "q8_fp32"
            except ImportError:
                if fp16_converted and tmp_fp16.is_file():
                    os.replace(tmp_fp16, path)
                    quant_applied = "fp16_fallback"
                warning = "onnxruntime_matmul_nbits_unavailable"
            except Exception as exc:
                if fp16_converted and tmp_fp16.is_file():
                    os.replace(tmp_fp16, path)
                    quant_applied = "fp16_fallback"
                warning = f"q8_quantization_failed: {exc}"

        elif q == "int8":
            try:
                _quantize_onnx_int8(path, tmp_quant)
                os.replace(tmp_quant, path)
                quant_applied = "int8"
            except ImportError:
                warning = "onnxruntime_quantization_unavailable"
            except Exception as exc:
                warning = f"int8_quantization_failed: {exc}"

        if do_compact:
            gather_bytes_saved = _compact_onnx_file_gather_indices(path)
    finally:
        for tmp_file in (tmp_fp16, tmp_quant):
            if tmp_file.is_file():
                try:
                    tmp_file.unlink()
                except OSError:
                    pass

    n_bytes = _total_onnx_size_bytes(path)
    result: dict[str, Any] = {
        "requested_quant": q,
        "quant_applied": quant_applied,
        "fp16_converted": fp16_converted,
        "int4_quantized": int4_quantized,
        "actual_size_bytes": n_bytes,
        "actual_size_mb": round(n_bytes / (1024 * 1024), 4),
    }
    if gather_bytes_saved > 0:
        result["gather_index_bytes_saved"] = gather_bytes_saved
    if warning is not None:
        result["warning"] = warning
    return result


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
        has_halt_gate = getattr(loop_model, "halting_gate", None) is not None
        halt_gate = HaltGateExportWrapper(loop_model) if has_halt_gate else None

        with torch.inference_mode():
            ref_out = loop_model(x, num_loops=num_loops)

            e = prelude(x)
            h = e
            step_hazards: list[torch.Tensor] = []
            for r in range(num_loops):
                step_wrapper = CoreStepExportWrapper(loop_model, loop_idx=r)
                h = step_wrapper(h, e)
                if halt_gate is not None:
                    step_hazards.append(halt_gate(h).float().squeeze(-1))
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

            halt_diff: float | None = None
            if halt_gate is not None and "halt_probs" in ref_out:
                split_halt_probs = _hazards_to_halt_probs(torch.stack(step_hazards, dim=1))
                ref_halt_probs = ref_out["halt_probs"].float()
                halt_diff = float((ref_halt_probs - split_halt_probs).abs().max().item())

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
            and (halt_diff is None or halt_diff <= atol)
            and kl < 1e-6
            and top1_agree == 1.0
        )
        result: dict[str, Any] = {
            "passed": passed,
            "num_loops": int(num_loops),
            "atol": float(atol),
            "policy_max_abs_diff": policy_diff,
            "wdl_max_abs_diff": wdl_diff,
            "mlh_max_abs_diff": mlh_diff,
            "policy_kl": kl,
            "top1_agreement": top1_agree,
        }
        if halt_diff is not None:
            result["halt_probs_max_abs_diff"] = halt_diff
        return result
    finally:
        if was_training:
            loop_model.train()


def _make_ort_session(ort: Any, model_path: Path, providers: list[str]) -> Any:
    """Create an ONNX Runtime ``InferenceSession`` with single-threaded CPU options."""
    if hasattr(ort, "SessionOptions"):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        return ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    return ort.InferenceSession(str(model_path), providers=providers)


def verify_onnx_ort_parity(
    model: nn.Module,
    onnx_dir: str | Path,
    num_loops: int = 4,
    is_looped: bool = True,
    *,
    batch_size: int = 2,
    seed: int = 42,
    quant: str | None = None,
    kl_threshold: float | None = None,
    fens: Sequence[str] | None = None,
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    """Verify numerical parity between PyTorch ``model`` and exported ONNX graphs via ORT CPU.

    Runs ``onnxruntime.InferenceSession`` with ``CPUExecutionProvider`` on either:
    - Split looped graphs (``prelude.onnx``, ``core_step.onnx``, ``coda.onnx``, plus
      optional ``halt_gate.onnx`` when present) unrolled for ``num_loops`` steps when
      ``is_looped=True``.
    - Dense single graph (``model.onnx`` or direct ``.onnx`` path) when ``is_looped=False``.

    When ``fens`` is provided, encodes real chess positions via
    ``encode_fen_mode0(..., flip_if_black=True)`` and computes both full-vocab
    and legal-masked policy parity metrics across all boards.

    Returns ``top1_agreement``, ``mean_policy_kl``, ``max_policy_kl``,
    ``max_wdl_diff``, ``max_halt_diff`` (when applicable), legacy ``policy_kl``
    and ``max_abs_diff`` keys, and ``passed``.
    """
    if fens is not None and len(fens) == 0:
        raise ValueError("fens must be non-empty when provided.")

    try:
        import onnxruntime as ort
    except ImportError:
        return {
            "passed": False,
            "reason": "ort_not_installed",
            "is_looped": bool(is_looped),
            "num_loops": int(num_loops),
            "policy_kl": float("nan"),
            "mean_policy_kl": float("nan"),
            "max_policy_kl": float("nan"),
            "max_abs_diff": float("nan"),
            "max_wdl_diff": float("nan"),
            "max_halt_diff": None,
            "top1_agreement": 0.0,
        }

    onnx_path = Path(onnx_dir)
    effective_quant = quant.lower() if quant is not None else None
    if effective_quant is None:
        manifest_path = (
            onnx_path / "webgpu_manifest.json"
            if onnx_path.is_dir()
            else onnx_path.parent / "webgpu_manifest.json"
        )
        if manifest_path.is_file():
            try:
                manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
                effective_quant = str(
                    manifest_data.get("quant_applied") or manifest_data.get("quant") or "fp32"
                ).lower()
            except (OSError, json.JSONDecodeError):
                effective_quant = "fp32"
        else:
            effective_quant = "fp32"

    is_full_or_half = effective_quant in ("fp32", "fp16", "fp32_fallback", "fp16_fallback")
    if kl_threshold is not None:
        threshold = float(kl_threshold)
    elif is_full_or_half:
        threshold = 1e-5
    else:
        threshold = 0.05

    legal_masks: torch.Tensor | None = None
    if fens is not None:
        fen_list = list(fens)
        if not fen_list:
            raise ValueError("fens must be non-empty when provided to verify_onnx_ort_parity.")
        import chess

        from chessfm.chess_transformer.board_encoding import encode_fen_mode0
        from chessfm.chess_transformer.move_vocab import legal_move_mask

        x_cpu = torch.from_numpy(
            np.stack([encode_fen_mode0(fen, flip_if_black=True) for fen in fen_list], axis=0)
        ).float()
        legal_masks = torch.from_numpy(
            np.stack([legal_move_mask(chess.Board(fen), flipped=True) for fen in fen_list], axis=0)
        ).bool()
        total_boards = len(fen_list)
    else:
        input_channels, _ = _infer_model_dims(model)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        x_cpu = torch.randn((batch_size, 64, input_channels), generator=gen, dtype=torch.float32)
        total_boards = int(batch_size)

    chunk_size = max(1, int(eval_batch_size)) if fens is not None else total_boards

    was_training = model.training
    model.eval()
    try:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

        providers = ["CPUExecutionProvider"]
        sess_pre = sess_core = sess_coda = sess_halt = sess_dense = None
        core_input_names: set[str] = {"h_prev", "e"}

        if is_looped:
            prelude_file = onnx_path / "prelude.onnx"
            core_file = onnx_path / "core_step.onnx"
            coda_file = onnx_path / "coda.onnx"
            halt_file = onnx_path / "halt_gate.onnx"
            sess_pre = _make_ort_session(ort, prelude_file, providers)
            sess_core = _make_ort_session(ort, core_file, providers)
            sess_coda = _make_ort_session(ort, coda_file, providers)
            if halt_file.is_file():
                sess_halt = _make_ort_session(ort, halt_file, providers)
            if hasattr(sess_core, "get_inputs"):
                core_input_names = {inp.name for inp in sess_core.get_inputs()}
        else:
            if onnx_path.is_file():
                dense_file = onnx_path
            elif (onnx_path / "model.onnx").is_file():
                dense_file = onnx_path / "model.onnx"
            else:
                candidates = sorted(onnx_path.glob("*.onnx"))
                if not candidates:
                    raise FileNotFoundError(f"No .onnx model file found in {onnx_path}")
                dense_file = candidates[0]
            sess_dense = _make_ort_session(ort, dense_file, providers)

        ref_policy_chunks: list[torch.Tensor] = []
        ref_wdl_chunks: list[torch.Tensor] = []
        ref_mlh_chunks: list[torch.Tensor] = []
        ref_halt_chunks: list[torch.Tensor] = []

        ort_policy_chunks: list[torch.Tensor] = []
        ort_wdl_chunks: list[torch.Tensor] = []
        ort_mlh_chunks: list[torch.Tensor] = []
        ort_halt_chunks: list[torch.Tensor] = []

        for start in range(0, total_boards, chunk_size):
            end = min(total_boards, start + chunk_size)
            cur_bs = end - start
            x_chunk_cpu = x_cpu[start:end]
            x_chunk_dev = x_chunk_cpu.to(device)

            with torch.inference_mode():
                ref_out = (
                    model(x_chunk_dev, num_loops=num_loops) if is_looped else model(x_chunk_dev)
                )
                ref_policy_chunks.append(ref_out["policy_logits"].detach().cpu().float())
                ref_wdl_chunks.append(ref_out["wdl_logits"].detach().cpu().float())
                ref_mlh_chunks.append(ref_out["mlh"].detach().cpu().float())
                has_ref_halt = is_looped and "halt_probs" in ref_out
                if has_ref_halt:
                    ref_halt_chunks.append(ref_out["halt_probs"].detach().cpu().float())

            x_np = x_chunk_cpu.numpy().astype(np.float32)
            if is_looped:
                assert sess_pre is not None and sess_core is not None and sess_coda is not None
                e_np = sess_pre.run(["e"], {"board_planes": x_np})[0]
                h_np = e_np
                ort_hazards: list[torch.Tensor] = []
                run_halt = sess_halt is not None and has_ref_halt
                for _ in range(int(num_loops)):
                    core_feed = {"h_prev": h_np}
                    if "e" in core_input_names:
                        core_feed["e"] = e_np
                    h_np = sess_core.run(["h_next"], core_feed)[0]
                    if run_halt and sess_halt is not None:
                        haz_np = sess_halt.run(["halt_hazard"], {"h_step": h_np})[0]
                        ort_hazards.append(
                            torch.from_numpy(np.asarray(haz_np, dtype=np.float32)).reshape(cur_bs)
                        )
                ort_policy_np, ort_wdl_np, ort_mlh_np = sess_coda.run(
                    ["policy_logits", "wdl_logits", "mlh"], {"h_final": h_np}
                )
                if run_halt and ort_hazards:
                    ort_halt_chunks.append(_hazards_to_halt_probs(torch.stack(ort_hazards, dim=1)))
            else:
                assert sess_dense is not None
                ort_policy_np, ort_wdl_np, ort_mlh_np = sess_dense.run(
                    ["policy_logits", "wdl_logits", "mlh"], {"board_planes": x_np}
                )

            ort_policy_chunks.append(torch.from_numpy(np.asarray(ort_policy_np, dtype=np.float32)))
            ort_wdl_chunks.append(torch.from_numpy(np.asarray(ort_wdl_np, dtype=np.float32)))
            ort_mlh_chunks.append(torch.from_numpy(np.asarray(ort_mlh_np, dtype=np.float32)))

        ref_policy = torch.cat(ref_policy_chunks, dim=0)
        ref_wdl = torch.cat(ref_wdl_chunks, dim=0)
        ref_mlh = torch.cat(ref_mlh_chunks, dim=0)
        ort_policy = torch.cat(ort_policy_chunks, dim=0)
        ort_wdl = torch.cat(ort_wdl_chunks, dim=0)
        ort_mlh = torch.cat(ort_mlh_chunks, dim=0)

        ort_halt_diff: float | None = None
        if ref_halt_chunks and ort_halt_chunks:
            ref_halt_all = torch.cat(ref_halt_chunks, dim=0)
            ort_halt_all = torch.cat(ort_halt_chunks, dim=0)
            ort_halt_diff = float((ref_halt_all - ort_halt_all).abs().max().item())

        policy_diff = float((ref_policy - ort_policy).abs().max().item())
        wdl_logit_diff = float((ref_wdl - ort_wdl).abs().max().item())
        mlh_diff = float((ref_mlh - ort_mlh).abs().max().item())
        max_abs_diff = max(policy_diff, wdl_logit_diff, mlh_diff)

        ref_wdl_probs = F.softmax(ref_wdl.double(), dim=-1)
        ort_wdl_probs = F.softmax(ort_wdl.double(), dim=-1)
        max_wdl_prob_diff = float((ref_wdl_probs - ort_wdl_probs).abs().max().item())

        p_ref = F.softmax(ref_policy.double(), dim=-1).clamp(min=1e-12)
        log_p_ort = F.log_softmax(ort_policy.double(), dim=-1)
        per_board_kl = (p_ref * (p_ref.log() - log_p_ort)).sum(dim=-1).clamp(min=0.0)
        mean_policy_kl = float(per_board_kl.mean().item())
        max_policy_kl = float(per_board_kl.max().item())

        top1_matches = ref_policy.argmax(dim=-1) == ort_policy.argmax(dim=-1)
        top1_hits = int(top1_matches.sum().item())
        top1_agree = float(top1_matches.float().mean().item())

        if is_full_or_half:
            passed = (
                math.isfinite(mean_policy_kl)
                and mean_policy_kl < threshold
                and top1_agree == 1.0
                and (
                    ort_halt_diff is None
                    or (math.isfinite(ort_halt_diff) and ort_halt_diff <= 1e-3)
                )
            )
        else:
            passed = (
                math.isfinite(mean_policy_kl)
                and math.isfinite(max_abs_diff)
                and mean_policy_kl < threshold
                and (ort_halt_diff is None or math.isfinite(ort_halt_diff))
            )

        res: dict[str, Any] = {
            "passed": passed,
            "reason": "ok",
            "is_looped": bool(is_looped),
            "num_loops": int(num_loops),
            "num_boards": total_boards,
            "quant": effective_quant,
            "kl_threshold": threshold,
            "policy_kl": mean_policy_kl,
            "mean_policy_kl": mean_policy_kl,
            "max_policy_kl": max_policy_kl,
            "max_abs_diff": max_abs_diff,
            "policy_max_abs_diff": policy_diff,
            "wdl_max_abs_diff": wdl_logit_diff,
            "max_wdl_diff": max_wdl_prob_diff,
            "mlh_max_abs_diff": mlh_diff,
            "top1_hits": top1_hits,
            "top1_agreement": top1_agree,
            "max_halt_diff": ort_halt_diff,
        }
        if ort_halt_diff is not None:
            res["halt_probs_max_abs_diff"] = ort_halt_diff

        if legal_masks is not None:
            has_legal = legal_masks.any(dim=-1)
            if bool(has_legal.any().item()):
                rp_m = (
                    ref_policy[has_legal].double().masked_fill(~legal_masks[has_legal], -math.inf)
                )
                op_m = (
                    ort_policy[has_legal].double().masked_fill(~legal_masks[has_legal], -math.inf)
                )
                log_pr = F.log_softmax(rp_m, dim=-1)
                log_po = F.log_softmax(op_m, dim=-1)
                pr = log_pr.exp()
                valid_mask = legal_masks[has_legal] & (pr > 0)
                legal_kl_terms = torch.where(
                    valid_mask, pr * (log_pr - log_po), torch.zeros_like(pr)
                )
                legal_kls = legal_kl_terms.sum(dim=-1).clamp(min=0.0)
                legal_top1 = rp_m.argmax(dim=-1) == op_m.argmax(dim=-1)
                res["legal_top1_hits"] = int(legal_top1.sum().item())
                res["legal_top1_agreement"] = float(legal_top1.float().mean().item())
                res["legal_mean_policy_kl"] = float(legal_kls.mean().item())
                res["legal_max_policy_kl"] = float(legal_kls.max().item())

        return res
    finally:
        if was_training:
            model.train()


def export_dense_onnx(
    dense_model: nn.Module,
    output_path: str | Path,
    *,
    opset: int = 17,
    quant: str = "fp16",
    dry_run: bool = False,
    block_size: int | None = None,
    compact_indices: bool | None = None,
) -> dict[str, Any]:
    """Export a dense ``ChessTransformer`` to a single ONNX file (or return dry-run plan)."""
    out_path = Path(output_path)
    q_norm = quant.lower()
    input_channels, d_model = _infer_model_dims(dense_model)
    size_info = estimate_quantized_size(dense_model, quant=q_norm)

    manifest: dict[str, Any] = {
        "architecture": "dense_chess_transformer",
        "output_path": str(out_path),
        "opset": int(opset),
        "quant": q_norm,
        "input_channels": input_channels,
        "d_model": d_model,
        "has_onnx": HAS_ONNX,
        "has_ort": HAS_ORT,
        "size_estimate": size_info,
        "actual_size_bytes": 0,
        "actual_size_mb": 0.0,
        "quant_applied": "none",
        "exported": False,
    }
    if q_norm in _Q8_MATMUL_NBITS_MODES:
        manifest["min_ort_version"] = _MIN_ORT_VERSION_Q8_NBITS

    if dry_run:
        manifest["reason"] = "dry_run"
        return manifest
    if not HAS_ONNX:
        manifest["reason"] = "onnx_not_installed"
        return manifest

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = DenseExportWrapper(dense_model).eval()
    dummy_x = torch.zeros((1, 64, input_channels), dtype=torch.float32)

    _torch_onnx_export(
        wrapper,
        (dummy_x,),
        out_path,
        opset=int(opset),
        input_names=["board_planes"],
        output_names=["policy_logits", "wdl_logits", "mlh"],
        dynamic_axes={
            "board_planes": {0: "batch"},
            "policy_logits": {0: "batch"},
            "wdl_logits": {0: "batch"},
            "mlh": {0: "batch"},
        },
    )

    quant_info = quantize_onnx_file(
        out_path,
        quant=q_norm,
        block_size=block_size,
        compact_indices=compact_indices,
    )
    manifest["quant_applied"] = quant_info["quant_applied"]
    manifest["actual_size_bytes"] = quant_info["actual_size_bytes"]
    manifest["actual_size_mb"] = quant_info["actual_size_mb"]
    manifest["quant_details"] = quant_info
    if str(quant_info["quant_applied"]).startswith("q8"):
        manifest["min_ort_version"] = _MIN_ORT_VERSION_Q8_NBITS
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
    block_size: int | None = None,
    compact_indices: bool | None = None,
) -> dict[str, Any]:
    """Export ``LoopChess`` as split ONNX graphs + ``webgpu_manifest.json``.

    Produces (or plans in dry-run / no-ONNX mode):
    - ``prelude.onnx``: ``(B, 64, C_in) -> e (B, 64, d_model)``
    - ``core_step.onnx``: ``(h_prev, e) -> h_next``
    - ``coda.onnx``: ``h_final -> (policy_logits, wdl_logits, mlh)``
    - ``halt_gate.onnx`` (optional, Ouro halting gate; always kept FP16/FP32)
    - ``webgpu_manifest.json``: metadata, FP16 recurrent state size, quantized
      footprint estimates, actual quantized file sizes, and ``min_ort_version``
      (``"1.22.0"``) whenever any graph uses 8-bit ``MatMulNBits``.

    Selective mixed-precision modes:
    - ``q8_core_q4_coda``: ``prelude`` & ``core_step`` 8-bit asymmetric
      ``MatMulNBits(bits=8, block_size=128)``, ``coda`` 4-bit HQQ
      ``MatMulNBits(bits=4, block_size=32, algo="hqq")``, ``halt_gate`` FP16 +
      lossless ``INT64 -> INT32`` Gather index compaction.
    - ``q8f16_selective``: ``embedder`` + ``heads`` + ``halt_gate`` FP16; all
      Transformer blocks 8-bit asymmetric ``MatMulNBits(bits=8, block_size=128)``
      + lossless ``INT32`` Gather compaction.
    - ``q8f16``: all 3 backbone graphs 8-bit asymmetric
      ``MatMulNBits(bits=8, block_size=128)``, ``halt_gate`` FP16 + lossless
      ``INT32`` Gather compaction.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    q_norm = quant.lower()
    input_channels, d_model = _infer_model_dims(loop_model)

    prelude_path = out_dir / "prelude.onnx"
    core_path = out_dir / "core_step.onnx"
    coda_path = out_dir / "coda.onnx"
    halt_gate_path = out_dir / "halt_gate.onnx"
    manifest_path = out_dir / "webgpu_manifest.json"
    has_halt_gate = getattr(loop_model, "halting_gate", None) is not None

    size_estimates = {
        q: estimate_quantized_size(loop_model, quant=q) for q in ("q4f16", "int8", "fp16")
    }
    state_bytes_fp16 = 64 * d_model * 2  # (1, 64, d_model) in FP16

    core_step_inputs: dict[str, list[Any]] = {"h_prev": ["batch", 64, d_model]}
    if _core_step_uses_e(loop_model):
        core_step_inputs["e"] = ["batch", 64, d_model]

    graphs_manifest: dict[str, Any] = {
        "prelude": {
            "file": prelude_path.name,
            "inputs": {"board_planes": ["batch", 64, input_channels]},
            "outputs": {"e": ["batch", 64, d_model]},
        },
        "core_step": {
            "file": core_path.name,
            "inputs": core_step_inputs,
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
    }
    if has_halt_gate:
        graphs_manifest["halt_gate"] = {
            "file": halt_gate_path.name,
            "inputs": {"h_step": ["batch", 64, d_model]},
            "outputs": {"halt_hazard": ["batch", 1]},
        }

    manifest: dict[str, Any] = {
        "architecture": "loop_chess_transformer_split",
        "opset": int(opset),
        "quant": q_norm,
        "quant_applied": "none",
        "max_loops": int(max_loops),
        "input_channels": input_channels,
        "d_model": d_model,
        "state_bytes_fp16": state_bytes_fp16,
        "state_bytes_fp16_with_e": state_bytes_fp16 * 2,
        "graphs": graphs_manifest,
        "size_estimates": size_estimates,
        "selected_size_estimate": estimate_quantized_size(loop_model, quant=q_norm),
        "actual_size_bytes": 0,
        "actual_size_mb": 0.0,
        "has_onnx": HAS_ONNX,
        "has_ort": HAS_ORT,
        "exported": False,
        "manifest_path": str(manifest_path),
    }
    if q_norm in _Q8_MATMUL_NBITS_MODES:
        manifest["min_ort_version"] = _MIN_ORT_VERSION_Q8_NBITS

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

    _torch_onnx_export(
        prelude_w,
        (dummy_x,),
        prelude_path,
        opset=int(opset),
        input_names=["board_planes"],
        output_names=["e"],
        dynamic_axes={"board_planes": {0: "batch"}, "e": {0: "batch"}},
    )
    _torch_onnx_export(
        core_w,
        (dummy_h, dummy_h),
        core_path,
        opset=int(opset),
        input_names=["h_prev", "e"],
        output_names=["h_next"],
        dynamic_axes={"h_prev": {0: "batch"}, "e": {0: "batch"}, "h_next": {0: "batch"}},
    )
    _torch_onnx_export(
        coda_w,
        (dummy_h,),
        coda_path,
        opset=int(opset),
        input_names=["h_final"],
        output_names=["policy_logits", "wdl_logits", "mlh"],
        dynamic_axes={
            "h_final": {0: "batch"},
            "policy_logits": {0: "batch"},
            "wdl_logits": {0: "batch"},
            "mlh": {0: "batch"},
        },
    )
    if has_halt_gate:
        halt_w = HaltGateExportWrapper(loop_model).eval()
        _torch_onnx_export(
            halt_w,
            (dummy_h,),
            halt_gate_path,
            opset=int(opset),
            input_names=["h_step"],
            output_names=["halt_hazard"],
            dynamic_axes={"h_step": {0: "batch"}, "halt_hazard": {0: "batch"}},
        )

    # Per-graph quantization policy (Inverse Looped Quantization for q8_core_q4_coda)
    if q_norm == "q8_core_q4_coda":
        graph_quant_plan: dict[str, tuple[str, int, bool]] = {
            "prelude": (
                "q8f16",
                128 if block_size is None else int(block_size),
                True if compact_indices is None else bool(compact_indices),
            ),
            "core_step": (
                "q8f16",
                128 if block_size is None else int(block_size),
                True if compact_indices is None else bool(compact_indices),
            ),
            "coda": (
                "q4f16_hqq",
                32,
                True if compact_indices is None else bool(compact_indices),
            ),
        }
    elif q_norm in ("q8f16", "q8f16_selective"):
        eff_q8_bs = 128 if block_size is None else int(block_size)
        eff_compact = True if compact_indices is None else bool(compact_indices)
        graph_quant_plan = {
            "prelude": (q_norm, eff_q8_bs, eff_compact),
            "core_step": (q_norm, eff_q8_bs, eff_compact),
            "coda": (q_norm, eff_q8_bs, eff_compact),
        }
    else:
        eff_legacy_bs = 32 if block_size is None else int(block_size)
        eff_legacy_compact = (
            bool(compact_indices) if compact_indices is not None else (q_norm == "q4f16_hqq")
        )
        graph_quant_plan = {
            "prelude": (q_norm, eff_legacy_bs, eff_legacy_compact),
            "core_step": (q_norm, eff_legacy_bs, eff_legacy_compact),
            "coda": (q_norm, eff_legacy_bs, eff_legacy_compact),
        }

    total_actual_bytes = 0
    total_gather_bytes_saved = 0
    applied_quants: list[str] = []
    for graph_name, graph_path in (
        ("prelude", prelude_path),
        ("core_step", core_path),
        ("coda", coda_path),
    ):
        g_quant, g_bs, g_compact = graph_quant_plan[graph_name]
        q_info = quantize_onnx_file(
            graph_path,
            quant=g_quant,
            block_size=g_bs,
            compact_indices=g_compact,
        )
        manifest["graphs"][graph_name]["actual_size_bytes"] = q_info["actual_size_bytes"]
        manifest["graphs"][graph_name]["actual_size_mb"] = q_info["actual_size_mb"]
        manifest["graphs"][graph_name]["quant_applied"] = q_info["quant_applied"]
        if "gather_index_bytes_saved" in q_info:
            saved = int(q_info["gather_index_bytes_saved"])
            manifest["graphs"][graph_name]["gather_index_bytes_saved"] = saved
            total_gather_bytes_saved += saved
        if "warning" in q_info:
            manifest["graphs"][graph_name]["quant_warning"] = q_info["warning"]
        total_actual_bytes += q_info["actual_size_bytes"]
        applied_quants.append(str(q_info["quant_applied"]))

    if has_halt_gate:
        # Keep the tiny scalar halting gate in FP32/FP16 — never 4-bit/8-bit quantize it.
        halt_quant = "fp32" if q_norm == "fp32" else "fp16"
        q_halt = quantize_onnx_file(
            halt_gate_path,
            quant=halt_quant,
            block_size=32 if block_size is None else int(block_size),
        )
        manifest["graphs"]["halt_gate"]["actual_size_bytes"] = q_halt["actual_size_bytes"]
        manifest["graphs"]["halt_gate"]["actual_size_mb"] = q_halt["actual_size_mb"]
        manifest["graphs"]["halt_gate"]["quant_applied"] = q_halt["quant_applied"]
        if "warning" in q_halt:
            manifest["graphs"]["halt_gate"]["quant_warning"] = q_halt["warning"]
        total_actual_bytes += q_halt["actual_size_bytes"]

    actual_core_inputs = _read_onnx_input_names(core_path)
    if actual_core_inputs is not None:
        all_core_specs: dict[str, list[Any]] = {
            "h_prev": ["batch", 64, d_model],
            "e": ["batch", 64, d_model],
        }
        manifest["graphs"]["core_step"]["inputs"] = {
            name: all_core_specs.get(name, ["batch", 64, d_model]) for name in actual_core_inputs
        }

    if q_norm == "q8_core_q4_coda" and applied_quants == ["q8f16", "q8f16", "q4f16_hqq"]:
        manifest["quant_applied"] = "q8_core_q4_coda"
    else:
        unique_quants = sorted(set(applied_quants))
        manifest["quant_applied"] = (
            unique_quants[0] if len(unique_quants) == 1 else ",".join(unique_quants)
        )

    if any(aq.startswith("q8") for aq in applied_quants):
        manifest["min_ort_version"] = _MIN_ORT_VERSION_Q8_NBITS

    if total_gather_bytes_saved > 0:
        manifest["gather_index_bytes_saved"] = total_gather_bytes_saved

    manifest["actual_size_bytes"] = total_actual_bytes
    manifest["actual_size_mb"] = round(total_actual_bytes / (1024 * 1024), 4)
    manifest["exported"] = True
    manifest["reason"] = "ok"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``python -m chessfm.engine.export_onnx``."""
    parser = argparse.ArgumentParser(
        description="Export Dense or Looped ChessTransformer checkpoints to WebGPU ONNX."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to .safetensors or .pt ChessTransformer checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for exported ONNX graphs and webgpu_manifest.json",
    )
    parser.add_argument(
        "--preset",
        type=str,
        required=True,
        help="ChessTransformer preset name (e.g., loop_50m, scale_50m, loop_tiny_test, tiny_test)",
    )
    parser.add_argument(
        "--looped",
        action="store_true",
        help="Instantiate LoopChessTransformer (auto-enabled for looped presets)",
    )
    parser.add_argument(
        "--loop-regime",
        type=str,
        default=None,
        help="Optional loop regime override (ouro_halt, huginn_dory, mor_expert_choice, uploop_loopres)",
    )
    parser.add_argument(
        "--quant",
        choices=(
            "q4f16",
            "q4f16_hqq",
            "q8_core_q4_coda",
            "q8f16",
            "q8f16_selective",
            "fp16",
            "fp32",
            "int4",
            "int8",
        ),
        default="q4f16",
        help="Target ONNX quantization format (default: q4f16)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (default: 17)",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=64,
        help="Maximum loops advertised in webgpu_manifest.json (default: 64)",
    )
    parser.add_argument(
        "--verify-loops",
        type=int,
        default=4,
        help="Number of recurrent loops used for split/ORT parity verification (default: 4)",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="Optional block size override for MatMulNBitsQuantizer (defaults: 32 for 4-bit, 128 for 8-bit)",
    )
    parser.add_argument(
        "--compact-indices",
        action="store_true",
        default=None,
        help="Force lossless INT64->INT32 Gather index compaction (enabled by default for q8* modes)",
    )
    parser.add_argument(
        "--verify-ort",
        action="store_true",
        help="Run ONNX Runtime CPU numerical parity verification after export",
    )
    parser.add_argument(
        "--eval-jsonl",
        type=Path,
        default=None,
        help="Optional JSONL file with 'fen' entries to evaluate real-board ORT parity",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan export and write manifest without running torch.onnx.export",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON export + verification report",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """CLI entry point for ``python -m chessfm.engine.export_onnx``."""
    args = parse_args(argv)

    if args.checkpoint is not None:
        from chessfm.engine.uci import load_chess_transformer_checkpoint

        model = load_chess_transformer_checkpoint(
            args.checkpoint,
            preset=args.preset,
            looped=args.looped,
            loop_regime=args.loop_regime,
            device="cpu",
            strict=True,
        )
    elif args.dry_run:
        from chessfm.chess_transformer.config import get_config
        from chessfm.chess_transformer.looped_model import LoopChessTransformer
        from chessfm.chess_transformer.model import ChessTransformer

        cfg = get_config(args.preset)
        if args.loop_regime is not None:
            cfg = replace(cfg, loop_regime=args.loop_regime)
        if args.looped and not cfg.is_looped:
            cfg = replace(cfg, loop_regime="ouro_halt")
        model = (LoopChessTransformer(cfg) if cfg.is_looped else ChessTransformer(cfg)).eval()
    else:
        raise ValueError("--checkpoint is required unless --dry-run is specified.")

    is_looped = bool(model.config.is_looped)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_report: dict[str, Any] | None = None
    if is_looped:
        split_report = verify_split_equivalence(model, num_loops=args.verify_loops)
        export_report = export_looped_split_onnx(
            model,
            out_dir,
            opset=args.opset,
            quant=args.quant,
            max_loops=args.max_loops,
            dry_run=args.dry_run,
            block_size=args.block_size,
            compact_indices=args.compact_indices,
        )
    else:
        export_report = export_dense_onnx(
            model,
            out_dir / "model.onnx",
            opset=args.opset,
            quant=args.quant,
            dry_run=args.dry_run,
            block_size=args.block_size,
            compact_indices=args.compact_indices,
        )

    ort_report: dict[str, Any] | None = None
    if args.verify_ort and export_report.get("exported"):
        eval_fens: list[str] | None = None
        if args.eval_jsonl is not None:
            eval_fens = [
                str(json.loads(line)["fen"])
                for line in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        ort_report = verify_onnx_ort_parity(
            model,
            out_dir,
            num_loops=args.verify_loops,
            is_looped=is_looped,
            quant=str(export_report.get("quant_applied") or args.quant),
            fens=eval_fens,
        )

    report: dict[str, Any] = {
        "checkpoint": args.checkpoint,
        "preset": args.preset,
        "is_looped": is_looped,
        "loop_regime": model.config.loop_regime,
        "output_dir": str(out_dir),
        "quant": args.quant,
        "export": export_report,
        "split_equivalence": split_report,
        "ort_parity": ort_report,
    }

    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
