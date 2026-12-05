"""Comprehensive CPU tests for ChessFM v2 ONNX & split WebGPU export (export_onnx.py)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import chessfm.engine.export_onnx as export_mod
from chessfm.chess_transformer.config import PRESETS
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.chess_transformer.model import ChessTransformer
from chessfm.engine.export_onnx import (
    HAS_ONNX,
    HAS_ORT,
    CodaExportWrapper,
    CoreStepExportWrapper,
    DenseExportWrapper,
    PreludeExportWrapper,
    estimate_quantized_size,
    export_dense_onnx,
    export_looped_split_onnx,
    verify_split_equivalence,
)


def _tiny_loop_model(loop_regime: str = "ouro_halt") -> LoopChessTransformer:
    torch.manual_seed(42)
    cfg = replace(PRESETS["loop_tiny_test"], loop_regime=loop_regime)
    return LoopChessTransformer(cfg)


def _tiny_dense_model() -> ChessTransformer:
    torch.manual_seed(42)
    return ChessTransformer(PRESETS["tiny_test"])


class TestExportWrappersAndEquivalence:
    def test_optional_dependency_flags_are_bools(self) -> None:
        assert isinstance(HAS_ONNX, bool)
        assert isinstance(HAS_ORT, bool)

    def test_split_wrappers_shapes(self) -> None:
        model = _tiny_loop_model("ouro_halt").eval()
        cfg = model.config
        x = torch.randn((2, 64, cfg.input_channels), dtype=torch.float32)

        prelude = PreludeExportWrapper(model)
        core = CoreStepExportWrapper(model, loop_idx=0)
        coda = CodaExportWrapper(model)

        with torch.inference_mode():
            e = prelude(x)
            assert e.shape == (2, 64, cfg.d_model)
            h_next = core(e, e)
            assert h_next.shape == (2, 64, cfg.d_model)
            policy, wdl, mlh = coda(h_next)
            assert policy.shape == (2, cfg.num_policy_moves)
            assert wdl.shape == (2, 3)
            assert mlh.shape == (2, 1)

    def test_dense_wrapper_shapes(self) -> None:
        model = _tiny_dense_model().eval()
        cfg = model.config
        x = torch.randn((2, 64, cfg.input_channels), dtype=torch.float32)
        wrapper = DenseExportWrapper(model)

        with torch.inference_mode():
            policy, wdl, mlh = wrapper(x)
            assert policy.shape == (2, cfg.num_policy_moves)
            assert wdl.shape == (2, 3)
            assert mlh.shape == (2, 1)

    @pytest.mark.parametrize("regime", ["ouro_halt", "huginn_dory", "uploop_loopres"])
    def test_verify_split_equivalence_across_regimes(self, regime: str) -> None:
        model = _tiny_loop_model(regime)
        model.train()  # Verify training mode is restored after eval
        report = verify_split_equivalence(model, num_loops=4, atol=1e-5, batch_size=2, seed=7)

        assert model.training is True
        assert report["passed"] is True
        assert report["num_loops"] == 4
        assert report["policy_kl"] < 1e-5
        assert report["top1_agreement"] == 1.0
        assert report["policy_max_abs_diff"] <= 1e-5
        assert report["wdl_max_abs_diff"] <= 1e-5
        assert report["mlh_max_abs_diff"] <= 1e-5


class TestQuantSizeAndExportManifests:
    def test_estimate_quantized_size_ordering_and_validation(self) -> None:
        model = _tiny_loop_model()
        q4 = estimate_quantized_size(model, "q4f16")
        i8 = estimate_quantized_size(model, "int8")
        f16 = estimate_quantized_size(model, "fp16")
        f32 = estimate_quantized_size(model, "fp32")

        assert q4["param_count"] == i8["param_count"] == f16["param_count"] == f32["param_count"]
        assert q4["param_count"] > 0
        assert (
            q4["estimated_bytes"]
            < i8["estimated_bytes"]
            < f16["estimated_bytes"]
            < f32["estimated_bytes"]
        )
        assert q4["quant"] == "q4f16"

        with pytest.raises(ValueError, match="Unsupported quant"):
            estimate_quantized_size(model, "bf4_unknown")

    def test_export_dense_onnx_dry_run_no_onnx_and_mocked_export(self, tmp_path: Path) -> None:
        model = _tiny_dense_model()
        out_path = tmp_path / "dense" / "chess_dense.onnx"

        # 1. Dry-run
        dry = export_dense_onnx(model, out_path, opset=17, quant="fp16", dry_run=True)
        assert dry["architecture"] == "dense_chess_transformer"
        assert dry["exported"] is False
        assert dry["reason"] == "dry_run"
        assert dry["size_estimate"]["quant"] == "fp16"

        # 2. Missing ONNX
        with patch.object(export_mod, "HAS_ONNX", False):
            no_onnx = export_dense_onnx(model, out_path, dry_run=False)
            assert no_onnx["exported"] is False
            assert no_onnx["reason"] == "onnx_not_installed"

        # 3. Mocked ONNX export
        with (
            patch.object(export_mod, "HAS_ONNX", True),
            patch("torch.onnx.export") as mock_export,
        ):
            ok = export_dense_onnx(model, out_path, opset=17, quant="int8", dry_run=False)
            assert ok["exported"] is True
            assert ok["reason"] == "ok"
            mock_export.assert_called_once()
            _, kwargs = mock_export.call_args
            assert kwargs["input_names"] == ["board_planes"]
            assert kwargs["output_names"] == ["policy_logits", "wdl_logits", "mlh"]

    def test_export_looped_split_onnx_dry_run_no_onnx_and_mocked_export(
        self, tmp_path: Path
    ) -> None:
        model = _tiny_loop_model("ouro_halt")
        d_model = model.config.d_model

        # 1. Dry-run writes webgpu_manifest.json with q4f16/int8/fp16 estimates
        dry_dir = tmp_path / "split_dry"
        manifest = export_looped_split_onnx(
            model, dry_dir, opset=17, quant="q4f16", max_loops=32, dry_run=True
        )
        assert manifest["architecture"] == "loop_chess_transformer_split"
        assert manifest["exported"] is False
        assert manifest["reason"] == "dry_run"
        assert manifest["max_loops"] == 32
        assert manifest["state_bytes_fp16"] == 64 * d_model * 2
        assert manifest["state_bytes_fp16_with_e"] == 64 * d_model * 4
        assert set(manifest["size_estimates"].keys()) == {"q4f16", "int8", "fp16"}
        assert set(manifest["graphs"].keys()) == {"prelude", "core_step", "coda"}

        manifest_file = Path(manifest["manifest_path"])
        assert manifest_file.exists()
        disk_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        assert disk_manifest["architecture"] == "loop_chess_transformer_split"
        assert disk_manifest["graphs"]["core_step"]["file"] == "core_step.onnx"

        # 2. Missing ONNX
        no_onnx_dir = tmp_path / "split_no_onnx"
        with patch.object(export_mod, "HAS_ONNX", False):
            no_onnx = export_looped_split_onnx(model, no_onnx_dir, dry_run=False)
            assert no_onnx["exported"] is False
            assert no_onnx["reason"] == "onnx_not_installed"
            assert (no_onnx_dir / "webgpu_manifest.json").exists()

        # 3. Mocked ONNX export invokes torch.onnx.export 3 times (prelude, core_step, coda)
        ok_dir = tmp_path / "split_ok"
        with (
            patch.object(export_mod, "HAS_ONNX", True),
            patch("torch.onnx.export") as mock_export,
        ):
            ok = export_looped_split_onnx(model, ok_dir, opset=17, quant="q4f16", dry_run=False)
            assert ok["exported"] is True
            assert ok["reason"] == "ok"
            assert mock_export.call_count == 3
            exported_files = [Path(c.args[2]).name for c in mock_export.call_args_list]
            assert exported_files == ["prelude.onnx", "core_step.onnx", "coda.onnx"]
