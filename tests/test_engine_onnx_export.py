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
    HaltGateExportWrapper,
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
        halt = HaltGateExportWrapper(model)

        with torch.inference_mode():
            e = prelude(x)
            assert e.shape == (2, 64, cfg.d_model)
            h_next = core(e, e)
            assert h_next.shape == (2, 64, cfg.d_model)
            hazard = halt(h_next)
            assert hazard.shape == (2, 1)
            assert torch.all((hazard >= 0.0) & (hazard <= 1.0))
            policy, wdl, mlh = coda(h_next)
            assert policy.shape == (2, cfg.num_policy_moves)
            assert wdl.shape == (2, 3)
            assert mlh.shape == (2, 1)

        with pytest.raises(ValueError, match="halting_gate"):
            HaltGateExportWrapper(_tiny_loop_model("huginn_dory"))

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
        if regime == "ouro_halt":
            assert report["halt_probs_max_abs_diff"] <= 1e-5
        else:
            assert "halt_probs_max_abs_diff" not in report

    def test_loop_1m_split_equivalence_and_quantized_size_budgets(self) -> None:
        torch.manual_seed(2026)
        model = LoopChessTransformer(PRESETS["loop_1m"]).eval()
        assert model.parameter_count() == 928_291
        report = verify_split_equivalence(model, num_loops=8, atol=1e-5, batch_size=2, seed=11)
        assert report["passed"] is True
        assert report["policy_kl"] < 1e-6
        assert report["top1_agreement"] == 1.0
        assert report["halt_probs_max_abs_diff"] <= 1e-5

        fp16_est = estimate_quantized_size(model, "fp16")
        q4_est = estimate_quantized_size(model, "q4f16")
        assert fp16_est["estimated_mb"] < 2.0
        assert q4_est["estimated_mb"] < 1.0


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

        # 1. Dry-run writes webgpu_manifest.json with q4f16/int8/fp16 estimates + halt_gate graph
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
        assert set(manifest["graphs"].keys()) == {"prelude", "core_step", "coda", "halt_gate"}
        assert manifest["graphs"]["halt_gate"] == {
            "file": "halt_gate.onnx",
            "inputs": {"h_step": ["batch", 64, d_model]},
            "outputs": {"halt_hazard": ["batch", 1]},
        }

        manifest_file = Path(manifest["manifest_path"])
        assert manifest_file.exists()
        disk_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        assert disk_manifest["architecture"] == "loop_chess_transformer_split"
        assert disk_manifest["graphs"]["core_step"]["file"] == "core_step.onnx"
        assert disk_manifest["graphs"]["halt_gate"]["file"] == "halt_gate.onnx"

        # 2. Missing ONNX
        no_onnx_dir = tmp_path / "split_no_onnx"
        with patch.object(export_mod, "HAS_ONNX", False):
            no_onnx = export_looped_split_onnx(model, no_onnx_dir, dry_run=False)
            assert no_onnx["exported"] is False
            assert no_onnx["reason"] == "onnx_not_installed"
            assert (no_onnx_dir / "webgpu_manifest.json").exists()

        # 3. Mocked ONNX export invokes torch.onnx.export 4 times for ouro_halt
        ok_dir = tmp_path / "split_ok"
        with (
            patch.object(export_mod, "HAS_ONNX", True),
            patch("torch.onnx.export") as mock_export,
        ):
            ok = export_looped_split_onnx(model, ok_dir, opset=17, quant="q4f16", dry_run=False)
            assert ok["exported"] is True
            assert ok["reason"] == "ok"
            assert mock_export.call_count == 4
            exported_files = [Path(c.args[2]).name for c in mock_export.call_args_list]
            assert exported_files == [
                "prelude.onnx",
                "core_step.onnx",
                "coda.onnx",
                "halt_gate.onnx",
            ]

        # 4. Non-ouro model (halting_gate=None) exports only the 3 backbone graphs
        huginn = _tiny_loop_model("huginn_dory")
        huginn_dir = tmp_path / "split_huginn"
        with (
            patch.object(export_mod, "HAS_ONNX", True),
            patch("torch.onnx.export") as mock_huginn_export,
        ):
            h_res = export_looped_split_onnx(huginn, huginn_dir, opset=17, quant="fp32")
            assert set(h_res["graphs"].keys()) == {"prelude", "core_step", "coda"}
            assert mock_huginn_export.call_count == 3

    def test_export_looped_split_manifest_pruned_core_step_inputs(self, tmp_path: Path) -> None:
        ouro_model = _tiny_loop_model("ouro_halt")
        ouro_manifest = export_looped_split_onnx(ouro_model, tmp_path / "ouro_dry", dry_run=True)
        assert list(ouro_manifest["graphs"]["core_step"]["inputs"].keys()) == ["h_prev"]

        huginn_model = _tiny_loop_model("huginn_dory")
        huginn_manifest = export_looped_split_onnx(
            huginn_model, tmp_path / "huginn_dry", dry_run=True
        )
        assert list(huginn_manifest["graphs"]["core_step"]["inputs"].keys()) == ["h_prev", "e"]

        # When exported ONNX graph reports exact inputs, manifest adopts them
        out_dir = tmp_path / "reconciled"
        with (
            patch.object(export_mod, "HAS_ONNX", True),
            patch("torch.onnx.export", side_effect=lambda m, a, p, **kw: Path(p).write_bytes(b"X")),
            patch.object(export_mod, "_read_onnx_input_names", return_value=["h_prev"]),
        ):
            rec = export_looped_split_onnx(huginn_model, out_dir, quant="fp32", dry_run=False)
        assert list(rec["graphs"]["core_step"]["inputs"].keys()) == ["h_prev"]
        disk = json.loads((out_dir / "webgpu_manifest.json").read_text(encoding="utf-8"))
        assert list(disk["graphs"]["core_step"]["inputs"].keys()) == ["h_prev"]


class TestQuantizationOrtParityAndCLI:
    def test_quantize_onnx_file_variants_and_fallbacks(self, tmp_path: Path) -> None:
        # Missing file returns none/0 cleanly
        missing = export_mod.quantize_onnx_file(tmp_path / "missing.onnx", quant="q4f16")
        assert missing["quant_applied"] == "none"
        assert missing["actual_size_bytes"] == 0

        # Invalid quant raises
        with pytest.raises(ValueError, match="Unsupported quant"):
            export_mod.quantize_onnx_file(tmp_path / "a.onnx", quant="unknown_q")

        # FP32 keeps file intact and reports exact byte size
        fp32_file = tmp_path / "model_fp32.onnx"
        fp32_file.write_bytes(b"0" * 2048)
        res_fp32 = export_mod.quantize_onnx_file(fp32_file, quant="fp32")
        assert res_fp32["quant_applied"] == "fp32"
        assert res_fp32["actual_size_bytes"] == 2048

        # q4f16 with mocked FP16 converter + MatMulNBitsQuantizer
        q4_file = tmp_path / "model_q4.onnx"
        q4_file.write_bytes(b"X" * 4096)

        def _fake_fp16(src: Path, dst: Path) -> bool:
            dst.write_bytes(b"H" * 2048)
            return True

        def _fake_q4(
            src: Path, dst: Path, *, block_size: int = 32, accuracy_level: int = 4
        ) -> None:
            assert src.is_file()
            assert block_size == 32
            assert accuracy_level == 4
            dst.write_bytes(b"Q" * 512)

        with (
            patch.object(export_mod, "_convert_onnx_fp16", side_effect=_fake_fp16),
            patch.object(export_mod, "_quantize_onnx_4bit", side_effect=_fake_q4),
        ):
            res_q4 = export_mod.quantize_onnx_file(q4_file, quant="q4f16", block_size=32)
        assert res_q4["quant_applied"] == "q4f16"
        assert res_q4["fp16_converted"] is True
        assert res_q4["int4_quantized"] is True
        assert res_q4["actual_size_bytes"] == 512
        assert q4_file.read_bytes() == b"Q" * 512

        # q4f16 when FP16 converter unavailable still applies INT4 -> int4_fp32
        q4_no_fp16 = tmp_path / "model_int4_only.onnx"
        q4_no_fp16.write_bytes(b"X" * 4096)
        with (
            patch.object(export_mod, "_convert_onnx_fp16", return_value=False),
            patch.object(export_mod, "_quantize_onnx_4bit", side_effect=_fake_q4),
        ):
            res_int4 = export_mod.quantize_onnx_file(q4_no_fp16, quant="q4f16")
        assert res_int4["quant_applied"] == "int4_fp32"
        assert res_int4["fp16_converted"] is False
        assert res_int4["int4_quantized"] is True
        assert res_int4["actual_size_bytes"] == 512

        # fp16 conversion
        fp16_file = tmp_path / "model_fp16.onnx"
        fp16_file.write_bytes(b"X" * 4096)
        with patch.object(export_mod, "_convert_onnx_fp16", side_effect=_fake_fp16):
            res_f16 = export_mod.quantize_onnx_file(fp16_file, quant="fp16")
        assert res_f16["quant_applied"] == "fp16"
        assert res_f16["actual_size_bytes"] == 2048

        # q4f16 fallback when ORT MatMulNBitsQuantizer raises ImportError
        fb_file = tmp_path / "model_fb.onnx"
        fb_file.write_bytes(b"X" * 1024)
        with (
            patch.object(export_mod, "_convert_onnx_fp16", side_effect=_fake_fp16),
            patch.object(
                export_mod, "_quantize_onnx_4bit", side_effect=ImportError("no ort quant")
            ),
        ):
            res_fb = export_mod.quantize_onnx_file(fb_file, quant="q4f16")
        assert res_fb["quant_applied"] == "fp16_fallback"
        assert res_fb["actual_size_bytes"] == 2048
        assert "warning" in res_fb

    def test_export_looped_split_records_actual_quantized_sizes_in_manifest(
        self, tmp_path: Path
    ) -> None:
        model = _tiny_loop_model("ouro_halt")
        out_dir = tmp_path / "quant_split"
        q4_targets: list[str] = []

        def _fake_export(mod, args, out_path, **kwargs):
            Path(out_path).write_bytes(b"F" * 1000)

        def _fake_q4(
            src: Path, dst: Path, *, block_size: int = 32, accuracy_level: int = 4
        ) -> None:
            q4_targets.append(src.name)
            dst.write_bytes(b"Q" * 250)

        with (
            patch.object(export_mod, "HAS_ONNX", True),
            patch("torch.onnx.export", side_effect=_fake_export),
            patch.object(export_mod, "_convert_onnx_fp16", return_value=False),
            patch.object(export_mod, "_quantize_onnx_4bit", side_effect=_fake_q4),
        ):
            manifest = export_looped_split_onnx(
                model, out_dir, opset=17, quant="q4f16", dry_run=False
            )

        assert manifest["exported"] is True
        assert manifest["quant_applied"] == "int4_fp32"
        # halt_gate.onnx MUST NEVER be passed to 4-bit quantization (stays FP32 fallback = 1000B)
        assert "halt_gate.onnx" not in q4_targets
        assert manifest["graphs"]["halt_gate"]["quant_applied"] == "fp32_fallback"
        assert manifest["graphs"]["halt_gate"]["actual_size_bytes"] == 1000
        assert manifest["actual_size_bytes"] == 1750
        assert manifest["actual_size_mb"] == round(1750 / (1024 * 1024), 4)
        for name in ("prelude", "core_step", "coda"):
            assert manifest["graphs"][name]["actual_size_bytes"] == 250
            assert manifest["graphs"][name]["quant_applied"] == "int4_fp32"

        disk_manifest = json.loads((out_dir / "webgpu_manifest.json").read_text(encoding="utf-8"))
        assert disk_manifest["actual_size_bytes"] == 1750
        assert disk_manifest["quant_applied"] == "int4_fp32"

    def test_verify_onnx_ort_parity_looped_dense_and_missing_ort(self, tmp_path: Path) -> None:
        import sys
        import types

        # 1. Missing onnxruntime returns graceful failure dict
        loop_model = _tiny_loop_model("ouro_halt")
        with patch.dict(sys.modules, {"onnxruntime": None}):
            res_missing = export_mod.verify_onnx_ort_parity(
                loop_model, tmp_path, num_loops=3, is_looped=True
            )
        assert res_missing["passed"] is False
        assert res_missing["reason"] == "ort_not_installed"

        # 2. Mocked onnxruntime.InferenceSession backed by real PyTorch wrappers (looped, 3-graph backward compat)
        loop_dir = tmp_path / "loop_ort"
        loop_dir.mkdir()
        for fname in ("prelude.onnx", "core_step.onnx", "coda.onnx"):
            (loop_dir / fname).write_bytes(b"stub")

        prelude_w = PreludeExportWrapper(loop_model).eval()
        core_w = CoreStepExportWrapper(loop_model, loop_idx=0).eval()
        coda_w = CodaExportWrapper(loop_model).eval()
        halt_w = HaltGateExportWrapper(loop_model).eval()

        class _FakeLoopSession:
            def __init__(self, path: str, providers: list[str] | None = None) -> None:
                self.name = Path(path).name

            def run(self, output_names: list[str], feed: dict[str, object]) -> list[object]:
                with torch.inference_mode():
                    if self.name == "prelude.onnx":
                        x = torch.from_numpy(feed["board_planes"])  # type: ignore[arg-type]
                        return [prelude_w(x).numpy()]
                    if self.name == "core_step.onnx":
                        h = torch.from_numpy(feed["h_prev"])  # type: ignore[arg-type]
                        e = torch.from_numpy(feed["e"])  # type: ignore[arg-type]
                        return [core_w(h, e).numpy()]
                    if self.name == "halt_gate.onnx":
                        h_step = torch.from_numpy(feed["h_step"])  # type: ignore[arg-type]
                        return [halt_w(h_step).numpy()]
                    h_final = torch.from_numpy(feed["h_final"])  # type: ignore[arg-type]
                    p, w, m = coda_w(h_final)
                    return [p.numpy(), w.numpy(), m.numpy()]

        fake_ort = types.ModuleType("onnxruntime")
        fake_ort.InferenceSession = _FakeLoopSession  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"onnxruntime": fake_ort}):
            res_loop = export_mod.verify_onnx_ort_parity(
                loop_model, loop_dir, num_loops=4, is_looped=True, quant="fp32"
            )
        assert res_loop["passed"] is True
        assert res_loop["policy_kl"] < 1e-5
        assert res_loop["max_abs_diff"] < 1e-5
        assert res_loop["top1_agreement"] == 1.0
        assert "halt_probs_max_abs_diff" not in res_loop

        # 2a. With optional halt_gate.onnx present, verify halt_probs parity too
        (loop_dir / "halt_gate.onnx").write_bytes(b"stub")
        with patch.dict(sys.modules, {"onnxruntime": fake_ort}):
            res_loop_halt = export_mod.verify_onnx_ort_parity(
                loop_model, loop_dir, num_loops=4, is_looped=True, quant="fp32"
            )
        assert res_loop_halt["passed"] is True
        assert res_loop_halt["halt_probs_max_abs_diff"] < 1e-5
        (loop_dir / "halt_gate.onnx").unlink()

        # 2b. Mocked ORT where ONNX pruned unused 'e' from ouro_halt core_step.onnx
        class _FakePrunedELoopSession(_FakeLoopSession):
            def get_inputs(self) -> list[types.SimpleNamespace]:
                if self.name == "core_step.onnx":
                    return [types.SimpleNamespace(name="h_prev")]
                if self.name == "prelude.onnx":
                    return [types.SimpleNamespace(name="board_planes")]
                return [types.SimpleNamespace(name="h_final")]

            def run(self, output_names: list[str], feed: dict[str, object]) -> list[object]:
                if self.name == "core_step.onnx":
                    if "e" in feed:
                        raise ValueError("Invalid input name: e")
                    h = torch.from_numpy(feed["h_prev"])  # type: ignore[arg-type]
                    with torch.inference_mode():
                        return [core_w(h, h).numpy()]
                return super().run(output_names, feed)

        fake_ort_pruned = types.ModuleType("onnxruntime")
        fake_ort_pruned.InferenceSession = _FakePrunedELoopSession  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"onnxruntime": fake_ort_pruned}):
            res_pruned = export_mod.verify_onnx_ort_parity(
                loop_model, loop_dir, num_loops=4, is_looped=True, quant="fp32"
            )
        assert res_pruned["passed"] is True
        assert res_pruned["policy_kl"] < 1e-5

        # 3. Mocked ORT for dense model
        dense_model = _tiny_dense_model()
        dense_dir = tmp_path / "dense_ort"
        dense_dir.mkdir()
        (dense_dir / "model.onnx").write_bytes(b"stub")
        dense_w = DenseExportWrapper(dense_model).eval()

        class _FakeDenseSession:
            def __init__(self, path: str, providers: list[str] | None = None) -> None:
                self.path = path

            def run(self, output_names: list[str], feed: dict[str, object]) -> list[object]:
                with torch.inference_mode():
                    x = torch.from_numpy(feed["board_planes"])  # type: ignore[arg-type]
                    p, w, m = dense_w(x)
                    return [p.numpy(), w.numpy(), m.numpy()]

        fake_ort_dense = types.ModuleType("onnxruntime")
        fake_ort_dense.InferenceSession = _FakeDenseSession  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"onnxruntime": fake_ort_dense}):
            res_dense = export_mod.verify_onnx_ort_parity(
                dense_model, dense_dir, is_looped=False, quant="fp16"
            )
        assert res_dense["passed"] is True
        assert res_dense["policy_kl"] < 1e-5
        assert res_dense["top1_agreement"] == 1.0

    def test_cli_parse_args_and_main_safetensors_and_pt(self, tmp_path: Path) -> None:
        from safetensors.torch import save_file

        # Looped .safetensors checkpoint dry-run CLI
        loop_model = _tiny_loop_model("ouro_halt")
        st_path = tmp_path / "loop_tiny.safetensors"
        save_file({k: v.contiguous() for k, v in loop_model.state_dict().items()}, str(st_path))

        out_dir = tmp_path / "cli_loop_out"
        report_path = tmp_path / "reports" / "loop_export.json"

        parsed = export_mod.parse_args(
            [
                "--checkpoint",
                str(st_path),
                "--output-dir",
                str(out_dir),
                "--preset",
                "loop_tiny_test",
                "--looped",
                "--loop-regime",
                "ouro_halt",
                "--quant",
                "q4f16",
                "--verify-ort",
                "--dry-run",
                "--report-out",
                str(report_path),
            ]
        )
        assert parsed.preset == "loop_tiny_test"
        assert parsed.looped is True
        assert parsed.quant == "q4f16"
        assert parsed.verify_ort is True

        report = export_mod.main(
            [
                "--checkpoint",
                str(st_path),
                "--output-dir",
                str(out_dir),
                "--preset",
                "loop_tiny_test",
                "--looped",
                "--loop-regime",
                "ouro_halt",
                "--quant",
                "q4f16",
                "--dry-run",
                "--report-out",
                str(report_path),
            ]
        )
        assert report["is_looped"] is True
        assert report["split_equivalence"]["passed"] is True
        assert report["export"]["reason"] == "dry_run"
        assert report_path.is_file()
        assert (out_dir / "webgpu_manifest.json").is_file()

        # Dense .pt checkpoint dry-run CLI
        dense_model = _tiny_dense_model()
        pt_path = tmp_path / "dense_tiny.pt"
        torch.save({"model_state_dict": dense_model.state_dict()}, pt_path)

        dense_out = tmp_path / "cli_dense_out"
        dense_report = export_mod.main(
            [
                "--checkpoint",
                str(pt_path),
                "--output-dir",
                str(dense_out),
                "--preset",
                "tiny_test",
                "--quant",
                "fp16",
                "--dry-run",
            ]
        )
        assert dense_report["is_looped"] is False
        assert dense_report["export"]["architecture"] == "dense_chess_transformer"

        # Missing --checkpoint without --dry-run raises ValueError
        with pytest.raises(ValueError, match="--checkpoint is required"):
            export_mod.main(["--output-dir", str(tmp_path / "fail"), "--preset", "tiny_test"])

        # Dry-run without --checkpoint succeeds by instantiating preset directly
        dry_no_ckpt = export_mod.main(
            [
                "--output-dir",
                str(tmp_path / "dry_no_ckpt"),
                "--preset",
                "tiny_test",
                "--looped",
                "--loop-regime",
                "ouro_halt",
                "--dry-run",
            ]
        )
        assert dry_no_ckpt["is_looped"] is True
        assert dry_no_ckpt["export"]["reason"] == "dry_run"

    def test_internal_quantizers_and_verify_ort_cli_integration(self, tmp_path: Path) -> None:
        import sys
        import types
        from unittest.mock import MagicMock

        src = tmp_path / "raw.onnx"
        dst = tmp_path / "out.onnx"
        src.write_bytes(b"A" * 128)

        # 1. _convert_onnx_fp16 via mocked onnx + onnxruntime.transformers.float16
        fake_onnx = types.ModuleType("onnx")
        fake_onnx.load = MagicMock(return_value="PROTO")  # type: ignore[attr-defined]
        fake_onnx.save_model = MagicMock()  # type: ignore[attr-defined]

        fake_ort_f16 = types.ModuleType("onnxruntime.transformers.float16")
        fake_ort_f16.convert_float_to_float16 = MagicMock(return_value="FP16_PROTO")  # type: ignore[attr-defined]

        with patch.dict(
            sys.modules,
            {
                "onnx": fake_onnx,
                "onnxruntime": types.ModuleType("onnxruntime"),
                "onnxruntime.transformers": types.ModuleType("onnxruntime.transformers"),
                "onnxruntime.transformers.float16": fake_ort_f16,
            },
        ):
            assert export_mod._convert_onnx_fp16(src, dst) is True
        fake_ort_f16.convert_float_to_float16.assert_called_once_with("PROTO", keep_io_types=True)
        fake_onnx.save_model.assert_called_once()

        # 2. _quantize_onnx_4bit invokes MatMulNBitsQuantizer with exact contract params
        mock_quant_instance = MagicMock()
        mock_quant_cls = MagicMock(return_value=mock_quant_instance)
        fake_nbits = types.ModuleType("onnxruntime.quantization.matmul_nbits_quantizer")
        fake_nbits.MatMulNBitsQuantizer = mock_quant_cls  # type: ignore[attr-defined]

        with patch.dict(
            sys.modules,
            {
                "onnxruntime": types.ModuleType("onnxruntime"),
                "onnxruntime.quantization": types.ModuleType("onnxruntime.quantization"),
                "onnxruntime.quantization.matmul_nbits_quantizer": fake_nbits,
            },
        ):
            export_mod._quantize_onnx_4bit(src, dst, block_size=32, accuracy_level=4)

        mock_quant_cls.assert_called_once_with(
            model=str(src),
            block_size=32,
            is_symmetric=True,
            accuracy_level=4,
        )
        mock_quant_instance.process.assert_called_once()
        mock_quant_instance.model.save_model_to_file.assert_called_once_with(
            str(dst), use_external_data_format=False
        )

        # 3. quantize_onnx_file with int8 mocked
        int8_file = tmp_path / "m_int8.onnx"
        int8_file.write_bytes(b"I" * 512)

        def _fake_int8(src_p: Path, dst_p: Path) -> None:
            dst_p.write_bytes(b"8" * 128)

        with patch.object(export_mod, "_quantize_onnx_int8", side_effect=_fake_int8):
            res_i8 = export_mod.quantize_onnx_file(int8_file, quant="int8")
        assert res_i8["quant_applied"] == "int8"
        assert res_i8["actual_size_bytes"] == 128

        # 4. verify_onnx_ort_parity reads quant from webgpu_manifest.json + handles q4f16 threshold
        dense_model = _tiny_dense_model()
        q4_dir = tmp_path / "q4_manifest_dir"
        q4_dir.mkdir()
        (q4_dir / "model.onnx").write_bytes(b"stub")
        (q4_dir / "webgpu_manifest.json").write_text(
            json.dumps({"quant_applied": "q4f16"}), encoding="utf-8"
        )
        dense_w = DenseExportWrapper(dense_model).eval()

        class _FakeNoisyQ4Session:
            def __init__(self, path: str, providers: list[str] | None = None) -> None:
                pass

            def run(self, output_names: list[str], feed: dict[str, object]) -> list[object]:
                with torch.inference_mode():
                    x = torch.from_numpy(feed["board_planes"])  # type: ignore[arg-type]
                    p, w, m = dense_w(x)
                    return [(p + 0.001).numpy(), w.numpy(), m.numpy()]

        fake_ort_q4 = types.ModuleType("onnxruntime")
        fake_ort_q4.InferenceSession = _FakeNoisyQ4Session  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"onnxruntime": fake_ort_q4}):
            res_q4_ort = export_mod.verify_onnx_ort_parity(
                dense_model, q4_dir, is_looped=False, quant=None
            )
        assert res_q4_ort["quant"] == "q4f16"
        assert res_q4_ort["kl_threshold"] == 0.05
        assert res_q4_ort["passed"] is True

        # 5. CLI main() with mocked export + --verify-ort invokes verify_onnx_ort_parity
        from safetensors.torch import save_file

        st_dense = tmp_path / "dense_cli.safetensors"
        save_file({k: v.contiguous() for k, v in dense_model.state_dict().items()}, str(st_dense))
        cli_ort_dir = tmp_path / "cli_ort_out"

        def _fake_export_write(mod, args, out_path, **kwargs):
            Path(out_path).write_bytes(b"M" * 64)

        with (
            patch.object(export_mod, "HAS_ONNX", True),
            patch("torch.onnx.export", side_effect=_fake_export_write),
            patch.dict(sys.modules, {"onnxruntime": fake_ort_q4}),
        ):
            rep = export_mod.main(
                [
                    "--checkpoint",
                    str(st_dense),
                    "--output-dir",
                    str(cli_ort_dir),
                    "--preset",
                    "tiny_test",
                    "--quant",
                    "fp32",
                    "--verify-ort",
                ]
            )
        assert rep["export"]["exported"] is True
        assert rep["ort_parity"] is not None
        assert rep["ort_parity"]["passed"] is True


class TestSelectiveMixedPrecisionAndORTBackend:
    def test_compact_int64_gather_indices_downcasts_gather_only_and_preserves_slice(
        self, tmp_path: Path
    ) -> None:
        onnx = pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")
        import numpy as np
        from onnx import TensorProto, helper, numpy_helper

        data_init = numpy_helper.from_array(np.arange(256, dtype=np.float32), name="table")
        idx_direct = numpy_helper.from_array(np.arange(64, dtype=np.int64), name="idx_direct")
        idx_ident = numpy_helper.from_array(np.arange(128, dtype=np.int64), name="idx_ident")
        idx_small = numpy_helper.from_array(np.arange(16, dtype=np.int64), name="idx_small")

        const_gather = helper.make_node(
            "Constant",
            inputs=[],
            outputs=["const_gather_out"],
            value=numpy_helper.from_array(np.arange(64, dtype=np.int64)),
        )
        const_slice = helper.make_node(
            "Constant",
            inputs=[],
            outputs=["const_slice_out"],
            value=numpy_helper.from_array(np.arange(64, dtype=np.int64)),
        )
        starts = numpy_helper.from_array(np.array([0], dtype=np.int64), name="starts")
        ends = numpy_helper.from_array(np.array([16], dtype=np.int64), name="ends")

        nodes = [
            const_gather,
            const_slice,
            helper.make_node("Identity", ["idx_ident"], ["idx_ident_1"]),
            helper.make_node("Gather", ["table", "idx_direct"], ["g1"], axis=0),
            helper.make_node("Gather", ["table", "idx_ident_1"], ["g2"], axis=0),
            helper.make_node("Gather", ["table", "const_gather_out"], ["g3"], axis=0),
            helper.make_node("Gather", ["table", "idx_small"], ["g4"], axis=0),
            helper.make_node("Slice", ["const_slice_out", "starts", "ends"], ["sliced"]),
            helper.make_node("Concat", ["g1", "g2", "g3", "g4"], ["out_f"], axis=0),
        ]
        graph = helper.make_graph(
            nodes,
            "compact_test",
            inputs=[],
            outputs=[
                helper.make_tensor_value_info("out_f", TensorProto.FLOAT, [272]),
                helper.make_tensor_value_info("sliced", TensorProto.INT64, [16]),
            ],
            initializer=[data_init, idx_direct, idx_ident, idx_small, starts, ends],
            value_info=[
                helper.make_tensor_value_info("idx_ident_1", TensorProto.INT64, [128]),
            ],
        )
        model_proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

        orig_path = tmp_path / "orig.onnx"
        onnx.save_model(model_proto, str(orig_path))
        sess_before = ort.InferenceSession(str(orig_path), providers=["CPUExecutionProvider"])
        out_before = sess_before.run(None, {})

        bytes_saved = export_mod._compact_int64_gather_indices(model_proto, min_elements=64)
        # idx_direct (64*4=256) + idx_ident (128*4=512) + const_gather (64*4=256) = 1024 B
        assert bytes_saved == 1024
        assert len(model_proto.graph.value_info) == 0

        init_types = {init.name: init.data_type for init in model_proto.graph.initializer}
        assert init_types["idx_direct"] == TensorProto.INT32
        assert init_types["idx_ident"] == TensorProto.INT32
        assert init_types["idx_small"] == TensorProto.INT64  # < 64 elements preserved

        const_types = {
            n.output[0]: n.attribute[0].t.data_type
            for n in model_proto.graph.node
            if n.op_type == "Constant"
        }
        assert const_types["const_gather_out"] == TensorProto.INT32
        assert const_types["const_slice_out"] == TensorProto.INT64  # Slice consumer preserved

        comp_path = tmp_path / "comp.onnx"
        onnx.save_model(model_proto, str(comp_path))
        sess_after = ort.InferenceSession(str(comp_path), providers=["CPUExecutionProvider"])
        out_after = sess_after.run(None, {})
        for a, b in zip(out_before, out_after, strict=True):
            assert np.array_equal(a, b)

    @pytest.mark.parametrize("quant_mode", ["q8_core_q4_coda", "q8f16_selective", "q8f16"])
    def test_selective_mixed_precision_modes_export_manifest_and_real_fen_parity(
        self, tmp_path: Path, quant_mode: str
    ) -> None:
        onnx = pytest.importorskip("onnx")
        pytest.importorskip("onnxruntime")
        import math

        model = _tiny_loop_model("ouro_halt").eval()
        out_dir = tmp_path / f"export_{quant_mode}"
        manifest = export_looped_split_onnx(
            model,
            out_dir,
            opset=17,
            quant=quant_mode,
            max_loops=16,
            dry_run=False,
        )
        assert manifest["exported"] is True
        assert manifest["min_ort_version"] == "1.22.0"
        assert manifest["actual_size_bytes"] > 0

        disk_manifest = json.loads((out_dir / "webgpu_manifest.json").read_text(encoding="utf-8"))
        assert disk_manifest["min_ort_version"] == "1.22.0"
        assert disk_manifest["graphs"]["halt_gate"]["quant_applied"] == "fp16"

        if quant_mode == "q8_core_q4_coda":
            assert disk_manifest["quant_applied"] == "q8_core_q4_coda"
            assert disk_manifest["graphs"]["prelude"]["quant_applied"] == "q8f16"
            assert disk_manifest["graphs"]["core_step"]["quant_applied"] == "q8f16"
            assert disk_manifest["graphs"]["coda"]["quant_applied"] == "q4f16_hqq"
        elif quant_mode == "q8f16_selective":
            assert disk_manifest["quant_applied"] == "q8f16_selective"
            # Verify sensitive /embedder/ and /heads/ MatMuls were excluded from MatMulNBits
            pre_proto = onnx.load(str(out_dir / "prelude.onnx"), load_external_data=False)
            coda_proto = onnx.load(str(out_dir / "coda.onnx"), load_external_data=False)
            pre_nbits = [n.name for n in pre_proto.graph.node if n.op_type == "MatMulNBits"]
            coda_nbits = [n.name for n in coda_proto.graph.node if n.op_type == "MatMulNBits"]
            assert any(pre_nbits)
            assert any(coda_nbits)
            assert not any("/embedder/" in n for n in pre_nbits)
            assert not any("/heads/" in n for n in coda_nbits)
        else:
            assert disk_manifest["quant_applied"] == "q8f16"

        sample_fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
            "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
        ]
        parity = export_mod.verify_onnx_ort_parity(
            model,
            out_dir,
            num_loops=2,
            is_looped=True,
            fens=sample_fens,
            eval_batch_size=2,
        )
        assert parity["reason"] == "ok"
        assert parity["num_boards"] == 3
        assert 0.0 <= parity["top1_agreement"] <= 1.0
        assert math.isfinite(parity["mean_policy_kl"])
        assert math.isfinite(parity["max_policy_kl"])
        assert parity["max_policy_kl"] >= parity["mean_policy_kl"] - 1e-9
        assert math.isfinite(parity["max_wdl_diff"])
        assert parity["max_halt_diff"] is not None
        assert math.isfinite(parity["max_halt_diff"])
        assert 0.0 <= parity["legal_top1_agreement"] <= 1.0

    @pytest.mark.parametrize("regime", ["ouro_halt", "huginn_dory"])
    def test_ort_inference_backend_protocol_parity_and_mcts_integration(
        self, tmp_path: Path, regime: str
    ) -> None:
        pytest.importorskip("onnx")
        pytest.importorskip("onnxruntime")
        import chess
        import numpy as np

        from chessfm.engine import (
            BatchedMCTSEngine,
            BatchInferenceBackend,
            MCTSConfig,
            ORTInferenceBackend,
            PyTorchInferenceBackend,
        )

        model = _tiny_loop_model(regime).eval()
        out_dir = tmp_path / f"ort_backend_{regime}"
        manifest = export_looped_split_onnx(
            model, out_dir, opset=17, quant="fp32", max_loops=8, dry_run=False
        )
        assert manifest["exported"] is True

        ort_backend = ORTInferenceBackend(out_dir, num_loops=2)
        pt_backend = PyTorchInferenceBackend(model, device="cpu", num_loops=2)
        assert isinstance(ort_backend, BatchInferenceBackend)
        assert ort_backend.has_halt_gate is (regime == "ouro_halt")

        # Empty batch guard
        ep, ew, em = ort_backend.evaluate_batch([])
        assert ep.shape == (0, 1968)
        assert ew.shape == (0, 3)
        assert em.shape == (0,)

        # Real boards: White-to-move, Black-to-move, and terminal checkmate (0 legal moves)
        boards = [
            chess.Board(),
            chess.Board("r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"),
            chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"),
        ]
        assert boards[2].is_checkmate()

        ort_p, ort_w, ort_m = ort_backend.evaluate_batch(boards)
        pt_p, pt_w, pt_m = pt_backend.evaluate_batch(boards)

        assert ort_p.shape == pt_p.shape == (3, 1968)
        assert ort_w.shape == pt_w.shape == (3, 3)
        assert ort_m.shape == pt_m.shape == (3,)
        assert np.allclose(ort_p, pt_p, atol=1e-4)
        assert np.allclose(ort_w, pt_w, atol=1e-4)
        assert np.allclose(ort_m, pt_m, atol=1e-3)
        assert float(ort_p[2].sum()) == 0.0
        assert np.allclose(ort_w.sum(axis=-1), 1.0, atol=1e-5)

        # Plug directly into BatchedMCTSEngine
        mcts = BatchedMCTSEngine(
            backend=ort_backend,
            config=MCTSConfig(nodes=4, batch_size=2, gumbel_noise=False, seed=42),
        )
        search_res = mcts.search(chess.Board())
        assert search_res.best_move in chess.Board().legal_moves
        assert np.isfinite(search_res.score_cp)
        assert abs(sum(search_res.wdl) - 1.0) < 1e-4

    def test_validation_guards_and_cli_mixed_precision_flags(self, tmp_path: Path) -> None:
        from chessfm.engine import ORTInferenceBackend

        with pytest.raises(ValueError, match="Unsupported nbits"):
            export_mod._quantize_onnx_nbits(tmp_path / "a.onnx", tmp_path / "b.onnx", bits=3)

        with pytest.raises(ValueError, match="Unsupported algo"):
            export_mod._quantize_onnx_nbits(
                tmp_path / "a.onnx", tmp_path / "b.onnx", bits=4, algo="invalid"
            )

        with pytest.raises(ValueError, match="fens must be non-empty"):
            export_mod.verify_onnx_ort_parity(
                _tiny_loop_model(), tmp_path, num_loops=2, is_looped=True, fens=[]
            )

        import importlib.util

        if importlib.util.find_spec("onnxruntime") is not None:
            with pytest.raises(ValueError, match="num_loops must be >= 1"):
                ORTInferenceBackend(tmp_path, num_loops=0)

            with pytest.raises(FileNotFoundError, match="Missing required split ONNX graph"):
                ORTInferenceBackend(tmp_path, num_loops=2)

        parsed = export_mod.parse_args(
            [
                "--output-dir",
                str(tmp_path / "out"),
                "--preset",
                "loop_1m",
                "--quant",
                "q8_core_q4_coda",
                "--compact-indices",
                "--eval-jsonl",
                "data_generation/eval_benchmark_200.jsonl",
                "--dry-run",
            ]
        )
        assert parsed.quant == "q8_core_q4_coda"
        assert parsed.compact_indices is True
        assert parsed.eval_jsonl == Path("data_generation/eval_benchmark_200.jsonl")
