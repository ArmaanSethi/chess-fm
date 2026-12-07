"""Comprehensive CPU tests for JAX/Flax TPU parity, lazy imports, config/CLI, and safetensors.

Covers ``chessfm.chess_transformer.jax_tpu`` and ``chessfm.chess_transformer.jax_tpu.train_jax``:
- Lazy import safety without JAX/Flax/Optax installed
- ``JAXTrainConfig`` validation & CLI ``parse_args``
- ``classify_param_for_optimizer`` Muon vs AdamW routing parity
- Exact bijective ``flax_to_pytorch_state_dict`` <-> ``pytorch_to_flax_state_dict`` round-trip
  on real ``ChessTransformer(tiny_test)`` and ``LoopChessTransformer(loop_tiny_test)``
- ``export_flax_to_safetensors`` / ``load_safetensors_as_flax`` + ``safetensors.torch.load_file``
  loading back into PyTorch with 0.0 max abs diff
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import load_file as safetensors_load_torch

import chessfm.chess_transformer.jax_tpu as jax_tpu_pkg
import chessfm.chess_transformer.jax_tpu.train_jax as train_jax
from chessfm.chess_transformer.config import get_config
from chessfm.chess_transformer.jax_tpu import (
    HAS_FLAX,
    HAS_JAX,
    HAS_OPTAX,
    JAXTrainConfig,
    export_flax_to_safetensors,
    flax_to_pytorch_state_dict,
    load_safetensors_as_flax,
    pytorch_to_flax_state_dict,
)
from chessfm.chess_transformer.jax_tpu.train_jax import (
    _require_jax_stack,
    build_flax_chess_transformer,
    build_jax_optimizer,
    classify_param_for_optimizer,
    classify_param_group,
    cp_to_win_prob_01_np,
    hl_gauss_targets_np,
    load_safetensors_as_flax_tree,
    load_safetensors_metadata,
    make_sharded_train_step,
    pack_records_for_device,
    parse_args,
    run_jax_training,
    unflatten_flax_params,
    unpack_chesspos64_numpy,
)
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.chess_transformer.model import ChessTransformer

# ===========================================================================
# 1. Lazy Import Safety
# ===========================================================================


class TestLazyImportSafety:
    def test_package_exports_and_availability_flags(self) -> None:
        assert isinstance(HAS_JAX, bool)
        assert isinstance(HAS_FLAX, bool)
        assert isinstance(HAS_OPTAX, bool)
        assert jax_tpu_pkg.HAS_JAX is HAS_JAX
        assert jax_tpu_pkg.export_flax_to_safetensors is export_flax_to_safetensors

    def test_zero_torch_import_in_fresh_subprocess(self) -> None:
        """Importing train_jax must NEVER transitively import torch (Fix B2)."""
        code = (
            "import sys; "
            "import chessfm.chess_transformer.jax_tpu.train_jax as tj; "
            "assert 'torch' not in sys.modules, 'torch leaked into JAX import path!'; "
            "assert tj.CHESSPOS64_DTYPE.itemsize == 64"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    def test_chess_transformer_pep562_lazy_exports(self) -> None:
        import chessfm.chess_transformer as ct

        assert ct.ChessTransformer is ChessTransformer
        assert ct.get_config is get_config
        assert "ChessTransformer" in dir(ct)
        with pytest.raises(AttributeError, match="no attribute"):
            _ = ct.nonexistent_symbol_xyz

    def test_require_jax_stack_raises_clear_import_error_when_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(train_jax, "HAS_JAX", False)
        monkeypatch.setattr(train_jax, "HAS_FLAX", False)
        monkeypatch.setattr(train_jax, "HAS_OPTAX", False)

        with pytest.raises(ImportError, match="jax, flax, optax"):
            _require_jax_stack()

        cfg = get_config("tiny_test")
        with pytest.raises(ImportError, match="JAX TPU training requires"):
            build_flax_chess_transformer(cfg)
        with pytest.raises(ImportError, match="JAX TPU training requires"):
            build_jax_optimizer(JAXTrainConfig(), {})
        with pytest.raises(ImportError, match="JAX TPU training requires"):
            make_sharded_train_step(None, None, None)
        with pytest.raises(ImportError, match="JAX TPU training requires"):
            run_jax_training(JAXTrainConfig())


# ===========================================================================
# 2. JAXTrainConfig & CLI parse_args
# ===========================================================================


class TestJAXConfigAndCLI:
    def test_config_defaults_and_validation(self) -> None:
        cfg = JAXTrainConfig()
        assert cfg.model_preset == "scale_50m"
        assert cfg.looped_mode is False
        assert cfg.global_batch_size == 2048

        with pytest.raises(ValueError, match="global_batch_size"):
            JAXTrainConfig(global_batch_size=0)
        with pytest.raises(ValueError, match="total_steps"):
            JAXTrainConfig(total_steps=0)
        with pytest.raises(ValueError, match="warmup_steps"):
            JAXTrainConfig(warmup_steps=-1)
        with pytest.raises(ValueError, match="warmup_steps"):
            JAXTrainConfig(cooldown_steps=-1)
        with pytest.raises(ValueError, match="ring_buffer_records"):
            JAXTrainConfig(ring_buffer_records=0)

    def test_parse_args_dense_and_looped(self) -> None:
        args = parse_args(
            [
                "--preset",
                "loop_tiny_test",
                "--looped",
                "--global-batch-size",
                "64",
                "--lr-muon",
                "0.015",
                "--lr-adamw",
                "0.0005",
                "--total-steps",
                "100",
                "--warmup-steps",
                "10",
                "--cooldown-steps",
                "20",
                "--shard-url",
                "https://r2.example.com/s0.bin",
                "--shard-url",
                "https://r2.example.com/s1.bin",
                "--shard-size",
                "6400",
                "--shard-size",
                "6400",
                "--ring-buffer-records",
                "1024",
                "--output-dir",
                "checkpoints/test_jax",
                "--export-safetensors",
                "checkpoints/test_jax/model.safetensors",
                "--seed",
                "7",
            ]
        )
        assert args.preset == "loop_tiny_test"
        assert args.looped_mode is True
        assert args.global_batch_size == 64
        assert args.lr_muon == 0.015
        assert args.lr_adamw == 0.0005
        assert args.total_steps == 100
        assert args.shard_urls == [
            "https://r2.example.com/s0.bin",
            "https://r2.example.com/s1.bin",
        ]
        assert args.shard_sizes == [6400, 6400]
        assert args.export_safetensors == "checkpoints/test_jax/model.safetensors"
        assert args.seed == 7

    def test_parse_args_kaggle_runner_aliases_and_export_only(self) -> None:
        import importlib.util

        script_path = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_tpu_train.py"
        spec = importlib.util.spec_from_file_location("kaggle_tpu_train_bridge", script_path)
        assert spec is not None and spec.loader is not None
        kaggle_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kaggle_mod)

        train_cmd = kaggle_mod.build_jax_train_cmd(
            preset="scale_50m",
            r2_base_url="https://example.r2.dev/v2_156m",
            num_shards=4,
            steps=500,
            batch_size=1024,
            output_dir="/kaggle/working/ckpts",
            session_budget_hours=8.5,
            python_bin="python3",
        )
        parsed = parse_args(train_cmd[3:])
        assert parsed.preset == "scale_50m"
        assert parsed.total_steps == 500
        assert parsed.global_batch_size == 1024
        assert parsed.session_budget_hours == pytest.approx(8.5)
        assert parsed.shard_urls == [
            "https://example.r2.dev/v2_156m/shard_000.bin",
            "https://example.r2.dev/v2_156m/shard_001.bin",
            "https://example.r2.dev/v2_156m/shard_002.bin",
            "https://example.r2.dev/v2_156m/shard_003.bin",
        ]

        export_cmd = kaggle_mod.build_export_cmd(
            preset="loop_50m",
            checkpoint_dir="/kaggle/working/ckpts",
            python_bin="python3",
        )
        parsed_exp = parse_args(
            export_cmd[3:]
            + ["--export-only", "--checkpoint-path", "/kaggle/working/init.safetensors"]
        )
        assert parsed_exp.preset == "loop_50m"
        assert parsed_exp.export_only is True
        assert parsed_exp.checkpoint_path == "/kaggle/working/init.safetensors"
        assert parsed_exp.export_safetensors == "/kaggle/working/ckpts/loop_50m.safetensors"

    def test_flax_indexed_loop_block_names_map_to_pytorch_keys(self) -> None:
        flax_tree: dict[str, Any] = {
            "params": {
                "embedder": {
                    "proj": {"kernel": np.zeros((112, 64), dtype=np.float32)},
                    "pos_emb": {"embedding": np.zeros((64, 64), dtype=np.float32)},
                },
                "prelude_blocks_0": {"qkv_proj": {"kernel": np.zeros((64, 192), dtype=np.float32)}},
                "core_blocks_0": {
                    "ffn": {"w_gate": {"kernel": np.zeros((64, 128), dtype=np.float32)}}
                },
                "coda_blocks_0": {"o_proj": {"kernel": np.zeros((64, 64), dtype=np.float32)}},
                "heads": {
                    "policy_head": {
                        "weight": np.zeros((64, 64, 68), dtype=np.float32),
                        "bias": np.zeros((64, 68), dtype=np.float32),
                    }
                },
            }
        }
        pt = flax_to_pytorch_state_dict(flax_tree)
        assert pt["embedder.proj.weight"].shape == (64, 112)
        assert pt["embedder.pos_emb.weight"].shape == (64, 64)
        assert pt["prelude_blocks.0.qkv_proj.weight"].shape == (192, 64)
        assert pt["core_blocks.0.ffn.w_gate.weight"].shape == (128, 64)
        assert pt["coda_blocks.0.o_proj.weight"].shape == (64, 64)
        assert pt["heads.policy_head.weight"].shape == (64, 64, 68)
        assert pt["heads.policy_head.bias"].shape == (64, 68)


# ===========================================================================
# 3. Parameter Partitioning (Muon vs AdamW)
# ===========================================================================


class TestClassifyParamForOptimizer:
    @pytest.mark.parametrize(
        ("key", "shape", "expected"),
        [
            ("blocks_0.norm1.scale", (512,), "adamw"),
            ("heads.policy_head.bias", (1968,), "adamw"),
            ("heads.policy_head.spatial_w", (64, 512, 68), "adamw"),
            ("pos_emb.embedding", (64, 512), "adamw"),
            ("heads.policy_head.kernel", (512, 1968), "adamw"),
            ("shared_smolgen_proj.kernel", (128, 4096), "adamw"),
            ("mor_router.kernel", (512, 1), "adamw"),
            ("blocks_0.smolgen.compress.kernel", (512, 16), "adamw"),
            ("blocks_0.qkv.kernel", (512, 1536), "muon"),
            ("blocks_0.w_gate.kernel", (512, 1344), "muon"),
            ("core_0.o_proj.kernel", (512, 512), "muon"),
            ("blocks_0.smolgen.large.kernel", (512, 512), "muon"),
        ],
    )
    def test_muon_vs_adamw_routing(self, key: str, shape: tuple[int, ...], expected: str) -> None:
        assert classify_param_for_optimizer(key, shape) == expected


# ===========================================================================
# 4. Bijective Flax <-> PyTorch State Dict & Safetensors Parity
# ===========================================================================


class TestFlaxPyTorchWeightParity:
    def test_nested_flax_tree_mapping_and_transposes(self) -> None:
        rng = np.random.default_rng(0)
        qkv_kernel = rng.standard_normal((64, 192)).astype(np.float32)
        norm_scale = rng.standard_normal((64,)).astype(np.float32)
        pos_emb = rng.standard_normal((64, 64)).astype(np.float32)
        spatial_3d = rng.standard_normal((64, 64, 68)).astype(np.float32)
        bias_1d = rng.standard_normal((192,)).astype(np.float32)

        nested_flax: dict[str, Any] = {
            "params": {
                "blocks_0": {
                    "qkv": {"kernel": qkv_kernel, "bias": bias_1d},
                    "norm1": {"scale": norm_scale},
                },
                "pos_emb": {"embedding": pos_emb},
                "heads": {"policy": {"kernel": spatial_3d}},
            }
        }

        pt_state = flax_to_pytorch_state_dict(nested_flax)
        assert set(pt_state.keys()) == {
            "blocks.0.qkv.weight",
            "blocks.0.qkv.bias",
            "blocks.0.norm1.weight",
            "pos_emb.weight",
            "heads.policy.weight",
        }
        # 2D linear kernel transposed (64, 192) -> (192, 64)
        assert pt_state["blocks.0.qkv.weight"].shape == (192, 64)
        assert np.array_equal(pt_state["blocks.0.qkv.weight"], qkv_kernel.T)
        # 1D scale, 2D embedding, bias, and 3D kernel NOT transposed
        assert np.array_equal(pt_state["blocks.0.norm1.weight"], norm_scale)
        assert np.array_equal(pt_state["pos_emb.weight"], pos_emb)
        assert np.array_equal(pt_state["blocks.0.qkv.bias"], bias_1d)
        assert np.array_equal(pt_state["heads.policy.weight"], spatial_3d)

        # Round-trip back to flat Flax state dict
        flax_back = pytorch_to_flax_state_dict(pt_state)
        assert "blocks_0.qkv.kernel" in flax_back
        assert "blocks_0.norm1.scale" in flax_back
        assert "pos_emb.embedding" in flax_back
        assert np.array_equal(flax_back["blocks_0.qkv.kernel"], qkv_kernel)
        assert np.array_equal(flax_back["blocks_0.norm1.scale"], norm_scale)
        assert np.array_equal(flax_back["pos_emb.embedding"], pos_emb)

    @pytest.mark.parametrize(
        ("preset", "model_cls"),
        [
            ("tiny_test", ChessTransformer),
            ("loop_tiny_test", LoopChessTransformer),
        ],
    )
    def test_bijective_round_trip_on_real_models(
        self, preset: str, model_cls: type[torch.nn.Module]
    ) -> None:
        torch.manual_seed(42)
        cfg = get_config(preset)
        model = model_cls(cfg)
        pt_orig = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}

        flax_state = pytorch_to_flax_state_dict(pt_orig)

        # Verify expected Flax naming and kernel transposes
        has_kernel = any(k.endswith(".kernel") for k in flax_state)
        has_scale = any(k.endswith(".scale") for k in flax_state)
        assert has_kernel and has_scale
        if preset == "tiny_test":
            assert any("blocks_0." in k for k in flax_state)
        else:
            assert any("prelude_blocks_0." in k for k in flax_state)
            assert any("core_blocks_0." in k for k in flax_state)
            assert any("coda_blocks_0." in k for k in flax_state)
            assert not any(
                any(p in k for p in ("prelude_blocks.", "core_blocks.", "coda_blocks."))
                for k in flax_state
            )

        # Verify 2D linear kernels are transposed relative to PyTorch
        for pt_key, pt_arr in pt_orig.items():
            if pt_key.endswith(".weight") and pt_arr.ndim == 2:
                stem = pt_key[: -len(".weight")]
                if stem.split(".")[-1] not in {
                    "pos_emb",
                    "piece_emb",
                    "meta_emb",
                    "embedding",
                    "emb",
                }:
                    flax_key = train_jax._PT_IDX_RE.sub(r"\1_\2", stem) + ".kernel"
                    assert flax_state[flax_key].shape == (pt_arr.shape[1], pt_arr.shape[0])
                    assert np.array_equal(flax_state[flax_key], pt_arr.T)

        # Convert back to PyTorch and verify 0.0 max abs diff across all keys
        pt_roundtrip = flax_to_pytorch_state_dict(flax_state)
        assert set(pt_roundtrip.keys()) == set(pt_orig.keys())
        for k, orig_arr in pt_orig.items():
            rt_arr = pt_roundtrip[k]
            assert rt_arr.shape == orig_arr.shape, f"Shape mismatch on {k}"
            assert float(np.max(np.abs(rt_arr - orig_arr))) == 0.0, f"Value mismatch on {k}"

    @pytest.mark.parametrize(
        ("preset", "model_cls"),
        [
            ("tiny_test", ChessTransformer),
            ("loop_tiny_test", LoopChessTransformer),
        ],
    )
    def test_safetensors_export_and_reload_zero_diff_in_pytorch(
        self,
        tmp_path: Path,
        preset: str,
        model_cls: type[torch.nn.Module],
    ) -> None:
        torch.manual_seed(123)
        cfg = get_config(preset)
        src_model = model_cls(cfg).eval()
        pt_orig = {k: v.detach().cpu().numpy() for k, v in src_model.state_dict().items()}
        flax_params = pytorch_to_flax_state_dict(pt_orig)

        out_file = tmp_path / f"{preset}.safetensors"
        exported = export_flax_to_safetensors(
            flax_params,
            out_file,
            metadata={"preset": preset, "test": "parity"},
        )
        assert exported == out_file
        assert out_file.exists()
        assert not Path(f"{out_file}.tmp").exists()

        # Reload back into Flax layout and verify 0.0 max abs diff
        reloaded_flax = load_safetensors_as_flax(out_file)
        assert set(reloaded_flax.keys()) == set(flax_params.keys())
        for k, orig_arr in flax_params.items():
            assert float(np.max(np.abs(reloaded_flax[k] - orig_arr))) == 0.0

        # Load directly into a fresh PyTorch model via safetensors.torch.load_file
        dst_model = model_cls(cfg).eval()
        loaded_pt = safetensors_load_torch(str(out_file))
        dst_model.load_state_dict(loaded_pt, strict=True)

        for k, src_t in src_model.state_dict().items():
            dst_t = dst_model.state_dict()[k]
            assert float(torch.max(torch.abs(src_t - dst_t)).item()) == 0.0

        # Verify forward-pass parity (0.0 max abs diff)
        dummy_x = torch.randn(2, 64, cfg.input_channels)
        with torch.no_grad():
            out_src = src_model(dummy_x)
            out_dst = dst_model(dummy_x)
        for key in ("policy_logits", "wdl_logits", "hl_gauss_logits"):
            assert float(torch.max(torch.abs(out_src[key] - out_dst[key])).item()) == 0.0

    @pytest.mark.parametrize("regime", ["ouro_halt", "huginn_dory", "mor_expert_choice"])
    def test_loop_regimes_bijective_round_trip_and_strict_load(
        self, tmp_path: Path, regime: str
    ) -> None:
        torch.manual_seed(99)
        cfg = replace(get_config("loop_tiny_test"), loop_regime=regime)
        src_model = LoopChessTransformer(cfg).eval()
        pt_orig = {k: v.detach().cpu().numpy() for k, v in src_model.state_dict().items()}

        flax_state = pytorch_to_flax_state_dict(pt_orig)

        # Looped block indices must convert bijectively to underscore form
        assert any(k.startswith("prelude_blocks_0.") for k in flax_state)
        assert any(k.startswith("core_blocks_0.") for k in flax_state)
        assert any(k.startswith("coda_blocks_0.") for k in flax_state)
        bad_keys = [
            k
            for k in flax_state
            if any(p in k for p in ("prelude_blocks.", "core_blocks.", "coda_blocks."))
        ]
        assert not bad_keys, f"Unconverted looped block keys: {bad_keys[:5]}"

        # Regime-specific Flax keys must match FlaxLoopChessTransformer declarations
        if regime == "ouro_halt":
            assert flax_state["halting_gate.norm.scale"].shape == (cfg.d_model,)
            assert flax_state["halting_gate.proj.kernel"].shape == (cfg.d_model, 1)
            assert flax_state["halting_gate.proj.bias"].shape == (1,)
        elif regime == "huginn_dory":
            assert flax_state["input_injector.proj.kernel"].shape == (2 * cfg.d_model, cfg.d_model)
            assert "input_injector.kernel" not in flax_state
        elif regime == "mor_expert_choice":
            assert flax_state["mor_router.kernel"].shape == (cfg.d_model, 1)
            assert flax_state["mor_router.bias"].shape == (1,)

        # Inverse Flax -> PyTorch must recover exact keys, shapes, and values
        pt_roundtrip = flax_to_pytorch_state_dict(flax_state)
        assert set(pt_roundtrip.keys()) == set(pt_orig.keys())
        if regime == "huginn_dory":
            assert pt_roundtrip["input_injector.proj.weight"].shape == (
                cfg.d_model,
                2 * cfg.d_model,
            )
            assert np.array_equal(
                pt_roundtrip["input_injector.proj.weight"],
                pt_orig["input_injector.proj.weight"],
            )
        for k, orig_arr in pt_orig.items():
            assert pt_roundtrip[k].shape == orig_arr.shape, f"Shape mismatch on {k}"
            assert float(np.max(np.abs(pt_roundtrip[k] - orig_arr))) == 0.0

        # Safetensors export -> load_safetensors_as_flax & strict PyTorch load_state_dict
        out_file = tmp_path / f"loop_tiny_test_{regime}.safetensors"
        export_flax_to_safetensors(flax_state, out_file, metadata={"regime": regime})
        reloaded_flax = load_safetensors_as_flax(out_file)
        assert set(reloaded_flax.keys()) == set(flax_state.keys())
        for k, orig_arr in flax_state.items():
            assert float(np.max(np.abs(reloaded_flax[k] - orig_arr))) == 0.0

        dst_model = LoopChessTransformer(cfg).eval()
        dst_model.load_state_dict(safetensors_load_torch(str(out_file)), strict=True)
        dummy_x = torch.randn(2, 64, cfg.input_channels)
        with torch.no_grad():
            out_src = src_model(dummy_x)
            out_dst = dst_model(dummy_x)
        for key in ("policy_logits", "wdl_logits", "hl_gauss_logits"):
            assert float(torch.max(torch.abs(out_src[key] - out_dst[key])).item()) == 0.0

    def test_huginn_dory_flax_input_injector_nested_tree_parity(self) -> None:
        rng = np.random.default_rng(7)
        d = 64
        inj_kernel = rng.standard_normal((2 * d, d)).astype(np.float32)
        qkv_kernel = rng.standard_normal((d, 3 * d)).astype(np.float32)
        flax_tree: dict[str, Any] = {
            "params": {
                "prelude_blocks_0": {"qkv_proj": {"kernel": qkv_kernel}},
                "core_blocks_0": {"qkv_proj": {"kernel": qkv_kernel}},
                "coda_blocks_0": {"qkv_proj": {"kernel": qkv_kernel}},
                "input_injector": {"proj": {"kernel": inj_kernel}},
            }
        }
        pt_sd = flax_to_pytorch_state_dict(flax_tree)
        assert set(pt_sd.keys()) == {
            "prelude_blocks.0.qkv_proj.weight",
            "core_blocks.0.qkv_proj.weight",
            "coda_blocks.0.qkv_proj.weight",
            "input_injector.proj.weight",
        }
        assert np.array_equal(pt_sd["input_injector.proj.weight"], inj_kernel.T)

        flax_rt = pytorch_to_flax_state_dict(pt_sd)
        assert set(flax_rt.keys()) == {
            "prelude_blocks_0.qkv_proj.kernel",
            "core_blocks_0.qkv_proj.kernel",
            "coda_blocks_0.qkv_proj.kernel",
            "input_injector.proj.kernel",
        }
        assert np.array_equal(flax_rt["input_injector.proj.kernel"], inj_kernel)

    def test_local_shard_batch_iterator_and_data_dir_cli(self, tmp_path: Path) -> None:
        from chessfm.chess_transformer.data import encode_position_to_chesspos64, write_shard_atomic
        from chessfm.chess_transformer.jax_tpu.train_jax import LocalShardBatchIterator

        recs = np.concatenate(
            [
                encode_position_to_chesspos64(
                    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4", cp_eval=30
                ),
                encode_position_to_chesspos64(
                    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                    "e7e5",
                    cp_eval=25,
                ),
            ]
        )
        write_shard_atomic(recs, tmp_path / "shard_000.bin")
        write_shard_atomic(recs, tmp_path / "shard_001.bin")

        it = LocalShardBatchIterator(tmp_path, seed=123, start_step=0)
        assert it.total_records == 4
        assert it.disk_bytes_written == 0
        batches = list(it.iter_batches(batch_size=3, num_steps=2))
        assert len(batches) == 2
        assert batches[0].shape == (3,)

        args = parse_args(
            [
                "--preset",
                "loop_50m",
                "--looped",
                "--data-dir",
                str(tmp_path),
                "--steps",
                "500",
                "--save-every",
                "250",
            ]
        )
        assert args.data_dir == str(tmp_path)
        assert args.save_every == 250
        assert args.looped_mode is True

        with pytest.raises(FileNotFoundError):
            LocalShardBatchIterator(tmp_path / "missing_dir")


# ===========================================================================
# 5. Stage C Production Hardening Regressions (Fixes B1–B16)
# ===========================================================================


class TestStageCHardeningRegressions:
    def test_unflatten_flax_params_and_load_safetensors_as_flax_tree(self, tmp_path: Path) -> None:
        torch.manual_seed(17)
        cfg = get_config("loop_tiny_test")
        model = LoopChessTransformer(cfg).eval()
        pt_orig = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        flat_flax = pytorch_to_flax_state_dict(pt_orig)

        nested = unflatten_flax_params(flat_flax, wrap_params=True)
        assert set(nested.keys()) == {"params"}
        assert "embedder" in nested["params"]
        assert "prelude_blocks_0" in nested["params"]
        assert "core_blocks_0" in nested["params"]
        assert "coda_blocks_0" in nested["params"]
        assert "halting_gate" in nested["params"]

        # Already-prefixed keys must not double-wrap "params"
        prefixed = {f"params.{k}": v for k, v in flat_flax.items()}
        nested_prefixed = unflatten_flax_params(prefixed, wrap_params=True)
        assert set(nested_prefixed.keys()) == {"params"}
        assert "params" not in nested_prefixed["params"]

        out_path = tmp_path / "resume_ckpt.safetensors"
        export_flax_to_safetensors(
            nested,
            out_path,
            metadata={"preset": "loop_tiny_test", "step": "12345"},
        )
        meta = load_safetensors_metadata(out_path)
        assert meta["step"] == "12345"
        assert meta["preset"] == "loop_tiny_test"

        restored = load_safetensors_as_flax_tree(out_path, template_params=nested, as_jax=False)
        pt_back = flax_to_pytorch_state_dict(restored)
        assert set(pt_back.keys()) == set(pt_orig.keys())
        for k, arr in pt_orig.items():
            assert float(np.max(np.abs(pt_back[k] - arr))) == 0.0

        # Shape mismatch against template fails fast
        bad_template = unflatten_flax_params(flat_flax, wrap_params=True)
        bad_template["params"]["final_norm"]["scale"] = np.zeros((1,), dtype=np.float32)
        with pytest.raises(ValueError, match="Shape mismatch"):
            load_safetensors_as_flax_tree(out_path, template_params=bad_template, as_jax=False)

    @pytest.mark.parametrize(
        ("key", "shape", "expected_group", "expected_binary"),
        [
            ("halting_gate.proj.kernel", (512, 1), "adamw_nodecay", "adamw"),
            ("halting_gate.norm.scale", (512,), "adamw_nodecay", "adamw"),
            ("mor_router.kernel", (512, 1), "adamw_nodecay", "adamw"),
            ("loop_embed.embedding", (64, 512), "adamw_nodecay", "adamw"),
            ("loop_res_scales", (64, 512), "adamw_nodecay", "adamw"),
            ("embedder.proj.kernel", (112, 512), "adamw_nodecay", "adamw"),
            ("embedder.pos_emb.embedding", (64, 512), "adamw_nodecay", "adamw"),
            ("shared_smolgen_proj.kernel", (128, 4096), "adamw_nodecay", "adamw"),
            ("blocks_0.smolgen.fc1.kernel", (1024, 128), "adamw_nodecay", "adamw"),
            ("blocks_0.gab.rel_table", (8, 15, 15), "adamw_nodecay", "adamw"),
            ("heads.policy_head.weight", (64, 512, 68), "adamw_decay", "adamw"),
            ("heads.value_head.hl_gauss_proj.kernel", (256, 128), "adamw_decay", "adamw"),
            ("heads.value_head.hl_gauss_proj.bias", (128,), "adamw_nodecay", "adamw"),
            ("blocks_0.qkv_proj.kernel", (512, 1536), "muon", "muon"),
            ("core_blocks_0.ffn.w_down.kernel", (1536, 512), "muon", "muon"),
            ("input_injector.proj.kernel", (1024, 512), "muon", "muon"),
        ],
    )
    def test_gate_k4_three_group_classification(
        self,
        key: str,
        shape: tuple[int, ...],
        expected_group: str,
        expected_binary: str,
    ) -> None:
        assert classify_param_group(key, shape) == expected_group
        assert classify_param_for_optimizer(key, shape) == expected_binary

    @pytest.mark.parametrize("regime", ["none", "ouro_halt", "huginn_dory", "mor_expert_choice"])
    def test_gate_k4_classification_matches_pytorch_hybrid_optimizer(self, regime: str) -> None:
        from chessfm.chess_transformer.muon import build_hybrid_optimizer

        if regime == "none":
            model: torch.nn.Module = ChessTransformer(get_config("tiny_test"))
        else:
            model = LoopChessTransformer(replace(get_config("loop_tiny_test"), loop_regime=regime))

        opt = build_hybrid_optimizer(model)
        pt_groups: dict[int, str] = {}
        if opt.muon is not None:
            for g in opt.muon.param_groups:
                for p in g["params"]:
                    pt_groups[id(p)] = "muon"
        if opt.adamw is not None:
            for g in opt.adamw.param_groups:
                label = "adamw_decay" if float(g["weight_decay"]) > 0.0 else "adamw_nodecay"
                for p in g["params"]:
                    pt_groups[id(p)] = label

        for pt_name, param in model.named_parameters():
            flax_dict = pytorch_to_flax_state_dict({pt_name: param.detach().cpu().numpy()})
            flax_key, flax_arr = next(iter(flax_dict.items()))
            jax_group = classify_param_group(f"params.{flax_key}", tuple(flax_arr.shape))
            assert jax_group == pt_groups[id(param)], (
                f"Gate K4 mismatch on {pt_name} (flax={flax_key}, shape={flax_arr.shape}): "
                f"jax={jax_group} vs pt={pt_groups[id(param)]}"
            )

    def test_loop_embed_and_all_arch_variants_bijective_round_trip(self) -> None:
        torch.manual_seed(55)
        variants: list[tuple[type[torch.nn.Module], Any]] = [
            (
                LoopChessTransformer,
                replace(get_config("loop_tiny_test"), loop_regime="uploop_loopres"),
            ),
            (
                LoopChessTransformer,
                replace(
                    get_config("loop_tiny_test"),
                    loop_regime="huginn_dory",
                    injection_type="ortho_inj",
                ),
            ),
            (
                LoopChessTransformer,
                replace(
                    get_config("loop_tiny_test"),
                    loop_regime="huginn_dory",
                    injection_type="dory_ngpt",
                ),
            ),
            (
                ChessTransformer,
                replace(
                    get_config("tiny_test"),
                    bias_type="smolgen_gab",
                    policy_head_type="lc0_attn",
                ),
            ),
            (ChessTransformer, replace(get_config("tiny_test"), bias_type="bias64")),
        ]
        for model_cls, cfg in variants:
            model = model_cls(cfg).eval()
            pt_orig = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
            flax_state = pytorch_to_flax_state_dict(pt_orig)
            if cfg.loop_regime == "uploop_loopres":
                assert "loop_embed.embedding" in flax_state
                assert "loop_embed.kernel" not in flax_state
                assert flax_state["loop_embed.embedding"].shape == (cfg.max_loops, cfg.d_model)
            pt_back = flax_to_pytorch_state_dict(flax_state)
            assert set(pt_back.keys()) == set(pt_orig.keys())
            for k, orig_arr in pt_orig.items():
                assert np.array_equal(pt_back[k], orig_arr), f"Mismatch on {k}"

    def test_pure_numpy_unpack_and_hl_gauss_bit_exact_with_pytorch(self) -> None:
        from chessfm.chess_transformer.board_encoding import unpack_chesspos64_to_planes
        from chessfm.chess_transformer.data import encode_position_to_chesspos64
        from chessfm.chess_transformer.heads import cp_to_win_prob_01, hl_gauss_targets

        recs = np.concatenate(
            [
                encode_position_to_chesspos64(
                    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                    "e2e4",
                    cp_eval=35,
                    repetition=0,
                ),
                encode_position_to_chesspos64(
                    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
                    "e7e5",
                    cp_eval=-120,
                    repetition=1,
                ),
                encode_position_to_chesspos64(
                    "r3k2r/pppq1ppp/2npbn2/4p3/4P3/2NPBN2/PPPQ1PPP/R3K2R w Kq - 120 25",
                    "e1g1",
                    cp_eval=32000,
                    repetition=2,
                ),
                encode_position_to_chesspos64(
                    "8/8/8/8/8/6k1/4q3/6K1 w - - 50 80",
                    "g1h1",
                    cp_eval=-32000,
                    repetition=0,
                ),
            ]
        )
        packed = pack_records_for_device(recs)
        np_planes = unpack_chesspos64_numpy(
            packed["board_nibbles"],
            packed["meta_flags"],
            packed["ep_square"],
            packed["rule50"],
        )
        pt_planes = unpack_chesspos64_to_planes(
            torch.from_numpy(packed["board_nibbles"]),
            torch.from_numpy(packed["meta_flags"]),
            torch.from_numpy(packed["ep_square"]),
            torch.from_numpy(packed["rule50"]),
        ).numpy()
        assert np_planes.shape == (4, 64, 112)
        assert float(np.max(np.abs(np_planes - pt_planes))) == 0.0

        wp_np = cp_to_win_prob_01_np(packed["cp_eval"])
        wp_pt = cp_to_win_prob_01(torch.from_numpy(packed["cp_eval"].astype(np.float32))).numpy()
        assert float(np.max(np.abs(wp_np - wp_pt))) < 1e-6

        hl_np = hl_gauss_targets_np(wp_np, num_bins=128, sigma=0.75 / 128)
        hl_pt = hl_gauss_targets(torch.from_numpy(wp_pt), num_bins=128, sigma=0.75 / 128).numpy()
        assert float(np.max(np.abs(hl_np - hl_pt))) < 1e-6

    def test_local_shard_batch_iterator_train_val_split_and_non_overlap(
        self, tmp_path: Path
    ) -> None:
        from chessfm.chess_transformer.data import encode_position_to_chesspos64, write_shard_atomic
        from chessfm.chess_transformer.jax_tpu.train_jax import LocalShardBatchIterator

        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        for idx, cp_val in enumerate((10, 20, 999)):
            recs = np.concatenate(
                [encode_position_to_chesspos64(fen, "e2e4", cp_eval=cp_val) for _ in range(8)]
            )
            write_shard_atomic(recs, tmp_path / f"shard_{idx:03d}.bin")

        it = LocalShardBatchIterator(tmp_path, seed=7, val_shards=1, block_records=4)
        assert len(it.train_shard_paths) == 2
        assert len(it.val_shard_paths) == 1
        assert it.val_shard_paths[0].name == "shard_002.bin"
        assert set(it.train_shard_paths).isdisjoint(set(it.val_shard_paths))
        assert it.total_records == 16
        assert it.val_total_records == 8

        train_cps = set()
        for batch in it.iter_batches(batch_size=4, num_steps=10, refresh_every=2):
            train_cps.update(int(c) for c in batch["cp_eval"].tolist())
        assert train_cps <= {10, 20}
        assert 999 not in train_cps

        val_batches = list(it.iter_val_batches(batch_size=4, max_batches=10))
        assert len(val_batches) == 2
        val_cps = {int(c) for b in val_batches for c in b["cp_eval"].tolist()}
        assert val_cps == {999}

        # Explicit val_dir overrides trailing-shard split
        val_dir = tmp_path / "dedicated_val"
        val_dir.mkdir()
        val_recs = np.concatenate(
            [encode_position_to_chesspos64(fen, "e2e4", cp_eval=-777) for _ in range(6)]
        )
        write_shard_atomic(val_recs, val_dir / "val_shard.bin")
        it2 = LocalShardBatchIterator(tmp_path, seed=7, val_shards=1, val_dir=val_dir)
        assert len(it2.train_shard_paths) == 3
        assert len(it2.val_shard_paths) == 1
        assert it2.val_total_records == 6

    def test_kaggle_runner_extended_cli_and_single_process_export(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import importlib.util

        script_path = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_tpu_train.py"
        spec = importlib.util.spec_from_file_location("kaggle_tpu_train_ext", script_path)
        assert spec is not None and spec.loader is not None
        k_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(k_mod)

        assert k_mod.SESSION_BUDGET_HOURS == pytest.approx(8.2)

        argv = [
            "--preset",
            "loop_50m",
            "--data-dir",
            "/kaggle/input/chessfm-chesspos64-156m",
            "--val-dir",
            "/kaggle/input/val/val_shard.bin",
            "--val-shards",
            "1",
            "--steps",
            "488000",
            "--batch-size",
            "2048",
            "--warmup-steps",
            "1000",
            "--cooldown-steps",
            "48000",
            "--lr-muon",
            "0.02",
            "--lr-adamw",
            "0.0003",
            "--log-every",
            "100",
            "--eval-every",
            "2000",
            "--loop-regime",
            "ouro_halt",
            "--session-budget-hours",
            "8.2",
            "--export-safetensors",
            "--export-ref-logits",
            "/kaggle/working/checkpoints/ref_logits.json",
            "--dry-run",
        ]
        k_mod.main(argv)
        out = capsys.readouterr().out
        cmd_lines = [line for line in out.splitlines() if line.startswith(">>> ")]
        # Single-process export: exactly ONE train_jax invocation!
        assert len(cmd_lines) == 1
        cmd_tokens = cmd_lines[0][4:].split()
        parsed_jax = parse_args(cmd_tokens[3:])
        assert parsed_jax.preset == "loop_50m"
        assert parsed_jax.looped_mode is True
        assert parsed_jax.loop_regime == "ouro_halt"
        assert parsed_jax.warmup_steps == 1000
        assert parsed_jax.cooldown_steps == 48000
        assert parsed_jax.lr_muon == pytest.approx(0.02)
        assert parsed_jax.lr_adamw == pytest.approx(0.0003)
        assert parsed_jax.log_every == 100
        assert parsed_jax.eval_every == 2000
        assert parsed_jax.val_shards == 1
        assert parsed_jax.val_dir == "/kaggle/input/val/val_shard.bin"
        assert parsed_jax.session_budget_hours == pytest.approx(8.2)
        assert parsed_jax.export_safetensors == "/kaggle/working/checkpoints/loop_50m.safetensors"
        assert parsed_jax.export_ref_logits == "/kaggle/working/checkpoints/ref_logits.json"

    def test_notebook_and_kernel_metadata_production_guards(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        nb = json.loads(
            (repo_root / "notebooks" / "kaggle_tpu_v5e8_chessfm_v2.ipynb").read_text(
                encoding="utf-8"
            )
        )
        assert nb["nbformat"] == 4
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) == 5

        cell1, cell2, cell3, cell4, cell5 = code_cells
        assert "SESSION_BUDGET_HOURS = 8.2" in cell1
        assert "SMOKE_TEST = False" in cell1
        assert "25_000" in cell1 and "48_000" in cell1

        # Fix B1 & B3: pin jax constraints BEFORE pip install, and NEVER import jax in Jupyter kernel
        assert "/tmp/jax-constraints.txt" in cell2
        assert "git" in cell2 and "rev-parse" in cell2
        assert "subprocess.run([sys.executable" in cell2
        assert "jax.devices('tpu')" in cell2
        assert "\nimport jax\n" not in cell2

        # Fix B6 & B12: auto-discovery of shards and prior session checkpoints
        assert "latest.safetensors" in cell3
        assert "latest_opt_state.msgpack" in cell3

        # Cell 4: passes extended flags and supports SMOKE_TEST resume check
        assert "--cooldown-steps" in cell4
        assert "--export-ref-logits" in cell4
        assert "if SMOKE_TEST:" in cell4

        # Cell 5: verifies required artifacts and < 2.0 GB working disk budget
        assert "latest_opt_state.msgpack" in cell5
        assert "train_state.json" in cell5
        assert "total_gb < 2.0" in cell5

        meta_example = json.loads(
            (repo_root / "notebooks" / "kernel-metadata.example.json").read_text(encoding="utf-8")
        )
        assert meta_example["machine_shape"] == "TpuV5E8"
        assert meta_example["enable_tpu"] is True
        assert meta_example["enable_gpu"] is False
        assert meta_example["is_private"] is True
        assert meta_example["enable_internet"] is True

    def test_gate_k4_zero_mismatches_across_all_7_configs_including_uploop_loopres(self) -> None:
        """Gate K4 3-group classification must have 0 mismatches across all 7 configs."""
        from chessfm.chess_transformer.muon import build_hybrid_optimizer

        variants: list[tuple[str, dict[str, Any], bool]] = [
            ("tiny_test", {}, False),
            ("loop_tiny_test", {"loop_regime": "ouro_halt"}, True),
            (
                "loop_tiny_test",
                {"loop_regime": "huginn_dory", "injection_type": "concat"},
                True,
            ),
            (
                "loop_tiny_test",
                {"loop_regime": "huginn_dory", "injection_type": "ortho_inj"},
                True,
            ),
            (
                "loop_tiny_test",
                {"loop_regime": "huginn_dory", "injection_type": "dory_ngpt"},
                True,
            ),
            ("loop_tiny_test", {"loop_regime": "mor_expert_choice"}, True),
            ("loop_tiny_test", {"loop_regime": "uploop_loopres"}, True),
        ]

        for preset, overrides, is_looped in variants:
            cfg = get_config(preset, **overrides)
            model = LoopChessTransformer(cfg) if is_looped else ChessTransformer(cfg)
            opt = build_hybrid_optimizer(model)

            pt_group_by_id: dict[int, str] = {}
            if opt.muon is not None:
                for grp in opt.muon.param_groups:
                    for p in grp["params"]:
                        pt_group_by_id[id(p)] = "muon"
            if opt.adamw is not None:
                for grp in opt.adamw.param_groups:
                    glabel = "adamw_decay" if grp.get("weight_decay", 0.0) > 0 else "adamw_nodecay"
                    for p in grp["params"]:
                        pt_group_by_id[id(p)] = glabel

            pt_state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
            flax_state = pytorch_to_flax_state_dict(pt_state)
            flax_by_pt_name = {
                pt_k: (fk, arr.shape)
                for fk, arr in flax_state.items()
                for pt_k in flax_to_pytorch_state_dict({fk: arr})
            }

            mismatches: list[str] = []
            for pt_name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                pt_grp = pt_group_by_id[id(param)]
                flax_key, flax_shape = flax_by_pt_name[pt_name]
                jax_grp = classify_param_group(f"params.{flax_key}", flax_shape)
                if pt_grp != jax_grp:
                    mismatches.append(f"{pt_name} ({flax_key}): PT={pt_grp} != JAX={jax_grp}")

            assert not mismatches, f"Gate K4 mismatches on {preset}/{overrides}: {mismatches}"

            if overrides.get("loop_regime") == "uploop_loopres":
                named = dict(model.named_parameters())
                assert pt_group_by_id[id(named["loop_embed.weight"])] == "adamw_nodecay"
                assert pt_group_by_id[id(named["loop_res_scales"])] == "adamw_nodecay"

    def test_moonlight_muon_masked_node_and_tpu_static_invariants(self) -> None:
        """Verify _scale_by_moonlight_muon survives 0-field MaskedNode + TPU static invariants."""
        import inspect
        from typing import NamedTuple

        class _FakeMaskedNode(NamedTuple):
            pass

        class _FakeArray:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = np.asarray(arr, dtype=np.float32)
                self.shape = self._arr.shape
                self.ndim = self._arr.ndim

            @property
            def T(self) -> _FakeArray:
                return _FakeArray(self._arr.T)

            def astype(self, _dtype: Any) -> _FakeArray:
                return _FakeArray(self._arr)

            def __add__(self, other: Any) -> _FakeArray:
                o = other._arr if isinstance(other, _FakeArray) else other
                return _FakeArray(self._arr + o)

            def __radd__(self, other: Any) -> _FakeArray:
                return self.__add__(other)

            def __mul__(self, other: Any) -> _FakeArray:
                o = other._arr if isinstance(other, _FakeArray) else other
                return _FakeArray(self._arr * o)

            def __rmul__(self, other: Any) -> _FakeArray:
                return self.__mul__(other)

            def __truediv__(self, other: Any) -> _FakeArray:
                o = other._arr if isinstance(other, _FakeArray) else other
                return _FakeArray(self._arr / o)

            def __matmul__(self, other: _FakeArray) -> _FakeArray:
                return _FakeArray(self._arr @ other._arr)

        def _tree_map(fn: Any, *trees: Any) -> Any:
            first = trees[0]
            if isinstance(first, _FakeMaskedNode):
                return first
            if isinstance(first, dict):
                return {k: _tree_map(fn, *(t[k] for t in trees)) for k in first}
            return fn(*trees)

        class _FakeTreeUtil:
            tree_map = staticmethod(_tree_map)

        class _FakeJax:
            tree_util = _FakeTreeUtil()

        class _FakeLinalg:
            @staticmethod
            def norm(x: _FakeArray) -> _FakeArray:
                return _FakeArray(np.asarray(np.linalg.norm(x._arr), dtype=np.float32))

        class _FakeJnp:
            bfloat16 = np.float32
            float32 = np.float32
            linalg = _FakeLinalg()

            @staticmethod
            def zeros_like(x: _FakeArray, dtype: Any = None) -> _FakeArray:
                del dtype
                return _FakeArray(np.zeros_like(x._arr, dtype=np.float32))

            @staticmethod
            def asarray(val: Any, dtype: Any = None) -> _FakeArray:
                del dtype
                return _FakeArray(np.asarray(val, dtype=np.float32))

        class _FakeOptax:
            @staticmethod
            def GradientTransformation(init_fn: Any, update_fn: Any) -> tuple[Any, Any]:
                return init_fn, update_fn

        init_fn, update_fn = train_jax._scale_by_moonlight_muon(
            _FakeJax(), _FakeJnp(), _FakeOptax(), momentum=0.95, nesterov=True, ns_steps=5
        )
        rng = np.random.default_rng(123)
        masked_tree = {
            "qkv_kernel": _FakeArray(rng.standard_normal((8, 12)).astype(np.float32)),
            "embedder_masked": _FakeMaskedNode(),
            "norm_masked": {"scale": _FakeMaskedNode()},
        }
        state = init_fn(masked_tree)
        new_updates, new_state = update_fn(masked_tree, state, masked_tree)
        assert isinstance(new_updates["embedder_masked"], _FakeMaskedNode)
        assert isinstance(new_state["embedder_masked"], _FakeMaskedNode)
        assert isinstance(new_updates["norm_masked"]["scale"], _FakeMaskedNode)
        assert new_updates["qkv_kernel"].shape == (8, 12)
        assert np.all(np.isfinite(new_updates["qkv_kernel"]._arr))

        # Static checks on build_jax_optimizer, shard_map steps, FlaxRMSNorm, and _export_ref_logits
        opt_src = inspect.getsource(build_jax_optimizer)
        assert "optax.contrib.muon(" not in opt_src
        assert "_scale_by_moonlight_muon(" in opt_src

        train_step_src = inspect.getsource(make_sharded_train_step)
        eval_step_src = inspect.getsource(train_jax.make_sharded_eval_step)
        assert "from_sq_np = np.asarray(MOVE_FROM_SQ" in train_step_src
        assert "from_sq_arr = jnp.asarray(from_sq_np)" in train_step_src
        assert "from_sq_np = np.asarray(MOVE_FROM_SQ" in eval_step_src
        assert "from_sq_arr = jnp.asarray(from_sq_np)" in eval_step_src

        flax_src = inspect.getsource(build_flax_chess_transformer)
        assert "(x_f32 * rms * scale.astype(jnp.float32)).astype(self.dtype)" in flax_src

        ref_src = inspect.getsource(train_jax._export_ref_logits)
        assert '"input_tensor": x_ref.tolist()' in ref_src
        assert '"rng_backend": "numpy"' in ref_src
        assert '"matmul_precision": "highest"' in ref_src
        assert 'matmul_ctx_fn("highest")' in ref_src
        assert '"num_loops"' in ref_src
        assert '"mlh"' in ref_src

    def test_export_ref_logits_enters_highest_matmul_precision(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import contextlib

        recorded_precisions: list[str] = []

        class _FakeJaxPrecision:
            @staticmethod
            def device_get(val: Any) -> Any:
                return val

            @staticmethod
            @contextlib.contextmanager
            def default_matmul_precision(prec: str):
                recorded_precisions.append(prec)
                yield

        class _FakeJnpRef:
            float32 = np.float32

            @staticmethod
            def asarray(val: Any) -> np.ndarray:
                return np.asarray(val, dtype=np.float32)

        class _FakeRefModel:
            def apply(self, params: Any, x: np.ndarray, **kwargs: Any) -> dict[str, np.ndarray]:
                del params, kwargs
                bsz = x.shape[0]
                return {
                    "policy_logits": np.zeros((bsz, 1968), dtype=np.float32),
                    "wdl_logits": np.zeros((bsz, 3), dtype=np.float32),
                    "hl_gauss_logits": np.zeros((bsz, 64), dtype=np.float32),
                    "mlh": np.zeros((bsz, 1), dtype=np.float32),
                }

        monkeypatch.setattr(
            train_jax,
            "build_flax_chess_transformer",
            lambda *a, **kw: _FakeRefModel(),
        )
        out_file = tmp_path / "ref_logits.json"
        cfg = get_config("tiny_test")
        train_jax._export_ref_logits(
            model_cfg=cfg,
            params={"params": {}},
            looped_mode=False,
            output_path=out_file,
            jax=_FakeJaxPrecision(),
            jnp=_FakeJnpRef(),
        )
        assert recorded_precisions == ["highest"]
        payload = json.loads(out_file.read_text(encoding="utf-8"))
        assert payload["matmul_precision"] == "highest"
        assert payload["seed"] == 2026
        assert payload["preset"] == "tiny_test"

    def test_prefetch_device_loader_preserves_all_batches_under_slow_consumer(self) -> None:
        import time

        raw_batches = [np.zeros((2,), dtype=train_jax.CHESSPOS64_DTYPE) for _ in range(6)]
        for i, b in enumerate(raw_batches):
            b["target_move"] = i

        loader = train_jax._PrefetchDeviceLoader(
            iter(raw_batches),
            stage_fn=lambda packed: int(packed["target_move"][0]),
            maxsize=2,
        )
        # Sleep > 0.1s before consuming so producer fills queue and reaches finally block
        time.sleep(0.25)
        seen = list(loader)
        assert seen == [0, 1, 2, 3, 4, 5]


# ===========================================================================
# 6. Phase 2: LoopChess-1M Parity, TPU OOM Hardening, Puzzle Exclusion & CLI
# ===========================================================================


class TestPhase2TPUHardeningAndLoop1M:
    def test_loop_1m_bijective_safetensors_and_gate_k4_zero_mismatches(
        self, tmp_path: Path
    ) -> None:
        from chessfm.chess_transformer.muon import build_hybrid_optimizer

        torch.manual_seed(2026)
        cfg = get_config("loop_1m")
        src_model = LoopChessTransformer(cfg).eval()
        assert src_model.parameter_count() == 928_291

        pt_orig = {k: v.detach().cpu().numpy() for k, v in src_model.state_dict().items()}
        flax_state = pytorch_to_flax_state_dict(pt_orig)
        assert "shared_smolgen_proj.kernel" not in flax_state
        assert "prelude_blocks_0.gab.rel_table" in flax_state
        assert "core_blocks_0.gab.rel_table" in flax_state
        assert "coda_blocks_0.gab.rel_table" in flax_state
        assert flax_state["heads.policy_head.q_proj.kernel"].shape == (128, 128)
        assert flax_state["heads.value_head.compress.kernel"].shape == (128, 4)
        assert flax_state["heads.value_head.w_gate.kernel"].shape == (64 * 4, 64)
        assert flax_state["heads.mlh_head.proj.kernel"].shape == (64, 1)

        out_path = tmp_path / "loop_1m.safetensors"
        export_flax_to_safetensors(flax_state, out_path, metadata={"preset": "loop_1m"})
        dst_model = LoopChessTransformer(cfg).eval()
        dst_model.load_state_dict(safetensors_load_torch(str(out_path)), strict=True)

        x = torch.randn(2, 64, 112)
        with torch.no_grad():
            o_src = src_model(x, num_loops=4)
            o_dst = dst_model(x, num_loops=4)
        for key in ("policy_logits", "wdl_logits", "hl_gauss_logits", "mlh", "halt_probs"):
            assert float(torch.max(torch.abs(o_src[key] - o_dst[key])).item()) == 0.0

        # Gate K4 zero mismatches on loop_1m
        opt = build_hybrid_optimizer(src_model)
        pt_group: dict[int, str] = {}
        if opt.muon is not None:
            for g in opt.muon.param_groups:
                for p in g["params"]:
                    pt_group[id(p)] = "muon"
        if opt.adamw is not None:
            for g in opt.adamw.param_groups:
                lbl = "adamw_decay" if float(g["weight_decay"]) > 0.0 else "adamw_nodecay"
                for p in g["params"]:
                    pt_group[id(p)] = lbl

        for pt_name, param in src_model.named_parameters():
            flax_k = next(iter(pytorch_to_flax_state_dict({pt_name: param.detach().numpy()})))
            jax_grp = classify_param_group(f"params.{flax_k}", tuple(flax_state[flax_k].shape))
            assert jax_grp == pt_group[id(param)], f"Gate K4 mismatch on {pt_name}"

    def test_puzzle_exclusion_34_byte_key_parity_and_filtering(self, tmp_path: Path) -> None:
        import chess

        from chessfm.chess_transformer.data import encode_position_to_chesspos64, write_shard_atomic
        from chessfm.chess_transformer.jax_tpu.train_jax import (
            LocalShardBatchIterator,
            board_to_chesspos64_key,
            load_puzzle_exclude_keys_from_csv,
            records_to_chesspos64_keys,
        )

        # Puzzle line: initial FEN (Black to move with EP e3) + setup move e7e5 + reply g1f3
        puzzle_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
        b0 = chess.Board(puzzle_fen)
        b1 = b0.copy()
        b1.push_uci("e7e5")
        b2 = b1.copy()
        b2.push_uci("g1f3")

        # Keep position (not in puzzle line)
        keep_fen = "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1"

        rec_p0_raw = encode_position_to_chesspos64(
            puzzle_fen,
            "e7e5",
            cp_eval=10,
            repetition=2,
            soft_top2=["d7d5"],
            soft_probs=(200, 55, 0),
        )
        rec_p0_norm = encode_position_to_chesspos64(b0.fen(), "e7e5", cp_eval=11)
        rec_p1 = encode_position_to_chesspos64(b1.fen(), "g1f3", cp_eval=20)
        rec_keep = encode_position_to_chesspos64(keep_fen, "d7d5", cp_eval=555)

        # Exact 34-byte key matches even when repetition / has_soft bits differ on shard record
        assert records_to_chesspos64_keys(rec_p0_raw)[0].tobytes() == board_to_chesspos64_key(b0)
        assert records_to_chesspos64_keys(rec_p0_norm)[0].tobytes() == board_to_chesspos64_key(
            b0, legal_ep_only=True
        )
        assert records_to_chesspos64_keys(rec_p1)[0].tobytes() == board_to_chesspos64_key(
            b1, legal_ep_only=True
        )
        assert records_to_chesspos64_keys(rec_keep)[0].tobytes() != board_to_chesspos64_key(b0)

        puzzles_csv = tmp_path / "puzzles.csv"
        puzzles_csv.write_text(
            f"PuzzleId,Rating,PGN,Solution,FEN,Moves\np001,1500,,,{puzzle_fen},e7e5 g1f3\n",
            encoding="utf-8",
        )
        exc_arr = load_puzzle_exclude_keys_from_csv(puzzles_csv)
        exc_bytes = {k.tobytes() for k in exc_arr}
        assert board_to_chesspos64_key(b0, legal_ep_only=False) in exc_bytes
        assert board_to_chesspos64_key(b0, legal_ep_only=True) in exc_bytes
        assert board_to_chesspos64_key(b1, legal_ep_only=True) in exc_bytes
        assert board_to_chesspos64_key(b2) in exc_bytes

        shard_dir = tmp_path / "shards"
        shard_dir.mkdir()
        mixed_recs = np.concatenate([rec_p0_raw, rec_p0_norm, rec_p1, rec_keep, rec_keep, rec_keep])
        write_shard_atomic(mixed_recs, shard_dir / "shard_000.bin")

        it = LocalShardBatchIterator(
            shard_dir,
            seed=7,
            block_records=6,
            ring_buffer_records=6,
            exclude_puzzles_csv=puzzles_csv,
        )
        batches = list(it.iter_batches(batch_size=4, num_steps=5))
        assert it.excluded_records_dropped >= 3
        for b in batches:
            # All sampled cp_evals MUST come strictly from rec_keep (Black-flipped -555)
            assert set(int(c) for c in b["cp_eval"].tolist()) == {-555}

        # All-excluded shard raises ValueError cleanly
        only_puz_dir = tmp_path / "only_puz"
        only_puz_dir.mkdir()
        write_shard_atomic(
            np.concatenate([rec_p0_raw, rec_p0_norm, rec_p1]), only_puz_dir / "shard_000.bin"
        )
        it_all_exc = LocalShardBatchIterator(only_puz_dir, seed=7, exclude_puzzles_csv=puzzles_csv)
        with pytest.raises(ValueError, match="All training shard records were excluded"):
            list(it_all_exc.iter_batches(batch_size=2, num_steps=1))

    def test_local_shard_batch_iterator_auto_refresh_every_cadence(self, tmp_path: Path) -> None:
        from chessfm.chess_transformer.data import encode_position_to_chesspos64, write_shard_atomic
        from chessfm.chess_transformer.jax_tpu.train_jax import LocalShardBatchIterator

        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        recs = np.concatenate([encode_position_to_chesspos64(fen, "e2e4") for _ in range(64)])
        write_shard_atomic(recs, tmp_path / "shard_000.bin")

        # block_records=32, batch_size=4 -> auto refresh_every = max(1, 32 // 4) = 8
        it = LocalShardBatchIterator(tmp_path, seed=1, block_records=32, ring_buffer_records=32)
        it._prefill_ring()
        fill_calls = 0
        orig_fill = it._fill_next_block

        def _spy_fill() -> int:
            nonlocal fill_calls
            fill_calls += 1
            return orig_fill()

        it._fill_next_block = _spy_fill  # type: ignore[method-assign]
        list(it.iter_batches(batch_size=4, num_steps=17))  # triggers at steps 8 and 16
        assert fill_calls == 2

    def test_phase2_cli_kaggle_runner_and_static_tpu_guards(self) -> None:
        import importlib.util
        import inspect

        # 1. train_jax CLI flags (--grad-accum-steps, --reset-step, --exclude-puzzles-csv, --fp32-embed-heads)
        parsed = parse_args(
            [
                "--preset",
                "loop_1m",
                "--looped",
                "--batch-size",
                "4096",
                "--grad-accum-steps",
                "4",
                "--reset-step",
                "--exclude-puzzles-csv",
                "/tmp/puzzles.csv",
                "--fp32-embed-heads",
            ]
        )
        assert parsed.preset == "loop_1m"
        assert parsed.grad_accum_steps == 4
        assert parsed.reset_step is True
        assert parsed.exclude_puzzles_csv == "/tmp/puzzles.csv"
        assert parsed.fp32_embed_and_heads is True

        with pytest.raises(ValueError, match="grad_accum_steps"):
            JAXTrainConfig(grad_accum_steps=0)

        # 2. scripts/kaggle_tpu_train.py supports loop_1m + Phase 2 flags
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_tpu_train.py"
        spec = importlib.util.spec_from_file_location("kaggle_tpu_train_p2", script_path)
        assert spec is not None and spec.loader is not None
        k_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(k_mod)

        assert "loop_1m" in k_mod.VALID_PRESETS
        est_h = k_mod.estimate_tpu_v5e8_wall_hours("loop_1m", 156_000_000)
        assert 0.1 < est_h < 2.0

        cmd = k_mod.build_jax_train_cmd(
            preset="loop_50m",
            data_dir="/kaggle/input/chessfm-chesspos64-156m",
            steps=488_000,
            batch_size=2048,
            grad_accum_steps=4,
            checkpoint_path="/kaggle/input/ckpts/prod_loop_50m/loop_50m.safetensors",
            reset_step=True,
            exclude_puzzles_csv="/tmp/puzzles.csv",
            python_bin="python3",
        )
        p_cmd = parse_args(cmd[3:])
        assert p_cmd.grad_accum_steps == 4
        assert p_cmd.reset_step is True
        assert p_cmd.exclude_puzzles_csv == "/tmp/puzzles.csv"

        # 3. Static checks confirming nn.scan + nn.remat(prevent_cse=False) + jax.lax.scan + jax.lax.map + fori_loop
        flax_src = inspect.getsource(build_flax_chess_transformer)
        assert "nn.scan(" in flax_src
        assert "nn.remat(step_fn, prevent_cse=False)" in flax_src
        assert "def setup(self)" in flax_src
        loss_src = inspect.getsource(train_jax._compute_multitask_loss_jax)
        assert "jax.lax.map(" in loss_src
        step_src = inspect.getsource(make_sharded_train_step)
        assert "jax.lax.scan(" in step_src

        # 4. _PureNumpyR2RingBuffer rejects non-empty exclude_puzzles_csv cleanly
        r2_ok = train_jax._PureNumpyR2RingBuffer(
            shard_urls=["https://example.invalid/shard_000.bin"],
            shard_sizes=[64],
            buffer_records=1,
            block_bytes=64,
            exclude_puzzles_csv=None,
        )
        assert r2_ok.buffer_records == 1
        with pytest.raises(
            ValueError,
            match="exclude_puzzles_csv is only supported for LocalShardBatchIterator",
        ):
            train_jax._PureNumpyR2RingBuffer(
                shard_urls=["https://example.invalid/shard_000.bin"],
                shard_sizes=[64],
                buffer_records=1,
                block_bytes=64,
                exclude_puzzles_csv="/tmp/puzzles.csv",
            )
        muon_src = inspect.getsource(train_jax._scale_by_moonlight_muon)
        assert "fori_loop" in muon_src

    def test_moonlight_muon_uses_fori_loop_when_lax_available(self) -> None:
        fori_calls: list[tuple[int, int]] = []

        class _Arr:
            def __init__(self, a: np.ndarray) -> None:
                self._a = np.asarray(a, dtype=np.float32)
                self.shape = self._a.shape
                self.ndim = self._a.ndim

            @property
            def T(self) -> _Arr:
                return _Arr(self._a.T)

            def astype(self, _d: Any) -> _Arr:
                return _Arr(self._a)

            def __add__(self, o: Any) -> _Arr:
                return _Arr(self._a + (o._a if isinstance(o, _Arr) else o))

            def __radd__(self, o: Any) -> _Arr:
                return self.__add__(o)

            def __mul__(self, o: Any) -> _Arr:
                return _Arr(self._a * (o._a if isinstance(o, _Arr) else o))

            def __rmul__(self, o: Any) -> _Arr:
                return self.__mul__(o)

            def __truediv__(self, o: Any) -> _Arr:
                return _Arr(self._a / (o._a if isinstance(o, _Arr) else o))

            def __matmul__(self, o: Any) -> _Arr:
                return _Arr(self._a @ o._a)

        class _Lax:
            @staticmethod
            def fori_loop(lower: int, upper: int, body_fn: Any, init_val: Any) -> Any:
                fori_calls.append((lower, upper))
                val = init_val
                for i in range(lower, upper):
                    val = body_fn(i, val)
                return val

        class _Jax:
            lax = _Lax()

            class tree_util:
                @staticmethod
                def tree_map(fn: Any, *trees: Any) -> Any:
                    if isinstance(trees[0], dict):
                        return {
                            k: _Jax.tree_util.tree_map(fn, *(t[k] for t in trees)) for k in trees[0]
                        }
                    return fn(*trees)

        class _Jnp:
            bfloat16 = np.float32
            float32 = np.float32

            class linalg:
                @staticmethod
                def norm(x: _Arr) -> _Arr:
                    return _Arr(np.asarray(np.linalg.norm(x._a), dtype=np.float32))

            @staticmethod
            def zeros_like(x: _Arr, dtype: Any = None) -> _Arr:
                del dtype
                return _Arr(np.zeros_like(x._a, dtype=np.float32))

            @staticmethod
            def asarray(val: Any, dtype: Any = None) -> _Arr:
                del dtype
                return _Arr(np.asarray(val, dtype=np.float32))

        class _Optax:
            @staticmethod
            def GradientTransformation(init_fn: Any, update_fn: Any) -> tuple[Any, Any]:
                return init_fn, update_fn

        init_fn, update_fn = train_jax._scale_by_moonlight_muon(
            _Jax(), _Jnp(), _Optax(), ns_steps=5
        )
        g = {"w": _Arr(np.random.default_rng(0).standard_normal((8, 12)).astype(np.float32))}
        st = init_fn(g)
        upd, _ = update_fn(g, st, g)
        assert fori_calls == [(0, 5)]
        assert np.all(np.isfinite(upd["w"]._a))

    def test_numpy_param_indexed_by_jax_tracer_regression(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression test for train_jax.py TracerArrayConversionError inside nn.scan.

        When Flax params come from ``unflatten_flax_params(pytorch_to_flax_state_dict(...))``,
        every leaf is a raw ``np.ndarray`` and ``nn.scan(..., variable_broadcast='params')``
        broadcasts those raw NumPy leaves into the traced scan body. Indexing a raw
        ``np.ndarray`` with a JAX tracer raises ``TracerArrayConversionError`` via
        ``__array__()``. Wrapping ``self.param(...)`` / ``loop_res_scales`` in
        ``jnp.asarray(...)`` dispatches indexing to JAX instead of NumPy.
        """

        def _unwrap(obj: Any) -> Any:
            if isinstance(obj, _FakeTracer):
                return obj._arr
            if isinstance(obj, tuple):
                return tuple(_unwrap(v) for v in obj)
            return obj

        class _AtHelper:
            def __init__(self, parent: _FakeTracer, idx: Any) -> None:
                self._parent = parent
                self._idx = idx

            def add(self, val: Any) -> _FakeTracer:
                out = self._parent._arr.copy()
                out[_unwrap(self._idx)] += _unwrap(val)
                return _FakeTracer(out)

            def set(self, val: Any) -> _FakeTracer:
                out = self._parent._arr.copy()
                out[_unwrap(self._idx)] = _unwrap(val)
                return _FakeTracer(out)

        class _AtIndex:
            def __init__(self, parent: _FakeTracer) -> None:
                self._parent = parent

            def __getitem__(self, idx: Any) -> _AtHelper:
                return _AtHelper(self._parent, idx)

        class _FakeTracer:
            def __init__(self, arr: Any, dtype: Any = None) -> None:
                self._arr = np.asarray(arr, dtype=dtype)

            def __array__(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("TracerArrayConversionError: __array__ called on traced array")

            @property
            def shape(self) -> tuple[int, ...]:
                return self._arr.shape

            @property
            def dtype(self) -> Any:
                return self._arr.dtype

            @property
            def ndim(self) -> int:
                return self._arr.ndim

            @property
            def at(self) -> _AtIndex:
                return _AtIndex(self)

            def astype(self, dtype: Any) -> _FakeTracer:
                return _FakeTracer(self._arr.astype(dtype))

            def reshape(self, shape: Any) -> _FakeTracer:
                return _FakeTracer(self._arr.reshape(shape))

            def squeeze(self, axis: Any = None) -> _FakeTracer:
                return _FakeTracer(np.squeeze(self._arr, axis=axis))

            def __getitem__(self, idx: Any) -> _FakeTracer:
                return _FakeTracer(self._arr[_unwrap(idx)])

            def __add__(self, other: Any) -> _FakeTracer:
                return _FakeTracer(self._arr + _unwrap(other))

            def __radd__(self, other: Any) -> _FakeTracer:
                return _FakeTracer(_unwrap(other) + self._arr)

            def __sub__(self, other: Any) -> _FakeTracer:
                return _FakeTracer(self._arr - _unwrap(other))

            def __rsub__(self, other: Any) -> _FakeTracer:
                return _FakeTracer(_unwrap(other) - self._arr)

            def __mul__(self, other: Any) -> _FakeTracer:
                return _FakeTracer(self._arr * _unwrap(other))

            def __rmul__(self, other: Any) -> _FakeTracer:
                return _FakeTracer(_unwrap(other) * self._arr)

            def __truediv__(self, other: Any) -> _FakeTracer:
                return _FakeTracer(self._arr / _unwrap(other))

            def __ge__(self, other: Any) -> _FakeTracer:
                return _FakeTracer(self._arr >= _unwrap(other))

        # Negative control: raw np.ndarray indexed by _FakeTracer MUST trigger the exact error
        raw_rel_table = np.zeros((4, 15, 15), dtype=np.float32)
        traced_dr = _FakeTracer(np.zeros((64, 64), dtype=np.int32))
        traced_df = _FakeTracer(np.zeros((64, 64), dtype=np.int32))
        with pytest.raises(RuntimeError, match="TracerArrayConversionError"):
            _ = raw_rel_table[:, traced_dr, traced_df]

        raw_scales = np.ones((8, 16), dtype=np.float32)
        traced_step = _FakeTracer(np.asarray(2, dtype=np.int32))
        with pytest.raises(RuntimeError, match="TracerArrayConversionError"):
            _ = raw_scales[traced_step]

        # Build a lightweight fake JAX/Flax stack where nn.Module.param returns raw np.ndarray
        param_calls: list[str] = []
        initializing_flag = [False]

        class _FakeJnp:
            bfloat16 = np.float32
            float32 = np.float32
            int32 = np.int32

            @staticmethod
            def asarray(val: Any, dtype: Any = None) -> _FakeTracer:
                return _FakeTracer(_unwrap(val), dtype=dtype)

            @staticmethod
            def arange(*args: Any, dtype: Any = None) -> _FakeTracer:
                return _FakeTracer(np.arange(*args, dtype=dtype))

            @staticmethod
            def zeros(shape: Any, dtype: Any = None) -> _FakeTracer:
                return _FakeTracer(np.zeros(shape, dtype=dtype))

            @staticmethod
            def ones(shape: Any, dtype: Any = None) -> _FakeTracer:
                return _FakeTracer(np.ones(shape, dtype=dtype))

            @staticmethod
            def zeros_like(x: Any) -> _FakeTracer:
                return _FakeTracer(np.zeros_like(_unwrap(x)))

            @staticmethod
            def full(shape: Any, fill_value: Any, dtype: Any = None) -> _FakeTracer:
                return _FakeTracer(np.full(shape, fill_value, dtype=dtype))

            @staticmethod
            def mean(x: Any, axis: Any = None, keepdims: bool = False) -> _FakeTracer:
                return _FakeTracer(np.mean(_unwrap(x), axis=axis, keepdims=keepdims))

            @staticmethod
            def square(x: Any) -> _FakeTracer:
                return _FakeTracer(np.square(_unwrap(x)))

            @staticmethod
            def max(x: Any, axis: Any = None) -> _FakeTracer:
                return _FakeTracer(np.max(_unwrap(x), axis=axis))

            @staticmethod
            def maximum(a: Any, b: Any) -> _FakeTracer:
                return _FakeTracer(np.maximum(_unwrap(a), _unwrap(b)))

            @staticmethod
            def minimum(a: Any, b: Any) -> _FakeTracer:
                return _FakeTracer(np.minimum(_unwrap(a), _unwrap(b)))

            @staticmethod
            def swapaxes(x: Any, a: int, b: int) -> _FakeTracer:
                return _FakeTracer(np.swapaxes(_unwrap(x), a, b))

            @staticmethod
            def transpose(x: Any, axes: Any) -> _FakeTracer:
                return _FakeTracer(np.transpose(_unwrap(x), axes))

            @staticmethod
            def einsum(eq: str, *ops: Any) -> _FakeTracer:
                return _FakeTracer(np.einsum(eq, *(_unwrap(o) for o in ops)))

            @staticmethod
            def matmul(a: Any, b: Any) -> _FakeTracer:
                return _FakeTracer(np.matmul(_unwrap(a), _unwrap(b)))

            @staticmethod
            def where(cond: Any, a: Any, b: Any) -> _FakeTracer:
                return _FakeTracer(np.where(_unwrap(cond), _unwrap(a), _unwrap(b)))

            @staticmethod
            def stack(xs: Any, axis: int = 0) -> _FakeTracer:
                return _FakeTracer(np.stack([_unwrap(x) for x in xs], axis=axis))

            @staticmethod
            def concatenate(xs: Any, axis: int = -1) -> _FakeTracer:
                return _FakeTracer(np.concatenate([_unwrap(x) for x in xs], axis=axis))

        class _FakeLax:
            @staticmethod
            def rsqrt(x: Any) -> _FakeTracer:
                return _FakeTracer(1.0 / np.sqrt(_unwrap(x)))

            @staticmethod
            def stop_gradient(x: Any) -> Any:
                return x

            @staticmethod
            def top_k(x: Any, k: int) -> tuple[_FakeTracer, _FakeTracer]:
                arr = _unwrap(x)
                idx = np.argsort(-arr, axis=-1)[..., :k].astype(np.int32)
                vals = np.take_along_axis(arr, idx, axis=-1)
                return _FakeTracer(vals), _FakeTracer(idx)

        class _FakeJaxNn:
            @staticmethod
            def softmax(x: Any, axis: int = -1) -> _FakeTracer:
                arr = _unwrap(x).astype(np.float32)
                shifted = arr - np.max(arr, axis=axis, keepdims=True)
                exp_v = np.exp(shifted)
                return _FakeTracer(exp_v / np.sum(exp_v, axis=axis, keepdims=True))

            @staticmethod
            def sigmoid(x: Any) -> _FakeTracer:
                arr = _unwrap(x).astype(np.float32)
                return _FakeTracer(1.0 / (1.0 + np.exp(-arr)))

        class _FakeJax:
            lax = _FakeLax()
            nn = _FakeJaxNn()

        def _stack_tree(items: list[Any]) -> Any:
            first = items[0]
            if isinstance(first, _FakeTracer):
                return _FakeTracer(np.stack([x._arr for x in items], axis=0))
            if isinstance(first, tuple):
                return tuple(_stack_tree([it[i] for it in items]) for i in range(len(first)))
            if isinstance(first, dict):
                return {k: _stack_tree([it[k] for it in items]) for k in first}
            return items

        class _FakeModule:
            def __init__(self, *args: Any, name: str | None = None, **kwargs: Any) -> None:
                self.name = name
                fields: list[str] = []
                for cls in reversed(type(self).__mro__):
                    if cls in (object, _FakeModule):
                        continue
                    for fname in getattr(cls, "__annotations__", {}):
                        if fname not in fields:
                            fields.append(fname)
                for fname, val in zip(fields, args, strict=False):
                    setattr(self, fname, val)
                for fname in fields[len(args) :]:
                    if fname in kwargs:
                        setattr(self, fname, kwargs.pop(fname))
                    elif hasattr(type(self), fname):
                        setattr(self, fname, getattr(type(self), fname))
                for k, v in kwargs.items():
                    setattr(self, k, v)
                if hasattr(self, "setup") and callable(self.setup):
                    self.setup()

            def is_initializing(self) -> bool:
                return initializing_flag[0]

            def param(
                self,
                name: str,
                init_fn: Any,
                shape: tuple[int, ...],
                dtype: Any = np.float32,
            ) -> np.ndarray:
                del init_fn
                param_calls.append(name)
                # Intentionally return a raw np.ndarray (NOT _FakeTracer), matching
                # unflatten_flax_params(pytorch_to_flax_state_dict(...)) in nn.scan.
                return np.full(shape, 0.05, dtype=dtype)

        class _FakeDense:
            def __init__(self, features: int, use_bias: bool = True, **kwargs: Any) -> None:
                self.features = features
                self.use_bias = use_bias
                self.dtype = kwargs.get("dtype", np.float32)

            def __call__(self, x: Any) -> _FakeTracer:
                arr = _unwrap(x).astype(np.float32)
                w = np.full((arr.shape[-1], self.features), 0.01, dtype=np.float32)
                out = arr @ w
                if self.use_bias:
                    out = out + 0.001
                return _FakeTracer(out.astype(self.dtype))

        class _FakeEmbed:
            def __init__(self, num_embeddings: int, features: int, **kwargs: Any) -> None:
                self.table = np.full((num_embeddings, features), 0.02, dtype=np.float32)
                self.dtype = kwargs.get("dtype", np.float32)

            def __call__(self, idx: Any) -> _FakeTracer:
                return _FakeTracer(self.table[_unwrap(idx)].astype(self.dtype))

        class _FakeInitializers:
            ones = staticmethod(lambda *a, **kw: None)
            zeros = staticmethod(lambda *a, **kw: None)
            normal = staticmethod(lambda stddev=0.02: lambda *a, **kw: None)
            lecun_normal = staticmethod(lambda: lambda *a, **kw: None)

        class _FakeNn:
            Module = _FakeModule
            Dense = _FakeDense
            Embed = _FakeEmbed
            initializers = _FakeInitializers()

            @staticmethod
            def compact(fn: Any) -> Any:
                return fn

            @staticmethod
            def silu(x: Any) -> _FakeTracer:
                arr = _unwrap(x).astype(np.float32)
                return _FakeTracer(arr / (1.0 + np.exp(-arr)))

            @staticmethod
            def remat(fn: Any, **kwargs: Any) -> Any:
                del kwargs
                return fn

            @staticmethod
            def scan(fn: Any, **kwargs: Any) -> Any:
                del kwargs

                def _run(mdl: Any, carry: Any, xs: Any) -> tuple[Any, Any]:
                    xs_arr = _unwrap(xs)
                    outs: list[Any] = []
                    for i in range(xs_arr.shape[0]):
                        carry, y = fn(mdl, carry, _FakeTracer(np.asarray(xs_arr[i])))
                        outs.append(y)
                    return carry, _stack_tree(outs)

                return _run

        monkeypatch.setattr(
            train_jax,
            "_require_jax_stack",
            lambda: (_FakeJax(), _FakeJnp(), _FakeNn(), None),
        )

        x_traced = _FakeTracer(np.zeros((2, 64, 112), dtype=np.float32))

        # 1. Exact failing site: FlaxGeometricAttentionBias (bias_type='gab') inside nn.scan
        cfg_gab = replace(
            get_config("loop_tiny_test"),
            bias_type="gab",
            loop_regime="ouro_halt",
            policy_head_type="lc0_attn",
            default_loops=2,
        )
        mdl_gab = build_flax_chess_transformer(
            cfg_gab, looped_mode=True, compute_dtype=np.float32, use_remat=True
        )
        out_gab = mdl_gab(x_traced, return_all_loops=False, train=False)
        assert "rel_table" in param_calls
        assert out_gab["policy_logits"].shape == (2, cfg_gab.num_policy_moves)
        assert np.all(np.isfinite(out_gab["policy_logits"]._arr))

        # 2. Companion latent site: FlaxStaticBias64 (bias_type='bias64') with active_indices
        cfg_b64 = replace(
            get_config("loop_tiny_test"),
            bias_type="bias64",
            loop_regime="mor_expert_choice",
            mor_schedule=(64, 16),
            default_loops=2,
        )
        mdl_b64 = build_flax_chess_transformer(
            cfg_b64, looped_mode=True, compute_dtype=np.float32, use_remat=False
        )
        out_b64 = mdl_b64(x_traced, return_all_loops=False, train=False)
        assert "bias" in param_calls
        assert out_b64["policy_logits"].shape == (2, cfg_b64.num_policy_moves)
        assert np.all(np.isfinite(out_b64["policy_logits"]._arr))

        # 3. Companion latent site: uploop_loopres (loop_res_scales) in nn.scan & eager init
        cfg_up = replace(
            get_config("loop_tiny_test"),
            bias_type="gab",
            loop_regime="uploop_loopres",
            default_loops=2,
            max_loops=4,
        )
        mdl_up = build_flax_chess_transformer(
            cfg_up, looped_mode=True, compute_dtype=np.float32, use_remat=True
        )
        out_up_scan = mdl_up(x_traced, return_all_loops=False, train=False)
        assert "loop_res_scales" in param_calls
        assert out_up_scan["policy_logits"].shape == (2, cfg_up.num_policy_moves)
        assert np.all(np.isfinite(out_up_scan["policy_logits"]._arr))

        # Also exercise eager uploop_loopres path (initializing_flag=True)
        initializing_flag[0] = True
        try:
            out_up_eager = mdl_up(x_traced, return_all_loops=False, train=False)
        finally:
            initializing_flag[0] = False
        assert out_up_eager["policy_logits"].shape == (2, cfg_up.num_policy_moves)
        assert np.all(np.isfinite(out_up_eager["policy_logits"]._arr))

    @pytest.mark.skipif(
        not (HAS_JAX and HAS_FLAX and HAS_OPTAX),
        reason="Requires JAX, Flax, and Optax installed",
    )
    def test_real_jax_scan_remat_grad_accum_and_loop_1m_gate_k6(self) -> None:
        import jax
        import jax.numpy as jnp
        from jax.sharding import Mesh

        # 1. Verify nn.scan + nn.remat matches non-remat forward & gradients across regimes
        def _loss(mdl: Any, p: Any, x_in: Any) -> Any:
            out = mdl.apply(p, x_in, return_all_loops=True, train=True)
            return jnp.mean(jnp.square(out["policy_logits"]))

        for regime in ("ouro_halt", "huginn_dory", "uploop_loopres"):
            cfg = replace(get_config("loop_tiny_test"), loop_regime=regime)
            m_remat = build_flax_chess_transformer(
                cfg, looped_mode=True, compute_dtype=jnp.float32, use_remat=True
            )
            m_plain = build_flax_chess_transformer(
                cfg, looped_mode=True, compute_dtype=jnp.float32, use_remat=False
            )
            x = jnp.asarray(
                np.random.default_rng(1).standard_normal((2, 64, 112)), dtype=jnp.float32
            )
            params = m_remat.init(jax.random.PRNGKey(0), x)

            val_r, g_r = jax.value_and_grad(lambda p, _m=m_remat, _x=x: _loss(_m, p, _x))(params)
            val_p, g_p = jax.value_and_grad(lambda p, _m=m_plain, _x=x: _loss(_m, p, _x))(params)
            assert abs(float(val_r) - float(val_p)) < 1e-5
            diffs = jax.tree_util.tree_leaves(
                jax.tree_util.tree_map(lambda a, b: float(jnp.max(jnp.abs(a - b))), g_r, g_p)
            )
            assert max(diffs) < 1e-5

        # 2. Verify Gate K6 FP32 parity on loop_1m (PyTorch <-> Flax)
        torch.manual_seed(42)
        cfg_1m = get_config("loop_1m")
        pt_1m = LoopChessTransformer(cfg_1m).eval()
        flax_1m = build_flax_chess_transformer(
            cfg_1m, looped_mode=True, compute_dtype=jnp.float32, use_remat=False
        )
        x_np = np.random.default_rng(7).standard_normal((2, 64, 112)).astype(np.float32)
        flax_params = unflatten_flax_params(
            pytorch_to_flax_state_dict(
                {k: v.detach().numpy() for k, v in pt_1m.state_dict().items()}
            ),
            wrap_params=True,
        )
        flax_out = flax_1m.apply(
            flax_params, jnp.asarray(x_np), return_all_loops=False, train=False
        )
        with torch.no_grad():
            pt_out = pt_1m(torch.from_numpy(x_np), num_loops=cfg_1m.default_loops)
        pt_pol = pt_out["policy_logits"].numpy()
        fx_pol = np.asarray(flax_out["policy_logits"], dtype=np.float32)
        assert float(np.max(np.abs(pt_pol - fx_pol))) < 1e-3

        # 3. Verify grad_accum_steps=2 matches grad_accum_steps=1 in make_sharded_train_step
        cfg_t = get_config("loop_tiny_test")
        mdl_t = build_flax_chess_transformer(
            cfg_t, looped_mode=True, compute_dtype=jnp.float32, use_remat=True
        )
        mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("data",))
        params0 = mdl_t.init(jax.random.PRNGKey(3), jnp.zeros((1, 64, 112), dtype=jnp.float32))
        tx_cfg = JAXTrainConfig(model_preset="loop_tiny_test", total_steps=10, warmup_steps=2)
        tx = build_jax_optimizer(tx_cfg, params0)
        opt0 = tx.init(params0)
        step1 = make_sharded_train_step(
            mdl_t, tx, mesh, model_cfg=cfg_t, compute_dtype=jnp.float32, grad_accum_steps=1
        )
        step2 = make_sharded_train_step(
            mdl_t, tx, mesh, model_cfg=cfg_t, compute_dtype=jnp.float32, grad_accum_steps=2
        )
        recs = np.zeros(4, dtype=train_jax.CHESSPOS64_DTYPE)
        recs["target_move"] = np.array([1, 2, 3, 4], dtype=np.uint16)
        recs["wdl_wd"] = np.array([[30000, 20000]] * 4, dtype=np.uint16)
        recs["mlh_plies"] = np.array([20, 25, 30, 35], dtype=np.uint8)
        recs["pv_moves"] = np.full((4, 4), 65535, dtype=np.uint16)
        batch = pack_records_for_device(recs)
        p1, _, _ = step1(params0, opt0, batch)
        p2, _, _ = step2(params0, opt0, batch)
        p_diffs = jax.tree_util.tree_leaves(
            jax.tree_util.tree_map(lambda a, b: float(jnp.max(jnp.abs(a - b))), p1, p2)
        )
        assert max(p_diffs) < 1e-4
