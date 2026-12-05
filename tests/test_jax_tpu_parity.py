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
    make_sharded_train_step,
    parse_args,
    run_jax_training,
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
