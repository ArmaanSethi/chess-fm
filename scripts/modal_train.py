#!/usr/bin/env python3
"""Modal runner for ChessFM GPU training, open-weight distillation, and evaluation.

Supports both the verified TRL 0.16 container (``v0`` / ``v1``) and a modern
``transformers>=5.2`` / ``trl>=1.18`` container (``v1.5``, ``v2``/``coach``,
``student``, ``student-e2b``), plus a vLLM container for zero-API open-weight
coaching distillation (``distill-teacher``).

Model tracks:
    - ``v0``: ``Qwen/Qwen2.5-3B-Instruct`` (3B control baseline)
    - ``v1``: ``Qwen/Qwen3-4B`` (4B reasoning backbone, fast TRL/vLLM GRPO)
    - ``v1.5``: ``Qwen/Qwen3.5-4B`` (4B hybrid Gated DeltaNet reasoning backbone)
    - ``v2`` / ``coach``: ``unsloth/gemma-4-E4B-it`` (or ``google/gemma-4-E4B-it``;
      all Gemma 4 checkpoints are Apache-2.0 and ungated)
    - ``student``: ``Qwen/Qwen3.5-0.8B`` (browser WebGPU distilled coach target)
    - ``student-e2b``: ``google/gemma-4-E2B-it`` (local/Ollama distilled coach target)
    - ``teacher``: ``google/gemma-4-26B-A4B-it`` (open-weight MoE distillation writer)
    - ``teacher-qwen``: ``Qwen/Qwen3.6-35B-A3B`` (alternative MoE distillation writer)

Usage:
    # One-time setup:
    pip install modal && modal setup

    # Run SFT (merged) -> GRPO Stage 0 -> Stockfish Eval end-to-end:
    modal run scripts/modal_train.py --task smoke-pipeline --track v1 --include-ascii

    # Individual stages (select model via --track or explicit --model):
    modal run scripts/modal_train.py --task sft --track v1 --epochs 3 --include-ascii
    modal run scripts/modal_train.py --task sft --track v1.5 --epochs 3 --include-ascii
    modal run scripts/modal_train.py --task grpo --track v1 --stage 0 --steps 500 --include-ascii
    modal run scripts/modal_train.py --task eval --model /vol/checkpoints/grpo_stage0/stage0_final --games 50
    modal run scripts/modal_train.py --task distill-teacher --track teacher --limit 1000
    modal run scripts/modal_train.py --task coach-eval
    modal run scripts/modal_train.py --task export-gguf --model /vol/checkpoints/sft_smoke/final_merged

    # Download checkpoints, datasets, and eval reports locally:
    modal volume get chessfm-artifacts results ./results
    modal volume get chessfm-artifacts checkpoints ./checkpoints
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "chessfm-trainer"
VOLUME_NAME = "chessfm-artifacts"
REMOTE_REPO = "/root/chess-fm"
VOL_MOUNT = "/vol"

REPO_ROOT = Path(__file__).resolve().parents[1]

# Supported model tracks.
DEFAULT_V0_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_V1_MODEL = "Qwen/Qwen3-4B"
DEFAULT_V1_5_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_V2_MODEL = "unsloth/gemma-4-E4B-it"
OFFICIAL_V2_MODEL = "google/gemma-4-E4B-it"
DEFAULT_STUDENT_MODEL = "Qwen/Qwen3.5-0.8B"
FALLBACK_STUDENT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_LOCAL_STUDENT_MODEL = "google/gemma-4-E2B-it"
DEFAULT_TEACHER_MODEL = "google/gemma-4-26B-A4B-it"
ALT_TEACHER_MODEL = "Qwen/Qwen3.6-35B-A3B"

TRACK_MODELS: dict[str, str] = {
    "v0": DEFAULT_V0_MODEL,
    "v1": DEFAULT_V1_MODEL,
    "v1.5": DEFAULT_V1_5_MODEL,
    "v2": DEFAULT_V2_MODEL,
    "coach": DEFAULT_V2_MODEL,
    "student": DEFAULT_STUDENT_MODEL,
    "student-qwen3": FALLBACK_STUDENT_MODEL,
    "student-e2b": DEFAULT_LOCAL_STUDENT_MODEL,
    "teacher": DEFAULT_TEACHER_MODEL,
    "teacher-qwen": ALT_TEACHER_MODEL,
}

VALID_TASKS = (
    "smoke-pipeline",
    "sft",
    "sft-student",
    "grpo",
    "grpo-batch",
    "eval",
    "static-eval",
    "pass-at-k",
    "coach-eval",
    "coach-benchmark",
    "coach-benchmark-batch",
    "distill-teacher",
    "p4a-vllm-batch",
    "export-gguf",
    "export-onnx",
    "interp-suite",
    "upload-hf",
    "pretrain-chessformer",
    "pretrain-loopchess",
    "pretrain-batch",
    "k5-speed-probe",
    "pack-shards",
    "upload-kaggle",
    "export-chessformer-onnx",
    "v2-eval-interp",
    "v2-eval-batch",
    "pln-r8-experiment",
    "pln-r8-train",
    "pln-r8-eval",
    "loop1m-h100-train",
    "loop1m-h100-eval",
)

MODAL_FREE_TIER_MONTHLY_USD: float = 30.0
MODAL_GPU_HOURLY_USD: dict[str, float] = {
    "l4": 1.12,
    "a100": 3.13,
    "h100": 4.58,
}


def estimate_modal_free_tier_hours(
    gpu_tier: str,
    monthly_budget_usd: float = MODAL_FREE_TIER_MONTHLY_USD,
) -> float:
    """Estimate all-in GPU hours covered by Modal's ``$30/mo`` Starter credit."""
    tier = gpu_tier.strip().lower()
    if tier not in MODAL_GPU_HOURLY_USD:
        raise ValueError(
            f"Unknown Modal GPU tier {gpu_tier!r}. "
            f"Choose from: {', '.join(sorted(MODAL_GPU_HOURLY_USD))}"
        )
    if monthly_budget_usd < 0.0:
        raise ValueError(f"monthly_budget_usd must be non-negative, got {monthly_budget_usd!r}")
    return monthly_budget_usd / MODAL_GPU_HOURLY_USD[tier]


def build_pretrain_cmd(
    *,
    preset: str = "scale_50m",
    data_dir: str = f"{VOL_MOUNT}/data/chesspos64",
    output_dir: str = f"{VOL_MOUNT}/checkpoints/pretrain",
    steps: int = 1000,
    batch_size: int = 256,
    lr: float = 3e-4,
    looped: bool = False,
    speed_probe: bool = False,
    compile_model: bool = False,
    compile_mode: str = "",
    optimizer: str = "",
    lr_muon: float | None = None,
    bias_type: str = "",
    loop_regime: str = "",
    injection_type: str = "",
    num_loops: int | None = None,
    warmup_steps: int | None = None,
    cooldown_steps: int | None = None,
    val_dir: str = "",
    val_every: int | None = None,
    log_every: int | None = None,
    save_every: int | None = None,
    seed: int | None = None,
    precision: str = "",
    resume: str = "",
    report_out: str = "",
    warmup_probe_steps: int | None = None,
    export_safetensors: str = "",
    export_ref_logits: str = "",
    metrics_jsonl: str = "",
    max_wall_minutes: float | None = None,
    python_bin: str = sys.executable,
) -> list[str]:
    """Pure command builder for ChessFM v2 Option A pretraining and K5 speed probes."""
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps!r}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size!r}")
    if lr <= 0.0:
        raise ValueError(f"lr must be positive, got {lr!r}")

    cmd = [
        python_bin,
        "-m",
        "chessfm.chess_transformer.train",
        "--preset",
        preset,
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(output_dir),
        "--steps",
        str(steps),
        "--batch-size",
        str(batch_size),
        "--lr",
        str(lr),
    ]
    if looped:
        cmd.append("--looped")
    if speed_probe:
        cmd.append("--speed-probe")
    if compile_model:
        cmd.append("--compile")
    if compile_mode:
        cmd.extend(["--compile-mode", compile_mode])
    if optimizer:
        cmd.extend(["--optimizer", optimizer])
    if lr_muon is not None:
        cmd.extend(["--lr-muon", str(lr_muon)])
    if bias_type:
        cmd.extend(["--bias-type", bias_type])
    if loop_regime:
        cmd.extend(["--loop-regime", loop_regime])
    if injection_type:
        cmd.extend(["--injection-type", injection_type])
    if num_loops is not None:
        cmd.extend(["--num-loops", str(num_loops)])
    if warmup_steps is not None:
        cmd.extend(["--warmup-steps", str(warmup_steps)])
    if cooldown_steps is not None:
        cmd.extend(["--cooldown-steps", str(cooldown_steps)])
    if val_dir:
        cmd.extend(["--val-dir", str(val_dir)])
    if val_every is not None and val_every > 0:
        cmd.extend(["--val-every", str(val_every)])
    if log_every is not None and log_every > 0:
        cmd.extend(["--log-every", str(log_every)])
    if save_every is not None and save_every >= 0:
        cmd.extend(["--save-every", str(save_every)])
    if seed is not None and seed >= 0:
        cmd.extend(["--seed", str(seed)])
    if precision:
        cmd.extend(["--precision", precision])
    if resume:
        cmd.extend(["--resume", str(resume)])
    if report_out:
        cmd.extend(["--report-out", str(report_out)])
    if warmup_probe_steps is not None:
        cmd.extend(["--warmup-probe-steps", str(warmup_probe_steps)])
    if export_safetensors:
        cmd.extend(["--export-safetensors", str(export_safetensors)])
    if export_ref_logits:
        cmd.extend(["--export-ref-logits", str(export_ref_logits)])
    if metrics_jsonl:
        cmd.extend(["--metrics-jsonl", str(metrics_jsonl)])
    if max_wall_minutes is not None and max_wall_minutes > 0:
        cmd.extend(["--max-wall-minutes", str(max_wall_minutes)])
    return cmd


def build_pack_shards_cmd(
    *,
    output_dir: str = f"{VOL_MOUNT}/data/chesspos64",
    max_positions: int = 156_000_000,
    shard_size: int = 1_000_000,
    min_depth: int = 10,
    parquet_start: int = 0,
    parquet_end: int = 0,
    start_shard: int = 0,
    workers: int = 0,
    cache_dir: str = "",
    cleanup_parquet: bool = False,
    uniform_per_file: bool = False,
    val_positions: int = 0,
    val_dir: str = "",
    kaggle_dataset: str = "",
    upload_kaggle: bool = False,
    kaggle_version: bool = False,
    dry_run: bool = False,
    python_bin: str = sys.executable,
) -> list[str]:
    """Pure command builder for CPU packing of Lichess evaluations into ChessPos64 shards."""
    if max_positions <= 0:
        raise ValueError(f"max_positions must be positive, got {max_positions!r}")
    if shard_size <= 0:
        raise ValueError(f"shard_size must be positive, got {shard_size!r}")
    if upload_kaggle and not kaggle_dataset:
        raise ValueError("upload_kaggle=True requires a non-empty kaggle_dataset (<owner>/<slug>)")
    if val_positions > 0 and not val_dir:
        raise ValueError("val_positions > 0 requires a non-empty val_dir")

    cmd = [
        python_bin,
        "scripts/pack_lichess_shards.py",
        "--output-dir",
        str(output_dir),
        "--max-positions",
        str(max_positions),
        "--shard-size",
        str(shard_size),
        "--min-depth",
        str(min_depth),
        "--parquet-start",
        str(parquet_start),
    ]
    if parquet_end > 0:
        cmd.extend(["--parquet-end", str(parquet_end)])
    if start_shard > 0:
        cmd.extend(["--start-shard", str(start_shard)])
    if workers > 0:
        cmd.extend(["--workers", str(workers)])
    if cache_dir:
        cmd.extend(["--cache-dir", str(cache_dir)])
    if cleanup_parquet:
        cmd.append("--cleanup-parquet")
    if uniform_per_file:
        cmd.append("--uniform-per-file")
    if val_positions > 0:
        cmd.extend(["--val-positions", str(val_positions), "--val-dir", str(val_dir)])
    if kaggle_dataset:
        cmd.extend(["--kaggle-dataset", kaggle_dataset])
    if upload_kaggle:
        cmd.append("--upload-kaggle")
    if kaggle_version:
        cmd.append("--kaggle-version")
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def build_export_chessformer_onnx_cmd(
    *,
    checkpoint: str,
    output_dir: str,
    preset: str = "loop_50m",
    looped: bool = False,
    loop_regime: str = "",
    quant: str = "q4f16",
    verify_ort: bool = True,
    report_out: str = "",
    python_bin: str = sys.executable,
) -> list[str]:
    """Pure command builder for Stage D ChessTransformer/LoopChess ONNX WebGPU export."""
    if not checkpoint:
        raise ValueError("checkpoint path is required for ChessTransformer ONNX export")
    cmd = [
        python_bin,
        "-m",
        "chessfm.engine.export_onnx",
        "--checkpoint",
        str(checkpoint),
        "--output-dir",
        str(output_dir),
        "--preset",
        preset,
        "--quant",
        quant,
    ]
    if looped:
        cmd.append("--looped")
    if loop_regime:
        cmd.extend(["--loop-regime", loop_regime])
    if verify_ort:
        cmd.append("--verify-ort")
    if report_out:
        cmd.extend(["--report-out", str(report_out)])
    return cmd


def build_v2_eval_interp_cmd(
    *,
    checkpoint: str,
    output_dir: str,
    preset: str = "loop_50m",
    looped: bool = False,
    loop_regime: str = "",
    eval_data: str = "",
    loops: str = "1,2,4,8,16,32,64",
    run_e7: bool = True,
    run_interp: bool = True,
    run_sf_match: bool = False,
    sf_games: int = 20,
    sf_elo: int = 1500,
    device: str = "auto",
    ref_logits: str = "",
    python_bin: str = sys.executable,
) -> list[str]:
    """Pure command builder for Stage D v2 evaluation, E7 extrapolation, and looped mech-interp."""
    if not checkpoint:
        raise ValueError("checkpoint path is required for v2 eval & interp")
    cmd = [
        python_bin,
        "scripts/run_v2_eval_and_interp.py",
        "--checkpoint",
        str(checkpoint),
        "--preset",
        preset,
        "--output-dir",
        str(output_dir),
        "--loops",
        loops,
        "--device",
        device,
    ]
    if looped:
        cmd.append("--looped")
    if loop_regime:
        cmd.extend(["--loop-regime", loop_regime])
    if eval_data:
        cmd.extend(["--eval-data", str(eval_data)])
    if run_e7:
        cmd.append("--run-e7")
    if run_interp:
        cmd.append("--run-interp")
    if run_sf_match:
        cmd.extend(["--run-sf-match", "--sf-games", str(sf_games), "--sf-elo", str(sf_elo)])
    if ref_logits:
        cmd.extend(["--ref-logits", str(ref_logits)])
    return cmd


def requires_modern_stack(model_name: str) -> bool:
    """Return True if ``model_name`` needs the transformers>=5.2 / TRL>=1.18 image."""
    lower = str(model_name).lower()
    return any(
        tag in lower for tag in ("gemma-4", "gemma4", "qwen3.5", "qwen3-5", "qwen3.6", "qwen3.8")
    )


def resolve_track_model(model: str = "", track: str = "", use_official_gemma: bool = False) -> str:
    """Resolve the model ID or checkpoint path from ``--model`` / ``--track`` flags.

    An explicit ``--model`` (e.g. a checkpoint path on the Modal volume) always
    takes precedence over ``--track`` so combining ``--track v1 --model /vol/...``
    never silently evaluates the base model instead of the checkpoint.
    """
    if model:
        return model
    if track:
        key = track.strip().lower()
        if key not in TRACK_MODELS:
            raise ValueError(
                f"Unknown track {track!r}. Choose from: {', '.join(sorted(TRACK_MODELS))}"
            )
        if key in {"v2", "coach"} and use_official_gemma:
            return OFFICIAL_V2_MODEL
        return TRACK_MODELS[key]
    return DEFAULT_V1_MODEL


def _build_runtime_secret_dict(
    env: dict[str, str] | None = None,
    kaggle_token_path: Path | None = None,
) -> dict[str, str]:
    """Assemble Modal runtime secrets from local env + optional ``~/.kaggle/access_token``.

    Never prints or logs token values.
    """
    source_env = os.environ if env is None else env
    secrets: dict[str, str] = {
        key: source_env[key]
        for key in (
            "HF_TOKEN",
            "WANDB_API_KEY",
            "KAGGLE_USERNAME",
            "KAGGLE_KEY",
            "KAGGLE_API_TOKEN",
        )
        if source_env.get(key)
    }
    if "KAGGLE_API_TOKEN" not in secrets:
        token_file = (
            kaggle_token_path
            if kaggle_token_path is not None
            else (Path.home() / ".kaggle" / "access_token")
        )
        try:
            if token_file.is_file():
                token_val = token_file.read_text(encoding="utf-8").strip()
                if token_val:
                    secrets["KAGGLE_API_TOKEN"] = token_val
        except OSError:
            pass

    if "WANDB_API_KEY" in secrets:
        secrets.setdefault("WANDB_PROJECT", "chess-fm")
    else:
        secrets["WANDB_DISABLED"] = "true"
        secrets["WANDB_MODE"] = "disabled"
    return secrets


# Forward optional runtime secrets (HF_TOKEN for Hub uploads / private repos,
# WANDB_API_KEY for experiment tracking, KAGGLE_API_TOKEN for Kaggle dataset uploads)
# strictly from local env or ~/.kaggle/access_token without logging values.
_RUNTIME_SECRET_DICT: dict[str, str] = _build_runtime_secret_dict()
_SECRETS = [modal.Secret.from_dict(_RUNTIME_SECRET_DICT)]

_REPO_IGNORE = [
    "venv",
    ".venv",
    ".git",
    ".agents",
    "__pycache__",
    ".pytest_cache",
    "checkpoints",
    "results",
    "*.pyc",
]

_BASE_ENV = {
    "PATH": "/usr/games:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HF_HOME": f"{VOL_MOUNT}/hf_cache",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}

# Stable image for v0 (Qwen2.5-3B) and v1 (Qwen3-4B) verified against TRL 0.16.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "stockfish")
    .env(_BASE_ENV)
    .pip_install(
        "torch>=2.1.0",
        "transformers>=4.51.0,<4.52",
        "accelerate>=0.34.0",
        "peft>=0.11.0,<0.25",
        "trl>=0.16.0,<0.17",
        "bitsandbytes>=0.45.0",
        "python-chess>=1.10.0",
        "datasets>=3.0.0,<6",
        "tqdm>=4.66.0",
        "requests>=2.31.0",
        "wandb>=0.19.0",
    )
    .add_local_dir(str(REPO_ROOT), remote_path=REMOTE_REPO, ignore=_REPO_IGNORE)
)

# Modern base image for Qwen3.5 and Gemma 4 fine-tuning / RL (local repo mounted last).
_modern_base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "stockfish")
    .env(_BASE_ENV)
    .pip_install(
        "torch>=2.5.0",
        "transformers>=5.2.0",
        "accelerate>=1.0.0",
        "peft>=0.15.0",
        "trl>=1.18.0",
        "bitsandbytes>=0.45.0",
        "python-chess>=1.10.0",
        "datasets>=3.0.0,<6",
        "tqdm>=4.66.0",
        "requests>=2.31.0",
        "wandb>=0.19.0",
        "huggingface-hub>=0.28.0",
    )
)

modern_image = _modern_base_image.add_local_dir(
    str(REPO_ROOT), remote_path=REMOTE_REPO, ignore=_REPO_IGNORE
)

# vLLM image for high-throughput open-weight teacher distillation (zero external APIs).
vllm_image = _modern_base_image.pip_install("vllm").add_local_dir(
    str(REPO_ROOT), remote_path=REMOTE_REPO, ignore=_REPO_IGNORE
)

# Dedicated CPU image for Transformers.js v3 / ChessFM v2 WebGPU ONNX export & 4-bit quantization.
onnx_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .env(_BASE_ENV)
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0,<5.0",
        "optimum[onnxruntime]",
        "onnx>=1.17.0",
        "onnxruntime>=1.20.0",
        "onnxscript>=0.1.0",
        "onnxconverter-common",
        "python-chess>=1.10.0",
        "safetensors>=0.4.0",
        "huggingface-hub>=0.28.0",
        "numpy<2.3",
    )
    .add_local_dir(str(REPO_ROOT), remote_path=REMOTE_REPO, ignore=_REPO_IGNORE)
)

# Dedicated CPU-only image for llama.cpp GGUF conversion & Q4_K_M quantization.
gguf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "cmake", "build-essential", "libcurl4-openssl-dev")
    .run_commands(
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama.cpp",
        "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF",
        "cmake --build /opt/llama.cpp/build --target llama-quantize -j4",
        "cp /opt/llama.cpp/build/bin/llama-quantize /usr/local/bin/llama-quantize",
    )
    .pip_install(
        "torch>=2.1.0",
        "transformers>=4.51.0,<4.52",
        "safetensors",
        "numpy",
        "sentencepiece",
        "protobuf",
        "gguf",
    )
    .env({**_BASE_ENV, "LLAMA_CPP_DIR": "/opt/llama.cpp"})
    .add_local_dir(str(REPO_ROOT), remote_path=REMOTE_REPO, ignore=_REPO_IGNORE)
)

# Dedicated PyTorch pretraining image for ChessFM v2 Option A (Dense / LoopChess / K5 probes).
pretrain_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "stockfish", "build-essential")
    .env(_BASE_ENV)
    .pip_install(
        "torch>=2.5.0",
        "safetensors>=0.4.0",
        "numpy>=1.26.0",
        "python-chess>=1.10.0",
        "tqdm>=4.66.0",
        "requests>=2.31.0",
    )
    .add_local_dir(str(REPO_ROOT), remote_path=REMOTE_REPO, ignore=_REPO_IGNORE)
)

# Lightweight CPU-only image for Lichess Parquet -> ChessPos64 packing & Kaggle Private Dataset upload.
shard_pack_image = (
    modal.Image.debian_slim(python_version="3.12")
    .env(_BASE_ENV)
    .pip_install(
        "numpy>=1.26.0",
        "pyarrow>=17.0.0",
        "huggingface-hub>=0.28.0",
        "python-chess>=1.10.0",
        "kaggle>=2.0.0",
        "six>=1.16.0",
    )
    .add_local_dir(str(REPO_ROOT), remote_path=REMOTE_REPO, ignore=_REPO_IGNORE)
)

app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _run(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}\n", flush=True)
    subprocess.run(cmd, cwd=REMOTE_REPO, check=True)


_INSTALLED = False


def _ensure_installed() -> None:
    global _INSTALLED
    os.makedirs(f"{VOL_MOUNT}/checkpoints", exist_ok=True)
    os.makedirs(f"{VOL_MOUNT}/data", exist_ok=True)
    os.makedirs(f"{VOL_MOUNT}/results/pgns", exist_ok=True)
    os.makedirs(f"{VOL_MOUNT}/exports", exist_ok=True)
    os.makedirs(f"{VOL_MOUNT}/hf_cache", exist_ok=True)
    if not _INSTALLED:
        _run(["pip", "install", "--no-deps", "-e", "."])
        _INSTALLED = True
    src_path = str(Path(REMOTE_REPO) / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)


def _exec_sft(
    model: str,
    data: str,
    output_subdir: str,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    include_ascii: bool,
    merge_and_save: bool,
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 0,
    all_linear: bool = True,
    full_ft: bool = False,
    optim: str = "",
    packing: bool = False,
    resume: bool = False,
) -> str:
    _ensure_installed()
    out_dir = f"{VOL_MOUNT}/checkpoints/{output_subdir}"
    cmd = [
        "python",
        "-m",
        "chessfm.training.train_sft",
        "--model",
        model,
        "--data",
        data,
        "--output",
        out_dir,
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--grad-accum",
        str(grad_accum),
        "--lora-r",
        str(lora_r),
        "--all-linear" if all_linear else "--no-all-linear",
        "--merge-and-save" if merge_and_save else "--no-merge-and-save",
    ]
    if lr > 0:
        cmd.extend(["--lr", str(lr)])
    if lora_alpha > 0:
        cmd.extend(["--lora-alpha", str(lora_alpha)])
    if full_ft:
        cmd.append("--full-ft")
    if optim:
        cmd.extend(["--optim", optim])
    if packing:
        cmd.append("--packing")
    if resume:
        cmd.append("--resume")
    if include_ascii:
        cmd.append("--include-ascii")
    if include_piece_list:
        cmd.append("--include-piece-list")
    if include_legal_moves:
        cmd.append("--include-legal-moves")
    _run(cmd)
    volume.commit()
    merged_dir = f"{out_dir}/final_merged"
    if merge_and_save and not full_ft and Path(merged_dir).exists():
        return merged_dir
    return f"{out_dir}/final"


def _exec_grpo(
    model: str,
    stage: int,
    steps: int,
    output_subdir: str,
    num_generations: int,
    per_device_batch_size: int,
    grad_accum: int,
    max_positions: int,
    checkpoint_every: int,
    resume: bool,
    include_ascii: bool,
    positions: str = "",
    merge_and_save: bool = True,
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 0,
    all_linear: bool = True,
    full_ft: bool = False,
    reward_mode: str = "legacy",
    lr: float = 0.0,
    beta: float = -1.0,
    epsilon: float = -1.0,
    epsilon_high: float = -1.0,
    loss_type: str = "",
    scale_rewards: bool = True,
    filter_zero_variance: bool = False,
    num_iterations: int = 0,
    temperature: float = -1.0,
    seed: int = -1,
    max_prompt_length: int = 0,
    max_completion_length: int = 0,
) -> str:
    _ensure_installed()
    out_dir = f"{VOL_MOUNT}/checkpoints/{output_subdir}"
    cmd = [
        "python",
        "-m",
        "chessfm.rl.train_grpo",
        "--model",
        model,
        "--stage",
        str(stage),
        "--reward-mode",
        reward_mode,
        "--steps",
        str(steps),
        "--output",
        out_dir,
        "--num-generations",
        str(num_generations),
        "--per-device-batch-size",
        str(per_device_batch_size),
        "--grad-accum",
        str(grad_accum),
        "--checkpoint-every",
        str(checkpoint_every),
        "--lora-r",
        str(lora_r),
        "--all-linear" if all_linear else "--no-all-linear",
        "--scale-rewards" if scale_rewards else "--no-scale-rewards",
        "--merge-and-save" if merge_and_save else "--no-merge-and-save",
    ]
    if lora_alpha > 0:
        cmd.extend(["--lora-alpha", str(lora_alpha)])
    if full_ft:
        cmd.append("--full-ft")
    if lr > 0:
        cmd.extend(["--lr", str(lr)])
    if beta >= 0:
        cmd.extend(["--beta", str(beta)])
    if epsilon >= 0:
        cmd.extend(["--epsilon", str(epsilon)])
    if epsilon_high >= 0:
        cmd.extend(["--epsilon-high", str(epsilon_high)])
    if loss_type:
        cmd.extend(["--loss-type", loss_type])
    if filter_zero_variance:
        cmd.append("--filter-zero-variance")
    if num_iterations > 0:
        cmd.extend(["--num-iterations", str(num_iterations)])
    if temperature >= 0:
        cmd.extend(["--temperature", str(temperature)])
    if seed >= 0:
        cmd.extend(["--seed", str(seed)])
    if max_prompt_length > 0:
        cmd.extend(["--max-prompt-length", str(max_prompt_length)])
    if max_completion_length > 0:
        cmd.extend(["--max-completion-length", str(max_completion_length)])
    if positions:
        cmd.extend(["--positions", positions])
    if max_positions > 0:
        cmd.extend(["--max-positions", str(max_positions)])
    if resume:
        cmd.append("--resume")
    if include_ascii:
        cmd.append("--include-ascii")
    if include_piece_list:
        cmd.append("--include-piece-list")
    if include_legal_moves:
        cmd.append("--include-legal-moves")
    _run(cmd)
    volume.commit()
    merged_dir = f"{out_dir}/stage{stage}_final_merged"
    if merge_and_save and not full_ft and Path(merged_dir).exists():
        return merged_dir
    return f"{out_dir}/stage{stage}_final"


def _exec_eval(
    model: str,
    games: int,
    stockfish_level: int,
    random_opponent: bool,
    decoding_mode: str = "strict",
    include_ascii: bool = False,
    enable_thinking: bool = True,
    openings: str = "",
    maia_elo: int = 0,
    opponent_depth: int = 0,
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    batch_size: int = 0,
    stockfish_elo: int = 0,
    manifest_output: str = "",
    seed: int = -1,
    avoid_repetition: bool = False,
) -> None:
    _ensure_installed()
    cmd = [
        "python",
        "-m",
        "chessfm.rl.evaluate",
        "--model",
        model,
        "--games",
        str(games),
        "--stockfish-level",
        str(stockfish_level),
        "--decoding-mode",
        decoding_mode,
        "--enable-thinking" if enable_thinking else "--no-enable-thinking",
    ]
    if random_opponent:
        cmd.append("--random-opponent")
    if avoid_repetition:
        cmd.append("--avoid-repetition")
    if include_ascii:
        cmd.append("--include-ascii")
    if include_piece_list:
        cmd.append("--include-piece-list")
    if include_legal_moves:
        cmd.append("--include-legal-moves")
    if openings:
        cmd.extend(["--openings", openings])
    if maia_elo > 0:
        cmd.extend(["--maia-elo", str(maia_elo)])
    if opponent_depth > 0:
        cmd.extend(["--opponent-depth", str(opponent_depth)])
    if batch_size > 0:
        cmd.extend(["--batch-size", str(batch_size)])
    if stockfish_elo > 0:
        cmd.extend(["--stockfish-elo", str(stockfish_elo)])
    if manifest_output:
        cmd.extend(["--manifest-output", manifest_output])
    if seed >= 0:
        cmd.extend(["--seed", str(seed)])
    _run(cmd)
    _run(["cp", "-r", "results/.", f"{VOL_MOUNT}/results/"])
    volume.commit()


def _suite_supports_flag(flag: str) -> bool:
    """Return True if ``chessfm.eval.suite`` accepts ``flag`` (e.g. ``--include-piece-list``)."""
    param_name = flag.lstrip("-").replace("-", "_")
    src_path = str(Path(REMOTE_REPO) / "src")
    try:
        if Path(src_path).is_dir() and src_path not in sys.path:
            sys.path.insert(0, src_path)
    except OSError:
        pass
    try:
        from chessfm.eval.suite import evaluate_model_suite
    except ImportError:
        return False
    return param_name in inspect.signature(evaluate_model_suite).parameters


def _exec_static_eval(
    model: str,
    benchmark: str,
    decoding_mode: str,
    include_ascii: bool,
    enable_thinking: bool,
    max_positions: int,
    skip_probes: bool,
    output_name: str,
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    batch_size: int = 0,
    puzzles: str = "",
    chessqa: str = "",
    english_forgetting: str = "",
    depth: int = 0,
    coaching_jsonl: str = "",
) -> str:
    _ensure_installed()
    out_path = output_name if output_name.startswith("/") else f"{VOL_MOUNT}/results/{output_name}"
    cmd = [
        "python",
        "-m",
        "chessfm.eval.suite",
        "--model",
        model,
        "--decoding-mode",
        decoding_mode,
        "--enable-thinking" if enable_thinking else "--no-enable-thinking",
        "--output",
        out_path,
    ]
    if benchmark:
        cmd.extend(["--benchmark", benchmark])
    if include_ascii:
        cmd.append("--include-ascii")
    if include_piece_list:
        if not _suite_supports_flag("--include-piece-list"):
            raise ValueError(
                "chessfm.eval.suite does not yet support --include-piece-list. "
                "Update chessfm.eval.suite or omit --include-piece-list for static-eval."
            )
        cmd.append("--include-piece-list")
    if include_legal_moves:
        if not _suite_supports_flag("--include-legal-moves"):
            raise ValueError(
                "chessfm.eval.suite does not yet support --include-legal-moves. "
                "Update chessfm.eval.suite or omit --include-legal-moves for static-eval."
            )
        cmd.append("--include-legal-moves")
    if max_positions > 0:
        cmd.extend(["--max-positions", str(max_positions)])
    if skip_probes:
        cmd.append("--skip-probes")
    if batch_size > 0:
        cmd.extend(["--batch-size", str(batch_size)])
    if puzzles:
        cmd.extend(["--puzzles", puzzles])
    if chessqa:
        cmd.extend(["--chessqa", chessqa])
    if english_forgetting:
        cmd.extend(["--english-forgetting", english_forgetting])
    if depth > 0:
        cmd.extend(["--depth", str(depth)])
    if coaching_jsonl:
        cmd.extend(["--coaching-jsonl", coaching_jsonl])
    _run(cmd)
    volume.commit()
    return out_path


@app.function(
    gpu="L4",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 4,
)
def run_sft(
    model: str = DEFAULT_V1_MODEL,
    data: str = "data_generation/sft_train.jsonl",
    output_subdir: str = "sft_qwen3_4b",
    epochs: int = 3,
    batch_size: int = 2,
    grad_accum: int = 4,
    lr: float = 0.0,
    include_ascii: bool = False,
    merge_and_save: bool = True,
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 0,
    all_linear: bool = True,
    full_ft: bool = False,
    optim: str = "",
    packing: bool = False,
    resume: bool = False,
) -> str:
    return _exec_sft(
        model,
        data,
        output_subdir,
        epochs,
        batch_size,
        grad_accum,
        lr,
        include_ascii,
        merge_and_save,
        include_piece_list=include_piece_list,
        include_legal_moves=include_legal_moves,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        all_linear=all_linear,
        full_ft=full_ft,
        optim=optim,
        packing=packing,
        resume=resume,
    )


@app.function(
    gpu="A100-80GB",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 6,
)
def run_sft_a100(
    model: str = DEFAULT_V1_MODEL,
    data: str = "data_generation/sft_train.jsonl",
    output_subdir: str = "sft_a100",
    epochs: int = 2,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float = 0.0,
    include_ascii: bool = False,
    merge_and_save: bool = True,
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 0,
    all_linear: bool = True,
    full_ft: bool = False,
    optim: str = "",
    packing: bool = False,
    resume: bool = False,
) -> str:
    return _exec_sft(
        model,
        data,
        output_subdir,
        epochs,
        batch_size,
        grad_accum,
        lr,
        include_ascii,
        merge_and_save,
        include_piece_list=include_piece_list,
        include_legal_moves=include_legal_moves,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        all_linear=all_linear,
        full_ft=full_ft,
        optim=optim,
        packing=packing,
        resume=resume,
    )


@app.function(
    gpu="H100",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 6,
)
def run_sft_h100(
    model: str = DEFAULT_V1_MODEL,
    data: str = "data_generation/sft_train.jsonl",
    output_subdir: str = "sft_h100",
    epochs: int = 2,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float = 0.0,
    include_ascii: bool = False,
    merge_and_save: bool = True,
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 0,
    all_linear: bool = True,
    full_ft: bool = True,
    optim: str = "paged_adamw_8bit",
    packing: bool = False,
    resume: bool = False,
) -> str:
    return _exec_sft(
        model,
        data,
        output_subdir,
        epochs,
        batch_size,
        grad_accum,
        lr,
        include_ascii,
        merge_and_save,
        include_piece_list=include_piece_list,
        include_legal_moves=include_legal_moves,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        all_linear=all_linear,
        full_ft=full_ft,
        optim=optim,
        packing=packing,
        resume=resume,
    )


@app.function(
    image=modern_image,
    gpu="A100-40GB",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 4,
)
def run_sft_modern(
    model: str = DEFAULT_V1_5_MODEL,
    data: str = "data_generation/sft_train.jsonl",
    output_subdir: str = "sft_modern",
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 2,
    lr: float = 0.0,
    include_ascii: bool = False,
    merge_and_save: bool = True,
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 0,
    all_linear: bool = True,
    full_ft: bool = False,
    optim: str = "",
    packing: bool = False,
    resume: bool = False,
) -> str:
    return _exec_sft(
        model,
        data,
        output_subdir,
        epochs,
        batch_size,
        grad_accum,
        lr,
        include_ascii,
        merge_and_save,
        include_piece_list=include_piece_list,
        include_legal_moves=include_legal_moves,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        all_linear=all_linear,
        full_ft=full_ft,
        optim=optim,
        packing=packing,
        resume=resume,
    )


@app.function(
    gpu="L4",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 6,
)
def run_grpo(
    model: str = DEFAULT_V1_MODEL,
    stage: int = 0,
    steps: int = 500,
    output_subdir: str = "grpo_stage0",
    num_generations: int = 4,
    per_device_batch_size: int = 4,
    grad_accum: int = 2,
    max_positions: int = 1000,
    checkpoint_every: int = 100,
    resume: bool = True,
    include_ascii: bool = False,
    positions: str = "",
    merge_and_save: bool = True,
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 0,
    all_linear: bool = True,
    full_ft: bool = False,
    reward_mode: str = "legacy",
    lr: float = 0.0,
    beta: float = -1.0,
    epsilon: float = -1.0,
    epsilon_high: float = -1.0,
    loss_type: str = "",
    scale_rewards: bool = True,
    filter_zero_variance: bool = False,
    num_iterations: int = 0,
    temperature: float = -1.0,
    seed: int = -1,
    max_prompt_length: int = 0,
    max_completion_length: int = 0,
) -> str:
    return _exec_grpo(
        model,
        stage,
        steps,
        output_subdir,
        num_generations,
        per_device_batch_size,
        grad_accum,
        max_positions,
        checkpoint_every,
        resume,
        include_ascii,
        positions=positions,
        merge_and_save=merge_and_save,
        include_piece_list=include_piece_list,
        include_legal_moves=include_legal_moves,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        all_linear=all_linear,
        full_ft=full_ft,
        reward_mode=reward_mode,
        lr=lr,
        beta=beta,
        epsilon=epsilon,
        epsilon_high=epsilon_high,
        loss_type=loss_type,
        scale_rewards=scale_rewards,
        filter_zero_variance=filter_zero_variance,
        num_iterations=num_iterations,
        temperature=temperature,
        seed=seed,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
    )


@app.function(
    gpu="A100-80GB",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 8,
)
def run_grpo_a100(
    model: str = DEFAULT_V1_MODEL,
    stage: int = 1,
    steps: int = 500,
    output_subdir: str = "grpo_a100",
    num_generations: int = 8,
    per_device_batch_size: int = 8,
    grad_accum: int = 2,
    max_positions: int = 1000,
    checkpoint_every: int = 100,
    resume: bool = True,
    include_ascii: bool = False,
    positions: str = "",
    merge_and_save: bool = True,
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    lora_r: int = 32,
    lora_alpha: int = 0,
    all_linear: bool = True,
    full_ft: bool = False,
    reward_mode: str = "wdl_loss",
    lr: float = 0.0,
    beta: float = 0.04,
    epsilon: float = 0.20,
    epsilon_high: float = 0.28,
    loss_type: str = "",
    scale_rewards: bool = True,
    filter_zero_variance: bool = True,
    num_iterations: int = 0,
    temperature: float = -1.0,
    seed: int = -1,
    max_prompt_length: int = 0,
    max_completion_length: int = 0,
) -> str:
    return _exec_grpo(
        model,
        stage,
        steps,
        output_subdir,
        num_generations,
        per_device_batch_size,
        grad_accum,
        max_positions,
        checkpoint_every,
        resume,
        include_ascii,
        positions=positions,
        merge_and_save=merge_and_save,
        include_piece_list=include_piece_list,
        include_legal_moves=include_legal_moves,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        all_linear=all_linear,
        full_ft=full_ft,
        reward_mode=reward_mode,
        lr=lr,
        beta=beta,
        epsilon=epsilon,
        epsilon_high=epsilon_high,
        loss_type=loss_type,
        scale_rewards=scale_rewards,
        filter_zero_variance=filter_zero_variance,
        num_iterations=num_iterations,
        temperature=temperature,
        seed=seed,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
    )


@app.function(
    gpu="A100-80GB",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 6,
)
def run_grpo_batch_a100(jobs_json: str) -> str:
    """Execute multiple GRPO runs sequentially inside one warm A100-80GB container."""
    import gc
    import json

    import torch

    jobs = json.loads(jobs_json)
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("jobs_json must be a non-empty JSON list of GRPO job dicts")
    outputs: list[str] = []
    for idx, job in enumerate(jobs, start=1):
        print(
            f"\n========== GRPO BATCH JOB {idx}/{len(jobs)}: {job.get('output_subdir')} ==========\n",
            flush=True,
        )
        ckpt = _exec_grpo(**job)
        outputs.append(ckpt)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return json.dumps(outputs)


@app.function(
    image=modern_image,
    gpu="A100-80GB",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 6,
)
def run_grpo_modern(
    model: str = DEFAULT_V1_5_MODEL,
    stage: int = 0,
    steps: int = 500,
    output_subdir: str = "grpo_modern_stage0",
    num_generations: int = 8,
    per_device_batch_size: int = 8,
    grad_accum: int = 2,
    max_positions: int = 1000,
    checkpoint_every: int = 100,
    resume: bool = True,
    include_ascii: bool = False,
    positions: str = "",
    merge_and_save: bool = True,
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 0,
    all_linear: bool = True,
    full_ft: bool = False,
    reward_mode: str = "legacy",
    lr: float = 0.0,
    beta: float = -1.0,
    epsilon: float = -1.0,
    epsilon_high: float = -1.0,
    loss_type: str = "",
    scale_rewards: bool = True,
    filter_zero_variance: bool = False,
    num_iterations: int = 0,
    temperature: float = -1.0,
    seed: int = -1,
    max_prompt_length: int = 0,
    max_completion_length: int = 0,
) -> str:
    return _exec_grpo(
        model,
        stage,
        steps,
        output_subdir,
        num_generations,
        per_device_batch_size,
        grad_accum,
        max_positions,
        checkpoint_every,
        resume,
        include_ascii,
        positions=positions,
        merge_and_save=merge_and_save,
        include_piece_list=include_piece_list,
        include_legal_moves=include_legal_moves,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        all_linear=all_linear,
        full_ft=full_ft,
        reward_mode=reward_mode,
        lr=lr,
        beta=beta,
        epsilon=epsilon,
        epsilon_high=epsilon_high,
        loss_type=loss_type,
        scale_rewards=scale_rewards,
        filter_zero_variance=filter_zero_variance,
        num_iterations=num_iterations,
        temperature=temperature,
        seed=seed,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
    )


@app.function(
    gpu="L4",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 2,
)
def run_eval(
    model: str = DEFAULT_V1_MODEL,
    games: int = 20,
    stockfish_level: int = 1,
    random_opponent: bool = False,
    decoding_mode: str = "strict",
    include_ascii: bool = False,
    enable_thinking: bool = True,
    openings: str = "",
    maia_elo: int = 0,
    opponent_depth: int = 0,
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    batch_size: int = 0,
    stockfish_elo: int = 0,
    manifest_output: str = "",
    seed: int = -1,
    avoid_repetition: bool = False,
) -> None:
    _exec_eval(
        model,
        games,
        stockfish_level,
        random_opponent,
        decoding_mode=decoding_mode,
        include_ascii=include_ascii,
        enable_thinking=enable_thinking,
        openings=openings,
        maia_elo=maia_elo,
        opponent_depth=opponent_depth,
        include_piece_list=include_piece_list,
        include_legal_moves=include_legal_moves,
        batch_size=batch_size,
        stockfish_elo=stockfish_elo,
        manifest_output=manifest_output,
        seed=seed,
        avoid_repetition=avoid_repetition,
    )


@app.function(
    image=modern_image,
    gpu="A100-40GB",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 2,
)
def run_eval_modern(
    model: str = DEFAULT_V1_5_MODEL,
    games: int = 20,
    stockfish_level: int = 1,
    random_opponent: bool = False,
    decoding_mode: str = "strict",
    include_ascii: bool = False,
    enable_thinking: bool = True,
    openings: str = "",
    maia_elo: int = 0,
    opponent_depth: int = 0,
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    batch_size: int = 0,
    stockfish_elo: int = 0,
    manifest_output: str = "",
    seed: int = -1,
    avoid_repetition: bool = False,
) -> None:
    _exec_eval(
        model,
        games,
        stockfish_level,
        random_opponent,
        decoding_mode=decoding_mode,
        include_ascii=include_ascii,
        enable_thinking=enable_thinking,
        openings=openings,
        maia_elo=maia_elo,
        opponent_depth=opponent_depth,
        include_piece_list=include_piece_list,
        include_legal_moves=include_legal_moves,
        batch_size=batch_size,
        stockfish_elo=stockfish_elo,
        manifest_output=manifest_output,
        seed=seed,
        avoid_repetition=avoid_repetition,
    )


@app.function(
    gpu="L4",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 2,
)
def run_static_eval(
    model: str = DEFAULT_V1_MODEL,
    benchmark: str = "data_generation/eval_benchmark.jsonl",
    decoding_mode: str = "strict",
    include_ascii: bool = False,
    enable_thinking: bool = True,
    max_positions: int = 0,
    skip_probes: bool = False,
    output_name: str = "eval_manifest.json",
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    batch_size: int = 0,
    puzzles: str = "",
    chessqa: str = "",
    english_forgetting: str = "",
    depth: int = 0,
    coaching_jsonl: str = "",
) -> str:
    return _exec_static_eval(
        model,
        benchmark,
        decoding_mode,
        include_ascii,
        enable_thinking,
        max_positions,
        skip_probes,
        output_name,
        include_piece_list=include_piece_list,
        include_legal_moves=include_legal_moves,
        batch_size=batch_size,
        puzzles=puzzles,
        chessqa=chessqa,
        english_forgetting=english_forgetting,
        depth=depth,
        coaching_jsonl=coaching_jsonl,
    )


@app.function(
    image=modern_image,
    gpu="A100-40GB",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 2,
)
def run_static_eval_modern(
    model: str = DEFAULT_V1_5_MODEL,
    benchmark: str = "data_generation/eval_benchmark.jsonl",
    decoding_mode: str = "strict",
    include_ascii: bool = False,
    enable_thinking: bool = True,
    max_positions: int = 0,
    skip_probes: bool = False,
    output_name: str = "eval_manifest.json",
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    batch_size: int = 0,
    puzzles: str = "",
    chessqa: str = "",
    english_forgetting: str = "",
    depth: int = 0,
    coaching_jsonl: str = "",
) -> str:
    return _exec_static_eval(
        model,
        benchmark,
        decoding_mode,
        include_ascii,
        enable_thinking,
        max_positions,
        skip_probes,
        output_name,
        include_piece_list=include_piece_list,
        include_legal_moves=include_legal_moves,
        batch_size=batch_size,
        puzzles=puzzles,
        chessqa=chessqa,
        english_forgetting=english_forgetting,
        depth=depth,
        coaching_jsonl=coaching_jsonl,
    )


@app.function(
    gpu="L4",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 2,
)
def run_pass_at_k(
    model: str = DEFAULT_V1_MODEL,
    puzzles: str = "/vol/data/phase2/test_puzzles_900.jsonl",
    output: str = "pass_at_k_summary.json",
    raw_output: str = "",
    num_puzzles: int = 200,
    k: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.95,
    batch_size: int = 16,
    seed: int = 42,
    include_ascii: bool = False,
    include_piece_list: bool = True,
    include_legal_moves: bool = False,
    enable_thinking: bool = True,
) -> str:
    _ensure_installed()
    out_path = output if output.startswith("/") else f"{VOL_MOUNT}/results/{output}"
    cmd = [
        "python",
        "-m",
        "chessfm.eval.pass_at_k",
        "--model",
        model,
        "--puzzles",
        puzzles,
        "--output",
        out_path,
        "--num-puzzles",
        str(num_puzzles),
        "--k",
        str(k),
        "--temperature",
        str(temperature),
        "--top-p",
        str(top_p),
        "--batch-size",
        str(batch_size),
        "--seed",
        str(seed),
        "--enable-thinking" if enable_thinking else "--no-enable-thinking",
    ]
    if raw_output:
        raw_path = raw_output if raw_output.startswith("/") else f"{VOL_MOUNT}/results/{raw_output}"
        cmd.extend(["--raw-output", raw_path])
    if include_ascii:
        cmd.append("--include-ascii")
    if include_piece_list:
        cmd.append("--include-piece-list")
    if include_legal_moves:
        cmd.append("--include-legal-moves")
    _run(cmd)
    volume.commit()
    return out_path


@app.function(
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 30,
)
def run_upload_hf(
    local_dir: str,
    repo_id: str,
    repo_type: str = "model",
    path_in_repo: str = "",
    commit_message: str = "Upload ChessFM artifacts",
    dry_run: bool = False,
    private: bool = True,
) -> str:
    _ensure_installed()
    cmd = [
        "python",
        "scripts/upload_hf.py",
        "--local-dir",
        local_dir,
        "--repo-id",
        repo_id,
        "--repo-type",
        repo_type,
        "--commit-message",
        commit_message,
    ]
    if private:
        cmd.append("--private")
    if path_in_repo:
        cmd.extend(["--path-in-repo", path_in_repo])
    if dry_run:
        cmd.append("--dry-run")
    _run(cmd)
    return repo_id


@app.function(
    image=vllm_image,
    gpu="A100-80GB",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 4,
)
def run_distill_teacher(
    model: str = DEFAULT_TEACHER_MODEL,
    input_data: str = "data_generation/coaching_sample.jsonl",
    output_name: str = "distilled_coach.jsonl",
    max_attempts: int = 3,
    limit: int = 0,
    workers: int = 24,
) -> str:
    """Serve an open-weight teacher locally via vLLM and generate ACT-Eval-verified traces."""
    import requests

    _ensure_installed()
    out_path = f"{VOL_MOUNT}/data/{output_name}"
    port = 8001
    server_proc = subprocess.Popen(
        [
            "python",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-model-len",
            "4096",
            "--gpu-memory-utilization",
            "0.90",
            "--dtype",
            "bfloat16",
        ],
        cwd=REMOTE_REPO,
    )
    try:
        health_url = f"http://127.0.0.1:{port}/health"
        for _ in range(450):
            if server_proc.poll() is not None:
                raise RuntimeError(f"vLLM server exited early with code {server_proc.returncode}")
            try:
                if requests.get(health_url, timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        else:
            raise TimeoutError("Timed out waiting for local vLLM teacher server to become ready.")

        cmd = [
            "python",
            "-m",
            "chessfm.data_generation.distill_open_teacher",
            "--input",
            input_data,
            "--output",
            out_path,
            "--base-url",
            f"http://127.0.0.1:{port}/v1",
            "--model",
            model,
            "--max-attempts",
            str(max_attempts),
            "--workers",
            str(workers),
        ]
        if limit > 0:
            cmd.extend(["--limit", str(limit)])
        _run(cmd)
        volume.commit()
        return out_path
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server_proc.kill()


@app.function(
    image=vllm_image,
    gpu="A100-80GB",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 45,
)
def run_p4a_vllm_batch(
    model: str = DEFAULT_TEACHER_MODEL,
    coach_test_path: str = f"{VOL_MOUNT}/data/phase2/test_coach_300.jsonl",
    fresh_seed_path: str = f"{VOL_MOUNT}/data/phase2/coach_fresh_1k_seed.jsonl",
    puzzles_path: str = f"{VOL_MOUNT}/data/phase2/test_puzzles_900.jsonl",
    chessqa_path: str = f"{VOL_MOUNT}/data/phase2/test_chessqa_1000.jsonl",
    out_dir: str = f"{VOL_MOUNT}/results/phase2/e5",
    workers: int = 24,
    eval_workers: int = 32,
    skip_coach: bool = False,
) -> str:
    """Execute all 3 Phase 4A vLLM workloads in ONE warm A100-80GB container boot.

    Workloads:
    1. Row 6 Teacher (single-shot, temperature=0.2, tactical facts) on test_coach_300.jsonl.
    2. Distill 1,000 fresh tactical-fact-grounded traces (max_attempts=3, Strict V2 filtered).
    3. Piece #3 Frontier Baseline (zero-shot Piece-by-Square, temperature=0.0, no legal moves list)
       on test_puzzles_900.jsonl (max_tokens=512) and test_chessqa_1000.jsonl (max_tokens=128).
    """
    import concurrent.futures
    import json
    import threading
    from datetime import datetime, timezone

    import requests

    container_t0 = time.monotonic()
    _ensure_installed()

    from chessfm.config import make_prompt, render_piece_list
    from chessfm.fens import read_jsonl
    from chessfm.training.manifest import _get_git_sha

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    port = 8001
    base_url = f"http://127.0.0.1:{port}/v1"

    server_proc = subprocess.Popen(
        [
            "python",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-model-len",
            "4096",
            "--gpu-memory-utilization",
            "0.90",
            "--dtype",
            "bfloat16",
        ],
        cwd=REMOTE_REPO,
    )

    stage_timings: dict[str, float] = {}
    try:
        health_url = f"http://127.0.0.1:{port}/health"
        for _ in range(450):
            if server_proc.poll() is not None:
                raise RuntimeError(f"vLLM server exited early with code {server_proc.returncode}")
            try:
                if requests.get(health_url, timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        else:
            raise TimeoutError("Timed out waiting for local vLLM server to become ready.")

        vllm_ready_t = time.monotonic()
        vllm_startup_s = round(vllm_ready_t - container_t0, 2)
        print(f"[p4a-vllm-batch] vLLM ready in {vllm_startup_s}s", flush=True)

        row6_out = str(out_root / "coach_eval_teacher_26b.jsonl")
        fresh_out = str(out_root / "coach_fresh_1k_distilled.jsonl")
        if not skip_coach:
            # Stage 1: Row 6 Teacher single-shot on test_coach_300.jsonl
            t_s1 = time.monotonic()
            _run(
                [
                    "python",
                    "-m",
                    "chessfm.data_generation.distill_open_teacher",
                    "--input",
                    coach_test_path,
                    "--output",
                    row6_out,
                    "--base-url",
                    base_url,
                    "--model",
                    model,
                    "--include-tactical-facts",
                    "--single-shot",
                    "--temperature",
                    "0.2",
                    "--workers",
                    str(workers),
                ]
            )
            stage_timings["row6_teacher_300_s"] = round(time.monotonic() - t_s1, 2)
            volume.commit()
            print(
                f"[p4a-vllm-batch] Stage 1 (Row 6 Teacher 300) done in {stage_timings['row6_teacher_300_s']}s",
                flush=True,
            )

            # Stage 2: Distill 1,000 fresh tactical-fact-grounded traces
            t_s2 = time.monotonic()
            _run(
                [
                    "python",
                    "-m",
                    "chessfm.data_generation.distill_open_teacher",
                    "--input",
                    fresh_seed_path,
                    "--output",
                    fresh_out,
                    "--base-url",
                    base_url,
                    "--model",
                    model,
                    "--include-tactical-facts",
                    "--max-attempts",
                    "3",
                    "--workers",
                    str(workers),
                ]
            )
            stage_timings["fresh_1k_distill_s"] = round(time.monotonic() - t_s2, 2)
            volume.commit()
            print(
                f"[p4a-vllm-batch] Stage 2 (Fresh 1K distill) done in {stage_timings['fresh_1k_distill_s']}s",
                flush=True,
            )
        else:
            print("[p4a-vllm-batch] Skipping Stages 1 & 2 (--skip-coach)", flush=True)

        # Shared threaded HTTP helper for Piece #3 (Puzzles 900 + ChessQA 1000)
        tls = threading.local()

        def _post_chat(user_content: str, max_tokens: int) -> dict:
            sess = getattr(tls, "session", None)
            if sess is None:
                sess = requests.Session()
                tls.session = sess
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": user_content}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
            resp = sess.post(f"{base_url}/chat/completions", json=payload, timeout=180)
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or "")
            if reasoning and "<think>" not in content.lower():
                raw_output = f"<think>\n{reasoning}\n</think>\n{content}"
            else:
                raw_output = content
            usage = data.get("usage") or {}
            return {
                "raw_output": raw_output,
                "content": content,
                "reasoning_content": reasoning,
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "finish_reason": choice.get("finish_reason"),
            }

        # Stage 3A: Piece #3 Puzzles 900 (exact Piece-by-Square prompt, NO legal moves list)
        t_s3a = time.monotonic()
        puzzle_rows = read_jsonl(Path(puzzles_path))

        def _eval_puzzle(item: dict) -> dict:
            fen = item["fen"]
            prompt = make_prompt(
                fen,
                include_ascii=False,
                include_piece_list=True,
                include_legal_moves=False,
            )
            try:
                res = _post_chat(prompt, max_tokens=512)
            except Exception as exc:
                res = {
                    "raw_output": "",
                    "content": "",
                    "reasoning_content": "",
                    "completion_tokens": 0,
                    "prompt_tokens": 0,
                    "finish_reason": f"error:{exc}",
                }
            return {
                "fen": fen,
                "best_move": item.get("best_move"),
                "line": item.get("line"),
                "rating": item.get("rating"),
                "split_group": item.get("split_group"),
                "primary_theme": item.get("primary_theme"),
                "difficulty_band": item.get("difficulty_band"),
                **res,
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=eval_workers) as ex:
            puzzle_outputs = list(ex.map(_eval_puzzle, puzzle_rows))

        puzzles_out = out_root / "gemma26b_puzzles_900_raw.jsonl"
        with puzzles_out.open("w", encoding="utf-8") as fh:
            for rec in puzzle_outputs:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stage_timings["piece3_puzzles_900_s"] = round(time.monotonic() - t_s3a, 2)
        volume.commit()
        print(
            f"[p4a-vllm-batch] Stage 3A (Piece #3 Puzzles 900) done in {stage_timings['piece3_puzzles_900_s']}s",
            flush=True,
        )

        # Stage 3B: Piece #3 ChessQA 1000 (exact _build_chessqa_prompt user content)
        t_s3b = time.monotonic()
        chessqa_rows = read_jsonl(Path(chessqa_path))

        def _build_chessqa_user_content(item: dict) -> str:
            question = str(item.get("question", ""))
            fen = item.get("fen")
            if isinstance(fen, str) and fen.strip():
                extra_str = f"Pieces: {render_piece_list(fen)}"
                lines = question.splitlines()
                if lines and lines[0].lstrip().upper().startswith("FEN:"):
                    rest = "\n".join(lines[1:])
                    return f"{lines[0]}\n{extra_str}" + (f"\n{rest}" if rest else "")
                return f"FEN: {fen}\n{extra_str}\n{question}"
            return question

        def _eval_chessqa(item: dict) -> dict:
            user_content = _build_chessqa_user_content(item)
            try:
                res = _post_chat(user_content, max_tokens=128)
            except Exception as exc:
                res = {
                    "raw_output": "",
                    "content": "",
                    "reasoning_content": "",
                    "completion_tokens": 0,
                    "prompt_tokens": 0,
                    "finish_reason": f"error:{exc}",
                }
            return {
                "fen": item.get("fen"),
                "category": item.get("category"),
                "subcategory": item.get("subcategory"),
                "answer": item.get("answer", item.get("expected", "")),
                **res,
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=eval_workers) as ex:
            chessqa_outputs = list(ex.map(_eval_chessqa, chessqa_rows))

        chessqa_out = out_root / "gemma26b_chessqa_1000_raw.jsonl"
        with chessqa_out.open("w", encoding="utf-8") as fh:
            for rec in chessqa_outputs:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stage_timings["piece3_chessqa_1000_s"] = round(time.monotonic() - t_s3b, 2)

        total_container_s = round(time.monotonic() - container_t0, 2)
        active_gpu_s = round(time.monotonic() - vllm_ready_t, 2)
        rate_per_sec = 2.50 / 3600.0
        manifest = {
            "model": model,
            "gpu": "A100-80GB",
            "rate_usd_per_hr": 2.50,
            "git_sha": _get_git_sha(),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "vllm_startup_seconds": vllm_startup_s,
            "active_gpu_seconds": active_gpu_s,
            "container_wall_clock_seconds": total_container_s,
            "estimated_active_cost_usd": round(active_gpu_s * rate_per_sec, 4),
            "estimated_conservative_cost_usd": round(total_container_s * rate_per_sec, 4),
            "stage_timings_seconds": stage_timings,
            "outputs": {
                "row6_teacher": row6_out,
                "fresh_1k_distilled": fresh_out,
                "piece3_puzzles_900_raw": str(puzzles_out),
                "piece3_chessqa_1000_raw": str(chessqa_out),
            },
            "counts": {
                "puzzles_rows": len(puzzle_outputs),
                "chessqa_rows": len(chessqa_outputs),
            },
        }
        manifest_path = out_root / "p4a_vllm_batch_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        volume.commit()
        print(json.dumps(manifest, indent=2), flush=True)
        return str(manifest_path)
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server_proc.kill()


@app.function(
    gpu="L4",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60,
)
def run_coach_eval() -> None:
    _ensure_installed()
    _run(["python", "-m", "chessfm.eval.suite", "--demo"])
    if Path(f"{REMOTE_REPO}/results").exists():
        _run(["cp", "-r", "results/.", f"{VOL_MOUNT}/results/"])
    volume.commit()


@app.function(
    image=gguf_image,
    cpu=4.0,
    memory=16384,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60,
)
def run_export_gguf(
    model: str = f"{VOL_MOUNT}/checkpoints/sft_smoke/final_merged",
    output_subdir: str = "gguf_export",
    quant: str = "q4_k_m",
    family: str = "gemma4",
    coach_v2: bool = False,
    keep_f16: bool = False,
) -> str:
    os.makedirs(f"{VOL_MOUNT}/exports", exist_ok=True)
    os.makedirs(f"{VOL_MOUNT}/hf_cache", exist_ok=True)
    out_dir = f"{VOL_MOUNT}/exports/{output_subdir}"
    cmd = [
        "python",
        "scripts/export_gguf.py",
        "--model",
        model,
        "--output",
        out_dir,
        "--quant",
        quant,
        "--family",
        family,
    ]
    if coach_v2:
        cmd.append("--coach-v2")
    if keep_f16:
        cmd.append("--keep-f16")
    _run(cmd)
    volume.commit()
    return out_dir


@app.function(
    image=modern_image,
    gpu="L4",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 2,
)
def run_sft_student_l4(
    model: str = DEFAULT_STUDENT_MODEL,
    data: str = f"{VOL_MOUNT}/data/distilled_coach.jsonl",
    output_subdir: str = "sft_student_coach",
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 2e-5,
    include_ascii: bool = False,
    merge_and_save: bool = True,
) -> str:
    """Fine-tune a small browser-target student model (0.6B-0.8B) on L4."""
    return _exec_sft(
        model,
        data,
        output_subdir,
        epochs,
        batch_size,
        grad_accum,
        lr,
        include_ascii,
        merge_and_save,
    )


@app.function(
    image=onnx_image,
    cpu=4.0,
    memory=16384,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60,
)
def run_export_onnx(
    model: str = FALLBACK_STUDENT_MODEL,
    output_subdir: str = "onnx_webgpu_export",
    quant: str = "q4f16",
    opset: int = 17,
    upload_hf: str = "",
    dry_run: bool = False,
) -> str:
    """Export a merged student model to quantized Transformers.js v3 WebGPU ONNX."""
    os.makedirs(f"{VOL_MOUNT}/exports", exist_ok=True)
    os.makedirs(f"{VOL_MOUNT}/hf_cache", exist_ok=True)
    out_dir = f"{VOL_MOUNT}/exports/{output_subdir}"
    cmd = [
        "python",
        "scripts/export_onnx_webgpu.py",
        "--model",
        model,
        "--output",
        out_dir,
        "--quant",
        quant,
        "--opset",
        str(opset),
    ]
    if upload_hf:
        cmd.extend(["--upload-hf", upload_hf])
    if dry_run:
        cmd.append("--dry-run")
    _run(cmd)
    if not dry_run:
        volume.commit()
    return out_dir


def _exec_coach_benchmark(
    model: str,
    benchmark: str,
    output_subdir: str,
    limit: int = 0,
    use_tactical_facts: bool = True,
    batch_size: int = 16,
    max_rows: int = 0,
    base_model: str = "",
) -> str:
    """Shared batched Coach benchmark runner supporting merged models & PEFT LoRA adapters."""
    import json
    from datetime import datetime, timezone

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _ensure_installed()

    from chessfm.coach.coach_rewards import summarize_coach_eval
    from chessfm.data_generation.distill_open_teacher import (
        SYSTEM_PROMPT,
        _is_non_coaching_row,
        _resolve_tactical_facts,
        build_teacher_prompt,
        infer_task_type,
        strip_reasoning_blocks,
    )
    from chessfm.fens import read_jsonl

    bench_path = Path(benchmark)
    if not bench_path.is_absolute():
        bench_path = Path(REMOTE_REPO) / bench_path
    rows = [r for r in read_jsonl(bench_path) if r.get("fen") and not _is_non_coaching_row(r)]
    effective_limit = max_rows if max_rows > 0 else limit
    if effective_limit > 0:
        rows = rows[:effective_limit]

    model_path = Path(model)
    adapter_cfg_path = model_path / "adapter_config.json"
    if adapter_cfg_path.is_file():
        from peft import PeftModel

        adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
        resolved_base = base_model or str(adapter_cfg.get("base_model_name_or_path", ""))
        if not resolved_base:
            raise ValueError(
                f"PEFT adapter at {model} has no base_model_name_or_path; pass --base-model"
            )
        tok_src = model if (model_path / "tokenizer_config.json").is_file() else resolved_base
        tokenizer = AutoTokenizer.from_pretrained(tok_src)
        base_lm = AutoModelForCausalLM.from_pretrained(
            resolved_base,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        lm = PeftModel.from_pretrained(base_lm, model)
        if hasattr(lm, "merge_and_unload"):
            lm = lm.merge_and_unload()
    else:
        tokenizer = AutoTokenizer.from_pretrained(model)
        lm = AutoModelForCausalLM.from_pretrained(
            model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    lm.eval()

    start_t = time.monotonic()
    prepared_prompts: list[str] = []
    prepared_meta: list[dict] = []

    for row in rows:
        fen = row["fen"]
        task_type = infer_task_type(row)
        best_move = str(row.get("best_move_uci") or row.get("best_move") or "")
        tf = _resolve_tactical_facts(row) if use_tactical_facts else None

        if use_tactical_facts:
            # Always build grounded tactical-fact prompt; never reuse raw ungrounded row["messages"].
            prompt_row = {**row, "tactical_facts": tf} if tf is not None else row
            user_prompt = build_teacher_prompt(
                prompt_row,
                task_type=task_type,
                include_tactical_facts=True,
            )
            prompt_messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
        else:
            messages = row.get("messages")
            if isinstance(messages, list) and len(messages) >= 2:
                prompt_messages = [m for m in messages if m.get("role") != "assistant"]
            else:
                user_prompt = build_teacher_prompt(row, task_type=task_type)
                prompt_messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]

        try:
            prompt_str = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        prepared_prompts.append(prompt_str)
        prepared_meta.append(
            {
                "fen": fen,
                "task_type": task_type,
                "best_move": best_move,
                "student_move": str(row.get("student_move") or row.get("played_move_uci") or ""),
                "pv": row.get("pv") or row.get("principal_variation") or [],
                "cp_loss": row.get("cp_loss"),
                "tactical_facts": tf,
            }
        )

    eff_bs = max(1, int(batch_size))
    raw_responses: list[str] = []
    for start_idx in range(0, len(prepared_prompts), eff_bs):
        chunk_prompts = prepared_prompts[start_idx : start_idx + eff_bs]
        inputs = tokenizer(
            chunk_prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
        ).to(lm.device)
        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            gen_ids = lm.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        for seq in gen_ids:
            new_tokens = seq[input_len:]
            raw_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            raw_responses.append(strip_reasoning_blocks(raw_text))

    eval_rows = [
        {**meta, "response": resp} for meta, resp in zip(prepared_meta, raw_responses, strict=True)
    ]
    outputs_jsonl, summary = summarize_coach_eval(eval_rows)
    wall_s = round(time.monotonic() - start_t, 2)
    summary.update(
        {
            "model": model,
            "base_model": base_model or None,
            "benchmark": str(benchmark),
            "use_tactical_facts": bool(use_tactical_facts),
            "batch_size": eff_bs,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "wall_clock_seconds": wall_s,
        }
    )

    if output_subdir.startswith("/"):
        base_out = Path(output_subdir)
        out_jsonl_path = base_out.with_suffix(".jsonl")
        out_summary_path = base_out.parent / f"{base_out.stem}_summary.json"
    else:
        out_jsonl_path = Path(f"{VOL_MOUNT}/results/{output_subdir}.jsonl")
        out_summary_path = Path(f"{VOL_MOUNT}/results/{output_subdir}_summary.json")

    out_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl_path.open("w", encoding="utf-8") as fh:
        for item in outputs_jsonl:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    out_summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print(json.dumps(summary, indent=2))
    return str(out_summary_path)


@app.function(
    gpu="L4",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60,
)
def run_coach_benchmark_l4(
    model: str = FALLBACK_STUDENT_MODEL,
    benchmark: str = "data_generation/coaching_sample.jsonl",
    output_subdir: str = "coach_benchmark",
    limit: int = 0,
    use_tactical_facts: bool = True,
    batch_size: int = 16,
    max_rows: int = 0,
    base_model: str = "",
) -> str:
    """Generate batched coaching outputs on L4 (stable image) and score with V1/V2 + Anti-Slop."""
    return _exec_coach_benchmark(
        model=model,
        benchmark=benchmark,
        output_subdir=output_subdir,
        limit=limit,
        use_tactical_facts=use_tactical_facts,
        batch_size=batch_size,
        max_rows=max_rows,
        base_model=base_model,
    )


@app.function(
    image=modern_image,
    gpu="L4",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60,
)
def run_coach_benchmark_modern_l4(
    model: str = DEFAULT_STUDENT_MODEL,
    benchmark: str = "data_generation/coaching_sample.jsonl",
    output_subdir: str = "coach_benchmark",
    limit: int = 0,
    use_tactical_facts: bool = True,
    batch_size: int = 16,
    max_rows: int = 0,
    base_model: str = "",
) -> str:
    """Generate batched coaching outputs on L4 (modern image) and score with V1/V2 + Anti-Slop."""
    return _exec_coach_benchmark(
        model=model,
        benchmark=benchmark,
        output_subdir=output_subdir,
        limit=limit,
        use_tactical_facts=use_tactical_facts,
        batch_size=batch_size,
        max_rows=max_rows,
        base_model=base_model,
    )


@app.function(
    gpu="L4",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 2,
)
def run_coach_benchmark_batch_l4(jobs_json: str) -> str:
    """Execute multiple batched coach evaluations sequentially inside one warm L4 container."""
    import gc
    import json

    import torch

    jobs = json.loads(jobs_json)
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("jobs_json must be a non-empty JSON list of coach benchmark job dicts")
    outputs: list[str] = []
    for idx, job in enumerate(jobs, start=1):
        print(
            f"\n========== COACH BENCHMARK BATCH JOB {idx}/{len(jobs)}: "
            f"{job.get('output_subdir')} ==========\n",
            flush=True,
        )
        summary_path = _exec_coach_benchmark(**job)
        outputs.append(summary_path)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return json.dumps(outputs)


@app.function(
    gpu="A100-80GB",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 2,
)
def run_coach_benchmark_batch_a100(jobs_json: str) -> str:
    """Execute multiple high-batch coach evaluations sequentially on one warm A100-80GB."""
    import gc
    import json

    import torch

    jobs = json.loads(jobs_json)
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("jobs_json must be a non-empty JSON list of coach benchmark job dicts")
    outputs: list[str] = []
    for idx, job in enumerate(jobs, start=1):
        print(
            f"\n========== COACH BENCHMARK BATCH (A100) JOB {idx}/{len(jobs)}: "
            f"{job.get('output_subdir')} ==========\n",
            flush=True,
        )
        summary_path = _exec_coach_benchmark(**job)
        outputs.append(summary_path)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return json.dumps(outputs)


@app.function(
    gpu="A100-80GB",
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
    timeout=60 * 60 * 2,
)
def run_interp_suite_a100(output_subdir: str = "interp", resume: bool = False) -> str:
    """Run all 4 Mechanistic Interpretability experiments in one warm A100-80GB session."""
    _ensure_installed()
    out_dir = f"{VOL_MOUNT}/results/{output_subdir}"
    cmd = [
        "python",
        "scripts/run_interp_suite.py",
        "--output-dir",
        out_dir,
    ]
    if resume:
        cmd.append("--resume")
    _run(cmd)
    volume.commit()
    return out_dir


def _exec_pretrain(
    preset: str = "scale_50m",
    data_dir: str = f"{VOL_MOUNT}/data/chesspos64",
    output_subdir: str = "pretrain_chessformer",
    steps: int = 1000,
    batch_size: int = 256,
    lr: float = 3e-4,
    looped: bool = False,
    speed_probe: bool = False,
    compile_model: bool = False,
    compile_mode: str = "",
    optimizer: str = "",
    lr_muon: float | None = None,
    bias_type: str = "",
    loop_regime: str = "",
    injection_type: str = "",
    num_loops: int | None = None,
    warmup_steps: int | None = None,
    cooldown_steps: int | None = None,
    val_dir: str = "",
    val_every: int | None = None,
    log_every: int | None = None,
    save_every: int | None = None,
    seed: int | None = None,
    precision: str = "",
    resume: str = "",
    report_out: str = "",
    warmup_probe_steps: int | None = None,
    export_safetensors: str = "",
    export_ref_logits: str = "",
    metrics_jsonl: str = "",
    max_wall_minutes: float | None = None,
) -> str:
    """Shared Option A pretraining / K5 speed-probe runner on ``pretrain_image``."""
    _ensure_installed()
    out_dir = f"{VOL_MOUNT}/checkpoints/{output_subdir}"
    os.makedirs(out_dir, exist_ok=True)
    cmd = build_pretrain_cmd(
        preset=preset,
        data_dir=data_dir,
        output_dir=out_dir,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        looped=looped,
        speed_probe=speed_probe,
        compile_model=compile_model,
        compile_mode=compile_mode,
        optimizer=optimizer,
        lr_muon=lr_muon,
        bias_type=bias_type,
        loop_regime=loop_regime,
        injection_type=injection_type,
        num_loops=num_loops,
        warmup_steps=warmup_steps,
        cooldown_steps=cooldown_steps,
        val_dir=val_dir,
        val_every=val_every,
        log_every=log_every,
        save_every=save_every,
        seed=seed,
        precision=precision,
        resume=resume,
        report_out=report_out,
        warmup_probe_steps=warmup_probe_steps,
        export_safetensors=export_safetensors,
        export_ref_logits=export_ref_logits,
        metrics_jsonl=metrics_jsonl,
        max_wall_minutes=max_wall_minutes,
        python_bin="python",
    )
    _run(cmd)
    volume.commit()
    return out_dir


def _exec_pretrain_batch(jobs_json: str) -> list[dict]:
    """Run multiple Option A pretrain/probe jobs sequentially in one warm GPU container."""
    import json

    _ensure_installed()
    jobs = json.loads(jobs_json)
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("jobs_json must decode to a non-empty JSON list of CLI arg lists or dicts")

    results: list[dict] = []
    for idx, job in enumerate(jobs):
        t0 = time.monotonic()
        if isinstance(job, list):
            if not job:
                raise ValueError(f"Job {idx} CLI arg list must be non-empty")
            if job[0] == "python":
                cmd = [str(x) for x in job]
            else:
                cmd = ["python", "-m", "chessfm.chess_transformer.train", *[str(x) for x in job]]
            label = f"job_{idx}"
        elif isinstance(job, dict):
            job_kw = dict(job)
            label = str(job_kw.pop("name", f"job_{idx}"))
            output_subdir = str(job_kw.pop("output_subdir", f"pretrain_batch_{idx}"))
            out_dir = str(job_kw.pop("output_dir", f"{VOL_MOUNT}/checkpoints/{output_subdir}"))
            os.makedirs(out_dir, exist_ok=True)
            cmd = build_pretrain_cmd(output_dir=out_dir, python_bin="python", **job_kw)
        else:
            raise TypeError(f"Unsupported job entry type at index {idx}: {type(job)!r}")

        print(f"\n=== Warm Pretrain Batch [{idx + 1}/{len(jobs)}]: {label} ===", flush=True)
        _run(cmd)
        volume.commit()
        elapsed = round(time.monotonic() - t0, 2)
        results.append({"index": idx, "name": label, "elapsed_sec": elapsed, "status": "ok"})
    return results


@app.function(
    image=pretrain_image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=3600 * 6,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
)
def run_pretrain_l4(
    preset: str = "scale_50m",
    data_dir: str = f"{VOL_MOUNT}/data/chesspos64",
    output_subdir: str = "pretrain_chessformer",
    steps: int = 1000,
    batch_size: int = 256,
    lr: float = 3e-4,
    looped: bool = False,
    speed_probe: bool = False,
    compile_model: bool = False,
    compile_mode: str = "",
    optimizer: str = "",
    lr_muon: float | None = None,
    bias_type: str = "",
    loop_regime: str = "",
    injection_type: str = "",
    num_loops: int | None = None,
    warmup_steps: int | None = None,
    cooldown_steps: int | None = None,
    val_dir: str = "",
    val_every: int | None = None,
    log_every: int | None = None,
    save_every: int | None = None,
    seed: int | None = None,
    precision: str = "",
    resume: str = "",
    report_out: str = "",
    warmup_probe_steps: int | None = None,
    export_safetensors: str = "",
    export_ref_logits: str = "",
    metrics_jsonl: str = "",
    max_wall_minutes: float | None = None,
) -> str:
    """Run Option A pretraining micro-sweeps or K5 speed probes on Modal L4 ($30/mo Starter)."""
    return _exec_pretrain(
        preset=preset,
        data_dir=data_dir,
        output_subdir=output_subdir,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        looped=looped,
        speed_probe=speed_probe,
        compile_model=compile_model,
        compile_mode=compile_mode,
        optimizer=optimizer,
        lr_muon=lr_muon,
        bias_type=bias_type,
        loop_regime=loop_regime,
        injection_type=injection_type,
        num_loops=num_loops,
        warmup_steps=warmup_steps,
        cooldown_steps=cooldown_steps,
        val_dir=val_dir,
        val_every=val_every,
        log_every=log_every,
        save_every=save_every,
        seed=seed,
        precision=precision,
        resume=resume,
        report_out=report_out,
        warmup_probe_steps=warmup_probe_steps,
        export_safetensors=export_safetensors,
        export_ref_logits=export_ref_logits,
        metrics_jsonl=metrics_jsonl,
        max_wall_minutes=max_wall_minutes,
    )


@app.function(
    image=pretrain_image,
    gpu="H100",
    cpu=8.0,
    memory=32768,
    timeout=7200,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
)
def run_pretrain_h100(
    preset: str = "scale_50m",
    data_dir: str = f"{VOL_MOUNT}/data/chesspos64",
    output_subdir: str = "pretrain_chessformer",
    steps: int = 1000,
    batch_size: int = 512,
    lr: float = 3e-4,
    looped: bool = False,
    speed_probe: bool = False,
    compile_model: bool = False,
    compile_mode: str = "",
    optimizer: str = "",
    lr_muon: float | None = None,
    bias_type: str = "",
    loop_regime: str = "",
    injection_type: str = "",
    num_loops: int | None = None,
    warmup_steps: int | None = None,
    cooldown_steps: int | None = None,
    val_dir: str = "",
    val_every: int | None = None,
    log_every: int | None = None,
    save_every: int | None = None,
    seed: int | None = None,
    precision: str = "",
    resume: str = "",
    report_out: str = "",
    warmup_probe_steps: int | None = None,
    export_safetensors: str = "",
    export_ref_logits: str = "",
    metrics_jsonl: str = "",
    max_wall_minutes: float | None = None,
) -> str:
    """Run Option A dense/looped pretraining or K5 speed probes on Modal H100."""
    return _exec_pretrain(
        preset=preset,
        data_dir=data_dir,
        output_subdir=output_subdir,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        looped=looped,
        speed_probe=speed_probe,
        compile_model=compile_model,
        compile_mode=compile_mode,
        optimizer=optimizer,
        lr_muon=lr_muon,
        bias_type=bias_type,
        loop_regime=loop_regime,
        injection_type=injection_type,
        num_loops=num_loops,
        warmup_steps=warmup_steps,
        cooldown_steps=cooldown_steps,
        val_dir=val_dir,
        val_every=val_every,
        log_every=log_every,
        save_every=save_every,
        seed=seed,
        precision=precision,
        resume=resume,
        report_out=report_out,
        warmup_probe_steps=warmup_probe_steps,
        export_safetensors=export_safetensors,
        export_ref_logits=export_ref_logits,
        metrics_jsonl=metrics_jsonl,
        max_wall_minutes=max_wall_minutes,
    )


@app.function(
    image=pretrain_image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=3600 * 6,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
)
def run_pretrain_batch_l4(jobs_json: str) -> list[dict]:
    """Run a multi-arm K1-K4 sweep inside a single warm L4 container."""
    return _exec_pretrain_batch(jobs_json)


@app.function(
    image=pretrain_image,
    gpu="H100",
    cpu=8.0,
    memory=32768,
    timeout=7200,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
)
def run_pretrain_batch_h100(jobs_json: str) -> list[dict]:
    """Run a multi-arm K4/K5 sweep inside a single warm H100 container."""
    return _exec_pretrain_batch(jobs_json)


@app.function(
    image=pretrain_image,
    gpu="H100",
    cpu=8.0,
    memory=32768,
    timeout=12 * 60,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
)
def run_pln_r8_train_h100(
    init_from: str = f"{VOL_MOUNT}/checkpoints/prod_h100_loop_50m/loop_50m.safetensors",
    output_subdir: str = "prod_loop_50m_pln",
    steps: int = 2500,
    batch_size: int = 256,
    lr: float = 1.5e-4,
    warmup_steps: int = 150,
    cooldown_steps: int = 650,
    horizon_sampling: str = "pln",
    horizon_choices: str = "",
    min_train_loops: int = 4,
    max_train_loops: int = 16,
    pln_mean_loops: float = 11.5,
    pln_sigma: float = 0.45,
    deep_sup_weight: float = 0.5,
    ouro_beta: float = 0.02,
    shard_start: int = 16,
    max_wall_minutes: float = 7.5,
    seed: int = 2026,
) -> str:
    """Run LoopChess-50M continuous PLN [4..16] fine-tune on H100 (hard 12m timeout)."""
    import json

    t_start = time.monotonic()
    _ensure_installed()

    ckpt_dir = f"{VOL_MOUNT}/checkpoints/{output_subdir}"
    os.makedirs(ckpt_dir, exist_ok=True)

    puzzles_csv = "/tmp/deepmind_puzzles.csv"
    from chessfm.eval.puzzles import download_deepmind_puzzles

    download_deepmind_puzzles(puzzles_csv)
    print(f"[pln-r8-train] DeepMind puzzles ready at {puzzles_csv}", flush=True)

    pln_safetensors = f"{ckpt_dir}/loop_50m_pln.safetensors"
    train_report_path = f"{ckpt_dir}/train_report.json"
    metrics_jsonl_path = f"{ckpt_dir}/metrics.jsonl"

    train_cmd = [
        "python",
        "-m",
        "chessfm.chess_transformer.train",
        "--preset",
        "loop_50m",
        "--looped",
        "--loop-regime",
        "ouro_halt",
        "--num-loops",
        "8",
        "--init-from",
        init_from,
        "--data-dir",
        f"{VOL_MOUNT}/data/chesspos64",
        "--shard-start",
        str(shard_start),
        "--exclude-puzzles-csv",
        puzzles_csv,
        "--output-dir",
        ckpt_dir,
        "--steps",
        str(steps),
        "--batch-size",
        str(batch_size),
        "--optimizer",
        "adamw",
        "--lr",
        str(lr),
        "--weight-decay",
        "0.01",
        "--warmup-steps",
        str(warmup_steps),
        "--cooldown-steps",
        str(cooldown_steps),
        "--precision",
        "bf16",
        "--compile",
        "--compile-mode",
        "default",
        "--horizon-sampling",
        horizon_sampling,
        "--min-train-loops",
        str(min_train_loops),
        "--max-train-loops",
        str(max_train_loops),
        "--pln-mean-loops",
        str(pln_mean_loops),
        "--pln-sigma",
        str(pln_sigma),
        "--deep-sup-weight",
        str(deep_sup_weight),
        "--ouro-beta",
        str(ouro_beta),
        "--val-every",
        "500",
        "--val-batches",
        "40",
        "--log-every",
        "50",
        "--save-every",
        "1000",
        "--seed",
        str(seed),
        "--max-wall-minutes",
        str(max_wall_minutes),
        "--export-safetensors",
        pln_safetensors,
        "--report-out",
        train_report_path,
        "--metrics-jsonl",
        metrics_jsonl_path,
    ]
    if horizon_choices:
        train_cmd.extend(["--horizon-choices", horizon_choices])
    _run(train_cmd)
    elapsed_sec = round(time.monotonic() - t_start, 2)
    meta = {
        "stage": "train",
        "elapsed_sec": elapsed_sec,
        "est_gpu_cost_usd_at_3_95_hr": round((elapsed_sec / 3600.0) * 3.95, 4),
        "est_allin_cost_usd_at_4_58_hr": round((elapsed_sec / 3600.0) * 4.58, 4),
        "ckpt_dir": ckpt_dir,
        "pln_safetensors": pln_safetensors,
        "train_report_path": train_report_path,
    }
    Path(f"{ckpt_dir}/modal_train_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    volume.commit()
    return json.dumps(meta, indent=2)


@app.function(
    image=pretrain_image,
    gpu="H100",
    cpu=8.0,
    memory=32768,
    timeout=10 * 60,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
)
def run_pln_r8_eval_h100(
    baseline_ckpt: str = f"{VOL_MOUNT}/checkpoints/prod_h100_loop_50m/loop_50m.safetensors",
    pln_ckpt: str = f"{VOL_MOUNT}/checkpoints/prod_loop_50m_pln/loop_50m_pln.safetensors",
    results_subdir: str = "phase2_pln_r8",
    val_max_positions: int = 20_000,
    puzzles_limit: int = 10_000,
) -> str:
    """Run controlled Before-vs-After E7 + DeepMind 10K Puzzles + Mech Interp on H100 (10m cap)."""
    import json

    t_start = time.monotonic()
    _ensure_installed()

    eval_dir = f"{VOL_MOUNT}/results/{results_subdir}"
    os.makedirs(eval_dir, exist_ok=True)
    puzzles_csv = "/tmp/deepmind_puzzles.csv"
    from chessfm.eval.puzzles import download_deepmind_puzzles

    download_deepmind_puzzles(puzzles_csv)

    eval_cmd = [
        "python",
        "scripts/eval_pln_r8_compare.py",
        "--baseline-ckpt",
        baseline_ckpt,
        "--pln-ckpt",
        pln_ckpt,
        "--preset",
        "loop_50m",
        "--loop-regime",
        "ouro_halt",
        "--val-shard",
        f"{VOL_MOUNT}/data/chesspos64/val_shard.bin",
        "--val-max-positions",
        str(val_max_positions),
        "--eval-data",
        "data_generation/eval_benchmark_200.jsonl",
        "--puzzles-csv",
        puzzles_csv,
        "--puzzles-limit",
        str(puzzles_limit),
        "--loops",
        "1,2,4,8,12,16,24,32,64",
        "--puzzle-loops-pln",
        "1,4,8,12,16,32",
        "--puzzle-loops-base",
        "8,16,32",
        "--interp-loops",
        "32",
        "--interp-max-per-group",
        "32",
        "--batch-size",
        "256",
        "--puzzle-batch-size",
        "512",
        "--output-dir",
        eval_dir,
        "--device",
        "cuda",
    ]
    _run(eval_cmd)
    elapsed_sec = round(time.monotonic() - t_start, 2)
    meta = {
        "stage": "eval",
        "elapsed_sec": elapsed_sec,
        "est_gpu_cost_usd_at_3_95_hr": round((elapsed_sec / 3600.0) * 3.95, 4),
        "est_allin_cost_usd_at_4_58_hr": round((elapsed_sec / 3600.0) * 4.58, 4),
        "eval_dir": eval_dir,
    }
    Path(f"{eval_dir}/modal_eval_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    volume.commit()
    return json.dumps(meta, indent=2)


@app.function(
    image=pretrain_image,
    gpu="H100",
    cpu=8.0,
    memory=32768,
    timeout=25 * 60,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
)
def run_pln_r8_h100(
    init_from: str = f"{VOL_MOUNT}/checkpoints/prod_h100_loop_50m/loop_50m.safetensors",
    output_subdir: str = "prod_loop_50m_pln",
    results_subdir: str = "phase2_pln_r8",
    steps: int = 2500,
    batch_size: int = 256,
    lr: float = 1.5e-4,
    warmup_steps: int = 150,
    cooldown_steps: int = 650,
    horizon_sampling: str = "pln",
    horizon_choices: str = "",
    min_train_loops: int = 4,
    max_train_loops: int = 16,
    pln_mean_loops: float = 11.5,
    pln_sigma: float = 0.45,
    deep_sup_weight: float = 0.5,
    ouro_beta: float = 0.02,
    shard_start: int = 16,
    max_wall_minutes: float = 14.0,
    val_max_positions: int = 20_000,
    puzzles_limit: int = 10_000,
    seed: int = 2026,
) -> str:
    """Run LoopChess-50M randomized-horizon PLN fine-tune + before/after eval in one H100 job."""
    import json

    t_total_start = time.monotonic()
    train_meta = json.loads(
        run_pln_r8_train_h100.local(
            init_from=init_from,
            output_subdir=output_subdir,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            warmup_steps=warmup_steps,
            cooldown_steps=cooldown_steps,
            horizon_sampling=horizon_sampling,
            horizon_choices=horizon_choices,
            min_train_loops=min_train_loops,
            max_train_loops=max_train_loops,
            pln_mean_loops=pln_mean_loops,
            pln_sigma=pln_sigma,
            deep_sup_weight=deep_sup_weight,
            ouro_beta=ouro_beta,
            shard_start=shard_start,
            max_wall_minutes=max_wall_minutes,
            seed=seed,
        )
    )
    eval_meta = json.loads(
        run_pln_r8_eval_h100.local(
            baseline_ckpt=init_from,
            pln_ckpt=train_meta["pln_safetensors"],
            results_subdir=results_subdir,
            val_max_positions=val_max_positions,
            puzzles_limit=puzzles_limit,
        )
    )
    total_elapsed_sec = round(time.monotonic() - t_total_start, 2)
    meta = {
        "train": train_meta,
        "eval": eval_meta,
        "total_elapsed_sec": total_elapsed_sec,
        "est_gpu_cost_usd_at_3_95_hr": round((total_elapsed_sec / 3600.0) * 3.95, 4),
        "est_allin_cost_usd_at_4_58_hr": round((total_elapsed_sec / 3600.0) * 4.58, 4),
    }
    return json.dumps(meta, indent=2)


@app.function(
    image=pretrain_image,
    gpu="H100",
    cpu=8.0,
    memory=32768,
    timeout=18 * 60,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
)
def run_loop1m_train_h100(
    output_subdir: str = "prod_loop_1m",
    init_from: str = "",
    shard_start: int = 0,
    steps: int = 38_086,
    batch_size: int = 4096,
    lr_muon: float = 0.02,
    lr_adamw: float = 1.5e-3,
    warmup_steps: int = 200,
    cooldown_steps: int = 1200,
    deep_sup_weight: float = 0.5,
    ouro_beta: float = 0.05,
    val_every: int = 1000,
    cooldown_wall_minutes: float = 12.0,
    max_wall_minutes: float = 15.0,
    seed: int = 42,
) -> str:
    """Train LoopChess-1M (928,291 params, ouro_halt, R=8) on ChessPos64 shards on H100."""
    import concurrent.futures
    import json
    import shutil

    t_start = time.monotonic()
    _ensure_installed()

    ckpt_dir = f"{VOL_MOUNT}/checkpoints/{output_subdir}"
    os.makedirs(ckpt_dir, exist_ok=True)

    # Stage ChessPos64 shards sequentially to local NVMe /tmp if space permits to avoid FUSE stalls
    src_data_dir = Path(f"{VOL_MOUNT}/data/chesspos64")
    train_data_dir = str(src_data_dir)
    free_tmp = shutil.disk_usage("/tmp").free
    if free_tmp > 15 * 1024**3:
        local_data = Path("/tmp/chesspos64")
        local_data.mkdir(parents=True, exist_ok=True)
        src_bins = sorted(src_data_dir.glob("*.bin"))
        t_cp = time.monotonic()

        def _copy_one(src: Path) -> None:
            dst = local_data / src.name
            if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
                shutil.copyfile(src, dst)

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(_copy_one, src_bins))
        train_data_dir = str(local_data)
        print(
            f"[loop1m-h100-train] Staged {len(src_bins)} shards to {local_data} "
            f"in {time.monotonic() - t_cp:.1f}s (free /tmp={free_tmp / 1024**3:.1f} GB)",
            flush=True,
        )

    puzzles_csv = "/tmp/deepmind_puzzles.csv"
    from chessfm.eval.puzzles import download_deepmind_puzzles

    download_deepmind_puzzles(puzzles_csv)
    print(f"[loop1m-h100-train] DeepMind puzzles ready at {puzzles_csv}", flush=True)

    loop1m_safetensors = f"{ckpt_dir}/loop_1m.safetensors"
    ref_logits_path = f"{ckpt_dir}/ref_logits.json"
    train_report_path = f"{ckpt_dir}/train_report.json"
    metrics_jsonl_path = f"{ckpt_dir}/metrics.jsonl"

    eff_cd_wall = (
        cooldown_wall_minutes
        if cooldown_wall_minutes < max_wall_minutes
        else round(max_wall_minutes * 0.8, 2)
    )

    train_cmd = [
        "python",
        "-m",
        "chessfm.chess_transformer.train",
        "--preset",
        "loop_1m",
        "--looped",
        "--loop-regime",
        "ouro_halt",
        "--num-loops",
        "8",
        "--data-dir",
        train_data_dir,
        "--shard-start",
        str(shard_start),
        "--exclude-puzzles-csv",
        puzzles_csv,
        "--output-dir",
        ckpt_dir,
        "--steps",
        str(steps),
        "--batch-size",
        str(batch_size),
        "--optimizer",
        "muon",
        "--lr-muon",
        str(lr_muon),
        "--lr-adamw",
        str(lr_adamw),
        "--weight-decay",
        "0.01",
        "--warmup-steps",
        str(warmup_steps),
        "--cooldown-steps",
        str(cooldown_steps),
        "--deep-sup-weight",
        str(deep_sup_weight),
        "--ouro-beta",
        str(ouro_beta),
        "--precision",
        "bf16",
        "--compile",
        "--compile-mode",
        "default",
        "--val-every",
        str(val_every),
        "--val-batches",
        "5",
        "--log-every",
        "100",
        "--save-every",
        "2000",
        "--seed",
        str(seed),
        "--cooldown-wall-minutes",
        str(eff_cd_wall),
        "--max-wall-minutes",
        str(max_wall_minutes),
        "--export-safetensors",
        loop1m_safetensors,
        "--export-ref-logits",
        ref_logits_path,
        "--report-out",
        train_report_path,
        "--metrics-jsonl",
        metrics_jsonl_path,
    ]
    if init_from:
        train_cmd.extend(["--init-from", init_from])
    _run(train_cmd)

    # Ensure loop_1m.safetensors matches best.safetensors if best strictly beat final val_loss,
    # and keep ref_logits.json synchronized with the exact exported loop_1m.safetensors.
    selected_source = "final"
    best_path = Path(f"{ckpt_dir}/best.safetensors")
    report_file = Path(train_report_path)
    if best_path.is_file() and report_file.is_file():
        rep = json.loads(report_file.read_text(encoding="utf-8"))
        best_vl = rep.get("best_val_loss")
        final_vl = rep.get("final_val_loss")
        if (
            isinstance(best_vl, (int, float))
            and isinstance(final_vl, (int, float))
            and best_vl < final_vl - 1e-6
        ):
            shutil.copy2(best_path, loop1m_safetensors)
            selected_source = "best"
            from chessfm.chess_transformer.train import export_model_ref_logits
            from chessfm.engine.uci import load_chess_transformer_checkpoint

            best_model = load_chess_transformer_checkpoint(
                loop1m_safetensors,
                preset="loop_1m",
                looped=True,
                loop_regime="ouro_halt",
                device="cuda",
                strict=True,
            )
            export_model_ref_logits(best_model, ref_logits_path, num_loops=8)
            print(
                f"[loop1m-h100-train] Copied best.safetensors (val_loss={best_vl:.4f} < "
                f"final={final_vl:.4f}) -> loop_1m.safetensors and refreshed ref_logits.json",
                flush=True,
            )

    elapsed_sec = round(time.monotonic() - t_start, 2)
    meta = {
        "stage": "train",
        "preset": "loop_1m",
        "selected_source": selected_source,
        "elapsed_sec": elapsed_sec,
        "est_gpu_cost_usd_at_3_95_hr": round((elapsed_sec / 3600.0) * 3.95, 4),
        "est_allin_cost_usd_at_4_58_hr": round((elapsed_sec / 3600.0) * 4.58, 4),
        "ckpt_dir": ckpt_dir,
        "loop1m_safetensors": loop1m_safetensors,
        "ref_logits_path": ref_logits_path,
        "train_report_path": train_report_path,
    }
    Path(f"{ckpt_dir}/modal_train_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    volume.commit()
    return json.dumps(meta, indent=2)


@app.function(
    image=pretrain_image,
    gpu="H100",
    cpu=8.0,
    memory=32768,
    timeout=10 * 60,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
)
def run_loop1m_eval_h100(
    loop1m_ckpt: str = f"{VOL_MOUNT}/checkpoints/prod_loop_1m/loop_1m.safetensors",
    train_report: str = f"{VOL_MOUNT}/checkpoints/prod_loop_1m/train_report.json",
    scale50m_ckpt: str = f"{VOL_MOUNT}/checkpoints/prod_h100_scale_50m/scale_50m.safetensors",
    loop50m_ckpt: str = f"{VOL_MOUNT}/checkpoints/prod_h100_loop_50m/loop_50m.safetensors",
    eval_dir: str = f"{VOL_MOUNT}/checkpoints/prod_loop_1m/eval",
    val_max_positions: int = 20_000,
    puzzles_limit: int = 10_000,
) -> str:
    """Run LoopChess-1M 10K puzzles, E7 sweeps, Mech Interp, and Cross-Scale Plato's Key on H100."""
    import json

    t_start = time.monotonic()
    _ensure_installed()
    os.makedirs(eval_dir, exist_ok=True)

    puzzles_csv = "/tmp/deepmind_puzzles.csv"
    from chessfm.eval.puzzles import download_deepmind_puzzles

    download_deepmind_puzzles(puzzles_csv)

    eval_cmd = [
        "python",
        "scripts/eval_loop1m_suite.py",
        "--loop1m-ckpt",
        loop1m_ckpt,
        "--train-report",
        train_report,
        "--scale50m-ckpt",
        scale50m_ckpt,
        "--loop50m-ckpt",
        loop50m_ckpt,
        "--val-shard",
        f"{VOL_MOUNT}/data/chesspos64/val_shard.bin",
        "--eval-data",
        "data_generation/eval_benchmark_200.jsonl",
        "--puzzles-csv",
        puzzles_csv,
        "--puzzles-limit",
        str(puzzles_limit),
        "--puzzle-loops",
        "1,2,4,8,12,16,32",
        "--val-loops",
        "1,2,4,8,12,16,24,32,64",
        "--val-max-positions",
        str(val_max_positions),
        "--batch-size",
        "512",
        "--puzzle-batch-size",
        "1024",
        "--pk-n-fit",
        "2000",
        "--pk-n-test",
        "500",
        "--pk-seed",
        "42",
        "--output-dir",
        eval_dir,
        "--device",
        "cuda",
    ]
    _run(eval_cmd)

    elapsed_sec = round(time.monotonic() - t_start, 2)
    meta = {
        "stage": "eval",
        "preset": "loop_1m",
        "elapsed_sec": elapsed_sec,
        "est_gpu_cost_usd_at_3_95_hr": round((elapsed_sec / 3600.0) * 3.95, 4),
        "est_allin_cost_usd_at_4_58_hr": round((elapsed_sec / 3600.0) * 4.58, 4),
        "eval_dir": eval_dir,
    }
    Path(f"{eval_dir}/modal_eval_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    volume.commit()
    return json.dumps(meta, indent=2)


@app.function(
    image=shard_pack_image,
    cpu=16.0,
    memory=32768,
    timeout=3600 * 2,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
)
def run_pack_shards(
    output_subdir: str = "chesspos64",
    max_positions: int = 156_000_000,
    shard_size: int = 1_000_000,
    min_depth: int = 10,
    parquet_start: int = 0,
    parquet_end: int = 0,
    start_shard: int = 0,
    workers: int = 14,
    cache_dir: str = "/tmp/pq_cache",
    cleanup_parquet: bool = True,
    uniform_per_file: bool = True,
    val_positions: int = 0,
    val_subdir: str = "chesspos64_val",
    kaggle_dataset: str = "",
    upload_kaggle: bool = False,
    kaggle_version: bool = False,
    dry_run: bool = False,
) -> str:
    """Pack Lichess evaluations into ChessPos64 shards on Modal CPU (+ optional Kaggle upload)."""
    _ensure_installed()
    out_dir = f"{VOL_MOUNT}/data/{output_subdir}"
    os.makedirs(out_dir, exist_ok=True)
    val_dir = f"{VOL_MOUNT}/data/{val_subdir}" if val_positions > 0 else ""
    if val_dir:
        os.makedirs(val_dir, exist_ok=True)
    cmd = build_pack_shards_cmd(
        output_dir=out_dir,
        max_positions=max_positions,
        shard_size=shard_size,
        min_depth=min_depth,
        parquet_start=parquet_start,
        parquet_end=parquet_end,
        start_shard=start_shard,
        workers=workers,
        cache_dir=cache_dir,
        cleanup_parquet=cleanup_parquet,
        uniform_per_file=uniform_per_file,
        val_positions=val_positions,
        val_dir=val_dir,
        kaggle_dataset=kaggle_dataset,
        upload_kaggle=upload_kaggle,
        kaggle_version=kaggle_version,
        dry_run=dry_run,
        python_bin="python",
    )
    _run(cmd)
    volume.commit()
    return out_dir


@app.function(
    image=shard_pack_image,
    cpu=2.0,
    memory=4096,
    timeout=3600 * 2,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
)
def run_upload_kaggle(
    data_subdir: str = "chesspos64",
    kaggle_dataset: str = "",
    kaggle_version: bool = False,
    message: str = "Upload verified ChessPos64 shards",
    dry_run: bool = False,
) -> str:
    """Upload packed ChessPos64 shards from Modal Volume to a Kaggle Private Dataset."""
    if not kaggle_dataset:
        raise ValueError("run_upload_kaggle requires a non-empty kaggle_dataset (<owner>/<slug>)")
    _ensure_installed()
    data_dir = data_subdir if data_subdir.startswith("/") else f"{VOL_MOUNT}/data/{data_subdir}"
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Shard directory does not exist on Modal volume: {data_dir}")

    import sys as _sys

    scripts_dir = str(Path(REMOTE_REPO) / "scripts")
    if scripts_dir not in _sys.path:
        _sys.path.insert(0, scripts_dir)
    import pack_lichess_shards

    pack_lichess_shards.upload_to_kaggle_dataset(
        data_dir,
        kaggle_dataset,
        is_new=not kaggle_version,
        message=message,
        dry_run=dry_run,
    )
    return f"{kaggle_dataset} <- {data_dir}"


@app.function(
    image=onnx_image,
    cpu=4.0,
    memory=16384,
    timeout=3600 * 2,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
)
def run_export_chessformer_onnx(
    checkpoint: str,
    output_subdir: str = "chessformer_onnx",
    preset: str = "loop_50m",
    looped: bool = False,
    loop_regime: str = "",
    quant: str = "q4f16",
    verify_ort: bool = True,
    report_out: str = "",
) -> str:
    """Export trained ChessTransformer / LoopChessTransformer weights to WebGPU ONNX."""
    _ensure_installed()
    out_dir = f"{VOL_MOUNT}/exports/{output_subdir}"
    os.makedirs(out_dir, exist_ok=True)
    cmd = build_export_chessformer_onnx_cmd(
        checkpoint=checkpoint,
        output_dir=out_dir,
        preset=preset,
        looped=looped,
        loop_regime=loop_regime,
        quant=quant,
        verify_ort=verify_ort,
        report_out=report_out or f"{out_dir}/onnx_export_report.json",
        python_bin="python",
    )
    _run(cmd)
    volume.commit()
    return out_dir


@app.function(
    image=pretrain_image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=3600 * 4,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
)
def run_v2_eval_interp_l4(
    checkpoint: str,
    output_subdir: str = "v2_eval_interp",
    preset: str = "loop_50m",
    looped: bool = False,
    loop_regime: str = "",
    eval_data: str = "",
    loops: str = "1,2,4,8,16,32,64",
    run_e7: bool = True,
    run_interp: bool = True,
    run_sf_match: bool = False,
    sf_games: int = 20,
    sf_elo: int = 1500,
    ref_logits: str = "",
) -> str:
    """Run Stage D Gate K6 / E7 loop extrapolation / Stockfish match / looped mech-interp on L4."""
    _ensure_installed()
    out_dir = f"{VOL_MOUNT}/results/{output_subdir}"
    os.makedirs(out_dir, exist_ok=True)
    cmd = build_v2_eval_interp_cmd(
        checkpoint=checkpoint,
        output_dir=out_dir,
        preset=preset,
        looped=looped,
        loop_regime=loop_regime,
        eval_data=eval_data,
        loops=loops,
        run_e7=run_e7,
        run_interp=run_interp,
        run_sf_match=run_sf_match,
        sf_games=sf_games,
        sf_elo=sf_elo,
        device="auto",
        ref_logits=ref_logits,
        python_bin="python",
    )
    _run(cmd)
    volume.commit()
    return out_dir


@app.function(
    image=pretrain_image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=3600,
    volumes={VOL_MOUNT: volume},
    secrets=_SECRETS,
)
def run_v2_eval_batch_l4(jobs_json: str) -> str:
    """Run a batch of Stage D v2 eval/match/mech-interp jobs sequentially on one warm L4."""
    import json

    _ensure_installed()
    jobs = json.loads(jobs_json)
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("jobs_json must be a non-empty JSON list of job objects")

    results: list[dict] = []
    for idx, job in enumerate(jobs):
        name = str(job.get("name", f"job_{idx}"))
        args = [str(a) for a in job.get("args", [])]
        if not args:
            raise ValueError(f"Job {name!r} is missing non-empty 'args' list")
        cmd = ["python", "scripts/run_v2_eval_and_interp.py", *args]
        print(f"\n=== [{idx + 1}/{len(jobs)}] Stage D Batch Job: {name} ===", flush=True)
        t0 = time.monotonic()
        _run(cmd)
        elapsed = round(time.monotonic() - t0, 2)
        volume.commit()
        results.append({"name": name, "elapsed_sec": elapsed, "status": "ok"})

    return json.dumps(results, indent=2)


@app.local_entrypoint()
def main(
    task: str = "smoke-pipeline",
    model: str = "",
    track: str = "",
    use_official_gemma: bool = False,
    data: str = "data_generation/sft_train.jsonl",
    stage: int = 0,
    steps: int = 200,
    epochs: int = 3,
    games: int = 20,
    stockfish_level: int = 1,
    random_opponent: bool = False,
    include_ascii: bool = False,
    include_piece_list: bool = False,
    include_legal_moves: bool = False,
    enable_thinking: bool = True,
    decoding_mode: str = "strict",
    openings: str = "",
    maia_elo: int = 0,
    opponent_depth: int = 0,
    benchmark: str = "data_generation/eval_benchmark.jsonl",
    positions: str = "",
    max_positions: int = 0,
    skip_probes: bool = False,
    quant: str = "q4_k_m",
    family: str = "gemma4",
    output_subdir: str = "",
    limit: int = 0,
    max_attempts: int = 3,
    local_dir: str = "",
    repo_id: str = "",
    repo_type: str = "model",
    path_in_repo: str = "",
    commit_message: str = "Upload ChessFM artifacts",
    dry_run: bool = False,
    workers: int = 24,
    opset: int = 17,
    gpu: str = "l4",
    lora_r: int = 16,
    lora_alpha: int = 0,
    all_linear: bool = True,
    full_ft: bool = False,
    optim: str = "",
    packing: bool = False,
    lr: float = 0.0,
    batch_size: int = 0,
    grad_accum: int = 0,
    num_generations: int = 0,
    reward_mode: str = "legacy",
    beta: float = -1.0,
    epsilon: float = -1.0,
    epsilon_high: float = -1.0,
    loss_type: str = "",
    scale_rewards: bool = True,
    filter_zero_variance: bool = False,
    puzzles: str = "",
    chessqa: str = "",
    english_forgetting: str = "",
    depth: int = 0,
    coaching_jsonl: str = "",
    output: str = "",
    stockfish_elo: int = 0,
    manifest_output: str = "",
    seed: int = -1,
    num_iterations: int = 0,
    checkpoint_every: int = 0,
    resume: bool = True,
    temperature: float = -1.0,
    avoid_repetition: bool = False,
    private: bool = True,
    raw_output: str = "",
    num_puzzles: int = 200,
    k: int = 8,
    top_p: float = 0.95,
    max_prompt_length: int = 0,
    max_completion_length: int = 0,
    use_tactical_facts: bool = True,
    max_rows: int = 0,
    base_model: str = "",
    coach_v2: bool = False,
    keep_f16: bool = False,
    out_dir: str = "",
    eval_workers: int = 32,
    skip_coach: bool = False,
    sft_resume: bool = False,
    jobs_json: str = "",
    preset: str = "scale_50m",
    shard_size: int = 1_000_000,
    min_depth: int = 10,
    parquet_start: int = 0,
    parquet_end: int = 0,
    start_shard: int = 0,
    kaggle_dataset: str = "",
    upload_kaggle: bool = False,
    kaggle_version: bool = False,
    compile_model: bool = False,
    compile_mode: str = "",
    optimizer: str = "",
    lr_muon: float = 0.0,
    bias_type: str = "",
    loop_regime: str = "",
    injection_type: str = "",
    num_loops: int = 0,
    warmup_steps: int = -1,
    cooldown_steps: int = -1,
    val_dir: str = "",
    val_every: int = 0,
    log_every: int = 0,
    save_every: int = -1,
    precision: str = "",
    resume_from: str = "",
    report_out: str = "",
    warmup_probe_steps: int = -1,
    export_safetensors: str = "",
    export_ref_logits: str = "",
    metrics_jsonl: str = "",
    max_wall_minutes: float = 0.0,
    spawn: bool = False,
    pack_workers: int = 14,
    cache_dir: str = "/tmp/pq_cache",
    cleanup_parquet: bool = True,
    uniform_per_file: bool = True,
    val_positions: int = 0,
    val_subdir: str = "chesspos64_val",
    looped: bool = False,
    loops: str = "1,2,4,8,16,32,64",
    run_e7: bool = True,
    run_interp: bool = True,
    run_sf_match: bool = False,
    sf_games: int = 20,
    sf_elo: int = 1500,
    ref_logits: str = "",
) -> None:
    gpu_tier = gpu.strip().lower()
    if gpu_tier not in {"l4", "a100", "h100"}:
        raise ValueError(f"Unknown --gpu {gpu!r}. Choose from: l4, a100, h100")

    resolved_model = resolve_track_model(
        model=model, track=track, use_official_gemma=use_official_gemma
    )
    use_modern = requires_modern_stack(resolved_model)
    if gpu_tier == "h100":
        h100_tasks = {
            "sft",
            "pretrain-chessformer",
            "pretrain-loopchess",
            "pretrain-batch",
            "k5-speed-probe",
            "pln-r8-experiment",
            "pln-r8-train",
            "pln-r8-eval",
            "loop1m-h100-train",
            "loop1m-h100-eval",
        }
        if task not in h100_tasks:
            raise ValueError(
                f"--gpu h100 is only supported for tasks {sorted(h100_tasks)} "
                f"(got --task {task!r})."
            )
        if use_modern:
            raise ValueError(
                f"--gpu h100 uses the legacy TRL image and does not support modern-stack "
                f"model {resolved_model!r}. Use --gpu l4 for modern tracks."
            )
    elif gpu_tier == "a100":
        a100_tasks = {"sft", "grpo", "grpo-batch", "coach-benchmark-batch", "smoke-pipeline"}
        if task not in a100_tasks:
            raise ValueError(
                f"--gpu a100 is only supported for tasks {sorted(a100_tasks)} "
                f"(got --task {task!r}). Use --gpu l4 for this task."
            )
        if use_modern:
            raise ValueError(
                f"--gpu a100 uses the legacy TRL image and does not support modern-stack "
                f"model {resolved_model!r}. Use --gpu l4 for modern tracks."
            )

    if gpu_tier == "h100":
        sft_fn = run_sft_h100
    elif gpu_tier == "a100":
        sft_fn = run_sft_a100
    else:
        sft_fn = run_sft_modern if use_modern else run_sft

    if gpu_tier == "a100":
        grpo_fn = run_grpo_a100
    else:
        grpo_fn = run_grpo_modern if use_modern else run_grpo

    eval_fn = run_eval_modern if use_modern else run_eval
    static_eval_fn = run_static_eval_modern if use_modern else run_static_eval

    if task == "sft":
        sft_kwargs: dict = {
            "model": resolved_model,
            "data": data,
            "output_subdir": output_subdir or "sft_baseline",
            "epochs": epochs,
            "include_ascii": include_ascii,
            "include_piece_list": include_piece_list,
            "include_legal_moves": include_legal_moves,
            "merge_and_save": not full_ft,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "all_linear": all_linear,
            "full_ft": full_ft,
            "packing": packing,
        }
        if lr > 0:
            sft_kwargs["lr"] = lr
        if batch_size > 0:
            sft_kwargs["batch_size"] = batch_size
        if grad_accum > 0:
            sft_kwargs["grad_accum"] = grad_accum
        if optim:
            sft_kwargs["optim"] = optim
        if sft_resume:
            sft_kwargs["resume"] = True
        ckpt = sft_fn.remote(**sft_kwargs)
        print(f"SFT checkpoint saved to Modal volume: {ckpt}")
    elif task == "sft-student":
        ckpt = run_sft_student_l4.remote(
            model=resolved_model,
            data=data
            if data != "data_generation/sft_train.jsonl"
            else f"{VOL_MOUNT}/data/distilled_coach.jsonl",
            output_subdir=output_subdir or "sft_student_coach",
            epochs=epochs,
            include_ascii=include_ascii,
            merge_and_save=True,
        )
        print(f"Student SFT merged checkpoint saved to Modal volume: {ckpt}")
    elif task == "grpo":
        grpo_kwargs: dict = {
            "model": resolved_model,
            "stage": stage,
            "steps": steps,
            "output_subdir": output_subdir or f"grpo_stage{stage}",
            "include_ascii": include_ascii,
            "include_piece_list": include_piece_list,
            "include_legal_moves": include_legal_moves,
            "positions": positions,
            "merge_and_save": not full_ft,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "all_linear": all_linear,
            "full_ft": full_ft,
            "reward_mode": reward_mode,
            "scale_rewards": scale_rewards,
            "filter_zero_variance": filter_zero_variance,
        }
        if max_positions > 0:
            grpo_kwargs["max_positions"] = max_positions
        if num_generations > 0:
            grpo_kwargs["num_generations"] = num_generations
            if batch_size <= 0:
                grpo_kwargs["per_device_batch_size"] = num_generations
        if batch_size > 0:
            grpo_kwargs["per_device_batch_size"] = batch_size
        if grad_accum > 0:
            grpo_kwargs["grad_accum"] = grad_accum
        if lr > 0:
            grpo_kwargs["lr"] = lr
        if beta >= 0:
            grpo_kwargs["beta"] = beta
        if epsilon >= 0:
            grpo_kwargs["epsilon"] = epsilon
        if epsilon_high >= 0:
            grpo_kwargs["epsilon_high"] = epsilon_high
        if loss_type:
            grpo_kwargs["loss_type"] = loss_type
        if num_iterations > 0:
            grpo_kwargs["num_iterations"] = num_iterations
        if checkpoint_every > 0:
            grpo_kwargs["checkpoint_every"] = checkpoint_every
        grpo_kwargs["resume"] = resume
        if temperature >= 0:
            grpo_kwargs["temperature"] = temperature
        if seed >= 0:
            grpo_kwargs["seed"] = seed
        if max_prompt_length > 0:
            grpo_kwargs["max_prompt_length"] = max_prompt_length
        if max_completion_length > 0:
            grpo_kwargs["max_completion_length"] = max_completion_length
        ckpt = grpo_fn.remote(**grpo_kwargs)
        print(f"GRPO Stage {stage} checkpoint saved to Modal volume: {ckpt}")
    elif task == "eval":
        eval_fn.remote(
            model=resolved_model,
            games=games,
            stockfish_level=stockfish_level,
            random_opponent=random_opponent,
            decoding_mode=decoding_mode,
            include_ascii=include_ascii,
            include_piece_list=include_piece_list,
            include_legal_moves=include_legal_moves,
            enable_thinking=enable_thinking,
            openings=openings,
            maia_elo=maia_elo,
            opponent_depth=opponent_depth,
            batch_size=batch_size,
            stockfish_elo=stockfish_elo,
            manifest_output=manifest_output,
            seed=seed,
            avoid_repetition=avoid_repetition,
        )
        print(
            "Evaluation complete. Download reports with: modal volume get chessfm-artifacts results ./results"
        )
    elif task == "static-eval":
        out_path = static_eval_fn.remote(
            model=resolved_model,
            benchmark=benchmark,
            decoding_mode=decoding_mode,
            include_ascii=include_ascii,
            include_piece_list=include_piece_list,
            include_legal_moves=include_legal_moves,
            enable_thinking=enable_thinking,
            max_positions=max_positions,
            skip_probes=skip_probes,
            output_name=output or output_subdir or "eval_manifest.json",
            batch_size=batch_size,
            puzzles=puzzles,
            chessqa=chessqa,
            english_forgetting=english_forgetting,
            depth=depth,
            coaching_jsonl=coaching_jsonl,
        )
        print(f"Static 4-tier eval manifest saved to Modal volume: {out_path}")
    elif task == "pass-at-k":
        out_path = run_pass_at_k.remote(
            model=resolved_model,
            puzzles=puzzles or f"{VOL_MOUNT}/data/phase2/test_puzzles_900.jsonl",
            output=output or output_subdir or "pass_at_k_summary.json",
            raw_output=raw_output,
            num_puzzles=num_puzzles,
            k=k,
            temperature=temperature if temperature > 0 else 0.7,
            top_p=top_p,
            batch_size=batch_size if batch_size > 0 else 16,
            seed=seed if seed >= 0 else 42,
            include_ascii=include_ascii,
            include_piece_list=include_piece_list,
            include_legal_moves=include_legal_moves,
            enable_thinking=enable_thinking,
        )
        print(f"pass@k evaluation summary saved to Modal volume: {out_path}")
    elif task == "upload-hf":
        if not local_dir or not repo_id:
            raise ValueError("upload-hf requires --local-dir and --repo-id")
        uploaded = run_upload_hf.remote(
            local_dir=local_dir,
            repo_id=repo_id,
            repo_type=repo_type,
            path_in_repo=path_in_repo,
            commit_message=commit_message,
            dry_run=dry_run,
            private=private,
        )
        print(f"Hugging Face Hub upload complete: {uploaded}")
    elif task == "distill-teacher":
        out_path = run_distill_teacher.remote(
            model=resolved_model,
            input_data=data
            if data != "data_generation/sft_train.jsonl"
            else "data_generation/coaching_sample.jsonl",
            output_name=output_subdir or "distilled_coach.jsonl",
            max_attempts=max_attempts,
            limit=limit,
            workers=workers,
        )
        print(f"Verified distillation dataset saved to Modal volume: {out_path}")
    elif task == "p4a-vllm-batch":
        teacher_model = model or DEFAULT_TEACHER_MODEL
        manifest_path = run_p4a_vllm_batch.remote(
            model=teacher_model,
            coach_test_path=benchmark
            if benchmark != "data_generation/eval_benchmark.jsonl"
            else f"{VOL_MOUNT}/data/phase2/test_coach_300.jsonl",
            fresh_seed_path=data
            if data != "data_generation/sft_train.jsonl"
            else f"{VOL_MOUNT}/data/phase2/coach_fresh_1k_seed.jsonl",
            puzzles_path=puzzles or f"{VOL_MOUNT}/data/phase2/test_puzzles_900.jsonl",
            chessqa_path=chessqa or f"{VOL_MOUNT}/data/phase2/test_chessqa_1000.jsonl",
            out_dir=out_dir or f"{VOL_MOUNT}/results/phase2/e5",
            workers=workers,
            eval_workers=eval_workers,
            skip_coach=skip_coach,
        )
        print(f"Phase 4A warm vLLM batch manifest saved to Modal volume: {manifest_path}")
    elif task == "coach-eval":
        run_coach_eval.remote()
        print("Coach evaluation suite complete.")
    elif task == "coach-benchmark":
        bench_fn = run_coach_benchmark_modern_l4 if use_modern else run_coach_benchmark_l4
        summary_path = bench_fn.remote(
            model=resolved_model,
            benchmark=benchmark
            if benchmark != "data_generation/eval_benchmark.jsonl"
            else "data_generation/coaching_sample.jsonl",
            output_subdir=output_subdir or "coach_benchmark",
            limit=limit,
            use_tactical_facts=use_tactical_facts,
            batch_size=batch_size if batch_size > 0 else 16,
            max_rows=max_rows,
            base_model=base_model,
        )
        print(f"Coach ACT-Eval benchmark summary saved to Modal volume: {summary_path}")
    elif task == "grpo-batch":
        if not jobs_json:
            raise ValueError("grpo-batch requires --jobs-json (JSON string or local path)")
        payload = (
            Path(jobs_json).read_text(encoding="utf-8") if Path(jobs_json).is_file() else jobs_json
        )
        res = run_grpo_batch_a100.remote(jobs_json=payload)
        print(f"GRPO batch completed: {res}")
    elif task == "coach-benchmark-batch":
        if not jobs_json:
            raise ValueError(
                "coach-benchmark-batch requires --jobs-json (JSON string or local path)"
            )
        payload = (
            Path(jobs_json).read_text(encoding="utf-8") if Path(jobs_json).is_file() else jobs_json
        )
        batch_eval_fn = (
            run_coach_benchmark_batch_a100 if gpu_tier == "a100" else run_coach_benchmark_batch_l4
        )
        res = batch_eval_fn.remote(jobs_json=payload)
        print(f"Coach benchmark batch completed: {res}")
    elif task == "export-gguf":
        export_dir = run_export_gguf.remote(
            model=resolved_model,
            output_subdir=output_subdir or "gguf_export",
            quant=quant,
            family=family,
            coach_v2=coach_v2,
            keep_f16=keep_f16,
        )
        print(
            f"GGUF export artifacts saved to Modal volume: {export_dir}. "
            "Download with: modal volume get chessfm-artifacts exports ./exports"
        )
    elif task == "export-onnx":
        onnx_quant = "q4f16" if quant == "q4_k_m" else quant
        export_dir = run_export_onnx.remote(
            model=resolved_model,
            output_subdir=output_subdir or "onnx_webgpu_export",
            quant=onnx_quant,
            opset=opset,
            upload_hf=repo_id,
            dry_run=dry_run,
        )
        print(
            f"ONNX WebGPU export artifacts saved to Modal volume: {export_dir}. "
            "Download with: modal volume get chessfm-artifacts exports ./exports"
        )
    elif task == "interp-suite":
        out_dir = run_interp_suite_a100.remote(
            output_subdir=output_subdir or "interp",
            resume=resume,
        )
        print(
            f"Interp suite completed! Artifacts saved to Modal volume: {out_dir}. "
            "Download with: modal volume get chessfm-artifacts results/interp ./results/interp"
        )
    elif task == "smoke-pipeline":
        sft_subdir = output_subdir or "sft_smoke"
        print(f"=== Step 1/3: SFT (merge-and-save, model={resolved_model}) ===")
        sft_merged_ckpt = sft_fn.remote(
            model=resolved_model,
            data=data,
            output_subdir=sft_subdir,
            epochs=epochs,
            include_ascii=include_ascii,
            include_piece_list=include_piece_list,
            include_legal_moves=include_legal_moves,
            merge_and_save=True,
            full_ft=False,
        )
        print(f"SFT complete (merged): {sft_merged_ckpt}")

        print("=== Step 2/3: GRPO Stage 0 ===")
        grpo_ckpt = grpo_fn.remote(
            model=sft_merged_ckpt,
            stage=0,
            steps=steps,
            output_subdir=(output_subdir or "smoke") + "_grpo_stage0",
            include_ascii=include_ascii,
            include_piece_list=include_piece_list,
            include_legal_moves=include_legal_moves,
        )
        print(f"GRPO Stage 0 complete: {grpo_ckpt}")

        print("=== Step 3/3: Stockfish Eval ===")
        eval_fn.remote(
            model=grpo_ckpt,
            games=games,
            stockfish_level=stockfish_level,
            random_opponent=random_opponent,
            decoding_mode=decoding_mode,
            include_ascii=include_ascii,
            include_piece_list=include_piece_list,
            include_legal_moves=include_legal_moves,
            enable_thinking=enable_thinking,
            openings=openings,
            maia_elo=maia_elo,
            opponent_depth=opponent_depth,
        )
        print(
            "Pipeline complete! Fetch reports: modal volume get chessfm-artifacts results ./results"
        )
    elif task in {"pretrain-chessformer", "pretrain-loopchess", "k5-speed-probe"}:
        pretrain_fn = run_pretrain_h100 if gpu_tier == "h100" else run_pretrain_l4
        is_looped = task == "pretrain-loopchess" or looped
        is_probe = task == "k5-speed-probe"
        resolved_preset = "loop_50m" if (is_looped and preset == "scale_50m") else preset
        resolved_data = (
            data if data != "data_generation/sft_train.jsonl" else f"{VOL_MOUNT}/data/chesspos64"
        )
        pretrain_kwargs: dict = {
            "preset": resolved_preset,
            "data_dir": resolved_data,
            "output_subdir": output_subdir or task.replace("-", "_"),
            "steps": steps,
            "batch_size": batch_size if batch_size > 0 else (512 if gpu_tier == "h100" else 256),
            "lr": lr if lr > 0 else 3e-4,
            "looped": is_looped,
            "speed_probe": is_probe,
        }
        if compile_model:
            pretrain_kwargs["compile_model"] = True
        if compile_mode:
            pretrain_kwargs["compile_mode"] = compile_mode
        if optimizer:
            pretrain_kwargs["optimizer"] = optimizer
        if lr_muon > 0:
            pretrain_kwargs["lr_muon"] = lr_muon
        if bias_type:
            pretrain_kwargs["bias_type"] = bias_type
        if loop_regime:
            pretrain_kwargs["loop_regime"] = loop_regime
        if injection_type:
            pretrain_kwargs["injection_type"] = injection_type
        if num_loops > 0:
            pretrain_kwargs["num_loops"] = num_loops
        if warmup_steps >= 0:
            pretrain_kwargs["warmup_steps"] = warmup_steps
        if cooldown_steps >= 0:
            pretrain_kwargs["cooldown_steps"] = cooldown_steps
        if val_dir:
            pretrain_kwargs["val_dir"] = val_dir
        if val_every > 0:
            pretrain_kwargs["val_every"] = val_every
        if log_every > 0:
            pretrain_kwargs["log_every"] = log_every
        if save_every >= 0:
            pretrain_kwargs["save_every"] = save_every
        if seed >= 0:
            pretrain_kwargs["seed"] = seed
        if precision:
            pretrain_kwargs["precision"] = precision
        if resume_from:
            pretrain_kwargs["resume"] = resume_from
        if report_out:
            pretrain_kwargs["report_out"] = report_out
        if warmup_probe_steps >= 0:
            pretrain_kwargs["warmup_probe_steps"] = warmup_probe_steps
        if export_safetensors:
            pretrain_kwargs["export_safetensors"] = export_safetensors
        if export_ref_logits:
            pretrain_kwargs["export_ref_logits"] = export_ref_logits
        if metrics_jsonl:
            pretrain_kwargs["metrics_jsonl"] = metrics_jsonl
        if max_wall_minutes > 0:
            pretrain_kwargs["max_wall_minutes"] = max_wall_minutes
        if spawn:
            call = pretrain_fn.spawn(**pretrain_kwargs)
            print(
                f"Spawned detached Option A task {task!r} "
                f"(call_id={call.object_id}, output_subdir={pretrain_kwargs['output_subdir']})"
            )
        else:
            out_dir_path = pretrain_fn.remote(**pretrain_kwargs)
            print(
                f"Option A task {task!r} complete. Artifacts saved to Modal volume: {out_dir_path}"
            )
    elif task == "pretrain-batch":
        if not jobs_json:
            raise ValueError("pretrain-batch requires --jobs-json (JSON string or local path)")
        payload = (
            Path(jobs_json).read_text(encoding="utf-8") if Path(jobs_json).is_file() else jobs_json
        )
        batch_fn = run_pretrain_batch_h100 if gpu_tier == "h100" else run_pretrain_batch_l4
        res = batch_fn.remote(jobs_json=payload)
        print(f"Pretrain batch completed: {res}")
    elif task == "pack-shards":
        out_dir_path = run_pack_shards.remote(
            output_subdir=output_subdir or "chesspos64",
            max_positions=max_positions if max_positions > 0 else 156_000_000,
            shard_size=shard_size,
            min_depth=min_depth,
            parquet_start=parquet_start,
            parquet_end=parquet_end,
            start_shard=start_shard,
            workers=pack_workers,
            cache_dir=cache_dir,
            cleanup_parquet=cleanup_parquet,
            uniform_per_file=uniform_per_file,
            val_positions=val_positions,
            val_subdir=val_subdir,
            kaggle_dataset=kaggle_dataset,
            upload_kaggle=upload_kaggle,
            kaggle_version=kaggle_version,
            dry_run=dry_run,
        )
        print(f"ChessPos64 shards packed to Modal volume: {out_dir_path}")
    elif task == "upload-kaggle":
        if not kaggle_dataset:
            raise ValueError("upload-kaggle requires --kaggle-dataset <owner>/<slug>")
        res = run_upload_kaggle.remote(
            data_subdir=output_subdir or "chesspos64",
            kaggle_dataset=kaggle_dataset,
            kaggle_version=kaggle_version,
            message=commit_message,
            dry_run=dry_run,
        )
        print(f"Kaggle dataset upload complete: {res}")
    elif task == "export-chessformer-onnx":
        if not model:
            raise ValueError("export-chessformer-onnx requires --model <checkpoint_path>")
        onnx_quant = "q4f16" if quant == "q4_k_m" else quant
        export_dir = run_export_chessformer_onnx.remote(
            checkpoint=model,
            output_subdir=output_subdir or "chessformer_onnx",
            preset=preset,
            looped=looped,
            loop_regime=loop_regime,
            quant=onnx_quant,
            verify_ort=True,
            report_out=report_out,
        )
        print(f"ChessTransformer ONNX export saved to Modal volume: {export_dir}")
    elif task == "v2-eval-interp":
        if not model:
            raise ValueError("v2-eval-interp requires --model <checkpoint_path>")
        eval_out = run_v2_eval_interp_l4.remote(
            checkpoint=model,
            output_subdir=output_subdir or "v2_eval_interp",
            preset=preset,
            looped=looped,
            loop_regime=loop_regime,
            eval_data=benchmark if benchmark != "data_generation/eval_benchmark.jsonl" else "",
            loops=loops,
            run_e7=run_e7,
            run_interp=run_interp,
            run_sf_match=run_sf_match,
            sf_games=sf_games,
            sf_elo=sf_elo,
            ref_logits=ref_logits,
        )
        print(f"Stage D v2 eval & interp results saved to Modal volume: {eval_out}")
    elif task == "v2-eval-batch":
        if not jobs_json:
            raise ValueError("v2-eval-batch requires --jobs-json (JSON string or local path)")
        payload = (
            Path(jobs_json).read_text(encoding="utf-8") if Path(jobs_json).is_file() else jobs_json
        )
        if spawn:
            call = run_v2_eval_batch_l4.spawn(jobs_json=payload)
            print(f"Spawned detached Stage D L4 batch (call_id={call.object_id})")
        else:
            res = run_v2_eval_batch_l4.remote(jobs_json=payload)
            print(f"Stage D L4 batch completed:\n{res}")
    elif task == "pln-r8-train":
        res = run_pln_r8_train_h100.remote(
            init_from=model or f"{VOL_MOUNT}/checkpoints/prod_h100_loop_50m/loop_50m.safetensors",
            output_subdir=output_subdir or "prod_loop_50m_pln",
            steps=steps if steps != 200 else 2500,
            batch_size=batch_size if batch_size > 0 else 256,
            lr=lr if lr > 0 else 1.5e-4,
            warmup_steps=warmup_steps if warmup_steps >= 0 else 150,
            cooldown_steps=cooldown_steps if cooldown_steps >= 0 else 650,
            max_wall_minutes=max_wall_minutes if max_wall_minutes > 0 else 7.5,
            seed=seed if seed >= 0 else 2026,
        )
        print(f"PLN R>8 H100 training complete:\n{res}")
    elif task == "pln-r8-eval":
        res = run_pln_r8_eval_h100.remote(
            baseline_ckpt=base_model
            or f"{VOL_MOUNT}/checkpoints/prod_h100_loop_50m/loop_50m.safetensors",
            pln_ckpt=model or f"{VOL_MOUNT}/checkpoints/prod_loop_50m_pln/loop_50m_pln.safetensors",
            results_subdir=out_dir or "phase2_pln_r8",
            val_max_positions=max_positions if max_positions > 0 else 20_000,
            puzzles_limit=num_puzzles if num_puzzles != 200 else 10_000,
        )
        print(f"PLN R>8 H100 evaluation complete:\n{res}")
    elif task == "pln-r8-experiment":
        res = run_pln_r8_h100.remote(
            init_from=model or f"{VOL_MOUNT}/checkpoints/prod_h100_loop_50m/loop_50m.safetensors",
            output_subdir=output_subdir or "prod_loop_50m_pln",
            results_subdir=out_dir or "phase2_pln_r8",
            steps=steps if steps != 200 else 2500,
            batch_size=batch_size if batch_size > 0 else 256,
            lr=lr if lr > 0 else 1.5e-4,
            warmup_steps=warmup_steps if warmup_steps >= 0 else 150,
            cooldown_steps=cooldown_steps if cooldown_steps >= 0 else 650,
            max_wall_minutes=max_wall_minutes if max_wall_minutes > 0 else 14.0,
            seed=seed if seed >= 0 else 2026,
        )
        print(f"PLN R>8 H100 experiment complete:\n{res}")
    elif task == "loop1m-h100-train":
        res = run_loop1m_train_h100.remote(
            output_subdir=output_subdir or "prod_loop_1m",
            init_from=model,
            shard_start=start_shard,
            steps=steps if steps != 200 else 38_086,
            batch_size=batch_size if batch_size > 0 else 4096,
            lr_muon=lr_muon if lr_muon > 0 else 0.02,
            lr_adamw=lr if lr > 0 else 1.5e-3,
            warmup_steps=warmup_steps if warmup_steps >= 0 else 200,
            cooldown_steps=cooldown_steps if cooldown_steps >= 0 else 1200,
            val_every=val_every if val_every > 0 else 1000,
            max_wall_minutes=max_wall_minutes if max_wall_minutes > 0 else 15.0,
            seed=seed if seed >= 0 else 42,
        )
        print(f"LoopChess-1M H100 training complete:\n{res}")
    elif task == "loop1m-h100-eval":
        res = run_loop1m_eval_h100.remote(
            loop1m_ckpt=model or f"{VOL_MOUNT}/checkpoints/prod_loop_1m/loop_1m.safetensors",
            train_report=report_out or f"{VOL_MOUNT}/checkpoints/prod_loop_1m/train_report.json",
            eval_dir=out_dir or f"{VOL_MOUNT}/checkpoints/prod_loop_1m/eval",
            val_max_positions=max_positions if max_positions > 0 else 20_000,
            puzzles_limit=num_puzzles if num_puzzles != 200 else 10_000,
        )
        print(f"LoopChess-1M H100 evaluation complete:\n{res}")
    else:
        raise ValueError(f"Unknown task: {task}. Choose from: {', '.join(VALID_TASKS)}")
