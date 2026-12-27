# ChessFM

Open-source **Dense & Recurrent-Depth (Looped) 64-square Chess Transformers** in JAX/Flax + PyTorch, batched MCTS/UCI engine, zero-slop 4B AI Chess Coach, and exact-oracle mechanistic interpretability.

[![CI](https://github.com/ArmaanSethi/chess-fm/actions/workflows/ci.yml/badge.svg)](https://github.com/ArmaanSethi/chess-fm/actions/workflows/ci.yml)
[![License](https://github.com/ArmaanSethi/chess-fm/blob/main/LICENSE)](LICENSE)

## Quick Links

- **Main Research Essay:** [Teaching Transformers to Think Silently](https://armaansethi.github.io/blog/chessfm/)
- **Companion Essay:** [Zero-Gradient Thought Grafting (Platonic Grafting)](https://armaansethi.github.io/blog/platonic-grafting/) &middot; [Interactive Procrustes Lab](https://armaansethi.github.io/blog/platonic-grafting/lab.html)
- **Live Browser Lab (WebGPU / WASM):** [LoopChess Lab](https://armaansethi.github.io/chess-fm/loopchess.html) (loads the public `0.988 MiB` ONNX bundle in [`web/models/loopchess-1m-q8c4/`](web/models/loopchess-1m-q8c4/))
- **Browser Coach & Benchmarks:** [Coach Studio](https://armaansethi.github.io/chess-fm/) &middot; [Benchmarks Dashboard](https://armaansethi.github.io/chess-fm/dashboard.html)
- **Full Technical Reports:** [Final Report](docs/FINAL_REPORT.md) &middot; [Verified Benchmarks](docs/BENCHMARKS.md) &middot; [Archived Study Log (INTERP #1 to #55)](docs/RESEARCH_LOG.md)

## Canonical Verified Scorecard

All live engine ratings below use the unified strict-FIDE `400`-ply match harness ([`src/chessfm/eval/match_rules.py`](src/chessfm/eval/match_rules.py), `claim_draw=False`, zero illegal moves, zero premature 2-fold draws). Pooled Elo entries (`MCTS-1024`, `MCTS-2048`) are joint Bradley-Terry fits across Stockfish 17.1 anchor levels.

| Result | Model / Method | Verified Metric | Evidence |
|---|---|---|---|
| **Sub-1M Frontier Scaling** | `LoopChess-1M` (`0.93M`, `3.7 MB`, zero donor) | `2,025 Elo` (`N=1`) to `3,058.9 Elo` pooled (`MCTS-2048`, `n=20`, 95% CI `[2,976, 3,188]`, `60%` vs SF-3000); `2,914.1 Elo` pooled (`MCTS-1024`, `n=80`, `51.25%` vs SF-3000) | `94.7 Elo/doubling` (`R^2 = 0.986`), [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) |
| **Looped vs. Dense (`N=1`)** | `LoopChess-50M` (`40.82M`, `-29.9%` params) vs. `Dense-58M` (`58.18M`) | `+136.7 Elo` zero-search (`p = 0.00076`, `400g`); `+38.4 Elo` H2H at `MCTS-32` (`p = 0.0386`, `200g`); parity at `MCTS-128` | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) |
| **Loop-uP Depth Stability** | `1/R` contractive residual step scaling (`R_train = 8`) | Holds strength flat to `R=128` (`16x` training depth, `p = 0.604`) vs. `-148` to `-216 Elo` collapse at `4x` depth for standard looped baselines | `960g` paired strict-FIDE, [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) |
| **Zero-Gradient Thought Grafting** | Closed-form thin-SVD Procrustes (`Plato's Key`, shared `156M` corpus) | `+66.8 Elo` (`58.2M -> 0.93M`, `62.7x` gap, `p = 0.0022`); Reverse Graft `+20.9 Elo` vs unassisted (`+393.1` vs random, `z = 9.34`); `8.3x` natural self-gating (`35.8%` unsure vs `4.3%` sure) | [`src/chessfm/interp/platos_key.py`](src/chessfm/interp/platos_key.py) |
| **Sub-1 MiB Browser Weights** | `q8_core_q4_coda` split ONNX (`0.988 MiB` / `1,035,553` B) | `2,067` SF-17.1 Elo (`p = 0.427` vs FP32), `57.0%` H2H vs FP32, `97.0%` legal top-1 | Hosted in [`web/models/loopchess-1m-q8c4/`](web/models/loopchess-1m-q8c4/) |
| **Latent Safety & Sandbagging** | Cross-arch Top-K SAE & latent Ridge probes | `in_check` AUROC `0.998` zero-shot across architectures (`209x` causal specificity); sandbagging caught by latent probes (`p = 2.09e-10`) and noise injection (`p = 5.88e-5`) | [`scripts/run_phase35_sandbagging_and_sae_causal.py`](scripts/run_phase35_sandbagging_and_sae_causal.py) |
| **v1 Post-Training & 4B Coach** | `Qwen3-4B` RLVR + Coach-GRPO (Strict Verifier V2) | Fixed `60.3%` a-pawn reward hack; `100/100` spoiler-free audit traces (`92.0%` all-clean vs `88.7%` 26B teacher) | [`docs/BLOG_POST.md`](docs/BLOG_POST.md) |

## Architecture Overview

- **ChessFM v2 (`src/chessfm/chess_transformer/`):** 64-square board transformers on `(B, 64, 112)` Lc0-compatible input planes and a deterministic `1,968`-move UCI vocabulary.
  - `LoopChess-1M` (`0.93M` params, 5 stored layers): `1` prelude + `3` shared core layers looped `R` times + `1` coda (`26` effective layers at `R=8`), trained on `156M` Stockfish positions.
  - `LoopChess-50M` (`40.82M` params, 10 stored layers): `2` prelude + `6` shared core layers looped `R` times + `2` coda (`52` effective layers at `R=8`).
  - Cross-framework JAX/Flax TPU v5e-8 training (`jax_tpu/train_jax.py`) verified against PyTorch (`strict=True` Gate K6 parity `<= 2.1e-4`), batched MCTS/UCI engine (`src/chessfm/engine/`), and 4-graph split ONNX export (`prelude`, `core_step`, `coda`, `halt_gate`).
- **ChessFM v1 (`src/chessfm/rl/`, `src/chessfm/coach/`):** `Qwen3-4B` SFT/GRPO reasoning models, 100%-legal trie-constrained decoding, Stockfish+Maia coaching stack, and deterministic `ACT-Eval` claim verifier.

## Hosted `0.988 MiB` WebGPU / WASM Weights

The quantized `LoopChess-1M` (`q8_core_q4_coda`) 4-graph split ONNX bundle is committed directly in [`web/models/loopchess-1m-q8c4/`](web/models/loopchess-1m-q8c4/):

- `prelude.onnx` (`240,379` B, q8f16)
- `core_step.onnx` (`578,444` B, q8f16)
- `coda.onnx` (`212,400` B, q4f16 HQQ)
- `halt_gate.onnx` (`4,330` B, fp16)
- `webgpu_manifest.json` (`2,819` B)

Open the [LoopChess WebGPU Lab](https://armaansethi.github.io/chess-fm/loopchess.html) and click **Load Remote ONNX** (pre-filled to `./models/loopchess-1m-q8c4`) to run live per-loop inference locally in your browser.

## Getting Started

```bash
# 1. Create virtual environment, install Stockfish, and install package
./setup_env.sh
source venv/bin/activate

# 2. Run Python and Web/JS unit tests
pytest --cov=chessfm
node --test web/tests/*.test.mjs

# 3. Run the 4-tier evaluation suite in demo mode
python -m chessfm.eval.suite --demo

# 4. Launch the offline Interactive Coach Studio UI
python -m chessfm.coach.server --host 127.0.0.1 --port 8000

# 5. Run the LoopChess UCI engine (example with MCTS-256)
chessfm-uci --checkpoint <ckpt.safetensors> --preset loop_1m --looped --loops 8 --nodes 256 --batch-size 16
```

## Repository Map

- `src/chessfm/chess_transformer/` : Dense & Looped 64-square transformers, JAX/Flax TPU trainer, Platonic distillation.
- `src/chessfm/engine/` : Batched PUCT/Gumbel MCTS, Zobrist TT, UCI stdio engine, split-ONNX export & ORT backend.
- `src/chessfm/interp/` : Procrustes alignment (`platos_key.py`), zero-grad lab, Jacobian lens, SAE & safety studies.
- `src/chessfm/coach/` : Stockfish+Maia classifier, Socratic hints, `ACT-Eval` verifier, offline Coach Studio server.
- `src/chessfm/eval/` : Strict-FIDE `400`-ply match rules, DeepMind 10K puzzle evaluator, Bradley-Terry Elo, 4-tier suite.
- `web/` : Static GitHub Pages Coach Studio, Benchmarks dashboard, LoopChess WebGPU Lab, and hosted `0.988 MiB` ONNX weights.
- `scripts/` : Cloud TPU/Modal runners, ONNX/GGUF exporters, and `INTERP #13` to `#55` study scripts (see [`scripts/README.md`](scripts/README.md)).
- `docs/` : [Final Report](docs/FINAL_REPORT.md), [Benchmarks](docs/BENCHMARKS.md), [Archived Study Log](docs/RESEARCH_LOG.md), [Architecture](docs/ARCHITECTURE.md), [Design Decisions](docs/DESIGN_DECISIONS.md), and [Training Guide](docs/TRAINING_GUIDE.md).

## License

MIT
