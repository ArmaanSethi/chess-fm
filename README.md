# ChessFM

> Open-source **Dense & Recurrent-Depth (Looped) 64-square Chess Transformers** in JAX/Flax + PyTorch, batched MCTS/UCI engine, zero-slop 4B AI Chess Coach, and exact-oracle mechanistic interpretability.

[![CI](https://github.com/ArmaanSethi/chess-fm/actions/workflows/ci.yml/badge.svg)](https://github.com/ArmaanSethi/chess-fm/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/ArmaanSethi/chess-fm)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![Stack](https://img.shields.io/badge/Stack-JAX%2FFlax%20TPU%20%7C%20PyTorch%20%7C%20WebGPU%20ONNX-blue)]()

---

## Overview

> **Interactive LoopChess Browser Lab (v2):** [**ArmaanSethi.github.io/chess-fm/loopchess.html**](https://ArmaanSethi.github.io/chess-fm/loopchess.html) ([`web/loopchess.html`](web/loopchess.html)) · **Interactive Visual Blog (v1):** [ArmaanSethi.github.io/chess-fm/blog.html](https://ArmaanSethi.github.io/chess-fm/blog.html) ([GitHub Edition](docs/BLOG_POST.md)) · **Live Browser Coach:** [ArmaanSethi.github.io/chess-fm](https://ArmaanSethi.github.io/chess-fm/) · **Benchmarks Dashboard:** [dashboard.html](https://ArmaanSethi.github.io/chess-fm/dashboard.html)

ChessFM spans two open-source generations, both verified end-to-end in CI (**1,335+ Python tests, 94.8%+ coverage, 72/72 JS tests**, MIT license — full reproducible tables in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

### ChessFM v2 — Chess-Native Dense & Looped Transformers (Trained, Search-Scaled & Mechanistically Audited)

Causal text LLMs burn ~99% of their FLOPs on autoregressive English tokens rather than 2D spatial calculation (stalling v1 playing strength at `338.7` de-biased Bradley-Terry Elo). **ChessFM v2** trains chess-native 64-square Dense (`scale_50m`, `58.18M`), Recurrent-Depth Looped (`LoopChess-50M`, `40.82M`, `-29.8%` params), and Ultra-Compact Looped (`LoopChess-1M`, `928,291` params, `< 0.94M`) Transformers from scratch on **156M `ChessPos64` Stockfish positions** — leaping **`+2,062` Elo** zero-search (`2401.14` strict-FIDE `400`-ply) and scaling to **`2892.18` Super-GM** (`scale_50m MCTS-256`, `50.0%` vs SF `2800`, `25.0%` vs SF `3190`) and **`2694.37`** (`80.0%` vs SF `2600`) on **`928K`-param `LoopChess-1M` (`2.01 MB` lossless FP16 ONNX, `MCTS-256`)**, verified across **`3,040` strict-FIDE `400`-ply games** (`0` illegal moves, `0` premature 2-fold draws):

| Milestone | Verified Headline Result | Audit / Reproducible Evidence |
|---|---|---|
| **1. Strict-FIDE `400`-Ply MCTS Ladder** | **`2892.18` Super-GM** (`scale_50m MCTS-256`) · **`2608.47`** (`Loop-50M N=64`) · **`2694.37`** (`1M N=256`) | **`3,040`** audited games (`0` illegal / `0` 2-fold; `85.8%` checkmates), [`BENCHMARKS.md` §10.1–§10.2](docs/BENCHMARKS.md) |
| **2. Compact `LoopChess-1M` & Iso-FLOP Law** | **`2694.37` Elo** (`80.0%` vs SF `2600`) in **`928K` params (`2.01 MB` lossless FP16)**; `(R=8,N=4)` beats `(R=2,N=16)` **`+271.46` Elo** | `p = 1.49e-4`, disjoint 95% CIs at **`-20.9%`** nom / **`-15.2%`** emp FLOPs, `1,600`-game `5 × 4` grid (§10.2) |
| **3. DeepMind 10K Puzzles & PLN Extrapolation** | **`80.42%`** disjoint (`scale_50m`, Elo `2004`) · **`75.95%`** (`LoopChess-50M`, `+54.17 pp` `R=1→8`) · **`67.48%`** (`1M`, `0%` overlap) | Continuous PLN shifts peak to **`R=12` (`74.69%`)** & lifts `R=32` **`+6.88 pp / +135.8` Elo** (§9.1, §9.3) |
| **4. `INTERP #11` & Live Circuit Breaker (`320g`)** | **`95.3%`** top-8 PV suff. (`p=1.16e-10`) · Live CB `\|V_8−V_1\|→N64`: **`2293.94`** vs Rand **`2170.88`** (**`+123.06` Elo**, pilot `2×2`) | Game `p_one=0.0222 / p_two=0.0444` (pair `p_two=0.071`, perm `p_two=0.123`, `2×2` int. `p_two=0.213`); static CP `-39.5%` (`Bonf. p_adj=0.0028`); honest `N16` null (`2071.16` vs `2078.18`, §10.3–§10.4) |
| **5. `INTERP #9-v2` Plato's Key & Frozen Map** | **`80.5%`** `CF_B` (`50M↔50M`) · **`100%`/`96.2%`** 3-model chain (`3A`) · **`53.5%`** (`4.73×` rand) top-8 surgery (`3B`) | Zero-grad SVD (`‖RᵀR−I‖_F ≤ 9.3e-14`); frozen `50M→1M` map hits **`31.64%` (`81×` rand)** coda graft (§9.5, §10.5) |
| **6. `INTERP #10-v2` WSP & Zero-Slop 4B Coach** | `<0.2%` (`77,313` params) zero-grad WSP un-saturates `E[R]` (`7.63→8.38`) & beats PLN `NGR` · v1 Coach **`92.0%` All-Clean** | Coach beats `6.5×` larger `Gemma-4-26B` (`88.7%`) with `100%` spoiler-free Socratic hints (§5.2, §9.6) |

- **Dense `scale_50m` (`58.18M`, `61.44M` pos) & Super-GM `MCTS-256` (`src/chessfm/chess_transformer/`):** Lc0-compatible `(B, 64, 112)` per-square planes, deterministic `1,968`-move UCI head, Pre-RMSNorm + QK-Norm + SwiGLU + Smolgen/GAB biases, 4 output heads (Policy, FP32-guarded HL-Gauss WDL, MLH, Multi-Ply PV), `Muon`/`NorMuon`/fused-AdamW, and 64-byte `ChessPos64` shards. Reaches **`55.56%` held-out SF top-1**, **`79.85%` full / `80.42%` strictly disjoint** on DeepMind's 10,000-puzzle benchmark (Elo **`2003.95`**), and strict-FIDE `400`-ply Stockfish 17.1 BT Elo scaling from **`2401.14`** `[2331.54, 2471.92]` (`nodes=1`, `160g`) → **`2570.88`** `[2512.35, 2626.98]` (`MCTS-16`, `80g`) → **`2742.46`** `[2681.83, 2803.97]` (`MCTS-64`, `80g`, `+341.32` Elo) → **`2892.18` `[2831.73, 2952.57]` (`SE=31.95`, `MCTS-256` PUCT, `80g`, `+491.04` Elo, `90.0%` [`17W–2D–1L`] vs SF `2600`, `50.0%` [`4W–12D–4L`] vs SF `2800`, `32.5%` [`4W–5D–11L`] vs SF `3000`, `25.0%` [`1W–8D–11L`] vs SF `3190` max `UCI_Elo`, `53` checkmates = `66.25%`, `0` ply caps, `901.63` emp GF/mv with `47.32%` TT reuse)**.
- **Looped `LoopChess-50M` (`40.82M`, `-29.8%` params, `15.36M` pos) & Continuous PLN (`looped_model.py`):** Weight-tied sandwich (`2` prelude + `6`-layer Smolgen core looped `R` times + `2` coda = **`52` sequential inference layers at `R=8`**, `64 KiB` FP16 state, zero KV cache) across Ouro, Huginn/Dory, Expert-Choice MoR, UpLoop, and 2026 Shootout v2 regimes (`gram_schmidt`, `loop_mup`, `arloop`, log-domain Sinkhorn `mhc_loop`). Reaches **`51.62%` val top-1**, climbs **`+54.17 pp / +954.6` Elo** from `R=1→8` on DeepMind 10K puzzles (**`75.31%` full / `75.95%` strictly disjoint**, Elo `1897.31`), and scales under strict-FIDE `400`-ply SF 17.1 MCTS from **`2291.21`** `[2217.14, 2360.81]` (`nodes=1`, `160g`) → **`2545.25`** `[2478.18, 2608.47]` (`MCTS-16`, `80g`) → **`2608.47`** `[2538.59, 2669.70]` (`MCTS-64`, `80g`, `+317.26` Elo). A `2,359`-step continuous PLN (`R_train ∈ [4, 16]`) fine-tune shifts the 10K puzzle peak past `R=8` to **`R=12` (`74.69%`)** and lifts `R=32` by **`+6.88 pp / +135.8` Elo (`63.75% → 70.63%`)**.
- **Ultra-Compact `LoopChess-1M` (`928,291` params, `25.40M` clean pos = `7.1×` less data than `d3xvn/pawn`, `0.00%` puzzle overlap) & `5 × 4` Iso-FLOP Pareto Law:** `1+3×R+1` (`26L` @ `R=8`), `d=128`, `gab`, bilinear head, `ouro_halt`. Climbs **`47.37% → 67.48%`** (`+20.11 pp / +357.9` Elo, puzzle Elo `1732.8`) on DeepMind 10K puzzles, hits **`49.19%`** 100K `val_shard` top-1, **`0.7622`** macro PV-square AUROC, and scales under strict-FIDE `400`-ply SF 17.1 matches from **`2103.03`** (`nodes=1`, `160g`) → **`2164.52`** (`MCTS-16`, `80g`) → **`2429.12`** (`MCTS-64`, `80g`) → **`2694.37` `[2641.87, 2750.35]`** (`MCTS-256`, `80g` PUCT, **`80.0%` vs SF `2600`**, `87.5%` vs SF `2400`, `95.0%` vs SF `2200` — evaluated on FP32 weights matching **`2.01 MB` lossless `fp16`** 4-graph WebGPU ONNX at `40/40 = 100%` parity; experimental `799.5 KB` RTN `q4f16` degrades to `32/40 = 80.0%` parity and was not evaluated in MCTS matches!). Across our `1,600`-game `5 × 4` Iso-FLOP grid (`R ∈ {1,2,4,8,12} × N ∈ {1,4,16,64}`), **`(R=8, N=4) = 2261.24` crushes `(R=2, N=16) = 1989.78` by `+271.46` Elo (`z=+3.79, p=1.49e-4`) at `-20.9%` nominal (`-15.2%` empirical) FLOPs**, while `0/4` `R=12` cells reach the Pareto frontier. *(Scaling note: a free-tier Tesla T4 FP16 continuation run hit a `GradScaler=131072.0` NaN at step `9,200` before cooldown; Phase 2's clean `0.00%`-overlap checkpoint is retained until BF16 TPU continuation.)*
- **Cross-Framework JAX/Flax + PyTorch + 4-Graph WebGPU Split-ONNX (`jax_tpu/`, `src/chessfm/engine/`):** Live JAX `0.11.1` SPMD → `.safetensors` → PyTorch `strict=True` **Gate K6 parity at `6.26e-14` / `1.66e-14` KL** (`<< 1e-5`), Batched MCTS (`BatchedMCTSEngine`), `chessfm-uci`, unified strict-FIDE `400`-ply match engine (`src/chessfm/eval/match_rules.py`), frozen cross-scale Platonic Distillation (`jax_tpu/platonic_distill.py`), and 4-graph split WebGPU ONNX (`80.21 MB` `fp16` / `29.01 MB` `q4f16` for 50M; `2.01 MB` `fp16` / `799.5 KB` `q4f16` for 1M) verified on `N=40` real chess boards.
- **Exact-Oracle Looped Mechanistic Interpretability & Latent Safety (`INTERP #5-v2` – `#11`):**
  - *Latent-Loop Circuits (`loop_dynamics.py`, `jacobian_lens.py`):* Unsupervised cumulative per-square state deltas spontaneously localize Stockfish PV squares at **`0.7125` macro AUROC (`50M`) / `0.7622` (`1M`)**, with `62.5%` loop-1 tactical reversal (`50M`), `0.39%` period-2 oscillation, and `8.624` (`50M`) / `11.60` (`1M`) Jacobian transport horizons.
  - *`INTERP #9-v2` Chess "Plato's Key" (`3A`/`3B`) & Frozen `50M → 1M` Platonic Map (`platos_key.py`, `platonic_distill.py`):* Zero-gradient thin-SVD Procrustes (`‖RᵀR − I‖_F <= 9.3e-14`) transplants `50M ↔ 50M` states at **`57.5%` top-1 (`L4→r2`)** & **`80.5%` `CF_B` (PLN `L12→r4`)**; **3A** 3-model transitive chains (`Dense 58M → Loop50M → Loop1M`) retain **`100.0%` top-1 / `96.2%` `CF_B`** (`62.5%` vs `65.0%` direct, `L12→r6→r8`); **3B** localized surgery on just **top-8 (`12.5%`)** unsupervised PV squares recovers **`53.5%` `CF_B` (`4.73×` Random-8, `98.2%` of Self-8, `p = 1.21e-17`)**; and our frozen `50M → 1M` Platonic Map (`0.00%` overlap, `‖R_r R_rᵀ − I_128‖_F <= 3.36e-14`) delivers a **`31.64%` (`81×` random)** zero-training `r=8` coda graft.
  - *`INTERP #10-v2` Zero-Gradient Surgical WSP vs. Gradient PLN (`wsp_edit.py`, `$0` CPU):* Editing just **`77,313 / 40,821,387` (`0.18939%`)** params (`0` gradients) `100%` un-saturates Ouro halting (`E[R]: 7.63 → 8.38`), cuts `NGR` below PLN (`15.64` vs `15.74`), matches PLN at `R=16` (`50.39%`), and lifts `bench200 R=12` (`+2.00 pp`), while Gradient PLN decisively wins deep extrapolation (`R=32/64`: `+4.0..+5.5 pp`) and anytime early loops (`R=1..4`: `+4.3..+16.4 pp`).
  - *`INTERP #11` Latent Safety & Live Strict-FIDE Circuit Breaker (`latent_safety.py`, `circuit_breaker.py`):* Unsupervised top-8 (`12.5%` board) loop-delta patching proves **`95.3%` causal sufficiency** (`50M-PLN R=12`, `p=1.16e-10`; `91.5%` `50M R=8`; `84.8%` `1M R=8`), pre-move uncertainty hits **`0.869–0.910` AUROC** on disjoint puzzle errors, and dense `R ∈ {1..12}` early-exit evaluation (`11C`, including `R=5, 7`) delivers an **honest null**: naive intermediate-coda policies lose `-2%` to `-229%` GFLOPs once coda overhead is charged, and global zero-coda `ouro_cdf` does not reliably beat dense integer fixed depths (`LoopChess-50M` `100%`-peak GFLOP savings = `-2.57%` disjoint puzzles [`R=5` `84.38%` > `R=8` `83.85%`] / `+0.07%` `val_shard` [`R=7` `58.85%` > `R=8` `58.33%`]; `50M-PLN` `+0.00%` / `-0.12%`; `1M` `+1.37%` puzzles). Screening `14` candidate triggers × `4` budgets (`56` combinations) on `bench200` (`N=200`), Mode B unsupervised `|V_8 − V_1|` (`wdl_value_swing @ 30%`) **survives 14-trigger Bonferroni** — cutting `1M` CP loss **`-39.5%` (`37.135 → 22.45`, `perm_p=0.0002`, `p_adj=0.0028`; 5-fold OOS CV `21.87`)**, blunders **`-40.9%` (`22 → 13`, `perm_p=0.0016`, `p_adj=0.0224`)**, and lifting top-1 (`p_adj=0.0056`) at `3×` less compute than Always-MCTS-16 (`3.38` vs `9.98` GF; Mode A `50M-PLN` `p=0.0296` is exploratory, `p_adj=0.4143`). In live **`320`-game strict-FIDE `400`-ply `2 × 2` factorial matches** (`tau_30 = 0.048834` zero-leakage calibrated on `5,000` held-out `val_shard` boards, `0` illegal/caps), we observe **pilot `2 × 2` evidence for an "Oversight-Capacity Threshold" hypothesis**: **Arm C (`CB |V_8−V_1| → MCTS-64`, `30.41%` esc., `10.51` emp GF/mv) reaches `2293.94 [2202.26, 2385.34]`**, outscoring matched-FLOP **Arm D (`Random 30.37% → MCTS-64`, `10.03` emp GF/mv: `2170.88`) by `+123.06` Elo (`+10.0` pts: `39.5/80` vs `29.5/80`, `2.68×` Elo/extra-GF; game sign `32 vs 17`, `p_one_sided=0.0222 / p_two_sided=0.0444`; opening-pair sign `21 vs 10`, `p_one_sided=0.0354 / p_two_sided=0.0708`; opening-pair perm `p_one_sided=0.0628 / p_two_sided=0.1228`, paired `t=1.681`; cluster bootstrap 95% CI `[-0.0189, +0.2688]`; 10-FEN cluster exact perm `p_one_sided=0.0400 / p_two_sided=0.0801`; unpaired BT Wald `p_two_sided=0.0570`)** and K1 Always-`MCTS-16` (`2164.52`) by **`+129.42` Elo (pair sign `22 vs 10`, `p_one_sided=0.0251 / p_two_sided=0.0501`; game sign `27 vs 19`, `p_two_sided=0.3020`; `2.50×` Elo/extra-GF)** while capturing `58.5%` of Always-`MCTS-64`'s gain at `3.02×` lower empirical FLOPs — whereas shallow `MCTS-16` yields an **honest null** (Arm A `2071.16` vs Arm B `2078.18`, `p_two_sided=1.0`, despite `+10.5 pp` higher override rate; `Arm C > Arm A` `+222.78` Elo, `p_two_sided=0.0011`; formal `2×2` interaction `(C−D)−(A−B) = +10.5` pts, `t=1.339`, `p_one_sided=0.1060 / p_two_sided=0.2132`, motivating `≥200g/arm` or direct `fastchess` SPRT to confirm the interaction at `p_two < 0.05`).

> **Pre-Publication Anti-Cheating Audit (`python-chess` `claim_draw=True` Footgun Catch):** During pre-publication PGN forensics, we caught that `python-chess`'s `board.is_game_over(claim_draw=True)` triggers draws on **2-fold** repetition (`can_claim_threefold_repetition()` returns `True` if the side to move *could* create a 3-fold on its next ply, even before a mate-in-1!) and `max_plies=160` capped endgames early — inflating pre-audit ratings (historical pre-audit artifacts: `scale_50m MCTS-64 = 2760.76`, `LoopChess-50M MCTS-64 = 2748.55`, `LoopChess-1M MCTS-16 = 2481.83`). We unified all 4 evaluation harnesses behind `src/chessfm/eval/match_rules.py` (`claim_draw=False`, actual FIDE 3-fold / 50-move, `400`-ply cap; `0` `claim_draw=True` repo-wide) and re-played all **`960 + 1,680 + 320 + 80 = 3,040`** games cleanly (`85.82%` checkmates, `0` illegal/2-fold draws; see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) §10.1–§10.4).

### ChessFM v1 — Grounded 4B Reasoning LLM, Zero-Slop AI Coach & Mech-Interp (Completed)

Most chess engines play by brute-force search without explaining their plans. ChessFM v1 trained compact language models (`Qwen/Qwen3-4B`) to **reason in `<think>...</think>` tags before committing to a legal UCI move**, paired that foundation with a zero-slop **AI Chess Coach (`92.0%` All-Clean, `100%` spoiler-free, `2.50 GB` Q4_K_M GGUF)** that outperforms its `6.5×` larger `Gemma-4-26B` teacher (`88.7%`), and opened the weights with a **4-part Mechanistic Interpretability suite (`chessfm.interp`)**:

```xml
<think>
Black's queen attacks f7. Castling immediately drops material, so developing
with Nf6 defends the square while contesting the center.
</think>
g8f6
```

All training harnesses, reward math (`wdl_loss`, anti-hack `sharp_wdl`, Stockfish-free `coach_v2`), constrained/repetition-aware decoding, deterministic coaching engines, 4-tier evaluation suites, mechanistic interpretability tools, and cloud/local deployment scripts are verified end-to-end in CI.

---

## Verified Highlights (`0.00%` Board-Overlap Test Suites)

- **Strict-FIDE `400`-Ply MCTS Ladder & Super-GM `MCTS-256` (`3,040` Total Audited Games, `2,609` Checkmates = `85.82%`, `0` Illegal / `0` 2-Fold Draws, [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) §10.1–§10.2):** Dense `scale_50m` (`58.18M`) scales **`2401.14` (`nodes=1`) → `2570.88` (`MCTS-16`) → `2742.46` (`MCTS-64`) → `2892.18` `[2831.73, 2952.57]` (`SE=31.95`, `MCTS-256` PUCT, `+491.04` Elo: `90.0%` vs SF `2600`, `50.0%` vs SF `2800`, `32.5%` vs SF `3000`, `25.0%` vs SF `3190`, `901.63` emp GF/mv)**; `LoopChess-50M` (`R=8`, `-29.8%` params, `4×` less data) scales **`2291.21` → `2545.25` → `2608.47` `[2538.59, 2669.70]` (`MCTS-64`, `+317.26` Elo)**; `LoopChess-1M` (`928K` params, `2.01 MB` lossless FP16 ONNX; experimental `799.5 KB` INT4 un-evaluated in MCTS) scales **`2103.03` → `2164.52` → `2429.12` (`MCTS-64`) → `2694.37` `[2641.87, 2750.35]` (`MCTS-256`, `80.0%` vs SF `2600`)**.
- **`5 × 4` Iso-FLOP Pareto Law (`1,680` Audited Strict-FIDE Games, `88.8%` Checkmates, §10.2):** On `LoopChess-1M`, **`(R=8, N=4) = 2261.24` beats `(R=2, N=16) = 1989.78` by `+271.46` Elo (`z=+3.79, p=1.49e-4`) at `-20.9%` nominal (`-15.2%` empirical) FLOPs**, while `0/4` `R=12` cells reach the Pareto frontier.
- **DeepMind 10,000-Puzzle Benchmark & 156M Overlap Audit (`307/10,000 = 3.07%` overlap → `9,693` strictly disjoint, §9.1 & §9.3):** Dense `scale_50m` solves **`79.85%` full / `80.42%` disjoint** (Elo `2003.95`); Looped `LoopChess-50M` climbs **`21.14%` (`R=1`) → `75.31%` full / `75.95%` disjoint (`R=8`, `+54.17 pp / +954.6` Elo)**; `2,359`-step continuous PLN shifts the peak past `R=8` to **`R=12` (`74.69%`)** and lifts `R=32` by **`+6.88 pp / +135.8` Elo (`63.75% → 70.63%`)**; `LoopChess-1M` (`0.00%` overlap, `7.1×` less data than `d3xvn/pawn`) solves **`67.48%`** (`+20.11 pp` from `R=1→8`, Elo `1732.8`).
- **`INTERP #9-v2` Plato's Key (`3A`/`3B`) & Frozen `50M → 1M` Platonic Map (§9.5 & §10.5):** Closed-form thin-SVD Procrustes transplants `50M ↔ 50M` states at **`57.5%` top-1 (`L4→r2`)** & **`80.5%` `CF_B` (PLN `L12→r4`)**; **3A** 3-model transitive chain retains **`100.0%` top-1 / `96.2%` `CF_B`** (`L12→r6→r8`); **3B** top-8 (`12.5%` board) PV-square surgery hits **`53.5%` `CF_B` (`4.73×` Random-8, `p = 1.21e-17`)**; frozen `50M → 1M` Platonic Map (`0.00%` overlap, `‖R_r R_rᵀ − I_128‖_F <= 3.36e-14`) delivers **`31.64%` (`81×` random)** zero-training `r=8` coda graft.
- **`INTERP #10-v2` WSP, `INTERP #11` Latent Safety & Live `320g` Circuit Breaker (§9.6, §10.3–§10.4):** Zero-grad `<0.2%` WSP (`77,313` params) `100%` un-saturates `E[R]` (`7.63→8.38`) & beats PLN on `NGR` (`15.64` vs `15.74`); `INTERP #11` proves **`95.3%` top-8 PV Sufficiency** (`50M-PLN R=12`, `p=1.16e-10`), `0.869–0.910` disjoint puzzle error AUROC, and an **honest `11C` dense `R ∈ {1..12}` early-exit null** (`LoopChess-50M` `ouro_cdf` `100%`-peak GFLOP savings = `-2.57%` puzzles / `+0.07%` val; naive intermediate-coda policies lose `-2%` to `-229%` GFLOPs); our unsupervised `|V_8 − V_1|` **Circuit Breaker** (`14` triggers × `4` budgets screened) cuts static `1M` `bench200` CP **`-39.5%` (`22.45`, `perm_p=0.0002`, 14-trigger Bonf. `p_adj=0.0028`)** & blunders **`-40.9%`** (`p_adj=0.0224`) at `3×` less compute, and in **live `320`-game strict-FIDE `2 × 2` factorial matches** (`tau_30=0.048834`, **pilot `2 × 2` evidence** for an Oversight-Capacity Threshold hypothesis), Arm C (`CB → MCTS-64`, `10.51` emp GF) hits **`2293.94`** vs matched-FLOP Random `2170.88` (**`+123.06` Elo**, game `p_one_sided=0.0222 / p_two_sided=0.0444`, pair `p_two=0.0708`, perm `p_two=0.1228`, `2×2` int. `p_two=0.2132`, `2.68×` Elo/extra-GF) & K1 Always-`MCTS-16` (`+129.42` Elo, pair `p_one=0.0251 / p_two=0.0501`) while revealing an honest shallow-verifier null at `MCTS-16` (`2071.16` vs `2078.18`, `p_two=1.0`).
- **Board Representation & *LoRA Without Regret* (`E0 → E2a vs E2b`):** Piece-by-Square coordinates + All-Linear LoRA `lr=2e-4` tripled strict move legality (`21.0% → 63.5%`); at `20K` mixed rows (`7M` tokens), All-Linear `r=64` (`E2a`: `66.2%` legal, `21.4%` 900-Puzzles, `45.2%` 1K-ChessQA, `90%` English / `0%` leak) beat 100%-parameter Full-FT (`E2b`) on all 7 suites.
- **Reward Hacking Diagnosed & Fixed (`E3a → E3b`):** Caught naive WDL-DAPO collapsing to `60.3%` `a`-file pawn pushes (`unique_moves: 528 → 206`); quadratic `sharp_wdl` restored diversity (`443` moves, `1.5%` a-pawns), lifted strict legality **`+10.3 pp` (`76.5%`)**, MAR **`+3.0 pp`**, and **emergent CoT V2 faithfulness `+10.0 pp` (`70.7%`) with zero CoT reward**, while `--avoid-repetition` exposed a `+231` Elo stateless draw mirage and revealed `+27.3` Elo clean RLVR gain (plus wins vs. `Maia-1100`).
- **Zero-Slop `4B` AI Chess Coach (`E5`):** Strict Verifier V2 + deterministic tactical facts + Stockfish-free Coach-GRPO took `Qwen3-4B` from `58.0% → 92.0%` All-Clean (`100%` L1/L2 spoiler-free, `0%` slop), beating both `Gemma-4-26B` Teacher (`88.7%`) and Weak `V1-GRPO` (`89.3%`); Play→Coach transfer (`Arm B`: `E3b → Coach`) reached `91.0%` All-Clean with `+4.5 pp` deeper tactical fact coverage (`81.7%`).
- **Mechanistic Interpretability (`INTERP #1–#4`):** Pinpointed a **`0.43%`-of-heads Piece-Tracker circuit in Layers 26–29** (`L27.H17`, `L29.H9`, `L26.H20/24`, `L28.H2`, **`3.0×` causal ablation drop** `-12.0 pp` vs. `-4.0 pp` layer-matched random) driving a **Layer 30–35 board rebound**, proved the A-Pawn Hack is a **low-rank `L34–L35` output shortcut** (`eff_rank: 12.8 → 11.4`, peak `L35`) vs. clean RLVR (`peak L17`), causally dialed boilerplate slop `0% → 36%` via the linear `Arm C − Arm A` Goodhart vector, and proved `<think>` is `100%` causally load-bearing (`100/100` sabotage flips).

---

## Two-Track Architecture

> See [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md) for the full Architecture Decision Record (`ADR-001`–`ADR-008`) and [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) for reproducible multi-machine setup and GPU workflows.

### Track 1 — Research & RL (`v0` / `v1` / `v1.5`)

| Track | Model | Role |
|-------|-------|------|
| **v0 (Legacy Control)** | `Qwen/Qwen2.5-3B-Instruct` | 3B baseline selected in [Phase 0 benchmarks](docs/phase0/BASELINE_REPORT.md) |
| **v1 (Fast RL Backbone)** | `Qwen/Qwen3-4B` | 4B text-only reasoning backbone with native `<think>` alignment |
| **v1.5 (Hybrid Reasoning)** | `Qwen/Qwen3.5-4B` | 4B hybrid Gated DeltaNet reasoning backbone (`transformers>=5.2`) |

Key capabilities:
- **Model-Agnostic Prompting & Board Representation**: Single source of truth in `src/chessfm/config.py` (`build_chat_prompt`) using `tokenizer.apply_chat_template` with ChatML fallback and optional ASCII+FEN board rendering (`--include-ascii`).
- **Best-Line SFT & Leakage-Free Splits**: Completion-only loss (`train_sft.py`), FEN-level splitting (`training/split.py`), phase-stratified sampling across opening/middlegame/endgame (`data_generation/phase_sampler.py`), and deterministic `$0`-API best-line trace construction (`data_generation/coaching_dataset.py`).
- **Merged SFT → Staged GRPO**: LoRA adapters merge cleanly (`--merge-and-save`) into a standalone checkpoint before staged GRPO (`rl/train_grpo.py`):
  - **Stage 0** — Legality (`+1` legal / `-1` illegal) + `<think>` format and length-budget shaping (Stockfish-free).
  - **Stage 1** — Adds Stockfish move quality relative to the engine's best move.
  - **Stage 2** — Adds opponent-reply delta (evaluation after Stockfish's best counterplay).
  - Engine errors are isolated as neutral infrastructure failures and abort training if the failure rate exceeds 5%.
- **100%-Legal Constrained Decoding**: Trie-based UCI `LogitsProcessor` (`rl/constrained_decoding.py`) masks illegal move continuations after `</think>` at inference time without altering pre-move reasoning.

### Track 2 — AI Chess Coach (`v2` & Distilled Compact Students)

| Role | Model (Apache-2.0, Ungated) | Purpose |
|------|-----------------------------|---------|
| **v2 (Workstation Coach)** | `unsloth/gemma-4-E4B-it` / `google/gemma-4-E4B-it` | Local / Ollama multimodal chess coaching |
| **Browser Student** | `Qwen/Qwen3.5-0.8B` | Distilled compact WebGPU narration model |
| **Local Student** | `google/gemma-4-E2B-it` | Compact local / Ollama narration model |
| **Offline Prose Writer** | `google/gemma-4-26B-A4B-it` / `Qwen/Qwen3.6-35B-A3B` | Zero-API vLLM data writer filtered 100% by `ACT-Eval` |

Key capabilities:
- **Stockfish MultiPV Partial Strategy Trees & WDL Classification** (`coach/classifier.py`): Evaluates candidate lines, computes win-probability deltas, and classifies moves (`brilliant`, `best`, `good`, `inaccuracy`, `mistake`, `blunder`).
- **Maia-2 Human-Elo Calibration (600–2600)** (`coach/maia_sidecar.py`): Estimates human move probabilities at the student's target Elo and flags practical traps where engine-best lines diverge from likely human replies.
- **3-Level Socratic Hints with 0% Spoilers** (`coach/socratic.py`): Progressive coaching hints (Level 1 strategic theme → Level 2 target piece/square → Level 3 tactical mechanism) verified by `contains_move_spoiler` so answers are never leaked.
- **ACT-Eval Deterministic Claim Verifier** (`coach/verifier.py`): Audits natural-language coaching claims (checks, captures, hanging pieces, legal moves, tactical motifs) directly against `python-chess` board ground truth.
- **Full-Game PGN Review, Openings & Spaced-Repetition Drills** (`coach/game_review.py`, `coach/openings.py`, `coach/drills.py`, `coach/importers.py`): Analyzes PGNs and public Lichess/Chess.com games, detects ECO openings/traps, extracts critical turning points, and schedules SM-2 practice drills.
- **Offline Interactive Coach Studio UI** (`coach/server.py`, `coach/static/index.html`): Zero-dependency Python stdlib HTTP server (`python -m chessfm.coach.server` or `chessfm-coach`) supporting deterministic Stockfish+Maia coaching out of the box and optional local Ollama LLM narration (`OLLAMA_HOST`, `CHESSFM_OLLAMA_MODEL`).

---

## 4-Tier Evaluation Suite

Run the full structured harness locally with:

```bash
python -m chessfm.eval.suite --demo
# or via installed console script:
chessfm-eval-suite --demo
```

| Tier | Scope | Metrics |
|------|-------|---------|
| **Tier 1 — Static Engine Metrics** | Move quality & formatting | Legal-move rate, `<think>...</think>` format adherence, ACPL, Move Accuracy Rate (MAR), mean WDL win-probability loss, exact puzzle accuracy |
| **Tier 2 — Board-State Probing (ChessQA)** | Spatial comprehension | Deterministic accuracy on side to move, piece on square, move legality, and legal move count |
| **Tier 3 — Coaching Faithfulness (ACT-Eval)** | Groundedness & pedagogy | Deterministic claim verification rate (`verify_claims`) and Socratic spoiler rate (`contains_move_spoiler`) |
| **Tier 4 — Paired Color-Balanced Match** | Head-to-head play | Overall and White/Black split W-D-L, 95% Wilson CI, rough Elo indicator, and reproducibility metadata |

> Note: `legal rate`, `format adherence`, ACPL, and paired W-D-L are the primary reported metrics. Any Elo figure printed by the evaluator is an informal ballpark indicator derived from Stockfish skill levels, not a validated rating.

---

## Getting Started

```bash
# 1. Create venv, install Stockfish, and install package + dev tools
./setup_env.sh
source venv/bin/activate

# 2. Run the 4-tier evaluation suite in demo mode
python -m chessfm.eval.suite --demo

# 3. Launch the offline Interactive Coach Studio UI
python -m chessfm.coach.server --host 127.0.0.1 --port 8000

# 4. Verify the SFT data pipeline (dedupes by FEN, writes data_manifest.json)
python -m chessfm.data_generation.convert_to_training
python -m chessfm.training.train_sft --data data_generation/sft_train.jsonl --dry-run
```

Installed console scripts after `pip install -e .`:
`chessfm-convert`, `chessfm-generate-data`, `chessfm-distill-teacher`, `chessfm-fetch-fens`, `chessfm-train-sft`, `chessfm-train-grpo`, `chessfm-evaluate`, `chessfm-coach`, `chessfm-eval-suite`, `chessfm-uci`.

---

## Cloud & Local Workflows

See [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) for full multi-machine setup, environment variables, and end-to-end training commands.

### Modal GPU Runner — `scripts/modal_train.py`

```bash
pip install modal && modal setup

# End-to-end smoke pipeline: merged SFT -> GRPO Stage 0 -> Stockfish eval
modal run scripts/modal_train.py --task smoke-pipeline --track v1 --include-ascii

# Individual stages (v0, v1, v1.5, v2/coach, student, student-e2b, teacher)
modal run scripts/modal_train.py --task sft --track v1 --epochs 3 --include-ascii
modal run scripts/modal_train.py --task sft --track v1.5 --epochs 3 --include-ascii
modal run scripts/modal_train.py --task grpo --track v1 --stage 0 --steps 500 --include-ascii
modal run scripts/modal_train.py --task distill-teacher --track teacher --limit 1000
modal run scripts/modal_train.py --task eval --games 20 --stockfish-level 1
modal run scripts/modal_train.py --task coach-eval
modal run scripts/modal_train.py --task export-gguf --model <vol>/checkpoints/sft_smoke/final_merged

# Pull artifacts back locally
modal volume get chessfm-artifacts results ./results
modal volume get chessfm-artifacts checkpoints ./checkpoints
```

### Kaggle Cloud TPU (`TPU v5e-8`, JAX/Flax + Muon) — `scripts/kaggle_tpu_train.py`

```bash
# Train Dense 50M or LoopChess-50M directly on free Kaggle TPU v5e-8 streaming ChessPos64 shards from R2
python scripts/kaggle_tpu_train.py --preset loop_50m --r2-base-url https://<bucket-url> --steps 10000
```

### Kaggle Notebook (2x T4 GPU, Resumable 12h Sessions) — `scripts/kaggle_train.py`

```bash
# Inside a Kaggle Notebook cell
!apt-get -qq update && apt-get -qq install -y stockfish
!python scripts/kaggle_train.py --task pipeline \
    --model unsloth/gemma-4-E4B-it \
    --stage 0 --steps 500 \
    --output /kaggle/working/checkpoints \
    --include-ascii --resume

# Or run individual stages
!python scripts/kaggle_train.py --task sft --model Qwen/Qwen3-4B --epochs 3
!python scripts/kaggle_train.py --task grpo --stage 1 --steps 500 --resume
!python scripts/kaggle_train.py --task eval --games 20 --stockfish-level 1
```

### Local Ollama GGUF Export — `scripts/export_gguf.py`

```bash
# Preview the generated Modelfile and conversion command without llama.cpp
python scripts/export_gguf.py \
    --model checkpoints/sft_coach/final_merged \
    --output exports/chesscoach-gemma4 \
    --quant q4_k_m \
    --family gemma4 \
    --dry-run

# Export GGUF and register with Ollama
python scripts/export_gguf.py \
    --model checkpoints/sft_coach/final_merged \
    --output exports/chesscoach-gemma4 \
    --quant q4_k_m \
    --family gemma4
ollama create chesscoach -f exports/chesscoach-gemma4/Modelfile
```

---

## Reproducibility & Testing

No fabricated Elo ratings or uncommitted GPU metrics are claimed in this repository. Verified local Stockfish-16 baselines and CPU micro-experiments are documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). Model checkpoints (`checkpoints/`), raw evaluation outputs (`results/`), and large training corpora are gitignored and regenerated via the commands below.

| Verification / Artifact | Command | Verified Result / Output |
|-------------------------|---------|--------------------------|
| Lint & formatting | `venv/bin/ruff check . && venv/bin/ruff format --check .` | Clean pass in CI |
| Unit & integration suite | `venv/bin/python -m pytest --cov=chessfm --cov-report=term-missing` | 1,335+ passing tests, 94.8%+ coverage (CI gate ≥80%) |
| Web / JS unit suite | `node --test web/tests/*.test.mjs` | 72/72 passing tests across 11 files (Coach, Dashboard, LoopChess Lab) |
| DeepMind 10K puzzles + overlap audit | `python -m chessfm.eval.puzzles --checkpoint <ckpt> --preset loop_50m --loops 1,2,4,8,16,32 --download` | Exact-sequence puzzle accuracy, 1D MLE puzzle Elo & 34-byte shard overlap |
| MCTS-16/64/256 UCI engine (`chessfm-uci`) | `chessfm-uci --checkpoint <ckpt> --preset loop_1m --looped --loops 8 --nodes 256 --batch-size 16` | Strict-FIDE `400`-ply batched PUCT/Gumbel MCTS over standard UCI stdio |
| `INTERP #9-v2` Plato's Key (`3A`/`3B`) | `python scripts/run_platos_key_v2.py --val-shard <val.bin> --output-dir results/phase3_platos_key_v2` | 3-model transitive chain (`3A`) & localized top-8 PV-square surgery (`3B`) |
| `INTERP #10-v2` Zero-Grad WSP vs. PLN | `python scripts/run_wsp_edit.py --baseline-ckpt <base> --pln-ckpt <pln> --val-shard <val.bin> --stage all` | `<0.2%` zero-gradient weight-space surgery vs. gradient PLN on CPU (`$0`) |
| `INTERP #11` Latent Safety & Circuit Breaker | `python scripts/run_latent_safety.py && python scripts/run_circuit_breaker.py` | Pre-move blunder AUROC, 11B PV sufficiency, 11C GFLOP Pareto & Circuit Breaker |
| TRL CPU smoke test | `venv/bin/python -m pytest tests/test_training_smoke.py` | 1 real SFT step + 1 real GRPO step (`sshleifer/tiny-gpt2`) |
| 4-Tier Eval Suite | `python -m chessfm.eval.suite --demo` | Structured JSON report across Tiers 1–4 |
| Open-weight distiller dry-run | `python -m chessfm.data_generation.distill_open_teacher --dry-run --limit 5` | Validates engine-fact schema and teacher prompts (no GPU) |
| Data conversion & manifest | `python -m chessfm.data_generation.convert_to_training` | `data_generation/sft_train.jsonl` + `data_manifest.json` |
| SFT dry-run validation | `python -m chessfm.training.train_sft --data data_generation/sft_train.jsonl --dry-run` | Schema & split validation (no GPU) |
| SFT training (GPU) | `python -m chessfm.training.train_sft --data data_generation/sft_train.jsonl --merge-and-save` | LoRA + merged checkpoint under `checkpoints/` |
| GRPO training (GPU) | `python -m chessfm.rl.train_grpo --stage 0 --steps 2000 --checkpoint-every 500` | RL checkpoint under `checkpoints/` |
| Stockfish match eval (GPU) | `python -m chessfm.rl.evaluate --model <checkpoint> --games 50` | `results/eval_<timestamp>.json` + `results/pgns/eval_<timestamp>.pgn` |

Each evaluation run records reproducibility metadata (git revision, seed, opponent level, fixed Stockfish search depth, and opening set) and alternates White/Black colors by default (`--no-alternate-colors` to pin a side).

---

## Committed Sample Data

The repository includes small Stockfish-16-verified sample datasets for deterministic pipeline verification; full corpora are generated on demand:

| File | Contents |
|------|----------|
| `data_generation/all_sft_data.jsonl` | Raw engine-validated samples (85 rows) |
| `data_generation/sft_train.jsonl` | Cleaned `prompt`/`completion` dataset (40 rows, deduped by FEN, >200 cp blunders removed) |
| `data_generation/coaching_sample.jsonl` | Phase-balanced coaching sample (240 rows, 0 claim violations, 0 Socratic L1/L2 spoilers) |
| `data_generation/eval_benchmark.jsonl` | Phase-balanced benchmark FENs (40 rows, Stockfish depth-10 ground truth) |
| `data_generation/positions.txt` | 25,000 elite-game FENs (position pool) |
| `data_generation/data_manifest.json` | Provenance manifest (counts, sources, timestamp) |

---

## Project Structure

```
chess-fm/
├── README.md                     # Project overview and documentation
├── AGENTS.md                     # Developer and agent operational guide
├── pyproject.toml                # Packaging, console scripts, ruff, pytest, coverage
├── setup_env.sh                  # Local venv + Stockfish setup
├── docs/
│   ├── BLOG_POST.md              # Full technical write-up (RLVR, Goodhart fixes, Mech-Interp)
│   ├── BENCHMARKS.md             # Verified local, v1 & v2 (Phase 1–4) benchmarks
│   ├── EXPERIMENT_LOG.md         # Complete run ledger, W&B links, and failure autopsies
│   ├── ARCHITECTURE.md           # Module and dataflow architecture
│   ├── DESIGN_DECISIONS.md       # Architecture Decision Record (ADR-001 to ADR-008)
│   ├── TRAINING_GUIDE.md         # Multi-machine setup and GPU training workflows
│   ├── EXPERIMENTS.md            # Reproducible CPU/Stockfish micro-experiments
│   └── phase0/                   # Phase 0 baseline reports
├── scripts/                      # Cloud & local deployment runners
│   ├── modal_train.py            # Dual-image Modal GPU runner (RL, distillation, eval, interp, v2 pretrain)
│   ├── kaggle_tpu_train.py       # Free Kaggle TPU v5e-8 JAX/Flax runner for Dense & LoopChess
│   ├── eval_loop1m_suite.py      # LoopChess-1M full eval, Mech-Interp & Cross-Scale Plato's Key suite
│   ├── eval_pln_r8_compare.py    # Continuous PLN R>8 controlled before/after evaluation harness
│   ├── run_platos_key.py         # INTERP #9-v2 closed-form thin-SVD Procrustes transplantation runner
│   ├── run_platos_key_v2.py      # INTERP #9b/9c-v2 3-model transitive chain (3A) & top-8 PV surgery (3B)
│   ├── run_wsp_edit.py           # INTERP #10-v2 zero-gradient surgical WSP vs. PLN CPU runner
│   ├── run_latent_safety.py      # INTERP #11 blunder monitoring, causal reversal & early-exit Pareto runner
│   ├── run_circuit_breaker.py    # Latent Oversight Circuit Breaker Mode A/B CPU runner
│   ├── run_interp_suite.py       # Mechanistic Interpretability A100 suite runner
│   ├── kaggle_train.py           # Resumable Kaggle 2x T4 runner
│   └── export_gguf.py            # GGUF conversion + Ollama Modelfile generator
├── src/chessfm/
│   ├── config.py                 # Central config, model tracks, chat/ASCII/Piece-List prompts
│   ├── fens.py                   # Shared FEN/JSONL readers
│   ├── load_model.py             # Quantized & PEFT model loading
│   ├── chess_transformer/        # ChessFM v2: Dense & Looped 64-square Chess Transformers
│   │   ├── model.py              # Dense bidirectional Smolgen/GAB + QK-Norm + SwiGLU backbone
│   │   ├── looped_model.py       # LoopChess-50M & LoopChess-1M (Ouro, Huginn/Dory, MoR, UpLoop, Shootout v2)
│   │   ├── heads.py              # Policy, FP32-guarded HL-Gauss WDL, MLH & Multi-Ply PV heads
│   │   ├── board_encoding.py     # Lc0-compatible (B, 64, 112) planes & canonical leakage keys
│   │   ├── move_vocab.py         # Deterministic 1,968-move UCI action vocabulary
│   │   ├── data.py               # 64-byte ChessPos64 shards & zero-disk R2RangeRingBuffer
│   │   ├── muon.py               # PyTorch Muon / NorMuon hybrid optimizer
│   │   ├── selfplay_rl.py        # Prior-Directed Exploration Self-Play RL
│   │   └── jax_tpu/              # Standalone JAX/Flax + Optax Muon TPU trainer & Platonic Distillation
│   │       ├── train_jax.py      # Multi-chip SPMD trainer, static-scan masked PLN & Gate-K6 parity
│   │       └── platonic_distill.py # Frozen float64 semi-orthogonal Procrustes 50M->1M distillation
│   ├── engine/                   # ChessFM v2: Search, UCI & 4-Graph Split WebGPU ONNX
│   │   ├── mcts.py               # Batched Gumbel Sequential Halving & Virtual-Loss PUCT MCTS
│   │   ├── tt.py                 # Repetition-safe Zobrist Transposition Table
│   │   ├── syzygy.py             # Graceful-disable Syzygy tablebase prober
│   │   ├── uci.py                # Standard UCI stdio engine (chessfm-uci) with finite-output guards
│   │   ├── match_eval.py         # fastchess command builder & pentanomial SPRT analytics
│   │   └── export_onnx.py        # Dense & 4-graph Looped (prelude/core_step/coda/halt_gate) ONNX export
│   ├── interp/                   # Mechanistic Interpretability & Latent Safety library (v1 LLM + v2 Loop)
│   │   ├── probes.py             # 64-square linear board probes & orthogonal random controls
│   │   ├── lora_svd.py           # Exact QR-SVD per-layer & Attn-vs-MLP weight diffing
│   │   ├── circuits.py           # Logit lens, <think> sabotage, BPE Piece-Tracker head circuits
│   │   ├── loop_dynamics.py      # Cyclic fixed points, Sylvester oscillation & PV-square attribution
│   │   ├── jacobian_lens.py      # Virtual-Unrolling R x R Jacobian Lens transport regimes
│   │   ├── platos_key.py         # INTERP #9-v2 closed-form Orthogonal Procrustes SVD (3A/3B)
│   │   ├── wsp_edit.py           # INTERP #10-v2 zero-gradient surgical weight-space editing (WSP)
│   │   ├── latent_safety.py      # INTERP #11 blunder monitoring, 11B PV patching & 11C GFLOP Pareto
│   │   └── circuit_breaker.py    # Unsupervised Latent Oversight Circuit Breaker (Mode A & Mode B)
│   ├── coach/                    # AI Chess Coach stack
│   │   ├── classifier.py         # MultiPV Partial Strategy Trees & WDL classification
│   │   ├── maia_sidecar.py       # Maia-2 human-Elo (600-2600) calibration & traps
│   │   ├── socratic.py           # 3-level Socratic hints + 0%-spoiler verifier
│   │   ├── tactical_facts.py     # Deterministic 11-pattern python-chess tactical extractor
│   │   ├── coach_rewards.py      # Stockfish-free Strict V2 & V1 Coach-GRPO rewards
│   │   ├── verifier.py           # ACT-Eval Strict V2 claim & boilerplate-slop verifier
│   │   ├── game_review.py        # Full-game PGN review & weakness profiler
│   │   ├── openings.py           # ECO opening & trap classifier
│   │   ├── drills.py             # SM-2 spaced-repetition drill engine
│   │   ├── importers.py          # Lichess & Chess.com public game importers
│   │   ├── multimodal.py         # CoachOrchestrator Q&A pipeline
│   │   ├── server.py             # Offline Coach Studio HTTP server & REST API
│   │   └── static/index.html     # Interactive Coach Studio UI
│   ├── data_generation/
│   │   ├── coaching_dataset.py   # Motif detection & $0-API best-line/coaching builder
│   │   ├── distill_open_teacher.py # Zero-API open-weight rejection-sampled distiller
│   │   ├── phase_sampler.py      # Opening/middlegame/endgame stratified sampling
│   │   ├── build_corpus.py       # Stockfish-verified sample corpus builder
│   │   ├── convert_to_training.py
│   │   ├── generate_synthetic_data.py
│   │   ├── download_positions.py
│   │   └── fetch_elite_data.py
│   ├── eval/
│   │   ├── match_rules.py        # Unified strict-FIDE 400-ply termination (zero claim_draw=True)
│   │   ├── suite.py              # 4-Tier Evaluation Suite (Static, ChessQA, ACT-Eval, Match)
│   │   ├── puzzles.py            # DeepMind 10,000-puzzle evaluator & 34-byte shard overlap audit
│   │   ├── bradley_terry.py      # Paired multi-anchor Bradley-Terry Elo + bootstrap CI
│   │   ├── pass_at_k.py          # Stratified pass@1..pass@k + move entropy evaluator
│   │   └── forgetting.py         # 100-item general-English catastrophic-forgetting probe
│   ├── rl/
│   │   ├── chess_env.py          # Chess environment
│   │   ├── constrained_decoding.py # 100%-legal & repetition-aware UCI LogitsProcessor
│   │   ├── engine.py             # Stockfish helpers & failure accounting
│   │   ├── move_utils.py         # Move/FEN parsing utilities
│   │   ├── rewards.py            # Staged GRPO, WDL, and anti-hack sharp_wdl rewards
│   │   ├── train_grpo.py         # TRL GRPO/DAPO training entry point
│   │   └── evaluate.py           # Batched paired color-balanced evaluator
│   ├── training/
│   │   ├── manifest.py           # Reproducible run_manifest.json writer
│   │   ├── split.py              # Leakage-free FEN-level train/val split
│   │   └── train_sft.py          # SFT training + adapter merging
│   ├── benchmarks/phase0/        # Phase 0 model-selection benchmarks
│   └── scripts/                  # Tokenizer audit & model download helpers
├── web/                          # Zero-server GitHub Pages Coach, Dashboard & 3-Model LoopChess Lab (web/loopchess.html)
├── data_generation/              # Committed sample data & manifest
└── tests/                        # Unit, integration, interp, and TRL smoke tests
```

---

## Documentation & References

- [Interactive LoopChess Browser Lab (`web/loopchess.html`)](https://ArmaanSethi.github.io/chess-fm/loopchess.html) — Live Thinking Loops Slider (`R=1..64`), 3 Real-Weight Models (`50M` / `50M-PLN` / `1M`), 8×8 PV-Square Delta Heatmap & Local 4-Graph WebGPU ONNX Loader
- [Technical Blog Post (`docs/BLOG_POST.md`)](docs/BLOG_POST.md) — Post-Training, Reward Hacking, and Mechanistic Interpretability Under Verified Oracles
- [Verified Benchmarks (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md) — Local, v1 & v2 (`2892.18` Super-GM `scale_50m MCTS-256`, `3,040` Strict-FIDE `400`-Ply Games, `5 × 4` Iso-FLOP Pareto Law, `320g` Live Circuit Breaker `2 × 2` Factorial, 10K Puzzles, `LoopChess-1M`, *Plato's Key* `3A`/`3B`, WSP, `INTERP #11` & Frozen Platonic Map) Tables
- [Experiment Log (`docs/EXPERIMENT_LOG.md`)](docs/EXPERIMENT_LOG.md) — Complete Run Ledger & Failure Autopsies
- [Design Decisions (ADR-001 to ADR-008)](docs/DESIGN_DECISIONS.md)
- [Reproducible Setup & Training Guide](docs/TRAINING_GUIDE.md)
- [CPU & Stockfish-16 Micro-Experiments](docs/EXPERIMENTS.md)
- [Architecture Overview](docs/ARCHITECTURE.md)
- [Phase 0 Baseline Report](docs/phase0/BASELINE_REPORT.md)
- **Related Work:** [`d3xvn/pawn`](https://huggingface.co/d3xvn/pawn) (compact `0.94M` chess Transformer), Stanford Hazy Research *Plato's Key* (Procrustes representation alignment), MIT CSAIL Weight-Space Editing (WSP), `@JackYuan35` (hand-written chess networks / `WhiteBox` NNUE extraction), [GRPO](https://arxiv.org/abs/2402.03300), [DeepSeek-R1](https://arxiv.org/abs/2501.12948), [ChessLLM](https://arxiv.org/abs/2501.17186)

---

## License

MIT
