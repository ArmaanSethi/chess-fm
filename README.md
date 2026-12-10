# ChessFM

> Open-source **Dense & Recurrent-Depth (Looped) 64-square Chess Transformers** in JAX/Flax + PyTorch, batched MCTS/UCI engine, zero-slop 4B AI Chess Coach, and exact-oracle mechanistic interpretability.

[![CI](https://github.com/ArmaanSethi/chess-fm/actions/workflows/ci.yml/badge.svg)](https://github.com/ArmaanSethi/chess-fm/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/ArmaanSethi/chess-fm)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Stack](https://img.shields.io/badge/Stack-JAX%2FFlax%20TPU%20%7C%20PyTorch%20%7C%20WebGPU%20ONNX-blue)

---

## Overview

> **Interactive LoopChess Browser Lab (v2):** [**ArmaanSethi.github.io/chess-fm/loopchess.html**](https://ArmaanSethi.github.io/chess-fm/loopchess.html) ([`web/loopchess.html`](web/loopchess.html)) · **Interactive Visual Blog (v1):** [ArmaanSethi.github.io/chess-fm/blog.html](https://ArmaanSethi.github.io/chess-fm/blog.html) ([GitHub Edition](docs/BLOG_POST.md)) · **Live Browser Coach:** [ArmaanSethi.github.io/chess-fm](https://ArmaanSethi.github.io/chess-fm/) · **Benchmarks Dashboard:** [dashboard.html](https://ArmaanSethi.github.io/chess-fm/dashboard.html)

ChessFM spans two open-source generations, both verified end-to-end in CI (**1,435 passing Python tests, 95.19% coverage, 72/72 JS tests**, MIT license — full reproducible tables in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

### ChessFM v2 — Chess-Native Dense & Looped Transformers (Trained, Search-Scaled & Mechanistically Audited)

Causal text LLMs burn ~99% of their FLOPs on autoregressive English tokens rather than 2D spatial calculation (stalling v1 playing strength at `338.7` de-biased Bradley-Terry Elo). **ChessFM v2** trains chess-native 64-square Dense (`scale_50m`, `58.18M`), Recurrent-Depth Looped (`LoopChess-50M`, `40.82M`, `-29.8%` params), and Ultra-Compact Looped (`LoopChess-1M`, `928,291` params, `< 0.94M`) Transformers from scratch on **156M `ChessPos64` Stockfish positions** — leaping **`+2,062` Elo** zero-search (`2401.14` strict-FIDE `400`-ply), sealing **all three `80/80` Super-GM `MCTS-256` ladders** (`LoopChess-50M R=8` **`2940.33`**, `LoopChess-50M-PLN R=12` **`2904.20`** [`+12.02` over Dense `p_two=0.789`, `-36.13` vs Base `p_two=0.434`, SF 3190 `30.0%`], and `Dense scale_50m` **`2892.18`**) alongside sealed `160/160` `PLN-R8 nodes=1` (`2205.91`), `80/80` `MCTS-16` (`2589.78`), and `80/80` `MCTS-64` (`2681.83`), **sealing `100/100g` Direct Gumbel `MCTS-64` H2H #1** (`Loop-50M R=8` vs `Dense 58.2M`: honest negative finding `23W–16D–61L = 31.00%`, `ΔElo = -138.99 [-209.91, -77.71]`, `p_perm_two=0.000070`), advancing **`84/100g` Direct `MCTS-64` H2H #2** (`PLN-R12` vs `Base R=8`: `34W–15D–35L`, `41.5/84 = 49.40%`, `ΔElo = -4.14 [-79.97, +71.30]`, `p_perm_two=1.0000` — an exact statistical tie with `c6` `16g` remaining) and launching **`14/100g` Direct PUCT `MCTS-256` H2H #3** (`Loop-50M R=8` vs `Dense 58.2M`, `c1`: `5W–5D–4L = 53.57%`, `ΔElo = +24.86 [-190.85, +265.10]`, `p_perm_two=1.0000`), completing our **Zero-Grad Representation Lab (`ZG-1..ZG-4`)** and **`INTERP #13`–`#20` (`interp13.py`–`interp20.py`, `193` sorted exports in `chessfm.interp.__all__`)** — culminating in **`INTERP #19`** (all **`48`** recurrent core heads audited: `Gini = 0.6757` sparsity with `top-8` = `59.52%` positive CP impact, `L1` hub led by `L1H4` `+36.91 cp`, sharp heads strongly load-bearing `ρ = -0.6258` `p = 8.33e-07`, near-total `Base ↔ PLN` routing conservation `ρ = 0.9987` `p = 1.11e-133`, and honest single-head `PLN → Base` patching null corroborating full-stack co-adaptation) and **`INTERP #20`** (**`424`-game, `46,637`-FEN Stockfish 17.1 forensic PGN non-transitivity autopsy** resolving why `PLN R=12` led by `+73.36` on SF ladders yet tied `-4.14` in H2H #2: non-significant Wald discrepancy `-77.50` Elo `p = 0.227`, `83.3%` single-anchor `SF 2400` leverage where SF blundered `10.23%` vs `4.09%` [`p_holm = 0.000474`], exact H2H #2 mirror parity `70.83%` vs `70.00%` conversion / `33.41` vs `33.67` ACPL, `H2` opening-reuse falsified, while `Dense-58M` crushes `Base R=8` transitively via Holm-significant `-8.32 cp` ACPL [`p_holm = 0.0010`] and `+35.49 pp` conversion [`p_holm = 0.000635`]), shipping a **`<1 MiB` (`0.9876 MiB / 1.0356 MB` dec) `q8_core_q4_coda` WebGPU ONNX** bundle with zero Elo loss (`2066.66` SF 17.1 & `57.0%` H2H vs FP32), and verifying **`5,478` strict-FIDE `400`-ply games** across `15` pools (`2,739W / 2,739B`, `4,333` checkmates = `79.10%`, `0` illegal moves, `0` premature 2-fold draws):

| Milestone | Verified Headline Result | Audit / Reproducible Evidence |
|---|---|---|
| **1. Strict-FIDE `400`-Ply Super-GM & H2H** | **`2940.33`** (`80/80`, `Loop-50M N=256`) · **`2904.20`** (`80/80`, `PLN R=12 N=256`) · **`2892.18`** (`scale_50m N=256`) · H2H #1 (**SEALED `100/100g`**): **`-138.99`** (`p=7e-5`) · H2H #2 (`84/100g`): **`-4.14`** (tie) · H2H #3 `N=256` (`14/100g`): **`+24.86`** (`p=1.000`) | **`5,478`** audited games (`15` pools, `2,739W/2,739B`, `0` violations; `79.10%` checkmates), [`BENCHMARKS.md` §10.1–§10.2, §13–§22](docs/BENCHMARKS.md) |
| **2. `<1 MiB` Mixed-Precision ONNX (`P5-C`)** | **`q8_core_q4_coda`** (`0.9876 MiB / 1.0356 MB` dec): **`2066.66`** SF17.1 (`p_two=0.427` vs FP32) & **`57.0%`** H2H vs FP32 | `97.0%` legal top-1 (`110×`/`147×`↓ maxKL vs RTN); **`+21.25 pp`** vs `799.5 KiB` RTN (`400g` strict-FIDE, §11.3) |
| **3. `INTERP #12–#20` & Zero-Grad Lab (`ZG-1..ZG-4`)** | `ZG-1A`: **`74.4%→78.1%`** · `ZG-1B`: **`+5.90 pp`** · `INTERP #18`: **Full-Game Platonic vs Haar (`p_holm=0.0020`) & `N=64` Reversal** · **`INTERP #19`**: **`48`-Head Circuit (`Gini=0.6757`, `L1` hub, `ρ=-0.626`, `Base↔PLN ρ=0.9987`)** · **`INTERP #20`**: **`424g` Non-Transitivity Autopsy (`SF 2400` `p_holm=4.7e-4`, H2H #1 `p_holm<=1e-3`)** | `0` overlap; `48/48` heads verified; `46,637` unique FENs scored live on SF 17.1 (`0` missing); `193` sorted interp exports (§12.3, §13.4–§13.5, §16–§22) |
| **4. `1,200g` Direct H2H Circuit Breaker (`P5-A`)** | `CB→N64` vs `Rand→N64`: **`+27.85` Elo** (`54.0%`, `p_one=0.030/p_two=0.059`) · vs `Always-N16`: **`-20.87` Elo** | **Monitor Recall Threshold Law**: `Always-N16` beats `CB→N64` using `-19.3%` fewer emp GF (`9.03` vs `11.18`, §11.1, §16.1) |
| **5. `LoopChess-1M` Iso-FLOP & 10K Puzzles** | `(R=8,N=4)` beats `(R=2,N=16)` **`+271.46` Elo** (`p_two=1.49e-4`) at `-20.9%` nom FLOPs · `80.42%`/`75.95%`/`67.48%` 10K | `1,680g` `5×4` grid; continuous PLN shifts peak to **`R=12` (`74.69%`)** & lifts `R=32` **`+6.88 pp`** (§9.1, §10.2) |
| **6. `INTERP #9–#11` & Zero-Slop 4B Coach** | **`95.3%`** top-8 PV suff. (`p=1.16e-10`) · `80.5%` `CF_B` (`50M↔50M`) · v1 Coach **`92.0%` All-Clean** | Coach beats `6.5×` larger `Gemma-4-26B` (`88.7%`) with `100%` spoiler-free Socratic hints (§5.2, §9.5–§10.5) |

- **Dense `scale_50m` (`58.18M`, `61.44M` pos) & Super-GM `MCTS-256` (`src/chessfm/chess_transformer/`):** Lc0-compatible `(B, 64, 112)` per-square planes, deterministic `1,968`-move UCI head, Pre-RMSNorm + QK-Norm + SwiGLU + Smolgen/GAB biases, 4 output heads (Policy, FP32-guarded HL-Gauss WDL, MLH, Multi-Ply PV), `Muon`/`NorMuon`/fused-AdamW, and 64-byte `ChessPos64` shards. Reaches **`55.56%` held-out SF top-1**, **`79.85%` full / `80.42%` strictly disjoint** on DeepMind's 10,000-puzzle benchmark (Elo **`2003.95`**), and strict-FIDE `400`-ply Stockfish 17.1 BT Elo scaling from **`2401.14`** `[2331.54, 2471.92]` (`nodes=1`, `160g`) → **`2570.88`** `[2512.35, 2626.98]` (`MCTS-16`, `80g`) → **`2742.46`** `[2681.83, 2803.97]` (`MCTS-64`, `80g`, `+341.32` Elo) → **`2892.18` `[2831.73, 2952.57]` (`SE=31.95`, `MCTS-256` PUCT, `80g`, `+491.04` Elo, `90.0%` [`17W–2D–1L`] vs SF `2600`, `50.0%` [`4W–12D–4L`] vs SF `2800`, `32.5%` [`4W–5D–11L`] vs SF `3000`, `25.0%` [`1W–8D–11L`] vs SF `3190` max `UCI_Elo`, `53` checkmates = `66.25%`, `0` ply caps, `901.63` emp GF/mv with `47.32%` TT reuse)**.
- **Looped `LoopChess-50M` (`40.82M`, `-29.8%` params, `15.36M` pos), Sealed `80/80` Super-GM `MCTS-256`, Controlled `PLN-R8` Ablation & Full Sealed 4-Budget PLN `R=12` Ladder (`looped_model.py`):** Weight-tied sandwich (`2` prelude + `6`-layer Smolgen core looped `R` times + `2` coda = **`52` sequential inference layers at `R=8`**, `64 KiB` FP16 state, zero KV cache) across Ouro, Huginn/Dory, Expert-Choice MoR, UpLoop, and 2026 Shootout v2 regimes (`gram_schmidt`, `loop_mup`, `arloop`, log-domain Sinkhorn `mhc_loop`). Reaches **`51.62%` val top-1**, climbs **`+54.17 pp / +954.6` Elo** from `R=1→8` on DeepMind 10K puzzles (**`75.31%` full / `75.95%` strictly disjoint**, Elo `1897.31`), and scales under strict-FIDE `400`-ply SF 17.1 MCTS from **`2291.21`** `[2217.14, 2360.81]` (`nodes=1`, `160g`) → **`2545.25`** `[2478.18, 2608.47]` (`MCTS-16`, `80g`) → **`2608.47`** `[2538.59, 2669.70]` (`MCTS-64`, `80g`, `+317.26` Elo) → **sealed `80/80` `2940.33` `[2874.12, 3007.49]` (`SE=33.66`, `40W/40B`, `MCTS-256` PUCT: `31W–25D–24L = 54.38%`, `+649.12` over `nodes=1`; `90.0%` [`17W–2D–1L`] vs SF `2600`, `60.0%` [`8W–8D–4L`] vs SF `2800`, `30.0%` [`4W–4D–12L`] vs SF `3000`, **`37.5%` [`2W–11D–7L`] vs SF `3190`** [vs Dense `25.0%`], `55/80 = 68.75%` checkmates, `3,332.61` emp GF/mv, `44.96%` TT reuse, `0` violations — beating Dense `58.2M` `2892.18` by `+48.15` Elo (overlapping 95% CIs) on `-29.84%` stored params & `4×` less data!)**. A `2,359`-step continuous PLN (`R_train ∈ [4, 16]`) fine-tune shifts the 10K puzzle peak past `R=8` to **`R=12` (`74.69%`)**, lifts `R=32` by **`+6.88 pp / +135.8` Elo (`63.75% → 70.63%`)**, and seals the controlled `PLN-R8` ablation plus the **entire 4-budget strict-FIDE `400`-ply `LoopChess-50M-PLN (R=12)` ladder** (all 95% CIs overlap Base `R=8`, §15 & §18.1): **`PLN-R8 nodes=1` (SEALED `160/160g`) = `2205.91 [2137.68, 2269.11]`** (`SE=34.03`, `56W–40D–64L = 47.50%`, `120` CM `75.0%` — isolating **`-85.30` Elo PLN weight tax** vs Base `R=8` [`p_two=0.087021`] vs **`+18.69` `R=8→R=12` depth recovery** [`p_two=0.70203`]); **`PLN-R12 nodes=1` (SEALED `160/160g`) = `2224.60 [2156.79, 2291.30]`** (`SE=35.05`, `-66.61` vs Base `R=8`, `p_two=0.18757`) → **`MCTS-16` Gumbel (SEALED `80/80g`) = `2589.78 [2545.25, 2639.24]`** (`SE=23.26`, `25W–12D–43L = 38.75%`, `68` CM `85.0%`, `482.11` emp GF/mv, **`+44.53` vs Base `R=8` `2545.25` [`p_two=0.274214`]** & `+18.90` vs Dense `58.2M` `2570.88`) → **`MCTS-64` Gumbel (SEALED `80/80g`) = `2681.83 [2614.66, 2754.65]`** (`SE=37.27`, `34W–9D–37L = 48.12%`, `71/80 = 88.75%` checkmates, `+73.36` vs Base `R=8` `2608.47`, `p_two=0.14986`) → **`MCTS-256` PUCT (SEALED `80/80g`, `4/4` anchors `[2600–3190]` ALL `20/20`: SF `2600` `90.0%`, SF `2800` `52.5%`, SF `3000` `30.0%`, SF `3190` `30.0%`) = `2904.20 [2837.82, 2964.55]`** (`SE=31.62`, `28W–25D–27L = 50.625%`, `55` CM `68.75%`, `4,778.22` emp GF/mv, **`+12.02` vs Dense `58.2M` `2892.18` [`p_two=0.789`]**, **`-36.13` vs Base `R=8` `2940.33` [`p_two=0.434`]**, `0` violations). In **SEALED `100/100g` Direct Gumbel `MCTS-64` H2H #1 (`50/50` canonical openings)**, `Loop-50M R=8` trails `Dense 58.2M` (`23W–16D–61L`, `31.0/100 = 31.00%`, `ΔElo = -138.99 [-209.91, -77.71]`, `p_perm_two=0.000070`, pentanomial `{LL:18, LD:9, WL_DD:18, WD:3, WW:2}`, `84.0%` CM); **`84/100g` H2H #2** (`PLN-R12` vs `Base R=8`, `c1..c5`) converges to a **statistical dead tie** (`34W–15D–35L`, `41.5/84 = 49.40%`, `ΔElo = -4.14 [-79.97, +71.30]`, `p_perm_two=1.0000`, `c6` `16g` top-up running); and **Direct PUCT `MCTS-256` H2H #3** (`Loop-50M R=8` vs `Dense 58.2M`, `c1` `14/100g`) opens at **`5W–5D–4L` (`7.5/14 = 53.57%`, `ΔElo = +24.86 [-190.85, +265.10]`, `p_perm_two=1.0000`, `64.29%` CM)** with `c2..c5` running at `$0.00` Modal spend (§22.1).
- **Ultra-Compact `LoopChess-1M` (`928,291` params, `0.00%` puzzle overlap), `<1 MiB` Mixed-Precision ONNX & `5 × 4` Iso-FLOP Pareto Law:** `1+3×R+1` (`26L` @ `R=8`), `d=128`, `gab`, bilinear head, `ouro_halt`, trained on `25.40M` clean pos (`7.1×` less data than `d3xvn/pawn`). Climbs **`47.37% → 67.48%`** (`+20.11 pp / +357.9` Elo, puzzle Elo `1732.8`) on DeepMind 10K puzzles, hits **`49.19%`** 100K `val_shard` top-1, **`0.7622`** macro PV-square AUROC, and scales under strict-FIDE `400`-ply SF 17.1 matches from **`2103.03`** (`nodes=1`, `160g`) → **`2164.52`** (`MCTS-16`, `80g`) → **`2429.12`** (`MCTS-64`, `80g`) → **`2694.37` `[2641.87, 2750.35]`** (`MCTS-256`, `80g` PUCT, **`80.0%` vs SF `2600`**, `87.5%` vs SF `2400`, `95.0%` vs SF `2200`). Using **Inverse Looped Quantization** (`q8_core_q4_coda`: 8-bit `prelude+core`, 4-bit HQQ `coda`, FP16 `halt_gate`, lossless `INT64→INT32` Gather compaction `-64,896 B`), `LoopChess-1M` compresses to **`1,035,553 B = 1,011.28 KiB = 0.9876 MiB` (`1.0356 MB` dec)** with **`192/200 (96.0%)` unmasked / `194/200 (97.0%)` legal top-1** (`110×` lower maxKL `0.0363` vs naive `799.5 KiB` RTN `3.994`; `147×` lower at `R=12`), **real measured `160g` SF 17.1 BT Elo `2066.66 [2005.29, 2127.27]`** (indistinguishable from FP32 `2103.03`, Wald `p_two_sided = 0.4274`), **`100g` Direct H2H vs FP32 `35W–44D–21L` (`57.0%`, `ΔElo = +48.96 [-0.00, +96.19]`, `p_perm_two = 0.0683`, `p_perm_one = 0.0346`)**, and **`+21.25 pp` over naive `799.5 KiB` RTN** (`25.0/40` vs `16.5/40`, `p_perm_one = 0.0433 / p_perm_two = 0.0856`); lossless-parity `q8f16_selective` (`1,208,303 B = 1.1523 MiB / 1.2083 MB` dec) hits **`199/200 (99.5%)`**, `maxKL = 0.00371`, and `52.5%` (`ΔElo = +17.39`, `p_perm_two = 0.4740`) in `100g` H2H vs FP32. Across our `1,600`-game `5 × 4` Iso-FLOP grid (`R ∈ {1,2,4,8,12} × N ∈ {1,4,16,64}`), **`(R=8, N=4) = 2261.24` crushes `(R=2, N=16) = 1989.78` by `+271.46` Elo (`z=+3.79, p=1.49e-4`) at `-20.9%` nominal (`-15.2%` empirical) FLOPs**, while `0/4` `R=12` cells reach the Pareto frontier.
- **Cross-Framework JAX/Flax + PyTorch + 4-Graph WebGPU Split-ONNX (`jax_tpu/`, `src/chessfm/engine/`):** Live JAX `0.11.1` SPMD → `.safetensors` → PyTorch `strict=True` **Gate K6 parity at `6.26e-14` / `1.66e-14` KL** (`<< 1e-5`), Batched MCTS (`BatchedMCTSEngine`), `ORTInferenceBackend` (`ort_backend.py`), `chessfm-uci`, unified strict-FIDE `400`-ply match engine (`src/chessfm/eval/match_rules.py`), frozen cross-scale Platonic Distillation (`jax_tpu/platonic_distill.py`), and 4-graph split WebGPU ONNX (`80.21 MB` `fp16` / `29.01 MB` `q4f16` for 50M; `0.9876 MiB / 1.0356 MB` `q8_core_q4_coda` & `1.1523 MiB / 1.2083 MB` `q8f16_selective` for 1M with `onnxruntime-web@1.24.3` / `min_ort_version: "1.22.0"`).
- **Exact-Oracle Looped Mechanistic Interpretability & Latent Safety (`INTERP #5-v2` – `#20` & Zero-Grad Lab `ZG-1..ZG-4`, `193` sorted exports in `chessfm.interp.__all__`):**
  - *Latent-Loop Circuits (`loop_dynamics.py`, `jacobian_lens.py`):* Unsupervised cumulative per-square state deltas spontaneously localize Stockfish PV squares at **`0.7125` macro AUROC (`50M`) / `0.7622` (`1M`)**, with `62.5%` loop-1 tactical reversal (`50M`), `0.39%` period-2 oscillation, and `8.624` (`50M`) / `11.60` (`1M`) Jacobian transport horizons.
  - *`INTERP #9-v2` Plato's Key (`3A`/`3B`), `INTERP #12` Dark Tactics Recovery & Zero-Grad Representation Lab (`platos_key.py`, `zero_grad_lab.py`, `platonic_distill.py`):* Zero-gradient thin-SVD Procrustes (`‖RᵀR − I‖_F <= 9.58e-14`) transplants `50M ↔ 50M` states at **`80.5%` `CF_B`**, retains `100%`/`96.2%` across 3-model chains (`3A`), and recovers `53.5%` `CF_B` (`4.73×` rand) via top-8 (`12.5%`) PV surgery (`3B`). On **`N = 1,000` strictly disjoint DeepMind multi-ply puzzles (`0.00%` train & calib overlap, `0` gradients, `INTERP #12`)**, grafting `Dense 58M → LoopChess-50M` (`L12→r4`, 4 loops left) recovers **`25.39%` (`65/256`; `46.34%` donor-known; `34.07%` Ply-1)** of native failures with only **`4.70%` (`35/744`)** damage → **`+3.00 pp` net gain (`74.40% → 77.40%`, `+67.9` Puzzle Elo `1877.6 → 1945.5`, exact McNemar `p_two_sided=3.52e-3`, `p_one_sided=1.76e-3`, `p_two_sided_holm=7.04e-3`)**, beating unconstrained Ridge (`75.20%`) by `+2.20 pp` (`p_two_sided_holm=9.77e-4` Ply-1), crushing Haar (`0.39%`, `p_two_sided_holm=4.34e-19`) & Unrotated (`0.78%`, `p_two_sided_holm=9.27e-17`), with **`+11.0 pp` on `4+`-ply tactics**! Zero-oracle Top-8 PV Surgery (`L12→r6`, `12.5%` board) recovers **`21.09%` (`54/256`, `81.8%` of full-board)** with lower collateral damage (`7.80%` vs `9.27%`, `p_two_sided_holm <= 2.61e-11` vs `random8`/`bottom8`/`haar_top8`). Extending into our **Zero-Grad Lab (`ZG-1..ZG-4`, `zero_grad_lab.py`, `97%` cov, §12.3 & §13.4–§13.5)**: **`ZG-1A` Same-Scale Mind-Meld (`Dense 58.2M L12 → LoopChess-50M r4`, `max_ortho=9.08e-14`)** has **`20/20`** non-zero Linear+SLERP alphas surviving global `m=20` Holm (`p_hg20 <= 0.0484`) with `0/6` controls significantly beating native (`74.40%`), a Linear zero-damage regime (`α=0.1` `75.30%` `9/0`; `α=0.2` **`75.90%` `15/0` `0.00%` dmg**, `p_two=6.10e-5`, `p_hg20=1.14e-3`), and an interior Linear sweet spot (`α=0.6` `77.90%` `p_hg20=6.62e-5`; peak **`α=0.9` `78.10%` [`1961.88` Elo, `+3.70 pp / +84.29` Elo, `60/23`, `p_hg20=1.14e-3`, `vs_dense p_two=0.775`]`) beating both SLERP (`77.10% @ 0.9` / `77.40% @ 1.0`, float32 `max_slerp_norm_err=5.10e-5`) and full `α=1.0` (`77.40%`), while neither exceeds native Dense `78.50%` (prob ensemble `79.30% @ 0.7`, `vs_dense p_two=0.256`); **`ZG-1B` Cross-Scale Mind-Meld (`4/4` combos / `416` gates)** flips `62.7×` grafting (`scale_50m:L12 → loop_1m:r8`) net-positive via `SLERP α=0.4` gated on `policy_entropy_r8 @ p0.5` (`18.8%` donor calls, saving `81.2%`), lifting `LoopChess-1M` **`67.10% → 73.00%` (`+5.90 pp`, `p_two=3.85e-13`, global `p_holm(416)=1.58e-10`)** and beating 20-seed matched random (`68.41% ± 0.50%`) by **`+4.59 pp`** (`perm p_two=1.00e-4`, med McNemar `p_two=1.28e-8`); **`ZG-2` Latent Time-Travel** confirms a sharp **Nonlinearity Barrier** (`0/31` matched-family linear/velocity/Aitken operators significantly beat native `r_src` on either `1M` or `50M`); **`ZG-3A` 5-Seed Min-`k` Surgical Steering** (`dark65_r4` & `dark65_r6` conditional localization: **`16/16`** survive combined `m=16` Holm on BOTH 5-seed paired perm & median McNemar — donor-free `loop_delta_pv` hits `18.46%` at `k=1` & **`55.38%` at `k=4`** vs `8.92% ± 1.79%` rand / `1.54%` bot, `med_mc p_h16=1.79e-7`; unconditional `N=1,000` `loop_delta_pv_k4` [`6.25%` sq] reaches `76.40%` [`+2.00 pp`, `66.67%` of all-64 net gain, `p_two=1.69e-2`, `p_h6=6.39e-2`], `k=8` `76.60%`, `k=16` `76.70%`, `all64` `77.40%` `p_h6=2.11e-2`; unconditional `alpha1000` `4/4` survive `m=4` Holm `p_h4 <= 7.20e-3`: `0.25→75.70%`, `0.50→77.00%`, `0.75→77.00%`, `1.00→77.40%`; conditional `alpha65` 100% strictly monotonic `mean α*=0.558`); and **`ZG-4` 3×3 Coda Swap** proves `loop_50m:r8 → scale_50m:L12` (`72.20%`, `99.70%` raw legal, WDL `r_A=0.9467`) and `loop_50m:r8 → loop_1m:r8` (`62.90%`, `99.57%` raw legal, `p_holm=5.50e-179`), linear WDL transfer even at `0` blocks (`r_A=0.9406` at `L16` vs policy `19.70%`), honest null on `1M→L16` (`1.70%` vs Haar `1.20%`, `p_two=0.332`), and an independent **5-seed Haar audit** (`2.74% ± 1.59%` masked / `2.76% ± 2.60%` raw legal vs PK `62.30%` / `99.35%`, med McNemar `p_two=9.51e-168`, `perm p_two=1.00e-4`) exposing single-seed `seed=42` (`39.60%` masked / `3.75%` raw legal) as an outlier!
  - *`INTERP #10-v2` Zero-Gradient Surgical WSP vs. Gradient PLN (`wsp_edit.py`, `$0` CPU):* Editing just **`77,313 / 40,821,387` (`0.18939%`)** params (`0` gradients) `100%` un-saturates Ouro halting (`E[R]: 7.63 → 8.38`), cuts `NGR` below PLN (`15.64` vs `15.74`), matches PLN at `R=16` (`50.39%`), and lifts `bench200 R=12` (`+2.00 pp`), while Gradient PLN decisively wins deep extrapolation (`R=32/64`: `+4.0..+5.5 pp`) and anytime early loops (`R=1..4`: `+4.3..+16.4 pp`).
  - *`INTERP #11` Latent Safety & `1,200g` Direct H2H Circuit Breaker Confirmation (`latent_safety.py`, `circuit_breaker.py`):* Unsupervised top-8 (`12.5%` board) loop-delta patching proves **`95.3%` causal sufficiency** (`50M-PLN R=12`, `p=1.16e-10`), pre-move uncertainty hits **`0.869–0.910` AUROC** on disjoint puzzle errors, and dense `R ∈ {1..12}` early-exit evaluation (`11C`) delivers an honest null. On static `bench200` (`N=200`), unsupervised `|V_8 − V_1|` (`wdl_value_swing @ 30%`) survives 14-trigger Bonferroni (`-39.5%` CP `p_adj=0.0028`, `-40.9%` blunders `p_adj=0.0224`). Following our `320g` `10`-opening pilot (`+123` Elo), our high-power **`1,200`-game strict-FIDE `400`-ply Direct H2H confirmation across `200` unique balanced openings (`0/200` val overlap, `all_passed=True`)** establishes the **Monitor Recall Threshold Law**: (1) `Arm C` (CB→MCTS-64) vs `Arm D` (Rand `0.3041`→MCTS-64, `400g`) shows honest shrinkage to a modest positive **`+27.85` Elo `[-0.00, +55.18]`** (`54.00%`, `151W–130D–119L`, game `p_one_sided=0.0295 / p_two_sided=0.0590`, pair perm `p_one_sided=0.0302 / p_two_sided=0.0585`); (2) `Arm A` vs `Arm B` (`MCTS-16`, `400g`) confirms null (`50.625%`, `+4.34` Elo `[-23.49, +32.23]`, `p_two_sided=0.803`, SPRT `H0_accepted`; paired `2×2` interaction `+23.51` Elo, `p_one_sided=0.1434 / p_two_sided=0.2798`, directional, n.s.); and (3) `Always-MCTS-16` **beats** `Arm C` (`53.00%` vs `47.00%`, `Arm C − Always-MCTS-16 = -20.87` Elo `[-50.74, +8.69]`, pair perm `p_one_sided=0.9223 / p_two_sided=0.1914`, SPRT `H0_accepted`) while spending **`19.3%` fewer empirical FLOPs** (`9.03` vs `11.18` GF/mv) — proving selective compute escalation requires high monitor recall; otherwise uniform shallow verification dominates on both accuracy and FLOPs.
  - *`INTERP #13` Monitor-Recall Law, Task-Regime Inversion & PLN Search-Regime Mechanistic Audit (`interp13.py`, `93%` cov, §16):* Across `M=20` 5-fold OOF monitors on `bench200` (`0` overlap, Procrustes `ortho_err=3.259e-14`), single-model `|V_8 - V_1|` (`OOF CP 21.865`, `59.09%` OOF / `54.55%` exact-30% recall, `M=20` Bonf `0.00800`) remains the sole Bonferroni survivor; `LoopChess-1M` trajectory geometry is null/anti-correlated (`AUROC 0.333–0.498`, flipping positive at `50M` puzzles `angular_jerk_late AUROC 0.6536`, `Holm 0.0396`); dual-model `composite_wdl_plus_platonic_top8` reaches `63.64%` exact-30% recall (`AUROC 0.7103`), yet our **Exact Analytical Monitor-Recall Law** calibrated to Phase 5 `1,200g` H2H (`b_eff=0.0155`, `q_16=0.2717`, `q_64=0.2793`) proves the critical crossover is **`r* = q_16 / q_64 = 97.30%`**. On `N=1,000` disjoint puzzles, monitor optimality **inverts** (`final_policy_entropy` hits `65.24% / AUROC 0.8237 / Bonf 0.00200` on `1M` & `71.98% / AUROC 0.8656 / Bonf 0.00160` on `50M` while `|V_8 - V_1|` inverts to `AUROC 0.2708`). On **`1,200` verified `Stockfish 17.1` `UCI_ShowWDL` (`depth=12`)** positions (`13B`), naive root-WDL-calibration and root-Top-3-breadth hypotheses for the PLN crossover are **falsified** (`PLN R=12` root WDL Brier is significantly *worse* than `Base R=8`: `bench200 +0.00445 p_two=0.00730`, puzzles `+0.01930 p_two=0.00010 holm_all=0.00600`), while game-position prior sharpening (`eff_branching 4.844→4.695 p_two=0.0303`, `top3_mass +0.99 pp p_two=0.0120`) + degraded `nodes=1` raw Top-1/WDL explains the `-66.61` Elo zero-search dip.
  - *`INTERP #14` Interior Tree-Leaf Calibration & Paired Gumbel MCTS Crossover (`interp14.py`, `99%` cov, §17.2–§17.3):* On `N=800` balanced depth 2–4 MCTS interior leaves (`0` overlap vs `bench200`/`val_shard.bin`/DeepMind 10K, SF 17.1 `UCI_ShowWDL d=12`), `PLN R=12` is **significantly worse** than `Base R=8` (`Brier3 0.30806 vs 0.30470`, `Δ=+0.00336`, `p_two=0.00060`, `p_two_holm_all=0.00540`; ~80% PLN weight tax via `PLN R=8` tap, ~20% `R=12`), delivering a **second decisive falsification** of standalone value calibration — yet direct paired `bench200` Gumbel search (`14B`) reproduces the crossover across `nodes=1 -> MCTS-16` (`N=200`: `+3.60 -> -1.99 cp`, all 3 phases) and `MCTS-64` (`N=32`: `PLN 14.34 -> 9.13 -> 2.13 cp` vs `Base 15.19 cp`, direct `-13.06 cp` `p_two=0.01563`, DiD **`-16.19 cp`** `p_two=0.00781`, `p_holm_within=0.03125`, `8/8` pairs).
  - *`INTERP #15` Causal `2×2` Policy × Value Swap & Zero-Gradient Policy Temperature Intervention (`interp15.py`, `96%` cov, §18.2–§18.3):* Inside Gumbel `MCTS-64` (`N=32`, exact Phase 11 roots, `264/264 = 100%` parity), **`PLN R=12`'s Policy head causally drives `88.0%` (`-11.50 cp`, `p_two=0.0156`, `p_holm=0.0469` across 3 factorial effects)** of the `-13.06 cp` crossover (Value `-1.56 cp` `p=0.375`, Interaction `-0.75 cp` `p=0.625`); zero-gradient hybrid `PB` (`4.06 cp`) recovers `85.2%` over `BB` (`15.19 cp`) but does **not** beat co-adapted `PP` (`2.13 cp`, `+1.94 cp`, `p=0.50`), and nested `MCTS-16` (`N=100`, `32 ⊂ 100`) is null (`p>=0.227`). Part 15B (`τ ∈ {0.75, 0.85, 1.00, 1.15}` on `Base R=8`) **decisively falsifies scalar sharpening**: flat slope `-3.22 cp/unit τ` (`p=0.5625`), `τ=0.75/0.85` still lose by `+12.84/+11.75 cp` (`p=0.03125`), and across `3,403` shared interior depth 1–4 nodes `PLN R=12` (`H=1.2191`, `exp(H)=4.202`) is not sharper than `Base R=8` (`H=1.2165`, `exp(H)=4.177`), proving `PLN`'s gain is structural move-ranking / interior-tree prior quality.
  - *`INTERP #16` Weight vs. Depth (`R=8 → R=12`) Causal Decomposition & Structural Move-Ranking / Policy-Blend Audit (`interp16.py`, `96%` cov, §19.2–§19.3):* Telescoping `Base R=8 → PLN R=8 → PLN R=12` (`0.0` error, `100%` Phase 12 parity, `< 6.6e-7` FP32 root parity, SF 17.1 `d=12`) proves **`96.4%` (`-12.5938 / -13.0625 cp`, `5W/0L`, `p_one=0.03125`, `p_two=0.0625`, `p_holm=0.125`)** of Full-Model and **`93.3%` (`-10.375 / -11.125 cp`)** of Policy-Isolated `MCTS-64 (N=32)` gains come from **PLN randomized-horizon weights already at `R=8`** (`0/32` blunders) vs. **`3.6%` (`-0.4688 cp`)** / **`6.7%` (`-0.75 cp`)** from extra `R=9..12` depth (`+2` SF Top-1), while `MCTS-16 (N=100)` is null (`p_two >= 0.25`). Structural move-ranking across roots + `1,319` interior nodes (`519` depth-1 + `800` depth 2–4) shows `Base R=8` leads on roots & depth-1 (`dMRR=-0.0164`, `p=0.0141`) while `PLN R=12`/`Blend50` overtake at depth 2–4 (`depth=3`, `quiet`, discordant roots; honest note: no interior contrast survives 5-contrast Holm `p_holm >= 0.179`). Zero-gradient 50/50 policy-logit blending (`Blend50`) achieves top depth 2–4 MRR (`0.6824`) and rescues `49.5%` of `Base R=8`'s gap (`-6.47 cp` to `8.72 cp`) but **fails to beat pure `PLN R=12` (`2.13 cp`)** across all 3 value sources because 50/50 averaging re-admits `Base R=8`'s `196 cp` blunder on `root 53`.
  - *`INTERP #17` Causal Module-Level Weight Surgery & Zero-Gradient Linear Weight Soups (`interp17.py`, `97%` cov, §20.2):* Across `12` iso-FLOP `R=8` models (`162` tensors / `40.82M` params partitioned cleanly with `0` leftovers, global `‖ΔW‖_F=35.25`, `rel=6.34%`, high-rank eff-rank `185.6–370.2`, `0.00e+00` trunk-sharing parity, `32/32` Phase 13 `MCTS-64` parity, SF 17.1 `d=12`), `INTERP #17` reveals a **Dual Dissociation & Regime-Dependent Mode Connectivity**: (1) `PLN R=8`'s `bench200` WDL Brier tax (`+0.00505`, `p_holm=0.0176`) localizes **`80.0%` to the recurrent `core`** (`+0.00404`, `p_two=0.0102`) and `27.3%` to `value_head` (`+0.00138`, `p_two=0.0060`), while `prelude`/`coda`/`policy_head` add `~0%`; (2) **every single-module graft** (`<=27.5%`), **subset graft** (`graft_core_coda_pol` `12.09 cp`, `24.6%`), and **linear weight soup** (`soup_025/050/075`: `13.09–13.56 cp`, `<=16.6%`, `4.38–4.84 cp` worse than Phase 13 logit-space `Blend50` `8.72 cp`) still commits `>=1/32` blunder (`>=100 cp`) on `MCTS-64 (N=32)` — proving `PLN R=8`'s `0/32`-blunder `2.59 cp` gain requires full-stack `prelude↔core↔coda↔policy_head` co-adaptation (honest caveat: 11-contrast Holm `p_holm=0.6875` for `pln_r8 vs base_r8`, `1.0` for hybrids); and (3) on zero-search disjoint Lichess tactics (`N=500`, `0/307` overlap), **`soup_050` (`372/500 = 74.40%`, `ply1 = 80.60%`)** and `soup_075` (`74.20%`) numerically exceed both pure `base_r8` (`73.00%`) and `pln_r8` (`73.40%`) (suggestive directional advantage, exact McNemar `p_two=0.2100` vs `base_r8`, `0.4421` vs `pln_r8`, n.s.).
  - *`INTERP #18` Zero-Gradient Platonic Transfer Beyond Puzzles & High-Power `N=64` `MCTS-64` (`interp18.py`, `100%` cov, §21.2):* Zero-overlap (`calib_overlap_n=0`, `ortho_err<=9.55e-14`, `32/32` exact Phase 13 replay parity, SF 17.1 `d=12`, `$0` CPU): (1) on full-game `bench200 (N=200, nodes=1)`, `platonic_50m_lin_a09` (`21.89 cp`, `54.0%` Top-1) crushes Haar control (`230.02 cp`) by **`-208.13 cp` (`p_holm=0.0020`, `+51.0 pp` Top-1)** and cross-scale `62.7×` `platonic_1m_slerp_a04` directionally cuts `Loop-1M` CP loss `36.50→30.77 cp` (`-5.73 cp`, `69.3%` gap to `Dense`, `p_two=0.1484` n.s.) while crushing Haar (`47.62 cp`) by **`-16.85 cp` (`p_holm=0.0020`)**; (2) doubling `MCTS-64` to **`N=64`** reveals a major **PLN stability reversal** (`nested_n32`: `PLN R=12 2.12` vs `Base 15.19 cp` → **`new_n32`**: `PLN R=12 25.19` vs `Base 12.22 cp` → **pooled `N=64`**: `13.66` vs `13.70 cp`, `Δ=-0.05 cp`, `p_two=0.9954`), cleanly reconciling mechanistic probes with `84/100g` H2H #2 (`-4.14` Elo, `p_perm_two=1.0000`); and (3) **Root-Only Platonic MCTS** (`64` root overrides vs `3,890` interior `Base` calls = `1.62%` overhead) leaves `Base R=8` `95.3%` unchanged (`13.66` vs `13.70 cp`, `p_two=1.0000`), proving **interior-tree dominance** while shielding against Haar root collapse (`+24.56 cp`, `p_holm=0.0039`).
  - *`INTERP #19` 48-Head (`6L × 8`) Recurrent Attention-Head Causal Circuit Localization (`interp19.py`, `98%` cov, §22.2):* Across all `48/48` verified core heads of `LoopChess-50M` (`N=200` routing + `N=32` causal zero-ablation & `PLN → Base` patching, SF 17.1 `d=12`, FP32 parity `<=7.06e-5`, `$0` CPU): (1) strong circuit concentration (**`Gini = 0.6757`** positive CP impact, `top-8/48` = **`59.52%`** CP share & **`65.91%`** `|ΔBrier|` share) centered on a **`Layer 1` hub** (`L1H4` `+36.91 cp`, `L2H2` `+19.59 cp`, `L4H2` `+18.34 cp` raw `p=0.0156`, `L1H7` Brier `+0.0360` raw `p=0.0488`, `L1H3` `43.75%` flips; cumulative top-`k` zero-ablation reaches `+55.38 cp` `p=0.0112` at `k=2`, `+70.56 cp` `p=0.00060` at `k=8`, `+73.56 cp` `p=0.00010` at `k=16`); (2) sharper (lower-entropy) heads are strongly load-bearing (**`ρ = -0.6258`, `p = 8.33e-07`** vs `top1_flip_rate`; `ρ = -0.3704`, `p = 0.0091` vs `|ΔCP|`); (3) `Base R=8` and `PLN R=8` conserve attention routing almost identically (**`ρ = 0.9987`, `p = 1.11e-133`**, only `2/48` role changes); and (4) honest nulls: `0/48` individual single-head ablations survive 48-way Holm at `N=32` (`L0H1` Brier min `p_holm=0.072`), and single/cumulative `PLN → Base` head patching stays null on `ΔCP` (`p >= 0.25`), confirming `INTERP #17`'s full-stack co-adaptation at head resolution.
  - *`INTERP #20` 424-Game Forensic PGN Non-Transitivity & Blunder-Anatomy Autopsy (`interp20.py`, §22.3):* Replaying all **`424` Strict-FIDE games across `5` pools** and evaluating **`46,637` unique non-terminal FENs** live on `Stockfish 17.1` `depth=10` (`0` missing FENs, `$0` CPU) cleanly resolves why `PLN R=12` led `Base R=8` by `+73.36` Elo on SF ladders yet tied `-4.14` in `84g` H2H #2: (1) indirect-vs-direct Wald discrepancy is **not statistically non-transitive** (`-77.50` Elo, `z = -1.21`, `p_two = 0.2267`, vs `Dense` control `+5.00` Elo `p = 0.932`); (2) **`83.3%`** (`+5.0/+6.0` pts) of `PLN`'s SF lead comes from a single `20/20` sweep on `SF 2400` where **Stockfish blundered `>=150 cp` at `10.23%` vs `4.09%` against `Base` (`p_two = 3.95e-05`, `p_holm = 0.000474` — `2.37×` higher than `Base`'s `4.31%` rate in H2H #2)**; (3) in H2H #2 mirror play, `PLN` and `Base` are dead-even across contested ACPL (`33.41` vs `33.67`, `p = 0.813`), `>=+200 cp` winning conversion (`70.83%` vs `70.00%`, `p = 1.0`), and first decisive blunders (`33` vs `32`, `p = 1.0`), with opening-reuse overfitting (`H2`) cleanly **falsified** (`38.89%` SF-shared vs `52.27%` disjoint, `p = 0.374`); and (4) the transitive `H2H #1` control exposes **two Holm-significant `Dense-58M` advantages**: `-8.32 cp` contested ACPL (`p_holm = 0.0010`) and `+35.49 pp` winning conversion (`82.43%` vs `46.94%`, `p_holm = 0.000635`).

> **Pre-Publication Anti-Cheating Audit (`python-chess` `claim_draw=True` Footgun Catch):** During pre-publication PGN forensics, we caught that `python-chess`'s `board.is_game_over(claim_draw=True)` triggers draws on **2-fold** repetition (`can_claim_threefold_repetition()` returns `True` if the side to move *could* create a 3-fold on its next ply, even before a mate-in-1!) and `max_plies=160` capped endgames early — inflating pre-audit ratings (historical pre-audit artifacts: `scale_50m MCTS-64 = 2760.76`, `LoopChess-50M MCTS-64 = 2748.55`, `LoopChess-1M MCTS-16 = 2481.83`). We unified all 4 evaluation harnesses behind `src/chessfm/eval/match_rules.py` (`claim_draw=False`, actual FIDE 3-fold / 50-move, `400`-ply cap; `0` `claim_draw=True` repo-wide) and independently audited **`960 + 1,680 + 320 + 80 + 400 + 1,200 + 80 + 80 + 160 + 160 + 80 + 80 + 100 + 84 + 14 = 5,478`** strict-FIDE games across `15` pools (`2,739W / 2,739B`, `4,333` checkmates = `79.10%`, `2` caps, `0` illegal/2-fold draws; see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) §10.1–§22).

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

- **Strict-FIDE `400`-Ply Sealed Super-GM Trifecta, Sealed `100/100g` Direct H2H #1, Pooled `84/100g` H2H #2 & Direct `MCTS-256` H2H #3 (`5,478` Total Audited Games across `15` Pools, `2,739W / 2,739B`, `4,333` Checkmates = `79.10%`, `0` Illegal / `0` 2-Fold Draws, [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) §10.1–§10.2, §13–§22):** `LoopChess-50M` (`40.82M`, `R=8`, `-29.84%` params, `4×` less data) scales **`2291.21` → `2545.25` → `2608.47` (`MCTS-64`) → sealed `80/80` `2940.33` `[2874.12, 3007.49]` (`SE=33.66`, `MCTS-256` PUCT: `31W–25D–24L = 54.38%`, `+649.12` over `nodes=1`, `+48.15` over Dense `58.2M` [overlapping 95% CIs]; `90.0%` vs `2600`, `60.0%` vs `2800`, `30.0%` vs `3000`, `37.5%` [`2–11–7`] vs `3190`, `55/80 = 68.75%` checkmates, `0` violations)**; Dense `scale_50m` (`58.18M`) scales **`2401.14` (`nodes=1`) → `2570.88` (`MCTS-16`) → `2742.46` (`MCTS-64`) → `2892.18` `[2831.73, 2952.57]` (`SE=31.95`, `80/80` `MCTS-256` PUCT, `+491.04` Elo: `90.0%` vs SF `2600`, `50.0%` vs SF `2800`, `32.5%` vs SF `3000`, `25.0%` vs SF `3190`)**; `LoopChess-50M-PLN` (`40.82M`) seals controlled **`PLN-R8 nodes=1` (`160/160g`) = `2205.91 [2137.68, 2269.11]`** (`SE=34.03`, `75.0%` CM — isolating `-85.30` PLN weight tax [`p_two=0.087`] vs `+18.69` `R=8→R=12` depth gain [`p_two=0.702`]), and at **`R=12`** seals all 4 budgets: **`2224.60 [2156.79, 2291.30]`** (`nodes=1` SEALED `160/160g`) → **`2589.78 [2545.25, 2639.24]`** (`MCTS-16` SEALED `80/80g`, `85.0%` CM, `+44.53` vs Base `R=8` [`p_two=0.274`], `+18.90` vs Dense `58.2M`) → **`2681.83 [2614.66, 2754.65]`** (`MCTS-64` SEALED `80/80g`, `+73.36` vs Base `R=8`, `p_two=0.14986`, `88.75%` checkmates) → **`2904.20 [2837.82, 2964.55]`** (`MCTS-256` **SEALED `80/80g`**, `SE=31.62`, `28W–25D–27L = 50.625%`, `4/4` anchors `20/20`: SF `2600` `90.0%`, SF `2800` `52.5%`, SF `3000` `30.0%`, SF `3190` `30.0%`, **`+12.02` vs Dense `58.2M` [`p_two=0.789`]**, **`-36.13` vs Base `R=8` [`p_two=0.434`]**, `0` violations; all 95% CIs overlapping); `LoopChess-1M` (`928K` params) scales **`2103.03` → `2164.52` → `2429.12` (`MCTS-64`) → `2694.37` `[2641.87, 2750.35]` (`MCTS-256`, `80.0%` vs SF `2600`)**. **SEALED `100/100g` Direct Gumbel `MCTS-64` H2H #1 (`50/50` canonical openings)** confirms cleanly that `Dense 58.2M` defeats `Loop-50M R=8` (`23W–16D–61L`, `31.0/100 = 31.00%`, `ΔElo = -138.99 [-209.91, -77.71]`, `p_perm_two=0.000070`, pentanomial `{LL:18, LD:9, WL_DD:18, WD:3, WW:2}`, `84.0%` checkmates, `SPRT LLR=-6.18`); pooled **`84/100g` H2H #2 (`c1..c5`)** (`PLN-R12` vs `Base R=8`) establishes an **exact statistical tie** (`34W–15D–35L`, `41.5/84 = 49.40%`, `ΔElo = -4.14 [-79.97, +71.30]`, `SE=38.92`, `p_perm_two=1.0000`, `82.14%` checkmates, `c6` `16g` top-up running); and **Direct PUCT `MCTS-256` H2H #3 (`c1` `14/100g`)** (`Loop-50M R=8` vs `Dense 58.2M`) opens at **`5W–5D–4L` (`7.5/14 = 53.57%`, `ΔElo = +24.86 [-190.85, +265.10]`, `p_perm_two=1.0000`, `64.29%` checkmates, `c2..c5` running at `$0.00` Modal spend)**.
- **`INTERP #20` 424-Game Forensic PGN Non-Transitivity & Blunder-Anatomy Autopsy (`src/chessfm/interp/interp20.py`, `193` total interp exports, `$0` CPU, §22.3):** Replaying all **`424` Strict-FIDE games across `5` pools** and evaluating all **`46,637` unique non-terminal FENs** live with **`Stockfish 17.1` `depth=10`** (`0` missing FENs, `0` NaN/Inf) resolves the `MCTS-64` indirect-vs-direct non-transitivity puzzle: (1) `PLN vs Base` indirect-vs-direct Wald discrepancy (`+73.36` vs `-4.14` = `-77.50` Elo, `z = -1.21`, `p_two = 0.2267`) is **not statistically non-transitive** (vs `Dense` control `+5.00` Elo `p = 0.932`); (2) **`83.3%`** (`+5.0/+6.0` pts) of `PLN`'s SF score margin comes solely from a `20/20` sweep on `SF 2400` where **Stockfish blundered `>=150 cp` at `10.23%` vs `4.09%` against `Base` (`p_two = 3.95e-05`, `p_holm = 0.000474` — `2.37×` `Base`'s `4.31%` H2H #2 rate)**; (3) H2H #2 mirror play exhibits exact parity on contested ACPL (`33.41` vs `33.67`, `p = 0.813`), `>=+200 cp` winning conversion (`70.83%` vs `70.00%`, `p = 1.0`), and first decisive blunders (`33` vs `32`, `p = 1.0`), while opening-pool reuse (`H2`) is **falsified** (`38.89%` SF-shared vs `52.27%` disjoint, `p = 0.374`); and (4) the transitive `H2H #1` control exposes **two Holm-significant `Dense-58M` causal edges**: **`-8.32 cp` contested ACPL (`p_holm = 0.0010`)** and **`+35.49 pp` winning conversion (`82.43%` vs `46.94%`, `p_holm = 0.000635`)** (`scripts/run_interp20.py`).
- **`INTERP #19` 48-Head (`6L × 8`) Recurrent Attention-Head Causal Circuit Localization (`src/chessfm/interp/interp19.py`, `98%` cov, `$0` CPU, §22.2):** Auditing all **`48/48` verified core heads** of `LoopChess-50M` (`N=200` semantic routing + `N=32` causal zero-ablation & `PLN → Base` patching, SF 17.1 `d=12`, FP32 parity `<=7.06e-5`): (1) **Sparse `Layer 1`-centered Circuit:** positive CP degradation **`Gini = 0.6757`** (`top-8/48` = **`59.52%`** CP / **`65.91%`** `|ΔBrier|` share), led by `L1H4` (`+36.91 cp`, `31.25%` flips), `L2H2` (`+19.59 cp`), `L4H2` (`+18.34 cp`, raw `p=0.0156`), `L1H7` (`ΔBrier=+0.0360`, raw `p=0.0488`), and `L1H3` (`43.75%` flips), with cumulative top-`k` zero-ablation surging monotonically (`k=2: +55.38 cp p=0.0112`, `k=8: +70.56 cp p=0.00060`, `k=16: +73.56 cp p=0.00010`, `81.2%` flips); (2) **Entropy–Causality & `Base ↔ PLN` Conservation:** sharper heads strongly predict move flips (**`ρ = -0.6258`, `p = 8.33e-07`**) and `|ΔCP|` (`ρ = -0.3704`, `p = 0.0091`), while `Base R=8` and `PLN R=8` preserve routing rankings almost identically (**`ρ = 0.9987`, `p = 1.11e-133`**, `2/48` role flips); (3) **Honest Nulls:** `0/48` single-head zero-ablations pass 48-way Holm at `N=32`, and single/cumulative `PLN → Base` head patching stays null on `ΔCP` (`p >= 0.25`), confirming full-stack co-adaptation at head resolution (`scripts/run_interp19.py`).
- **`INTERP #18` Zero-Gradient Platonic Transfer Beyond Puzzles & High-Power `N=64` `MCTS-64` (`src/chessfm/interp/interp18.py`, `100%` cov, `$0` CPU, §21.2):** Across zero-overlap full-game `bench200` (`N=200`, `17` conditions, `ortho_err <= 9.55e-14`, SF 17.1 `d=12`) and high-power paired Gumbel `MCTS-64` (`N=64`, `8` models, `32/32` exact Phase 13 replay parity): (1) **Full-Game Geometric Specificity:** `platonic_50m_lin_a09` (`21.89 cp`, `54.0%` Top-1) crushes matched Haar control (`230.02 cp`, `65.5%` blunders) by **`-208.13 cp` (`p_holm=0.0020`, `+51.0 pp` Top-1)**; cross-scale `62.7×` `platonic_1m_slerp_a04` directionally cuts `Loop-1M` CP loss `36.50 → 30.77 cp` (`-5.73 cp`, `69.3%` gap closed to `Dense`, `+4.5 pp` Top-1, `p_two=0.1484` n.s. vs `1M`) while crushing matched Haar (`47.62 cp`) by **`-16.85 cp` (`p_holm=0.0020`, Brier `-0.0304`, `p_holm=0.0020`)**; feature-space `PLN r4 → Base r4` degrades `Base` (`a10: 32.38 cp`, `p_two=0.0554`). (2) **Major `N=64` PLN Stability Reversal:** Expanding Phase 11–14's `N=32` `MCTS-64` slice (`PLN R=12 2.12` vs `Base 15.19 cp`) with `32` unseen roots (`new_n32`: `PLN R=12 25.19` vs `Base 12.22 cp`) yields a **pooled `N=64` statistical dead heat (`13.66` vs `13.70 cp`, `Δ=-0.05 cp [-11.56, +11.88]`, `p_two=0.9954`)**, reconciling mechanistic probes with live `84/100g` H2H #2 (`-4.14` Elo, `p_perm_two=1.0000`). (3) **Root-Only Platonic MCTS Proves Interior-Tree Dominance:** Overriding only the root (`64` hits vs `3,890` interior `Base` evaluations = `1.62%` overhead) leaves `Base R=8` `95.3%` unchanged (`13.66 cp`, `p_two=1.0000`) while protecting against Haar root collapse (`38.27 cp`, `+24.56 cp`, `p_holm=0.0039`; `scripts/run_interp18.py`).
- **`INTERP #17` Causal Module-Level Weight Surgery & Zero-Gradient Linear Weight Soups (`src/chessfm/interp/interp17.py`, `97%` cov, `136` total interp exports, `$0` CPU, §20.2):** Across all `12` iso-FLOP `R=8` models (`Base R=8 ↔ PLN R=8`, `162` tensors / `40.82M` params partitioned with `0` leftovers, global `‖ΔW‖_F=35.25`, `rel=6.34%`, high-rank eff-rank `185.6–370.2`, `0.00e+00` trunk-sharing parity, `32/32` Phase 13 `MCTS-64` parity, verified `Stockfish 17.1` `d=12`): (1) **WDL Calibration Tax Localizes `80.0%` to Recurrent `core`:** `pln_r8` worsens `bench200` 3-class WDL Brier by `+0.00505` (`0.30872→0.31378`, `p_two=0.0016`, `p_holm=0.0176`); `graft_core` alone reproduces `80.0%` (`+0.00404`, `p_two=0.0102`) and `graft_value_head` adds `27.3%` (`+0.00138`, `p_two=0.0060`), while `prelude`/`coda`/`policy_head` add `~0%`. (2) **Falsification of Single-Module Grafts & Linear Weight Soups for `MCTS-64`:** No single-module graft (`<=27.5%`), multi-module subset graft (`graft_core_coda_pol` `12.09 cp`, `24.6%`), or linear weight soup (`soup_025/050/075` `13.09–13.56 cp`, `4.38–4.84 cp` worse than Phase 13 logit-space `Blend50` `8.72 cp`) recovers `pln_r8`'s `2.59 cp` (`0/32` blunders) `MCTS-64` gain — all `10/10` hybrids still commit `>=1/32` blunder (`>=100 cp`), isolating full-stack `prelude↔core↔coda↔policy_head` co-adaptation (honest note: 11-contrast Holm `p_holm=0.6875` for `pln_r8 vs base_r8`, `1.0` for hybrids). (3) **Regime-Dependent Mode Connectivity:** On zero-search disjoint tactics (`N=500`, `0/307` overlap), **`soup_050` (`372/500 = 74.40%`, `ply1 = 80.60%`)** and `soup_075` (`74.20%`) numerically beat both pure `base_r8` (`73.00%`) and `pln_r8` (`73.40%`) (suggestive directional advantage, exact McNemar `p_two=0.2100` vs `base_r8`, `0.4421` vs `pln_r8`, n.s.; `scripts/run_interp17.py`).
- **`INTERP #16` Weight vs. Depth (`R=8 → R=12`) Causal Decomposition & Structural Move-Ranking / Policy-Blend Audit (`src/chessfm/interp/interp16.py`, `96%` cov, `116` total interp exports, `$0` CPU, §19.2–§19.3):** (1) **Part 16A (Exact Telescoping Decomposition, `0.0` error, `100%` Phase 12 parity, `< 6.6e-7` FP32 parity, SF 17.1 `d=12`):** On Gumbel `MCTS-64 (N=32)`, **PLN randomized-horizon weights already at `R=8`** drive **`96.4%` (`-12.5938 / -13.0625 cp`, `5W/0L`, `0/32` blunders, `p_one=0.03125`, `p_two=0.0625`, `p_holm=0.125`)** of the Full-Model gain and **`93.3%` (`-10.375 / -11.125 cp`, `4W/0L`, `p_two=0.125`, `p_holm=0.250`)** of the Policy-Isolated (`Base Val`) gain, while extra `R=9..12` unrolling adds only **`3.6%` (`-0.4688 cp`, `+2` SF Top-1)** / **`6.7%` (`-0.75 cp`)** polish; nested `MCTS-16 (N=100)` is honestly null (`p_two >= 0.25`). (2) **Part 16B-i (Structural Move-Ranking Audit across Roots & `1,319` Depth 1–4 Interior Nodes):** `Base R=8` leads on `N=200` roots and `N=519` depth-1 children (`dMRR=-0.0164`, `p_two=0.0141`), while `PLN R=12`/`Blend50` overtake at interior `depth 2–4` (`N=800`: `depth=3` `+4.12 pp` Top-1, `quiet` `+2.20 pp` Top-1, `from_discordant_roots` `+3.56 pp` Top-1; honest caveat: no interior contrast survives 5-contrast Holm `p_holm >= 0.179`). (3) **Part 16B-ii (Zero-Gradient 50/50 Policy-Logit Blend):** `Blend50` achieves the top interior `depth 2–4` MRR (`0.6824`) and rescues `49.5%` of `Base R=8`'s `MCTS-64` gap (`15.19 → 8.72 cp`, `-6.47 cp`), but **fails to beat pure `PLN R=12` (`2.13 cp`)** across all 3 value sources because 50/50 averaging re-introduces `Base R=8`'s `196 cp` blunder on `root 53` (`scripts/run_interp16.py`).
- **`INTERP #15` Causal `2×2` Policy × Value Swap & Policy Temperature Intervention (`src/chessfm/interp/interp15.py`, `96%` cov, `$0` CPU, §18.2–§18.3):** (1) **Part 15A (`2×2` Causal Swap, `264/264 = 100%` Phase 11 parity, SF 17.1 `d=12`):** On Gumbel `MCTS-64` (`N=32`), **`PLN R=12`'s Policy head causally drives `88.0%` (`-11.50 cp`, `p_one=0.00781`, `p_two=0.01563`, `p_holm=0.04688` across the 3 factorial effects)** of the `-13.06 cp` crossover (Value `-1.56 cp` `p_two=0.375`, Interaction `-0.75 cp` `p_two=0.625`); zero-gradient hybrid `PB (PLN Pol, Base Val)` (`4.06 cp`, `0` blunders, `65.625%` SF Top-1) recovers `85.2%` over `BB` (`15.19 cp`, `p_one=0.03125`) but does **not** beat pure `PP` (`2.13 cp`, `+1.94 cp`, `p_two=0.50`), and nested 1-ply `MCTS-16` (`N=100`, `32 ⊂ 100`) is null (`p_two >= 0.227`). (2) **Part 15B (Zero-Gradient Temperature Intervention, `τ ∈ {0.75, 0.85, 1.00, 1.15}` on `Base R=8`):** **Decisively falsifies scalar sharpening** — flat linear CP-loss slope `-3.22 cp / unit τ` (`p_two=0.5625`), sharpening `τ=0.75/0.85` (`14.97/13.88 cp`) still loses to `PLN R=12` by `+12.84/+11.75 cp` (`p_two=0.03125`, `0–6`), and across `3,403` shared evaluated depth 1–4 interior nodes `PLN R=12` (`H=1.2191`, `exp(H)=4.202`) is not sharper than `Base R=8` (`H=1.2165`, `exp(H)=4.177`), proving `PLN`'s search surge is structural move-ranking / interior-tree prior quality (`scripts/run_interp15.py`).
- **`INTERP #14` Interior Tree-Leaf Calibration & Paired Gumbel MCTS Crossover (`src/chessfm/interp/interp14.py`, `99%` cov, `$0` CPU, §17.2–§17.3):** (1) **Second Decisive Falsification (`14A`, `N=800` balanced depth 2–4 interior MCTS leaves, `0` overlap vs `bench200`/`val_shard.bin`/DeepMind 10K, SF 17.1 `UCI_ShowWDL d=12`):** `PLN R=12` is significantly *worse* than `Base R=8` (`Brier3 0.30806 vs 0.30470`, `Δ=+0.00336 [+0.00128, +0.00555]`, `p_two=0.00060`, `p_two_holm_all=0.00540`; EV MAE `+0.00191`, `p_two_holm_all=0.04240`; worst at depth 4 `Δ=+0.00530`, `p_two_holm_all=0.00450`; null tie on `sacrifice_or_imbalance` `N=89`, `p_two=0.7945`), with free `PLN R=8` trajectory tapping decomposing **~80%** to PLN weights (`+0.00269`) and **~20%** to `R=12` (`+0.00068`). (2) **Direct Paired Gumbel MCTS Crossover (`14B`, `bench200`, SF 17.1 `d=12`):** reproduces the Phase 8/9 crossover directly in paired CP loss (`N=200`: `nodes=1` `+3.60 cp` -> `MCTS-16` `-1.99 cp`, flipping in all 3 phases; phase-stratified `N=32` `MCTS-64`: `PLN` `14.34 -> 9.13 -> 2.13 cp` [`0` blunders] vs `Base` `15.19 cp`, direct `-13.06 cp` `p_two=0.01563` [`7/7`], DiD **`-16.19 cp`** `p_two=0.00781`, `p_holm_within=0.03125`, `p_holm_across=0.01563`, `8/8` pairs), isolating Gumbel-PUCT tree-allocation & prior-concentration dynamics (`scripts/run_interp14.py`).
- **`INTERP #13` Monitor-Recall Law, Task-Regime Inversion & PLN Search-Regime Mechanistic Audit (`src/chessfm/interp/interp13.py`, `91%` cov, `$0` CPU, §16):** (1) **Monitor-Recall Barrier (`13A`, `M=20` 5-fold OOF CV, `0` overlap, Procrustes `ortho_err=3.259e-14`):** `|V_8 - V_1|` (`wdl_value_swing`) remains the sole `bench200` Bonferroni survivor (`OOF CP 21.865`, `59.09%` OOF / `54.55%` exact-30% recall, `AUROC 0.7051`, `Bonf 0.00800`); `LoopChess-1M` trajectory geometry is null/anti-correlated (`AUROC 0.333–0.498`, flipping positive at `50M` puzzles `angular_jerk_late AUROC 0.6536`, `Holm 0.0396`); dual-model `composite_wdl_plus_platonic_top8` reaches `63.64%` exact-30% recall (`AUROC 0.7103`), yet our **Exact Analytical Monitor-Recall Law** calibrated to Phase 5 `1,200g` H2H (`b_eff=0.0155`, `q_16=0.2717`, `q_64=0.2793`) proves `CB→MCTS-64` needs **`r* = q_16 / q_64 = 97.30%`** recall to beat `Always-MCTS-16` (all 3 H2H scores & draw rates within 400g 95% CIs); on `N=1,000` disjoint puzzles, monitor optimality **inverts** (`final_policy_entropy` dominates `1M` `65.24% / AUROC 0.8237 / Bonf 0.00200` & `50M` `71.98% / AUROC 0.8656 / Bonf 0.00160`, while `|V_8 - V_1|` inverts `AUROC 0.2708`). (2) **PLN Search-Regime Audit (`13B`, `1,200` verified `Stockfish 17.1` `UCI_ShowWDL` `depth=12` positions):** cleanly **falsifies** naive root-WDL-calibration (`PLN R=12` 3-class WDL Brier is significantly *worse*: `bench200 +0.00445 p_two=0.00730 holm_c=0.01460`; puzzles `+0.01930 p_two=0.00010 holm_all=0.00600`) and root-Top-3-breadth explanations (`-5.00 pp` target / `-4.50 pp` SF on `bench200`; `+0.40 pp` n.s. on puzzles), while game-position prior sharpening (`eff_branching 4.844→4.695 p_two=0.03030`, `top3_mass +0.99 pp p_two=0.01200 holm_c=0.03180`, `top5_mass +0.48 pp p_two=0.03750`) + degraded `nodes=1` raw Top-1/WDL explains the `-66.61` Elo `nodes=1` dip (`venv/bin/python scripts/run_interp13.py`).
- **Zero-Grad Representation Lab (`ZG-1..ZG-4`, `src/chessfm/interp/zero_grad_lab.py`, `97%` cov, `N=1,000` Disjoint Puzzles, `max ‖RᵀR − I‖_F = 9.58e-14`, §12.3 & §13.4–§13.5):** **`ZG-1A` Same-Scale Mind-Meld (`Dense 58.2M L12 → Loop-50M r4`)** passes **`20/20`** non-zero Linear+SLERP alphas under global `m=20` Holm (`p_hg20 <= 0.0484`; `0/6` controls significantly beat native `74.40%`), achieving `0.00%` collateral damage at Linear `α=0.2` (`75.90%`, `15/0`, `p_two=6.10e-5`, `p_hg20=1.14e-3`) and an interior Linear peak **`α=0.9 = 78.10%` (`1961.88` Elo, `+3.70 pp / +84.29` Elo, `60/23`, `p_hg20=1.14e-3`, `vs_dense p_two=0.775`)** beating SLERP (`77.10% @ 0.9`, `77.40% @ 1.0`, `max_slerp_norm_err=5.10e-5`) & full `α=1.0` (`77.40%`) while staying below native Dense `78.50%` (prob ensemble `79.30% @ 0.7`, `vs_dense p_two=0.256`); **`ZG-1B` Cross-Scale Mind-Meld (`4/4` combos / `416` gates)** gates `scale_50m:L12 → loop_1m:r8` `SLERP α=0.4` on `policy_entropy_r8 @ p0.5` (`18.8%` trigger, saving `81.2%` donor calls), jumping **`67.10% → 73.00%` (`+5.90 pp`, `p_two=3.85e-13`, global `p_holm(416)=1.58e-10`)** and beating 20-seed random (`68.41% ± 0.50%`) by **`+4.59 pp`** (`perm p_two=1.00e-4`, med McNemar `p_two=1.28e-8`); **`ZG-2`** confirms a `0/31` **Nonlinearity Barrier** on both `1M` & `50M`; **`ZG-3A` 5-Seed Min-`k` Steering** passes **`16/16`** combined `m=16` Holm on BOTH 5-seed paired perm & median McNemar across `dark65_r4` & `dark65_r6` conditional localization (donor-free `loop_delta_pv` `k=1` `18.46%` / `k=4` **`55.38%`** vs `8.92% ± 1.79%` rand & `1.54%` bot, `med_mc p_h16=1.79e-7`; `r6` `k=4` `55.38%` vs `8.00% ± 2.26%` rand, `med_mc p_h16=1.64e-7`), with unconditional `N=1,000` `loop_delta_pv_k4` (`6.25%` sq) reaching `76.40%` (`+2.00 pp`, `66.67%` of all-64 net gain, `p_two=1.69e-2`, `p_h6=6.39e-2`) and unconditional `alpha1000` passing `4/4` `m=4` Holm (`p_h4 <= 7.20e-3`: `0.25→75.70%`, `0.50→77.00%`, `0.75→77.00%`, `1.00→77.40%`); **`ZG-4` 3×3 Coda Swap** achieves `72.20%` (`99.70%` raw legal, WDL `r_A=0.9467`) on `loop_50m:r8 → scale_50m:L12`, linear WDL transfer at `0` blocks (`r_A=0.9406` at `L16` vs policy `19.70%`), honest null on `1M→L16` (`1.70%`, `p_two=0.332`), and a **5-seed Haar audit** (`2.74% ± 1.59%` masked / `2.76% ± 2.60%` raw legal vs PK `62.30%` / `99.35%`, med McNemar `p_two=9.51e-168`) exposing `seed=42` as an outlier.
- **Inverse Looped Quantization `<1 MiB` WebGPU ONNX (`400g` Strict-FIDE `400`-Ply Elo, §11.3):** `q8_core_q4_coda` (`1,035,553 B = 1,011.28 KiB = 0.9876 MiB / 1.0356 MB` dec; 8-bit `prelude+core`, 4-bit HQQ `coda`, lossless `INT64→INT32` Gather `-64,896 B`) hits **`192/200 (96.0%)` unmasked / `194/200 (97.0%)` legal top-1** (`110×`/`147×` lower maxKL vs `799.5 KiB` RTN at `R=8`/`R=12`), **`2066.66 [2005.29, 2127.27]`** `160g` SF 17.1 BT Elo (Wald `p_two_sided=0.4274` vs FP32 `2103.03`), **`57.0%` (`35W–44D–21L`, `ΔElo=+48.96`, `p_perm_two=0.0683`)** in `100g` H2H vs FP32, and **`+21.25 pp`** over naive `799.5 KiB` RTN (`25.0/40` vs `16.5/40`, `p_perm_one=0.0433 / p_perm_two=0.0856`); `q8f16_selective` (`1.1523 MiB / 1.2083 MB` dec) matches FP16 at `199/200 (99.5%)` and `52.5%` H2H vs FP32 (`p_perm_two=0.4740`).
- **`INTERP #12` Dark Tactics Recovery via Plato's Key (`N=1,000` Strictly Disjoint Puzzles, `0` Gradients, §11.2):** `Dense 58M → LoopChess-50M` (`L12→r4`) recovers **`25.39%` (`65/256`; `46.34%` donor-known; `34.07%` Ply-1)** with `4.70%` damage → **`+3.00 pp` net (`74.40% → 77.40%`, `+67.9` Puzzle Elo, `p_two_sided=3.52e-3`, `p_one_sided=1.76e-3`, `p_two_sided_holm=7.04e-3`, `+11.0 pp` on `4+`-ply tactics)**, beating unconstrained Ridge (`75.20%`, `+2.20 pp`, `p_two_sided_holm=9.77e-4` Ply-1) & crushing Haar (`0.39%`, `p_two_sided_holm=4.34e-19`) and Unrotated (`0.78%`, `p_two_sided_holm=9.27e-17`); zero-oracle Top-8 (`12.5%`) PV surgery (`L12→r6`) captures **`21.09%` (`54/256`, `81.8%` of full-board)** with lower collateral damage (`7.80%` vs `9.27%`, `p_two_sided_holm <= 2.61e-11` vs `random8`/`bottom8`/`haar_top8`).
- **`1,200g` High-Power Direct H2H Circuit Breaker Confirmation & Monitor Recall Threshold Law (§11.1):** Across `200` unique balanced openings (`0/200` val overlap, `all_passed=True`), `CB→MCTS-64` vs `Rand→MCTS-64` (`400g`) shows honest shrinkage from the 10-opening pilot `+123` Elo to **`+27.85` Elo `[-0.00, +55.18]`** (`54.00%`, game `p_one_sided=0.0295 / p_two_sided=0.0590`, pair perm `p_one_sided=0.0302 / p_two_sided=0.0585`), `MCTS-16` confirms null (`+4.34` Elo, `p_two_sided=0.803`, SPRT `H0_accepted`; `2×2` interaction `+23.51` Elo `p_two_sided=0.2798`), and `Always-MCTS-16` beats `CB→MCTS-64` (`53.0%` vs `47.0%`, `-20.87` Elo, `p_two_sided=0.1914`, SPRT `H0_accepted`) at **`-19.3%` fewer empirical FLOPs** (`9.03` vs `11.18` GF/mv) — proving selective compute escalation requires high monitor recall.
- **`5 × 4` Iso-FLOP Pareto Law & DeepMind 10K Puzzles (§9.1, §9.3, §10.2):** On `LoopChess-1M` (`1,680g`), **`(R=8, N=4) = 2261.24` beats `(R=2, N=16) = 1989.78` by `+271.46` Elo (`z=+3.79, p=1.49e-4`) at `-20.9%` nominal (`-15.2%` empirical) FLOPs**, while `0/4` `R=12` cells reach the Pareto frontier. On DeepMind 10K (`9,693` strictly disjoint): `scale_50m` **`80.42%`** (Elo `2004`), `LoopChess-50M` **`75.95%`** (`+54.17 pp` `R=1→8`), `LoopChess-50M-PLN` shifts peak to **`R=12` (`74.69%`)** & lifts `R=32` **`+6.88 pp`**, and `LoopChess-1M` (`0%` overlap) hits **`67.48%`**.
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
| Unit & integration suite | `venv/bin/python -m pytest --cov=chessfm --cov-report=term-missing` | 1,435 passing tests (2 skipped, 0 failed), 95.19% coverage (CI gate ≥80%) |
| Web / JS unit suite | `node --test web/tests/*.test.mjs` | 72/72 passing tests across 11 files (Coach, Dashboard, LoopChess Lab) |
| Zero-Grad Lab (`ZG-1..ZG-4`) library suite | `venv/bin/python -m pytest tests/test_zero_grad_lab.py --cov=chessfm.interp.zero_grad_lab --cov-fail-under=0` | 13 deterministic CPU tests covering SLERP gating, Aitken/Ridge/Procrustes, steering & Coda Swap (`97%` cov) |
| `INTERP #13` Monitor-Recall Law & PLN Audit | `venv/bin/python scripts/run_interp13.py` | `M=20` 5-fold OOF monitors, `r* = 97.30%` Recall Law, Task-Regime Inversion & `1,200`-pos SF 17.1 PLN audit (`93%` cov in `interp13.py`) |
| `INTERP #14` Tree-Leaf Calibration & Paired MCTS | `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 venv/bin/python scripts/run_interp14.py` | `N=800` depth 2–4 leaf WDL falsification (`p_holm_all=0.00540`) & paired `bench200` `MCTS-16/64` DiD (`-16.19 cp`, `p_two=0.00781`, `99%` cov in `interp14.py`) |
| `INTERP #15` `2×2` Policy×Value Swap & Temp Sweep | `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 venv/bin/python scripts/run_interp15.py` | `MCTS-64` (`N=32`) `88.0%` Policy causal swap (`-11.50 cp`, `p_holm=0.0469`), hybrid `PB` & scalar `τ` falsifications (`3,403` interior nodes, `96%` cov in `interp15.py`) |
| `INTERP #16` Weight vs. Depth & Move-Ranking Audit | `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 venv/bin/python scripts/run_interp16.py` | `MCTS-64` (`N=32`) `96.4%` Weight @ `R=8` vs `3.6%` Depth `R=9..12` (`0.0` telescoping err), `1,319`-node ranking & `Blend50` partial rescue (`96%` cov in `interp16.py`) |
| `INTERP #17` Module Weight Surgery & Linear Soups | `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 venv/bin/python scripts/run_interp17.py` | `12` iso-FLOP `R=8` models (`core` `80.0%` WDL tax, full-stack `MCTS-64` co-adaptation, `soup_050` `74.40%` `p_two=0.21` tactics; `97%` cov in `interp17.py`) |
| `INTERP #18` Platonic Full-Game & `N=64` MCTS-64 | `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 venv/bin/python scripts/run_interp18.py` | Full-game `bench200` Platonic vs Haar (`-208.13/-16.85 cp`, `p_holm=0.0020`), `N=64` PLN stability reversal (`-0.05 cp`, `p=0.9954`) & Root-Only MCTS interior dominance (`100%` cov in `interp18.py`) |
| `INTERP #19` 48-Head Recurrent Circuit Audit | `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 venv/bin/python scripts/run_interp19.py` | `48/48` verified core heads (`Gini=0.6757`, `L1` hub, `ρ=-0.6258` `p=8.33e-7`, `Base↔PLN ρ=0.9987`, cumulative `k=16` `+73.56 cp` `p=1e-4`, `98%` cov in `interp19.py`) |
| `INTERP #20` 424-Game Non-Transitivity Autopsy | `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 venv/bin/python scripts/run_interp20.py` | `424` games / `46,637` unique FENs live on SF 17.1 `d=10` (`SF 2400` opp blunder `p_holm=4.74e-4`, H2H #1 `p_holm<=1e-3`, `H2` falsified, `97%` cov in `interp20.py`) |
| DeepMind 10K puzzles + overlap audit | `python -m chessfm.eval.puzzles --checkpoint <ckpt> --preset loop_50m --loops 1,2,4,8,16,32 --download` | Exact-sequence puzzle accuracy, 1D MLE puzzle Elo & 34-byte shard overlap |
| MCTS-16/64/256 UCI engine (`chessfm-uci`) | `chessfm-uci --checkpoint <ckpt> --preset loop_1m --looped --loops 8 --nodes 256 --batch-size 16` | Strict-FIDE `400`-ply batched PUCT/Gumbel MCTS over standard UCI stdio |
| `INTERP #9-v2` Plato's Key (`3A`/`3B`) | `python scripts/run_platos_key_v2.py --val-shard <val.bin> --output-dir results/phase3_platos_key_v2` | 3-model transitive chain (`3A`) & localized top-8 PV-square surgery (`3B`) |
| `INTERP #10-v2` Zero-Grad WSP vs. PLN | `python scripts/run_wsp_edit.py --baseline-ckpt <base> --pln-ckpt <pln> --val-shard <val.bin> --stage all` | `<0.2%` zero-gradient weight-space surgery vs. gradient PLN on CPU (`$0`) |
| `INTERP #11` Latent Safety & Circuit Breaker | `python scripts/run_latent_safety.py && python scripts/run_circuit_breaker.py` | Pre-move blunder AUROC, 11B PV sufficiency, 11C GFLOP Pareto & Circuit Breaker |
| `INTERP #12` Dark Tactics Recovery (`P5-B`) | `venv/bin/python scripts/run_dark_tactics_recovery.py --n-puzzles 1000 --n-fit 500 --threads 2 --device cpu` | `N=1,000` strictly disjoint DeepMind puzzles, zero-grad Procrustes (`+3.00 pp`, `p_holm=7.04e-3`) |
| `<1 MiB` Mixed-Precision ONNX & Elo (`P5-C`) | `OMP_NUM_THREADS=1 venv/bin/python scripts/run_onnx_elo_eval.py --stage all` | `q8_core_q4_coda` (`0.9876 MiB / 1.0356 MB`), `200`-board parity & `400g` strict-FIDE Elo |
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
│   ├── BENCHMARKS.md             # Verified local, v1 & v2 (Phase 1–16) benchmarks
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
│   ├── run_dark_tactics_recovery.py # INTERP #12 Dark Tactics Recovery via Plato's Key (N=1,000 disjoint puzzles)
│   ├── run_interp13.py           # INTERP #13 Monitor-Recall Law, Task-Regime Inversion & PLN crossover audit
│   ├── run_interp14.py           # INTERP #14 Tree-leaf WDL calibration & paired Gumbel MCTS-16/64 runner
│   ├── run_interp15.py           # INTERP #15 2x2 Policy x Value causal swap & policy temperature runner
│   ├── run_interp16.py           # INTERP #16 Weight vs Depth (R=8->R=12) decomposition & move-ranking/blend runner
│   ├── run_interp17.py           # INTERP #17 Causal module-level weight surgery & linear weight soup runner
│   ├── run_interp18.py           # INTERP #18 Zero-gradient Platonic transfer beyond puzzles & N=64 MCTS-64 runner
│   ├── run_interp19.py           # INTERP #19 48-head recurrent attention-head causal circuit localization runner
│   ├── run_interp20.py           # INTERP #20 424-game forensic PGN non-transitivity & blunder-anatomy runner
│   ├── run_onnx_elo_eval.py      # Inverse Looped Quantization (<1 MiB ONNX) parity & 400g strict-FIDE Elo runner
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
│   │   ├── ort_backend.py        # Split-ONNX ORTInferenceBackend conforming to BatchInferenceBackend
│   │   └── export_onnx.py        # Dense & 4-graph Looped ONNX export (q8_core_q4_coda, q8f16_selective, INT32 compaction)
│   ├── interp/                   # Mechanistic Interpretability & Latent Safety library (v1 LLM + v2 Loop)
│   │   ├── probes.py             # 64-square linear board probes & orthogonal random controls
│   │   ├── lora_svd.py           # Exact QR-SVD per-layer & Attn-vs-MLP weight diffing
│   │   ├── circuits.py           # Logit lens, <think> sabotage, BPE Piece-Tracker head circuits
│   │   ├── loop_dynamics.py      # Cyclic fixed points, Sylvester oscillation & PV-square attribution
│   │   ├── jacobian_lens.py      # Virtual-Unrolling R x R Jacobian Lens transport regimes
│   │   ├── platos_key.py         # INTERP #9-v2 Procrustes SVD (3A/3B) & INTERP #12 Dark Tactics Recovery
│   │   ├── zero_grad_lab.py      # Zero-Grad Representation Lab (ZG-1 Mind-Meld, ZG-2 Time-Travel, ZG-3 Steering, ZG-4 Coda Swap)
│   │   ├── interp13.py           # INTERP #13 Monitor-Recall Law, OOF monitors, WDL calibration & PLN crossover audit
│   │   ├── interp14.py           # INTERP #14 Interior MCTS leaf WDL calibration & paired Gumbel search analysis
│   │   ├── interp15.py           # INTERP #15 2x2 Policy x Value causal swap & zero-gradient temperature intervention
│   │   ├── interp16.py           # INTERP #16 Weight vs Depth (R=8->R=12) decomposition & move-ranking/blend primitives
│   │   ├── interp17.py           # INTERP #17 Causal module-level weight surgery & zero-gradient linear weight soups
│   │   ├── interp18.py           # INTERP #18 Zero-gradient Platonic transfer beyond puzzles (bench200 & N=64 MCTS-64)
│   │   ├── interp19.py           # INTERP #19 48-head recurrent core attention extraction, causal patching & semantic routing
│   │   ├── interp20.py           # INTERP #20 424-game forensic PGN non-transitivity & blunder-anatomy autopsy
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
└── tests/                        # Unit, integration, interp (incl. test_zero_grad_lab.py, test_interp13.py–test_interp20.py), and TRL smoke tests
```

---

## Documentation & References

- [Interactive LoopChess Browser Lab (`web/loopchess.html`)](https://ArmaanSethi.github.io/chess-fm/loopchess.html) — Live Thinking Loops Slider (`R=1..64`), 3 Real-Weight Models (`50M` / `50M-PLN` / `1M`), 8×8 PV-Square Delta Heatmap & Local 4-Graph WebGPU ONNX Loader
- [Technical Blog Post (`docs/BLOG_POST.md`)](docs/BLOG_POST.md) — Post-Training, Reward Hacking, and Mechanistic Interpretability Under Verified Oracles
- [Verified Benchmarks (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md) — Local, v1 & v2 (`5,478` Strict-FIDE `400`-Ply Games across `15` Pools, Sealed `80/80` Super-GM Trifecta [`2940.33` Base Looped, `2904.20` PLN `R=12`, `2892.18` Dense `MCTS-256`], Sealed `160/160` `PLN-R8 nodes=1` Ablation [`2205.91`], Full Sealed 4-Budget `PLN R=12` Ladder [`2224.60` `nodes=1` → `2589.78` `MCTS-16` → `2681.83` `MCTS-64` → `2904.20` `MCTS-256`], **SEALED `100/100g` Direct `MCTS-64` H2H #1** [`-138.99` Elo, `p_perm_two=0.000070`], Pooled `84/100g` H2H #2 [`-4.14` Elo, `p_perm_two=1.0000`, tie], Direct `MCTS-256` H2H #3 [`14/100g`, `+24.86` Elo, `p=1.000`], **`INTERP #20` 424-Game Non-Transitivity Autopsy** [`46,637` FENs, `SF 2400` opp blunder `p_holm=4.74e-4`, H2H #1 `p_holm<=1e-3`, `H2` falsified], **`INTERP #19` 48-Head Recurrent Circuit Audit** [`Gini=0.6757`, `L1` hub, `ρ=-0.6258` `p=8.33e-7`, `Base↔PLN ρ=0.9987`], `INTERP #18` Zero-Gradient Platonic Transfer Beyond Puzzles & `N=64` `MCTS-64`, `INTERP #17` Causal Module-Level Weight Surgery & Linear Soups, `INTERP #16` Weight vs. Depth `R=8→R=12` Decomposition, `INTERP #15` `2×2` Policy × Value Causal Swap & Scalar Temperature Falsification, `INTERP #14` Interior Tree-Leaf Falsification & Paired `MCTS-16/64` Crossover, `INTERP #13` Monitor-Recall Law [`r*=97.30%`] & SF 17.1 PLN Audit, Complete Zero-Grad Lab `ZG-1A/1B..ZG-4`, `<1 MiB` `q8_core_q4_coda` ONNX Elo, `INTERP #12` Dark Tactics Recovery, `1,200g` Direct H2H CB Confirmation, `5 × 4` Iso-FLOP Law, 10K Puzzles, *Plato's Key* `3A`/`3B`, WSP & `INTERP #11`) Tables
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
