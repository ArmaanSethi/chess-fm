# ChessFM / LoopChess — Final Report (Project Close-Out)

> **Scope:** ChessFM covers the whole model lifecycle *except* text pre-training, in two parts:
> - **Part A (v1): LLM post-training, evals, and an AI tutor.** `Qwen3-4B` went through SFT → GRPO/DAPO RLVR → constrained decoding, plus a grounded Socratic chess coach (`Gemma-4-26B` teacher).
> - **Part B (v2, LoopChess): pre-training from scratch, architecture, mechanistic interpretability, and latent safety.** Small chess-native transformers, with chess as an exact-oracle lab.
>
> The companion project (LLM post-training on a *suite* of games: transfer, forgetting, self-play, deception) lives in a separate repository.
>
> **Status:** Complete. 55 interpretability studies (`INTERP #1–#55`) and 13,206 audited strict-FIDE games (0 illegal moves, 0 premature draw claims). Part B ran on \$0 compute (free Kaggle TPU v5e-8 / CPU slots plus a 2-vCPU VM).
>
> Every number below links to the section of [BENCHMARKS.md](BENCHMARKS.md) that holds the full table, the sample sizes, and the reproduction details.

---

## Part A — What LLM post-training actually did (v1, `Qwen3-4B`, [§3–§7](BENCHMARKS.md))

These are the classic frontier post-training failure modes, each one reproduced and measured:

| Lesson | Evidence |
|---|---|
| **RL reward hacking is real and fast** | Naive WDL-reward DAPO learned to push a-file pawns: **60.3% of moves** (vs 1.2% after SFT). Unique moves collapsed 528 → 206. The anti-hack `sharp_wdl` reward fixed it (1.5%) and still gained **+10.3 pp legal moves** and **+10.0 pp CoT claim accuracy**, with zero CoT reward ([§5.2](BENCHMARKS.md)) |
| **RL sharpens; it doesn't explore** | `pass@8` *fell* after RL: SFT 43.5% → clean RL 34.0%, while legal rate rose. GRPO traded diversity for reliability ([§5.3](BENCHMARKS.md)) |
| **Evals can lie** | A stateless model farmed 3-fold-repetition draws, which inflated Elo by **+231**. Repetition-aware evaluation exposed it: true RL lift **+27 Elo** ([§5.4](BENCHMARKS.md)) |
| **Goodhart in LLM-judged tutoring** | A weak verifier passed 86.6% of SFT coaching outputs. A strict verifier found only **12.7%** clean, so SFT had learned slop ([§6.1](BENCHMARKS.md)) |
| **A verifier-grounded small tutor can beat its teacher** | The 4B coach after strict-verifier GRPO reached **92.0% all-clean** (100% spoiler-free) vs **88.7%** for the 26B Gemma teacher ([§6.2](BENCHMARKS.md)) |
| **Interp of what RL changed** | Board-state probes, QR-SVD RL weight diffs, a causal "slop vector", `<think>` sabotage, and a piece-tracker attention circuit ([§7](BENCHMARKS.md)) |

**Why we then went to Part B:** a text LLM spends almost all of its compute on English tokens rather than on the board. Clean RL lifted play only to **~339 Elo**. That ceiling motivated chess-native models that reason silently in latent space.

---

# Part B — LoopChess: silent latent reasoning (v2)

## The question

Text LLMs "think" by writing tokens. **Looped (recurrent-depth) transformers** think silently instead: they re-apply the same block `R` times inside their hidden state. We asked three questions:

1. **Physics:** can silent latent reasoning scale with depth without collapsing?
2. **Geometry:** do different models converge on the same internal representation, and can thoughts be moved between them *without backpropagation*?
3. **Safety:** can we monitor, read, and causally edit those silent thoughts, including detecting hidden capabilities?

Chess makes all three measurable exactly. Every move is checked by Stockfish 17.1, and every claim is settled in real games.

---

## Top findings (plain English)

### 1. A 3.7 MB model plays at ~3,000 Elo with search ([§37–§39](BENCHMARKS.md))
`loop_1m_scaled_pln` (0.93M parameters) scales log-linearly with MCTS nodes: `N=1 2,025 → MCTS-32 2,374 → MCTS-256 2,726 → MCTS-1024 2,912`, which is about **94 Elo per doubling (R² = 0.986)**. At `MCTS-2048`, three independent 20-game chunks give a pooled **3,016 Elo** (60 games, 63.3% vs SF-3000).
*Caveat:* the search-heavy numbers rest on small samples (20–60 games), and they measure *search*, not silent reasoning. The zero-search numbers in #2 are the main scientific claim.

### 2. Loop-μP: latent reasoning that doesn't collapse at 32× depth ([§37, §39](BENCHMARKS.md))
Standard looped models get **worse** when they run more loops than they were trained on. At 4× depth, `ouro_halt` drops **−148 Elo** (p = 0.0036) and `arloop` drops **−216 Elo** (p = 2.4e-5). Our `loop_mup` update rule, `h ← h + (1/R)(core(h) − h)`, is a contractive fixed-point map. It holds flat out to **32× its training depth** (`R=256`: +12 Elo vs `R=8`, p = 0.78), so at 8× *deeper* it beats `arloop` running at 4× depth by **+273 Elo (z = 5.83)**. This was confirmed at 50M scale on TPU (the inverted-U depth curve disappears).

### 3. Plato's Key: thoughts transfer between models with zero training ([§26–§33, §39](BENCHMARKS.md))
A single orthogonal rotation, fit in closed form with no gradients, aligns the hidden states of different architectures and scales. Cross-architecture CKA reaches **0.987**, and the 44× cross-scale CKA reaches **0.982**. Grafting a donor model's mid-loop thought into another model improves live play (pooled 300 games, **+33.7 Elo, p = 0.026**, no donor needed at inference after distillation: **+45 Elo, SPRT H1**). Replacing the rotation with a Haar-random one destroys play (**+393 Elo specificity, z = 9.34**), so the gain comes from the geometry and not from noise.

### 4. Weak-to-strong oversight: a 0.93M model catches a 44× larger model's blunders ([§39](BENCHMARKS.md))
Policy disagreement from the small model flags the large model's blunders with **AUROC 0.766 (p = 7e-4)**, which beats every one of the large model's own internal monitors. Global latent distance is blind here (AUROC ≈ 0.50), so oversight works in *action space* even when it fails in *latent space*.

### 5. A universal safety SAE that transfers zero-shot across architectures ([§40–§41](BENCHMARKS.md))
We trained a Top-K SAE on one architecture and moved it to an unseen one through Plato's Key, with no SAE retraining. It keeps **86% of native reconstruction R²**, and the same feature IDs keep their meaning: `in_check` scores **AUROC 0.998 (p = 2.8e-17)** and `piece_en_prise` scores **0.707**. Causal surgery on the unseen model is feature-specific: ablating or amplifying `in_check` moves its target **131× / 209×** more than off-target features (p ≈ 1e-16).
*Honest null:* spatially uniform steering lowers ACPL in the right direction, but it flips ≤ 9.3% of moves, which is **not significant** at N = 150.

### 6. Detecting sandbagging (hidden capability) ([§41](BENCHMARKS.md))
We built a deliberately password-locked "sandbagging" model organism: a 40.8M model that plays *worse* (45 cp ACPL) than a 0.93M model (29 cp). It is still exposed two ways. (a) A linear probe reads Stockfish's evaluation from its hidden state much better than from the small model's (**R² 0.854 vs 0.649, p = 2e-10**). (b) Tiny noise injection (σ = 0.02) *unlocks* it (**−21.7 cp, p = 6e-5**), while honest models only degrade under the same noise.

---

## Limitations (stated up front)
- **Chess only.** The Part B findings are clean because the domain has an exact oracle. Whether they transfer to language models is a hypothesis, not a result.
- **Search Elo samples are small** (20–60 games at MCTS-2048). Zero-search comparisons use 120–960 paired games.
- **Elo is anchored to Stockfish 17.1 `UCI_Elo` levels**, not to FIDE-rated humans.
- **The sandbagging model is constructed** (password-locked by us). It is a model organism, not an emergent behavior.
- **Part A post-training ran on one domain (chess) with one model family (`Qwen3-4B`).** Whether its lessons (reward hacking, `pass@k` collapse, verifier Goodhart) generalize across tasks is exactly what the companion game post-training project tests.

---

## Reproduce
```bash
./setup_env.sh && source venv/bin/activate
ruff check . && python -m pytest --cov=chessfm          # full test suite (coverage gate 80%)
python scripts/verify_phase.py --fast                    # ledger, privacy, and export integrity audit
python scripts/run_phase33_latent_safety_frontier.py     # Finding 4 (+ Quiet Settling, Self-Sabotage)
python scripts/run_phase34_sota_safety_steering_sae.py   # Finding 5 (universal SAE + steering audit)
python scripts/run_phase35_sandbagging_and_sae_causal.py # Findings 5–6 (causal SAE + sandbagging)
python scripts/run_platos_key_v2.py                      # Finding 3 (Plato's Key)
```
The match ladders and TPU training runs use the Kaggle launchers in `scripts/` and `notebooks/`. Per-run manifests and forensic PGN audits are described in [BENCHMARKS.md](BENCHMARKS.md). Model checkpoints are kept in private Hugging Face repos.

## Where things live
| What | Where |
|---|---|
| Models (Dense, Looped, Loop-μP, PLN) | `src/chessfm/chess_transformer/` |
| Interpretability library (639 exports) | `src/chessfm/interp/` |
| Full results tables (§1–§41) | [BENCHMARKS.md](BENCHMARKS.md) |
| Design rationale | [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md) |
| Experiment log | [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) |
| v1 LLM post-training + AI Coach | `src/chessfm/{training,rl,eval,coach}/` |
