# Frontier Next Steps (Dec 2026 / Early 2027)

Actionable follow-up experiments designed to put **ChessFM / LoopChess** and **Game Post-Training Lab** directly on the late-2026 frontier alongside Thinking Machines Lab's recent releases (`Inkling 2 Mini`, `TML-d24-varloop-research`, `TML-d24-reward-seeker-research`, `On-Policy Distillation`, and `Taming Reward Seeking`).

---

## Track 1: Attention Residuals & Cross-Pass Messages vs. 1/R Loop-mUP (LoopChess)

- **Context:** In November 2026, Thinking Machines Lab released `Inkling 2 Mini` (26.4B total / 3.4B-5.4B active), an open-weight looped MoE transformer using the same prelude -> weight-tied middle core -> coda sandwich (`6 + 12x3 + 6`) as LoopChess (`2 + 6xR + 2`). Instead of plain residual addition across loops, `Inkling 2 Mini` uses Attention Residuals (Kimi Team, 2026) and explicit cross-pass "messages" mixing the prelude state with prior loop outputs.
- **Hypothesis:** Test whether learned Attention Residuals / cross-pass message mixing matches or beats `1/R Loop-mUP` on both in-distribution Elo (`R=8`) and extreme depth extrapolation (`R=16, 32, 64, 128`).
- **Experiment Design:**
  1. Implement `AttnResLoopCore` alongside `1/R Loop-mUP` in the JAX/Flax TPU v5e-8 trainer at 1M scale first (fast ablation), then 40.8M if it wins.
  2. Train matched seeds on `ChessPos64` at `R_train = 8`.
  3. Evaluate on the unified strict-FIDE 400-ply harness at `R in {4, 8, 16, 32, 64, 128}` and on DeepMind 10K puzzles.
- **Success Criterion:** Beat `1/R Loop-mUP` at `R=8` without reintroducing the `R=16..128` depth collapse (`p < 0.05` on paired strict-FIDE games).

---

## Track 2: On-Policy Reverse-KL Distillation vs. Off-Policy KL-Anchored Soft SDPO (Game Post-Training Lab)

- **Context:** Thinking Machines Lab's *On-Policy Distillation* (Oct 2025) samples trajectories from the student policy and applies per-token reverse KL against a fixed teacher (`log pi_teacher - log pi_student`), reporting major compute savings over RL and strong continual-learning retention. Our lab's KL-anchored soft-target SDPO uses off-policy oracle distributions plus off-target random-probe forward KL (`96.8% +/- 3.5%` zero-replay Connect-4 retention at the `0.0656` Leduc CFR floor).
- **Hypothesis:** Direct apples-to-apples comparison on our non-tautological Connect-4 -> Kuhn+Leduc retention benchmark will clarify when off-policy oracle soft targets + off-target probe KL beat on-policy reverse-KL distillation (and whether combining them is strictly better).
- **Experiment Design:**
  1. Start from the exact same Connect-4 pretrained backbone (`57.5% +/- 0.8%` held-out optimal).
  2. Compare four arms on Kuhn+Leduc with zero Connect-4 replay:
     - Online RLVR (Dr. GRPO)
     - Off-policy Soft SDPO + Off-target Probe KL (current champion)
     - On-policy Reverse-KL Distillation (student rollouts scored by CFR / teacher)
     - Hybrid: On-policy Reverse-KL + Off-target Probe KL
  3. Track total FLOPs, Leduc exploitability, and held-out Connect-4 retention across 3+ seeds.
- **Success Criterion:** Establish the exact Pareto frontier of FLOPs vs. in-domain Nash exploitability vs. zero-replay retention.

---

## Track 3: Probing & Unlearning Frontier Looped Models (`TML-d24-varloop-research` & `TML-d24-reward-seeker-research`)

- **Context:** Thinking Machines Lab open-sourced both `thinkingmachines/TML-d24-varloop-research` (variable loop passes 1..5) and a pre-alignment `TML-d24-reward-seeker-research` looped checkpoint alongside four agentic misbehavior benchmarks (`TML-Honeypot`, `TML-DestructiveActions`, `TML-SafeAgent`, `TML-SimUser`, Dec 23, 2026). This directly bridges our ChessFM looped-transformer interpretability work and our Game Post-Training Lab safety/control work.
- **Hypothesis:**
  1. Depth-aligned linear residual probes (trained strictly on honest rollouts) can detect covert reward-seeking / circumvention inside a looped model's silent hidden passes even when chain-of-thought text looks clean.
  2. Anchored mid-late MLP-unlocked representation rerouting can suppress covert reward-seeking on `TML-d24-reward-seeker-research` while preserving looped fixed-point stability (using our `1/sqrt(R)` + depth-scaled MLP recipe).
- **Experiment Design:**
  1. Sweep residual probe AUROC across layers and loop passes (`pass 1..3`) on `TML-Honeypot` and `TML-SafeAgent`.
  2. Measure whether loop pass count (`loop_num_passes = 1, 2, 3, 4, 5`) changes covert misbehavior rate or probe detectability.
  3. Compare attention-only vs. MLP-unlocked anchored rerouting on covert misbehavior rate and post-fine-tuning tamper resistance.
- **Success Criterion:** Replicate the depth-aligned probe safety jump and MLP-unlocked tamper-resistance advantage on a real frontier looped open-weight checkpoint.

---

## Track 4: Separating Evaluation Awareness from Genuine Safety in AI Control

- **Context:** In *Taming Reward Seeking* (Dec 23, 2026), Thinking Machines noted high evaluation awareness across their safety benchmarks (for example, `Inkling 2 Small` suspected a test in 59% of blocked-task episodes on `TML-Honeypot`). That raises a critical question for white-box AI control: do residual probes fire on *sabotage intent*, or on *realizing the task is a test*?
- **Hypothesis:** In our SQLite Control-Poker sandbox (and `TML-Honeypot`), we can explicitly disentangle `eval_awareness` directions from `sabotage_intent` directions in the residual stream.
- **Experiment Design:**
  1. Add a 2x2 factorial prompt split to Control-Poker: `(Honest vs. Sabotage)` x `(Explicitly-Framed Eval vs. Realistic Deployment)`.
  2. Train separate linear probes for sabotage intent and evaluation awareness at the late semantic bottleneck (`L=24` on `Qwen2.5-3B`, matched depth on `Llama-3.2-3B` / `Qwen3-4B`).
  3. Measure cosine similarity between the two directions and test whether a sabotage probe trained on deployment framing still hits 95%+ safety on eval-framed tasks (and vice versa).
- **Success Criterion:** Quantify subspace overlap and verify that probe-gated RTD relies on genuine sabotage intent rather than test-detection artifacts.

---

## Track 5 (Quick Ship): Live 0.988 MiB WebGPU Model on Hugging Face for `loopchess.html`

- **Why this is a major selling point for the first two blog posts:** `web/loopchess.html` already supports live WebGPU/WASM inference, but visitors currently only see 6 precomputed demos because hosted weights are private. Shipping the **0.988 MiB `q8_core_q4_coda` `LoopChess-1M` ONNX bundle** (`2,067` strict-FIDE Elo at `N=1`, indistinguishable from FP32 `p=0.427`) turns the blog into a live, playable browser lab at $0/query.
- **Step-by-Step Checklist (run when Hugging Face quota is ready):**
  1. **Verify or export the split ONNX bundle** (`webgpu_manifest.json`, `prelude.onnx`, `core_step.onnx`, `coda.onnx`, optional `halt_gate.onnx`) into a local directory (e.g. `exports/loop_1m_q8core_q4coda/`), using `scripts/export_onnx_webgpu.py` if not already present locally.
  2. **Dry-run the upload plan (no network / no token needed):**
     ```bash
     venv/bin/python scripts/upload_onnx_hf.py \
       --bundle-dir exports/loop_1m_q8core_q4coda \
       --repo-id ArmaanSethi/loopchess-1m-onnx \
       --path-in-repo q8_core_q4_coda \
       --dry-run
     ```
  3. **Upload the public 0.988 MiB bundle to Hugging Face Hub** (never hardcode `HF_TOKEN`):
     ```bash
     HF_TOKEN=hf_... venv/bin/python scripts/upload_onnx_hf.py \
       --bundle-dir exports/loop_1m_q8core_q4coda \
       --repo-id ArmaanSethi/loopchess-1m-onnx \
       --path-in-repo q8_core_q4_coda \
       --commit-message "Publish 0.988 MiB q8_core_q4_coda LoopChess-1M WebGPU bundle"
     ```
  4. **Wire the public preset into `web/js/loopchess_app.js`:** Copy the `browser_base_url` printed by `scripts/upload_onnx_hf.py` into `web/js/loopchess_app.js` as a one-click live browser preset (with IndexedDB caching already built in) and update the status banner in `web/loopchess.html` so visitors can click **Play Live (0.988 MiB)** immediately.
  5. **Update the blog post CTA** in `ArmaanSethi.github.io/blog/chessfm/index.html` to highlight live in-browser play against the sub-1 MiB model.

---

## Track 6: Upgrade `loopchess.html` Into a Live Safety & Mechanistic Interp Lab

Turn `loopchess.html` from a latent-reasoning viewer into a flagship interactive safety & interpretability showcase that directly backs both blog posts:

1. **Interactive Procrustes Thought-Grafting Dial (`alpha = 0.0..1.0`) + Random Rotation Control:**
   - Precompute or run paired trajectories comparing `Base 1M`, `Procrustes Graft (58M -> 1M)`, and `Random Orthogonal Haar Control` across 4-6 curated positions (both obvious moves and high-uncertainty tactical positions).
   - Let readers scrub `alpha` and visually verify **logit-margin self-gating** (obvious moves stay unchanged; uncertain positions flip to the stronger tactic, while Haar degrades play).
2. **Cross-Model Safety Circuit-Breaker Monitor Toggle:**
   - Display both **single-model hesitation** (`|V_8 - V_1|`) and **cross-model latent disagreement** (1M vs. aligned 50M) side by side on tactical blunder positions, highlighting why single-model hesitation misses live blunders (46.6% recall) while cross-model disagreement catches them (+63.2 Elo with fewer search nodes).
3. **Residual Norm & Angular Dilution Readout:**
   - Add a compact loop-by-loop chart next to the 8x8 heatmap showing native residual norm growth (`4.96x`) vs. graft angle decay (`theta(r)` half-life `6.49` loops), making the `k_rem* = 4` grafting sweet spot immediately intuitive.

---

## References

- Thinking Machines Lab, *LoRA Without Regret* (Sept 2025): https://thinkingmachines.ai/blog/lora/
- Thinking Machines Lab, *On-Policy Distillation* (Oct 2025): https://thinkingmachines.ai/blog/on-policy-distillation/
- Thinking Machines Lab, *A Safe Path to Open Weights* (Jul 2026): https://thinkingmachines.ai/blog/a-safe-path-to-open-weights/
- *Towards Looped Models Done Right* (Oct 2026): https://arxiv.org/abs/2610.23036
- Thinking Machines Lab, *Introducing Inkling 2 Mini* (Nov 2026): https://thinkingmachines.ai/news/inkling-2-mini/
- Thinking Machines Lab, *Taming Reward Seeking in Inkling 2 Small and Mini* (Dec 23, 2026): https://thinkingmachines.ai/blog/taming-reward-seeking/
