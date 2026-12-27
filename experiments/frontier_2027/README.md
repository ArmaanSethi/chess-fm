# Frontier 2027 Follow-Up Scaffolds

Starter implementations for the late-2026 / 2027 follow-up experiments documented in `docs/NEXT_STEPS_FRONTIER_2027.md`:

1. **`attention_residuals.py` (Track 1):** Loop Attention Residuals (`Inkling 2 Mini` / `Towards Looped Models Done Right`) with `1/R` Loop-mUP scaling compatibility.
   ```bash
   python3 experiments/frontier_2027/attention_residuals.py
   ```
2. **`on_policy_distill.py` (Track 2):** Reverse-KL On-Policy Distillation loss over student-visited states with legal-move masking.
   ```bash
   python3 experiments/frontier_2027/on_policy_distill.py
   ```
3. **`eval_tml_reward_seeker.py` (Track 3):** Benchmark scaffold comparing `attn_only`, `mlp_only`, and `all_linear` Anchored Relative-L2 rerouting on open-weight reward-seeking checkpoints (`TML-d24-reward-seeker-research`).
   ```bash
   python3 experiments/frontier_2027/eval_tml_reward_seeker.py --dry-run
   ```
4. **WebGPU Lab & HF Upload (Track 4):** Once Hugging Face quota resets, export the 0.988 MiB `LoopChess-1M` bundle and upload via `scripts/upload_onnx_hf.py` (exact commands in `docs/NEXT_STEPS_FRONTIER_2027.md`).
