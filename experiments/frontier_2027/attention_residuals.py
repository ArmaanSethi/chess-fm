"""Loop Attention Residuals (Track 1: Inkling 2 Mini / Looped Models Done Right).

Replaces fixed uniform residual accumulation across recurrent loops with
content-dependent softmax attention over prior loop hidden states, while
remaining compatible with 1/R Loop-mUP depth scaling.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoopAttentionResidual(nn.Module):
    """Aggregates prior loop states H_0..H_{r-1} with learned query attention."""

    def __init__(self, d_model: int, use_inv_r_scale: bool = True) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_inv_r_scale = use_inv_r_scale
        self.norm = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        history: list[torch.Tensor],
        core_delta: torch.Tensor,
        total_loops: int,
    ) -> torch.Tensor:
        """Compute next loop state from history [h_0, ..., h_{r-1}] and core_delta.

        Args:
            history: Non-empty list of tensors, each of shape (B, S, D).
            core_delta: Output of the shared looped core block, shape (B, S, D).
            total_loops: Planned loop count R for optional 1/R Loop-mUP scaling.

        Returns:
            Updated hidden state h_r of shape (B, S, D).
        """
        if not history:
            raise ValueError("history must contain at least h_0")

        # Stack prior loop states: (B, S, T, D)
        stacked = torch.stack(history, dim=2)
        h_curr = history[-1]

        q = self.q_proj(self.norm(h_curr)).unsqueeze(2)  # (B, S, 1, D)
        k = self.k_proj(self.norm(stacked))  # (B, S, T, D)
        scores = (q * k).sum(dim=-1) / math.sqrt(self.d_model)  # (B, S, T)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (B, S, T, 1)

        attn_anchor = (weights * stacked).sum(dim=2)  # (B, S, D)
        mix = torch.sigmoid(self.gate)
        base_state = (1.0 - mix) * h_curr + mix * attn_anchor

        step_scale = (1.0 / float(total_loops)) if self.use_inv_r_scale else 1.0
        return base_state + step_scale * core_delta


def _self_test() -> None:
    torch.manual_seed(0)
    b, s, d, r_total = 2, 64, 128, 8
    attn_res = LoopAttentionResidual(d_model=d, use_inv_r_scale=True)
    h = torch.randn(b, s, d, requires_grad=True)
    history = [h]
    for _ in range(r_total):
        delta = torch.tanh(history[-1])
        h_next = attn_res(history, delta, total_loops=r_total)
        history.append(h_next)
    loss = history[-1].pow(2).mean()
    loss.backward()
    assert history[-1].shape == (b, s, d)
    assert attn_res.q_proj.weight.grad is not None
    assert torch.isfinite(attn_res.q_proj.weight.grad).all()
    print(
        f"OK: LoopAttentionResidual self-test passed (final norm={history[-1].norm().item():.3f})"
    )


if __name__ == "__main__":
    _self_test()
