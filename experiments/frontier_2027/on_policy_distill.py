"""On-Policy Distillation Trainer Step (Track 2: Thinking Machines Lab OPD).

Computes dense reverse-KL distillation on trajectories sampled by the student
policy itself (eliminating off-policy exposure bias), optionally paired with an
off-target KL anchor for forgetting prevention.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def on_policy_reverse_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    legal_mask: torch.Tensor | None = None,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute reverse KL(p_student || p_teacher) over student-visited states.

    Args:
        student_logits: (B, V) raw student move/token logits.
        teacher_logits: (B, V) detached teacher logits on the exact same states.
        legal_mask: Optional boolean mask (B, V) where True marks legal moves.
        temperature: Softmax temperature (> 0).

    Returns:
        (scalar_loss, metrics_dict)
    """
    s_logits = student_logits / temperature
    t_logits = teacher_logits.detach() / temperature

    if legal_mask is not None:
        neg_inf = torch.finfo(s_logits.dtype).min
        s_logits = s_logits.masked_fill(~legal_mask, neg_inf)
        t_logits = t_logits.masked_fill(~legal_mask, neg_inf)

    log_p_s = F.log_softmax(s_logits, dim=-1)
    log_p_t = F.log_softmax(t_logits, dim=-1)
    p_s = log_p_s.exp()

    # Reverse KL: E_{a ~ p_s}[log p_s(a) - log p_t(a)]
    diff = torch.where(p_s > 0, p_s * (log_p_s - log_p_t), torch.zeros_like(p_s))
    rev_kl = diff.sum(dim=-1).mean() * (temperature**2)

    entropy = -torch.where(p_s > 0, p_s * log_p_s, torch.zeros_like(p_s)).sum(dim=-1).mean()
    metrics = {
        "reverse_kl": float(rev_kl.detach().item()),
        "student_entropy": float(entropy.detach().item()),
    }
    return rev_kl, metrics


def _self_test() -> None:
    torch.manual_seed(0)
    b, v = 4, 1968
    student = torch.randn(b, v, requires_grad=True)
    teacher = torch.randn(b, v)
    legal = torch.zeros(b, v, dtype=torch.bool)
    legal[:, :32] = True

    loss, metrics = on_policy_reverse_kl_loss(student, teacher, legal_mask=legal)
    loss.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert metrics["reverse_kl"] >= 0.0
    print(
        "OK: on_policy_reverse_kl_loss passed "
        f"(rev_kl={metrics['reverse_kl']:.4f}, H={metrics['student_entropy']:.4f})"
    )


if __name__ == "__main__":
    _self_test()
