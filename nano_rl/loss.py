"""Surrogates on the same sampled tokens.

The clipped family keeps a group advantage and changes how the ratio enters
the update. With one answer token, GSPO's sequence ratio is the token ratio,
so it matches the symmetric clip.

snis differentiates the self-normalized group reward minus a squared log-ratio
penalty. rloo is off-policy leave-one-out: Kool et al. RLOO with an importance
weight. Neither takes a precomputed advantage.
"""

from __future__ import annotations

import torch

# SAPO temperatures used by the Qwen writeup: positive advantages decay a
# little slower than negative ones. At a ratio of 1 the gate equals 2/tau,
# so the step is larger than the clipped surrogate at the same learning rate.
SAPO_TAU_POS = 1.0
SAPO_TAU_NEG = 1.05

# DAPO raises the upper clip and leaves the lower clip at the usual 0.2.
DAPO_EPS_LOW = 0.2
DAPO_EPS_HIGH = 0.28


def _ratio(actor_logp: torch.Tensor, behavior_logp: torch.Tensor) -> torch.Tensor:
    return torch.exp((actor_logp - behavior_logp).clamp(-20.0, 20.0))


def clip_loss(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    advantage: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric PPO clip. The ratio is 1 when both copies share weights."""
    ratio = _ratio(actor_logp, behavior_logp)
    clipped = ratio.clamp(1.0 - eps, 1.0 + eps)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    return -surrogate.mean(), ratio


def cispo_loss(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    advantage: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clip the importance weight and stop its gradient.

    The update still flows through log π, including tokens the symmetric clip
    would have dropped.
    """
    ratio = _ratio(actor_logp, behavior_logp)
    weight = ratio.clamp(1.0 - eps, 1.0 + eps).detach()
    return -(weight * advantage * actor_logp).mean(), ratio


def sapo_loss(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    advantage: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft gate instead of a hard clip. eps is unused; temperatures are fixed."""
    del eps
    ratio = _ratio(actor_logp, behavior_logp)
    tau = torch.where(advantage > 0, SAPO_TAU_POS, SAPO_TAU_NEG)
    gate = torch.sigmoid(tau * (ratio - 1.0)) * (4.0 / tau)
    return -(gate * advantage).mean(), ratio


def dapo_loss(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    advantage: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DAPO's asymmetric clip only. eps is the lower side; the upper side is 0.28.

    Dynamic sampling and overlong shaping are not part of this loss. Both need
    a long answer, and this task has one token.
    """
    del eps
    ratio = _ratio(actor_logp, behavior_logp)
    clipped = ratio.clamp(1.0 - DAPO_EPS_LOW, 1.0 + DAPO_EPS_HIGH)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    return -surrogate.mean(), ratio


def group_snis(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    reward: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Self-normalized reward of one group, and the probability ratio.

    Ĵ = (ρ · r) / (ρ · 1), with ρ = π / μ. On a fixed group this is the actor's
    reward reweighted onto the samples the stale policy actually drew. Its
    derivative in log π is Σ ω (r − Ĵ) ∇ log π, where ω = ρ / (ρ · 1). Adding
    a constant to every reward adds the same constant to Ĵ and leaves the
    derivative unchanged.
    """
    log_ratio = (actor_logp - behavior_logp).clamp(-20.0, 20.0)
    # Subtract the group max so a large ratio does not overflow the weight.
    rho = torch.exp(log_ratio - log_ratio.amax(dim=-1, keepdim=True))
    weight = rho / rho.sum(dim=-1, keepdim=True)
    estimate = (weight * reward).sum(dim=-1, keepdim=True)
    return estimate, log_ratio.exp()


def snis_objective(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    reward: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch mean of Ĵ / σ, minus half the mean squared log-ratio.

    σ is the stopped standard deviation of r − Ĵ, so the reward term is a
    positive multiple of ∇Ĵ on each usable group. The penalty's derivative in
    a log-ratio is that log-ratio, and it is zero when the ratio is 1, so the
    on-policy gradient stays equal to GRPO. Off policy it pulls each sampled
    ratio toward 1 with the same mean normalization as the clipped surrogate.
    """
    estimate, ratio = group_snis(actor_logp, behavior_logp, reward)
    std = (reward - estimate).detach().pow(2).mean(dim=-1, keepdim=True).sqrt()
    usable = std >= 1e-6
    reward_term = torch.where(usable, estimate / std.clamp_min(1e-6), torch.zeros_like(estimate))
    log_ratio = (actor_logp - behavior_logp).clamp(-20.0, 20.0)
    penalty = 0.5 * log_ratio.pow(2).mean()
    return reward_term.mean() - penalty, ratio


def snis_loss(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    reward: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Descend the negation of the self-normalized group reward.

    eps is unused. The baseline is Ĵ, not a separately clipped advantage, so
    the weight and the baseline are the same measure.
    """
    del eps
    objective, ratio = snis_objective(actor_logp, behavior_logp, reward)
    return -objective, ratio


def loo_coefficients(rho: torch.Tensor) -> torch.Tensor:
    """c_i = (1 + ρ_i − mean of the other ratios) / G.

    These sum to 1 on every group of size G ≥ 2, as an identity in ρ, not
    only in expectation. T = Σ c_i r_i therefore moves by c when every reward
    moves by c, and that constant does not enter ∂T/∂ log π.
    """
    group = rho.shape[-1]
    if group < 2:
        raise ValueError("leave-one-out needs a group of at least 2")
    others = (rho.sum(dim=-1, keepdim=True) - rho) / (group - 1)
    return (1 + rho - others) / group


def loo_estimate(rho: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:
    """Unbiased group estimate of J(π) = E_π[r].

    T = Σ c_i r_i, with the coefficients above and ρ_i = π(a_i) / μ(a_i).
    For G ≥ 2 i.i.d. draws from μ the expectation of T is J(π), at whatever
    μ produced the group. Self-normalized Ĵ estimates the same J and is biased
    at finite G.
    """
    return (loo_coefficients(rho) * reward).sum(dim=-1, keepdim=True)


def rloo_loss(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    reward: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Off-policy leave-one-out. This is RLOO with an importance weight.

    eps is unused; the ratio is not clipped. The scalar is the batch mean of
    T, so the update ascends an unbiased estimate of E_π[r]. With
    u_k = log π(a_k) and b_{−k} the mean of the other rewards,

        ∂T/∂u_k = ρ_k (r_k − b_{−k}) / G.

    At ρ = 1 that is this repo's RLOO advantage divided by G, and the gradient
    matches −mean(ρ A) for A_i = r_i − mean of the others exactly, including
    the G/(G−1) already inside that advantage.
    """
    del eps
    rho = _ratio(actor_logp, behavior_logp)
    return -loo_estimate(rho, reward).mean(), rho


def gspo_loss(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    advantage: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequence-level ratio. One token makes it the same number as clip_loss."""
    return clip_loss(actor_logp, behavior_logp, advantage, eps)


LOSSES = {
    "clip": clip_loss,
    "cispo": cispo_loss,
    "sapo": sapo_loss,
    "dapo": dapo_loss,
    "gspo": gspo_loss,
    "snis": snis_loss,
    "rloo": rloo_loss,
}
