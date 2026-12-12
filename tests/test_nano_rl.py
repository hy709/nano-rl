"""Locks the three advantages and the meaning of rollout lag."""

from __future__ import annotations

import torch

import math

from nano_rl.advantage import drgrpo, grpo, rloo
from nano_rl.loop import clipped_surrogate, run, stale_index
from nano_rl.loss import cispo_loss, dapo_loss, group_snis, gspo_loss, sapo_loss, snis_loss, snis_objective
from nano_rl.task import Addition


def test_advantages_on_a_single_success():
    rewards = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    assert torch.allclose(drgrpo(rewards), torch.tensor([[0.75, -0.25, -0.25, -0.25]]))
    assert torch.allclose(rloo(rewards), torch.tensor([[1.0, -1.0 / 3, -1.0 / 3, -1.0 / 3]]))
    std = torch.tensor([[0.75, 0.25, 0.25, 0.25]]).pow(2).mean().sqrt()
    expected = torch.tensor([[0.75, -0.25, -0.25, -0.25]]) / std
    assert torch.allclose(grpo(rewards), expected)


def test_tied_group_has_zero_advantage():
    rewards = torch.ones(2, 4)
    for fn in (grpo, rloo, drgrpo):
        assert torch.count_nonzero(fn(rewards)) == 0


def test_stale_index_walks_back_from_the_newest_actor():
    assert [stale_index(n, 0) for n in range(1, 7)] == [0, 1, 2, 3, 4, 5]
    assert [stale_index(n, 4) for n in range(1, 7)] == [0, 0, 0, 0, 0, 1]


def test_lag_zero_ratio_is_one_and_versions_match_the_index():
    result = run("grpo", 0, steps=3, seed=0, batch=4, group=4, d_model=32, n_layer=1)
    assert result["loaded_version"] == [0, 1, 2]
    assert result["clip_frac"][0] == 0.0


def test_lag_four_stays_on_the_initialization():
    result = run("rloo", 4, steps=5, seed=1, batch=4, group=4, d_model=32, n_layer=1)
    assert result["loaded_version"] == [0, 0, 0, 0, 0]


def test_reward_is_exact_match():
    task = Addition()
    answers = torch.tensor([3, 4])
    samples = torch.tensor([[3, 0], [9, 4]])
    assert torch.equal(task.reward(answers, samples), torch.tensor([[1.0, 0.0], [0.0, 1.0]]))


def test_same_weights_make_the_ratio_one():
    logp = torch.tensor([-0.2, -1.5])
    advantage = torch.tensor([1.0, -1.0])
    loss, ratio = clipped_surrogate(logp, logp, advantage, eps=0.2)
    assert torch.allclose(ratio, torch.ones_like(ratio))
    assert loss.ndim == 0


def test_one_token_gspo_matches_the_symmetric_clip():
    actor_logp = torch.tensor([-0.2, -1.0])
    behavior_logp = torch.tensor([-0.4, -0.5])
    advantage = torch.tensor([1.0, -0.5])
    clip, clip_ratio = clipped_surrogate(actor_logp, behavior_logp, advantage, eps=0.2)
    gspo, gspo_ratio = gspo_loss(actor_logp, behavior_logp, advantage, eps=0.2)
    assert torch.allclose(clip, gspo)
    assert torch.allclose(clip_ratio, gspo_ratio)


def test_cispo_keeps_a_gradient_where_the_clip_drops_it():
    behavior = torch.tensor([-2.0])
    advantage = torch.tensor([1.0])
    cispo_logp = torch.tensor([0.5], requires_grad=True)
    cispo, _ = cispo_loss(cispo_logp, behavior, advantage, eps=0.2)
    cispo.backward()
    assert cispo_logp.grad is not None and float(cispo_logp.grad) != 0.0

    clip_logp = torch.tensor([0.5], requires_grad=True)
    clipped, _ = clipped_surrogate(clip_logp, behavior, advantage, eps=0.2)
    clipped.backward()
    assert clip_logp.grad is None or float(clip_logp.grad) == 0.0


def test_sapo_gate_at_ratio_one_is_two_over_tau():
    logp = torch.tensor([0.0])
    loss, ratio = sapo_loss(logp, logp, torch.tensor([1.0]), eps=0.2)
    assert torch.allclose(ratio, torch.ones_like(ratio))
    assert torch.allclose(loss, torch.tensor(-2.0))


def test_snis_gradient_is_unchanged_by_a_constant_reward_shift():
    actor = torch.tensor([[0.2, -0.4, 0.1]], requires_grad=True)
    behavior = torch.tensor([[0.0, -1.0, 0.3]])
    reward = torch.tensor([[0.0, 1.0, 0.0]])
    loss, _ = snis_loss(actor, behavior, reward, eps=0.2)
    shifted, _ = snis_loss(actor, behavior, reward + 4.0, eps=0.2)
    grad = torch.autograd.grad(loss, actor, retain_graph=True)[0]
    shifted_grad = torch.autograd.grad(shifted, actor)[0]
    assert torch.allclose(grad, shifted_grad)


def test_tied_rewards_only_pull_ratios_toward_one():
    reward = torch.zeros(1, 4)
    behavior = torch.zeros_like(reward)
    actor = torch.tensor([[0.5, -0.25, 0.0, 1.0]], requires_grad=True)
    objective, _ = snis_objective(actor, behavior, reward)
    grad = torch.autograd.grad(objective, actor)[0]
    assert torch.allclose(grad, -(actor - behavior) / actor.numel())


def test_snis_matches_grpo_when_the_ratio_is_one():
    reward = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    logp = torch.zeros_like(reward)
    actor = logp.clone().requires_grad_(True)
    other = logp.clone().requires_grad_(True)
    locked, _ = snis_loss(actor, torch.zeros_like(reward), reward, eps=0.2)
    clipped, _ = clipped_surrogate(other, torch.zeros_like(reward), grpo(reward), eps=0.2)
    locked_grad = torch.autograd.grad(locked, actor)[0]
    clipped_grad = torch.autograd.grad(clipped, other)[0]
    assert torch.allclose(locked_grad, clipped_grad, atol=1e-6)


def test_clip_step_decreases_snis_on_the_split_group():
    """r = (0, 0.25, 1), ρ = (1, 8, 0.1). The clip is not an ascent of Ĵ."""
    reward = torch.tensor([[0.0, 0.25, 1.0]])
    actor = torch.tensor([[1.0, 8.0, 0.1]]).log().requires_grad_(True)
    behavior = torch.zeros_like(reward)
    clipped, _ = clipped_surrogate(actor, behavior, grpo(reward), eps=0.2)
    step = -torch.autograd.grad(clipped, actor, retain_graph=True)[0]
    estimate, _ = group_snis(actor, behavior, reward)
    reward_grad = torch.autograd.grad(estimate.sum(), actor)[0]
    assert float((reward_grad * step).sum()) < 0
    before = float(estimate.detach())
    after, _ = group_snis((actor.detach() + 1e-3 * step).detach(), behavior, reward)
    assert float(after) < before


def test_clip_can_decrease_the_penalized_objective():
    """A stale group where the symmetric clip is not an ascent of M."""
    reward = torch.tensor([[0.5666, 0.2269, 0.6664]])
    actor = torch.tensor([[0.0988, -1.5723, 0.4734]], requires_grad=True)
    behavior = torch.zeros_like(reward)
    clipped, _ = clipped_surrogate(actor, behavior, grpo(reward), eps=0.2)
    step = -torch.autograd.grad(clipped, actor, retain_graph=True)[0]
    objective, _ = snis_objective(actor, behavior, reward)
    objective_grad = torch.autograd.grad(objective, actor)[0]
    assert float((objective_grad * step).sum()) < 0


def test_snis_step_increases_the_same_group_reward():
    reward = torch.tensor([[0.0, 0.25, 1.0]])
    actor = torch.tensor([[1.0, 8.0, 0.1]]).log().requires_grad_(True)
    behavior = torch.zeros_like(reward)
    estimate, _ = group_snis(actor, behavior, reward)
    step = torch.autograd.grad(estimate.sum(), actor)[0]
    assert float(step.pow(2).sum()) > 0
    before = float(estimate.detach())
    after, _ = group_snis(actor.detach() + 1e-3 * step, behavior, reward)
    assert float(after) > before


def test_snis_training_alignment_stays_nonnegative():
    result = run("snis", 1, steps=3, seed=0, batch=4, group=4, d_model=32, n_layer=1, loss="snis")
    assert result["method"] == "snis"
    assert all(value >= -1e-6 for value in result["j_align"])


def test_dapo_upper_clip_is_wider_than_the_symmetric_clip():
    actor_logp = torch.tensor([math.log(1.25)])
    behavior_logp = torch.tensor([0.0])
    advantage = torch.tensor([1.0])
    symmetric, _ = clipped_surrogate(actor_logp, behavior_logp, advantage, eps=0.2)
    wider, _ = dapo_loss(actor_logp, behavior_logp, advantage, eps=0.2)
    assert torch.allclose(symmetric, torch.tensor(-1.2))
    assert torch.allclose(wider, torch.tensor(-1.25))
