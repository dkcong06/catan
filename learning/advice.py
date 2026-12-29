"""Teach an adviser how much better each choice is than the others at that decision.

Lessons hold the average simulated value of every legal option. Only differences
between options matter, so both the lessons and the adviser's scores are centered at
each decision. The error is squared, so lucky averages cancel over many lessons.
"""

from dataclasses import dataclass
from math import cos, pi

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class AdviceConfig:
    rate: float = 1e-3
    final_rate: float = 0.05
    epochs: int = 10
    batch_size: int = 1024
    weight_decay: float = 1e-2
    clip_norm: float = 1.0
    unit: float = 0.02  # One adviser point is two points of win chance.
    limit: float = 5.0  # Beyond this many units the error grows only linearly.
    seed: int = 1


def centered(values, masks):
    """Differences from the average legal option; zero elsewhere."""
    values = torch.where(masks, values, 0.0)
    mean = values.sum(1, keepdim=True) / masks.sum(1, keepdim=True)
    return torch.where(masks, values - mean, 0.0)


def parameters(model):
    """The adviser's weights; the bot itself never changes."""
    return list(model.adviser.parameters())


def _batch(columns, rows, device):
    return (torch.from_numpy(c[rows]).to(device) for c in columns)


def advice_error(model, observations, masks, values, config):
    scores = centered(model.adviser.policy_logits(observations), masks)
    goals = centered(values, masks) / config.unit
    error = nn.functional.huber_loss(
        scores, goals, delta=config.limit, reduction="none"
    )
    return error.sum(1) / masks.sum(1)


def fit(model, lessons, config=AdviceConfig(), *, watch=None):
    """Train model.adviser on (observations, masks, values); returns the history."""
    device = model.weight.device
    learned = parameters(model)
    optimizer = torch.optim.AdamW(
        learned, config.rate, weight_decay=config.weight_decay, eps=1e-5, fused=True
    )
    rng, count = np.random.default_rng(config.seed), len(lessons[0])
    size = min(config.batch_size, count)
    steps, history = count // size, []
    for epoch in range(config.epochs):
        order, total = rng.permutation(count), torch.zeros((), device=device)
        for i in range(steps):
            progress = (epoch + i / steps) / config.epochs
            shape = (1 + cos(pi * progress)) / 2
            share = config.final_rate + (1 - config.final_rate) * shape
            optimizer.param_groups[0]["lr"] = config.rate * share
            rows = np.sort(order[i * size : (i + 1) * size])
            loss = advice_error(model, *_batch(lessons, rows, device), config).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(learned, config.clip_norm, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()
        record = dict(epoch=epoch + 1, error=round(float(total) / steps, 5))
        if watch:
            record.update(watch(model))
        history.append(record)
    return history


def advise(model, observations):
    """The bot's own scores and the adviser's, for every flat choice."""
    own, advice = [], []
    weight, device = model.weight.clone(), model.weight.device
    with torch.inference_mode():
        model.weight.zero_()
        for i in range(0, len(observations), 2048):
            rows = torch.from_numpy(observations[i : i + 2048]).to(device)
            own.append(model.policy_logits(rows).cpu().numpy())
            advice.append(model.adviser.policy_logits(rows).cpu().numpy())
        model.weight.copy_(weight)
    return np.concatenate(own), np.concatenate(advice)


def gains(own, advice, masks, values, weight):
    """Simulated gain, at each decision, of the advised choice over the bot's own.

    The simulations must not have trained the adviser; otherwise luck looks like skill.
    """
    rows = np.arange(len(masks))
    base = np.where(masks, own, -np.inf).argmax(1)
    pick = np.where(masks, own + weight * advice, -np.inf).argmax(1)
    return values[rows, pick] - values[rows, base], pick != base
