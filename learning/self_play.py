"""Learning from complete games between versions of the tracked bot.

The actor and critic are separate towers with separate optimizers. The actor learns
only from real choices, by clipped policy gradients, and keeps studying a few of the
teacher's lessons. The critic predicts whether the seat to move goes on to win.

This is not learning.ppo and shares no checkpoint schema with it. Games may come from
the version just before the current one: old probabilities are always those of the
version that played, checked against its kept weights before anything is learned.
"""

from copy import deepcopy
from dataclasses import dataclass
from math import cos, pi

import numpy as np
import torch

from learning.ppo import PPOConfig, ppo_loss
from rl.returns import compute_targets

CRITIC = ("critic.", "value_head.")


@dataclass(frozen=True)
class LearnerConfig:
    actor_rate: float = 1e-4
    critic_rate: float = 3e-4
    final_rate: float = 0.1  # Both rates end at this share, along a cosine.
    epochs: int = 3
    critic_epochs: int = 2
    batch_size: int = 1024
    clip_ratio: float = 0.15
    target_kl: float = 0.02
    entropy: float = 0.01
    gae_lambda: float = 0.97
    clip_norm: float = 0.5
    lesson_weight: float = 0.1
    lesson_batch: int = 256


def actor_state(model):
    """Weights that choose moves; everything the critic owns is left out."""
    return {k: v for k, v in model.state_dict().items() if not k.startswith(CRITIC)}


def copy_actor_to_critic(model):
    """Start the critic from the actor's understanding of the board."""
    model.critic.load_state_dict(model.actor.state_dict())


def flat_columns(batch):
    """One rollout in the lesson layout: discards become full-width columns."""
    hands = np.zeros((len(batch), 5), dtype=np.int64)
    counts = np.zeros((len(batch), 5), dtype=np.int64)
    hands[batch.discards.rows] = batch.discards.hands
    counts[batch.discards.rows] = batch.discards.counts
    return (
        batch.observations,
        batch.masks,
        batch.actions.astype(np.int64),
        batch.phases.astype(np.int64),
        hands,
        counts,
    )


def evaluate(model, data, rows, *, entropy=True):
    """Log probabilities and entropies of recorded choices, without the critic."""
    observations, masks, actions, _, hands, counts = (c[rows] for c in data)
    discards = np.flatnonzero(actions == -1)
    arrays = (observations, masks, actions, discards, hands[discards], counts[discards])
    device = next(model.parameters()).device
    return model.evaluate_actions(
        *(torch.from_numpy(array).to(device) for array in arrays),
        compute_entropy=entropy,
        compute_values=False,
    )


class Learner:
    def __init__(self, model, config=LearnerConfig(), *, seed=0):
        self.model, self.config = model.eval(), config
        named = list(model.named_parameters())
        self.actor = [p for k, p in named if not k.startswith(CRITIC)]
        self.critic = [p for k, p in named if k.startswith(CRITIC)]
        fused = dict(eps=1e-5, fused=True)
        self.actor_optimizer = torch.optim.Adam(self.actor, config.actor_rate, **fused)
        self.critic_optimizer = torch.optim.Adam(
            self.critic, config.critic_rate, **fused
        )
        self.loss_config = PPOConfig(
            clip_ratio=config.clip_ratio,
            value_clip=None,
            value_coefficient=0.0,
            entropy_coefficient=config.entropy,
        )
        self.rng = np.random.default_rng(seed)
        self.updates = 0
        # Current and previous actors by version; games in flight use one of these.
        self.players = {0: deepcopy(actor_state(model))}

    @property
    def device(self):
        return self.actor[0].device

    def values(self, observations):
        result = np.empty(len(observations), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(result), 4096):
                part = torch.from_numpy(np.array(observations[i : i + 4096]))
                result[i : i + 4096] = (
                    self.model.value_forward(part.to(self.device)).cpu().numpy()
                )
        return result

    def fit_values(self, observations, targets, *, epochs=1, rate=None):
        """Squared error against outcomes or later estimates; the actor is untouched."""
        if rate is not None:
            self.critic_optimizer.param_groups[0]["lr"] = rate
        total = torch.zeros((), device=self.device)
        steps, size = 0, self.config.batch_size
        for _ in range(epochs):
            order = self.rng.permutation(len(targets))
            for i in range(0, max(1, len(order) - size + 1), size):
                rows = order[i : i + size]
                x = torch.from_numpy(observations[rows]).to(self.device)
                y = torch.from_numpy(targets[rows]).to(self.device)
                loss = (self.model.value_forward(x) - y).square().mean()
                self._step(self.critic_optimizer, self.critic, loss)
                total += loss.detach()
                steps += 1
        return float(total) / steps

    def _step(self, optimizer, parameters, loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            parameters, self.config.clip_norm, error_if_nonfinite=True
        )
        optimizer.step()

    def _targets(self, batch):
        """Same-seat advantages. Forced moves stay in the chain of values."""
        bootstrap = None
        if batch.truncated.any():
            bootstrap = np.full(batch.last_rows.shape, np.nan, dtype=np.float32)
            games, seats = np.nonzero(batch.last_rows >= 0)
            bootstrap[games, seats] = self.values(
                batch.final_observations[games, seats]
            )
        return compute_targets(
            batch,
            values=self.values(batch.observations),
            bootstrap_values=bootstrap,
            gae_lambda=self.config.gae_lambda,
        )

    def _check_player(self, version, data, logs, rows):
        """The stored probabilities must be those of the version that played."""
        if version not in self.players:
            raise ValueError("games come from an unknown version")
        player = deepcopy(self.model)
        player.load_state_dict(self.players[version], strict=False)
        rows = self.rng.choice(rows, min(len(rows), 1024), replace=False)
        with torch.inference_mode():
            found = evaluate(player, data, np.sort(rows), entropy=False).log_probs
        if not np.allclose(found.cpu().numpy(), logs[np.sort(rows)], atol=2e-3):
            raise ValueError("recorded probabilities do not match the playing version")

    def update(self, tables, version, progress, lessons=None):
        """Learn from [(kind, batch)] played by one version; returns statistics."""
        config, shape = self.config, (1 + cos(pi * progress)) / 2
        share = config.final_rate + (1 - config.final_rate) * shape
        self.actor_optimizer.param_groups[0]["lr"] = config.actor_rate * share
        self.critic_optimizer.param_groups[0]["lr"] = config.critic_rate * share
        parts = [flat_columns(batch) for _, batch in tables]
        data = tuple(np.concatenate(column) for column in zip(*parts))
        logs = np.concatenate([batch.log_probs for _, batch in tables])
        targets = [self._targets(batch) for _, batch in tables]
        advantages = np.concatenate([t.advantages for t in targets])
        returns = np.concatenate([t.value_targets for t in targets])
        kinds = np.concatenate([[kind] * len(batch) for kind, batch in tables])
        choices = np.flatnonzero(data[1].sum(1) != 1)  # Discards have an empty mask.
        self._check_player(version, data, logs, choices)
        # Observations do not say who the opponents are, so center each kind of table.
        for kind in np.unique(kinds[choices]):
            rows = choices[kinds[choices] == kind]
            advantages[rows] -= advantages[rows].mean()
        spread = float(advantages[choices].std())
        advantages = (advantages / max(spread, 1e-8)).astype(np.float32)

        sums, steps, stopped = torch.zeros(4, device=self.device), 0, False
        for _ in range(config.epochs):
            order = self.rng.permutation(choices)
            size = config.batch_size
            for i in range(0, max(1, len(order) - size + 1), size):
                rows = order[i : i + size]
                found = evaluate(self.model, data, rows)
                zeros = torch.zeros(len(rows), device=self.device)
                loss = ppo_loss(
                    found,
                    torch.from_numpy(logs[rows]).to(self.device),
                    zeros,
                    torch.from_numpy(advantages[rows]).to(self.device),
                    zeros,
                    self.loss_config,
                )
                if float(loss.approximate_kl) > config.target_kl:
                    stopped = True
                    break
                total = loss.total
                lesson = zeros[0]
                if lessons is not None and config.lesson_weight:
                    picked = self.rng.integers(
                        len(lessons[2]), size=config.lesson_batch
                    )
                    lesson = -evaluate(
                        self.model, lessons, picked, entropy=False
                    ).log_probs.mean()
                    total = total + config.lesson_weight * lesson
                self._step(self.actor_optimizer, self.actor, total)
                sums += torch.stack(
                    (loss.approximate_kl, loss.clip_fraction, loss.entropy, lesson)
                ).detach()
                steps += 1
            if stopped:
                break
        value_loss = self.fit_values(data[0], returns, epochs=config.critic_epochs)
        self.updates += 1
        self.players = {
            self.updates - 1: self.players[self.updates - 1],
            self.updates: deepcopy(actor_state(self.model)),
        }
        kl, clipped, entropy, lesson = (sums / max(steps, 1)).tolist()
        return dict(
            rows=len(logs),
            choices=len(choices),
            steps=steps,
            stopped=stopped,
            kl=round(kl, 5),
            clipped=round(clipped, 4),
            entropy=round(entropy, 4),
            lesson_loss=round(lesson, 4),
            advantage_spread=round(spread, 4),
            value_loss=round(value_loss, 5),
        )

    def state_dict(self):
        return dict(
            model=self.model.state_dict(),
            actor_optimizer=self.actor_optimizer.state_dict(),
            critic_optimizer=self.critic_optimizer.state_dict(),
            updates=self.updates,
            players=self.players,
            rng=repr(self.rng.bit_generator.state),
        )

    def load_state_dict(self, state):
        from ast import literal_eval

        self.model.load_state_dict(state["model"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.updates, self.players = state["updates"], state["players"]
        self.rng.bit_generator.state = literal_eval(state["rng"])
