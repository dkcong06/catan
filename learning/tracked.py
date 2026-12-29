"""A graph policy that also reads what its seat remembers of opponents' hands."""

import torch

from learning.ppo import PPOUpdater
from learning.spatial import SpatialActorCritic
from rl.actions import ACTION_SCHEMA_VERSION
from rl.hand_tracking import (
    TRACKED_OBS_DIM,
    TRACKED_SCHEMA_VERSION,
    TrackedEnvFactory,
)

TRACKED_MODEL_SCHEMA = 6


class TrackedActorCritic(SpatialActorCritic):
    """Schema6: graph_sum_heads with 15 tracked-hand inputs beside the hand counts."""

    observation_dim = TRACKED_OBS_DIM

    def __init__(self, hidden_size=128, *, seed=0, node_width=24):
        super().__init__(
            hidden_size,
            seed=seed,
            architecture="graph_sum_heads",
            node_width=node_width,
        )
        self.schema = (
            TRACKED_MODEL_SCHEMA,
            TRACKED_SCHEMA_VERSION,
            ACTION_SCHEMA_VERSION,
        )


class AdvisedActorCritic(TrackedActorCritic):
    """An unchanged bot whose preferences are corrected by a second network.

    The adviser scores every flat choice from the same observation. weight says how
    much its scores count; at zero the bot plays exactly as before. Discards and the
    win predictor always stay the original bot's.
    """

    def __init__(self, hidden_size=128, *, seed=0, node_width=24):
        super().__init__(hidden_size, seed=seed, node_width=node_width)
        self.adviser = TrackedActorCritic(hidden_size, seed=seed, node_width=node_width)
        del self.adviser.critic, self.adviser.value_head, self.adviser.discard
        self.register_buffer("weight", torch.zeros(()))

    @classmethod
    def around(cls, bot):
        """The bot with an adviser that starts from its own view of the board."""
        model = cls(bot.hidden_size, seed=bot.seed, node_width=bot.node_width)
        model.load_state_dict(bot.state_dict(), strict=False)
        model.adviser.actor.load_state_dict(bot.actor.state_dict())
        return model.eval()

    def policy_forward(self, observations):
        output = super().policy_forward(observations)
        advice = self.adviser.policy_logits(observations)
        return output._replace(logits=output.logits + self.weight * advice)


def save(model, path):
    """Weights and shape only; there is no optimizer or PPO history to resume."""
    advised = {"adviser": True} if isinstance(model, AdvisedActorCritic) else {}
    torch.save(
        dict(
            tracked_schema=model.schema,
            hidden_size=model.hidden_size,
            node_width=model.node_width,
            seed=model.seed,
            model=model.state_dict(),
            **advised,
        ),
        path,
    )


def load_player(path):
    """Any saved policy with the environment factory its observations need."""
    data = torch.load(path, weights_only=True, map_location="cpu")
    if "tracked_schema" not in data:
        return PPOUpdater.load(path).model, None
    kind = AdvisedActorCritic if data.get("adviser") else TrackedActorCritic
    model = kind(data["hidden_size"], seed=data["seed"], node_width=data["node_width"])
    if tuple(data["tracked_schema"]) != model.schema:
        raise ValueError("unsupported tracked model")
    fixed = {name: getattr(model, name).clone() for name in model.fixed_buffers}
    model.load_state_dict(data["model"])
    if any(not torch.equal(getattr(model, k), v) for k, v in fixed.items()):
        raise ValueError("saved board relations do not match this version")
    return model.eval(), TrackedEnvFactory()
