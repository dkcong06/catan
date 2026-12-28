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


def save(model, path):
    """Weights and shape only; there is no optimizer or PPO history to resume."""
    torch.save(
        dict(
            tracked_schema=model.schema,
            hidden_size=model.hidden_size,
            node_width=model.node_width,
            seed=model.seed,
            model=model.state_dict(),
        ),
        path,
    )


def load_player(path):
    """Any saved policy with the environment factory its observations need."""
    data = torch.load(path, weights_only=True, map_location="cpu")
    if "tracked_schema" not in data:
        return PPOUpdater.load(path).model, None
    model = TrackedActorCritic(
        data["hidden_size"], seed=data["seed"], node_width=data["node_width"]
    )
    if tuple(data["tracked_schema"]) != model.schema:
        raise ValueError("unsupported tracked model")
    fixed = {name: getattr(model, name).clone() for name in model.fixed_buffers}
    model.load_state_dict(data["model"])
    if any(not torch.equal(getattr(model, k), v) for k, v in fixed.items()):
        raise ValueError("saved board relations do not match this version")
    return model.eval(), TrackedEnvFactory()
