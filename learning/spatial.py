"""Opt-in independent actor/critic towers and shared spatial action scorers.

All variants consume observation2 and return the existing 254 action scores.
Heads share weights across candidate locations; legality still defines one
global softmax, not a hierarchical action-type distribution.
"""

from math import sqrt

import torch
from torch import nn

from catan.board import GEOMETRY
from catan.state import _integer
from learning.model import ActorCritic, NetworkOutput
from rl.actions import ACTION_DIM, ACTION_SCHEMA_VERSION
from rl.encoding import FEATURE_SHAPES, FEATURE_SLICES, OBS_DIM, SCHEMA_VERSION

SPATIAL_MODEL_SCHEMA = 5
ARCHITECTURES = (
    "dense_flat",
    "dense_heads",
    "graph_flat",
    "graph_heads",
    "graph_sum_heads",
)
NODE_WIDTH = 24
MESSAGE_ROUNDS = 6
BOARD_DIM = 1395


def _linear(inputs, outputs, *, bias=True):
    return nn.Linear(inputs, outputs, bias=bias, dtype=torch.float32, device="cpu")


def _mlp(inputs, hidden):
    return nn.Sequential(
        _linear(inputs, hidden), nn.ReLU(), _linear(hidden, hidden), nn.ReLU()
    )


def _incidence(neighbors, columns, *, total=False):
    """Average neighbors, or add them when total=True."""
    result = torch.zeros((len(neighbors), columns), dtype=torch.float32, device="cpu")
    for row, ids in enumerate(neighbors):
        result[row, list(ids)] = 1 if total else 1 / len(ids)
    return result


def _input_scale(observation_dim=OBS_DIM):
    """Bring small public counts and tile probabilities near unit range.

    Observation schema2 stores one card as 1/19 and a six/eight as 5/36, far below
    its zero/one flags. Fixed per-feature factors preserve all information.
    """
    scale = torch.ones(observation_dim, dtype=torch.float32, device="cpu")
    scale[FEATURE_SLICES["tiles"]].reshape(FEATURE_SHAPES["tiles"])[:, 6] = 36 / 5
    scale[FEATURE_SLICES["my_hand"]] = 19 / 4
    scale[FEATURE_SLICES["opponent_hand_sizes"]] = 95 / 10
    players = scale[FEATURE_SLICES["players"]].reshape(FEATURE_SHAPES["players"])
    players[:, 5] = 47 / 5  # Pending discards.
    players[:, 6] = 25 / 5  # Held development cards.
    players[:, 7] = 14 / 3  # Played knights.
    cards = torch.tensor([14 / 3, 5 / 3, 1, 1, 1], dtype=torch.float32, device="cpu")
    scale[FEATURE_SLICES["my_development"]] = cards
    scale[FEATURE_SLICES["my_development_new"]] = cards
    return scale


def _raw(observations):
    n = len(observations)
    return (
        observations[:, :171].reshape(n, 19, 9),
        observations[:, 171:1035].reshape(n, 54, 16),
        observations[:, 1035:BOARD_DIM].reshape(n, 72, 5),
    )


def _aggregate(relation, values):
    return relation @ values


class _LocalFeatures(nn.Module):
    """Shared one-hop projections; no vertex/edge ID is a learned feature."""

    def __init__(self, width=NODE_WIDTH):
        super().__init__()
        self.tiles = _linear(25, width)
        self.vertices = _linear(30, width)
        self.edges = _linear(30, width)

    def forward(self, observations, relations):
        tv, vt, ve, ev, et = relations
        t, v, e = _raw(observations)
        return (
            self.tiles(torch.cat((t, _aggregate(tv, v)), 2)).relu(),
            self.vertices(
                torch.cat((v, _aggregate(vt, t), _aggregate(ve, e)), 2)
            ).relu(),
            self.edges(torch.cat((e, _aggregate(ev, v), _aggregate(et, t)), 2)).relu(),
        )


class _Message(nn.Module):
    def __init__(self, width=NODE_WIDTH):
        super().__init__()
        self.tiles = _linear(2 * width, width)
        self.vertices = _linear(3 * width, width)
        self.edges = _linear(2 * width, width)

    def forward(self, nodes, relations):
        t, v, e = nodes
        tv, vt, ve, ev, _ = relations
        return (
            0.5 * (t + self.tiles(torch.cat((t, _aggregate(tv, v)), 2)).relu()),
            0.5
            * (
                v
                + self.vertices(
                    torch.cat((v, _aggregate(vt, t), _aggregate(ve, e)), 2)
                ).relu()
            ),
            0.5 * (e + self.edges(torch.cat((e, _aggregate(ev, v)), 2)).relu()),
        )


class _GraphTower(nn.Module):
    def __init__(self, hidden, *, ordered, width=NODE_WIDTH, observation_dim=OBS_DIM):
        super().__init__()
        self.local = _LocalFeatures(width)
        self.rounds = nn.ModuleList(_Message(width) for _ in range(MESSAGE_ROUNDS))
        self.ordered = ordered
        size = (145 if ordered else 6) * width + observation_dim - BOARD_DIM
        self.readout = _mlp(size, hidden)

    def forward(self, observations, relations):
        nodes = self.local(observations, relations)
        for layer in self.rounds:
            nodes = layer(nodes, relations)
        if self.ordered:
            board = [x.flatten(1) for x in nodes]
        else:
            board = [value for x in nodes for value in (x.mean(1), x.amax(1))]
        hidden = self.readout(torch.cat((*board, observations[:, BOARD_DIM:]), 1))
        return hidden, nodes


class _LocationHead(nn.Module):
    """Factor the first layer to avoid copying global context at every location."""

    def __init__(self, hidden, width=NODE_WIDTH):
        super().__init__()
        inner = 32 * width // NODE_WIDTH
        self.context = _linear(hidden, inner, bias=False)
        self.location = _linear(width, inner)
        self.score = _linear(inner, 1)

    def forward(self, hidden, locations):
        features = self.location(locations) + self.context(hidden)[:, None, :]
        return self.score(features.relu()).squeeze(-1)


class SpatialActorCritic(ActorCritic):
    """Schema5: independent learned towers; fixed geometry alone is shared.

    graph_sum_heads adds tile/edge messages at each vertex and rescales inputs.
    graph_heads averages them, which hides how many tiles a vertex touches; it
    remains unchanged for existing checkpoints and controls.
    """

    fixed_buffers = ("resource_codes", "count_choices", "tv", "vt", "ve", "ev", "et")

    def __init__(
        self,
        hidden_size=128,
        *,
        seed=0,
        architecture="graph_heads",
        node_width=NODE_WIDTH,
    ):
        nn.Module.__init__(self)
        inputs = self.observation_dim
        hidden_size, seed = _integer(hidden_size, "hidden_size"), _integer(seed, "seed")
        if hidden_size < 1 or architecture not in ARCHITECTURES:
            raise ValueError("positive width and known spatial architecture required")
        self.hidden_size, self.seed, self.architecture = hidden_size, seed, architecture
        self.node_width = _integer(node_width, "node_width")
        self.schema = (SPATIAL_MODEL_SCHEMA, SCHEMA_VERSION, ACTION_SCHEMA_VERSION)
        graph, heads = architecture.startswith("graph"), architecture.endswith("heads")
        self.graph, self.heads = graph, heads
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if graph:
                size = dict(width=self.node_width, observation_dim=inputs)
                self.actor = _GraphTower(hidden_size, ordered=not heads, **size)
                self.critic = _GraphTower(hidden_size, ordered=not heads, **size)
            else:
                self.actor = _mlp(inputs, hidden_size)
                self.critic = _mlp(inputs, hidden_size)
                if heads:
                    self.local = _LocalFeatures(self.node_width)
            self.value_head = _linear(hidden_size, 1)
            if heads:
                self.roads = _LocationHead(hidden_size, self.node_width)
                self.settlements = _LocationHead(hidden_size, self.node_width)
                self.cities = _LocationHead(hidden_size, self.node_width)
                self.robber = _LocationHead(hidden_size, self.node_width)
                self.global_heads = nn.ModuleList(
                    _linear(hidden_size, size) for size in (20, 2, 4, 3, 5, 21)
                )
            else:
                self.flat_head = _linear(hidden_size, ACTION_DIM)
            self.discard = _linear(hidden_size + 10, 20)
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.orthogonal_(module.weight, sqrt(2))
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
            small = (
                (
                    [
                        head.score
                        for head in (
                            self.roads,
                            self.settlements,
                            self.cities,
                            self.robber,
                        )
                    ]
                    + list(self.global_heads)
                )
                if heads
                else [self.flat_head]
            )
            for module in (*small, self.discard):
                nn.init.orthogonal_(module.weight, 0.01)
            nn.init.orthogonal_(self.value_head.weight, 1)
        self.register_buffer(
            "resource_codes", torch.eye(5, dtype=torch.float32, device="cpu")
        )
        self.register_buffer("count_choices", torch.arange(20, device="cpu"))
        if graph or heads:
            self.register_buffer("tv", _incidence(GEOMETRY.tile_vertices, 54))
            total = architecture == "graph_sum_heads"
            self.register_buffer(
                "vt", _incidence(GEOMETRY.vertex_tiles, 19, total=total)
            )
            self.register_buffer(
                "ve", _incidence(GEOMETRY.vertex_edges, 72, total=total)
            )
            self.register_buffer("ev", _incidence(GEOMETRY.edge_vertices, 54))
            self.register_buffer("et", self.ev @ self.vt)
        self.scaled = architecture == "graph_sum_heads"
        if self.scaled:
            self.register_buffer("input_scale", _input_scale(inputs))
            self.fixed_buffers = (*type(self).fixed_buffers, "input_scale")

    def _relations(self):
        return self.tv, self.vt, self.ve, self.ev, self.et

    def _validate(self, observations):
        if (
            observations.ndim != 2
            or observations.shape[1] != self.observation_dim
            or observations.dtype != torch.float32
        ):
            raise ValueError(
                f"spatial model requires float32 observations (N,{self.observation_dim})"
            )
        return observations * self.input_scale if self.scaled else observations

    def policy_forward(self, observations):
        observations = self._validate(observations)
        if self.graph:
            hidden, nodes = self.actor(observations, self._relations())
        else:
            hidden = self.actor(observations)
            nodes = self.local(observations, self._relations()) if self.heads else None
        if self.heads:
            tiles, vertices, edges = nodes
            logits = torch.cat(
                (
                    self.roads(hidden, edges),
                    self.settlements(hidden, vertices),
                    self.cities(hidden, vertices),
                    self.robber(hidden, tiles),
                    *(head(hidden) for head in self.global_heads),
                ),
                1,
            )
        else:
            logits = self.flat_head(hidden)
        return NetworkOutput(logits, hidden.new_zeros(len(hidden)), hidden)

    def value_forward(self, observations):
        observations = self._validate(observations)
        hidden = (
            self.critic(observations, self._relations())[0]
            if self.graph
            else self.critic(observations)
        )
        return self.value_head(hidden).flatten()

    def forward(self, observations):
        output = self.policy_forward(observations)
        return NetworkOutput(
            output.logits, self.value_forward(observations), output.hidden
        )
