"""Choose opening settlements by judging the finished openings they lead to.

A first settlement's worth depends on what every seat takes afterwards, so a
one-look policy learns little from simulated win rates. The planner instead plays
setup forward for each promising spot, assuming greedy-v1 opponents, and a small
learned judge estimates each finished opening's win rate. No dice are simulated.

The planner reads only the ordinary Decision: everything it needs is public
during setup. The judge learns from scripts.opening_search examples.
"""

import argparse
from dataclasses import dataclass
import json
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random

import numpy as np
import torch

from catan import engine as e
from catan.board import GEOMETRY, Board, PortType, Resource
from catan.state import GameState, Phase, new_game
from learning.policy import NeuralPolicy
from rl.collector import PolicySample
from rl.encoding import FEATURE_SHAPES, FEATURE_SLICES
from scripts.copy_greedy import examine, write_json
from scripts.opening_search import (
    SETUP,
    BoardFacts,
    SearchConfig,
    branch,
    describe,
    finish,
    greedy_action,
    promising,
)

JUDGE_SCHEMA = 1
TEST_SEEDS = 6_400_000_000  # Outside the examples and every earlier range.
_SEARCH = SearchConfig()  # The same eight nominated spots the examples used.


def load_examples(folder):
    """Validated, seed-ordered roles from every part written by opening_search."""
    roles = {}
    for path in sorted(Path(folder).glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            kind, seed, players, seat = record["key"]
            if kind != "example" or seed in roles:
                raise ValueError(f"unexpected or repeated example {record['key']}")
            decisions = record["result"]["decisions"]
            if len(decisions) != 2:
                raise ValueError("an example needs both opening settlements")
            roles[seed] = (seed, players, seat, decisions)
    if not roles:
        raise ValueError("no opening examples found")
    return [roles[seed] for seed in sorted(roles)]


def rebuild(decision):
    """Recover the public setup position from one seat's ordinary observation.

    Opponents' starting cards are not reconstructed; nothing here reads them.
    """
    if decision.phase != Phase.SETUP_SETTLEMENT:
        raise ValueError("the planner only chooses setup settlements")

    def part(name):
        return decision.observation[FEATURE_SLICES[name]].reshape(FEATURE_SHAPES[name])

    tiles, vertices, edges = part("tiles"), part("vertices"), part("edges")
    ways = np.rint(tiles[:, 6] * 36).astype(int)
    numbers = [
        0 if not way else (13 - way if high else way + 1)
        for way, high in zip(ways.tolist(), tiles[:, 7].tolist())
    ]
    ports = tuple(
        PortType(int(vertices[first, 8:14].argmax()))
        for first, _ in GEOMETRY.port_vertices
    )
    resources = tuple(Resource(int(r)) for r in tiles[:, :6].argmax(1))
    board = Board(resources, tuple(numbers), resources.index(Resource.DESERT), ports)
    players = int(part("players")[:, 0].sum())
    state = GameState(board, n_players=players, rng=Random(0))
    seat = state.current_player = decision.player
    for name, source in (("vertex_owner", vertices), ("edge_owner", edges)):
        relative = source[:, :5].argmax(1)
        getattr(state, name)[:] = np.where(
            relative == 4, -1, (relative + seat) % players
        )
    state.vertex_building[:] = state.vertex_owner >= 0
    state.setup_index = int((state.vertex_owner >= 0).sum())
    if state.setup_order[state.setup_index] != seat:
        raise ValueError("observation is not a consistent setup position")
    return state


def _side(state, facts, player):
    """One seat's finished opening: income, variety, ports and room to expand."""
    income, ports, numbers = np.zeros(5), np.zeros(6), set()
    owners = state.vertex_owner.tolist()
    for vertex, owner in enumerate(owners):
        if owner != player:
            continue
        for tile in GEOMETRY.vertex_tiles[vertex]:
            if facts.tiles[tile] > 0:
                income[state.board.resources[tile]] += facts.tiles[tile] * 36
                numbers.add(state.board.numbers[tile])
        port = GEOMETRY.vertex_ports[vertex]
        if port != -1:
            ports[state.board.ports[port]] = 1
    room = 0
    for edge, owner in enumerate(state.edge_owner.tolist()):
        if owner == player:
            for end in GEOMETRY.edge_vertices[edge]:
                for v in (end, *GEOMETRY.vertex_neighbors[end]):
                    if owners[v] == -1 and all(
                        owners[n] == -1 for n in GEOMETRY.vertex_neighbors[v]
                    ):
                        room = max(room, facts.pips[v] * 36)
    wood, _, wheat, brick, ore = income
    summary = (
        income.sum() / 10,
        (income > 0).sum() / 5,
        len(numbers) / 6,
        room / 10,
        min(wood, brick) / 5,
        min(wheat, ore) / 5,
    )
    return np.concatenate((income / 5, income > 0, np.sqrt(income) / 2, ports, summary))


def features(state, facts, seat):
    """A finished opening from one seat's view; opponents enter as mean and best."""
    n = state.n_players
    sides = [_side(state, facts, (seat + i) % n) for i in range(n)]
    others = np.array(sides[1:])
    place = [n == 3, *(seat == i for i in range(4))]
    cards = state.hands[seat] / 2
    return np.concatenate(
        (sides[0], cards, others.mean(0), others.max(0), place)
    ).astype(np.float32)


def settle(state, facts, spot, seat):
    """Place one settlement, then let greedy finish setup up to seat's next choice."""
    state = state.copy()
    e.apply_action_inplace(state, e._SETTLEMENTS[spot])
    while state.phase in SETUP and not (
        state.phase == Phase.SETUP_SETTLEMENT and state.current_player == seat
    ):
        e.apply_action_inplace(state, greedy_action(state, facts))
    return state


def finished(state, facts):
    while state.phase in SETUP:
        e.apply_action_inplace(state, greedy_action(state, facts))
    return state


def plan(state, facts, judge):
    """Best nominated spot, assuming this seat also plans its second settlement."""
    seat, rows, spots = state.current_player, [], []
    for spot in promising(state, facts, _SEARCH):
        after = settle(state, facts, spot, seat)
        endings = (
            [
                settle(after, facts, second, seat)
                for second in promising(after, facts, _SEARCH)
            ]
            if after.phase in SETUP
            else [after]
        )
        for ending in endings:
            rows.append(features(ending, facts, seat))
            spots.append(spot)
    return spots[int(judge(np.array(rows)).argmax())]


@dataclass(frozen=True)
class JudgeConfig:
    hidden: int = 64
    members: int = 8
    epochs: int = 25
    dropout: float = 0.2
    learning_rate: float = 1e-3
    weight_decay: float = 0.05
    batch_size: int = 128


def _network(width, config):
    return torch.nn.Sequential(
        torch.nn.Linear(width, config.hidden),
        torch.nn.ReLU(),
        torch.nn.Dropout(config.dropout),
        torch.nn.Linear(config.hidden, config.hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(config.hidden, 1),
    )


class Judge:
    """Average win-rate estimate of several small networks."""

    def __init__(self, center, scale, networks, config):
        self.center, self.scale, self.config = center, scale, config
        self.networks = [network.eval() for network in networks]

    def __call__(self, rows):
        with torch.inference_mode():
            x = self.normalize(torch.from_numpy(np.asarray(rows, dtype=np.float32)))
            return (
                torch.stack([net(x)[:, 0].sigmoid() for net in self.networks])
                .mean(0)
                .numpy()
            )

    def normalize(self, x):
        return ((x - self.center) / self.scale).clamp(-5, 5)

    @classmethod
    def fit(cls, rows, rates, games, config):
        """Weighted by simulated games; each member has its own seed and order."""
        x, y = torch.from_numpy(rows), torch.from_numpy(rates.astype(np.float32))
        weight = torch.from_numpy((games / games.mean()).astype(np.float32))
        judge = cls(x.mean(0), x.std(0) + 1e-4, [], config)
        x = judge.normalize(x)
        with torch.random.fork_rng(devices=[]):
            for member in range(config.members):
                torch.manual_seed(member)
                network = _network(x.shape[1], config).train()
                optimizer = torch.optim.AdamW(
                    network.parameters(),
                    config.learning_rate,
                    weight_decay=config.weight_decay,
                )
                for _ in range(config.epochs):
                    for ids in torch.randperm(len(x)).split(config.batch_size):
                        loss = torch.nn.functional.binary_cross_entropy_with_logits(
                            network(x[ids])[:, 0], y[ids], weight=weight[ids]
                        )
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                judge.networks.append(network.eval())
        return judge

    def save(self, path):
        torch.save(
            dict(
                schema=JUDGE_SCHEMA,
                config=vars(self.config),
                center=self.center,
                scale=self.scale,
                networks=[network.state_dict() for network in self.networks],
            ),
            path,
        )

    @classmethod
    def load(cls, path):
        data = torch.load(path, weights_only=True)
        if data["schema"] != JUDGE_SCHEMA:
            raise ValueError("unsupported opening judge")
        config = JudgeConfig(**data["config"])
        networks = []
        for state in data["networks"]:
            network = _network(len(data["center"]), config)
            network.load_state_dict(state)
            networks.append(network)
        return cls(data["center"], data["scale"], networks, config)


class PlannerPolicy(NeuralPolicy):
    """An ordinary neural policy whose opening settlements come from the planner."""

    def __init__(self, model, judge, **options):
        super().__init__(model, **options)
        if self.compute_values:
            raise ValueError("planned choices are for evaluation, never PPO data")
        self.judge = judge
        self.tag += ":opening-planner-v1"

    def __call__(self, decisions, rngs):
        samples = list(super().__call__(decisions, rngs))
        for i, decision in enumerate(decisions):
            if decision.phase == Phase.SETUP_SETTLEMENT:
                state = rebuild(decision)
                spot = plan(state, BoardFacts(state.board), self.judge)
                samples[i] = PolicySample(72 + spot, 0.0)
        return tuple(samples)


def _example_rows(role):
    """Features, win rates and game counts for every spot one role simulated."""
    seed, players, seat, decisions = role
    state, left = new_game(seed, players), list(decisions)
    facts, result = BoardFacts(state.board), []
    while left:
        action = greedy_action(state, facts)
        if state.phase == Phase.SETUP_SETTLEMENT and state.current_player == seat:
            decision = left.pop(0)
            if action.vertex != decision["greedy"]:
                raise ValueError("example does not match its rebuilt position")
            rows = []
            for spot, _, _ in decision["wins_and_games"]:
                after = state.copy()
                e.apply_action_inplace(after, e._SETTLEMENTS[spot])
                # The simulations continued greedily, including this seat.
                rows.append(features(finished(after, facts), facts, seat))
            wins, games = np.array(decision["wins_and_games"])[:, 1:].T
            result.append((np.array(rows), wins / games, games))
            action = e._SETTLEMENTS[decision["chosen"]]
        e.apply_action_inplace(state, action)
    return result


def assess(judge, choices):
    """Simulated win rate of the judge's favorite, for unseen boards."""
    result = {}
    for number, name in enumerate(("first", "second")):
        picked, greedy, best, left, total = [], [], [], 0.0, 0.0
        for rows, rates, _ in (role[number] for role in choices):
            guess = judge(rows)
            picked.append(rates[guess.argmax()])
            greedy.append(rates[0])
            best.append(rates.max())
            spread = rates - rates.mean()
            left += float(((guess - guess.mean() - spread) ** 2).sum())
            total += float((spread**2).sum())
        result[name] = dict(
            choices=len(picked),
            explained=round(1 - left / total, 4),
            judge=round(float(np.mean(picked)), 4),
            greedy=round(float(np.mean(greedy)), 4),
            best_tried=round(float(np.mean(best)), 4),
        )
    return result


def fit(examples, output, *, config=None, development=210, workers=6):
    """Train on earlier boards; report on the last development boards."""
    config = config or JudgeConfig()
    roles = load_examples(examples)
    if len(roles) <= development:
        raise ValueError("not enough examples for a separate development set")
    with get_context("spawn").Pool(workers) as pool:
        choices = pool.map(_example_rows, roles, 16)
    training = [choice for role in choices[:-development] for choice in role]
    rows, rates, games = (np.concatenate(column) for column in zip(*training))
    judge = Judge.fit(rows, rates, games, config)
    report = dict(
        examples=len(training),
        openings=len(rows),
        config=vars(config),
        development=assess(judge, choices[-development:]),
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    judge.save(output / "judge.pt")
    write_json(output / "fit.json", report)
    return judge, report


def _replay(job):
    """Greedy play after a planned opening, exactly like the simulated-opening test."""
    path, seed, players, seat, count = job
    torch.set_num_threads(1)
    judge, state = Judge.load(path), new_game(seed, players)
    facts = BoardFacts(state.board)
    while state.phase in SETUP:
        if state.phase == Phase.SETUP_SETTLEMENT and state.current_player == seat:
            action = e._SETTLEMENTS[plan(state, facts, judge)]
        else:
            action = greedy_action(state, facts)
        e.apply_action_inplace(state, action)
    wins = sum(
        finish(branch(state, "planned", seed, players, seat, i), facts, 5000) == seat
        for i in range(count)
    )
    return seed, wins / count, describe(state, facts, seat)


def replay(path, *, boards=60, count=200, workers=10, first_seed=TEST_SEEDS):
    """Opening quality alone: all later moves, roads and opponents are greedy."""
    seeds = range(first_seed, first_seed + boards)
    jobs = [
        (str(path), s, n, p, count) for s in seeds for n in (3, 4) for p in range(n)
    ]
    with get_context("spawn").Pool(workers) as pool:
        results = pool.map(_replay, jobs, 2)
    rates = np.array([rate for _, rate, _ in results]).reshape(boards, 7).mean(1)
    ids = np.random.default_rng(91).integers(boards, size=(10000, boards))
    return dict(
        boards=boards,
        roles=len(jobs),
        replays_per_role=count,
        win_rate=float(rates.mean()),
        board_bootstrap_95=np.quantile(rates[ids].mean(1), (0.025, 0.975)).tolist(),
        opening={
            name: float(np.mean([opening[name] for _, _, opening in results]))
            for name in ("pips", "resource_types", "ports")
        },
    )


def gains(new, old):
    """Win-rate change on identical boards, with a whole-board interval."""
    result = {}
    for name in (key for key in new if "_vs_" in key):
        change = np.subtract(new[name]["board_rates"], old[name]["board_rates"])
        ids = np.random.default_rng(92).integers(len(change), size=(10000, len(change)))
        result[name] = dict(
            change=float(change.mean()),
            board_bootstrap_95=np.quantile(
                change[ids].mean(1), (0.025, 0.975)
            ).tolist(),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "examine"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="greedy-copy model")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.command == "fit":
        print(json.dumps(fit(args.examples, args.output, workers=args.workers)[1]))
        return
    judge = str(args.output / "judge.pt")
    options = dict(workers=args.workers, first_seed=TEST_SEEDS)
    result = dict(
        opening_only=replay(judge, **options),
        bot_with_planner=examine(args.checkpoint, judge=judge, **options),
        bot_without_planner=examine(args.checkpoint, **options),
    )
    result["planner_gain"] = gains(
        result["bot_with_planner"], result["bot_without_planner"]
    )
    write_json(args.output / "examination.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
