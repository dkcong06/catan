"""Test whether simulated opening settlements beat greedy-v1's openings.

One seat chooses its two settlements by playing out complete greedy games from
the most promising spots; its roads and everything after setup stay greedy. Its
opponents are greedy throughout. Simulations always use fresh dice, never the
real game's RNG. Nothing is hidden during setup, so copying the state is fair.

Results measure an answer to greedy opponents, not general opening strength.
No model is trained. Finished jobs are appended once, so a run can pause, resume
and use any number of workers without changing its results.
"""

import argparse
from dataclasses import asdict, dataclass
import json
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from catan import engine as e
from catan.actions import DiscardAction
from catan.board import GEOMETRY
from catan.cards import DevelopmentCard
from catan.state import Phase, new_game
from rl.encoding import _HAND_SCALE, _PROBABILITIES, _VP_SCALE
from rl.policies import _COSTS, _ROAD_FRONTIERS, _deficit

# Outside every earlier training, development, test and diagnostic range.
FIRST_SEED = 6_100_000_000
EXAMPLE_SEEDS = 6_300_000_000  # One role per board; never used for examinations.
SETUP = (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD)
_VP = [float(np.float32(n * _VP_SCALE)) for n in range(30)]
_HAND = [float(np.float32(n * _HAND_SCALE)) for n in range(96)]
_SETTLEMENT, _CITY, _DEVELOPMENT = _COSTS


@dataclass(frozen=True)
class SearchConfig:
    boards: int = 60
    by_pips: int = 5
    by_balance: int = 3
    rounds: tuple = (64, 128, 256)  # Games per spot; half the spots survive each.
    replays: int = 200
    baseline_replays: int = 400
    max_actions: int = 5000

    def __post_init__(self):
        if min(self.boards, self.by_pips, self.replays, self.baseline_replays) < 1:
            raise ValueError("counts must be positive")
        if not self.rounds or min(self.rounds) < 1 or self.by_balance < 0:
            raise ValueError("search rounds must be positive")


class BoardFacts:
    """Greedy's per-vertex dice totals, with its exact float32 rounding."""

    def __init__(self, board):
        self.tiles = _PROBABILITIES[list(board.numbers)].tolist()
        self.pips = [sum(self.tiles[t] for t in ids) for ids in GEOMETRY.vertex_tiles]
        self.order = sorted(range(54), key=lambda v: (-self.pips[v], v))


def _open(owners, vertex):
    return owners[vertex] == -1 and all(
        owners[n] == -1 for n in GEOMETRY.vertex_neighbors[vertex]
    )


def greedy_action(state, facts):
    """Exactly greedy-v1's choice, read from the state instead of an observation.

    Uses only what greedy-v1 sees. Tests compare every choice with greedy_policy.
    """
    phase, player, pips = state.phase, state.current_player, facts.pips
    if phase == Phase.ROLL and (
        state.development_used or not any(state.development[player].tolist())
    ):
        return e._ROLL
    if phase == Phase.DISCARD:
        player = state.discard_player
        hand, counts = state.hands[player].tolist(), [0] * 5
        for _ in range(int(state.discard_pending[player])):
            resource = hand.index(max(hand))
            counts[resource] += 1
            hand[resource] -= 1
        return DiscardAction(player, tuple(counts))
    owners = state.vertex_owner.tolist()

    def best_road(edges):
        def score(edge):
            return max(
                (pips[v] for v in _ROAD_FRONTIERS[edge] if _open(owners, v)), default=0
            )

        return e._ROADS[max(edges, key=lambda edge: (score(edge), -edge))]

    if phase == Phase.SETUP_SETTLEMENT:
        return e._SETTLEMENTS[next(v for v in facts.order if _open(owners, v))]
    if phase == Phase.SETUP_ROAD:
        edges = GEOMETRY.vertex_edges[state.setup_vertex]
        return best_road([edge for edge in edges if state.edge_owner[edge] == -1])
    if phase == Phase.ROAD_BUILDING:
        return best_road([action.edge for action in e._road_choices(state)])
    if phase == Phase.ROBBER_MOVE:
        buildings = state.vertex_building.tolist()

        def robbery(tile):
            return facts.tiles[tile] * sum(
                buildings[v] * (-2 if owners[v] == player else 1)
                for v in GEOMETRY.tile_vertices[tile]
            )

        tiles = [tile for tile in range(19) if tile != state.robber_tile]
        return e._ROBBER_MOVES[max(tiles, key=lambda tile: (robbery(tile), -tile))]
    if phase == Phase.ROBBER_STEAL:

        def victim_key(victim):
            public = state.vp[victim] - state.development[victim, 1]
            seat = (victim - player) % state.n_players
            return _VP[int(public)] + _HAND[int(state.hands[victim].sum())], -seat

        return e._STEALS[max(e._victims(state), key=victim_key)]

    hand = state.hands[player].tolist()
    pieces = state.pieces_left[player].tolist()

    def affordable(cost):
        return all(held >= needed for held, needed in zip(hand, cost))

    if phase == Phase.MAIN:
        if pieces[0] and affordable(_SETTLEMENT):
            reached = {
                v
                for edge, owner in enumerate(state.edge_owner.tolist())
                if owner == player
                for v in GEOMETRY.edge_vertices[edge]
            }
            spots = [v for v in reached if _open(owners, v)]
            if spots:
                return e._SETTLEMENTS[max(spots, key=lambda v: (pips[v], -v))]
        if pieces[1] and affordable(_CITY):
            buildings = state.vertex_building.tolist()
            spots = [v for v in range(54) if owners[v] == player and buildings[v] == 1]
            if spots:
                return e._CITIES[max(spots, key=lambda v: (pips[v], -v))]
    cards = any(state.development[player].tolist())
    if cards:
        if e._can_play(state, DevelopmentCard.ROAD_BUILDING) and (
            e._free_road_available(state)
        ):
            return e._ROAD_BUILDING
        if e._can_play(state, DevelopmentCard.KNIGHT):
            return e._KNIGHT
    deck = any(state.development_deck.tolist())
    targets = [
        cost for cost, ok in zip(_COSTS, (pieces[0] > 0, pieces[1] > 0, deck)) if ok
    ]
    target = (
        min(targets, key=lambda cost: _deficit(hand, cost)) if targets else (0,) * 5
    )
    if cards:
        if e._can_play(state, DevelopmentCard.YEAR_OF_PLENTY):
            choices = [a for a in e._PLENTIES if e._plenty_available(state, a)]
            if choices:
                return min(
                    choices,
                    key=lambda a: _deficit(
                        [held + new for held, new in zip(hand, a.resources)], target
                    ),
                )
        if e._can_play(state, DevelopmentCard.MONOPOLY):
            return e._MONOPOLIES[
                max(range(5), key=lambda r: (max(0, target[r] - hand[r]), -r))
            ]
    if phase == Phase.ROLL:
        return e._ROLL
    if deck and affordable(_DEVELOPMENT):
        return e._BUY_DEVELOPMENT
    ratios = e._trade_ratios(state)
    best, trade = _deficit(hand, target), None
    bank = state.bank.tolist()
    for give in range(5):
        if hand[give] >= ratios[give]:
            for action in e._TRADES[give]:
                if bank[action.receive]:
                    after = hand.copy()
                    after[give] -= ratios[give]
                    after[action.receive] += 1
                    deficit = _deficit(after, target)
                    if deficit < best:
                        best, trade = deficit, action
    if trade is not None:
        return trade
    if pieces[2] and hand[0] and hand[3]:
        edges = [action.edge for action in e._road_choices(state)]
        if edges:
            return best_road(edges)
    return e._END_TURN


def finish(state, facts, max_actions):
    """Play greedy for every seat to the end; return the winner, or None if capped."""
    for _ in range(max_actions):
        if state.phase == Phase.GAME_OVER:
            break
        e.apply_action_inplace(state, greedy_action(state, facts))
    return e.winner(state)


def branch(state, *stream):
    """An independent copy with its own named dice; the real RNG is never reused."""
    copy = state.copy()
    copy.rng = Random(":".join(map(str, ("opening-search-v1", *stream))))
    return copy


def promising(state, facts, config):
    """Greedy's leading spots, then the best remaining spots by resource balance.

    Balance adds 2/36 for each resource type this seat does not own yet and 1/36
    for a port. It only nominates spots; simulated wins make the choice.
    """
    owners, board = state.vertex_owner.tolist(), state.board
    spots = [v for v in facts.order if _open(owners, v)]
    owned = {
        board.resources[t]
        for v, owner in enumerate(owners)
        if owner == state.current_player
        for t in GEOMETRY.vertex_tiles[v]
    }

    def balance(vertex):
        types = {
            board.resources[t]
            for t in GEOMETRY.vertex_tiles[vertex]
            if facts.tiles[t] > 0
        }
        port = GEOMETRY.vertex_ports[vertex] != -1
        return facts.pips[vertex] + (2 * len(types - owned) + port) / 36

    first = spots[: config.by_pips]
    rest = sorted(spots[config.by_pips :], key=lambda v: (-round(balance(v), 6), v))
    return first + rest[: config.by_balance]


def choose_settlement(state, facts, config, seed):
    """Successive halving on simulated wins. Every spot faces the same dice names."""
    player = state.current_player
    spots = promising(state, facts, config)
    wins, games = dict.fromkeys(spots, 0), dict.fromkeys(spots, 0)
    alive = list(spots)
    for number, count in enumerate(config.rounds):
        for spot in alive:
            for i in range(count):
                game = branch(
                    state, seed, state.n_players, state.setup_index, number, i
                )
                e.apply_action_inplace(game, e._SETTLEMENTS[spot])
                wins[spot] += finish(game, facts, config.max_actions) == player
                games[spot] += 1
        alive.sort(key=lambda v: (-wins[v] / games[v], spots.index(v)))
        if number + 1 < len(config.rounds):
            alive = alive[: max(1, (len(alive) + 1) // 2)]
    tally = [(v, wins[v], games[v]) for v in spots]
    return alive[0], tally


def describe(state, facts, player):
    """Simple public facts about a finished opening."""
    mine = [v for v in range(54) if state.vertex_owner[v] == player]
    types = {
        int(state.board.resources[t])
        for v in mine
        for t in GEOMETRY.vertex_tiles[v]
        if facts.tiles[t] > 0
    }
    return dict(
        vertices=mine,
        pips=round(36 * sum(facts.pips[v] for v in mine)),
        resource_types=len(types),
        ports=sum(GEOMETRY.vertex_ports[v] != -1 for v in mine),
    )


def open_game(config, seed, players, seat):
    """Play setup with simulated settlements for one seat and greedy for the rest."""
    state = new_game(seed, players)
    facts = BoardFacts(state.board)
    decisions = []
    while state.phase in SETUP:
        action = greedy_action(state, facts)
        if state.phase == Phase.SETUP_SETTLEMENT and state.current_player == seat:
            spot, tally = choose_settlement(state, facts, config, seed)
            decisions.append(
                dict(greedy=action.vertex, chosen=spot, wins_and_games=tally)
            )
            action = e._SETTLEMENTS[spot]
        e.apply_action_inplace(state, action)
    return state, facts, decisions


def play_role(config, seed, players, seat):
    """One real game with a simulated opening, then many replays of that opening."""
    state, facts, decisions = open_game(config, seed, players, seat)
    replays = [
        finish(
            branch(state, "replay", seed, players, seat, i), facts, config.max_actions
        )
        for i in range(config.replays)
    ]
    return dict(
        opening=describe(state, facts, seat),
        decisions=decisions,
        replay_wins=replays.count(seat),
        replay_capped=replays.count(None),
        winner=finish(state, facts, config.max_actions),
    )


def play_baseline(config, seed, players):
    """The same replays when every seat, including the tested one, opens greedily."""
    state = new_game(seed, players)
    facts = BoardFacts(state.board)
    while state.phase in SETUP:
        e.apply_action_inplace(state, greedy_action(state, facts))
    replays = [
        finish(branch(state, "baseline", seed, players, i), facts, config.max_actions)
        for i in range(config.baseline_replays)
    ]
    return dict(
        openings=[describe(state, facts, seat) for seat in range(players)],
        replay_wins=[replays.count(seat) for seat in range(players)],
        replay_capped=replays.count(None),
        winner=finish(state, facts, config.max_actions),
    )


def run_job(job):
    config, key = job
    started = perf_counter()
    kind, seed, players, seat = key
    if kind == "baseline":
        result = play_baseline(config, seed, players)
    elif kind == "role":
        result = play_role(config, seed, players, seat)
    else:  # A teaching example needs only the choices, not later games.
        result = dict(decisions=open_game(config, seed, players, seat)[2])
    return dict(
        key=list(key), seconds=round(perf_counter() - started, 1), result=result
    )


def job_keys(config):
    keys = []
    for seed in range(FIRST_SEED, FIRST_SEED + config.boards):
        for players in (3, 4):
            keys.append(("baseline", seed, players, -1))
            keys.extend(("role", seed, players, seat) for seat in range(players))
    return keys


def example_keys(first, count):
    """Teaching roles, cycling through all seven player-count and seat pairs."""
    pairs = [(players, seat) for players in (3, 4) for seat in range(players)]
    return [
        ("example", EXAMPLE_SEEDS + i, *pairs[i % 7])
        for i in range(first, first + count)
    ]


def read_records(output):
    """Completed jobs only; an interrupted final line is ignored and rerun."""
    path = Path(output) / "records.jsonl"
    records = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").split("\n")[:-1]:
            if line:
                record = json.loads(line)
                records[tuple(record["key"])] = record["result"]
    return records


def run(output, config, *, workers, resume=False, keys=None):
    output = Path(output)
    identity = json.loads(json.dumps(asdict(config)))
    if resume:
        if json.loads((output / "config.json").read_text()) != identity:
            raise ValueError("resume needs the stored configuration")
        path = output / "records.jsonl"
        if path.exists():  # Drop a line cut short by an interruption.
            data = path.read_bytes()
            path.write_bytes(data[: data.rfind(b"\n") + 1])
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "config.json").write_text(json.dumps(identity, indent=2) + "\n")
    done = read_records(output)
    keys = job_keys(config) if keys is None else keys
    waiting = [(config, key) for key in keys if key not in done]
    finished, started = len(done), perf_counter()
    with (
        (output / "records.jsonl").open("a", encoding="utf-8", newline="\n") as log,
        get_context("spawn").Pool(workers) as pool,
    ):
        for record in pool.imap_unordered(run_job, waiting):
            log.write(json.dumps(record) + "\n")
            log.flush()
            os.fsync(log.fileno())
            finished += 1
            if finished % 20 == 0 or finished == len(keys):
                minutes = (perf_counter() - started) / 60
                print(f"{finished}/{len(keys)} jobs, {minutes:.1f} min", flush=True)
            if (output / "pause.request").exists():
                pool.terminate()  # Unfinished jobs rerun identically on resume.
                break
    return finished == len(keys)


def summarize(output):
    """Win rates over all roles; intervals resample whole boards, not games."""
    output = Path(output)
    config = SearchConfig(
        **{
            k: tuple(v) if isinstance(v, list) else v
            for k, v in json.loads((output / "config.json").read_text()).items()
        }
    )
    records = read_records(output)
    missing = [key for key in job_keys(config) if key not in records]
    if missing:
        raise ValueError(f"{len(missing)} jobs are unfinished")
    rows = []
    for (kind, seed, players, seat), result in records.items():
        if kind != "role":
            continue
        base = records["baseline", seed, players, -1]
        first, second = result["decisions"]
        rows.append(
            dict(
                seed=seed,
                players=players,
                seat=seat,
                game=result["winner"] == seat,
                greedy_game=base["winner"] == seat,
                capped=result["winner"] is None,
                simulated=result["replay_wins"] / config.replays,
                greedy=base["replay_wins"][seat] / config.baseline_replays,
                changed=result["opening"]["vertices"]
                != base["openings"][seat]["vertices"],
                changed_first=first["chosen"] != first["greedy"],
                changed_second=second["chosen"] != second["greedy"],
                opening=result["opening"],
                greedy_opening=base["openings"][seat],
            )
        )
    rows.sort(key=lambda r: (r["seed"], r["players"], r["seat"]))
    seeds = sorted({r["seed"] for r in rows})
    draws = np.random.default_rng(83).integers(len(seeds), size=(10000, len(seeds)))

    def interval(values):
        owner = np.array([r["seed"] for r in rows])
        values = np.asarray(values, dtype=float)
        boards = np.array([values[owner == seed].mean() for seed in seeds])
        low, high = np.quantile(boards[draws].mean(1), (0.025, 0.975))
        return dict(mean=float(values.mean()), low=float(low), high=float(high))

    def mean(side, name):
        return float(np.mean([r[side][name] for r in rows]))

    groups = {}
    for name, players in (("three_players", 3), ("four_players", 4)):
        for seat in range(players):
            part = [r for r in rows if (r["players"], r["seat"]) == (players, seat)]
            groups[f"{name}_seat_{seat}"] = dict(
                simulated=float(np.mean([r["simulated"] for r in part])),
                greedy=float(np.mean([r["greedy"] for r in part])),
            )
    return dict(
        parity=2 / 7,
        boards=len(seeds),
        roles=len(rows),
        single_games=dict(
            wins=sum(r["game"] for r in rows),
            capped=sum(r["capped"] for r in rows),
            **interval([r["game"] for r in rows]),
        ),
        replays=dict(
            games_per_opening=config.replays,
            simulated=interval([r["simulated"] for r in rows]),
            greedy=interval([r["greedy"] for r in rows]),
            gain=interval([r["simulated"] - r["greedy"] for r in rows]),
        ),
        changed=dict(
            opening=float(np.mean([r["changed"] for r in rows])),
            first=float(np.mean([r["changed_first"] for r in rows])),
            second=float(np.mean([r["changed_second"] for r in rows])),
        ),
        opening_facts={
            name: dict(
                simulated=mean("opening", name), greedy=mean("greedy_opening", name)
            )
            for name in ("pips", "resource_types", "ports")
        },
        by_seat=groups,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--boards", type=int, default=SearchConfig.boards)
    parser.add_argument("--rounds", type=int, nargs="+", default=SearchConfig.rounds)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--examples",
        type=int,
        nargs=2,
        metavar=("FIRST", "COUNT"),
        help="teaching roles",
    )
    args = parser.parse_args()
    config = SearchConfig(boards=args.boards, rounds=tuple(args.rounds))
    if args.examples:
        keys = example_keys(*args.examples)
        run(args.output, config, workers=args.workers, resume=args.resume, keys=keys)
    elif run(args.output, config, workers=args.workers, resume=args.resume):
        result = summarize(args.output)
        (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
