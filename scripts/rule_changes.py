"""Try simple changes to greedy-v1's play after the opening, in complete games.

One seat opens with the planner and plays greedy with the named changes; its
opponents are plain greedy. Every change replays the same openings with the same
named dice, so differences from the unchanged rules are paired by board.

Offline analysis only. Changes use nothing hidden from the seat, except the two
"peek" changes, which only show the most that better card tracking could add.
"""

import argparse
from contextlib import contextmanager
import json
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np

from catan import engine as e
from catan.actions import DiscardAction
from catan.board import GEOMETRY
from catan.state import Phase, new_game
from rl.policies import _deficit
from rl.hand_tracking import HandBelief
from scripts.opening_search import (
    _CITY,
    _DEVELOPMENT,
    _SETTLEMENT,
    SETUP,
    BoardFacts,
    _open,
    branch,
    greedy_action,
)

EXPLORE_SEEDS = 6_600_000_000
CONFIRM_SEEDS = 6_700_000_000  # For one combination chosen beforehand.
MAX_ACTIONS = 5000
_ROAD = (1, 0, 0, 1, 0)
CHANGES = {
    "no_cards": "never buy development cards",
    "spare_cards": "buy a card only if it does not delay the nearest building",
    "spare_roads": "build a road only if it does not delay the nearest building",
    "aimed_roads": "build only toward a new open spot at most two roads away",
    "real_spots": "aim for a settlement only when a reachable spot is open",
    "aim_city": "aim for a city whenever a settlement can be upgraded",
    "robber_leader": "aim the robber at the seat with the most public points",
    "hold_knights": "keep knights unless blocked or about to take Largest Army",
    "keep_target": "discard cards the nearest building does not need",
    "steal_tracked": "steal the likeliest useful card, using tracked hands",
    "steal_peek": "the same with opponents' real hands (a ceiling, not playable)",
    "monopoly_tracked": "save Monopoly for three or more cards, using tracked hands",
    "monopoly_peek": "the same with opponents' real hands (a ceiling, not playable)",
}


@contextmanager
def _hidden(array, index):
    """Make greedy ignore one option for one choice, then restore the state."""
    saved = array[index].copy()
    array[index] = 0
    try:
        yield
    finally:
        array[index] = saved


def reachable(state, player):
    owners = state.vertex_owner.tolist()
    ends = {
        v
        for edge, owner in enumerate(state.edge_owner.tolist())
        if owner == player
        for v in GEOMETRY.edge_vertices[edge]
    }
    return sorted(v for v in ends if _open(owners, v))


def buildable(state, player):
    """Building costs this seat could use now if it had the cards."""
    pieces, costs = state.pieces_left[player], []
    if pieces[0] and reachable(state, player):
        costs.append(_SETTLEMENT)
    mine = (state.vertex_owner == player) & (state.vertex_building == 1)
    if pieces[1] and mine.any():
        costs.append(_CITY)
    return costs


def aimed_road(state, facts, player):
    """The road toward the best spot this seat cannot settle yet, or None.

    A spot one road away counts fully; one two roads away counts 60%.
    """
    owners, roads = state.vertex_owner.tolist(), state.edge_owner.tolist()
    mine = {
        v
        for edge, owner in enumerate(roads)
        if owner == player
        for v in GEOMETRY.edge_vertices[edge]
    }

    def score(edge):
        best = 0.0
        for end in GEOMETRY.edge_vertices[edge]:
            if end in mine:
                continue
            if _open(owners, end):
                best = max(best, facts.pips[end])
            if owners[end] in (-1, player):
                for step in GEOMETRY.vertex_edges[end]:
                    if step != edge and roads[step] == -1:
                        for v in GEOMETRY.edge_vertices[step]:
                            if v != end and v not in mine and _open(owners, v):
                                best = max(best, 0.6 * facts.pips[v])
        return best

    edges = [action.edge for action in e._road_choices(state)]
    top = max(edges, key=lambda edge: (score(edge), -edge))
    return top if score(top) > 0 else None


def _delays(hand, cost, costs):
    """Would paying cost leave every worthwhile building further away?"""
    if not costs:
        return False
    left = [held - paid for held, paid in zip(hand, cost)]
    return min(_deficit(left, c) for c in costs) > min(_deficit(hand, c) for c in costs)


def changed_action(state, facts, changes, hands=None):
    """Greedy's choice with the named changes; none gives greedy-v1 exactly.

    hands gives the expected cards of every seat for the tracked changes.
    """
    phase = state.phase
    if phase == Phase.DISCARD and "keep_target" in changes:
        player = state.discard_player
        hand, counts = state.hands[player].tolist(), [0] * 5
        costs = buildable(state, player) or [_SETTLEMENT]
        for _ in range(int(state.discard_pending[player])):

            def harm(r):
                left = [held - (i == r) for i, held in enumerate(hand)]
                return min(_deficit(left, c) for c in costs), -hand[r], r

            resource = min((r for r in range(5) if hand[r]), key=harm)
            counts[resource] += 1
            hand[resource] -= 1
        return DiscardAction(player, tuple(counts))
    player = state.current_player
    if phase == Phase.ROBBER_MOVE and "robber_leader" in changes:
        owners, buildings = state.vertex_owner.tolist(), state.vertex_building.tolist()
        public = (state.vp - state.development[:, 1]).tolist()
        top = max(vp for seat, vp in enumerate(public) if seat != player)

        def harm(tile):
            total = 0
            for v in GEOMETRY.tile_vertices[tile]:
                if owners[v] == player:
                    total -= 2 * buildings[v]
                elif owners[v] != -1:
                    total += buildings[v] * (2 if public[owners[v]] == top else 0.5)
            return facts.tiles[tile] * total

        tiles = [tile for tile in range(19) if tile != state.robber_tile]
        return e._ROBBER_MOVES[max(tiles, key=lambda tile: (harm(tile), -tile))]
    peek = state.hands.astype(float)
    if phase == Phase.ROBBER_STEAL and {"steal_tracked", "steal_peek"} & set(changes):
        return e._STEALS[
            steal_victim(state, peek if "steal_peek" in changes else hands)
        ]
    if phase not in (Phase.ROLL, Phase.MAIN):
        return greedy_action(state, facts)

    hand = state.hands[player].tolist()
    costs = buildable(state, player)
    save_monopoly = False
    if {"monopoly_tracked", "monopoly_peek"} & set(changes):
        seen = (peek if "monopoly_peek" in changes else hands).copy()
        seen[player] = 0
        haul = seen.sum(0)
        save_monopoly = haul.max() < 3
    with (
        _hidden(state.development, (player, 4)) if save_monopoly else _nothing(),
        _hidden(state.development, (player, 0))
        if "hold_knights" in changes and not _knight_useful(state, player)
        else _nothing(),
        _hidden(state.development_deck, slice(None))
        if "no_cards" in changes
        or ("spare_cards" in changes and _delays(hand, _DEVELOPMENT, costs))
        or ("aim_city" in changes and _CITY in costs)
        else _nothing(),
        _hidden(state.pieces_left, (player, 0))
        if ("real_spots" in changes and _SETTLEMENT not in costs)
        or (
            "aim_city" in changes
            and _CITY in costs
            and not (_SETTLEMENT in costs and _deficit(hand, _SETTLEMENT) == 0)
        )
        else _nothing(),
    ):
        action = greedy_action(state, facts)
    if type(action) is e.MonopolyAction and (
        "monopoly_tracked" in changes or "monopoly_peek" in changes
    ):

        def worth(r):
            gained = [held + haul[r] * (i == r) for i, held in enumerate(hand)]
            goals = costs or [_SETTLEMENT]
            help_ = min(_deficit(hand, c) for c in goals) - min(
                _deficit(gained, c) for c in goals
            )
            return round(haul[r] + 2 * help_, 6), -r

        return e._MONOPOLIES[max(range(5), key=worth)]
    if type(action) is e.RoadAction:
        if "spare_roads" in changes and _delays(hand, _ROAD, costs):
            return e._END_TURN
        if "aimed_roads" in changes:
            edge = aimed_road(state, facts, player)
            return e._END_TURN if edge is None else e._ROADS[edge]
    return action


@contextmanager
def _nothing():
    yield


def _knight_useful(state, player):
    """Our own production is blocked, or this knight would take Largest Army."""
    if any(
        state.vertex_owner[v] == player
        for v in GEOMETRY.tile_vertices[state.robber_tile]
    ):
        return True
    mine = int(state.knights_played[player]) + 1
    holder = state.largest_army_owner
    return holder != player and mine >= max(
        3, 1 + (int(state.knights_played[holder]) if holder != -1 else 0)
    )


def steal_victim(state, hands):
    """Highest chance of a card our nearest building needs, then greedy's order."""
    player = state.current_player
    hand = state.hands[player].tolist()
    goals = buildable(state, player) or [_SETTLEMENT]
    now = min(_deficit(hand, c) for c in goals)
    helps = [
        now
        - min(
            _deficit([held + (i == r) for i, held in enumerate(hand)], c) for c in goals
        )
        for r in range(5)
    ]

    def value(victim):
        cards = hands[victim]
        public = int(state.vp[victim] - state.development[victim, 1])
        seat = (victim - player) % state.n_players
        return round(float(cards @ helps) / cards.sum(), 6), public, -seat

    return max(e._victims(state), key=value)


def play(state, facts, seat, changes):
    tracked = {"steal_tracked", "monopoly_tracked"} & set(changes)
    belief = HandBelief(state.hands, seat) if tracked else None
    for _ in range(MAX_ACTIONS):
        if state.phase == Phase.GAME_OVER:
            break
        actor = (
            state.discard_player
            if state.phase == Phase.DISCARD
            else state.current_player
        )
        if actor == seat:
            hands = belief.expected() if belief else None
            action = changed_action(state, facts, changes, hands)
        else:
            action = greedy_action(state, facts)
        if belief:
            before = state.hands.copy()
            e.apply_action_inplace(state, action)
            belief.update(action, actor, before, state.hands)
        else:
            e.apply_action_inplace(state, action)
    return e.winner(state)


def _role(job):
    import torch

    from scripts.opening_planner import Judge, plan

    seed, players, seat, judge, sets, count = job
    torch.set_num_threads(1)
    state, judge = new_game(seed, players), Judge.load(judge)
    facts = BoardFacts(state.board)
    while state.phase in SETUP:
        action = greedy_action(state, facts)
        if state.phase == Phase.SETUP_SETTLEMENT and state.current_player == seat:
            action = e._SETTLEMENTS[plan(state, facts, judge)]
        e.apply_action_inplace(state, action)
    return [
        sum(
            play(branch(state, "rules", seed, players, seat, i), facts, seat, s) == seat
            for i in range(count)
        )
        / count
        for s in sets
    ]


def run(judge, sets, *, first_seed, boards=30, count=40, workers=12):
    """Win rate of every set of changes and its paired difference from greedy."""
    unknown = {name for s in sets for name in s} - set(CHANGES)
    if unknown:
        raise ValueError(f"unknown changes {sorted(unknown)}")
    sets = [(), *(tuple(s) for s in sets)]
    jobs = [
        (seed, players, seat, str(judge), sets, count)
        for seed in range(first_seed, first_seed + boards)
        for players in (3, 4)
        for seat in range(players)
    ]
    with get_context("spawn").Pool(workers) as pool:
        rates = np.array(pool.map(_role, jobs, 1))
    rates = rates.reshape(boards, 7, len(sets)).mean(1)
    ids = np.random.default_rng(101).integers(boards, size=(10000, boards))

    def interval(values):
        return np.quantile(values[ids].mean(1), (0.025, 0.975)).round(4).tolist()

    return dict(
        first_seed=first_seed,
        boards=boards,
        games_per_set=len(jobs) * count,
        results=[
            dict(
                changes=list(s),
                win_rate=round(float(rates[:, i].mean()), 4),
                win_rate_95=interval(rates[:, i]),
                gain=round(float((rates[:, i] - rates[:, 0]).mean()), 4),
                gain_95=interval(rates[:, i] - rates[:, 0]),
            )
            for i, s in enumerate(sets)
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new JSON file")
    parser.add_argument("--sets", nargs="+", default=list(CHANGES), metavar="A+B")
    parser.add_argument("--confirm", action="store_true", help="use the fresh boards")
    parser.add_argument("--boards", type=int, default=30)
    parser.add_argument("--games", type=int, default=40, help="per opening and set")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    result = run(
        args.judge,
        [s.split("+") for s in args.sets],
        first_seed=CONFIRM_SEEDS if args.confirm else EXPLORE_SEEDS,
        boards=args.boards,
        count=args.games,
        workers=args.workers,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in result["results"]:
        print("+".join(row["changes"]) or "greedy", row["win_rate"], row["gain_95"])


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
