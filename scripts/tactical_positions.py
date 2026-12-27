"""Seeded, explicitly constructed tactical puzzles and a direct-engine oracle.

These are rule-consistent lessons, not naturally sampled games or strength tests.
Setup and graph/building transitions are replayed through the engine. Turn stage,
bank funding and development-card history are controlled fixture allocations.
"""

from hashlib import sha256
from random import Random

import numpy as np

from catan.actions import (
    CityAction,
    KnightAction,
    RoadAction,
    RoadBuildingAction,
    SettlementAction,
)
from catan.awards import update_army
from catan.cards import DevelopmentCard as Card
from catan.engine import apply_action, apply_action_inplace, legal_actions, winner
from catan.state import Phase, _integer, new_game
from catan.validation import assert_invariants
from rl.actions import ACTION_DIM, action_index, action_mask, indexed_action
from rl.encoding import FlatEncoder
from rl.env import Decision
from learning.tactical_exam import STRATA

ROLES = tuple((players, seat) for players in (3, 4) for seat in range(players))
_DETERMINISTIC = (
    SettlementAction,
    CityAction,
    RoadAction,
    KnightAction,
    RoadBuildingAction,
)


def decision(state):
    return Decision(
        state.current_player,
        state.phase,
        FlatEncoder(state.board).encode(state),
        action_mask(state),
    )


def engine_targets(state):
    """Enumerate typed legal actions independently of the public tactical teacher.

    Only deterministic builds/cards and at most two subsequent free roads are
    considered. A Road Building label means there EXISTS a winning continuation,
    never that every continuation wins. Source state and full RNG stay untouched.
    """
    player = state.current_player
    targets = np.zeros(ACTION_DIM, np.bool_)
    witnesses = {}
    branches = 0

    def visit(source, action, depth):
        nonlocal branches
        branches += 1
        child = apply_action(source, action)
        assert_invariants(child)
        index = action_index(source, action)
        if winner(child) == player:
            return [index]
        if child.phase == Phase.ROAD_BUILDING and depth < 2:
            for next_action in legal_actions(child):
                if isinstance(next_action, RoadAction):
                    path = visit(child, next_action, depth + 1)
                    if path is not None:
                        return [index] + path
        return None

    for action in legal_actions(state):
        if isinstance(action, _DETERMINISTIC):
            path = visit(state, action, 0)
            if path is not None:
                targets[path[0]] = True
                witnesses[str(path[0])] = path
    return targets, witnesses, branches


def _fund(state, player, counts):
    state.bank += state.hands[player]
    state.hands[player] = counts
    state.bank -= state.hands[player]
    if np.any(state.bank < 0):
        raise ValueError("fixture funding exceeds bank supply")


def _grant(state, player, card, count):
    state.development_deck[card] -= count
    state.development[player, card] += count
    if card == Card.VICTORY_POINT:
        state.vp[player] += count


def _play_build(state, player, action, cost):
    state.current_player, state.phase, state.last_roll = player, Phase.MAIN, 8
    _fund(state, player, cost)
    apply_action_inplace(state, action)
    assert_invariants(state)


def _path(geometry, rng, length, *, forbidden=(), avoid_starts=()):
    forbidden = set(forbidden)
    starts = list(range(54))
    rng.shuffle(starts)

    def search(vertices, edges):
        if len(edges) == length:
            return vertices, edges
        candidates = list(geometry.vertex_edges[vertices[-1]])
        rng.shuffle(candidates)
        for edge in candidates:
            other = next(v for v in geometry.edge_vertices[edge] if v != vertices[-1])
            if other not in vertices and other not in forbidden:
                found = search(vertices + [other], edges + [edge])
                if found is not None:
                    return found
        return None

    for vertex in starts:
        if vertex not in forbidden and vertex not in avoid_starts:
            found = search([vertex], [])
            if found is not None:
                return found
    raise ValueError("no disjoint fixture path")


def _distances(geometry, starts):
    distances = [99] * 54
    frontier = list(starts)
    for v in frontier:
        distances[v] = 0
    while frontier:
        following = []
        for v in frontier:
            for other in geometry.vertex_neighbors[v]:
                if distances[other] > distances[v] + 1:
                    distances[other] = distances[v] + 1
                    following.append(other)
        frontier = following
    return distances


def _layout(seed, players, seat, rng):
    state = new_game(seed, players)
    geometry = state.board.geometry
    own_vertices, own = _path(geometry, rng, 7)
    other = (seat + 1) % players
    other_vertices, opposing = _path(
        geometry,
        rng,
        5,
        forbidden=own_vertices,
        avoid_starts=geometry.vertex_neighbors[own_vertices[0]],
    )
    reserved = set(own_vertices + other_vertices)
    distances = _distances(geometry, own_vertices)
    roots = {p: [] for p in range(players)}
    roots[seat] = [own_vertices[0]]
    roots[other] = [other_vertices[0]]
    occupied = {own_vertices[0], other_vertices[0]}
    for p in (seat, other, *[p for p in range(players) if p not in (seat, other)]):
        while len(roots[p]) < 2:
            choices = [
                v
                for v in range(54)
                if v not in reserved
                and v not in occupied
                and not (set(geometry.vertex_neighbors[v]) & occupied)
                and (p != seat or distances[v] >= 4)
            ]
            if not choices:
                raise ValueError("no separated fixture roots")
            vertex = rng.choice(choices)
            roots[p].append(vertex)
            occupied.add(vertex)
    used = [0] * players
    while state.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        p = state.current_player
        if state.phase == Phase.SETUP_SETTLEMENT:
            action = SettlementAction(roots[p][used[p]])
        else:
            if used[p] == 0 and p in (seat, other):
                edge = own[0] if p == seat else opposing[0]
            else:
                candidates = [
                    e
                    for e in geometry.vertex_edges[state.setup_vertex]
                    if not (set(geometry.edge_vertices[e]) & reserved)
                ]
                legal = [e for e in candidates if action_mask(state)[e]]
                if not legal:
                    raise ValueError("fixture setup road blocked")
                edge = rng.choice(legal)
            action = RoadAction(edge)
            used[p] += 1
        apply_action_inplace(state, action)
        assert_invariants(state)

    # Third settlement grows from the separate real setup root. Keep its entire
    # component far enough away that two free roads cannot merge both networks.
    def expand(source, depth):
        mask = action_mask(source)
        for v in np.flatnonzero(mask[72:126]):
            if distances[v] >= 3 and v not in reserved:
                child = apply_action(source, SettlementAction(int(v)))
                return child
        if depth == 2:
            return None
        for edge in rng.sample(list(np.flatnonzero(mask[:72])), int(mask[:72].sum())):
            if any(
                distances[v] < 3 or v in reserved for v in geometry.edge_vertices[edge]
            ):
                continue
            child = apply_action(source, RoadAction(int(edge)))
            _fund(child, seat, (2, 1, 1, 2, 0))
            result = expand(child, depth + 1)
            if result is not None:
                return result
        return None

    state.current_player, state.phase, state.last_roll = seat, Phase.MAIN, 8
    _fund(state, seat, (2, 1, 1, 2, 0))
    state = expand(state, 0)
    if state is None:
        raise ValueError("no separated third settlement")
    assert_invariants(state)
    return state, own_vertices, own, other, opposing


def make_position(seed, players, seat, stratum):
    """Bounded deterministic construction on a fresh board, all seats supported."""
    seed, players, seat = (
        _integer(v, name)
        for v, name in ((seed, "seed"), (players, "players"), (seat, "seat"))
    )
    if not 0 <= seed < 2**32 or (players, seat) not in ROLES or stratum not in STRATA:
        raise ValueError("invalid tactical position recipe")
    family = stratum.rsplit("_", 1)[0]
    layout_seed = int.from_bytes(
        sha256(f"tactical-puzzles-v1:{seed}:{family}".encode()).digest()[:8]
    )
    last = None
    for attempt in range(64):
        rng = Random(layout_seed + attempt)
        try:
            state, vertices, own, other, opposing = _layout(seed, players, seat, rng)
            tie = stratum.endswith("_tie")
            control = stratum.endswith("_nonterminal")
            transfer = not control and not tie and seed % 2 == 1
            road_family = family in ("longest_road", "road_building")
            incumbent = (road_family and (tie or transfer)) or (
                family == "largest_army" and not tie and not control
            )
            if incumbent:
                for edge in opposing[1:]:
                    _play_build(state, other, RoadAction(edge), (1, 0, 0, 1, 0))
            prefix = (
                (4 if family == "longest_road" else 3) + int(incumbent and not tie)
                if road_family
                else 4
                if family == "largest_army" and not control
                else 2
            )
            for edge in own[1:prefix]:
                _play_build(state, seat, RoadAction(edge), (1, 0, 0, 1, 0))
            state.current_player, state.phase, state.last_roll = seat, Phase.MAIN, 8
            settlements = list(
                np.flatnonzero(
                    (state.vertex_owner == seat) & (state.vertex_building == 1)
                )
            )
            rng.shuffle(settlements)
            for vertex in settlements[: 1 + seed % 2]:
                _play_build(state, seat, CityAction(int(vertex)), (0, 0, 2, 0, 3))
            army_can_win = (family == "largest_army" and not tie) or (
                road_family and tie
            )
            army_incumbent = not army_can_win or seed % 2 == 1
            if road_family or family == "largest_army":
                history = [0] * players
                if army_can_win and army_incumbent:
                    history[seat], history[other] = 3, 3
                elif army_can_win:
                    history[seat] = 2
                    remaining = 4
                    for p in range(players):
                        if p != seat:
                            history[p] = min(2, remaining)
                            remaining -= history[p]
                else:
                    history[seat], history[other] = 2, 3
                    third = next(p for p in range(players) if p not in (seat, other))
                    history[third] = 1
                # Six played knights in every rare category prevents deck size
                # or the aggregate played count from revealing the response.
                for p in (*[p for p in range(players) if p != seat], seat):
                    state.knights_played[p] = history[p]
                    state.development_played[Card.KNIGHT] += history[p]
                    state.development_deck[Card.KNIGHT] -= history[p]
                    update_army(state)
                _grant(state, seat, Card.KNIGHT, 1)
            if family == "road_building":
                _grant(state, seat, Card.ROAD_BUILDING, 1)
            score = 7 if control else 9 if family in ("settlement", "city") else 8
            _grant(state, seat, Card.VICTORY_POINT, score - int(state.vp[seat]))
            # Primary award/contrast states can afford builds and both relevant
            # card choices. At eight VP a city is tempting but does not win.
            cost = (0, 0, 2, 0, 3) if family == "city" else (2, 2, 3, 2, 3)
            if family == "settlement":
                cost = (1, 1, 1, 1, 0)
            _fund(state, seat, cost)
            # Opponent road funding must not create clues in public hand totals
            # or in the exact bank inventory.
            for p in range(players):
                if p != seat:
                    _fund(state, p, tuple((seed + p + r) % 3 for r in range(5)))
            state.last_roll = 2 + seed % 11
            if family == "largest_army" and not tie and seed % 3:
                state.phase, state.last_roll = Phase.ROLL, None
            if family == "settlement":
                probe = [72 + vertices[2]]
            elif family == "city":
                probe = [
                    126
                    + int(next(v for v in settlements if state.vertex_building[v] == 1))
                ]
            elif family == "largest_army":
                probe = [226]
            elif family == "longest_road":
                probe = [own[prefix]]
            else:
                probe = [227, own[prefix], own[prefix + 1]]
                # Only winning free-road positions change phase; legal tie
                # distractors need their alternative knight to remain available.
                if not tie and not control and seed % 3:
                    apply_action_inplace(state, RoadBuildingAction())
                    probe = probe[1:]
                    if seed % 3 == 2:
                        apply_action_inplace(state, RoadAction(probe[0]))
                        probe = probe[1:]
            assert_invariants(state)
            if not action_mask(state)[probe[0]]:
                raise ValueError("intended probe is masked out")
            result = state.copy()
            for choice in probe:
                apply_action_inplace(result, indexed_action(result, choice))
                assert_invariants(result)
                if winner(result) == seat:
                    break
            expected = not tie and not control
            if (winner(result) == seat) != expected:
                raise ValueError("intended probe has wrong outcome")
            if control:
                holder = (
                    result.largest_army_owner
                    if family == "largest_army"
                    else result.longest_road_owner
                )
                if holder != seat or result.vp[seat] != 9:
                    raise ValueError(
                        "nonterminal control must take award and stop at nine"
                    )
            if np.count_nonzero(action_mask(state)) < 2:
                raise ValueError("forced decision adds no actor lesson")
            return state, dict(
                origin="constructed_engine_checked_v1",
                seed=seed,
                players=players,
                seat=seat,
                stratum=stratum,
                attempt=attempt,
                layout_seed=layout_seed,
                phase=state.phase.name,
                own_vp=int(state.vp[seat]),
                probe=probe,
                probe_wins=expected,
                probe_final_vp=int(result.vp[seat]),
                incumbent=incumbent or (family == "largest_army" and (tie or transfer)),
                topology="rooted simple path plus distant secondary component",
            )
        except ValueError as error:
            last = error
    raise ValueError(f"bounded puzzle construction failed: {seed}/{stratum}: {last}")
