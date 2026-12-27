"""Offline useful-route coverage and bounded learner-visited imitation data.

Search proofs and state snapshots are never policy inputs or PPO experience.
Legacy shortest/teacher code stays available for reproducible matched controls.
"""

from collections import defaultdict
from hashlib import sha256
from heapq import heappop, heappush
from random import Random

import numpy as np

from catan.engine import apply_action, winner
from catan.state import Phase
from catan.validation import _fingerprint
from learning.imitation import Demonstrations
from learning.tactics import TacticalLessons
from rl.actions import ACTION_DIM, indexed_action
from rl.collector import Discards
from rl.env import CatanEnv
from rl.policies import greedy_policy, tactical_policy
from scripts.skill_curriculum import add_paths, development_paths
from scripts.tactical_positions import engine_targets
from scripts.turn_curriculum import winning_prefixes

VERSION = "useful-routes-broad-ordinary-v1"
ORDINARY_QUOTAS = {
    Phase.SETUP_SETTLEMENT: 256,
    Phase.SETUP_ROAD: 256,
    Phase.ROLL: 128,
    Phase.ROBBER_MOVE: 256,
    Phase.ROBBER_STEAL: 128,
    Phase.MAIN: 736,
    Phase.DISCARD: 256,
    Phase.ROAD_BUILDING: 32,
}


def route_cost(state, path):
    """Resource vector, spent-card vector, action count; executable proof only.

    This search scope cannot gain resources or draw/steal cards. An RNG change
    is rejected rather than evaluated with privileged random knowledge.
    """
    player, child = state.current_player, state
    for choice in path:
        child = apply_action(child, indexed_action(child, choice))
    if winner(child) != player or child.rng.getstate() != state.rng.getstate():
        raise ValueError("route must be a deterministic own-win certificate")
    resources = state.hands[player] - child.hands[player]
    cards = state.development[player] - child.development[player]
    if np.any(resources < 0) or np.any(cards < 0):
        raise ValueError("resource/card gains are outside route cost scope")
    return (*map(int, resources), *map(int, cards), len(path))


def nondominated(costs):
    """Pareto frontier over distinct costs, not quadratic over repeated paths."""
    unique = sorted(set(costs))
    if not unique:
        return set()
    array = np.asarray(unique, np.int32)
    return {
        cost
        for i, cost in enumerate(unique)
        if not np.any(
            np.all(array <= array[i], axis=1) & np.any(array < array[i], axis=1)
        )
    }


def useful_paths(state, *, max_actions=3, max_branches=4096):
    """Keep resource/card/action tradeoffs plus all old verified root routes.

    Reuse one bounded engine traversal. Every terminal branch is represented by
    a visited prefix and its winning action. Keep all equal-cost alternatives:
    collapsing them by first action loses valid decisions after that first move.
    Observation-level row merging handles repeated states instead. Old routes
    and the complete in-scope free-card family are protected even if dominated;
    no claim of globally optimal play is made.
    """
    certificates = winning_prefixes(
        state, max_actions=max_actions, max_branches=max_branches
    )
    if certificates.exhausted:
        raise ValueError("route search exhausted; incomplete targets rejected")
    _, old, _ = engine_targets(state)
    mandatory = {tuple(path) for path in old.values()}
    paths = mandatory | {
        tuple(entry.prefix) + tuple(path)
        for entry in certificates.prefixes
        for path in entry.witnesses.values()
    }
    costs = {path: route_cost(state, path) for path in sorted(paths)}
    frontier = nondominated(costs.values())
    selected = mandatory | {
        path
        for path, cost in costs.items()
        if cost in frontier or path[0] == 227 or state.phase == Phase.ROAD_BUILDING
    }
    return [list(path) for path in sorted(selected)], dict(
        branches=certificates.branches,
        candidate_paths=len(paths),
        distinct_costs=len(set(costs.values())),
        frontier_costs=len(frontier),
        protected_old_routes=len(mandatory),
        selected_paths=len(selected),
    )


def card_only(state):
    """Synthetic zero-resource hand: card activation must enable road building."""
    child = state.copy()
    player = child.current_player
    child.bank += child.hands[player]
    child.hands[player] = 0
    return child


def bundle(state, paths, provenance):
    records = {}
    add_paths(records, state, paths, provenance)
    return records


def closed_bundles(bundles, count, tag):
    """Select entire root bundles, preserving every chosen root alternative.

    Hash-priority root selection is independent of models. Balanced source strata
    are round-robin; a root too large for the remaining budget is skipped whole.
    Repetition after selection is explicit. Return only numeric data/proofs.
    """
    from scripts.build_goal_curriculum import records_to_lessons

    groups = defaultdict(list)
    for key, stratum, records in bundles:
        groups[stratum].append((key, records))
    for group in groups.values():
        group.sort(key=lambda item: sha256(str(item[0]).encode()).hexdigest())
    ordered = []
    for index in range(max(map(len, groups.values()), default=0)):
        ordered.extend(
            group[index] for _, group in sorted(groups.items()) if index < len(group)
        )
    selected, roots = {}, []
    for key, records in ordered:
        if len(selected.keys() | records.keys()) > count:
            continue
        roots.append(key)
        for observation, record in records.items():
            if observation not in selected:
                selected[observation] = dict(
                    record, wins=record["wins"].copy(), proof=list(record["proof"])
                )
            else:
                row = selected[observation]
                row["wins"] |= record["wins"]
                row["proof"].extend(p for p in record["proof"] if p not in row["proof"])
                row["action"] = int(np.flatnonzero(row["wins"])[0])
    rows = [selected[key] for key in sorted(selected)]
    if not rows:
        raise ValueError("no complete root bundle fits the row allowance")
    repeated = [rows[i % len(rows)] for i in range(count)]
    return (
        records_to_lessons(repeated, tag),
        [r["proof"] for r in repeated],
        dict(unique=len(rows), repeated=count - len(rows), roots=roots),
    )


class PhaseReservoir:
    """Bounded deterministic phase/source quotas with no gameplay RNG draws."""

    def __init__(self, quotas):
        self.quotas = dict(quotas)
        if (
            not self.quotas
            or any(
                phase not in ORDINARY_QUOTAS
                or type(count) is not int
                or not 2 <= count <= 4096
                or count % 2
                for phase, count in self.quotas.items()
            )
            or sum(self.quotas.values()) > 8192
        ):
            raise ValueError("finite even ordinary phase quotas required")
        self.heaps, self.rows = defaultdict(list), defaultdict(dict)

    def add(self, request, label, info):
        if request.phase not in self.quotas:
            return
        group = (request.phase, info["source"])
        quota = self.quotas[request.phase] // 2
        # Diverse hands, not many copies of the same discard pattern.
        identity = (
            bytes(request.discard_hand)
            if request.discard_hand is not None
            else request.observation.tobytes()
        )
        key = sha256(identity).hexdigest()
        priority = int(key, 16)
        rows, heap = self.rows[group], self.heaps[group]
        if (
            key in rows
            or quota == 0
            or (len(rows) == quota and priority >= -heap[0][0])
        ):
            return
        rows[key] = (request, label, info)
        heappush(heap, (-priority, key))
        if len(rows) > quota:
            _, removed = heappop(heap)
            del rows[removed]

    def lessons(self):
        records = []
        for phase in self.quotas:
            for source in ("reference", "learner"):
                group = self.rows[phase, source]
                if len(group) != self.quotas[phase] // 2:
                    raise ValueError(
                        f"insufficient {phase.name}/{source}: {len(group)}"
                    )
                records.extend(group[key] for key in sorted(group))
        return ordinary_lessons(records)


def ordinary_lessons(records):
    observations, masks, actions, phases, provenance = [], [], [], [], []
    discard_rows, hands, counts = [], [], []
    for request, label, info in records:
        observations.append(request.observation)
        masks.append(
            request.mask if request.mask is not None else np.zeros(ACTION_DIM, np.bool_)
        )
        actions.append(-1 if request.mask is None else label)
        phases.append(int(request.phase))
        provenance.append(info)
        if request.mask is None:
            discard_rows.append(len(actions) - 1)
            hands.append(request.discard_hand)
            counts.append(label)
    arrays = [
        np.asarray(observations, np.float32),
        np.asarray(masks, np.bool_),
        np.asarray(actions, np.int16),
        np.asarray(phases, np.int8),
        np.asarray(discard_rows, np.int32),
        np.asarray(hands, np.int8).reshape(-1, 5),
        np.asarray(counts, np.int8).reshape(-1, 5),
        np.zeros((len(discard_rows), 5), np.float32),
    ]
    for array in arrays:
        array.flags.writeable = False
    data = Demonstrations(
        *arrays[:4], Discards(*arrays[4:]), VERSION + ":public-heuristic"
    )
    wins = np.zeros((len(data), ACTION_DIM), np.bool_)
    wins.flags.writeable = False
    result = TacticalLessons(data, wins)
    result.validate()
    return result, provenance


def source_role(game, actors):
    """Return reference flag, player count, learner seat and actor index.

    Reference and learner games advance separate counters. Sharing one counter
    left three-player seat 0 without any learner games.
    """
    reference = game % 3 == 0
    index = game // 3 if reference else game - game // 3 - 1
    players, rotation = 3 + index % 2, index // 2
    return reference, players, (rotation // actors) % players, rotation % actors


def collect_ordinary(
    actors, *, seed, games, quotas=None, on_game=None, check_stop=None
):
    """Frozen learner/reference trajectories; teacher receives Decision only.

    1/3 reference games collect all seats; 2/3 learner games collect only the
    designated neural seat. Every label uses the unchanged tactical-v2 public
    heuristic. They are reviewable imitation suggestions, not optimality proofs.
    """
    if (
        type(seed) is not int
        or type(games) is not int
        or not 1 <= games <= 512
        or not 0 <= seed <= 2**32 - games
        or not 1 <= len(actors) <= 8
        or not all(callable(actor) for actor in actors)
    ):
        raise ValueError("bounded source games, board seeds and actors required")
    reservoir = PhaseReservoir(ORDINARY_QUOTAS if quotas is None else quotas)
    episodes, early = [], []
    for game in range(games):
        if check_stop is not None:
            check_stop()
        board_seed = seed + game
        reference, players, seat, actor_index = source_role(game, len(actors))
        actor = actors[actor_index]
        env = CatanEnv(max_actions=5000)
        request = env.reset(board_seed, n_players=players)
        streams = [
            Random(f"route-ordinary-v1:{board_seed}:{p}") for p in range(players)
        ]
        trace, accepted = [], 0
        while request is not None:
            collect = reference or request.player == seat
            if collect and (request.mask is None or request.mask.sum() > 1):
                label = tactical_policy(request, Random(0))
                info = dict(
                    seed=board_seed,
                    players=players,
                    seat=request.player,
                    step=env.actions,
                    source="reference" if reference else "learner",
                    actor=actor_index,
                    learner_seat=seat,
                    phase=request.phase.name,
                )
                reservoir.add(request, label, info)
                if request.phase == Phase.MAIN and accepted < 3:
                    state = env.snapshot()
                    paths = development_paths(state)
                    if paths:
                        early.append(
                            (
                                sha256(request.observation.tobytes()).hexdigest(),
                                "early",
                                bundle(state, paths, dict(info, budget=False)),
                            )
                        )
                        accepted += 1
            if not reference and request.player == seat:
                choice = actor((request,), (streams[request.player],))[0].action
            else:
                choice = greedy_policy(request, streams[request.player])
            trace.append(
                list(map(int, choice))
                if isinstance(choice, (tuple, list, np.ndarray))
                else int(choice)
            )
            env.step(choice, player=request.player)
            request = env.decision()
        episode = dict(
            seed=board_seed,
            players=players,
            learner_seat=seat,
            source="reference" if reference else "learner",
            actor=actor_index,
            actions=env.actions,
            terminated=env.terminated,
            truncated=env.truncated,
            fingerprint=sha256(
                repr([_fingerprint(env._state, stream) for stream in streams]).encode()
            ).hexdigest(),
            trace=trace,
        )
        episodes.append(episode)
        if on_game is not None:
            on_game(episode)
    lessons, provenance = reservoir.lessons()
    return lessons, provenance, episodes, early
