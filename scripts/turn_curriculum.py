"""Offline bounded win certificates and goal-aligned complete-turn inspection.

The search proves positive targets only. Unlisted actions can still win through
longer plans, trades or chance. No search or privileged state enters a policy.
"""

from dataclasses import dataclass
from random import Random

import numpy as np

from catan.actions import (
    CityAction,
    EndTurnAction,
    KnightAction,
    RoadAction,
    RoadBuildingAction,
    SettlementAction,
)
from catan.engine import apply_action, legal_actions, winner
from catan.state import Phase
from rl.actions import ACTION_DIM, action_index, indexed_action
from rl.collector import ReferencePolicy
from rl.encoding import FlatEncoder
from rl.env import CatanEnv

TARGET_VERSION = "deterministic-build-prefix-v2"
_BUILDS = (RoadAction, RoadBuildingAction, SettlementAction, CityAction, KnightAction)


@dataclass(slots=True)
class WinningPrefix:
    state: object
    targets: np.ndarray
    witnesses: dict
    depth: int
    prefix: tuple


@dataclass(slots=True)
class Certificates:
    prefixes: list
    branches: int
    exhausted: bool
    max_actions: int


def winning_prefixes(state, *, max_actions=3, max_branches=4096):
    """Return root/all visited winning successors, including paid-road plans.

    Explore legal deterministic builds/cards to the fixed depth/node ceiling.
    Stop at any change of phase outside MAIN/free roads or change of turn. Each
    positive is backed by an executable winning witness; budget exhaustion is
    explicit and never a proof that another action loses. Source/RNG untouched.
    """
    if (
        type(max_actions) is not int
        or not 1 <= max_actions <= 4
        or type(max_branches) is not int
        or not 1 <= max_branches <= 16384
    ):
        raise ValueError("bounded integer certificate limits required")
    player = state.current_player
    prefixes, branches, exhausted = [], 0, False

    def visit(source, depth, prefix):
        nonlocal branches, exhausted
        targets = np.zeros(ACTION_DIM, np.bool_)
        witnesses = {}
        if depth == max_actions:
            return targets, witnesses
        for action in legal_actions(source):
            if not isinstance(action, _BUILDS):
                continue
            if branches >= max_branches:
                exhausted = True
                break
            branches += 1
            child = apply_action(source, action)
            index = action_index(source, action)
            path = None
            if winner(child) == player:
                path = [index]
            elif child.current_player == player and child.phase in (
                Phase.MAIN,
                Phase.ROAD_BUILDING,
            ):
                following, paths = visit(child, depth + 1, prefix + (index,))
                if following.any():
                    path = [index] + paths[int(np.flatnonzero(following)[0])]
            if path is not None:
                targets[index] = True
                witnesses[index] = path
        if targets.any():
            targets.flags.writeable = False
            prefixes.append(WinningPrefix(source, targets, witnesses, depth, prefix))
        return targets, witnesses

    visit(state, 0, ())
    # Root first, then shallow successors, stable engine traversal within depth.
    prefixes.sort(key=lambda entry: entry.depth)
    return Certificates(prefixes, branches, exhausted, max_actions)


def play_turn(state, policy, *, seed=0, max_actions=32):
    """Grade the actual goal, not agreement with a chosen certificate.

    Policy receives public Decision objects and its own RNG only. All legal
    actions, including trades/chance subphases, remain available. Fixed source
    engine RNG is copied independently for each trial. An action ceiling is
    distinct from ending the turn without winning.
    """
    if type(max_actions) is not int or not 1 <= max_actions <= 128:
        raise ValueError("turn action limit must be in 1..128")
    env = CatanEnv(max_actions=max_actions)
    env._state = state.copy()
    env._encoder = FlatEncoder(state.board)
    env._zeros = (0.0,) * state.n_players
    player = state.current_player
    reference = ReferencePolicy("greedy")
    rng, choices = Random(seed), []
    for _ in range(max_actions):
        request = env.decision()
        callback = policy if request.player == player else reference
        sample = callback((request,), (rng,))[0]
        action = sample.action
        ended = request.mask is not None and isinstance(
            indexed_action(env._state, action), EndTurnAction
        )
        env.step(action, player=request.player)
        choices.append(action)
        source = env._state
        if winner(source) is not None:
            return dict(
                outcome="win" if winner(source) == player else "other_win",
                actions=choices,
                own_vp=int(source.vp[player]),
            )
        if ended or source.current_player != player:
            return dict(
                outcome="turn_ended", actions=choices, own_vp=int(source.vp[player])
            )
    return dict(outcome="action_cap", actions=choices, own_vp=int(source.vp[player]))
