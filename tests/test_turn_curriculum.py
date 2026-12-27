"""Positive bounded proofs differ from whole-turn competence."""

from random import Random

import numpy as np
import pytest

from catan.engine import apply_action, winner
from catan.state import Phase
from catan.validation import assert_invariants, _fingerprint
from rl.actions import indexed_action
from rl.collector import PolicySample, ReferencePolicy
from scripts.tactical_positions import make_position, engine_targets
from scripts.turn_curriculum import winning_prefixes, play_turn


@pytest.fixture(scope="module")
def source():
    return make_position(4280000043, 3, 1, "road_building_win")[0]


def scripted(indices):
    steps = iter(indices)

    def policy(decisions, rngs):
        assert len(decisions) == len(rngs) == 1
        assert not hasattr(decisions[0], "state")
        return (PolicySample(next(steps), 0.0),)

    return policy


def test_alternate_paid_route_passes_whole_turn_goal(source):
    before = _fingerprint(source, Random(19))
    old, _, _ = engine_targets(source)
    # This historical diagnosis deliberately follows a route outside the old
    # preferred free-road certificate, yet wins with two further paid roads.
    result = play_turn(source, scripted([227, 24, 33, 39, 40]))
    assert result["outcome"] == "win" and result["own_vp"] == 10
    assert len(result["actions"]) == 5
    free = apply_action(source, indexed_action(source, 227))
    assert old[227] and not engine_targets(free)[0][24]
    assert _fingerprint(source, Random(19)) == before


def test_connected_certificates_include_paid_alternatives_and_valid_witnesses(source):
    before = source.copy()
    result = winning_prefixes(source, max_actions=3)
    assert not result.exhausted and result.prefixes[0].depth == 0
    root = result.prefixes[0]
    assert root.targets[227] and root.targets[:72].any()
    assert any(row.depth > 0 for row in result.prefixes)
    for row in result.prefixes:
        assert row.targets.dtype == np.bool_
        assert not row.targets.flags.writeable
        for index, witness in row.witnesses.items():
            state = row.state.copy()
            assert witness[0] == index and row.targets[index]
            for choice in witness:
                state = apply_action(state, indexed_action(state, choice))
                assert_invariants(state)
            assert winner(state) == source.current_player
    assert source == before


def test_exhausted_search_is_explicit_not_a_negative_label(source):
    result = winning_prefixes(source, max_branches=1)
    assert result.branches == 1 and result.exhausted
    with pytest.raises(ValueError):
        winning_prefixes(source, max_actions=True)
    with pytest.raises(ValueError):
        winning_prefixes(source, max_branches=20000)


def test_turn_end_and_action_cap_are_distinct(source):
    assert play_turn(source, scripted([219]))["outcome"] == "turn_ended"
    assert play_turn(source, scripted([227]), max_actions=1)["outcome"] == "action_cap"
    with pytest.raises(ValueError):
        play_turn(source, scripted([]), max_actions=0)


def test_roll_seven_and_complete_manual_discard_are_supported(source):
    state = source.copy()
    state.phase, state.last_roll = Phase.ROLL, None
    state.rng.seed(1)  # Engine rolls 2+5: explicit discards before robber move.
    before = state.copy()
    calls = 0
    fallback = ReferencePolicy("greedy")

    def choose(decisions, rngs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return (PolicySample(220, 0.0),)
        return fallback(decisions, rngs)

    result = play_turn(state, choose, max_actions=32)
    assert result["actions"][0] == 220
    assert any(isinstance(action, tuple) for action in result["actions"])
    assert result["outcome"] in ("win", "turn_ended", "action_cap")
    assert state == before
