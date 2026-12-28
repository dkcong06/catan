"""Mid-game simulations use only what the deciding seat can see."""

from random import Random

import numpy as np
import pytest

from catan import engine as e
from catan.state import Phase, new_game
from catan.validation import assert_invariants
from rl.encoding import encode_flat
from scripts.decision_losses import actor, compare, kind, options, redeal, summarize
from scripts.opening_search import SETUP, BoardFacts, greedy_action


def positions(seed, players, seat):
    state = new_game(seed, players)
    facts = BoardFacts(state.board)
    while state.phase != Phase.GAME_OVER:
        action = greedy_action(state, facts)
        if actor(state) == seat and state.phase not in SETUP:
            yield state, facts, action
        e.apply_action_inplace(state, action)


@pytest.mark.parametrize("players", [3, 4])
def test_redeal_keeps_every_public_fact_and_the_seats_own_view(players):
    changed_hands = changed_cards = 0
    for seed in range(6):
        seat = seed % players
        for n, (state, _, _) in enumerate(positions(7_100_000 + seed, players, seat)):
            if n % 5:
                continue
            copy = redeal(state.copy(), seat, Random(n))
            assert_invariants(copy)
            np.testing.assert_array_equal(
                encode_flat(copy, seat), encode_flat(state, seat)
            )
            assert copy.rng.getstate() == state.rng.getstate()
            changed_hands += not np.array_equal(copy.hands, state.hands)
            changed_cards += not np.array_equal(copy.development, state.development)
    assert changed_hands > 20 and changed_cards > 5


def test_redeal_is_independent_of_the_hidden_truth():
    for state, _, _ in positions(7_200_001, 4, 1):
        if state.development[[0, 2, 3]].sum() >= 2:
            break
    other = redeal(state.copy(), 1, Random("another hidden world"))
    a, b = (redeal(s.copy(), 1, Random(5)) for s in (state, other))
    np.testing.assert_array_equal(a.hands, b.hands)
    np.testing.assert_array_equal(a.development, b.development)
    np.testing.assert_array_equal(a.vp, b.vp)


def test_options_are_legal_unique_and_start_with_greedy():
    kinds = set()
    for seed in range(4):
        for state, _, action in positions(7_300_000 + seed, 4, 2):
            found = options(state, action, Random(1))
            assert found[0] == action and len(set(found)) == len(found)
            for choice in found:
                e._validate_action(state, choice)
            if state.phase != Phase.DISCARD:
                assert set(found) == set(e.legal_actions(state))
            kinds.add(kind(state, action))
    assert {"discard", "robber_move", "main_end_turn", "main_trade"} <= kinds


def test_compare_is_repeatable_and_leaves_the_game_untouched():
    for state, facts, action in positions(7_400_003, 3, 0):
        if state.phase == Phase.MAIN and len(options(state, action, Random(0))) > 2:
            break
    before = state.copy()
    result = compare(state, facts, 0, "x", rounds=(4, 4), fresh=6)
    assert state == before
    assert result == compare(state, facts, 0, "x", rounds=(4, 4), fresh=6)
    assert result["choices"] == len(options(state, action, Random(0)))
    if result["best"] == result["greedy"]:
        assert result["gain"] == 0


def test_summary_weights_each_sampled_decision_by_its_frequency():
    def role(seed, **kinds):
        return dict(key=[seed, 3, 0], won=True, kinds=kinds)

    def item(count, gain, best="b"):
        return dict(count=count, gain=gain, best=best, greedy="a", better="road")

    result = summarize(
        [role(1, x=item(10, 0.02)), role(2, x=item(4, 0.0, "a")), role(3)]
    )["kinds"]["x"]
    assert result["lost_per_game"] == round(0.2 / 3, 4)
    assert result["examined"] == 2 and result["changed"] == 0.5
    assert result["instead"] == {"road": [1, round(0.2 / 3, 4)]}
