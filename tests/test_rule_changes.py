"""Rule changes stay legal, restore the state, and use only public facts."""

from random import Random

import pytest

from catan import engine as e
from catan.state import Phase, new_game
from scripts.decision_losses import actor, redeal
from rl.hand_tracking import HandBelief
from scripts.opening_search import SETUP, BoardFacts, greedy_action
from scripts.rule_changes import CHANGES, changed_action, play


@pytest.mark.parametrize(
    "changes",
    [
        (),
        *((name,) for name in CHANGES),
        tuple(name for name in CHANGES if "peek" not in name),
    ],
)
def test_changes_are_legal_public_and_actually_change_play(changes):
    differs = 0
    rare = any("monopoly" in name for name in changes)
    for seed in range(16 if rare else 4):
        seat = seed % 4
        state = new_game(7_600_000 + seed, 4)
        facts, belief = BoardFacts(state.board), None
        for n in range(4000):
            if state.phase == Phase.GAME_OVER:
                break
            action = greedy = greedy_action(state, facts)
            if belief is None and state.phase not in SETUP:
                belief = HandBelief(state.hands, seat)
            if actor(state) == seat and state.phase not in SETUP:
                before = state.copy()
                hands = belief.expected()
                action = changed_action(state, facts, changes, hands)
                assert state == before
                e._validate_action(state, action)
                if n % 7 == 0 and not any("peek" in name for name in changes):
                    hidden = redeal(state.copy(), seat, Random(n))
                    assert changed_action(hidden, facts, changes, hands) == action
                differs += action != greedy
            player, held = actor(state), state.hands.copy()
            e.apply_action_inplace(state, action)
            if belief is not None:
                belief.update(action, player, held, state.hands)
        assert state.phase == Phase.GAME_OVER
    assert (differs > 0) == bool(changes)


def test_play_without_changes_is_exactly_greedy():
    for seed in range(3):
        a, b = (new_game(7_650_000 + seed, 3) for _ in range(2))
        facts = BoardFacts(a.board)
        play(a, facts, 1, ())
        while b.phase != Phase.GAME_OVER:
            e.apply_action_inplace(b, greedy_action(b, facts))
        assert a == b
