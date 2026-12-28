"""The hand tracker is exact, never excludes the truth and never peeks."""

from collections import Counter
from fractions import Fraction
from random import Random

import numpy as np
import pytest

from catan import engine as e
from catan.state import Phase, new_game
from catan.validation import assert_invariants
from rl.encoding import encode_flat
from scripts.decision_losses import actor, redeal
from rl.hand_tracking import HandBelief
from scripts.opening_search import SETUP, BoardFacts, greedy_action


def random_action(state, rng):
    if state.phase == Phase.DISCARD:
        return greedy_action(state, BoardFacts(state.board))
    choices = list(e.legal_actions(state))
    return rng.choice(choices)


def game(seed, players, policy="greedy"):
    state, rng = new_game(seed, players), Random(seed)
    facts = BoardFacts(state.board)
    for _ in range(1500):
        if state.phase == Phase.GAME_OVER:
            return
        wild = policy == "random" and state.phase not in SETUP
        action = random_action(state, rng) if wild else greedy_action(state, facts)
        before, player = state.copy(), actor(state)
        e.apply_action_inplace(state, action)
        yield before, action, player, state


@pytest.mark.parametrize("policy", ["greedy", "random"])
@pytest.mark.parametrize("players", [3, 4])
def test_truth_stays_possible_and_public_totals_always_match(players, policy):
    actions = Counter()
    for seed in range(3):
        beliefs = [HandBelief(np.zeros((players, 5)), p) for p in range(players)]
        for before, action, player, after in game(8_100_000 + seed, players, policy):
            actions[type(action).__name__] += 1
            for seat, belief in enumerate(beliefs):
                belief.update(action, player, before.hands, after.hands)
                hands = belief.hands
                assert (hands == after.hands).all((1, 2)).any()
                assert (hands.sum(2) == after.hands.sum(1)).all()
                assert (hands.sum(1) == after.hands.sum(0)).all()
                assert (hands[:, seat] == after.hands[seat]).all()
                assert belief.weights.sum() == pytest.approx(1)
    assert actions["StealAction"] > 10 and actions["BankTradeAction"] > 5


def test_probabilities_match_exact_enumeration():
    """An independent exact oracle over ordered hands and rational weights."""
    checked = 0
    for seed in range(3):
        belief, oracle = HandBelief(np.zeros((4, 5)), 0), {((0,) * 5,) * 4: Fraction(1)}
        for before, action, player, after in game(8_200_000 + seed, 4):
            belief.update(action, player, before.hands, after.hands)
            new = Counter()
            for hands, weight in oracle.items():
                if isinstance(action, e.StealAction):
                    total = sum(hands[action.victim])
                    for card in range(5):
                        count = hands[action.victim][card]
                        if 0 in (player, action.victim) and (
                            before.hands[0, card] == after.hands[0, card]
                        ):
                            continue
                        if count:
                            moved = [list(h) for h in hands]
                            moved[action.victim][card] -= 1
                            moved[player][card] += 1
                            key = tuple(map(tuple, moved))
                            new[key] += weight * Fraction(count, total)
                else:
                    change = (after.hands - before.hands).tolist()
                    moved = tuple(
                        tuple(a + b for a, b in zip(*rows))
                        for rows in zip(hands, change)
                    )
                    shown = not isinstance(action, e.MonopolyAction) or all(
                        moved[p][action.resource] == 0 for p in range(4) if p != player
                    )
                    if shown and min(map(min, moved)) >= 0:
                        new[moved] += weight
            total = sum(new.values())
            oracle = {hands: weight / total for hands, weight in new.items()}
            if len(oracle) > 400:
                break
            if len(oracle) > 1:
                checked += 1
                found = {
                    tuple(map(tuple, h.tolist())): w
                    for h, w in zip(belief.hands, belief.weights)
                }
                assert found.keys() == oracle.keys()
                assert all(
                    found[k] == pytest.approx(float(w)) for k, w in oracle.items()
                )
    assert checked > 50


def test_a_steal_between_others_does_not_reveal_the_card():
    before = np.array([[1, 0, 0, 0, 0], [2, 1, 0, 0, 0], [0, 0, 0, 0, 1]])
    beliefs = []
    for card in (0, 1):
        after = before.copy()
        after[1, card] -= 1
        after[2, card] += 1
        belief = HandBelief(before, 0)
        belief.update(e._STEALS[1], 2, before, after)
        beliefs.append(belief)
    for name in ("hands", "weights"):
        np.testing.assert_array_equal(*(getattr(b, name) for b in beliefs))
    np.testing.assert_allclose(sorted(beliefs[0].weights), [1 / 3, 2 / 3])
    draws = [beliefs[0].sample(Random(i))[2, 0] for i in range(3000)]
    assert abs(np.mean(draws) - 2 / 3) < 0.03
    np.testing.assert_allclose(beliefs[0].expected()[2], [2 / 3, 1 / 3, 0, 0, 1])


def test_tracked_redeals_are_valid_positions_with_the_same_view():
    belief = HandBelief(np.zeros((4, 5)), 2)
    for n, (before, action, player, after) in enumerate(game(8_300_001, 4)):
        belief.update(action, player, before.hands, after.hands)
        if after.phase in SETUP or after.phase == Phase.GAME_OVER or n % 9:
            continue
        if after.current_player != 2:
            continue
        copy = redeal(after.copy(), 2, Random(n), belief)
        assert_invariants(copy)
        np.testing.assert_array_equal(encode_flat(copy, 2), encode_flat(after, 2))
