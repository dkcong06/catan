"""Work out opponents' resource cards by watching the game.

Dice income, costs, bank trades, discards and Year of Plenty all pass through the
public bank, and Monopoly hands cards over openly. The one hidden event is a steal
between two other seats. HandBelief keeps every hand combination that is still
possible with its exact probability, and later payments rule combinations out.

Behavior is not used as evidence: a seat that skips an affordable building tells a
careful player something, but this tracker ignores it.
"""

from dataclasses import dataclass, replace

import numpy as np

from catan.actions import DiscardAction
from catan.engine import MonopolyAction, StealAction
from catan.state import Phase
from rl.actions import indexed_action
from rl.encoding import OBS_DIM, decision_player
from rl.env import REWARD_SCHEME, CatanEnv

TRACKED_OBS_DIM = OBS_DIM + 15
TRACKED_SCHEMA_VERSION = 5


class HandBelief:
    """One observer's exact distribution over all hands, streamed by event."""

    def __init__(self, hands, observer, limit=4000):
        # Setup grants are public, so any position before the first roll is exact.
        self.observer, self.limit = observer, limit
        self.hands = np.array(hands, dtype=np.int16)[None]
        self.weights = np.ones(1)

    def update(self, action, player, before, after):
        """Apply one action from the hands around it, using only what observers see.

        before and after are the true hands. For a steal between other seats only
        the seats involved are read, never the card.
        """
        if isinstance(action, StealAction):
            victim = action.victim
            total = int(self.hands[0, victim].sum())  # Hand sizes are always known.
            if not total:
                return
            hidden = self.observer not in (player, victim)
            kinds = (
                range(5) if hidden else np.flatnonzero(before[victim] != after[victim])
            )
            hands, weights = [], []
            for card in kinds:
                chance = self.hands[:, victim, card] / total
                rows = chance > 0
                moved = self.hands[rows].copy()
                moved[:, victim, card] -= 1
                moved[:, player, card] += 1
                hands.append(moved)
                weights.append(self.weights[rows] * chance[rows])
            self._keep(np.concatenate(hands), np.concatenate(weights), merge=hidden)
            return
        change = np.asarray(after, dtype=np.int16) - before
        if not change.any():
            return
        hands = self.hands + change
        possible = (hands >= 0).all((1, 2))
        if isinstance(action, MonopolyAction):  # Everyone else shows zero left.
            others = np.arange(hands.shape[1]) != player
            possible &= ~hands[:, others, action.resource].any(1)
        self._keep(hands[possible], self.weights[possible], merge=False)

    def _keep(self, hands, weights, *, merge):
        if not len(hands):
            raise RuntimeError("no possible hands match the public history")
        if merge and len(hands) > 1:
            flat, group = np.unique(
                hands.reshape(len(hands), -1), axis=0, return_inverse=True
            )
            hands = flat.reshape(-1, *hands.shape[1:])
            weights = np.bincount(group.reshape(-1), weights)
            if len(hands) > self.limit:  # Drop only the least likely combinations.
                kept = np.sort(np.argsort(-weights, kind="stable")[: self.limit])
                hands, weights = hands[kept], weights[kept]
        self.hands, self.weights = hands, weights / weights.sum()

    def sample(self, rng):
        """One full set of hands, drawn with the caller's random.Random."""
        if len(self.weights) == 1:
            return self.hands[0]
        row = np.searchsorted(np.cumsum(self.weights), rng.random(), side="right")
        return self.hands[min(int(row), len(self.weights) - 1)]

    def expected(self):
        """Average count of each card in each hand."""
        if len(self.weights) == 1:
            return self.hands[0].astype(np.float64)
        shape = self.hands.shape
        return (self.weights @ self.hands.reshape(shape[0], -1)).reshape(shape[1:])


def tracked_features(belief, hands=None):
    """Expected cards of up to three opponents, clockwise, with four cards as one."""
    hands = belief.expected() if hands is None else hands
    seat = belief.observer
    players = len(hands)
    result = np.zeros((3, 5), dtype=np.float32)
    result[: players - 1] = hands[[(seat + i) % players for i in range(1, players)]] / 4
    return result.reshape(-1)


class TrackedEnv(CatanEnv):
    """CatanEnv whose observations end with the seat's own tracked opponent hands.

    observer limits tracking to one seat; other seats then see zeros there. The
    first 1505 values and all game behavior are unchanged.
    """

    __slots__ = ("observer", "_beliefs")
    observation_dim = TRACKED_OBS_DIM
    observation_schema = TRACKED_SCHEMA_VERSION

    def __init__(self, *, observer=None, max_actions=5000):
        super().__init__(max_actions=max_actions)
        self.observer, self._beliefs = observer, {}

    def reset(self, seed=None, *, n_players=4):
        super().reset(seed, n_players=n_players)
        seats = range(n_players) if self.observer is None else (self.observer,)
        self._beliefs = {seat: HandBelief(self._state.hands, seat) for seat in seats}
        return self.decision()

    def _extend(self, base, player):
        result = np.zeros(TRACKED_OBS_DIM, dtype=np.float32)
        result[:OBS_DIM] = base
        if player in self._beliefs:
            result[OBS_DIM:] = tracked_features(self._beliefs[player])
        return result

    def decision(self):
        request = super().decision()
        if request is None:
            return None
        return replace(
            request, observation=self._extend(request.observation, request.player)
        )

    def observe(self, player=None, *, out=None):
        if out is not None:
            raise ValueError("tracked observations require owned storage")
        state = self._ready()
        if player is None:
            player = decision_player(state)
            player = state.current_player if player is None else player
        return self._extend(super().observe(player), player)

    def step(self, action, *, player):
        state = self._ready()
        before = state.hands.copy()
        choice = (
            DiscardAction(player, action)
            if state.phase == Phase.DISCARD
            else indexed_action(state, action)
        )
        result = super().step(action, player=player)
        for belief in self._beliefs.values():
            belief.update(choice, player, before, state.hands)
        return result


@dataclass(frozen=True, slots=True)
class TrackedEnvFactory:
    observer: int | None = None
    observation_dim = TRACKED_OBS_DIM
    observation_schema = TRACKED_SCHEMA_VERSION
    reward_scheme = REWARD_SCHEME

    def for_observer(self, seat):
        """Evaluation tracks hands only for its candidate seat."""
        return replace(self, observer=seat)

    def __call__(self, *, max_actions):
        return TrackedEnv(observer=self.observer, max_actions=max_actions)
