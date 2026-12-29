"""Simulated lessons use only what a seat could know, repeat exactly and count turns."""
# ruff: noqa: E402

from copy import copy
from random import Random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from catan import engine as e
from catan.state import Phase, new_game
from learning import tracked
from rl.actions import action_mask
from rl.encoding import FlatEncoder
from rl.hand_tracking import HandBelief
from scripts import simulated_lessons as sl
from scripts.decision_losses import redeal
from scripts.opening_search import SETUP, BoardFacts, greedy_action


def bot(seed=5):
    return tracked.TrackedActorCritic(16, seed=seed, node_width=8).eval()


def opening(seed, players):
    state, spots = new_game(seed, players), []
    facts = BoardFacts(state.board)
    while state.phase in SETUP:
        action = greedy_action(state, facts)
        if state.phase == Phase.SETUP_SETTLEMENT:
            spots.append(action.vertex)
        e.apply_action_inplace(state, action)
    return spots


@pytest.fixture(scope="module")
def practice():
    """Positions from two games with an untrained bot, one of each table kind."""
    result = []
    for seed, players, seat, improved in ((71, 3, 1, {0, 2}), (72, 4, 3, set())):
        spots = opening(seed, players)
        result.append(
            (
                {seat, *improved},
                sl.practice_game(bot(), seed, players, seat, spots, 0, improved, 5),
            )
        )
    return result


def run(state, belief, improved, facts, encoder, *, count=2, horizons=(1, 2), **more):
    return sl.simulate(
        state,
        facts,
        belief,
        improved,
        "test",
        count,
        horizons,
        encoder,
        sl.scorer(bot()),
        **more,
    )


def test_recorded_positions_are_real_choices_of_the_bot(practice):
    for improved, (facts, encoder, kept, seen) in practice:
        assert len(kept) == min(5, seen)
        for state, belief, row, mask, chances in kept:
            assert state.current_player == belief.observer
            assert state.phase not in (Phase.DISCARD, Phase.SETUP_SETTLEMENT)
            assert np.array_equal(mask, action_mask(state)) and mask.sum() > 1
            again = np.empty_like(row)
            sl.observe(state, belief, encoder, again)
            assert np.array_equal(row, again)
            assert not chances[~mask].any() and chances.sum() == pytest.approx(1)


def test_simulations_repeat_and_leave_the_position_alone(practice):
    improved, (facts, encoder, kept, _) = practice[0]
    for state, belief, *_ in kept[:2]:
        before, rng = state.copy(), state.rng.getstate()
        hands = belief.hands.copy()
        options, values = run(state, belief, improved, facts, encoder)
        assert np.array_equal(
            values, run(state, belief, improved, facts, encoder)[1], equal_nan=True
        )
        assert state == before and state.rng.getstate() == rng
        assert np.array_equal(belief.hands, hands)
        assert options == list(e.legal_actions(state))
        assert values.shape == (len(options), 2, 2)
        assert np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()


def test_simulations_never_depend_on_hidden_cards(practice):
    changed = 0
    for improved, (facts, encoder, kept, _) in practice:
        for state, belief, *_ in kept[-2:]:
            other = redeal(state.copy(), belief.observer, Random(9), belief)
            other.rng = Random("different dice")
            changed += other != state
            assert np.array_equal(
                run(state, belief, improved, facts, encoder, count=1)[1],
                run(other, belief, improved, facts, encoder, count=1)[1],
            )
    assert changed


def test_horizons_are_the_starts_of_the_seats_own_next_turns(practice, monkeypatch):
    marks = []
    monkeypatch.setattr(
        sl, "observe", lambda state, belief, encoder, out: marks.append(state.copy())
    )
    for improved, (facts, encoder, kept, _) in practice:
        for state, belief, *_ in kept:
            seat, turns = belief.observer, []
            game, memory = state.copy(), copy(belief)
            end_turn = e.apply_action_inplace

            def watch(position, action):
                if isinstance(action, e.EndTurnAction):
                    turns.append(position.current_player)
                return end_turn(position, action)

            marks.clear()
            rows = np.empty((2, sl.TRACKED_OBS_DIM), dtype=np.float32)
            with monkeypatch.context() as patch:
                patch.setattr(e, "apply_action_inplace", watch)
                reached, winner = sl.play_on(
                    game,
                    facts,
                    memory,
                    improved,
                    (1, 2),
                    encoder,
                    rows,
                    away=state.phase in SETUP,
                )
            assert len(marks) == reached
            for mark in marks:
                assert (mark.phase, mark.current_player) == (Phase.ROLL, seat)
            if reached == 2:  # Two full rounds, minus the setup seat order.
                assert winner is None
                own = turns.count(seat)
                assert own == (1 if state.phase in SETUP else 2)


def test_playing_a_card_before_the_roll_is_not_a_new_turn():
    state = new_game(5, 3)
    facts = BoardFacts(state.board)
    while state.phase in SETUP:
        e.apply_action_inplace(state, greedy_action(state, facts))
    seat = state.current_player
    state.development[seat, 0] += 1
    state.development_deck[0] -= 1
    belief = HandBelief(state.hands, seat)
    e.apply_action_inplace(state, e.KnightAction())
    rows = np.zeros((1, sl.TRACKED_OBS_DIM), dtype=np.float32)
    game = state.copy()
    reached, _ = sl.play_on(
        game,
        facts,
        belief,
        {seat},
        (1,),
        FlatEncoder(state.board),
        rows,
        away=False,
    )
    assert reached == 1 and game.phase == Phase.ROLL
    assert game.current_player == seat and game.development_used == 0


def test_finished_games_count_as_won_or_lost(practice):
    improved, (facts, encoder, kept, _) = practice[1]
    state, belief, *_ = kept[-1]
    _, values = run(
        state, belief, improved, facts, encoder, count=4, horizons=(1, 400), to_end=True
    )
    assert set(np.unique(values[..., 2])) <= {0, 1}
    # No game lasts 400 turns, so that column already holds the results.
    assert np.array_equal(values[..., 1], values[..., 2])
    memory = belief.hands.copy()
    short = run(state, belief, improved, facts, encoder, count=4, horizons=(1,))[1]
    assert np.array_equal(short[..., 0], values[..., 0])
    assert np.array_equal(memory, belief.hands)


def test_every_seat_and_table_gets_lessons_from_separate_boards():
    class Boards:
        full = {p: list(range(p * 1000, p * 1000 + 40)) for p in (3, 4)}
        solo = {
            (p, s): list(range(p * 10000 + s * 100, p * 10000 + s * 100 + 40))
            for p in (3, 4)
            for s in range(p)
        }

        @staticmethod
        def take(games, start, count):
            return [games[start]], [None]

    config, seen = sl.LessonConfig(held_out_boards=8), {}
    for held_out in (False, True):
        jobs = [sl.lesson_job(config, Boards, g, held_out) for g in range(3000)]
        assert len({j[3:4] + j[5:] + j[:3] for j in jobs}) == len(jobs)
        counts = {}
        for kind, players, seat, *_ in jobs:
            counts[kind, players, seat] = counts.get((kind, players, seat), 0) + 1
        assert len(counts) == 14 and min(counts.values()) >= 180
        seen[held_out] = {j[3] for j in jobs}
    assert not seen[False] & seen[True]


def test_lessons_are_saved_once_and_read_back(tmp_path, monkeypatch):
    model = bot()
    tracked.save(model, tmp_path / "bot.pt")
    spots = opening(71, 3)
    monkeypatch.setattr(sl, "lesson_job", lambda *a: ("greedy", 3, 1, 71, spots, a[2]))
    config = sl.LessonConfig(positions=2, count=2)
    job = (str(tmp_path / "bot.pt"), config, 7, ("greedy", 3, 1, 71, spots, 7))
    rows = sl.lesson(job)
    assert len(rows) == 2
    for observation, mask, early, values, own, noise, *_ in rows:
        for average in (early, values):
            assert (average[~mask] == 0).all() and (average >= 0).all()
        assert noise >= 0
        with torch.inference_mode():
            logits = model.policy_logits(torch.from_numpy(observation[None]))[0]
        legal = torch.from_numpy(mask)
        assert np.allclose(own[mask], logits[legal].log_softmax(0), atol=1e-4)
    columns = {
        name: np.asarray(column, dtype=kind)
        for (name, kind), column in zip(sl.COLUMNS, zip(*rows), strict=True)
    }
    for chunk in (0, 1):
        np.savez_compressed(tmp_path / f"lessons-{chunk:05}.npz", **columns)
    data = sl.read(tmp_path)
    assert list(data) == [name for name, _ in sl.COLUMNS]
    assert np.array_equal(data["values"][2:], columns["values"])
