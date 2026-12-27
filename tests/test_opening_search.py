"""Exact greedy playouts, fair simulation dice and resumable opening tests."""

from random import Random

import pytest

from catan import engine as e
from catan.state import Phase, new_game
from catan.validation import assert_invariants
from rl.actions import action_index
from rl.env import CatanEnv
from rl.policies import greedy_policy, random_policy
from scripts import opening_search as search
from scripts.opening_search import (
    BoardFacts,
    SearchConfig,
    branch,
    choose_settlement,
    example_keys,
    finish,
    greedy_action,
    job_keys,
    open_game,
    play_role,
    promising,
    read_records,
    run,
    summarize,
)

SMALL = SearchConfig(
    boards=1,
    by_pips=2,
    by_balance=1,
    rounds=(2, 2),
    replays=2,
    baseline_replays=2,
)


@pytest.mark.parametrize("noise", [0.0, 0.15, 0.5])
@pytest.mark.parametrize("players", [3, 4])
def test_state_reader_matches_greedy_policy_on_every_decision(players, noise):
    """Random moves reach cards, scarcity and layouts that greedy rarely visits."""
    phases, choices = set(), set()
    for seed in range(12):
        env, rng = CatanEnv(max_actions=1500), Random(seed)
        request = env.reset(7_100_000 + seed, n_players=players)
        facts = BoardFacts(env._state.board)
        while request is not None:
            expected = greedy_policy(request, rng)
            action = greedy_action(env._state, facts)
            if request.phase == Phase.DISCARD:
                assert (action.player, action.resources) == (request.player, expected)
            else:
                assert action_index(env._state, action) == expected
                choices.add(expected)
            phases.add(request.phase)
            if noise and rng.random() < noise:
                expected = random_policy(request, rng)
            env.step(expected, player=request.player)
            request = env.decision()
    assert phases == set(Phase) - {Phase.GAME_OVER}
    # Every card, a purchase, a bank trade, a road, a settlement and a city.
    assert {225, 226, 227} <= choices
    assert any(228 <= c < 233 for c in choices) and any(c >= 233 for c in choices)
    assert any(199 <= c < 219 for c in choices) and any(c < 72 for c in choices)


def test_playout_reaches_the_same_result_as_the_environment():
    env, rng = CatanEnv(), Random(0)
    request = env.reset(7_200_001, n_players=4)
    while request is not None:
        env.step(greedy_policy(request, rng), player=request.player)
        request = env.decision()
    state = new_game(7_200_001, 4)
    won = finish(state, BoardFacts(state.board), 5000)
    assert won == e.winner(env._state)
    assert state == env._state
    assert_invariants(state)


def test_search_cannot_see_or_disturb_the_real_dice():
    state = new_game(7_300_000, 3)
    facts, before = BoardFacts(state.board), state.copy()
    first = choose_settlement(state, facts, SMALL, 5)
    assert state == before and state.rng.getstate() == before.rng.getstate()
    state.rng.seed(999)  # Different future dice must not change the choice.
    assert choose_settlement(state, facts, SMALL, 5) == first
    a, b = branch(state, "x", 1), branch(state, "x", 2)
    assert a.rng.random() != b.rng.random()


def test_nominated_spots_are_legal_distinct_and_led_by_greedy():
    config = SearchConfig()
    for seed in range(20):
        state = new_game(7_400_000 + seed, 4)
        facts = BoardFacts(state.board)
        while state.phase in search.SETUP:
            action = greedy_action(state, facts)
            if state.phase == Phase.SETUP_SETTLEMENT:
                spots = promising(state, facts, config)
                legal = {a.vertex for a in e.legal_actions(state)}
                assert spots[0] == action.vertex
                assert len(spots) == len(set(spots)) == 8 and set(spots) <= legal
            e.apply_action_inplace(state, action)


def test_search_finds_the_better_spot_and_counts_every_game(monkeypatch):
    state = new_game(7_500_000, 3)
    facts = BoardFacts(state.board)
    config = SearchConfig(by_pips=3, by_balance=1, rounds=(4, 4, 4))
    best = promising(state, facts, config)[2]

    def rigged(game, *_):
        return 0 if game.vertex_owner[best] == 0 else 1

    monkeypatch.setattr(search, "finish", rigged)
    chosen, tally = choose_settlement(state, facts, config, 1)
    assert chosen == best
    assert sorted(games for _, _, games in tally) == [4, 4, 8, 12]
    assert {v: w for v, w, _ in tally if w} == {best: 12}


def test_role_changes_only_its_own_settlements():
    result = play_role(SMALL, 7_600_000, 3, 1)
    assert len(result["decisions"]) == 2
    assert (
        sorted(d["chosen"] for d in result["decisions"])
        == (result["opening"]["vertices"])
    )
    assert 0 <= result["replay_wins"] <= SMALL.replays


def test_pause_resume_and_worker_count_do_not_change_results(tmp_path):
    straight, split = tmp_path / "straight", tmp_path / "split"
    assert run(straight, SMALL, workers=2)
    # Reproduce a run cut off after three jobs and part of a fourth.
    split.mkdir()
    (split / "config.json").write_text((straight / "config.json").read_text())
    lines = (straight / "records.jsonl").read_text().splitlines(keepends=True)
    (split / "records.jsonl").write_text("".join(lines[:3]) + lines[3][:20])
    assert run(split, SMALL, workers=1, resume=True)
    assert read_records(split) == read_records(straight)
    assert set(read_records(split)) == set(job_keys(SMALL)) and len(lines) == 9
    result = summarize(split)
    assert result == summarize(straight)
    assert result["roles"] == 7 and result["single_games"]["capped"] == 0
    with pytest.raises(ValueError, match="stored configuration"):
        run(split, SearchConfig(boards=2), workers=1, resume=True)
    with pytest.raises(FileExistsError):
        run(split, SMALL, workers=1)


def test_pause_request_stops_early_and_unfinished_runs_are_not_summarized(tmp_path):
    output = tmp_path / "paused"
    config = SearchConfig(
        boards=2, by_pips=1, by_balance=0, rounds=(1,), replays=1, baseline_replays=1
    )
    original = search.read_records
    try:
        # Create the request before any job completes.
        search.read_records = lambda path: (
            (output / "pause.request").touch(),
            original(path),
        )[1]
        assert not run(output, config, workers=1)
    finally:
        search.read_records = original
    assert 1 <= len(read_records(output)) < len(job_keys(config))
    with pytest.raises(ValueError, match="unfinished"):
        summarize(output)
    (output / "pause.request").unlink()
    assert run(output, config, workers=1, resume=True)


def test_examples_cover_every_seat_and_split_into_parts_without_changes(tmp_path):
    keys = example_keys(0, 14)
    assert len({seed for _, seed, _, _ in keys}) == 14
    assert {(players, seat) for _, _, players, seat in keys[:7]} == {
        (players, seat) for players in (3, 4) for seat in range(players)
    }
    assert example_keys(0, 2) + example_keys(2, 1) == keys[:3]
    assert run(tmp_path / "a", SMALL, workers=1, keys=keys[:2])
    assert run(tmp_path / "b", SMALL, workers=1, keys=keys[2:3])
    records = read_records(tmp_path / "a") | read_records(tmp_path / "b")
    assert set(records) == set(keys[:3])
    for (_, seed, players, seat), result in records.items():
        state, _, decisions = open_game(SMALL, seed, players, seat)
        assert result["decisions"] == [
            {**d, "wins_and_games": [list(t) for t in d["wins_and_games"]]}
            for d in decisions
        ]
        assert state.phase == Phase.ROLL
