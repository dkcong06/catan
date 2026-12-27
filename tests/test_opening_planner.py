"""The planner sees only public setup facts and rebuilds them exactly."""
# ruff: noqa: E402

import json
from random import Random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from catan.state import Phase
from learning.policy import NeuralPolicy
from learning.ppo import PPOUpdater
from learning.spatial import SpatialActorCritic
from rl.env import CatanEnv
from rl.policies import greedy_policy, random_policy
from scripts import copy_greedy, opening_planner
from scripts.opening_planner import (
    TEST_SEEDS,
    Judge,
    JudgeConfig,
    PlannerPolicy,
    _example_rows,
    assess,
    features,
    finished,
    fit,
    load_examples,
    plan,
    rebuild,
    replay,
    settle,
)
from scripts.opening_search import (
    EXAMPLE_SEEDS,
    BoardFacts,
    SearchConfig,
    example_keys,
    promising,
    run,
)

SMALL = JudgeConfig(hidden=8, members=2, epochs=2)


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    folder = tmp_path_factory.mktemp("examples")
    search = SearchConfig(by_pips=2, by_balance=1, rounds=(3, 3))
    run(folder / "run", search, workers=2, keys=example_keys(0, 7))
    (folder / "parts").mkdir()
    (folder / "run" / "records.jsonl").rename(folder / "parts" / "part-00.jsonl")
    return folder / "parts"


@pytest.mark.parametrize("policy", [greedy_policy, random_policy])
def test_rebuilt_positions_match_the_real_game_for_every_setup_choice(policy):
    for seed in range(40):
        env, rng = CatanEnv(), Random(seed)
        request = env.reset(7_700_000 + seed, n_players=3 + seed % 2)
        while request.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
            if request.phase == Phase.SETUP_SETTLEMENT:
                state, real = rebuild(request), env._state
                assert state.board == real.board
                assert BoardFacts(state.board).tiles == BoardFacts(real.board).tiles
                for name in ("vertex_owner", "edge_owner", "vertex_building"):
                    np.testing.assert_array_equal(
                        getattr(state, name), getattr(real, name)
                    )
                for name in ("n_players", "setup_index", "current_player", "phase"):
                    assert getattr(state, name) == getattr(real, name)
                facts, seat = BoardFacts(real.board), real.current_player
                spot = promising(real, facts, SearchConfig())[-1]
                np.testing.assert_array_equal(
                    features(
                        finished(settle(state, facts, spot, seat), facts), facts, seat
                    ),
                    features(
                        finished(settle(real, facts, spot, seat), facts), facts, seat
                    ),
                )
            env.step(policy(request, rng), player=request.player)
            request = env.decision()
    with pytest.raises(ValueError, match="setup settlements"):
        rebuild(request)


def test_plan_looks_ahead_to_its_own_second_settlement():
    env = CatanEnv()
    request = env.reset(7_800_000, n_players=3)
    state = rebuild(request)
    facts, before = BoardFacts(state.board), state.copy()
    goal = {}
    for first in promising(state, facts, SearchConfig()):
        after = settle(state, facts, first, 0)
        assert after.setup_index == 5 and after.current_player == 0
        for second in promising(after, facts, SearchConfig()):
            ending = settle(after, facts, second, 0)
            assert ending.phase == Phase.ROLL
            goal[features(ending, facts, 0).tobytes()] = first
    # Rig the judge to love one ending; the plan must open toward it.
    for wanted, first in list(goal.items())[::17]:
        choice = plan(
            state,
            facts,
            lambda rows: np.array([row.tobytes() == wanted for row in rows]),
        )
        assert choice == first
    assert state == before


def test_policy_changes_only_opening_settlements_and_cannot_feed_ppo():
    model = SpatialActorCritic(16, seed=2, architecture="graph_sum_heads")
    options = dict(deterministic=True, compute_values=False)
    plain = NeuralPolicy(model, **options)
    env = CatanEnv(max_actions=60)
    request = env.reset(7_900_000, n_players=4)
    facts = BoardFacts(env._state.board)
    width = len(features(finished(rebuild(request), facts), facts, 0))
    rows = np.random.default_rng(0).random((64, width), dtype=np.float32)
    judge = Judge.fit(rows, rows[:, 0], np.full(64, 10), SMALL)
    planned = PlannerPolicy(model, judge, **options)
    seen = set()
    while request is not None:
        a = plain((request,), (Random(1),))[0]
        b = planned((request,), (Random(1),))[0]
        if request.phase == Phase.SETUP_SETTLEMENT:
            assert request.mask[b.action]
            assert b.action == 72 + plan(env._state, facts, judge)
        else:
            assert a == b
        seen.add(request.phase)
        env.step(b.action, player=request.player)
        request = env.decision()
    assert Phase.MAIN in seen
    with pytest.raises(ValueError, match="never PPO"):
        PlannerPolicy(model, judge, deterministic=True)


def test_examples_become_finished_openings_and_bad_ones_are_rejected(parts, tmp_path):
    roles = load_examples(parts)
    assert [r[0] for r in roles] == list(range(EXAMPLE_SEEDS, EXAMPLE_SEEDS + 7))
    first, second = _example_rows(roles[0])
    assert first[0].shape == second[0].shape and len(first[0]) == 3
    assert (first[1] <= 1).all() and set(first[2]) <= {3, 6}
    broken = json.loads(json.dumps(roles[0]))
    broken[3][0]["greedy"] = (broken[3][0]["greedy"] + 1) % 54
    with pytest.raises(ValueError, match="rebuilt position"):
        _example_rows(broken)
    line = (parts / "part-00.jsonl").read_text().splitlines()[0]
    (tmp_path / "a.jsonl").write_text(line + "\n" + line + "\n")
    with pytest.raises(ValueError, match="repeated"):
        load_examples(tmp_path)


def test_judge_learns_reloads_exactly_and_leaves_global_randomness(tmp_path):
    rng = np.random.default_rng(4)
    rows = rng.random((600, 6), dtype=np.float32)
    rates = 0.1 + 0.8 * rows[:, 0]
    before = torch.random.get_rng_state()
    judge = Judge.fit(rows, rates, np.full(600, 50), JudgeConfig(members=2, epochs=30))
    assert torch.equal(before, torch.random.get_rng_state())
    assert np.corrcoef(judge(rows), rates)[0, 1] > 0.95
    judge.save(tmp_path / "judge.pt")
    np.testing.assert_array_equal(Judge.load(tmp_path / "judge.pt")(rows), judge(rows))
    roles = [[(rows[i : i + 8], rates[i : i + 8], None)] * 2 for i in range(0, 80, 8)]
    result = assess(judge, roles)["first"]
    assert result["explained"] > 0.8 and result["judge"] > result["greedy"]
    assert result["judge"] <= result["best_tried"]


def test_fit_replay_and_examination_run_end_to_end(parts, tmp_path):
    judge, report = fit(parts, tmp_path / "run", config=SMALL, development=2, workers=1)
    assert report["examples"] == 10 and report["openings"] == 30
    path = tmp_path / "run" / "judge.pt"
    result = replay(path, boards=1, count=2, workers=1)
    assert result["roles"] == 7 and 0 <= result["win_rate"] <= 1
    checkpoint = tmp_path / "model.pt"
    PPOUpdater(SpatialActorCritic(16, seed=1, architecture="graph_sum_heads")).save(
        checkpoint
    )
    seeds = [TEST_SEEDS]
    records = copy_greedy._play((str(checkpoint), seeds, True, str(path)))
    assert len(records) == 14
    assert opening_planner.TEST_SEEDS != copy_greedy.TEST_SEEDS
    new = {"boards": 2, "top_choice_vs_greedy": {"board_rates": [0.5, 0.25]}}
    old = {"boards": 2, "top_choice_vs_greedy": {"board_rates": [0.25, 0.25]}}
    gain = opening_planner.gains(new, old)["top_choice_vs_greedy"]
    assert gain == {"change": 0.125, "board_bootstrap_95": [0.0, 0.25]}
