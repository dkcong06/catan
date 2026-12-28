"""Lessons match real play exactly, and card memory never changes the game."""
# ruff: noqa: E402

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from catan.state import Phase
from learning import tracked
from learning.ppo import PPOUpdater
from learning.spatial import SpatialActorCritic
from rl.encoding import OBS_DIM
from rl.env import CatanEnv
from rl.hand_tracking import TrackedEnv, TrackedEnvFactory, tracked_features
from rl.policies import greedy_policy
from scripts import copy_greedy, teach_rules
from scripts.opening_planner import Judge, JudgeConfig, features, finished
from scripts.opening_search import BoardFacts, greedy_action
from scripts.teach_rules import TeachConfig, lessons, plan_openings, roles

SMALL = TeachConfig(
    chunks=2,
    games_per_chunk=8,
    batch_size=64,
    hidden_size=16,
    node_width=8,
    development_games=2,
)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("teach")
    state = teach_rules.new_game(1, 3)
    facts = BoardFacts(state.board)
    width = len(features(finished(state, facts), facts, 0))
    rows = np.random.default_rng(0).random((64, width), dtype=np.float32)
    config = JudgeConfig(hidden=8, members=2, epochs=1)
    judge = folder / "judge.pt"
    Judge.fit(rows, rows[:, 0], np.full(64, 10), config).save(judge)
    openings = folder / "openings.npz"
    plan_openings(judge, openings, games=16, development=2, workers=2)
    return judge, openings


@pytest.mark.parametrize("game", [0, 1, 2, 3])
def test_every_lesson_equals_what_the_real_environment_shows(files, game):
    opening = np.load(files[1])["training"][game].tolist()
    who = roles(game)
    seed, players, teachers = who
    data = lessons((who, opening, 0.0, 1.0, 0))
    env, row = TrackedEnv(), 0
    request = env.reset(seed, n_players=players)
    while request is not None:
        discard = request.discard_hand is not None
        if request.player in teachers and (discard or request.mask.sum() > 1):
            observation, mask, action, phase, hand, counts = (c[row] for c in data)
            np.testing.assert_array_equal(observation, request.observation)
            assert phase == request.phase
            if discard:
                assert action == -1 and tuple(hand) == request.discard_hand
                action = tuple(counts.tolist())
            else:
                np.testing.assert_array_equal(mask, request.mask)
                action = int(action)
            row += 1
        elif request.phase == Phase.SETUP_SETTLEMENT:
            action = 72 + opening[env._state.setup_index]
        else:
            action = greedy_policy(request, None)
        env.step(action, player=request.player)
        request = env.decision()
    assert row == len(data[0]) > 40


def test_noise_changes_positions_but_keeps_teacher_labels_legal(files):
    opening = np.load(files[1])["training"][2].tolist()
    clean = lessons((roles(2), opening, 0.0, 1.0, 0))
    noisy = lessons((roles(2), opening, 0.3, 1.0, 0))
    other = lessons((roles(2), opening, 0.0, 1.0, 1))
    assert (other[0][:2] == clean[0][:2]).all() and len(other[0]) != len(clean[0])
    assert len(clean[0]) != len(noisy[0])
    flat = noisy[2] >= 0
    assert noisy[1][flat, noisy[2][flat]].all()
    assert (noisy[5].sum(1) == noisy[4].sum(1) // 2)[~flat].all()


def test_roles_cover_every_seat_alone_and_together():
    seen = {roles(g)[1:] for g in range(48)}
    assert seen == {(n, (s,)) for n in (3, 4) for s in range(n)} | {
        (3, (0, 1, 2)),
        (4, (0, 1, 2, 3)),
    }
    assert {len(roles(g, True)[2]) for g in range(24)} == {1}


def test_tracked_environment_plays_the_same_game_with_private_memory():
    plain, full = CatanEnv(), TrackedEnv()
    single = TrackedEnvFactory().for_observer(1)(max_actions=5000)
    envs = plain, full, single
    requests = [env.reset(8_800_001, n_players=4) for env in envs]
    memory = 0
    while requests[0] is not None:
        a, b, c = requests
        np.testing.assert_array_equal(a.observation, b.observation[:OBS_DIM])
        belief = full._beliefs[a.player]
        np.testing.assert_array_equal(b.observation[OBS_DIM:], tracked_features(belief))
        shown = b.observation[OBS_DIM:].reshape(3, 5).sum(1) * 4
        sizes = [int(plain._state.hands[(a.player + i) % 4].sum()) for i in (1, 2, 3)]
        np.testing.assert_allclose(shown, sizes, atol=1e-4)
        if a.player == 1:
            np.testing.assert_array_equal(b.observation, c.observation)
        else:
            assert not c.observation[OBS_DIM:].any()
        memory += len(belief.weights) > 1
        action = greedy_policy(a, None)
        assert greedy_policy(b, None) == action
        for env in envs:
            env.step(action, player=a.player)
        requests = [env.decision() for env in envs]
    assert memory > 20 and plain._state == full._state == single._state


def test_model_reads_memory_reloads_exactly_and_old_models_still_load(tmp_path):
    model = tracked.TrackedActorCritic(16, seed=3, node_width=8)
    x = torch.rand(4, model.observation_dim)
    changed = x.clone()
    changed[:, OBS_DIM:] += 1
    assert not torch.equal(model.policy_logits(x), model.policy_logits(changed))
    tracked.save(model, tmp_path / "new.pt")
    loaded, factory = tracked.load_player(tmp_path / "new.pt")
    assert factory == TrackedEnvFactory()
    assert torch.equal(loaded.policy_logits(x), model.policy_logits(x))
    old = SpatialActorCritic(16, seed=1, architecture="graph_sum_heads")
    PPOUpdater(old).save(tmp_path / "old.pt")
    loaded, factory = tracked.load_player(tmp_path / "old.pt")
    assert factory is None and loaded.observation_dim == OBS_DIM
    assert all(torch.equal(a, b) for a, b in zip(old.parameters(), loaded.parameters()))


def test_training_resumes_exactly_and_the_result_can_be_examined(files, tmp_path):
    judge, openings = files
    course = teach_rules.RulesCourse(openings)
    whole = copy_greedy.train(tmp_path / "a", SMALL, workers=2, course=course)
    (tmp_path / "b").mkdir()
    half = tmp_path / "b" / "run"
    original = course.jobs

    def stop_after_first(config, chunk):
        if chunk == 1:
            (half / "pause.request").touch()
        return original(config, chunk)

    course.jobs = stop_after_first
    copy_greedy.train(half, SMALL, workers=2, course=course)
    assert not (half / "final.pt").exists()
    (half / "pause.request").unlink()
    course.jobs = original
    resumed = copy_greedy.train(half, SMALL, workers=2, resume=True, course=course)
    assert all(
        torch.equal(a, b) for a, b in zip(whole.parameters(), resumed.parameters())
    )
    path = str(tmp_path / "a" / "final.pt")
    assert len(copy_greedy._play((path, [9_000_000_500], True, str(judge)))) == 14
    with pytest.raises(ValueError, match="stored configuration"):
        copy_greedy.train(
            half, replace(SMALL, chunks=3), workers=1, resume=True, course=course
        )


def test_planned_openings_change_only_teacher_seats(files):
    judge, openings = files
    solo = [g for g in range(16) if len(roles(g)[2]) == 1]
    for g in solo[:3]:
        seed, players, teachers = roles(g)
        state = teach_rules.new_game(seed, players)
        facts = BoardFacts(state.board)
        spots = np.load(openings)["training"][g].tolist()
        while state.phase in teach_rules.SETUP:
            action = greedy_action(state, facts)
            if state.phase == Phase.SETUP_SETTLEMENT:
                spot = spots[state.setup_index]
                if state.current_player not in teachers:
                    assert spot == action.vertex
                action = teach_rules.e._SETTLEMENTS[spot]
            teach_rules.e.apply_action_inplace(state, action)
