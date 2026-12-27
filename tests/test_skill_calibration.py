"""Skill-positive labels, capped outcomes and isolated calibration contracts."""
# ruff: noqa: E402

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from catan.engine import apply_action, winner
from catan.validation import assert_invariants
from learning.calibration import (
    CriticCalibrator,
    ridge_calibrate,
    scores,
    terminal_rows,
)
from learning.spatial import SpatialActorCritic
from rl.actions import indexed_action
from scripts.skill_curriculum import add_paths, efficient_paths, fixed_rows, road_budget
from scripts.tactical_positions import decision, make_position


def test_row_budget_preserves_every_positive_continuation():
    state, info = make_position(4259099990, 4, 1, "road_building_win")
    state = road_budget(state)
    records = {}
    add_paths(records, state, efficient_paths(state), dict(info, budget=True))
    lessons, proofs = fixed_rows(records, 6, "test:closed", with_proofs=True)
    present = {x.tobytes() for x in lessons.demonstrations.observations}
    for row, alternatives in enumerate(proofs):
        choices = set()
        for proof in alternatives:
            child = state
            for choice in proof["prefix"]:
                child = apply_action(child, indexed_action(child, choice))
            np.testing.assert_array_equal(
                decision(child).observation, lessons.demonstrations.observations[row]
            )
            choices.add(proof["witness"][0])
            for choice in proof["witness"]:
                assert decision(child).observation.tobytes() in present
                child = apply_action(child, indexed_action(child, choice))
                assert_invariants(child)
            assert winner(child) == 1
        assert choices == set(np.flatnonzero(lessons.wins[row]))


def test_natural_early_goal_is_a_legal_resource_conversion():
    from random import Random
    from catan.actions import BankTradeAction, CityAction, SettlementAction
    from catan.state import Phase
    from rl.env import CatanEnv
    from rl.policies import greedy_policy
    from scripts.skill_curriculum import development_paths

    env = CatanEnv()
    request = env.reset(4259099000, n_players=4)
    rng = [Random(f"early-goal-test:{p}") for p in range(4)]
    while request is not None:
        if request.phase == Phase.MAIN:
            state = env.snapshot()
            before = state.copy()
            paths = development_paths(state)
            assert state == before
            if paths:
                assert 2 <= state.vp[state.current_player] <= 6
                for path in paths:
                    assert len(path) == 2
                    assert isinstance(indexed_action(state, path[0]), BankTradeAction)
                    child = apply_action(state, indexed_action(state, path[0]))
                    assert isinstance(
                        indexed_action(child, path[1]), (CityAction, SettlementAction)
                    )
                    child = apply_action(child, indexed_action(child, path[1]))
                    assert_invariants(child)
                    assert (
                        child.vp[state.current_player] > state.vp[state.current_player]
                    )
                return
        env.step(greedy_policy(request, rng[request.player]), player=request.player)
        request = env.decision()
    pytest.fail("fixed natural fixture did not expose the promised goal")


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("category", ["longest_road_win", "road_building_win"])
def test_resource_constraints_and_connected_shortest_positive_labels(category):
    state, info = make_position(4259000000, 4, 2, category)
    before = state.copy()
    limited = road_budget(state)
    assert state == before
    assert tuple(limited.hands[2]) == (2, 0, 0, 2, 0)
    records = {}
    paths = efficient_paths(limited)
    assert paths and len({len(p) for p in paths}) == 1
    add_paths(records, limited, paths, dict(info, budget=True))
    assert len(records) >= 1
    for path in paths:
        child = limited
        for choice in path:
            child = apply_action(child, indexed_action(child, choice))
            assert_invariants(child)
        assert winner(child) == 2
    assert all(r["wins"][r["action"]] for r in records.values())


def test_completed_episode_weights_exclude_caps_and_balance_games():
    episodes = [
        SimpleNamespace(terminated=True, winner=1),
        SimpleNamespace(terminated=True, winner=0),
        SimpleNamespace(terminated=False, winner=None),
    ]
    batch = SimpleNamespace(
        episodes=episodes,
        episode_indices=np.array([0, 0, 1, 2, 2]),
        players=np.array([1, 1, 1, 1, 1]),
        observations=np.zeros((5, 1505), np.float32),
    )
    _, y, w = terminal_rows(batch)
    np.testing.assert_array_equal(y, [1, 1, 0])
    np.testing.assert_allclose(w, [0.5, 0.5, 1])
    assert w[:2].sum() == w[2]
    batch.episodes = [SimpleNamespace(terminated=False, winner=None)] * 3
    with pytest.raises(ValueError):
        terminal_rows(batch)


@pytest.mark.parametrize("architecture", ["dense_heads", "graph_heads"])
def test_critic_methods_never_change_actor_and_resume_exactly(architecture):
    model = SpatialActorCritic(12, seed=3, architecture=architecture)
    original = deepcopy(model.state_dict())
    generator = torch.Generator().manual_seed(18)
    x = torch.rand((13, 1505), generator=generator).numpy()
    y = np.array([i % 2 for i in range(13)], np.float32)
    w = np.ones(13, np.float32)
    fitter = CriticCalibrator(model, seed=11, batch_size=5)
    fitter.fit(x, y, w)
    state = deepcopy(fitter.state_dict())
    fitter.fit(x, y, w)
    resumed = CriticCalibrator(
        SpatialActorCritic(12, seed=3, architecture=architecture),
        seed=11,
        batch_size=5,
    )
    resumed.load_state_dict(state)
    resumed.fit(x, y, w)
    assert fitter.steps == resumed.steps == 6
    for name, tensor in fitter.model.state_dict().items():
        assert torch.equal(tensor, resumed.model.state_dict()[name])
        if not name.startswith(("critic.", "value_head.")):
            assert torch.equal(tensor, original[name]), name
    assert torch.equal(fitter.generator.get_state(), resumed.generator.get_state())
    for a, b in zip(
        fitter.optimizer.state.values(), resumed.optimizer.state.values(), strict=True
    ):
        assert all(torch.equal(a[k], b[k]) for k in a)
    baseline = SpatialActorCritic(12, seed=3, architecture=architecture)
    ridge = ridge_calibrate(baseline, x, y, w)
    for name, tensor in ridge.state_dict().items():
        if not name.startswith("value_head."):
            assert torch.equal(tensor, original[name])
    assert np.isfinite(scores(ridge, x, y, w, constant=0.5)["mse"])


def test_invalid_calibration_rejected_before_mutation():
    model = SpatialActorCritic(8, seed=3)
    original = deepcopy(model.state_dict())
    fitter = CriticCalibrator(model)
    with pytest.raises(ValueError):
        fitter.fit(
            np.zeros((2, 1505), np.float32),
            np.array([0, np.nan], np.float32),
            np.ones(2, np.float32),
        )
    assert fitter.steps == 0
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in original.items())
    with pytest.raises(ValueError):
        CriticCalibrator(model, batch_size=0)
