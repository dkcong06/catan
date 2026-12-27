"""Greedy labels, seed separation, actor-only updates and exact pause/resume."""
# ruff: noqa: E402

from random import Random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from catan.state import Phase
from learning.ppo import PPOUpdater
from learning.spatial import SpatialActorCritic
from rl.env import CatanEnv
from rl.policies import greedy_policy
from scripts.copy_greedy import (
    CopyConfig,
    DEVELOPMENT_SEEDS,
    TRAIN_SEEDS,
    chunk_jobs,
    join,
    label_game,
    log_likelihood,
    score,
    train,
)

SMALL = CopyConfig(
    chunks=2, games_per_chunk=2, batch_size=32, hidden_size=16, development_games=2
)


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    yield
    torch.set_num_threads(previous)


def test_labels_are_greedy_choices_even_after_random_mistakes():
    first = label_game((TRAIN_SEEDS, 3, 0.3, 1.0))
    second = label_game((TRAIN_SEEDS, 3, 0.3, 1.0))
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)
    observations, masks, actions, phases, hands, counts = first
    flat = actions >= 0
    assert masks[flat, actions[flat]].all() and (masks[flat].sum(1) > 1).all()
    assert (phases[~flat] == Phase.DISCARD).all()
    np.testing.assert_array_equal(counts[~flat].sum(1), hands[~flat].sum(1) // 2)

    # Without noise or thinning, the rows are exactly greedy self-play.
    rows = label_game((TRAIN_SEEDS + 1, 4, 0.0, 1.0))
    env, rng, seen = CatanEnv(), Random(0), 0
    request = env.reset(TRAIN_SEEDS + 1, n_players=4)
    while request is not None:
        action = greedy_policy(request, rng)
        if request.discard_hand is not None or request.mask.sum() > 1:
            np.testing.assert_array_equal(rows[0][seen], request.observation)
            expected = -1 if request.discard_hand is not None else action
            assert rows[2][seen] == expected
            seen += 1
        env.step(action, player=request.player)
        request = env.decision()
    assert seen == len(rows[2])


def test_training_seeds_never_reach_development_and_cover_player_counts():
    config = CopyConfig()
    last = chunk_jobs(config, config.chunks - 1)[-1][0]
    assert TRAIN_SEEDS <= last < DEVELOPMENT_SEEDS
    jobs = chunk_jobs(config, 0)
    assert {(players, noise) for _, players, noise, _ in jobs} == {
        (players, noise) for players in (3, 4) for noise in (0.0, 0.1, 0.3)
    }
    with pytest.raises(ValueError, match="development"):
        CopyConfig(chunks=10**7)


def test_score_reports_uniform_guessing_next_to_model_loss():
    data = join([label_game((TRAIN_SEEDS + g, 3, 0.0, 1.0)) for g in range(2)])
    model = SpatialActorCritic(16, seed=1, architecture="graph_sum_heads")
    result = score(model, data)
    flat = data[2] >= 0
    assert result["ALL_FLAT"]["rows"] == flat.sum()
    assert result["ALL_FLAT"]["uniform_loss"] == pytest.approx(
        np.log(data[1][flat].sum(1)).mean(), abs=1e-4
    )
    logs = log_likelihood(model, data, np.flatnonzero(flat)).detach().numpy()
    assert result["ALL_FLAT"]["loss"] == pytest.approx(-logs.mean(), abs=1e-3)


def test_pause_and_resume_match_an_uninterrupted_run_and_leave_critic_alone(
    tmp_path, monkeypatch
):
    straight = train(tmp_path / "straight", SMALL, workers=1, threads=1)
    split = tmp_path / "split"
    save = torch.save

    def pause_after_first(value, path, *args, **kwargs):
        save(value, path, *args, **kwargs)
        (split / "pause.request").touch()

    monkeypatch.setattr(torch, "save", pause_after_first)
    train(split, SMALL, workers=1, threads=1)
    monkeypatch.undo()
    assert not (split / "final.pt").exists()
    (split / "pause.request").unlink()
    resumed = train(split, SMALL, workers=1, threads=1, resume=True)
    fresh = SpatialActorCritic(16, seed=1, architecture="graph_sum_heads")
    for name, value in straight.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[name])
        if name.startswith(("critic.", "value_head.")):
            assert torch.equal(value, fresh.state_dict()[name])
    assert not torch.equal(
        straight.roads.score.weight, fresh.state_dict()["roads.score.weight"]
    )
    loaded = PPOUpdater.load(split / "final.pt")
    assert loaded.updates == loaded.optimizer_steps == 0
    with pytest.raises(ValueError, match="stored configuration"):
        train(split, CopyConfig(chunks=3), workers=1, threads=1, resume=True)
