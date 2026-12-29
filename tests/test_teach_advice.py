"""The teaching script learns from saved lessons and changes only the adviser."""
# ruff: noqa: E402

import json
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from learning import tracked
from rl.hand_tracking import TRACKED_OBS_DIM
from scripts import simulated_lessons, teach_advice


@pytest.fixture(autouse=True)
def few_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def save_lessons(folder, seed, count=128):
    rng, folder = np.random.default_rng(seed), folder / str(seed)
    folder.mkdir()
    masks = np.zeros((count, 254), dtype=np.bool_)
    masks[:, 199:205] = True  # Bank trades.
    values = np.where(masks, 0.5, 0) + 0.2 * (np.arange(254) == 200)
    columns = {
        name: np.zeros(count, dtype=kind) for name, kind in simulated_lessons.COLUMNS
    }
    columns |= dict(
        observations=rng.random((count, TRACKED_OBS_DIM), dtype=np.float32),
        masks=masks,
        values=values.astype(np.float32),
        early=np.where(masks, 0.5, 0).astype(np.float32),
        own=np.zeros((count, 254), dtype=np.float32),
        games=np.arange(count) // 3,
    )
    np.savez(folder / "lessons-00000.npz", **columns)
    return folder


def test_targets_are_either_horizon_or_their_average():
    lessons = dict(values=np.array([0.6]), early=np.array([0.2]))
    found = [teach_advice.targets(lessons, t)[0] for t in ("values", "early", "both")]
    assert np.allclose(found, (0.6, 0.2, 0.4))


@pytest.mark.parametrize("start", ("actor", "critic"))
def test_an_adviser_starts_from_the_chosen_part_of_the_bot(start):
    bot = tracked.TrackedActorCritic(16, seed=5, node_width=8).eval()
    model = teach_advice.adviser_for(bot, start)
    source = getattr(bot, start).state_dict()
    for name, value in model.adviser.actor.state_dict().items():
        assert torch.equal(value, source[name])


def test_teaching_saves_a_better_bot_and_never_overwrites_one(tmp_path, monkeypatch):
    bot = tracked.TrackedActorCritic(16, seed=5, node_width=8).eval()
    tracked.save(bot, tmp_path / "bot.pt")
    lessons, held_out = (save_lessons(tmp_path, seed) for seed in (1, 2))
    output = tmp_path / "new" / "advised.pt"
    command = f"x --lessons {lessons} --held-out {held_out} --bot {tmp_path / 'bot.pt'}"
    command += f" --output {output} --epochs 40 --threads 2"
    monkeypatch.setattr(sys, "argv", command.split())
    teach_advice.main()
    record = json.loads(output.with_suffix(".json").read_text())
    first, last = record["history"][0], record["history"][-1]
    assert record["lessons"] == 128 and last["error"] < first["error"]
    assert last["held_out"]["correlation"] > 0.3
    model, _ = tracked.load_player(output)
    assert float(model.weight) == teach_advice.ONLY_ADVICE
    for name, value in bot.state_dict().items():
        assert torch.equal(model.state_dict()[name], value)
    with pytest.raises(SystemExit):
        teach_advice.main()
