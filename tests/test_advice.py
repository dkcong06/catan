"""An adviser corrects a bot's choices without changing the bot."""
# ruff: noqa: E402

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from learning import advice, tracked
from learning.advice import AdviceConfig
from learning.policy import NeuralPolicy
from rl.collector import collect_rollouts
from rl.hand_tracking import TRACKED_OBS_DIM, TrackedEnvFactory


@pytest.fixture(autouse=True)
def few_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def bot(seed=5):
    return tracked.TrackedActorCritic(16, seed=seed, node_width=8).eval()


def lessons(count=256, seed=0):
    rng = np.random.default_rng(seed)
    masks = np.zeros((count, 254), dtype=np.bool_)
    masks[:, 199:205] = True  # Bank trades.
    # One option is always better than the others.
    observations = rng.random((count, TRACKED_OBS_DIM), dtype=np.float32)
    values = 0.5 + 0.02 * rng.standard_normal((count, 254)).astype(np.float32)
    values[:, 200] += 0.2
    return observations, masks, np.where(masks, values, 0).astype(np.float32)


def test_no_advice_leaves_every_choice_and_probability_alone():
    plain = bot()
    advised = tracked.AdvisedActorCritic.around(plain)
    options = dict(policy_version="t", deterministic=False)
    games = [
        collect_rollouts(
            NeuralPolicy(model, **options),
            [3],
            n_players=3,
            env_factory=TrackedEnvFactory(),
            max_actions=300,
        )
        for model in (plain, advised)
    ]
    for name in ("observations", "actions", "log_probs", "values"):
        assert np.array_equal(getattr(games[0], name), getattr(games[1], name))


def test_teaching_moves_only_the_adviser_and_learns_the_better_option():
    model = tracked.AdvisedActorCritic.around(bot())
    before = {k: v.clone() for k, v in model.state_dict().items()}
    data = lessons()
    config = AdviceConfig(epochs=30, batch_size=64, rate=1e-2, unit=0.1)
    history = advice.fit(model, data, config)
    assert history[-1]["error"] < history[0]["error"] / 2
    for name, value in model.state_dict().items():
        changed = not torch.equal(value, before[name])
        assert not changed or name.startswith("adviser.")
    observations, masks, values = lessons(seed=1)
    own, advised = advice.advise(model, observations)
    gain, changed = advice.gains(own, advised, masks, values, 100.0)
    none, unchanged = advice.gains(own, advised, masks, values, 0.0)
    assert not none.any() and not unchanged.any()
    assert gain.mean() > 0.05 and changed.any()


def test_only_differences_between_options_matter():
    model = tracked.AdvisedActorCritic.around(bot())
    observations, masks, values = map(torch.from_numpy, lessons(16))
    shift = torch.rand(16, 1)
    errors = [
        advice.advice_error(model, observations, masks, v, AdviceConfig())
        for v in (values, torch.where(masks, values + shift, 7.0))
    ]
    assert torch.allclose(*errors, atol=1e-3)


def test_advised_bots_save_and_load_and_play_their_advice(tmp_path):
    model = tracked.AdvisedActorCritic.around(bot())
    with torch.no_grad():
        for p in advice.parameters(model):
            p.add_(0.01 * torch.randn_like(p))
        model.weight.fill_(0.5)
    tracked.save(model, tmp_path / "advised.pt")
    loaded, factory = tracked.load_player(tmp_path / "advised.pt")
    assert isinstance(loaded, tracked.AdvisedActorCritic)
    assert isinstance(factory, TrackedEnvFactory)
    observations = lessons(8)[0]
    own, scores = advice.advise(loaded, observations)
    with torch.inference_mode():
        found = loaded.policy_logits(torch.from_numpy(observations)).numpy()
    assert np.allclose(found, own + 0.5 * scores, atol=1e-5)
    assert not np.allclose(found, own, atol=1e-3)
    tracked.save(bot(), tmp_path / "plain.pt")
    assert type(tracked.load_player(tmp_path / "plain.pt")[0]) is (
        tracked.TrackedActorCritic
    )
