"""Spatial weight sharing, isolated gradients, compatibility and exact resumes."""
# ruff: noqa: E402

from copy import deepcopy
from dataclasses import replace
from random import Random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from learning.model import ActorCritic
from learning.ppo import PPOConfig, PPOUpdater
from learning.spatial import ARCHITECTURES, SpatialActorCritic, _LocationHead
from learning.tactics import LessonTrainer, TacticalLessons
from learning.imitation import Demonstrations
from learning.evaluation import EvaluationPolicy
from learning.policy import NeuralPolicy
from rl.collector import collect_rollouts
from rl.env import Decision
from catan.board import GEOMETRY
from catan.state import Phase


@pytest.fixture(scope="module", autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_shapes_rng_and_separate_parameter_gradients(architecture):
    before = torch.get_rng_state().clone()
    model = SpatialActorCritic(16, seed=7, architecture=architecture)
    assert torch.equal(before, torch.get_rng_state())
    x = torch.rand((3, 1505), generator=torch.Generator().manual_seed(2))
    output = model(x)
    assert output.logits.shape == (3, 254)
    assert output.values.shape == (3,)
    assert output.hidden.shape == (3, 16)
    output.logits.square().sum().backward()
    assert all(p.grad is None for p in model.critic.parameters())
    assert all(p.grad is None for p in model.value_head.parameters())
    assert any(p.grad is not None for p in model.actor.parameters())
    model.zero_grad(set_to_none=True)
    model(x).values.square().sum().backward()
    assert all(p.grad is None for p in model.actor.parameters())
    assert any(p.grad is not None for p in model.critic.parameters())
    assert not (
        {id(p) for p in model.actor.parameters()}
        & {id(p) for p in model.critic.parameters()}
    )


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_actor_only_calls_skip_critic_with_identical_policy(architecture):
    model = SpatialActorCritic(16, seed=5, architecture=architecture)
    x = torch.rand((2, 1505), generator=torch.Generator().manual_seed(4))
    full = model(x)

    def fail(*args):
        raise AssertionError("critic must not run")

    handle = model.critic.register_forward_pre_hook(fail)
    try:
        actor = model.policy_forward(x)
        assert torch.equal(actor.logits, full.logits)
        assert torch.equal(actor.hidden, full.hidden)
        assert torch.count_nonzero(actor.values) == 0
    finally:
        handle.remove()


def test_factored_spatial_scorer_matches_naive_concatenated_equations_and_gradients():
    head = _LocationHead(16)
    generator = torch.Generator().manual_seed(3)
    h = torch.rand((3, 16), generator=generator)
    nodes = torch.rand((3, 72, 24), generator=generator)
    features = torch.cat((h[:, None, :].expand(-1, 72, -1), nodes), 2)
    weight = torch.cat((head.context.weight, head.location.weight), 1)
    expected = F.linear(
        F.linear(features, weight, head.location.bias).relu(),
        head.score.weight,
        head.score.bias,
    ).squeeze(-1)
    actual = head(h, nodes)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    params = tuple(head.parameters())
    a = torch.autograd.grad(actual.square().sum(), params)
    b = torch.autograd.grad(expected.square().sum(), params)
    for left, right in zip(a, b, strict=True):
        torch.testing.assert_close(left, right, atol=5e-5, rtol=5e-5)


@pytest.mark.parametrize("architecture", ["graph_heads", "graph_sum_heads"])
def test_complete_graph_policy_and_value_are_equivariant_under_joint_relabeling(
    architecture,
):
    model = SpatialActorCritic(16, seed=8, architecture=architecture)
    other = deepcopy(model)
    rng = torch.Generator().manual_seed(15)
    t, v, e = (torch.randperm(n, generator=rng) for n in (19, 54, 72))
    x = torch.rand((2, 1505), generator=rng)
    y = torch.cat(
        (
            x[:, :171].reshape(2, 19, 9)[:, t].flatten(1),
            x[:, 171:1035].reshape(2, 54, 16)[:, v].flatten(1),
            x[:, 1035:1395].reshape(2, 72, 5)[:, e].flatten(1),
            x[:, 1395:],
        ),
        1,
    )
    other.tv, other.vt = model.tv[t][:, v], model.vt[v][:, t]
    other.ve, other.ev = model.ve[v][:, e], model.ev[e][:, v]
    other.et = model.et[e][:, t]
    a, b = model(x), other(y)
    expected = torch.cat(
        (
            a.logits[:, :72][:, e],
            a.logits[:, 72:126][:, v],
            a.logits[:, 126:180][:, v],
            a.logits[:, 180:199][:, t],
            a.logits[:, 199:],
        ),
        1,
    )
    torch.testing.assert_close(b.logits, expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(a.values, b.values, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(a.hidden, b.hidden, atol=2e-6, rtol=2e-5)
    # Relabeling is a mathematical network test; actual engine IDs never change.


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_checkpoint_strict_identity_and_real_ppo_resume(tmp_path, architecture):
    updater = PPOUpdater(
        SpatialActorCritic(16, seed=6, architecture=architecture),
        PPOConfig(epochs=1, gae_lambda=1),
        shuffle_seed=9,
    )
    policy = updater.policy()
    batch = collect_rollouts(
        EvaluationPolicy(policy, "random", 0),
        [4289000000],
        n_players=3,
        max_actions=32,
        batch_size=1,
        record_players=(0,),
        policy_tag=policy.tag,
    )
    updater.save(tmp_path / "before.pt")
    resumed = PPOUpdater.load(tmp_path / "before.pt")
    a, b = updater.update(batch), resumed.update(batch)
    assert a == b
    for name, value in updater.model.state_dict().items():
        assert torch.equal(value, resumed.model.state_dict()[name])
    updater.save(tmp_path / "after.pt")
    payload = torch.load(tmp_path / "after.pt", weights_only=True)
    payload["model"]["resource_codes"][0, 0] += 0.01
    torch.save(payload, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="fixed"):
        PPOUpdater.load(tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="isolates"):
        PPOUpdater(updater.model, replace(updater.config, critic_updates_trunk=False))


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_actor_training_keeps_every_critic_tensor_and_value_exact(architecture):
    model = SpatialActorCritic(16, seed=2, architecture=architecture)
    batch = collect_rollouts(
        PPOUpdater(model).policy(),
        [4289000100],
        n_players=3,
        max_actions=48,
        batch_size=1,
    )
    demos = Demonstrations.from_rollouts(batch)
    lessons = TacticalLessons(demos, np.zeros((len(demos), 254), np.bool_))
    saved = {
        name: value.clone()
        for name, value in model.state_dict().items()
        if name.startswith(("critic.", "value_head."))
    }
    x = torch.from_numpy(demos.observations.copy())
    values = model(x).values.detach().clone()
    trainer = LessonTrainer(model, seed=4)
    trainer.fit(lessons)
    assert all(
        torch.equal(value, model.state_dict()[name]) for name, value in saved.items()
    )
    assert torch.equal(values, model(x).values)


def test_legacy_actor_only_path_retains_exact_fused_forward():
    model = ActorCritic(16, seed=11)
    x = torch.ones((2, 1505), dtype=torch.float32)
    a, b = model(x), model.policy_forward(x)
    assert torch.equal(a.logits, b.logits) and torch.equal(a.values, b.values)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_value_only_calls_skip_actor_and_heads(architecture):
    model = SpatialActorCritic(16, seed=4, architecture=architecture)
    x = torch.ones((2, 1505), dtype=torch.float32)
    expected = model(x).values

    def fail(*args):
        raise AssertionError("actor must not run")

    handle = model.actor.register_forward_pre_hook(fail)
    try:
        assert torch.equal(expected, model.value_forward(x))
    finally:
        handle.remove()


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_constructor_retains_cpu_float32_under_caller_defaults(architecture):
    device, dtype = torch.get_default_device(), torch.get_default_dtype()
    try:
        torch.set_default_device("meta")
        torch.set_default_dtype(torch.float64)
        model = SpatialActorCritic(16, seed=7, architecture=architecture)
        assert all(
            p.device.type == "cpu" and p.dtype == torch.float32
            for p in model.parameters()
        )
        assert all(b.device.type == "cpu" for b in model.buffers())
    finally:
        torch.set_default_device(device)
        torch.set_default_dtype(dtype)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_actor_only_game_evaluation_preserves_actions_rng_and_rejects_ppo(architecture):
    model = SpatialActorCritic(16, seed=2, architecture=architecture)
    updater = PPOUpdater(model)
    full = updater.policy()
    actor = NeuralPolicy(model, policy_version="test", compute_values=False)
    a = collect_rollouts(full, [4289000200], n_players=3, max_actions=64, batch_size=1)
    b = collect_rollouts(actor, [4289000200], n_players=3, max_actions=64, batch_size=1)
    assert a.episodes == b.episodes
    np.testing.assert_array_equal(a.actions, b.actions)
    np.testing.assert_array_equal(a.log_probs, b.log_probs)
    assert np.isfinite(a.values).all() and np.isnan(b.values).all()
    with pytest.raises(ValueError):
        updater.update(b)
    assert updater.updates == 0 and not updater.optimizer.state


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_spatial_complete_discard_joint_likelihood_and_actor_only_values(architecture):
    model = SpatialActorCritic(16, seed=8, architecture=architecture)
    obs = np.ones(1505, dtype=np.float32)
    request = Decision(0, Phase.DISCARD, obs, None, (2, 3, 3, 2, 2), 6)
    full, actor = NeuralPolicy(model), NeuralPolicy(model, compute_values=False)
    a, b = full((request,), (Random(7),))[0], actor((request,), (Random(7),))[0]
    assert a.action == b.action and a.log_prob == b.log_prob
    assert b.value is None and np.isfinite(a.value)
    counts = torch.tensor([a.action], dtype=torch.long)
    result = model.evaluate_actions(
        torch.from_numpy(obs[None].copy()),
        torch.zeros((1, 254), dtype=torch.bool),
        torch.tensor([-1]),
        torch.tensor([0]),
        torch.tensor([request.discard_hand]),
        counts,
        compute_entropy=False,
        compute_values=False,
    )
    assert abs(float(result.log_probs[0].detach()) - a.log_prob) < 3e-6
    assert sum(a.action) == 6


def test_summed_messages_distinguish_how_many_tiles_a_vertex_touches():
    """On identical tiles, averaging hides 1/2/3-tile vertices; adding does not."""
    x = torch.zeros((1, 1505))
    tiles, vertices, edges = (
        x[:, :171].reshape(19, 9),
        x[:, 171:1035].reshape(54, 16),
        x[:, 1035:1395].reshape(72, 5),
    )
    tiles[:, 0], tiles[:, 6] = 1, 4 / 36
    vertices[:, [4, 5, 14]] = 1
    edges[:, 4] = 1
    counts = torch.tensor([len(ids) for ids in GEOMETRY.vertex_tiles])
    spread = {}
    for architecture in ("graph_heads", "graph_sum_heads"):
        model = SpatialActorCritic(16, seed=8, architecture=architecture)
        nodes = model.actor.local(model._validate(x), model._relations())[1][0].detach()
        means = torch.stack([nodes[counts == n].mean(0) for n in (1, 2, 3)])
        spread[architecture] = float((means - means[0]).abs().max())
    assert spread["graph_heads"] < 1e-5 < 0.1 < spread["graph_sum_heads"]


def test_input_scale_is_fixed_and_checked_when_loading(tmp_path):
    updater = PPOUpdater(SpatialActorCritic(16, seed=3, architecture="graph_sum_heads"))
    path = tmp_path / "model.pt"
    updater.save(path)
    loaded = PPOUpdater.load(path)
    x = torch.rand((2, 1505), generator=torch.Generator().manual_seed(4))
    assert loaded.model.architecture == "graph_sum_heads"
    assert torch.equal(loaded.model(x).logits, updater.model(x).logits)
    data = torch.load(path, weights_only=True)
    data["model"]["input_scale"][0] = 2
    torch.save(data, path)
    with pytest.raises(ValueError, match="fixed model buffer"):
        PPOUpdater.load(path)
