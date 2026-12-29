"""Self-play records real choices, learns from them and resumes exactly."""
# ruff: noqa: E402

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from catan.state import Phase
from learning import tracked
from learning.policy import NeuralPolicy
from learning.self_play import (
    CRITIC,
    Learner,
    LearnerConfig,
    actor_state,
    copy_actor_to_critic,
    evaluate,
    flat_columns,
)
from rl.collector import collect_rollouts
from rl.hand_tracking import TrackedEnvFactory
from scripts import self_play
from scripts.opening_planner import Judge, JudgeConfig, features, finished
from scripts.opening_search import BoardFacts
from scripts.self_play import Boards, PlannedEnvFactory, Table, TrialConfig
from scripts.teach_rules import new_game, plan_openings, roles

SHAPE = (16, 8)
SMALL = TrialConfig(
    learner=LearnerConfig(batch_size=128, lesson_batch=16, epochs=1),
    critic_chunks=2,
    critic_games=4,
    check_games=4,
    updates=3,
    games_per_table=1,
    own_tables=1,
    previous_tables=1,
    lesson_games=2,
)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("self-play")
    state = new_game(1, 3)
    facts = BoardFacts(state.board)
    width = len(features(finished(state, facts), facts, 0))
    rows = np.random.default_rng(0).random((64, width), dtype=np.float32)
    judge = folder / "judge.pt"
    config = JudgeConfig(hidden=8, members=2, epochs=1)
    Judge.fit(rows, rows[:, 0], np.full(64, 10), config).save(judge)
    plan_openings(judge, folder / "openings.npz", games=64, development=2, workers=2)
    model = tracked.TrackedActorCritic(SHAPE[0], seed=5, node_width=SHAPE[1])
    tracked.save(model, folder / "start.pt")
    return folder


def bot(seed=5):
    return tracked.TrackedActorCritic(SHAPE[0], seed=seed, node_width=SHAPE[1])


def sampler(model, **options):
    return NeuralPolicy(model, policy_version="self-play", **options)


def own_table(files, model, number=0, players=3, count=2):
    boards = Boards(files / "openings.npz")
    seeds, spots = boards.take(boards.full[players], 0, count)
    weights = self_play._frozen(actor_state(model))
    job = ("own", players, tuple(range(players)), seeds, spots)
    return self_play.play_table((*job, number, SHAPE, weights, None)), (seeds, spots)


def test_planned_settlements_are_placed_and_never_recorded(files):
    (_, batch), (seeds, spots) = own_table(files, bot())
    assert not (batch.phases == Phase.SETUP_SETTLEMENT).any()
    assert (batch.phases == Phase.SETUP_ROAD).sum() == 2 * 2 * 3
    env = PlannedEnvFactory(dict(zip(seeds, spots)), 0)(max_actions=5000)
    request = env.reset(seeds[0], n_players=3)
    while request.phase == Phase.SETUP_ROAD:
        request = env.step(int(request.mask.argmax()), player=request.player)
        request = env.decision()
    placed = np.flatnonzero(env._state.vertex_building).tolist()
    assert placed == sorted(spots[0][:6])
    assert all((b.hands == env._state.hands).all() for b in env._beliefs.values())


def test_games_repeat_exactly_and_dice_change_with_the_update(files):
    first, again, other = (own_table(files, bot(), n)[0][1] for n in (0, 0, 1))
    prints = [[ep.fingerprint for ep in b.episodes] for b in (first, again, other)]
    assert prints[0] == prints[1] != prints[2]
    assert np.array_equal(first.observations, again.observations)


def test_skipping_forced_moves_changes_nothing():
    policy = sampler(bot(), compute_values=False)
    options = dict(n_players=3, env_factory=TrackedEnvFactory(), batch_size=2)
    plain = collect_rollouts(policy, [71, 72], **options)
    quick = collect_rollouts(Table([policy] * 3), [71, 72], **options)
    assert [e.fingerprint for e in plain.episodes] == [
        e.fingerprint for e in quick.episodes
    ]
    assert np.array_equal(plain.log_probs, quick.log_probs)


def test_tables_give_every_seat_a_turn_with_distinct_boards(files):
    boards, seen = Boards(files / "openings.npz"), {}
    config = replace(SMALL, previous_tables=2, games_per_table=2)
    for number in range(24):
        for job in self_play.table_jobs(config, boards, number, SHAPE, {}, {}):
            kind, players, seats, seeds, spots = job[:5]
            assert len(set(seeds)) == len(seeds) == len(spots) == 2
            seen.setdefault((kind, players), set()).add(seats)
            if kind == "greedy":  # The planned opening belongs to the learning seat.
                games = [g for g in range(64) if roles(g)[0] in seeds]
                assert all(roles(g)[2] == seats for g in games)
    for players in (3, 4):
        alone = {(seat,) for seat in range(players)}
        assert seen["greedy", players] == alone
        assert alone < seen["previous", players]
        assert {len(s) for s in seen["previous", players]} == {1, 2}
        held = {roles(g)[0] for g in boards.held_out[players]}
        assert held and not held & {roles(g)[0] for g in boards.full[players]}


def test_critic_examples_are_labelled_by_the_winner(files):
    boards = Boards(files / "openings.npz")
    game = boards.full[4][0]
    job = (roles(game)[0], 4, boards.spots[game], 0, 0.0, 1.0)
    x, won = self_play.watched_game(job)
    points = x[:, self_play.FEATURE_SLICES["players"]][:, 1] * 10
    assert set(won) == {0.0, 1.0} and points[won == 1].max() >= 8
    assert won[-1] == 1  # Only the seat to move can finish the game.
    features_ = self_play.score_features(x)
    weights = self_play.fit_score(features_, won)
    chance = 1 / (1 + np.exp(-features_ @ weights))
    assert ((chance - won) ** 2).mean() < won.mean() * (1 - won.mean())


def test_learning_moves_the_right_tower_and_checks_who_played(files):
    model = bot()
    learner = Learner(model, SMALL.learner)
    copy_actor_to_critic(model)
    assert all(
        torch.equal(a, b)
        for a, b in zip(model.actor.parameters(), model.critic.parameters())
    )
    actor = {k: v.clone() for k, v in actor_state(model).items()}
    (kind, batch), _ = own_table(files, model)
    before = learner.values(batch.observations)
    learner.fit_values(batch.observations, np.ones(len(batch), np.float32), epochs=5)
    after = learner.values(batch.observations)
    assert abs(after - 1).mean() < abs(before - 1).mean()
    assert all(torch.equal(v, actor[k]) for k, v in actor_state(model).items())
    stats = learner.update([(kind, batch)], 0, 0.0)
    assert stats["steps"] and not all(
        torch.equal(v, actor[k]) for k, v in actor_state(model).items()
    )
    assert set(learner.players) == {0, 1}
    stats = learner.update([(kind, batch)], 0, 0.5)  # One version late is allowed.
    with pytest.raises(ValueError, match="unknown version"):
        learner.update([(kind, batch)], 0, 0.5)
    with pytest.raises(ValueError, match="do not match"):
        learner.update([(kind, batch)], 2, 0.5)


def test_rewarded_choices_become_more_likely(files):
    model = bot()
    config = replace(SMALL.learner, entropy=0.0, epochs=2, target_kl=1.0)
    learner = Learner(model, config)
    (kind, batch), _ = own_table(files, model)
    targets = learner._targets(batch)
    data = flat_columns(batch)
    choices = np.flatnonzero(data[1].sum(1) != 1)
    with torch.no_grad():
        old = evaluate(model, data, choices).log_probs.numpy()
    np.testing.assert_allclose(old, batch.log_probs[choices], atol=1e-4)
    learner.update([(kind, batch)], 0, 0.0)
    with torch.no_grad():
        new = evaluate(model, data, choices).log_probs.numpy()
    gain = targets.advantages[choices] - targets.advantages[choices].mean()
    assert np.dot(new - old, gain) > 0


def test_the_critic_must_beat_the_score(files):
    learner = Learner(bot(), SMALL.learner)
    kind, batch = own_table(files, learner.model, count=2)[0]
    won = batch.players == [batch.episodes[i].winner for i in batch.episode_indices]
    weights = np.zeros(12)  # Always one half.
    learner.values = lambda _: won.astype(np.float32)
    good = self_play.check_critic(learner, [(kind, batch)], weights)
    assert good["passed"] and good["critic_error"] == 0 and good["score_error"] == 0.25
    learner.values = lambda _: 1 - won.astype(np.float32)
    assert not self_play.check_critic(learner, [(kind, batch)], weights)["passed"]


def test_frozen_weights_ignore_later_learning():
    model = bot()
    weights = self_play._frozen(actor_state(model))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1)
    assert all(not np.array_equal(weights[k], v) for k, v in _learned(model))


def _learned(model):
    return [(k, v) for k, v in model.named_parameters() if not k.startswith(CRITIC)]


def test_trial_resumes_exactly_and_can_be_examined(files, tmp_path, monkeypatch):
    passed = self_play.check_critic
    monkeypatch.setattr(
        self_play, "check_critic", lambda *a: {**passed(*a), "passed": True}
    )
    start, openings = files / "start.pt", files / "openings.npz"
    whole = self_play.train(tmp_path / "a", start, openings, SMALL, workers=2)
    half, jobs = tmp_path / "b", self_play.table_jobs

    def stop_after_first(config, boards, number, *rest):
        if number == 1:
            (half / "pause.request").touch()
        return jobs(config, boards, number, *rest)

    monkeypatch.setattr(self_play, "table_jobs", stop_after_first)
    self_play.train(half, start, openings, SMALL, workers=2)
    assert not (half / "final.pt").exists()
    (half / "pause.request").unlink()
    monkeypatch.setattr(self_play, "table_jobs", jobs)
    again = self_play.train(half, start, openings, SMALL, workers=2, resume=True)
    assert all(
        torch.equal(a, b) for a, b in zip(whole.parameters(), again.parameters())
    )
    with pytest.raises(ValueError, match="stored configuration"):
        config = replace(SMALL, updates=4)
        self_play.train(half, start, openings, config, workers=1, resume=True)
    saved = torch.load(tmp_path / "a" / "final.pt", weights_only=True)["model"]
    first = tracked.load_player(start)[0].state_dict()
    assert any(
        not torch.equal(first[k], v) for k, v in saved.items() if k.startswith(CRITIC)
    )
    final = str(tmp_path / "a" / "final.pt")
    for opponent in ("greedy", str(start)):
        job = ((final, opponent), str(files / "judge.pt"), 3, 1, [9_490_000_900])
        assert len(self_play._examine(job)) == 1
