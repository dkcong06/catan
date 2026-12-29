"""Let the tracked bot learn from its own games, in one bounded trial.

1. The critic learns to predict winners from games between copies of the teacher.
   It must then beat a prediction from the visible score on the bot's own unseen
   games, or the trial stops.
2. The bot plays tables of itself, of the frozen starting bot and of greedy, and
   learns from who won. Openings were planned beforehand, so settlements are part of
   the table, never a training choice. A few teacher lessons stay in every step.

Runs have fixed counts, save after every update and continue exactly with --resume.
examine plays the final test on fresh boards; no checkpoint is promoted.
"""

import argparse
from dataclasses import asdict, dataclass, field, replace
import json
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch

from catan import engine as e
from catan.state import Phase, new_game
from learning import tracked
from learning.policy import NeuralPolicy
from learning.self_play import (
    Learner,
    LearnerConfig,
    actor_state,
    copy_actor_to_critic,
)
from rl.collector import PolicySample, ReferencePolicy, collect_rollouts
from rl.encoding import FEATURE_SHAPES, FEATURE_SLICES, OBS_DIM, FlatEncoder
from rl.hand_tracking import (
    TRACKED_OBS_DIM,
    TRACKED_SCHEMA_VERSION,
    HandBelief,
    TrackedEnv,
    TrackedEnvFactory,
    tracked_features,
)
from scripts.copy_greedy import join, write_json
from scripts.opening_search import SETUP, BoardFacts, greedy_action
from scripts.rule_changes import changed_action
from scripts.teach_rules import RULES, RulesCourse, TeachConfig, lessons, roles

# Outside every earlier range.
DEVELOPMENT_SEEDS, TEST_SEEDS = 9_490_000_000, 9_500_000_000
HELD_OUT = 256  # Planned boards per player count kept for checking the critic.


@dataclass(frozen=True)
class TrialConfig:
    learner: LearnerConfig = field(default_factory=LearnerConfig)
    critic_chunks: int = 40
    critic_games: int = 480
    critic_keep: float = 0.33
    critic_start_rate: float = 1e-3
    check_games: int = 512
    updates: int = 400
    games_per_table: int = 8
    # Tables of each kind for three and for four players, every update.
    own_tables: int = 4
    previous_tables: int = 3
    greedy_tables: int = 1
    lesson_games: int = 1000
    seed: int = 1


class PlannedEnv(TrackedEnv):
    """The tracked environment with settlements placed from a list, and named dice."""

    __slots__ = ("_spots", "_dice", "_plan")

    def __init__(self, spots, dice, *, max_actions=5000):
        super().__init__(max_actions=max_actions)
        self._spots, self._dice, self._plan = spots, dice, None

    def reset(self, seed=None, *, n_players=4):
        super().reset(seed, n_players=n_players)
        self._plan = self._spots[seed]
        self._state.rng = Random(f"self-play-dice-v1:{seed}:{self._dice}")
        self._settle()
        return self.decision()

    def _settle(self):
        state = self._state
        while state.phase == Phase.SETUP_SETTLEMENT:
            spot = 72 + self._plan[state.setup_index]
            super().step(spot, player=state.current_player)

    def step(self, action, *, player):
        result = super().step(action, player=player)
        self._settle()
        return result


@dataclass(frozen=True)
class PlannedEnvFactory:
    spots: dict
    dice: int
    observation_dim = TRACKED_OBS_DIM
    observation_schema = TRACKED_SCHEMA_VERSION
    reward_scheme = TrackedEnvFactory.reward_scheme

    def __call__(self, *, max_actions):
        return PlannedEnv(self.spots, self.dice, max_actions=max_actions)


class Table:
    """One policy per seat. Moves with a single legal option skip every network."""

    def __init__(self, seats, tag="self-play-table"):
        self.seats, self.tag = tuple(seats), tag

    def __call__(self, decisions, rngs):
        output, groups = [None] * len(decisions), {}
        for i, decision in enumerate(decisions):
            if decision.mask is not None and decision.mask.sum() == 1:
                output[i] = PolicySample(int(decision.mask.argmax()), 0.0)
            else:
                policy = self.seats[decision.player]
                groups.setdefault(id(policy), (policy, []))[1].append(i)
        for policy, ids in groups.values():
            samples = policy([decisions[i] for i in ids], [rngs[i] for i in ids])
            for i, sample in zip(ids, samples, strict=True):
                output[i] = sample
        return tuple(output)


def _player(shape, weights, *, deterministic):
    model = tracked.TrackedActorCritic(shape[0], node_width=shape[1])
    weights = {k: torch.from_numpy(v.copy()) for k, v in weights.items()}
    if set(weights) != set(actor_state(model)):
        raise ValueError("a player needs exactly the actor's weights")
    model.load_state_dict(weights, strict=False)
    return NeuralPolicy(
        model.eval(),
        deterministic=deterministic,
        policy_version="self-play",
        compute_values=False,
    )


def play_table(job):
    """Games at one table; returns only the learning seats' decisions."""
    kind, players, seats, seeds, spots, number, shape, current, previous = job
    torch.set_num_threads(1)
    learner = _player(shape, current, deterministic=False)
    other = {
        "own": lambda: learner,
        "previous": lambda: _player(shape, previous, deterministic=True),
        "greedy": lambda: ReferencePolicy("greedy"),
    }[kind]()
    table = Table(learner if seat in seats else other for seat in range(players))
    return kind, collect_rollouts(
        table,
        seeds,
        n_players=players,
        batch_size=len(seeds),
        policy_seed=number,
        env_factory=PlannedEnvFactory(dict(zip(seeds, spots)), number),
        record_players=seats,
    )


class Boards:
    """Boards with planned openings, by player count and learning seat."""

    def __init__(self, openings):
        with np.load(openings) as data:
            self.spots = data["training"].tolist()
        self.full, self.solo = {3: [], 4: []}, {}
        for game in range(len(self.spots)):
            _, players, teachers = roles(game)
            if len(teachers) == players:
                self.full[players].append(game)
            else:
                self.solo.setdefault((players, teachers[0]), []).append(game)
        self.held_out = {}
        for players, games in self.full.items():
            cut = max(1, min(HELD_OUT, len(games) // 4))
            self.full[players], self.held_out[players] = games[:-cut], games[-cut:]

    def take(self, games, start, count):
        """count distinct boards, going round again when the list ends."""
        if count > len(games):
            raise ValueError("not enough planned boards for one table")
        chosen = [games[(start + i) % len(games)] for i in range(count)]
        return [roles(g)[0] for g in chosen], [self.spots[g] for g in chosen]


def table_jobs(config, boards, number, shape, current, previous):
    """Every table for one update, fixed by the update's number alone."""
    jobs, count = [], config.games_per_table
    for players in (3, 4):
        together = config.own_tables + config.previous_tables
        for t in range(together):
            start = (number * together + t) * count
            seeds, spots = boards.take(boards.full[players], start, count)
            if t < config.own_tables:
                kind, seats = "own", tuple(range(players))
            else:  # One learner, then two learners, against the starting bot.
                turn = number * config.previous_tables + t - config.own_tables
                seats = {turn % players}
                if turn // players % 2:
                    seats.add((turn + 1 + turn // players // 2) % players)
                kind, seats = "previous", tuple(sorted(seats))
            jobs.append((kind, players, seats, seeds, spots))
        for t in range(config.greedy_tables):
            turn = number * config.greedy_tables + t
            seat = turn % players
            games = boards.solo[players, seat]
            seeds, spots = boards.take(games, turn // players * count, count)
            jobs.append(("greedy", players, (seat,), seeds, spots))
    return [(*job, number, shape, current, previous) for job in jobs]


def score_features(observations):
    """What a simple look at the points shows: own points, rivals' points, players."""
    table = observations[:, FEATURE_SLICES["players"]].reshape(
        -1, *FEATURE_SHAPES["players"]
    )
    own, rivals = table[:, 0, 1], table[:, 1:, 1]
    best, total = rivals.max(1), rivals.sum(1)
    four = table[:, 3, 0]
    columns = (own, best, total, four, own * best, own * own, best * best)
    columns += (own * four, best * four, own * total, total * total)
    return np.stack([np.ones_like(own), *columns], 1).astype(np.float64)


def fit_score(features, won, steps=25):
    """Logistic regression by Newton's method."""
    weights = np.zeros(features.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-features @ weights))
        curve = features.T @ (features * (p * (1 - p))[:, None])
        curve += 1e-3 * np.eye(len(weights))
        weights += np.linalg.solve(curve, features.T @ (won - p) - 1e-3 * weights)
    return weights


def watched_game(job):
    """One game between teachers: some positions of every seat, and who won."""
    seed, players, spots, dice, noise, keep = job
    state = new_game(seed, players)
    state.rng = Random(f"critic-dice-v1:{seed}:{dice}")
    facts, encoder = BoardFacts(state.board), FlatEncoder(state.board)
    beliefs = [HandBelief(state.hands, seat) for seat in range(players)]
    rng, rows, owners = Random(f"critic-v1:{seed}:{dice}"), [], []
    for _ in range(5000):
        if state.phase == Phase.GAME_OVER:
            break
        discard = state.phase == Phase.DISCARD
        player = state.discard_player if discard else state.current_player
        hands = beliefs[player].expected()
        if state.phase == Phase.SETUP_SETTLEMENT:
            action = e._SETTLEMENTS[spots[state.setup_index]]
        else:
            if state.phase in SETUP:
                action = greedy_action(state, facts)
            else:
                action = changed_action(state, facts, RULES, hands)
            if rng.random() < keep:
                row = np.empty(TRACKED_OBS_DIM, dtype=np.float32)
                row[:OBS_DIM] = encoder.encode(state)
                row[OBS_DIM:] = tracked_features(beliefs[player], hands)
                rows.append(row)
                owners.append(player)
            if noise and state.phase not in SETUP and not discard:
                if rng.random() < noise:
                    action = rng.choice(list(e.legal_actions(state)))
        before = state.hands.copy()
        e.apply_action_inplace(state, action)
        if (before != state.hands).any():
            for belief in beliefs:
                belief.update(action, player, before, state.hands)
    won = np.array(owners, dtype=np.int64) == e.winner(state)
    return np.array(rows, dtype=np.float32), won.astype(np.float32)


def critic_jobs(config, boards, chunk):
    jobs, half = [], config.critic_games // 2
    for players in (3, 4):
        games = boards.full[players]
        for i in range(chunk * half, (chunk + 1) * half):
            game = games[i % len(games)]
            noise = (0.0, 0.05)[(i // 2 + i // len(games)) % 2]
            jobs.append(
                (
                    roles(game)[0],
                    players,
                    boards.spots[game],
                    i // len(games),
                    noise,
                    config.critic_keep,
                )
            )
    return jobs


def check_critic(learner, tables, weights):
    """Squared error of the critic and of the score, by game, on unseen games."""
    errors = []
    for _, batch in tables:
        winners = np.array([ep.winner for ep in batch.episodes])
        won = batch.players == winners[batch.episode_indices]
        critic = learner.values(batch.observations).clip(0, 1)
        score = 1 / (1 + np.exp(-score_features(batch.observations) @ weights))
        for game in range(len(batch.episodes)):
            rows = batch.episode_indices == game
            even = np.full(len(won), 1 / batch.episodes[game].players)
            errors.append(
                [np.mean((p[rows] - won[rows]) ** 2) for p in (critic, score, even)]
            )
    errors = np.array(errors)
    ids = np.random.default_rng(127).integers(len(errors), size=(10000, len(errors)))
    gain = errors[:, 1] - errors[:, 0]
    interval = np.quantile(gain[ids].mean(1), (0.025, 0.975))
    return dict(
        games=len(errors),
        critic_error=round(float(errors[:, 0].mean()), 5),
        score_error=round(float(errors[:, 1].mean()), 5),
        even_error=round(float(errors[:, 2].mean()), 5),
        better_by=round(float(gain.mean()), 5),
        better_by_95=interval.round(5).tolist(),
        passed=bool(interval[0] > 0),
    )


def _save(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _frozen(state):
    """An independent copy that later learning cannot change."""
    return {k: v.detach().cpu().numpy().copy() for k, v in state.items()}


def train_critic(learner, config, boards, pool, history):
    """Teach the critic, then compare it with the score on the bot's own games."""
    copy_actor_to_critic(learner.model)
    kept, pending = [], None
    for chunk in range(config.critic_chunks):
        started = perf_counter()
        pending = pending or pool.map_async(
            watched_game, critic_jobs(config, boards, chunk), 8
        )
        games = pending.get()
        pending = (
            pool.map_async(watched_game, critic_jobs(config, boards, chunk + 1), 8)
            if chunk + 1 < config.critic_chunks
            else None
        )
        x, y = (np.concatenate(column) for column in zip(*games))
        rate = 1 - 0.9 * chunk / max(config.critic_chunks - 1, 1)
        error = learner.fit_values(x, y, rate=config.critic_start_rate * rate)
        kept.append((score_features(x), y))
        record = dict(
            critic_chunk=chunk + 1,
            rows=len(y),
            error=round(error, 5),
            seconds=round(perf_counter() - started, 1),
        )
        history.append(record)
        print(json.dumps(record), flush=True)
    weights = fit_score(*(np.concatenate(column) for column in zip(*kept)))
    shape = (learner.model.hidden_size, learner.model.node_width)
    current, jobs = _frozen(actor_state(learner.model)), []
    for players in (3, 4):
        games = boards.held_out[players][: config.check_games // 2]
        for i in range(0, len(games), 8):
            seeds, spots = boards.take(games[i : i + 8], 0, len(games[i : i + 8]))
            jobs.append(
                ("own", players, tuple(range(players)), seeds, spots)
                + (1_000_000, shape, current, None)
            )
    result = check_critic(learner, pool.map(play_table, jobs, 1), weights)
    print(json.dumps(result), flush=True)
    return result


def train(
    output,
    start,
    openings,
    config,
    *,
    workers=8,
    threads=4,
    device="cpu",
    resume=False,
):
    """The whole trial. pause.request stops it after the critic or any update.

    The number of updates may still be set on the first resume, because the critic
    can be taught on another machine before self-play begins.
    """
    torch.set_num_threads(threads)
    output, identity = Path(output), json.loads(json.dumps(asdict(config)))
    boards, cursor = Boards(openings), output / "cursor.pt"
    model, _ = tracked.load_player(start)
    if not isinstance(model, tracked.TrackedActorCritic):
        raise ValueError("self-play starts from a tracked bot")
    shape, previous = (model.hidden_size, model.node_width), _frozen(actor_state(model))
    learner = Learner(model.to(device), config.learner, seed=config.seed)
    history = []
    if resume:
        saved = torch.load(cursor, weights_only=True, map_location=device)
        stored = saved["config"]
        if not saved["learner"]["updates"]:
            stored = {**stored, "updates": identity["updates"]}
        if stored != identity:
            raise ValueError("resume needs the stored configuration")
        learner.load_state_dict(saved["learner"])
        history = json.loads(saved["history"])
    else:
        output.mkdir(parents=True, exist_ok=False)

    def commit():
        _save(
            cursor,
            dict(
                config=identity,
                learner=learner.state_dict(),
                history=json.dumps(history),
            ),
        )
        write_json(output / "history.json", dict(config=identity, history=history))

    with get_context("spawn").Pool(workers) as pool:
        if not resume:
            result = train_critic(learner, config, boards, pool, history)
            history.append(dict(critic=result))
            commit()
        if not next(r["critic"] for r in history if "critic" in r)["passed"]:
            print("critic is no better than the score; stopping", flush=True)
            return learner.model
        if (output / "pause.request").exists():
            return learner.model
        course = RulesCourse(openings)
        jobs = course.jobs(TeachConfig(games_per_chunk=config.lesson_games), 0)
        taught = join(pool.map(lessons, jobs, 8))

        def play(number):
            """Games number are played by the version before the latest one."""
            weights = _frozen(learner.players[max(0, number - 1)])
            jobs = table_jobs(config, boards, number, shape, weights, previous)
            jobs.sort(key=lambda job: job[0] == "greedy")  # Quick tables last.
            return pool.map_async(play_table, jobs, 1)

        pending = play(learner.updates) if learner.updates < config.updates else None
        while learner.updates < config.updates:
            if (output / "pause.request").exists():
                break
            started, number = perf_counter(), learner.updates
            tables = pending.get()
            waited = perf_counter() - started
            # The next games start now, with the version that exists before learning.
            if number + 1 < config.updates:
                pending = play(number + 1)
            record = learner.update(
                tables, max(0, number - 1), number / config.updates, taught
            )
            wins = {}
            for kind, batch in tables:
                if kind != "own":  # Share of learning seats that won.
                    ends = batch.last_rows[batch.last_rows >= 0]
                    wins.setdefault(kind, []).extend(batch.rewards[ends])
            record = dict(
                update=learner.updates,
                **record,
                **{f"wins_{k}": round(float(np.mean(v)), 3) for k, v in wins.items()},
                seconds=round(perf_counter() - started, 1),
                waited=round(waited, 1),
            )
            history.append(record)
            commit()
            print(json.dumps(record), flush=True)
    if learner.updates == config.updates:
        tracked.save(learner.model.cpu().eval(), output / "final.pt")
    return learner.model


class _Shorter:
    """Gives an earlier bot the shorter observation it was trained on."""

    def __init__(self, policy):
        self.policy = policy

    def __call__(self, decisions, rngs):
        return self.policy(
            [replace(d, observation=d.observation[:OBS_DIM].copy()) for d in decisions],
            rngs,
        )


def _examiner(path, judge):
    from scripts.opening_planner import Judge, PlannerPolicy

    model, factory = tracked.load_player(path)
    options = dict(deterministic=True, policy_version="exam", compute_values=False)
    policy = (
        PlannerPolicy(model, Judge.load(judge), **options)
        if judge
        else NeuralPolicy(model, **options)
    )
    return policy if factory else _Shorter(policy)


def _examine(job):
    (bot, opponent), judge, players, seat, seeds = job
    torch.set_num_threads(1)
    hero = _examiner(bot, judge)
    other = (
        ReferencePolicy("greedy")
        if opponent == "greedy"
        else _examiner(opponent, judge)
    )
    batch = collect_rollouts(
        Table(hero if p == seat else other for p in range(players)),
        seeds,
        n_players=players,
        batch_size=len(seeds),
        policy_seed=17,
        env_factory=TrackedEnvFactory(),
        record_players=(seat,),
    )
    return [(ep.seed, ep.winner == seat, ep.truncated) for ep in batch.episodes]


def examine(matches, *, first_seed, boards, workers=12, judge=None):
    """Top-choice games, every seat, 3 and 4 players. Even play wins 2/7."""
    seeds = [first_seed + i for i in range(boards)]
    jobs = [
        (match, judge, players, seat, seeds[i : i + 8])
        for match in matches.values()
        for players in (3, 4)
        for seat in range(players)
        for i in range(0, boards, 8)
    ]
    with get_context("spawn").Pool(workers) as pool:
        played = pool.map(_examine, jobs, 1)
    each, result = len(jobs) // len(matches), {}
    ids = np.random.default_rng(131).integers(boards, size=(10000, boards))
    for m, name in enumerate(matches):
        games = [g for part in played[m * each : (m + 1) * each] for g in part]
        rates = np.array([np.mean([w for s, w, _ in games if s == x]) for x in seeds])
        result[name] = dict(
            games=len(games),
            wins=sum(bool(w) for _, w, _ in games),
            cutoffs=sum(t for _, _, t in games),
            win_rate=round(float(rates.mean()), 4),
            board_bootstrap_95=np.quantile(rates[ids].mean(1), (0.025, 0.975))
            .round(4)
            .tolist(),
            board_rates=rates.tolist(),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "examine"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=Path, required=True, help="the starting bot")
    parser.add_argument("--openings", type=Path)
    parser.add_argument("--updates", type=int, default=TrialConfig.updates)
    parser.add_argument("--critic-chunks", type=int, default=TrialConfig.critic_chunks)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bot", type=Path, help="examine: the bot to test")
    parser.add_argument("--older", type=Path, help="examine: also play this bot")
    parser.add_argument("--judge", type=Path)
    parser.add_argument("--boards", type=int, default=96)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        config = TrialConfig(updates=args.updates, critic_chunks=args.critic_chunks)
        train(
            args.output,
            args.start,
            args.openings,
            config,
            workers=args.workers,
            threads=args.threads,
            device=args.device,
            resume=args.resume,
        )
        return
    if args.output.exists():
        parser.error("output already exists")
    bot, start = str(args.bot), str(args.start)
    matches = {"new_vs_start": (bot, start), "new_vs_greedy": (bot, "greedy")}
    matches["start_vs_greedy"] = (start, "greedy")
    if args.older:
        matches["new_vs_older"] = (bot, str(args.older))
        matches["start_vs_older"] = (start, str(args.older))
    result = examine(
        matches,
        first_seed=DEVELOPMENT_SEEDS if args.development else TEST_SEEDS,
        boards=args.boards,
        workers=args.workers,
        judge=str(args.judge) if args.judge else None,
    )
    write_json(args.output, result)
    for name, row in result.items():
        print(
            name, row["wins"], row["games"], row["win_rate"], row["board_bootstrap_95"]
        )


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
