"""Teach a fresh actor to copy greedy-v1 from an endless stream of new games.

Worker processes play greedy self-play and label every non-forced decision. Some
games add random legal moves so the student also sees positions that follow
mistakes; labels stay greedy. Rows are used once, so nothing is archived. The
critic is untouched, no PPO runs and no checkpoint is promoted.
"""

import argparse
from dataclasses import asdict, dataclass
import json
from math import cos, pi
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch

from catan.state import Phase
from learning.evaluation import evaluate_neural
from learning.policy import NeuralPolicy
from learning.ppo import PPOUpdater
from learning.spatial import SpatialActorCritic
from learning.tracked import load_player
from rl.env import CatanEnv
from rl.policies import greedy_policy, random_policy

# Outside every earlier training, development, test and diagnostic range.
TRAIN_SEEDS, DEVELOPMENT_SEEDS, TEST_SEEDS = 5_000_000_000, 5_900_000_000, 6_000_000_000
NOISE = (0.0, 0.0, 0.1, 0.3)
SETUP = (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD)


@dataclass(frozen=True)
class CopyConfig:
    chunks: int = 90
    games_per_chunk: int = 360
    batch_size: int = 512
    learning_rate: float = 1e-3
    final_rate: float = 0.05
    clip_norm: float = 1.0
    hidden_size: int = 128
    architecture: str = "graph_sum_heads"
    model_seed: int = 1
    keep: float = 0.5
    development_games: int = 60

    def __post_init__(self):
        if min(self.chunks, self.games_per_chunk, self.batch_size) < 1:
            raise ValueError("chunks, games and batch size must be positive")
        if self.chunks * self.games_per_chunk > DEVELOPMENT_SEEDS - TRAIN_SEEDS:
            raise ValueError("training games would reach development seeds")
        if not 0 < self.keep <= 1 or not 0 < self.final_rate <= 1:
            raise ValueError("keep and final_rate must lie in (0, 1]")


def label_game(job):
    """One game's (observations, masks, actions, phases, hands, counts)."""
    seed, players, noise, keep = job
    env = CatanEnv()
    request = env.reset(seed, n_players=players)
    rng = Random(f"copy-greedy-v1:{seed}")
    rows = []
    while request is not None:
        action = greedy_policy(request, rng)
        discard = request.discard_hand is not None
        if discard or request.mask.sum() > 1:
            if request.phase in SETUP or rng.random() < keep:
                rows.append(
                    (
                        request.observation,
                        np.zeros(254, np.bool_) if discard else request.mask,
                        -1 if discard else action,
                        int(request.phase),
                        request.discard_hand if discard else (0,) * 5,
                        action if discard else (0,) * 5,
                    )
                )
            if noise and rng.random() < noise:
                action = random_policy(request, rng)
        env.step(action, player=request.player)
        request = env.decision()
    types = (np.float32, np.bool_, np.int64, np.int64, np.int64, np.int64)
    return tuple(np.asarray(c, dtype=t) for c, t in zip(zip(*rows), types))


def chunk_jobs(config, chunk):
    first = chunk * config.games_per_chunk
    return [
        (TRAIN_SEEDS + g, 3 + g % 2, NOISE[g // 2 % len(NOISE)], config.keep)
        for g in range(first, first + config.games_per_chunk)
    ]


def join(games):
    return tuple(np.concatenate(column) for column in zip(*games))


def log_likelihood(model, data, rows):
    """Greedy's move, or its complete five-count discard, under the model."""
    observations, masks, actions, _, hands, counts = (c[rows] for c in data)
    discards = np.flatnonzero(actions == -1)
    arrays = (observations, masks, actions, discards, hands[discards], counts[discards])
    device = next(model.parameters()).device
    return model.evaluate_actions(
        *(torch.from_numpy(array).to(device) for array in arrays),
        compute_entropy=False,
        compute_values=False,
    ).log_probs


def score(model, data):
    """Per-phase loss, loss from guessing uniformly, and top-choice agreement."""
    logs, picks = [], []
    device = next(model.parameters()).device
    with torch.no_grad():
        for start in range(0, len(data[2]), 512):
            rows = np.arange(start, min(start + 512, len(data[2])))
            logs.append(log_likelihood(model, data, rows).cpu().numpy())
            logits = model.policy_logits(torch.from_numpy(data[0][rows]).to(device))
            legal = torch.from_numpy(data[1][rows]).to(device)
            picks.append(logits.masked_fill(~legal, -torch.inf).argmax(1).cpu().numpy())
    logs, picks = np.concatenate(logs), np.concatenate(picks)
    flat = data[2] >= 0
    groups = {"ALL_FLAT": flat}
    groups.update({p.name: data[3] == p for p in Phase if (data[3] == p).any()})
    result = {}
    for name, rows in groups.items():
        entry = dict(rows=int(rows.sum()), loss=round(float(-logs[rows].mean()), 4))
        if name != Phase.DISCARD.name:
            entry["uniform_loss"] = round(float(np.log(data[1][rows].sum(1)).mean()), 4)
            entry["agreement"] = round(float((picks == data[2])[rows].mean()), 4)
        result[name] = entry
    return result


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class GreedyCourse:
    """What to teach: the model, its lessons and how the finished model is saved."""

    label = staticmethod(label_game)
    jobs = staticmethod(chunk_jobs)

    @staticmethod
    def model(config):
        return SpatialActorCritic(
            config.hidden_size, seed=config.model_seed, architecture=config.architecture
        )

    @staticmethod
    def development(config):
        return [
            (DEVELOPMENT_SEEDS + g, 3 + g % 2, 0.0, config.keep)
            for g in range(config.development_games)
        ]

    @staticmethod
    def save(model, path):
        # Zero PPO counters: the critic is still untrained.
        PPOUpdater(model).save(path)


def train(
    output,
    config,
    *,
    workers=3,
    threads=4,
    resume=False,
    course=GreedyCourse,
    device="cpu",
):
    """Run fixed chunks. pause.request stops at a chunk boundary; resume is exact."""
    output = Path(output)
    cursor, identity = output / "cursor.pt", asdict(config)
    model = course.model(config).to(device)
    actor = [
        p
        for name, p in model.named_parameters()
        if not name.startswith(("critic.", "value_head."))
    ]
    optimizer = torch.optim.Adam(actor, lr=config.learning_rate, eps=1e-5, fused=True)
    done, history = 0, []
    if resume:
        saved = torch.load(cursor, weights_only=True, map_location=device)
        if saved["config"] != identity:
            raise ValueError("resume needs the stored configuration")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        done, history = saved["chunks"], json.loads(saved["history"])
    else:
        output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(threads)
    with get_context("spawn").Pool(workers) as pool:
        development = join(pool.map(course.label, course.development(config), 4))
        if not history:
            history.append(dict(chunk=0, rows=0, development=score(model, development)))

        def prefetch(chunk):
            if chunk < config.chunks:
                return pool.map_async(course.label, course.jobs(config, chunk), 8)

        pending = prefetch(done)
        while done < config.chunks and not (output / "pause.request").exists():
            started = perf_counter()
            data = join(pending.get())
            waited = perf_counter() - started
            pending = prefetch(done + 1)
            order = np.random.default_rng((config.model_seed, done)).permutation(
                len(data[2])
            )
            batches = len(order) // config.batch_size
            total = torch.zeros((), device=device)
            for i in range(batches):
                progress = (done + i / batches) / config.chunks
                shape = (1 + cos(pi * progress)) / 2
                rate = config.final_rate + (1 - config.final_rate) * shape
                optimizer.param_groups[0]["lr"] = config.learning_rate * rate
                rows = order[i * config.batch_size : (i + 1) * config.batch_size]
                loss = -log_likelihood(model, data, rows).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    actor, config.clip_norm, error_if_nonfinite=True
                )
                optimizer.step()
                total += loss.detach()
            done += 1
            record = dict(
                chunk=done,
                rows=history[-1]["rows"] + batches * config.batch_size,
                training_loss=round(float(total) / batches, 4),
                seconds=round(perf_counter() - started, 1),
                waited=round(waited, 1),
            )
            if done % 5 == 0 or done in (1, config.chunks):
                record["development"] = score(model, development)
            history.append(record)
            torch.save(
                dict(
                    config=identity,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    chunks=done,
                    history=json.dumps(history),
                ),
                output / "cursor.tmp",
            )
            os.replace(output / "cursor.tmp", cursor)
            write_json(output / "history.json", dict(config=identity, history=history))
            shown = {k: v for k, v in record.items() if k != "development"}
            flat = record.get("development", {}).get("ALL_FLAT", {})
            shown.update({f"unseen_{k}": v for k, v in flat.items() if k != "rows"})
            print(json.dumps(shown), flush=True)
    if done == config.chunks:
        course.save(model.cpu().eval(), output / "final.pt")
    return model


def _play(job):
    checkpoint, seeds, deterministic, judge = job
    torch.set_num_threads(1)
    options = dict(
        deterministic=deterministic,
        policy_version="copy-greedy-v1",
        compute_values=False,
    )
    model, env_factory = load_player(checkpoint)
    if judge is None:
        policy = NeuralPolicy(model, **options)
    else:
        from scripts.opening_planner import Judge, PlannerPolicy

        policy = PlannerPolicy(model, Judge.load(judge), **options)
    return evaluate_neural(policy, seeds, batch_size=8, env_factory=env_factory)[
        "records"
    ]


def examine(checkpoint, *, boards=96, workers=8, first_seed=TEST_SEEDS, judge=None):
    """Fresh boards, all seats, 3/4 players. Even play wins 2/7 of these roles.

    judge optionally names a saved opening judge that chooses the settlements.
    """
    seeds = [first_seed + i for i in range(boards)]
    groups = [seeds[i : i + 8] for i in range(0, boards, 8)]
    result = {"parity": 2 / 7, "boards": boards}
    with get_context("spawn").Pool(workers) as pool:
        jobs = [
            (str(checkpoint), g, mode, judge) for mode in (True, False) for g in groups
        ]
        played = pool.map(_play, jobs, 1)
    rng = np.random.default_rng(71)
    for m, mode in enumerate(("top_choice", "sampled")):
        part = played[m * len(groups) : (m + 1) * len(groups)]
        records = [r for group in part for r in group]
        for opponent in ("greedy", "random"):
            chosen = [r for r in records if r["opponent"] == opponent]
            wins = np.array([r["winner"] == r["candidate_seat"] for r in chosen])
            owner = np.array([r["seed"] for r in chosen])
            rates = np.array([wins[owner == s].mean() for s in seeds])
            draws = rates[rng.integers(boards, size=(10000, boards))].mean(1)
            result[f"{mode}_vs_{opponent}"] = dict(
                roles=len(chosen),
                wins=int(wins.sum()),
                cutoffs=sum(r["truncated"] for r in chosen),
                win_rate=float(wins.mean()),
                board_bootstrap_95=np.quantile(draws, (0.025, 0.975)).tolist(),
                board_rates=rates.tolist(),
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "examine"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunks", type=int, default=CopyConfig.chunks)
    parser.add_argument("--games", type=int, default=CopyConfig.games_per_chunk)
    parser.add_argument("--rate", type=float, default=CopyConfig.learning_rate)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--boards", type=int, default=96)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        config = CopyConfig(
            chunks=args.chunks, games_per_chunk=args.games, learning_rate=args.rate
        )
        train(
            args.output,
            config,
            workers=args.workers,
            threads=args.threads,
            resume=args.resume,
        )
    else:
        result = examine(
            args.output / "final.pt", boards=args.boards, workers=args.workers
        )
        write_json(args.output / "examination.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
