"""Teach a fresh network to play like the improved rules, with card memory.

The teacher is greedy-v1 with the six tested changes from scripts.rule_changes and
planned opening settlements. Half the games have one teacher among greedy seats, as
in the examination; in the rest every seat is a teacher. Only teacher seats give
lessons. Some games add random legal moves after the opening so the student also
sees positions that follow mistakes; labels are always the teacher's own choice.

Openings are planned once beforehand, so a rented machine needs no saved model.
"""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random

import numpy as np

from catan import engine as e
from catan.state import Phase, new_game
from learning import tracked
from rl.actions import action_index, action_mask
from rl.encoding import OBS_DIM, FlatEncoder
from rl.hand_tracking import TRACKED_OBS_DIM, HandBelief, tracked_features
from scripts.copy_greedy import (
    NOISE,
    CopyConfig,
    GreedyCourse,
    examine,
    train,
    write_json,
)
from scripts.opening_search import SETUP, BoardFacts, greedy_action
from scripts.rule_changes import changed_action

# Outside every earlier range.
TRAIN_SEEDS, DEVELOPMENT_SEEDS, TEST_SEEDS = 8_000_000_000, 8_900_000_000, 9_000_000_000
RULES = (
    "aimed_roads",
    "spare_roads",
    "robber_leader",
    "keep_target",
    "steal_tracked",
    "monopoly_tracked",
)
MAX_ACTIONS = 5000


@dataclass(frozen=True)
class TeachConfig(CopyConfig):
    chunks: int = 200
    node_width: int = 24
    keep: float = 1.0
    development_games: int = 200


def roles(game, development=False):
    """Seed, player count and teacher seats, fixed by the game's number alone."""
    players = 3 + game % 2
    if development or game // 2 % 2 == 0:
        teachers = (game // 4 % players,)
    else:
        teachers = tuple(range(players))
    return (DEVELOPMENT_SEEDS if development else TRAIN_SEEDS) + game, players, teachers


@lru_cache(1)
def _judge(path):
    from scripts.opening_planner import Judge

    return Judge.load(path)


def plan_opening(job):
    """Settlements in setup order: teachers plan, other seats open like greedy."""
    from scripts.opening_planner import plan

    game, development, judge = job
    seed, players, teachers = roles(game, development)
    state, judge = new_game(seed, players), _judge(judge)
    facts, spots = BoardFacts(state.board), []
    while state.phase in SETUP:
        action = greedy_action(state, facts)
        if state.phase == Phase.SETUP_SETTLEMENT:
            if state.current_player in teachers:
                action = e._SETTLEMENTS[plan(state, facts, judge)]
            spots.append(action.vertex)
        e.apply_action_inplace(state, action)
    return spots + [-1] * (8 - len(spots))


def plan_openings(judge, path, *, games, development=200, workers=12):
    jobs = [(g, False, str(judge)) for g in range(games)]
    jobs += [(g, True, str(judge)) for g in range(development)]
    with get_context("spawn").Pool(workers) as pool:
        spots = np.array(pool.map(plan_opening, jobs, 64), dtype=np.int8)
    np.savez_compressed(path, training=spots[:games], development=spots[games:])


def lessons(job):
    """One game's (observations, masks, actions, phases, hands, counts)."""
    (seed, players, teachers), opening, noise, keep, replay = job
    state = new_game(seed, players)
    if replay:  # The same board and opening with other dice.
        state.rng = Random(f"teach-rules-dice-v1:{seed}:{replay}")
    facts, encoder = BoardFacts(state.board), FlatEncoder(state.board)
    beliefs = {seat: HandBelief(state.hands, seat) for seat in teachers}
    rng, rows = Random(f"teach-rules-v1:{seed}:{replay}"), []
    for _ in range(MAX_ACTIONS):
        if state.phase == Phase.GAME_OVER:
            break
        discard, setup = state.phase == Phase.DISCARD, state.phase in SETUP
        player = state.discard_player if discard else state.current_player
        hands = beliefs[player].expected() if player in beliefs else None
        if state.phase == Phase.SETUP_SETTLEMENT:
            action = e._SETTLEMENTS[opening[state.setup_index]]
        elif setup or player not in beliefs:
            action = greedy_action(state, facts)
        else:
            action = changed_action(state, facts, RULES, hands)
        if player in beliefs:
            mask = np.zeros(254, np.bool_) if discard else action_mask(state)
            if discard or mask.sum() > 1:
                if setup or rng.random() < keep:
                    observation = np.empty(TRACKED_OBS_DIM, dtype=np.float32)
                    observation[:OBS_DIM] = encoder.encode(state)
                    observation[OBS_DIM:] = tracked_features(beliefs[player], hands)
                    rows.append(
                        (
                            observation,
                            mask,
                            -1 if discard else action_index(state, action),
                            int(state.phase),
                            state.hands[player].tolist() if discard else (0,) * 5,
                            action.resources if discard else (0,) * 5,
                        )
                    )
                if noise and not setup and not discard and rng.random() < noise:
                    action = rng.choice(list(e.legal_actions(state)))
        before = state.hands.copy()
        e.apply_action_inplace(state, action)
        if (before != state.hands).any():
            for belief in beliefs.values():
                belief.update(action, player, before, state.hands)
    types = (np.float32, np.bool_, np.int64, np.int64, np.int64, np.int64)
    return tuple(np.asarray(c, dtype=t) for c, t in zip(zip(*rows), types))


class RulesCourse(GreedyCourse):
    label = staticmethod(lessons)
    save = staticmethod(tracked.save)

    def __init__(self, openings):
        with np.load(openings) as data:
            self.training = data["training"].tolist()
            self.held_out = data["development"].tolist()

    def model(self, config):
        return tracked.TrackedActorCritic(
            config.hidden_size, seed=config.model_seed, node_width=config.node_width
        )

    def jobs(self, config, chunk):
        """Each planned board returns with new dice and a new noise level."""
        first, boards = chunk * config.games_per_chunk, len(self.training)
        return [
            (
                roles(g % boards),
                self.training[g % boards],
                NOISE[(g % boards // 4 + g // boards) % len(NOISE)],
                config.keep,
                g // boards,
            )
            for g in range(first, first + config.games_per_chunk)
        ]

    def development(self, config):
        return [
            (roles(g, True), self.held_out[g], 0.0, config.keep, 0)
            for g in range(config.development_games)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("openings", "train", "examine"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--openings", type=Path)
    parser.add_argument("--judge", type=Path)
    parser.add_argument("--chunks", type=int, default=TeachConfig.chunks)
    parser.add_argument("--games", type=int, default=TeachConfig.games_per_chunk)
    parser.add_argument("--batch", type=int, default=TeachConfig.batch_size)
    parser.add_argument("--rate", type=float, default=TeachConfig.learning_rate)
    parser.add_argument("--hidden", type=int, default=TeachConfig.hidden_size)
    parser.add_argument("--width", type=int, default=TeachConfig.node_width)
    parser.add_argument("--boards", type=int, default=96)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "openings":
        games = args.chunks * args.games
        plan_openings(args.judge, args.output, games=games, workers=args.workers)
    elif args.command == "train":
        config = TeachConfig(
            chunks=args.chunks,
            games_per_chunk=args.games,
            batch_size=args.batch,
            learning_rate=args.rate,
            hidden_size=args.hidden,
            node_width=args.width,
        )
        train(
            args.output,
            config,
            workers=args.workers,
            resume=args.resume,
            course=RulesCourse(args.openings),
            device=args.device,
        )
    else:
        result = examine(
            args.output / "final.pt",
            boards=args.boards,
            workers=args.workers,
            first_seed=TEST_SEEDS,
            judge=str(args.judge) if args.judge else None,
        )
        name = "examination.json" if args.judge else "examination-own-openings.json"
        write_json(args.output / name, result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
