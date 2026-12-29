"""Teach a bot from positions replayed many times with fresh dice.

A game is played with the bot in one seat. At a few of its decisions every legal
option is tried many times: hidden cards are redealt from what the seat could know,
the improved rules play on, and the position a few turns later is scored by the bot's
win predictor. Finished games count as won or lost. Averaging removes most of the
luck that hides the value of a single choice.

Options at one decision share redeals and dice names. Simulations never read hidden
cards or the real game's dice.
"""

import argparse
from copy import copy
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from catan import engine as e
from catan.state import Phase, new_game
from rl.actions import action_index, action_mask
from rl.encoding import OBS_DIM, FlatEncoder
from rl.hand_tracking import TRACKED_OBS_DIM, HandBelief, tracked_features
from scripts.copy_greedy import write_json
from scripts.decision_losses import redeal
from scripts.opening_search import SETUP, BoardFacts, greedy_action
from scripts.rule_changes import changed_action
from scripts.teach_rules import RULES

MAX_ACTIONS = 5000
SIMPLE = RULES[:4]  # Simulated moves skip card memory: a third faster.
_NO_CARDS = (e.EndTurnAction, e.RobberMoveAction, e.KnightAction, e.RoadBuildingAction)


def observe(state, belief, encoder, out):
    """The acting seat's own tracked observation, written into out."""
    out[:OBS_DIM] = encoder.encode(state)
    out[OBS_DIM:] = tracked_features(belief)


def play_on(
    state, facts, belief, improved, horizons, encoder, rows, *, away, to_end=False
):
    """Play until the seat's last horizon; returns (horizons reached, winner).

    Horizon h is the start of the seat's h-th next turn, whose observation goes into
    rows. away says that another seat has moved since the seat's last turn began.
    Improved seats use the rules and the others play greedy. The winner is None unless
    the game ended. The state and belief are used up.
    """
    seat, turns, reached = belief.observer, 0, 0
    for _ in range(MAX_ACTIONS):
        phase = state.phase
        if phase == Phase.GAME_OVER:
            break
        if state.current_player != seat:
            away = True
        elif away and phase == Phase.ROLL:
            away = False
            turns += 1
            if reached < len(horizons) and turns == horizons[reached]:
                observe(state, belief, encoder, rows[reached])
                reached += 1
                if reached == len(horizons) and not to_end:
                    return reached, None
        player = (
            state.discard_player if phase == Phase.DISCARD else state.current_player
        )
        if player in improved:
            action = changed_action(state, facts, SIMPLE)
        else:
            action = greedy_action(state, facts)
        if reached == len(horizons) or isinstance(action, _NO_CARDS):
            e.apply_action_inplace(state, action)
            continue
        before = state.hands.copy()
        e.apply_action_inplace(state, action)
        belief.update(action, player, before, state.hands)
    return reached, e.winner(state)


def simulate(
    state, facts, belief, improved, name, count, horizons, encoder, score, to_end=False
):
    """Every legal option's value in count simulated games: (options, values).

    values has the shape (options, games, horizons), with one more column for the
    final result when to_end is set. score turns observations into win chances.
    """
    seat, options = belief.observer, list(e.legal_actions(state))
    shape = (len(options), count, len(horizons))
    rows = np.zeros((*shape, TRACKED_OBS_DIM), dtype=np.float32)
    values = np.full((*shape[:2], shape[2] + to_end), np.nan, dtype=np.float32)
    scored = np.zeros(shape, dtype=np.bool_)
    away = state.phase in SETUP
    for o, option in enumerate(options):
        for i in range(count):
            game, memory = state.copy(), copy(belief)
            game.rng = Random(f"simulated-lessons-v1:{name}:{i}")
            redeal(game, seat, game.rng, belief)
            before = game.hands.copy()
            e.apply_action_inplace(game, option)
            memory.update(option, seat, before, game.hands)
            reached, winner = play_on(
                game,
                facts,
                memory,
                improved,
                horizons,
                encoder,
                rows[o, i],
                away=away,
                to_end=to_end,
            )
            values[o, i, reached:] = winner == seat
            scored[o, i, :reached] = True
    if scored.any():
        values[..., : shape[2]][scored] = score(rows[scored])
    return options, values


def scorer(model):
    """The model's own win predictor as a plain function of observations."""
    import torch

    def score(rows):
        with torch.inference_mode():
            return model.value_forward(torch.from_numpy(rows)).numpy().clip(0, 1)

    return score


def practice_game(model, seed, players, seat, spots, dice, improved, per_game):
    """One game with the bot sampling its moves in one seat.

    Returns up to per_game of its real decisions, chosen uniformly over the game, as
    (state, belief, observation, mask, probabilities), and how many it had. Discards
    and planned settlements are left out.
    """
    import torch

    state = new_game(seed, players)
    state.rng = Random(f"simulated-lessons-dice-v1:{seed}:{dice}")
    facts, encoder = BoardFacts(state.board), FlatEncoder(state.board)
    beliefs = {s: HandBelief(state.hands, s) for s in {seat, *improved}}
    rng, kept, seen = Random(f"simulated-lessons-game-v1:{seed}:{dice}"), [], 0
    row = np.empty(TRACKED_OBS_DIM, dtype=np.float32)
    for _ in range(MAX_ACTIONS):
        if state.phase == Phase.GAME_OVER:
            break
        discard = state.phase == Phase.DISCARD
        player = state.discard_player if discard else state.current_player
        if state.phase == Phase.SETUP_SETTLEMENT:
            action = e._SETTLEMENTS[spots[state.setup_index]]
        elif player == seat and not discard:
            mask = action_mask(state)
            options = list(e.legal_actions(state))
            action = options[0]
            if len(options) > 1:
                observe(state, beliefs[seat], encoder, row)
                with torch.inference_mode():
                    logits = model.policy_forward(torch.from_numpy(row[None]))[0][0]
                    logits[torch.from_numpy(~mask)] = -torch.inf
                    chances = logits.softmax(0).numpy()
                ids = [action_index(state, option) for option in options]
                action = options[rng.choices(range(len(ids)), chances[ids])[0]]
                seen += 1
                place = len(kept) if len(kept) < per_game else rng.randrange(seen)
                if place < per_game:
                    kept[place : place + 1] = [
                        (state.copy(), copy(beliefs[seat]), row.copy(), mask, chances)
                    ]
        elif player in improved and state.phase not in SETUP:
            hands = beliefs[player].expected()
            action = changed_action(state, facts, RULES, hands)
        else:
            action = greedy_action(state, facts)
        before = state.hands.copy()
        e.apply_action_inplace(state, action)
        if (before != state.hands).any():
            for belief in beliefs.values():
                belief.update(action, player, before, state.hands)
    return facts, encoder, kept, seen


@dataclass(frozen=True)
class LessonConfig:
    games_per_chunk: int = 256
    positions: int = 6  # Decisions simulated per practice game.
    count: int = 8  # Simulated games per option.
    # The seat's next turns at which a simulation is scored. In 200 positions, scores
    # after 1, 2, 4 and 8 turns had true correlations of 0.72, 0.87, 0.94 and 0.96
    # with full games, and a game's luck was 3.9, 6.4, 10.0 and 15.3 points.
    horizons: tuple = (2, 4)
    held_out_boards: int = 256  # Per kind, player count and seat; never taught.


def lesson_job(config, boards, game, held_out=False):
    """Kind, players, seat, seed, openings and dice, fixed by the game's number."""
    kind, players = ("rules", "greedy")[game % 2], 3 + game // 2 % 2
    seat, turn = game // 4 % players, game // (4 * players)
    games = boards.full[players] if kind == "rules" else boards.solo[players, seat]
    cut = min(config.held_out_boards, len(games) // 4)
    if kind == "rules":  # Seats share these boards, so give each its own part.
        turn = turn * players + seat
    games = games[-cut:] if held_out else games[:-cut]
    seeds, spots = boards.take(games, turn % len(games), 1)
    dice = turn // len(games) + (1_000_000 if held_out else 0)
    return kind, players, seat, seeds[0], spots[0], dice


@lru_cache(1)
def _bot(path):
    import torch

    from learning import tracked

    torch.set_num_threads(1)
    return tracked.load_player(path)[0]


def lesson(job):
    """One practice game's simulated decisions as compact columns."""
    path, config, number, (kind, players, seat, seed, spots, dice) = job
    model = _bot(path)
    improved = set(range(players)) if kind == "rules" else {seat}
    facts, encoder, kept, seen = practice_game(
        model, seed, players, seat, spots, dice, improved - {seat}, config.positions
    )
    rows = []
    for n, (state, belief, observation, mask, chances) in enumerate(kept):
        options, values = simulate(
            state,
            facts,
            belief,
            improved,
            f"{seed}:{dice}:{n}",
            config.count,
            config.horizons,
            encoder,
            scorer(model),
        )
        # Luck shared by every option in one simulated game says nothing about them.
        noise = values - values.mean(0, keepdims=True)
        noise = (noise - noise.mean(1, keepdims=True))[..., 1]
        average = np.zeros((2, len(mask)), dtype=np.float32)
        average[:, [action_index(state, a) for a in options]] = values.mean(1).T
        rows.append(
            (
                observation,
                mask,
                *average,
                np.log(np.maximum(chances, 1e-30)).astype(np.float32),
                np.float32(noise.var() * config.count / max(1, config.count - 1)),
                int(state.phase),
                int(state.vp[seat]),
                number,
                kind == "greedy",
                players,
                seat,
                seen,
            )
        )
    return rows


COLUMNS = (
    ("observations", np.float32),
    ("masks", np.bool_),
    ("early", np.float32),  # Average value at the first horizon,
    ("values", np.float32),  # and at the second.
    ("own", np.float32),
    ("noise", np.float32),
    ("phases", np.int8),
    ("points", np.int8),
    ("games", np.int64),
    ("greedy", np.bool_),
    ("players", np.int8),
    ("seats", np.int8),
    ("decisions", np.int16),
)


def make(output, bot, openings, config, *, chunks, workers, held_out=False):
    """Save numbered chunks of lessons. Finished chunks are kept when run again."""
    from scripts.self_play import Boards

    output, boards = Path(output), Boards(openings)
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(
        config=json.loads(json.dumps(asdict(config))),
        held_out=held_out,
        bot=hashlib.sha256(Path(bot).read_bytes()).hexdigest(),
    )
    record = output / "config.json"
    if record.exists() and json.loads(record.read_text()) != identity:
        raise ValueError("this folder holds lessons made another way")
    write_json(record, identity)
    size, started = config.games_per_chunk, perf_counter()
    with get_context("spawn").Pool(workers) as pool:
        for chunk in chunks:
            path = output / f"lessons-{chunk:05}.npz"
            if path.exists():
                continue
            numbers = range(chunk * size, (chunk + 1) * size)
            jobs = [
                (str(bot), config, g, lesson_job(config, boards, g, held_out))
                for g in numbers
            ]
            rows = [row for part in pool.map(lesson, jobs, 1) for row in part]
            columns = {
                name: np.asarray(column, dtype=kind)
                for (name, kind), column in zip(COLUMNS, zip(*rows), strict=True)
            }
            partial = path.with_suffix(".tmp")
            with partial.open("wb") as file:
                np.savez_compressed(file, **columns)
            os.replace(partial, path)
            shown = dict(chunk=chunk, lessons=len(rows))
            shown["minutes"] = round((perf_counter() - started) / 60, 1)
            print(json.dumps(shown), flush=True)


def read(folder):
    """Every finished chunk's columns, in order."""
    paths = sorted(Path(folder).glob("lessons-*.npz"))
    if not paths:
        raise ValueError("no lessons here")
    parts = []
    for path in paths:
        with np.load(path) as data:
            parts.append([data[name] for name, _ in COLUMNS])
    names = (name for name, _ in COLUMNS)
    return {n: np.concatenate(column) for n, column in zip(names, zip(*parts))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bot", type=Path, required=True)
    parser.add_argument("--openings", type=Path, required=True)
    parser.add_argument("--first", type=int, default=0, help="first chunk number")
    parser.add_argument("--step", type=int, default=1, help="for sharing the chunks")
    parser.add_argument("--chunks", type=int, required=True)
    parser.add_argument("--positions", type=int, default=LessonConfig.positions)
    parser.add_argument("--count", type=int, default=LessonConfig.count)
    parser.add_argument("--games", type=int, default=LessonConfig.games_per_chunk)
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    make(
        args.output,
        args.bot,
        args.openings,
        LessonConfig(
            games_per_chunk=args.games, positions=args.positions, count=args.count
        ),
        chunks=[args.first + i * args.step for i in range(args.chunks)],
        workers=args.workers,
        held_out=args.held_out,
    )


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
