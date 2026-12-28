"""Measure which of greedy's decisions after the opening settlements lose games.

One seat opens with the planner and then plays greedy-v1 against greedy opponents.
From each finished game, one decision of every kind is examined: each legal choice
is played out many times with greedy everywhere, and the apparent best is then
compared with greedy's choice on fresh simulations, so lucky picks earn nothing.

Simulations never see hidden cards. Opponents' hands are drawn from what a careful
watcher could work out (rl.hand_tracking), unseen development cards are redealt
to agree with public counts, and dice are always fresh. Offline analysis only: no policy uses this.
"""

import argparse
from collections import defaultdict
from copy import copy
import json
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from catan import engine as e
from catan.actions import DiscardAction
from catan.cards import DevelopmentCard
from catan.state import Phase, new_game
from rl.hand_tracking import HandBelief
from scripts.opening_search import SETUP, BoardFacts, finish, greedy_action

FIRST_SEED = 6_500_000_000  # Outside every earlier range.
ROUNDS = (16, 32, 64)  # Games per choice; half the choices survive each round.
FRESH = 160  # Paired games for the final comparison.
MAX_ACTIONS = 5000
_CARDS = (e.KnightAction, e.RoadBuildingAction, e.MonopolyAction, e.YearOfPlentyAction)
_NAMES = {
    e.RoadAction: "road",
    e.SettlementAction: "settlement",
    e.CityAction: "city",
    e.BankTradeAction: "trade",
    e.EndTurnAction: "end_turn",
    e.BuyDevelopmentAction: "buy_card",
    e.RollAction: "roll",
    **dict.fromkeys(_CARDS, "play_card"),
}


def actor(state):
    return (
        state.discard_player if state.phase == Phase.DISCARD else state.current_player
    )


def kind(state, action):
    """Group a decision by its phase and, on the main turn, by greedy's choice."""
    if state.phase == Phase.MAIN:
        return "main_" + _NAMES[type(action)]
    return state.phase.name.lower()


def redeal(state, seat, rng, belief=None):
    """Replace everything seat cannot see with a random deal that fits public facts.

    With a HandBelief, resource cards follow the seat's memory of public events.
    Without one they fit only the bank and the hand sizes.
    """
    others = [p for p in range(state.n_players) if p != seat]
    if state.development_new[others].any():
        raise ValueError("opponents cannot hold cards bought this turn here")
    if belief is not None:
        state.hands[:] = belief.sample(rng)
    else:
        cards = [r for r in range(5) for _ in range(int(state.hands[others, r].sum()))]
        rng.shuffle(cards)
        for player in others:
            size = int(state.hands[player].sum())
            state.hands[player] = np.bincount(cards[:size], minlength=5)
            del cards[:size]
    held = state.development[others].sum(1).tolist()
    if any(held):
        unseen = state.development[others].sum(0) + state.development_deck
        cards = [c for c in range(5) for _ in range(int(unseen[c]))]
        points = DevelopmentCard.VICTORY_POINT
        public = [int(state.vp[p] - state.development[p, points]) for p in others]
        for _ in range(50):
            rng.shuffle(cards)
            ends = np.cumsum([0, *held]).tolist()
            deals = [
                np.bincount(cards[a:b], minlength=5) for a, b in zip(ends, ends[1:])
            ]
            # A seat already at ten points would have won on its own turn.
            if all(vp + deal[points] < 10 for vp, deal in zip(public, deals)):
                break
        for player, vp, deal in zip(others, public, deals):
            state.development[player] = deal
            state.vp[player] = vp + deal[points]
        state.development_deck[:] = np.bincount(cards[ends[-1] :], minlength=5)
    return state


def options(state, greedy, rng, limit=16):
    """All legal choices, greedy's first. Long discard lists are sampled."""
    if state.phase != Phase.DISCARD:
        return [greedy, *(a for a in e.legal_actions(state) if a != greedy)]
    others = {}
    hand, seat = state.hands[greedy.player].tolist(), greedy.player
    cards = [r for r in range(5) for _ in range(hand[r])]
    for _ in range(200):
        pick = rng.sample(cards, sum(greedy.resources))
        action = DiscardAction(seat, tuple(pick.count(r) for r in range(5)))
        if action != greedy:
            others[action] = None
        if len(others) == limit - 1:
            break
    return [greedy, *others]


def compare(state, facts, seat, name, rounds=ROUNDS, fresh=FRESH, belief=None):
    """Win rates of greedy's choice and of the best choice found, on fresh games."""

    def won(action, stage, i):
        # Every choice faces the same redeals and dice names.
        game = state.copy()
        game.rng = Random(f"decision-losses-v1:{name}:{stage}:{i}")
        redeal(game, seat, game.rng, belief)
        e.apply_action_inplace(game, action)
        return finish(game, facts, MAX_ACTIONS) == seat

    greedy = greedy_action(state, facts)
    choices = options(state, greedy, Random(f"options:{name}"))
    alive, wins, games = list(range(len(choices))), [0] * len(choices), 0
    for stage, count in enumerate(rounds):
        for c in alive:
            wins[c] += sum(won(choices[c], stage, i) for i in range(count))
        games += count
        alive.sort(key=lambda c: (-wins[c], c))
        if stage + 1 < len(rounds):
            alive = alive[: max(1, (len(alive) + 1) // 2)]
    best = alive[0]
    base = np.array([won(greedy, "fresh", i) for i in range(fresh)], dtype=int)
    other = (
        np.array([won(choices[best], "fresh", i) for i in range(fresh)], dtype=int)
        if best
        else base
    )
    return dict(
        choices=len(choices),
        greedy=repr(greedy),
        best=repr(choices[best]),
        better=_NAMES.get(type(choices[best])),
        greedy_rate=float(base.mean()),
        gain=float((other - base).mean()),
    )


def planned_game(seed, players, seat, judge):
    """Setup with planned settlements for one seat; greedy chooses all else."""
    from scripts.opening_planner import plan

    state = new_game(seed, players)
    facts = BoardFacts(state.board)
    while state.phase in SETUP:
        action = greedy_action(state, facts)
        if state.phase == Phase.SETUP_SETTLEMENT and state.current_player == seat:
            action = e._SETTLEMENTS[plan(state, facts, judge)]
        yield state, facts, action
        e.apply_action_inplace(state, action)
    while state.phase != Phase.GAME_OVER:
        action = greedy_action(state, facts)
        yield state, facts, action
        e.apply_action_inplace(state, action)


def examine_role(job):
    """One game: count every kind of decision and examine one of each at random."""
    import torch

    from scripts.opening_planner import Judge

    seed, players, seat, judge, rounds, fresh = job
    torch.set_num_threads(1)
    started, pick = perf_counter(), Random(f"pick:{seed}:{players}:{seat}")
    counts, kept, turn = defaultdict(int), {}, 0
    belief = last = None
    for state, facts, action in planned_game(seed, players, seat, Judge.load(judge)):
        turn += state.phase == Phase.ROLL and isinstance(action, e.RollAction)
        if belief is None:
            belief = HandBelief(state.hands, seat)
        else:
            belief.update(*last, state.hands)
        last = (action, actor(state), state.hands.copy())
        if actor(state) != seat or state.phase == Phase.SETUP_SETTLEMENT:
            continue
        legal = e.legal_actions(state)
        if next(legal, None) is None or next(legal, None) is None:
            continue  # Only one choice.
        name = kind(state, action)
        counts[name] += 1
        if pick.randrange(counts[name]) == 0:  # Uniform over the whole game.
            kept[name] = (state.copy(), turn, copy(belief))
    results = {
        name: dict(
            count=counts[name],
            round=when // players,
            points=int(position.vp[seat]),
            **compare(
                position,
                facts,
                seat,
                f"{seed}:{players}:{seat}:{name}",
                rounds,
                fresh,
                memory,
            ),
        )
        for name, (position, when, memory) in sorted(kept.items())
    }
    return dict(
        key=[seed, players, seat],
        won=e.winner(state) == seat,
        seconds=round(perf_counter() - started, 1),
        kinds=results,
    )


def run(output, judge, *, boards, workers, rounds=ROUNDS, fresh=FRESH):
    """Append finished roles; rerunning the same command continues the run."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "roles.jsonl"
    if path.exists():
        data = path.read_bytes()
        path.write_bytes(data[: data.rfind(b"\n") + 1])
    done = {tuple(r["key"]) for r in read(output)}
    jobs = [
        (seed, players, seat, str(judge), rounds, fresh)
        for seed in range(FIRST_SEED, FIRST_SEED + boards)
        for players in (3, 4)
        for seat in range(players)
        if (seed, players, seat) not in done
    ]
    started = perf_counter()
    with (
        path.open("a", encoding="utf-8", newline="\n") as log,
        get_context("spawn").Pool(workers) as pool,
    ):
        for n, record in enumerate(pool.imap_unordered(examine_role, jobs), 1):
            log.write(json.dumps(record) + "\n")
            log.flush()
            if n % 20 == 0 or n == len(jobs):
                minutes = (perf_counter() - started) / 60
                print(f"{n}/{len(jobs)} roles, {minutes:.1f} min", flush=True)
    return summarize(read(output))


def read(output):
    path = Path(output) / "roles.jsonl"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    return [json.loads(line) for line in text.splitlines()]


def summarize(records):
    """Estimated points of win rate lost per game to each kind of decision.

    Each game contributes count x gain for its one sampled decision, which is
    unbiased for that game's total one-step loss. Totals ignore interactions.
    """
    seeds = sorted({r["key"][0] for r in records})
    draws = np.random.default_rng(97).integers(len(seeds), size=(10000, len(seeds)))
    result = {}
    for name in sorted({k for r in records for k in r["kinds"]}):
        loss, seen, better = defaultdict(list), [], defaultdict(list)
        for record in records:
            item = record["kinds"].get(name)
            loss[record["key"][0]].append(item["count"] * item["gain"] if item else 0.0)
            if item:
                seen.append(item)
                if item["best"] != item["greedy"]:
                    better[item["better"] or "other_target"].append(
                        item["gain"] * item["count"]
                    )
        boards = np.array([np.mean(loss[s]) for s in seeds])
        result[name] = dict(
            examined=len(seen),
            per_game=round(sum(i["count"] for i in seen) / len(records), 2),
            changed=round(sum(i["best"] != i["greedy"] for i in seen) / len(seen), 3),
            gain_each=round(float(np.mean([i["gain"] for i in seen])), 4),
            lost_per_game=round(float(boards.mean()), 4),
            board_bootstrap_95=np.quantile(boards[draws].mean(1), (0.025, 0.975))
            .round(4)
            .tolist(),
            instead={
                k: [len(v), round(sum(v) / len(records), 4)]
                for k, v in sorted(better.items(), key=lambda kv: -sum(kv[1]))
            },
        )
    return dict(
        roles=len(records),
        boards=len(seeds),
        won=round(float(np.mean([r["won"] for r in records])), 4),
        kinds=dict(sorted(result.items(), key=lambda kv: -kv[1]["lost_per_game"])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judge", type=Path, required=True)
    parser.add_argument("--boards", type=int, default=30)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    result = run(args.output, args.judge, boards=args.boards, workers=args.workers)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
