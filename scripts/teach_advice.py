"""Teach a bot's adviser from simulated lessons and save the advised bot.

The bot itself never changes. The adviser learns how much better each legal move did
than the others in simulated games (scripts.simulated_lessons). Its scores are checked
on held-out positions, whose boards must not appear in the lessons.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from learning import advice, tracked
from learning.advice import AdviceConfig
from scripts import simulated_lessons

ONLY_ADVICE = 1000.0  # So large that the bot's own preference only settles ties.


def targets(lessons, target):
    """Simulated values after four turns, two turns ("early"), or their average."""
    if target == "both":
        return 0.5 * (lessons["values"] + lessons["early"])
    return lessons[target]


def adviser_for(bot, start):
    """An advised bot whose adviser starts from the bot's actor or win predictor."""
    model = tracked.AdvisedActorCritic.around(bot)
    if start == "critic":
        model.adviser.actor.load_state_dict(bot.critic.state_dict())
    return model


def report(model, held_out, weights):
    """Agreement with unseen simulations, and points gained per decision.

    Standard errors resample whole games. The bot's own win predictor scored these
    simulations, so finished games must confirm any gain.
    """
    masks, values = held_out["masks"], held_out["values"]
    own, scores = advice.advise(model, held_out["observations"])
    _, game = np.unique(held_out["games"], return_inverse=True)
    size = np.bincount(game)
    legal = masks.sum(1, keepdims=True)

    def differences(x):
        return (x - np.where(masks, x, 0).sum(1, keepdims=True) / legal)[masks]

    pair = np.corrcoef(differences(scores), differences(values))
    result = dict(correlation=round(float(pair[0, 1]), 3), gains={})
    for weight in weights:
        gain, changed = advice.gains(own, scores, masks, values, weight)
        error = (np.bincount(game, gain) / size).std() / np.sqrt(len(size))
        result["gains"][str(weight)] = dict(
            points=round(100 * float(gain.mean()), 2),
            error=round(100 * float(error), 2),
            changed=round(100 * float(changed.mean()), 1),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lessons", type=Path, required=True)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--bot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="a new file")
    parser.add_argument("--start", choices=("actor", "critic"), default="actor")
    parser.add_argument(
        "--target", choices=("values", "early", "both"), default="values"
    )
    parser.add_argument("--weight", type=float, default=ONLY_ADVICE)
    parser.add_argument("--epochs", type=int, default=AdviceConfig.epochs)
    parser.add_argument("--weight-decay", type=float, default=AdviceConfig.weight_decay)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("the output file already exists")
    torch.set_num_threads(args.threads)
    started = perf_counter()
    bot, _ = tracked.load_player(args.bot)
    lessons = simulated_lessons.read(args.lessons)
    held_out = simulated_lessons.read(args.held_out)
    config = AdviceConfig(epochs=args.epochs, weight_decay=args.weight_decay)
    model = adviser_for(bot, args.start).to(args.device)

    def watch(model):
        shown = report(model, held_out, (args.weight,))
        print(json.dumps(shown), flush=True)
        return dict(held_out=shown)

    history = advice.fit(
        model,
        (lessons["observations"], lessons["masks"], targets(lessons, args.target)),
        config,
        watch=watch,
    )
    model.cpu().weight.fill_(args.weight)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tracked.save(model, args.output)
    simulated_lessons.write_json(
        args.output.with_suffix(".json"),
        dict(
            lessons=len(lessons["games"]),
            start=args.start,
            target=args.target,
            weight=args.weight,
            config=asdict(config),
            minutes=round((perf_counter() - started) / 60, 1),
            history=history,
        ),
    )


if __name__ == "__main__":
    main()
