"""Read-only, bounded summaries of the tactical experiment's saved artifacts."""

from collections import defaultdict
from functools import lru_cache
import json


@lru_cache(maxsize=48)
def _read_version(path, modified, size):
    if size > 4_000_000:
        raise ValueError("Experiment artifact exceeds 4 MB")
    return json.loads(path.read_text())


def read_artifact(path):
    stat = path.stat()
    return _read_version(path, stat.st_mtime_ns, stat.st_size)


def summarize_roles(records):
    buckets = defaultdict(lambda: dict(games=0, wins=0, losses=0, cutoffs=0))
    identities = set()
    for role in records:
        players, seat = role["players"], role["candidate_seat"]
        if (
            type(players) is not int
            or players not in (3, 4)
            or type(seat) is not int
            or not 0 <= seat < players
        ):
            raise ValueError("Invalid evaluation seat")
        opponent = role["opponent"]
        if opponent not in ("random", "greedy"):
            raise ValueError("Unknown fixed evaluation opponent")
        identity = role["seed"], players, seat, opponent
        if identity in identities:
            raise ValueError("Duplicate evaluation role")
        identities.add(identity)
        terminal, cap, winner = role["terminated"], role["truncated"], role["winner"]
        if type(terminal) is not bool or type(cap) is not bool or terminal == cap:
            raise ValueError("Evaluation role needs exactly one terminal/cap outcome")
        if (terminal and (type(winner) is not int or not 0 <= winner < players)) or (
            cap and winner is not None
        ):
            raise ValueError("Invalid evaluation winner/cap accounting")
        for key in ((opponent, 0, -1), (opponent, players, seat)):
            bucket = buckets[key]
            bucket["games"] += 1
            bucket["wins"] += terminal and winner == seat
            bucket["losses"] += terminal and winner != seat
            bucket["cutoffs"] += cap
    return [
        dict(opponent=opponent, players=players, seat=seat, **value)
        for (opponent, players, seat), value in sorted(buckets.items())
    ]


def experiment_report(root):
    if root is None:
        return dict(status="No experiment attached", cases=[])
    try:
        progress = read_artifact(root / "progress.json")
        result = dict(status=progress.get("status", "unknown"), cases=[])
        comparison_path = root / "comparison.json"
        if not comparison_path.is_file():
            result["progress"] = progress
            return result
        comparison = read_artifact(comparison_path)
        if comparison.get("schema") != 1 or "cohorts" not in comparison.get(
            "config", {}
        ):
            raise ValueError(
                "Unsupported experiment report; use the tactical comparison"
            )
        cases = comparison["cases"]
        if not 1 <= len(cases) <= 12:
            raise ValueError("Invalid experiment case count")
        seen = set()
        for case in cases:
            rep, arm = case["replicate"], case["arm"]
            if (
                type(rep) is not int
                or not 0 <= rep <= 2
                or arm not in ("taught", "ppo", "anchored")
                or (rep, arm) in seen
            ):
                raise ValueError("Invalid experiment case identity")
            seen.add((rep, arm))
            evaluation = read_artifact(root / f"r{rep}" / arm / "evaluation.json")
            groups = summarize_roles(evaluation["records"])
            total = sum(g["games"] for g in groups if g["players"] == 0)
            if (
                total != case["games"]["games"]
                or total != evaluation["summary"]["games"]
            ):
                raise ValueError("Evaluation totals disagree")
            metrics = case["metrics"]
            seconds = sum(
                m["collection_seconds"] + m["update_seconds"] for m in metrics
            )
            rows = sum(m["rows"] for m in metrics)
            if seconds < 0 or rows < 0:
                raise ValueError("Invalid training counters")
            curve = read_artifact(root / f"r{rep}" / "learning-curve.json")
            result["cases"].append(
                dict(
                    replicate=rep,
                    arm=arm,
                    groups=groups,
                    validation=case["validation"],
                    learning_curve=[
                        dict(passes=p["passes"], validation=p["validation"])
                        for p in curve
                    ],
                    rows=rows,
                    collection_update_seconds=seconds,
                    rows_per_second=rows / seconds if seconds else None,
                    policy_tag=evaluation["policy_tag"],
                    deterministic=evaluation["deterministic"],
                    evaluation_seeds=evaluation["seeds"],
                )
            )
        result["config"] = comparison["config"]
        result["scope"] = (
            "Final fixed checkpoints; shared-board roles are correlated. Descriptive results, not proof of improvement."
        )
        return result
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        return dict(
            status="Experiment artifacts unavailable or inconsistent",
            error=str(error),
            cases=[],
        )
