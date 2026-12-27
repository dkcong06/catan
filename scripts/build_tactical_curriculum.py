"""Build stratified lessons/examinations; optional read-only DEVELOPMENT grading.

No optimizer updates, training runs, checkpoint promotion or final-game evaluation.
"""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from catan.validation import _fingerprint
from learning.tactical_exam import PRIMARY, STRATA, TacticalExam
from rl.tactics import winning_actions
from scripts.tactical_positions import ROLES, decision, engine_targets, make_position


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def sources():
    root = Path(__file__).resolve().parents[1]
    return {
        str(p.relative_to(root)): file_hash(p)
        for folder in ("catan", "rl", "learning", "scripts")
        for p in sorted((root / folder).glob("*.py"))
    }


@dataclass(frozen=True, slots=True)
class CurriculumConfig:
    train_boards: int = 56
    development_boards: int = 28
    examination_boards: int = 28
    train_seed: int = 4_010_000_000
    development_seed: int = 4_020_000_000
    examination_seed: int = 4_030_000_000

    def __post_init__(self):
        for split in ("train", "development", "examination"):
            boards, seed = (
                getattr(self, split + "_boards"),
                getattr(self, split + "_seed"),
            )
            multiple = 28 if split == "train" else 7
            if (
                type(boards) is not int
                or not multiple <= boards <= 112
                or boards % multiple
            ):
                raise ValueError(
                    f"{split} boards must be bounded full role/contrast cycles"
                )
            if type(seed) is not int or not 0 <= seed <= 2**32 - 113:
                raise ValueError("invalid reserved seed range")
        ranges = [
            set(
                range(
                    getattr(self, s + "_seed"),
                    getattr(self, s + "_seed") + getattr(self, s + "_boards"),
                )
            )
            for s in ("train", "development", "examination")
        ]
        if any(a & b for i, a in enumerate(ranges) for b in ranges[i + 1 :]):
            raise ValueError("split board seeds overlap")


def build_split(config, split, *, seen_layouts=None):
    seed, boards = getattr(config, split + "_seed"), getattr(config, split + "_boards")
    rows, provenance = [], []
    layouts = set() if seen_layouts is None else seen_layouts
    start = perf_counter()
    for i in range(boards):
        players, seat = ROLES[i % len(ROLES)]
        board_hash = None
        for code, stratum in enumerate(STRATA):
            state, info = make_position(seed + i, players, seat, stratum)
            request = decision(state)
            before = state.copy()
            targets, witnesses, branches = engine_targets(state)
            if state != before:
                raise ValueError("engine oracle mutated a source state/RNG")
            if not np.array_equal(targets, winning_actions(request)):
                raise ValueError(f"public teacher disagrees with direct engine: {info}")
            if bool(targets[info["probe"][0]]) != info["probe_wins"] or bool(
                targets.any()
            ) != (code < 8):
                raise ValueError("stratum/probe labeling failed")
            local_hash = sha256(
                repr(
                    (state.board.resources, state.board.numbers, state.board.ports)
                ).encode()
            ).hexdigest()
            if board_hash is None:
                board_hash = local_hash
                if board_hash in layouts:
                    raise ValueError(
                        "duplicate board layout across source groups/splits"
                    )
                layouts.add(board_hash)
            elif local_hash != board_hash:
                raise ValueError("source group changed board layout")
            probes = np.zeros(254, np.bool_)
            probes[info["probe"][0]] = True
            rows.append(
                (
                    request.observation,
                    request.mask,
                    targets,
                    probes,
                    code,
                    seed + i,
                    players,
                    seat,
                    int(state.phase),
                )
            )
            provenance.append(
                dict(
                    **info,
                    state_hash=_fingerprint(state, Random(0)),
                    board_layout_hash=board_hash,
                    winning_witnesses=witnesses,
                    oracle_branches=branches,
                    observation_hash=sha256(request.observation.tobytes()).hexdigest(),
                )
            )
    arrays = [
        np.ascontiguousarray([row[i] for row in rows], dtype=dtype)
        for i, dtype in enumerate(
            (
                np.float32,
                np.bool_,
                np.bool_,
                np.bool_,
                np.int8,
                np.uint32,
                np.int8,
                np.int8,
                np.int8,
            )
        )
    ]
    for array in arrays:
        array.flags.writeable = False
    exam = TacticalExam(*arrays, split)
    exam.validate()
    receipt = dict(
        boards=boards,
        positions=len(exam),
        elapsed_seconds=perf_counter() - start,
        strata=dict(Counter(entry["stratum"] for entry in provenance)),
        phases=dict(Counter(entry["phase"] for entry in provenance)),
        roles={
            f"{p}p-seat{s}": sum(
                x["players"] == p and x["seat"] == s for x in provenance
            )
            for p, s in ROLES
        },
        oracle_branches=sum(x["oracle_branches"] for x in provenance),
        construction_retries=sum(x["attempt"] for x in provenance),
        natural_game_positions=0,
        constructed_positions=len(exam),
    )
    return exam, provenance, receipt


def build_curriculum(output, config=None):
    config = CurriculumConfig() if config is None else config
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        schema=1,
        config=asdict(config),
        sources=sources(),
        observation_schema=2,
        model_changed=False,
        reward_changed=False,
        training_started=False,
        automatic_promotion=False,
        primary_categories=PRIMARY,
        strata=STRATA,
        examination_policy="Reserve until training/selection recipe frozen; builder audits labels but does not score models on examination.",
        teaching_gate="Proposed: >=90% argmax correctness in EACH primary category and EACH legal award-trap category on development; no retuning from examination.",
        origin="Engine-checked constructed puzzles, not naturally sampled games or a game-strength benchmark.",
        controls="Awards taken at 7VP end at 9VP. These are not mistakes and never actor-training targets.",
        teaching_mix="Five equal response buckets: settlement, city, road/knight-trap, army/road-trap, free roads. Affordable city/settlement/card distractors remain legal at eight VP. No duplication, loss/model changes or natural-data replacement.",
    )
    _json(output / "protocol.json", protocol)
    summaries, layouts = {}, set()
    for split in ("train", "development", "examination"):
        _json(output / "progress.json", dict(status="building", split=split))
        data, provenance, summaries[split] = build_split(
            config, split, seen_layouts=layouts
        )
        data.save(output / f"{split}.npz")
        _json(output / f"{split}-provenance.json", provenance)
        if split == "train":
            lessons, source_rows = data.training_lessons()
            lessons.save(output / "teaching")
            _json(
                output / "teaching" / "provenance.json",
                dict(
                    source="train.npz",
                    source_rows=source_rows.tolist(),
                    rows=len(lessons),
                    origin="constructed supplemental actor lessons",
                    response_buckets=5,
                    rows_per_response_bucket=config.train_boards,
                    strata=dict(
                        Counter(STRATA[int(c)] for c in data.strata[source_rows])
                    ),
                    excluded_nonterminal_controls=int((data.strata >= 8).sum()),
                    natural_ordinary_lessons="Not replaced; retain existing dataset and plan mixing separately.",
                ),
            )
    hashes = {
        str(p.relative_to(output)): file_hash(p)
        for p in output.rglob("*")
        if p.is_file() and p.name != "progress.json"
    }
    report = dict(
        schema=1,
        splits=summaries,
        teaching_rows=config.train_boards * 5,
        files=hashes,
        model_updates=0,
        examination_scored=False,
    )
    _json(output / "collection.json", report)
    _json(
        output / "progress.json",
        dict(status="complete", model_updates=0, examination_scored=False),
    )
    return report


def grade_development(root, checkpoints):
    """Bounded frozen-model baseline, explicitly not a learning comparison."""
    import torch
    from learning.ppo import PPOUpdater
    from learning.tactical_exam import score_exam

    root = Path(root)
    report = json.loads((root / "collection.json").read_text())
    expected = report["files"]["development.npz"]
    if file_hash(root / "development.npz") != expected:
        raise ValueError("development dataset hash mismatch")
    if not 1 <= len(checkpoints) <= 4:
        raise ValueError("grade one to four explicit named frozen checkpoints")
    data = TacticalExam.load(root / "development.npz")
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    results = {}
    try:
        for name, path in checkpoints.items():
            updater = PPOUpdater.load(path)
            before = {k: v.clone() for k, v in updater.model.state_dict().items()}
            rng = torch.random.get_rng_state().clone()
            started = perf_counter()
            score = score_exam(updater.model, data)
            score["inference_seconds"] = perf_counter() - started
            if not all(
                torch.equal(v, updater.model.state_dict()[k]) for k, v in before.items()
            ) or not torch.equal(rng, torch.random.get_rng_state()):
                raise ValueError("read-only grading changed model or global RNG")
            results[name] = dict(checkpoint_hash=file_hash(path), score=score)
    finally:
        torch.set_num_threads(old_threads)
    path = root / "development-baselines.json"
    with path.open("x") as stream:
        json.dump(
            dict(
                schema=1,
                dataset_hash=expected,
                models=results,
                model_updates=0,
                examination_scored=False,
                selected_model=None,
            ),
            stream,
            indent=2,
            allow_nan=False,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grade-development", action="store_true")
    parser.add_argument(
        "--checkpoint", action="append", default=[], metavar="NAME=PATH"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Separate small protocol/seeds; never the real examination",
    )
    args = parser.parse_args()
    if args.grade_development:
        paths = {}
        for item in args.checkpoint:
            name, separator, path = item.partition("=")
            if not separator or not name or name in paths or not Path(path).is_file():
                parser.error("use unique NAME=existing-file checkpoints")
            paths[name] = path
        grade_development(args.output, paths)
    else:
        if args.checkpoint:
            parser.error("--checkpoint requires --grade-development")
        config = (
            CurriculumConfig(
                train_boards=28,
                development_boards=7,
                examination_boards=7,
                train_seed=3_990_000_000,
                development_seed=3_991_000_000,
                examination_seed=3_992_000_000,
            )
            if args.smoke
            else CurriculumConfig()
        )
        build_curriculum(args.output, config)


if __name__ == "__main__":
    main()
