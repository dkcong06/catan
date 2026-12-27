"""Small balanced actor workbook; generation only, no model or optimizer."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from learning.tactical_exam import RESPONSE_BUCKETS, STRATA
from scripts.build_tactical_curriculum import _json, build_split, file_hash, sources
from scripts.tactical_positions import ROLES

RESPONSES = ("settlement", "city", "road", "knight", "road_building")


@dataclass(frozen=True, slots=True)
class WorkbookConfig:
    train_boards: int = 7
    development_boards: int = 7
    train_seed: int = 4_170_000_001
    development_seed: int = 4_180_000_001

    def __post_init__(self):
        for split in ("train", "development"):
            count, seed = (
                getattr(self, split + "_boards"),
                getattr(self, split + "_seed"),
            )
            if type(count) is not int or count != len(ROLES):
                raise ValueError("tiny workbook requires exactly seven role boards")
            if type(seed) is not int or not 0 <= seed <= 2**32 - len(ROLES):
                raise ValueError("invalid workbook board seed range")
        if set(range(self.train_seed, self.train_seed + 7)) & set(
            range(self.development_seed, self.development_seed + 7)
        ):
            raise ValueError("workbook board seed ranges overlap")


def build_workbook(output, config=None):
    config = WorkbookConfig() if config is None else config
    if not isinstance(config, WorkbookConfig):
        raise ValueError("explicit bounded workbook configuration required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _json(
        output / "protocol.json",
        dict(
            schema=1,
            config=asdict(config),
            sources=sources(),
            observation_schema=2,
            action_schema=1,
            purpose="Tiny training-set learnability diagnostic, not PPO or strength.",
            origin="Constructed engine-checked puzzles, not natural-game samples.",
            responses=RESPONSES,
            selection="Existing five-response unique-row export, seven rows each.",
            teacher="engine:tactical-stratified-v1",
            same_board_checks="train.npz also includes omitted winning alternatives and nonterminal controls; this is not independent generalization.",
            development="Separate whole boards/layouts; small diagnostic only, not the existing reserved examination.",
            future_measurements="Loss, winning-action probability and argmax accuracy per response and per stratum, separating taught rows, untaught same-board cases and development.",
            interpretation="Training-set fit precedes retention. Seven development rows per stratum cannot establish game strength.",
            ordinary_lessons="Preserve existing natural datasets. This tiny all-positive workbook isolates fitting and does not replace ordinary lessons in normal training.",
            training_started=False,
            model_updates=0,
            model_changed=False,
            reward_changed=False,
            examination_accessed=False,
        ),
    )
    summaries, layouts, observations = {}, set(), set()
    for split in ("train", "development"):
        data, provenance, summaries[split] = build_split(
            config, split, seen_layouts=layouts
        )
        local_observations = {row.tobytes() for row in data.observations}
        if observations & local_observations:
            raise ValueError("workbook observations overlap between board splits")
        observations.update(local_observations)
        data.save(output / f"{split}.npz")
        _json(output / f"{split}-provenance.json", provenance)
        if split == "train":
            lessons, selected = data.training_lessons()
            buckets = np.asarray(RESPONSE_BUCKETS)[data.strata[selected]]
            if (
                len(lessons) != 35
                or len(np.unique(selected)) != 35
                or np.bincount(buckets, minlength=5).tolist() != [7] * 5
                or set(data.strata[selected].tolist()) != set(range(8))
            ):
                raise ValueError("tiny teaching coverage/response balance changed")
            lessons.save(output / "teaching")
            _json(
                output / "teaching" / "provenance.json",
                dict(
                    source="train.npz",
                    source_rows=selected.tolist(),
                    responses={
                        name: np.flatnonzero(buckets == i).tolist()
                        for i, name in enumerate(RESPONSES)
                    },
                    strata={
                        name: np.flatnonzero(data.strata[selected] == i).tolist()
                        for i, name in enumerate(STRATA[:8])
                    },
                    rows=[
                        dict(
                            lesson_row=j,
                            source_row=int(row),
                            board=int(data.boards[row]),
                            players=int(data.players[row]),
                            seat=int(data.seats[row]),
                            phase=int(data.phases[row]),
                            stratum=STRATA[int(data.strata[row])],
                            response=RESPONSES[int(buckets[j])],
                            winning_actions=np.flatnonzero(data.wins[row]).tolist(),
                        )
                        for j, row in enumerate(selected)
                    ],
                    training_rows=35,
                    same_board_untaught_winning_rows=21,
                    excluded_nonterminal_controls=21,
                ),
            )
    report = dict(
        schema=1,
        splits=summaries,
        teaching_rows=35,
        responses={name: 7 for name in RESPONSES},
        files={
            str(path.relative_to(output)): file_hash(path)
            for path in sorted(output.rglob("*"))
            if path.is_file()
        },
        model_updates=0,
        examination_accessed=False,
    )
    _json(output / "collection.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_workbook(args.output)
    print(f"Built {report['teaching_rows']} lessons; no training performed.")


if __name__ == "__main__":
    main()
