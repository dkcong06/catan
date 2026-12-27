"""Numeric stratified puzzles; read-only diagnostics and existing lesson export."""

from dataclasses import dataclass
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from catan.state import Phase
from rl.actions import ACTION_DIM
from rl.encoding import OBS_DIM

# Persist names in the file to prevent silently reinterpreting category codes.
STRATA = (
    "settlement_win",
    "city_win",
    "longest_road_win",
    "largest_army_win",
    "road_building_win",
    "longest_road_tie",
    "largest_army_tie",
    "road_building_tie",
    "longest_road_nonterminal",
    "largest_army_nonterminal",
    "road_building_nonterminal",
)
PRIMARY = STRATA[:5]
RESPONSE_BUCKETS = (0, 1, 2, 3, 4, 3, 2, 3, -1, -1, -1)
_FIELDS = (
    "observations",
    "masks",
    "wins",
    "probes",
    "strata",
    "boards",
    "players",
    "seats",
    "phases",
)
_MAX_ROWS = 4096


@dataclass(frozen=True, slots=True)
class TacticalExam:
    observations: np.ndarray
    masks: np.ndarray
    wins: np.ndarray
    probes: np.ndarray
    strata: np.ndarray
    boards: np.ndarray
    players: np.ndarray
    seats: np.ndarray
    phases: np.ndarray
    split: str

    def __len__(self):
        return len(self.strata)

    def validate(self):
        n = len(self)
        if not 1 <= n <= _MAX_ROWS or self.split not in (
            "train",
            "development",
            "examination",
        ):
            raise ValueError("invalid bounded tactical split")
        for name, shape, dtype in (
            ("observations", (n, OBS_DIM), np.float32),
            *((key, (n, ACTION_DIM), np.bool_) for key in ("masks", "wins", "probes")),
            ("boards", (n,), np.uint32),
            *((key, (n,), np.int8) for key in ("strata", "players", "seats", "phases")),
        ):
            array = getattr(self, name)
            if (
                array.shape != shape
                or array.dtype != dtype
                or not array.flags.c_contiguous
            ):
                raise ValueError(f"invalid tactical {name}")
        if not np.isfinite(self.observations).all() or np.any(self.masks.sum(1) < 2):
            raise ValueError("finite observations and non-forced choices required")
        if np.any((self.wins | self.probes) & ~self.masks) or np.any(
            self.probes.sum(1) != 1
        ):
            raise ValueError(
                "winning/probe actions must be legal; exactly one probe required"
            )
        if np.any((self.strata < 0) | (self.strata >= len(STRATA))):
            raise ValueError("invalid stratum")
        if not np.array_equal(self.wins.any(1), self.strata < 8):
            raise ValueError(
                "only positive/contrast cases have supervised winning targets"
            )
        if not np.array_equal((self.probes & self.wins).any(1), self.strata < 5):
            raise ValueError("probe outcomes disagree with stratum")
        for code, bucket in enumerate(RESPONSE_BUCKETS[:8]):
            rows = np.flatnonzero(self.strata == code)
            for row in rows:
                choices = np.flatnonzero(self.wins[row])
                if bucket < 4:
                    low, high = ((72, 126), (126, 180), (0, 72), (226, 227))[bucket]
                else:
                    low, high = (
                        (0, 72)
                        if self.phases[row] == Phase.ROAD_BUILDING
                        else (227, 228)
                    )
                if not ((choices >= low) & (choices < high)).all():
                    raise ValueError(
                        "winning alternatives bypass the intended response category"
                    )
        if np.any(~np.isin(self.players, (3, 4))) or np.any(
            (self.seats < 0) | (self.seats >= self.players)
        ):
            raise ValueError("invalid player count/seat")
        if np.any(~np.isin(self.phases, (Phase.MAIN, Phase.ROLL, Phase.ROAD_BUILDING))):
            raise ValueError("invalid tactical phase")
        for board in np.unique(self.boards):
            rows = self.boards == board
            if sorted(self.strata[rows].tolist()) != list(range(len(STRATA))):
                raise ValueError("each board needs exactly one case per stratum")
            if (
                len(set(zip(self.players[rows].tolist(), self.seats[rows].tolist())))
                != 1
            ):
                raise ValueError("one controlled learner role per board")

    def save(self, path):
        self.validate()
        metadata = dict(
            schema=1,
            observation=2,
            action=1,
            strata=STRATA,
            split=self.split,
            origin="constructed_engine_checked_v1",
        )
        with Path(path).open("xb") as stream:
            np.savez(
                stream,
                **{key: getattr(self, key) for key in _FIELDS},
                metadata=np.asarray(json.dumps(metadata)),
            )

    @classmethod
    def load(cls, path):
        with ZipFile(path) as archive:
            if (
                sum(item.file_size for item in archive.infolist())
                > _MAX_ROWS * (OBS_DIM * 4 + 3 * ACTION_DIM + 32) + 32768
            ):
                raise ValueError("tactical archive exceeds memory bound")
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(_FIELDS) | {"metadata"}:
                raise ValueError("invalid tactical archive fields")
            metadata = json.loads(str(archive["metadata"]))
            if (
                (
                    metadata.get("schema"),
                    metadata.get("observation"),
                    metadata.get("action"),
                )
                != (1, 2, 1)
                or metadata.get("strata") != list(STRATA)
                or metadata.get("origin") != "constructed_engine_checked_v1"
            ):
                raise ValueError("incompatible tactical archive schema")
            arrays = [archive[key] for key in _FIELDS]
        for array in arrays:
            array.flags.writeable = False
        result = cls(*arrays, metadata["split"])
        result.validate()
        return result

    def training_lessons(self):
        """Five equal response buckets, without duplicates or changed loss code.

        Every board contributes settlement, city and free-road wins. The road
        bucket rotates ordinary road wins and a nonwinning knight distractor;
        the army bucket rotates ordinary knight wins and two nonwinning road/
        card distractors. All those alternatives stay affordable at eight VP.
        All zero-win controls are excluded: a nonterminal award is not a mistake.
        """
        self.validate()
        if self.split != "train":
            raise ValueError("only the training split can export actor lessons")
        from learning.imitation import Demonstrations
        from learning.tactics import TacticalLessons
        from rl.collector import Discards

        boards, inverse = np.unique(self.boards, return_inverse=True)
        if len(boards) < 3:
            raise ValueError("at least three training boards cover all contrast types")
        road_groups = np.asarray((2, 6), np.int8)
        army_groups = np.asarray((3, 5, 7), np.int8)
        selected = np.flatnonzero(
            np.isin(self.strata, (0, 1, 4))
            | (self.strata == road_groups[inverse % 2])
            | (self.strata == army_groups[inverse % 3])
        )
        actions = self.wins[selected].argmax(1).astype(np.int16)
        arrays = [
            self.observations[selected],
            self.masks[selected],
            actions,
            self.phases[selected],
        ]
        for array in arrays:
            array.flags.writeable = False
        data = Demonstrations(
            *arrays,
            Discards(
                np.empty(0, np.int32),
                np.empty((0, 5), np.int8),
                np.empty((0, 5), np.int8),
                np.empty((0, 5), np.float32),
            ),
            "engine:tactical-stratified-v1",
        )
        targets = self.wins[selected].copy()
        targets.flags.writeable = False
        lessons = TacticalLessons(data, targets)
        lessons.validate()
        return lessons, selected


def score_exam(model, exam, *, final_examination=False, batch_size=256):
    """One inference pass per batch; no optimizer, RNG sampling or critic metric."""
    exam.validate()
    if exam.split == "examination" and not final_examination:
        raise ValueError("reserve examination until the learning recipe is frozen")
    if (
        model.schema[1] != 2
        or type(batch_size) is not int
        or not 1 <= batch_size <= 1024
    ):
        raise ValueError("examination needs observation2 and a bounded batch")
    import torch

    device = next(model.parameters()).device
    correct = np.zeros(len(exam), np.bool_)
    mass = np.zeros(len(exam), np.float64)
    probe_mass = np.zeros(len(exam), np.float64)
    with torch.no_grad():
        for start in range(0, len(exam), batch_size):
            stop = min(start + batch_size, len(exam))
            logits = model.policy_logits(
                torch.from_numpy(exam.observations[start:stop].copy()).to(device)
            )
            if not torch.isfinite(logits).all():
                raise ValueError("model produced nonfinite logits")
            mask = torch.from_numpy(exam.masks[start:stop].copy()).to(device)
            probabilities = (
                torch.softmax(logits.masked_fill(~mask, -torch.inf), 1).cpu().numpy()
            )
            choices = probabilities.argmax(1)
            correct[start:stop] = exam.wins[np.arange(start, stop), choices]
            mass[start:stop] = (probabilities * exam.wins[start:stop]).sum(1)
            probe_mass[start:stop] = (probabilities * exam.probes[start:stop]).sum(1)
    groups = {}
    for code, name in enumerate(STRATA):
        rows = exam.strata == code
        positive = rows & exam.wins.any(1)
        groups[name] = dict(
            positions=int(rows.sum()),
            boards=len(np.unique(exam.boards[rows])),
            winning_argmax=float(correct[positive].mean()) if positive.any() else None,
            winning_probability=float(mass[positive].mean())
            if positive.any()
            else None,
            probe_probability=float(probe_mass[rows].mean()),
            probe_skips_available_win=name.endswith("_tie"),
        )
    primary = [groups[name]["winning_argmax"] for name in PRIMARY]
    return dict(
        split=exam.split,
        positions=len(exam),
        independent_boards=len(np.unique(exam.boards)),
        groups=groups,
        primary_macro_accuracy=float(np.mean(primary)),
        worst_primary_accuracy=float(min(primary)),
        proposed_teaching_gate_pass=all(score >= 0.9 for score in primary)
        and all(groups[name]["winning_argmax"] >= 0.9 for name in STRATA[5:8]),
        control_note="Nonterminal award probability is descriptive, not an error rate or a training label.",
        strength_note="Constructed tactical decisions are not fresh-game win rates.",
    )
