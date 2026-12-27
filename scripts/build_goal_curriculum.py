"""Build fresh goal-consistent lessons; no model fitting or policy hot-path work."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from catan.engine import apply_action, winner
from catan.state import Phase
from learning.imitation import Demonstrations
from learning.tactical_exam import STRATA
from learning.tactics import TacticalLessons
from learning.training import _atomic_json
from rl.actions import indexed_action
from rl.collector import Discards
from rl.encoding import FEATURE_SLICES
from scripts.compare_tactical import generate_lessons
from scripts.tactical_positions import ROLES, decision, engine_targets, make_position
from scripts.turn_curriculum import TARGET_VERSION, winning_prefixes


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def layout_hash(state):
    return sha256(
        repr((state.board.resources, state.board.numbers, state.board.ports)).encode()
    ).hexdigest()


def subset(lessons, rows):
    rows = np.sort(np.asarray(rows, np.int64))
    return TacticalLessons(lessons.demonstrations.select(rows), lessons.wins[rows])


def join(parts, tag):
    """Concatenate numeric lessons, preserving complete sparse discard rows."""
    columns = [
        np.concatenate([getattr(p.demonstrations, k) for p in parts])
        for k in ("observations", "masks", "actions", "phases")
    ]
    offset, discard_rows = 0, []
    for part in parts:
        discard_rows.append(part.demonstrations.discards.rows + offset)
        offset += len(part)
    discards = Discards(
        np.concatenate(discard_rows).astype(np.int32),
        *[
            np.concatenate([getattr(p.demonstrations.discards, k) for p in parts])
            for k in ("hands", "counts", "log_probs")
        ],
    )
    arrays = columns + [
        discards.rows,
        discards.hands,
        discards.counts,
        discards.log_probs,
    ]
    for array in arrays:
        array.flags.writeable = False
    result = TacticalLessons(
        Demonstrations(*columns, discards, tag), np.concatenate([p.wins for p in parts])
    )
    result.wins.flags.writeable = False
    result.validate()
    return result


def records_to_lessons(records, tag):
    arrays = [
        np.ascontiguousarray([r[k] for r in records], dtype=dtype)
        for k, dtype in (
            ("observation", np.float32),
            ("mask", np.bool_),
            ("action", np.int16),
            ("phase", np.int8),
        )
    ]
    discards = Discards(
        np.empty(0, np.int32),
        np.empty((0, 5), np.int8),
        np.empty((0, 5), np.int8),
        np.empty((0, 5), np.float32),
    )
    result = TacticalLessons(
        Demonstrations(*arrays, discards, tag), np.stack([r["wins"] for r in records])
    )
    for array in (
        arrays
        + [discards.rows, discards.hands, discards.counts, discards.log_probs]
        + [result.wins]
    ):
        array.flags.writeable = False
    result.validate()
    return result


def roots(seed, boards):
    for i in range(boards):
        players, seat = ROLES[i % len(ROLES)]
        for stratum in STRATA[:8]:
            yield make_position(seed + i, players, seat, stratum)


def tactical_data(directory, *, seed, boards, tactical_rows=768):
    legacy, expanded, successors, proof = [], [], {}, []
    required = set()
    counts = Counter()
    for state, info in roots(seed, boards):
        request = decision(state)
        old, old_witnesses, _ = engine_targets(state)
        certificates = winning_prefixes(state)
        if certificates.exhausted:
            raise ValueError(
                "training certificate search exhausted; do not silently treat as complete"
            )
        root = certificates.prefixes[0]
        if root.depth != 0 or np.any(old & ~root.targets):
            raise ValueError("expanded target scope lost an old positive")
        base = dict(
            observation=request.observation,
            mask=request.mask,
            action=int(np.flatnonzero(old)[0]),
            phase=int(state.phase),
        )
        legacy.append(dict(base, wins=old))
        expanded.append(
            dict(base, action=int(np.flatnonzero(root.targets)[0]), wins=root.targets)
        )
        counts["branches"] += certificates.branches
        counts["added_root_actions"] += int((root.targets & ~old).sum())
        # Cover every old positive witness, plus a paid-road alternative to each
        # playable Road Building certificate. Do not merely sample unconnected
        # descendants from the much larger tree.
        paths = list(old_witnesses.values())
        if root.targets[227]:
            paid = [path for index, path in root.witnesses.items() if index < 72]
            if paid:
                paths.append(min(paid, key=lambda path: (len(path), path)))
        for path in paths:
            child = state
            for index in path[:-1]:
                child = apply_action(child, indexed_action(child, index))
                if winner(child) is None:
                    required.add(
                        sha256(decision(child).observation.tobytes()).hexdigest()
                    )
        for entry in certificates.prefixes:
            local = decision(entry.state)
            observation_hash = sha256(local.observation.tobytes()).hexdigest()
            row = dict(
                observation=local.observation,
                mask=local.mask,
                action=int(np.flatnonzero(entry.targets)[0]),
                phase=int(entry.state.phase),
                wins=entry.targets,
                info=dict(
                    info,
                    prefix=list(entry.prefix),
                    observation_hash=observation_hash,
                    witnesses=entry.witnesses,
                ),
            )
            if entry.depth:
                existing = successors.get(observation_hash)
                if existing is None:
                    successors[observation_hash] = row
                else:
                    # Same decision reached by different valid paths: union only
                    # witnessed positives, never turn an unproved action negative.
                    targets = existing["wins"] | row["wins"]
                    existing["wins"] = targets
                    existing["info"]["witnesses"].update(entry.witnesses)
            else:
                proof.append(row["info"])
    root_hashes = {sha256(r["observation"].tobytes()).hexdigest() for r in expanded}
    required -= root_hashes
    if not required.issubset(successors):
        raise ValueError("a required winning witness successor is missing")
    successors = [
        v
        for k, v in sorted(
            successors.items(), key=lambda item: (item[0] not in required, item[0])
        )
        if k not in root_hashes
    ]
    needed = tactical_rows - len(legacy)
    if not len(required) <= needed <= len(successors):
        raise ValueError("not enough unique connected prefix rows")
    # Deterministic hash priority, independent of all model scores/gameplay RNG.
    selected = successors[:needed]
    # Legacy control fills the exact same row/update budget by repetition.
    repeats = [legacy[i % len(legacy)] for i in range(needed)]
    records_to_lessons(legacy + repeats, "engine:bounded-win-v1:repeated-control").save(
        directory / "legacy-tactical"
    )
    records_to_lessons(expanded + selected, "engine:" + TARGET_VERSION).save(
        directory / "connected-tactical"
    )
    _atomic_json(directory / "proofs.json", proof + [r["info"] for r in selected])
    return dict(
        counts,
        root_rows=len(legacy),
        repeated_control_rows=needed,
        unique_successors=len(successors),
        selected_successors=needed,
        mandatory_witness_successors=len(required),
        rows=tactical_rows,
    )


def family(action):
    if action < 0:
        return "discard"
    if action < 72:
        return "road"
    if action < 126:
        return "settlement"
    if action < 180:
        return "city"
    if 199 <= action < 219:
        return "bank_trade"
    if action == 219:
        return "end_turn"
    return "card_or_other"


def broad_rows(source, count=768):
    data = source.demonstrations
    rng = np.random.default_rng(4247900000)
    result = []
    # Explicit row coverage, distinct from the later weighting ablation.
    for main, quota in ((True, 512), (False, count - 512)):
        groups = defaultdict(list)
        for row in np.flatnonzero(~source.tactical):
            if (data.phases[row] == Phase.MAIN) != main:
                continue
            vp = float(data.observations[row, FEATURE_SLICES["players"].start + 1]) * 10
            groups[
                (
                    int(data.phases[row]),
                    family(int(data.actions[row])),
                    min(2, max(0, int(vp - 2) // 3)),
                )
            ].append(int(row))
        for rows in groups.values():
            rng.shuffle(rows)
        keys = sorted(groups)
        selected = []
        while len(selected) < quota:
            progressed = False
            for key in keys:
                if groups[key] and len(selected) < quota:
                    selected.append(groups[key].pop())
                    progressed = True
            if not progressed:
                raise ValueError("ordinary coverage quota cannot be filled")
        result.extend(selected)
    return np.sort(result)


def exposure(lessons, main_share=None):
    weights = lessons.weights(ordinary_main_share=main_share)
    data = lessons.demonstrations
    ordinary = ~lessons.tactical
    return dict(
        rows=len(lessons),
        unique_observations=len({x.tobytes() for x in data.observations}),
        ordinary_phase_rows={
            Phase(int(p)).name: int(np.sum(ordinary & (data.phases == p)))
            for p in np.unique(data.phases[ordinary])
        },
        ordinary_phase_loss_mass={
            Phase(int(p)).name: float(
                weights[ordinary & (data.phases == p)].sum() / weights.sum()
            )
            for p in np.unique(data.phases[ordinary])
        },
        ordinary_action_families=dict(
            Counter(family(int(x)) for x in data.actions[ordinary])
        ),
        discard_rows=len(data.discards.rows),
    )


def build(output, *, smoke=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    counts = tactical_data(
        output,
        seed=4240000000 if not smoke else 4245000000,
        boards=56 if not smoke else 7,
        tactical_rows=768 if not smoke else 128,
    )
    # Full source games remain saved, with per-row seed/step provenance.
    generate_lessons(
        output / "ordinary-source",
        seed=4243000000 if not smoke else 4245500000,
        games=64 if not smoke else 4,
    )
    source = TacticalLessons.load(output / "ordinary-source")
    provenance = json.loads((output / "ordinary-source/provenance.json").read_text())
    eligible = np.asarray(
        [
            i
            for i, p in enumerate(provenance)
            if p["seed"] < (4243000016 if not smoke else 4245500002)
            and not source.tactical[i]
        ],
        np.int64,
    )
    quota = 768 if not smoke else min(72, len(eligible))
    legacy_rows = np.sort(
        np.random.default_rng(4247900001).choice(eligible, quota, replace=False)
    )
    broad = (
        broad_rows(source)
        if not smoke
        else np.sort(np.flatnonzero(~source.tactical)[:quota])
    )
    ordinary = subset(source, legacy_rows)
    varied = subset(source, broad)
    ordinary.save(output / "legacy-ordinary")
    varied.save(output / "broad-ordinary")
    old = TacticalLessons.load(output / "legacy-tactical")
    new = TacticalLessons.load(output / "connected-tactical")
    for name, tactics, natural in (
        ("legacy", old, ordinary),
        ("connected", new, ordinary),
        ("broader", new, varied),
    ):
        join([tactics, natural], "experiment:goal-curriculum-v2:" + name).save(
            output / name
        )
    _atomic_json(
        output / "selection.json",
        dict(legacy=legacy_rows.tolist(), broader=broad.tolist(), tactical=counts),
    )
    report = {}
    for name in ("legacy", "connected", "broader", "main_weighted"):
        data = TacticalLessons.load(
            output / ("broader" if name == "main_weighted" else name)
        )
        report[name] = exposure(data, 0.6 if name == "main_weighted" else None)
    _atomic_json(output / "exposure.json", report)
    _atomic_json(
        output / "manifest.json",
        {
            str(p.relative_to(output)): digest(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
        },
    )
    return report


def reconstruct(info):
    state = make_position(info["seed"], info["players"], info["seat"], info["stratum"])[
        0
    ]
    for action in info.get("prefix", []):
        state = apply_action(state, indexed_action(state, action))
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.output, smoke=args.smoke), indent=2))
