"""Offline skill-preserving lessons and legal early-development goals.

Positive sets certify a bounded objective, not optimal Catan strategy. Nothing in
this module executes in ordinary collection, policy inference or PPO updates.
"""

from collections import Counter
from hashlib import sha256
from random import Random

import numpy as np

from catan.actions import BankTradeAction, CityAction, SettlementAction
from catan.engine import apply_action, legal_actions
from catan.state import Phase
from catan.validation import assert_invariants
from learning.training import _atomic_json
from rl.actions import ACTION_DIM, action_index, indexed_action
from rl.env import CatanEnv
from rl.policies import greedy_policy, tactical_policy
from scripts.build_goal_curriculum import join, records_to_lessons, subset
from scripts.compare_tactical import generate_lessons
from scripts.tactical_positions import ROLES, decision, engine_targets, make_position
from scripts.turn_curriculum import winning_prefixes

VERSION = "protected-shortest-early-v1"


def road_budget(state):
    """An explicit synthetic resource constraint, conserving all bank cards."""
    result = state.copy()
    player = result.current_player
    result.bank += result.hands[player]
    result.hands[player] = (2, 0, 0, 2, 0)
    result.bank -= result.hands[player]
    assert_invariants(result)
    return result


def efficient_paths(state):
    """Iterative depth finds shortest *in-scope* deterministic win witnesses.

    Excludes trades/chance by design; exhaustion is an error, not a negative
    label. All selected paths have the same minimum action count.
    """
    for depth in (1, 2, 3):
        certificates = winning_prefixes(state, max_actions=depth)
        if certificates.exhausted:
            raise ValueError("positive certificate branch allowance exhausted")
        if certificates.prefixes:
            root = certificates.prefixes[0]
            length = min(map(len, root.witnesses.values()))
            return [
                list(path) for path in root.witnesses.values() if len(path) == length
            ]
    return []


def development_paths(state):
    """Prove a legal one-trade -> settlement/city goal at 2..6 own VP.

    Require no immediately affordable settlement/city, then keep every legal
    trade/build pair. The objective is material conversion into a building,
    not proof of best location or a promise of eventual victory.
    """
    player = state.current_player
    if state.phase != Phase.MAIN or not 2 <= int(state.vp[player]) <= 6:
        return []
    actions = tuple(legal_actions(state))
    if any(isinstance(a, (SettlementAction, CityAction)) for a in actions):
        return []
    paths = []
    for trade in actions:
        if not isinstance(trade, BankTradeAction):
            continue
        child = apply_action(state, trade)
        for building in legal_actions(child):
            if isinstance(building, (SettlementAction, CityAction)):
                result = apply_action(child, building)
                if result.vp[player] > state.vp[player]:
                    paths.append(
                        [action_index(state, trade), action_index(child, building)]
                    )
    return paths


def add_paths(records, state, paths, provenance):
    """Union executable labels for identical public observations."""
    for path in paths:
        child = state
        sequence = []
        for step, choice in enumerate(path):
            request = decision(child)
            key = sha256(request.observation.tobytes()).hexdigest()
            if key not in records:
                records[key] = dict(
                    observation=request.observation,
                    mask=request.mask,
                    action=int(choice),
                    phase=int(child.phase),
                    wins=np.zeros(ACTION_DIM, np.bool_),
                    proof=[],
                    plans=[],
                )
            record = records[key]
            record["wins"][choice] = True
            record["proof"].append(
                dict(**provenance, prefix=path[:step], witness=path[step:])
            )
            sequence.append((key, int(choice)))
            child = apply_action(child, indexed_action(child, choice))
        for step, (key, _) in enumerate(sequence):
            records[key]["plans"].append(tuple(sequence[step:]))


def skill_records(seed, boards):
    protected, rich, legacy = {}, {}, {}
    for board in range(boards):
        players, seat = ROLES[board % len(ROLES)]
        for category in (
            "settlement_win",
            "city_win",
            "longest_road_win",
            "largest_army_win",
            "road_building_win",
            "longest_road_tie",
            "largest_army_tie",
            "road_building_tie",
        ):
            state, info = make_position(seed + board, players, seat, category)
            _, old_paths, _ = engine_targets(state)
            request = decision(state)
            targets = np.zeros(ACTION_DIM, np.bool_)
            for choice in old_paths:
                targets[int(choice)] = True
            legacy[sha256(request.observation.tobytes()).hexdigest()] = dict(
                observation=request.observation,
                mask=request.mask,
                action=int(np.flatnonzero(targets)[0]),
                phase=int(state.phase),
                wins=targets,
                proof=[dict(info, budget=False, prefix=[], witnesses=old_paths)],
            )
            add_paths(rich, state, efficient_paths(state), dict(info, budget=False))
            if category in ("longest_road_win", "road_building_win"):
                limited = road_budget(state)
                paths = efficient_paths(limited)
                if not paths:
                    raise ValueError("protected road objective has no witness")
                add_paths(protected, limited, paths, dict(info, budget=True))
    return protected, rich, legacy


def early_records(seed, games, max_actions=5000):
    records, episodes = {}, []
    for game in range(games):
        env = CatanEnv(max_actions=max_actions)
        request = env.reset(seed + game, n_players=3 + game % 2)
        streams = [Random(f"skill-early-v1:{seed + game}:{p}") for p in range(4)]
        while request is not None:
            if request.phase == Phase.MAIN:
                state = env.snapshot()
                paths = development_paths(state)
                if paths:
                    add_paths(
                        records,
                        state,
                        paths,
                        dict(
                            seed=seed + game,
                            players=state.n_players,
                            seat=state.current_player,
                            step=env.actions,
                            source="natural-greedy",
                            budget=False,
                        ),
                    )
            # Public policy input only; no branching oracle affects behavior/RNG.
            callback = greedy_policy if game % 2 == 0 else tactical_policy
            env.step(callback(request, streams[request.player]), player=request.player)
            request = env.decision()
        episodes.append(
            dict(
                seed=seed + game,
                actions=env.actions,
                terminated=env.terminated,
                truncated=env.truncated,
            )
        )
    return records, episodes


def fixed_rows(records, count, tag, *, with_proofs=False):
    """Select whole witness bundles, then explicitly repeat if necessary.

    Every retained positive continuation is present in the selected curriculum.
    The legacy root-only control deliberately keeps its historical semantics.
    """
    if any("plans" in row for row in records.values()):
        plans = {plan for row in records.values() for plan in row["plans"]}
        selected = {}
        for plan in sorted(plans, key=lambda p: sha256(repr(p).encode()).hexdigest()):
            keys = {key for key, _ in plan}
            if len(set(selected) | keys) > count:
                continue
            for step, (key, choice) in enumerate(plan):
                if key not in selected:
                    selected[key] = dict(
                        records[key], wins=np.zeros(ACTION_DIM, np.bool_), proof=[]
                    )
                row = selected[key]
                suffix = [item[1] for item in plan[step:]]
                proof = next(p for p in records[key]["proof"] if p["witness"] == suffix)
                row["wins"][choice] = True
                row["action"] = int(np.flatnonzero(row["wins"])[0])
                if proof not in row["proof"]:
                    row["proof"].append(proof)
        rows = [selected[key] for key in sorted(selected)]
    else:
        rows = [records[key] for key in sorted(records)]
    if not rows:
        raise ValueError("empty goal bucket")
    repeated = [rows[i % len(rows)] for i in range(count)]
    lessons = records_to_lessons(repeated, tag)
    return (lessons, [r["proof"] for r in repeated]) if with_proofs else lessons


def build(
    directory,
    *,
    tactical_seed,
    ordinary_seed,
    early_seed,
    boards=56,
    games=64,
    rows=768,
):
    directory.mkdir(parents=True, exist_ok=False)
    protected, rich, legacy = skill_records(tactical_seed, boards)
    early, episodes = early_records(early_seed, games)
    source = generate_lessons(
        directory / "ordinary-source", seed=ordinary_seed, games=games
    )
    ordinary_rows = np.flatnonzero(~source.tactical)
    # Preserve legacy phase weights; do not repeat the unsuccessful MAIN-mass
    # ablation. More MAIN behavior is supplied by explicit early goal lessons.
    selected = sorted(
        ordinary_rows,
        key=lambda i: sha256(
            source.demonstrations.observations[i].tobytes()
        ).hexdigest(),
    )[:rows]
    if len(selected) != rows:
        raise ValueError("insufficient distinct ordinary teacher rows")
    ordinary = subset(source, selected)
    buckets = [
        fixed_rows(protected, rows // 2, VERSION + ":road", with_proofs=True),
        fixed_rows(rich, rows // 4, VERSION + ":efficient-win", with_proofs=True),
        fixed_rows(
            early, rows - 3 * rows // 4, VERSION + ":early-building", with_proofs=True
        ),
    ]
    positive = join([part for part, _ in buckets], VERSION + ":goals")
    lessons = join([positive, ordinary], VERSION)
    lessons.save(directory / "lessons")
    join(
        [fixed_rows(legacy, rows, VERSION + ":legacy-control"), ordinary],
        VERSION + ":legacy-control",
    ).save(directory / "control-lessons")
    proofs = [proof for _, bucket in buckets for proof in bucket]
    _atomic_json(directory / "proofs.json", proofs)
    _atomic_json(directory / "early-episodes.json", episodes)
    _atomic_json(directory / "ordinary-selection.json", list(map(int, selected)))
    summary = dict(
        version=VERSION,
        rows=len(lessons),
        positive_rows=rows,
        selected_unique=dict(
            **{
                name: len({row.tobytes() for row in part.demonstrations.observations})
                for name, (part, _) in zip(
                    ("protected", "rich", "early"), buckets, strict=True
                )
            },
        ),
        available_unique=dict(
            protected=len(protected), rich=len(rich), early=len(early)
        ),
        ordinary_phases=dict(Counter(map(int, ordinary.demonstrations.phases))),
        ordinary_discards=len(ordinary.demonstrations.discards.rows),
        source_note="constructed road/rich; natural early roots with counterfactual legal trade/build continuations",
    )
    _atomic_json(directory / "manifest.json", summary)
    return summary
