"""Useful alternative coverage, complete roots and diverse public-label data."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from catan.engine import apply_action, winner
from catan.state import Phase
from catan.validation import assert_invariants
from rl.actions import indexed_action
from rl.collector import ReferencePolicy
from scripts.route_curriculum import (
    PhaseReservoir,
    bundle,
    card_only,
    closed_bundles,
    collect_ordinary,
    nondominated,
    route_cost,
    source_role,
    useful_paths,
)
from scripts.skill_curriculum import efficient_paths
from scripts.tactical_positions import decision, engine_targets, make_position


def test_frontier_matches_scalar_dominance_and_retains_equal_costs():
    costs = [(2, 0, 2), (0, 1, 3), (3, 1, 4), (2, 0, 2), (1, 1, 3)]
    expected = {
        x
        for x in costs
        if not any(all(a <= b for a, b in zip(y, x)) and y != x for y in costs)
    }
    assert nondominated(costs) == expected == {(2, 0, 2), (0, 1, 3)}
    assert nondominated([]) == set()


@pytest.mark.parametrize("players,seat", [(3, 1), (4, 3)])
def test_card_and_paid_routes_coexist_with_resource_tradeoff(players, seat):
    state, _ = make_position(3909000000, players, seat, "road_building_win")
    before = state.copy()
    shortest = efficient_paths(state)
    paths, receipt = useful_paths(state)
    assert 227 not in {p[0] for p in shortest}
    assert 227 in {p[0] for p in paths}
    assert any(p[0] < 72 for p in paths)
    assert {tuple(p) for p in shortest} <= {tuple(p) for p in paths}
    assert receipt["branches"] <= 4096 and state == before
    costs = {tuple(p): route_cost(state, p) for p in paths}
    assert min(sum(c[:5]) for p, c in costs.items() if p[0] == 227) == 0
    assert min(sum(c[:5]) for p, c in costs.items() if p[0] < 72) > 0


def test_zero_material_fixture_requires_card_and_conserves_bank():
    state, _ = make_position(3909000003, 4, 1, "road_building_win")
    before = state.copy()
    limited = card_only(state)
    assert state == before and not limited.hands[1].any()
    np.testing.assert_array_equal(
        limited.bank + limited.hands.sum(0), state.bank + state.hands.sum(0)
    )
    assert_invariants(limited)
    paths, _ = useful_paths(limited)
    assert paths and all(p[0] == 227 for p in paths)


def test_exhausted_route_search_is_not_an_incomplete_negative_label():
    state, _ = make_position(3909000000, 3, 1, "road_building_win")
    before = state.copy()
    with pytest.raises(ValueError, match="exhausted"):
        useful_paths(state, max_branches=1)
    assert state == before


def test_whole_root_selection_preserves_card_paid_and_all_continuations():
    state, info = make_position(3909000000, 3, 1, "road_building_win")
    paths, _ = useful_paths(state)
    records = bundle(state, paths, dict(info, budget=False))
    lessons, proofs, receipt = closed_bundles(
        [("root", "card", records)], 512, "test:routes"
    )
    assert receipt["roots"] == ["root"]
    present = {
        r.tobytes(): i for i, r in enumerate(lessons.demonstrations.observations)
    }
    root = present[decision(state).observation.tobytes()]
    assert lessons.wins[root, 227] and lessons.wins[root, :72].any()
    free = apply_action(state, indexed_action(state, 227))
    free_row = present[decision(free).observation.tobytes()]
    known, _, _ = engine_targets(free)
    assert not (known & ~lessons.wins[free_row]).any()
    for row, alternatives in enumerate(proofs):
        targets = set()
        for proof in alternatives:
            child = state
            for choice in proof["prefix"]:
                child = apply_action(child, indexed_action(child, choice))
            np.testing.assert_array_equal(
                decision(child).observation, lessons.demonstrations.observations[row]
            )
            targets.add(proof["witness"][0])
            for choice in proof["witness"]:
                local = present[decision(child).observation.tobytes()]
                assert lessons.wins[local, choice]
                child = apply_action(child, indexed_action(child, choice))
                assert_invariants(child)
            assert winner(child) == 1
        assert targets == set(np.flatnonzero(lessons.wins[row]))
    with pytest.raises(ValueError, match="bundle"):
        closed_bundles([("root", "card", records)], 1, "test:too-small")


def test_discard_reservoir_deduplicates_hands_and_enforces_source_balance():
    reservoir = PhaseReservoir({Phase.DISCARD: 2})
    for source in ("reference", "learner"):
        for i in range(4):
            request = SimpleNamespace(
                phase=Phase.DISCARD,
                discard_hand=(2, 2, 4, 1, 2),
                observation=np.full(1505, i, np.float32),
                mask=None,
            )
            reservoir.add(request, (1, 1, 3, 0, 0), dict(source=source))
    lessons, provenance = reservoir.lessons()
    assert len(lessons) == 2
    assert {p["source"] for p in provenance} == {"reference", "learner"}
    assert not lessons.demonstrations.observations.flags.writeable
    np.testing.assert_array_equal(lessons.demonstrations.discards.counts.sum(1), [5, 5])
    with pytest.raises(ValueError):
        PhaseReservoir({Phase.DISCARD: 3})
    with pytest.raises(ValueError, match="insufficient"):
        PhaseReservoir({Phase.DISCARD: 2}).lessons()


def test_collection_exactness_does_not_use_labels_as_behavior_or_rng():
    kwargs = dict(seed=3909099900, games=2, quotas={Phase.SETUP_SETTLEMENT: 2})
    a = collect_ordinary([ReferencePolicy("random")], **kwargs)
    b = collect_ordinary([ReferencePolicy("random")], **kwargs)
    np.testing.assert_array_equal(
        a[0].demonstrations.observations, b[0].demonstrations.observations
    )
    assert a[1] == b[1] and a[2] == b[2]
    assert all(e["actions"] == len(e["trace"]) for e in a[2])
    with pytest.raises(ValueError, match="bounded"):
        collect_ordinary([], seed=0, games=2)


@pytest.mark.parametrize("actors", [1, 3, 6, 8])
def test_learner_sources_cover_every_actor_and_seat(actors):
    roles = [source_role(game, actors) for game in range(512)]
    learner = {role[1:] for role in roles if not role[0]}
    assert learner == {
        (players, seat, actor)
        for players in (3, 4)
        for seat in range(players)
        for actor in range(actors)
    }
    assert {role[1] for role in roles if role[0]} == {3, 4}
    assert sum(role[0] for role in roles) == 171
