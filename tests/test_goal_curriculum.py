"""Offline recipe closure, complete discard concatenation and gate semantics."""
# ruff: noqa: E402

import json

import numpy as np
import pytest

pytest.importorskip("torch")

from catan.engine import apply_action, winner
from catan.validation import assert_invariants
from learning.tactics import TacticalLessons
from rl.actions import indexed_action
from scripts.build_goal_curriculum import (
    join,
    reconstruct,
    subset,
    tactical_data,
)
from scripts.compare_goal_curriculum import development_gate
from scripts.compare_tactical import generate_lessons


def test_selected_prefixes_reconstruct_and_all_positive_witnesses_win(tmp_path):
    receipt = tactical_data(tmp_path, seed=4245000000, boards=7, tactical_rows=128)
    lessons = TacticalLessons.load(tmp_path / "connected-tactical")
    proofs = json.loads((tmp_path / "proofs.json").read_text())
    assert receipt["mandatory_witness_successors"] > 0
    assert len(lessons) == len(proofs) == 128
    assert len({r.tobytes() for r in lessons.demonstrations.observations}) == 128
    for i, info in enumerate(proofs):
        state = reconstruct(info)
        assert_invariants(state)
        for choice, path in info["witnesses"].items():
            assert lessons.wins[i, int(choice)]
            child = state
            for action in path:
                child = apply_action(child, indexed_action(child, action))
                assert_invariants(child)
            assert winner(child) == info["seat"]


def test_concatenation_preserves_complete_discard_indices_and_ownership(tmp_path):
    source = generate_lessons(tmp_path / "source", seed=4245999000, games=2)
    rows = np.flatnonzero(~source.tactical)
    first = subset(source, rows[: len(rows) // 2])
    second = subset(source, rows[len(rows) // 2 :])
    combined = join([first, second], "test:joined")
    combined.validate()
    expected = subset(source, rows)
    np.testing.assert_array_equal(
        combined.demonstrations.discards.rows, expected.demonstrations.discards.rows
    )
    np.testing.assert_array_equal(
        combined.demonstrations.discards.counts, expected.demonstrations.discards.counts
    )
    assert not combined.demonstrations.observations.flags.writeable
    assert not np.shares_memory(
        combined.demonstrations.observations, first.demonstrations.observations
    )


def test_gate_requires_actual_turn_wins_and_discard_preservation():
    turns = {
        "strata": {
            "roads": dict(
                argmax_wins=7, argmax_trials=7, stochastic_wins=27, stochastic_trials=28
            )
        }
    }
    baseline = {p: dict(mean_joint_nll=1.0) for p in ("MAIN", "DISCARD")}
    assert development_gate(turns, baseline, baseline)["passed"]
    weaker = dict(baseline, DISCARD=dict(mean_joint_nll=1.11))
    assert not development_gate(turns, weaker, baseline)["discard"]
    turns["strata"]["roads"]["argmax_wins"] = 6
    assert not development_gate(turns, baseline, baseline)["goal"]
