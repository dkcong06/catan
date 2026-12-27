"""Strength tables derive real fixed-opponent outcomes, including caps."""

import pytest

from scripts.experiment_report import experiment_report, summarize_roles


def role(**kwargs):
    return dict(
        seed=1,
        players=4,
        candidate_seat=0,
        opponent="greedy",
        terminated=True,
        truncated=False,
        winner=0,
        **kwargs,
    )


def test_caps_are_neither_wins_nor_losses_and_seats_do_not_pool_twice():
    records = [
        role(),
        dict(role(), seed=2, winner=1),
        dict(role(), seed=3, winner=None, terminated=False, truncated=True),
    ]
    groups = summarize_roles(records)
    aggregate = next(g for g in groups if g["players"] == 0)
    assert aggregate == dict(
        opponent="greedy", players=0, seat=-1, games=3, wins=1, losses=1, cutoffs=1
    )
    assert next(g for g in groups if g["players"] == 4)["games"] == 3


@pytest.mark.parametrize(
    "changed",
    [
        dict(winner=None),
        dict(truncated=True),
        dict(candidate_seat=4),
        dict(players=True),
        dict(opponent="../private"),
        dict(winner=True),
        dict(terminated=False, truncated=True, winner=0),
    ],
)
def test_corrupted_outcomes_reject_instead_of_showing_misleading_strength(changed):
    with pytest.raises(ValueError):
        summarize_roles([dict(role(), **changed)])


def test_duplicate_roles_reject_and_unattached_report_is_explicit(tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_roles([role(), role()])
    assert experiment_report(None)["cases"] == []
    assert "unavailable" in experiment_report(tmp_path)["status"]
