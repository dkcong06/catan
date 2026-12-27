"""Fresh category coverage, engine-proved labels and read-only future ML data."""

from dataclasses import replace
from hashlib import sha256
import json
import subprocess
import sys

import numpy as np
import pytest

from catan.actions import RoadAction
from catan.engine import apply_action_inplace, legal_actions, winner
from catan.state import Phase
from catan.validation import assert_invariants
from learning.tactical_exam import STRATA, TacticalExam
from rl.actions import action_index, action_mask, indexed_action
from rl.encoding import FEATURE_SLICES
from rl.tactics import winning_actions
from scripts.build_tactical_curriculum import CurriculumConfig, build_split
from scripts.tactical_positions import ROLES, decision, engine_targets, make_position


@pytest.fixture(scope="module")
def puzzles():
    return {
        (role, stratum): make_position(3_980_100_000 + i, *role, stratum)
        for i, role in enumerate(ROLES)
        for stratum in STRATA
    }


@pytest.mark.parametrize("role", ROLES)
def test_all_categories_have_legal_nonforced_probes_and_exact_teacher_targets(
    puzzles, role
):
    for stratum in STRATA:
        state, info = puzzles[(role, stratum)]
        assert_invariants(state)
        before = state.copy()
        request = decision(state)
        expected, witnesses, branches = engine_targets(state)
        assert state == before
        assert np.count_nonzero(request.mask) >= 2 and request.mask[info["probe"][0]]
        np.testing.assert_array_equal(expected, winning_actions(request))
        assert branches > 0 and (expected.any() == (STRATA.index(stratum) < 8))
        assert bool(expected[info["probe"][0]]) == info["probe_wins"]
        for action, path in witnesses.items():
            copied = state.copy()
            for choice in path:
                assert action_mask(copied)[choice]
                apply_action_inplace(copied, indexed_action(copied, choice))
                assert_invariants(copied)
            assert int(action) == path[0] and winner(copied) == state.current_player
            assert state == before
        if stratum.endswith("nonterminal"):
            assert not expected.any() and info["probe_final_vp"] == 9


def test_independent_exhaustive_typed_branch_oracle_and_full_rng_agree(puzzles):
    # A separate in-place branch implementation checks EVERY free-road branch,
    # not just each saved proof, and never calls the production tactical helper.
    def reaches(source, action, remaining=2):
        copy = source.copy()
        apply_action_inplace(copy, action)
        assert_invariants(copy)
        if winner(copy) == source.current_player:
            return True
        if remaining and copy.phase == Phase.ROAD_BUILDING:
            return any(
                reaches(copy, next_action, remaining - 1)
                for next_action in legal_actions(copy)
                if isinstance(next_action, RoadAction)
            )
        return False

    for stratum in (
        "road_building_win",
        "road_building_tie",
        "longest_road_win",
        "largest_army_tie",
    ):
        state, _ = puzzles[((4, 2), stratum)]
        before = state.copy()
        actual, _, _ = engine_targets(state)
        typed = {action_index(state, action): action for action in legal_actions(state)}
        for index in np.flatnonzero(action_mask(state)):
            if index < 180 or index in (226, 227):
                assert actual[index] == reaches(state, typed[int(index)])
        assert state == before


@pytest.mark.parametrize("family", ("longest_road", "largest_army", "road_building"))
def test_award_contrasts_cannot_be_solved_by_hand_or_legal_mask_alone(family):
    positive, _ = make_position(3_984_000_000, 4, 2, family + "_win")
    negative, _ = make_position(3_984_000_000, 4, 2, family + "_tie")
    assert positive.vp[2] == negative.vp[2] == 8
    np.testing.assert_array_equal(positive.hands[2], negative.hands[2])
    np.testing.assert_array_equal(positive.bank, negative.bank)
    np.testing.assert_array_equal(positive.hands, negative.hands)
    a, b = decision(positive).observation, decision(negative).observation
    for name in ("development_deck_size", "development_played", "my_development"):
        np.testing.assert_array_equal(a[FEATURE_SLICES[name]], b[FEATURE_SLICES[name]])
    np.testing.assert_array_equal(action_mask(positive), action_mask(negative))
    assert action_mask(positive)[126:180].any() and action_mask(positive)[226]
    first, _, _ = engine_targets(positive)
    second, _, _ = engine_targets(negative)
    assert first.any() and second.any() and not (first & second).any()


def test_privileged_hidden_card_composition_cannot_change_labels_or_policy_inputs(
    puzzles,
):
    for stratum in STRATA:
        state, _ = puzzles[((4, 1), stratum)]
        original = decision(state)
        changed = state.copy()
        opponents = [p for p in range(4) if p != state.current_player]
        # Redistribute a common zero-sum hand permutation across two opponents;
        # preserve each total, exact bank visibility and all public accounting.
        a, b = opponents[:2]
        changed.bank += changed.hands[a] + changed.hands[b]
        changed.hands[a] = (1, 1, 0, 0, 0)
        changed.hands[b] = (0, 0, 1, 1, 0)
        changed.bank -= changed.hands[a] + changed.hands[b]
        other = changed.copy()
        other.hands[a], other.hands[b] = (
            changed.hands[b].copy(),
            changed.hands[a].copy(),
        )
        other.rng.seed(901)
        assert_invariants(changed)
        assert_invariants(other)
        np.testing.assert_array_equal(
            decision(changed).observation, decision(other).observation
        )
        np.testing.assert_array_equal(decision(changed).mask, decision(other).mask)
        np.testing.assert_array_equal(
            engine_targets(changed)[0], engine_targets(other)[0]
        )
        np.testing.assert_array_equal(
            winning_actions(original), winning_actions(decision(other))
        )


@pytest.fixture(scope="module")
def small_exam():
    config = CurriculumConfig()
    # Four independent training boards suffice for storage/weight tests; the
    # production builder itself enforces complete seven-role cycles.
    arrays = [[] for _ in range(9)]
    for i in range(4):
        for code, stratum in enumerate(STRATA):
            state, info = make_position(3_981_000_000 + i, *ROLES[i], stratum)
            request = decision(state)
            targets, _, _ = engine_targets(state)
            probe = np.zeros(254, np.bool_)
            probe[info["probe"][0]] = True
            for target, value in zip(
                arrays,
                (
                    request.observation,
                    request.mask,
                    targets,
                    probe,
                    code,
                    3_981_000_000 + i,
                    state.n_players,
                    state.current_player,
                    state.phase,
                ),
            ):
                target.append(value)
    dtypes = (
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
    result = TacticalExam(
        *(np.ascontiguousarray(a, dtype=t) for a, t in zip(arrays, dtypes)), "train"
    )
    assert config.train_boards == 56
    result.validate()
    return result


def test_numeric_roundtrip_schema_bounds_and_overwrite_protection(small_exam, tmp_path):
    path = tmp_path / "cases.npz"
    small_exam.save(path)
    restored = TacticalExam.load(path)
    for name in (
        "observations",
        "masks",
        "wins",
        "probes",
        "strata",
        "boards",
        "players",
        "seats",
        "phases",
    ):
        np.testing.assert_array_equal(
            getattr(small_exam, name), getattr(restored, name)
        )
        assert not getattr(restored, name).flags.writeable
    with pytest.raises(FileExistsError):
        small_exam.save(path)
    for broken in (
        replace(small_exam, split="unknown"),
        replace(small_exam, wins=np.zeros_like(small_exam.wins)),
        replace(small_exam, probes=np.ones_like(small_exam.probes)),
        replace(small_exam, boards=np.zeros_like(small_exam.boards)),
        replace(small_exam, observations=small_exam.observations.astype(np.float64)),
    ):
        with pytest.raises(ValueError):
            broken.validate()
    with np.load(path, allow_pickle=False) as archive:
        fields = {key: archive[key] for key in archive.files}
    metadata = json.loads(str(fields["metadata"]))
    metadata["strata"][0] = "silently_changed"
    fields["metadata"] = np.asarray(json.dumps(metadata))
    np.savez(tmp_path / "bad.npz", **fields)
    with pytest.raises(ValueError, match="schema"):
        TacticalExam.load(tmp_path / "bad.npz")


def test_teaching_export_balances_response_buckets_and_omits_unscorable_controls(
    small_exam, tmp_path
):
    pytest.importorskip("torch")
    lessons, rows = small_exam.training_lessons()
    assert len(lessons) == 20 and lessons.tactical.all()
    groups = small_exam.strata[rows]
    assert [int((groups == c).sum()) for c in (0, 1, 4)] == [4] * 3
    assert int(np.isin(groups, (2, 6)).sum()) == 4
    assert int(np.isin(groups, (3, 5, 7)).sum()) == 4
    assert set(groups.tolist()) == set(range(8))
    assert not np.any(groups >= 8)
    assert np.array_equal(lessons.weights(), np.ones(20, np.float32))
    from learning.tactics import TacticalLessons

    lessons.save(tmp_path / "lessons")
    restored = TacticalLessons.load(tmp_path / "lessons")
    np.testing.assert_array_equal(restored.wins, lessons.wins)
    np.testing.assert_array_equal(
        restored.demonstrations.observations, small_exam.observations[rows]
    )
    for split in ("development", "examination"):
        with pytest.raises(ValueError, match="training split"):
            replace(small_exam, split=split).training_lessons()


def test_category_grading_has_no_optimizer_rng_or_false_control_accuracy(small_exam):
    torch = pytest.importorskip("torch")
    from learning.model import ActorCritic
    from learning.tactical_exam import score_exam

    model = ActorCritic(16, seed=932)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    rng = torch.random.get_rng_state().clone()
    report = score_exam(model, replace(small_exam, split="development"), batch_size=7)
    for code, name in enumerate(STRATA):
        group = report["groups"][name]
        if code < 8:
            rows = small_exam.strata == code
            expected = (
                small_exam.wins[rows].sum(1) / small_exam.masks[rows].sum(1)
            ).mean()
            assert group["winning_probability"] == pytest.approx(expected, abs=1e-6)
        else:
            assert (
                group["winning_argmax"] is None
                and not group["probe_skips_available_win"]
            )
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert torch.equal(rng, torch.random.get_rng_state())
    assert report["independent_boards"] == 4
    with pytest.raises(ValueError, match="reserve"):
        score_exam(model, replace(small_exam, split="examination"))
    with pytest.raises(ValueError, match="bounded batch"):
        score_exam(model, small_exam, batch_size=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(train_boards=55),
        dict(development_boards=8),
        dict(examination_boards=True),
        dict(train_seed=2**32 - 1),
        dict(examination_seed=4_020_000_000),
    ],
)
def test_protocol_bounds_and_source_splits_cannot_silently_change(kwargs):
    with pytest.raises(ValueError):
        CurriculumConfig(**kwargs)


def test_factory_is_reproducible_and_not_a_torch_dependency():
    first, info = make_position(3_983_000_004, 3, 2, "road_building_win")
    second, other = make_position(3_983_000_004, 3, 2, "road_building_win")
    assert first == second and info == other
    assert (
        sha256(decision(first).observation.tobytes()).digest()
        == sha256(decision(second).observation.tobytes()).digest()
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import scripts.tactical_positions; import sys; assert 'torch' not in sys.modules",
        ],
        check=False,
    )
    assert result.returncode == 0
    for recipe in (
        (True, 3, 0, "city_win"),
        (1, 2, 0, "city_win"),
        (1, 4, 4, "city_win"),
        (1, 4, 0, "unknown"),
    ):
        with pytest.raises(ValueError):
            make_position(*recipe)


def test_role_balanced_split_checks_actual_board_layout_duplicates():
    config = CurriculumConfig(development_boards=7)
    data, provenance, summary = build_split(config, "development")
    assert len(data) == 77 and summary["boards"] == 7
    assert set(summary["strata"].values()) == {7}
    assert set(summary["roles"].values()) == {11}
    seen = {provenance[0]["board_layout_hash"]}
    with pytest.raises(ValueError, match="duplicate board"):
        build_split(config, "development", seen_layouts=seen)
