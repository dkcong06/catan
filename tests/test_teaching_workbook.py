"""Tiny learnability data, honest split boundaries and no training side effects."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from learning.tactical_exam import STRATA, TacticalExam
from scripts.build_tactical_curriculum import file_hash
from scripts.build_teaching_workbook import RESPONSES, WorkbookConfig, build_workbook
from scripts.tactical_positions import ROLES


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(train_boards=14),
        dict(development_boards=True),
        dict(train_seed=-1),
        dict(train_seed=True),
        dict(development_seed=2**32 - 6),
        dict(development_seed=4_170_000_006),
    ],
)
def test_tiny_quotas_and_disjoint_seed_ranges_are_explicit(kwargs):
    with pytest.raises(ValueError):
        WorkbookConfig(**kwargs)


def test_builder_import_keeps_torch_optional():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import scripts.build_teaching_workbook; "
            "assert 'torch' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture(scope="module")
def workbook(tmp_path_factory):
    pytest.importorskip("torch")
    root = tmp_path_factory.mktemp("workbook") / "data"
    build_workbook(
        root,
        replace(
            WorkbookConfig(),
            train_seed=3_986_000_001,
            development_seed=3_987_000_001,
        ),
    )
    return root


def test_all_roles_strata_and_response_buckets_with_unique_teaching_rows(workbook):
    from learning.tactics import TacticalLessons

    train = TacticalExam.load(workbook / "train.npz")
    dev = TacticalExam.load(workbook / "development.npz")
    lessons = TacticalLessons.load(workbook / "teaching")
    manifest = json.loads((workbook / "teaching/provenance.json").read_text())
    rows = np.asarray(manifest["source_rows"])
    assert len(train) == len(dev) == 77 and len(lessons) == len(np.unique(rows)) == 35
    assert train.split == "train" and dev.split == "development"
    for data in (train, dev):
        assert set(zip(data.players.tolist(), data.seats.tolist())) == set(ROLES)
        assert [int((data.strata == i).sum()) for i in range(len(STRATA))] == [7] * len(
            STRATA
        )
    assert set(train.strata[rows].tolist()) == set(range(8))
    assert set(manifest["responses"]) == set(RESPONSES)
    assert [len(value) for value in manifest["responses"].values()] == [7] * 5
    assert sorted(sum(manifest["responses"].values(), [])) == list(range(35))
    assert lessons.tactical.all() and np.array_equal(lessons.weights(), np.ones(35))
    np.testing.assert_array_equal(lessons.wins, train.wins[rows])
    np.testing.assert_array_equal(
        lessons.demonstrations.observations, train.observations[rows]
    )
    assert not np.isin(train.strata[rows], (8, 9, 10)).any()
    assert manifest["same_board_untaught_winning_rows"] == 21
    assert manifest["excluded_nonterminal_controls"] == 21
    assert role_counts(manifest["rows"]) == {role: 5 for role in ROLES}


def role_counts(rows):
    return {
        role: sum((row["players"], row["seat"]) == role for row in rows)
        for role in ROLES
    }


def test_complete_content_hashes_and_no_board_or_observation_leakage(workbook):
    collection = json.loads((workbook / "collection.json").read_text())
    assert collection["model_updates"] == 0 and not collection["examination_accessed"]
    assert collection["teaching_rows"] == 35
    assert (
        not list(workbook.rglob("*.pt")) and not (workbook / "examination.npz").exists()
    )
    for path, expected in collection["files"].items():
        assert file_hash(workbook / path) == expected
    train, dev = (
        TacticalExam.load(workbook / f"{split}.npz")
        for split in ("train", "development")
    )
    assert not set(train.boards) & set(dev.boards)
    assert not {row.tobytes() for row in train.observations} & {
        row.tobytes() for row in dev.observations
    }
    provenance = [
        json.loads((workbook / f"{split}-provenance.json").read_text())
        for split in ("train", "development")
    ]
    assert not {row["board_layout_hash"] for row in provenance[0]} & {
        row["board_layout_hash"] for row in provenance[1]
    }
    for rows in provenance:
        assert all(
            row["winning_witnesses"] for row in rows if row["probe_final_vp"] >= 10
        )


def test_refuses_existing_output_and_unbounded_config_before_writing(
    workbook, tmp_path
):
    with pytest.raises(FileExistsError):
        build_workbook(workbook)
    target = tmp_path / "invalid"
    with pytest.raises(ValueError, match="configuration"):
        build_workbook(target, object())
    assert not target.exists()


def test_cli_collects_without_model_or_optimizer_creation(tmp_path):
    pytest.importorskip("torch")
    root = tmp_path / "no-models"
    script = (
        "from unittest.mock import patch; "
        "from scripts.build_teaching_workbook import main; "
        "with_model = patch('learning.model.ActorCritic.__init__', "
        "side_effect=AssertionError('model created')); "
        "with_optimizer = patch('torch.optim.Adam.__init__', "
        "side_effect=AssertionError('optimizer created')); "
        "with_model.start(); with_optimizer.start(); main()"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, "--output", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "35 lessons; no training" in result.stdout
    assert (root / "collection.json").exists()
    assert not list(Path(root).rglob("*.pt"))
