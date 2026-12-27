"""Human labels need legal reconstruction, evidence, approval and whole-game splits."""

from copy import deepcopy
import json
from random import Random
import subprocess
import sys

import numpy as np
import pytest

from catan.board import GEOMETRY, make_board
from catan.engine import apply_action_inplace
from catan.state import GameState, Phase
from rl.actions import action_mask, indexed_action
from rl.economics import EconomicEncoder
from scripts.review_openings import (
    CHECKS,
    board_from_json,
    export_collection,
    import_pilot,
    review_content_hash,
    source_key,
    validate_collection,
)


def collection(seed=71, players=4):
    board = make_board(Random(seed))
    state = GameState(board, n_players=players, rng=Random(0))
    moves = []
    while state.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        choice = int(np.flatnonzero(action_mask(state))[0])
        action = indexed_action(state, choice)
        is_settlement = state.phase == Phase.SETUP_SETTLEMENT
        moves.append(
            dict(
                seat=state.current_player,
                kind="settlement" if is_settlement else "road",
                location=action.vertex if is_settlement else action.edge,
                uncertain=False,
            )
        )
        apply_action_inplace(state, action)
    result = dict(
        schema=1,
        games=[
            dict(
                id="fixture",
                scope="opening",
                split="development",
                players=players,
                expert_seat=players - 1,
                source=dict(
                    url="https://www.youtube.com/watch?v=fixture",
                    evidence=[
                        dict(seconds=42.5, scope="Full setup order and board checked")
                    ],
                ),
                board=dict(
                    resources=[r.name.lower() for r in board.resources],
                    numbers=list(board.numbers),
                    ports=[p.name.lower() for p in board.ports],
                ),
                moves=moves,
                expected_expert_hand=state.hands[players - 1].tolist(),
                review=dict(
                    reviewer="Test reviewer",
                    reviewed_at="2026-10-16T20:00:00Z",
                    notes="",
                    **dict.fromkeys(CHECKS, True),
                ),
            )
        ],
    )
    result["games"][0]["review"]["content_hash"] = review_content_hash(
        result["games"][0]
    )
    return result


@pytest.mark.parametrize("players", [3, 4])
def test_reconstructs_exact_prechoice_economic_observations_without_mutating_input(
    players,
):
    data = collection(players=players)
    before = deepcopy(data)
    report, rows = validate_collection(data, examples=True)
    assert data == before and report["exportable"]
    assert len(rows) == 4 and report["games"][0]["actions"] == players * 4
    game = data["games"][0]
    state = GameState(board_from_json(game["board"]), n_players=players, rng=Random(0))
    encoder = EconomicEncoder(state.board)
    for split, identity, source, (obs, mask, action, phase, step) in rows:
        while state.setup_index * 2 + (state.phase == Phase.SETUP_ROAD) < step:
            move = game["moves"][
                state.setup_index * 2 + (state.phase == Phase.SETUP_ROAD)
            ]
            choices = np.flatnonzero(action_mask(state))
            selected = next(
                int(i)
                for i in choices
                if getattr(
                    indexed_action(state, int(i)),
                    "vertex" if move["kind"] == "settlement" else "edge",
                )
                == move["location"]
            )
            apply_action_inplace(state, indexed_action(state, selected))
        np.testing.assert_array_equal(obs, encoder.encode(state))
        np.testing.assert_array_equal(mask, action_mask(state))
        assert mask[action] and phase == state.phase
        assert (
            split == "development"
            and identity == "fixture"
            and source == "youtube:fixture"
        )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda g: g["moves"][0].update(seat=1),
        lambda g: g["moves"][0].update(kind="road"),
        lambda g: g["moves"][0].update(location=54),
        lambda g: g["moves"][0].update(location=True),
        lambda g: g.update(scope="full_game"),
        lambda g: g.update(expected_expert_hand=[0] * 5),
        lambda g: g["board"]["ports"].__setitem__(0, "ore"),
        lambda g: g["source"].update(url="javascript:alert(1)"),
        lambda g: g.update(players=1000),
        lambda g: g.update(moves=[{}] * 17),
    ],
)
def test_invalid_transcriptions_do_not_export(mutation):
    data = collection()
    mutation(data["games"][0])
    report, rows = validate_collection(data, examples=True)
    assert not report["exportable"] and not rows
    assert report["games"][0]["status"] == "invalid"


@pytest.mark.parametrize("field", CHECKS)
def test_each_review_confirmation_is_required(field):
    data = collection()
    data["games"][0]["review"][field] = False
    report, rows = validate_collection(data, examples=True)
    assert report["games"][0]["status"] == "needs_review" and not rows


def test_uncertainty_missing_evidence_and_timezone_block_supervision():
    data = collection()
    game = data["games"][0]
    game["moves"][1]["uncertain"] = True
    game["source"]["evidence"] = []
    game["review"]["reviewed_at"] = "2026-10-16"
    report, _ = validate_collection(data)
    assert not report["exportable"]
    assert len(report["games"][0]["blocks"]) == 4


def test_review_is_bound_to_source_layout_actions_and_not_silently_reused():
    data = collection()
    data["games"][0]["source"]["evidence"][0]["seconds"] = 50
    report, rows = validate_collection(data, examples=True)
    assert not report["exportable"] and not rows
    assert "current validated content" in report["games"][0]["blocks"][0]


def test_source_alias_and_duplicate_prefix_prevent_split_leakage():
    assert source_key("https://youtu.be/abc?t=12") == source_key(
        "https://www.youtube.com/watch?v=abc&t=90"
    )
    data = collection()
    other = collection(seed=72)["games"][0]
    other.update(id="second", split="test")
    other["source"]["url"] = "https://youtu.be/fixture?t=100"
    data["games"].append(other)
    report, _ = validate_collection(data)
    assert not report["exportable"] and "multiple splits" in report["games"][1]["error"]
    duplicate = deepcopy(data["games"][0])
    duplicate.update(id="alias")
    duplicate["source"]["url"] = "https://youtu.be/another"
    report, _ = validate_collection(dict(schema=1, games=[data["games"][0], duplicate]))
    assert (
        not report["exportable"]
        and "Duplicate reconstructed" in report["games"][1]["error"]
    )


def test_adjacent_red_tokens_and_desert_tokens_are_rejected():
    data = collection()
    board = data["games"][0]["board"]
    numbers = board["numbers"]
    red = [i for i, n in enumerate(numbers) if n in (6, 8)]
    first, second = next(
        (i, j)
        for i in red
        for j in GEOMETRY.tile_neighbors[i]
        if numbers[j] not in (0, 6, 8)
    )
    source = next(i for i in red if i != first)
    numbers[source], numbers[second] = numbers[second], numbers[source]
    with pytest.raises(ValueError, match="Adjacent"):
        board_from_json(board)
    board = collection()["games"][0]["board"]
    desert = board["numbers"].index(0)
    other = (desert + 1) % 19
    board["numbers"][desert], board["numbers"][other] = board["numbers"][other], 0
    with pytest.raises(ValueError, match="desert"):
        board_from_json(board)


def test_export_is_compatible_hashed_and_never_overwrites(tmp_path):
    pytest.importorskip("torch")
    from learning.imitation import Demonstrations

    data = collection()
    out = tmp_path / "dataset"
    receipt = export_collection(data, out)
    restored = Demonstrations.load(out / "development.npz")
    assert len(restored) == 4 and restored.observation_schema == 4
    assert not restored.observations.flags.writeable
    assert (
        receipt["datasets"][0]["rows"] == 4
        and len(receipt["datasets"][0]["sha256"]) == 64
    )
    assert json.loads((out / "annotations.json").read_text()) == data
    with pytest.raises(FileExistsError):
        export_collection(data, out)
    data["games"][0]["review"]["coordinates"] = False
    with pytest.raises(ValueError, match="reviewed"):
        export_collection(data, tmp_path / "blocked")
    assert not (tmp_path / "blocked").exists()


def test_validator_import_stays_free_of_torch():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import scripts.review_openings; import sys; assert 'torch' not in sys.modules",
        ],
        check=False,
    )
    assert result.returncode == 0


def test_pilot_import_preserves_geometry_but_requires_new_review():
    game = collection()["games"][0]
    order = sorted(
        range(19),
        key=lambda i: (-GEOMETRY.tile_positions[i][1], -GEOMETRY.tile_positions[i][0]),
    )
    cells = [
        [game["board"]["resources"][i], game["board"]["numbers"][i]] for i in order
    ]
    prefix = []
    for settlement, road in zip(game["moves"][::2], game["moves"][1::2], strict=True):
        first = settlement["location"]
        second = next(v for v in GEOMETRY.edge_vertices[road["location"]] if v != first)
        prefix.append(
            dict(
                seat=settlement["seat"],
                settlement=[-v for v in GEOMETRY.vertex_coordinates[first]],
                road_end=[-v for v in GEOMETRY.vertex_coordinates[second]],
            )
        )
    pilot = dict(
        id="pilot",
        url=game["source"]["url"],
        players_clockwise=["a", "b", "c", "d"],
        expert_seat=3,
        board_rows=[cells],
        ports_in_engine_order_after_rotation=game["board"]["ports"],
        prefix=prefix,
        evidence=game["source"]["evidence"],
        expected_expert_hand_after_prefix=game["expected_expert_hand"],
        visual_review=True,
    )
    converted = import_pilot([pilot])
    assert converted["games"][0]["board"] == game["board"]
    assert converted["games"][0]["moves"] == game["moves"]
    report, _ = validate_collection(converted)
    assert not report["exportable"] and report["games"][0]["status"] == "needs_review"
