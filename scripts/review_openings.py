"""Validate manually annotated opening prefixes; export only reviewed whole games.

No video fetching, stochastic event guessing, policy training or engine changes.
The validator/reviewer imports NumPy only; Torch is lazy and export-only.
"""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from urllib.parse import parse_qs, urlparse

import numpy as np

from catan.actions import RoadAction, SettlementAction
from catan.board import (
    Board,
    GEOMETRY,
    NUMBER_BAG,
    PORT_BAG,
    RESOURCE_BAG,
    PortType,
    Resource,
)
from catan.engine import apply_action_inplace
from catan.state import GameState, Phase, _integer
from catan.validation import assert_invariants
from rl.actions import action_index, action_mask
from rl.economics import EconomicEncoder, ECONOMIC_OBS_DIM

MAX_BYTES = 2_000_000
MAX_GAMES = 128
CHECKS = ("source_layout", "action_order", "coordinates", "public_information")
SPLITS = ("train", "development", "test")


def digest(value):
    return sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def review_content_hash(game):
    """Bind attestation to source, layout and actions, independently of split."""
    return digest(
        {key: value for key, value in game.items() if key not in ("review", "split")}
    )


def load_json(path):
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Annotation file exceeds 2 MB")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def source_key(url):
    """Normalize YouTube aliases/timestamps so a game cannot cross splits."""
    if not isinstance(url, str) or len(url) > 2048:
        raise ValueError("Source needs an HTTPS URL")
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host or parsed.username or parsed.password:
        raise ValueError("Source needs an HTTPS URL without credentials")
    if host in ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"):
        video = (
            parsed.path.strip("/")
            if host == "youtu.be"
            else parse_qs(parsed.query).get("v", [""])[0]
        )
        if not video or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for c in video
        ):
            raise ValueError("Use a YouTube watch or short video URL")
        return "youtube:" + video
    # A video/source URL is a conservative whole-game grouping boundary.
    # Multiple games in the same video must share a split.
    return host + parsed.path.rstrip("/")


def import_pilot(cases):
    """Explicit conversion of the historical pilot; old booleans are not approval."""
    games = []
    order = sorted(
        range(19),
        key=lambda i: (-GEOMETRY.tile_positions[i][1], -GEOMETRY.tile_positions[i][0]),
    )
    for case in cases:
        cells = [cell for row in case["board_rows"] for cell in row]
        if len(cells) != 19:
            raise ValueError("Pilot board must contain nineteen tiles")
        terrain, numbers = [None] * 19, [None] * 19
        for tile, (resource, number) in zip(order, cells, strict=True):
            terrain[tile], numbers[tile] = resource, number
        moves = []
        for placement in case["prefix"]:
            first, second = (
                GEOMETRY.vertex_coordinates.index(
                    tuple(-_integer(v, "coordinate") for v in placement[key])
                )
                for key in ("settlement", "road_end")
            )
            edge = GEOMETRY.edge_vertices.index(tuple(sorted((first, second))))
            moves.extend(
                [
                    dict(
                        seat=placement["seat"],
                        kind="settlement",
                        location=first,
                        uncertain=False,
                    ),
                    dict(
                        seat=placement["seat"],
                        kind="road",
                        location=edge,
                        uncertain=False,
                    ),
                ]
            )
        games.append(
            dict(
                id=case["id"],
                scope="opening",
                split="development",
                source=dict(url=case["url"], evidence=case["evidence"]),
                players=len(case["players_clockwise"]),
                expert_seat=case["expert_seat"],
                board=dict(
                    resources=terrain,
                    numbers=numbers,
                    ports=case["ports_in_engine_order_after_rotation"],
                ),
                moves=moves,
                expected_expert_hand=case["expected_expert_hand_after_prefix"],
                review=dict(
                    reviewer="",
                    reviewed_at="",
                    notes="Imported pilot: re-confirm before export.",
                    **{key: False for key in CHECKS},
                ),
            )
        )
    return dict(schema=1, games=games)


def board_from_json(data):
    if not isinstance(data, dict):
        raise ValueError("Board must be an object")
    try:
        resources = tuple(Resource[r.upper()] for r in data["resources"])
        numbers = tuple(_integer(n, "number") for n in data["numbers"])
        ports = tuple(PortType[p.upper()] for p in data["ports"])
    except (KeyError, AttributeError, TypeError) as error:
        raise ValueError("Invalid board fields") from error
    if (
        len(resources) != 19
        or len(numbers) != 19
        or len(ports) != 9
        or Counter(resources) != Counter(RESOURCE_BAG)
        or Counter(n for n in numbers if n) != Counter(NUMBER_BAG)
        or Counter(ports) != Counter(PORT_BAG)
        or any((r == Resource.DESERT) != (n == 0) for r, n in zip(resources, numbers))
    ):
        raise ValueError("Invalid resource, token, desert or port bag")
    if any(
        numbers[i] in (6, 8) and numbers[j] in (6, 8)
        for i, neighbors in enumerate(GEOMETRY.tile_neighbors)
        for j in neighbors
    ):
        raise ValueError("Adjacent 6/6, 6/8 or 8/8 tokens")
    return Board(resources, numbers, resources.index(Resource.DESERT), ports)


def review_blocks(game):
    blocks = []
    review = game.get("review", {})
    if not isinstance(review, dict):
        raise ValueError("Review must be an object")
    if review.get("content_hash") != review_content_hash(game):
        blocks.append("Record review of the current validated content")
    for key in CHECKS:
        if review.get(key) is not True:
            blocks.append("Confirm " + key.replace("_", " "))
    if not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
        blocks.append("Name the reviewer")
    try:
        stamp = datetime.fromisoformat(review.get("reviewed_at", ""))
        if stamp.utcoffset() is None:
            raise ValueError("timezone required")
    except (TypeError, ValueError):
        blocks.append("Record a timezone-qualified review timestamp")
    source = game.get("source", {})
    evidence = source.get("evidence", [])
    if not isinstance(evidence, list) or not evidence:
        blocks.append("Record source evidence timestamps and scope")
    else:
        for item in evidence:
            if (
                not isinstance(item, dict)
                or type(item.get("seconds")) not in (int, float)
                or not np.isfinite(item["seconds"])
                or item["seconds"] < 0
                or not isinstance(item.get("scope"), str)
                or not item["scope"].strip()
            ):
                blocks.append("Invalid source evidence")
                break
    return blocks


def replay_game(game, *, examples=False):
    if game.get("scope") != "opening":
        raise ValueError(
            "Only opening prefixes supported; full-game chance/trade events need a separate adapter"
        )
    players = _integer(game.get("players"), "players")
    expert = _integer(game.get("expert_seat"), "expert seat")
    if players not in (3, 4) or not 0 <= expert < players:
        raise ValueError("Invalid players or expert seat")
    if game.get("split") not in SPLITS:
        raise ValueError("Choose train, development or test for the whole game")
    board = board_from_json(game.get("board"))
    moves = game.get("moves")
    if not isinstance(moves, list) or not 1 <= len(moves) <= players * 4:
        raise ValueError("Opening prefix needs 1 to 4*players actions")
    state = GameState(board, n_players=players, rng=Random(0))
    rng_before = state.rng.getstate()
    encoder = EconomicEncoder(board) if examples else None
    rows, trace = [], []
    blocks = review_blocks(game)
    for step, move in enumerate(moves):
        try:
            seat = _integer(move["seat"], "seat")
            location = _integer(move["location"], "location")
            if move.get("uncertain") is not False:
                blocks.append(f"Action {step + 1} is uncertain or unconfirmed")
            if state.current_player != seat:
                raise ValueError("wrong acting seat")
            expected = "settlement" if state.phase == Phase.SETUP_SETTLEMENT else "road"
            if move["kind"] != expected:
                raise ValueError("wrong action order/kind")
            bound = 54 if expected == "settlement" else 72
            if not 0 <= location < bound:
                raise ValueError("location outside geometry")
            action = (
                SettlementAction(location)
                if expected == "settlement"
                else RoadAction(location)
            )
            mask = action_mask(state)
            index = action_index(state, action)
            if not mask[index]:
                raise ValueError("illegal action")
            if examples and seat == expert and mask.sum() > 1:
                rows.append(
                    (encoder.encode(state), mask.copy(), index, int(state.phase), step)
                )
            # Observe before labeling, then validate the next reconstructed state.
            apply_action_inplace(state, action)
            assert_invariants(state)
            trace.append(
                dict(
                    step=step + 1,
                    seat=seat,
                    kind=expected,
                    location=location,
                    expert=seat == expert,
                    phase_after=state.phase.name,
                    vertices=state.vertex_owner.tolist(),
                    roads=state.edge_owner.tolist(),
                )
            )
        except (ValueError, TypeError, KeyError, AssertionError) as error:
            raise ValueError(f"Action {step + 1}: {error}") from error
    if state.rng.getstate() != rng_before:
        raise ValueError("Opening unexpectedly consumed chance RNG")
    if not any(t["expert"] for t in trace):
        blocks.append("Prefix does not yet include an expert decision")
    expected_hand = game.get("expected_expert_hand")
    if expected_hand is not None:
        if (
            not isinstance(expected_hand, list)
            or len(expected_hand) != 5
            or any(type(n) is not int for n in expected_hand)
            or expected_hand != state.hands[expert].tolist()
        ):
            raise ValueError("Visible starting hand disagrees with reconstruction")
    return dict(
        status="eligible" if not blocks else "needs_review",
        blocks=blocks,
        actions=len(trace),
        expert_actions=sum(t["expert"] for t in trace),
        expert_hand=state.hands[expert].tolist(),
        trace=trace,
    ), rows


def validate_collection(collection, *, examples=False):
    if (
        not isinstance(collection, dict)
        or type(collection.get("schema")) is not int
        or collection["schema"] != 1
        or not isinstance(collection.get("games"), list)
        or not 1 <= len(collection["games"]) <= MAX_GAMES
    ):
        raise ValueError("Use schema 1 with 1–128 games")
    reports, rows = [], []
    ids, sources, reconstructions = set(), {}, {}
    for game in collection["games"]:
        report = dict(
            id=game.get("id") if isinstance(game, dict) else None, status="invalid"
        )
        try:
            if not isinstance(game, dict):
                raise ValueError("Game must be an object")
            identity = game.get("id")
            if (
                not isinstance(identity, str)
                or not identity.strip()
                or len(identity) > 160
                or identity in ids
            ):
                raise ValueError("Game IDs must be unique nonempty strings")
            ids.add(identity)
            key = source_key(game.get("source", {}).get("url"))
            if key in sources and sources[key] != game.get("split"):
                raise ValueError("Source game/video appears in multiple splits")
            sources[key] = game.get("split")
            fingerprint = digest(
                dict(
                    board=game.get("board"),
                    moves=[
                        {k: m.get(k) for k in ("seat", "kind", "location")}
                        for m in game.get("moves", [])
                    ],
                )
            )
            if fingerprint in reconstructions:
                raise ValueError(
                    "Duplicate reconstructed prefix: " + reconstructions[fingerprint]
                )
            reconstructions[fingerprint] = identity
            result, local = replay_game(game, examples=examples)
            report.update(
                result,
                content_hash=review_content_hash(game),
                split=game["split"],
                source_key=key,
                annotation_hash=digest(game),
                reconstruction_hash=fingerprint,
            )
            if result["status"] == "eligible":
                rows.extend((game["split"], identity, key, row) for row in local)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            report["error"] = str(error)
        reports.append(report)
    # Collection conflicts invalidate export of the entire package.
    return dict(
        schema=1,
        annotation_hash=digest(collection),
        games=reports,
        counts=dict(Counter(r["status"] for r in reports)),
        exportable=all(r["status"] == "eligible" for r in reports),
    ), rows


def export_collection(collection, output):
    report, rows = validate_collection(collection, examples=True)
    if not report["exportable"] or not rows:
        raise ValueError(
            "All games must be reviewed/valid and contain expert labels before export"
        )
    from learning.imitation import Demonstrations
    from rl.collector import Discards

    output = Path(output)
    # Never overwrite annotation files or an earlier dataset.
    output.mkdir(parents=True, exist_ok=False)
    provenance = []
    for split in SPLITS:
        selected = [entry for entry in rows if entry[0] == split]
        if not selected:
            continue
        arrays = [
            np.ascontiguousarray([entry[3][i] for entry in selected], dtype=dtype)
            for i, dtype in enumerate((np.float32, np.bool_, np.int16, np.int8))
        ]
        for array in arrays:
            array.flags.writeable = False
        empty = Discards(
            np.empty(0, np.int32),
            np.empty((0, 5), np.int8),
            np.empty((0, 5), np.int8),
            np.empty((0, 5), np.float32),
        )
        data = Demonstrations(*arrays, empty, "human-opening-review-v1", 4)
        data.validate()
        path = output / f"{split}.npz"
        data.save(path)
        provenance.append(
            dict(
                split=split,
                rows=len(data),
                sha256=sha256(path.read_bytes()).hexdigest(),
                labels=[
                    dict(game=e[1], source_key=e[2], action_step=e[3][4] + 1)
                    for e in selected
                ],
            )
        )
    receipt = dict(
        report=report,
        datasets=provenance,
        observation_dimension=ECONOMIC_OBS_DIM,
        labels="human choices, not optimality proofs",
        training_started=False,
    )
    (output / "annotations.json").write_text(json.dumps(collection, indent=2) + "\n")
    (output / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--import-pilot", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New output directory; never overwritten",
    )
    parser.add_argument(
        "--export", action="store_true", help="Export only fully reviewed labels"
    )
    args = parser.parse_args()
    data = load_json(args.input)
    if args.import_pilot:
        data = import_pilot(data)
    if args.export:
        export_collection(data, args.output)
    else:
        report, _ = validate_collection(data)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "annotations.json").write_text(json.dumps(data, indent=2) + "\n")
        (args.output / "validation.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
