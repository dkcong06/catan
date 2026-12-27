"""Finite fixed-architecture teaching comparison, complete-turn gates, no PPO.

All large searches, dataset construction and debug grading are offline. The
normal engine, collector, observation and inference interfaces stay unchanged.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from catan.state import Phase
from learning.evaluation import evaluate_neural
from learning.policy import NeuralPolicy
from learning.ppo import PPOUpdater
from learning.spatial import SpatialActorCritic
from learning.tactics import LessonTrainer, TacticalLessons, lesson_logs
from learning.training import _atomic_json
from rl.env import CatanEnv
from scripts.build_goal_curriculum import digest, roots
from scripts.turn_curriculum import play_turn

ARMS = (
    ("graph_legacy", "graph_heads", "legacy", None),
    ("graph_connected", "graph_heads", "connected", None),
    ("graph_broader", "graph_heads", "broader", None),
    ("graph_main", "graph_heads", "broader", 0.6),
    ("dense_legacy", "dense_heads", "legacy", None),
    ("dense_main", "dense_heads", "broader", 0.6),
)
PRIMARY = (
    ("graph_legacy", "graph_connected"),
    ("graph_connected", "graph_broader"),
    ("graph_broader", "graph_main"),
)
WIDTHS = {"graph_heads": 301, "dense_heads": 129}


def check_stop(root, protocol):
    if (root / "pause.request").exists():
        raise RuntimeError("Human pause requested; committed state retained.")
    if datetime.now(timezone.utc) >= datetime.fromisoformat(protocol["stop_utc"]):
        raise RuntimeError("Authorized deadline reached; do not extend.")


def ordinary_scores(model, lessons):
    result = {}
    data = lessons.demonstrations
    with torch.no_grad():
        for phase in np.unique(data.phases):
            rows = np.flatnonzero(data.phases == phase)
            total = 0.0
            for start in range(0, len(rows), 128):
                local = rows[start : start + 128]
                total -= float(lesson_logs(model, lessons, local).sum())
            result[Phase(int(phase)).name] = dict(
                rows=len(rows), mean_joint_nll=total / len(rows)
            )
    return result


def turn_scores(model, seed, boards, *, trials=4):
    stochastic = NeuralPolicy(model, compute_values=False)
    deterministic = NeuralPolicy(model, deterministic=True, compute_values=False)
    records = []
    torch_rng = torch.get_rng_state().clone()
    for state, info in roots(seed, boards):
        for trial in range(trials + 1):
            row = play_turn(
                state,
                deterministic if trial == 0 else stochastic,
                seed=f"goal-turn-v2:{info['seed']}:{info['stratum']}:{trial}",
            )
            records.append(
                dict(
                    seed=info["seed"],
                    players=info["players"],
                    seat=info["seat"],
                    stratum=info["stratum"],
                    trial=trial,
                    deterministic=trial == 0,
                    **row,
                )
            )
    assert torch.equal(torch_rng, torch.get_rng_state())
    grouped = {}
    for stratum in sorted({r["stratum"] for r in records}):
        local = [r for r in records if r["stratum"] == stratum]
        argmax = [r for r in local if r["deterministic"]]
        sampled = [r for r in local if not r["deterministic"]]
        grouped[stratum] = dict(
            argmax_wins=sum(r["outcome"] == "win" for r in argmax),
            argmax_trials=len(argmax),
            stochastic_wins=sum(r["outcome"] == "win" for r in sampled),
            stochastic_trials=len(sampled),
        )
    return dict(
        records=records,
        strata=grouped,
        outcomes={
            kind: sum(r["outcome"] == kind for r in records)
            for kind in ("win", "turn_ended", "action_cap", "other_win")
        },
        mean_actions_to_win=float(
            np.mean([len(r["actions"]) for r in records if r["outcome"] == "win"])
        )
        if any(r["outcome"] == "win" for r in records)
        else None,
    )


def development_gate(turns, ordinary, baseline):
    goal = all(
        row["argmax_wins"] / row["argmax_trials"] >= 0.9
        and row["stochastic_wins"] / row["stochastic_trials"] >= 0.85
        for row in turns["strata"].values()
    )
    preservation = all(
        row["mean_joint_nll"] <= baseline[phase]["mean_joint_nll"] * 1.2 + 0.05
        for phase, row in ordinary.items()
    )
    discard = ordinary.get("DISCARD")
    discard_pass = (
        discard is not None
        and discard["mean_joint_nll"] <= baseline["DISCARD"]["mean_joint_nll"] + 0.1
    )
    return dict(
        goal=goal,
        ordinary=preservation,
        discard=discard_pass,
        passed=goal and preservation and discard_pass,
    )


def tensor_hash(model, *, critic_only=False):
    digest_ = sha256()
    for name, tensor in model.state_dict().items():
        if not critic_only or name.startswith(("critic.", "value_head.")):
            digest_.update(name.encode())
            digest_.update(tensor.cpu().contiguous().numpy().tobytes())
    return digest_.hexdigest()


def teacher_save(trainer, path, passes, identity):
    payload = dict(
        model=trainer.model.state_dict(),
        optimizer=trainer.optimizer.state_dict(),
        generator=trainer.generator.get_state(),
        steps=trainer.steps,
        passes=passes,
        architecture=trainer.model.architecture,
        width=trainer.model.hidden_size,
        seed=trainer.model.seed,
        config=asdict(trainer.config),
        ordinary_main_share=trainer.ordinary_main_share,
        identity=identity,
    )
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def restore(trainer, path, identity):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    assert (
        saved["identity"] == identity
        and saved["architecture"] == trainer.model.architecture
    )
    assert (
        saved["seed"] == trainer.model.seed
        and saved["width"] == trainer.model.hidden_size
    )
    assert (
        saved["config"] == asdict(trainer.config)
        and saved["ordinary_main_share"] == trainer.ordinary_main_share
    )
    trainer.model.load_state_dict(saved["model"], strict=True)
    trainer.optimizer.load_state_dict(saved["optimizer"])
    trainer.generator.set_state(saved["generator"])
    trainer.steps = saved["steps"]
    return saved["passes"]


def verify(root):
    protocol = json.loads((root / "protocol.json").read_text())
    for path, expected in protocol["sources"].items():
        assert digest(Path("/app") / path) == expected, path
    assert digest(root / "data/manifest.json") == protocol["data_manifest_sha256"]
    for path, expected in json.loads((root / "data/manifest.json").read_text()).items():
        assert digest(root / "data" / path) == expected, path
    assert (
        digest(root / "additional-data-manifest.json")
        == protocol["ordinary_manifest_sha256"]
    )
    for path, expected in json.loads(
        (root / "additional-data-manifest.json").read_text()
    ).items():
        assert digest(root / path) == expected, path
    assert digest("/original.pt") == protocol["original_sha256"]
    return protocol


def profile(root):
    report = {}
    data = TacticalLessons.load(root / "data/broader")
    for architecture in WIDTHS:
        model = SpatialActorCritic(
            WIDTHS[architecture], seed=4246000999, architecture=architecture
        )
        trainer = LessonTrainer(model, seed=4246100999)
        trainer.fit(data)
        timings = []
        for _ in range(3):
            start = perf_counter()
            trainer.fit(data)
            timings.append(perf_counter() - start)
        report[architecture] = dict(
            pass_seconds=float(np.median(timings)),
            parameters=sum(p.numel() for p in model.parameters()),
            optimizer_steps_per_pass=trainer.steps // 4,
        )
    _atomic_json(root / "profile.json", report)
    return report


def run(root):
    protocol = verify(root)
    results = []
    ordinary = TacticalLessons.load(root / "ordinary-development")
    for replicate in range(3):
        for name, architecture, dataset, share in ARMS:
            check_stop(root, protocol)
            directory = root / "run" / f"r{replicate}-{name}"
            directory.mkdir(parents=True, exist_ok=True)
            result_path = directory / "teaching.json"
            if result_path.exists():
                results.append(json.loads(result_path.read_text()))
                continue
            data = TacticalLessons.load(root / "data" / dataset)
            model = SpatialActorCritic(
                WIDTHS[architecture],
                seed=4246000000 + replicate,
                architecture=architecture,
            )
            initial_critic = tensor_hash(model, critic_only=True)
            trainer = LessonTrainer(
                model, seed=4246100000 + replicate, ordinary_main_share=share
            )
            identity = dict(
                protocol_sha256=digest(root / "protocol.json"),
                dataset=dataset,
                replicate=replicate,
                name=name,
            )
            cursor = directory / "cursor.pt"
            completed = restore(trainer, cursor, identity) if cursor.exists() else 0
            if not completed:
                teacher_save(trainer, directory / "p0000.pt", 0, identity)
            start = perf_counter()
            curves = (
                json.loads((directory / "curves.json").read_text())
                if (directory / "curves.json").exists()
                else []
            )
            for passes in range(completed + 1, protocol["passes"] + 1):
                check_stop(root, protocol)
                trainer.fit(data)
                teacher_save(trainer, cursor, passes, identity)
                _atomic_json(
                    root / "run/state.json",
                    dict(
                        status="teaching",
                        replicate=replicate,
                        name=name,
                        passes=passes,
                        steps=trainer.steps,
                    ),
                )
                if passes in (1, 2, 32, 64, protocol["passes"]):
                    teacher_save(
                        trainer, directory / f"p{passes:04d}.pt", passes, identity
                    )
                if passes in (32, 64, protocol["passes"]):
                    curve = dict(
                        passes=passes, ordinary=ordinary_scores(model, ordinary)
                    )
                    curves = [x for x in curves if x["passes"] != passes] + [curve]
                    _atomic_json(directory / "curves.json", curves)
            assert initial_critic == tensor_hash(model, critic_only=True)
            # Standard checkpoint reader retained; actual teaching Adam/counters
            # stay in cursor/milestones, never masquerade as PPO updates.
            PPOUpdater(model).save(directory / "final.pt")
            _atomic_json(
                root / "run/state.json",
                dict(status="development", replicate=replicate, name=name),
            )
            turns = turn_scores(model, protocol["development_seed"], 7)
            natural = ordinary_scores(model, ordinary)
            if name.endswith("legacy"):
                baseline = natural
            else:
                control = (
                    "graph_legacy" if architecture == "graph_heads" else "dense_legacy"
                )
                baseline = json.loads(
                    (
                        root / "run" / f"r{replicate}-{control}" / "teaching.json"
                    ).read_text()
                )["ordinary"]
            result = dict(
                name=name,
                replicate=replicate,
                architecture=architecture,
                width=model.hidden_size,
                model_schema=model.schema,
                checkpoint_sha256=digest(directory / "final.pt"),
                model_hash=tensor_hash(model),
                critic_hash=initial_critic,
                passes=protocol["passes"],
                steps=trainer.steps,
                config=asdict(trainer.config),
                ordinary_main_share=share,
                teacher_identity=identity,
                elapsed_segment_seconds=perf_counter() - start,
                ordinary=natural,
                development=turns,
                gate=development_gate(turns, natural, baseline),
            )
            _atomic_json(result_path, result)
            results.append(result)
    # Every fit/gate committed before any final exam or strength result is read.
    _atomic_json(root / "run/development.json", results)
    final = []
    for result in results:
        check_stop(root, protocol)
        name, replicate = result["name"], result["replicate"]
        directory = root / "run" / f"r{replicate}-{name}"
        updater = PPOUpdater.load(directory / "final.pt")
        assert tensor_hash(updater.model) == result["model_hash"]
        path = directory / "final-results.json"
        if path.exists():
            final.append(json.loads(path.read_text()))
            continue
        _atomic_json(
            root / "run/state.json",
            dict(status="final_evaluation", replicate=replicate, name=name),
        )
        turns = turn_scores(updater.model, protocol["examination_seed"], 14)
        _atomic_json(directory / "final-turns.json", turns)
        final_ordinary = ordinary_scores(
            updater.model, TacticalLessons.load(root / "ordinary-examination")
        )
        _atomic_json(directory / "final-ordinary.json", final_ordinary)
        evaluation = evaluate_neural(
            NeuralPolicy(updater.model, compute_values=False),
            range(
                protocol["game_seed"], protocol["game_seed"] + protocol["game_boards"]
            ),
            env_factory=CatanEnv,
            progress_path=directory / "evaluation-progress.json",
            progress_identity=result["checkpoint_sha256"],
            should_pause=lambda: (
                (root / "pause.request").exists()
                or datetime.now(timezone.utc)
                >= datetime.fromisoformat(protocol["stop_utc"])
            ),
        )
        _atomic_json(directory / "evaluation.json", evaluation)
        row = dict(
            name=name,
            replicate=replicate,
            checkpoint_sha256=result["checkpoint_sha256"],
            turn_outcomes=turns["outcomes"],
            ordinary=final_ordinary,
            game_summary=evaluation["summary"],
        )
        _atomic_json(path, row)
        final.append(row)
    _atomic_json(
        root / "run/comparison.json",
        dict(
            complete=True,
            results=results,
            final=final,
            ppo_updates=0,
            eligible=[
                name
                for name, *_ in ARMS
                if all(r["gate"]["passed"] for r in results if r["name"] == name)
            ],
            promotion=False,
        ),
    )
    _atomic_json(
        root / "run/state.json",
        dict(status="complete", cases=len(results), final_cases=len(final)),
    )


def smoke(root):
    """Independent small recipe: exact interrupted Adam/shuffle continuation."""
    data = TacticalLessons.load(root / "smoke-data/broader")
    model = SpatialActorCritic(32, seed=4246999000, architecture="dense_heads")
    first = LessonTrainer(model, seed=4246999001, ordinary_main_share=0.6)
    first.fit(data)
    path = root / "smoke-cursor.pt"
    teacher_save(first, path, 1, {"smoke": True})
    other = LessonTrainer(
        SpatialActorCritic(32, seed=4246999000, architecture="dense_heads"),
        seed=4246999001,
        ordinary_main_share=0.6,
    )
    assert restore(other, path, {"smoke": True}) == 1
    first.fit(data)
    other.fit(data)
    assert tensor_hash(first.model) == tensor_hash(other.model)
    assert torch.equal(first.generator.get_state(), other.generator.get_state())
    for a, b in zip(
        first.optimizer.state_dict()["state"].values(),
        other.optimizer.state_dict()["state"].values(),
        strict=True,
    ):
        for key in a:
            assert torch.equal(a[key], b[key])
    _atomic_json(
        root / "smoke.json",
        dict(passed=True, exact_model_adam_shuffle_resume=True, steps=first.steps),
    )
    return dict(passed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--mode", choices=("profile", "smoke", "run"), required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with (args.root / "writer.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(
            json.dumps(
                {"profile": profile, "smoke": smoke, "run": run}[args.mode](args.root)
            )
        )


if __name__ == "__main__":
    main()
