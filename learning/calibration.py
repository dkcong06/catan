"""Optional actor-isolated Monte Carlo critic calibration for model schema 5."""

from copy import deepcopy

import numpy as np
import torch

from rl.encoding import OBS_DIM


def terminal_rows(batch):
    """Completed-game learner returns; caps carry no invented outcome label.

    Equal total weight per completed episode prevents long games from dominating
    the fit. The supplied collection must already contain learner-seat rows only.
    """
    episodes = batch.episodes
    keep = np.asarray([episodes[int(j)].terminated for j in batch.episode_indices])
    ids = batch.episode_indices[keep]
    if not len(ids):
        raise ValueError("calibration requires completed episodes")
    targets = np.asarray(
        [
            float(episodes[int(j)].winner == int(p))
            for j, p in zip(ids, batch.players[keep], strict=True)
        ],
        np.float32,
    )
    counts = np.bincount(ids, minlength=len(episodes))
    weights = (1.0 / counts[ids]).astype(np.float32)
    return batch.observations[keep], targets, weights


def validate_rows(observations, targets, weights):
    n = len(observations)
    if (
        observations.dtype != np.float32
        or observations.ndim != 2
        or observations.shape[1] != OBS_DIM
        or n == 0
        or targets.dtype != np.float32
        or targets.shape != (n,)
        or weights.dtype != np.float32
        or weights.shape != (n,)
        or not np.isfinite(observations).all()
        or not np.isfinite(targets).all()
        or not np.isfinite(weights).all()
        or not np.isin(targets, (0, 1)).all()
        or np.any(weights <= 0)
    ):
        raise ValueError(
            "finite observations, binary completed outcomes and positive weights required"
        )


def _model5(model):
    if model.schema[0] != 5:
        raise ValueError("independent model5 critic required")


def scores(model, observations, targets, weights, *, constant=None):
    _model5(model)
    validate_rows(observations, targets, weights)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(targets), 256):
            predictions.append(
                model.value_forward(torch.from_numpy(observations[start : start + 256]))
                .cpu()
                .numpy()
            )
    values = np.concatenate(predictions)
    result = dict(
        rows=len(targets),
        episode_mass=float(weights.sum()),
        mse=float(np.average((values - targets) ** 2, weights=weights)),
        mean_value=float(np.average(values, weights=weights)),
        empirical_return=float(np.average(targets, weights=weights)),
        outside_unit_interval=float(
            np.average((values < 0) | (values > 1), weights=weights)
        ),
    )
    if constant is not None:
        result["constant_mse"] = float(
            np.average((constant - targets) ** 2, weights=weights)
        )
    return result


def ridge_calibrate(model, observations, targets, weights, *, penalty=1e-3):
    """A deterministic, regularized frozen-feature baseline, actor unchanged."""
    _model5(model)
    validate_rows(observations, targets, weights)
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("positive finite ridge penalty required")
    result = deepcopy(model)
    features = []
    with torch.no_grad():
        for start in range(0, len(targets), 256):
            x = torch.from_numpy(observations[start : start + 256])
            hidden = (
                model.critic(x, model._relations())[0]
                if model.graph
                else model.critic(x)
            )
            features.append(hidden.cpu().numpy())
    design = np.column_stack(
        (np.concatenate(features).astype(np.float64), np.ones(len(targets)))
    )
    normalized = weights.astype(np.float64) / weights.sum(dtype=np.float64)
    regularizer = np.eye(design.shape[1]) * penalty
    regularizer[-1, -1] = 0
    coefficients = np.linalg.solve(
        design.T @ (design * normalized[:, None]) + regularizer,
        design.T @ (targets * normalized),
    ).astype(np.float32)
    with torch.no_grad():
        result.value_head.weight.copy_(torch.from_numpy(coefficients[:-1][None]))
        result.value_head.bias.copy_(torch.from_numpy(coefficients[-1:]))
    return result


class CriticCalibrator:
    """Fixed recipe; independent critic tower/head only, local shuffle state."""

    def __init__(self, model, *, seed=0, learning_rate=1e-4, batch_size=256):
        _model5(model)
        if (
            type(seed) is not int
            or seed < 0
            or type(batch_size) is not int
            or not 1 <= batch_size <= 4096
            or not np.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("invalid calibration recipe")
        self.model = model
        self.parameters = list(model.critic.parameters()) + list(
            model.value_head.parameters()
        )
        self.optimizer = torch.optim.Adam(
            self.parameters, lr=learning_rate, eps=1e-5, fused=True
        )
        self.generator = torch.Generator().manual_seed(seed)
        self.seed, self.batch_size, self.learning_rate = seed, batch_size, learning_rate
        self.steps, self.passes = 0, 0

    def fit(self, observations, targets, weights):
        validate_rows(observations, targets, weights)
        x, y = torch.from_numpy(observations), torch.from_numpy(targets)
        w = torch.from_numpy(weights / weights.mean())
        order = torch.randperm(len(y), generator=self.generator)
        total = 0.0
        for start in range(0, len(order), self.batch_size):
            rows = order[start : start + self.batch_size]
            self.optimizer.zero_grad(set_to_none=True)
            error = self.model.value_forward(x[rows]) - y[rows]
            loss = (error.square() * w[rows]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite calibration loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.parameters, 0.5, error_if_nonfinite=True
            )
            self.optimizer.step()
            total += float(loss.detach()) * len(rows)
            self.steps += 1
        self.optimizer.zero_grad(set_to_none=True)
        self.passes += 1
        self.model.eval()
        return total / len(y)

    def state_dict(self):
        return dict(
            schema=1,
            model=self.model.state_dict(),
            optimizer=self.optimizer.state_dict(),
            shuffle=self.generator.get_state(),
            seed=self.seed,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            steps=self.steps,
            passes=self.passes,
        )

    def load_state_dict(self, state):
        if any(
            state[key] != value
            for key, value in (
                ("schema", 1),
                ("seed", self.seed),
                ("batch_size", self.batch_size),
                ("learning_rate", self.learning_rate),
            )
        ):
            raise ValueError("calibration recipe changed")
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.generator.set_state(state["shuffle"])
        self.steps, self.passes = state["steps"], state["passes"]
