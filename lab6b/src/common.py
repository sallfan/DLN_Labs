from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

DATA_X = np.array(
    [0.03, 0.19, 0.34, 0.46, 0.78, 0.81, 1.08, 1.18, 1.39, 1.60, 1.65, 1.90],
    dtype=np.float64,
)
DATA_Y = np.array(
    [0.67, 0.85, 1.05, 1.00, 1.40, 1.50, 1.30, 1.54, 1.55, 1.68, 1.73, 1.60],
    dtype=np.float64,
)
MODEL_NAMES = ("linear", "quadratic", "relu_mlp")
MODEL_LABELS = {
    "linear": "Линейная",
    "quadratic": "Квадратичная",
    "relu_mlp": "ReLU-перцептрон",
}
PARAMETER_NAMES = {
    "linear": ("w1", "b1"),
    "quadratic": ("w1", "w2", "b1"),
    "relu_mlp": ("w11", "b11", "w12", "b12", "w21", "w22", "b21"),
}
WEIGHT_MASK = {
    "linear": np.array([True, False], dtype=bool),
    "quadratic": np.array([True, True, False], dtype=bool),
    "relu_mlp": np.array([True, False, True, False, True, True, False], dtype=bool),
}
BIAS_MASK = {
    "linear": np.array([False, True], dtype=bool),
    "quadratic": np.array([False, False, True], dtype=bool),
    "relu_mlp": np.array([False, True, False, True, False, False, True], dtype=bool),
}


class TrainingResult(NamedTuple):
    parameters: npt.NDArray[np.float64]
    data_loss_sum: npt.NDArray[np.float64]
    objective: npt.NDArray[np.float64]
    updates: int
    epochs: int


class Metrics(NamedTuple):
    sse: float
    mse: float
    rmse: float
    r_squared: float
    objective: float
    penalty: float


def predict_batch(
    parameters: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    model: str,
) -> npt.NDArray[np.float64]:
    parameters = np.atleast_2d(parameters)
    x_row = x[np.newaxis, :]
    if model == "linear":
        return parameters[:, 0, np.newaxis] * x_row + parameters[:, 1, np.newaxis]
    if model == "quadratic":
        return (
            parameters[:, 0, np.newaxis] * x_row * x_row
            + parameters[:, 1, np.newaxis] * x_row
            + parameters[:, 2, np.newaxis]
        )
    if model == "relu_mlp":
        hidden_first = np.maximum(
            parameters[:, 0, np.newaxis] * x_row + parameters[:, 1, np.newaxis],
            0.0,
        )
        hidden_second = np.maximum(
            parameters[:, 2, np.newaxis] * x_row + parameters[:, 3, np.newaxis],
            0.0,
        )
        return (
            parameters[:, 4, np.newaxis] * hidden_first
            + parameters[:, 5, np.newaxis] * hidden_second
            + parameters[:, 6, np.newaxis]
        )
    raise ValueError(f"Unknown model: {model}")


def predict(
    parameters: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    model: str,
) -> npt.NDArray[np.float64]:
    return predict_batch(parameters[np.newaxis, :], x, model)[0]


def initial_parameters(model: str, seed: int = 42) -> npt.NDArray[np.float64]:
    if model == "linear":
        return np.zeros(2, dtype=np.float64)
    if model == "quadratic":
        return np.zeros(3, dtype=np.float64)
    if model == "relu_mlp":
        generator = np.random.default_rng(seed)
        weights_first = generator.normal(0.0, 1.0, size=2)
        biases_first = generator.uniform(-1.0, 1.0, size=2)
        weights_second = generator.normal(0.0, 0.5, size=2)
        bias_second = float(DATA_Y.mean())
        return np.array(
            [
                weights_first[0],
                biases_first[0],
                weights_first[1],
                biases_first[1],
                weights_second[0],
                weights_second[1],
                bias_second,
            ],
            dtype=np.float64,
        )
    raise ValueError(f"Unknown model: {model}")


def penalty_batch(
    parameters: npt.NDArray[np.float64],
    model: str,
    l2: float,
) -> npt.NDArray[np.float64]:
    parameters = np.atleast_2d(parameters)
    mask = WEIGHT_MASK[model]
    return l2 * np.sum((parameters[:, mask]) ** 2, axis=1)


def loss_sum_batch(
    parameters: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    model: str,
) -> npt.NDArray[np.float64]:
    predicted = predict_batch(parameters, x, model)
    residuals = y[np.newaxis, :] - predicted
    return np.sum(residuals * residuals, axis=1)


def loss_sum(
    parameters: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    model: str,
) -> float:
    return float(loss_sum_batch(parameters[np.newaxis, :], x, y, model)[0])


def objective_batch(
    parameters: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    model: str,
    l2: float = 0.0,
) -> npt.NDArray[np.float64]:
    return loss_sum_batch(parameters, x, y, model) / len(y) + penalty_batch(
        parameters,
        model,
        l2,
    )


def objective(
    parameters: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    model: str,
    l2: float = 0.0,
) -> float:
    return float(
        objective_batch(parameters[np.newaxis, :], x, y, model, l2)[0]
    )


def numerical_gradient(
    parameters: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    model: str,
    l2: float = 0.0,
    step: float = 1e-5,
) -> npt.NDArray[np.float64]:
    dimension = len(parameters)
    identity = np.eye(dimension, dtype=np.float64) * step
    shifted_plus = parameters[np.newaxis, :] + identity
    shifted_minus = parameters[np.newaxis, :] - identity
    plus = objective_batch(shifted_plus, x, y, model, l2)
    minus = objective_batch(shifted_minus, x, y, model, l2)
    return (plus - minus) / (2.0 * step)


def gradient_norm(parameters: npt.NDArray[np.float64]) -> float:
    return float(np.max(np.abs(parameters)))


def regression_metrics(
    parameters: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    model: str,
    l2: float = 0.0,
) -> Metrics:
    predicted = predict(parameters, x, model)
    residuals = y - predicted
    sse = float(residuals @ residuals)
    mse = sse / len(y)
    rmse = float(np.sqrt(mse))
    total = float(((y - y.mean()) ** 2).sum())
    r_squared = 1.0 - sse / total
    penalty = float(penalty_batch(parameters[np.newaxis, :], model, l2)[0])
    return Metrics(
        sse=sse,
        mse=mse,
        rmse=rmse,
        r_squared=r_squared,
        objective=mse + penalty,
        penalty=penalty,
    )


def train_full_batch(
    model: str,
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    learning_rate: float,
    iterations: int,
    seed: int = 42,
    l2: float = 0.0,
    tolerance: float = 0.0,
) -> TrainingResult:
    parameters = initial_parameters(model, seed=seed)
    data_losses: list[float] = []
    objectives: list[float] = []
    updates = 0
    for _ in range(iterations):
        data_losses.append(loss_sum(parameters, x, y, model))
        objectives.append(objective(parameters, x, y, model, l2))
        gradient = numerical_gradient(parameters, x, y, model, l2)
        updates += 1
        if tolerance > 0.0 and gradient_norm(gradient) <= tolerance:
            break
        parameters = parameters - learning_rate * gradient
    data_losses.append(loss_sum(parameters, x, y, model))
    objectives.append(objective(parameters, x, y, model, l2))
    return TrainingResult(
        parameters=parameters,
        data_loss_sum=np.array(data_losses, dtype=np.float64),
        objective=np.array(objectives, dtype=np.float64),
        updates=updates,
        epochs=updates,
    )


def train_minibatch(
    model: str,
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    *,
    optimizer: str,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    seed: int = 42,
    l2: float = 0.0,
    momentum: float = 0.9,
    beta1: float = 0.9,
    beta2: float = 0.999,
    epsilon: float = 1e-8,
) -> TrainingResult:
    parameters = initial_parameters(model, seed=seed)
    generator = np.random.default_rng(seed)
    data_losses: list[float] = []
    objectives: list[float] = []
    updates = 0
    velocity = np.zeros_like(parameters)
    first_moment = np.zeros_like(parameters)
    second_moment = np.zeros_like(parameters)
    observations = len(y)

    for _ in range(epochs):
        permutation = generator.permutation(observations)
        for start in range(0, observations, batch_size):
            batch_indices = permutation[start : start + batch_size]
            x_batch = x[batch_indices]
            y_batch = y[batch_indices]
            if optimizer == "nesterov":
                lookahead = parameters + momentum * velocity
                gradient = numerical_gradient(
                    lookahead,
                    x_batch,
                    y_batch,
                    model,
                    l2,
                )
                velocity = momentum * velocity - learning_rate * gradient
                parameters = parameters + velocity
            else:
                gradient = numerical_gradient(
                    parameters,
                    x_batch,
                    y_batch,
                    model,
                    l2,
                )
                if optimizer == "sgd":
                    parameters = parameters - learning_rate * gradient
                elif optimizer == "adam":
                    updates_for_bias = updates + 1
                    first_moment = (
                        beta1 * first_moment + (1.0 - beta1) * gradient
                    )
                    second_moment = (
                        beta2 * second_moment + (1.0 - beta2) * gradient * gradient
                    )
                    corrected_first = first_moment / (
                        1.0 - beta1**updates_for_bias
                    )
                    corrected_second = second_moment / (
                        1.0 - beta2**updates_for_bias
                    )
                    parameters = parameters - learning_rate * corrected_first / (
                        np.sqrt(corrected_second) + epsilon
                    )
                else:
                    raise ValueError(f"Unknown optimizer: {optimizer}")
            updates += 1
        data_losses.append(loss_sum(parameters, x, y, model))
        objectives.append(objective(parameters, x, y, model, l2))

    return TrainingResult(
        parameters=parameters,
        data_loss_sum=np.array(data_losses, dtype=np.float64),
        objective=np.array(objectives, dtype=np.float64),
        updates=updates,
        epochs=epochs,
    )


def weight_norm(
    parameters: npt.NDArray[np.float64],
    model: str,
) -> float:
    weights = parameters[WEIGHT_MASK[model]]
    return float(np.sqrt(weights @ weights))


def save_table_csv(
    path: str | Path,
    headers: Sequence[str],
    rows: Sequence[Sequence[str | int | float]],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(headers)
        for row in rows:
            writer.writerow(row)


def format_number(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def format_parameters(
    parameters: npt.NDArray[np.float64],
    model: str,
    digits: int = 6,
) -> str:
    names = PARAMETER_NAMES[model]
    return "; ".join(
        f"{name}={value:.{digits}f}"
        for name, value in zip(names, parameters)
    )
