from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import numpy.typing as npt


class NetworkParameters(NamedTuple):
    w1: npt.NDArray[np.float64]
    b1: npt.NDArray[np.float64]
    w2: npt.NDArray[np.float64]
    b2: float


class TrainingHistory(NamedTuple):
    losses: npt.NDArray[np.float64]
    gradient_norms: npt.NDArray[np.float64]
    learning_rates: npt.NDArray[np.float64]


class TrainingResult(NamedTuple):
    parameters: NetworkParameters
    history: TrainingHistory
    iterations: int
    converged: bool
    loss: float
    gradient_norm: float


class RegressionMetrics(NamedTuple):
    mse: float
    rmse: float
    mae: float
    r_squared: float
    adjusted_r_squared: float


def standardize_features(
    x: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    standardized = (x - mean) / scale
    return standardized, mean, scale


def parameter_count(features: int, hidden_size: int) -> int:
    return features * hidden_size + hidden_size + hidden_size + 1


def initialize_parameters(
    features: int,
    hidden_size: int,
    seed: int = 42,
) -> NetworkParameters:
    generator = np.random.default_rng(seed)
    w1 = generator.normal(
        0.0,
        math.sqrt(2.0 / features),
        size=(features, hidden_size),
    )
    b1 = np.zeros(hidden_size, dtype=np.float64)
    w2 = generator.normal(
        0.0,
        math.sqrt(1.0 / hidden_size),
        size=hidden_size,
    )
    b2 = 0.0
    return NetworkParameters(w1=w1, b1=b1, w2=w2, b2=b2)


def forward(
    x: npt.NDArray[np.float64],
    parameters: NetworkParameters,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    hidden_pre_activation = x @ parameters.w1 + parameters.b1
    hidden_activation = np.maximum(hidden_pre_activation, 0.0)
    predicted = hidden_activation @ parameters.w2 + parameters.b2
    return predicted, hidden_pre_activation, hidden_activation


def predict(
    x: npt.NDArray[np.float64],
    parameters: NetworkParameters,
) -> npt.NDArray[np.float64]:
    predicted, _, _ = forward(x, parameters)
    return predicted


def gradients(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    parameters: NetworkParameters,
) -> tuple[float, NetworkParameters]:
    observations = len(y)
    predicted, hidden_pre_activation, hidden_activation = forward(x, parameters)
    error = predicted - y
    loss = float(error @ error / observations)

    output_gradient = 2.0 * error / observations
    grad_w2 = hidden_activation.T @ output_gradient
    grad_b2 = float(output_gradient.sum())
    hidden_gradient = (
        np.outer(output_gradient, parameters.w2)
        * (hidden_pre_activation > 0.0)
    )
    grad_w1 = x.T @ hidden_gradient
    grad_b1 = hidden_gradient.sum(axis=0)

    gradient = NetworkParameters(
        w1=grad_w1,
        b1=grad_b1,
        w2=grad_w2,
        b2=grad_b2,
    )
    return loss, gradient


def gradient_norm(parameters: NetworkParameters) -> float:
    components = [
        parameters.w1.ravel(),
        parameters.b1.ravel(),
        parameters.w2.ravel(),
        np.array([parameters.b2], dtype=np.float64),
    ]
    values = np.concatenate(components)
    return float(np.max(np.abs(values)))


def train_perceptron(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    hidden_size: int,
    learning_rate: float,
    tolerance: float,
    max_iterations: int,
    decay: float = 0.0,
    seed: int = 42,
) -> TrainingResult:
    parameters = initialize_parameters(x.shape[1], hidden_size, seed=seed)
    losses: list[float] = []
    gradient_norms: list[float] = []
    learning_rates: list[float] = []
    converged = False

    for iteration in range(max_iterations):
        current_rate = learning_rate / (1.0 + decay * iteration)
        loss, gradient = gradients(x, y, parameters)
        norm = gradient_norm(gradient)
        losses.append(loss)
        gradient_norms.append(norm)
        learning_rates.append(current_rate)

        if norm <= tolerance:
            converged = True
            break

        parameters = NetworkParameters(
            w1=parameters.w1 - current_rate * gradient.w1,
            b1=parameters.b1 - current_rate * gradient.b1,
            w2=parameters.w2 - current_rate * gradient.w2,
            b2=parameters.b2 - current_rate * gradient.b2,
        )

    final_loss, final_gradient = gradients(x, y, parameters)
    final_norm = gradient_norm(final_gradient)
    if not losses or final_norm <= tolerance:
        converged = True
        if not losses:
            losses.append(final_loss)
            gradient_norms.append(final_norm)
            learning_rates.append(learning_rate)

    history = TrainingHistory(
        losses=np.array(losses, dtype=np.float64),
        gradient_norms=np.array(gradient_norms, dtype=np.float64),
        learning_rates=np.array(learning_rates, dtype=np.float64),
    )
    return TrainingResult(
        parameters=parameters,
        history=history,
        iterations=len(losses),
        converged=converged,
        loss=final_loss,
        gradient_norm=final_norm,
    )


def regression_metrics(
    y: npt.NDArray[np.float64],
    predicted: npt.NDArray[np.float64],
    parameters_count: int | None = None,
) -> RegressionMetrics:
    observations = len(y)
    residuals = y - predicted
    mse = float(residuals @ residuals / observations)
    rmse = math.sqrt(mse)
    mae = float(np.abs(residuals).mean())
    total = float(((y - y.mean()) ** 2).sum())
    residual_sum = float(residuals @ residuals)
    r_squared = 1.0 - residual_sum / total
    if parameters_count is None:
        adjusted = float("nan")
    elif observations - parameters_count - 1 > 0:
        adjusted = 1.0 - (1.0 - r_squared) * (observations - 1) / (
            observations - parameters_count - 1
        )
    else:
        adjusted = float("nan")
    return RegressionMetrics(
        mse=mse,
        rmse=rmse,
        mae=mae,
        r_squared=r_squared,
        adjusted_r_squared=adjusted,
    )


def gradient_importance(
    x: npt.NDArray[np.float64],
    parameters: NetworkParameters,
) -> npt.NDArray[np.float64]:
    _, hidden_pre_activation, _ = forward(x, parameters)
    active = (hidden_pre_activation > 0.0).astype(np.float64)
    output_weights = active * parameters.w2
    input_gradients = output_weights @ parameters.w1.T
    return np.abs(input_gradients).mean(axis=0)


def permutation_importance(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    parameters: NetworkParameters,
    repeats: int = 30,
    seed: int = 42,
) -> npt.NDArray[np.float64]:
    generator = np.random.default_rng(seed)
    base_predicted = predict(x, parameters)
    base_mse = float(((y - base_predicted) ** 2).mean())
    importance = np.zeros(x.shape[1], dtype=np.float64)
    for column in range(x.shape[1]):
        increases = []
        for _ in range(repeats):
            shuffled = x.copy()
            shuffled[:, column] = generator.permutation(shuffled[:, column])
            predicted = predict(shuffled, parameters)
            mse = float(((y - predicted) ** 2).mean())
            increases.append(mse - base_mse)
        importance[column] = float(np.mean(increases))
    return importance
