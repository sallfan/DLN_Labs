from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class SklearnMLPResult(NamedTuple):
    predicted: npt.NDArray[np.float64]
    iterations: int
    converged: bool
    loss: float


def fit_sklearn_mlp(
    x_train: npt.NDArray[np.float64],
    y_train: npt.NDArray[np.float64],
    x_predict: npt.NDArray[np.float64],
    hidden_size: int,
    solver: str = "adam",
    learning_rate: float = 0.001,
    tolerance: float = 1e-6,
    max_iterations: int = 20000,
    seed: int = 42,
) -> SklearnMLPResult:
    parameters: dict[str, object] = {
        "hidden_layer_sizes": (hidden_size,),
        "activation": "relu",
        "solver": solver,
        "learning_rate_init": learning_rate,
        "max_iter": max_iterations,
        "tol": tolerance,
        "n_iter_no_change": 50,
        "random_state": seed,
        "alpha": 0.0,
        "early_stopping": False,
    }
    if solver == "sgd":
        parameters.update(
            {
                "learning_rate": "constant",
                "momentum": 0.0,
                "nesterovs_momentum": False,
                "batch_size": len(y_train),
                "shuffle": False,
            }
        )

    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(**parameters),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x_train, y_train)

    converged = not any(
        issubclass(item.category, ConvergenceWarning) for item in caught
    )
    network = model[-1]
    predicted = np.asarray(model.predict(x_predict), dtype=np.float64)
    return SklearnMLPResult(
        predicted=predicted,
        iterations=int(network.n_iter_),
        converged=converged,
        loss=float(network.loss_),
    )


def fit_sklearn_linear(
    x_train: npt.NDArray[np.float64],
    y_train: npt.NDArray[np.float64],
    x_predict: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    model = LinearRegression()
    model.fit(x_train, y_train)
    return np.asarray(model.predict(x_predict), dtype=np.float64)


def standardized_linear_coefficients(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(x, y)
    regression = model[-1]
    coefficients = np.asarray(regression.coef_, dtype=np.float64)
    return coefficients / float(np.std(y))
