from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.graph import (
    plot_feature_importance,
    plot_iterations,
    plot_loss_curves,
    plot_model_comparison,
    plot_predicted_vs_actual,
    plot_residuals,
    plot_residuals_histogram,
)
from src.io import load_lipo_csv, save_predictions_csv, save_table_csv
from src.network import (
    RegressionMetrics,
    TrainingResult,
    gradient_importance,
    parameter_count,
    permutation_importance,
    predict,
    regression_metrics,
    standardize_features,
    train_perceptron,
)
from src.scikit import (
    fit_sklearn_linear,
    fit_sklearn_mlp,
    standardized_linear_coefficients,
)

LAB_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = LAB_DIR / "lipo.csv"
PICS_DIR = LAB_DIR / "pics"
RESULTS_DIR = LAB_DIR / "results"

HIDDEN_SIZES = (2, 4, 8, 16, 32)
LEARNING_RATE = 0.05
TOLERANCE = 1e-3
MAX_ITERATIONS = 100000
DECAY = 1e-4
SEED = 42
SKLEARN_LEARNING_RATE = 0.001
SKLEARN_TOLERANCE = 1e-6
SKLEARN_MAX_ITERATIONS = 20000
REPRESENTATIVE_HIDDEN = 8
CV_FOLDS = 5


class ManualRecord(NamedTuple):
    schedule: str
    hidden_size: int
    parameters: int
    iterations: int
    converged: bool
    mse: float
    rmse: float
    mae: float
    r_squared: float
    adjusted_r_squared: float
    final_gradient_norm: float
    final_learning_rate: float


class SklearnRecord(NamedTuple):
    solver: str
    hidden_size: int
    parameters: int
    iterations: int
    converged: bool
    mse: float
    rmse: float
    mae: float
    r_squared: float
    adjusted_r_squared: float
    loss: float


class ManualExperiment(NamedTuple):
    result: TrainingResult
    metrics: RegressionMetrics
    predicted: npt.NDArray[np.float64]


class SklearnExperiment(NamedTuple):
    predicted: npt.NDArray[np.float64]
    iterations: int
    converged: bool
    loss: float
    metrics: RegressionMetrics


def fold_indices(
    observations: int,
    folds: int,
    seed: int,
) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]]:
    generator = np.random.default_rng(seed)
    permutation = generator.permutation(observations)
    parts = np.array_split(permutation, folds)
    result: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]] = []
    for index, test_part in enumerate(parts):
        train_parts = [part for position, part in enumerate(parts) if position != index]
        train = np.concatenate(train_parts).astype(np.int64)
        test = test_part.astype(np.int64)
        result.append((train, test))
    return result


def format_float(value: float, digits: int = 6) -> str:
    if np.isnan(value):
        return "nan"
    return f"{value:.{digits}f}"


def main() -> None:
    x, y, substances, features = load_lipo_csv(DATA_PATH)
    x_standardized, _, _ = standardize_features(x)
    observations = len(y)

    schedules = (("constant", 0.0), ("decay", DECAY))
    manual_experiments: dict[str, dict[int, ManualExperiment]] = {
        name: {} for name, _ in schedules
    }
    manual_records: list[ManualRecord] = []
    history_rows: list[list[str | int | float]] = []

    for schedule, decay in schedules:
        for hidden_size in HIDDEN_SIZES:
            result = train_perceptron(
                x_standardized,
                y,
                hidden_size,
                learning_rate=LEARNING_RATE,
                tolerance=TOLERANCE,
                max_iterations=MAX_ITERATIONS,
                decay=decay,
                seed=SEED,
            )
            predicted = predict(x_standardized, result.parameters)
            parameters = parameter_count(x.shape[1], hidden_size)
            metrics = regression_metrics(y, predicted, parameters)
            manual_experiments[schedule][hidden_size] = ManualExperiment(
                result=result,
                metrics=metrics,
                predicted=predicted,
            )
            record = ManualRecord(
                schedule=schedule,
                hidden_size=hidden_size,
                parameters=parameters,
                iterations=result.iterations,
                converged=result.converged,
                mse=metrics.mse,
                rmse=metrics.rmse,
                mae=metrics.mae,
                r_squared=metrics.r_squared,
                adjusted_r_squared=metrics.adjusted_r_squared,
                final_gradient_norm=result.gradient_norm,
                final_learning_rate=float(result.history.learning_rates[-1]),
            )
            manual_records.append(record)

            losses = result.history.losses
            gradient_norms = result.history.gradient_norms
            learning_rates = result.history.learning_rates
            stride = max(1, len(losses) // 500)
            indices = list(range(0, len(losses), stride))
            if indices[-1] != len(losses) - 1:
                indices.append(len(losses) - 1)
            for index in indices:
                history_rows.append(
                    [
                        schedule,
                        hidden_size,
                        index + 1,
                        f"{losses[index]:.8f}",
                        f"{gradient_norms[index]:.8e}",
                        f"{learning_rates[index]:.8e}",
                    ]
                )

    print("Ручной градиентный спуск:")
    print(
        f"{'schedule':<10}{'h':>3}{'params':>8}{'iters':>8}"
        f"{'conv':>7}{'MSE':>10}{'RMSE':>10}{'R2':>10}{'adjR2':>11}"
    )
    for record in manual_records:
        print(
            f"{record.schedule:<10}{record.hidden_size:>3}{record.parameters:>8}"
            f"{record.iterations:>8}{str(record.converged):>7}"
            f"{record.mse:>10.5f}{record.rmse:>10.5f}"
            f"{record.r_squared:>10.5f}{record.adjusted_r_squared:>11.5f}"
        )

    save_table_csv(
        RESULTS_DIR / "manual_summary.csv",
        [
            "schedule",
            "hidden_size",
            "parameters",
            "learning_rate",
            "decay",
            "tolerance",
            "max_iterations",
            "iterations",
            "converged",
            "mse",
            "rmse",
            "mae",
            "r_squared",
            "adjusted_r_squared",
            "final_gradient_norm",
            "final_learning_rate",
            "seed",
        ],
        [
            [
                record.schedule,
                record.hidden_size,
                record.parameters,
                LEARNING_RATE,
                DECAY if record.schedule == "decay" else 0.0,
                TOLERANCE,
                MAX_ITERATIONS,
                record.iterations,
                record.converged,
                format_float(record.mse),
                format_float(record.rmse),
                format_float(record.mae),
                format_float(record.r_squared),
                format_float(record.adjusted_r_squared),
                f"{record.final_gradient_norm:.8e}",
                f"{record.final_learning_rate:.8e}",
                SEED,
            ]
            for record in manual_records
        ],
    )
    save_table_csv(
        RESULTS_DIR / "training_history.csv",
        [
            "schedule",
            "hidden_size",
            "iteration",
            "loss",
            "gradient_norm",
            "learning_rate",
        ],
        history_rows,
    )

    sklearn_experiments: dict[int, SklearnExperiment] = {}
    sklearn_records: list[SklearnRecord] = []
    for hidden_size in HIDDEN_SIZES:
        result = fit_sklearn_mlp(
            x,
            y,
            x,
            hidden_size,
            solver="adam",
            learning_rate=SKLEARN_LEARNING_RATE,
            tolerance=SKLEARN_TOLERANCE,
            max_iterations=SKLEARN_MAX_ITERATIONS,
            seed=SEED,
        )
        parameters = parameter_count(x.shape[1], hidden_size)
        metrics = regression_metrics(y, result.predicted, parameters)
        sklearn_experiments[hidden_size] = SklearnExperiment(
            predicted=result.predicted,
            iterations=result.iterations,
            converged=result.converged,
            loss=result.loss,
            metrics=metrics,
        )
        sklearn_records.append(
            SklearnRecord(
                solver="adam",
                hidden_size=hidden_size,
                parameters=parameters,
                iterations=result.iterations,
                converged=result.converged,
                mse=metrics.mse,
                rmse=metrics.rmse,
                mae=metrics.mae,
                r_squared=metrics.r_squared,
                adjusted_r_squared=metrics.adjusted_r_squared,
                loss=result.loss,
            )
        )

    print()
    print("scikit-learn MLPRegressor (Adam):")
    print(
        f"{'h':>3}{'params':>8}{'iters':>8}{'conv':>7}"
        f"{'MSE':>10}{'RMSE':>10}{'R2':>10}{'adjR2':>11}"
    )
    for record in sklearn_records:
        print(
            f"{record.hidden_size:>3}{record.parameters:>8}{record.iterations:>8}"
            f"{str(record.converged):>7}{record.mse:>10.5f}"
            f"{record.rmse:>10.5f}{record.r_squared:>10.5f}"
            f"{record.adjusted_r_squared:>11.5f}"
        )

    save_table_csv(
        RESULTS_DIR / "sklearn_summary.csv",
        [
            "solver",
            "hidden_size",
            "parameters",
            "learning_rate",
            "tolerance",
            "max_iterations",
            "iterations",
            "converged",
            "mse",
            "rmse",
            "mae",
            "r_squared",
            "adjusted_r_squared",
            "loss",
            "seed",
        ],
        [
            [
                record.solver,
                record.hidden_size,
                record.parameters,
                SKLEARN_LEARNING_RATE,
                SKLEARN_TOLERANCE,
                SKLEARN_MAX_ITERATIONS,
                record.iterations,
                record.converged,
                format_float(record.mse),
                format_float(record.rmse),
                format_float(record.mae),
                format_float(record.r_squared),
                format_float(record.adjusted_r_squared),
                format_float(record.loss),
                SEED,
            ]
            for record in sklearn_records
        ],
    )

    ols_train_predicted = fit_sklearn_linear(x, y, x)
    ols_train_metrics = regression_metrics(y, ols_train_predicted, x.shape[1] + 1)
    print()
    print(
        "OLS (sklearn LinearRegression): "
        f"R2={ols_train_metrics.r_squared:.6f}, "
        f"RMSE={ols_train_metrics.rmse:.6f}, "
        f"MAE={ols_train_metrics.mae:.6f}"
    )

    comparison_rows: list[list[str | int | float]] = [
        [
            "OLS",
            "",
            x.shape[1] + 1,
            "",
            True,
            format_float(ols_train_metrics.mse),
            format_float(ols_train_metrics.rmse),
            format_float(ols_train_metrics.mae),
            format_float(ols_train_metrics.r_squared),
            format_float(ols_train_metrics.adjusted_r_squared),
        ]
    ]
    for record in manual_records:
        comparison_rows.append(
            [
                f"manual_{record.schedule}",
                record.hidden_size,
                record.parameters,
                record.iterations,
                record.converged,
                format_float(record.mse),
                format_float(record.rmse),
                format_float(record.mae),
                format_float(record.r_squared),
                format_float(record.adjusted_r_squared),
            ]
        )
    for record in sklearn_records:
        comparison_rows.append(
            [
                f"sklearn_{record.solver}",
                record.hidden_size,
                record.parameters,
                record.iterations,
                record.converged,
                format_float(record.mse),
                format_float(record.rmse),
                format_float(record.mae),
                format_float(record.r_squared),
                format_float(record.adjusted_r_squared),
            ]
        )
    save_table_csv(
        RESULTS_DIR / "comparison.csv",
        [
            "model",
            "hidden_size",
            "parameters",
            "iterations",
            "converged",
            "mse",
            "rmse",
            "mae",
            "r_squared",
            "adjusted_r_squared",
        ],
        comparison_rows,
    )

    representation = manual_experiments["constant"][REPRESENTATIVE_HIDDEN]
    residual = y - representation.predicted
    save_predictions_csv(
        RESULTS_DIR / "manual_predictions.csv",
        substances,
        y,
        representation.predicted,
        residual,
    )
    sklearn_representation = sklearn_experiments[REPRESENTATIVE_HIDDEN]
    save_predictions_csv(
        RESULTS_DIR / "sklearn_predictions.csv",
        substances,
        y,
        sklearn_representation.predicted,
        y - sklearn_representation.predicted,
    )

    folds = fold_indices(observations, CV_FOLDS, SEED)
    cv_manual_predictions = {
        hidden_size: np.zeros(observations, dtype=np.float64)
        for hidden_size in HIDDEN_SIZES
    }
    cv_sklearn_predictions = {
        hidden_size: np.zeros(observations, dtype=np.float64)
        for hidden_size in HIDDEN_SIZES
    }
    cv_ols_predictions = np.zeros(observations, dtype=np.float64)
    for train_index, test_index in folds:
        x_train_raw = x[train_index]
        y_train = y[train_index]
        x_test_raw = x[test_index]
        x_train, mean, scale = standardize_features(x_train_raw)
        x_test = (x_test_raw - mean) / scale
        cv_ols_predictions[test_index] = fit_sklearn_linear(
            x_train_raw,
            y_train,
            x_test_raw,
        )
        for hidden_size in HIDDEN_SIZES:
            result = train_perceptron(
                x_train,
                y_train,
                hidden_size,
                learning_rate=LEARNING_RATE,
                tolerance=TOLERANCE,
                max_iterations=MAX_ITERATIONS,
                decay=0.0,
                seed=SEED,
            )
            cv_manual_predictions[hidden_size][test_index] = predict(
                x_test,
                result.parameters,
            )
            sklearn_result = fit_sklearn_mlp(
                x_train_raw,
                y_train,
                x_test_raw,
                hidden_size,
                solver="adam",
                learning_rate=SKLEARN_LEARNING_RATE,
                tolerance=SKLEARN_TOLERANCE,
                max_iterations=SKLEARN_MAX_ITERATIONS,
                seed=SEED,
            )
            cv_sklearn_predictions[hidden_size][test_index] = (
                sklearn_result.predicted
            )

    cv_ols_metrics = regression_metrics(y, cv_ols_predictions, x.shape[1] + 1)
    cv_manual_metrics = {
        hidden_size: regression_metrics(y, cv_manual_predictions[hidden_size])
        for hidden_size in HIDDEN_SIZES
    }
    cv_sklearn_metrics = {
        hidden_size: regression_metrics(y, cv_sklearn_predictions[hidden_size])
        for hidden_size in HIDDEN_SIZES
    }

    print()
    print(f"{CV_FOLDS}-кратная кросс-валидация:")
    print(
        f"{'model':<18}{'h':>3}{'MSE':>10}{'RMSE':>10}{'MAE':>10}{'R2':>10}"
    )
    cv_rows: list[list[str | int | float]] = [
        [
            "ols",
            "",
            format_float(cv_ols_metrics.mse),
            format_float(cv_ols_metrics.rmse),
            format_float(cv_ols_metrics.mae),
            format_float(cv_ols_metrics.r_squared),
            format_float(cv_ols_metrics.adjusted_r_squared),
        ]
    ]
    print(
        f"{'ols':<18}{'':>3}{cv_ols_metrics.mse:>10.5f}"
        f"{cv_ols_metrics.rmse:>10.5f}{cv_ols_metrics.mae:>10.5f}"
        f"{cv_ols_metrics.r_squared:>10.5f}"
    )
    for hidden_size in HIDDEN_SIZES:
        metrics = cv_manual_metrics[hidden_size]
        cv_rows.append(
            [
                "manual_constant",
                hidden_size,
                format_float(metrics.mse),
                format_float(metrics.rmse),
                format_float(metrics.mae),
                format_float(metrics.r_squared),
                format_float(metrics.adjusted_r_squared),
            ]
        )
        print(
            f"{'manual_constant':<18}{hidden_size:>3}{metrics.mse:>10.5f}"
            f"{metrics.rmse:>10.5f}{metrics.mae:>10.5f}"
            f"{metrics.r_squared:>10.5f}"
        )
        metrics = cv_sklearn_metrics[hidden_size]
        cv_rows.append(
            [
                "sklearn_adam",
                hidden_size,
                format_float(metrics.mse),
                format_float(metrics.rmse),
                format_float(metrics.mae),
                format_float(metrics.r_squared),
                format_float(metrics.adjusted_r_squared),
            ]
        )
        print(
            f"{'sklearn_adam':<18}{hidden_size:>3}{metrics.mse:>10.5f}"
            f"{metrics.rmse:>10.5f}{metrics.mae:>10.5f}"
            f"{metrics.r_squared:>10.5f}"
        )
    save_table_csv(
        RESULTS_DIR / "cv_summary.csv",
        [
            "model",
            "hidden_size",
            "mse",
            "rmse",
            "mae",
            "r_squared",
            "adjusted_r_squared",
        ],
        cv_rows,
    )

    importance_gradient = gradient_importance(
        x_standardized,
        representation.result.parameters,
    )
    importance_permutation = permutation_importance(
        x_standardized,
        y,
        representation.result.parameters,
        repeats=30,
        seed=SEED,
    )
    total_permutation = float(importance_permutation.sum())
    permutation_share = (
        importance_permutation / total_permutation * 100.0
        if total_permutation > 0.0
        else np.zeros_like(importance_permutation)
    )
    ols_coefficients = standardized_linear_coefficients(x, y)
    individual_r_squared = np.array(
        [
            float(np.corrcoef(x[:, index], y)[0, 1] ** 2)
            for index in range(x.shape[1])
        ],
        dtype=np.float64,
    )

    importance_rows = [
        [
            features[index],
            f"{importance_gradient[index]:.6f}",
            f"{importance_permutation[index]:.6f}",
            f"{permutation_share[index]:.4f}",
            f"{ols_coefficients[index]:.6f}",
            f"{abs(ols_coefficients[index]):.6f}",
            f"{individual_r_squared[index]:.6f}",
        ]
        for index in range(len(features))
    ]
    save_table_csv(
        RESULTS_DIR / "feature_importance.csv",
        [
            "descriptor",
            "gradient_importance",
            "permutation_importance",
            "permutation_share",
            "ols_standardized_coefficient",
            "ols_abs_coefficient",
            "individual_r_squared",
        ],
        importance_rows,
    )

    print()
    print("Важность дескрипторов (permutation, %):")
    order = np.argsort(-permutation_share)
    for index in order:
        print(
            f"{features[index]:<10}{permutation_share[index]:>8.2f}"
            f"{importance_gradient[index]:>10.4f}"
        )

    plot_loss_curves(
        {
            hidden_size: manual_experiments["constant"][hidden_size].result.history
            for hidden_size in HIDDEN_SIZES
        },
        {
            hidden_size: manual_experiments["decay"][hidden_size].result.history
            for hidden_size in HIDDEN_SIZES
        },
        PICS_DIR / "loss_curves.png",
    )
    constant_records = [
        record for record in manual_records if record.schedule == "constant"
    ]
    decay_records = [
        record for record in manual_records if record.schedule == "decay"
    ]
    plot_iterations(
        HIDDEN_SIZES,
        [record.iterations for record in constant_records],
        [record.converged for record in constant_records],
        [record.iterations for record in decay_records],
        [record.converged for record in decay_records],
        MAX_ITERATIONS,
        PICS_DIR / "iterations.png",
    )
    plot_predicted_vs_actual(
        y,
        representation.predicted,
        PICS_DIR / "predicted_vs_actual.png",
    )
    plot_residuals(
        representation.predicted,
        residual,
        PICS_DIR / "residuals_vs_predicted.png",
    )
    plot_residuals_histogram(
        residual,
        PICS_DIR / "residuals_histogram.png",
    )
    plot_model_comparison(
        HIDDEN_SIZES,
        {
            hidden_size: manual_experiments["constant"][hidden_size].metrics
            for hidden_size in HIDDEN_SIZES
        },
        {
            hidden_size: sklearn_experiments[hidden_size].metrics
            for hidden_size in HIDDEN_SIZES
        },
        cv_manual_metrics,
        cv_sklearn_metrics,
        ols_train_metrics.r_squared,
        ols_train_metrics.rmse,
        PICS_DIR / "model_comparison.png",
    )
    plot_feature_importance(
        features,
        permutation_share,
        PICS_DIR / "feature_importance.png",
    )


if __name__ == "__main__":
    main()
