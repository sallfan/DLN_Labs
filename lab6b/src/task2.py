from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common import (
    DATA_X,
    DATA_Y,
    MODEL_LABELS,
    MODEL_NAMES,
    TrainingResult,
    format_number,
    format_parameters,
    predict,
    regression_metrics,
    save_table_csv,
    train_full_batch,
)

LAB_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_DIR / "results"
PICS_DIR = LAB_DIR / "pics"
LEARNING_RATE = 0.01
ITERATIONS = 20000
SEED = 42


def sample_indices(length: int, maximum_points: int = 500) -> list[int]:
    stride = max(1, length // maximum_points)
    indices = list(range(0, length, stride))
    if indices[-1] != length - 1:
        indices.append(length - 1)
    return indices


def save_history(results: dict[str, TrainingResult]) -> None:
    rows: list[list[str | int | float]] = []
    for model in MODEL_NAMES:
        result = results[model]
        for index in sample_indices(len(result.data_loss_sum)):
            rows.append(
                [
                    model,
                    index,
                    f"{result.data_loss_sum[index]:.10f}",
                    f"{result.objective[index]:.10f}",
                ]
            )
    save_table_csv(
        RESULTS_DIR / "task2_history.csv",
        ["model", "iteration", "data_loss_sum", "objective"],
        rows,
    )


def save_summary(results: dict[str, TrainingResult]) -> None:
    rows: list[list[str | int | float]] = []
    for model in MODEL_NAMES:
        result = results[model]
        metrics = regression_metrics(result.parameters, DATA_X, DATA_Y, model)
        rows.append(
            [
                model,
                len(result.parameters),
                result.updates,
                LEARNING_RATE,
                format_number(metrics.sse),
                format_number(metrics.mse),
                format_number(metrics.rmse),
                format_number(metrics.r_squared),
                format_number(metrics.objective),
                format_parameters(result.parameters, model),
            ]
        )
    save_table_csv(
        RESULTS_DIR / "task2_results.csv",
        [
            "model",
            "parameters_count",
            "iterations",
            "learning_rate",
            "sse",
            "mse",
            "rmse",
            "r_squared",
            "objective",
            "parameters",
        ],
        rows,
    )


def plot_fits(results: dict[str, TrainingResult]) -> None:
    grid = np.linspace(0.0, 2.0, 400)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for axis, model in zip(axes, MODEL_NAMES):
        predicted = predict(results[model].parameters, grid, model)
        axis.scatter(DATA_X, DATA_Y, color="tab:blue", label="Данные", zorder=3)
        axis.plot(
            grid,
            predicted,
            color="tab:red",
            linewidth=1.8,
            label="Модель",
        )
        axis.set_title(MODEL_LABELS[model])
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(PICS_DIR / "task2_fits.png", dpi=150)
    plt.close(figure)


def plot_losses(results: dict[str, TrainingResult]) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for axis, model in zip(axes, MODEL_NAMES):
        losses = results[model].data_loss_sum
        iterations = np.arange(len(losses))
        axis.semilogy(iterations, losses, color="tab:green", linewidth=1.4)
        axis.set_title(MODEL_LABELS[model])
        axis.set_xlabel("Итерация")
        axis.set_ylabel("L (сумма квадратов ошибок)")
        axis.grid(alpha=0.3, which="both")
    figure.tight_layout()
    figure.savefig(PICS_DIR / "task2_losses.png", dpi=150)
    plt.close(figure)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PICS_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, TrainingResult] = {}
    for model in MODEL_NAMES:
        results[model] = train_full_batch(
            model,
            DATA_X,
            DATA_Y,
            learning_rate=LEARNING_RATE,
            iterations=ITERATIONS,
            seed=SEED,
        )
    save_history(results)
    save_summary(results)
    plot_fits(results)
    plot_losses(results)

    print("Полный градиентный спуск:")
    for model in MODEL_NAMES:
        metrics = regression_metrics(
            results[model].parameters,
            DATA_X,
            DATA_Y,
            model,
        )
        print(
            f"  {MODEL_LABELS[model]:<16} SSE = {metrics.sse:.6f} "
            f"RMSE = {metrics.rmse:.6f} R2 = {metrics.r_squared:.6f}"
        )
        print(f"    {format_parameters(results[model].parameters, model)}")


if __name__ == "__main__":
    main()
