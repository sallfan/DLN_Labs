from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common import (
    DATA_X,
    DATA_Y,
    MODEL_LABELS,
    MODEL_NAMES,
    TrainingResult,
    format_number,
    predict,
    regression_metrics,
    save_table_csv,
    train_full_batch,
    train_minibatch,
    weight_norm,
)

LAB_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_DIR / "results"
PICS_DIR = LAB_DIR / "pics"
BATCH_SIZES = (1, 2, 3, 4, 6, 12)
EPOCHS = 1000
FULL_ITERATIONS = 20000
SEED = 42
L2 = 0.01
REPRESENTATIVE_BATCH = 4
LAMBDA_VALUES = (0.0, 0.001, 0.01, 0.1)
OPTIMIZER_SETTINGS = {
    "sgd": {"learning_rate": 0.01},
    "nesterov": {"learning_rate": 0.003, "momentum": 0.9},
    "adam": {
        "learning_rate": 0.01,
        "beta1": 0.9,
        "beta2": 0.999,
        "epsilon": 1e-8,
    },
}


def batches_per_epoch(batch_size: int) -> int:
    return math.ceil(len(DATA_Y) / batch_size)


def save_lambda_sweep(
    sweep: dict[tuple[str, float], TrainingResult],
) -> None:
    rows: list[list[str | int | float]] = []
    for model in MODEL_NAMES:
        for l2 in LAMBDA_VALUES:
            result = sweep[(model, l2)]
            metrics = regression_metrics(
                result.parameters,
                DATA_X,
                DATA_Y,
                model,
                l2,
            )
            rows.append(
                [
                    model,
                    l2,
                    FULL_ITERATIONS,
                    format_number(metrics.sse),
                    format_number(metrics.penalty),
                    format_number(metrics.objective),
                    format_number(metrics.rmse),
                    format_number(metrics.r_squared),
                    format_number(weight_norm(result.parameters, model)),
                ]
            )
    save_table_csv(
        RESULTS_DIR / "task5_lambda_sweep.csv",
        [
            "model",
            "l2",
            "iterations",
            "sse",
            "penalty",
            "objective",
            "rmse",
            "r_squared",
            "weight_norm",
        ],
        rows,
    )


def save_results(
    results: dict[tuple[str, str, int], TrainingResult],
) -> None:
    rows: list[list[str | int | float]] = []
    for method in ("full_gd", "sgd", "nesterov", "adam"):
        for model in MODEL_NAMES:
            if method == "full_gd":
                result = results[(method, model, REPRESENTATIVE_BATCH)]
                metrics = regression_metrics(
                    result.parameters,
                    DATA_X,
                    DATA_Y,
                    model,
                    L2,
                )
                rows.append(
                    [
                        method,
                        model,
                        REPRESENTATIVE_BATCH,
                        FULL_ITERATIONS,
                        result.updates,
                        L2,
                        format_number(metrics.sse),
                        format_number(metrics.mse),
                        format_number(metrics.rmse),
                        format_number(metrics.r_squared),
                        format_number(metrics.penalty),
                        format_number(metrics.objective),
                        format_number(weight_norm(result.parameters, model)),
                    ]
                )
            else:
                for batch_size in BATCH_SIZES:
                    result = results[(method, model, batch_size)]
                    metrics = regression_metrics(
                        result.parameters,
                        DATA_X,
                        DATA_Y,
                        model,
                        L2,
                    )
                    rows.append(
                        [
                            method,
                            model,
                            batch_size,
                            EPOCHS,
                            result.updates,
                            L2,
                            format_number(metrics.sse),
                            format_number(metrics.mse),
                            format_number(metrics.rmse),
                            format_number(metrics.r_squared),
                            format_number(metrics.penalty),
                            format_number(metrics.objective),
                            format_number(weight_norm(result.parameters, model)),
                        ]
                    )
    save_table_csv(
        RESULTS_DIR / "task5_results.csv",
        [
            "method",
            "model",
            "batch_size",
            "epochs_or_iterations",
            "updates",
            "l2",
            "sse",
            "mse",
            "rmse",
            "r_squared",
            "penalty",
            "objective",
            "weight_norm",
        ],
        rows,
    )


def plot_lambda_sweep(
    sweep: dict[tuple[str, float], TrainingResult],
) -> None:
    labels = ["0", "0,001", "0,01", "0,1"]
    positions = np.arange(len(LAMBDA_VALUES))
    figure, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for column, model in enumerate(MODEL_NAMES):
        sse_values = []
        norm_values = []
        for l2 in LAMBDA_VALUES:
            metrics = regression_metrics(
                sweep[(model, l2)].parameters,
                DATA_X,
                DATA_Y,
                model,
                l2,
            )
            sse_values.append(metrics.sse)
            norm_values.append(weight_norm(sweep[(model, l2)].parameters, model))
        axes[0, column].plot(positions, sse_values, "o-", color="tab:blue")
        axes[0, column].set_xticks(positions, labels)
        axes[0, column].set_title(MODEL_LABELS[model])
        axes[0, column].set_xlabel("Коэффициент штрафа")
        axes[0, column].set_ylabel("SSE на обучающей выборке")
        axes[0, column].grid(alpha=0.3)
        axes[1, column].plot(positions, norm_values, "s-", color="tab:orange")
        axes[1, column].set_xticks(positions, labels)
        axes[1, column].set_xlabel("Коэффициент штрафа")
        axes[1, column].set_ylabel("Норма весов")
        axes[1, column].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(PICS_DIR / "task5_lambda_sweep.png", dpi=150)
    plt.close(figure)


def plot_fits(
    sweep: dict[tuple[str, float], TrainingResult],
) -> None:
    grid = np.linspace(0.0, 2.0, 400)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    styles = (
        (0.0, "tab:red", "-", "Без штрафа"),
        (0.01, "tab:green", "--", "Штраф 0,01"),
        (0.1, "tab:purple", ":", "Штраф 0,1"),
    )
    for axis, model in zip(axes, MODEL_NAMES):
        axis.scatter(DATA_X, DATA_Y, color="tab:blue", label="Данные", zorder=3)
        for l2, color, linestyle, label in styles:
            predicted = predict(sweep[(model, l2)].parameters, grid, model)
            axis.plot(
                grid,
                predicted,
                color=color,
                linestyle=linestyle,
                linewidth=1.6,
                label=label,
            )
        axis.set_title(MODEL_LABELS[model])
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(PICS_DIR / "task5_regularized_fits.png", dpi=150)
    plt.close(figure)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PICS_DIR.mkdir(parents=True, exist_ok=True)

    sweep: dict[tuple[str, float], TrainingResult] = {}
    for model in MODEL_NAMES:
        for l2 in LAMBDA_VALUES:
            sweep[(model, l2)] = train_full_batch(
                model,
                DATA_X,
                DATA_Y,
                learning_rate=0.01,
                iterations=FULL_ITERATIONS,
                seed=SEED,
                l2=l2,
            )
    save_lambda_sweep(sweep)
    plot_lambda_sweep(sweep)
    plot_fits(sweep)

    results: dict[tuple[str, str, int], TrainingResult] = {}
    for model in MODEL_NAMES:
        results[("full_gd", model, REPRESENTATIVE_BATCH)] = train_full_batch(
            model,
            DATA_X,
            DATA_Y,
            learning_rate=0.01,
            iterations=FULL_ITERATIONS,
            seed=SEED,
            l2=L2,
        )
        for optimizer, settings in OPTIMIZER_SETTINGS.items():
            for batch_size in BATCH_SIZES:
                results[(optimizer, model, batch_size)] = train_minibatch(
                    model,
                    DATA_X,
                    DATA_Y,
                    optimizer=optimizer,
                    batch_size=batch_size,
                    epochs=EPOCHS,
                    seed=SEED,
                    l2=L2,
                    **settings,
                )
    save_results(results)

    print(f"Регуляризация, L2 = {L2}:")
    for model in MODEL_NAMES:
        full_result = results[("full_gd", model, REPRESENTATIVE_BATCH)]
        metrics = regression_metrics(
            full_result.parameters,
            DATA_X,
            DATA_Y,
            model,
            L2,
        )
        print(
            f"  {model:<10} full_gd SSE={metrics.sse:.6f} "
            f"penalty={metrics.penalty:.6f} RMSE={metrics.rmse:.6f}"
        )
        for optimizer in OPTIMIZER_SETTINGS:
            result = results[(optimizer, model, REPRESENTATIVE_BATCH)]
            metrics = regression_metrics(
                result.parameters,
                DATA_X,
                DATA_Y,
                model,
                L2,
            )
            print(
                f"  {model:<10} {optimizer:<8} SSE={metrics.sse:.6f} "
                f"penalty={metrics.penalty:.6f} RMSE={metrics.rmse:.6f}"
            )


if __name__ == "__main__":
    main()
