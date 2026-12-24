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
    regression_metrics,
    save_table_csv,
    train_minibatch,
)

LAB_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_DIR / "results"
PICS_DIR = LAB_DIR / "pics"
BATCH_SIZES = (1, 2, 3, 4, 6, 12)
EPOCHS = 1000
SEED = 42
REPRESENTATIVE_BATCH = 4
OPTIMIZER_LABELS = {
    "sgd": "SGD",
    "nesterov": "Nesterov",
    "adam": "Adam",
}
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


def save_summary(results: dict[tuple[str, str, int], TrainingResult]) -> None:
    rows: list[list[str | int | float]] = []
    for optimizer in OPTIMIZER_SETTINGS:
        settings = OPTIMIZER_SETTINGS[optimizer]
        for model in MODEL_NAMES:
            for batch_size in BATCH_SIZES:
                result = results[(optimizer, model, batch_size)]
                metrics = regression_metrics(
                    result.parameters,
                    DATA_X,
                    DATA_Y,
                    model,
                )
                rows.append(
                    [
                        optimizer,
                        model,
                        batch_size,
                        EPOCHS,
                        result.updates,
                        settings["learning_rate"],
                        settings.get("momentum", ""),
                        settings.get("beta1", ""),
                        settings.get("beta2", ""),
                        settings.get("epsilon", ""),
                        format_number(metrics.sse),
                        format_number(metrics.mse),
                        format_number(metrics.rmse),
                        format_number(metrics.r_squared),
                    ]
                )
    save_table_csv(
        RESULTS_DIR / "task4_results.csv",
        [
            "optimizer",
            "model",
            "batch_size",
            "epochs",
            "updates",
            "learning_rate",
            "momentum",
            "beta1",
            "beta2",
            "epsilon",
            "sse",
            "mse",
            "rmse",
            "r_squared",
        ],
        rows,
    )


def save_history(
    results: dict[tuple[str, str, int], TrainingResult],
) -> None:
    rows: list[list[str | int | float]] = []
    for (optimizer, model, batch_size), result in results.items():
        per_epoch = batches_per_epoch(batch_size)
        for epoch_index in range(0, EPOCHS, 20):
            rows.append(
                [
                    optimizer,
                    model,
                    batch_size,
                    epoch_index + 1,
                    (epoch_index + 1) * per_epoch,
                    f"{result.data_loss_sum[epoch_index]:.10f}",
                    f"{result.objective[epoch_index]:.10f}",
                ]
            )
        rows.append(
            [
                optimizer,
                model,
                batch_size,
                EPOCHS,
                result.updates,
                f"{result.data_loss_sum[-1]:.10f}",
                f"{result.objective[-1]:.10f}",
            ]
        )
    save_table_csv(
        RESULTS_DIR / "task4_history.csv",
        [
            "optimizer",
            "model",
            "batch_size",
            "epoch",
            "updates",
            "data_loss_sum",
            "objective",
        ],
        rows,
    )


def plot_optimizers(
    results: dict[tuple[str, str, int], TrainingResult],
) -> None:
    colors = {"sgd": "tab:blue", "nesterov": "tab:orange", "adam": "tab:green"}
    figure, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for column, model in enumerate(MODEL_NAMES):
        top_axis = axes[0, column]
        bottom_axis = axes[1, column]
        for optimizer in OPTIMIZER_SETTINGS:
            result = results[(optimizer, model, REPRESENTATIVE_BATCH)]
            epochs = np.arange(1, len(result.objective) + 1)
            updates = epochs * batches_per_epoch(REPRESENTATIVE_BATCH)
            label = OPTIMIZER_LABELS[optimizer]
            color = colors[optimizer]
            top_axis.semilogy(
                epochs,
                result.objective,
                color=color,
                linewidth=1.4,
                label=label,
            )
            bottom_axis.semilogy(
                updates,
                result.objective,
                color=color,
                linewidth=1.4,
                label=label,
            )
        top_axis.set_title(
            f"{MODEL_LABELS[model]}, B = {REPRESENTATIVE_BATCH}: эпохи"
        )
        top_axis.set_xlabel("Эпоха")
        top_axis.set_ylabel("Объектив (среднее)")
        top_axis.grid(alpha=0.3, which="both")
        bottom_axis.set_title(
            f"{MODEL_LABELS[model]}, B = {REPRESENTATIVE_BATCH}: обновления"
        )
        bottom_axis.set_xlabel("Число обновлений параметров")
        bottom_axis.set_ylabel("Объектив (среднее)")
        bottom_axis.grid(alpha=0.3, which="both")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.01),
    )
    figure.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    figure.savefig(PICS_DIR / "task4_optimizers.png", dpi=150)
    plt.close(figure)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PICS_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[tuple[str, str, int], TrainingResult] = {}

    for optimizer, settings in OPTIMIZER_SETTINGS.items():
        for model in MODEL_NAMES:
            for batch_size in BATCH_SIZES:
                results[(optimizer, model, batch_size)] = train_minibatch(
                    model,
                    DATA_X,
                    DATA_Y,
                    optimizer=optimizer,
                    batch_size=batch_size,
                    epochs=EPOCHS,
                    seed=SEED,
                    **settings,
                )

    save_summary(results)
    save_history(results)
    plot_optimizers(results)

    print("Сравнение оптимизаторов при B = 4:")
    for model in MODEL_NAMES:
        for optimizer in OPTIMIZER_SETTINGS:
            result = results[(optimizer, model, REPRESENTATIVE_BATCH)]
            metrics = regression_metrics(result.parameters, DATA_X, DATA_Y, model)
            print(
                f"  {model:<10} {optimizer:<9} SSE={metrics.sse:.6f} "
                f"RMSE={metrics.rmse:.6f}"
            )


if __name__ == "__main__":
    main()
