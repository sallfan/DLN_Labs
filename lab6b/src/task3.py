from __future__ import annotations

import math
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
    regression_metrics,
    save_table_csv,
    train_minibatch,
)

LAB_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_DIR / "results"
PICS_DIR = LAB_DIR / "pics"
BATCH_SIZES = (1, 2, 3, 4, 6, 12)
EPOCHS = 1000
LEARNING_RATE = 0.01
SEED = 42


def batches_per_epoch(batch_size: int) -> int:
    return math.ceil(len(DATA_Y) / batch_size)


def save_history(
    results: dict[tuple[str, int], TrainingResult],
    history_rows: list[list[str | int | float]],
) -> None:
    save_table_csv(
        RESULTS_DIR / "task3_history.csv",
        [
            "model",
            "batch_size",
            "epoch",
            "updates",
            "data_loss_sum",
            "objective",
        ],
        history_rows,
    )


def save_summary(
    results: dict[tuple[str, int], TrainingResult],
) -> None:
    rows: list[list[str | int | float]] = []
    for model in MODEL_NAMES:
        for batch_size in BATCH_SIZES:
            result = results[(model, batch_size)]
            metrics = regression_metrics(result.parameters, DATA_X, DATA_Y, model)
            rows.append(
                [
                    model,
                    batch_size,
                    EPOCHS,
                    result.updates,
                    LEARNING_RATE,
                    format_number(metrics.sse),
                    format_number(metrics.mse),
                    format_number(metrics.rmse),
                    format_number(metrics.r_squared),
                ]
            )
    save_table_csv(
        RESULTS_DIR / "task3_results.csv",
        [
            "model",
            "batch_size",
            "epochs",
            "updates",
            "learning_rate",
            "sse",
            "mse",
            "rmse",
            "r_squared",
        ],
        rows,
    )


def plot_batches(results: dict[tuple[str, int], TrainingResult]) -> None:
    colors = plt.cm.tab10(np.linspace(0.0, 0.9, len(BATCH_SIZES)))
    figure, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for column, model in enumerate(MODEL_NAMES):
        top_axis = axes[0, column]
        bottom_axis = axes[1, column]
        for color, batch_size in zip(colors, BATCH_SIZES):
            result = results[(model, batch_size)]
            epochs = np.arange(1, len(result.objective) + 1)
            updates = epochs * batches_per_epoch(batch_size)
            label = f"B = {batch_size}"
            top_axis.semilogy(
                epochs,
                result.objective,
                color=color,
                linewidth=1.2,
                label=label,
            )
            bottom_axis.semilogy(
                updates,
                result.objective,
                color=color,
                linewidth=1.2,
                label=label,
            )
        top_axis.set_title(f"{MODEL_LABELS[model]}: по эпохам")
        top_axis.set_xlabel("Эпоха")
        top_axis.set_ylabel("Объектив (среднее)")
        top_axis.grid(alpha=0.3, which="both")
        bottom_axis.set_title(f"{MODEL_LABELS[model]}: по обновлениям")
        bottom_axis.set_xlabel("Число обновлений параметров")
        bottom_axis.set_ylabel("Объектив (среднее)")
        bottom_axis.grid(alpha=0.3, which="both")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(BATCH_SIZES),
        bbox_to_anchor=(0.5, 0.01),
    )
    figure.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    figure.savefig(PICS_DIR / "task3_sgd_batches.png", dpi=150)
    plt.close(figure)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PICS_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[tuple[str, int], TrainingResult] = {}
    history_rows: list[list[str | int | float]] = []

    for model in MODEL_NAMES:
        for batch_size in BATCH_SIZES:
            result = train_minibatch(
                model,
                DATA_X,
                DATA_Y,
                optimizer="sgd",
                batch_size=batch_size,
                epochs=EPOCHS,
                learning_rate=LEARNING_RATE,
                seed=SEED,
            )
            results[(model, batch_size)] = result
            per_epoch = batches_per_epoch(batch_size)
            for epoch_index in range(0, EPOCHS, 10):
                history_rows.append(
                    [
                        model,
                        batch_size,
                        epoch_index + 1,
                        (epoch_index + 1) * per_epoch,
                        f"{result.data_loss_sum[epoch_index]:.10f}",
                        f"{result.objective[epoch_index]:.10f}",
                    ]
                )
            history_rows.append(
                [
                    model,
                    batch_size,
                    EPOCHS,
                    result.updates,
                    f"{result.data_loss_sum[-1]:.10f}",
                    f"{result.objective[-1]:.10f}",
                ]
            )

    save_history(results, history_rows)
    save_summary(results)
    plot_batches(results)

    print("Стохастический градиентный спуск:")
    for model in MODEL_NAMES:
        for batch_size in BATCH_SIZES:
            result = results[(model, batch_size)]
            metrics = regression_metrics(result.parameters, DATA_X, DATA_Y, model)
            print(
                f"  {model:<10} B={batch_size:>2} SSE={metrics.sse:.6f} "
                f"RMSE={metrics.rmse:.6f} updates={result.updates}"
            )


if __name__ == "__main__":
    main()
