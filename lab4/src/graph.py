from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from src.network import RegressionMetrics, TrainingHistory


def _prepare_path(path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def plot_loss_curves(
    constant_histories: dict[int, TrainingHistory],
    decay_histories: dict[int, TrainingHistory],
    path: str | Path,
) -> None:
    output = _prepare_path(path)
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=False)
    panels = (
        (axes[0], constant_histories, "Постоянная скорость обучения"),
        (axes[1], decay_histories, "Убывающая скорость обучения"),
    )
    for axis, histories, title in panels:
        for hidden_size in sorted(histories):
            loss = histories[hidden_size].losses
            iterations = np.arange(1, len(loss) + 1)
            axis.semilogy(iterations, loss, label=f"h = {hidden_size}", linewidth=1.2)
        axis.set_title(title)
        axis.set_xlabel("Итерация")
        axis.set_ylabel("MSE")
        axis.grid(alpha=0.3, which="both")
        axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_iterations(
    hidden_sizes: Sequence[int],
    constant_iterations: Sequence[int],
    constant_converged: Sequence[bool],
    decay_iterations: Sequence[int],
    decay_converged: Sequence[bool],
    max_iterations: int,
    path: str | Path,
) -> None:
    output = _prepare_path(path)
    positions = np.arange(len(hidden_sizes))
    width = 0.36
    figure, axis = plt.subplots(figsize=(9, 5.5))
    bars_constant = axis.bar(
        positions - width / 2,
        constant_iterations,
        width,
        label="Постоянная скорость",
        color="tab:blue",
    )
    bars_decay = axis.bar(
        positions + width / 2,
        decay_iterations,
        width,
        label="Убывающая скорость",
        color="tab:orange",
    )
    for bars, flags in (
        (bars_constant, constant_converged),
        (bars_decay, decay_converged),
    ):
        for bar, converged in zip(bars, flags):
            if not converged:
                bar.set_hatch("//")
            bar.set_edgecolor("black")
    axis.axhline(
        max_iterations,
        color="tab:red",
        linestyle="--",
        linewidth=1,
        label="Лимит итераций",
    )
    axis.set_xticks(positions, [str(value) for value in hidden_sizes])
    axis.set_xlabel("Число нейронов скрытого слоя h")
    axis.set_ylabel("Число итераций")
    axis.set_title("Итерации до сходимости (штриховка — лимит достигнут)")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_predicted_vs_actual(
    y: npt.NDArray[np.float64],
    predicted: npt.NDArray[np.float64],
    path: str | Path,
    title: str = "Предсказанные и экспериментальные значения logP",
) -> None:
    output = _prepare_path(path)
    lower = min(float(y.min()), float(predicted.min()))
    upper = max(float(y.max()), float(predicted.max()))
    line = np.linspace(lower, upper, 100)

    plt.figure(figsize=(7, 6))
    plt.scatter(y, predicted, color="tab:blue", label="Данные")
    plt.plot(line, line, color="tab:red", linestyle="--", label="y = x")
    plt.xlabel("Экспериментальные значения logP")
    plt.ylabel("Предсказанные значения logP")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()


def plot_residuals(
    predicted: npt.NDArray[np.float64],
    residuals: npt.NDArray[np.float64],
    path: str | Path,
) -> None:
    output = _prepare_path(path)
    plt.figure(figsize=(7, 6))
    plt.scatter(predicted, residuals, color="tab:green")
    plt.axhline(0.0, color="black", linestyle="--")
    plt.xlabel("Предсказанные значения logP")
    plt.ylabel("Остатки e")
    plt.title("Остатки от предсказанных значений")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()


def plot_residuals_histogram(
    residuals: npt.NDArray[np.float64],
    path: str | Path,
) -> None:
    output = _prepare_path(path)
    mean = float(residuals.mean())
    std = float(residuals.std(ddof=1))
    grid = np.linspace(float(residuals.min()), float(residuals.max()), 200)
    normal_density = np.exp(-0.5 * ((grid - mean) / std) ** 2) / (
        std * np.sqrt(2.0 * np.pi)
    )

    plt.figure(figsize=(7, 6))
    plt.hist(
        residuals,
        bins=15,
        density=True,
        alpha=0.6,
        edgecolor="black",
        label="Гистограмма остатков",
    )
    plt.plot(grid, normal_density, color="tab:red", label="Нормальное распределение")
    plt.xlabel("Остатки e")
    plt.ylabel("Плотность")
    plt.title("Распределение остатков")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()


def plot_model_comparison(
    hidden_sizes: Sequence[int],
    manual_train: dict[int, RegressionMetrics],
    sklearn_train: dict[int, RegressionMetrics],
    manual_cv: dict[int, RegressionMetrics],
    sklearn_cv: dict[int, RegressionMetrics],
    ols_r_squared: float,
    ols_rmse: float,
    path: str | Path,
) -> None:
    output = _prepare_path(path)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    series = (
        ("Ручной GD, обучение", manual_train, "o-", "tab:blue"),
        ("sklearn Adam, обучение", sklearn_train, "s--", "tab:orange"),
        ("Ручной GD, CV", manual_cv, "^:", "tab:green"),
        ("sklearn Adam, CV", sklearn_cv, "v-.", "tab:red"),
    )
    for axis, metric_name, ols_value in (
        (axes[0], "r_squared", ols_r_squared),
        (axes[1], "rmse", ols_rmse),
    ):
        for label, values, style, color in series:
            y_values = [getattr(values[h], metric_name) for h in hidden_sizes]
            axis.plot(hidden_sizes, y_values, style, color=color, label=label)
        axis.axhline(
            ols_value,
            color="black",
            linestyle="--",
            linewidth=1,
            label="OLS (lab3)",
        )
        axis.set_xscale("log", base=2)
        axis.set_xticks(list(hidden_sizes), [str(value) for value in hidden_sizes])
        axis.set_xlabel("Число нейронов скрытого слоя h")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)

    axes[0].set_ylabel("R²")
    axes[0].set_title("Коэффициент детерминации")
    axes[1].set_ylabel("RMSE, ед. logP")
    axes[1].set_title("Среднеквадратическая ошибка")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_feature_importance(
    features: Sequence[str],
    importance_share: npt.NDArray[np.float64],
    path: str | Path,
) -> None:
    output = _prepare_path(path)
    order = np.argsort(importance_share)
    sorted_names = [features[index] for index in order]
    sorted_values = importance_share[order]

    figure, axis = plt.subplots(figsize=(9, 8))
    axis.barh(sorted_names, sorted_values, color="tab:purple")
    axis.set_xlabel("Доля вклада, %")
    axis.set_title("Важность дескрипторов (permutation importance)")
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)
