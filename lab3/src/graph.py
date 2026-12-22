from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt


def _prepare_path(path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def plot_predicted_vs_actual(
    y: npt.NDArray[np.float64],
    predicted: npt.NDArray[np.float64],
    path: str | Path,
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
    plt.title("Предсказанные и экспериментальные значения logP")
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


def plot_coefficients(
    terms: list[str],
    coefficients: npt.NDArray[np.float64],
    ci_low: npt.NDArray[np.float64],
    ci_high: npt.NDArray[np.float64],
    path: str | Path,
) -> None:
    output = _prepare_path(path)
    positions = np.arange(len(terms))
    errors = np.vstack((coefficients - ci_low, ci_high - coefficients))

    plt.figure(figsize=(9, 8))
    plt.errorbar(
        coefficients,
        positions,
        xerr=errors,
        fmt="o",
        color="tab:blue",
        ecolor="tab:blue",
        capsize=3,
    )
    plt.axvline(0.0, color="black", linestyle="--", linewidth=1)
    plt.yticks(positions, terms)
    plt.gca().invert_yaxis()
    plt.xlabel("Коэффициент")
    plt.title("Коэффициенты регрессии с 95% доверительными интервалами")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()
