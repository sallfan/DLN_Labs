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

from src.common import save_table_csv

LAB_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_DIR / "results"
PICS_DIR = LAB_DIR / "pics"
LEFT = 0.0
RIGHT = 1.0
TOLERANCE = 1e-12
MAX_ITERATIONS = 200


def function(z: float | npt.NDArray[np.float64]) -> float | npt.NDArray[np.float64]:
    return (
        1.0
        - 0.5 * np.exp(-10.0 * (z - 0.65) ** 2)
        - 0.45 * np.exp(-50.0 * (z - 0.35) ** 2)
    )


def derivative(z: float) -> float:
    return float(
        10.0 * (z - 0.65) * math.exp(-10.0 * (z - 0.65) ** 2)
        + 45.0 * (z - 0.35) * math.exp(-50.0 * (z - 0.35) ** 2)
    )


def golden_section_minimum(
    left: float,
    right: float,
    tolerance: float = TOLERANCE,
    max_iterations: int = MAX_ITERATIONS,
) -> tuple[float, float, int, float]:
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    first = right - ratio * (right - left)
    second = left + ratio * (right - left)
    first_value = float(function(first))
    second_value = float(function(second))
    iterations = 0

    for iterations in range(1, max_iterations + 1):
        if right - left <= tolerance:
            break
        if first_value > second_value:
            left = first
            first = second
            first_value = second_value
            second = left + ratio * (right - left)
            second_value = float(function(second))
        else:
            right = second
            second = first
            second_value = first_value
            first = right - ratio * (right - left)
            first_value = float(function(first))

    minimum = 0.5 * (left + right)
    return minimum, float(function(minimum)), iterations, right - left


def bisection_root(
    left: float,
    right: float,
    tolerance: float = TOLERANCE,
    max_iterations: int = MAX_ITERATIONS,
) -> tuple[float, int]:
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        middle = 0.5 * (left + right)
        value = derivative(middle)
        if abs(value) <= 1e-14 or right - left <= tolerance:
            return middle, iterations
        if value < 0.0:
            left = middle
        else:
            right = middle
    return 0.5 * (left + right), iterations


def save_results(
    golden_x: float,
    golden_value: float,
    golden_iterations: int,
    interval_width: float,
    bisection_x: float,
    bisection_iterations: int,
) -> None:
    save_table_csv(
        RESULTS_DIR / "task1_minimum.csv",
        [
            "method",
            "left",
            "right",
            "x_min",
            "f_min",
            "iterations",
            "interval_width",
        ],
        [
            [
                "golden_section",
                LEFT,
                RIGHT,
                f"{golden_x:.12f}",
                f"{golden_value:.12f}",
                golden_iterations,
                f"{interval_width:.3e}",
            ],
            [
                "derivative_bisection",
                0.3,
                0.45,
                f"{bisection_x:.12f}",
                f"{float(function(bisection_x)):.12f}",
                bisection_iterations,
                "",
            ],
        ],
    )


def plot_function(
    minimum_x: float,
    minimum_value: float,
) -> None:
    grid = np.linspace(-0.2, 1.2, 1000)
    values = function(grid)
    PICS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8.5, 5.5))
    plt.plot(grid, values, color="tab:blue", linewidth=2.0, label="f(z)")
    plt.scatter(
        [minimum_x],
        [minimum_value],
        color="tab:red",
        s=60,
        zorder=3,
        label=f"Минимум: z = {minimum_x:.6f}",
    )
    plt.axvline(minimum_x, color="tab:red", linestyle="--", linewidth=1.0)
    plt.axhline(minimum_value, color="tab:red", linestyle="--", linewidth=1.0)
    plt.xlabel("z")
    plt.ylabel("f(z)")
    plt.title("График функции f(z) и точка минимума")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PICS_DIR / "task1_function.png", dpi=150)
    plt.close()


def main() -> None:
    golden_x, golden_value, golden_iterations, width = golden_section_minimum(
        LEFT,
        RIGHT,
    )
    bisection_x, bisection_iterations = bisection_root(0.3, 0.45)
    save_results(
        golden_x,
        golden_value,
        golden_iterations,
        width,
        bisection_x,
        bisection_iterations,
    )
    plot_function(golden_x, golden_value)
    print("Метод золотого сечения:")
    print(f"  z* = {golden_x:.12f}")
    print(f"  f(z*) = {golden_value:.12f}")
    print(f"  итераций = {golden_iterations}")
    print("Проверка по корню производной:")
    print(f"  z* = {bisection_x:.12f}")
    print(f"  f(z*) = {float(function(bisection_x)):.12f}")
    print(f"  итераций = {bisection_iterations}")


if __name__ == "__main__":
    main()
