from __future__ import annotations

import csv
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LAB_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_DIR / "results"
PICS_DIR = LAB_DIR / "pics"
PRECISION = 100
VALUES = (Decimal("-3"), Decimal("1"), Decimal("100"), Decimal("5"), Decimal("-1"))


def softmax_and_jacobian(
    values: tuple[Decimal, ...],
    precision: int = PRECISION,
) -> tuple[list[Decimal], list[list[Decimal]]]:
    with localcontext() as context:
        context.prec = precision
        exponentials = [value.exp() for value in values]
        total = sum(exponentials, Decimal(0))
        probabilities = [value / total for value in exponentials]
        jacobian = [
            [
                probabilities[row]
                * ((Decimal(1) if row == column else Decimal(0)) - probabilities[column])
                for column in range(len(values))
            ]
            for row in range(len(values))
        ]
    return probabilities, jacobian


def format_decimal(value: Decimal, digits: int = 6) -> str:
    return f"{value:.{digits}e}"


def save_results(
    probabilities: list[Decimal],
    jacobian: list[list[Decimal]],
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(
        RESULTS_DIR / "task3_jacobian.csv",
        "w",
        encoding="utf-8",
        newline="",
    ) as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["i", "j", "derivative", "value"])
        for row_index, row in enumerate(jacobian, start=1):
            for column_index, value in enumerate(row, start=1):
                writer.writerow(
                    [
                        row_index,
                        column_index,
                        f"dy{row_index}/dz{column_index}",
                        format_decimal(value),
                    ]
                )

    with open(
        RESULTS_DIR / "task3_softmax.csv",
        "w",
        encoding="utf-8",
        newline="",
    ) as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["i", "z", "y"])
        for index, (value, probability) in enumerate(
            zip(VALUES, probabilities),
            start=1,
        ):
            writer.writerow([index, str(value), format_decimal(probability)])


def plot_results(
    probabilities: list[Decimal],
    jacobian: list[list[Decimal]],
) -> None:
    PICS_DIR.mkdir(parents=True, exist_ok=True)
    labels = [f"y{i}" for i in range(1, len(VALUES) + 1)]
    probability_values = np.array(
        [float(value) for value in probabilities],
        dtype=np.float64,
    )
    jacobian_values = np.array(
        [[float(value) for value in row] for row in jacobian],
        dtype=np.float64,
    )

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
    axes[0].bar(labels, probability_values, color=colors, edgecolor="black")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Вероятность (логарифмическая шкала)")
    axes[0].set_title("Результат softmax")
    axes[0].grid(axis="y", alpha=0.3, which="both")

    magnitude = np.abs(jacobian_values)
    exponent = np.log10(magnitude)
    image = axes[1].imshow(exponent, cmap="viridis", aspect="auto")
    axes[1].set_xticks(range(len(VALUES)), labels)
    axes[1].set_yticks(range(len(VALUES)), labels)
    axes[1].set_xlabel("j")
    axes[1].set_ylabel("i")
    axes[1].set_title("lg |∂yᵢ/∂zⱼ|")
    for row in range(len(VALUES)):
        for column in range(len(VALUES)):
            axes[1].text(
                column,
                row,
                f"{exponent[row, column]:.1f}",
                ha="center",
                va="center",
                color="white" if exponent[row, column] < -43 else "black",
                fontsize=8,
            )
    figure.colorbar(image, ax=axes[1], label="lg |∂yᵢ/∂zⱼ|")
    figure.tight_layout()
    figure.savefig(PICS_DIR / "task3_softmax_jacobian.png", dpi=150)
    plt.close(figure)


def main() -> None:
    probabilities, jacobian = softmax_and_jacobian(VALUES)
    save_results(probabilities, jacobian)
    plot_results(probabilities, jacobian)

    print("Вероятности softmax:")
    for index, (value, probability) in enumerate(
        zip(VALUES, probabilities),
        start=1,
    ):
        print(f"  y{index} = {format_decimal(probability)}")
    print("Матрица производных:")
    for row in jacobian:
        print("  " + " ".join(format_decimal(value, 4) for value in row))


if __name__ == "__main__":
    main()
