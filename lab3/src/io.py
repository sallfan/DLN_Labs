from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import numpy.typing as npt


def load_lipo_csv(
    path: str | Path,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    list[str],
    list[str],
]:
    with open(path, "r", encoding="utf-8-sig", newline="") as csv_file:
        rows = list(csv.reader(csv_file))

    header = [cell.strip() for cell in rows[0]]
    substances: list[str] = []
    values: list[list[float]] = []
    for row in rows[1:]:
        if not row:
            continue
        substances.append(row[0].strip())
        values.append([float(cell) for cell in row[1:]])

    data = np.array(values, dtype=np.float64)
    y = data[:, 0]
    x = data[:, 1:]
    features = header[2:]
    return x, y, substances, features


def save_coefficients_csv(
    path: str | Path,
    terms: list[str],
    coefficients: npt.NDArray[np.float64],
    std_errors: npt.NDArray[np.float64],
    t_statistics: npt.NDArray[np.float64],
    ci_low: npt.NDArray[np.float64],
    ci_high: npt.NDArray[np.float64],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ["term", "coefficient", "std_error", "t_statistic", "ci_low", "ci_high"]
        )
        for term, coefficient, error, t_stat, low, high in zip(
            terms, coefficients, std_errors, t_statistics, ci_low, ci_high
        ):
            writer.writerow(
                [
                    term,
                    f"{coefficient:.6f}",
                    f"{error:.6f}",
                    f"{t_stat:.4f}",
                    f"{low:.6f}",
                    f"{high:.6f}",
                ]
            )


def save_residuals_csv(
    path: str | Path,
    substances: list[str],
    y: npt.NDArray[np.float64],
    predicted: npt.NDArray[np.float64],
    residuals: npt.NDArray[np.float64],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["substance", "logP", "predicted", "residual"])
        for name, actual, fitted, residual in zip(
            substances, y, predicted, residuals
        ):
            writer.writerow(
                [
                    name,
                    f"{actual:.6f}",
                    f"{fitted:.6f}",
                    f"{residual:.6f}",
                ]
            )


def save_summary_csv(path: str | Path, summary: dict[str, float | int]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["metric", "value"])
        for name, value in summary.items():
            writer.writerow([name, value])
