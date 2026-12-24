from __future__ import annotations

import csv
from collections.abc import Sequence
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


def save_table_csv(
    path: str | Path,
    headers: Sequence[str],
    rows: Sequence[Sequence[str | int | float]],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(headers)
        for row in rows:
            writer.writerow(row)


def save_predictions_csv(
    path: str | Path,
    substances: list[str],
    y: npt.NDArray[np.float64],
    predicted: npt.NDArray[np.float64],
    residuals: npt.NDArray[np.float64],
) -> None:
    rows = [
        [
            name,
            f"{actual:.6f}",
            f"{fitted:.6f}",
            f"{residual:.6f}",
        ]
        for name, actual, fitted, residual in zip(
            substances, y, predicted, residuals
        )
    ]
    save_table_csv(
        path,
        ["substance", "logP", "predicted", "residual"],
        rows,
    )
