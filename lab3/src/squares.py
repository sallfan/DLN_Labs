from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import numpy.typing as npt


class OLSResult(NamedTuple):
    coefficients: npt.NDArray[np.float64]
    residuals: npt.NDArray[np.float64]
    variance: float
    std_error: float
    r_squared: float
    std_errors: npt.NDArray[np.float64]
    t_statistics: npt.NDArray[np.float64]
    t_critical: float
    ci_low: npt.NDArray[np.float64]
    ci_high: npt.NDArray[np.float64]


def student_t_quantile(probability: float, degrees_of_freedom: int) -> float:
    coefficient = math.gamma((degrees_of_freedom + 1) / 2) / (
        math.sqrt(degrees_of_freedom * math.pi)
        * math.gamma(degrees_of_freedom / 2)
    )

    def cumulative(value: float) -> float:
        if value == 0.0:
            return 0.5
        count = 2000
        grid = np.linspace(0.0, abs(value), count + 1)
        values = coefficient * (1.0 + grid ** 2 / degrees_of_freedom) ** (
            -(degrees_of_freedom + 1) / 2
        )
        step = grid[1] - grid[0]
        integral = step / 3.0 * (
            values[0]
            + values[-1]
            + 4.0 * values[1:-1:2].sum()
            + 2.0 * values[2:-2:2].sum()
        )
        return float(0.5 + integral if value > 0 else 0.5 - integral)

    lower = -100.0
    upper = 100.0
    while upper - lower > 1e-12:
        middle = (lower + upper) / 2.0
        if cumulative(middle) < probability:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2.0


def least_squares(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    confidence: float = 0.95,
) -> OLSResult:
    design = np.column_stack((np.ones(len(x)), x))
    xtx_inverse = np.linalg.inv(design.T @ design)
    coefficients = xtx_inverse @ design.T @ y

    residuals = y - design @ coefficients
    n, parameters = design.shape
    degrees_of_freedom = n - parameters

    rss = float(residuals @ residuals)
    variance = rss / degrees_of_freedom
    std_error = math.sqrt(variance)
    tss = float(((y - y.mean()) ** 2).sum())
    r_squared = 1.0 - rss / tss

    covariance = variance * xtx_inverse
    std_errors = np.sqrt(np.diag(covariance))
    t_statistics = coefficients / std_errors
    t_critical = student_t_quantile(
        1.0 - (1.0 - confidence) / 2.0, degrees_of_freedom
    )
    ci_low = coefficients - t_critical * std_errors
    ci_high = coefficients + t_critical * std_errors

    return OLSResult(
        coefficients=coefficients,
        residuals=residuals,
        variance=variance,
        std_error=std_error,
        r_squared=r_squared,
        std_errors=std_errors,
        t_statistics=t_statistics,
        t_critical=t_critical,
        ci_low=ci_low,
        ci_high=ci_high,
    )
