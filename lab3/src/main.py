from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.graph import (
    plot_coefficients,
    plot_predicted_vs_actual,
    plot_residuals,
    plot_residuals_histogram,
)
from src.io import (
    load_lipo_csv,
    save_coefficients_csv,
    save_residuals_csv,
    save_summary_csv,
)
from src.squares import least_squares

LAB_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = LAB_DIR / "lipo.csv"
PICS_DIR = LAB_DIR / "pics"
RESULTS_DIR = LAB_DIR / "results"


def main() -> None:
    x, y, substances, features = load_lipo_csv(DATA_PATH)
    terms = ["intercept", *features]

    result = least_squares(x, y)
    predicted = y - result.residuals

    print(f"Число наблюдений: {len(y)}")
    print(f"Число регрессоров: {x.shape[1]}")
    print(f"Дисперсия ошибки s^2: {result.variance:.6f}")
    print(f"Стандартная ошибка регрессии s: {result.std_error:.6f}")
    print(f"Коэффициент детерминации R^2: {result.r_squared:.6f}")
    print(f"Критическое значение t: {result.t_critical:.6f}")
    print()
    print(
        f"{'term':<12}{'b':>12}{'se':>12}{'t':>10}{'ci_low':>12}{'ci_high':>12}"
    )
    for term, coefficient, error, t_stat, low, high in zip(
        terms,
        result.coefficients,
        result.std_errors,
        result.t_statistics,
        result.ci_low,
        result.ci_high,
    ):
        print(
            f"{term:<12}{coefficient:>12.6f}{error:>12.6f}"
            f"{t_stat:>10.4f}{low:>12.6f}{high:>12.6f}"
        )

    save_coefficients_csv(
        RESULTS_DIR / "coefficients.csv",
        terms,
        result.coefficients,
        result.std_errors,
        result.t_statistics,
        result.ci_low,
        result.ci_high,
    )
    save_residuals_csv(
        RESULTS_DIR / "residuals.csv",
        substances,
        y,
        predicted,
        result.residuals,
    )
    save_summary_csv(
        RESULTS_DIR / "summary.csv",
        {
            "n_observations": len(y),
            "n_regressors": x.shape[1],
            "variance": result.variance,
            "std_error": result.std_error,
            "r_squared": result.r_squared,
        },
    )

    plot_predicted_vs_actual(y, predicted, PICS_DIR / "predicted_vs_actual.png")
    plot_residuals(predicted, result.residuals, PICS_DIR / "residuals_vs_predicted.png")
    plot_residuals_histogram(result.residuals, PICS_DIR / "residuals_histogram.png")
    plot_coefficients(
        terms,
        result.coefficients,
        result.ci_low,
        result.ci_high,
        PICS_DIR / "coefficients_ci.png",
    )


if __name__ == "__main__":
    main()
