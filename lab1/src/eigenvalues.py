import numpy as np
import numpy.typing as npt

from exceptions import ConvergenceError, NumericalError
from validation import validate_accuracy, validate_matrix

MAX_ITERATIONS: int = 100_000


def get_eigenvalues(
    matrix: npt.NDArray[np.float64],
    accuracy: float,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    np.float64,
]:
    """
    Calculate the eigenvalues and eigenvectors of a real symmetric matrix
    using the Jacobi eigenvalue algorithm.

    Args:
        matrix: A square, real-valued symmetric matrix.
        accuracy: A positive tolerance used as the convergence criterion.

    Returns:
        A tuple containing:
            - A matrix whose diagonal elements approximate the eigenvalues.
            - A matrix whose columns are the corresponding eigenvectors.
            - The final sum of squares of the off-diagonal elements.

    Raises:
        InvalidMatrixError: If the input matrix is invalid.
        InvalidAccuracyError: If the accuracy value is invalid.
        ConvergenceError: If the algorithm fails to converge within the maximum number of iterations.
        NumericalError: If numerical instability is detected.
    """
    # Validation
    validate_matrix(matrix)
    validate_accuracy(accuracy)

    # Init state
    current_eigenvalues: npt.NDArray[np.float64] = np.copy(matrix)
    current_eigenvectors: npt.NDArray[np.float64] = np.eye(matrix.shape[1])
    current_squares_sum: np.float64 = np.sum(current_eigenvalues**2) - np.sum(
        np.diag(current_eigenvalues) ** 2
    )

    # Main calculation loop
    iterations: int = 0
    while True:
        if current_squares_sum < accuracy:
            return current_eigenvalues, current_eigenvectors, current_squares_sum
        for pivot_row in range(matrix.shape[0] - 1):
            for pivot_column in range(pivot_row + 1, matrix.shape[1]):

                if iterations >= MAX_ITERATIONS:
                    raise ConvergenceError("Maximum number of iterations exceeded.")

                pivot_value: np.float64 = current_eigenvalues[pivot_row, pivot_column]

                if pivot_value == 0:
                    continue

                iterations += 1

                pivot_diagonal_values: list[np.float64] = [
                    current_eigenvalues[pivot_row, pivot_row],
                    current_eigenvalues[pivot_column, pivot_column],
                ]

                rotation_parameter: np.float64 = (
                    pivot_diagonal_values[1] - pivot_diagonal_values[0]
                ) / (2 * pivot_value)

                rotation_angle_tangent: np.float64 = 1 / (
                    rotation_parameter
                    + np.sqrt(rotation_parameter**2 + 1)
                    * (1 if rotation_parameter >= 0 else -1)
                )

                rotation_angle_cos: np.float64 = 1 / np.sqrt(
                    1 + rotation_angle_tangent**2
                )

                rotation_angle_sin: np.float64 = (
                    rotation_angle_tangent * rotation_angle_cos
                )

                # Next state calculation
                next_eigenvalues: npt.NDArray[np.float64] = np.copy(current_eigenvalues)
                next_eigenvectors: npt.NDArray[np.float64] = np.copy(
                    current_eigenvectors
                )

                next_eigenvalues[pivot_row, pivot_column] = 0
                next_eigenvalues[pivot_column, pivot_row] = 0

                next_eigenvalues[pivot_row, pivot_row] -= (
                    pivot_value * rotation_angle_tangent
                )
                next_eigenvalues[pivot_column, pivot_column] += (
                    pivot_value * rotation_angle_tangent
                )

                for r in range(matrix.shape[0]):
                    if r != pivot_row and r != pivot_column:
                        next_eigenvalues[r, pivot_row] -= rotation_angle_sin * (
                            current_eigenvalues[r, pivot_column]
                            + rotation_angle_sin
                            / (1 + rotation_angle_cos)
                            * current_eigenvalues[r, pivot_row]
                        )
                        next_eigenvalues[pivot_row, r] = next_eigenvalues[r, pivot_row]
                        next_eigenvalues[r, pivot_column] += rotation_angle_sin * (
                            current_eigenvalues[r, pivot_row]
                            - rotation_angle_sin
                            / (1 + rotation_angle_cos)
                            * current_eigenvalues[r, pivot_column]
                        )
                        next_eigenvalues[pivot_column, r] = next_eigenvalues[
                            r, pivot_column
                        ]

                    next_eigenvectors[r, pivot_row] = (
                        current_eigenvectors[r, pivot_row] * rotation_angle_cos
                        - current_eigenvectors[r, pivot_column] * rotation_angle_sin
                    )
                    next_eigenvectors[r, pivot_column] = (
                        current_eigenvectors[r, pivot_row] * rotation_angle_sin
                        + current_eigenvectors[r, pivot_column] * rotation_angle_cos
                    )

                next_squares_sum: np.float64 = current_squares_sum - 2 * pivot_value**2

                if not np.isfinite(next_squares_sum):
                    raise NumericalError("Numerical instability detected.")

                if next_squares_sum < accuracy:
                    return next_eigenvalues, next_eigenvectors, next_squares_sum
                else:
                    current_squares_sum = next_squares_sum
                    current_eigenvalues = next_eigenvalues
                    current_eigenvectors = next_eigenvectors
