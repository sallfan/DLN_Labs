import numpy as np

from exceptions import ConvergenceError, NumericalError
from validation import validate_accuracy, validate_matrix

MAX_ITERATIONS = 100_000


def get_eigenvalues(matrix, accuracy):
    # Validation
    validate_matrix(matrix)
    validate_accuracy(accuracy)

    # Init state
    current_eigenvalues = np.copy(matrix)
    current_eigenvectors = np.eye(matrix.shape[1])
    current_squares_sum = np.sum(current_eigenvalues**2) - np.sum(
        np.diag(current_eigenvalues) ** 2
    )

    # Main calculation loop
    iterations = 0
    while True:
        for pivot_row in range(matrix.shape[0] - 1):
            for pivot_column in range(pivot_row + 1, matrix.shape[1]):

                if iterations >= MAX_ITERATIONS:
                    raise ConvergenceError("Maximum number of iterations exceeded.")

                pivot_value = current_eigenvalues[pivot_row, pivot_column]

                if pivot_value == 0:
                    continue

                iterations += 1

                pivot_diagonal_values = [
                    current_eigenvalues[pivot_row, pivot_row],
                    current_eigenvalues[pivot_column, pivot_column],
                ]

                rotation_parameter = (
                    pivot_diagonal_values[1] - pivot_diagonal_values[0]
                ) / (2 * pivot_value)

                rotation_angle_tangent = 1 / (
                    rotation_parameter
                    + np.sqrt(rotation_parameter**2 + 1)
                    * (1 if rotation_parameter >= 0 else -1)
                )

                rotation_angle_cos = 1 / np.sqrt(1 + rotation_angle_tangent**2)

                rotation_angle_sin = rotation_angle_tangent * rotation_angle_cos

                # Next state calculation
                next_eigenvalues = np.copy(current_eigenvalues)
                next_eigenvectors = np.copy(current_eigenvectors)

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

                next_squares_sum = current_squares_sum - 2 * pivot_value**2

                if not np.isfinite(next_squares_sum):
                    raise NumericalError("Numerical instability detected.")

                if next_squares_sum < accuracy:
                    return next_eigenvalues, next_eigenvectors, next_squares_sum
                else:
                    current_squares_sum = next_squares_sum
                    current_eigenvalues = next_eigenvalues
                    current_eigenvectors = next_eigenvectors
