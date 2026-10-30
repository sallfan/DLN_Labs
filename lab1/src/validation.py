import numpy as np

from exceptions import InvalidAccuracyError, InvalidMatrixError


def validate_matrix(matrix):
    try:
        matrix = np.asarray(matrix)
    except (TypeError, ValueError) as error:
        raise InvalidMatrixError(
            "Matrix must be a rectangular numeric array."
        ) from error

    if matrix.ndim != 2:
        raise InvalidMatrixError("Matrix must be two-dimensional.")

    if matrix.shape[0] <= 1:
        raise InvalidMatrixError("Matrix size must be greater than 1.")

    if matrix.shape[0] != matrix.shape[1]:
        raise InvalidMatrixError("Matrix must be square.")

    if not np.issubdtype(matrix.dtype, np.number):
        raise InvalidMatrixError("Matrix must contain only numbers.")

    if np.iscomplexobj(matrix):
        raise InvalidMatrixError("Matrix must contain real numbers.")

    try:
        matrix = matrix.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise InvalidMatrixError(
            "Matrix cannot be represented using float64."
        ) from error

    if not np.all(np.isfinite(matrix)):
        raise InvalidMatrixError("Matrix must contain finite numbers.")

    if not np.allclose(matrix, matrix.T):
        raise InvalidMatrixError("Matrix must be symmetric.")

    return matrix


def validate_accuracy(accuracy):
    if isinstance(accuracy, (bool, np.bool_)):
        raise InvalidAccuracyError("Accuracy must be a number.")

    if not isinstance(accuracy, (int, float, np.integer, np.floating)):
        raise InvalidAccuracyError("Accuracy must be a number.")

    if not np.isfinite(accuracy) or accuracy <= 0:
        raise InvalidAccuracyError("Accuracy must be finite and greater than zero.")

    return float(accuracy)
