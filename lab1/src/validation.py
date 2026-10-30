import numpy as np
import numpy.typing as npt

from exceptions import InvalidAccuracyError, InvalidMatrixError


def validate_matrix(
        matrix: npt.ArrayLike,
) -> None:
    try:
        array: npt.NDArray = np.asarray(matrix)
    except (TypeError, ValueError) as error:
        raise InvalidMatrixError(
            "Matrix must be a rectangular numeric array."
        ) from error

    if array.ndim != 2:
        raise InvalidMatrixError("Matrix must be two-dimensional.")

    if array.shape[0] <= 1:
        raise InvalidMatrixError("Matrix size must be greater than 1.")

    if array.shape[0] != array.shape[1]:
        raise InvalidMatrixError("Matrix must be square.")

    if not np.issubdtype(array.dtype, np.number):
        raise InvalidMatrixError("Matrix must contain only numbers.")

    if np.iscomplexobj(array):
        raise InvalidMatrixError("Matrix must contain real numbers.")

    try:
        array = array.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise InvalidMatrixError(
            "Matrix cannot be represented using float64."
        ) from error

    if not np.all(np.isfinite(array)):
        raise InvalidMatrixError("Matrix must contain finite numbers.")

    if not np.allclose(array, array.T):
        raise InvalidMatrixError("Matrix must be symmetric.")


def validate_accuracy(accuracy: int | float) -> None:
    if isinstance(accuracy, (bool, np.bool_)):
        raise InvalidAccuracyError("Accuracy must be a number.")

    if not isinstance(accuracy, (int, float, np.integer, np.floating)):
        raise InvalidAccuracyError("Accuracy must be a number.")

    if not np.isfinite(accuracy) or accuracy <= 0:
        raise InvalidAccuracyError("Accuracy must be finite and greater than zero.")
