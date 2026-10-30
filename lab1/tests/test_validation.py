import numpy as np
import pytest

from exceptions import InvalidMatrixError, InvalidAccuracyError
from validation import validate_matrix, validate_accuracy


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[1.0, 2.0], [2.0, 3.0]]),
        np.array([[1, 2], [2, 3]]),
        [[1, 2], [2, 3]],
        np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]),
    ],
)
def test_validate_matrix_valid(matrix):
    validate_matrix(matrix)


@pytest.mark.parametrize(
    "matrix",
    [
        [[1, 2], [3]],
        [1, 2, 3],
        [[[1, 2], [3, 4]]],
        [[1]],
        [[1, 2], [3, 4], [5, 6]],
        [["a", "b"], ["b", "c"]],
        [[1 + 2j, 0], [0, 1]],
        [[1, np.nan], [np.nan, 1]],
        [[1, np.inf], [np.inf, 1]],
        [[1, 2], [3, 4]],
    ],
)
def test_validate_matrix_invalid(matrix):
    with pytest.raises(InvalidMatrixError):
        validate_matrix(matrix)


def test_validate_matrix_float64_overflow():
    matrix = [
        [1, 0],
        [0, 10**400],
    ]

    with pytest.raises(InvalidMatrixError):
        validate_matrix(matrix)


@pytest.mark.parametrize(
    "accuracy",
    [
        1,
        0.1,
        1e-10,
        np.float64(1e-5),
        np.int64(10),
    ],
)
def test_validate_accuracy_valid(accuracy):
    validate_accuracy(accuracy)


@pytest.mark.parametrize(
    "accuracy",
    [
        0,
        -1,
        -0.1,
        np.inf,
        -np.inf,
        np.nan,
        True,
        False,
        np.bool_(True),
        "0.001",
        None,
        [],
        complex(1, 2),
    ],
)
def test_validate_accuracy_invalid(accuracy):
    with pytest.raises(InvalidAccuracyError):
        validate_accuracy(accuracy)
