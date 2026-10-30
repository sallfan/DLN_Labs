import numpy as np
import pytest

import eigenvalues
from eigenvalues import get_eigenvalues
from exceptions import (
    ConvergenceError,
    InvalidAccuracyError,
    InvalidMatrixError,
    NumericalError,
)


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[2.0, 0.0], [0.0, 3.0]]),
        np.array([[4.0, 1.0], [1.0, 3.0]]),
        np.array(
            [
                [4.0, 1.0, 2.0],
                [1.0, 3.0, 0.0],
                [2.0, 0.0, 5.0],
            ]
        ),
        np.array(
            [
                [6.0, 2.0, 1.0],
                [2.0, 3.0, 1.0],
                [1.0, 1.0, 2.0],
            ]
        ),
        np.array(
            [
                [10.0, -2.0, 3.0, 1.0],
                [-2.0, 5.0, 0.0, 2.0],
                [3.0, 0.0, 7.0, -1.0],
                [1.0, 2.0, -1.0, 4.0],
            ]
        ),
    ],
)
def test_get_eigenvalues_correctness(matrix):
    accuracy = 1e-12

    eigenvalues_result, eigenvectors, squares_sum = get_eigenvalues(matrix, accuracy)

    size = matrix.shape[0]

    assert eigenvalues_result.shape == (size, size)
    assert eigenvectors.shape == (size, size)

    assert np.all(np.isfinite(eigenvalues_result))
    assert np.all(np.isfinite(eigenvectors))
    assert np.isfinite(squares_sum)

    assert np.allclose(
        eigenvalues_result,
        np.diag(np.diag(eigenvalues_result)),
        atol=np.sqrt(accuracy),
    )

    assert np.allclose(
        eigenvectors.T @ eigenvectors,
        np.eye(size),
        atol=1e-10,
    )

    reconstructed_matrix = eigenvectors @ eigenvalues_result @ eigenvectors.T

    assert np.allclose(
        reconstructed_matrix,
        matrix,
        atol=1e-10,
    )

    expected_eigenvalues = np.linalg.eigvalsh(matrix)
    actual_eigenvalues = np.sort(np.diag(eigenvalues_result))

    assert np.allclose(
        actual_eigenvalues,
        expected_eigenvalues,
        atol=1e-10,
    )

    assert squares_sum < accuracy


@pytest.mark.parametrize(
    "matrix, expected",
    [
        (
            np.array([[2.0, 0.0], [0.0, 3.0]]),
            [2.0, 3.0],
        ),
        (
            np.array([[2.0, 1.0], [1.0, 2.0]]),
            [1.0, 3.0],
        ),
        (
            np.array(
                [
                    [5.0, 0.0, 0.0],
                    [0.0, 5.0, 0.0],
                    [0.0, 0.0, 5.0],
                ]
            ),
            [5.0, 5.0, 5.0],
        ),
    ],
)
def test_get_eigenvalues_known_results(matrix, expected):
    eigenvalues_result, _, _ = get_eigenvalues(matrix, 1e-12)

    actual_eigenvalues = np.sort(np.diag(eigenvalues_result))

    assert np.allclose(
        actual_eigenvalues,
        expected,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "matrix",
    [
        [[1, 2], [3, 4]],
        [[1]],
        [1, 2],
        [[1, 2], [2]],
        [[1, np.nan], [np.nan, 2]],
    ],
)
def test_get_eigenvalues_invalid_matrix(matrix):
    with pytest.raises(InvalidMatrixError):
        get_eigenvalues(matrix, 1e-5)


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
def test_get_eigenvalues_invalid_accuracy(accuracy):
    matrix = np.array(
        [
            [1.0, 2.0],
            [2.0, 3.0],
        ]
    )

    with pytest.raises(InvalidAccuracyError):
        get_eigenvalues(matrix, accuracy)


def test_get_eigenvalues_convergence_error(monkeypatch):
    monkeypatch.setattr(
        eigenvalues,
        "MAX_ITERATIONS",
        0,
    )

    matrix = np.array(
        [
            [1.0, 1.0],
            [1.0, 2.0],
        ]
    )

    with pytest.raises(ConvergenceError):
        get_eigenvalues(matrix, 1e-10)


def test_get_eigenvalues_numerical_error(monkeypatch):
    matrix = np.array(
        [
            [1.0, 1.0],
            [1.0, 2.0],
        ]
    )

    monkeypatch.setattr(
        eigenvalues,
        "np",
        type(
            "MockNumPy",
            (),
            {
                "copy": staticmethod(np.copy),
                "eye": staticmethod(np.eye),
                "sum": staticmethod(np.sum),
                "diag": staticmethod(np.diag),
                "sqrt": staticmethod(np.sqrt),
                "isfinite": staticmethod(lambda value: False),
            },
        ),
    )

    with pytest.raises(NumericalError):
        get_eigenvalues(matrix, 1e-10)


def test_get_eigenvalues_diagonal_matrix():
    matrix = np.diag([1.0, 2.0, 3.0])

    eigenvalues_result, eigenvectors, squares_sum = get_eigenvalues(matrix, 1e-10)

    assert np.array_equal(eigenvalues_result, matrix)
    assert np.array_equal(eigenvectors, np.eye(3))
    assert squares_sum == 0


def test_get_eigenvalues_repeated_eigenvalues():
    matrix = np.diag([2.0, 2.0, 2.0])

    eigenvalues_result, eigenvectors, _ = get_eigenvalues(matrix, 1e-10)

    assert np.allclose(
        np.diag(eigenvalues_result),
        [2.0, 2.0, 2.0],
    )

    assert np.allclose(
        eigenvectors.T @ eigenvectors,
        np.eye(3),
    )


def test_get_eigenvalues_does_not_modify_input():
    matrix = np.array(
        [
            [4.0, 1.0],
            [1.0, 3.0],
        ]
    )

    original_matrix = matrix.copy()

    get_eigenvalues(matrix, 1e-10)

    assert np.array_equal(matrix, original_matrix)
