import matplotlib.pyplot as plt
import numpy as np

N = 1000
sizes = [2, 4, 16]


def wigner(s):
    return (np.pi * s / 2) * np.exp(-np.pi * s ** 2 / 4)


def gaussian_matrix(n):
    A = np.zeros((n, n))

    for i in range(n):
        A[i, i] = np.random.normal(0, np.sqrt(2))

        for j in range(i + 1, n):
            x = np.random.normal(0, 1)
            A[i, j] = x
            A[j, i] = x

    return A


def binary_matrix(n):
    A = np.zeros((n, n))

    for i in range(n):
        A[i, i] = np.random.choice([-1, 1])

        for j in range(i + 1, n):
            x = np.random.choice([-1, 1])
            A[i, j] = x
            A[j, i] = x

    return A


def calculate_spacings(matrix_generator, n):
    spacings = []

    for _ in range(N):
        A = matrix_generator(n)
        eigenvalues = np.linalg.eigvalsh(A)
        eigenvalues = np.sort(eigenvalues)
        difference = eigenvalues[1] - eigenvalues[0]
        spacings.append(difference)

    spacings = np.array(spacings)
    mean_spacing = np.mean(spacings)
    normalized = spacings / mean_spacing

    return normalized, mean_spacing


np.random.seed()

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

for row, (generator, name) in enumerate([
    (gaussian_matrix, "Gaussian ensemble"),
    (binary_matrix, "Binary ensemble")
]):

    for col, n in enumerate(sizes):
        s, mean_spacing = calculate_spacings(generator, n)
        print(s)

        ax = axes[row, col]

        ax.hist(
            s,
            bins=35,
            density=True,
            alpha=0.6,
            edgecolor="black",
            label="Numerical distribution"
        )

        x = np.linspace(0, max(4, np.max(s)), 500)
        ax.plot(
            x,
            wigner(x),
            "r-",
            linewidth=2,
            label="Wigner surmise"
        )

        ax.set_title(f"{name}, N = {n}")
        ax.set_xlabel("Normalized spacing")
        ax.set_ylabel("Probability density")
        ax.grid(alpha=0.3)
        ax.legend()

        print(
            f"{name}, size {n}x{n}: "
            f"mean spacing = {mean_spacing:.5f}, "
            f"normalized mean = {np.mean(s):.5f}"
        )

plt.tight_layout()
plt.savefig("random_matrix_results.png", dpi=300)
plt.show()
