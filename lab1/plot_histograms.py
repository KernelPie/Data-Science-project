"""Гистограммы значений строк и столбцов случайной матрицы."""

from pathlib import Path

import matplotlib.pyplot as plt

from grader_contracts.numpy_tasks import RandomMatrixInput
from numpy_tasks import matrix_statistics


def main() -> None:
    matrix = matrix_statistics(RandomMatrixInput(rows=5, columns=8)).matrix
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for axis, samples, title, label in (
        (axes[0], matrix, "Строки", "Строка"),
        (axes[1], matrix.T, "Столбцы", "Столбец"),
    ):
        axis.hist(
            samples.T, bins=8, range=(matrix.min(), matrix.max()), histtype="step",
            label=[f"{label} {index}" for index in range(1, len(samples) + 1)],
        )
        axis.set(title=title, xlabel="Значение", ylabel="Частота")
        axis.legend(fontsize=8)

    figure.savefig(Path(__file__).with_name("matrix_histograms.png"), dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
