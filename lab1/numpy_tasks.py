"""Задачи на NumPy."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from grader_contracts.numpy_tasks import (
    BinarizeInput,
    ChessInput,
    EllipseInput,
    MatrixInput,
    MatrixStatistics,
    MatrixVectorBatchInput,
    OneHotInput,
    RandomMatrixInput,
    RectangleInput,
    TimeSeriesInput,
    TimeSeriesStatistics,
)


def sum_prod(data: MatrixVectorBatchInput) -> np.ndarray:
    matrices = np.asarray(data.matrices)
    vectors = np.asarray(data.vectors)
    if vectors.ndim == 2:
        vectors = vectors[..., np.newaxis]
    return np.matmul(matrices, vectors).sum(axis=0)


def binarize(data: BinarizeInput) -> np.ndarray:
    return (np.asarray(data.matrix) > data.threshold).astype(int)


def unique_rows(data: MatrixInput) -> list[list[float]]:
    return [np.unique(row).tolist() for row in np.asarray(data.matrix)]


def unique_columns(data: MatrixInput) -> list[list[float]]:
    return unique_rows(MatrixInput(np.asarray(data.matrix).T))


def matrix_statistics(data: RandomMatrixInput) -> MatrixStatistics:
    rng = np.random.default_rng(data.seed)
    matrix = rng.normal(data.mean, data.std, size=(data.rows, data.columns))
    return MatrixStatistics(
        matrix=matrix,
        row_means=matrix.mean(axis=1),
        column_means=matrix.mean(axis=0),
        row_variances=matrix.var(axis=1),
        column_variances=matrix.var(axis=0),
    )


def chess(data: ChessInput) -> np.ndarray:
    rows = np.arange(data.rows)[:, np.newaxis]
    columns = np.arange(data.columns)
    return np.where((rows + columns) % 2 == 0, data.first, data.second)


def draw_rectangle(data: RectangleInput) -> np.ndarray:
    height, width = data.image_height, data.image_width
    shape_height = min(data.height, height)
    shape_width = min(data.width, width)
    top = (height - shape_height) // 2
    left = (width - shape_width) // 2

    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = data.background_color
    image[top:top + shape_height, left:left + shape_width] = data.shape_color
    return image


def draw_ellipse(data: EllipseInput) -> np.ndarray:
    height, width = data.image_height, data.image_width
    if data.semi_axis_x <= 0 or data.semi_axis_y <= 0:
        raise ValueError("Полуоси эллипса должны быть положительными.")

    y, x = np.ogrid[:height, :width]
    x_offset = (x - (width - 1) / 2) / data.semi_axis_x
    y_offset = (y - (height - 1) / 2) / data.semi_axis_y
    inside = x_offset**2 + y_offset**2 <= 1

    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = data.background_color
    image[inside] = data.shape_color
    return image


def analyze_time_series(data: TimeSeriesInput) -> TimeSeriesStatistics:
    values = np.asarray(data.values, dtype=float)
    if values.ndim != 1 or not 1 <= data.window <= values.size:
        raise ValueError("Нужен одномерный ряд и окно от 1 до длины ряда.")

    left, center, right = values[:-2], values[1:-1], values[2:]
    return TimeSeriesStatistics(
        mean=float(values.mean()),
        variance=float(values.var()),
        std=float(values.std()),
        local_maxima_indices=np.flatnonzero((center > left) & (center > right)) + 1,
        local_minima_indices=np.flatnonzero((center < left) & (center < right)) + 1,
        moving_average=sliding_window_view(values, data.window).mean(axis=1),
    )


def one_hot(data: OneHotInput) -> np.ndarray:
    labels = np.asarray(data.labels, dtype=np.intp)
    needed_classes = int(labels.max(initial=-1)) + 1
    class_count = needed_classes if data.class_count is None else data.class_count
    if class_count < needed_classes or np.any(labels < 0):
        raise ValueError("Метки должны попадать в диапазон от 0 до class_count - 1.")

    encoded = np.zeros((labels.size, class_count), dtype=int)
    encoded[np.arange(labels.size), labels] = 1
    return encoded
