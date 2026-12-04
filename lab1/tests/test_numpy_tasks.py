import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from grader_contracts.numpy_tasks import (
    BinarizeInput,
    ChessInput,
    EllipseInput,
    MatrixInput,
    MatrixVectorBatchInput,
    OneHotInput,
    RandomMatrixInput,
    RectangleInput,
    TimeSeriesInput,
)
from numpy_tasks import (
    analyze_time_series,
    binarize,
    chess,
    draw_ellipse,
    draw_rectangle,
    matrix_statistics,
    one_hot,
    sum_prod,
    unique_columns,
    unique_rows,
)


class NumpyTests(unittest.TestCase):
    def test_sum_prod(self):
        matrices = [[[1, 2], [3, 4]], [[2, 0], [0, 2]]]
        vectors = [[[2], [1]], [[1], [3]]]
        assert_array_equal(sum_prod(MatrixVectorBatchInput(matrices, vectors)), [[6], [16]])
        assert_array_equal(sum_prod(MatrixVectorBatchInput([[[3]]], [[[-2]]])), [[-6]])

    def test_binarize_leaves_original_untouched(self):
        matrix = np.array([[0.4, 0.5], [0.6, -1]])
        assert_array_equal(binarize(BinarizeInput(matrix)), [[0, 0], [1, 0]])
        assert_array_equal(binarize(BinarizeInput(matrix, -2)), np.ones((2, 2)))
        assert_array_equal(matrix, [[0.4, 0.5], [0.6, -1]])

    def test_unique_rows(self):
        self.assertEqual(unique_rows(MatrixInput([[2, 2, 1], [3, 3, 3]])), [[1, 2], [3]])
        self.assertEqual(unique_rows(MatrixInput(np.empty((2, 0)))), [[], []])

    def test_unique_columns(self):
        self.assertEqual(unique_columns(MatrixInput([[2, 1, 1], [1, 0, 1]])), [[1, 2], [0, 1], [1]])
        self.assertEqual(unique_columns(MatrixInput([[4]])), [[4]])

    def test_matrix_statistics(self):
        data = RandomMatrixInput(2, 3, seed=17)
        result = matrix_statistics(data)
        assert_array_equal(result.matrix, matrix_statistics(data).matrix)
        assert_allclose(result.row_means, result.matrix.mean(axis=1))
        assert_allclose(result.column_means, result.matrix.mean(axis=0))
        assert_allclose(result.row_variances, result.matrix.var(axis=1))
        assert_allclose(result.column_variances, result.matrix.var(axis=0))
        constant = matrix_statistics(RandomMatrixInput(1, 3, mean=-1, std=0))
        assert_array_equal(constant.matrix, [[-1, -1, -1]])
        assert_array_equal(constant.column_variances, [0, 0, 0])

    def test_chess(self):
        assert_array_equal(chess(ChessInput(3, 4, 0, 1)), [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]])
        assert_array_equal(chess(ChessInput(3, 1, 2.5, -1)), [[2.5], [-1], [2.5]])

    def test_rectangle(self):
        image = draw_rectangle(RectangleInput(3, 1, 3, 5, (1, 2, 3), (0, 0, 0)))
        self.assertEqual(image.shape, (3, 5, 3))
        assert_array_equal(image[1, 1:4], [[1, 2, 3]] * 3)
        self.assertEqual(np.count_nonzero(image[:, :, 0]), 3)
        pixel = draw_rectangle(RectangleInput(1, 1, 1, 1, (9, 8, 7), (0, 0, 0)))
        assert_array_equal(pixel, [[[9, 8, 7]]])

    def test_ellipse(self):
        image = draw_ellipse(EllipseInput(2, 1, 5, 7, (1, 2, 3), (0, 0, 0)))
        assert_array_equal(image[2, 1], [1, 2, 3])
        assert_array_equal(image[1, 3], [1, 2, 3])
        assert_array_equal(image[1, 4], [0, 0, 0])
        self.assertEqual(np.count_nonzero(image[:, :, 0]), 7)

        even_image = draw_ellipse(EllipseInput(2, 2, 4, 6, (1, 2, 3), (0, 0, 0)))
        assert_array_equal(even_image, even_image[::-1])
        assert_array_equal(even_image, even_image[:, ::-1])

    def test_time_series(self):
        stats = analyze_time_series(TimeSeriesInput([0, 4, 1, 3, 2, 2, 3], 2))
        assert_array_equal(stats.local_maxima_indices, [1, 3])
        assert_array_equal(stats.local_minima_indices, [2])
        assert_allclose(stats.moving_average, [2, 2.5, 2, 2.5, 2, 2.5])
        self.assertAlmostEqual(stats.mean, 15 / 7)
        self.assertAlmostEqual(stats.variance, 76 / 49)
        self.assertAlmostEqual(stats.std, np.sqrt(76 / 49))

        singleton = analyze_time_series(TimeSeriesInput([4], 1))
        assert_array_equal(singleton.local_maxima_indices, [])
        assert_array_equal(singleton.local_minima_indices, [])
        assert_array_equal(singleton.moving_average, [4])

    def test_one_hot(self):
        assert_array_equal(one_hot(OneHotInput([0, 2, 3, 0])), np.eye(4, dtype=int)[[0, 2, 3, 0]])
        assert_array_equal(one_hot(OneHotInput([1], 3)), [[0, 1, 0]])
        self.assertEqual(one_hot(OneHotInput([], 3)).shape, (0, 3))
        with self.assertRaises(ValueError):
            one_hot(OneHotInput([3], 3))
