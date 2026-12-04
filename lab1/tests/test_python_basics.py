import unittest

from grader_contracts.python_basics import PositiveIntegerInput, TextInput, VectorPairInput
from python_basics import (
    count_one_bits,
    count_vowels,
    has_unique_characters,
    is_balanced_number,
    mse,
    multiplicative_persistence,
    prime_factorization,
    pyramid,
)


class PythonBasicsTests(unittest.TestCase):
    def test_vowels(self):
        for text, expected in [("", 0), ("Rhythm", 0), ("AEiou", 5), ("Apple", 2)]:
            with self.subTest(text=text):
                self.assertEqual(count_vowels(TextInput(text)), expected)

    def test_unique_characters(self):
        for text, expected in [("", True), ("aA!", True), ("aba", False), ("  ", False)]:
            with self.subTest(text=text):
                self.assertIs(has_unique_characters(TextInput(text)), expected)

    def test_one_bits(self):
        for number, expected in [(1, 1), (0b101011, 4), (2**100, 1), (2**16 - 1, 16)]:
            with self.subTest(number=number):
                self.assertEqual(count_one_bits(PositiveIntegerInput(number)), expected)

    def test_persistence(self):
        for number, expected in [(39, 3), (4, 0), (999, 4), (101, 1)]:
            with self.subTest(number=number):
                self.assertEqual(multiplicative_persistence(PositiveIntegerInput(number)), expected)

    def test_mse(self):
        self.assertAlmostEqual(mse(VectorPairInput([2, 4], [3, 6])), 2.5)
        self.assertEqual(mse(VectorPairInput([0], [0])), 0)
        self.assertEqual(mse(VectorPairInput([-4, 3], [4, 3])), 32)

    def test_prime_factorization(self):
        for number, expected in [(86240, "(2**5)(5)(7**2)(11)"), (13, "(13)"), (1, ""), (81, "(3**4)")]:
            with self.subTest(number=number):
                self.assertEqual(prime_factorization(PositiveIntegerInput(number)), expected)

    def test_pyramid(self):
        for number, expected in [(1, 1), (14, 3), (13, "It is impossible"), (15, "It is impossible")]:
            with self.subTest(number=number):
                self.assertEqual(pyramid(PositiveIntegerInput(number)), expected)

    def test_balanced_number(self):
        cases = [(1234006, True), (123456, False), (12, True), (7, True), (1992, False), (1991, True)]
        for number, expected in cases:
            with self.subTest(number=number):
                self.assertIs(is_balanced_number(PositiveIntegerInput(number)), expected)
