"""Задачи на базовый Python."""

from math import prod

from grader_contracts.python_basics import PositiveIntegerInput, TextInput, VectorPairInput


def count_vowels(data: TextInput) -> int:
    return sum(letter in "aeiou" for letter in data.value.lower())


def has_unique_characters(data: TextInput) -> bool:
    return len(set(data.value)) == len(data.value)


def count_one_bits(data: PositiveIntegerInput) -> int:
    return data.value.bit_count()


def multiplicative_persistence(data: PositiveIntegerInput) -> int:
    number = data.value
    steps = 0
    while number >= 10:
        number = prod(int(digit) for digit in str(number))
        steps += 1
    return steps


def mse(data: VectorPairInput) -> float:
    predicted, expected = data.predicted, data.expected
    if len(predicted) != len(expected) or len(predicted) == 0:
        raise ValueError("Векторы должны быть непустыми и иметь одинаковую длину.")
    squared_errors = ((int(actual) - int(target)) ** 2 for actual, target in zip(predicted, expected))
    return sum(squared_errors) / len(predicted)


def prime_factorization(data: PositiveIntegerInput) -> str:
    number = data.value
    factors = []
    divisor = 2
    while divisor * divisor <= number:
        power = 0
        while number % divisor == 0:
            number //= divisor
            power += 1
        if power == 1:
            factors.append(f"({divisor})")
        elif power > 1:
            factors.append(f"({divisor}**{power})")
        divisor = 3 if divisor == 2 else divisor + 2

    if number > 1:
        factors.append(f"({number})")
    return "".join(factors)


def pyramid(data: PositiveIntegerInput) -> int | str:
    cube_count = data.value
    low, high = 1, cube_count
    while low <= high:
        height = (low + high) // 2
        required = height * (height + 1) * (2 * height + 1) // 6
        if required == cube_count:
            return height
        if required < cube_count:
            low = height + 1
        else:
            high = height - 1
    return "It is impossible"


def is_balanced_number(data: PositiveIntegerInput) -> bool:
    digits = str(data.value)
    side_length = (len(digits) - 1) // 2
    left = digits[:side_length]
    right = digits[len(digits) - side_length:]
    return sum(map(int, left)) == sum(map(int, right))
