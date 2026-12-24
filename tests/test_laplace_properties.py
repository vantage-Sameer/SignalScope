import sympy as sp
import pytest

from core.laplace_properties import (
    linearity,
    time_shift,
    frequency_shift,
    time_reversal,
    time_multiplication,
)


s = sp.symbols("s", complex=True)
a, b, t0 = sp.symbols("a b t0", real=True)


def test_linearity():
    X1 = 1 / (s + a)
    X2 = 1 / (s + b)

    result = linearity(X1, X2, s, 2, 3)

    assert sp.simplify(result - (2 / (s + a) + 3 / (s + b))) == 0


def test_time_shift():
    X = 1 / (s + a)

    result = time_shift(X, s, t0)

    assert sp.simplify(result - sp.exp(-s * t0) / (s + a)) == 0


def test_frequency_shift():
    X = 1 / (s + a)

    result = frequency_shift(X, s, a)

    assert sp.simplify(result - 1 / s) == 0


def test_time_reversal():
    X = 1 / (s + a)

    result = time_reversal(X, s)

    assert sp.simplify(result - 1 / (a - s)) == 0


def test_time_multiplication():
    X = 1 / (s + a)

    result = time_multiplication(X, s)

    assert sp.simplify(result - 1 / (s + a)**2) == 0


def test_invalid_frequency_symbol():
    with pytest.raises(TypeError):
        linearity(1, 2, "s")


def test_time_shift_rejects_non_real_value():
    with pytest.raises(ValueError):
        time_shift(1 / s, s, sp.I)


def test_unevaluated_integral_rejected():
    expression = sp.Integral(sp.exp(-s * sp.Symbol("t")), (sp.Symbol("t"), 0, sp.oo))

    with pytest.raises(ValueError):
        time_shift(expression, s, 1)