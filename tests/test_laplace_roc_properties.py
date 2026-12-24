
import sympy as sp
import pytest

from core.laplace import LaplaceTransformResult
from core.roc import RegionOfConvergence
from core.laplace_properties import (
    linearity,
    time_shift,
    frequency_shift,
    time_reversal,
    time_multiplication,
)


t = sp.Symbol("t", real=True)
s = sp.Symbol("s", complex=True)


def make_result(roc, expression=None):
    if expression is None:
        expression = 1 / (s + 2)

    return LaplaceTransformResult(
        expression=expression,
        roc=roc,
        time_symbol=t,
        complex_frequency=s,
    )


def test_time_shift_preserves_roc():
    original = make_result(RegionOfConvergence.right_half_plane(-2))

    result = time_shift(original, s, 3)

    assert result.roc == original.roc
    assert sp.simplify(
        result.expression - sp.exp(-3 * s) / (s + 2)
    ) == 0


def test_frequency_shift_moves_roc():
    original = make_result(RegionOfConvergence.right_half_plane(-2))

    result = frequency_shift(original, s, 3)

    assert result.roc == RegionOfConvergence.right_half_plane(1)
    assert sp.simplify(result.expression - 1 / (s - 1)) == 0


def test_time_reversal_reflects_roc():
    original = make_result(
        RegionOfConvergence.vertical_strip(-3, 2),
        expression=1 / (s - 5),
    )

    result = time_reversal(original, s)

    assert result.roc == RegionOfConvergence.vertical_strip(-2, 3)
    assert sp.simplify(
        result.expression + 1 / (s + 5)
    ) == 0


def test_time_multiplication_preserves_roc():
    original = make_result(RegionOfConvergence.right_half_plane(-2))

    result = time_multiplication(original, s)

    assert result.roc == original.roc
    assert sp.simplify(
        result.expression - 1 / (s + 2)**2
    ) == 0


def test_linearity_intersects_rocs():
    first = make_result(
        RegionOfConvergence.right_half_plane(-3),
        expression=1,
    )
    second = make_result(
        RegionOfConvergence.left_half_plane(4),
        expression=2,
    )

    result = linearity(first, second, s, 2, 3)

    assert result.roc == RegionOfConvergence.vertical_strip(-3, 4)


def test_linearity_rejects_mixed_inputs():
    first = make_result(RegionOfConvergence.right_half_plane(-2))

    with pytest.raises(TypeError):
        linearity(first, 1 / (s + 1), s)


def test_frequency_shift_rejects_symbolic_shift():
    original = make_result(RegionOfConvergence.right_half_plane(-2))
    a = sp.Symbol("a", real=True)

    with pytest.raises(ValueError):
        frequency_shift(original, s, a)


def test_empty_linearity_roc_intersection_rejected():
    first = make_result(
        RegionOfConvergence.right_half_plane(3),
        expression=1,
    )
    second = make_result(
        RegionOfConvergence.left_half_plane(1),
        expression=2,
    )

    with pytest.raises(ValueError):
        linearity(first, second, s)
