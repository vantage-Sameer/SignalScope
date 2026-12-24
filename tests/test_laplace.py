
import sympy as sp
import pytest

from core.laplace import bilateral_laplace_transform

from core.laplace import (
    LaplaceTransformResult,
    laplace_transform_with_roc,
)

from core.roc import RegionOfConvergence


t, s = sp.symbols("t s")


def test_bilateral_laplace_transform_of_rectangular_pulse():
    signal = sp.Heaviside(t + 1) - sp.Heaviside(t - 1)

    result = bilateral_laplace_transform(signal, t, s)

    expected = 2 * sp.sinh(s) / s

    assert sp.simplify(result - expected) == 0


def test_bilateral_laplace_transform_of_two_sided_exponential():
    a = sp.symbols("a", positive=True)

    signal = sp.exp(-a * sp.Abs(t))

    result = bilateral_laplace_transform(signal, t, s)

    expected = 2 * a / (a**2 - s**2)

    assert sp.simplify(result - expected) == 0


def test_rejects_same_symbol_for_time_and_frequency():
    with pytest.raises(ValueError):
        bilateral_laplace_transform(sp.exp(-t), t, t)


def test_rejects_non_symbol_time_variable():
    with pytest.raises(TypeError):
        bilateral_laplace_transform(sp.exp(-t), 1, s)


def test_rejects_expression_containing_frequency_variable():
    with pytest.raises(ValueError):
        bilateral_laplace_transform(t + s, t, s)


def test_laplace_result_stores_expression_and_roc():
    roc = RegionOfConvergence.right_half_plane(-2)

    result = LaplaceTransformResult(
        expression=1 / (s + 2),
        roc=roc,
        time_symbol=t,
        complex_frequency=s
    )

    assert sp.simplify(
        result.expression - 1 / (s + 2)
    ) == 0

    assert result.roc == roc


def test_laplace_result_checks_convergence():
    roc = RegionOfConvergence.right_half_plane(-2)

    result = LaplaceTransformResult(
        expression=1 / (s + 2),
        roc=roc,
        time_symbol=t,
        complex_frequency=s
    )

    assert result.is_convergent(0)
    assert result.is_convergent(-1)
    assert not result.is_convergent(-2)
    assert not result.is_convergent(-3)


def test_laplace_result_checks_complex_frequencies():
    roc = RegionOfConvergence.vertical_strip(-2, 2)

    result = LaplaceTransformResult(
        expression=2 / (4 - s**2),
        roc=roc,
        time_symbol=t,
        complex_frequency=s
    )

    assert result.contains(1 + 10j)
    assert result.contains(-1 - 5j)
    assert not result.contains(2 + 0j)
    assert not result.contains(3 + 0j)


def test_laplace_transform_with_roc():
    signal = sp.exp(-2 * t) * sp.Heaviside(t)

    roc = RegionOfConvergence.right_half_plane(-2)

    result = laplace_transform_with_roc(
        signal,
        t,
        s,
        roc
    )

    assert sp.simplify(
        result.expression - 1 / (s + 2)
    ) == 0

    assert result.is_convergent(0)
    assert not result.is_convergent(-3)


def test_laplace_result_rejects_time_variable_in_transform():
    with pytest.raises(ValueError):
        LaplaceTransformResult(
            expression=t + 1 / (s + 2),
            roc=RegionOfConvergence.right_half_plane(-2),
            time_symbol=t,
            complex_frequency=s
        )


def test_laplace_result_rejects_invalid_roc():
    with pytest.raises(TypeError):
        LaplaceTransformResult(
            expression=1 / (s + 2),
            roc="Re(s) > -2",
            time_symbol=t,
            complex_frequency=s
        )


def test_laplace_transform_with_roc_rejects_invalid_roc():
    with pytest.raises(TypeError):
        laplace_transform_with_roc(
            sp.exp(-2 * t) * sp.Heaviside(t),
            t,
            s,
            "invalid"
        )

def test_laplace_result_rejects_roc_containing_pole():
    with pytest.raises(ValueError, match="ROC cannot contain"):
        LaplaceTransformResult(
            expression=1 / (s + 2),
            roc=RegionOfConvergence.right_half_plane(-3),
            time_symbol=t,
            complex_frequency=s
        )


def test_laplace_result_rejects_poles_inside_vertical_strip():
    with pytest.raises(ValueError, match="ROC cannot contain"):
        LaplaceTransformResult(
            expression=2 / (4 - s**2),
            roc=RegionOfConvergence.vertical_strip(-3, 3),
            time_symbol=t,
            complex_frequency=s
        )


def test_laplace_result_accepts_poles_on_roc_boundaries():
    result = LaplaceTransformResult(
        expression=2 / (4 - s**2),
        roc=RegionOfConvergence.vertical_strip(-2, 2),
        time_symbol=t,
        complex_frequency=s
    )

    assert result.roc == RegionOfConvergence.vertical_strip(-2, 2)