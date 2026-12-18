
import numpy as np
import pytest

from core.signals import (
    Signal,
    continuous_axis,
    discrete_axis,
    sinusoid,
    exponential,
    unit_step,
    unit_impulse,
    square_wave,
    triangular_wave,
)


def test_continuous_axis():
    t = continuous_axis(-1, 1, 5)

    np.testing.assert_allclose(t, [-1, -0.5, 0, 0.5, 1])


def test_discrete_axis():
    n = discrete_axis(-2, 2)

    np.testing.assert_array_equal(n, [-2, -1, 0, 1, 2])


def test_sinusoid():
    t = continuous_axis(0, 1, 101)
    signal = sinusoid(t, amplitude=2, frequency=1)

    assert signal.domain == "continuous"
    assert signal.name == "Sinusoid"
    assert np.isclose(signal.values[25], 2)
    assert np.isclose(signal.values[0], 0)


def test_exponential():
    t = np.array([0, 1, 2])
    signal = exponential(t, amplitude=2, exponent=1)

    np.testing.assert_allclose(signal.values, 2 * np.exp(t))


def test_unit_step():
    t = np.array([-2, -1, 0, 1, 2])
    signal = unit_step(t)

    np.testing.assert_array_equal(signal.values, [0, 0, 1, 1, 1])


def test_unit_impulse():
    n = discrete_axis(-2, 2)
    signal = unit_impulse(n)

    np.testing.assert_array_equal(signal.values, [0, 0, 1, 0, 0])
    assert signal.domain == "discrete"


def test_square_wave():
    t = np.array([0, 0.25, 0.5, 0.75])
    signal = square_wave(t)

    np.testing.assert_array_equal(signal.values, [1, 1, -1, -1])


def test_triangular_wave():
    t = np.array([0, 0.25, 0.5, 0.75, 1])
    signal = triangular_wave(t)

    np.testing.assert_allclose(signal.values, [-1, 0, 1, 0, -1])


def test_invalid_signal_dimensions():
    with pytest.raises(ValueError):
        Signal(np.array([[0, 1]]), np.array([0, 1]), "continuous", "Test")


def test_mismatched_axis_and_values():
    with pytest.raises(ValueError):
        Signal(np.array([0, 1]), np.array([0]), "continuous", "Test")


def test_invalid_continuous_axis():
    with pytest.raises(ValueError):
        continuous_axis(2, 1)


def test_discrete_signal_requires_integer_indices():
    with pytest.raises(ValueError):
        Signal(
            np.array([0, 0.5, 1]),
            np.array([1, 2, 3]),
            "discrete",
            "Test"
        )