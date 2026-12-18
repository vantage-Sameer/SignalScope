
import numpy as np
import pytest

from core.signals import Signal, discrete_axis, continuous_axis
from core.operations import (
    amplitude_scale,
    time_reverse,
    time_shift,
    time_scale,
)


def make_discrete_signal():
    axis = discrete_axis(-2, 2)
    values = np.array([1, 2, 3, 4, 5], dtype=float)
    return Signal(axis, values, "discrete", "Test Signal")


def make_continuous_signal():
    axis = continuous_axis(-2, 2, 5)
    values = np.array([1, 2, 3, 4, 5], dtype=float)
    return Signal(axis, values, "continuous", "Test Signal")


def test_amplitude_scaling():
    signal = make_discrete_signal()
    result = amplitude_scale(signal, 2)

    assert np.allclose(result.values, [2, 4, 6, 8, 10])
    assert np.array_equal(result.axis, signal.axis)


def test_time_reversal():
    signal = make_discrete_signal()
    result = time_reverse(signal)

    assert np.array_equal(result.axis, signal.axis)
    assert np.array_equal(result.values, [5, 4, 3, 2, 1])


def test_continuous_time_shift():
    signal = make_continuous_signal()
    result = time_shift(signal, 3)

    assert np.allclose(result.axis, signal.axis + 3)
    assert np.array_equal(result.values, signal.values)


def test_discrete_time_shift():
    signal = make_discrete_signal()
    result = time_shift(signal, 2)

    assert np.array_equal(result.axis, [-0, 1, 2, 3, 4])
    assert np.array_equal(result.values, signal.values)


def test_continuous_time_scaling():
    signal = make_continuous_signal()
    result = time_scale(signal, 2)

    assert np.allclose(result.axis, signal.axis / 2)
    assert np.array_equal(result.values, signal.values)


def test_negative_time_scaling():
    signal = make_continuous_signal()
    result = time_scale(signal, -2)

    assert np.allclose(result.axis, signal.axis[::-1] / -2)
    assert np.array_equal(result.values, signal.values[::-1])


def test_zero_time_scaling_rejected():
    signal = make_continuous_signal()

    with pytest.raises(ValueError):
        time_scale(signal, 0)


def test_discrete_time_scaling_rejected():
    signal = make_discrete_signal()

    with pytest.raises(ValueError):
        time_scale(signal, 2)


def test_non_integer_discrete_shift_rejected():
    signal = make_discrete_signal()

    with pytest.raises(ValueError):
        time_shift(signal, 1.5)
