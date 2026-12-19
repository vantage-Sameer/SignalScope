
import numpy as np
import pytest

from core.convolution import continuous_convolution_at_time, convolve_signals
from core.signals import Signal


def test_discrete_convolution():
    x = Signal(
        np.array([0, 1, 2]),
        np.array([1, 2, 3]),
        "discrete",
        "Input"
    )

    h = Signal(
        np.array([0, 1]),
        np.array([1, 1]),
        "discrete",
        "Impulse Response"
    )

    result = convolve_signals(x, h)

    assert np.array_equal(result.values, [1, 3, 5, 3])
    assert np.array_equal(result.axis, [0, 1, 2, 3])
    assert len(result) == 4


def test_discrete_convolution_with_offset_indices():
    x = Signal(
        np.array([-2, -1, 0]),
        np.array([1, 2, 3]),
        "discrete",
        "Input"
    )

    h = Signal(
        np.array([1, 2]),
        np.array([1, 1]),
        "discrete",
        "Impulse Response"
    )

    result = convolve_signals(x, h)

    assert np.array_equal(result.axis, [-1, 0, 1, 2])
    assert np.array_equal(result.values, [1, 3, 5, 3])


def test_continuous_convolution():
    x = Signal(
        np.array([0.0, 0.5, 1.0]),
        np.array([1.0, 1.0, 1.0]),
        "continuous",
        "Input"
    )

    h = Signal(
        np.array([0.0, 0.5, 1.0]),
        np.array([1.0, 1.0, 1.0]),
        "continuous",
        "Impulse Response"
    )

    result = convolve_signals(x, h)

    expected_values = np.array([0.5, 1.0, 1.5, 1.0, 0.5])
    expected_axis = np.array([0, 0.5, 1, 1.5, 2])

    assert np.allclose(result.values, expected_values)
    assert np.allclose(result.axis, expected_axis)
    assert len(result) == 5


def test_different_domains_rejected():
    x = Signal(
        np.array([0, 1]),
        np.array([1, 2]),
        "discrete",
        "Input"
    )

    h = Signal(
        np.array([0.0, 1.0]),
        np.array([1.0, 2.0]),
        "continuous",
        "Impulse Response"
    )

    with pytest.raises(ValueError):
        convolve_signals(x, h)


def test_different_sampling_intervals_rejected():
    x = Signal(
        np.array([0.0, 0.5, 1.0]),
        np.array([1.0, 2.0, 3.0]),
        "continuous",
        "Input"
    )

    h = Signal(
        np.array([0.0, 1.0, 2.0]),
        np.array([1.0, 2.0, 3.0]),
        "continuous",
        "Impulse Response"
    )

    with pytest.raises(ValueError):
        convolve_signals(x, h)


def test_nonuniform_sampling_rejected():
    x = Signal(
        np.array([0.0, 0.5, 1.2]),
        np.array([1.0, 2.0, 3.0]),
        "continuous",
        "Input"
    )

    h = Signal(
        np.array([0.0, 0.5, 1.0]),
        np.array([1.0, 2.0, 3.0]),
        "continuous",
        "Impulse Response"
    )

    with pytest.raises(ValueError):
        convolve_signals(x, h)


from core.convolution import convolution_at_index


def test_convolution_at_index():
    x = Signal(
        np.array([0, 1, 2]),
        np.array([1, 2, 3]),
        "discrete",
        "Input"
    )

    h = Signal(
        np.array([0, 1]),
        np.array([1, 1]),
        "discrete",
        "Impulse Response"
    )

    shifted_h, product, output = convolution_at_index(x, h, 1)

    assert np.array_equal(shifted_h.values, [1, 1, 0])
    assert np.array_equal(product.values, [1, 2, 0])
    assert output == 3


def test_convolution_at_index_with_offset_axes():
    x = Signal(
        np.array([-1, 0, 1]),
        np.array([2, 3, 4]),
        "discrete",
        "Input"
    )

    h = Signal(
        np.array([1, 2]),
        np.array([5, 6]),
        "discrete",
        "Impulse Response"
    )

    shifted_h, product, output = convolution_at_index(x, h, 1)

    assert np.array_equal(shifted_h.values, [6, 5, 0])
    assert np.array_equal(product.values, [12, 15, 0])
    assert output == 27


def test_continuous_interactive_convolution_rejected():
    x = Signal(
        np.array([0.0, 1.0]),
        np.array([1.0, 2.0]),
        "continuous",
        "Input"
    )

    h = Signal(
        np.array([0.0, 1.0]),
        np.array([1.0, 1.0]),
        "continuous",
        "Impulse Response"
    )

    with pytest.raises(ValueError):
        convolution_at_index(x, h, 0)


def test_continuous_convolution_at_time():
    x = Signal(
        np.array([-1.0, 0.0, 1.0]),
        np.array([1.0, 1.0, 1.0]),
        "continuous",
        "Input"
    )

    h = Signal(
        np.array([-1.0, 0.0, 1.0]),
        np.array([1.0, 1.0, 1.0]),
        "continuous",
        "Impulse Response"
    )

    shifted_h, product, output = continuous_convolution_at_time(
        x, h, 0.0
    )

    assert np.allclose(shifted_h.values, [1.0, 1.0, 1.0])
    assert np.allclose(product.values, [1.0, 1.0, 1.0])
    assert np.isclose(output, 3.0)


def test_continuous_convolution_at_time_offset():
    x = Signal(
        np.array([-1.0, 0.0, 1.0]),
        np.array([1.0, 1.0, 1.0]),
        "continuous",
        "Input"
    )

    h = Signal(
        np.array([0.0, 1.0, 2.0]),
        np.array([2.0, 2.0, 2.0]),
        "continuous",
        "Impulse Response"
    )

    shifted_h, product, output = continuous_convolution_at_time(
        x, h, 1.0
    )

    assert np.allclose(shifted_h.values, [2.0, 2.0, 2.0])
    assert np.allclose(product.values, [2.0, 2.0, 2.0])
    assert np.isclose(output, 6.0)


def test_discrete_interactive_continuous_convolution_rejected():
    x = Signal(
        np.array([0, 1, 2]),
        np.array([1, 1, 1]),
        "discrete",
        "Input"
    )

    h = Signal(
        np.array([0, 1, 2]),
        np.array([1, 1, 1]),
        "discrete",
        "Impulse Response"
    )

    with pytest.raises(ValueError):
        continuous_convolution_at_time(x, h, 1.0)
