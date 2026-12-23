
import numpy as np
import pytest

from core.signals import Signal, sinusoid
from core.sampling import sample_signal


def test_uniform_sampling_frequency():
    t = np.linspace(0, 1, 10001)
    signal = sinusoid(t, frequency=5)

    sampled = sample_signal(signal, 20)

    assert sampled.domain == "discrete"
    assert np.array_equal(sampled.axis, np.arange(21))


def test_sampling_values():
    t = np.linspace(0, 1, 10001)
    signal = sinusoid(t, amplitude=2, frequency=2)

    sampled = sample_signal(signal, 4)

    expected = 2 * np.sin(2 * np.pi * 2 * sampled.axis / 4)

    assert np.allclose(sampled.values, expected, atol=1e-10)


def test_sampling_negative_time():
    t = np.linspace(-1, 1, 20001)
    signal = sinusoid(t, frequency=1)

    sampled = sample_signal(signal, 4)

    assert np.array_equal(sampled.axis, np.arange(-4, 5))


def test_sampling_non_integer_duration():
    t = np.linspace(0.1, 1.1, 10001)
    signal = sinusoid(t, frequency=2)

    sampled = sample_signal(signal, 4)

    assert np.array_equal(sampled.axis, np.array([1, 2, 3, 4]))


def test_sampling_interpolation():
    t = np.linspace(0, 1, 10001)
    signal = Signal(t, 3 * t + 2, "continuous", "Linear")

    sampled = sample_signal(signal, 4)

    expected = 3 * sampled.axis / 4 + 2

    assert np.allclose(sampled.values, expected)


def test_sampling_single_sample():
    t = np.linspace(0, 1, 1001)
    signal = Signal(t, np.ones_like(t), "continuous", "Constant")

    sampled = sample_signal(signal, 1)

    assert len(sampled) == 2


def test_sampling_too_short_duration():
    t = np.linspace(0.1, 0.2, 101)
    signal = Signal(t, np.ones_like(t), "continuous", "Short")

    with pytest.raises(ValueError):
        sample_signal(signal, 1)


@pytest.mark.parametrize("frequency", [0, -1, np.inf, np.nan])
def test_invalid_sampling_frequency(frequency):
    t = np.linspace(0, 1, 1001)
    signal = sinusoid(t)

    with pytest.raises(ValueError):
        sample_signal(signal, frequency)


def test_discrete_signal_rejected():
    signal = Signal(
        np.arange(10),
        np.ones(10),
        "discrete",
        "Discrete"
    )

    with pytest.raises(ValueError):
        sample_signal(signal, 10)


def test_invalid_input_rejected():
    with pytest.raises(TypeError):
        sample_signal([1, 2, 3], 10)


from core.sampling import (
    nyquist_frequency,
    nyquist_rate,
    is_adequately_sampled
)


def test_nyquist_frequency():
    assert nyquist_frequency(100) == 50


def test_nyquist_rate():
    assert nyquist_rate(50) == 100


def test_adequate_sampling():
    assert is_adequately_sampled(100, 40)


def test_sampling_at_nyquist_rate():
    assert is_adequately_sampled(100, 50)


def test_undersampling():
    assert not is_adequately_sampled(80, 50)


def test_zero_maximum_frequency():
    assert nyquist_rate(0) == 0
    assert is_adequately_sampled(10, 0)


@pytest.mark.parametrize("frequency", [-1, np.inf, np.nan])
def test_invalid_maximum_frequency(frequency):
    with pytest.raises(ValueError):
        nyquist_rate(frequency)


@pytest.mark.parametrize("frequency", [0, -1, np.inf, np.nan])
def test_invalid_frequency_for_nyquist(frequency):
    with pytest.raises(ValueError):
        nyquist_frequency(frequency)


from core.sampling import aliased_frequency


def test_no_aliasing_below_nyquist():
    assert np.isclose(aliased_frequency(30, 100), 30)


def test_aliasing_above_nyquist():
    assert np.isclose(aliased_frequency(70, 100), 30)


def test_frequency_equal_to_sampling_frequency():
    assert np.isclose(aliased_frequency(100, 100), 0)


def test_frequency_above_sampling_frequency():
    assert np.isclose(aliased_frequency(130, 100), 30)


def test_frequency_multiple_of_sampling_frequency():
    assert np.isclose(aliased_frequency(300, 100), 0)


def test_nyquist_frequency():
    assert np.isclose(aliased_frequency(50, 100), 50)


def test_frequency_beyond_multiple_nyquist_zones():
    assert np.isclose(aliased_frequency(270, 100), 30)


@pytest.mark.parametrize("frequency", [-1, np.inf, np.nan])
def test_invalid_signal_frequency(frequency):
    with pytest.raises(ValueError):
        aliased_frequency(frequency, 100)


def test_aliased_frequency_is_within_nyquist_range():
    sampling_frequency = 100

    for frequency in np.linspace(0, 1000, 1001):
        alias = aliased_frequency(frequency, sampling_frequency)

        assert 0 <= alias <= sampling_frequency / 2
