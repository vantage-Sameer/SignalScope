
import numpy as np
import pytest

from core.signals import discrete_axis, continuous_axis, sinusoid, unit_step
from core.properties import (
    signal_energy,
    average_power,
    even_odd_decomposition,
    is_even,
    is_odd,
)


def test_discrete_energy():
    signal = unit_step(discrete_axis(-2, 2), "discrete")
    assert signal_energy(signal) == 3.0


def test_discrete_average_power():
    signal = unit_step(discrete_axis(-2, 2), "discrete")
    assert average_power(signal) == pytest.approx(3 / 5)


def test_continuous_energy():
    axis = continuous_axis(-1, 1, 1001)
    signal = sinusoid(
        axis, amplitude=1, frequency=0, phase=np.pi / 2,
        domain="continuous"
    )
    assert signal_energy(signal) == pytest.approx(2.0)


def test_continuous_average_power():
    axis = continuous_axis(-1, 1, 1001)
    signal = sinusoid(
        axis, amplitude=1, frequency=0, phase=np.pi / 2,
        domain="continuous"
    )
    assert average_power(signal) == pytest.approx(1.0)


def test_even_signal():
    axis = discrete_axis(-5, 5)
    signal = sinusoid(axis, frequency=0, phase=np.pi / 2, domain="discrete")
    assert is_even(signal)


def test_odd_signal():
    axis = discrete_axis(-5, 5)
    signal = sinusoid(axis, frequency=0.1, domain="discrete")
    assert is_odd(signal)


def test_even_odd_decomposition():
    axis = discrete_axis(-5, 5)
    signal = sinusoid(axis, frequency=0.1, phase=0.4, domain="discrete")

    even, odd = even_odd_decomposition(signal)

    assert np.allclose(even.values + odd.values, signal.values)
    assert is_even(even)
    assert is_odd(odd)


def test_asymmetric_axis_rejected():
    axis = discrete_axis(0, 5)
    signal = unit_step(axis, "discrete")

    with pytest.raises(ValueError):
        even_odd_decomposition(signal)
