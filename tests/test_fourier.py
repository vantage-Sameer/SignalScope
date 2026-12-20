
import numpy as np
import pytest

from core.signals import Signal
from core.fourier import (
    continuous_fourier_transform,
    discrete_time_fourier_transform,
    magnitude_phase,
)


def test_ctft_of_constant_signal_at_zero_frequency():
    t = np.linspace(-0.5, 0.5, 1001)

    signal = Signal(
        t,
        np.ones_like(t),
        "continuous",
        "Rectangular Pulse"
    )

    spectrum = continuous_fourier_transform(
        signal,
        np.array([0.0])
    )

    assert np.isclose(spectrum[0].real, 1.0, atol=1e-6)
    assert np.isclose(spectrum[0].imag, 0.0, atol=1e-10)


def test_ctft_of_rectangular_pulse():
    t = np.linspace(-0.5, 0.5, 1001)

    signal = Signal(
        t,
        np.ones_like(t),
        "continuous",
        "Rectangular Pulse"
    )

    omega = np.array([1.0, 2.0, 3.0])

    spectrum = continuous_fourier_transform(signal, omega)

    expected = 2 * np.sin(omega / 2) / omega

    assert np.allclose(spectrum.real, expected, atol=1e-5)
    assert np.allclose(spectrum.imag, 0.0, atol=1e-10)


def test_dtft_of_unit_impulse_at_zero():
    signal = Signal(
        np.array([0]),
        np.array([1.0]),
        "discrete",
        "Unit Impulse"
    )

    omega = np.linspace(-np.pi, np.pi, 100)

    spectrum = discrete_time_fourier_transform(
        signal,
        omega
    )

    assert np.allclose(spectrum, 1.0)


def test_dtft_of_shifted_unit_impulse():
    signal = Signal(
        np.array([2]),
        np.array([1.0]),
        "discrete",
        "Shifted Impulse"
    )

    omega = np.array([0.0, np.pi / 4, np.pi / 2])

    spectrum = discrete_time_fourier_transform(
        signal,
        omega
    )

    expected = np.exp(-1j * 2 * omega)

    assert np.allclose(spectrum, expected)


def test_fourier_transform_rejects_wrong_domain():
    discrete_signal = Signal(
        np.array([0, 1, 2]),
        np.array([1.0, 2.0, 1.0]),
        "discrete",
        "Discrete Signal"
    )

    continuous_signal = Signal(
        np.linspace(0, 1, 3),
        np.array([1.0, 2.0, 1.0]),
        "continuous",
        "Continuous Signal"
    )

    with pytest.raises(ValueError):
        continuous_fourier_transform(
            discrete_signal,
            np.array([0.0, 1.0])
        )

    with pytest.raises(ValueError):
        discrete_time_fourier_transform(
            continuous_signal,
            np.array([0.0, 1.0])
        )


def test_fourier_transform_rejects_invalid_frequency():
    signal = Signal(
        np.array([0, 1, 2]),
        np.array([1.0, 2.0, 1.0]),
        "discrete",
        "Test Signal"
    )

    with pytest.raises(ValueError):
        discrete_time_fourier_transform(
            signal,
            np.array([])
        )

    with pytest.raises(ValueError):
        discrete_time_fourier_transform(
            signal,
            np.array([0.0, np.inf])
        )


def test_magnitude_phase():
    spectrum = np.array([
        1.0 + 0.0j,
        0.0 + 1.0j,
        -1.0 + 0.0j
    ])

    magnitude, phase = magnitude_phase(spectrum)

    assert np.allclose(magnitude, [1.0, 1.0, 1.0])
    assert np.allclose(
        phase,
        [0.0, np.pi / 2, np.pi]
    )
