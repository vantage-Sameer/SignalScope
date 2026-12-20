
import numpy as np
import pytest

from core.signals import Signal
from core.fourier_series import (
    fourier_series_coefficients,
    reconstruct_fourier_series,
)


def test_fourier_series_constant_signal():
    period = 2.0
    t = np.linspace(0, period, 1001)

    signal = Signal(
        t,
        np.full_like(t, 3.0),
        "continuous",
        "Constant Signal"
    )

    harmonics, coefficients = fourier_series_coefficients(
        signal, period, 3
    )

    assert np.isclose(coefficients[3], 3.0, atol=1e-6)

    for i, k in enumerate(harmonics):
        if k != 0:
            assert np.isclose(coefficients[i], 0.0, atol=1e-6)


def test_fourier_series_cosine_coefficients():
    period = 2.0
    t = np.linspace(0, period, 2001)

    signal = Signal(
        t,
        np.cos(2 * np.pi * t / period),
        "continuous",
        "Cosine"
    )

    harmonics, coefficients = fourier_series_coefficients(
        signal, period, 3
    )

    positive_index = np.where(harmonics == 1)[0][0]
    negative_index = np.where(harmonics == -1)[0][0]

    assert np.isclose(
        coefficients[positive_index], 0.5, atol=1e-6
    )
    assert np.isclose(
        coefficients[negative_index], 0.5, atol=1e-6
    )


def test_fourier_series_reconstruction():
    period = 2.0
    t = np.linspace(0, period, 2001)

    original = np.cos(2 * np.pi * t / period)

    signal = Signal(
        t,
        original,
        "continuous",
        "Cosine"
    )

    harmonics, coefficients = fourier_series_coefficients(
        signal, period, 1
    )

    reconstructed = reconstruct_fourier_series(
        t, harmonics, coefficients, period
    )

    assert np.allclose(reconstructed, original, atol=1e-5)


def test_fourier_series_reconstruction_with_multiple_harmonics():
    period = 2.0
    t = np.linspace(0, period, 2001)

    original = (
        np.cos(2 * np.pi * t / period)
        + 0.5 * np.sin(4 * np.pi * t / period)
    )

    signal = Signal(
        t,
        original,
        "continuous",
        "Two Harmonic Signal"
    )

    harmonics, coefficients = fourier_series_coefficients(
        signal, period, 2
    )

    reconstructed = reconstruct_fourier_series(
        t, harmonics, coefficients, period
    )

    assert np.allclose(reconstructed, original, atol=1e-5)


def test_fourier_series_rejects_wrong_domain():
    signal = Signal(
        np.array([0, 1, 2]),
        np.array([1.0, 2.0, 1.0]),
        "discrete",
        "Discrete Signal"
    )

    with pytest.raises(ValueError):
        fourier_series_coefficients(signal, 2.0, 3)


def test_fourier_series_rejects_invalid_period():
    t = np.linspace(0, 1, 101)

    signal = Signal(
        t,
        np.ones_like(t),
        "continuous",
        "Constant"
    )

    with pytest.raises(ValueError):
        fourier_series_coefficients(signal, 0.0, 3)

    with pytest.raises(ValueError):
        fourier_series_coefficients(signal, 2.0, 3)


def test_fourier_series_rejects_invalid_harmonic_count():
    t = np.linspace(0, 1, 101)

    signal = Signal(
        t,
        np.ones_like(t),
        "continuous",
        "Constant"
    )

    with pytest.raises(ValueError):
        fourier_series_coefficients(signal, 1.0, -1)

    with pytest.raises(ValueError):
        fourier_series_coefficients(signal, 1.0, 2.5)


def test_reconstruction_rejects_mismatched_arrays():
    with pytest.raises(ValueError):
        reconstruct_fourier_series(
            np.array([0.0, 1.0]),
            np.array([-1, 0, 1]),
            np.array([1.0, 2.0]),
            2.0
        )
