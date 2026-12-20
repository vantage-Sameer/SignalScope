
import numpy as np
import pytest

from core.signals import Signal
from visualization.frequency_domain import (
    plot_spectrum,
    plot_fourier_reconstruction,
    plot_harmonic_contributions,
)


def test_plot_spectrum():
    omega = np.linspace(-np.pi, np.pi, 100)
    spectrum = np.exp(-1j * omega)

    fig, axes = plot_spectrum(omega, spectrum)

    assert len(axes) == 2
    assert len(fig.axes) == 2

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_spectrum_rejects_mismatched_arrays():
    with pytest.raises(ValueError):
        plot_spectrum(
            np.array([0.0, 1.0]),
            np.array([1.0])
        )


def test_plot_fourier_reconstruction():
    t = np.linspace(0, 1, 100)
    values = np.sin(2 * np.pi * t)

    original = Signal(t, values, "continuous", "Original")
    reconstructed = Signal(
        t, values.copy(), "continuous", "Reconstructed"
    )

    fig, axes = plot_fourier_reconstruction(
        original, reconstructed
    )

    assert len(axes) == 2

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_reconstruction_rejects_different_axes():
    original = Signal(
        np.array([0.0, 1.0, 2.0]),
        np.array([1.0, 2.0, 1.0]),
        "continuous",
        "Original"
    )

    reconstructed = Signal(
        np.array([0.0, 1.5, 2.0]),
        np.array([1.0, 2.0, 1.0]),
        "continuous",
        "Reconstructed"
    )

    with pytest.raises(ValueError):
        plot_fourier_reconstruction(original, reconstructed)


def test_plot_harmonic_contributions():
    t = np.linspace(0, 1, 100)

    harmonics = np.array([-1, 0, 1])
    coefficients = np.array([0.25, 0.0, 0.25])

    fig, axes = plot_harmonic_contributions(
        t, harmonics, coefficients, 1.0
    )

    assert len(axes) == 2

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_harmonic_plot_rejects_invalid_period():
    with pytest.raises(ValueError):
        plot_harmonic_contributions(
            np.array([0.0, 1.0]),
            np.array([0]),
            np.array([1.0]),
            0.0
        )
