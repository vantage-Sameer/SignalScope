
import matplotlib.pyplot as plt
import numpy as np


def plot_spectrum(
    frequency_axis,
    spectrum,
    frequency_label="Angular Frequency (rad/s)",
    title="Frequency Spectrum"
):
    """
    Plot magnitude and phase spectra of a complex Fourier transform.
    """
    frequency_axis = np.asarray(frequency_axis)
    spectrum = np.asarray(spectrum)

    if (
        frequency_axis.ndim != 1
        or spectrum.ndim != 1
        or len(frequency_axis) != len(spectrum)
        or len(spectrum) == 0
    ):
        raise ValueError(
            "Frequency axis and spectrum must be non-empty "
            "1D arrays of equal length."
        )

    if not np.all(np.isfinite(frequency_axis)):
        raise ValueError("Frequency axis must be finite.")

    if not np.all(np.isfinite(spectrum)):
        raise ValueError("Spectrum must be finite.")

    magnitude = np.abs(spectrum)
    phase = np.angle(spectrum)

    fig, axes = plt.subplots(
        2, 1,
        figsize=(10, 7),
        sharex=True
    )

    axes[0].plot(frequency_axis, magnitude, linewidth=2)
    axes[0].set_title("Magnitude Spectrum")
    axes[0].set_ylabel("|X|")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(frequency_axis, phase, linewidth=2)
    axes[1].set_title("Phase Spectrum")
    axes[1].set_xlabel(frequency_label)
    axes[1].set_ylabel("Phase (rad)")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()

    return fig, axes


def plot_fourier_reconstruction(
    original,
    reconstructed,
    title="Fourier Series Reconstruction"
):
    """
    Compare an original signal with its Fourier Series reconstruction.
    """
    if original.domain != "continuous":
        raise ValueError("Original signal must be continuous-time.")

    if reconstructed.domain != "continuous":
        raise ValueError(
            "Reconstructed signal must be continuous-time."
        )

    if not np.array_equal(original.axis, reconstructed.axis):
        raise ValueError(
            "Both signals must have identical time axes."
        )

    fig, axes = plt.subplots(
        2, 1,
        figsize=(10, 7),
        sharex=True
    )

    axes[0].plot(
        original.axis,
        original.values,
        label="Original",
        linewidth=2
    )
    axes[0].plot(
        reconstructed.axis,
        reconstructed.values,
        linestyle="--",
        label="Reconstructed",
        linewidth=2
    )

    axes[0].set_title("Signal Comparison")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    error = original.values - reconstructed.values

    axes[1].plot(
        original.axis,
        error,
        linewidth=1.5
    )

    axes[1].set_title("Reconstruction Error")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Error")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()

    return fig, axes


def plot_harmonic_contributions(
    time_axis,
    harmonics,
    coefficients,
    period
):
    """
    Plot individual harmonic contributions and their cumulative sum.
    """
    time_axis = np.asarray(time_axis, dtype=float)
    harmonics = np.asarray(harmonics)
    coefficients = np.asarray(coefficients)

    if time_axis.ndim != 1 or len(time_axis) == 0:
        raise ValueError("Time axis must be a non-empty 1D array.")

    if harmonics.ndim != 1 or coefficients.ndim != 1:
        raise ValueError("Harmonics and coefficients must be 1D.")

    if len(harmonics) == 0 or len(harmonics) != len(coefficients):
        raise ValueError("Harmonics and coefficients must match.")

    if not np.all(np.isfinite(time_axis)):
        raise ValueError("Time axis must be finite.")

    if not np.all(np.isfinite(coefficients)):
        raise ValueError("Coefficients must be finite.")

    if not np.issubdtype(harmonics.dtype, np.integer):
        raise ValueError("Harmonic indices must be integers.")

    if not np.isfinite(period) or period <= 0:
        raise ValueError("Period must be positive and finite.")

    omega_0 = 2 * np.pi / period

    fig, axes = plt.subplots(
        2, 1,
        figsize=(10, 8),
        sharex=True
    )

    cumulative = np.zeros(len(time_axis), dtype=complex)

    for k, coefficient in zip(harmonics, coefficients):
        contribution = (
            coefficient
            * np.exp(1j * k * omega_0 * time_axis)
        )

        cumulative += contribution

        axes[0].plot(
            time_axis,
            np.real(contribution),
            label=f"k = {k}"
        )

        axes[1].plot(
            time_axis,
            np.real(cumulative),
            label=f"Up to k = {k}"
        )

    axes[0].set_title("Individual Harmonic Contributions")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Cumulative Fourier Reconstruction")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()

    return fig, axes
