
import numpy as np
import matplotlib.pyplot as plt

from core.spectral_analysis import (
    window_values,
    apply_window,
    one_sided_spectrum,
    frequency_bins,
)


def _validate_signal(signal):
    signal = np.asarray(signal)

    if signal.ndim != 1 or len(signal) == 0:
        raise ValueError("Signal must be a non-empty 1D array.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal must contain finite values.")

    if np.iscomplexobj(signal):
        raise ValueError("This visualization requires a real-valued signal.")

    return signal


def _validate_sample_rate(sample_rate):
    if not np.isscalar(sample_rate) or not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("Sample rate must be a positive finite number.")

    return float(sample_rate)


def plot_window_comparison(length):
    """Plot rectangular, Hann and Hamming window shapes."""
    windows = ["rectangular", "hann", "hamming"]
    n = np.arange(length)

    fig, ax = plt.subplots(figsize=(9, 4.5))

    for name in windows:
        ax.plot(n, window_values(name, length), label=name.capitalize())

    ax.set_title("Window Function Comparison")
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    return fig, ax


def plot_windowed_signal(signal, window="hann"):
    """Compare a signal before and after windowing."""
    signal = _validate_signal(signal)
    windowed = apply_window(signal, window)

    n = np.arange(len(signal))

    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.plot(n, signal, label="Original", alpha=0.8)
    ax.plot(n, windowed, label=f"{window.capitalize()} Windowed", linewidth=2)

    ax.set_title("Effect of Windowing in Time Domain")
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    return fig, ax


def plot_spectral_leakage(signal, sample_rate, n_fft=None):
    """
    Compare the spectra obtained using rectangular, Hann and Hamming windows.
    """
    signal = _validate_signal(signal)
    sample_rate = _validate_sample_rate(sample_rate)

    windows = ["rectangular", "hann", "hamming"]

    fig, ax = plt.subplots(figsize=(9, 4.5))

    for name in windows:
        frequencies, amplitude = one_sided_spectrum(
            signal,
            sample_rate,
            n_fft=n_fft,
            window=name,
        )

        # Avoid log(0) while displaying the spectrum in dB.
        amplitude_db = 20 * np.log10(np.maximum(amplitude, 1e-12))

        ax.plot(frequencies, amplitude_db, label=name.capitalize())

    ax.set_title("Spectral Leakage and Windowing")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    return fig, ax


def plot_zero_padding_comparison(signal, sample_rate, fft_lengths):
    """Compare spectra for different zero-padding lengths."""
    signal = _validate_signal(signal)
    sample_rate = _validate_sample_rate(sample_rate)

    if not isinstance(fft_lengths, (list, tuple, np.ndarray)):
        raise ValueError("FFT lengths must be a list or array.")

    fft_lengths = list(fft_lengths)

    if not fft_lengths:
        raise ValueError("At least one FFT length is required.")

    if any(
        not isinstance(length, (int, np.integer))
        or isinstance(length, (bool, np.bool_))
        or length < len(signal)
        for length in fft_lengths
    ):
        raise ValueError("Every FFT length must be an integer at least as large as the signal.")

    fig, ax = plt.subplots(figsize=(9, 4.5))

    for length in fft_lengths:
        frequencies, amplitude = one_sided_spectrum(
            signal,
            sample_rate,
            n_fft=length,
            window="rectangular",
        )

        ax.plot(
            frequencies,
            amplitude,
            marker=".",
            markersize=3,
            label=f"NFFT = {length}",
        )

    ax.set_title("Effect of Zero-Padding on Frequency Sampling")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    return fig, ax


def plot_dft_fft_comparison(dft_spectrum, fft_spectrum, sample_rate):
    """Compare the magnitude spectra produced by DFT and FFT."""
    dft_spectrum = np.asarray(dft_spectrum, dtype=complex)
    fft_spectrum = np.asarray(fft_spectrum, dtype=complex)
    sample_rate = _validate_sample_rate(sample_rate)

    if (
        dft_spectrum.ndim != 1
        or fft_spectrum.ndim != 1
        or len(dft_spectrum) == 0
        or len(dft_spectrum) != len(fft_spectrum)
    ):
        raise ValueError("DFT and FFT spectra must be non-empty 1D arrays of equal length.")

    if not np.all(np.isfinite(dft_spectrum)) or not np.all(np.isfinite(fft_spectrum)):
        raise ValueError("Spectra must contain finite values.")

    N = len(dft_spectrum)

    if N & (N - 1):
        raise ValueError("Spectrum length must be a power of two.")

    if not np.allclose(dft_spectrum, fft_spectrum, rtol=1e-7, atol=1e-9):
        raise ValueError("DFT and FFT spectra do not match within numerical tolerance.")

    frequencies = frequency_bins(sample_rate, N, one_sided=True)
    half = N // 2 + 1

    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.plot(
        frequencies,
        np.abs(dft_spectrum[:half]),
        label="Direct DFT",
        linestyle="--",
    )

    ax.plot(
        frequencies,
        np.abs(fft_spectrum[:half]),
        label="Radix-2 FFT",
        marker=".",
        markersize=4,
    )

    ax.set_title("Direct DFT vs Radix-2 FFT")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    return fig, ax
