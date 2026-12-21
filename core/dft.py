
import numpy as np


def _validate_sequence(signal):
    """Validate and convert a finite, non-empty 1D sequence."""
    signal = np.asarray(signal, dtype=complex)

    if signal.ndim != 1 or len(signal) == 0:
        raise ValueError("Input must be a non-empty 1D sequence.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Input sequence must contain finite values.")

    return signal


def dft(signal):
    """
    Compute the Discrete Fourier Transform directly.

    Complexity: O(N^2)
    """
    signal = _validate_sequence(signal)
    N = len(signal)

    n = np.arange(N)
    k = np.arange(N)

    twiddle_matrix = np.exp(-2j * np.pi * np.outer(k, n) / N)

    return twiddle_matrix @ signal


def idft(spectrum):
    """
    Compute the Inverse Discrete Fourier Transform directly.

    Complexity: O(N^2)
    """
    spectrum = _validate_sequence(spectrum)
    N = len(spectrum)

    n = np.arange(N)
    k = np.arange(N)

    twiddle_matrix = np.exp(2j * np.pi * np.outer(n, k) / N)

    return (twiddle_matrix @ spectrum) / N
