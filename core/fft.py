
import numpy as np


def _validate_sequence(signal):
    """Validate and convert a finite, non-empty 1D sequence."""
    signal = np.asarray(signal, dtype=complex)

    if signal.ndim != 1 or len(signal) == 0:
        raise ValueError("Input must be a non-empty 1D sequence.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Input sequence must contain finite values.")

    N = len(signal)

    if N & (N - 1):
        raise ValueError("FFT input length must be a power of two.")

    return signal


def bit_reversal_permutation(signal):
    """Reorder a sequence using bit-reversed indices."""
    signal = np.asarray(signal)

    if signal.ndim != 1 or len(signal) == 0:
        raise ValueError("Input must be a non-empty 1D sequence.")

    N = len(signal)

    if N & (N - 1):
        raise ValueError("Sequence length must be a power of two.")

    bits = N.bit_length() - 1

    reversed_indices = np.zeros(N, dtype=int)

    for i in range(N):
        reversed_indices[i] = int(
            format(i, f"0{bits}b")[::-1], 2
        )

    return signal[reversed_indices]


def fft(signal):
    """
    Compute the FFT using iterative radix-2 DIT.

    Complexity: O(N log N)
    """
    x = _validate_sequence(signal)
    N = len(x)

    x = bit_reversal_permutation(x)

    block_size = 2

    while block_size <= N:
        half_size = block_size // 2

        twiddles = np.exp(
            -2j * np.pi * np.arange(half_size) / block_size
        )

        for start in range(0, N, block_size):
            even = x[start:start + half_size].copy()
            odd = x[start + half_size:start + block_size].copy()

            product = twiddles * odd

            x[start:start + half_size] = even + product
            x[start + half_size:start + block_size] = even - product

        block_size *= 2

    return x


def ifft(spectrum):
    """
    Compute the inverse FFT using the forward FFT.

    Complexity: O(N log N)
    """
    spectrum = _validate_sequence(spectrum)

    return np.conjugate(
        fft(np.conjugate(spectrum))
    ) / len(spectrum)
