
import numpy as np


def _validate_signal(signal):
    """Validate and convert a finite, non-empty 1D signal."""
    signal = np.asarray(signal)

    if signal.ndim != 1 or len(signal) == 0:
        raise ValueError("Signal must be a non-empty 1D array.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal must contain finite values.")

    return signal


def _validate_sample_rate(sample_rate):
    if not np.isscalar(sample_rate):
        raise ValueError("Sample rate must be a positive finite number.")

    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("Sample rate must be a positive finite number.")

    return float(sample_rate)


def window_values(name, length):
    """
    Generate a periodic window.

    Supported windows: rectangular, hann, hamming.
    """
    if not isinstance(length, (int, np.integer)) or isinstance(length, (bool, np.bool_)) or length <= 0:
        raise ValueError("Window length must be a positive integer.")

    if not isinstance(name, str):
        raise ValueError("Window name must be a string.")

    name = name.lower()
    n = np.arange(length)

    if name == "rectangular":
        return np.ones(length)

    if name == "hann":
        return 0.5 - 0.5 * np.cos(2 * np.pi * n / length)

    if name == "hamming":
        return 0.54 - 0.46 * np.cos(2 * np.pi * n / length)

    raise ValueError("Unsupported window. Choose rectangular, hann, or hamming.")


def apply_window(signal, name="rectangular"):
    """Apply a periodic window to a finite-length signal."""
    signal = _validate_signal(signal)
    window = window_values(name, len(signal))

    return signal * window


def coherent_gain(window):
    """
    Calculate the coherent gain of a window.

    Coherent gain = mean(window values).
    """
    window = _validate_signal(window)

    gain = np.mean(window)

    if np.isclose(gain, 0):
        raise ValueError("Window coherent gain must be non-zero.")

    return float(gain)


def zero_pad(signal, target_length):
    """Extend a signal to target_length by appending zeros."""
    signal = _validate_signal(signal)

    if not isinstance(target_length, (int, np.integer)) or isinstance(target_length, (bool, np.bool_)):
        raise ValueError("Target length must be an integer.")

    if target_length < len(signal):
        raise ValueError("Target length cannot be shorter than the signal.")

    return np.pad(signal, (0, target_length - len(signal)))


def frequency_bins(sample_rate, n_fft, one_sided=False):
    """Calculate DFT frequency bins in Hz."""
    sample_rate = _validate_sample_rate(sample_rate)

    if not isinstance(n_fft, (int, np.integer)) or isinstance(n_fft, (bool, np.bool_)) or n_fft <= 0:
        raise ValueError("FFT length must be a positive integer.")

    if not isinstance(one_sided, (bool, np.bool_)):
        raise ValueError("one_sided must be a boolean.")

    if one_sided:
        return np.fft.rfftfreq(n_fft, d=1 / sample_rate)

    return np.fft.fftfreq(n_fft, d=1 / sample_rate)


def one_sided_spectrum(signal, sample_rate, n_fft=None, window="rectangular"):
    """
    Calculate a coherent-gain-corrected one-sided amplitude spectrum.

    The input must be real-valued.

    Returns:
        frequencies: Frequency bins in Hz.
        amplitude: One-sided amplitude spectrum.
    """
    signal = _validate_signal(signal)
    sample_rate = _validate_sample_rate(sample_rate)

    if np.iscomplexobj(signal):
        raise ValueError("One-sided amplitude spectrum requires a real-valued signal.")

    N = len(signal)

    if n_fft is None:
        n_fft = N

    if not isinstance(n_fft, (int, np.integer)) or isinstance(n_fft, (bool, np.bool_)):
        raise ValueError("FFT length must be an integer.")

    if n_fft < N:
        raise ValueError("FFT length cannot be shorter than the signal.")

    windowed = apply_window(signal, window)
    weights = window_values(window, N)

    gain = coherent_gain(weights)

    padded = zero_pad(windowed, n_fft)

    spectrum = np.fft.rfft(padded)
    amplitude = np.abs(spectrum) / (N * gain)

    # Convert the two-sided amplitude to a one-sided amplitude.
    # DC is never doubled.
    if n_fft % 2 == 0:
        amplitude[1:-1] *= 2
    else:
        amplitude[1:] *= 2

    frequencies = frequency_bins(sample_rate, n_fft, one_sided=True)

    return frequencies, amplitude
