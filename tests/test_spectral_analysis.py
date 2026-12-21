
import numpy as np
import pytest

from core.spectral_analysis import (
    window_values,
    apply_window,
    coherent_gain,
    zero_pad,
    frequency_bins,
    one_sided_spectrum,
)


def test_rectangular_window():
    assert np.array_equal(window_values("rectangular", 8), np.ones(8))


def test_hann_window_values():
    window = window_values("hann", 8)

    assert np.isclose(window[0], 0)
    assert np.isclose(window[4], 1)
    assert np.allclose(window, 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(8) / 8))


def test_hamming_window_values():
    window = window_values("hamming", 8)

    expected = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(8) / 8)

    assert np.allclose(window, expected)


def test_window_names_are_case_insensitive():
    assert np.allclose(
        window_values("HANN", 8),
        window_values("hann", 8)
    )


def test_invalid_window_rejected():
    with pytest.raises(ValueError):
        window_values("blackman", 8)


def test_invalid_window_length_rejected():
    with pytest.raises(ValueError):
        window_values("hann", 0)


def test_apply_rectangular_window():
    x = np.array([1, 2, 3, 4])

    assert np.array_equal(apply_window(x), x)


def test_apply_hann_window():
    x = np.ones(8)

    assert np.allclose(apply_window(x, "hann"), window_values("hann", 8))


def test_coherent_gain():
    assert np.isclose(coherent_gain(np.ones(8)), 1.0)
    assert np.isclose(coherent_gain(window_values("hann", 8)), 0.5)


def test_zero_padding():
    x = np.array([1, 2, 3])

    expected = np.array([1, 2, 3, 0, 0, 0])

    assert np.array_equal(zero_pad(x, 6), expected)


def test_zero_padding_same_length():
    x = np.array([1, 2, 3])

    assert np.array_equal(zero_pad(x, 3), x)


def test_zero_padding_rejects_shorter_length():
    with pytest.raises(ValueError):
        zero_pad([1, 2, 3], 2)


def test_frequency_bins():
    frequencies = frequency_bins(8000, 8, one_sided=True)

    expected = np.array([0, 1000, 2000, 3000, 4000])

    assert np.allclose(frequencies, expected)


def test_two_sided_frequency_bins():
    frequencies = frequency_bins(8000, 8)

    expected = np.array([0, 1000, 2000, 3000, -4000, -3000, -2000, -1000])

    assert np.allclose(frequencies, expected)


def test_odd_length_one_sided_frequency_bins():
    frequencies = frequency_bins(8000, 7, one_sided=True)

    assert len(frequencies) == 4
    assert np.isclose(frequencies[-1], 8000 * 3 / 7)


def test_frequency_resolution():
    frequencies = frequency_bins(8000, 16, one_sided=True)

    assert np.isclose(frequencies[1] - frequencies[0], 500)


def test_one_sided_spectrum_recovers_sinusoid_amplitude():
    N = 128
    sample_rate = 128
    amplitude = 3.0
    bin_index = 8

    n = np.arange(N)
    x = amplitude * np.cos(2 * np.pi * bin_index * n / N)

    frequencies, spectrum = one_sided_spectrum(
        x, sample_rate, window="rectangular"
    )

    assert np.isclose(frequencies[bin_index], 8)
    assert np.isclose(spectrum[bin_index], amplitude)


def test_hann_window_amplitude_correction():
    N = 128
    sample_rate = 128
    amplitude = 2.5
    bin_index = 8

    n = np.arange(N)
    x = amplitude * np.cos(2 * np.pi * bin_index * n / N)

    _, spectrum = one_sided_spectrum(
        x, sample_rate, window="hann"
    )

    assert np.isclose(spectrum[bin_index], amplitude, atol=1e-10)


def test_zero_padding_increases_spectral_samples():
    N = 64
    n = np.arange(N)
    x = np.cos(2 * np.pi * 8 * n / N)

    frequencies, spectrum = one_sided_spectrum(
        x, 64, n_fft=256
    )

    assert len(frequencies) == 129
    assert len(spectrum) == 129


def test_zero_padding_does_not_change_coherent_gain_corrected_bin_amplitude():
    N = 64
    n = np.arange(N)
    x = 2 * np.cos(2 * np.pi * 8 * n / N)

    _, original = one_sided_spectrum(x, 64, n_fft=64)
    _, padded = one_sided_spectrum(x, 64, n_fft=256)

    assert np.isclose(original[8], 2.0)
    assert np.isclose(padded[32], 2.0)


def test_complex_signal_rejected_for_one_sided_spectrum():
    with pytest.raises(ValueError):
        one_sided_spectrum([1 + 1j, 2 + 2j], 100)


def test_invalid_sample_rate_rejected():
    with pytest.raises(ValueError):
        frequency_bins(0, 8)


def test_invalid_fft_length_rejected():
    with pytest.raises(ValueError):
        frequency_bins(1000, 0)


def test_windowed_spectrum_rejects_short_fft_length():
    with pytest.raises(ValueError):
        one_sided_spectrum([1, 2, 3, 4], 100, n_fft=2)


def test_non_finite_signal_rejected():
    with pytest.raises(ValueError):
        one_sided_spectrum([1, np.nan, 3], 100)


def test_zero_coherent_gain_rejected():
    with pytest.raises(ValueError):
        coherent_gain([1, -1])
