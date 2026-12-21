
import matplotlib.pyplot as plt
import numpy as np
import pytest

from visualization.spectral_analysis import (
    plot_window_comparison,
    plot_windowed_signal,
    plot_spectral_leakage,
    plot_zero_padding_comparison,
    plot_dft_fft_comparison,
)

from core.dft import dft
from core.fft import fft


def test_window_comparison():
    fig, ax = plot_window_comparison(32)

    assert len(ax.lines) == 3
    plt.close(fig)


def test_windowed_signal():
    x = np.ones(32)

    fig, ax = plot_windowed_signal(x, "hann")

    assert len(ax.lines) == 2
    plt.close(fig)


def test_windowed_signal_rejects_complex_input():
    with pytest.raises(ValueError):
        plot_windowed_signal([1 + 1j, 2 + 2j])


def test_spectral_leakage():
    N = 128
    n = np.arange(N)
    x = np.cos(2 * np.pi * 10.5 * n / N)

    fig, ax = plot_spectral_leakage(x, 128)

    assert len(ax.lines) == 3
    plt.close(fig)


def test_spectral_leakage_with_zero_padding():
    x = np.cos(2 * np.pi * np.arange(64) / 8)

    fig, ax = plot_spectral_leakage(x, 64, n_fft=256)

    assert len(ax.lines) == 3
    plt.close(fig)


def test_zero_padding_comparison():
    x = np.cos(2 * np.pi * np.arange(64) / 8)

    fig, ax = plot_zero_padding_comparison(x, 64, [64, 128, 256])

    assert len(ax.lines) == 3
    plt.close(fig)


def test_zero_padding_rejects_empty_lengths():
    with pytest.raises(ValueError):
        plot_zero_padding_comparison([1, 2, 3, 4], 100, [])


def test_zero_padding_rejects_short_length():
    with pytest.raises(ValueError):
        plot_zero_padding_comparison([1, 2, 3, 4], 100, [2, 8])


def test_zero_padding_rejects_non_integer_length():
    with pytest.raises(ValueError):
        plot_zero_padding_comparison([1, 2, 3, 4], 100, [8.5])


def test_dft_fft_comparison():
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8])

    fig, ax = plot_dft_fft_comparison(dft(x), fft(x), 8000)

    assert len(ax.lines) == 2
    plt.close(fig)


def test_dft_fft_comparison_rejects_different_spectra():
    x = np.array([1, 2, 3, 4])

    with pytest.raises(ValueError):
        plot_dft_fft_comparison(dft(x), fft(x) + 1, 1000)


def test_dft_fft_comparison_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        plot_dft_fft_comparison([1, 2, 3, 4], [1, 2, 3, 4, 5, 6, 7, 8], 1000)


def test_dft_fft_comparison_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        plot_dft_fft_comparison([1, 2, 3], [1, 2, 3], 1000)


def test_spectral_leakage_rejects_invalid_sample_rate():
    with pytest.raises(ValueError):
        plot_spectral_leakage([1, 2, 3, 4], 0)


def test_window_comparison_invalid_length():
    with pytest.raises(ValueError):
        plot_window_comparison(0)
