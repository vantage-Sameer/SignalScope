
import numpy as np
import pytest

from core.fft import fft, ifft, bit_reversal_permutation


def test_bit_reversal_for_8_points():
    x = np.arange(8)

    expected = np.array([0, 4, 2, 6, 1, 5, 3, 7])

    assert np.array_equal(bit_reversal_permutation(x), expected)


def test_bit_reversal_for_4_points():
    x = np.arange(4)

    expected = np.array([0, 2, 1, 3])

    assert np.array_equal(bit_reversal_permutation(x), expected)


def test_fft_of_impulse():
    x = np.array([1, 0, 0, 0])

    assert np.allclose(fft(x), np.ones(4))


def test_fft_of_constant_sequence():
    x = np.ones(8)

    expected = np.zeros(8, dtype=complex)
    expected[0] = 8

    assert np.allclose(fft(x), expected)


def test_fft_matches_direct_dft():
    rng = np.random.default_rng(42)

    for N in [1, 2, 4, 8, 16, 32]:
        x = rng.random(N) + 1j * rng.random(N)

        assert np.allclose(fft(x), np.fft.fft(x))


def test_fft_matches_numpy_for_real_input():
    rng = np.random.default_rng(123)

    for N in [2, 4, 8, 16, 64]:
        x = rng.random(N)

        assert np.allclose(fft(x), np.fft.fft(x))


def test_ifft_reconstructs_real_sequence():
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8])

    assert np.allclose(ifft(fft(x)), x)


def test_ifft_reconstructs_complex_sequence():
    x = np.array([1 + 2j, 3 - 1j, 4j, -2 + 3j])

    assert np.allclose(ifft(fft(x)), x)


def test_ifft_matches_numpy():
    rng = np.random.default_rng(456)

    for N in [2, 4, 8, 16]:
        x = rng.random(N) + 1j * rng.random(N)

        assert np.allclose(ifft(x), np.fft.ifft(x))


def test_fft_rejects_non_power_of_two_length():
    with pytest.raises(ValueError):
        fft([1, 2, 3])


def test_fft_rejects_empty_input():
    with pytest.raises(ValueError):
        fft([])


def test_fft_rejects_multidimensional_input():
    with pytest.raises(ValueError):
        fft([[1, 2], [3, 4]])


def test_fft_rejects_non_finite_values():
    with pytest.raises(ValueError):
        fft([1, np.inf, 3, 4])


def test_bit_reversal_rejects_invalid_length():
    with pytest.raises(ValueError):
        bit_reversal_permutation([1, 2, 3])
