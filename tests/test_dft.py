
import numpy as np
import pytest

from core.dft import dft, idft


def test_dft_of_impulse():
    x = np.array([1, 0, 0, 0])

    expected = np.ones(4, dtype=complex)

    assert np.allclose(dft(x), expected)


def test_dft_of_constant_sequence():
    x = np.ones(4)

    expected = np.array([4, 0, 0, 0], dtype=complex)

    assert np.allclose(dft(x), expected)


def test_dft_of_complex_sequence():
    x = np.array([1 + 2j, 3 - 1j, -2j])

    assert np.allclose(dft(x), np.fft.fft(x))


def test_idft_reconstructs_real_sequence():
    x = np.array([1, 2, 3, 4])

    assert np.allclose(idft(dft(x)), x)


def test_idft_reconstructs_complex_sequence():
    x = np.array([1 + 2j, 3 - 1j, 4j])

    assert np.allclose(idft(dft(x)), x)


def test_dft_matches_numpy():
    rng = np.random.default_rng(42)

    for N in [2, 3, 4, 7, 8, 16]:
        x = rng.random(N) + 1j * rng.random(N)

        assert np.allclose(dft(x), np.fft.fft(x))


def test_empty_input_rejected():
    with pytest.raises(ValueError):
        dft([])


def test_multidimensional_input_rejected():
    with pytest.raises(ValueError):
        dft([[1, 2], [3, 4]])


def test_non_finite_input_rejected():
    with pytest.raises(ValueError):
        dft([1, np.inf, 3])


def test_idft_invalid_input_rejected():
    with pytest.raises(ValueError):
        idft([])
