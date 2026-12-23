
import numpy as np
import pytest

from core.signals import Signal
from core.reconstruction import reconstruct_signal


def test_reconstruction_returns_continuous_signal():
    samples = Signal(
        np.arange(-10, 11),
        np.ones(21),
        "discrete",
        "Constant"
    )

    t = np.linspace(-0.05, 0.05, 101)

    reconstructed = reconstruct_signal(samples, 100, t)

    assert reconstructed.domain == "continuous"
    assert len(reconstructed) == len(t)


def test_reconstruction_preserves_time_axis():
    samples = Signal(
        np.arange(10),
        np.ones(10),
        "discrete",
        "Constant"
    )

    t = np.linspace(0, 0.09, 100)

    reconstructed = reconstruct_signal(samples, 100, t)

    assert np.array_equal(reconstructed.axis, t)


def test_reconstruction_at_sample_instants():
    indices = np.arange(-20, 21)
    values = np.sin(2 * np.pi * 5 * indices / 100)

    samples = Signal(
        indices,
        values,
        "discrete",
        "Sinusoid"
    )

    sample_times = indices / 100

    reconstructed = reconstruct_signal(
        samples,
        100,
        sample_times
    )

    assert np.allclose(reconstructed.values, values, atol=1e-10)


def test_reconstruction_matches_sinc_formula():
    indices = np.arange(-5, 6)
    values = np.cos(indices)

    samples = Signal(indices, values, "discrete", "Test")

    t = np.array([-0.025, 0.015, 0.035])
    fs = 100

    expected = np.array([
        np.sum(values * np.sinc((time - indices / fs) * fs))
        for time in t
    ])

    reconstructed = reconstruct_signal(samples, fs, t)

    assert np.allclose(reconstructed.values, expected)


def test_reconstruction_of_zero_signal():
    samples = Signal(
        np.arange(-10, 11),
        np.zeros(21),
        "discrete",
        "Zero"
    )

    t = np.linspace(-0.1, 0.1, 101)

    reconstructed = reconstruct_signal(samples, 100, t)

    assert np.allclose(reconstructed.values, 0)


def test_reconstruction_with_negative_indices():
    indices = np.arange(-10, 11)
    values = np.ones(21)

    samples = Signal(indices, values, "discrete", "Constant")

    t = np.array([-0.05, 0.0, 0.05])

    reconstructed = reconstruct_signal(samples, 100, t)

    assert np.allclose(reconstructed.values, [1, 1, 1])


def test_continuous_signal_rejected():
    samples = Signal(
        np.linspace(0, 1, 100),
        np.ones(100),
        "continuous",
        "Continuous"
    )

    with pytest.raises(ValueError):
        reconstruct_signal(samples, 100, np.linspace(0, 1, 100))


def test_invalid_input_rejected():
    with pytest.raises(TypeError):
        reconstruct_signal([1, 2, 3], 100, np.linspace(0, 1, 10))


@pytest.mark.parametrize("frequency", [0, -1, np.inf, np.nan])
def test_invalid_sampling_frequency(frequency):
    samples = Signal(
        np.arange(10),
        np.ones(10),
        "discrete",
        "Test"
    )

    with pytest.raises(ValueError):
        reconstruct_signal(samples, frequency, np.linspace(0, 1, 10))


@pytest.mark.parametrize(
    "time_axis",
    [
        [],
        [[0, 1], [2, 3]],
        [0, np.nan, 1],
        [0, 1, 0.5]
    ]
)
def test_invalid_time_axis(time_axis):
    samples = Signal(
        np.arange(10),
        np.ones(10),
        "discrete",
        "Test"
    )

    with pytest.raises(ValueError):
        reconstruct_signal(samples, 100, time_axis)
