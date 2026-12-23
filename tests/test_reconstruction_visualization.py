
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from core.signals import sinusoid
from core.sampling import sample_signal
from core.reconstruction import reconstruct_signal

from visualization.reconstruction import (
    plot_reconstruction_comparison
)


def create_reconstruction_signals():
    t = np.linspace(0, 1, 1001)

    original = sinusoid(t, frequency=2)

    sampled = sample_signal(
        original,
        sampling_frequency=20
    )

    reconstructed = reconstruct_signal(
        sampled,
        sampling_frequency=20,
        time_axis=t
    )

    return original, sampled, reconstructed


def test_plot_reconstruction_comparison():
    original, sampled, reconstructed = create_reconstruction_signals()

    fig, axes = plot_reconstruction_comparison(
        original,
        sampled,
        reconstructed,
        20
    )

    assert fig is not None
    assert len(axes) == 2

    plt.close(fig)


def test_reconstruction_plot_contains_samples():
    original, sampled, reconstructed = create_reconstruction_signals()

    fig, axes = plot_reconstruction_comparison(
        original,
        sampled,
        reconstructed,
        20
    )

    assert len(axes[0].collections) >= 1

    plt.close(fig)


def test_reconstruction_plot_rejects_invalid_sampling_frequency():
    original, sampled, reconstructed = create_reconstruction_signals()

    with pytest.raises(ValueError):
        plot_reconstruction_comparison(
            original,
            sampled,
            reconstructed,
            0
        )


def test_reconstruction_plot_rejects_mismatched_time_axes():
    original, sampled, reconstructed = create_reconstruction_signals()

    reconstructed.axis = reconstructed.axis + 1

    with pytest.raises(ValueError):
        plot_reconstruction_comparison(
            original,
            sampled,
            reconstructed,
            20
        )


def test_reconstruction_plot_rejects_discrete_original():
    original, sampled, reconstructed = create_reconstruction_signals()

    original.domain = "discrete"

    with pytest.raises(ValueError):
        plot_reconstruction_comparison(
            original,
            sampled,
            reconstructed,
            20
        )
