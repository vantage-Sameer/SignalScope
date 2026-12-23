
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

from core.signals import Signal, sinusoid
from core.sampling import sample_signal
from visualization.sampling import (
    plot_sampling_comparison,
    plot_sampling_rate_comparison
)

from visualization.sampling import plot_aliasing_comparison

def create_signals():
    t = np.linspace(0, 1, 1001)
    continuous = sinusoid(t, frequency=2)
    sampled = sample_signal(continuous, 10)

    return continuous, sampled


def test_plot_sampling_comparison():
    continuous, sampled = create_signals()

    fig, ax = plot_sampling_comparison(
        continuous,
        sampled,
        10
    )

    assert fig is not None
    assert ax is not None
    assert len(ax.lines) >= 1

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_contains_sample_markers():
    continuous, sampled = create_signals()

    fig, ax = plot_sampling_comparison(
        continuous,
        sampled,
        10
    )

    assert len(ax.collections) >= 1

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_rejects_discrete_original():
    continuous = Signal(
        np.arange(10),
        np.ones(10),
        "discrete",
        "Test"
    )

    _, sampled = create_signals()

    with pytest.raises(ValueError):
        plot_sampling_comparison(continuous, sampled, 10)


def test_plot_rejects_continuous_samples():
    continuous, _ = create_signals()

    with pytest.raises(ValueError):
        plot_sampling_comparison(continuous, continuous, 10)


def test_plot_rejects_invalid_sampling_frequency():
    continuous, sampled = create_signals()

    with pytest.raises(ValueError):
        plot_sampling_comparison(continuous, sampled, 0)


def test_plot_rejects_samples_outside_original_range():
    continuous = Signal(
        np.linspace(0, 1, 101),
        np.ones(101),
        "continuous",
        "Original"
    )

    sampled = Signal(
        np.array([-1, 0, 1]),
        np.ones(3),
        "discrete",
        "Sampled"
    )

    with pytest.raises(ValueError):
        plot_sampling_comparison(continuous, sampled, 10)


from visualization.sampling import plot_sampling_rate_comparison


def test_plot_sampling_rate_comparison():
    continuous, _ = create_signals()

    fig, axes = plot_sampling_rate_comparison(
        continuous,
        [5, 10, 20]
    )

    assert fig is not None
    assert len(axes) == 3

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_sampling_rate_comparison_rejects_single_frequency():
    continuous, _ = create_signals()

    with pytest.raises(ValueError):
        plot_sampling_rate_comparison(
            continuous,
            [10]
        )


def test_sampling_rate_comparison_rejects_duplicate_frequencies():
    continuous, _ = create_signals()

    with pytest.raises(ValueError):
        plot_sampling_rate_comparison(
            continuous,
            [10, 10]
        )


def test_sampling_rate_comparison_rejects_invalid_frequency():
    continuous, _ = create_signals()

    with pytest.raises(ValueError):
        plot_sampling_rate_comparison(
            continuous,
            [10, 0]
        )


def test_sampling_rate_comparison_rejects_discrete_signal():
    discrete = Signal(
        np.arange(10),
        np.ones(10),
        "discrete",
        "Test"
    )

    with pytest.raises(ValueError):
        plot_sampling_rate_comparison(
            discrete,
            [5, 10]
        )



def test_plot_aliasing_comparison():
    fig, axes = plot_aliasing_comparison(
        signal_frequency=70,
        sampling_frequency=100
    )

    assert fig is not None
    assert len(axes) == 2

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_aliasing_plot_shows_correct_frequency():
    fig, axes = plot_aliasing_comparison(
        signal_frequency=70,
        sampling_frequency=100
    )

    assert "70 Hz" in axes[0].get_title() or "70 Hz" in axes[0].get_legend().get_texts()[0].get_text()
    assert "30 Hz" in axes[1].get_title() or "30 Hz" in axes[1].get_legend().get_texts()[0].get_text()

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_aliasing_plot_rejects_negative_frequency():
    with pytest.raises(ValueError):
        plot_aliasing_comparison(-10, 100)


def test_aliasing_plot_rejects_invalid_sampling_frequency():
    with pytest.raises(ValueError):
        plot_aliasing_comparison(70, 0)


def test_aliasing_plot_rejects_invalid_duration():
    with pytest.raises(ValueError):
        plot_aliasing_comparison(70, 100, duration=0)


def test_aliasing_plot_rejects_invalid_num_points():
    with pytest.raises(ValueError):
        plot_aliasing_comparison(
            70,
            100,
            num_points=1
        )


def test_original_and_alias_samples_are_identical():
    fs = 100
    frequency = 70
    alias = 30

    sample_times = np.arange(21) / fs

    original = np.cos(2 * np.pi * frequency * sample_times)
    aliased = np.cos(2 * np.pi * alias * sample_times)

    assert np.allclose(original, aliased, atol=1e-12)
