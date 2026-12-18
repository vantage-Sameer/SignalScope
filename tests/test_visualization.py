
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from core.signals import (
    continuous_axis,
    discrete_axis,
    sinusoid,
    unit_impulse,
)

from visualization.time_domain import plot_signal


def test_continuous_signal_plot():
    t = continuous_axis(0, 1, 100)
    signal = sinusoid(t)

    fig, ax = plot_signal(signal)

    assert ax.get_xlabel() == "Time (t)"
    assert ax.get_ylabel() == "Amplitude x(t)"
    assert ax.get_title() == "Sinusoid"
    assert len(ax.lines) >= 3

    plt.close(fig)


def test_discrete_signal_plot():
    n = discrete_axis(-3, 3)
    signal = unit_impulse(n)

    fig, ax = plot_signal(signal)

    assert ax.get_xlabel() == "Sample index (n)"
    assert ax.get_ylabel() == "Amplitude x[n]"
    assert ax.get_title() == "Unit Impulse"
    assert len(ax.containers) == 1

    plt.close(fig)


def test_plot_with_existing_axes():
    t = continuous_axis(0, 1, 100)
    signal = sinusoid(t)

    fig, ax = plt.subplots()

    returned_fig, returned_ax = plot_signal(signal, ax=ax)

    assert returned_fig is fig
    assert returned_ax is ax

    plt.close(fig)
