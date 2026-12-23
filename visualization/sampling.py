
import matplotlib.pyplot as plt
import numpy as np

from core.signals import Signal
from core.sampling import (
    _validate_sampling_frequency,
    sample_signal
)


def plot_sampling_comparison(
    continuous_signal: Signal,
    sampled_signal: Signal,
    sampling_frequency: float,
    title="Continuous-Time vs Sampled Signal"
):
    """
    Compare a continuous-time signal with its discrete samples.
    """

    if not isinstance(continuous_signal, Signal):
        raise TypeError("Continuous input must be a Signal object.")

    if not isinstance(sampled_signal, Signal):
        raise TypeError("Sampled input must be a Signal object.")

    if continuous_signal.domain != "continuous":
        raise ValueError("Original signal must be continuous-time.")

    if sampled_signal.domain != "discrete":
        raise ValueError("Sampled signal must be discrete-time.")

    _validate_sampling_frequency(sampling_frequency)

    sample_times = sampled_signal.axis / sampling_frequency

    tolerance = 1e-10 * max(
        1.0,
        abs(continuous_signal.axis[0]),
        abs(continuous_signal.axis[-1])
    )

    if (
        np.any(sample_times < continuous_signal.axis[0] - tolerance)
        or np.any(sample_times > continuous_signal.axis[-1] + tolerance)
    ):
        raise ValueError(
            "Sample instants must lie within the continuous signal's time range."
        )

    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.plot(
        continuous_signal.axis,
        continuous_signal.values,
        linewidth=2,
        label="Continuous signal",
        zorder=2
    )

    markerline, stemlines, baseline = ax.stem(
        sample_times,
        sampled_signal.values,
        linefmt="C1-",
        markerfmt="C1o",
        basefmt=" "
    )

    plt.setp(stemlines, linewidth=1.2, alpha=0.75)
    plt.setp(markerline, markersize=6, zorder=3)

    ax.set_title(title, fontsize=13, pad=10)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")

    ax.set_xlim(
        continuous_signal.axis[0],
        continuous_signal.axis[-1]
    )

    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", frameon=False)

    sampling_period = 1 / sampling_frequency

    ax.text(
        0.02,
        0.96,
        f"$f_s = {sampling_frequency:g}$ Hz    "
        f"$T_s = {sampling_period:.4g}$ s",
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=9
    )

    fig.tight_layout()

    return fig, ax


def plot_sampling_rate_comparison(
    continuous_signal: Signal,
    sampling_frequencies,
    title="Effect of Sampling Frequency"
):
    """
    Compare a continuous signal sampled at multiple frequencies.
    """

    if not isinstance(continuous_signal, Signal):
        raise TypeError("Input must be a Signal object.")

    if continuous_signal.domain != "continuous":
        raise ValueError("Input signal must be continuous-time.")

    sampling_frequencies = np.asarray(
        sampling_frequencies,
        dtype=float
    )

    if (
        sampling_frequencies.ndim != 1
        or len(sampling_frequencies) < 2
        or not np.all(np.isfinite(sampling_frequencies))
    ):
        raise ValueError(
            "Provide at least two finite sampling frequencies."
        )

    if np.any(sampling_frequencies <= 0):
        raise ValueError("Sampling frequencies must be positive.")

    if len(np.unique(sampling_frequencies)) != len(sampling_frequencies):
        raise ValueError("Sampling frequencies must be distinct.")

    fig, axes = plt.subplots(
        len(sampling_frequencies),
        1,
        figsize=(9, 3.2 * len(sampling_frequencies)),
        sharex=True
    )

    if len(sampling_frequencies) == 1:
        axes = [axes]

    for ax, fs in zip(axes, sampling_frequencies):

        sampled_signal = sample_signal(
            continuous_signal,
            fs
        )

        sample_times = sampled_signal.axis / fs

        ax.plot(
            continuous_signal.axis,
            continuous_signal.values,
            linewidth=1.8,
            label="Original signal",
            zorder=2
        )

        markerline, stemlines, baseline = ax.stem(
            sample_times,
            sampled_signal.values,
            linefmt="C1-",
            markerfmt="C1o",
            basefmt=" "
        )

        plt.setp(stemlines, linewidth=1, alpha=0.7)
        plt.setp(markerline, markersize=5)

        ax.set_ylabel("Amplitude")
        ax.set_title(
            f"Sampling frequency = {fs:g} Hz",
            loc="left",
            fontsize=10
        )

        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", frameon=False)

    axes[-1].set_xlabel("Time (s)")

    axes[-1].set_xlim(
        continuous_signal.axis[0],
        continuous_signal.axis[-1]
    )

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()

    return fig, axes


def plot_aliasing_comparison(
    signal_frequency: float,
    sampling_frequency: float,
    duration: float = 0.2,
    num_points: int = 2000
):
    """
    Visualize frequency aliasing for a cosine signal.

    The original and aliased cosine signals have identical
    samples at the specified sampling frequency.
    """

    from core.sampling import aliased_frequency

    if (
        not np.isscalar(signal_frequency)
        or isinstance(signal_frequency, (bool, np.bool_))
        or not np.isfinite(signal_frequency)
        or signal_frequency < 0
    ):
        raise ValueError(
            "Signal frequency must be a non-negative finite scalar."
        )

    _validate_sampling_frequency(sampling_frequency)

    if (
        not np.isscalar(duration)
        or isinstance(duration, (bool, np.bool_))
        or not np.isfinite(duration)
        or duration <= 0
    ):
        raise ValueError("Duration must be positive and finite.")

    if (
        not isinstance(num_points, (int, np.integer))
        or isinstance(num_points, (bool, np.bool_))
        or num_points < 2
    ):
        raise ValueError("Number of points must be an integer >= 2.")

    alias_frequency = aliased_frequency(
        signal_frequency,
        sampling_frequency
    )

    time_axis = np.linspace(0, duration, num_points)

    sample_indices = np.arange(
        0,
        int(np.floor(duration * sampling_frequency)) + 1
    )

    sample_times = sample_indices / sampling_frequency

    original_signal = np.cos(
        2 * np.pi * signal_frequency * time_axis
    )

    aliased_signal = np.cos(
        2 * np.pi * alias_frequency * time_axis
    )

    original_samples = np.cos(
        2 * np.pi * signal_frequency * sample_times
    )

    aliased_samples = np.cos(
        2 * np.pi * alias_frequency * sample_times
    )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9, 6),
        sharex=True
    )

    axes[0].plot(
        time_axis,
        original_signal,
        linewidth=1.8,
        label=f"Original: {signal_frequency:g} Hz"
    )

    axes[0].stem(
        sample_times,
        original_samples,
        linefmt="C1-",
        markerfmt="C1o",
        basefmt=" "
    )

    axes[1].plot(
        time_axis,
        aliased_signal,
        linewidth=1.8,
        label=f"Aliased: {alias_frequency:g} Hz"
    )

    axes[1].stem(
        sample_times,
        aliased_samples,
        linefmt="C1-",
        markerfmt="C1o",
        basefmt=" "
    )

    axes[0].set_title("Original Continuous-Time Signal")
    axes[1].set_title("Aliased Continuous-Time Signal")

    for ax in axes:
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", frameon=False)
        ax.set_ylim(-1.25, 1.25)

    axes[1].set_xlabel("Time (s)")

    fig.suptitle(
        f"Aliasing: {signal_frequency:g} Hz → "
        f"{alias_frequency:g} Hz "
        f"(Sampling at {sampling_frequency:g} Hz)",
        fontsize=13
    )

    fig.tight_layout()

    return fig, axes
