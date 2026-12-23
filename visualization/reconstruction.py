
import matplotlib.pyplot as plt
import numpy as np

from core.signals import Signal
from core.reconstruction import reconstruct_signal



def plot_reconstruction_comparison(
    original_signal: Signal,
    sampled_signal: Signal,
    reconstructed_signal: Signal,
    sampling_frequency: float,
    title="Signal Reconstruction"
):
    """
    Compare original, sampled and reconstructed signals,
    alongside reconstruction error.
    """

    from core.sampling import _validate_sampling_frequency

    if not isinstance(original_signal, Signal):
        raise TypeError("Original input must be a Signal object.")

    if not isinstance(sampled_signal, Signal):
        raise TypeError("Sampled input must be a Signal object.")

    if not isinstance(reconstructed_signal, Signal):
        raise TypeError("Reconstructed input must be a Signal object.")

    if original_signal.domain != "continuous":
        raise ValueError("Original signal must be continuous-time.")

    if sampled_signal.domain != "discrete":
        raise ValueError("Sampled signal must be discrete-time.")

    if reconstructed_signal.domain != "continuous":
        raise ValueError("Reconstructed signal must be continuous-time.")

    _validate_sampling_frequency(sampling_frequency)

    if not np.array_equal(original_signal.axis, reconstructed_signal.axis):
        raise ValueError(
            "Original and reconstructed signals must have identical time axes."
        )

    sample_times = sampled_signal.axis / sampling_frequency

    tolerance = 1e-10 * max(
        1.0,
        abs(original_signal.axis[0]),
        abs(original_signal.axis[-1])
    )

    if (
        np.any(sample_times < original_signal.axis[0] - tolerance)
        or np.any(sample_times > original_signal.axis[-1] + tolerance)
    ):
        raise ValueError("Sample instants must lie within the original signal range.")

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]}
    )

    axes[0].plot(
        original_signal.axis,
        original_signal.values,
        linewidth=2,
        label="Original signal"
    )

    axes[0].plot(
        reconstructed_signal.axis,
        reconstructed_signal.values,
        linestyle="--",
        linewidth=1.8,
        label="Reconstructed signal"
    )

    markerline, stemlines, baseline = axes[0].stem(
        sample_times,
        sampled_signal.values,
        linefmt="C2-",
        markerfmt="C2o",
        basefmt=" ",
        label="Samples"
    )

    plt.setp(stemlines, linewidth=1, alpha=0.65)
    plt.setp(markerline, markersize=5)

    axes[0].set_title("Original vs Reconstructed Signal")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend(frameon=False)
    axes[0].grid(True, alpha=0.25)

    error = original_signal.values - reconstructed_signal.values

    axes[1].plot(
        original_signal.axis,
        error,
        linewidth=1.5,
        label="Reconstruction error"
    )

    axes[1].axhline(0, color="black", linewidth=0.8, alpha=0.5)

    axes[1].set_title("Reconstruction Error")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Error")
    axes[1].grid(True, alpha=0.25)

    axes[0].set_xlim(
        original_signal.axis[0],
        original_signal.axis[-1]
    )

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()

    return fig, axes

