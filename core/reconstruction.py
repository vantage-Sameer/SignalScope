
import numpy as np

from core.signals import Signal
from core.sampling import _validate_sampling_frequency


def reconstruct_signal(
    sampled_signal: Signal,
    sampling_frequency: float,
    time_axis
) -> Signal:
    """
    Reconstruct a continuous-time signal using finite sinc interpolation.

    x_r(t) = sum_n x[n] sinc((t - nTs) / Ts)

    The finite sum approximates ideal infinite-duration
    reconstruction and may exhibit boundary effects.
    """

    if not isinstance(sampled_signal, Signal):
        raise TypeError("Input must be a Signal object.")

    if sampled_signal.domain != "discrete":
        raise ValueError("Reconstruction requires a discrete-time signal.")

    _validate_sampling_frequency(sampling_frequency)

    time_axis = np.asarray(time_axis, dtype=float)

    if time_axis.ndim != 1 or len(time_axis) == 0:
        raise ValueError("Time axis must be a non-empty one-dimensional array.")

    if not np.all(np.isfinite(time_axis)):
        raise ValueError("Time axis must contain finite values.")

    if len(time_axis) > 1 and not np.all(np.diff(time_axis) > 0):
        raise ValueError("Time axis must be strictly increasing.")

    # Convert discrete indices into their physical sampling instants.
    sample_times = sampled_signal.axis / sampling_frequency

    # Calculate normalized time differences for every sample.
    arguments = (
        time_axis[:, np.newaxis] - sample_times[np.newaxis, :]
    ) * sampling_frequency

    # Apply sinc interpolation and sum contributions from all samples.
    reconstructed_values = np.sum(
        sampled_signal.values[np.newaxis, :] * np.sinc(arguments),
        axis=1
    )

    return Signal(
        axis=time_axis,
        values=reconstructed_values,
        domain="continuous",
        name=f"Reconstructed {sampled_signal.name}"
    )
