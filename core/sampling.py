
import numpy as np

from core.signals import Signal


def _validate_sampling_frequency(sampling_frequency):
    """Validate the sampling frequency."""

    if (
        not np.isscalar(sampling_frequency)
        or isinstance(sampling_frequency, (bool, np.bool_))
        or not np.isfinite(sampling_frequency)
        or sampling_frequency <= 0
    ):
        raise ValueError("Sampling frequency must be a positive finite scalar.")


def sample_signal(
    signal: Signal,
    sampling_frequency: float
) -> Signal:
    """
    Uniformly sample a continuous-time signal.

    The resulting discrete signal uses integer sample indices n,
    with physical sampling instants t = n / sampling_frequency.

    Linear interpolation is used to estimate values between
    the available continuous-time samples.
    """

    if not isinstance(signal, Signal):
        raise TypeError("Input must be a Signal object.")

    if signal.domain != "continuous":
        raise ValueError("Only continuous-time signals can be sampled.")

    _validate_sampling_frequency(sampling_frequency)

    sampling_period = 1.0 / sampling_frequency

    # Determine the integer sample indices within the signal's time range.
    lower = signal.axis[0] * sampling_frequency
    upper = signal.axis[-1] * sampling_frequency

    tolerance = 1e-12 * max(1.0, abs(lower), abs(upper))

    n_start = int(np.ceil(lower - tolerance))
    n_stop = int(np.floor(upper + tolerance))

    if n_start > n_stop:
        raise ValueError("Signal duration is too short for the chosen sampling frequency.")

    sample_indices = np.arange(n_start, n_stop + 1)
    sample_times = sample_indices * sampling_period

    # Avoid tiny floating-point excursions beyond the source endpoints.
    sample_times = np.clip(
        sample_times,
        signal.axis[0],
        signal.axis[-1]
    )

    sampled_values = np.interp(
        sample_times,
        signal.axis,
        signal.values
    )

    return Signal(
        axis=sample_indices,
        values=sampled_values,
        domain="discrete",
        name=f"Sampled {signal.name}"
    )


def nyquist_frequency(sampling_frequency: float) -> float:
    """Calculate the Nyquist frequency of a sampling system."""

    _validate_sampling_frequency(sampling_frequency)

    return sampling_frequency / 2


def nyquist_rate(max_frequency: float) -> float:
    """Calculate the theoretical minimum sampling rate."""

    if (
        not np.isscalar(max_frequency)
        or isinstance(max_frequency, (bool, np.bool_))
        or not np.isfinite(max_frequency)
        or max_frequency < 0
    ):
        raise ValueError("Maximum frequency must be a non-negative finite scalar.")

    return 2 * max_frequency


def is_adequately_sampled(
    sampling_frequency: float,
    max_frequency: float
) -> bool:
    """
    Check whether the sampling frequency satisfies
    the theoretical Nyquist sampling criterion.
    """

    _validate_sampling_frequency(sampling_frequency)

    required_rate = nyquist_rate(max_frequency)

    return sampling_frequency >= required_rate


def aliased_frequency(
    signal_frequency: float,
    sampling_frequency: float
) -> float:
    """
    Calculate the apparent frequency after uniform sampling.

    The returned frequency lies between DC and the Nyquist
    frequency, inclusive.

    This calculates frequency folding for a real sinusoid.
    It does not describe phase or amplitude changes.
    """

    _validate_sampling_frequency(sampling_frequency)

    if (
        not np.isscalar(signal_frequency)
        or isinstance(signal_frequency, (bool, np.bool_))
        or not np.isfinite(signal_frequency)
        or signal_frequency < 0
    ):
        raise ValueError("Signal frequency must be a non-negative finite scalar.")

    nyquist = sampling_frequency / 2

    return abs(
        ((signal_frequency + nyquist) % sampling_frequency) - nyquist
    )
