
import numpy as np
from core.signals import Signal


def _validate_scalar(value, name):
    if not np.isscalar(value) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite scalar.")


def amplitude_scale(signal: Signal, factor: float) -> Signal:
    """Multiply a signal's amplitude by a constant."""

    _validate_scalar(factor, "Amplitude factor")

    return Signal(
        signal.axis.copy(),
        factor * signal.values,
        signal.domain,
        f"{factor} x {signal.name}"
    )


def time_reverse(signal: Signal) -> Signal:
    """Return x(-t) or x[-n]."""

    return Signal(
        -signal.axis[::-1],
        signal.values[::-1],
        signal.domain,
        f"Time-reversed {signal.name}"
    )


def time_shift(signal: Signal, shift: float) -> Signal:
    """
    Shift a signal to the right by 'shift'.

    Continuous: y(t) = x(t - shift)
    Discrete:   y[n] = x[n - shift]
    """

    _validate_scalar(shift, "Time shift")

    if signal.domain == "discrete" and not float(shift).is_integer():
        raise ValueError("Discrete-time shift must be an integer.")

    return Signal(
        signal.axis + shift,
        signal.values.copy(),
        signal.domain,
        f"{signal.name} shifted by {shift}"
    )


def time_scale(signal: Signal, factor: float) -> Signal:
    """
    Return y(t) = x(factor * t).

    Supports continuous-time signals only.
    """

    _validate_scalar(factor, "Time scaling factor")

    if factor == 0:
        raise ValueError("Time scaling factor cannot be zero.")

    if signal.domain != "continuous":
        raise ValueError(
            "General discrete-time scaling requires separate "
            "upsampling/downsampling operations."
        )

    new_axis = signal.axis / factor
    new_values = signal.values.copy()

    if factor < 0:
        new_axis = new_axis[::-1]
        new_values = new_values[::-1]

    return Signal(
        new_axis,
        new_values,
        signal.domain,
        f"Time-scaled {signal.name} (factor={factor})"
    )
