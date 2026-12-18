
import numpy as np
from core.signals import Signal


def signal_energy(signal: Signal) -> float:
    """Calculate energy over the available observation window."""

    squared = np.abs(signal.values) ** 2

    if signal.domain == "discrete":
        return float(np.sum(squared))

    return float(np.trapezoid(squared, x=signal.axis))


def average_power(signal: Signal) -> float:
    """Calculate mean-square power over the observation window."""

    squared = np.abs(signal.values) ** 2

    if signal.domain == "discrete":
        return float(np.mean(squared))

    duration = signal.axis[-1] - signal.axis[0]

    if duration <= 0:
        raise ValueError("Continuous signal needs a non-zero observation duration.")

    energy = np.trapezoid(squared, x=signal.axis)
    return float(energy / duration)


def even_odd_decomposition(signal: Signal):
    """
    Decompose a signal into even and odd components.

    Requires an observation axis symmetric around zero.
    """

    if not np.allclose(signal.axis, -signal.axis[::-1]):
        raise ValueError("Signal axis must be symmetric around zero.")

    reversed_values = signal.values[::-1]

    even_values = (signal.values + reversed_values) / 2
    odd_values = (signal.values - reversed_values) / 2

    even = Signal(
        signal.axis.copy(),
        even_values,
        signal.domain,
        f"Even part of {signal.name}"
    )

    odd = Signal(
        signal.axis.copy(),
        odd_values,
        signal.domain,
        f"Odd part of {signal.name}"
    )

    return even, odd


def is_even(signal: Signal, tolerance=1e-9) -> bool:
    """Check whether a signal is even over its symmetric observation window."""

    if not np.allclose(signal.axis, -signal.axis[::-1]):
        raise ValueError("Signal axis must be symmetric around zero.")

    return bool(np.allclose(signal.values, signal.values[::-1], atol=tolerance))


def is_odd(signal: Signal, tolerance=1e-9) -> bool:
    """Check whether a signal is odd over its symmetric observation window."""

    if not np.allclose(signal.axis, -signal.axis[::-1]):
        raise ValueError("Signal axis must be symmetric around zero.")

    return bool(np.allclose(signal.values, -signal.values[::-1], atol=tolerance))
