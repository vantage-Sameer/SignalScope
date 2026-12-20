
import numpy as np

from core.signals import Signal


def _validate_angular_frequency(omega):
    """Validate and convert an angular-frequency array."""
    omega = np.asarray(omega, dtype=float)

    if omega.ndim != 1 or len(omega) == 0:
        raise ValueError(
            "Angular frequency must be a non-empty 1D array."
        )

    if not np.all(np.isfinite(omega)):
        raise ValueError(
            "Angular frequency values must be finite."
        )

    return omega


def continuous_fourier_transform(
    signal: Signal,
    omega: np.ndarray
) -> np.ndarray:
    """
    Numerically evaluate the CTFT:

        X(jw) = integral x(t) * exp(-jwt) dt

    Uses trapezoidal numerical integration over the
    signal's observed time interval.

    omega is in rad/s.
    """
    if signal.domain != "continuous":
        raise ValueError(
            "CTFT requires a continuous-time signal."
        )

    omega = _validate_angular_frequency(omega)

    exponential = np.exp(
        -1j * np.outer(omega, signal.axis)
    )

    integrand = exponential * signal.values[np.newaxis, :]

    spectrum = np.trapezoid(
        integrand,
        x=signal.axis,
        axis=1
    )

    return spectrum


def discrete_time_fourier_transform(
    signal: Signal,
    omega: np.ndarray
) -> np.ndarray:
    """
    Evaluate the DTFT:

        X(exp(jw)) = sum_n x[n] * exp(-jwn)

    omega is in rad/sample.
    """
    if signal.domain != "discrete":
        raise ValueError(
            "DTFT requires a discrete-time signal."
        )

    omega = _validate_angular_frequency(omega)

    exponential = np.exp(
        -1j * np.outer(omega, signal.axis)
    )

    spectrum = exponential @ signal.values

    return spectrum


def magnitude_phase(
    spectrum: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract magnitude and phase from a complex spectrum.

    Phase is returned in radians, in the range [-pi, pi].
    """
    spectrum = np.asarray(spectrum)

    if not np.all(np.isfinite(spectrum)):
        raise ValueError(
            "Spectrum must contain finite values."
        )

    return np.abs(spectrum), np.angle(spectrum)
