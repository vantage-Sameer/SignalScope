
import numpy as np

from core.signals import Signal


def fourier_series_coefficients(
    signal: Signal,
    period: float,
    num_harmonics: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate complex Fourier Series coefficients:

        C_k = (1/T) * integral over one period
              x(t) * exp(-j*k*w0*t) dt

    Returns:
        harmonics: integer indices from -N to +N
        coefficients: corresponding complex Fourier coefficients
    """
    if signal.domain != "continuous":
        raise ValueError(
            "Fourier Series currently requires a continuous-time signal."
        )

    if not np.isfinite(period) or period <= 0:
        raise ValueError("Period must be a positive finite number.")

    if (
        not isinstance(num_harmonics, (int, np.integer))
        or isinstance(num_harmonics, (bool, np.bool_))
        or num_harmonics < 0
    ):
        raise ValueError(
            "Number of harmonics must be a non-negative integer."
        )

    observed_duration = signal.axis[-1] - signal.axis[0]

    if not np.isclose(
        observed_duration,
        period,
        rtol=1e-6,
        atol=1e-10
    ):
        raise ValueError(
            "Signal must cover exactly one period, including both endpoints."
        )

    fundamental_frequency = 2 * np.pi / period

    harmonics = np.arange(
        -num_harmonics,
        num_harmonics + 1
    )

    exponential = np.exp(
        -1j * fundamental_frequency
        * np.outer(harmonics, signal.axis)
    )

    integrand = exponential * signal.values[np.newaxis, :]

    coefficients = (
        np.trapezoid(
            integrand,
            x=signal.axis,
            axis=1
        ) / period
    )

    return harmonics, coefficients


def reconstruct_fourier_series(
    time_axis: np.ndarray,
    harmonics: np.ndarray,
    coefficients: np.ndarray,
    period: float
) -> np.ndarray:
    """
    Reconstruct a periodic signal using its Fourier Series coefficients.

        x(t) ≈ sum_k C_k * exp(j*k*w0*t)
    """
    time_axis = np.asarray(time_axis, dtype=float)
    harmonics = np.asarray(harmonics)
    coefficients = np.asarray(coefficients)

    if time_axis.ndim != 1 or len(time_axis) == 0:
        raise ValueError("Time axis must be a non-empty 1D array.")

    if not np.all(np.isfinite(time_axis)):
        raise ValueError("Time axis must contain finite values.")

    if harmonics.ndim != 1 or coefficients.ndim != 1:
        raise ValueError(
            "Harmonics and coefficients must be 1D arrays."
        )

    if len(harmonics) == 0 or len(harmonics) != len(coefficients):
        raise ValueError(
            "Harmonics and coefficients must have equal non-zero lengths."
        )

    if not np.issubdtype(harmonics.dtype, np.integer):
        raise ValueError("Harmonic indices must be integers.")

    if not np.all(np.isfinite(coefficients)):
        raise ValueError("Coefficients must be finite.")

    if not np.isfinite(period) or period <= 0:
        raise ValueError("Period must be a positive finite number.")

    fundamental_frequency = 2 * np.pi / period

    exponential = np.exp(
        1j * fundamental_frequency
        * np.outer(time_axis, harmonics)
    )

    reconstructed = exponential @ coefficients

    return np.real_if_close(reconstructed)
