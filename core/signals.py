
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt


Domain = Literal["continuous", "discrete"]


@dataclass
class Signal:
    """Numerical representation of a continuous-time or discrete-time signal."""

    axis: npt.NDArray
    values: npt.NDArray
    domain: Domain
    name: str

    def __post_init__(self):
        self.axis = np.asarray(self.axis)
        self.values = np.asarray(self.values)

        if self.axis.ndim != 1 or self.values.ndim != 1:
            raise ValueError("Axis and values must be one-dimensional.")

        if len(self.axis) == 0 or len(self.axis) != len(self.values):
            raise ValueError("Axis and values must have equal, non-zero lengths.")

        if not np.all(np.isfinite(self.axis)):
            raise ValueError("Axis must contain finite values.")

        if not np.all(np.isfinite(self.values)):
            raise ValueError("Signal values must be finite.")

        if not np.all(np.diff(self.axis) > 0):
            raise ValueError("Axis must be strictly increasing.")

        if self.domain not in ("continuous", "discrete"):
            raise ValueError("Domain must be continuous or discrete.")

        if self.domain == "discrete":
            if not np.all(self.axis == np.round(self.axis)):
                raise ValueError("Discrete-time indices must be integers.")

    def __len__(self):
        return len(self.values)


def continuous_axis(
    start: float,
    stop: float,
    num_samples: int = 1000
) -> npt.NDArray:
    """Create a uniformly spaced continuous-time sampling grid."""

    if not np.isfinite(start) or not np.isfinite(stop):
        raise ValueError("Axis limits must be finite.")

    if start >= stop:
        raise ValueError("Start must be smaller than stop.")

    if not isinstance(num_samples, (int, np.integer)) or num_samples < 2:
        raise ValueError("At least two samples are required.")

    return np.linspace(start, stop, num_samples)


def discrete_axis(
    start: int,
    stop: int
) -> npt.NDArray:
    """Create integer indices from start through stop, inclusive."""

    if not isinstance(start, (int, np.integer)):
        raise ValueError("Start index must be an integer.")

    if not isinstance(stop, (int, np.integer)):
        raise ValueError("Stop index must be an integer.")

    if start > stop:
        raise ValueError("Start index cannot exceed stop index.")

    return np.arange(start, stop + 1)


def _validate_scalar(value, parameter_name):
    if not np.isscalar(value) or not np.isfinite(value):
        raise ValueError(f"{parameter_name} must be a finite scalar.")


def sinusoid(
    axis,
    amplitude: float = 1.0,
    frequency: float = 1.0,
    phase: float = 0.0,
    domain: Domain = "continuous"
) -> Signal:
    """Generate x = A sin(2πft + φ)."""

    _validate_scalar(amplitude, "Amplitude")
    _validate_scalar(frequency, "Frequency")
    _validate_scalar(phase, "Phase")

    axis = np.asarray(axis)
    values = amplitude * np.sin(2 * np.pi * frequency * axis + phase)

    return Signal(axis, values, domain, "Sinusoid")


def exponential(
    axis,
    amplitude: float = 1.0,
    exponent: float = 1.0,
    domain: Domain = "continuous"
) -> Signal:
    """Generate x = A exp(at)."""

    _validate_scalar(amplitude, "Amplitude")
    _validate_scalar(exponent, "Exponent")

    axis = np.asarray(axis)
    values = amplitude * np.exp(exponent * axis)

    return Signal(axis, values, domain, "Exponential")


def unit_step(axis, domain: Domain = "continuous") -> Signal:
    """Generate u(t) or u[n], with the value at zero defined as 1."""

    axis = np.asarray(axis)
    values = (axis >= 0).astype(float)

    return Signal(axis, values, domain, "Unit Step")


def unit_impulse(axis) -> Signal:
    """Generate the discrete-time unit impulse δ[n]."""

    axis = np.asarray(axis)

    values = (axis == 0).astype(float)

    return Signal(axis, values, "discrete", "Unit Impulse")


def square_wave(
    axis,
    amplitude: float = 1.0,
    frequency: float = 1.0,
    duty_cycle: float = 0.5,
    domain: Domain = "continuous"
) -> Signal:
    """Generate a bipolar square wave with configurable duty cycle."""

    _validate_scalar(amplitude, "Amplitude")
    _validate_scalar(frequency, "Frequency")
    _validate_scalar(duty_cycle, "Duty cycle")

    if not 0 < duty_cycle < 1:
        raise ValueError("Duty cycle must lie between 0 and 1.")

    axis = np.asarray(axis)
    phase = np.mod(frequency * axis, 1)

    values = np.where(phase < duty_cycle, amplitude, -amplitude)

    return Signal(axis, values, domain, "Square Wave")


def triangular_wave(
    axis,
    amplitude: float = 1.0,
    frequency: float = 1.0,
    domain: Domain = "continuous"
) -> Signal:
    """Generate a symmetric triangular wave."""

    _validate_scalar(amplitude, "Amplitude")
    _validate_scalar(frequency, "Frequency")

    axis = np.asarray(axis)
    phase = np.mod(frequency * axis, 1)

    values = amplitude * (1 - 4 * np.abs(phase - 0.5))

    return Signal(axis, values, domain, "Triangular Wave")
