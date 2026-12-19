
import numpy as np

from core.signals import Signal


def _validate_continuous_sampling(signal: Signal, name: str) -> float:
    """Validate uniform sampling and return the sampling interval."""

    differences = np.diff(signal.axis)

    dt = differences[0]

    if not np.allclose(differences, dt, rtol=1e-7, atol=1e-12):
        raise ValueError(
            f"{name} must have uniformly spaced samples "
            "for numerical convolution."
        )

    return float(dt)


def convolve_signals(x: Signal, h: Signal) -> Signal:
    """
    Compute the convolution of two finite-duration signals.

    Discrete-time:
        y[n] = sum_k x[k] * h[n-k]

    Continuous-time:
        y(t) = integral x(tau) * h(t-tau) d(tau)

    Continuous-time convolution is approximated numerically
    using the rectangular-sum method.

    Returns a Signal containing the full convolution result.
    """

    if x.domain != h.domain:
        raise ValueError(
            "Both signals must belong to the same domain."
        )

    # Discrete-time convolution
    if x.domain == "discrete":

        values = np.convolve(x.values, h.values, mode="full")

        start_index = x.axis[0] + h.axis[0]

        axis = start_index + np.arange(len(values))

        return Signal(
            axis,
            values,
            "discrete",
            f"Convolution of {x.name} and {h.name}"
        )

    # Continuous-time convolution
    dt_x = _validate_continuous_sampling(x, "Input signal")
    dt_h = _validate_continuous_sampling(h, "Impulse response")

    if not np.isclose(dt_x, dt_h, rtol=1e-7, atol=1e-12):
        raise ValueError(
            "Both continuous-time signals must have the same "
            "sampling interval."
        )

    values = np.convolve(x.values, h.values, mode="full") * dt_x

    start_time = x.axis[0] + h.axis[0]

    axis = start_time + np.arange(len(values)) * dt_x

    return Signal(
        axis,
        values,
        "continuous",
        f"Convolution of {x.name} and {h.name}"
    )


def convolution_at_index(x: Signal, h: Signal, n: int):
    """
    Return the shifted impulse response, pointwise product,
    and convolution output at a particular discrete-time index n.
    """

    if x.domain != "discrete" or h.domain != "discrete":
        raise ValueError(
            "Interactive convolution breakdown currently supports "
            "discrete-time signals only."
        )

    if not isinstance(n, (int, np.integer)):
        raise TypeError("Output index must be an integer.")

    h_lookup = {
        int(index): value
        for index, value in zip(h.axis, h.values)
    }

    shifted_values = np.array([
        h_lookup.get(int(n - k), 0)
        for k in x.axis
    ])

    product_values = x.values * shifted_values

    shifted_h = Signal(
        x.axis,
        shifted_values,
        "discrete",
        f"h[{n}-k]"
    )

    product = Signal(
        x.axis,
        product_values,
        "discrete",
        f"x[k]h[{n}-k]"
    )

    output_value = np.sum(product_values)

    return shifted_h, product, output_value


def continuous_convolution_at_time(x: Signal, h: Signal, t: float):
    """
    Compute and visualize the integrand for continuous-time
    convolution at a selected output time.

    Uses a rectangular Riemann sum, consistent with
    convolve_signals().
    """

    if x.domain != "continuous" or h.domain != "continuous":
        raise ValueError(
            "Both signals must be continuous-time signals."
        )

    dt_x = _validate_continuous_sampling(x, "Input signal")
    dt_h = _validate_continuous_sampling(h, "Impulse response")

    if not np.isclose(dt_x, dt_h, rtol=1e-7, atol=1e-12):
        raise ValueError(
            "Both signals must have the same sampling interval."
        )

    shifted_values = np.interp(
        t - x.axis,
        h.axis,
        h.values,
        left=0.0,
        right=0.0
    )

    product_values = x.values * shifted_values

    shifted_h = Signal(
        x.axis,
        shifted_values,
        "continuous",
        f"h({t:g}-tau)"
    )

    product = Signal(
        x.axis,
        product_values,
        "continuous",
        f"x(tau)h({t:g}-tau)"
    )

    output_value = float(np.sum(product_values) * dt_x)

    return shifted_h, product, output_value
