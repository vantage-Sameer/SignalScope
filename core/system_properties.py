
import numpy as np
from core.signals import Signal


def is_causal_observed(impulse_response: Signal) -> bool:
    """
    Check whether the observed impulse response is zero
    for all negative-time samples.

    This is an observation over the available finite window,
    not a proof of theoretical causality.
    """
    negative_time = impulse_response.axis < 0
    return bool(np.all(
        np.isclose(impulse_response.values[negative_time], 0)
    ))


def is_memoryless_discrete(impulse_response: Signal) -> bool:
    """
    Check whether a discrete-time LTI system is memoryless.

    A discrete-time LTI system is memoryless iff:
        h[n] = K * delta[n]

    Continuous-time memorylessness is not checked here because
    an ordinary sampled array cannot represent a Dirac delta.
    """
    if impulse_response.domain != "discrete":
        raise ValueError(
            "This check currently supports discrete-time systems only."
        )

    zero_indices = np.where(impulse_response.axis == 0)[0]

    if len(zero_indices) == 0:
        return False

    zero_index = zero_indices[0]

    other_values = np.delete(impulse_response.values, zero_index)

    return bool(np.all(np.isclose(other_values, 0)))


def finite_absolute_measure(impulse_response: Signal) -> float:
    """
    Calculate the finite-window absolute sum/integral of h.

    Discrete:
        sum |h[n]|

    Continuous:
        integral |h(t)| dt, approximated using trapezoidal integration.

    This is a finite-window measure, NOT a proof of theoretical
    BIBO stability.
    """
    if impulse_response.domain == "discrete":
        return float(np.sum(np.abs(impulse_response.values)))

    return float(
        np.trapezoid(
            np.abs(impulse_response.values),
            impulse_response.axis
        )
    )
