
import numpy as np
import pytest

from core.signals import Signal
from core.lti_system import LTISystem


def test_lti_system_initialization():
    h = Signal(
        np.array([0, 1, 2]),
        np.array([1, 2, 1]),
        "discrete",
        "Impulse Response"
    )

    system = LTISystem(h)

    assert system.impulse_response is h


def test_discrete_lti_system_output():
    x = Signal(
        np.array([0, 1, 2]),
        np.array([1, 2, 3]),
        "discrete",
        "Input"
    )

    h = Signal(
        np.array([0, 1]),
        np.array([1, 1]),
        "discrete",
        "Impulse Response"
    )

    system = LTISystem(h)
    output = system.apply(x)

    assert np.array_equal(output.values, [1, 3, 5, 3])
    assert np.array_equal(output.axis, [0, 1, 2, 3])


def test_identity_system():
    x = Signal(
        np.array([-2, -1, 0, 1, 2]),
        np.array([2, 4, 6, 8, 10]),
        "discrete",
        "Input"
    )

    h = Signal(
        np.array([0]),
        np.array([1]),
        "discrete",
        "Identity Impulse Response"
    )

    system = LTISystem(h)
    output = system.apply(x)

    assert np.array_equal(output.values, x.values)
    assert np.array_equal(output.axis, x.axis)


def test_continuous_lti_system_output():
    x = Signal(
        np.array([0.0, 0.5, 1.0]),
        np.array([1.0, 1.0, 1.0]),
        "continuous",
        "Input"
    )

    h = Signal(
        np.array([0.0, 0.5, 1.0]),
        np.array([1.0, 1.0, 1.0]),
        "continuous",
        "Impulse Response"
    )

    system = LTISystem(h)
    output = system.apply(x)

    expected = np.array([0.5, 1.0, 1.5, 1.0, 0.5])

    assert np.allclose(output.values, expected)


def test_different_domains_rejected():
    h = Signal(
        np.array([0, 1]),
        np.array([1, 1]),
        "discrete",
        "Impulse Response"
    )

    x = Signal(
        np.array([0.0, 1.0]),
        np.array([1.0, 2.0]),
        "continuous",
        "Input"
    )

    system = LTISystem(h)

    with pytest.raises(ValueError):
        system.apply(x)


def test_invalid_impulse_response_rejected():
    with pytest.raises(TypeError):
        LTISystem([1, 2, 3])


def test_invalid_input_rejected():
    h = Signal(
        np.array([0, 1]),
        np.array([1, 1]),
        "discrete",
        "Impulse Response"
    )

    system = LTISystem(h)

    with pytest.raises(TypeError):
        system.apply([1, 2, 3])
