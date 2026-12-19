
import numpy as np
import pytest

from core.signals import Signal
from core.system_properties import (
    is_causal_observed,
    is_memoryless_discrete,
    finite_absolute_measure,
)


def test_causal_observed_system():
    h = Signal(
        np.array([0, 1, 2]),
        np.array([1, 2, 3]),
        "discrete",
        "Causal System"
    )
    assert is_causal_observed(h)


def test_non_causal_observed_system():
    h = Signal(
        np.array([-2, -1, 0, 1]),
        np.array([0, 2, 1, 3]),
        "discrete",
        "Non-Causal System"
    )
    assert not is_causal_observed(h)


def test_memoryless_discrete_system():
    h = Signal(
        np.array([-2, -1, 0, 1, 2]),
        np.array([0, 0, 5, 0, 0]),
        "discrete",
        "Memoryless System"
    )
    assert is_memoryless_discrete(h)


def test_system_with_memory():
    h = Signal(
        np.array([-2, -1, 0, 1, 2]),
        np.array([0, 1, 5, 0, 0]),
        "discrete",
        "System With Memory"
    )
    assert not is_memoryless_discrete(h)


def test_memoryless_requires_zero_index():
    h = Signal(
        np.array([1, 2, 3]),
        np.array([0, 5, 0]),
        "discrete",
        "Shifted Impulse"
    )
    assert not is_memoryless_discrete(h)


def test_continuous_memoryless_check_rejected():
    h = Signal(
        np.array([-1.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 0.0]),
        "continuous",
        "Continuous System"
    )
    with pytest.raises(ValueError):
        is_memoryless_discrete(h)


def test_discrete_absolute_measure():
    h = Signal(
        np.array([-1, 0, 1]),
        np.array([-2, 3, -4]),
        "discrete",
        "Test System"
    )
    assert finite_absolute_measure(h) == 9.0


def test_continuous_absolute_measure():
    h = Signal(
        np.array([0.0, 1.0, 2.0]),
        np.array([0.0, 1.0, 0.0]),
        "continuous",
        "Test System"
    )
    assert np.isclose(finite_absolute_measure(h), 1.0)
