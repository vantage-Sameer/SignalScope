
import pytest
import sympy as sp

from core.z_transform import (
    bilateral_z_transform,
    right_sided_exponential_transform,
    left_sided_exponential_transform,
    ZTransformResult,
)
from core.z_roc import ZRegionOfConvergence


n, z, a = sp.symbols("n z a")


def test_right_sided_exponential_transform():
    result = right_sided_exponential_transform(a, z)

    assert sp.simplify(result - z / (z - a)) == 0


def test_left_sided_exponential_transform():
    result = left_sided_exponential_transform(a, z)

    assert sp.simplify(result - z / (z - a)) == 0


def test_right_and_left_transforms_have_same_expression():
    right = right_sided_exponential_transform(a, z)
    left = left_sided_exponential_transform(a, z)

    assert sp.simplify(right - left) == 0


def test_bilateral_impulse_transform():
    result = bilateral_z_transform(
        sp.KroneckerDelta(n, 0),
        n,
        z,
    )

    assert result == 1


def test_bilateral_shifted_impulse_transform():
    result = bilateral_z_transform(
        sp.KroneckerDelta(n, 2),
        n,
        z,
    )

    assert sp.simplify(result - z**(-2)) == 0


def test_bilateral_finite_sequence_transform():
    sequence = (
        sp.KroneckerDelta(n, 0)
        + 2 * sp.KroneckerDelta(n, 1)
        + 3 * sp.KroneckerDelta(n, 2)
    )

    result = bilateral_z_transform(sequence, n, z)

    assert sp.simplify(
        result - (1 + 2 / z + 3 / z**2)
    ) == 0


def test_index_and_frequency_must_be_distinct():
    with pytest.raises(ValueError):
        bilateral_z_transform(n, n, n)


def test_input_cannot_contain_frequency_symbol():
    with pytest.raises(ValueError):
        bilateral_z_transform(z + n, n, z)


def test_result_rejects_invalid_roc():
    with pytest.raises(TypeError):
        ZTransformResult(
            expression=z / (z - 2),
            roc="outside",
            index_symbol=n,
            complex_frequency=z,
        )


def test_result_rejects_index_in_expression():
    with pytest.raises(ValueError):
        ZTransformResult(
            expression=n + z,
            roc=ZRegionOfConvergence.exterior(2),
            index_symbol=n,
            complex_frequency=z,
        )


def test_result_roc_membership():
    result = ZTransformResult(
        expression=z / (z - 2),
        roc=ZRegionOfConvergence.exterior(2),
        index_symbol=n,
        complex_frequency=z,
    )

    assert result.contains(3)
    assert not result.contains(1)
    assert not result.contains(2)

def test_pole_inside_roc_rejected():
    with pytest.raises(ValueError):
        ZTransformResult(
            expression=z / (z - 2),
            roc=ZRegionOfConvergence.annulus(1, 3),
            index_symbol=n,
            complex_frequency=z,
        )


def test_pole_on_roc_boundary_allowed():
    result = ZTransformResult(
        expression=z / (z - 2),
        roc=ZRegionOfConvergence.exterior(2),
        index_symbol=n,
        complex_frequency=z,
    )

    assert result.contains(3)
    assert not result.contains(2)


def test_symbolic_pole_left_for_manual_verification():
    result = ZTransformResult(
        expression=z / (z - a),
        roc=ZRegionOfConvergence.exterior(2),
        index_symbol=n,
        complex_frequency=z,
    )

    assert result.expression == z / (z - a)


def test_cancelled_pole_does_not_trigger_validation():
    result = ZTransformResult(
        expression=(z - 2) / (z - 2),
        roc=ZRegionOfConvergence.entire_plane(),
        index_symbol=n,
        complex_frequency=z,
    )

    assert result.expression == 1