
import numpy as np
import pytest

from core.roc import RegionOfConvergence


def test_right_half_plane():
    roc = RegionOfConvergence.right_half_plane(-2)

    assert roc.contains(0 + 0j)
    assert roc.contains(-1 + 5j)
    assert not roc.contains(-2 + 0j)
    assert not roc.contains(-3 + 0j)


def test_left_half_plane():
    roc = RegionOfConvergence.left_half_plane(-2)

    assert roc.contains(-3 + 0j)
    assert roc.contains(-5 + 2j)
    assert not roc.contains(-2 + 0j)
    assert not roc.contains(-1 + 0j)


def test_vertical_strip():
    roc = RegionOfConvergence.vertical_strip(-2, 2)

    assert roc.contains(0 + 0j)
    assert roc.contains(1 + 10j)
    assert roc.contains(-1.5 - 3j)

    assert not roc.contains(-2 + 0j)
    assert not roc.contains(2 + 0j)
    assert not roc.contains(3 + 0j)


def test_entire_plane():
    roc = RegionOfConvergence.entire_plane()

    assert roc.contains(0 + 0j)
    assert roc.contains(100 + 50j)
    assert roc.contains(-100 - 50j)


def test_invalid_boundaries():
    with pytest.raises(ValueError):
        RegionOfConvergence.vertical_strip(2, -2)

    with pytest.raises(ValueError):
        RegionOfConvergence.vertical_strip(2, 2)

    with pytest.raises(ValueError):
        RegionOfConvergence.right_half_plane(np.inf)


def test_contains_rejects_invalid_frequency():
    roc = RegionOfConvergence.entire_plane()

    with pytest.raises(ValueError):
        roc.contains(np.inf)

    with pytest.raises(ValueError):
        roc.contains(complex(1, np.inf))

    with pytest.raises(ValueError):
        roc.contains("invalid")


def test_unbounded_regions():
    right = RegionOfConvergence.right_half_plane(0)
    left = RegionOfConvergence.left_half_plane(0)

    assert right.lower_bound == 0
    assert right.upper_bound is None

    assert left.lower_bound is None
    assert left.upper_bound == 0


from core.roc import exponential_roc, intersect_rocs


def test_right_sided_exponential_roc():
    roc = exponential_roc(-2, "right")

    assert roc.contains(0)
    assert roc.contains(-1)
    assert not roc.contains(-2)
    assert not roc.contains(-3)


def test_left_sided_exponential_roc():
    roc = exponential_roc(2, "left")

    assert roc.contains(0)
    assert roc.contains(1)
    assert not roc.contains(2)
    assert not roc.contains(3)


def test_two_sided_exponential_roc():
    right = exponential_roc(-2, "right")
    left = exponential_roc(2, "left")

    roc = intersect_rocs(right, left)

    assert roc.lower_bound == -2
    assert roc.upper_bound == 2

    assert roc.contains(0)
    assert roc.contains(-1)
    assert roc.contains(1)

    assert not roc.contains(-2)
    assert not roc.contains(2)
    assert not roc.contains(3)


def test_intersection_of_right_sided_rocs():
    first = exponential_roc(-3, "right")
    second = exponential_roc(-1, "right")

    roc = intersect_rocs(first, second)

    assert roc.lower_bound == -1
    assert roc.upper_bound is None


def test_invalid_exponential_sidedness():
    with pytest.raises(ValueError):
        exponential_roc(2, "two-sided")


def test_invalid_exponential_parameter():
    with pytest.raises(ValueError):
        exponential_roc(np.inf, "right")


def test_empty_roc_intersection():
    right = exponential_roc(2, "right")
    left = exponential_roc(-2, "left")

    with pytest.raises(ValueError):
        intersect_rocs(right, left)


def test_intersection_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        intersect_rocs()

    with pytest.raises(TypeError):
        intersect_rocs("invalid")
