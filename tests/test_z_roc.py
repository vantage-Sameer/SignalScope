
import pytest

from core.z_roc import ZRegionOfConvergence


def test_exterior_roc():
    roc = ZRegionOfConvergence.exterior(2)

    assert roc.contains(3)
    assert roc.contains(3j)
    assert not roc.contains(2)
    assert not roc.contains(1)


def test_interior_roc():
    roc = ZRegionOfConvergence.interior(3)

    assert roc.contains(2)
    assert roc.contains(0)
    assert not roc.contains(3)
    assert not roc.contains(4)


def test_annular_roc():
    roc = ZRegionOfConvergence.annulus(2, 5)

    assert roc.contains(3)
    assert roc.contains(4j)
    assert not roc.contains(2)
    assert not roc.contains(5)
    assert not roc.contains(1)


def test_entire_plane_includes_origin():
    roc = ZRegionOfConvergence.entire_plane()

    assert roc.contains(0)
    assert roc.contains(1 + 2j)


def test_invalid_radius_order():
    with pytest.raises(ValueError):
        ZRegionOfConvergence.annulus(5, 2)


def test_zero_inner_radius_is_valid():
    roc = ZRegionOfConvergence.annulus(0, 5)

    assert roc.contains(1)
    assert roc.contains(4j)
    assert not roc.contains(0)
    assert not roc.contains(5)

def test_zero_outer_radius_rejected():
    with pytest.raises(ValueError):
        ZRegionOfConvergence.interior(0)


def test_negative_radius_rejected():
    with pytest.raises(ValueError):
        ZRegionOfConvergence.interior(-2)


def test_non_finite_radius_rejected():
    with pytest.raises(ValueError):
        ZRegionOfConvergence.exterior(float("inf"))


def test_non_finite_z_rejected():
    roc = ZRegionOfConvergence.entire_plane()

    with pytest.raises(ValueError):
        roc.contains(complex(float("inf"), 0))


def test_boolean_z_rejected():
    roc = ZRegionOfConvergence.entire_plane()

    with pytest.raises(TypeError):
        roc.contains(True)

def intersect_z_rocs(*regions):
    """
    Return the common intersection of multiple Z-transform ROCs.

    The intersection of annular regions is another annular region.
    """
    if not regions:
        raise ValueError("At least one ROC must be provided.")

    if not all(
        isinstance(region, ZRegionOfConvergence)
        for region in regions
    ):
        raise TypeError(
            "All regions must be ZRegionOfConvergence instances."
        )

    inner_bounds = [
        region.inner_radius
        for region in regions
        if region.inner_radius is not None
    ]

    outer_bounds = [
        region.outer_radius
        for region in regions
        if region.outer_radius is not None
    ]

    inner = max(inner_bounds) if inner_bounds else None
    outer = min(outer_bounds) if outer_bounds else None

    if inner is not None and outer is not None and inner >= outer:
        raise ValueError("The ROC intersection is empty.")

    return ZRegionOfConvergence(
        inner_radius=inner,
        outer_radius=outer,
    )

def test_intersection_of_annular_rocs():
    from core.z_roc import intersect_z_rocs

    first = ZRegionOfConvergence.annulus(2, 8)
    second = ZRegionOfConvergence.annulus(4, 10)

    result = intersect_z_rocs(first, second)

    assert result == ZRegionOfConvergence.annulus(4, 8)


def test_intersection_with_exterior_roc():
    from core.z_roc import intersect_z_rocs

    first = ZRegionOfConvergence.interior(8)
    second = ZRegionOfConvergence.exterior(3)

    result = intersect_z_rocs(first, second)

    assert result == ZRegionOfConvergence.annulus(3, 8)


def test_intersection_with_entire_plane():
    from core.z_roc import intersect_z_rocs

    first = ZRegionOfConvergence.entire_plane()
    second = ZRegionOfConvergence.exterior(2)

    assert intersect_z_rocs(first, second) == second


def test_empty_intersection_rejected():
    from core.z_roc import intersect_z_rocs

    first = ZRegionOfConvergence.exterior(5)
    second = ZRegionOfConvergence.interior(3)

    with pytest.raises(ValueError):
        intersect_z_rocs(first, second)


def test_invalid_intersection_argument():
    from core.z_roc import intersect_z_rocs

    with pytest.raises(TypeError):
        intersect_z_rocs("invalid")