
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ZRegionOfConvergence:
    """
    Region of convergence for a bilateral Z-transform.

    Represents the annular region:

        inner_radius < |z| < outer_radius

    None for inner_radius means no lower radial restriction.
    None for outer_radius means no upper radial restriction.

    Both boundaries are excluded when they exist.
    """

    inner_radius: float | None = None
    outer_radius: float | None = None

    def __post_init__(self):
        inner = self.inner_radius
        outer = self.outer_radius

        for name, value in (
            ("Inner radius", inner),
            ("Outer radius", outer),
        ):
            if value is None:
                continue

            if isinstance(value, bool):
                raise TypeError(f"{name} must be a real number.")

            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError):
                raise TypeError(f"{name} must be a real number.")

            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

            if value < 0:
                raise ValueError(f"{name} cannot be negative.")

            if name == "Outer radius" and value == 0:
                raise ValueError("Outer radius must be positive.")

            object.__setattr__(
                self,
                "inner_radius" if name == "Inner radius" else "outer_radius",
                value,
            )

        if (
            inner is not None
            and outer is not None
            and inner >= outer
        ):
            raise ValueError(
                "Inner radius must be smaller than outer radius."
            )

    @classmethod
    def exterior(cls, radius):
        """Return |z| > radius."""
        return cls(inner_radius=radius)

    @classmethod
    def interior(cls, radius):
        """Return |z| < radius."""
        return cls(outer_radius=radius)

    @classmethod
    def annulus(cls, inner_radius, outer_radius):
        """Return inner_radius < |z| < outer_radius."""
        return cls(inner_radius, outer_radius)

    @classmethod
    def entire_plane(cls):
        """Return the entire finite complex plane."""
        return cls()

    def contains(self, z):
        """Check whether a finite complex number belongs to the ROC."""
        if isinstance(z, bool):
            raise TypeError("z must be a finite complex number.")

        try:
            z = complex(z)
        except (TypeError, ValueError, OverflowError):
            raise TypeError("z must be a finite complex number.")

        if not (
            math.isfinite(z.real)
            and math.isfinite(z.imag)
        ):
            raise ValueError("z must be finite.")

        magnitude = abs(z)

        if (
            self.inner_radius is not None
            and magnitude <= self.inner_radius
        ):
            return False

        if (
            self.outer_radius is not None
            and magnitude >= self.outer_radius
        ):
            return False

        return True

def intersect_z_rocs(*regions):
    """
    Return the common intersection of multiple Z-transform ROCs.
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