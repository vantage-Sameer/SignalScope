
from dataclasses import dataclass
import numpy as np

from typing import Literal


@dataclass(frozen=True)
class RegionOfConvergence:
    """
    Represent a Laplace-transform ROC using real-part boundaries.

    lower_bound=None means no lower boundary.
    upper_bound=None means no upper boundary.

    All finite boundaries are excluded because ROC boundaries
    are not included in the standard Laplace ROC.
    """

    lower_bound: float | None = None
    upper_bound: float | None = None

    def __post_init__(self):
        if self.lower_bound is not None:
            if (
                isinstance(self.lower_bound, (bool, np.bool_))
                or not np.isscalar(self.lower_bound)
                or not np.isfinite(self.lower_bound)
            ):
                raise ValueError(
                    "Lower boundary must be a finite real scalar or None."
                )

        if self.upper_bound is not None:
            if (
                isinstance(self.upper_bound, (bool, np.bool_))
                or not np.isscalar(self.upper_bound)
                or not np.isfinite(self.upper_bound)
            ):
                raise ValueError(
                    "Upper boundary must be a finite real scalar or None."
                )

        if (
            self.lower_bound is not None
            and self.upper_bound is not None
            and self.lower_bound >= self.upper_bound
        ):
            raise ValueError(
                "Lower boundary must be strictly smaller than upper boundary."
            )

    @classmethod
    def right_half_plane(cls, boundary):
        """Create ROC: Re(s) > boundary."""
        return cls(lower_bound=boundary)

    @classmethod
    def left_half_plane(cls, boundary):
        """Create ROC: Re(s) < boundary."""
        return cls(upper_bound=boundary)

    @classmethod
    def vertical_strip(cls, lower, upper):
        """Create ROC: lower < Re(s) < upper."""
        return cls(lower_bound=lower, upper_bound=upper)

    @classmethod
    def entire_plane(cls):
        """Create ROC covering the entire complex s-plane."""
        return cls()

    def contains(self, s):
        """Check whether a complex frequency lies inside the ROC."""
        if not np.isscalar(s) or isinstance(s, (bool, np.bool_)):
            raise ValueError("Complex frequency must be a finite scalar.")

        try:
            s = complex(s)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                "Complex frequency must be a finite scalar."
            ) from None

        if not np.isfinite(s.real) or not np.isfinite(s.imag):
            raise ValueError(
                "Complex frequency must contain finite values."
            )

        real_part = s.real

        if (
            self.lower_bound is not None
            and real_part <= self.lower_bound
        ):
            return False

        if (
            self.upper_bound is not None
            and real_part >= self.upper_bound
        ):
            return False

        return True


def exponential_roc(
    exponent: float,
    sidedness: Literal["right", "left"]
) -> RegionOfConvergence:
    """
    Determine the bilateral Laplace ROC of an exponential signal.

    right: exp(a*t) * u(t)
           ROC: Re(s) > a

    left: -exp(a*t) * u(-t)
          ROC: Re(s) < a
    """
    if (
        not np.isscalar(exponent)
        or isinstance(exponent, (bool, np.bool_))
        or not np.isreal(exponent)
        or not np.isfinite(exponent)
    ):
        raise ValueError("Exponent must be a finite real scalar.")

    exponent = float(exponent)

    if sidedness == "right":
        return RegionOfConvergence.right_half_plane(exponent)

    if sidedness == "left":
        return RegionOfConvergence.left_half_plane(exponent)

    raise ValueError(
        "Sidedness must be either 'right' or 'left'."
    )


def intersect_rocs(*regions: RegionOfConvergence):
    """
    Calculate the intersection of multiple ROC regions.

    The ROC of a sum of signals is generally the intersection
    of their individual ROCs, subject to possible pole-zero
    cancellations.
    """
    if not regions:
        raise ValueError("At least one ROC region is required.")

    if not all(
        isinstance(region, RegionOfConvergence)
        for region in regions
    ):
        raise TypeError(
            "All inputs must be RegionOfConvergence objects."
        )

    lower_bounds = [
        region.lower_bound
        for region in regions
        if region.lower_bound is not None
    ]

    upper_bounds = [
        region.upper_bound
        for region in regions
        if region.upper_bound is not None
    ]

    lower = max(lower_bounds) if lower_bounds else None
    upper = min(upper_bounds) if upper_bounds else None

    return RegionOfConvergence(
        lower_bound=lower,
        upper_bound=upper
    )
