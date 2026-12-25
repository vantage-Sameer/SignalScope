
from dataclasses import dataclass

import sympy as sp

from core.z_roc import ZRegionOfConvergence


def _validate_symbols(index_symbol, complex_frequency):
    if not isinstance(index_symbol, sp.Symbol):
        raise TypeError("Index must be a SymPy Symbol.")

    if not isinstance(complex_frequency, sp.Symbol):
        raise TypeError("Complex frequency must be a SymPy Symbol.")

    if index_symbol == complex_frequency:
        raise ValueError("Index and complex frequency must be distinct.")

def _validate_roc_excludes_poles(expression, complex_frequency, roc):
    """
    Ensure numerically identifiable poles do not lie inside the ROC.

    Symbolic poles whose locations cannot be determined numerically
    are left for explicit mathematical verification.
    """
    rational_expression = sp.cancel(expression)
    denominator = sp.denom(rational_expression)

    if denominator == 1:
        return

    try:
        poles = sp.solve(denominator, complex_frequency)
    except (NotImplementedError, ValueError, TypeError):
        return

    for pole in poles:
        if pole.free_symbols:
            continue

        try:
            pole_value = complex(sp.N(pole))
        except (TypeError, ValueError, OverflowError):
            continue

        if not (
            sp.Float(pole_value.real).is_finite
            and sp.Float(pole_value.imag).is_finite
        ):
            continue

        if roc.contains(pole_value):
            raise ValueError(
                f"ROC cannot contain the transform pole at {pole}."
            )

def bilateral_z_transform(
    expression,
    index_symbol,
    complex_frequency,
):
    """
    Compute the symbolic bilateral Z-transform:

        X(z) = sum(x[n] * z**(-n), n=-oo..oo)

    The input must be an expression in the discrete-time index.
    The caller is responsible for specifying its ROC separately.
    """
    _validate_symbols(index_symbol, complex_frequency)

    expression = sp.sympify(expression)

    if expression.has(complex_frequency):
        raise ValueError(
            "Input sequence must not contain the complex-frequency symbol."
        )

    if expression.has(sp.Sum):
        raise ValueError("Input sequence must be an evaluated expression.")

    transformed = sp.summation(
        expression * complex_frequency ** (-index_symbol),
        (index_symbol, -sp.oo, sp.oo),
    )

    if transformed.has(sp.Sum):
        raise ValueError(
            "SymPy could not evaluate the bilateral sum. "
            "Try expressing the sequence using finite-support terms "
            "or a supported standard transform."
        )

    return sp.simplify(transformed)


def right_sided_exponential_transform(
    amplitude,
    complex_frequency,
):
    """
    Transform of:

        x[n] = amplitude**n, n >= 0
        x[n] = 0,          n < 0

    ROC: |z| > |amplitude|
    """
    if not isinstance(complex_frequency, sp.Symbol):
        raise TypeError("Complex frequency must be a SymPy Symbol.")

    amplitude = sp.sympify(amplitude)

    if amplitude.is_zero is True:
        return sp.Integer(1)

    return sp.simplify(
        complex_frequency / (complex_frequency - amplitude)
    )


def left_sided_exponential_transform(
    amplitude,
    complex_frequency,
):
    """
    Transform of:

        x[n] = -amplitude**n, n <= -1
        x[n] = 0,             n >= 0

    ROC: |z| < |amplitude|
    """
    if not isinstance(complex_frequency, sp.Symbol):
        raise TypeError("Complex frequency must be a SymPy Symbol.")

    amplitude = sp.sympify(amplitude)

    if amplitude.is_zero is True:
        raise ValueError(
            "Amplitude must be nonzero for a left-sided exponential."
        )

    return sp.simplify(
        complex_frequency / (complex_frequency - amplitude)
    )


@dataclass(frozen=True)
class ZTransformResult:
    expression: sp.Expr
    roc: ZRegionOfConvergence
    index_symbol: sp.Symbol
    complex_frequency: sp.Symbol

    def __post_init__(self):
        expression = sp.sympify(self.expression)

        if not isinstance(self.roc, ZRegionOfConvergence):
            raise TypeError(
                "ROC must be a ZRegionOfConvergence instance."
            )

        _validate_symbols(
            self.index_symbol,
            self.complex_frequency,
        )

        if expression.has(self.index_symbol):
            raise ValueError(
                "Transform expression must not contain the index symbol."
            )

        if expression.has(sp.Sum):
            raise ValueError(
                "Transform expression must be evaluated."
            )

        _validate_roc_excludes_poles(
            expression,
            self.complex_frequency,
            self.roc,
        )

        object.__setattr__(
            self,
            "expression",
            sp.simplify(expression),
        )

    def contains(self, z):
        """Check whether z belongs to the transform's ROC."""
        return self.roc.contains(z)

    def is_convergent(self, z):
        """Alias for ROC membership."""
        return self.contains(z)
