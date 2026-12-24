
import sympy as sp

from dataclasses import dataclass

from core.roc import RegionOfConvergence


def _validate_symbols(time_symbol, complex_frequency):
    """Validate the time and complex-frequency symbols."""
    if not isinstance(time_symbol, sp.Symbol):
        raise TypeError("Time variable must be a SymPy Symbol.")

    if not isinstance(complex_frequency, sp.Symbol):
        raise TypeError(
            "Complex frequency must be a SymPy Symbol."
        )

    if time_symbol == complex_frequency:
        raise ValueError(
            "Time and complex-frequency symbols must be distinct."
        )

def _validate_roc_excludes_poles(expression, complex_frequency, roc):
    """
    Ensure that numerically identifiable poles do not lie inside the ROC.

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

def bilateral_laplace_transform(
    expression,
    time_symbol,
    complex_frequency
):
    """
    Compute the formal bilateral Laplace transform:

        X(s) = integral from -inf to inf of
               x(t) * exp(-s*t) dt

    Returns the symbolic expression without embedding
    convergence conditions. ROC analysis is separate.
    """
    _validate_symbols(time_symbol, complex_frequency)

    expression = sp.sympify(expression)

    if expression.has(complex_frequency):
        raise ValueError(
            "Input signal must not contain the complex-frequency symbol."
        )

    integrand = expression * sp.exp(
        -complex_frequency * time_symbol
    )

    result = sp.integrate(
        integrand,
        (time_symbol, -sp.oo, sp.oo),
        conds="none"
    )

    if result.has(sp.Integral):
        raise NotImplementedError(
            "SymPy could not evaluate this bilateral Laplace transform."
        )

    return sp.simplify(result)


@dataclass(frozen=True)
class LaplaceTransformResult:
    """
    Store a bilateral Laplace transform together with its ROC.
    """

    expression: sp.Expr
    roc: RegionOfConvergence
    time_symbol: sp.Symbol
    complex_frequency: sp.Symbol

    def __post_init__(self):
        expression = sp.sympify(self.expression)

        if not isinstance(self.roc, RegionOfConvergence):
            raise TypeError(
                "ROC must be a RegionOfConvergence object."
            )

        _validate_symbols(
            self.time_symbol,
            self.complex_frequency
        )

        if expression.has(self.time_symbol):
            raise ValueError(
                "Transform expression must not contain the time variable."
            )

        _validate_roc_excludes_poles(
            expression,
            self.complex_frequency,
            self.roc
        )

        object.__setattr__(self, "expression", expression)

    def contains(self, complex_frequency_value):
        """
        Check whether a complex frequency belongs to the ROC.
        """
        return self.roc.contains(complex_frequency_value)

    def is_convergent(self, complex_frequency_value):
        """
        Check convergence using the stored ROC.
        """
        return self.contains(complex_frequency_value)


def laplace_transform_with_roc(
    expression,
    time_symbol,
    complex_frequency,
    roc
):
    """
    Compute a bilateral Laplace transform and associate
    it with an explicitly supplied ROC.

    The caller is responsible for providing the correct ROC.
    """
    if not isinstance(roc, RegionOfConvergence):
        raise TypeError(
            "ROC must be a RegionOfConvergence object."
        )

    transform = bilateral_laplace_transform(
        expression,
        time_symbol,
        complex_frequency
    )

    return LaplaceTransformResult(
        expression=transform,
        roc=roc,
        time_symbol=time_symbol,
        complex_frequency=complex_frequency
    )
