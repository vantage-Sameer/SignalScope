
import sympy as sp

from core.laplace import LaplaceTransformResult
from core.roc import RegionOfConvergence, intersect_rocs


def _validate_transform(expression, complex_frequency):
    if not isinstance(complex_frequency, sp.Symbol):
        raise TypeError("Complex frequency must be a SymPy Symbol.")

    if isinstance(expression, LaplaceTransformResult):
        if expression.complex_frequency != complex_frequency:
            raise ValueError("Complex-frequency symbols must match.")
        return expression.expression

    expression = sp.sympify(expression)

    if expression.has(sp.Integral):
        raise ValueError("Transform expression must be evaluated.")

    return expression


def _validate_real_shift(shift):
    shift = sp.sympify(shift)

    if (
        shift.is_number is not True
        or shift.is_real is not True
        or shift.is_finite is not True
    ):
        raise ValueError("ROC-aware frequency shift must be finite and real.")

    return float(shift)


def _make_result(expression, original, roc):
    return LaplaceTransformResult(
        expression=sp.simplify(expression),
        roc=roc,
        time_symbol=original.time_symbol,
        complex_frequency=original.complex_frequency,
    )


def linearity(
    first_transform,
    second_transform,
    complex_frequency,
    first_scale=1,
    second_scale=1,
):
    """Apply linearity, preserving a common ROC when results are supplied."""

    first_is_result = isinstance(first_transform, LaplaceTransformResult)
    second_is_result = isinstance(second_transform, LaplaceTransformResult)

    if first_is_result != second_is_result:
        raise TypeError("Both transforms must either be results or expressions.")

    first = _validate_transform(first_transform, complex_frequency)
    second = _validate_transform(second_transform, complex_frequency)

    expression = sp.simplify(
        first_scale * first + second_scale * second
    )

    if not first_is_result:
        return expression

    if first_transform.time_symbol != second_transform.time_symbol:
        raise ValueError("Time symbols must match.")

    roc = intersect_rocs(first_transform.roc, second_transform.roc)

    return _make_result(expression, first_transform, roc)


def time_shift(transform, complex_frequency, shift):
    """Apply x(t-t0) <-> exp(-s*t0)X(s)."""

    expression = _validate_transform(transform, complex_frequency)
    shift = sp.sympify(shift)

    if shift.is_real is False:
        raise ValueError("Time shift must be real.")

    result = sp.exp(-complex_frequency * shift) * expression

    if isinstance(transform, LaplaceTransformResult):
        return _make_result(result, transform, transform.roc)

    return sp.simplify(result)


def frequency_shift(transform, complex_frequency, shift):
    """Apply exp(a*t)x(t) <-> X(s-a)."""

    expression = _validate_transform(transform, complex_frequency)
    shift = sp.sympify(shift)

    result = expression.subs(
        complex_frequency, complex_frequency - shift
    )

    if isinstance(transform, LaplaceTransformResult):
        shift_value = _validate_real_shift(shift)

        lower = transform.roc.lower_bound
        upper = transform.roc.upper_bound

        shifted_roc = RegionOfConvergence(
            lower_bound=None if lower is None else lower + shift_value,
            upper_bound=None if upper is None else upper + shift_value,
        )

        return _make_result(result, transform, shifted_roc)

    return sp.simplify(result)


def time_reversal(transform, complex_frequency):
    """Apply x(-t) <-> X(-s)."""

    expression = _validate_transform(transform, complex_frequency)

    result = expression.subs(
        complex_frequency, -complex_frequency
    )

    if isinstance(transform, LaplaceTransformResult):
        lower = transform.roc.lower_bound
        upper = transform.roc.upper_bound

        reflected_roc = RegionOfConvergence(
            lower_bound=None if upper is None else -upper,
            upper_bound=None if lower is None else -lower,
        )

        return _make_result(result, transform, reflected_roc)

    return sp.simplify(result)


def time_multiplication(transform, complex_frequency):
    """Apply t*x(t) <-> -dX(s)/ds."""

    expression = _validate_transform(transform, complex_frequency)

    result = -sp.diff(expression, complex_frequency)

    if isinstance(transform, LaplaceTransformResult):
        return _make_result(result, transform, transform.roc)

    return sp.simplify(result)
