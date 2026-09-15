"""The regularized incomplete beta function and its inverse, in pure Python.

`evalpower` depends on numpy and pandas and nothing else, and its existing
numerics (:func:`evalpower.metrics.normal_cdf`, :func:`normal_ppf`) are hand
written for the same reason. The control module needs the Beta distribution
rather than the normal one, because the quantity it prices is an order
statistic: if a monitor threshold is set at an order statistic of ``n`` benign
scores, the tail mass beyond that threshold is exactly Beta distributed, for
any continuous score distribution whatsoever. That fact is what lets this
package price an audit budget without assuming anything about the monitor.

The pieces:

``log_gamma``
    Lanczos approximation, g = 7, n = 9. Accurate to roughly 15 significant
    digits over the range this package uses (positive real arguments).

``betainc``
    The regularized incomplete beta function I_x(a, b), by the continued
    fraction of Lentz as given in Numerical Recipes, with the standard
    symmetry reflection I_x(a, b) = 1 - I_{1-x}(b, a) applied on the side
    where the fraction converges slowly.

``beta_ppf``
    The inverse, by bisection on ``betainc``. Bisection rather than Newton
    because the domain is bounded and known ([0, 1]), so 200 halvings reach
    machine precision unconditionally, with no derivative and no failure mode
    to handle. Speed is irrelevant here: this is called a handful of times per
    report, not in a loop.

`tests/test_oracle.py` cross-checks all three against scipy, which is a test
only dependency, so a bug in this file cannot also be a bug in its expected
values.
"""

from __future__ import annotations

import math

__all__ = ["beta_ppf", "betainc", "log_beta", "log_gamma"]

# Lanczos coefficients for g = 7, n = 9.
_LANCZOS_G = 7.0
_LANCZOS_COEFFICIENTS = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)

# Continued fraction controls. 300 iterations is far more than the fraction
# needs after the reflection below (it converges in tens of terms), and the
# tiny floor is Lentz's guard against a zero denominator.
_CF_MAX_ITERATIONS = 300
_CF_EPSILON = 3.0e-16
_CF_TINY = 1.0e-300

# Bisection controls. Each step halves an interval of width at most 1, so 200
# steps reaches 2**-200, far below any quantile this package asks for.
#
# The exit test is RELATIVE, not absolute. An absolute test of 1e-15 sounds
# tight and is not: the lower bound of an audit-budget interval at a tiny
# budget is itself of order 1e-12, and stopping when the bracket is 1e-15 wide
# leaves it with three correct digits. Relative exit keeps thirteen everywhere.
_BISECTION_MAX_ITERATIONS = 200
_BISECTION_RELATIVE_TOLERANCE = 1.0e-13


def log_gamma(x: float) -> float:
    """Return the natural log of the gamma function at ``x``.

    Args:
        x: A strictly positive real number.

    Returns:
        ``log(gamma(x))``.

    Raises:
        ValueError: if ``x`` is not strictly positive.
    """
    x = float(x)
    if not x > 0.0:
        raise ValueError("log_gamma requires x > 0, got {0!r}".format(x))

    # Lanczos is stated for z >= 0.5; the reflection formula covers the rest.
    if x < 0.5:
        return math.log(math.pi / math.sin(math.pi * x)) - log_gamma(1.0 - x)

    z = x - 1.0
    series = _LANCZOS_COEFFICIENTS[0]
    for index in range(1, len(_LANCZOS_COEFFICIENTS)):
        series += _LANCZOS_COEFFICIENTS[index] / (z + index)
    t = z + _LANCZOS_G + 0.5
    return 0.5 * math.log(2.0 * math.pi) + (z + 0.5) * math.log(t) - t + math.log(series)


def log_beta(a: float, b: float) -> float:
    """Return ``log(B(a, b))``, the log of the beta function.

    Args:
        a: First strictly positive shape parameter.
        b: Second strictly positive shape parameter.

    Returns:
        ``log(gamma(a)) + log(gamma(b)) - log(gamma(a + b))``.
    """
    return log_gamma(a) + log_gamma(b) - log_gamma(a + b)


def _betacf(a: float, b: float, x: float) -> float:
    """Return the continued fraction for the incomplete beta function.

    This is the modified Lentz algorithm. It is used only on the side of the
    distribution where it converges quickly; :func:`betainc` reflects onto
    that side before calling here.
    """
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _CF_TINY:
        d = _CF_TINY
    d = 1.0 / d
    result = d

    for m in range(1, _CF_MAX_ITERATIONS + 1):
        m2 = 2 * m

        # Even step.
        numerator = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + numerator * d
        if abs(d) < _CF_TINY:
            d = _CF_TINY
        c = 1.0 + numerator / c
        if abs(c) < _CF_TINY:
            c = _CF_TINY
        d = 1.0 / d
        result *= d * c

        # Odd step.
        numerator = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + numerator * d
        if abs(d) < _CF_TINY:
            d = _CF_TINY
        c = 1.0 + numerator / c
        if abs(c) < _CF_TINY:
            c = _CF_TINY
        d = 1.0 / d
        step = d * c
        result *= step

        if abs(step - 1.0) < _CF_EPSILON:
            break

    return result


def betainc(a: float, b: float, x: float) -> float:
    """Return the regularized incomplete beta function I_x(a, b).

    This is the cumulative distribution function of a Beta(a, b) random
    variable evaluated at ``x``.

    Args:
        a: First strictly positive shape parameter.
        b: Second strictly positive shape parameter.
        x: The point of evaluation, in [0, 1].

    Returns:
        ``P(X <= x)`` for ``X ~ Beta(a, b)``, in [0, 1].

    Raises:
        ValueError: if a shape parameter is not strictly positive, or ``x``
            lies outside [0, 1].
    """
    a = float(a)
    b = float(b)
    x = float(x)
    if not a > 0.0 or not b > 0.0:
        raise ValueError("betainc requires a > 0 and b > 0, got a={0!r}, b={1!r}".format(a, b))
    if not 0.0 <= x <= 1.0:
        raise ValueError("betainc requires x in [0, 1], got {0!r}".format(x))

    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0

    front = math.exp(a * math.log(x) + b * math.log1p(-x) - log_beta(a, b))

    # The continued fraction converges quickly for x < (a + 1) / (a + b + 2)
    # and slowly beyond it; reflect onto the fast side.
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    """Return the ``q`` quantile of a Beta(a, b) distribution.

    Args:
        q: The probability level, in [0, 1].
        a: First strictly positive shape parameter.
        b: Second strictly positive shape parameter.

    Returns:
        The smallest ``x`` with ``betainc(a, b, x) >= q``, to a relative
        accuracy of about 1e-11 over the range this package uses. ``q = 0``
        returns 0.0 and ``q = 1`` returns 1.0.

    Raises:
        ValueError: if ``q`` lies outside [0, 1] or a shape parameter is not
            strictly positive.
    """
    q = float(q)
    a = float(a)
    b = float(b)
    if not 0.0 <= q <= 1.0:
        raise ValueError("beta_ppf requires q in [0, 1], got {0!r}".format(q))
    if not a > 0.0 or not b > 0.0:
        raise ValueError("beta_ppf requires a > 0 and b > 0, got a={0!r}, b={1!r}".format(a, b))

    if q == 0.0:
        return 0.0
    if q == 1.0:
        return 1.0

    low = 0.0
    high = 1.0
    for _ in range(_BISECTION_MAX_ITERATIONS):
        mid = 0.5 * (low + high)
        if betainc(a, b, mid) < q:
            low = mid
        else:
            high = mid
        if high - low <= _BISECTION_RELATIVE_TOLERANCE * high:
            break
    return 0.5 * (low + high)
