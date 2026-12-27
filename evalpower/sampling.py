"""Prospective probabilities for a single, unadjusted Wilson verdict.

The fixed-rate projection in :func:`evalpower.planning.required_n` holds an
observed proportion constant. A fresh run at a hypothesized true rate p has
a random number of passes K ~ Binomial(n, p). Sum the probability of each
set of counts that leads to a particular verdict.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from numbers import Integral
from typing import Callable, Iterator, Optional, Tuple

from .metrics import DEFAULT_CONFIDENCE, wilson_interval
from .verdicts import DEFAULT_THRESHOLD, Verdict, verdict_from_interval

__all__ = ["DimensionForecast", "wilson_power"]


@dataclass(frozen=True)
class DimensionForecast:
    """Probabilities and inclusive decision cutoffs in counts of passing items.

    A missing cutoff means that verdict is impossible at this sample size,
    even if every item passes (or every item fails).
    """

    pass_probability: float
    indeterminate_probability: float
    fail_probability: float
    min_passes_for_pass: Optional[int]
    max_passes_for_fail: Optional[int]


def _first_count(n: int, condition: Callable[[int], bool]) -> int:
    """Find the first count satisfying a monotone condition, or n + 1."""
    low, high = 0, n + 1
    while low < high:
        mid = (low + high) // 2
        if condition(mid):
            high = mid
        else:
            low = mid + 1
    return low


def _binomial_weights(n: int, p: float) -> Iterator[Tuple[int, float]]:
    """Yield counts and their binomial masses relative to a mode.

    Starting at a mode avoids both enormous binomial
    coefficients and underflow at the endpoints. Walk out in each direction
    using P(K=k+1) / P(K=k) = (n-k) p / ((k+1) (1-p)) and its reciprocal.
    The weights decrease outwards. Stop below the smallest normal float,
    where repeated multiplication can get stuck on a subnormal value.
    """
    if p == 0.0 or p == 1.0:
        yield (0 if p == 0.0 else n), 1.0
        return

    mode = min(n, math.floor((n + 1) * p))
    # Scale so even a mass as small as the least positive float relative
    # to the mode reaches the normal range before the final division.
    peak = 1.0 / sys.float_info.epsilon
    yield mode, peak
    weight = peak
    for k in range(mode, n):
        weight *= ((n - k) * p) / ((k + 1) * (1.0 - p))
        if weight < sys.float_info.min:
            break
        yield k + 1, weight

    weight = peak
    for k in range(mode, 0, -1):
        weight *= (k * (1.0 - p)) / ((n - k + 1) * p)
        if weight < sys.float_info.min:
            break
        yield k - 1, weight


def wilson_power(
    n: int,
    true_rate: float,
    threshold: float = DEFAULT_THRESHOLD,
    confidence: float = DEFAULT_CONFIDENCE,
) -> DimensionForecast:
    """Compute the sampling probabilities of PASS, INDETERMINATE and FAIL.

    Assume a fixed, preselected sample of ``n`` independent Bernoulli trials
    with common pass probability ``true_rate``. Use PASS probability as power
    above the threshold and FAIL probability below it. At the threshold the
    two tails describe how often the rule makes each call at the boundary.

    This calculation covers one unadjusted dimension. It does not model
    repeated looks at accumulating data or multiple-comparison adjustments.
    The integer cutoffs can make power fall as n increases, so evaluate each
    candidate budget separately.

    Raises:
        ValueError: for a nonpositive or noninteger n, a rate outside [0, 1],
            or a threshold or confidence outside (0, 1).
    """
    if isinstance(n, bool) or not isinstance(n, Integral) or n <= 0:
        raise ValueError("n must be a positive integer, got {0!r}".format(n))
    n = int(n)
    true_rate = float(true_rate)
    threshold = float(threshold)
    if not 0.0 <= true_rate <= 1.0:
        raise ValueError("true_rate must lie in [0, 1], got {0!r}".format(true_rate))
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be strictly between 0 and 1, got {0!r}".format(threshold))

    def verdict(k: int) -> Verdict:
        return verdict_from_interval(wilson_interval(k, n, confidence), threshold)

    # At fixed n, both Wilson endpoints increase with the success count.
    # Use the production rule so exact ties retain its >= PASS and < FAIL.
    first_pass = _first_count(n, lambda k: verdict(k) is Verdict.PASS)
    last_fail = _first_count(n, lambda k: verdict(k) is not Verdict.FAIL) - 1

    # Sum all three regions directly. Subtraction from 1 can erase the
    # entire probability of an unlikely outcome.
    passed, pending, failed = [], [], []
    for k, weight in _binomial_weights(n, true_rate):
        if k >= first_pass:
            passed.append(weight)
        elif k <= last_fail:
            failed.append(weight)
        else:
            pending.append(weight)
    pass_mass, pending_mass, fail_mass = math.fsum(passed), math.fsum(pending), math.fsum(failed)
    total = math.fsum((pass_mass, pending_mass, fail_mass))
    return DimensionForecast(
        pass_probability=pass_mass / total,
        indeterminate_probability=pending_mass / total,
        fail_probability=fail_mass / total,
        min_passes_for_pass=first_pass if first_pass <= n else None,
        max_passes_for_fail=last_fail if last_fail >= 0 else None,
    )
