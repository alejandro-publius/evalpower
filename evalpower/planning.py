"""Project sample size while holding the observed pass rate fixed.

A fresh sample has a random pass count. Use :func:`evalpower.wilson_power`
to plan for that uncertainty. The fixed-rate projection has a closed form
because the Wilson interval inverts the score test:

    |p - threshold| / sqrt(threshold * (1 - threshold) / n) >= z

Solving for n gives

    n >= z^2 * threshold * (1 - threshold) / (p - threshold)^2

The inequality is strict on the FAIL side. Use the closed form to locate
the crossing, then check the same floating-point bounds as the report.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Optional

from .metrics import DEFAULT_CONFIDENCE, _wilson_at_rate, z_for_confidence
from .verdicts import DEFAULT_THRESHOLD, Verdict

__all__ = ["SampleSizeRequirement", "required_n", "requirement_for"]


def required_n(
    observed_rate: float,
    threshold: float = DEFAULT_THRESHOLD,
    confidence: float = DEFAULT_CONFIDENCE,
) -> Optional[int]:
    """Return the smallest ``n`` that resolves a dimension at the observed rate.

    This projection treats the rate as fixed even if ``n * observed_rate``
    is fractional. For the probability of a verdict on a fresh sample at
    an assumed true rate, use :func:`evalpower.wilson_power`.

    Args:
        observed_rate: The pass rate to hold fixed while scaling the sample.
        threshold: The bar the eval is being held to.
        confidence: Two sided confidence level, matching the reported interval.

    Returns:
        The minimum number of items whose Wilson interval at ``observed_rate``
        clears the threshold, or None when the observed rate sits exactly on
        the threshold and therefore never resolves at any sample size.

    Raises:
        ValueError: if ``observed_rate`` is outside [0, 1], ``threshold`` or
            ``confidence`` is not strictly between 0 and 1, or the projection
            exceeds the floating-point range of the interval calculation.
    """
    observed_rate = float(observed_rate)
    threshold = float(threshold)
    if not 0.0 <= observed_rate <= 1.0:
        raise ValueError("observed_rate must lie in [0, 1], got {0!r}".format(observed_rate))
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be strictly between 0 and 1, got {0!r}".format(threshold))

    z = z_for_confidence(confidence)
    margin = observed_rate - threshold
    if margin == 0.0:
        return None

    def resolves(n: int) -> bool:
        bounds = _wilson_at_rate(observed_rate, n, z)
        return bounds.lower >= threshold if margin > 0 else bounds.upper < threshold

    # Arithmetic on the inverse formula can round past an integer in
    # either direction. At a fixed rate the interval contracts with n,
    # so bracket the crossing and find the first integer that clears it.
    root = z * math.sqrt(threshold * (1.0 - threshold)) / abs(margin)
    # Cap the bracket too. Doubling a finite estimate can exceed the
    # representable range even when the actual answer fits.
    max_n = int(sys.float_info.max)
    low, high = 0, max(1, math.ceil(min(root * root, max_n)))
    while not resolves(high):
        if high == max_n:
            raise ValueError("required sample size exceeds floating-point range")
        low, high = high, min(2 * high, max_n)
    while high - low > 1:
        mid = (low + high) // 2
        if resolves(mid):
            high = mid
        else:
            low = mid
    return high


@dataclass(frozen=True)
class SampleSizeRequirement:
    """What one indeterminate dimension needs in order to resolve."""

    dimension: str
    current_n: int
    observed_rate: float
    required_n: Optional[int]
    would_resolve_to: Optional[Verdict]

    @property
    def additional_items(self) -> Optional[int]:
        """Return how many more items are needed, or None when unresolvable."""
        if self.required_n is None:
            return None
        return max(0, self.required_n - self.current_n)

    @property
    def multiple_of_current(self) -> Optional[float]:
        """Return the required sample as a multiple of the current sample."""
        if self.required_n is None or self.current_n <= 0:
            return None
        return self.required_n / self.current_n


def requirement_for(
    dimension: str,
    successes: int,
    n: int,
    threshold: float = DEFAULT_THRESHOLD,
    confidence: float = DEFAULT_CONFIDENCE,
) -> SampleSizeRequirement:
    """Return the sample size requirement for one dimension.

    Args:
        dimension: Dimension name.
        successes: Number of passing items observed.
        n: Number of items evaluated.
        threshold: The bar the eval is being held to.
        confidence: Two sided confidence level, matching the reported interval.

    Returns:
        A :class:`SampleSizeRequirement` describing the sample size that would
        resolve the dimension and which way it would resolve.
    """
    observed_rate = successes / n
    needed = required_n(observed_rate, threshold, confidence)
    if needed is None:
        resolves_to = None
    else:
        resolves_to = Verdict.PASS if observed_rate > threshold else Verdict.FAIL
    return SampleSizeRequirement(
        dimension=dimension,
        current_n=int(n),
        observed_rate=observed_rate,
        required_n=needed,
        would_resolve_to=resolves_to,
    )
