"""A conservative pooled interval for an eval that scores each item several times."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from .metrics import DEFAULT_CONFIDENCE, Interval, pass_rate


@dataclass(frozen=True)
class ItemBound:
    """Bounds on the row-weighted expected score under independent item sampling."""

    distinct_items: int
    repeated_items: int
    largest_cluster: int
    effective_items: float
    interval: Interval


def bound_by_item(successes: int, sizes: Iterable[int], confidence: float = DEFAULT_CONFIDENCE) -> ItemBound:
    """Apply two-sided Hoeffding to the sum of independent item totals.

    Each item's total lies between zero and its fixed number of scored
    dimensions. Outcomes may be arbitrarily dependent within that item.
    Divide by the total number of scores, retaining the pooled estimand.
    This assumes both the design and denominator are fixed before scoring.
    """
    sizes = tuple(sizes)
    if not sizes or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in sizes):
        raise ValueError("item sizes must be positive integers")
    if isinstance(successes, bool) or not isinstance(successes, int):
        raise ValueError("successes must be an integer")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    total = sum(sizes)
    center = pass_rate(successes, total)
    effective = total**2 / sum(n**2 for n in sizes)
    radius = math.sqrt(math.log(2.0 / (1.0 - confidence)) / (2.0 * effective))
    return ItemBound(
        distinct_items=len(sizes),
        repeated_items=sum(n > 1 for n in sizes),
        largest_cluster=max(sizes),
        effective_items=effective,
        interval=Interval(max(0.0, center - radius), min(1.0, center + radius)),
    )
