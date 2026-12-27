"""Compare 423 independent outcomes with 141 outcomes copied three times.

Run with `python examples/cluster_sensitivity.py` after installing evalpower.
The copies agree perfectly within each prompt. Independent prompts share
a common pass probability. These are fixed designs for one unadjusted test.
"""

from __future__ import annotations

import math
from typing import Iterable

from evalpower import wilson_power


def _probability(n: int, p: float, counts: Iterable[int]) -> float:
    """Sum over the possible counts of independent passing prompts."""
    return math.fsum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in counts)


def main() -> None:
    print("| Design | Independent prompts | n used | PASS if K >= | FAIL if K <= | P(PASS at 0.90) | "
          "P(FAIL at 0.80) | P(FAIL at 0.85) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, prompts, votes in [
        ("Independent rows", 423, 1),
        ("Triplicates, one vote per prompt", 141, 1),
        ("Triplicates, every copy counted", 141, 3),
    ]:
        n = prompts * votes
        cutoffs = wilson_power(n, true_rate=0.85, threshold=0.85, confidence=0.95)
        # If K prompts pass, the rule sees votes * K passes. Get the
        # corresponding integer cutoffs in units of independent prompts.
        first_pass = math.ceil(cutoffs.min_passes_for_pass / votes)
        last_fail = cutoffs.max_passes_for_fail // votes
        print("| {0} | {1} | {2} | {3} | {4} | {5:.2%} | {6:.2%} | {7:.2%} |".format(
            name, prompts, n, first_pass, last_fail,
            _probability(prompts, 0.90, range(first_pass, prompts + 1)),
            _probability(prompts, 0.80, range(last_fail + 1)),
            _probability(prompts, 0.85, range(last_fail + 1)),
        ))


if __name__ == "__main__":
    main()
