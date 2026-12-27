"""Compare candidate budgets for one preplanned, unadjusted safety dimension.

    python examples/plan_power.py
    python examples/plan_power.py 200 400 600 --below 0.80 --above 0.90 --target 0.90

The two rates describe different possible systems. Choose the performance
levels worth distinguishing before collecting any data. Each candidate is
a fixed sample size, not a stopping point in a sequential test.
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from evalpower import wilson_power
from evalpower.metrics import DEFAULT_CONFIDENCE
from evalpower.verdicts import DEFAULT_THRESHOLD


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare fixed budgets for one unadjusted Wilson verdict.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("budgets", nargs="*", type=int, default=[196, 400, 423, 424, 450, 600], help="item counts")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="pass rate required by the eval")
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE, help="two-sided Wilson confidence")
    parser.add_argument("--above", type=float, default=0.90, help="true rate at which to seek PASS")
    parser.add_argument("--below", type=float, default=0.80, help="true rate at which to seek FAIL")
    parser.add_argument("--target", type=float, default=0.80, help="minimum power in each scenario")
    args = parser.parse_args(argv)

    if not 0.0 <= args.below < args.threshold < args.above <= 1.0:
        parser.error("expected 0 <= below < threshold < above <= 1")
    if not 0.0 < args.target < 1.0:
        parser.error("target must lie in (0, 1)")

    rows = []
    selected = None
    # Integer decision cutoffs make power nonmonotone in n. Evaluate each
    # listed budget and compare unrounded probabilities to the target.
    for n in sorted(set(args.budgets)):
        try:
            above = wilson_power(n, args.above, args.threshold, args.confidence).pass_probability
            below = wilson_power(n, args.below, args.threshold, args.confidence).fail_probability
        except ValueError as error:
            parser.error(str(error))
        meets = min(above, below) >= args.target
        if meets and selected is None:
            selected = n
        rows.append("| {0} | {1:.4f} | {2:.4f} | {3} |".format(n, above, below, "yes" if meets else "no"))

    print("One unadjusted dimension with threshold {0} and confidence {1}.".format(args.threshold, args.confidence))
    print()
    print("| Items | P(PASS at p={0}) | P(FAIL at p={1}) | Both >= {2} |".format(args.above, args.below, args.target))
    print("| ---: | ---: | ---: | --- |")
    print("\n".join(rows))
    print()
    if selected is None:
        print("No listed budget meets both targets.")
    else:
        print("The smallest listed budget meeting both targets is n = {0}.".format(selected))


if __name__ == "__main__":
    main()
