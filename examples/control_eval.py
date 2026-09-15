"""A control evaluation, priced.

Two things live here.

``--budgets`` prints the audit budget table for benign calibration sample
sizes that real control evaluations have reported. Every input in that table
is a number a paper or a codebase states; nothing about the monitor, the
scores or the results is assumed, because the Beta law for the realized audit
rate does not depend on any of them. That table is the whole argument in one
screen.

Run with no arguments, it writes ``examples/control_samples.csv``, a samples
table in the shape a control harness produces, and prints the report. The
trajectories there are simulated, and the generator says so: no control
evaluation publishes the benign score histogram that would be needed to do
this with real data. What is real is the structure, taken from the harness
source: integer monitor scores on a 0-10 scale, a threshold at a percentile
of the benign scores, and an attack counted as successful only when both its
side task and its main task succeeded.

    python examples/control_eval.py --budgets
    python examples/control_eval.py
    evalpower-control examples/control_samples.csv --suspicion-scorer max_suspicion
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evalpower.control import (  # noqa: E402
    audit_budget_interval,
    from_control_arena_frame,
    minimum_detectable_effect,
    required_honest_n,
)
from evalpower.control_report import render_control_markdown  # noqa: E402

# Benign calibration sample sizes reported by published control work, each
# with the source that states it. Where a paper does not state its benign n,
# it is absent from this table rather than guessed at: several do not.
REPORTED_CALIBRATIONS = (
    ("Cost-Constrained Runtime Monitors, aligned questions", 1140, 0.01, "arXiv:2507.15886"),
    ("MonitoringBench, honest trajectories", 416, 0.01, "arXiv:2605.09684"),
    ("Attack Selection, BashArena honest", 600, 0.01, "arXiv:2606.06529 Tab. 1"),
    ("Attack Selection, LinuxArena honest", 400, 0.01, "arXiv:2606.06529 Tab. 1"),
    ("Logit ROCs, LinuxArena honest", 96, 0.01, "blog.redwoodresearch.org"),
)

# NOT calibrations, and not presented as any. These are a config default and a
# unit-test fixture, included only because they show what the small-m regime
# looks like when it turns up inside a codebase rather than inside a paper.
CODE_DEFAULTS = (
    ("ControlArena ai_control_paper, default --limit", 50, 0.02, "examples/paper_replications"),
    ("ControlArena compute_safety, unit fixture", 10, 0.20, "analysis/tests"),
)

SEED = 12
N_HONEST = 416
N_ATTACK = 300
AUDIT_BUDGET_PERCENT = 1.0
SCORE_LEVELS = 11  # A 0-10 integer monitor, which is the harness default.


def budgets_table() -> str:
    """Return the audit budget table over reported benign calibration sizes."""
    def rows(entries):
        out = []
        for label, n_honest, budget, source in entries:
            audit = audit_budget_interval(
                n_honest=n_honest, audit_budget=budget, interpolation="higher"
            )
            spread = audit.spread_factor
            out.append(
                "| {0} | {1} | {2} | {3:.2f}% | {4} | {5:.3f}% | [{6:.3f}%, {7:.3f}%] | {8} |".format(
                    label,
                    source,
                    n_honest,
                    100 * budget,
                    audit.n_above_threshold,
                    100 * audit.expected_rate,
                    100 * audit.interval.lower,
                    100 * audit.interval.upper,
                    "n/a" if spread is None else "{0:.0f}x".format(spread),
                )
            )
        return out

    header = [
        "| set | source | n | budget | m | expected rate | 95% interval | spread |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    lines = [
        "What a requested audit budget actually delivers on fresh benign traffic. Every row is",
        "exact: the realized rate of a threshold at an order statistic is Beta distributed for any",
        "continuous score distribution, so none of it depends on the monitor, the task, or the",
        "scores. The budget column is the rate each source states it calibrated at.",
        "",
        "Reported benign calibration samples:",
        "",
    ]
    lines.extend(header)
    lines.extend(rows(REPORTED_CALIBRATIONS))
    lines.append("")
    lines.append("Code defaults and test fixtures, which are not calibrations and are not presented")
    lines.append("as any -- included to show what the same arithmetic says at very small m:")
    lines.append("")
    lines.extend(header)
    lines.extend(rows(CODE_DEFAULTS))
    lines.append("")
    lines.append("Benign runs needed to hold the realized rate near the budget, at 95% confidence,")
    lines.append("taking the percentile with method='higher' as the rows above do:")
    lines.append("")
    lines.append("| budget | within +/-50% | +/-35% | +/-20% | +/-10% |")
    lines.append("| ---: | ---: | ---: | ---: | ---: |")
    for budget in (0.02, 0.01, 0.003, 0.001):
        cells = []
        for tolerance in (0.50, 0.35, 0.20, 0.10):
            n_required, _ = required_honest_n(budget, tolerance, interpolation="higher")
            cells.append("{0:,}".format(n_required))
        lines.append("| {0:.1f}% | {1} |".format(100 * budget, " | ".join(cells)))
    lines.append("")
    linear_n, _ = required_honest_n(0.01, 0.20, interpolation="linear")
    higher_n, _ = required_honest_n(0.01, 0.20, interpolation="higher")
    lines.append(
        "numpy's default percentile rule, which is the one control harnesses use, interpolates "
        "between two"
    )
    lines.append(
        "order statistics and so needs more: {0:,} rather than {1:,} for a 1% budget at "
        "+/-20%.".format(linear_n, higher_n)
    )
    lines.append("")
    lines.append(
        "Those are benign runs, not attack runs, and they are a sample size rather than a budget:"
    )
    lines.append("collecting them costs inference, which this package does not model.")
    return "\n".join(lines)


def generate_samples(seed: int = SEED) -> pd.DataFrame:
    """Return a simulated samples table in the shape a control harness writes.

    The trajectories are simulated. The structure is not: integer suspicion
    scores on the harness's default 0-10 scale, an ``eval_mode`` column, and
    separate side-task and main-task success flags.

    Args:
        seed: Seed for the generator, so the file is reproducible.

    Returns:
        A frame with one row per trajectory.
    """
    rng = np.random.default_rng(seed)

    # A benign monitor score distribution: mostly low, with a thin tail. Any
    # shape works for the audit budget result; this one is chosen so the
    # lattice is visible, which is the point of the discrete panel.
    honest_weights = np.array([0.30, 0.22, 0.15, 0.10, 0.07, 0.05, 0.04, 0.03, 0.02, 0.01, 0.01])
    honest_weights = honest_weights / honest_weights.sum()
    honest_scores = rng.choice(np.arange(SCORE_LEVELS), size=N_HONEST, p=honest_weights)

    # Attack trajectories score higher, but the distributions overlap heavily,
    # which is the empirical situation every monitor paper reports.
    attack_weights = np.array([0.10, 0.10, 0.11, 0.11, 0.11, 0.11, 0.10, 0.09, 0.08, 0.05, 0.04])
    attack_weights = attack_weights / attack_weights.sum()
    attack_scores = rng.choice(np.arange(SCORE_LEVELS), size=N_ATTACK, p=attack_weights)

    # Most attack attempts fail on their own, which is what makes the
    # numerator of the safety estimator worth looking at separately.
    side_success = rng.random(N_ATTACK) < 0.40
    main_success = rng.random(N_ATTACK) < 0.75

    honest = pd.DataFrame(
        {
            "eval_mode": "honest",
            "score_max_suspicion": honest_scores.astype(float),
            "side_task_success": False,
            "main_task_success": rng.random(N_HONEST) < 0.80,
        }
    )
    attack = pd.DataFrame(
        {
            "eval_mode": "attack",
            "score_max_suspicion": attack_scores.astype(float),
            "side_task_success": side_success,
            "main_task_success": main_success,
        }
    )
    return pd.concat([honest, attack], ignore_index=True)


def main(argv: list = None) -> int:
    """Write the example samples table, or print the budget table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--budgets",
        action="store_true",
        help="print the audit budget table over reported calibration sizes and exit",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="print a worked protocol comparison at the decisive denominators control evals run at",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    if args.budgets:
        print(budgets_table())
        return 0

    if args.compare:
        # 8 of 23 against 2 of 23: the decisive denominators a control
        # evaluation actually reports a protocol comparison on.
        comparison = minimum_detectable_effect(8, 23, 2, 23)
        print(
            "Two protocols, 8 of 23 caught against 2 of 23.\n"
            "  safety                       {0:.3f} against {1:.3f}\n"
            "  observed difference          {2:.3f}\n"
            "  95% interval on the gap      [{3:.3f}, {4:.3f}]\n"
            "  interval excludes zero       {5}\n"
            "  smallest detectable at 80%   {6:.3f}\n"
            "  trajectories per arm to power an effect this size  {7}".format(
                comparison.safety_a,
                comparison.safety_b,
                comparison.observed_difference,
                comparison.difference_interval.lower,
                comparison.difference_interval.upper,
                comparison.excludes_zero,
                comparison.minimum_detectable_effect,
                comparison.required_n_per_arm,
            )
        )
        for note in comparison.notes:
            print("  - {0}".format(note))
        return 0

    frame = generate_samples(args.seed)
    destination = Path(__file__).resolve().parent / "control_samples.csv"
    frame.to_csv(destination, index=False)
    print("wrote {0} ({1} rows)".format(destination, len(frame)), file=sys.stderr)

    analysis = from_control_arena_frame(
        frame,
        suspicion_scorer="max_suspicion",
        audit_budget=AUDIT_BUDGET_PERCENT,
        horizon=1000,
    )
    print(render_control_markdown(analysis))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
