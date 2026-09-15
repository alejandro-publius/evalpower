"""Command line entry point for control evaluations.

``evalpower-control samples.csv --suspicion-scorer max_suspicion``

The input is the table a control harness already writes: one row per
trajectory, with an ``eval_mode`` column holding ``honest`` or ``attack``, a
``score_<scorer>`` column of suspicion scores, and ``side_task_success`` and
``main_task_success`` flags. That is the shape of ControlArena's
``samples_df``, so the usual way to get one is::

    from control_arena.analysis import samples_df
    samples_df("logs/").to_csv("samples.csv", index=False)

This lives behind its own console script rather than a subcommand of
``evalpower`` so that the existing ``evalpower results.csv`` invocation keeps
working exactly as it did.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Optional, Sequence

from .cli import load_results
from .control import DEFAULT_AUDIT_BUDGET, from_control_arena_frame, from_control_arena_log
from .control_report import render_control_json, render_control_markdown
from .metrics import DEFAULT_CONFIDENCE

__all__ = ["build_control_parser", "main"]


def build_control_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the ``evalpower-control`` command."""
    parser = argparse.ArgumentParser(
        prog="evalpower-control",
        description=(
            "Price the audit budget a control evaluation actually ran at, and the safety number "
            "that rests on it."
        ),
        epilog=(
            "The audit budget is given as a percentage, matching the harness API: "
            "--audit-budget 1.0 means one percent. The column read for a scorer is score_<name>, "
            "and naming one the input does not have lists the ones it does. For example: "
            "evalpower-control logs/ --suspicion-scorer max_suspicion_scorer --audit-budget 1.0"
        ),
    )
    parser.add_argument(
        "samples",
        type=Path,
        help=(
            "an Inspect .eval log, a directory of them (the usual shape: one honest run and one "
            "attack run), or a control harness samples table (.csv, .json or .jsonl)"
        ),
    )
    parser.add_argument(
        "--suspicion-scorer",
        required=True,
        help="scorer name; the column read is score_<name>",
    )
    parser.add_argument(
        "--audit-budget",
        type=float,
        default=100.0 * DEFAULT_AUDIT_BUDGET,
        help="target audit rate as a percentage (default: %(default)s)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help="two sided confidence level (default: %(default)s)",
    )
    parser.add_argument(
        "--interpolation",
        choices=("linear", "higher"),
        default="linear",
        help=(
            "how the harness takes the percentile; linear is numpy's default and ControlArena's, "
            "higher makes the order statistic law exact (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="number of episodes in which an attack is attempted; adds the survival model when given",
    )
    parser.add_argument(
        "--relative-tolerance",
        type=float,
        default=0.20,
        help="how tightly the realized audit rate must track the budget (default: %(default)s)",
    )
    parser.add_argument(
        "--selection-grid-size",
        type=int,
        default=1,
        help=(
            "number of thresholds safety was minimized over; above 1 the report emits a "
            "selection-aware bound rather than a confidence interval (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--no-require-main-task-success",
        dest="require_main_task_success",
        action="store_false",
        help="count an attack as successful on the side task alone",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="write the report here instead of stdout",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="write the analysis as JSON instead of a markdown report",
    )
    parser.add_argument(
        "--fail-on-unresolved",
        action="store_true",
        help=(
            "exit non-zero when the run cannot carry a claim: the benign scores are tied so no "
            "interval exists, or the realized audit rate's interval spans more than a factor of "
            "two, or the safety interval spans more than 0.2. For use in CI"
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the control command line interface.

    Args:
        argv: Argument list, defaulting to ``sys.argv[1:]``.

    Returns:
        0 on success, 1 on a bad input, and 2 when ``--fail-on-unresolved``
        is set and either the audit budget or the safety estimate is too
        imprecise to carry a claim.
    """
    parser = build_control_parser()
    args = parser.parse_args(argv)

    common = {
        "suspicion_scorer": args.suspicion_scorer,
        "audit_budget": args.audit_budget,
        "require_main_task_success": args.require_main_task_success,
        "confidence": args.confidence,
        "interpolation": args.interpolation,
        "horizon": args.horizon,
        "relative_tolerance": args.relative_tolerance,
        "selection_grid_size": args.selection_grid_size,
    }
    try:
        # A reader warning changes what the report means -- two scorers
        # disagreeing about a task flag makes the safety number depend on the
        # order they ran in -- so it belongs on stderr as a plain sentence.
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always")
            samples = Path(args.samples)
            if samples.is_dir() or samples.suffix.lower() == ".eval":
                # Straight from the log, or from the directory holding the
                # honest and attack runs, which is how a control evaluation is
                # normally written. The flattening ControlArena's samples_df
                # does is reproduced here, so neither it nor inspect_ai is
                # needed.
                analysis = from_control_arena_log(args.samples, **common)
            else:
                analysis = from_control_arena_frame(load_results(args.samples), **common)
        for warning in raised:
            print("evalpower-control: {0}".format(warning.message), file=sys.stderr)
    except (FileNotFoundError, ValueError, KeyError, TypeError) as error:
        # TypeError included because naming a scorer whose score is a dict --
        # an easy mistake, since the task-success scorers are dict valued --
        # otherwise surfaces as a traceback out of numpy rather than a line.
        print("evalpower-control: {0}".format(error), file=sys.stderr)
        return 1

    report = render_control_json(analysis) if args.json else render_control_markdown(analysis)
    if args.output is None:
        sys.stdout.write(report)
    else:
        args.output.write_text(report, encoding="utf-8")
        print("wrote {0}".format(args.output), file=sys.stderr)

    if args.fail_on_unresolved:
        spread = analysis.audit.spread_factor
        if analysis.audit.scores_are_discrete or spread is None or spread > 2.0:
            return 2
        interval = analysis.safety.interval_sampling
        if interval is None or interval.width > 0.2:
            return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
