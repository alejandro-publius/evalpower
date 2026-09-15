"""Command line entry point: ``evalpower results.csv --threshold 0.85``."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from .inspect_log import DEFAULT_CORRECT_VALUES
from .metrics import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_CONFIDENCE,
    DEFAULT_DISAGREEMENT_TOLERANCE,
)
from .report import analyze, render_json, render_markdown
from .verdicts import DEFAULT_THRESHOLD, Verdict

__all__ = ["build_parser", "load_results", "main"]


def load_results(path: Path, **inspect_options: object) -> pd.DataFrame:
    """Load an eval result set from CSV, JSON, or an Inspect ``.eval`` log.

    CSV is read directly. JSON accepts either a list of record objects or an
    object with a ``results`` (or ``rows``) key holding that list. Either way
    each record needs ``item_id``, ``dimension`` and ``passed``.

    An Inspect AI ``.eval`` log is converted by
    :func:`evalpower.inspect_log.read_inspect_log`, so a run can be analysed
    without writing a conversion script first.

    Args:
        path: Path to a ``.csv``, ``.json``, ``.jsonl`` or ``.eval`` file.
        **inspect_options: Passed through to ``read_inspect_log`` for
            ``.eval`` inputs, and ignored otherwise.

    Returns:
        The results as a DataFrame.

    Raises:
        FileNotFoundError: if the path does not exist.
        ValueError: on an unsupported suffix, an unrecognised JSON shape, or
            an Inspect log that cannot be read usefully.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("no such file: {0}".format(path))

    suffix = path.suffix.lower()
    if suffix == ".eval":
        from .inspect_log import read_inspect_log

        return read_inspect_log(path, **inspect_options)  # type: ignore[arg-type]
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            for key in ("results", "rows", "records"):
                if key in payload:
                    payload = payload[key]
                    break
            else:
                raise ValueError(
                    "JSON object must hold the records under 'results', 'rows' or 'records'"
                )
        if not isinstance(payload, list):
            raise ValueError("JSON results must be a list of records")
        return pd.DataFrame.from_records(payload)
    raise ValueError(
        "unsupported file type {0!r}; use .csv, .json, .jsonl or an Inspect .eval log".format(suffix)
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the ``evalpower`` command."""
    parser = argparse.ArgumentParser(
        prog="evalpower",
        description=(
            "Check whether an eval has enough data to support the verdict it "
            "just printed. Reads one row per (item, dimension) and writes a "
            "markdown report."
        ),
    )
    parser.add_argument("results", type=Path, help="path to a .csv, .json or .jsonl result set")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="pass rate the eval is held to (default: %(default)s)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help="two sided confidence level for both intervals (default: %(default)s)",
    )
    parser.add_argument(
        "--fdr-q",
        type=float,
        default=None,
        help="Benjamini-Hochberg level (default: the one sided error rate implied by --confidence)",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help="bootstrap resamples per dimension (default: %(default)s)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="base seed for the bootstrap, so reports are reproducible (default: %(default)s)",
    )
    parser.add_argument(
        "--disagreement-tolerance",
        type=float,
        default=DEFAULT_DISAGREEMENT_TOLERANCE,
        help="bound gap above which Wilson and bootstrap are flagged (default: %(default)s)",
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
        help="write the analysis as JSON instead of a markdown report, for scripts and CI",
    )
    inspect_group = parser.add_argument_group(
        "Inspect logs",
        "Only used when the input is an Inspect AI .eval log.",
    )
    inspect_group.add_argument(
        "--scorer",
        default=None,
        help="which scorer to read; required when the log has more than one",
    )
    inspect_group.add_argument(
        "--dimension-from",
        choices=("scorer", "metadata"),
        default="scorer",
        help="make each scorer a dimension, or split one scorer by a metadata field (default: %(default)s)",
    )
    inspect_group.add_argument(
        "--metadata-key",
        default=None,
        help="the sample metadata field to split on, with --dimension-from metadata",
    )
    inspect_group.add_argument(
        "--correct-values",
        default=",".join(DEFAULT_CORRECT_VALUES),
        help="comma separated score values counting as a pass (default: %(default)s)",
    )
    inspect_group.add_argument(
        "--epochs",
        choices=("rows", "first", "separate"),
        default=None,
        help=(
            "required for a log that ran several epochs: 'first' analyses one run per sample, "
            "'rows' keeps every run on one item_id for your own clustered analysis, 'separate' "
            "treats each run as its own item and overstates precision"
        ),
    )
    inspect_group.add_argument(
        "--numeric-threshold",
        type=float,
        default=None,
        help="the bar for a numeric scorer; without it a numeric log is refused rather than guessed at",
    )
    parser.add_argument(
        "--fail-on-indeterminate",
        action="store_true",
        help=(
            "exit non-zero when any dimension, or the pooled aggregate, is "
            "indeterminate, for use in CI"
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line interface.

    Args:
        argv: Argument list, defaulting to ``sys.argv[1:]``.

    Returns:
        0 on success, 1 on a bad input, and 2 when
        ``--fail-on-indeterminate`` is set and a dimension, or the pooled
        aggregate, is indeterminate.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    correct_values = tuple(value.strip() for value in args.correct_values.split(",") if value.strip())
    if not correct_values:
        print(
            "evalpower: --correct-values is empty, so nothing could count as a pass and every "
            "item would score as a failure",
            file=sys.stderr,
        )
        return 1

    try:
        # The reader warns when it could not grade every sample. That warning
        # changes what the report means, so it belongs on stderr as a plain
        # sentence rather than as a Python warning pointing into this file.
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always")
            frame = load_results(
                args.results,
                scorer=args.scorer,
                dimension_from=args.dimension_from,
                metadata_key=args.metadata_key,
                correct_values=correct_values,
                numeric_threshold=args.numeric_threshold,
                epochs=args.epochs,
            )
        for warning in raised:
            print("evalpower: {0}".format(warning.message), file=sys.stderr)
        analysis = analyze(
            frame,
            threshold=args.threshold,
            confidence=args.confidence,
            fdr_q=args.fdr_q,
            resamples=args.bootstrap_resamples,
            seed=args.seed,
            tolerance=args.disagreement_tolerance,
            source=str(args.results),
        )
    except (FileNotFoundError, ValueError) as error:
        print("evalpower: {0}".format(error), file=sys.stderr)
        return 1

    report = render_json(analysis) if args.json else render_markdown(analysis)
    if args.output is None:
        sys.stdout.write(report)
    else:
        args.output.write_text(report, encoding="utf-8")
        print("wrote {0}".format(args.output), file=sys.stderr)

    if args.fail_on_indeterminate and (
        analysis.aggregate_verdict is Verdict.INDETERMINATE
        or any(item.verdict is Verdict.INDETERMINATE for item in analysis.dimensions)
    ):
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
