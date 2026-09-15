"""The README's numbers and commands, checked against the code that produces them.

This repository's own history is the argument for this file. It contains a
commit fixing stale sweep output in the README, and its sibling repositories
have needed "the README promised five tests and the suite runs fourteen" and
"the README advertised a scorer the repository no longer runs". A README that
quotes computed output drifts the moment the computation changes, and nothing
notices, because nothing reads it.

Three things are pinned here:

1. Every row of the audit budget table the README prints is the row the
   example actually produces.
2. Every number the README states in prose about a worked example is the
   number the code computes.
3. Every command line the README shows is one the parsers accept, so a
   documented flag cannot quietly stop existing.

Deliberately NOT pinned: prose, structure, or wording. This file is about
claims that can go silently false, not about keeping the document still.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import List

import pandas as pd
import pytest

from evalpower.cli import build_parser
from evalpower.control import (
    deployment_safety,
    from_control_arena_frame,
    minimum_detectable_effect,
    required_honest_n,
)
from evalpower.control_cli import build_control_parser

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"


def _readme() -> str:
    """Return the README's text."""
    return README.read_text(encoding="utf-8")


def _example_output(*args: str) -> str:
    """Run examples/control_eval.py and return what it printed."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "control_eval.py")] + list(args),
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


# --------------------------------------------------------------------------
# 1. The tables.
# --------------------------------------------------------------------------


def test_the_reported_calibration_rows_in_the_readme_are_the_computed_ones() -> None:
    # Every source in the reported-calibrations table is cited in the README by
    # name, so each of its computed cells must appear there too. The second
    # table the command prints, for ControlArena's config default and unit
    # fixture, is described in the README's prose rather than reproduced, and
    # is therefore excluded here by the source-name check below.
    readme = _readme()
    cited = ("2507.15886", "2605.09684", "2606.06529", "blog.redwoodresearch.org")

    checked = 0
    for line in _example_output("--budgets").split("\n"):
        if not line.startswith("| ") or "%" not in line:
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 8 or not any(source in cells[1] for source in cited):
            continue
        for cell in cells[2:]:
            if any(character.isdigit() for character in cell):
                assert cell in readme, "README is missing {0!r} from the row for {1!r}".format(
                    cell, cells[0]
                )
                checked += 1
    # Five cited calibrations, six numeric cells each.
    assert checked == 30, "expected 30 numeric cells across five cited rows, checked {0}".format(checked)


def test_the_required_sample_table_in_the_readme_is_the_computed_one() -> None:
    # The README's second table is required_honest_n at four tolerances for
    # four budgets, taken with method="higher" as the rows above it are.
    readme = _readme()
    for budget in (0.02, 0.01, 0.003, 0.001):
        for tolerance in (0.50, 0.35, 0.20, 0.10):
            n_required, _ = required_honest_n(budget, tolerance, interpolation="higher")
            rendered = "{0:,}".format(n_required)
            assert rendered in readme, "README is missing {0} ({1:.1%} budget at +/-{2:.0%})".format(
                rendered, budget, tolerance
            )


def test_the_readme_states_what_the_default_percentile_rule_costs() -> None:
    # numpy's default interpolation brackets two order statistics and so needs
    # a larger benign sample than method="higher" does. The README quotes both.
    linear, _ = required_honest_n(0.01, 0.20, interpolation="linear")
    higher, _ = required_honest_n(0.01, 0.20, interpolation="higher")
    assert linear > higher
    readme = _readme()
    assert "{0:,}".format(linear) in readme
    assert "{0:,}".format(higher) in readme


# --------------------------------------------------------------------------
# 2. The prose claims.
# --------------------------------------------------------------------------


def test_the_shipped_examples_safety_range_is_what_the_readme_says() -> None:
    # "safety ranges over [0.00, 0.41] across neighbouring rungs, against a
    # 0.15-wide interval from the trajectory sample".
    frame = pd.read_csv(ROOT / "examples" / "control_samples.csv")
    analysis = from_control_arena_frame(frame, suspicion_scorer="max_suspicion", audit_budget=1.0)
    spread = analysis.safety.sensitivity.safety_range
    readme = _readme()

    assert "[{0:.2f}, {1:.2f}]".format(spread.lower, spread.upper) in readme
    assert "{0:.2f}-wide".format(analysis.safety.interval_sampling.width) in readme
    # The claim that only matters: the operating point moves safety further
    # than the sample does. If that ever stops being true of the shipped
    # example, the paragraph around it stops making its point.
    assert spread.width > analysis.safety.interval_sampling.width


def test_the_rule_of_three_figures_in_the_readme_are_computed() -> None:
    # "Zero undetected successes in 600 attempts bounds the per-attempt rate at
    # 0.61 percent ... over 1,000 attempts ... survival as low as 0.2 percent".
    survival = deployment_safety(0, 600, 1000)
    readme = _readme()
    assert "{0:.2f} percent".format(100 * survival.per_attempt_interval.upper) in readme
    assert "{0:.1f} percent".format(100 * survival.survival_interval.lower) in readme


def test_the_protocol_comparison_figures_in_the_readme_are_computed() -> None:
    # "Eight of 23 caught against two of 23 is a 26.1-point gap whose 95
    # percent interval is [0.019, 0.474] ... would use 39 trajectories per arm."
    comparison = minimum_detectable_effect(8, 23, 2, 23)
    readme = _readme()
    assert "[{0:.3f}, {1:.3f}]".format(
        comparison.difference_interval.lower, comparison.difference_interval.upper
    ) in readme
    assert "{0:.1f}-point".format(100 * comparison.observed_difference) in readme
    # In its phrase, not as a bare substring: "39" also occurs inside "3,900"
    # and half a dozen other numbers, so a substring check here passes no
    # matter what the code returns and is therefore decoration.
    assert "use {0} trajectories per arm".format(comparison.required_n_per_arm) in readme
    # The README says this sample DID establish a difference. If that flipped,
    # the paragraph would be arguing the opposite of what the code reports.
    assert comparison.excludes_zero is True


# --------------------------------------------------------------------------
# 3. The commands.
# --------------------------------------------------------------------------


def _documented_commands(program: str) -> List[List[str]]:
    """Return the argument lists of every ``program`` invocation in the README."""
    commands = []
    for line in _readme().split("\n"):
        stripped = line.strip()
        if not stripped.startswith(program + " "):
            continue
        # A trailing shell comment is documentation, not an argument.
        if "#" in stripped:
            stripped = stripped.split("#", 1)[0].strip()
        # Skip anything that is not a plain invocation: a pipeline, a
        # redirection or a substitution is a shell construct, not a command
        # line this parser is meant to accept.
        if any(character in stripped for character in "|><&$`"):
            continue
        commands.append(stripped.split()[1:])
    return commands


@pytest.mark.parametrize("program", ["evalpower", "evalpower-control"])
def test_every_documented_command_line_is_one_the_parser_accepts(program: str) -> None:
    # A README advertising a flag the CLI no longer has is the exact failure
    # this guards. Parsing is enough: it exercises every flag name, choice and
    # type without needing the files to exist.
    parser = build_parser() if program == "evalpower" else build_control_parser()
    commands = _documented_commands(program)
    assert commands, "no {0} invocations found in the README".format(program)

    for argv in commands:
        try:
            parser.parse_args(argv)
        except SystemExit as error:  # argparse exits rather than raising
            raise AssertionError(
                "the README shows `{0} {1}`, which {0} does not accept".format(program, " ".join(argv))
            ) from error


def test_every_console_script_the_package_declares_is_shown_in_the_readme() -> None:
    # A console script the package installs and the README never shows is one
    # nobody will run. Checked against a documented INVOCATION rather than a
    # mention, since a mention can be any passing reference.
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    declared = set(re.findall(r"^([\w-]+) = \"evalpower\.", pyproject, re.MULTILINE))
    assert declared == {"evalpower", "evalpower-control"}
    for script in sorted(declared):
        assert _documented_commands(script), "{0} is installed but never shown in the README".format(script)
