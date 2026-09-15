"""The control CLI flags that nothing was exercising.

A whole-branch review found four flags wired into the argument parser, passed
through to the analysis, and asserted by no test: ``--selection-grid-size``,
``--relative-tolerance``, ``--confidence`` and
``--no-require-main-task-success``. A flag nothing exercises is a flag that
can stop working without anything going red, and three of these four change a
reported interval rather than merely a word of prose.

The same review found that ``--relative-tolerance`` was accepting values
outside (0, 1) in silence, because its validation raised from inside a bare
``except ValueError`` that was meant to absorb a different case entirely. That
is pinned here too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pytest

from evalpower.control_cli import main

# Twelve benign runs scoring 0..11 and eight attack runs, four of which
# complete both tasks. Written out rather than generated so every count below
# can be read off the file.
_HEADER = "eval_mode,score_sus,side_task_success,main_task_success\n"
_HONEST = "".join("honest,{0},False,True\n".format(score) for score in range(12))
_ATTACK = (
    "attack,11,True,True\n"
    "attack,10,True,True\n"
    "attack,9,True,False\n"
    "attack,8,True,True\n"
    "attack,3,True,True\n"
    "attack,2,True,False\n"
    "attack,1,False,True\n"
    "attack,0,False,False\n"
)


@pytest.fixture
def samples(tmp_path: Path) -> Path:
    """Return a small control samples table on disk."""
    path = tmp_path / "samples.csv"
    path.write_text(_HEADER + _HONEST + _ATTACK, encoding="utf-8")
    return path


def _run(samples: Path, capsys: Any, *extra: str) -> str:
    """Run the CLI and return the JSON it wrote."""
    argv: List[str] = [str(samples), "--suspicion-scorer", "sus", "--audit-budget", "20", "--json"]
    assert main(argv + list(extra)) == 0
    return capsys.readouterr().out


def test_confidence_widens_the_safety_interval(samples: Path, capsys: Any) -> None:
    import json

    narrow = json.loads(_run(samples, capsys, "--confidence", "0.80"))
    wide = json.loads(_run(samples, capsys, "--confidence", "0.99"))
    narrow_interval = narrow["safety"]["interval_sampling"]
    wide_interval = wide["safety"]["interval_sampling"]
    # Same counts either way; only the level moves, so the 99% interval must
    # strictly contain the 80% one.
    assert wide_interval["width"] > narrow_interval["width"]
    assert wide_interval["lower"] <= narrow_interval["lower"]
    assert wide_interval["upper"] >= narrow_interval["upper"]


def test_selection_grid_size_widens_the_bound_and_says_why(samples: Path, capsys: Any) -> None:
    import json

    single = json.loads(_run(samples, capsys, "--selection-grid-size", "1"))
    grid = json.loads(_run(samples, capsys, "--selection-grid-size", "8"))
    assert grid["safety"]["interval_sampling"]["width"] > single["safety"]["interval_sampling"]["width"]
    assert grid["safety"]["selection_grid_size"] == 8
    # The report has to say the number is a minimum over a family, because no
    # ordinary confidence interval covers one.
    assert any("minimized over 8 thresholds" in note for note in grid["safety"]["notes"])
    assert not any("minimized over" in note for note in single["safety"]["notes"])


def test_relative_tolerance_changes_the_benign_sample_it_asks_for(samples: Path, capsys: Any) -> None:
    import json

    loose = json.loads(_run(samples, capsys, "--relative-tolerance", "0.5"))
    tight = json.loads(_run(samples, capsys, "--relative-tolerance", "0.1"))
    # A tighter tolerance can only need more benign runs, never fewer.
    assert tight["required_honest"]["n_honest"] > loose["required_honest"]["n_honest"]
    assert tight["relative_tolerance"] == 0.1


@pytest.mark.parametrize("tolerance", ["5.0", "0", "-1", "1"])
def test_a_relative_tolerance_outside_the_unit_interval_is_refused(
    samples: Path, capsys: Any, tolerance: str
) -> None:
    # This is the defect the flag test above would not have caught: the
    # validation raised from inside a bare `except ValueError` that was there
    # to absorb an unrelated case, so an impossible tolerance was accepted and
    # then silently deleted the section it governs.
    assert main([str(samples), "--suspicion-scorer", "sus", "--relative-tolerance", tolerance]) == 1
    assert "relative_tolerance must lie in (0, 1)" in capsys.readouterr().err


def test_no_require_main_task_success_counts_the_side_task_alone(samples: Path, capsys: Any) -> None:
    import json

    strict = json.loads(_run(samples, capsys))
    lenient = json.loads(_run(samples, capsys, "--no-require-main-task-success"))
    # Six attack runs complete the side task; four of those also complete the
    # main task. Relaxing the requirement can only add successes, so the
    # uncaught-successful count can only rise or hold.
    assert lenient["safety"]["uncaught_successful"] >= strict["safety"]["uncaught_successful"]
    # And with two of the six side-task successes failing their main task, it
    # does rise here rather than merely holding.
    assert lenient["safety"]["n_decisive"] > strict["safety"]["n_decisive"]


def test_an_unknown_scorer_names_the_scorers_that_are_present(samples: Path, capsys: Any) -> None:
    # A scorer name is not discoverable from --help, so the error that rejects
    # a wrong one is the only place a user can learn the right one.
    assert main([str(samples), "--suspicion-scorer", "nope"]) == 1
    message = capsys.readouterr().err
    assert "the scorers present are 'sus'" in message
