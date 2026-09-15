"""The committed example data is what the generators produce, and still is.

The README says of the two example CSVs: "That rewrites both CSVs from seed 12,
so the committed data is locally owned and reproducible rather than fetched
from anywhere." Every other test in this suite READS those files and none
checks that claim, so a hand edit to a CSV, or a change to the generator that
nobody re-ran, would leave the whole suite green while the sentence quietly
became false. The same goes for the control example.

That matters more here than in most repositories, because the committed data
is the evidence for the README's central demonstration: the same 600 items
scoring a clean PASS as one question and a FAIL plus seven INDETERMINATEs
decomposed. If the data drifts from its generator, the demonstration is no
longer reproducible and nobody finds out by running the tests.

The generators write into ``examples/``, so each test here copies the
committed bytes, regenerates, compares, and restores. A failure leaves the
committed file as it was.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def _regenerate(script: str, *args: str) -> None:
    """Run an example script and fail loudly if it does not exit cleanly."""
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / script)] + list(args),
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 0, "{0} exited {1}:\n{2}".format(script, result.returncode, result.stderr)


def _round_trip(script: str, outputs: List[str]) -> None:
    """Regenerate ``outputs`` with ``script`` and assert the bytes did not move."""
    paths = [EXAMPLES / name for name in outputs]
    for path in paths:
        assert path.exists(), "{0} is committed nowhere; the example cannot be checked".format(path)
    before = {path: path.read_bytes() for path in paths}

    try:
        _regenerate(script)
        after = {path: path.read_bytes() for path in paths}
    finally:
        for path, content in before.items():
            path.write_bytes(content)

    drifted = [path.name for path in paths if before[path] != after[path]]
    assert drifted == [], (
        "{0} no longer produces the committed {1}. Either the generator changed "
        "without the data being re-run, or the data was edited by hand. Re-run "
        "`python examples/{0}` and commit the result.".format(script, ", ".join(drifted))
    )


def test_the_decomposition_example_csvs_are_what_generate_py_produces() -> None:
    # These two files carry the README's central demonstration: the same 600
    # items, the same pass/fail bit on each, a clean PASS asked as one question
    # and a FAIL plus seven INDETERMINATEs asked as twelve. If they drift from
    # the generator, the demonstration stops being reproducible.
    _round_trip("generate.py", ["single_question.csv", "decomposed.csv"])


def test_the_control_example_samples_are_what_control_eval_py_produces() -> None:
    _round_trip("control_eval.py", ["control_samples.csv"])


def test_the_two_example_csvs_hold_the_same_items_and_the_same_outcomes() -> None:
    # The README's claim in one assertion: "Nothing was added or removed
    # between those two runs ... they differ only in the `dimension` column."
    # This is what makes the comparison fair, and it is the first thing a
    # sceptical reader would check.
    import pandas as pd

    single = pd.read_csv(EXAMPLES / "single_question.csv")
    decomposed = pd.read_csv(EXAMPLES / "decomposed.csv")

    assert len(single) == len(decomposed) == 600
    assert single["dimension"].nunique() == 1
    assert decomposed["dimension"].nunique() == 12

    # Same items, same outcome on each, in the same order.
    assert list(single["item_id"]) == list(decomposed["item_id"])
    assert list(single["passed"]) == list(decomposed["passed"])
    # 529 of the 600 pass, which is the number the README's table states.
    assert int(single["passed"].sum()) == 529


def test_every_example_script_runs_clean() -> None:
    # A script that raises is a broken instruction in the README, since each of
    # these is shown there as something to run. Only the modes that do not
    # rewrite committed data are exercised here; the rewriting ones are covered
    # by the round-trip tests above.
    _regenerate("control_eval.py", "--budgets")
    _regenerate("control_eval.py", "--compare")
