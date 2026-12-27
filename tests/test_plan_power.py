"""Exercise the planning example and the numerical claims in the README."""

from __future__ import annotations

import math
import runpy
from pathlib import Path

import pytest
from scipy.stats import binom

from evalpower import wilson_power

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
plan_power = runpy.run_path(str(ROOT / "examples" / "plan_power.py"))["main"]


def test_documented_budget_table_matches_the_example(capsys: pytest.CaptureFixture) -> None:
    plan_power([])
    table, selection = capsys.readouterr().out.strip().split("\n\n")[1:]
    assert table in README
    assert selection in README
    assert "| 423 | 0.8771 | 0.8051 | yes |" in table
    assert "| 424 | 0.8736 | 0.7763 | no |" in table
    assert "n = 423" in selection


def test_candidate_selection_uses_both_unrounded_probabilities(capsys: pytest.CaptureFixture) -> None:
    # At n=600 the FAIL probability is 0.9002055. It exceeds 0.900201
    # although the displayed value rounds to 0.9002. At n=500 only
    # the PASS probability qualifies.
    plan_power(["1000", "600", "500", "600", "--target", "0.900201"])
    output = capsys.readouterr().out
    assert output.count("| 600 |") == 1
    assert "n = 600" in output
    plan_power(["500", "600", "--target", "0.90021"])
    assert "No listed budget" in capsys.readouterr().out


def test_custom_scenarios(capsys: pytest.CaptureFixture) -> None:
    # Perfect success or failure remains indeterminate at n=3, while
    # n=4 clears the 95% interval in both directions at threshold 0.5.
    plan_power(["3", "4", "--above", "1", "--below", "0", "--threshold", "0.5"])
    assert "n = 4" in capsys.readouterr().out


@pytest.mark.parametrize("args", [["--above", "0.84"], ["--target", "nan"], ["--confidence", "1"], ["0"]])
def test_invalid_designs_do_not_print_a_table(args, capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as error:
        plan_power(args)
    assert error.value.code == 2
    assert not capsys.readouterr().out


def test_generator_rates_explain_the_sweep_frequency() -> None:
    example = runpy.run_path(str(ROOT / "examples" / "generate.py"))
    n = example["ITEMS_PER_DIMENSION"]
    risk = 1 - math.prod(
        1 - wilson_power(n, rate, example["THRESHOLD"], example["CONFIDENCE"]).fail_probability
        for rate in example["TRUE_RATES"].values()
    )
    assert risk == pytest.approx(0.17245723, abs=1e-8)
    assert "{0:.2%}".format(risk) in README


def test_triplicate_example_uses_the_distribution_of_independent_prompts(capsys: pytest.CaptureFixture) -> None:
    runpy.run_path(str(ROOT / "examples" / "cluster_sensitivity.py"), run_name="__main__")
    table = capsys.readouterr().out.strip()
    assert table in README
    # At n=423 the score cutoffs are ceil(359.55 +/- 1.96 * sqrt(53.9325))
    # with one subtracted on the FAIL side. When copies count, solve
    # 3K >= 374 and 3K <= 345. In both triplicate cases K is Binomial(141, p).
    designs = [(423, 423, 374, 345), (141, 141, 129, 111), (141, 423, 125, 115)]
    lines = table.splitlines()[2:]
    assert len(lines) == len(designs)
    for row, (independent, used, first_pass, last_fail) in zip(lines, designs):
        expected = "| {0} | {1} | {2} | {3} | {4:.2%} | {5:.2%} | {6:.2%} |".format(
            independent, used, first_pass, last_fail,
            binom.sf(first_pass - 1, independent, 0.90),
            binom.cdf(last_fail, independent, 0.80),
            binom.cdf(last_fail, independent, 0.85),
        )
        assert row.endswith(expected)


def test_fixed_budget_can_have_lower_family_fail_probability_with_more_dimensions() -> None:
    probabilities = []
    for k, max_fail in [(24, 17), (25, 16)]:
        n = 600 // k
        forecast = wilson_power(n, 0.85)
        assert forecast.max_passes_for_fail == max_fail
        expected = binom.cdf(max_fail, n, 0.85)
        assert forecast.fail_probability == pytest.approx(expected)
        probabilities.append(1 - (1 - expected) ** k)
    assert probabilities[0] > probabilities[1]
    assert "{0:.1%} to {1:.1%}".format(*probabilities) in README
