"""Item-level uncertainty, format parity and gate behavior for repeated prompts."""

from __future__ import annotations

import itertools
import json
import math

import pandas as pd
import pytest

from evalpower import Verdict, analyze, render_json, render_markdown, validate_results, wilson_interval
from evalpower.cli import load_results, main
from evalpower.items import bound_by_item


def duplicated_design(n=30, successes=28, copies=4):
    return pd.DataFrame(
        [(str(i), str(j), int(i < successes)) for i in range(n) for j in range(copies)],
        columns=["item_id", "dimension", "passed"],
    )


def test_replicating_identical_answers_cannot_shrink_item_interval():
    pair = analyze(duplicated_design(copies=2), resamples=200)
    many = analyze(duplicated_design(copies=20), resamples=200)
    assert pair.aggregate_interval == many.aggregate_interval
    assert pair.item_bound.effective_items == many.item_bound.effective_items == 30
    assert many.aggregate.wilson.width < pair.aggregate.wilson.width
    assert many.aggregate_interval.lower == pytest.approx(28 / 30 - math.sqrt(math.log(40) / 60))
    assert many.aggregate_interval.upper == 1.0


def test_report_keeps_row_estimate_separate_from_item_decision():
    analysis = analyze(duplicated_design(), resamples=200)
    assert analysis.aggregate.rate == pytest.approx(28 / 30)
    assert analysis.aggregate.wilson == wilson_interval(112, 120)
    assert analysis.aggregate_verdict is Verdict.INDETERMINATE
    output = json.loads(render_json(analysis))
    assert output["aggregate_method"] == "hoeffding_by_item"
    assert output["item_bound"] == {
        "distinct_items": 30, "repeated_items": 30, "largest_cluster": 4,
        "effective_items": 30, "row_wilson_verdict": "PASS",
    }
    assert output["aggregate_interval"]["lower"] == analysis.item_bound.interval.lower
    report = render_markdown(analysis)
    assert "120 rows come from 30 items" in report
    assert "95% item-level Hoeffding" in report
    assert "0.8739" in report
    assert "independent comparisons" not in report


def test_unique_items_keep_original_decision_and_interval():
    analysis = analyze(duplicated_design(copies=1), resamples=200)
    assert analysis.aggregate_interval == analysis.aggregate.wilson
    assert analysis.item_bound is None
    output = json.loads(render_json(analysis))
    assert output["aggregate_method"] == "wilson"
    assert output["aggregate_interval"] == output["aggregate"]["wilson"]


def test_unbalanced_design_keeps_row_weights():
    # 500 items contribute three successes each, 500 contribute one failure each.
    data = duplicated_design(n=1000, successes=500, copies=3)
    subset = data[(data.passed == 1) | (data.dimension == "0")]
    a = analyze(subset.sample(frac=1, random_state=4), resamples=200)
    assert a.aggregate.rate == 0.75
    assert a.item_bound.largest_cluster == 3
    assert a.item_bound.repeated_items == 500
    assert a.item_bound.effective_items == 800
    assert a.aggregate_interval.upper == pytest.approx(0.75 + math.sqrt(math.log(40) / 1600))
    assert a.aggregate_verdict is Verdict.FAIL


def test_exhaustive_coverage_with_perfect_dependence_inside_unequal_clusters():
    # Enumerate every joint draw of ten independent, non-identical item coins.
    # Every score on the same item is a copy of that item's coin.
    sizes = [1, 2] * 5
    probabilities = [0.2, 0.8, 0.5, 0.7, 0.8] * 2
    truth = sum(n * p for n, p in zip(sizes, probabilities)) / sum(sizes)
    intervals = [bound_by_item(k, sizes).interval for k in range(sum(sizes) + 1)]
    coverage = 0.0
    for draw in itertools.product((0, 1), repeat=len(sizes)):
        passes = sum(n * x for n, x in zip(sizes, draw))
        if intervals[passes].contains(truth):
            coverage += math.prod(p if x else (1 - p) for p, x in zip(probabilities, draw))
    assert 0.95 <= coverage < 1.0


@pytest.mark.parametrize("path_ext", ["md", "json"])
def test_cli_gate_uses_item_bound_even_when_every_dimension_passes(path_ext, tmp_path):
    frame = duplicated_design(successes=30)
    assert all(d.verdict is Verdict.PASS for d in analyze(frame, resamples=200).dimensions)
    source = tmp_path / "results.csv"
    output = tmp_path / ("report." + path_ext)
    frame.to_csv(source, index=False)
    args = [str(source), "--fail-on-indeterminate", "--output", str(output)]
    if path_ext == "json":
        args.append("--json")
    assert main(args) == 2
    assert "INDETERMINATE" in output.read_text(encoding="utf-8")


@pytest.mark.parametrize("suffix", [".csv", ".json", ".jsonl"])
def test_opaque_ids_survive_load(suffix, tmp_path):
    source = tmp_path / ("input" + suffix)
    frame = pd.DataFrame({"item_id": ["001", "1", "NA"], "dimension": ["NA"] * 3, "passed": [0, 1, 1]})
    if suffix == ".csv":
        frame.to_csv(source, index=False)
    else:
        frame.to_json(source, orient="records", lines=suffix == ".jsonl")
    loaded = validate_results(load_results(source))
    assert loaded["item_id"].tolist() == frame["item_id"].tolist()
    assert loaded["dimension"].tolist() == frame["dimension"].tolist()


@pytest.mark.parametrize("column", ["dimension", "item_id"])
@pytest.mark.parametrize("value", ["", None, "  ", float("nan")])
def test_missing_identity_fails_before_grouping(column, value):
    data = duplicated_design()
    data.loc[0, column] = value
    with pytest.raises(ValueError, match=column):
        analyze(data)


@pytest.mark.parametrize("sizes", [[], [0], [-1], [True], [1.5]])
def test_invalid_sizes(sizes):
    with pytest.raises(ValueError):
        bound_by_item(0, sizes)


def test_single_item_and_invalid_arguments():
    bound = bound_by_item(2, [3])
    assert (bound.interval.lower, bound.interval.upper) == (0, 1)
    for count in (-1, 4, True, 1.1):
        with pytest.raises(ValueError):
            bound_by_item(count, [3])
    with pytest.raises(ValueError):
        bound_by_item(0, [1], confidence=1)


def test_multiplicity_reference_uses_nominal_rate_independent_of_selected_fdr():
    frame = duplicated_design(copies=2)
    frame["item_id"] = frame.index.astype(str)
    a = analyze(frame, resamples=200, fdr_q=0.1, confidence=0.95)
    output = render_markdown(a)
    assert "at q = 0.1" in output
    assert "false failure probability 0.025" in output
    assert "4.9% chance" in output
