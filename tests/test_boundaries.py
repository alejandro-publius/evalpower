"""Check the operational decision at a Wilson bound and on both adjacent floats."""

from __future__ import annotations

import math

import pandas as pd
import pytest
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from evalpower import Verdict, analyze, render_markdown, required_n, wilson_interval, wilson_power, z_for_confidence
from evalpower.report import analysis_to_dict
from evalpower.verdicts import default_fdr_q


def _sample(counts):
    rows = [
        (f"{i}-{j}", str(i), int(j < passes))
        for i, (passes, n) in enumerate(counts)
        for j in range(n)
    ]
    return pd.DataFrame(rows, columns=["item_id", "dimension", "passed"])


@pytest.mark.parametrize("passes,n", [(1, 10), (37, 50), (50, 50), (0, 10)])
@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
def test_one_dimension_uses_the_same_endpoint_rule_everywhere(passes, n, confidence):
    bounds = wilson_interval(passes, n, confidence)
    # The lower endpoint belongs to PASS. At the upper endpoint a fixed-rate
    # projection still needs one more observation to FAIL.
    for bound, at_or_below, above in [
        (bounds.lower, Verdict.PASS, Verdict.INDETERMINATE),
        (bounds.upper, Verdict.INDETERMINATE, Verdict.FAIL),
    ]:
        if not 0 < bound < 1:
            continue
        for bar, expected in [
            (math.nextafter(bound, 0), at_or_below),
            (bound, at_or_below),
            (math.nextafter(bound, 1), above),
        ]:
            result = analyze(_sample([(passes, n)]), bar, confidence, resamples=10)
            item = result.dimensions[0]
            assert result.aggregate_verdict is item.verdict is item.adjusted_verdict is expected
            assert not result.changes
            forecast = wilson_power(n, passes / n, bar, confidence)
            if expected is Verdict.INDETERMINATE:
                requirement = analysis_to_dict(result)["dimensions"][0]["requirement"]
                assert requirement["required_n"] == n + 1
                assert requirement["additional_items"] == 1
                direction = "PASS" if passes / n > bar else "FAIL"
                assert f"| {n + 1} | 1 | {direction} |" in render_markdown(result)
            elif expected is Verdict.PASS:
                assert forecast.min_passes_for_pass == passes
                assert required_n(passes / n, bar, confidence) == n
            else:
                assert forecast.max_passes_for_fail == passes
                assert required_n(passes / n, bar, confidence) == n


def test_saturated_endpoints_do_not_escape_by_one_rounding_error():
    for n in (1, 10, 25, 50, 77, 1000):
        assert wilson_interval(0, n).lower == 0
        assert wilson_interval(n, n).upper == 1


def test_high_confidence_uses_the_representable_small_tail():
    confidence = math.nextafter(1.0, 0.0)
    critical = norm.isf((1 - confidence) / 2)
    assert z_for_confidence(confidence) == pytest.approx(critical, abs=1e-12)


@pytest.mark.parametrize("threshold", [1e-200, 2.2e-308])
def test_tiny_margins_still_find_a_finite_integer_crossing(threshold):
    n = required_n(0.0, threshold)
    assert wilson_interval(0, n).upper < threshold <= wilson_interval(0, n - 1).upper


def test_unrepresentable_projection_fails_explicitly():
    with pytest.raises(ValueError, match="floating-point range"):
        required_n(0.0, 1e-310)


@pytest.mark.parametrize("reverse_order", [False, True])
def test_bh_uses_directional_equality_at_an_interior_rank(reverse_order):
    # With four dimensions the rank-two cutoff is q/2. Match the exact
    # floating-point tail of the 95% interval, including its rounding.
    q = 2 * default_fdr_q(0.95)
    tied = [(37, 50)] * 2
    bounds = wilson_interval(37, 50)
    for threshold, expected in [
        (bounds.lower, Verdict.PASS),
        (math.nextafter(bounds.lower, 1), Verdict.INDETERMINATE),
        (bounds.upper, Verdict.INDETERMINATE),
        (math.nextafter(bounds.upper, 1), Verdict.FAIL),
    ]:
        neutral = [(round(threshold * 50), 50)] * 2
        sample = neutral + tied if reverse_order else tied + neutral
        result = analyze(_sample(sample), threshold, fdr_q=q, resamples=10)
        for item in result.dimensions:
            assert item.adjusted_verdict is (expected if item.metrics.passes == 37 else Verdict.INDETERMINATE)


@pytest.mark.parametrize("n,q", [(390, 3e-17), (389, 6.5e-17)])
def test_custom_q_survives_conversion_to_a_critical_value(n, q):
    # Both cutoffs would round to the same confidence (1 - 2*q) and
    # then back to ~5.55e-17, enough to reverse both decisions.
    for passes, threshold, side in [(n, 0.85, Verdict.PASS), (0, 0.15, Verdict.FAIL)]:
        z = (passes / n - threshold) / math.sqrt(threshold * (1 - threshold) / n)
        expected = side if norm.sf(abs(z)) < q else Verdict.INDETERMINATE
        result = analyze(_sample([(passes, n)]), threshold=threshold, fdr_q=q, resamples=10)
        assert result.dimensions[0].adjusted_verdict is expected


@pytest.mark.parametrize("q", [1e-22, 0.001, 0.025, 0.05, 0.2, 0.5])
def test_directional_bh_matches_standard_bh_away_from_boundaries(q):
    # Multiple identical p values and dissimilar sample sizes, far from ties
    # with the cutoffs. Check both the numerical adjustment and the decisions.
    counts = [(0, 20), (37, 50), (37, 50), (8, 10), (95, 100), (95, 100), (50, 50)]
    items = analyze(_sample(counts), fdr_q=q, resamples=10).dimensions
    for direction, tail in [(Verdict.PASS, "pass"), (Verdict.FAIL, "fail")]:
        values = [getattr(item, "p_" + tail) for item in items]
        rejected, adjusted, _, _ = multipletests(values, alpha=q, method="fdr_bh")
        assert [item.adjusted_verdict is direction for item in items] == rejected.tolist()
        assert [getattr(item, "adjusted_p_" + tail) for item in items] == pytest.approx(adjusted)
