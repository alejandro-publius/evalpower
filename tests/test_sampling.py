"""Finite-sample operating characteristics of the unadjusted Wilson rule."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import binom, norm

from evalpower import DimensionForecast, Verdict, required_n, verdict_from_interval, wilson_interval, wilson_power


def test_four_trials_by_hand() -> None:
    # At t=1/2, n=4 and 95% confidence, only 0 fails and only 4 passes.
    # At p=3/4 their probabilities are (1/4)^4 and (3/4)^4 respectively.
    result = wilson_power(4, 0.75, threshold=0.5)
    assert isinstance(result, DimensionForecast)
    assert result.min_passes_for_pass == 4
    assert result.max_passes_for_fail == 0
    assert result.pass_probability == pytest.approx(81 / 256)
    assert result.fail_probability == pytest.approx(1 / 256)
    assert result.indeterminate_probability == pytest.approx(174 / 256)


def test_no_decision_possible_even_with_a_deterministic_outcome() -> None:
    for rate in (0.0, 0.5, 1.0):
        result = wilson_power(1, rate, threshold=0.5)
        assert result == DimensionForecast(0.0, 1.0, 0.0, None, None)


def test_saturated_rates_retain_the_same_cutoffs() -> None:
    assert wilson_power(4, 0.0, 0.5) == DimensionForecast(0.0, 0.0, 1.0, 4, 0)
    assert wilson_power(4, 1.0, 0.5) == DimensionForecast(1.0, 0.0, 0.0, 4, 0)


def test_equal_bounds_are_asymmetric() -> None:
    # A lower bound exactly at the bar passes. An upper bound at it
    # leaves the verdict indeterminate, so FAIL needs one fewer pass.
    interval = wilson_interval(7, 10)
    assert wilson_power(10, 0.75, interval.lower).min_passes_for_pass == 7
    assert wilson_power(10, 0.75, interval.upper).max_passes_for_fail == 6


@pytest.mark.parametrize("n", [1, 2, 20, 50, 150])
@pytest.mark.parametrize("rate,threshold,confidence", [(0.15, 0.1, 0.9), (0.85, 0.85, 0.95), (0.9, 0.97, 0.99)])
def test_agrees_with_enumerating_every_possible_verdict(
    n: int, rate: float, threshold: float, confidence: float
) -> None:
    masses = dict.fromkeys(Verdict, 0.0)
    counts = {verdict: [] for verdict in Verdict}
    for k in range(n + 1):
        verdict = verdict_from_interval(wilson_interval(k, n, confidence), threshold)
        counts[verdict].append(k)
        masses[verdict] += math.comb(n, k) * rate**k * (1.0 - rate) ** (n - k)

    result = wilson_power(n, rate, threshold, confidence)
    assert result.min_passes_for_pass == min(counts[Verdict.PASS], default=None)
    assert result.max_passes_for_fail == max(counts[Verdict.FAIL], default=None)
    assert result.pass_probability == pytest.approx(masses[Verdict.PASS], rel=1e-12, abs=0)
    assert result.indeterminate_probability == pytest.approx(masses[Verdict.INDETERMINATE], rel=1e-12, abs=0)
    assert result.fail_probability == pytest.approx(masses[Verdict.FAIL], rel=1e-12, abs=0)


@pytest.mark.parametrize(
    "n,rate,threshold,confidence",
    [
        (196, 0.90, 0.85, 0.95),
        (196, 0.80, 0.85, 0.95),
        (1_000, 0.99, 0.85, 0.95),  # tiny FAIL and INDETERMINATE tails
        (10_000, 0.4, 0.5, 0.9),  # tiny PASS and INDETERMINATE tails
        (1_000_000, 0.85, 0.85, 0.95),
        (1_000_000, 0.99999, 0.999999, 0.99),
        (1_000_000, 0.00001, 0.000001, 0.99),
    ],
)
def test_large_samples_and_extreme_tails_match_scipy(
    n: int, rate: float, threshold: float, confidence: float
) -> None:
    # Independently invert the score test, far from any exact ties here.
    center = n * threshold
    margin = norm.ppf((1 + confidence) / 2) * math.sqrt(n * threshold * (1 - threshold))
    first_pass = math.ceil(center + margin)
    last_fail = math.ceil(center - margin) - 1
    expected_pass = binom.sf(first_pass - 1, n, rate)
    expected_fail = binom.cdf(last_fail, n, rate)
    middle = np.arange(max(0, last_fail + 1), min(first_pass, n + 1))
    expected_pending = math.fsum(binom.pmf(middle, n, rate))

    result = wilson_power(n, rate, threshold, confidence)
    assert result.pass_probability == pytest.approx(expected_pass, rel=1e-9, abs=0)
    assert result.fail_probability == pytest.approx(expected_fail, rel=1e-9, abs=0)
    assert result.indeterminate_probability == pytest.approx(expected_pending, rel=1e-9, abs=0)
    total = result.pass_probability + result.fail_probability + result.indeterminate_probability
    assert total == pytest.approx(1.0, abs=1e-15)


def test_a_rare_representable_pass_is_preserved() -> None:
    # One success in one trial clears this low threshold. The probability
    # of that outcome should survive even when 1 - p rounds to 1.
    rate = 1e-310
    assert wilson_power(1, rate, 0.01).pass_probability == rate


def test_fixed_rate_projection_is_not_a_power_target() -> None:
    n = required_n(0.9, 0.85)
    assert n == 196
    assert wilson_power(n, 0.9).pass_probability == pytest.approx(0.503256, abs=1e-6)
    assert wilson_power(n, 0.8).fail_probability == pytest.approx(0.471539, abs=1e-6)


def test_power_can_fall_as_n_increases_in_both_directions() -> None:
    # The PASS cutoff rises from 177 to 178. The FAIL cutoff stays at 345.
    assert wilson_power(196, 0.90).pass_probability > 0.50 > wilson_power(197, 0.90).pass_probability
    assert wilson_power(423, 0.80).fail_probability > 0.80 > wilson_power(424, 0.80).fail_probability


@pytest.mark.parametrize("n", [0, -5, 1.6, True, float("nan")])
def test_rejects_invalid_sample_sizes(n: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        wilson_power(n, 0.9)


@pytest.mark.parametrize("argument", ["true_rate", "confidence", "threshold"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.01, 1.01])
def test_rejects_invalid_probabilities(argument: str, bad: float) -> None:
    kwargs = {"true_rate": 0.85, argument: bad}
    with pytest.raises(ValueError, match=argument):
        wilson_power(50, **kwargs)


@pytest.mark.parametrize("edge", [0.0, 1.0])
def test_threshold_and_confidence_must_be_interior(edge: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        wilson_power(50, 0.9, threshold=edge)
    with pytest.raises(ValueError, match="confidence"):
        wilson_power(50, 0.9, confidence=edge)
