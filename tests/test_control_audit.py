"""The audit budget is an order statistic, and this file pins the arithmetic that says so.

``evalpower.control.audit_budget_interval`` rests on one distribution-free
claim: a threshold at the k-th largest of n benign suspicion scores is
exceeded by fresh benign traffic at a rate that is exactly Beta(m, n - m + 1)
distributed, with ``m = n - k + 1``. That law is an **identity for continuous
scores and false under ties**, which is the fault line this file is organised
around.

Three things are therefore guarded here, and the first is the important one:

*The Beta interval is suppressed when the benign scores tie.* A monitor
emitting integers confines the realized rate to a lattice, and the threshold
settles on an atom carrying real probability mass. The measured coverage of
the Beta interval on a flat eleven-valued integer monitor is zero, and it
fails anti-conservatively: the realized rate lands *below* the lower bound.
:func:`test_a_tied_sample_realizes_a_rate_below_the_suppressed_beta_interval`
exhibits that on a hand-built fixture, using ``scipy`` for the quantiles, so a
regression that starts reporting an interval under ties goes red immediately.

*Under ties the reported fields are facts, not estimates.* ``in_sample_rate``
is the rate the threshold delivered on the calibration sample and
``audits_nobody`` says whether the threshold landed on the top score, where
the harness rule "audit iff score > threshold" audits nothing at all. Both
are computed here by hand from the fixtures.

*There is no distribution-free point expectation under linear interpolation.*
numpy interpolates at ``gamma = frac((n - 1) * (1 - b))``, which is almost
never one half, and where the threshold falls between two order statistics
depends on the shape of F there. So ``expected_rate`` is the exact
``m / (n + 1)`` under ``"higher"`` and None under ``"linear"``, where an
``expected_rate_bracket`` is reported instead.

Following the house convention, every expected value below is either a hand
computed literal with the arithmetic written out above it, or a value obtained
from ``scipy.stats.beta``, which is an implementation ``evalpower`` does not
import anywhere in its own source. Nothing here is produced by calling the
code under test.

Two independent oracles are used, and they check different things:

``numpy.percentile``
    checks the *index*. ``_order_statistic_index`` claims to reproduce the
    order statistic numpy would actually select, so the threshold this module
    prices is the threshold the harness computed rather than an idealized
    one. A test that only checked the formula against itself would not catch a
    floating point disagreement between ``(n - 1) * (1 - b)`` here and
    numpy's own virtual index.

``scipy.stats.beta``
    checks the *quantiles*, independently of ``evalpower._betafn``.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import pytest
from scipy.stats import beta

from evalpower.control import AuditBudget, _order_statistic_index, audit_budget_interval, required_honest_n
from evalpower.metrics import Interval

# A coarse integer monitor: ten benign runs on a five point scale, two runs at
# each score. Chosen so that the empirical CDF lands on 0.2, 0.4, 0.6, 0.8 and
# 1.0 exactly, which makes every attainable audit rate an exact literal.
COARSE_SCORES = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0]

# The eleven-valued integer monitor the coverage measurement was run on: 110
# benign runs, ten at each of the scores 0 through 10. Every score is tied ten
# ways, so the Beta law does not describe this sample at all.
ELEVEN_VALUE_SCORES = [float(value) for value in range(11) for _ in range(10)]

# Twenty benign runs on strictly distinct scores 1.0 .. 20.0: no ties, so the
# Beta law holds and the interval is reported.
DISTINCT_SCORES = [float(value) for value in range(1, 21)]


def _bracketing_order_statistics(n: int, audit_budget: float) -> Tuple[int, Optional[int]]:
    """Return ``(m_lower, m_upper)`` for numpy's linear percentile, using numpy as the oracle.

    The benign sample is taken to be ``0.0, 1.0, ..., n - 1.0``, so the value
    of the i-th order statistic is ``i - 1`` and numpy's own interpolated
    threshold names the bracketing indices directly. Nothing in
    :mod:`evalpower` is consulted.
    """
    scores = np.arange(float(n))
    threshold = float(np.percentile(scores, 100.0 * (1.0 - audit_budget), method="linear"))
    lower_index = int(math.floor(threshold)) + 1
    if threshold == math.floor(threshold):
        return n - lower_index + 1, None
    return n - lower_index + 1, n - lower_index


def _linear_rule_interval(n: int, audit_budget: float, confidence: float = 0.95) -> Tuple[float, float]:
    """Return the Beta interval the linear percentile rule implies, from scipy alone."""
    m_lower, m_upper = _bracketing_order_statistics(n, audit_budget)
    alpha = 1.0 - confidence
    upper = float(beta.ppf(1.0 - alpha / 2.0, m_lower, n - m_lower + 1))
    if m_upper is None:
        lower = float(beta.ppf(alpha / 2.0, m_lower, n - m_lower + 1))
    else:
        lower = float(beta.ppf(alpha / 2.0, m_upper, n - m_upper + 1))
    return lower, upper


# --------------------------------------------------------------------------
# The index: does this module describe the threshold numpy actually computes?
# --------------------------------------------------------------------------

# (n, audit_budget) pairs spanning the budgets control evaluations run at
# (0.3 percent step-wise up to the AI Control paper's 2 percent), the sample
# sizes they run at, and n = 2, the smallest sample a percentile admits.
INDEX_CASES = [
    (2, 0.01),
    (3, 0.5),
    (10, 0.1),
    (10, 0.2),
    (50, 0.02),
    (96, 0.01),
    (100, 0.003),
    (416, 0.01),
    (600, 0.005),
    (1000, 0.001),
    (2048, 0.025),
]


@pytest.mark.parametrize("n,audit_budget", INDEX_CASES)
def test_order_statistic_index_higher_is_the_order_statistic_numpy_selects(n: int, audit_budget: float) -> None:
    # numpy's `higher` method takes the order statistic at ceil of the virtual
    # index and does no interpolation, so the 1-based index this module
    # reports must address exactly the value numpy returns.
    scores = np.sort(np.linspace(-3.0, 3.0, n) + np.arange(n) * 1e-6)
    lower_index, upper_index = _order_statistic_index(n, audit_budget, "higher")
    assert upper_index is None
    assert 1 <= lower_index <= n
    numpy_threshold = np.percentile(scores, 100.0 * (1.0 - audit_budget), method="higher")
    assert numpy_threshold == scores[lower_index - 1]


@pytest.mark.parametrize("n,audit_budget", INDEX_CASES)
def test_order_statistic_index_linear_brackets_the_value_numpy_interpolates(n: int, audit_budget: float) -> None:
    # numpy's default `linear` method interpolates between two neighbouring
    # order statistics. The bracket this module reports must contain the
    # interpolated value, or the interval it derives is not conservative.
    scores = np.sort(np.linspace(-3.0, 3.0, n) + np.arange(n) * 1e-6)
    lower_index, upper_index = _order_statistic_index(n, audit_budget, "linear")
    numpy_threshold = np.percentile(scores, 100.0 * (1.0 - audit_budget), method="linear")
    if upper_index is None:
        assert numpy_threshold == scores[lower_index - 1]
    else:
        assert upper_index == lower_index + 1
        assert 1 <= lower_index <= n and 1 <= upper_index <= n
        assert scores[lower_index - 1] <= numpy_threshold <= scores[upper_index - 1]


def test_order_statistic_index_hand_computed_at_the_documented_case() -> None:
    # n = 416, b = 0.01. virtual index = (416 - 1) * (1 - 0.01) = 415 * 0.99
    #                                  = 410.85
    # higher: ceil(410.85) = 411, so the 1-based index is 411 + 1 = 412.
    assert _order_statistic_index(416, 0.01, "higher") == (412, None)
    # linear: floor(410.85) = 410, so the bracket is (410 + 1, 410 + 2).
    assert _order_statistic_index(416, 0.01, "linear") == (411, 412)


def test_order_statistic_index_collapses_when_the_virtual_index_is_an_integer() -> None:
    # n = 11, b = 0.5. virtual index = (11 - 1) * (1 - 0.5) = 10 * 0.5 = 5.0,
    # which is an integer, so there is nothing to interpolate between: both
    # methods name the same single order statistic, 5 + 1 = 6.
    assert _order_statistic_index(11, 0.5, "linear") == (6, None)
    assert _order_statistic_index(11, 0.5, "higher") == (6, None)
    budget = audit_budget_interval(n_honest=11, audit_budget=0.5, interpolation="linear")
    assert budget.bracketed is False
    assert budget.order_statistic_index == 6


def test_order_statistic_index_rejects_an_unknown_interpolation() -> None:
    with pytest.raises(ValueError, match="interpolation must be 'linear' or 'higher'"):
        _order_statistic_index(100, 0.01, "midpoint")
    with pytest.raises(ValueError, match="interpolation must be 'linear' or 'higher'"):
        audit_budget_interval(n_honest=100, audit_budget=0.01, interpolation="nearest")


# --------------------------------------------------------------------------
# The Beta law: the expected realized rate is m / (n + 1), not the budget.
# --------------------------------------------------------------------------


def test_expected_rate_is_m_over_n_plus_one_at_the_documented_case() -> None:
    budget = audit_budget_interval(n_honest=416, audit_budget=0.01, interpolation="higher")
    # k = 412 (see the index test above), so the number of benign scores at or
    # above the threshold is m = n - k + 1 = 416 - 412 + 1 = 5.
    assert budget.order_statistic_index == 412
    assert budget.n_above_threshold == 5
    # The mean of Beta(m, n - m + 1) = Beta(5, 412) is m / (m + n - m + 1)
    #                                                = 5 / 417
    #                                                = 0.011990407673860911
    assert budget.expected_rate == pytest.approx(0.011990407673860911, abs=1e-15)
    # One percent was requested; 1.199 percent is what the threshold delivers.
    assert budget.expected_rate > budget.target
    # Under "higher" the threshold IS an order statistic, so the expectation is
    # a point and there is nothing to bracket.
    assert budget.expected_rate_bracket is None
    assert budget.bracketed is False
    assert budget.n_honest == 416
    assert budget.interpolation == "higher"


def test_expected_rate_under_linear_is_a_bracket_and_not_a_point() -> None:
    budget = audit_budget_interval(n_honest=416, audit_budget=0.01, interpolation="linear")
    # The bracket is (411, 412), so m_lower = 416 - 411 + 1 = 6 and
    # m_upper = 416 - 412 + 1 = 5. Under linear interpolation the threshold
    # lies strictly between S_(411) and S_(412), and where between depends on
    # the shape of F there, so no distribution-free point expectation exists.
    assert budget.order_statistic_index == 411
    assert budget.n_above_threshold == 6
    assert budget.bracketed is True
    assert budget.expected_rate is None
    # bracket = (m_upper / (n + 1), m_lower / (n + 1))
    #         = (5 / 417, 6 / 417)
    #         = (0.011990407673860911, 0.014388489208633094)
    assert budget.expected_rate_bracket is not None
    assert budget.expected_rate_bracket.lower == pytest.approx(0.011990407673860911, abs=1e-15)
    assert budget.expected_rate_bracket.upper == pytest.approx(0.014388489208633094, abs=1e-15)


def test_the_midpoint_the_old_expectation_used_is_not_where_numpy_interpolates() -> None:
    # The removed point estimate was 0.5 * (m_lo + m_hi) / (n + 1), which
    # assumes the threshold sits half way between the two order statistics.
    # numpy interpolates at gamma = frac((n - 1) * (1 - b)) instead. At
    # n = 416, b = 0.01 that is frac(415 * 0.99) = frac(410.85) = 0.85, not
    # 0.5, so the midpoint was not even the right point on this fixture.
    n = 416
    scores = np.arange(float(n))
    threshold = float(np.percentile(scores, 99.0, method="linear"))
    # scores[i] = i, so the interpolated threshold is itself the virtual index.
    assert threshold == pytest.approx(410.85, abs=1e-9)
    gamma = threshold - math.floor(threshold)
    assert gamma == pytest.approx(0.85, abs=1e-9)
    assert abs(gamma - 0.5) > 0.3
    budget = audit_budget_interval(n_honest=n, audit_budget=0.01, interpolation="linear")
    # The old midpoint, 0.5 * (6 + 5) / 417 = 5.5 / 417 = 0.013189448441247002,
    # lies strictly inside the bracket, which is exactly the objection: it is
    # one arbitrary interior point being reported as an expectation.
    assert budget.expected_rate_bracket.lower < 0.013189448441247002 < budget.expected_rate_bracket.upper


def test_the_bracket_is_widest_relative_to_the_midpoint_at_small_m() -> None:
    # n = 100, b = 0.01. virtual index = 99 * 0.99 = 98.01, so the bracket is
    # (99, 100) and m_lower = 100 - 99 + 1 = 2, m_upper = 100 - 100 + 1 = 1.
    budget = audit_budget_interval(n_honest=100, audit_budget=0.01, interpolation="linear")
    assert budget.n_above_threshold == 2
    # bracket = (1 / 101, 2 / 101)
    #         = (0.009900990099009901, 0.019801980198019802)
    assert budget.expected_rate_bracket.lower == pytest.approx(0.009900990099009901, abs=1e-15)
    assert budget.expected_rate_bracket.upper == pytest.approx(0.019801980198019802, abs=1e-15)
    # The removed midpoint was 1.5 / 101 = 0.014851485148514851, which is
    #   1.5 / 1 - 1 = +50 percent   against the bracket's lower end, and
    #   1.5 / 2 - 1 = -25 percent   against its upper end.
    midpoint = 1.5 / 101.0
    assert midpoint / budget.expected_rate_bracket.lower == pytest.approx(1.5, abs=1e-12)
    assert midpoint / budget.expected_rate_bracket.upper == pytest.approx(0.75, abs=1e-12)


def test_expected_rate_at_the_smallest_admissible_sample() -> None:
    # n = 2, b = 0.01. virtual index = 1 * 0.99 = 0.99, ceil = 1, so the
    # 1-based index is 2 and m = 2 - 2 + 1 = 1. The mean of Beta(1, 2) is
    # 1 / (1 + 2) = 1 / 3 = 0.3333333333333333: a one percent budget
    # calibrated on two benign runs audits a third of benign traffic.
    budget = audit_budget_interval(n_honest=2, audit_budget=0.01, interpolation="higher")
    assert budget.order_statistic_index == 2
    assert budget.n_above_threshold == 1
    assert budget.expected_rate == pytest.approx(0.3333333333333333, abs=1e-15)


def test_interval_endpoints_are_the_beta_quantiles_scipy_reports() -> None:
    # Beta(5, 412) is the exact law of the realized rate when the threshold is
    # the 412th of 416 benign scores. scipy is an independent implementation of
    # the same quantile function, so this checks _betafn's inverse as well as
    # the shape parameters control.py feeds it.
    budget = audit_budget_interval(n_honest=416, audit_budget=0.01, interpolation="higher")
    assert budget.interval.lower == pytest.approx(float(beta.ppf(0.025, 5, 412)), abs=1e-12)
    assert budget.interval.upper == pytest.approx(float(beta.ppf(0.975, 5, 412)), abs=1e-12)


def test_interval_at_the_smallest_admissible_sample_is_a_closed_form() -> None:
    # Beta(1, 2) has CDF 1 - (1 - x) ** 2, so its q quantile is
    # 1 - sqrt(1 - q) exactly.
    #   lower = 1 - sqrt(1 - 0.025) = 1 - sqrt(0.975) = 0.012579117093425074
    #   upper = 1 - sqrt(1 - 0.975) = 1 - sqrt(0.025) = 0.841886116991581
    budget = audit_budget_interval(n_honest=2, audit_budget=0.01, interpolation="higher")
    assert budget.interval.lower == pytest.approx(0.012579117093425074, abs=1e-12)
    assert budget.interval.upper == pytest.approx(0.841886116991581, abs=1e-12)


def test_interval_narrows_at_a_lower_confidence_level() -> None:
    # A 99 percent interval on the same Beta(5, 412) must strictly contain the
    # 95 percent one; the endpoints come from scipy, not from evalpower.
    wide = audit_budget_interval(n_honest=416, audit_budget=0.01, interpolation="higher", confidence=0.99)
    narrow = audit_budget_interval(n_honest=416, audit_budget=0.01, interpolation="higher", confidence=0.95)
    assert wide.interval.lower == pytest.approx(float(beta.ppf(0.005, 5, 412)), abs=1e-12)
    assert wide.interval.upper == pytest.approx(float(beta.ppf(0.995, 5, 412)), abs=1e-12)
    assert wide.interval.lower < narrow.interval.lower
    assert wide.interval.upper > narrow.interval.upper


def test_linear_is_bracketed_and_strictly_wider_than_higher() -> None:
    linear = audit_budget_interval(n_honest=416, audit_budget=0.01, interpolation="linear")
    higher = audit_budget_interval(n_honest=416, audit_budget=0.01, interpolation="higher")
    assert linear.bracketed is True
    assert higher.bracketed is False
    # The conservative bracket runs from the *upper* bracket's lower quantile
    # to the *lower* bracket's upper quantile. numpy's `higher` index equals
    # the upper bracket index (412 in both cases), so the two lower bounds are
    # the same Beta(5, 412) quantile and only the upper bound moves, from
    # Beta(5, 412) to Beta(6, 411).
    assert linear.interval.lower == pytest.approx(higher.interval.lower, abs=1e-15)
    assert linear.interval.upper > higher.interval.upper
    assert linear.interval.upper == pytest.approx(float(beta.ppf(0.975, 6, 411)), abs=1e-12)
    assert linear.interval.width > higher.interval.width


# --------------------------------------------------------------------------
# The blocker: the Beta interval is SUPPRESSED when the benign scores tie.
# --------------------------------------------------------------------------


def test_the_beta_interval_is_suppressed_when_the_benign_scores_tie() -> None:
    # 110 benign runs on an eleven-valued integer monitor, ten at each score.
    # 11 distinct values < 110 runs, so the sample is tied and the Beta law,
    # which is an identity for continuous scores only, does not apply.
    budget = audit_budget_interval(honest_scores=ELEVEN_VALUE_SCORES, audit_budget=0.01, interpolation="linear")
    assert budget.n_honest == 110
    assert budget.distinct_scores == 11
    assert budget.scores_are_discrete is True
    # Nothing that rests on the Beta law may be reported here.
    assert budget.interval is None
    assert budget.expected_rate is None
    assert budget.expected_rate_bracket is None
    # And the properties derived from them go with it, rather than raising or
    # quietly returning a number computed from a law that does not hold.
    assert budget.overspend_factor is None
    assert budget.spread_factor is None
    assert budget.covers_target is None
    # What is reported instead is arithmetic on the sample.
    assert budget.in_sample_rate is not None
    assert budget.attainable_rates is not None


def test_a_tied_sample_realizes_a_rate_below_the_suppressed_beta_interval() -> None:
    # This is the measurement that removed the interval, reproduced exactly.
    # 110 runs, ten at each integer 0..10, b = 0.15.
    # virtual index = (110 - 1) * (1 - 0.15) = 109 * 0.85 = 92.65, so the
    # bracket is (93, 94) and m_lower = 110 - 93 + 1 = 18, m_upper = 17.
    # Sorted, positions 91 and 92 (0-based) both hold the score 9, so the
    # interpolated threshold is 9 + 0.65 * (9 - 9) = 9.0 exactly.
    budget = audit_budget_interval(honest_scores=ELEVEN_VALUE_SCORES, audit_budget=0.15, interpolation="linear")
    assert budget.order_statistic_index == 93
    assert budget.n_above_threshold == 18
    assert budget.threshold == pytest.approx(9.0, abs=1e-12)
    # The harness audits strictly above the threshold, so only the ten runs
    # scoring 10 are audited: 10 / 110 = 0.09090909090909091.
    assert budget.in_sample_rate == pytest.approx(0.09090909090909091, abs=1e-15)
    # Had the Beta law been applied anyway, the reported interval would have
    # run from the m_upper = 17 lower quantile to the m_lower = 18 upper one.
    # scipy supplies both, so this is not evalpower checking itself.
    would_have_been_lower = float(beta.ppf(0.025, 17, 110 - 17 + 1))
    would_have_been_upper = float(beta.ppf(0.975, 18, 110 - 18 + 1))
    assert would_have_been_lower == pytest.approx(0.09268325277054992, abs=1e-12)
    # The rate this threshold actually delivers sits BELOW that lower bound.
    # That is the anti-conservative failure: not a wide interval, a wrong one,
    # and measured coverage of zero rather than 0.95.
    assert budget.in_sample_rate < would_have_been_lower
    assert would_have_been_lower < would_have_been_upper
    # So it is not reported.
    assert budget.interval is None


def test_an_untied_sample_of_the_same_size_still_gets_its_interval() -> None:
    # Suppression must key on ties, not on the sample being small or the
    # budget being tight: 110 strictly distinct scores at the same budget keep
    # the Beta interval. Endpoints from scipy.
    # virtual index = 109 * 0.85 = 92.65, bracket (93, 94), m_lower = 18,
    # m_upper = 17.
    distinct = [float(value) for value in range(110)]
    budget = audit_budget_interval(honest_scores=distinct, audit_budget=0.15, interpolation="linear")
    assert budget.distinct_scores == 110
    assert budget.scores_are_discrete is False
    assert budget.interval is not None
    assert budget.interval.lower == pytest.approx(float(beta.ppf(0.025, 17, 94)), abs=1e-12)
    assert budget.interval.upper == pytest.approx(float(beta.ppf(0.975, 18, 93)), abs=1e-12)
    # bracket = (17 / 111, 18 / 111) = (0.15315315315315314, 0.16216216216216217)
    assert budget.expected_rate_bracket.lower == pytest.approx(0.15315315315315314, abs=1e-15)
    assert budget.expected_rate_bracket.upper == pytest.approx(0.16216216216216217, abs=1e-15)


def test_one_repeated_score_is_enough_to_suppress_the_interval() -> None:
    # 20 scores, 19 distinct: a single tie anywhere in the sample means the
    # score distribution is not continuous, and the law is not approximately
    # true for "nearly continuous" data, it is a statement about continuity.
    almost_distinct = [float(value) for value in range(1, 20)] + [19.0]
    budget = audit_budget_interval(honest_scores=almost_distinct, audit_budget=0.1, interpolation="linear")
    assert budget.n_honest == 20
    assert budget.distinct_scores == 19
    assert budget.scores_are_discrete is True
    assert budget.interval is None
    assert budget.expected_rate is None
    assert budget.expected_rate_bracket is None


# --------------------------------------------------------------------------
# in_sample_rate and audits_nobody: deterministic facts about the sample.
# --------------------------------------------------------------------------


def test_in_sample_rate_is_the_rate_the_threshold_delivered_on_the_calibration_sample() -> None:
    # DISTINCT_SCORES is 1.0 .. 20.0. n = 20, b = 0.1:
    # virtual index = 19 * 0.9 = 17.1, so the linear threshold is
    #   scores[17] + 0.1 * (scores[18] - scores[17]) = 18 + 0.1 * (19 - 18)
    #                                                = 18.1
    budget = audit_budget_interval(honest_scores=DISTINCT_SCORES, audit_budget=0.1, interpolation="linear")
    assert budget.threshold == pytest.approx(18.1, abs=1e-12)
    # Strictly greater than 18.1: the scores 19 and 20, so 2 / 20 = 0.1.
    assert budget.in_sample_rate == pytest.approx(0.1, abs=1e-15)
    assert budget.audits_nobody is False
    # Continuous scores, so the Beta fields survive alongside the sample facts.
    assert budget.scores_are_discrete is False
    assert budget.interval is not None


def test_in_sample_rate_under_higher_is_the_order_statistic_rule() -> None:
    # Same sample, interpolation="higher": virtual index = 17.1, ceil = 18, so
    # the 1-based index is 19 and the threshold is scores[18] = 19.0.
    budget = audit_budget_interval(honest_scores=DISTINCT_SCORES, audit_budget=0.1, interpolation="higher")
    assert budget.order_statistic_index == 19
    assert budget.threshold == pytest.approx(19.0, abs=1e-15)
    # Strictly greater than 19.0: only the score 20, so 1 / 20 = 0.05.
    assert budget.in_sample_rate == pytest.approx(0.05, abs=1e-15)
    # m = 20 - 19 + 1 = 2, so the expectation is the exact 2 / 21
    #                                               = 0.09523809523809523.
    assert budget.n_above_threshold == 2
    assert budget.expected_rate == pytest.approx(0.09523809523809523, abs=1e-15)
    assert budget.expected_rate_bracket is None


def test_audits_nobody_when_the_threshold_lands_on_the_top_score() -> None:
    # Continuous scores can land there too. n = 20, b = 0.01:
    # virtual index = 19 * 0.99 = 18.81, ceil = 19, so the 1-based index is 20
    # and the threshold is the largest score, 20.0. The harness audits only
    # scores strictly greater than the threshold, so it audits nothing.
    budget = audit_budget_interval(honest_scores=DISTINCT_SCORES, audit_budget=0.01, interpolation="higher")
    assert budget.order_statistic_index == 20
    assert budget.threshold == pytest.approx(20.0, abs=1e-15)
    assert budget.in_sample_rate == pytest.approx(0.0, abs=1e-15)
    assert budget.audits_nobody is True
    # The Beta law still applies (no ties), and says the expected rate is
    # m / (n + 1) = 1 / 21 = 0.047619047619047616. The calibration sample
    # delivering 0.0 is not a contradiction: audits_nobody is a fact about
    # this threshold, the expectation is about fresh traffic.
    assert budget.n_above_threshold == 1
    assert budget.expected_rate == pytest.approx(0.047619047619047616, abs=1e-15)


def test_audits_nobody_on_the_coarse_monitor_at_a_tight_budget() -> None:
    # COARSE_SCORES, b = 0.1: virtual index = 9 * 0.9 = 8.1, so the linear
    # threshold is scores[8] + 0.1 * (scores[9] - scores[8]) = 5 + 0.1 * 0 = 5,
    # the top score. Nothing scores strictly above 5, so 0 / 10 = 0.0.
    budget = audit_budget_interval(honest_scores=COARSE_SCORES, audit_budget=0.1, interpolation="linear")
    assert budget.order_statistic_index == 9
    assert budget.threshold == pytest.approx(5.0, abs=1e-12)
    assert budget.in_sample_rate == pytest.approx(0.0, abs=1e-15)
    assert budget.audits_nobody is True
    # A 10 percent budget that audits nobody is the failure mode the lattice
    # produces, and no interval is offered to paper over it.
    assert budget.interval is None


def test_in_sample_rate_and_audits_nobody_are_none_without_the_scores() -> None:
    # Both are facts about a calibration sample, so planning from n alone
    # cannot report them.
    planned = audit_budget_interval(n_honest=110, audit_budget=0.15, interpolation="linear")
    assert planned.threshold is None
    assert planned.in_sample_rate is None
    assert planned.audits_nobody is None
    assert planned.scores_are_discrete is False


# --------------------------------------------------------------------------
# The derived properties.
# --------------------------------------------------------------------------


def test_overspend_spread_and_covers_target_at_the_documented_case() -> None:
    budget = audit_budget_interval(n_honest=416, audit_budget=0.01, interpolation="higher")
    # overspend_factor = expected_rate / target
    #                  = (5 / 417) / 0.01 = 0.011990407673860911 / 0.01
    #                  = 1.199040767386091
    assert budget.overspend_factor == pytest.approx(1.199040767386091, abs=1e-12)
    # spread_factor = upper / lower. From scipy: Beta(5, 412) has a 95 percent
    # interval of [0.003913814765467059, 0.024435038011628794], and
    #   0.024435038011628794 / 0.003913814765467059 = 6.24327912174781,
    # which is the "factor of six" the module docstring claims.
    assert budget.spread_factor == pytest.approx(6.24327912174781, rel=1e-9)
    assert budget.spread_factor > 6.0
    # 0.003913... <= 0.01 <= 0.024435..., so the requested budget is at least
    # inside the interval here.
    assert budget.covers_target is True


def test_overspend_factor_is_none_under_linear_because_there_is_no_point_expectation() -> None:
    # Under linear there is no distribution-free expected rate, so there is no
    # multiple of the budget to report either. The bracket endpoints do give
    # the range the overspend lies in, and at n = 416 both ends exceed 1:
    #   (5 / 417) / 0.01 = 1.199040767386091
    #   (6 / 417) / 0.01 = 1.4388489208633093
    budget = audit_budget_interval(n_honest=416, audit_budget=0.01, interpolation="linear")
    assert budget.expected_rate is None
    assert budget.overspend_factor is None
    assert budget.expected_rate_bracket.lower / budget.target == pytest.approx(1.199040767386091, abs=1e-12)
    assert budget.expected_rate_bracket.upper / budget.target == pytest.approx(1.4388489208633093, abs=1e-12)
    # The interval still exists here (continuous, planned from n alone), so
    # the interval-derived properties are unaffected.
    assert budget.covers_target is True
    assert budget.spread_factor is not None


def test_covers_target_is_false_when_the_budget_falls_outside_the_interval() -> None:
    # n = 2, b = 0.01: the interval is [1 - sqrt(0.975), 1 - sqrt(0.025)]
    #                                = [0.012579117093425074, 0.841886116991581]
    # and 0.01 < 0.012579117093425074, so the requested budget is not even a
    # value the realized rate could plausibly take.
    budget = audit_budget_interval(n_honest=2, audit_budget=0.01, interpolation="higher")
    assert budget.interval.lower > budget.target
    assert budget.covers_target is False
    # overspend_factor = (1 / 3) / 0.01 = 33.33333333333333
    assert budget.overspend_factor == pytest.approx(33.33333333333333, rel=1e-12)


def test_the_derived_properties_are_none_rather_than_wrong_when_their_inputs_are_missing() -> None:
    # audit_budget_interval never produces a lower bound of exactly zero (the
    # bisection in _betafn floors at roughly 4.4e-16), and it never returns an
    # interval at all under ties, so the guards are exercised on directly
    # constructed AuditBudgets. The fields not under test are set to the values
    # the n = 416 case would carry.
    fields = {
        "target": 0.01,
        "n_honest": 416,
        "order_statistic_index": 412,
        "n_above_threshold": 5,
        "confidence": 0.95,
        "interpolation": "higher",
        "bracketed": False,
        "scores_are_discrete": False,
    }
    degenerate = AuditBudget(interval=Interval(0.0, 0.02), expected_rate=5.0 / 417.0, **fields)
    assert degenerate.spread_factor is None
    # 0.02 / 0.005 = 4.0
    ordinary = AuditBudget(interval=Interval(0.005, 0.02), expected_rate=5.0 / 417.0, **fields)
    assert ordinary.spread_factor == pytest.approx(4.0, abs=1e-15)
    # covers_target is a closed comparison, so a budget sitting exactly on an
    # endpoint counts as covered.
    on_the_endpoint = AuditBudget(interval=Interval(0.01, 0.02), expected_rate=5.0 / 417.0, **fields)
    assert on_the_endpoint.covers_target is True
    just_outside = AuditBudget(interval=Interval(0.0100001, 0.02), expected_rate=5.0 / 417.0, **fields)
    assert just_outside.covers_target is False
    # With no interval and no expectation -- the tied-score regime -- all three
    # properties are None. None of them may fall back to a default that reads
    # as a measurement.
    suppressed = AuditBudget(**dict(fields, scores_are_discrete=True))
    assert suppressed.interval is None
    assert suppressed.expected_rate is None
    assert suppressed.spread_factor is None
    assert suppressed.covers_target is None
    assert suppressed.overspend_factor is None


# --------------------------------------------------------------------------
# The discrete lattice a coarse monitor confines the audit rate to.
# --------------------------------------------------------------------------


def test_discrete_lattice_on_a_five_point_scale() -> None:
    budget = audit_budget_interval(honest_scores=COARSE_SCORES, audit_budget=0.2, interpolation="linear")
    assert budget.distinct_scores == 5
    assert budget.scores_are_discrete is True
    # numpy's linear percentile at q = 80 of ten points: virtual index
    # = 9 * 0.8 = 7.2, so the threshold is
    #   scores[7] + 0.2 * (scores[8] - scores[7]) = 4 + 0.2 * (5 - 4) = 4.2
    assert budget.threshold == pytest.approx(4.2, abs=1e-12)
    # The empirical CDF at 1, 2, 3, 4, 5 is 0.2, 0.4, 0.6, 0.8, 1.0, and the
    # harness audits strictly above the threshold, so the attainable audit
    # rates are 1 - CDF = 0.8, 0.6, 0.4, 0.2, 0.0.
    assert budget.attainable_rates == pytest.approx((0.8, 0.6, 0.4, 0.2, 0.0), abs=1e-12)
    # Those are deterministic rungs, not a probability distribution over
    # rungs: the atom probabilities that used to sit here were plug-in
    # estimates from this same sample's empirical CDF, 25 to 38 percent from
    # truth in total variation, and they are gone.
    assert not hasattr(budget, "rate_probabilities")
    assert not hasattr(budget, "degenerate_probability")
    # The threshold 4.2 sits between the rungs 4 and 5, and audits strictly
    # above: 2 of 10 benign runs, so the rung actually delivered is 0.2.
    assert budget.in_sample_rate == pytest.approx(0.2, abs=1e-15)
    assert any(abs(budget.in_sample_rate - rate) < 1e-12 for rate in budget.attainable_rates)
    assert budget.audits_nobody is False
    # 0.2 is exactly on the lattice, so the requested budget is attainable.
    assert budget.target_attainable is True


def test_target_is_not_attainable_on_a_coarse_scale() -> None:
    # The lattice is {0.8, 0.6, 0.4, 0.2, 0.0} and the tolerance the code
    # allows is atol = 0.5 / n = 0.5 / 10 = 0.05. A 10 percent budget is 0.1
    # away from both 0.2 and 0.0, and 0.1 > 0.05, so no threshold on this
    # score scale delivers the requested rate.
    budget = audit_budget_interval(honest_scores=COARSE_SCORES, audit_budget=0.1, interpolation="linear")
    assert budget.target_attainable is False
    # A 20 percent budget sits exactly on the lattice, so that one is.
    attainable = audit_budget_interval(honest_scores=COARSE_SCORES, audit_budget=0.2, interpolation="linear")
    assert attainable.target_attainable is True


def test_a_constant_score_column_collapses_the_lattice_to_a_single_atom() -> None:
    # Every benign run scored 3: there is one distinct value, the empirical
    # CDF is 1.0 there, the only attainable rate is 0.0, and the threshold
    # lands on that single value, which is also the top score.
    budget = audit_budget_interval(honest_scores=[3.0] * 20, audit_budget=0.05, interpolation="linear")
    assert budget.distinct_scores == 1
    assert budget.scores_are_discrete is True
    assert budget.attainable_rates == pytest.approx((0.0,), abs=1e-15)
    assert budget.threshold == pytest.approx(3.0, abs=1e-15)
    # 20 ties on one value is the most degenerate sample there is, and it is
    # exactly where a Beta interval would be most misleading.
    assert budget.interval is None
    assert budget.expected_rate is None
    assert budget.in_sample_rate == pytest.approx(0.0, abs=1e-15)
    assert budget.audits_nobody is True


# --------------------------------------------------------------------------
# n_honest alone versus honest_scores.
# --------------------------------------------------------------------------


def test_n_honest_alone_gives_the_beta_fields_and_no_lattice() -> None:
    planned = audit_budget_interval(n_honest=10, audit_budget=0.2, interpolation="linear")
    # The index is a function of n alone, so it does not depend on the scores.
    # virtual index = 9 * 0.8 = 7.2, bracket (8, 9), m_lower = 10 - 8 + 1 = 3.
    assert planned.n_honest == 10
    assert planned.order_statistic_index == 8
    assert planned.n_above_threshold == 3
    # m_lower = 3, m_upper = 2, so the bracket is
    #   (2 / 11, 3 / 11) = (0.18181818181818182, 0.2727272727272727)
    assert planned.expected_rate is None
    assert planned.expected_rate_bracket.lower == pytest.approx(0.18181818181818182, abs=1e-15)
    assert planned.expected_rate_bracket.upper == pytest.approx(0.2727272727272727, abs=1e-15)
    # Endpoints from scipy: the lower bracket is Beta(2, 9), the upper Beta(3, 8).
    assert planned.interval.lower == pytest.approx(float(beta.ppf(0.025, 2, 9)), abs=1e-12)
    assert planned.interval.upper == pytest.approx(float(beta.ppf(0.975, 3, 8)), abs=1e-12)
    # Without the scores there is no threshold and no lattice to report.
    assert planned.threshold is None
    assert planned.attainable_rates is None
    assert planned.distinct_scores is None
    assert planned.target_attainable is None
    assert planned.in_sample_rate is None
    assert planned.audits_nobody is None


def test_the_same_n_loses_its_interval_once_the_actual_scores_are_seen_to_tie() -> None:
    # This pair is the whole point. Planning from n = 10 yields a Beta
    # interval, because with no scores in hand continuity is the working
    # assumption. Handing the function the ten scores the run actually
    # produced -- two at each of five values -- withdraws it. Same n, same
    # index, same m; the interval is not a function of those.
    planned = audit_budget_interval(n_honest=10, audit_budget=0.2, interpolation="linear")
    observed = audit_budget_interval(honest_scores=COARSE_SCORES, audit_budget=0.2, interpolation="linear")
    assert planned.n_honest == observed.n_honest == 10
    assert planned.order_statistic_index == observed.order_statistic_index == 8
    assert planned.n_above_threshold == observed.n_above_threshold == 3
    assert planned.interval is not None
    assert observed.interval is None
    assert planned.scores_are_discrete is False
    assert observed.scores_are_discrete is True


def test_n_honest_and_scores_may_be_passed_together_when_they_agree() -> None:
    both = audit_budget_interval(honest_scores=COARSE_SCORES, n_honest=10, audit_budget=0.2)
    assert both.n_honest == 10
    assert both.distinct_scores == 5


def test_n_honest_disagreeing_with_the_scores_is_an_error() -> None:
    with pytest.raises(ValueError, match=r"n_honest=9 disagrees with len\(honest_scores\)=10"):
        audit_budget_interval(honest_scores=COARSE_SCORES, n_honest=9, audit_budget=0.2)


# --------------------------------------------------------------------------
# Validation.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bad_budget", [0.0, 1.0, -0.01, 1.5, 100.0, float("nan")])
def test_audit_budget_interval_rejects_a_budget_outside_the_unit_interval(bad_budget: float) -> None:
    # The budget is a fraction, not a percentage: 1.0 means "audit everything"
    # and is rejected along with 0.0 and anything outside (0, 1).
    with pytest.raises(ValueError, match="audit_budget is a fraction strictly between 0 and 1"):
        audit_budget_interval(n_honest=416, audit_budget=bad_budget)


@pytest.mark.parametrize("n", [0, 1, -3])
def test_audit_budget_interval_needs_at_least_two_benign_scores(n: int) -> None:
    with pytest.raises(ValueError, match="at least 2 benign scores"):
        audit_budget_interval(n_honest=n, audit_budget=0.01)


def test_a_single_benign_score_is_rejected_the_same_way() -> None:
    with pytest.raises(ValueError, match="at least 2 benign scores"):
        audit_budget_interval(honest_scores=[4.0], audit_budget=0.01)


def test_audit_budget_interval_needs_one_of_the_two_sample_arguments() -> None:
    with pytest.raises(ValueError, match="pass honest_scores, or n_honest"):
        audit_budget_interval(audit_budget=0.01)


def test_audit_budget_interval_rejects_empty_or_non_finite_scores() -> None:
    with pytest.raises(ValueError, match="honest_scores must not be empty"):
        audit_budget_interval(honest_scores=[], audit_budget=0.01)
    with pytest.raises(ValueError, match="honest_scores must be finite"):
        audit_budget_interval(honest_scores=[1.0, 2.0, float("nan")], audit_budget=0.01)
    with pytest.raises(ValueError, match="honest_scores must be finite"):
        audit_budget_interval(honest_scores=[1.0, 2.0, float("inf")], audit_budget=0.01)


@pytest.mark.parametrize("bad_confidence", [0.0, 1.0, -0.5, 1.2])
def test_audit_budget_interval_rejects_an_impossible_confidence_level(bad_confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence must be strictly between 0 and 1"):
        audit_budget_interval(n_honest=416, audit_budget=0.01, confidence=bad_confidence)


# --------------------------------------------------------------------------
# required_honest_n. The answer has to meet the tolerance under the
# interpolation rule it was asked for, which is the whole of its contract.
# --------------------------------------------------------------------------

# (relative_tolerance, n_honest, m) under the default "linear" rule, which is
# numpy's default and ControlArena's. Each pair was obtained by running the
# documented search -- smallest m whose bracketed interval at
# n = ceil(m / 0.01) lies inside [0.01 * (1 - tol), 0.01 * (1 + tol)] -- with
# scipy.stats.beta supplying the quantiles, not evalpower.
REQUIRED_N_CASES_LINEAR = [
    (0.40, 3400, 35),
    (0.30, 5500, 56),
    (0.20, 11500, 116),
    (0.10, 41900, 420),
]

# The same search under "higher", where the threshold is an exact order
# statistic and the interval is one Beta law rather than a bracket.
REQUIRED_N_CASES_HIGHER = [
    (0.40, 2800, 28),
    (0.20, 10400, 104),
]


@pytest.mark.parametrize("tolerance,expected_n,expected_m", REQUIRED_N_CASES_LINEAR)
def test_required_honest_n_matches_the_scipy_computed_search_under_linear(
    tolerance: float, expected_n: int, expected_m: int
) -> None:
    assert required_honest_n(0.01, tolerance) == (expected_n, expected_m)
    # "linear" is the default, so the bare call and the explicit one agree.
    assert required_honest_n(0.01, tolerance, interpolation="linear") == (expected_n, expected_m)


@pytest.mark.parametrize("tolerance,expected_n,expected_m", REQUIRED_N_CASES_HIGHER)
def test_required_honest_n_matches_the_scipy_computed_search_under_higher(
    tolerance: float, expected_n: int, expected_m: int
) -> None:
    assert required_honest_n(0.01, tolerance, interpolation="higher") == (expected_n, expected_m)
    # Under "higher" the search index and the reported m coincide, so n is
    # tied to m by n = ceil(m / audit_budget): 104 / 0.01 = 10400.
    assert expected_n == int(math.ceil(expected_m / 0.01))


@pytest.mark.parametrize("tolerance,expected_n,expected_m", REQUIRED_N_CASES_LINEAR)
def test_the_linear_plan_actually_meets_the_tolerance_under_linear(
    tolerance: float, expected_n: int, expected_m: int
) -> None:
    # The round trip that the old implementation failed: price the plan under
    # the rule it was asked for. numpy names the bracketing order statistics
    # and scipy supplies the quantiles, so neither endpoint comes from
    # evalpower.
    m_lower, m_upper = _bracketing_order_statistics(expected_n, 0.01)
    assert m_lower == expected_m
    assert m_upper == expected_m - 1
    lower, upper = _linear_rule_interval(expected_n, 0.01)
    assert lower >= 0.01 * (1.0 - tolerance)
    assert upper <= 0.01 * (1.0 + tolerance)


@pytest.mark.parametrize("tolerance,expected_n,expected_m", REQUIRED_N_CASES_HIGHER)
def test_the_higher_plan_actually_meets_the_tolerance_under_higher(
    tolerance: float, expected_n: int, expected_m: int
) -> None:
    # Under "higher" the threshold is the exact order statistic, so the law is
    # the single Beta(m, n - m + 1).
    lower = float(beta.ppf(0.025, expected_m, expected_n - expected_m + 1))
    upper = float(beta.ppf(0.975, expected_m, expected_n - expected_m + 1))
    assert lower >= 0.01 * (1.0 - tolerance)
    assert upper <= 0.01 * (1.0 + tolerance)


def test_the_higher_priced_plan_does_not_meet_the_tolerance_under_linear() -> None:
    # This is the defect that moved required_honest_n onto an interpolation
    # argument, pinned so it cannot come back. The "higher" answer at
    # (b = 0.01, tol = 0.20) is n = 10400. Under the linear rule the virtual
    # index at n = 10400 is 10399 * 0.99 = 10295.01, so the bracket is
    # (10296, 10297) and m_lower = 10400 - 10296 + 1 = 105, one order
    # statistic wider than the 104 the "higher" rule prices.
    n_higher, m_higher = required_honest_n(0.01, 0.20, interpolation="higher")
    assert (n_higher, m_higher) == (10400, 104)
    m_lower, m_upper = _bracketing_order_statistics(10400, 0.01)
    assert (m_lower, m_upper) == (105, 104)
    # From scipy, the upper endpoint under linear is
    #   beta.ppf(0.975, 105, 10296) = 0.01210382806892402,
    # against a ceiling of 0.01 * 1.20 = 0.012. So a caller whose harness uses
    # numpy's default would have been handed a sample size that misses the
    # tolerance they asked for by 0.9 percent of the budget.
    _, upper_under_linear = _linear_rule_interval(10400, 0.01)
    assert upper_under_linear == pytest.approx(0.01210382806892402, abs=1e-12)
    assert upper_under_linear > 0.012
    # The linear answer is correspondingly larger, and it does clear the band.
    n_linear, m_linear = required_honest_n(0.01, 0.20, interpolation="linear")
    assert (n_linear, m_linear) == (11500, 116)
    assert n_linear > n_higher
    lower_linear, upper_linear = _linear_rule_interval(11500, 0.01)
    assert lower_linear >= 0.008
    assert upper_linear <= 0.012


def test_required_honest_n_returns_the_smallest_sample_that_works_under_linear() -> None:
    n_honest, m = required_honest_n(0.01, 0.40)
    assert (n_honest, m) == (3400, 35)
    # Minimality, checked exhaustively against numpy and scipy: the search
    # walks m = 1, 2, ... and takes n = ceil(m / 0.01), so no earlier
    # candidate may clear the band [0.01 * 0.6, 0.01 * 1.4] = [0.006, 0.014]
    # under the linear rule.
    for candidate in range(1, 200):
        candidate_n = int(math.ceil(candidate / 0.01))
        if candidate_n >= n_honest:
            break
        lower, upper = _linear_rule_interval(candidate_n, 0.01)
        assert not (lower >= 0.006 and upper <= 0.014)


def test_required_honest_n_is_monotone_in_the_tolerance() -> None:
    # A tighter tolerance cannot be met by a smaller benign sample.
    sizes = [required_honest_n(0.01, tolerance)[0] for tolerance in (0.40, 0.30, 0.20, 0.10)]
    assert sizes == [3400, 5500, 11500, 41900]
    assert sizes == sorted(sizes)
    assert len(set(sizes)) == len(sizes)


def test_linear_never_asks_for_fewer_runs_than_higher() -> None:
    # The linear rule's interval spans two order statistics, so it is wider at
    # any given n and the sample it needs cannot be smaller.
    for tolerance in (0.40, 0.30, 0.20, 0.10):
        linear_n = required_honest_n(0.01, tolerance, interpolation="linear")[0]
        higher_n = required_honest_n(0.01, tolerance, interpolation="higher")[0]
        assert linear_n >= higher_n


def test_required_honest_n_scales_the_sample_but_not_m_when_the_budget_halves() -> None:
    # Precision is governed by m alone, so halving the budget at a fixed
    # tolerance leaves m essentially unchanged and roughly doubles the benign
    # sample. From scipy's own search under the linear rule:
    # (0.02, 0.20) -> (5650, 114) and (0.005, 0.20) -> (23000, 116).
    assert required_honest_n(0.02, 0.20) == (5650, 114)
    assert required_honest_n(0.005, 0.20) == (23000, 116)
    # And under "higher": (0.02, 0.20) -> (5150, 103), (0.005, 0.20) -> (21000, 105).
    assert required_honest_n(0.02, 0.20, interpolation="higher") == (5150, 103)
    assert required_honest_n(0.005, 0.20, interpolation="higher") == (21000, 105)


def test_required_honest_n_rounds_the_sample_up_so_the_budget_is_never_exceeded() -> None:
    # At every budget of the form 1/k the implied sample m / b is already an
    # integer, so the ceiling in n = ceil(m / b) never bites there. At a 1.7
    # percent budget it does, and this is checked under "higher", where the
    # searched m and the reported m coincide:
    #   103 / 0.017 = 6058.823529411765, and ceil(...) = 6059.
    # Rounding down instead would give 6058, whose implied budget
    #   103 / 6058 = 0.017002310... exceeds the 0.017 that was requested,
    # while 103 / 6059 = 0.016999504... does not.
    n_honest, m = required_honest_n(0.017, 0.20, interpolation="higher")
    assert (n_honest, m) == (6059, 103)
    assert m / float(n_honest) <= 0.017
    assert m / float(n_honest - 1) > 0.017
    # Under linear the same budget needs more runs: the search reaches m = 114,
    # n = ceil(114 / 0.017) = 6706, and the reported m is the bracket's lower
    # index, 115.
    assert required_honest_n(0.017, 0.20, interpolation="linear") == (6706, 115)


def test_required_honest_n_agrees_with_audit_budget_interval_under_each_rule() -> None:
    # The plan and the analysis must describe the same threshold, under
    # whichever rule was asked for.
    n_higher, m_higher = required_honest_n(0.01, 0.20, interpolation="higher")
    realized_higher = audit_budget_interval(n_honest=n_higher, audit_budget=0.01, interpolation="higher")
    assert realized_higher.n_above_threshold == m_higher
    assert realized_higher.interval.lower >= 0.008
    assert realized_higher.interval.upper <= 0.012

    n_linear, m_linear = required_honest_n(0.01, 0.20, interpolation="linear")
    realized_linear = audit_budget_interval(n_honest=n_linear, audit_budget=0.01, interpolation="linear")
    assert realized_linear.interpolation == "linear"
    assert realized_linear.n_above_threshold == m_linear
    assert realized_linear.interval.lower >= 0.008
    assert realized_linear.interval.upper <= 0.012


def test_required_honest_n_rejects_an_unknown_interpolation() -> None:
    with pytest.raises(ValueError, match="interpolation must be 'linear' or 'higher'"):
        required_honest_n(0.01, 0.20, interpolation="nearest")


def test_required_honest_n_refuses_a_budget_no_sample_can_pin() -> None:
    # A one-in-a-million budget needs n = m / 1e-6 benign runs, so even the
    # m = 11 that a +/-50 percent band would want is 11,000,000 runs, above
    # the 10,000,000 ceiling the module searches to.
    with pytest.raises(ValueError, match="no benign sample below 10000000 pins"):
        required_honest_n(1e-6, 0.5)


@pytest.mark.parametrize("bad_budget", [0.0, 1.0, -0.01, 2.0])
def test_required_honest_n_rejects_a_budget_outside_the_unit_interval(bad_budget: float) -> None:
    with pytest.raises(ValueError, match="audit_budget is a fraction strictly between 0 and 1"):
        required_honest_n(bad_budget, 0.20)


@pytest.mark.parametrize("bad_tolerance", [0.0, 1.0, -0.1, 1.5])
def test_required_honest_n_rejects_a_tolerance_outside_the_unit_interval(bad_tolerance: float) -> None:
    with pytest.raises(ValueError, match=r"relative_tolerance must lie in \(0, 1\)"):
        required_honest_n(0.01, bad_tolerance)


@pytest.mark.parametrize("bad_confidence", [0.0, 1.0, -0.5, 1.2])
def test_required_honest_n_rejects_an_impossible_confidence_level(bad_confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence must be strictly between 0 and 1"):
        required_honest_n(0.01, 0.20, bad_confidence)
