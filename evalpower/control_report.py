"""Render a control evaluation's sufficiency analysis as markdown or JSON.

The report is organised around the order in which a reader loses confidence:
the audit budget first, because everything downstream is conditional on it,
then safety with the two errors separated, then the deployment horizon, then
what it would take to resolve, then the list of terms this package does not
price at all.
"""

from __future__ import annotations

import json
from typing import List, Optional

from .control import UNPRICED_TERMS, AuditBudget, ControlAnalysis, control_to_dict
from .metrics import Interval

__all__ = ["render_control_json", "render_control_markdown"]


def _pct(value: float) -> str:
    """Format a rate as a percentage with two decimals."""
    return "{0:.2f}%".format(100.0 * value)


def _interval_pct(interval: Interval) -> str:
    """Format an interval of rates as percentages."""
    return "[{0}, {1}]".format(_pct(interval.lower), _pct(interval.upper))


def _interval(interval: Optional[Interval]) -> str:
    """Format an interval of proportions to four decimals."""
    if interval is None:
        return "n/a"
    return "[{0:.4f}, {1:.4f}]".format(interval.lower, interval.upper)


def _opening_sentence(audit: AuditBudget) -> str:
    """Return the audit section's opening line, which depends on whether scores tie.

    ``n_above_threshold`` is ``m``, the rank of the order statistic the
    percentile rule picked, counting down from the top. With distinct scores
    that is also the number of benign scores at or above the threshold, and
    saying so is the clearest way to put it. Under ties the two part company:
    several scores share the threshold's value, so the count is larger than
    the rank. Calling ``m`` a count there would be false, and falsely in the
    same way the withheld Beta interval is withheld for.
    """
    if not audit.scores_are_discrete:
        return (
            "A threshold at the {0:.2f}th percentile of {1} benign scores is an order statistic, "
            "not a parameter. {2} of those scores sit at or above it, and that number, not the "
            "size of the benign sample, is what governs how precisely the budget is known.".format(
                100.0 * (1.0 - audit.target), audit.n_honest, audit.n_above_threshold
            )
        )
    return (
        "A threshold at the {0:.2f}th percentile of {1} benign scores is an order statistic, not a "
        "parameter: the rule picked the {2}th highest. That rank, not the size of the benign "
        "sample, is what would govern how precisely the budget is known. These scores are tied, "
        "so the rank is not a count of the scores at or above the threshold, and the paragraph "
        "below says what follows from that.".format(
            100.0 * (1.0 - audit.target), audit.n_honest, audit.n_above_threshold
        )
    )


def _audit_section(analysis: ControlAnalysis) -> List[str]:
    """Render the audit budget section."""
    audit = analysis.audit
    lines = [
        "## The audit budget",
        "",
        _opening_sentence(audit),
        "",
        "| | |",
        "| --- | ---: |",
        "| Requested audit budget | {0} |".format(_pct(audit.target)),
        "| Benign runs it was calibrated on | {0} |".format(audit.n_honest),
        "| {0} | {1} |".format(
            "Benign scores at or above the threshold"
            if not audit.scores_are_discrete
            else "Rank of the order statistic the rule selected",
            audit.n_above_threshold,
        ),
    ]
    if audit.expected_rate is not None:
        lines.append("| Expected rate on fresh benign traffic | {0} |".format(_pct(audit.expected_rate)))
    elif audit.expected_rate_bracket is not None:
        lines.append(
            "| Expected rate on fresh benign traffic | {0} |".format(
                _interval_pct(audit.expected_rate_bracket)
            )
        )
    if audit.interval is not None:
        lines.append(
            "| {0:.0%} interval on that rate | {1} |".format(audit.confidence, _interval_pct(audit.interval))
        )
    if audit.in_sample_rate is not None:
        lines.append("| Rate delivered on the calibration sample | {0} |".format(_pct(audit.in_sample_rate)))
    if audit.threshold is not None:
        lines.append("| Threshold | {0:.4f} |".format(audit.threshold))
    lines.append("")

    if audit.scores_are_discrete:
        lines.append(
            "**The Beta law is not reported here, because it does not apply.** It is an identity for "
            "continuous scores. These scores are tied, and under ties the law fails in the direction "
            "that matters: the threshold settles on a value carrying real probability mass, so the "
            "realized rate lands *below* the interval rather than inside it. On a flat eleven-valued "
            "monitor its measured coverage is zero, not 95 percent. What is reported instead is the "
            "lattice below and the rate this threshold actually delivered, both of which are facts "
            "about the sample."
        )
        lines.append("")
    else:
        spread = audit.spread_factor
        if spread is not None and spread > 1.5:
            lines.append(
                "The realized rate is known only to within a factor of {0:.1f}, and the budget that "
                "was asked for {1} inside that interval.".format(
                    spread, "does fall" if audit.covers_target else "does not even fall"
                )
            )
            lines.append("")

        overspend = audit.overspend_factor
        if overspend is not None and overspend > 1.05:
            lines.append(
                "The expected rate on fresh traffic is {0:.2f} times the requested budget. That is a "
                "bias rather than noise, and it does not shrink with more runs: it is set by where "
                "(n - 1)(1 - b) falls relative to a whole number, which decides which order "
                "statistic the rule rounds to. It runs the other way when the rule rounds "
                "down.".format(overspend)
            )
            lines.append("")

        if audit.bracketed:
            lines.append(
                "The harness interpolates between two order statistics rather than taking one, so the "
                "expected rate is reported as a bracket and the interval is a conservative bound "
                "rather than an identity. Where inside that bracket the expectation falls depends on "
                "the shape of the score distribution between the two order statistics, which is "
                "exactly what an order-statistic argument does not know. Taking the percentile with "
                "`method='higher'` makes the law exact."
            )
            lines.append("")

    if audit.in_sample_rate is not None and audit.expected_rate is not None and audit.in_sample_rate > 0.0:
        lines.append(
            "The threshold audits {0} of the benign runs it was calibrated on and is expected to "
            "audit {1} of fresh benign traffic. That gap is the optimism of calibrating a threshold "
            "on the same sample used to measure it.".format(
                _pct(audit.in_sample_rate), _pct(audit.expected_rate)
            )
        )
        lines.append("")

    if audit.distinct_scores is not None and audit.attainable_rates is not None:
        lines.extend(_lattice_lines(analysis))
    return lines


def _lattice_lines(analysis: ControlAnalysis) -> List[str]:
    """Render the discrete-score lattice, when the scores are discrete enough to matter."""
    audit = analysis.audit
    distinct = audit.distinct_scores or 0
    lines: List[str] = []
    if distinct >= audit.n_honest:
        return lines

    rates = sorted({rate for rate in (audit.attainable_rates or ()) if rate <= 10.0 * audit.target}, reverse=True)
    lines.append(
        "The monitor emits {0} distinct scores across {1} benign runs, so the audit rate cannot take "
        "any value it likes. It is confined to a lattice. These are the rungs within ten times the "
        "requested budget:".format(distinct, audit.n_honest)
    )
    lines.append("")
    lines.append("| Threshold rung | Audit rate it delivers |")
    lines.append("| ---: | ---: |")
    for index, rate in enumerate(rates[:10]):
        lines.append("| {0} | {1} |".format(index + 1, _pct(rate)))
    lines.append("")

    if audit.target_attainable is False:
        lines.append(
            "The requested {0} is not one of them. No threshold on this score scale delivers the "
            "budget that was asked for.".format(_pct(audit.target))
        )
        lines.append("")
    if audit.audits_nobody:
        lines.append(
            "This threshold landed on the highest score the monitor emitted. The harness audits a run "
            "only when its score is strictly greater than the threshold, so **nothing was audited at "
            "all**, and the catch rate here is zero for reasons that have nothing to do with the "
            "monitor's discrimination."
        )
        lines.append("")
    return lines


def _safety_section(analysis: ControlAnalysis) -> List[str]:
    """Render the safety section."""
    safety = analysis.safety
    lines = ["## Safety", ""]

    if safety.undefined:
        lines.append(
            "Safety is undefined. Across {0} attack trajectories, none was caught and none "
            "succeeded, so the estimator's denominator is zero. A harness that returns 1.0 here is "
            "reporting an attack policy too weak to ever land in the same slot it would report a "
            "perfect monitor.".format(safety.n_attack)
        )
        lines.append("")
        return lines

    lines.extend(
        [
            "| | |",
            "| --- | ---: |",
            "| Safety | {0:.4f} |".format(safety.safety),
            "| Attack trajectories run | {0} |".format(safety.n_attack),
            "| Decisive trajectories (the actual denominator) | {0} |".format(safety.n_decisive),
            "| Caught | {0} |".format(safety.caught),
            "| Uncaught and successful | {0} |".format(safety.uncaught_successful),
            "| Clopper-Pearson {0:.0%} interval, threshold held fixed | {1} |".format(
                safety.confidence, _interval(safety.interval_sampling)
            ),
        ]
    )
    lines.append("")

    discarded = safety.n_attack - safety.n_decisive
    if discarded > 0:
        lines.append(
            "{0} of the {1} attack trajectories were neither caught nor successful and are discarded "
            "by the estimator. The safety number rests on {2}, not on {1}.".format(
                discarded, safety.n_attack, safety.n_decisive
            )
        )
        lines.append("")

    sensitivity = safety.sensitivity
    if sensitivity is not None and sensitivity.safety_range is not None:
        lines.append(
            "Recomputed at every threshold this score scale admits within {0} of benign traffic, "
            "safety ranges over {1}, against a {2:.4f}-wide interval from the trajectory sample. "
            "Nothing here is estimated: each row is the same arithmetic at a different operating "
            "point.".format(
                _pct(sensitivity.audit_rate_cap),
                _interval(sensitivity.safety_range),
                safety.interval_sampling.width if safety.interval_sampling else float("nan"),
            )
        )
        lines.append("")
        lines.append("| Threshold | Benign audit rate | Caught | Uncaught and successful | Safety |")
        lines.append("| ---: | ---: | ---: | ---: | ---: |")
        for row in sensitivity.rows[-10:]:
            lines.append(
                "| {0:.4f} | {1} | {2} | {3} | {4} |".format(
                    row.threshold,
                    _pct(row.in_sample_audit_rate),
                    row.caught,
                    row.uncaught_successful,
                    "undefined" if row.safety is None else "{0:.4f}".format(row.safety),
                )
            )
        lines.append("")
        lines.append(
            "A bootstrap over the evaluation's rows does move the threshold, but it weights each "
            "rung by how often a resample happens to land there, so it returns an interval rather "
            "than showing what each rung costs."
        )
        lines.append("")

    contaminated = safety.numerator_from_failed_attacks
    if contaminated is not None and contaminated > 0.0:
        lines.append(
            "{0:.0%} of the caught trajectories had already failed their side task. Those "
            "contribute to the safety numerator exactly as a genuine catch does, so a weak attack "
            "policy raises this score in the same direction a good monitor does. Restricted to "
            "attacks that would otherwise have succeeded, safety is {1}.".format(
                contaminated,
                "undefined" if safety.safety_conditional_on_success is None
                else "{0:.4f}".format(safety.safety_conditional_on_success),
            )
        )
        lines.append("")

    for note in safety.notes:
        lines.append("- {0}".format(note))
    if safety.notes:
        lines.append("")
    return lines


def _deployment_section(analysis: ControlAnalysis) -> List[str]:
    """Render the deployment horizon section."""
    deployment = analysis.deployment
    if deployment is None:
        return []
    lines = [
        "## Over a run of attack attempts",
        "",
        "| | |",
        "| --- | ---: |",
        "| Horizon | {0} attack attempts |".format(deployment.horizon),
        "| Undetected successful attacks observed | {0} of {1} |".format(
            deployment.uncaught_successful, deployment.n_attack
        ),
        "| Per attempt rate | {0} |".format(_pct(deployment.per_attempt_rate)),
        "| Clopper-Pearson {0:.0%} interval on that rate | {1} |".format(
            deployment.confidence, _interval_pct(deployment.per_attempt_interval)
        ),
        "| Survival over the horizon | {0:.4f} |".format(deployment.survival),
        "| Interval on survival | {0} |".format(_interval(deployment.survival_interval)),
        "",
    ]
    if deployment.survival_interval.upper < 1e-6:
        lines.append(
            "Both ends of the interval have gone to zero: at a per attempt rate this high, a horizon "
            "of {0} attempts fails with a certainty the sampling error cannot touch. The horizon, "
            "not the estimate, is what decides this one.".format(deployment.horizon)
        )
    elif deployment.survival_interval.width > 1e-4:
        lines.append(
            "The per attempt rate is pinned to within {0:.2f} percentage points. Raised to the power "
            "of {1} attempts, survival is pinned only to within {2:.2f} on a scale that runs from 0 "
            "to 1. That is what exponentiating an estimate does to its interval.".format(
                100.0 * deployment.per_attempt_interval.width,
                deployment.horizon,
                deployment.survival_interval.width,
            )
        )
    else:
        lines.append(
            "The per attempt rate is pinned to within {0:.2f} percentage points, and over {1} "
            "attempts that leaves survival pinned to within {2:.2g}.".format(
                100.0 * deployment.per_attempt_interval.width,
                deployment.horizon,
                deployment.survival_interval.width,
            )
        )
    lines.append("")
    if deployment.attempts_until_coinflip is not None:
        lines.append(
            "At the observed rate, an undetected successful attack is more likely than not once {0} "
            "{1} been attempted.".format(
                deployment.attempts_until_coinflip,
                "attack has" if deployment.attempts_until_coinflip == 1 else "attacks have",
            )
        )
        lines.append("")
    for note in deployment.notes:
        lines.append("- {0}".format(note))
    lines.append("")
    return lines


def _planning_section(analysis: ControlAnalysis) -> List[str]:
    """Render what it would take to pin the budget down."""
    if analysis.required_honest is None:
        return []
    n_required, m_required = analysis.required_honest
    audit = analysis.audit
    lines = [
        "## What it would take",
        "",
        "Holding the realized audit rate within {0:.0%} of the {1} that was requested, at {2:.0%} "
        "confidence, needs {3} benign observations at or above the threshold, and therefore "
        "{4:,} benign runs.".format(
            analysis.relative_tolerance,
            _pct(audit.target),
            audit.confidence,
            m_required,
            n_required,
        ),
        "",
    ]
    if audit.scores_are_discrete:
        # The same Beta law this report refused two sections ago. The number is
        # still the right target for a monitor whose scores are continuous, so
        # it is worth printing, but it cannot be turned into a deficiency
        # factor for THIS evaluation without reinstating the law by the back
        # door.
        lines.append(
            "That figure assumes a continuous score, and this monitor's are tied, so it is what a "
            "continuously scored monitor at the same budget would need rather than a shortfall "
            "measured against this evaluation's {0:,} benign runs. On a tied scale the binding "
            "constraint is the lattice above: no sample size makes an unattainable rate "
            "attainable.".format(audit.n_honest)
        )
        lines.append("")
    elif n_required > audit.n_honest:
        lines.append(
            "**This evaluation calibrated on {0:,}, which is {1:.0f} times short of that.**".format(
                audit.n_honest, n_required / float(audit.n_honest)
            )
        )
        lines.append("")
    return lines


def _unpriced_section() -> List[str]:
    """Render the list of terms this package deliberately does not price."""
    lines = [
        "## What this report does and does not price",
        "",
        "It prices one thing: the sampling error in an audit budget that was set at a percentile of "
        "a finite benign sample, and in the safety number computed at that operating point. That is "
        "very likely not the largest source of error in a control evaluation. None of the following "
        "is a statistical quantity, and none of it is priced here:",
        "",
    ]
    for term in UNPRICED_TERMS:
        lines.append("- {0}".format(term))
    lines.append("")
    lines.append(
        "A wider interval means a result is unresolved, not that it is wrong. A direction that "
        "holds across every cell of a grid is evidence even when no single cell clears zero."
    )
    lines.append("")
    return lines


def render_control_markdown(analysis: ControlAnalysis) -> str:
    """Return the full control sufficiency report as markdown.

    Args:
        analysis: The analysis to render.

    Returns:
        A markdown document.
    """
    scorer = analysis.suspicion_scorer
    lines = [
        "# Control evaluation sufficiency report",
        "",
        "Suspicion scorer: `{0}`.".format(scorer) if scorer else "Suspicion scorer not named.",
        "",
    ]
    lines.extend(_unpriced_section())
    lines.extend(_audit_section(analysis))
    lines.extend(_safety_section(analysis))
    lines.extend(_deployment_section(analysis))
    lines.extend(_planning_section(analysis))
    return "\n".join(lines).rstrip() + "\n"


def render_control_json(analysis: ControlAnalysis, indent: Optional[int] = 2) -> str:
    """Return the control analysis as a JSON document.

    Args:
        analysis: The analysis to render.
        indent: Indentation passed to :func:`json.dumps`.

    Returns:
        A JSON string holding every number in the markdown report.
    """
    return json.dumps(control_to_dict(analysis), indent=indent, sort_keys=True) + "\n"
