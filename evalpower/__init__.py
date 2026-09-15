"""evalpower: does this eval have enough data to support its verdict?

Decomposing one risk into k sub-components does not add data. It splits the
same evidence across k estimates, each with its own sampling error, and it
runs k simultaneous comparisons against the same threshold. This package sits
on top of any eval harness, consumes its per item output, and reports what
that output can and cannot support.

:mod:`evalpower.control` applies the same question to AI control evaluations,
where the load-bearing number is an audit budget: a threshold set at a
percentile of a finite sample of benign monitor scores. That makes it an order
statistic, and the rate it actually delivers is exactly Beta distributed for
any continuous score distribution. At the budgets control evaluations run at,
the number of benign observations at or above the threshold is usually a
single digit. Where the scores are tied, which is what an integer monitor
produces, the law does not hold and this package withholds it rather than
reporting it anyway.
"""

from __future__ import annotations

from .control import (
    AuditBudget,
    ControlAnalysis,
    DeploymentSafety,
    ProtocolComparison,
    SafetyEstimate,
    ThresholdSensitivity,
    ThresholdSensitivityRow,
    analyze_control,
    audit_budget_interval,
    clopper_pearson,
    control_arena_frame,
    control_to_dict,
    deployment_safety,
    from_control_arena_frame,
    from_control_arena_log,
    minimum_detectable_effect,
    required_honest_n,
    safety_interval,
)
from .control_report import render_control_json, render_control_markdown
from .inspect_log import (
    DEFAULT_CORRECT_VALUES,
    InspectLogError,
    read_inspect_log,
    scorers_in_log,
    summaries_of,
    summarize_inspect_log,
)
from .metrics import (
    DimensionMetrics,
    Interval,
    bootstrap_interval,
    interval_disagreement,
    mean_interval_width,
    normal_cdf,
    normal_ppf,
    pass_rate,
    pooled_metrics,
    summarize_dimensions,
    validate_results,
    wilson_interval,
    z_for_confidence,
)
from .planning import SampleSizeRequirement, required_n, requirement_for
from .report import Analysis, DimensionAnalysis, analysis_to_dict, analyze, render_json, render_markdown
from .verdicts import (
    Verdict,
    VerdictChange,
    benjamini_hochberg,
    count_changed_verdicts,
    default_fdr_q,
    score_test_pvalues,
    score_test_z,
    verdict_counts,
    verdict_from_interval,
    verdict_from_pvalues,
)

__version__ = "0.1.0"

__all__ = [
    "Analysis",
    "AuditBudget",
    "ControlAnalysis",
    "DEFAULT_CORRECT_VALUES",
    "DeploymentSafety",
    "DimensionAnalysis",
    "DimensionMetrics",
    "InspectLogError",
    "Interval",
    "ProtocolComparison",
    "SafetyEstimate",
    "SampleSizeRequirement",
    "ThresholdSensitivity",
    "ThresholdSensitivityRow",
    "Verdict",
    "VerdictChange",
    "analysis_to_dict",
    "analyze",
    "analyze_control",
    "audit_budget_interval",
    "benjamini_hochberg",
    "bootstrap_interval",
    "clopper_pearson",
    "control_arena_frame",
    "control_to_dict",
    "count_changed_verdicts",
    "default_fdr_q",
    "deployment_safety",
    "from_control_arena_frame",
    "from_control_arena_log",
    "interval_disagreement",
    "mean_interval_width",
    "minimum_detectable_effect",
    "normal_cdf",
    "normal_ppf",
    "pass_rate",
    "pooled_metrics",
    "read_inspect_log",
    "render_control_json",
    "render_control_markdown",
    "render_json",
    "render_markdown",
    "required_honest_n",
    "required_n",
    "requirement_for",
    "safety_interval",
    "score_test_pvalues",
    "score_test_z",
    "scorers_in_log",
    "summaries_of",
    "summarize_dimensions",
    "summarize_inspect_log",
    "validate_results",
    "verdict_counts",
    "verdict_from_interval",
    "verdict_from_pvalues",
    "wilson_interval",
    "z_for_confidence",
]
