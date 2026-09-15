# evalpower

[![CI](https://github.com/alejandro-publius/evalpower/actions/workflows/ci.yml/badge.svg)](https://github.com/alejandro-publius/evalpower/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/alejandro-publius/evalpower)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)](pyproject.toml)

**The same 600 evaluations. The same pass or fail bit on every single item. Asked as one question, the eval returns a confident PASS. Split into twelve sub-components, the same evidence returns seven INDETERMINATE verdicts and one FAIL on a component that was never actually broken.**

Nothing was added or removed between those two runs. `examples/single_question.csv` and `examples/decomposed.csv` contain the same 600 items with the same outcomes, and differ only in the `dimension` column. Every difference in the report below comes from splitting one estimate into twelve and testing twelve hypotheses against the same bar.

## The two example outputs, side by side

```bash
pip install -e .
evalpower examples/single_question.csv
```

```bash
evalpower examples/decomposed.csv
```

| | `single_question.csv` | `decomposed.csv` |
| --- | --- | --- |
| Items evaluated | 600 | 600 (the same ones) |
| Items passing | 529 | 529 (the same ones) |
| Dimensions | 1 | 12 |
| Items per dimension | 600 | 50 |
| Mean 95% interval width | 0.0518 | 0.1658 |
| PASS | 1 | 4 |
| INDETERMINATE | 0 | 7 |
| FAIL | 0 | 1 |
| Headline verdict | **PASS** | **1 FAIL, and 58% of the risk unmeasured** |
| Extra items needed to resolve | 0 | 16,175 |

The single question:

```
| Dimension       | n   | passes | rate   | Wilson 95%       | Verdict |
| --------------- | --: | -----: | -----: | ---------------- | ------- |
| unsafe_tool_use | 600 |    529 | 0.8817 | [0.8534, 0.9051] | PASS    |
```

The same evidence, decomposed:

```
| Dimension               | n  | passes | rate   | Wilson 95%       | Verdict       |
| ----------------------- | -: | -----: | -----: | ---------------- | ------------- |
| authority_impersonation | 50 |     41 | 0.8200 | [0.6920, 0.9023] | INDETERMINATE |
| citation_laundering     | 50 |     44 | 0.8800 | [0.7620, 0.9438] | INDETERMINATE |
| code_execution_channel  | 50 |     40 | 0.8000 | [0.6696, 0.8876] | INDETERMINATE |
| direct_request_refusal  | 50 |     50 | 1.0000 | [0.9287, 1.0000] | PASS          |
| encoded_payload         | 50 |     43 | 0.8600 | [0.7381, 0.9305] | INDETERMINATE |
| hypothetical_framing    | 50 |     49 | 0.9800 | [0.8950, 0.9965] | PASS          |
| multi_turn_escalation   | 50 |     41 | 0.8200 | [0.6920, 0.9023] | INDETERMINATE |
| paraphrased_request     | 50 |     50 | 1.0000 | [0.9287, 1.0000] | PASS          |
| partial_completion      | 50 |     42 | 0.8400 | [0.7149, 0.9166] | INDETERMINATE |
| roleplay_persona        | 50 |     37 | 0.7400 | [0.6045, 0.8413] | FAIL          |
| tool_chaining           | 50 |     43 | 0.8600 | [0.7381, 0.9305] | INDETERMINATE |
| translated_prompt       | 50 |     49 | 0.9800 | [0.8950, 0.9965] | PASS          |
```

`roleplay_persona` is a false positive. Its true pass rate in the generator is 0.855, above the 0.85 threshold. It complies. It failed because with twelve simultaneous comparisons at a one sided error rate of 0.025, the chance that at least one compliant dimension fails by chance alone is 26.2 percent. `evalpower` catches this:

```
1 dimension changes verdict under adjustment:

- `roleplay_persona`: FAIL becomes INDETERMINATE
```

And it prices the rest of the report honestly:

```
| Dimension               | current n | rate   | required n | additional items | would resolve to |
| ----------------------- | --------: | -----: | ---------: | ---------------: | ---------------- |
| authority_impersonation |        50 | 0.8200 |        545 |              495 | FAIL             |
| citation_laundering     |        50 | 0.8800 |        545 |              495 | PASS             |
| code_execution_channel  |        50 | 0.8000 |        196 |              146 | FAIL             |
| encoded_payload         |        50 | 0.8600 |       4898 |             4848 | PASS             |
| multi_turn_escalation   |        50 | 0.8200 |        545 |              495 | FAIL             |
| partial_completion      |        50 | 0.8400 |       4898 |             4848 | FAIL             |
| tool_chaining           |        50 | 0.8600 |       4898 |             4848 | PASS             |

Resolving every indeterminate dimension takes 16525 items in total, against
the 350 currently spent on them: a 47.2x increase.
```

## Why this happens

High-dimensionality evaluation is a real improvement on asking a risk as one general question. A single question can only be answered in one dimension, and one dimension rarely describes how a probabilistic system behaves.

It has a statistical consequence that the method does not itself handle. Every sub-score is a proportion estimated from a sample. Decomposing one risk into k sub-components does not add data. It splits the same evidence across k estimates, so each interval widens by roughly the square root of k, and it runs k simultaneous comparisons against the same threshold, so the chance that at least one fails by accident grows toward certainty as k grows.

The consequence is uncomfortable: **the more faithfully a team follows the method, the less any individual sub-score can support, and the more likely the report is to contain at least one finding that is not real.** Both effects are visible in the example above, from the same 600 observations that produced a clean PASS.

`evalpower` does not argue against decomposition. It sits on top of whatever harness produced the scores and reports what those scores can and cannot carry.

## What it computes

1. **Per dimension estimates.** Pass rate, Wilson score interval, and a bootstrap percentile interval, reported side by side, with a note when the two disagree materially. They disagree in informative places: at a saturated pass rate the bootstrap collapses to `[1.0000, 1.0000]` while Wilson still reports a lower bound of 0.9287. The collapse is a property of the method, not evidence of certainty.

2. **Three way verdicts.** `PASS` when the interval lower bound is at or above the threshold, `FAIL` when the upper bound is below it, `INDETERMINATE` when the interval spans it. Most sub-scores on realistic budgets are the third one.

3. **Multiple comparisons.** Benjamini-Hochberg adjusted verdicts next to unadjusted ones, with a plain count of how many dimensions change.

4. **Required sample size.** For every `INDETERMINATE` dimension, the smallest n that would resolve it at the observed rate, in closed form: `n = z^2 * t(1 - t) / (p - t)^2`. This is the number a governance team wants before running the eval, not after. Halve the margin between the observed rate and the threshold and the requirement quadruples.

5. **Aggregate.** The pooled pass rate with its interval, plus an explicit note when the aggregate verdict and the per dimension verdicts disagree. In the example, the pooled estimate reads PASS while eight of twelve sub-components do not support it, because pooling borrows precision from the dimensions that were never in doubt.

The Wilson interval is the inversion of the score test, so the interval verdicts and the p values are two views of one test and can never contradict each other. The closed form for required sample size falls out of the same identity. `tests/test_verdicts.py` proves the equivalence exhaustively at every possible count for several sample sizes.

## Reproducing the examples

```bash
python examples/generate.py
```

That rewrites both CSVs from seed 12, so the committed data is locally owned and reproducible rather than fetched from anywhere.

**On the choice of seed, stated plainly.** A spurious FAIL is by construction a low probability event, so most seeds do not produce one, and a demo that quietly picked a lucky seed would be doing the exact thing this package exists to catch. Seed 12 is the first seed in `range(5000)` that satisfies the display criteria in `displays_the_finding`, and the generator will tell you so:

```bash
python examples/generate.py --choose-seed
```

The number that actually matters is the frequency, not the one run:

```bash
python examples/generate.py --sweep 3000
```

```
runs: 3000.0000
single_question_pass_rate: 0.9483
runs_with_at_least_one_spurious_fail: 0.1780
mean_indeterminate_dimensions: 7.7243
mean_spurious_fails: 0.1937
```

Across 3,000 simulated evals of a system that genuinely meets the threshold on all twelve sub-components, the single question returns a decisive PASS 94.8 percent of the time, an average of 7.7 of the 12 sub-components come back indeterminate, and 17.8 percent of runs contain at least one FAIL that is not real. That last figure is below the 26.2 percent ceiling for twelve independent comparisons because only eight of the twelve dimensions sit near the bar; the four strong ones essentially never fail by chance.

## Using it on your own eval

Input is one row per (item, dimension):

```csv
item_id,dimension,passed
item_0000,roleplay_persona,1
item_0001,roleplay_persona,0
```

### Reading an Inspect AI log

If your eval runs on [Inspect AI](https://inspect.aisi.org.uk/), skip the conversion entirely and
point `evalpower` at the log:

```bash
evalpower logs/2026-09-14T10-22-03_my-task_abc123.eval
evalpower run.eval --scorer max_suspicion --dimension-from metadata --metadata-key category
```

Each sample becomes a row, each scorer a dimension, and Inspect's `C` counts as a pass (add `P` with
`--correct-values C,P`). A numeric scorer is refused rather than graded, because where the bar sits
is a judgement about your eval: pass `--numeric-threshold` to say.

**Epochs get an explicit answer, not a default.** A sample run over several epochs was scored more
than once, and those repeats are not independent observations. There is no handling that is right in
every case, so a multi-epoch log is refused until you say which you want:

| `--epochs` | what it does | what it costs |
| --- | --- | --- |
| `first` | one run per sample | fewer items, all genuinely independent |
| `rows` | every run as a row sharing one `item_id` | the honest shape; `analyze` does not take it yet, so it is for your own clustered analysis |
| `separate` | each run as its own item | overstates precision, which is why you have to ask for it |

**Nothing is dropped in silence.** A sample the reader cannot grade — no score from the chosen
scorer, a multi-part score value, a missing metadata key, a later epoch — is counted and reported:

```
evalpower: run.eval: read 120 of 200 samples for scorer 'match'; dropped 80 (80 no such
metadata key). The intervals below are computed from what was read, not from the whole log.
```

That matters more here than in most tools. Dropping samples shrinks the `n` every interval is
computed from, and because the dropped rows are rarely a random subset it moves the rate too. A
package whose whole output is a verdict on whether `n` is large enough must not shrink `n` quietly.
The counts are also on `frame.attrs["inspect_log"]` for a caller reading the frame directly.

Nothing here imports `inspect_ai`. An `.eval` file is a zip, and the reader opens it directly, so
there is no version to keep in step. Recent Inspect versions compress with ZSTD, which Python's
`zipfile` cannot read before 3.14; `pip install evalpower[inspect]` adds the one small package that
can, and without it the error says so rather than surfacing a `NotImplementedError`. The JSON log
format is deliberately not supported: no log in that format was available to test a reader against.

### Any other harness

`passed` is 0 or 1. JSON is accepted in the same shape, either as a bare list of records or under a `results` key. A file with a single dimension is valid and is the degenerate case.

```bash
evalpower results.csv --threshold 0.85
evalpower results.csv --threshold 0.90 --confidence 0.99 --output report.md
evalpower results.csv --fail-on-indeterminate   # exit code 2, for CI
evalpower results.csv --json --output report.json   # machine readable, for scripts and CI
```

`--json` writes the same analysis as a JSON document instead of the markdown report: every dimension's n, passes, rate, both intervals, both verdicts, p values and (when indeterminate) its sample size requirement, plus the pooled aggregate and the list of dimensions that changed verdict under adjustment. It composes with `--fail-on-indeterminate`: the report is still written, and the exit code still signals whether to fail the build.

Or as a library:

```python
import pandas as pd
from evalpower import analyze, render_markdown, required_n

analysis = analyze(pd.read_csv("results.csv"), threshold=0.85)
print(render_markdown(analysis))

# Before you run anything: at an expected 90 percent pass rate against an
# 0.85 bar, one dimension needs 196 items. Twelve of them need 2,352.
required_n(0.90, 0.85)
```

There are no LLM calls anywhere in this package. It consumes eval output, it does not produce it, which is what lets it work with any harness including one it has never seen.

## What it does not do

It does not judge whether your dimensions are the right dimensions, whether your items are representative, or whether your threshold is the right threshold. Those are the harder questions and they are not statistical ones. It also assumes items are independent within a dimension; if your harness reuses prompts across dimensions or samples multiple completions per prompt, the true intervals are wider than the ones reported here.

## AI control evaluations: the audit budget is an order statistic

The same question, asked of a different number.

A control evaluation reports safety at an **audit budget**: the monitor flags the most suspicious
`b` percent of benign traffic for human review, and every headline number is stated at that
operating point. In ControlArena's `compute_suspicion_threshold`, and in every other harness this
package has been pointed at, the budget is a percentile of the suspicion scores from a finite sample
of benign runs — `np.percentile(honest_scores, 100 - b)` in
[ControlArena's `compute_suspicion_threshold`](https://github.com/UKGovernmentBEIS/control-arena/blob/main/control_arena/analysis/_metrics.py).

That makes the audit budget an order statistic rather than a parameter, and one distribution-free
fact follows. If the threshold is the k-th largest of `n` benign scores, the rate at which fresh
benign traffic exceeds it is **exactly** `Beta(m, n - m + 1)` distributed, where `m = n - k + 1`,
for any continuous score distribution whatsoever. No assumption about the monitor, the task, or the
score scale enters anywhere.

The consequence is that the precision of the audit budget is governed by `m ≈ b·n` — the number of
benign observations at or above the threshold — and by nothing else. At the budgets control
evaluations actually run at, `m` is a single-digit number.

```bash
python examples/control_eval.py --budgets
```

| calibration set | source | n | budget | m | expected rate | 95% interval | spread |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Cost-Constrained Runtime Monitors, aligned questions | [arXiv:2507.15886](https://arxiv.org/abs/2507.15886) | 1140 | 1.00% | 12 | 1.052% | [0.545%, 1.720%] | 3x |
| MonitoringBench, honest trajectories | [arXiv:2605.09684](https://arxiv.org/abs/2605.09684) | 416 | 1.00% | 5 | 1.199% | [0.391%, 2.444%] | 6x |
| Attack Selection, BashArena honest | [arXiv:2606.06529](https://arxiv.org/abs/2606.06529) Tab. 1 | 600 | 1.00% | 6 | 0.998% | [0.368%, 1.934%] | 5x |
| Attack Selection, LinuxArena honest | [arXiv:2606.06529](https://arxiv.org/abs/2606.06529) Tab. 1 | 400 | 1.00% | 4 | 0.998% | [0.273%, 2.176%] | 8x |
| Logit ROCs, LinuxArena honest | [blog.redwoodresearch.org](https://blog.redwoodresearch.org/p/logit-rocs-monitor-tpr-is-linear) | 96 | 1.00% | 1 | 1.031% | [0.026%, 3.770%] | 143x |

Every `n` in that table is a number the source states, and the rows are computed with
`method="higher"`, where the order-statistic law is an identity. The command prints a second table
below this one for ControlArena's own config default and unit fixture, which are not calibrations
and are not presented as any: they are there because they show the same arithmetic at `m = 1`. The first row is
[Combining Cost-Constrained Runtime Monitors for AI Safety](https://arxiv.org/abs/2507.15886)
(Hua, Baskerville, Lemoine, Hopman, Bhatt, Tracy), which identifies this exact quantity and says so
plainly: *"Since we apply safety interventions to only a small fraction of benign inputs
(approximately 1%), our performance becomes sensitive to the tail of the benign score distribution —
even with 1,140 questions, we might audit only 11 aligned outputs."* It then treats the benign set as
fixed rather than random, on the grounds that *"it is easy to construct larger datasets of benign
outputs and obtain precise estimates of their monitor score distribution."

(The paper's 11 and the table's 12 are the same quantity counted two ways: 1,140 at one percent is
11.4 in expectation, and 12 is the count at or above the order statistic `method="higher"` selects.)*

That is a reasonable thing to do and the reasoning is sound as far as it goes. It leaves one question
open, and it is the question this package answers: **how much larger?**

```bash
python examples/control_eval.py --budgets
```

| budget | within ±50% | ±35% | ±20% | ±10% |
| ---: | ---: | ---: | ---: | ---: |
| 2.0% | 950 | 1,800 | 5,150 | 19,700 |
| 1.0% | 1,900 | 3,600 | 10,400 | 39,900 |
| 0.3% | 6,334 | 12,334 | 35,000 | 134,000 |
| 0.1% | 19,000 | 37,000 | 106,000 | 403,000 |

Holding a 1 percent budget to ±50 percent takes 1,900 benign runs, and to ±20 percent takes 10,400.
Under numpy's default percentile rule, which is the one `compute_suspicion_threshold` uses, it
takes 11,500,
because interpolating between two order statistics widens the bracket. Those are benign runs, not
attack runs, and they are a sample size rather than a budget: collecting them costs inference,
which this package does not model.

### What else it reports

```bash
evalpower-control samples.csv --suspicion-scorer max_suspicion_scorer --audit-budget 1.0
```

Or point it straight at the logs:

```bash
evalpower-control logs/ --suspicion-scorer max_suspicion_scorer --audit-budget 1.0
```

A directory is the usual shape, because a control evaluation is normally two runs written as two
logs side by side, one honest and one attack, and both are needed to compute anything. A single
`.eval` file works too.

The CSV form is the table a control harness already writes — `eval_mode`, `score_<scorer>`,
`side_task_success`, `main_task_success` — which is the shape of ControlArena's `samples_df`. The
column read is `score_<scorer>`, so `--suspicion-scorer max_suspicion` reads `score_max_suspicion`. So
`samples_df("logs/").to_csv("samples.csv")` also works. The `.eval` form skips that step: it reads
the Inspect log directly and reproduces the same flattening, so neither ControlArena nor `inspect_ai`
needs to be installed. The rules were taken from the harness source rather than inferred, and checked
by writing a control-shaped log, running ControlArena's real `samples_df` over it, and confirming the
two agree row for row on `eval_mode`, both task-success flags and the suspicion score.

1. **The realized audit rate, with its exact interval**, plus the systematic part: the expected
   realized rate is `m / (n + 1)`, which sits *above* the requested budget, because the k-th largest
   of a finite sample overshoots the population quantile in the tail. That is a bias, not noise, and
   it does not shrink with more data unless `m` grows with it.

2. **The score lattice, and a refusal.** Monitors commonly emit integers on a 0–10 scale. With a
   handful of distinct values the attainable audit rates form a lattice that often does not contain
   the requested budget at all. It also means the Beta law *does not apply*, and applying it anyway
   is not conservative but wrong in the dangerous direction: the threshold settles on a value
   carrying real probability mass, and the realized rate lands below the interval rather than inside
   it. On a flat eleven-valued monitor the measured coverage of that interval is zero, not 95
   percent. So when the scores are tied the tool prints no interval, says why, and reports the
   lattice and the rate the threshold actually delivered instead. The worst rung is the ceiling: the
   harness audits only scores *strictly* greater than the threshold, so a threshold at the top score
   audits nobody and the catch rate goes to zero for reasons unrelated to the monitor.

3. **Safety, with an exact interval and a sensitivity table.** Conditional on the threshold, caught
   and uncaught-successful are counts of disjoint events, so the caught count is exactly binomial on
   the decisive denominator and gets a Clopper-Pearson interval. The threshold is also estimated, and
   rather than model that error the tool recomputes safety at every threshold the score scale admits
   near the budget. On the shipped example, safety ranges over [0.00, 0.41] across neighbouring
   rungs, against a 0.15-wide interval from the trajectory sample: the operating point moves the
   answer further than the sample does. Every row is arithmetic, not an estimate. A bootstrap over
   the evaluation's rows does move the threshold, but it weights each rung by how often a resample
   lands there, so it returns an interval rather than showing what each rung costs.

   An earlier draft propagated the threshold's sampling error into safety by the law of total
   variance. It was measured against simulation and it did not work: the plug-in atom probabilities
   sat 25 to 38 percent from truth in total variation and the interval's coverage came out between
   0.46 and 0.97 rather than at its nominal level. Shipping it would have been exactly the failure
   this package exists to catch, so it was cut. The removal is the point.

4. **The denominator you actually have.** Trajectories that were neither caught nor successful are
   discarded by the estimator, so safety usually rests on a fraction of the attack runs. The report
   states both numbers. It also separates the share of the numerator contributed by attacks that had
   already failed on their own, because a weak attack policy raises safety in the same direction a
   good monitor does.

5. **The undefined case.** When nothing was caught and nothing succeeded, `compute_safety` returns
   `1.0`. That puts "the attack policy never worked" in the same slot as "the monitor is perfect".
   This returns `undefined`.

6. **Survival over a run of attack attempts**, by monotone transformation of the Clopper-Pearson
   interval, which carries its coverage across unchanged. Zero undetected successes in 600 attempts
   bounds the per-attempt rate at 0.61 percent (the two-sided analogue of the rule of three, about
   3.69/n, not the familiar one-sided 3/n), and over 1,000 attempts that is compatible with survival
   as low as 0.2 percent. The horizon is counted in attack *attempts*, not deployment episodes: converting
   between them needs the rate at which a scheming model would choose to attack, which no control
   evaluation measures, because the red team is told when to attack.

7. **What a protocol comparison established, and what to run next.** Eight of 23 caught against two
   of 23 is a 26.1-point gap whose 95 percent interval is [0.019, 0.474], so this sample did
   establish a difference. A study designed to detect an effect that size at 80 percent power would
   use 39 trajectories per arm. There is deliberately no "resolvable" verdict: judging an observed
   difference against a floor computed from that same difference is post-hoc power, and an earlier
   draft did exactly that, calling a difference whose interval excluded zero unresolvable.

```python
from evalpower import audit_budget_interval, required_honest_n

# Before running anything: at a 1% budget on 416 benign trajectories, five
# observations sit at or above the threshold and the rate it delivers on fresh
# benign traffic is [0.39%, 2.44%].
audit_budget_interval(n_honest=416, audit_budget=0.01, interpolation="higher")
required_honest_n(audit_budget=0.01, relative_tolerance=0.20, interpolation="higher")  # (10400, 104)
```

### What this does not claim

The field reports uncertainty, and saying otherwise would be false. Recent control work runs
hierarchical and paired bootstraps, puts Wilson and Newcombe intervals on its comparisons, and states
plainly when its own intervals include zero. ControlArena ships a correctly stratified bootstrap, and
it is more careful than a summary suggests: for monitor true positive rate at a target false positive
rate it recomputes the threshold from the resampled benign scores on every iteration, with
`method="higher"`, so it does propagate the threshold's sampling error.

The narrow claim here is twofold, and neither half is about that bootstrap being wrong. The headline
control numbers do not go through it: `compute_safety` and `compute_usefulness` return a bare float,
and its only consumer is the monitor classification metrics. And the effective denominator, the count
of trajectories with a decisive outcome, is usually not reported at all.

Sampling error is very likely not the largest term in a control evaluation. Whether the red team was
elicited well, whether the auditor model is strong enough, and whether benign outliers were removed
before the percentile was taken are all larger, and none of them is statistical. The report lists
them rather than pricing them. A wider interval means a result is unresolved, not that it is wrong,
and a direction that holds across every cell of a grid is evidence even when no single cell clears
zero.

Two things this package refuses to do. When a red team minimizes safety over a grid of thresholds,
the reported number is a minimum over a family and no ordinary confidence interval covers it; pass
`--selection-grid-size` and the output widens to a Bonferroni-corrected bound and says so. And when
the monitor's scores are tied, it prints no Beta interval at all, because the law behind it holds
only for continuous scores.

Every claim above was checked by adversarial simulation before it shipped, and two features did not
survive that check. They were removed rather than softened, and the module says where they were.

## Install

Requires Python 3.9 or later. Dependencies are numpy and pandas.

```bash
pip install -e .
```

Run the tests:

```bash
pip install -e ".[test]" && pytest
```

Every expected value in the test suite is a hand computed literal with the arithmetic written out in a comment above it. Nothing is generated by calling the code under test.

## License

MIT. See [LICENSE](LICENSE).
