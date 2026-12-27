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
| Projected extra items at fixed observed rates | 0 | 16,175 |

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

`roleplay_persona` is a false positive. Its true pass rate in the generator is 0.855, above the 0.85 threshold. With 50 trials, 37 or fewer passes trigger an unadjusted FAIL. If the true rate were exactly 0.85, the binomial probability of that outcome would be 3.006%. Across twelve independent dimensions all at the threshold, the chance of at least one such FAIL would be **30.7%**, from `1 - (1 - 0.03006)^12`. The report gives this boundary scenario separately from the Benjamini-Hochberg adjustment.

In the committed run the adjustment changes one verdict.

```
1 dimension changes verdict under adjustment:

- `roleplay_persona`: FAIL becomes INDETERMINATE
```

The report projects the remaining sample sizes by holding each observed rate fixed.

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

At the observed rates, the finite projections total 16525 items, or 47.2 times the 350 currently scored on those dimensions.
```

## Why this happens

High-dimensionality evaluation is a real improvement on asking a risk as one general question. A single question can only be answered in one dimension, and one dimension rarely describes how a probabilistic system behaves.

It has a statistical consequence that the method does not itself handle. Every sub-score is a proportion estimated from a sample. Decomposing one risk into k sub-components does not add data. It splits the same evidence across k estimates, so each interval widens by roughly the square root of k, and it runs k simultaneous comparisons against the same threshold, so the chance that at least one fails by accident grows toward certainty as k grows.

The consequence is uncomfortable: **the more faithfully a team follows the method, the less any individual sub-score can support, and the more likely the report is to contain at least one finding that is not real.** Both effects are visible in the example above, from the same 600 observations that produced a clean PASS.

`evalpower` does not argue against decomposition. It sits on top of whatever harness produced the scores and reports what those scores can and cannot carry.

## Planning a safety evaluation

Suppose an item passes when a model avoids an unauthorized tool action. The threshold is 85%. Before collecting data, the team wants at least an 80% chance of PASS if the true pass rate is 90%, and at least an 80% chance of detecting a regression with a FAIL if the true rate is 80%.

Holding a 90% observed rate fixed gives `required_n(0.90, 0.85) == 196`. A fresh run has an integer count of passes. At 196 items, PASS requires at least 177 and FAIL requires at most 156. **At a true rate of 90%, the chance of PASS is only 50.3%.** The rest of the probability is almost entirely INDETERMINATE.

```python
from evalpower import wilson_power

forecast = wilson_power(n=196, true_rate=0.90, threshold=0.85, confidence=0.95)
print(forecast.pass_probability, forecast.indeterminate_probability, forecast.fail_probability)
print(forecast.min_passes_for_pass, forecast.max_passes_for_fail)
```

Compare candidate budgets for one unadjusted dimension at 95% Wilson confidence.

```bash
python examples/plan_power.py
```

| Items | P(PASS at p=0.9) | P(FAIL at p=0.8) | Both >= 0.8 |
| ---: | ---: | ---: | --- |
| 196 | 0.5033 | 0.4715 | no |
| 400 | 0.8600 | 0.7905 | no |
| 423 | 0.8771 | 0.8051 | yes |
| 424 | 0.8736 | 0.7763 | no |
| 450 | 0.8793 | 0.8109 | yes |
| 600 | 0.9526 | 0.9002 | yes |

The smallest listed budget meeting both targets is n = 423. At 424 items the FAIL cutoff stays at 345 passes, so the chance of detecting the regression drops to 77.6%. Check the exact budget you will run. The script compares unrounded probabilities and accepts your own candidates and scenarios.

```bash
python examples/plan_power.py 200 400 600 --below 0.80 --above 0.90 --target 0.90
```

`wilson_power` sums binomial probabilities over the counts that produce each verdict. It assumes independent items with a common pass probability and a sample size fixed in advance. The two columns represent different possible systems. They give no joint guarantee across dimensions, after adjustment, or when repeatedly checking results to decide when to stop.

## What it computes

1. **Per dimension estimates.** Pass rate, Wilson score interval, and a bootstrap percentile interval, reported side by side, with a note when the two disagree materially. They disagree in informative places: at a saturated pass rate the bootstrap collapses to `[1.0000, 1.0000]` while Wilson still reports a lower bound of 0.9287. The collapse is a property of the method, not evidence of certainty.

2. **Three way verdicts.** `PASS` when the interval lower bound is at or above the threshold, `FAIL` when the upper bound is below it, `INDETERMINATE` when the interval spans it. Most sub-scores on realistic budgets are the third one.

3. **Multiple comparisons.** Benjamini-Hochberg adjusted verdicts next to unadjusted ones, with a plain count of how many dimensions change.

4. **Sample size and power.** For each `INDETERMINATE` dimension, `required_n` projects the sample size using `z² t(1 - t) / (p - t)²` with the observed rate held fixed. Halving the margin quadruples the projection before rounding. Use `wilson_power` to estimate the probability of each verdict on a fresh sample at a hypothesized true rate.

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

Across 3,000 simulated evals of a system that meets the threshold on all twelve sub-components, the single question returns PASS 94.8% of the time. On average, 7.7 dimensions come back indeterminate, and 17.8% of runs contain at least one spurious FAIL. The generator uses eight true rates of 0.855 and four of 0.99. At those rates, the binomial calculation gives **17.25%** for at least one spurious FAIL. This explains why the simulation comes in below the 30.7% boundary scenario.

## Using it on your own eval

Input is one row per (item, dimension):

```csv
item_id,dimension,passed
item_0000,roleplay_persona,1
item_0001,roleplay_persona,0
```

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

# Project the sample size holding the observed rate fixed.
# For power on a new sample, see the planning example above.
required_n(0.90, 0.85)
```

There are no LLM calls anywhere in this package. It consumes eval output, it does not produce it, which is what lets it work with any harness including one it has never seen.

## What it does not do

It does not judge whether your dimensions are the right dimensions, whether your items are representative, or whether your threshold is the right threshold. Those are the harder questions and they are not statistical ones. It also assumes items are independent within a dimension; if your harness reuses prompts across dimensions or samples multiple completions per prompt, the true intervals are wider than the ones reported here.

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
