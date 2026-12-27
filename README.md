# evalpower

evalpower checks whether an AI evaluation has enough data to support a pass or fail verdict.
In the bundled simulation, **529 of 600 items pass**. The pooled result clears
the 85% threshold, but **7 of 12 categories have too little evidence for a verdict**.

[![CI](https://github.com/alejandro-publius/evalpower/actions/workflows/ci.yml/badge.svg)](https://github.com/alejandro-publius/evalpower/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/alejandro-publius/evalpower)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)](pyproject.toml)

## Run the comparison

Use Python 3.9+ in a virtual environment. The examples run locally on CSV files.

```bash
git clone https://github.com/alejandro-publius/evalpower.git
cd evalpower
python -m pip install -e .
evalpower examples/single_question.csv
evalpower examples/decomposed.csv
```

The files contain identical item IDs and outcomes. Only the category labels change.

| Unadjusted result | [Pooled](examples/single_question.csv) | [By category](examples/decomposed.csv) |
| --- | ---: | ---: |
| Items per estimate | 600 | 50 |
| Mean width of 95% Wilson interval | 5.18 percentage points | 16.58 percentage points |
| PASS | 1 | 4 |
| INDETERMINATE | 0 | 7 |
| FAIL | 0 | 1 |

The pooled 95% interval is **85.34% to 90.51%**. Splitting the same observations
across 12 categories increases the average interval width. The table counts categories
equally. It says nothing about the severity of the risks they represent.

### What happened to the failure?

The `roleplay_persona` category passed 37 of 50 items. Its 95% interval
(60.45% to 84.13%) falls just below the threshold. We know this is a false
alarm because the [generator](examples/generate.py) sets the true pass rate
to 85.5%. After Benjamini–Hochberg adjustment for multiple comparisons,
the verdict changes from `FAIL` to `INDETERMINATE`.

<details>
<summary>See the unadjusted Wilson intervals for all 12 categories</summary>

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

</details>

## What if the same response gets four scores?

In a [second example](examples/repeated-items.md), 28 of 30 responses pass all
four categories. Counting the 112 passes as 112 independent successes gives a
95% Wilson lower limit of 87.39%. A conservative bound that allows all four
scores on one response to move together gives **68.54%**. At an 85% threshold,
the pooled result changes from `PASS` to `INDETERMINATE`.

When an item ID appears across categories, the pooled verdict and
`--fail-on-indeterminate` use a two-sided Hoeffding bound over independent items.
The estimate still weights every scored row equally. The wider interval reflects
both grouping and the choice of bound. With one score per item the pooled
verdict uses Wilson. JSON callers can read `aggregate_method` and
`aggregate_interval` to see which interval drove the decision.

## How often does splitting categories produce a false failure?

The example uses seed 12, selected to show a false alarm. To check how common
that outcome is, run the simulation across 3,000 seeds.

```bash
python examples/generate.py --sweep 3000
```

All 12 simulated categories meet the threshold by design. In these runs,
**17.8%** had at least one false failure before adjustment. The pooled result
passed in 94.8% of runs. An average of 7.72 categories per run were inconclusive.
These rates depend on the assumed pass probabilities and sample sizes.

Use `python examples/generate.py --choose-seed` to reproduce the seed selection.
Running `python examples/generate.py` regenerates the two example CSV files.

## Reading a report

- **Verdicts.** A category passes when its Wilson lower bound reaches the threshold and fails when the upper bound falls below it. Otherwise the result is inconclusive.
- **Uncertainty.** The report includes Wilson and bootstrap intervals. For 50 passes out of 50 the bootstrap collapses to 100%, while the Wilson lower bound is 92.87%.
- **Multiple comparisons.** Read the unadjusted and adjusted verdicts together. The report lists every category whose verdict changes.
- **Sample size.** Estimates assume that the observed rate stays fixed. At an 85% threshold and 95% confidence, a rate of 90% needs 196 observations to clear the bar. A rate of 86% needs 4,898. Future results can change these estimates.

## Using it on your own eval

Supply one row per item and dimension. Use the same ID for each score on the same response. Blank IDs and duplicate item–dimension pairs are rejected.

```csv
item_id,dimension,passed
item_0000,roleplay_persona,1
item_0001,roleplay_persona,0
```

`passed` is 0 or 1. JSON is accepted in the same shape, either as a bare list of records or under a `results` key. A single dimension produces the pooled result.

```bash
evalpower results.csv --threshold 0.85
evalpower results.csv --threshold 0.90 --confidence 0.99 --output report.md
evalpower results.csv --fail-on-indeterminate   # exits with 2 on an inconclusive result
evalpower results.csv --json --output report.json   # machine readable, for scripts and CI
```

`--json` includes category and pooled estimates, intervals, raw and adjusted verdicts, p-values and sample size estimates. With `--fail-on-indeterminate`, the CLI writes the report and exits with code 2 if any raw verdict is inconclusive.

The Python API exposes the same analysis.

```python
import pandas as pd
from evalpower import analyze, render_markdown, required_n

rows = pd.read_csv("results.csv", dtype={"item_id": str, "dimension": str}, keep_default_na=False)
analysis = analyze(rows, threshold=0.85)
print(render_markdown(analysis))

# Before you run anything: at an expected 90 percent pass rate against an
# 0.85 bar, one dimension needs 196 items. Twelve of them need 2,352.
required_n(0.90, 0.85)
```

## Limits

The pooled bound assumes independent items and a scoring plan fixed before observing outcomes. Correlations across IDs, missing scores that depend on performance, or dependence between the categories used for multiple testing require separate analysis. The tool cannot establish whether the items represent the underlying risk or whether the chosen threshold is appropriate.

## Tests

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

[Oracle tests](tests/test_oracle.py) compare interval and score calculations with statsmodels.

## License

MIT. See [LICENSE](LICENSE).
