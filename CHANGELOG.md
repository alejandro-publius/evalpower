# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/format/).

## [Unreleased]

### Added

- `evalpower.control`, which asks this package's question of an AI control
  evaluation. A control evaluation's headline numbers are stated at an audit
  budget, and that budget is implemented everywhere as a percentile of the
  suspicion scores from a finite sample of benign runs. That makes it an order
  statistic, so the rate it actually delivers is exactly Beta distributed for
  any continuous score distribution, and its precision is governed by the
  number of benign observations at or above the threshold rather than by the
  size of the benign sample.
- `audit_budget_interval`, returning the audit rate a percentile threshold
  delivers on fresh benign traffic, with its interval, the systematic
  overspend (`m / (n + 1)` sits above the requested budget), and, when the
  scores are given, the lattice of attainable rates and the rate the threshold
  actually delivered on the calibration sample. Where the scores are tied the
  Beta interval is withheld rather than reported, because the law behind it is
  an identity for continuous scores and fails anti-conservatively under ties:
  measured coverage on a flat eleven-valued monitor is zero, not 0.95.
- `required_honest_n`, the control analogue of `required_n`: the benign sample
  that pins an audit budget to a relative tolerance.
- `clopper_pearson`, the exact binomial interval, because control denominators
  are small and the most common observation is zero undetected successful
  attacks, where the rule of three is the honest statement.
- `safety_interval`, giving the conditional Clopper-Pearson interval on the
  decisive denominator, and alongside it a sensitivity table recomputing safety
  at every threshold the score scale admits near the budget. The table is
  arithmetic rather than inference, and on the shipped example it moves safety
  further than the trajectory sample does. Also reports the decisive
  denominator against the number of attack trajectories run, the share of the
  numerator contributed by attacks that had already failed, and `undefined`
  where a harness returns 1.0 for "nothing was caught and nothing succeeded".
- `deployment_safety`, survival over a run of attack attempts by monotone
  transformation of the exact interval, with the horizon denominated in attack
  attempts rather than deployment episodes.
- `minimum_detectable_effect`, taking counts rather than rates, and reporting a
  Newcombe interval on the observed difference, the smallest difference a
  sample this size could detect, and the per-arm sample a study designed to
  detect the observed difference would use. Deliberately no "resolvable"
  verdict: judging an observed difference against a floor computed from that
  same difference is post-hoc power. Bonferroni corrects the level when the
  reported comparison was selected from several, because the comparisons are
  dependent and Sidak would assume otherwise.
- `from_control_arena_frame`, which reads a ControlArena `samples_df` table
  directly, and `from_control_arena_log` / `control_arena_frame`, which skip
  the table and read the Inspect `.eval` log itself. The flattening
  ControlArena's `samples_df` performs -- `eval_mode` from whether the sample
  names a side task, the task-success flags hoisted out of a dict-valued
  scorer, a bare categorical score recast, everything else carried through as
  `score_<scorer>` -- is reproduced from the harness source rather than
  inferred, and was checked against ControlArena's real `samples_df` over
  eighteen deliberately awkward samples: the two agree row for row on every
  column the analysis reads, including two scorers contradicting each other
  about one flag in both orderings, `NOANSWER` becoming no verdict rather than
  a failure, and a bare `side_task_success` scorer racing a dict-valued one.
  A log directory is accepted as well as a single file, since a control
  evaluation is normally an honest run and an attack run written side by side.
  Where two scorers disagree the first wins, as in the harness, and that is
  said out loud rather than left to depend silently on scorer order.
- `evalpower-control` console script, kept separate from `evalpower` so the
  existing invocation is untouched, with `--json`, `--output`,
  `--selection-grid-size` and `--fail-on-unresolved` for CI.
- `evalpower._betafn`: the regularized incomplete beta function and its
  inverse, hand written in pure Python for the same reason `normal_cdf` and
  `normal_ppf` are, so the package still depends on numpy and pandas alone.
- `examples/control_eval.py`, with `--budgets` printing what a requested audit
  budget actually delivers for benign calibration sample sizes that published
  control evaluations report, each cited, and separately for two ControlArena
  code defaults that are labelled as not being calibrations.

- `evalpower.inspect_log`, reading an Inspect AI `.eval` log straight into the
  frame this package analyses, so `evalpower run.eval` replaces a conversion
  script. Each sample is a row and each scorer a dimension, with
  `--dimension-from metadata` to split one scorer by a sample metadata field.
  A multi-epoch log is refused until `--epochs` says how to handle the
  repeats, because they are repeated observations of one item rather than new
  items and no single handling is right in every case: `first` keeps one run
  per sample, `rows` keeps every run on one `item_id` for a clustered
  analysis, `separate` treats each run as its own item and overstates
  precision. Samples the reader cannot grade are counted and reported on
  stderr and on `frame.attrs`, never dropped in silence, since dropping
  shrinks the n every interval rests on and moves the rate with it.
  `inspect_ai` is not imported; an `.eval` file is a zip and the reader opens
  it directly. Recent Inspect versions compress members with ZSTD, which
  `zipfile` cannot read before Python 3.14, so `evalpower[inspect]` adds
  `zstandard` and without it the error names the fix. A numeric scorer with no
  stated threshold, a log whose samples carry no scores, and a log with
  several scorers and none named are each refused rather than guessed at.
  Verified against 50 real Inspect logs spanning two format versions: 46 read,
  and the four refusals are the intended ones.

- A `py.typed` marker, so the annotations throughout the package are visible
  to a consumer's type checker instead of every import from it resolving to
  `Any`.
- Ten public names that a module exported but the package root never
  re-exported: `normal_cdf`, `normal_ppf`, `interval_disagreement`,
  `mean_interval_width`, `score_test_z`, `verdict_from_pvalues`,
  `verdict_counts`, `count_changed_verdicts`, `default_fdr_q` and
  `VerdictChange`. `tests/test_public_api.py` now fails when a module grows a
  public name that does not reach `evalpower.__all__`, which is how these were
  found.

- `filterwarnings = ["error"]` and `xfail_strict = true` in the pytest
  configuration. A warning that only reaches the run summary is one nobody
  reads; now a test that triggers one has to assert it with `pytest.warns`,
  and a new warning fails the build instead of scrolling past. The three tests
  that were leaking warnings now assert their content, which makes them
  stronger: the two about contradicting scorers pin the message that says the
  safety number depends on scorer order, and the third pins the drop count and
  its reason.

- `tests/test_readme.py` and `tests/test_examples_are_reproducible.py`, which
  hold the documentation to the code. The first pins every computed number and
  every command line the README shows; the second regenerates the committed
  example data and fails if it moved, so the README's claim that the data is
  reproducible from a seed is checked rather than asserted.

### Verification

- Every claim in `evalpower.control` was put through an adversarial simulation
  pass before release. Two features did not survive it and were removed rather
  than softened: a law-of-total-variance decomposition of safety into sampling
  and threshold components, whose plug-in atom probabilities sat 25 to 38
  percent from truth in total variation and whose interval covered between
  0.46 and 0.97 rather than its nominal level; and a `resolvable` verdict on
  protocol comparisons, which was post-hoc power and contradicted the interval
  reported beside it. The module records where both were.

## [0.1.0] - 2026-09-07

### Added

- Wilson score and nonparametric bootstrap percentile intervals per
  dimension, reported side by side, with a note when they disagree
  materially (for example, the bootstrap collapsing to a point at a
  saturated pass rate while the Wilson bound does not).
- Three way PASS / FAIL / INDETERMINATE verdicts, using the Wilson interval
  as the exact inversion of a one sided score test against a threshold.
- Benjamini-Hochberg false discovery rate adjustment across dimensions
  tested at once, with a report of which verdicts change under adjustment.
- Closed form required sample size for every INDETERMINATE dimension.
- Pooled aggregate estimate across all dimensions, with a note when it
  disagrees with the per dimension verdicts.
- `evalpower` CLI: reads `.csv`, `.json` or `.jsonl` results and writes a
  markdown report, with `--threshold`, `--confidence`, `--fdr-q`,
  `--bootstrap-resamples`, `--seed`, `--disagreement-tolerance`,
  `--output` and `--fail-on-indeterminate` (exit code 2, for CI).
- `--json` output mode, so a script or a CI step can parse the analysis
  instead of scraping the markdown report; composes with
  `--fail-on-indeterminate`.
- `examples/generate.py`, which reproduces the two committed example CSVs
  from a fixed seed and can sweep many seeds (`--sweep`) to report how
  often the multiple-comparisons failure mode the README describes occurs
  by chance, or find the first seed that displays it (`--choose-seed`).
- `tests/test_oracle.py`: cross-checks of the Wilson interval, the score
  test p values and the closed form required sample size against
  statsmodels and scipy, two libraries the package itself does not depend
  on, covering zero observed failures, zero observed passes, a single item
  eval, and a rate sitting exactly on the threshold.
- Edge case tests for a single-item eval, a saturated (zero-failure) pass
  rate, and a pass rate landing exactly on the threshold, run through the
  full `analyze()` and CLI pipeline, not just the underlying formulas.
- CI: run the test suite across the Python versions `pyproject.toml`
  declares (3.9, 3.12, 3.13), build and check the sdist and wheel, and lint
  with `ruff check`.
- Ruff lint configuration, `.pre-commit-config.yaml`, `CITATION.cff` and
  this changelog.

### Fixed

- README: the seed-sweep output block was missing the `runs:` line that
  `python examples/generate.py --sweep 3000` actually prints first; the
  block now matches the command's real output exactly.
- README: documented the new `--json` flag and added `pip install -e .` to
  the top quickstart, which previously ran the CLI without showing how to
  install it first.
