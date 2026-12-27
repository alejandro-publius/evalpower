# Four scores per item

A grading job gives every response four scores. Suppose 28 of 30 responses
pass all four categories and two fail all four. The report contains 112 passes
out of 120. Did the grader collect enough evidence to clear an 85% threshold?

~~~python
import pandas as pd
from evalpower import analyze, render_markdown

rows = [
    (str(i), category, int(i < 28))
    for i in range(30)
    for category in ("recall", "precision", "specificity", "faithfulness")
]
frame = pd.DataFrame(rows, columns=["item_id", "dimension", "passed"])
report = analyze(frame)
print(render_markdown(report))
~~~

| Calculation | Lower 95% endpoint | Verdict |
| --- | ---: | --- |
| Treat all 120 scores as independent (Wilson) | 87.39% | PASS |
| One score per response in this identical-copy example (Wilson) | 78.68% | INDETERMINATE |
| Allow arbitrary dependence within responses (Hoeffding) | 68.54% | INDETERMINATE |

Here each category reuses the same 30 observations. The second row works
because all four scores on each item are identical by construction. The third
works even if the scores disagree. Its extra conservatism matters. A wider
interval reflects both the unit of analysis and the method.

## How the bound works

Fix the items and how many scores each contributes before seeing outcomes.
Let item *i* contribute *mᵢ* binary outcomes, with *N* scores in all. The
item's pass total falls between zero and *mᵢ*. If items are independent,
Hoeffding's inequality bounds the deviation of the total from its expectation.
Dividing by *N* yields a two-sided interval around the usual pooled rate.

~~~text
effective_items = N² / sum(mᵢ²)
half_width = sqrt(log(2 / (1 − confidence)) / (2 × effective_items))
~~~

Clip the result to [0, 1]. Equal-sized clusters give the number of unique
items. With unequal cluster sizes the target still weights each score
equally. An item that contributes more scores has more influence. This is
a finite-sample bound. It does not estimate the correlation from the data.

Repeated IDs across categories trigger this bound for the pooled decision.
The raw Wilson and bootstrap intervals remain visible for comparison.
The JSON fields `aggregate_method`, `aggregate_interval` and
`aggregate_verdict` specify the decision used by `--fail-on-indeterminate`.
Unique IDs retain the original behavior.

Give a response the same ID wherever it is graded. Use distinct IDs for
unrelated items whose numbering restarts in each category. A missing or
blank ID is rejected. Avoid assigning a fresh ID to every row of a reused
response. Items with a common source can remain dependent even under unique
IDs. If the number of scores depends on earlier outcomes, this fixed-design
bound does not cover the sampling process.
