# Tennis Player Fatigue State Prediction

## Objective

Predict a **synthetic physical fatigue state proxy** of a tennis player (Player 1) at the end
of a match, based on match statistics and contextual features. Because genuine RPE-based (Rating of Perceived Exertion) load monitoring and continuous GPS tracking data are not publicly available at scale, this challenge uses a carefully constructed programmatic target. The challenge evaluates a model's ability to approximate this complex proxy function across time.

| Class | Label              | Description                                                           |
| ----- | ------------------ | --------------------------------------------------------------------- |
| 0     | Fresh              | Performing at or near baseline. No fatigue indicators.                |
| 1     | Mild Fatigue       | Subtle decline in serving efficiency or error rate.                   |
| 2     | Significant Stress | Measurable performance degradation across multiple indicators.        |
| 3     | Critical Stress    | Severe synthetic stress state under the benchmark's label definition. |

---

## Inputs

- **train.csv** — ATP match records from 2005 to 2014 (inclusive). Contains all feature columns
  and the target column `fatigue_state`.
- **test.csv** — ATP match records from 2015 to 2016 (inclusive). Contains all feature columns
  but **no target column**.

---

## Output

Generate a file named **submission.csv** with exactly two columns:

| Column          | Type | Description                                           |
| --------------- | ---- | ----------------------------------------------------- |
| `match_id`      | int  | Unique match identifier (must match test.csv exactly) |
| `fatigue_state` | int  | Predicted class: 0, 1, 2, or 3                        |

---

## Submission Format

```
match_id,fatigue_state
10001,0
10002,2
10003,1
...
```

- Every `match_id` from test.csv must appear exactly once.
- `fatigue_state` must be an integer in {0, 1, 2, 3}.
- Row count must equal test.csv row count.

---

## Metric

**Severity-Weighted Macro F1 Score**

Each class F1 is multiplied by a severity weight reflecting injury risk and career impact (higher weights penalise missing fatigue states that precede injury withdrawals):

```
weights = {0: 1.0, 1: 1.5, 2: 2.5, 3: 4.0}
```

Misclassifying class 3 (Critical Stress) as class 0 (Fresh) is penalised most heavily.
The final score is the weighted average F1 across all 4 classes,
normalised by the sum of weights.

Higher is better. Maximum score = 1.0.

---

## Constraints

- **Forbidden columns**: Do not use `fatigue_state` from any source during inference.
- **Temporal constraint**: Train covers 2005–2014; test covers 2015–2016. Do not blend
  test-period data into training features.
- The `retirement_or_walkover` column in **train.csv** may be used as a feature. It is
  available in test.csv as well (it reflects whether the match ended abnormally, which
  is observable at match end before fatigue is formally assessed).
