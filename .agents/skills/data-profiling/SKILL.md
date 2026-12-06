---
name: data-profiling
description: 'Frame the problem and profile a new dataset: grain, types, quality defects, missingness mechanism. Use first whenever data is handed over or the task is unclear.'
---

# Data profiling

Goal: know what the data is and what question it can answer, in a few minutes, before any modelling.

## 1. Frame

Settle these. Ask at most three questions; otherwise write assumptions down and proceed.

- What decision or question does the result serve? Who uses it, and how (one-off report, recurring score, live prediction)?
- What does one row represent? Is there a target column?
- Is there an existing solution or rule of thumb? Its performance is the reference to beat.
- Task type: regression, classification, ranking, forecasting, clustering, anomaly detection.
- One primary metric tied to the decision (hand the detailed choice to `validation-design`).
- Check the assumption about how the output will be consumed. If a downstream system only needs categories, a regression is the wrong framing.

## 2. Profile (facts only)

```python
import pandas as pd

def profile(df: pd.DataFrame, key=None) -> pd.DataFrame:
    print(f"rows={len(df):,} cols={df.shape[1]} mem={df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    print(f"duplicate rows={df.duplicated().sum():,}")
    if key is not None:
        print(f"key unique={df[key].is_unique if isinstance(key, str) else not df.duplicated(key).any()}")
    out = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_pct": (df.isna().mean() * 100).round(2),
        "n_unique": df.nunique(dropna=True),
    })
    num = df.select_dtypes("number")
    if not num.empty:
        q = num.quantile([0, .01, .5, .99, 1]).T
        q.columns = ["min", "p1", "median", "p99", "max"]
        out = out.join(q)
        out["skew"] = num.skew()
    out["top_value"] = df.apply(lambda s: s.mode(dropna=True).iloc[0] if s.notna().any() else None)
    out["top_share_pct"] = df.apply(lambda s: s.value_counts(normalize=True, dropna=True).iloc[0] * 100
                                    if s.notna().any() else None).round(1)
    return out
```

Also record: date range and gaps, the unit of each numeric column, and how each field was collected.

**Large data.** Read only the columns you need. Profile a random or stratified sample first. Convert to a columnar format once and reuse it. If it does not fit in memory, process in chunks or hand the question to `data-pipelines`.

## 3. Quality audit

Look for each of these and note what you find:

- Impossible values and sentinels (negative ages, 9999, empty strings standing for missing).
- Piles of values at a maximum or minimum. This usually means the field was capped. A capped target is serious: the model will learn the cap. Either obtain true values or remove those rows from training and testing.
- Fields that were preprocessed upstream (scaled, bucketed, anonymized). Find out how.
- Features on very different scales.
- Long-tailed distributions (large skew, p99 far from the median).
- Constant columns, ID-like columns (unique per row), free text.
- Categoricals with many levels or with inconsistent spelling.
- Label quality: who or what produced the target, and how reliable is it?
- Representativeness: does the sample cover the cases the result will be applied to? A large sample collected in a biased way is still biased; so is one where only some people responded.

## 4. Missingness

Before imputing anything, decide why values are missing.

- **Completely at random:** missingness is unrelated to any data. Safe to impute or drop.
- **At random given observed data:** missingness depends on other observed columns. Model-based imputation can work.
- **Not at random:** missingness depends on the missing value itself (a measurement skipped because the case was severe). Imputation can distort the picture; treat missingness as information.

Diagnostic: add a "missing" category or indicator and check whether it predicts the target. If it does, keep the indicator as a feature.

The collection process usually tells you more about the mechanism than the data does. Ask.

## Output: data card

```
Source / period:
Grain (one row =):            Key unique: yes/no
Rows x columns:               Duplicates:
Target:                       Task type:
Columns by type:              numeric / categorical / datetime / text / id
Missingness:                  (column: %, suspected mechanism)
Defects found:                (caps, sentinels, scale, skew, label issues)
Representativeness concerns:
Assumptions made:
```

Hand the data card to the orchestrator. Do not explore relationships with the target yet; the split comes first.
