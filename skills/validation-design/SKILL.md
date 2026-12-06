---
name: validation-design
description: 'Design the train/validation/test split, pick metrics, run cross-validation correctly and check for leakage. Use before any modelling and whenever a score looks wrong.'
---

# Validation design

Goal: a score you can trust. Decide the split and the metric before fitting anything.

## Why

- Training error is optimistic. The gap to true error grows with model flexibility and shrinks with more data.
- For squared loss, expected test error = irreducible noise + bias² + variance. More data lowers variance; more capacity lowers bias and raises variance.
- Very over-parameterized networks can show test error falling a second time as capacity grows (double descent). Choose capacity by validation, not by rules about parameter counts.
- No model is best a priori. Comparing candidates fairly is the only way to choose.

## 1. Split

Three roles: train to fit, validation to choose, test to report. Choosing anything on the test set makes its score optimistic.

| Data situation | Split |
|---|---|
| Large, independent rows | Random 80/20; with millions of rows a 1% test set is enough |
| Small or imbalanced | Stratify on the target, or on a binned version of the most important feature; keep strata few and large |
| Repeated entities (users, patients, devices) | Split by group so no entity is on both sides |
| Time-ordered | Train on the past, test on the future |
| Dataset will be refreshed | Assign by hash of a stable ID so the test set never changes |
| Training source differs from production | Validation and test from production-like data only; hold out a train-dev slice of the training source |

Remove duplicates and near-duplicates across the split. Save the split indices and the seed.

```python
from zlib import crc32
from sklearn.model_selection import train_test_split, GroupShuffleSplit

# random, stratified
train, test = train_test_split(df, test_size=0.2, stratify=df["target"], random_state=42)

# by group
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df, groups=df["user_id"]))

# stable under data refresh
def in_test(identifier, ratio=0.2):
    return crc32(str(identifier).encode()) / 2**32 < ratio
is_test = df["record_id"].map(in_test)

# by time
cutoff = df["date"].quantile(0.8)
train, test = df[df["date"] <= cutoff], df[df["date"] > cutoff]
```

**Train-dev logic.** Poor score on train-dev means overfitting. Good on train-dev but poor on validation means the training source does not match production.

## 2. Metric

| Task | Default | Use instead when |
|---|---|---|
| Regression | RMSE | MAE if outliers are common; RMSE weights large errors more heavily |
| Balanced classification | Accuracy, log loss | |
| Imbalanced or cost-sensitive | Precision, recall, PR curve | ROC AUC when classes are not extremely skewed |
| Ranking, retrieval | Precision@k, mAP, NDCG | |
| Forecasting | Error relative to a naive last-value or seasonal baseline | |
| Clustering | Stability under resampling; usefulness for the stated purpose | |

One primary metric decides. Secondary metrics guard against side effects.

## 3. Cross-validation

- K = 5 or 10 is the standard compromise. Leave-one-out has low bias but high variance and high cost.
- If the learning curve is still steep at your sample size, K-fold overestimates error, because each fold trains on less data.
- Report the mean and the standard error across folds. On small data the spread is large.
- **One-standard-error rule:** choose the simplest model whose CV error is within one standard error of the best.
- Use grouped or time-ordered folds when the split is grouped or time-ordered.
- After choosing settings by CV, refit on all training data.
- Bootstrap resampling gives an interval for almost any statistic, including the final test metric.

### The wrong and the right way

Wrong: select features (or scale, impute, encode, tune) using all rows, then cross-validate only the model.

Right: every step that uses the labels, or is fitted to data, is repeated inside each fold on that fold's training part only.

Scale of the error, from *The Elements of Statistical Learning*: 50 samples, 5,000 predictors that were pure noise, the 100 most correlated with the label chosen up front. Cross-validating only the classifier reported about 3% error. The true error was 50%.

Exception: screening that does not use the labels (for example dropping low-variance columns) may be done before folding.

In practice: put all preprocessing and the model in one pipeline object and pass that object to the cross-validation routine.

## 4. Leakage checklist

- Was any statistic (mean, scaler, encoder, selected-feature list, vocabulary) computed on all data before splitting?
- Does any feature contain information created after the prediction moment?
- Is any feature a proxy or rewrite of the target?
- Do rows from the same entity sit on both sides of the split?
- Are there duplicates or near-duplicates across the split?
- Was the test set used for any decision, including by eye?
- For time data, does any window or aggregate reach into the future?

A score that looks too good is leakage until shown otherwise.

## Output: validation plan

```
Split method / sizes / seed / keys:
Primary metric:               Secondary:
CV scheme:                    (K, grouped/time, repeats)
Reference to beat:            (dummy baseline, existing solution)
Leakage checklist:            pass / fail (items)
Test set policy:              scored once, at the end
```
