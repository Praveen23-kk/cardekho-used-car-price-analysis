---
name: model-diagnostics
description: 'Diagnose and explain model behaviour: underfitting, overfitting, leakage, instability, drift, feature importance, partial dependence and error analysis. Use when a model underperforms, looks too good, or needs explaining.'
---

# Model diagnostics

Goal: name the cause, show the evidence, give the smallest fix.

## First three checks

1. Compare train, validation and test scores side by side with the dummy baseline.
2. Plot the learning curve (score against training-set size) and, for iterative models, the loss curves.
3. Re-run the leakage checklist in `validation-design`.

## Playbook

| Symptom | Likely cause | Action |
|---|---|---|
| Train error high | Underfitting, a bug, or poor optimization | Stronger model, better features, less regularization; for networks check learning rate and initialization |
| Train low, validation high | Overfitting | More data, simpler model, more regularization, early stopping |
| Validation good, test or production poor | Tuned to validation, leakage, or training data unlike production | Recheck splits and pipeline; use a train-dev set to separate overfitting from mismatch |
| Score too good to be true | Target leakage | Leakage checklist; inspect the top features |
| Barely beats the dummy | Little signal, wrong framing, or noisy labels | Check labels, revisit features and the question |
| Deeper network trains worse | Degradation | Residual connections, normalization |
| Loss NaN or exploding | Rate too high, bad initialization, bad inputs | Lower rate, warmup, gradient clipping, check for infinities |
| Loss flat from the start | Rate too low, dead units, wrong loss or labels | Overfit-one-batch test (`deep-learning`) |
| CV scores swing between folds | Small data; groups or time ignored | Grouped or time folds, repeated CV, report standard error |
| Fine-tuning varies by seed | Small dataset | Several restarts, lower rate, frozen features |
| Importance contradicts domain sense | Correlated features, leakage | Permutation on held-out data, permute groups together, partial dependence |
| Good average, bad for a segment | Under-represented or different group | Error analysis by segment; more data or separate handling |
| Live accuracy decays | The world changed | Monitor inputs, retrain on fresh data |

## Reading the bias-variance picture

- Both curves poor and close together: bias. More data will not help; more capacity or better features will.
- Large gap between train and validation: variance. More data helps; so does regularization.
- Learning curve still rising at the full sample: more data is worth collecting.
- Adding capacity past the classical optimum can still help heavily over-parameterized networks; test it rather than assume.

## Explaining a model

```python
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

imp = permutation_importance(model, X_val, y_val, n_repeats=10, random_state=0)
ranked = sorted(zip(X_val.columns, imp.importances_mean, imp.importances_std), key=lambda t: -t[1])

# partial dependence needs float columns; cast integer-coded features before fitting the model
PartialDependenceDisplay.from_estimator(model, X_val, features=[ranked[0][0], ranked[1][0]])
```

Read with care:

- **Split-gain importance** (trees) adds up the improvement from each split on a feature. Fast, computed on training data.
- **Permutation importance** shuffles one feature on held-out data and measures the drop. It shows reliance of this fitted model, not what a refitted model would do without the feature; other features can act as stand-ins.
- Correlated features divide importance among themselves. Permute them as a group to see their joint weight.
- **Partial dependence** averages predictions over the other features. It misleads where features are strongly dependent, because it evaluates combinations that never occur.
- Linear coefficients are comparable only on scaled inputs and describe association given the other features.
- None of these establish cause.

## Error analysis

1. Collect the worst errors on validation data. Read a sample by hand.
2. Group errors by segment, time, feature ranges and data source; compute the metric per group with group sizes.
3. Plot residuals against predictions and against each key feature. Curves mean missing structure; funnels mean non-constant noise.
4. For classifiers: confusion matrix, then the precision-recall trade-off across thresholds. Check whether predicted probabilities match observed rates.
5. Sort findings by how much error each explains. Fix the largest first.
6. Suspect labels: many "errors" are labelling mistakes.

## Comparing two models

- Use the same folds for both and compare fold by fold.
- A difference smaller than the standard error across folds is not a difference.
- For classifiers on one test set, compare the cases where the two models disagree.

## Output: diagnosis

```
Symptom:
Evidence:            (scores, curves, segment table)
Cause:               (most likely; alternatives ruled out and how)
Fix:                 (smallest change)
Expected effect:     (what should move, by roughly how much)
How to verify:
```
