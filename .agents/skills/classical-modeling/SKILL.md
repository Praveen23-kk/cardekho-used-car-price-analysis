---
name: classical-modeling
description: 'Choose, fit and tune classical models: regularized linear models, trees, random forests, gradient boosting, SVM, nearest neighbours, clustering and PCA. Use for tabular prediction and unsupervised structure.'
---

# Classical modelling

Goal: the simplest model that meets the need, chosen by fair comparison.

## Baseline ladder (always climb in order)

1. **Dummy:** mean or median, majority class, last value. This is the floor.
2. **Regularized linear:** ridge or lasso regression, logistic regression.
3. **Tree ensemble with near-default settings:** random forest or gradient boosting.
4. Only then tune, stack or go deeper.

Record every rung with score ± standard error. A complex model must beat the simpler rung by more than the noise.

## Choosing a model

| Situation | Start with | Notes |
|---|---|---|
| Tabular, mixed types, messy | Gradient-boosted trees | Closest to an off-the-shelf method |
| Small data, or explanation required | Ridge, lasso, logistic regression, additive models, a small tree | |
| Many more features than rows | Heavily regularized linear models | Less fitting is better in this regime |
| Few features truly matter | Lasso | Bet on sparsity: no method does well in dense high-dimensional problems, so prefer one that does well when the truth is sparse |
| Many correlated, weak features | Ridge or elastic net | |
| Smooth nonlinear effects, explanation needed | Additive models, splines | |
| Low-dimensional, complex boundary, moderate N | SVM with a kernel, k-nearest neighbours | Scale inputs |
| Time series | Naive and ARMA-type baselines, then boosted trees on lag features | |
| Segmentation | k-means, Gaussian mixtures, hierarchical, DBSCAN | |
| Anomalies | Isolation forest, mixture density | |

**Method traits** (after ESL Table 10.1):

| Trait | Neural nets | SVM | Trees | k-NN, kernels |
|---|---|---|---|---|
| Mixed data types | poor | poor | good | poor |
| Missing values | poor | poor | good | good |
| Outliers in inputs | poor | poor | good | good |
| Unaffected by monotone input transforms | no | no | yes | no |
| Scales to large N | poor | poor | good | poor |
| Irrelevant inputs | poor | poor | good | poor |
| Learns linear combinations of features | good | good | poor | fair |
| Interpretability | poor | poor | fair | poor |
| Predictive power | good | good | poor (single tree) | good |

Boosting and bagging exist to fix the last row for trees while keeping most of the rest.

## Linear models

- **Ridge** shrinks all coefficients toward zero; stable with correlated features.
- **Lasso** shrinks and sets some coefficients exactly to zero; gives selection. Among correlated features it picks somewhat arbitrarily.
- **Elastic net** mixes both.
- Scale inputs first. Tune the penalty by cross-validation; apply the one-standard-error rule.
- Logistic regression outputs class probabilities; add the same penalties.
- Coefficients describe association given the other features, not causal effect.

## Trees and ensembles

- **Single tree.** Readable when small. Unstable: small data changes give a different tree. Control depth and minimum leaf size.
- **Random forest.** Many deep trees on bootstrap samples, each split choosing among a random subset of m features. Defaults: m ≈ √p for classification, p/3 for regression.
  - Out-of-bag error is close to leave-one-out cross-validation at no extra cost.
  - Adding trees does not cause overfitting; stop when out-of-bag error flattens.
  - With many noise features and small m, relevant features are rarely offered and accuracy falls. Raise m.
- **Gradient boosting.** Small trees added one after another, each fitting what remains.
  - Tree size: about 4–8 leaves usually works.
  - Learning rate below 0.1, and choose the number of trees by early stopping on validation data. Smaller rates need more trees and tend to test better.
  - Subsample about half the rows per tree for speed and often accuracy.
  - Loss: deviance for classification; squared error, or Huber when the target has outliers.
- Boosting tends to edge out random forests when few features matter; random forests are easier to run well with no tuning.

```python
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

rf = RandomForestClassifier(n_estimators=500, oob_score=True, n_jobs=-1, random_state=0).fit(X, y)
print("OOB accuracy:", round(rf.oob_score_, 3))

gb = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=8, max_iter=2000,
                                    early_stopping=True, validation_fraction=0.15,
                                    n_iter_no_change=30, random_state=0).fit(X, y)
print("trees used:", gb.n_iter_)
```

## Tuning

- Tune the few settings that matter most first: regularization strength (linear); learning rate, tree count and tree size (boosting); m and leaf size (forest).
- Random search over wide log-scale ranges before any fine grid.
- All tuning uses validation folds only. Report the tuned model's score from an outer loop or the untouched test set.
- Combining different good models (averaging, stacking) usually gains a little; do it last.

## Clustering

- Scale features. Choose the dissimilarity deliberately; it matters more than the algorithm.
- **k-means:** fast; assumes roughly round, similar-sized clusters; run several starts.
- **k-medoids:** more robust; works with any dissimilarity.
- **Gaussian mixture:** soft assignments; clusters can be elongated.
- **Hierarchical:** gives a tree of merges; no need to fix the number first.
- **DBSCAN:** arbitrary shapes and noise points; needs a density setting.
- Number of clusters: cross-validation cannot choose it, since within-cluster dissimilarity always falls as the number rises. Use the purpose, the elbow, or the gap statistic. Check stability under resampling.

## PCA

Centre and scale. Keep enough components for the variance you need (inspect the curve). Components are linear combinations; read the loadings before naming them.

## Output: model comparison

```
| Model | Key settings | CV metric ± SE | Train metric | Fit time | Notes |
Chosen model and why (one-standard-error rule applied?):
What it relies on:   (top features, direction)
Known weaknesses:    (segments, ranges, data limits)
```

Hand unexplained behaviour to `model-diagnostics`.
