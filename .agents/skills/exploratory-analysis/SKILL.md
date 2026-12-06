---
name: exploratory-analysis
description: 'Explore the training data to find patterns, drivers, segments and anomalies efficiently, and turn them into ranked, evidence-backed findings. Use when the user wants insight from data.'
---

# Exploratory analysis

Goal: the few findings that matter, each with evidence, in the least time. Work on the training portion only; the test set stays untouched.

## Order of work

1. **One variable at a time.** Histogram or bar chart for each column. Note shape, spikes, gaps, long tails.
2. **Each feature against the target.** Scatter or binned means for numeric features; group means or rates for categoricals; lines over time for dates.
3. **Pairs and combinations.** Correlation matrix as a first look. Correlation coefficients see only linear relations, so confirm with plots. Try ratios and combinations that mean something in the domain (per-unit, per-person, rates); these often relate to the target more strongly than the raw columns.
4. **Segments.** Compare the main relationships across groups, regions and time periods. A pattern that holds overall can reverse inside segments.
5. **Time.** Trend, seasonality, breaks, and whether the relationship with the target is stable over time.
6. **Geography or other structure**, if present: plot it in its natural layout.

## Fast route to signal

Fit a quick model as a map of where to look:

```python
from sklearn.ensemble import HistGradientBoostingRegressor  # or ...Classifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

X_tr, X_va, y_tr, y_va = train_test_split(X_train, y_train, test_size=0.25, random_state=0)
quick = HistGradientBoostingRegressor(random_state=0).fit(X_tr, y_tr)
print("validation R2:", round(quick.score(X_va, y_va), 3))
imp = permutation_importance(quick, X_va, y_va, n_repeats=5, random_state=0)
ranked = sorted(zip(X_va.columns, imp.importances_mean, imp.importances_std), key=lambda t: -t[1])
```

Then draw partial-dependence curves for the top features. Use this to prioritize the manual plots above. It is a guide to exploration, not a finding by itself:

- Permutation importance measures how much this fitted model relies on a feature. It does not say what would happen if the feature were removed and the model refitted, because other features can stand in for it.
- Correlated features share and hide importance.
- Partial dependence is misleading where features are strongly dependent.
- A validation score near chance means there is little predictable signal; say so early.

Categorical columns need numeric encoding for this quick fit; ordinal codes are enough here.

## Structure without a target

- **PCA.** Centre and scale first. Report variance explained per component and inspect loadings before naming a component.
- **Clustering.** Scale features and choose the dissimilarity deliberately; the result depends on it more than on the algorithm. Within-cluster dissimilarity always falls as the number of clusters rises, so cross-validation cannot pick the number. Use the purpose, the elbow in the curve or the gap statistic, and check that clusters reappear when you resample the data. Describe each cluster by how its features differ from the overall average.
- **Anomalies.** Isolation forest or a density model flags unusual rows; inspect them by hand before calling them errors.
- Nonlinear embeddings (t-SNE and similar) are for display; do not read distances or cluster sizes from them.

## Guard against false findings

- Scanning many features guarantees some strong-looking relationships by chance. Confirm each important finding on a held-back part of the training data or with a bootstrap interval.
- Small groups give noisy averages. Show group sizes next to group means.
- Averages hide distributions. Check medians and spread.
- Association is not cause. Say "is associated with" unless there was an experiment.
- Ask whether a strong predictor would be known at prediction time; if not, it is leakage, not insight.

## What counts as a finding

A finding changes what someone would do or believe. State each one as:

```
Claim:        (one sentence, plain language)
Evidence:     (number, table or chart; sample size)
Effect size:  (how much, in real units)
Confidence:   (high / medium / low, and why)
So what:      (consequence for the decision)
```

Rank findings by consequence, not by the order you found them. Three to seven is usually right. List separately: data defects that limit the analysis, and questions the data cannot answer.

## Efficiency

- Explore on a sample (stratified if the target is rare); confirm key numbers on the full training set.
- Time-box. Stop when new plots stop changing the list of findings.
- Save the code that produced each number so it can be rerun.
