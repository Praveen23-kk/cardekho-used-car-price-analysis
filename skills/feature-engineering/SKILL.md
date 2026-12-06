---
name: feature-engineering
description: 'Prepare inputs for modelling: missing values, scaling, transforms, categorical encoding, feature creation and selection, all inside one leak-free pipeline. Use before fitting models.'
---

# Feature engineering

Goal: inputs the model can use, produced by one pipeline object that is refitted inside every validation fold.

## Rule zero

Every step that learns from data (imputer, scaler, encoder, selector) is fitted on training rows only. Put all steps and the model in one pipeline and hand that to cross-validation.

## Missing values

Start from the mechanism recorded by `data-profiling`.

| Option | Use when |
|---|---|
| Drop rows | Few rows affected and missing completely at random |
| Let the learner handle it | Tree-based models with native missing-value support |
| Median or mean (most frequent for categoricals) | Simple default for other learners |
| Model-based imputation from other features | Features are moderately dependent on each other; a flexible imputer is fine even if the final model is linear |
| Multiple imputation | The uncertainty from imputing matters to the conclusion |
| Add a missing indicator | Missingness may carry information |

Imputed values are guesses. Treating them as observed understates uncertainty.

## Scaling

- **Needed:** penalized linear models, SVMs, k-nearest neighbours, k-means, PCA, neural networks.
- **Not needed:** tree-based models. Trees are unaffected by any monotone transform of an input.
- Standardize (zero mean, unit variance) by default. Min-max when a bounded range is required.

## Shape

- Long right tails: log or square-root, or bucket by quantile. Do this before scaling.
- Outliers in inputs: trees are robust; distance-based and linear methods are not.
- Outliers in the target: squared-error loss is sensitive. Use absolute or Huber loss, or transform the target.
- Multi-modal features: bucketing, or a similarity feature to each mode.

## Categoricals

- Low cardinality: one-hot. Make unseen categories safe at prediction time.
- High cardinality: learned embeddings (networks), hashing, or grouping rare levels.
- Ordered categories: ordinal codes.
- Target-based encodings must be fitted inside folds; otherwise they leak.

## Creating and choosing features

- Ratios, rates and differences that mean something in the domain often beat raw columns.
- Dates: parts (hour, weekday, month), time since an event, lags and rolling aggregates that look backward only.
- Text and images: use a pretrained network's representation (see `deep-learning`).
- A few relevant features usually beat many irrelevant ones. Irrelevant inputs hurt nearest-neighbour, kernel and neural methods most; trees and lasso are more tolerant.
- Selection that uses the target (univariate screening, model-based selection) belongs inside the pipeline.
- **High dimensions.** As dimensions grow, neighbourhoods empty out and local methods need exponentially more data. When features far outnumber rows, fit less: strong regularization, simple models.
- Dimension reduction (PCA) before a model can speed training and sometimes helps; check on validation.

## Pipeline template

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
import numpy as np

log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")

pre = ColumnTransformer([
    ("num",  make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
    ("tail", make_pipeline(SimpleImputer(strategy="median"), log, StandardScaler()), skewed_cols),
    ("cat",  make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(handle_unknown="ignore")), cat_cols),
], remainder="drop")
# model = make_pipeline(pre, estimator)  -> pass `model` to cross-validation
```

## Output

```
Pipeline object:      (steps in order)
Features created:     (name: definition, why)
Features dropped:     (name: reason)
Leakage review:       each feature available at prediction time? yes/no
Open questions:
```
