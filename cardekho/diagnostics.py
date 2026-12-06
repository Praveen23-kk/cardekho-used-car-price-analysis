"""Check the selected model on development fold 1 at several training sizes."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from .data import OUTPUT_DIR, SEED, TARGET, load_study, training_folds
from .model import RAW, candidates


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = json.loads((OUTPUT_DIR / "model_stats.json").read_text(encoding="utf-8"))
    data, all_groups, train, _ = load_study()
    dev = data.iloc[train]
    groups = all_groups.iloc[train]
    fit, valid = training_folds(groups)[0]
    valid_rows = dev.iloc[valid]
    group_order = np.random.default_rng(SEED).permutation(groups.iloc[fit].unique())
    model = candidates()[stats["selected"]]
    curve = []
    for fraction in (0.25, 0.5, 1.0):
        group_count = round(len(group_order) * fraction)
        sample = dev.loc[groups.isin(group_order[:group_count])]
        fitted = clone(model).fit(sample[RAW], sample[TARGET])
        error = [mean_absolute_error(part[TARGET], fitted.predict(part[RAW]))
                 for part in (sample, valid_rows)]
        curve.append((len(sample), *error))
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3), layout="constrained")
    points = np.array(curve)
    for i, label in ((1, "Fit"), (2, "Validation")):
        axes[0].plot(points[:, 0], points[:, i] / 100000, "o-", label=label)
    axes[0].set_xlabel("Development training rows")
    axes[0].set_ylabel("Mean absolute error (₹ lakh)")
    axes[0].set_title("Error by training size")
    print("Learning curve (rows, train MAE, validation MAE):", curve)
    # For a boosted-tree winner, inspect the progression of the same fitted
    # booster. No model settings change in response to these diagnostic points.
    name = stats["selected"]
    if "XGBoost" in name or "Boosting" in name:
        estimator = fitted[-1].regressor_
        n = estimator.n_estimators
        checkpoints = sorted({max(1, int(f*n)) for f in [0.05, 0.15, 0.33, 0.67, 1.0]})
        for label, frame in (("Fit", sample), ("Validation", valid_rows)):
            X = fitted[:-1].transform(frame[RAW])
            errors = [mean_absolute_error(frame[TARGET],
                      np.exp(estimator.predict(X, iteration_range=(0, k))))
                      for k in checkpoints]
            axes[1].plot(checkpoints, np.array(errors) / 100000, "o-", label=label)
        axes[1].set_xlabel("Boosting rounds")
        axes[1].set_title("Error by boosting round")
    else:
        axes[1].set_visible(False)
    for ax in axes:
        if ax.get_visible():
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.18)
            ax.legend(frameon=False)
    fig.savefig(OUTPUT_DIR / "cardekho_model_diagnostics.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
