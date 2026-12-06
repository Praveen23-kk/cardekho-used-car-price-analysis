"""Compare price models and score the selected pipeline on the fixed holdout."""
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .data import OUTPUT_DIR, SEED, TARGET, load_study, training_folds
from .features import listing_features

AGE = ["vehicle_age"]
USAGE = ["vehicle_age", "km_per_year"]
NUMERIC = ["vehicle_age", "km_per_year", "km_driven", "mileage", "engine", "max_power", "seats"]
CATEGORIES = ["brand", "model", "fuel_type", "transmission_type", "seller_type"]
RAW = [name for name in NUMERIC + CATEGORIES if name != "km_per_year"]



def price_pipeline(model, numbers, categories=(), linear=False, log_target=True):
    num_steps = [SimpleImputer(strategy="median")]
    if linear:
        num_steps.extend([FunctionTransformer(np.log1p), StandardScaler()])
    transformers = [("numeric", make_pipeline(*num_steps), numbers)]
    if categories:
        transformers.append(("categories", OneHotEncoder(handle_unknown="ignore"), list(categories)))
    preprocess = ColumnTransformer(transformers)
    regressor = (TransformedTargetRegressor(regressor=model, func=np.log, inverse_func=np.exp)
                 if log_target else model)
    return make_pipeline(FunctionTransformer(listing_features), preprocess, regressor)


def boost(depth):
    return XGBRegressor(n_estimators=600, learning_rate=0.055, max_depth=depth,
                        min_child_weight=3, subsample=0.9, colsample_bytree=0.9,
                        tree_method="hist", n_jobs=3, random_state=SEED)


def candidates():
    # Execution order follows the baseline ladder. Simplicity order is recorded
    # separately to prefer shallow boosting to an unrestricted random forest.
    return {
        "Median baseline": DummyRegressor(strategy="median"),
        "Ridge, age only": price_pipeline(Ridge(alpha=2, solver="lsqr"), AGE, linear=True),
        "Ridge, age + km/year": price_pipeline(Ridge(alpha=2, solver="lsqr"), USAGE, linear=True),
        "Ridge, full listing": price_pipeline(Ridge(alpha=2, solver="lsqr"), NUMERIC, CATEGORIES, linear=True),
        "Boosting, age + km/year": price_pipeline(boost(3), USAGE),
        "Random forest, full listing": price_pipeline(RandomForestRegressor(
            n_estimators=160, min_samples_leaf=2, max_features=0.8, n_jobs=1, random_state=SEED
        ), NUMERIC, CATEGORIES),
        **{f"XGBoost depth {depth}, full listing": price_pipeline(boost(depth), NUMERIC, CATEGORIES)
           for depth in [3, 5, 7]}
    }


SIMPLICITY = [
    "Median baseline", "Ridge, age only", "Ridge, age + km/year", "Ridge, full listing",
    "Boosting, age + km/year", "XGBoost depth 3, full listing",
    "XGBoost depth 5, full listing", "XGBoost depth 7, full listing", "Random forest, full listing"
]


def score_candidates(models, features, prices, folds):
    scores = {}
    for name, prototype in models.items():
        started = perf_counter()
        errors = []
        for fit, validate in folds:
            model = clone(prototype).fit(features.iloc[fit], prices.iloc[fit])
            pred = model.predict(features.iloc[validate])
            errors.append(float(mean_absolute_error(prices.iloc[validate], pred)))
        scores[name] = dict(mae=np.mean(errors), se=np.std(errors, ddof=1) / np.sqrt(len(folds)),
                            fold_mae=errors, seconds=perf_counter() - started)
        print(f"{name} CV MAE {np.mean(errors):,.0f} +/- {scores[name]['se']:,.0f}", flush=True)
    return scores


def metric_values(y, pred):
    errors = np.abs(pred - y)
    return dict(mae=float(errors.mean()), median_ae=float(np.median(errors)),
                rmse=float(np.sqrt(np.mean((pred - y)**2))), r2=float(r2_score(y, pred)),
                mean_signed_error=float(np.mean(pred - y)),
                mape_percent=float(np.mean(errors / y) * 100))


def compare_target_scales(features, prices, folds):
    """Compare target transforms on the same development folds, without test data."""
    comparison = {}
    for label, log_target in (("raw_rupees", False), ("log_price", True)):
        fold_results = []
        prototype = price_pipeline(boost(5), NUMERIC, CATEGORIES, log_target=log_target)
        for fit, validate in folds:
            fitted = clone(prototype).fit(features.iloc[fit], prices.iloc[fit])
            truth = prices.iloc[validate].to_numpy()
            prediction = fitted.predict(features.iloc[validate])
            expensive = truth > 2_000_000
            fold_results.append({
                "mae": float(mean_absolute_error(truth, prediction)),
                "mape_percent": float(np.mean(np.abs(prediction - truth) / truth) * 100),
                "over_20_lakh_mae": float(mean_absolute_error(
                    truth[expensive], prediction[expensive])),
                "over_20_lakh_n": int(expensive.sum()),
            })
        comparison[label] = {
            "folds": fold_results,
            "mean_mae": float(np.mean([row["mae"] for row in fold_results])),
            "mean_mape_percent": float(np.mean([row["mape_percent"] for row in fold_results])),
            "over_20_lakh_mae": float(np.average(
                [row["over_20_lakh_mae"] for row in fold_results],
                weights=[row["over_20_lakh_n"] for row in fold_results])),
        }
    return comparison


def cluster_intervals(y, pred, groups):
    # Resample complete held-out groups, preserving every row in a sampled group.
    indices = list(pd.Series(np.arange(len(y))).groupby(groups.to_numpy()).indices.values())
    n_groups = len(indices)
    rng = np.random.default_rng(SEED)
    replicates = []
    for _ in range(2000):
        draw = rng.integers(n_groups, size=n_groups)
        sample = np.concatenate([indices[ix] for ix in draw])
        replicates.append(metric_values(y[sample], pred[sample]))
    return {key: np.quantile([row[key] for row in replicates], [0.025, 0.975]).tolist()
            for key in replicates[0]}


def slices(test, pred):
    truth = test[TARGET].to_numpy()
    error = pred - truth
    cuts = {
        "price_rupees": pd.cut(test[TARGET], [0, 500000, 1000000, 2000000, np.inf],
                               labels=["<=5 lakh", "5-10 lakh", "10-20 lakh", ">20 lakh"]),
        "age_years": pd.cut(test.vehicle_age, [-1, 3, 6, 10, np.inf],
                            labels=["0-3", "4-6", "7-10", "11+"])
    }
    result = {}
    for kind, cut in cuts.items():
        grouped = pd.DataFrame({"segment": cut.to_numpy(), "error": error,
                                "absolute_error": np.abs(error),
                                "absolute_percentage_error": np.abs(error) / truth * 100
                                }).groupby("segment")
        result[kind] = grouped.agg(n=("error", "size"), mae=("absolute_error", "mean"),
                                   mean_signed_error=("error", "mean"),
                                   mape_percent=("absolute_percentage_error", "mean")
                                   ).to_dict("index")
    return result


def permutation_diagnostics(prototype, features, prices, fold):
    fit, validate = fold
    model = clone(prototype).fit(features.iloc[fit], prices.iloc[fit])
    validation = features.iloc[validate]
    y = prices.iloc[validate]
    base = mean_absolute_error(y, model.predict(validation))
    result = {}
    for label, cols in {
        "age and odometer together": ["vehicle_age", "km_driven"],
        "make, model and vehicle specifications together":
            ["brand", "model", "fuel_type", "transmission_type", "mileage", "engine", "max_power", "seats"],
        "seller type": ["seller_type"]
    }.items():
        rng = np.random.default_rng(SEED)
        increases = []
        for _ in range(5):
            changed = validation.copy()
            changed[cols] = validation.iloc[rng.permutation(len(validation))][cols].to_numpy()
            increases.append(mean_absolute_error(y, model.predict(changed)) - base)
        result[label] = float(np.mean(increases))
    return {"n": len(validate), "original_mae": base, "mean_increase_in_mae": result}


def save_focused_model(prototype, features, prices):
    model = clone(prototype).fit(features[["vehicle_age", "km_driven"]], prices)
    joblib.dump(model, OUTPUT_DIR / "cardekho_age_usage_model.joblib", compress=3)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data, groups, development, holdout = load_study()
    dev = data.iloc[development]
    x, y = dev[RAW], dev[TARGET]
    folds = training_folds(groups.iloc[development])
    for fit, val in folds:
        assert set(groups.iloc[development].iloc[fit]).isdisjoint(groups.iloc[development].iloc[val])
    models = candidates()
    scores = score_candidates(models, x, y, folds)
    best = min(scores, key=lambda name: scores[name]["mae"])
    cutoff = scores[best]["mae"] + scores[best]["se"]
    selected = next(name for name in SIMPLICITY if scores[name]["mae"] <= cutoff)
    focused = ["Ridge, age only", "Ridge, age + km/year", "Boosting, age + km/year"]
    focused_best = min(focused, key=lambda name: scores[name]["mae"])
    focused_limit = scores[focused_best]["mae"] + scores[focused_best]["se"]
    focused_selected = next(name for name in focused if scores[name]["mae"] <= focused_limit)
    target_comparison = compare_target_scales(x, y, folds)
    print(f"Selection locked: {selected}, cutoff {cutoff:,.0f}", flush=True)
    save_focused_model(models[focused_selected], x, y)
    diagnostics = permutation_diagnostics(models[selected], x, y, folds[0])
    final = clone(models[selected]).fit(x, y)
    train_mae = mean_absolute_error(y, final.predict(x))
    joblib.dump(final, OUTPUT_DIR / "cardekho_model.joblib", compress=3)
    test = data.iloc[holdout]
    prediction = final.predict(test[RAW])
    truth = test[TARGET].to_numpy()
    result = {
        "development_n": len(dev), "test_n": len(test),
        "development_groups": groups.iloc[development].nunique(),
        "test_groups": groups.iloc[holdout].nunique(),
        "cv": scores, "minimum_mae_model": best, "selected": selected, "one_se_cutoff": cutoff,
        "focused_selected": focused_selected, "focused_one_se_cutoff": focused_limit,
        "selected_training_mae": train_mae, "development_permutation": diagnostics,
        "target_scale_comparison": target_comparison,
        "test": metric_values(truth, prediction),
        "test_ci95": cluster_intervals(truth, prediction, groups.iloc[holdout]),
        "test_segments": slices(test, prediction), "features": RAW,
        "versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__}
    }
    (OUTPUT_DIR / "model_stats.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Test scored once", result["test"], flush=True)


if __name__ == "__main__":
    main()
