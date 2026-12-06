from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from cardekho.data import ROOT, load_study, training_folds
from cardekho.features import listing_features
from cardekho.model import NUMERIC, RAW, price_pipeline


def test_outer_split_and_folds_are_group_disjoint():
    _, groups, train, test = load_study()
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    development_groups = groups.iloc[train]
    folds = training_folds(development_groups)
    assert len(folds) == 5
    for fit, validation in folds:
        assert set(development_groups.iloc[fit]).isdisjoint(
            set(development_groups.iloc[validation])
        )


def test_listing_features_handles_zero_age_and_seats():
    rows = pd.DataFrame({"vehicle_age": [0, 2], "km_driven": [1000, 40000], "seats": [0, 5]})
    result = listing_features(rows)
    assert np.isnan(result.loc[0, "km_per_year"])
    assert pd.isna(result.loc[0, "seats"])


def test_exact_duplicates_removed():
    raw = pd.read_csv(ROOT / "cardekho_imputated.csv", index_col=0)
    assert len(raw) == 15411
    assert len(raw.drop_duplicates()) == 15244


def test_pipeline_smoke_fit_and_predict():
    data, _, train, _ = load_study()
    sample = data.iloc[train[:500]]
    pipeline = price_pipeline(Ridge(alpha=2, solver="lsqr"), NUMERIC, linear=True)
    pipeline.fit(sample[RAW], sample["selling_price"])
    assert pipeline.predict(sample[RAW].iloc[:2]).shape == (2,)


def test_saved_model_loads_in_fresh_process():
    data, _, train, _ = load_study()
    sample = data.iloc[train[:50]]
    pipeline = price_pipeline(Ridge(alpha=2, solver="lsqr"), NUMERIC, linear=True)
    pipeline.fit(sample[RAW], sample["selling_price"])
    artifact = Path(__file__).with_name("_pipeline_smoke.joblib")
    joblib.dump(pipeline, artifact)
    try:
        script = """
import joblib
import pandas as pd
import sys
model = joblib.load(sys.argv[1])
rows = pd.DataFrame({"vehicle_age": [3, 5], "km_driven": [30000, 70000],
                     "mileage": [20, 18], "engine": [1200, 1500],
                     "max_power": [80, 100], "seats": [5, 5]})
pred = model.predict(rows)
assert len(pred) == 2
assert 'cardekho.model' not in sys.modules
"""
        subprocess.run([sys.executable, "-c", script, str(artifact)], check=True, cwd=ROOT)
    finally:
        artifact.unlink(missing_ok=True)

