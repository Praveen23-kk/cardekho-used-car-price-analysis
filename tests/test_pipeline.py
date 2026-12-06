from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from cardekho import insights
from cardekho.data import ROOT, TARGET, load_study, training_folds
from cardekho.features import listing_features
from cardekho.model import NUMERIC, RAW, candidates, metric_values, price_pipeline, slices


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


def test_headline_numbers(tmp_path, monkeypatch):
    """Verify the reported age, matched-usage, and held-out model headline numbers."""
    monkeypatch.setattr(insights, "OUTPUT_DIR", tmp_path)
    insights.main()
    summary = json.loads((tmp_path / "insights_stats.json").read_text(encoding="utf-8"))
    assert summary["training_rows"] == 12_214
    age_bands = {row["band"]: row for row in summary["age_bands"]}
    assert age_bands["0–3"]["median_price"] == 750_000.0
    assert age_bands["10–12"]["median_price"] == 300_000.0

    usage_bands = {row["band"]: row for row in summary["annual_use_bands"]}
    assert usage_bands["5,000–<10,000"]["median_price"] == 510_000.0
    assert usage_bands["10,000–<15,000"]["median_price"] == 600_000.0
    assert summary["matched_annual_use"]["median_gap_rupees"] == -11_000.0
    assert summary["matched_annual_use"]["median_gap_percent"] == pytest.approx(-2.2)

    data, _, train, test = load_study()
    dev = data.iloc[train]
    holdout = data.iloc[test]
    assert len(holdout) == 3030

    fitted = candidates()["XGBoost depth 5, full listing"].fit(dev[RAW], dev[TARGET])
    pred = fitted.predict(holdout[RAW])
    metrics = metric_values(holdout[TARGET].to_numpy(), pred)
    assert metrics["mae"] == pytest.approx(97_011.41, abs=100)
    assert metrics["median_ae"] == pytest.approx(53_275.88, abs=100)
    assert metrics["mape_percent"] == pytest.approx(12.52, abs=0.1)
    assert metrics["r2"] == pytest.approx(0.9367, abs=0.001)

    over_20_lakh = slices(holdout, pred)["price_rupees"][">20 lakh"]
    assert over_20_lakh["n"] == 171
    assert over_20_lakh["mae"] == pytest.approx(504_244.77, abs=500)

