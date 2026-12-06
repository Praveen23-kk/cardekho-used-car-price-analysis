"""Shared split and feature definitions for the CarDekho price study."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
TARGET = "selling_price"
SEED = 42


def load_study():
    raw = pd.read_csv(ROOT / "cardekho_imputated.csv", index_col=0)
    data = raw.drop_duplicates().copy()
    data["km_per_year"] = data.km_driven.div(data.vehicle_age.where(data.vehicle_age > 0))
    # Conservative proxy for relistings. Nearby round odometers often recur.
    odometer_bucket = (data.km_driven + 500) // 1000
    groups = (data.car_name + "|" + data.vehicle_age.astype(str) + "|" +
              odometer_bucket.astype(str))
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, test = next(split.split(data, groups=groups))
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    return data, groups, train, test


def training_folds(groups):
    return list(GroupKFold(n_splits=5).split(np.zeros(len(groups)), groups=groups))


def main():
    data, groups, train, test = load_study()
    manifest = pd.DataFrame({"partition": "test", "validation_fold": pd.NA}, index=data.index)
    manifest.iloc[train, 0] = "development"
    for fold_number, (_, validation) in enumerate(training_folds(groups.iloc[train]), start=1):
        manifest.iloc[train[validation], 1] = fold_number
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUTPUT_DIR / "analysis_split.csv", index_label="source_row_id")
