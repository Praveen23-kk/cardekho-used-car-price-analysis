"""Describe age and annual use in the development partition. Run directly to refresh JSON."""
import json

import numpy as np
import pandas as pd

from .data import OUTPUT_DIR, SEED, TARGET, load_study

AGE_BANDS = ["0–3", "4–6", "7–9", "10–12", "13+"]
USAGE_BANDS = ["<5,000", "5,000–<10,000", "10,000–<15,000", "15,000+"]
SPECS = ["car_name", "vehicle_age", "engine", "fuel_type", "transmission_type", "max_power"]


def band_summaries(data, band_column, rng):
    """Percentile intervals resample whole relisting-proxy groups within each band."""
    result = []
    for label, subset in data.groupby(band_column, observed=True):
        subset = subset.sort_values(TARGET)
        prices = subset[TARGET].to_numpy()
        groups, labels = pd.factorize(subset["group"])
        bootstrap_medians = []
        for _ in range(1000):
            draws = rng.integers(len(labels), size=len(labels))
            counts = np.bincount(draws, minlength=len(labels))[groups].cumsum()
            middle = (counts[-1] - 1) / 2
            indices = np.searchsorted(counts, [np.floor(middle), np.ceil(middle)], side="right")
            bootstrap_medians.append(prices[indices].mean())
        low, high = np.percentile(bootstrap_medians, [2.5, 97.5])
        result.append(dict(band=str(label), rows=len(subset), median_price=float(np.median(prices)),
                           median_price_ci95=[low, high], median_km=float(subset.km_driven.median()),
                           median_km_per_year=float(subset.km_per_year.median())))
    return result


def model_mix_interval(gaps, rng):
    # Resample car names in blocks. The interval describes model-mix uncertainty
    # among the observed matching cells, conditional on their observed medians.
    blocks = [values.to_numpy() for _, values in gaps.groupby(level="car_name")]
    samples = []
    for _ in range(2000):
        draws = rng.integers(len(blocks), size=len(blocks))
        samples.append(np.median(np.concatenate([blocks[i] for i in draws])))
    return np.percentile(samples, [2.5, 97.5]).tolist()


def matched_age(sample, distance_band, rng):
    """Compare age groups at similar use and identical named specifications."""
    matching = [key for key in SPECS if key != "vehicle_age"] + [distance_band]
    cells = sample.groupby(matching + ["older"], observed=True)[TARGET].agg(["size", "median"]).unstack()
    cells = cells.loc[(cells["size"] >= 3).all(axis=1)]
    gaps = cells["median"][True] - cells["median"][False]
    return dict(rows=int(cells["size"].to_numpy().sum()), cells=len(cells),
                younger_rows=int(cells["size"][False].sum()), older_rows=int(cells["size"][True].sum()),
                median_gap_rupees=float(gaps.median()),
                median_gap_percent=float((100 * gaps / cells["median"][False]).median()),
                gap_ci95=model_mix_interval(gaps, rng), cells_older_cheaper=int((gaps < 0).sum()),
                matching_fields=matching, car_names=int(gaps.index.get_level_values("car_name").nunique()))


def matched_usage(data, rng):
    """Give each matching specification and exact age equal weight."""
    middle = data.loc[data.km_per_year.between(5000, 15000, inclusive="left")].copy()
    middle["higher_use"] = middle.km_per_year >= 10000
    cells = middle.groupby(SPECS + ["higher_use"])[TARGET].agg(["size", "median"]).unstack()
    cells = cells.loc[(cells["size"] >= 3).all(axis=1)]
    prices = cells["median"]
    gaps = prices[True] - prices[False]
    relative = 100 * gaps / prices[False]

    # Pick the most populous cell by its weaker arm, independently of price.
    key = cells["size"].min(axis=1).idxmax()
    record = cells.loc[key]
    return dict(rows=int(cells["size"].to_numpy().sum()), cells=len(cells),
                car_names=int(gaps.index.get_level_values("car_name").nunique()),
                lower_rows=int(cells["size"][False].sum()), higher_rows=int(cells["size"][True].sum()),
                median_gap_rupees=float(gaps.median()), median_gap_percent=float(relative.median()),
                gap_ci95=model_mix_interval(gaps, rng),
                cells_higher_use_cheaper=int((gaps < 0).sum()), cells_equal=int((gaps == 0).sum()),
                matching_fields=SPECS,
                example=dict(zip(SPECS, key)) | dict(lower_rows=int(record["size"][False]),
                    higher_rows=int(record["size"][True]), lower_median=float(record["median"][False]),
                    higher_median=float(record["median"][True])))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data, groups, train, _ = load_study()
    sample = data.iloc[train].copy()
    sample["group"] = groups.iloc[train]
    sample["age_band"] = pd.cut(sample.vehicle_age, [-1, 3, 6, 9, 12, np.inf], labels=AGE_BANDS)
    sample["usage_band"] = pd.cut(sample.km_per_year, [0, 5000, 10000, 15000, np.inf],
                                  right=False, labels=USAGE_BANDS)
    broad_ages = sample.loc[sample.vehicle_age.between(4, 9)].copy()
    broad_ages["older"] = broad_ages.vehicle_age >= 7
    broad_ages["km_band_20000"] = broad_ages.km_driven // 20000
    adjacent_ages = sample.loc[sample.vehicle_age.between(5, 6)].copy()
    adjacent_ages["older"] = adjacent_ages.vehicle_age == 6
    rng = np.random.default_rng(SEED)
    result = dict(training_rows=len(sample), median_age=float(sample.vehicle_age.median()),
                  median_km=float(sample.km_driven.median()), median_price=float(sample[TARGET].median()),
                  km_per_year_quartiles=sample.km_per_year.quantile([.25, .5, .75]).tolist(),
                  undefined_annual_use=int(sample.km_per_year.isna().sum()),
                  age_bands=band_summaries(sample, "age_band", rng),
                  annual_use_bands=band_summaries(sample, "usage_band", rng),
                  matched_annual_use=matched_usage(sample, rng),
                  matched_age=matched_age(broad_ages, "km_band_20000", rng),
                  matched_age_5_vs_6=matched_age(adjacent_ages, "usage_band", rng))
    (OUTPUT_DIR / "insights_stats.json").write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                                         default=int), encoding="utf-8")


if __name__ == "__main__":
    main()
