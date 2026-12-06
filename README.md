# CarDekho Used-Car Price Analysis

This repository contains an ML agent setup and a reproducible study of used-car listing prices. The orchestrator entry point is [`.agents/ml-orchestrator.agent.md`](.agents/ml-orchestrator.agent.md); specialist skills live under `.agents/skills/<name>/SKILL.md`.

## Key findings

- The median recorded price was **₹7.50 lakh for cars aged 0–3 years** and **₹3.00 lakh for cars aged 10–12 years** in the development sample.
- Among matched cars, moving from 5,000–<10,000 to 10,000–<15,000 km/year was associated with a **₹11,000 lower** typical price, even though the unadjusted comparison went the other way.
- The selected full-listing model had **₹97,011 mean absolute error** and **12.5% mean absolute percentage error** on 3,030 held-out listings. It was trained on log price and scored in rupees.
- For the 171 held-out cars priced above ₹20 lakh, mean absolute error was **₹5.04 lakh**. The log-price comparison improved overall error but did not improve this expensive-car segment in development validation.

![Median selling price by vehicle age, with the middle 50% of prices shaded](outputs/cardekho_age_price.png)

The chart shows development listings at ages with at least 50 observations. These are associations in historical listings, not current market valuations. See the [report](outputs/CarDekho_report.md) for methods, uncertainty and limitations.

## Install and run

Requires Python 3.12 or newer. Install the pinned project dependencies and development tools:

```powershell
python -m pip install -e ".[dev]"
```

Run the full pipeline in its established order, or select one stage:

```powershell
python -m cardekho run all
python -m cardekho run data
python -m cardekho run insights
python -m cardekho run model
python -m cardekho run plots
python -m cardekho run report
```

The stages are `data`, `insights`, `model`, `plots`, and `report`. The `plots` stage also creates model diagnostics. The full pipeline runs these stages in that order.

Run local checks with `ruff check .` and `pytest`. The tests regenerate the full pipeline when its JSON or fitted model files are absent. Generated files go to `outputs/`; only the report and charts are tracked in Git. Split files, statistics and fitted models are reproducible local artifacts. The source dataset, `cardekho_imputated.csv`, remains in the repository root.

## Study and results

The study uses `selling_price` as the target and preserves the original split, random seeds, candidate settings, and analysis calculations. The full model's serialized feature function is in `cardekho/features.py`, so a fitted pipeline can be loaded without first importing the analysis runner. Example:

```python
import joblib
import pandas as pd

listings = pd.read_csv("cardekho_imputated.csv", nrows=2)
model = joblib.load("outputs/cardekho_model.joblib")
predicted_prices = model.predict(listings)
```

- [Analysis report](outputs/CarDekho_report.pdf)
- [Report source](outputs/CarDekho_report.md)
- [Run log](run_log.md)
- [Model statistics](outputs/model_stats.json)
- [Insights statistics](outputs/insights_stats.json)
- [Data notes](DATA.md)

The input is credited to the [CarDekho Used Car Dataset on Kaggle](https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data). Its license and upstream imputation history have not been independently verified. The [MIT license](LICENSE) covers this repository's code and original documentation, not the third-party dataset.

## Repository layout

```text
.
├── .agents/
│   ├── ml-orchestrator.agent.md
│   └── skills/
├── .github/workflows/ci.yml
├── cardekho/                  # Pipeline stages and reusable feature code
├── docs/                      # Agent run guidance
├── knowledge/                 # Project knowledge notes
├── outputs/                   # Generated analysis artifacts
├── tests/
├── cardekho_imputated.csv     # Input dataset
├── DATA.md                    # Dataset notes
├── run_log.md                 # Study design and recorded findings
├── pyproject.toml             # Project metadata and pinned dependencies
├── requirements.txt           # Runtime dependency pins
└── LICENSE                    # License for project code and original docs
```
