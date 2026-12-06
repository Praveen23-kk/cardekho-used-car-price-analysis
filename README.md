# CarDekho Used-Car Price Analysis

Across 12,214 development listings from CarDekho, median recorded selling prices drop 60% with age—from **₹7.50 lakh at 0–3 years** to **₹3.00 lakh at 10–12 years**—while higher annual mileage corresponds to a **₹11,000 lower** typical price among matched cars, reversing the unadjusted comparison. A log-target depth-5 XGBoost model using full listing features achieves **₹97,011 mean absolute error (12.5% MAPE)** on 3,030 held-out listings, though error rises to **₹5.04 lakh** on the 171 held-out cars priced above ₹20 lakh.

## Key findings

- **Vehicle age:** Median recorded price was **₹7.50 lakh for cars aged 0–3 years** and **₹3.00 lakh for cars aged 10–12 years** in the development sample. Among 102 matched like-spec groups comparing 5- and 6-year-old cars, six-year-old listings had a ₹40,000 lower median price.
- **Annual kilometres:** Moving from 5,000–<10,000 to 10,000–<15,000 km/year among matched listings was associated with a **₹11,000 lower** (2.2% lower) typical price across 241 comparable groups, even though the unadjusted band medians went the other way (₹5.10 lakh vs ₹6.00 lakh).
- **Full-listing price model:** The selected depth-5 XGBoost pipeline had **₹97,011 mean absolute error**, **12.5% mean absolute percentage error**, **₹53,276 median absolute error**, and **0.937 R²** on 3,030 held-out listings. It was trained on log price and scored in rupees.
- **High-price segment:** For the 171 held-out cars priced above ₹20 lakh, mean absolute error was **₹5.04 lakh** (`₹5,04,245`). Training on log price improved overall error in 5-fold development validation (`₹98,584` vs `₹1,01,347` MAE) but did not improve the above-₹20 lakh slice (`₹6,14,351` vs `₹6,14,091`).

![Median selling price by vehicle age, with the middle 50% of prices shaded](outputs/cardekho_age_price.png)

The chart shows development listings at ages with at least 50 observations. These are associations in historical listings, not current market valuations. See the [report](outputs/CarDekho_report.md) ([PDF](outputs/CarDekho_report.pdf)) for methods, uncertainty, and limitations.

## Install and run

Requires Python 3.12 or newer. Install the pinned project dependencies and development tools:

```powershell
python -m pip install -e ".[dev]"
```

Run the full pipeline in order, or run one stage at a time:

```powershell
python -m cardekho run all
python -m cardekho run data
python -m cardekho run insights
python -m cardekho run model
python -m cardekho run plots
python -m cardekho run report
```

What each stage does:

- `data`: deduplicates `cardekho_imputated.csv` (15,411 to 15,244 rows), builds the group-disjoint 80/20 development/test split and 5 development folds, and writes `outputs/analysis_split.csv`.
- `insights`: computes age-band, annual-use-band, and matched-group summaries on the development split and writes `outputs/insights_stats.json`.
- `model`: runs 5-fold group CV across 9 candidate models, compares log- vs raw-rupee targets, fits `outputs/cardekho_age_usage_model.joblib` (`Ridge, age + km/year`) and `outputs/cardekho_model.joblib` (`XGBoost depth 5, full listing`), evaluates the 3,030-row holdout once, and writes `outputs/model_stats.json` (this takes a couple of minutes due to Random Forest CV).
- `plots`: generates `outputs/cardekho_age_price.png`, `outputs/cardekho_usage_price.png` (requires `insights_stats.json`), and `outputs/cardekho_model_diagnostics.png` (requires `model_stats.json`).
- `report`: renders `outputs/CarDekho_report.md` and the three charts to `outputs/CarDekho_report.pdf`.

Run checks locally with `ruff check .` and `pytest`. GitHub Actions CI (`.github/workflows/ci.yml`) runs both commands on every push and pull request. `pytest` runs all tests in `tests/test_pipeline.py`, including split/fold disjointness, feature edge cases, duplicate removal, a Ridge smoke fit, fresh-process `joblib` loading, and `test_headline_numbers` (which recomputes development insights in a temporary directory and fits/scores the selected XGBoost model without modifying `outputs/`).

Only `outputs/CarDekho_report.md`, `outputs/CarDekho_report.pdf`, and the three `outputs/*.png` charts are tracked in Git; `outputs/analysis_split.csv`, `outputs/insights_stats.json`, `outputs/model_stats.json`, and `outputs/*.joblib` are local artifacts produced by `python -m cardekho run all` (not by `pytest`). The source dataset, `cardekho_imputated.csv`, stays in the repository root.

## Loading the model and reading the study

The study predicts `selling_price` using fixed splits, seeds, and candidate settings. The serialized pipeline's `listing_features` transform lives in `cardekho/features.py`, so a saved `.joblib` pipeline loads in a fresh Python process without importing the analysis runner. After running `python -m cardekho run model` (or `run all`) to create `outputs/cardekho_model.joblib`:

```python
import joblib
import pandas as pd

listings = pd.read_csv("cardekho_imputated.csv", nrows=2)
model = joblib.load("outputs/cardekho_model.joblib")
predicted_prices = model.predict(listings)
```

Tracked study documents:

- [Analysis report (PDF)](outputs/CarDekho_report.pdf)
- [Report source (Markdown)](outputs/CarDekho_report.md)
- [Run log](run_log.md)
- [Data notes](DATA.md)
- [Agent run gates](docs/agent-run.md)

The input is credited to the [CarDekho Used Car Dataset on Kaggle](https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data). Its license and upstream imputation history have not been independently verified. The [MIT license](LICENSE) covers this repository's code and original documentation, not the third-party dataset.

## Agent setup

This repository also includes an ML agent configuration for working within the study gates (`frame -> split -> baseline -> leakage -> test -> evidence`):

- [`AGENTS.md`](AGENTS.md): top-level repository guide, commands, and gate rules.
- [`.agents/ml-orchestrator.agent.md`](.agents/ml-orchestrator.agent.md): lead orchestrator routing stages to specialist skills under `.agents/skills/<name>/SKILL.md` (`data-profiling`, `validation-design`, `exploratory-analysis`, `feature-engineering`, `classical-modeling`, `model-diagnostics`, `data-pipelines`, `insight-reporting`).
- [`docs/agent-run.md`](docs/agent-run.md): recorded gate evidence and stage commit guidance.
- [`knowledge/README.md`](knowledge/README.md): reference map linking ML topics to textbook chapters and papers.

## Repository layout

```text
.
├── .agents/
│   ├── ml-orchestrator.agent.md
│   └── skills/
├── .github/workflows/ci.yml
├── cardekho/                  # Pipeline stages and reusable feature code
├── docs/                      # Agent run guidance
├── knowledge/                 # Reference topic map
├── outputs/                   # Tracked report/charts and local generated artifacts
├── tests/                     # Pipeline and headline-number tests
├── AGENTS.md                  # Repository agent guide
├── cardekho_imputated.csv     # Input dataset
├── DATA.md                    # Dataset notes
├── run_log.md                 # Study design and recorded findings
├── pyproject.toml             # Project metadata and pinned dependencies
├── requirements.txt           # Runtime dependency pins
└── LICENSE                    # License for project code and original docs
```
