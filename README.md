# CarDekho Used-Car Price Analysis

This repository contains an ML agent setup and a reproducible study of used-car listing prices. The orchestrator entry point is [`.agents/ml-orchestrator.agent.md`](.agents/ml-orchestrator.agent.md); specialist skills live under `.agents/skills/<name>/SKILL.md`.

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

Run local checks with `ruff check .` and `pytest`. CI runs Ruff and excludes the optional full-model test marker; run `python -m cardekho run all` to reproduce the complete analysis. Generated split files, statistics, charts, reports, and fitted models are written to `outputs/`. The source dataset, `cardekho_imputated.csv`, remains in the repository root.

## Study and results

![Median selling price by vehicle age, with the middle 50% of prices shaded](outputs/cardekho_age_price.png)

The chart uses development listings with at least 50 observations at each recorded vehicle age.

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
└── render_report.py           # Standalone report rendering helper
```
