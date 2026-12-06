# CarDekho Used-Car Price Analysis

This repository contains an ML agent setup and a reproducible study of used-car listing prices. The orchestrator entry point is [`.agents/ml-orchestrator.agent.md`](.agents/ml-orchestrator.agent.md); specialist skills live under `.agents/skills/<name>/SKILL.md`.

## Install and run

Requires Python 3.12 or newer. Install the pinned project dependencies and development tools:

```powershell
python -m pip install -e ".[dev]"
```

Run the full pipeline in its established order, or select an individual stage:

```powershell
python -m cardekho run all
python -m cardekho run data
python -m cardekho run insights
python -m cardekho run model
python -m cardekho run plots
python -m cardekho run report
```

Check the code and tests with `ruff check .` and `pytest`. Generated split files, statistics, charts, reports, and fitted models are written to `outputs/`. The source dataset, `cardekho_imputated.csv`, remains in the repository root.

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

## Repository layout

```text
.
??? .agents/
?   ??? ml-orchestrator.agent.md
?   ??? skills/
??? .github/workflows/ci.yml
??? cardekho/
??? docs/
??? knowledge/README.md
??? outputs/
??? tests/
??? cardekho_imputated.csv
??? run_log.md
??? DATA.md
??? AGENTS.md
??? pyproject.toml
??? requirements.txt
```
