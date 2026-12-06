# CarDekho Used-Car Price Analysis

This project uses the ML Engineer agent structure in this repository to study how vehicle age and average kilometres driven per year relate to recorded used-car prices, then train and evaluate price-prediction models.

## How the project was built

The project began with the `ML Orchestrator` in `.agents/ml-orchestrator.agent.md`. Its instructions describe how to frame a machine-learning question, choose specialist skills, record decisions in a run log, and pass validation gates before fitting and reporting a model.

GPT-6 Astra was used as the reasoning model to read and apply the orchestrator and relevant `.agents/skills/*/SKILL.md` files. The request was framed as a regression and insight task using `cardekho_imputated.csv`, with `selling_price` as the target. Each skill gave a concrete stage output, while the shared `run_log.md` recorded the split, metrics, assumptions, model results, and limitations.

## Agent and skill workflow

The workflow followed the agent's gates in order:

1. **Data profiling** checked the row grain, columns, duplicates, missing values, value ranges and quality concerns.
2. **Validation design** reserved a grouped holdout before exploring prices. Exact duplicate rows were removed. Similar listings were kept in the same partition using car name, vehicle age, and odometer rounded to the nearest 1,000 km. Five group-disjoint folds were used for model comparison.
3. **Exploratory analysis** compared prices by age and kilometres per year, then matched similar vehicle models and specifications to reduce differences in vehicle mix.
4. **Feature engineering** calculated annual kilometres as `km_driven / vehicle_age`, handled undefined annual use for age-zero vehicles, and prepared numeric and categorical inputs within the model pipelines.
5. **Classical modelling** compared a median baseline, ridge regression, random forest, and XGBoost. The full-listing XGBoost depth-5 model was selected using the one-standard-error rule. A separate ridge model was selected for the age-and-odometer-only case.
6. **Model diagnostics** checked held-out error, error by price band, feature reliance and how development error changed with training size.
7. **Insight reporting** assembled the evidence, charts, model results, assumptions and limits into the final report.

The dataset is tabular, so the orchestrator's classical-modelling route was used. Deep-learning skills were not needed. The available agent guidance also supports specialist delegation, but the work here was organized through the orchestrator and run log.

## Results

- Median price was ₹7.50 lakh for listings aged 0–3 and ₹3.00 lakh for listings aged 10–12.
- Among similarly specified cars, six-year-old cars were typically ₹40,000 cheaper than five-year-old cars.
- Among listings matched on age, model and specifications, the 10,000–under-15,000 km/year group was typically ₹11,000 cheaper than the 5,000–under-10,000 km/year group.
- Full-listing XGBoost achieved a held-out mean absolute error of ₹97,011 on 3,030 listings. For cars priced above ₹20 lakh, mean absolute error was ₹5.04 lakh.
- With only vehicle age and odometer distance available, the ridge model's five-fold cross-validation mean absolute error was ₹3.64 lakh. This is a rough estimate with substantially less information than the full-listing model.

These are associations and predictions from the supplied dataset. The data has no dates, confirmed transaction prices, or vehicle identifiers, so it cannot establish current market prices or the depreciation of one specific car over time. Currency is assumed to be Indian rupees.

## Charts

The plot below compares the median recorded selling price at each vehicle age. The shaded region shows the middle half of prices for ages with at least 50 development listings.

![Median used-car price by vehicle age, with the interquartile range](cardekho_age_price.png)

Annual kilometres have a different relationship with price before and after comparing similar cars. The all-listing comparison reflects different mixes of age, model and specifications. Matched comparisons use similar vehicle groups.

![Price difference between higher and lower annual-use groups before and after matching](cardekho_usage_price.png)

The diagnostics chart shows validation error as the training sample grows and as additional boosting rounds are added. These diagnostics use development folds and did not influence the final held-out test score.

![Development model error by training sample size and boosting rounds](cardekho_model_diagnostics.png)

## Project structure

```text
.
├── .agents/
│   └── ml-orchestrator.agent.md
├──  .agents/skills/
│   ├── data-profiling/SKILL.md
│   ├── validation-design/SKILL.md
│   ├── exploratory-analysis/SKILL.md
│   ├── feature-engineering/SKILL.md
│   ├── classical-modeling/SKILL.md
│   ├── model-diagnostics/SKILL.md
│   └── insight-reporting/SKILL.md
├── knowledge/README.md
├── analysis_data.py
├── analysis_insights.py
├── analysis_model.py
├── plot_age.py
├── plot_diagnostics.py
├── render_report.py
├── cardekho_imputated.csv
├── CarDekho_report.md
└── CarDekho_report.pdf
```

Generated artifacts include `analysis_split.csv`, `insights_stats.json`, `model_stats.json`, three PNG charts, and two fitted `.joblib` model files. The model binaries are excluded by `.gitignore` and remain available locally.

## Reproduce the analysis

Use Python 3.12 with the dependencies listed in the scripts' imports, including pandas, NumPy, scikit-learn, XGBoost, matplotlib, ReportLab, and joblib. From this directory, run:

```powershell
python analysis_data.py
python analysis_insights.py
python analysis_model.py
python plot_age.py
python plot_diagnostics.py
python render_report.py
```

The full model accepts the CarDekho listing columns used by `analysis_model.py`. The focused model accepts only `vehicle_age` and `km_driven`, and calculates annual use in its pipeline. Example:

```python
import joblib
import pandas as pd

listings = pd.read_csv("cardekho_imputated.csv", nrows=2)
full_model = joblib.load("cardekho_model.joblib")
predicted_prices = full_model.predict(listings)

age_usage_model = joblib.load("cardekho_age_usage_model.joblib")
rough_prices = age_usage_model.predict(listings[["vehicle_age", "km_driven"]])
```

Import `analysis_model.py` before loading a fitted pipeline in a fresh Python process, so Python can resolve the feature-preparation function saved with the model.

## Main deliverables

- [Analysis report](CarDekho_report.pdf)
- [Report source](CarDekho_report.md)
- [Run log and detailed reproduction notes](run_log.md)
- [Model comparison and held-out metrics](model_stats.json)
- [Exploratory findings and matched comparisons](insights_stats.json)
