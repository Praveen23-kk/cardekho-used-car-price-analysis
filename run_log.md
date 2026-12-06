# CarDekho selling-price study

## Study design

- Decision served — estimate the recorded selling price of a comparable listing and describe its relationship with age and typical annual use.
- Grain — one vehicle record. A sale, vehicle identity and listing date cannot be verified from the supplied columns.
- Regression target — `selling_price`. Assume Indian rupees. Primary metric is mean absolute error (MAE) in rupees. Secondary measures are median absolute error, RMSE and R².
- Frame gate — set before exploring price relationships. Use the supplied vehicle age. Average annual use is total odometer kilometres divided by recorded age, undefined at age zero.
- Split gate — remove exact duplicate records after excluding the export index. Group by car name, exact age and odometer rounded to the nearest 1,000 km. Hold out 20% of groups with seed 42. Use five group-disjoint folds on the remainder.
- Selection — compare the median and a regularized linear model before tree ensembles. Prefer the simpler model within one standard error of the lowest validation MAE. Compare models using only age and usage with models using the full listing.
- Leakage safeguards — omit the index and target from predictors. Fit all learned transformations within folds. Grouping is an imperfect substitute for vehicle IDs. The input is already imputed and the upstream procedure is unknown.

## Data and development findings

- Source SHA-256 — `72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0`. No missing cells in the raw input. The export index is unique but carries no vehicle identity. Of 15,411 rows, 167 repeat every non-index field including the target. All analysis uses the 15,244 distinct rows.
- Data card — the input contains six descriptive text columns, six numeric predictors, one price and the export index. There are no dates. Age is recorded in years, distance in kilometres, and currency is assumed to be INR. Four cleaned rows have age zero, two have zero seats and two exceed a million kilometres.
- Split verification — 8,203 development groups and 2,051 test groups, zero overlapping. The five validation folds have 2,443 / 2,443 / 2,443 / 2,443 / 2,442 listings. Source row IDs and validation-fold assignments are saved in `analysis_split.csv`.
- Exploratory results — `insights_stats.json` contains counts, medians, bootstrap intervals and matched-group comparisons. Among development listings, the 0–3-year and 10–12-year median prices differ by ₹4.50 lakh. Among like-spec cars the median 5-to-6-year gap is −₹40,000, and the higher- vs lower-annual-use gap is −₹11,000. Observational estimates are limited to the specifications with sufficient overlap.
- Features — the model pipeline calculates annual use, converts zero seats to missing, fits numeric medians, and one-hot encodes categories with safe handling of unseen levels. Full candidates use brand and model. Car name repeats those fields. Linear candidates log-transform and standardize numerical inputs. All non-dummy candidates fit log price and return predictions in original units.
- Baseline gate — five-fold MAE ₹396,559 ± ₹5,158 for the median, ₹367,138 ± ₹5,431 for age-only ridge, both scored before the ensembles. See `model_stats.json` for each fold of each candidate.
- Leakage gate — source index, target, duplicate car name and split-group identifier excluded from model inputs. Group partitions checked for overlap in the outer and inner splits. No future or post-sale fields used. Upstream imputation and incomplete vehicle identifiers remain unverified.
- Selection — 600 boosting rounds, learning rate 0.055, depth 5, minimum child weight 3, and 90% row and column sampling. Depth 7 had the lowest CV MAE (₹97,571 ± ₹2,889). Depth 5 (₹98,584 ± ₹3,215) was the shallowest model within the ₹1,00,460 cutoff. For age and usage only, log-target ridge (alpha 2) was within one SE of focused boosting.
- Diagnostics — full-model training MAE ₹75,525. In development fold 1, validation MAE fell from ₹1,15,119 at 2,383 training rows to ₹1,01,221 at 4,861 rows and ₹94,305 at 9,771 rows. See `cardekho_model_diagnostics.png` for the training-size and boosting-round curves. On 2,443 validation rows, jointly shuffling age and odometer increased MAE by ₹2.14 lakh. Jointly shuffling vehicle identity and specifications increased it by ₹4.77 lakh. These quantify model reliance under permutation.
- Test gate — one prediction pass on 3,030 test rows after locking the full model. MAE ₹97,011 (group-bootstrap 95% interval ₹90,004–₹1,04,491), median absolute error ₹53,276, RMSE ₹2,11,735, R² 0.937. The segment metrics and intervals reuse that prediction vector. The focused model has CV estimates only.
- Evidence gate — the age and usage tables match `insights_stats.json`. All benchmark, test and segment results come from `model_stats.json`. The report distinguishes the held-out and development results, records the assumed currency and undefined rates, and limits valuation claims to comparable listings.

## Reproducing the analysis

Run from the repository directory with Python 3.12. The fitted pipelines refer to the feature function in `analysis_model.py`, which must be available when loading a saved model. The package versions used for model fitting are in `model_stats.json`.

```powershell
python analysis_data.py
python analysis_insights.py
python analysis_model.py
python plot_age.py
python plot_diagnostics.py
python render_report.py
```

To price a set of rows with the supplied CarDekho column names, run the following in the same directory. The models ignore extra columns. The two-input model needs only recorded vehicle age and total odometer distance.

```python
import joblib
import pandas as pd

listings = pd.read_csv("cardekho_imputated.csv", nrows=2)
full_model = joblib.load("cardekho_model.joblib")
prices_in_rupees = full_model.predict(listings)

rough_model = joblib.load("cardekho_age_usage_model.joblib")
rough_prices_in_rupees = rough_model.predict(listings[["vehicle_age", "km_driven"]])
```
