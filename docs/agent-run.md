# Agent run gates

This records the gates described in the existing study run log. It does not infer or claim a past per-stage commit history.

| Gate | Recorded evidence |
|---|---|
| Frame | One row is a vehicle listing record; target is `selling_price`; primary metric is MAE in assumed INR. Average annual distance is `km_driven / vehicle_age`, undefined at age zero. |
| Split | After duplicate removal: 8,203 development groups and 2,051 test groups, with zero overlap. Five development folds contain 2,443 / 2,443 / 2,443 / 2,443 / 2,442 rows. Group holdout seed: 42. |
| Baseline | Five-fold MAE: median baseline ₹396,559 ± ₹5,158; age-only ridge ₹367,138 ± ₹5,431. |
| Leakage | Index, target, duplicate car name and split-group identifier excluded from predictors. Outer and inner group partitions checked. Upstream imputation and incomplete vehicle identifiers remain unverified. |
| Test | Single locked-model pass over 3,030 test rows: MAE ₹97,011; group-bootstrap 95% interval ₹90,004–₹104,491; median absolute error ₹53,276; RMSE ₹211,735; R² 0.937. |
| Evidence | Age and usage findings recorded in `outputs/insights_stats.json`; benchmark and held-out results in `outputs/model_stats.json`; report and charts in `outputs/`. |

From now on, commit each stage separately with a clear, descriptive commit message. This is a forward-looking workflow note, not a claim about earlier commits.
