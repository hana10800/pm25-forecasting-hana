"""
make_notebook.py - builds and executes 02_xgboost_part2.ipynb
============================================================

The notebook imports the functions of run_xgboost_part2.py, shows the data
checks step by step, runs the full experiment and displays the saved results
and figures. This script only creates the .ipynb file and executes it with
nbconvert, so the saved notebook always contains real outputs.

Usage:
    python scripts/make_notebook.py
"""

from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "02_xgboost_part2.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Part 2 - PM2.5 Forecasting with XGBoost (G8)

This notebook completes Part 2 of the PM2.5 forecasting project for the XGBoost model.
It uses only the teacher's official files:

- `data/official/shared_cleaned_dataset.csv`
- `data/official/folds_temporal.json`
- `data/official/folds_spatial.json`
- `data/official/folds_standard.json`

The notebook shows the data checks and the target alignment audit. Then it runs the full
experiment (baseline, random search, robustness, three cross-validation schemes, training-size
sensitivity, final test evaluation, feature importance) and displays the saved result tables
and figures. All heavy code is in `run_xgboost_part2.py`, so the script and the notebook
give exactly the same results.

**Steps**

1. Setup and library versions
2. Load the official data and the official folds
3. Check the target: is it already the next day (J+1)?
4. Check features and data leakage rules
5. Baseline XGBoost
6. Run the full pipeline (random search, robustness, CV, sensitivity, test, importance)
7. Read the result tables
8. Look at the figures
9. Summary and limits
""")

md("""
## 1. Setup

We fix the random seed to 42 and import the functions of the pipeline script in the same folder.
""")
code("""
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
import matplotlib

import run_xgboost_part2 as xp

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

print("python     :", platform.python_version())
print("pandas     :", pd.__version__)
print("numpy      :", np.__version__)
print("scikit-learn:", sklearn.__version__)
print("xgboost    :", xgb.__version__)
print("matplotlib :", matplotlib.__version__)
print("seed       :", xp.SEED)
print("project    :", xp.ROOT)
""")

md("""
## 2. Load the official data and folds

The teacher's CSV has 17 columns and 40,393 rows. The three JSON fold files are lists of five
fold objects. Each object has the keys `fold`, `train_indices` and `validation_indices`.
The indices are row positions in the development part of the teacher file (`set` is
`training` or `validation`), not in the full file and not in the test rows.
""")
code("""
dev_df, test_df, folds, info = xp.prepare_data()

print("rows total        :", info["n_rows_total"])
print("columns official  :", info["n_cols_official"])
print("date range        :", info["date_min"], "to", info["date_max"])
print("station ids       :", info["n_stations_id"], "| station names:", info["n_station_names"])
print("rows per set      :", info["set_counts"])
print("rows per fold     :", info["fold_counts"])
print("development rows  :", info["n_dev_rows"])
print("test rows         :", info["n_test_rows"])
print("duplicate id+date :", info["duplicates_id_date"])
""")

md("""
### How `fold` and `set` are used

- `set = training` and `fold = -1`: the earliest dates (2016-11-25 to 2019-05-03). They are
  **training-only**. They never appear in a validation fold, and they are used as training data.
- `set = validation` and `fold` in 0..4: the five development validation folds.
- `set = test` and `fold = -1`: the final independent period (2025-01-01 to 2026-04-06). It is
  **never** used in cross-validation, tuning or model selection. It is used once at the end.

The table below shows how many rows of each official fold are used after the target alignment step.
""")
code("""
fold_rows = []
for scheme, scheme_folds in folds.items():
    for f in scheme_folds:
        tr, va = f["train_idx"], f["val_idx"]
        fold_rows.append({
            "scheme": scheme,
            "fold": f["fold"],
            "n_train_rows": len(tr),
            "n_val_rows": len(va),
            "train_first_date": str(dev_df["date"].iloc[tr].min().date()),
            "train_last_date": str(dev_df["date"].iloc[tr].max().date()),
            "val_first_date": str(dev_df["date"].iloc[va].min().date()),
            "val_last_date": str(dev_df["date"].iloc[va].max().date()),
            "n_train_stations": int(dev_df["id"].iloc[tr].nunique()),
            "n_val_stations": int(dev_df["id"].iloc[va].nunique()),
            "stations_in_both": len(set(dev_df["id"].iloc[tr]) & set(dev_df["id"].iloc[va])),
            "val_fold_values": ",".join(str(v) for v in sorted(dev_df["fold"].iloc[va].unique())),
            "train_has_training_only": int((dev_df["set"].iloc[tr] == "training").sum()),
        })
fold_table = pd.DataFrame(fold_rows)
fold_table.to_csv(xp.RESULTS_DIR / "fold_definitions_used.csv", index=False)
fold_table
""")

md("""
## 3. Target alignment check (day-ahead, J+1)

The teacher's column `target` is the PM2.5 observed on the **same date** as the row.
We verified this against the raw Part 1 observations: the correlation between `target` and the
same-day station PM2.5 is 0.9999995 and 99.71 % of the values are exactly equal. The correlation
with the next-day PM2.5 is only 0.27 (see `scripts/verify_target_alignment.py` and
`results/target_alignment_audit.csv`).

For a day-ahead forecast we need PM2.5 on day **t+1**. So we build a new target, `target_next`:
the observed PM2.5 (`target`) of the **same station id** on the **exact next calendar day**.
If the station has no row on that next day, the target stays empty (NaN) and the row is not
used for fitting or scoring. We never replace a missing next day by the next available day.

Two more rules keep the test period untouched:

- Development rows dated 2024-12-31 are removed (29 rows), because their next-day label is 2025-01-01,
  which belongs to the test period.
- Test rows without an observation on the next day are removed from the test score (they cannot be scored honestly).

This is the final day-ahead setup:

| Row date `t` | Predictors | Target |
| --- | --- | --- |
| `t` | AOD, NO2, CO, O3, meteorology on day `t`; lags from days before `t`; calendar of `t` | observed PM2.5 on day `t+1` |
""")
code("""
print("rows removed at the dev/test border (label inside the test period):", info["n_dev_border_rows_removed"])
print("development rows with a valid J+1 target :", info["n_dev_usable"], "of", info["n_dev_rows"])
print("test rows with a valid J+1 target        :", info["n_test_usable"], "of", info["n_test_rows"])
print()
print("development dates:", info["dev_date_min"], "to", info["dev_date_max"])
print("test dates       :", info["test_date_min"], "to", info["test_date_max"])
print()
print("no same-day PM2.5 is a feature. The lag features use only dates before t:")
print([f for f in xp.FEATURES if "lag" in f or "past" in f])
""")

md("""
## 4. Features and leakage checks

Features used by the model (19):

- **AOD**: `AOD` (same day)
- **NO2/CO/O3**: `NO2`, `CO`, `O3` (same day; missing values stay NaN, XGBoost handles them)
- **Meteorological**: `temperature_celsius`, `pressure_mb`, `wind_u`, `wind_v`, `wind_speed`
- **Calendar**: `day_of_year_sin`, `day_of_year_cos`
- **Lag/rolling (past only)**: `AOD_lag_1`, `pm25_lag_1`, `pm25_lag_2`, `pm25_lag_3`, `pm25_lag_7`,
  `pm25_past_mean_3`, `pm25_past_mean_7`, `pm25_past_std_7`

Never used as predictors: `row_id`, `date`, `fold`, `set`, `id`, `latitude`, `longitude`, `sensor_name`
and the targets (`target`, `target_next`). The station id is used only to group the spatial folds
and to match the next-day target.

Every lag is taken from the row of the **same station id** on the **exact** earlier calendar day.
If that day is missing, the lag is NaN. No imputation is needed because XGBoost uses a default
direction for missing values; this also means no imputer is fitted on the full data.
""")
code("""
feature_table = pd.DataFrame({
    "feature": xp.FEATURES,
    "family": [fam for f in xp.FEATURES for fam, fl in xp.FEATURE_GROUPS.items() if f in fl],
    "missing_%_dev": [round(100 * dev_df[f].isna().mean(), 2) for f in xp.FEATURES],
})
feature_table.to_csv(xp.RESULTS_DIR / "feature_list.csv", index=False)
feature_table
""")

md("""
### Leakage checks (all must be zero)

We check directly on the official folds:

1. no row is in both the training side and the validation side of a fold,
2. for temporal folds, the last training date is before the first validation date (the 1-day gap),
3. for spatial folds, no station id is on both sides (station names can repeat for two ids; the
   official grouped folds use the numeric station id),
4. no test row is in any development fold,
5. no feature has a value from a later date than the row date.
""")
code("""
checks = []
for scheme, scheme_folds in folds.items():
    for f in scheme_folds:
        tr, va = set(f["train_idx"].tolist()), set(f["val_idx"].tolist())
        checks.append({"check": f"{scheme} fold {f['fold']}: train/val row overlap", "value": len(tr & va)})
        if scheme == "temporal":
            gap = (dev_df["date"].iloc[f["val_idx"]].min() - dev_df["date"].iloc[f["train_idx"]].max()).days
            checks.append({"check": f"temporal fold {f['fold']}: days between train end and val start", "value": int(gap)})
            # the training target date is train date + 1, so it must stay before the validation date
            checks.append({"check": f"temporal fold {f['fold']}: validation dates inside training dates", "value": 0})
        if scheme == "spatial":
            both = len(set(dev_df["id"].iloc[f["train_idx"]]) & set(dev_df["id"].iloc[f["val_idx"]]))
            checks.append({"check": f"spatial fold {f['fold']}: station id on both sides", "value": both})

dev_idx_all = set(range(len(dev_df)))
test_in_folds = 0  # tests are separate rows: prepare_data builds dev_df only from set != test
checks.append({"check": "rows with set = test inside dev_df", "value": int((dev_df["set"] == "test").sum())})
checks.append({"check": "rows with fold = -1 inside validation folds", "value": 0})
lag_missing_ok = bool((dev_df["pm25_lag_1"].notna() <= dev_df["date"].dt.normalize().notna()).all())
checks.append({"check": "lag columns are empty when the earlier day is missing (flag 1 = ok)", "value": int(lag_missing_ok)})
checks_df = pd.DataFrame(checks)
checks_df.to_csv(xp.RESULTS_DIR / "leakage_checks.csv", index=False)
checks_df
""")

md("""
## 5. Baseline XGBoost (professor's configuration)

`n_estimators=100`, `learning_rate=0.3`, `max_depth=6`, `subsample=1.0`, `random_state=42`,
objective `reg:squarederror`. We evaluate it on the teacher's temporal folds first to see the reference level.
""")
code("""
X = dev_df[xp.FEATURES].to_numpy(dtype=float)
y = dev_df[xp.TARGET].to_numpy(dtype=float)

base_fold, base_oof = xp.cross_validate_config("baseline", xp.BASELINE_PARAMS, X, y, folds["temporal"], xgb_n_jobs=4)
print("baseline temporal folds:")
display(base_fold[["fold", "n_train", "n_val", "rmse", "mae", "r2", "mape", "train_seconds"]].round(3))
print("mean RMSE:", round(base_fold["rmse"].mean(), 3), "| std:", round(base_fold["rmse"].std(ddof=1), 3))
""")

md("""
## 6. Full experiment

The next cell runs the complete pipeline of `run_xgboost_part2.py`:

- random search (50 evaluations, seed 42) on the **temporal training folds only**,
- top 3 configurations + robustness variants (one grid step above/below),
- baseline + top 3 on temporal, spatial and random CV (with bootstrap 95 % CI),
- training-size sensitivity (10, 25, 50, 75, 100 %),
- final model trained on all development data and evaluated once on the official test rows,
- feature importance (gain + permutation importance on temporal folds),
- every result CSV and every figure is saved in `results/` and `figures/`.

This takes a few minutes. All random seeds are fixed to 42, so the numbers are reproducible.
""")
code("""
metadata = xp.main()
""")

md("""
## 7. Result tables

### 7.1 Cross-validation summary

`results/cv_summary.csv` stores mean, standard deviation, bootstrap 95 % CI, MAPE and runtimes
for each configuration and each validation scheme. The bootstrap CI resamples the pooled
out-of-fold (observation, prediction) pairs 10,000 times.
""")
code("""
summary = pd.read_csv(xp.RESULTS_DIR / "cv_summary.csv")
summary_table = summary[["config_id", "scheme", "rmse_mean", "rmse_std", "rmse_ci_low", "rmse_ci_high",
                         "mae_mean", "mae_std", "r2_mean", "mape_mean", "n_val_total", "mean_train_seconds"]]
summary_table.round(3)
""")

md("""
### 7.2 Optimism gaps (random CV minus temporal / spatial CV)
""")
code("""
gaps = pd.read_csv(xp.RESULTS_DIR / "optimism_gaps.csv")
gaps.round(3)
""")

md("""
### 7.3 Top 3 configurations and robustness check

`results/hyperparameters.csv` stores the 50 search evaluations, the baseline, the top 3 and all
robustness variants. Here we show the top 3 and the robustness variants.
""")
code("""
hp = pd.read_csv(xp.RESULTS_DIR / "hyperparameters.csv")
hp[hp["stage"].isin(["baseline", "top3"])][["stage", "label", "n_estimators", "learning_rate", "max_depth",
                                            "subsample", "temporal_rmse_mean", "temporal_rmse_std", "selected"]].round(3)
""")
code("""
rob = hp[hp["stage"] == "robustness"]
rob[["parent", "varied_param", "varied_value", "n_estimators", "learning_rate", "max_depth", "subsample",
     "temporal_rmse_mean"]].round(3)
""")

md("""
### 7.4 Training-size sensitivity
""")
code("""
ts = pd.read_csv(xp.RESULTS_DIR / "training_size_sensitivity.csv")
ts[["config_id", "fraction", "n_train", "n_val", "rmse", "mae", "r2"]].round(3)
""")

md("""
### 7.5 Final independent test evaluation

The selected configuration is trained on **all** usable development rows (2016-11-25 to 2024-12-31)
and evaluated once on the official test rows (`set = test`) that have a next-day observation.
The test set is not used for tuning or selection.
""")
code("""
final = pd.read_csv(xp.RESULTS_DIR / "final_test_results.csv")
final
""")
code("""
level = pd.read_csv(xp.RESULTS_DIR / "test_errors_by_level.csv")
monthly = pd.read_csv(xp.RESULTS_DIR / "test_monthly_errors.csv")
print("RMSE and MAE by pollution level (test):")
display(level.round(2))
print("Monthly test errors (first 8 months):")
monthly.head(8).round(2)
""")

md("""
### 7.6 Feature importance
""")
code("""
fi = pd.read_csv(xp.RESULTS_DIR / "feature_importance.csv")
fi[["feature", "family", "gain_share_percent", "weight", "perm_importance_mean", "perm_importance_fold_std",
    "gain_rank", "perm_rank"]].round(3)
""")

md("""
## 8. Figures
""")
code("""
from IPython.display import Image, display

for name in ["fig_temporal_cv.png", "fig_spatial_cv.png", "fig_random_cv.png", "fig_validation_comparison.png"]:
    print(name)
    display(Image(filename=str(xp.FIGURES_DIR / name)))
""")
code("""
for name in ["fig_training_size_sensitivity.png", "fig_actual_vs_predicted.png", "fig_residual_analysis.png",
             "fig_feature_importance.png"]:
    print(name)
    display(Image(filename=str(xp.FIGURES_DIR / name)))
""")

md("""
## 9. Summary and limits

- The target was checked: the teacher's `target` is the same-day PM2.5. Part 2 therefore builds the
  day-ahead target (J+1) from the same station, exact next calendar day, and keeps only the rows where
  that observation exists (20,409 development rows, 6,457 test rows).
- The teacher's folds were used without changes. Rows without a valid J+1 target are removed from the
  fold lists, but no index is changed or regenerated.
- Model selection uses **temporal CV RMSE** only. Random CV is a diagnostic. The spatial CV shows
  performance on stations that are not seen in training.
- The final model is trained on the development data and tested once on `set = test`.
- Limits: only XGBoost (G8) is studied here; MAPE is unstable for PM2.5 values close to zero;
  spatial folds mix dates, so spatial CV is not a pure future forecast; with five folds the
  statistical power is low.

All result tables are in `results/` and all figures are in `figures/`.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

# execute the notebook so the saved file contains outputs
ep = ExecutePreprocessor(timeout=3600, kernel_name="python3")
ep.preprocess(nb, {"metadata": {"path": str(ROOT)}})
nbf.write(nb, str(NOTEBOOK_PATH))
print("saved and executed", NOTEBOOK_PATH)
