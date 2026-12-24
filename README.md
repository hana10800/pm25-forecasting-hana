# Part 2 - PM2.5 Forecasting with XGBoost (G8)

This folder is the complete Part 2 of the PM2.5 forecasting project for the XGBoost group (G8):
model training, hyperparameter tuning, temporal / spatial / random validation, robustness
analysis, final independent test evaluation, feature importance, figures and documents.

All results were produced from the teacher's official files only:

| File | Rows / content | MD5 |
| --- | --- | --- |
| `data/official/shared_cleaned_dataset.csv` | 40,393 rows, 17 columns | `8cde27ed8c4ae08fbd808c83f6feb4e8` |
| `data/official/folds_temporal.json` | 5 folds (`train_indices`, `validation_indices`) | `58425d62df0321ac59d6a07f1ad23f3a` |
| `data/official/folds_spatial.json` | 5 folds grouped by station id | `f59a00016e35044e424f9b4b0f4d3a22` |
| `data/official/folds_standard.json` | 5 shuffled folds (seed 42) | `1658a95bd56ab841e6ed4363a3799340` |

The four files are unchanged copies of the teacher's ZIP. No dataset from Part 1 and no older
Part 2 result is used.

## 1. Key decisions (and why)

1. **Target = next calendar day (J+1).** The teacher's `target` column is the PM2.5 observed on
   the **same date** as the row: its correlation with the raw station PM2.5 of Part 1 is
   0.9999995 and 99.71 % of values are exactly equal (next-day correlation is only 0.27). For a
   day-ahead forecast, `run_xgboost_part2.py` builds `target_next` = teacher `target` of the
   **same station id** on the **exact next calendar day**. Rows with no row on that next day are
   not used (never filled with the next available day). The check is reproducible with
   `scripts/verify_target_alignment.py` (see `results/target_alignment_audit.csv`).
   This leaves 20,409 usable development rows (of 31,172) and 6,457 usable test rows (of 9,221).
2. **Test period stays untouched.** 29 development rows dated 2024-12-31 are removed because
   their J+1 label is 2025-01-01, inside `set = test`. Test rows without a next-day observation
   cannot be scored.
3. **Official folds are used as given.** The JSON files are lists of five objects with keys
   `fold`, `train_indices`, `validation_indices`. Indices are positions in the development rows
   (`set != test`). Rows without a valid J+1 target are removed from the index lists; no index is
   changed. `fold = -1` is never a validation fold: `set = training` rows are training-only and
   `set = test` rows are the final test period.
4. **Features (19).** AOD; NO2, CO, O3; temperature, pressure, wind_u, wind_v, derived
   wind_speed; day-of-year sine/cosine; past-only lags of PM2.5 (1, 2, 3, 7 days) and AOD (1 day)
   plus 3/7-day past means and 7-day past std. Lags exist only if a row exists on that exact
   earlier day and on the same station id. Station id, coordinates, date, station name and
   same-day PM2.5 are never predictors. NO2/CO/O3 missing values stay NaN: XGBoost handles them
   natively, so no imputer or scaler is fitted at all.
5. **Baseline:** n_estimators=100, learning_rate=0.3, max_depth=6, subsample=1.0,
   random_state=42, objective `reg:squarederror`, `tree_method=hist`.
6. **Tuning:** `RandomizedSearchCV`, professor's space (3 x 4 x 3 x 4 = 144 points), 50
   evaluations, seed 42, on the official temporal training folds only. Top 3 kept; each top
   configuration is also re-evaluated with every important parameter moved one grid step above or
   below. Selection uses **temporal CV RMSE**.
7. **Random CV is diagnostic only** and is never used for selection. The optimism gaps
   (random - temporal, random - spatial) are reported in `results/optimism_gaps.csv`.
8. **Metrics:** RMSE (primary), MAE, R2, MAPE. MAPE is reported but is unstable because observed
   PM2.5 can be close to zero. Each scheme reports mean, std over 5 folds, 95 % bootstrap CI
   (10,000 resamples of pooled out-of-fold pairs, seed 42) and the individual folds.

## 2. Main results (from the executed run, seed 42)

| Model | Temporal CV RMSE | Spatial CV RMSE | Random CV RMSE | Temporal MAE | Temporal R2 |
| --- | --- | --- | --- | --- | --- |
| Baseline (100, 0.3, 6, 1.0) | 10.22 ± 3.21 | 9.62 ± 2.23 | 8.89 ± 2.03 | 4.53 | -0.095 |
| Top 1 - selected (500, 0.01, 3, 1.0) | 8.95 ± 2.35 | 8.66 ± 2.01 | 8.52 ± 2.20 | 3.85 | 0.161 |
| Top 2 (500, 0.01, 3, 0.9) | 8.96 ± 2.34 | 8.65 ± 2.00 | 8.52 ± 2.21 | 3.86 | 0.159 |
| Top 3 (500, 0.01, 3, 0.8) | 8.98 ± 2.34 | 8.66 ± 2.01 | 8.52 ± 2.21 | 3.86 | 0.155 |

- Optimism gap of the selected model: random - temporal = -0.43 µg/m³, random - spatial = -0.14 µg/m³
  (negative = random CV understates the error).
- Training-size sensitivity (10 % to 100 % of the chronological training pool, validation = last
  temporal fold): RMSE 9.49 -> 9.31 µg/m³, total change 1.9 % (< 5 % plateau threshold), so the
  curve is already flat at the smallest size.
- Final independent test (6,457 rows, 53 stations, 2025-01-01 to 2026-04-06 labels):
  **RMSE 5.55, MAE 3.58, R2 0.315, MAPE 92.0 %**. The test period is easier than the CV folds
  (fewer extreme values: max 168 vs 485 µg/m³), so the CV error is the conservative estimate.
- Final model: 500 trees, learning_rate 0.01, max_depth 3, subsample 1.0; trained on all 20,409
  development rows in 3.6 s; inference 0.068 s for 6,457 rows; model file 573 KB.
- Hyperparameter search time: 403.2 s (50 evaluations x 5 folds); full pipeline 796 s.
- Top features (gain): pm25_past_mean_7 (25.5 %), pm25_lag_1 (9.4 %), CO (7.5 %),
  pm25_past_mean_3 (6.9 %).

## 3. Folder structure

```
Part2_XGBoost/
|-- 02_xgboost_part2.ipynb            executed notebook (all steps, outputs visible)
|-- run_xgboost_part2.py              main reproducible pipeline
|-- README.md
|-- requirements.txt                  exact package versions
|-- EXECUTION_STATUS.md               what was executed, timings, checks, limits
|-- Part2_Report.docx                 full academic report
|-- Part2_XGBoost_Mini_Report.docx    short report (Part 1 style)
|-- Part2_XGBoost_Mini_Presentation.pptx   9 slides (Part 1 style)
|-- Part2_Defense_Notes.docx          slide explanations, speech script, Q&A
|-- data/official/                    unchanged teacher files (dataset + 3 fold JSON)
|-- scripts/
|   |-- verify_target_alignment.py    audit of the teacher's target column
|   |-- make_notebook.py              builds and executes the notebook
|   `-- build_documents.py            builds the 4 documents from the result CSVs
|-- results/
|   |-- results.csv                   fold-level metrics (config x scheme x fold)
|   |-- cv_summary.csv                mean, std, bootstrap CI, MAPE, runtimes
|   |-- hyperparameters.csv           baseline, 50 search rows, top 3, robustness, selected
|   |-- feature_importance.csv        gain / weight / cover + permutation importance
|   |-- final_test_results.csv        final test metrics, model info, runtimes
|   |-- training_size_sensitivity.csv 10/25/50/75/100 % results
|   |-- optimism_gaps.csv             random minus temporal / spatial
|   |-- fold_definitions_used.csv     official folds after target alignment
|   |-- leakage_checks.csv            (written by the notebook)
|   |-- target_alignment_audit.csv    (written by scripts/verify_target_alignment.py)
|   |-- data_audit.json, run_metadata.json
|   |-- final_xgboost_model.ubj       trained final model
|   |-- test_predictions.csv, test_monthly_errors.csv, test_errors_by_level.csv
|   `-- permutation_importance_by_fold.csv
`-- figures/
    |-- fig_temporal_cv.png, fig_spatial_cv.png, fig_random_cv.png
    |-- fig_validation_comparison.png
    |-- fig_training_size_sensitivity.png
    |-- fig_actual_vs_predicted.png, fig_residual_analysis.png
    |-- fig_feature_importance.png
    `-- slide_*.png                   compact charts used in the slides
```

## 4. How to reproduce (Windows + Anaconda)

```bat
:: 1. open the Anaconda Prompt in the Part2_XGBoost folder
conda create -n pm25_part2 python=3.14 -y
conda activate pm25_part2
pip install -r requirements.txt

:: 2. run the full pipeline (about 11 minutes on 8 CPU threads)
python run_xgboost_part2.py

:: 3. optional: verify the target audit (needs Part 1 pm25.csv)
python scripts\verify_target_alignment.py --raw C:\path\to\part1\data\pm25.csv

:: 4. optional: rebuild and execute the notebook (about 12 minutes)
python scripts\make_notebook.py

:: 5. optional: rebuild the documents from the result CSVs
python scripts\build_documents.py
```

`pip install -r requirements.txt` was tested with the pinned versions (Python 3.14.6, Anaconda
on Windows 11, 8 CPU threads). Every random step uses seed 42, so step 2 gives the same numbers.
The notebook imports `run_xgboost_part2.py` from the same folder, so both always agree.

## 5. Limits

- Only XGBoost (G8) is studied in this part.
- The strict J+1 target keeps about 65 % of the rows because station coverage is irregular.
- R2 is low (0.16 in temporal CV): daily PM2.5 is noisy and rare extreme days dominate RMSE.
- The model under-predicts high-pollution days and slightly over-predicts clean days.
- Spatial folds keep the original dates (not a future forecast). Random CV is optimistic.
- Five folds give low statistical power; no formal significance test is included.
- The test period covers 53 station ids (35 in the partial year 2026) against 71 in development.
