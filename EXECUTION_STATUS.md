# Execution status - Part 2, XGBoost (G8)

Status: **complete**. Every requested experiment for the XGBoost model (G8) was executed on the
teacher's official dataset and official folds. No result in this folder is estimated or invented:
all numbers come from the executed pipeline and the executed notebook.

- Execution date: 2026-12-24
- Machine: Windows 11, 8 CPU threads (Intel x64), Anaconda Python 3.14.6
- Versions: pandas 3.0.3, numpy 2.4.6, scikit-learn 1.9.0, xgboost 3.4.1, matplotlib 3.11.0,
  scipy 1.18.0, joblib 1.5.3, python-docx 1.2.0, python-pptx 1.0.2, nbformat 5.10.4,
  nbconvert 7.17.1 (full list in `requirements.txt`)
- Random seed: 42 everywhere (random search, random folds given by the teacher, bootstrap,
  permutation importance, XGBoost)

## 1. Steps executed

| Step | Command | Result |
| --- | --- | --- |
| Full pipeline (baseline, search, robustness, 3 CV schemes, training size, final test, importance, figures) | `python run_xgboost_part2.py` | exit code 0, 661 s standalone |
| Notebook build + full execution (re-runs the same pipeline and saves the same results) | `python scripts/make_notebook.py` | exit code 0, 796 s; `02_xgboost_part2.ipynb` has outputs in all 18 code cells and 0 errors; the saved result files come from this run |
| Documents from result CSVs | `python scripts/build_documents.py` | exit code 0; 4 documents written |
| Target audit vs Part 1 raw PM2.5 | `python scripts/verify_target_alignment.py --raw <Part 1 pm25.csv>` | exit code 0; `results/target_alignment_audit.csv` |

## 2. Data audit (teacher's official files)

- `shared_cleaned_dataset.csv`: 40,393 rows, 17 columns, 2016-11-25 to 2026-04-06, 2,298 dates,
  80 station ids, 76 station names (4 names are shared by two ids), 0 duplicate (id, date) rows.
- `set` / `fold`: 3,532 rows `training` with fold -1; 27,640 rows `validation` with fold 0..4;
  9,221 rows `test` with fold -1. No `validation` row has fold -1.
- The teacher's `target` is the same-day PM2.5 (correlation 0.9999995 with Part 1 raw values,
  99.71 % exact, next-day correlation 0.27). Decision: build the day-ahead target J+1 from the same
  station id and the exact next calendar day. Rows without that day are excluded.
- Usable rows after target alignment: 20,409 development rows of 31,172; 6,457 test rows of 9,221.
  Development rows dated 2024-12-31 (29 rows) are excluded because their J+1 label lies in the test period.
- Official fold sizes after target alignment (train / validation): temporal 2,421/2,236;
  4,654/2,495; 7,126/3,441; 10,594/4,099; 14,681/5,716. Spatial 16,356/4,053; 16,248/4,161;
  16,280/4,129; 16,387/4,022; 16,365/4,044. Random 16,303/4,106; 16,328/4,081; 16,358/4,051;
  16,326/4,083; 16,321/4,088.
- Checks (`results/leakage_checks.csv`, `results/fold_definitions_used.csv`): no row overlap inside
  any fold; temporal training label dates always before validation feature dates; spatial station
  id sets disjoint (0 shared stations); no test row in any development fold.
- No missing values in AOD, meteorology, calendar and target; NO2/CO/O3 missing about 5.9 % of all
  rows (about 7.7-7.9 % of the usable development rows). No imputation, no scaling.

## 3. Experiments completed

| Experiment | What was run | Output |
| --- | --- | --- |
| Baseline XGBoost | 100 trees, lr 0.3, depth 6, subsample 1.0, seed 42, on temporal folds | `results.csv`, `cv_summary.csv`, `hyperparameters.csv` |
| Hyperparameter search | RandomizedSearchCV, 50 evaluations of the 144-point space, temporal folds only, 403.2 s in the saved run (343.5 s standalone) | `hyperparameters.csv` (50 rows) |
| Top 3 + robustness | 3 best distinct configs + each parameter moved one grid step above/below (16 rows) | `hyperparameters.csv` (stage = robustness) |
| Temporal CV | 5 official folds, selected and baseline and top 2-3 | `results.csv`, `fig_temporal_cv.png` |
| Spatial CV | 5 official folds grouped by station id | `results.csv`, `fig_spatial_cv.png` |
| Random CV | 5 official folds (diagnostic) | `results.csv`, `fig_random_cv.png` |
| Optimism gaps | random - temporal, random - spatial for all 4 configs | `optimism_gaps.csv`, `fig_validation_comparison.png` |
| Training-size sensitivity | 10/25/50/75/100 % chronological prefixes, validation = last temporal fold (5,716 rows), baseline + top 3 | `training_size_sensitivity.csv`, `fig_training_size_sensitivity.png` |
| Final independent test | selected config trained on all 20,409 development rows, one evaluation on 6,457 test rows | `final_test_results.csv`, `test_predictions.csv`, `fig_actual_vs_predicted.png`, `fig_residual_analysis.png` |
| Feature importance | gain/weight/cover of final model + permutation importance on the 5 temporal validation folds (3 repeats) | `feature_importance.csv`, `fig_feature_importance.png` |
| Bootstrap CI | 10,000 resamples of pooled out-of-fold predictions per config and scheme, seed 42 | `cv_summary.csv` |
| Model file / cost | final model saved as `.ubj`; fit time, search time, inference time and size recorded | `final_test_results.csv`, `run_metadata.json` |

## 4. Headline results (actual)

- Selected configuration: n_estimators = 500, learning_rate = 0.01, max_depth = 3, subsample = 1.0.
- Temporal CV RMSE: baseline 10.22 ± 3.21 -> selected 8.95 ± 2.35 µg/m³ (-12.4 %).
- Spatial CV RMSE: baseline 9.62 ± 2.23 -> selected 8.66 ± 2.01 µg/m³ (-10.0 %).
- Random CV RMSE: baseline 8.89 ± 2.03 -> selected 8.52 ± 2.20 µg/m³ (-4.1 %).
- Optimism gaps (selected): random - temporal = -0.428, random - spatial = -0.136 µg/m³.
- Training-size sensitivity (selected): 9.49 (10 %) -> 9.31 (100 %); total change 1.9 % (< 5 %).
- Final independent test: RMSE 5.55, MAE 3.58, R2 0.315, MAPE 92.0 % on 6,457 rows.
  Test RMSE is lower than temporal CV because the test labels contain fewer extreme values
  (max 168 vs 485 µg/m³) and cover 53 stations instead of 71.
- Final model: 500 trees, 19 features, 573 KB, training 3.6 s, inference 0.068 s for 6,457 rows (values in `final_test_results.csv`).

## 5. Experiments NOT done, or limited (honest list)

- Only XGBoost (G8) was studied. Comparisons with the other groups (G1-G26) and paired
  significance tests are not part of this folder; they belong to the consolidated project.
- SHAP is not used (optional in the brief). Permutation importance and gain importance are provided.
- The random search visited 50 of the 144 grid points, as required by the maximum budget of 50
  evaluations. The top three configurations differ only in `subsample` (0.8 / 0.9 / 1.0) because
  the other two best values are fixed (500 trees, learning_rate 0.01, max_depth 3).
- MAPE is reported but is not meaningful for values close to 0; it was not used for decisions.
- The target correction (same-day -> J+1) is a data-alignment decision that reduces the usable
  rows to about 65 %. This is documented in the report, README and notebook. The teacher's folds
  were kept and only filtered to rows with a valid J+1 target.

## 6. Verification performed

- The full pipeline was run three times (standalone twice, once inside the notebook). Every run
  gave identical metric values (same seeds); only the measured times differ slightly. The files in
  `results/` come from the last run (the executed notebook).
- Notebook executed top to bottom with nbconvert (exit code 0, 0 error outputs); the saved
  notebook contains the outputs of all 18 code cells.
- Documents read all numbers from the saved CSVs; the files exist and open (checked with
  python-docx / python-pptx; slide count = 9). Slides and report pages were rendered with
  PowerPoint/Word and visually inspected.
- Final ZIP checked to contain all required files (list in README section 3).
