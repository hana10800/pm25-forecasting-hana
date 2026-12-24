"""
Part 2 - PM2.5 Forecasting - XGBoost (G8)
=========================================

This script does the complete Part 2 for the XGBoost model:
  1. loads the teacher's official shared dataset and the three official fold files,
  2. checks the data and fixes the target alignment for day-ahead forecasting (J+1),
  3. trains the XGBoost baseline (100 trees, learning_rate=0.3, max_depth=6, seed=42),
  4. runs a 50-evaluation random search on the teacher's temporal folds,
  5. keeps the top 3 configurations and tests their robustness (one grid step above/below),
  6. evaluates the baseline and the top 3 configurations on temporal, spatial and random CV,
  7. runs the training-size sensitivity experiment (10, 25, 50, 75, 100 %),
  8. trains the selected model on all development data and tests it once on the test set,
  9. computes feature importance (gain + permutation importance),
 10. saves all result tables, figures, the model file and run metadata.

Run it with:   python run_xgboost_part2.py
All paths are relative to this file, so it works on Windows and on Linux/Mac.

The notebook 02_xgboost_part2.ipynb imports the functions from this file and
shows the same steps with explanations.
"""

import json
import os
import platform
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV

# ---------------------------------------------------------------------------
# paths and global settings
# ---------------------------------------------------------------------------
SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "official"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

for folder in (RESULTS_DIR, FIGURES_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# names of the official files (copied unchanged from the teacher's ZIP)
DATASET_FILE = "shared_cleaned_dataset.csv"
FOLD_FILES = {
    "temporal": "folds_temporal.json",
    "spatial": "folds_spatial.json",
    "random": "folds_standard.json",
}

# columns that are identifiers / metadata: never used as predictors
ID_COLUMNS = ["row_id", "date", "fold", "set", "id", "latitude", "longitude", "sensor_name"]

# predictors used by the model
# base columns from the teacher file + simple derived features + past-only lag/rolling features
BASE_FEATURES = [
    "AOD", "NO2", "CO", "O3",
    "temperature_celsius", "pressure_mb", "wind_u", "wind_v",
]
LAG_FEATURES = [
    "AOD_lag_1",
    "pm25_lag_1", "pm25_lag_2", "pm25_lag_3", "pm25_lag_7",
    "pm25_past_mean_3", "pm25_past_mean_7", "pm25_past_std_7",
]
FEATURES = BASE_FEATURES + ["wind_speed", "day_of_year_sin", "day_of_year_cos"] + LAG_FEATURES

# feature families (same idea as Part 1 feature_groups.json, used in the report)
FEATURE_GROUPS = {
    "AOD": ["AOD"],
    "NO2_CO_O3": ["NO2", "CO", "O3"],
    "meteorological": ["temperature_celsius", "pressure_mb", "wind_u", "wind_v", "wind_speed"],
    "calendar": ["day_of_year_sin", "day_of_year_cos"],
    "lag_rolling": LAG_FEATURES,
}

# target column we build: observed PM2.5 on the next calendar day (J+1)
TARGET = "target_next"

# professor's baseline configuration for G8 XGBoost
BASELINE_PARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.3,
    "max_depth": 6,
    "subsample": 1.0,
}

# professor's search space for G8 XGBoost
SEARCH_SPACE = {
    "n_estimators": [100, 200, 500],
    "learning_rate": [0.01, 0.05, 0.1, 0.3],
    "max_depth": [3, 6, 9],
    "subsample": [0.7, 0.8, 0.9, 1.0],
}
N_SEARCH_ITERATIONS = 50  # maximum number of evaluations

# fixed XGBoost settings that are not tuned
FIXED_PARAMS = {
    "objective": "reg:squarederror",  # regression with squared error = RMSE optimisation
    "tree_method": "hist",            # fast histogram tree building
    "random_state": SEED,
}

# palette, same colours as the Part 1 presentation
COL_DARK = "#2B2622"
COL_MUTED = "#7A716A"
COL_ACCENT = "#B5482A"
COL_SAND = "#D9D0C4"
COL_BG = "#F5F0E8"
CONFIG_COLORS = {"baseline": "#7A716A", "top1": "#B5482A", "top2": "#2F6F73", "top3": "#C99A2E"}
CONFIG_LABELS = {"baseline": "Baseline", "top1": "Top 1 (selected)", "top2": "Top 2", "top3": "Top 3"}


# ---------------------------------------------------------------------------
# 1. data loading, target alignment and audit
# ---------------------------------------------------------------------------
def load_official_data():
    """Load the teacher's dataset and the three official fold files."""
    df = pd.read_csv(DATA_DIR / DATASET_FILE, parse_dates=["date"])
    raw_n_cols = df.shape[1]
    df = df.sort_values(["date", "id"]).reset_index(drop=True)

    folds = {}
    for scheme, filename in FOLD_FILES.items():
        with open(DATA_DIR / filename, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # the teacher's JSON is a list of objects: {"fold": k, "train_indices": [...], "validation_indices": [...]}
        folds[scheme] = [
            {
                "fold": int(item["fold"]),
                "train_idx": np.asarray(item["train_indices"], dtype=int),
                "val_idx": np.asarray(item["validation_indices"], dtype=int),
            }
            for item in raw
        ]
    return df, folds, raw_n_cols


def add_features(df):
    """Add derived features. Every feature uses only information of the row date or the past.

    - wind_speed uses the two wind components of the same day.
    - day_of_year_sin / cos use the date of the row (calendar information).
    - Lag / rolling features use the observed PM2.5 (teacher column `target`, same date)
      and AOD of earlier calendar days of the SAME station id. A lag is only kept when a
      row exists on that exact calendar day, so lags never jump over a missing day.
    """
    df = df.copy()
    df["wind_speed"] = np.sqrt(df["wind_u"] ** 2 + df["wind_v"] ** 2)
    day_of_year = df["date"].dt.dayofyear.astype(float)
    df["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    # table used for the lags: observed PM2.5 and AOD at each (station id, date)
    obs = df[["id", "date", "target", "AOD"]].copy()

    def lag_of(column, lag_days, new_name):
        # value of `column` on day date - lag_days, same station id, exact calendar day only
        shifted = obs[["id", "date", column]].copy()
        shifted["date"] = shifted["date"] + pd.Timedelta(days=lag_days)
        shifted = shifted.rename(columns={column: new_name})
        return df[["id", "date"]].merge(shifted, on=["id", "date"], how="left")[new_name].to_numpy()

    df["AOD_lag_1"] = lag_of("AOD", 1, "AOD_lag_1")
    df["pm25_lag_1"] = lag_of("target", 1, "pm25_lag_1")
    df["pm25_lag_2"] = lag_of("target", 2, "pm25_lag_2")
    df["pm25_lag_3"] = lag_of("target", 3, "pm25_lag_3")
    df["pm25_lag_7"] = lag_of("target", 7, "pm25_lag_7")

    # past-only rolling statistics over the exact-day lags (missing days are skipped,
    # never filled with an older value)
    df["pm25_past_mean_3"] = df[["pm25_lag_1", "pm25_lag_2", "pm25_lag_3"]].mean(axis=1, skipna=True)
    df["pm25_past_mean_7"] = df[["pm25_lag_1", "pm25_lag_2", "pm25_lag_3", "pm25_lag_7"]].mean(axis=1, skipna=True)
    df["pm25_past_std_7"] = df[["pm25_lag_1", "pm25_lag_2", "pm25_lag_3", "pm25_lag_7"]].std(axis=1, ddof=1, skipna=True)
    return df


def add_next_day_target(df):
    """Build the day-ahead target: observed PM2.5 of the same station, next calendar day.

    The teacher's column `target` is the PM2.5 observed on the SAME date as the
    row (we checked it against Part 1 raw pm25: correlation 0.9999995, 99.7 %
    exact values). For a day-ahead forecast we need the PM2.5 of day t+1.
    We look for the row of the same station id on exactly the next calendar
    day and take its observed PM2.5 value (the teacher's `target`).
    If there is no row on that exact day, the next-day target stays empty (NaN).
    We never use the next available observation.
    """
    next_rows = df[["id", "date", "target"]].copy()
    next_rows["date"] = next_rows["date"] - pd.Timedelta(days=1)  # row of day t+1 becomes day t
    next_rows = next_rows.rename(columns={"target": TARGET})
    df = df.merge(next_rows, on=["id", "date"], how="left")
    return df


def prepare_data():
    """Load data, build target and features, split development / test, and
    translate the official fold indices into positions of the usable rows."""
    df, folds, raw_n_cols = load_official_data()
    df = add_features(df)
    df = add_next_day_target(df)

    # the independent test period starts on 2025-01-01. A development row dated
    # 2024-12-31 would need the 2025-01-01 observation as its label, which belongs
    # to the test period. We remove those development rows to keep the test period untouched.
    test_df = df[df["set"] == "test"].reset_index(drop=True)
    test_start = test_df["date"].min()
    dev_df = df[df["set"] != "test"].reset_index(drop=True)  # positions = teacher's fold indices

    border = (dev_df["date"] + pd.Timedelta(days=1)) >= test_start
    dev_df.loc[border, TARGET] = np.nan

    # usable = row has a valid next-day target
    dev_df["usable"] = dev_df[TARGET].notna()
    test_df["usable"] = test_df[TARGET].notna()

    # translate folds: keep official indices, then drop rows without a valid target
    usable = dev_df["usable"].to_numpy()
    official_folds = {}
    for scheme, scheme_folds in folds.items():
        official_folds[scheme] = []
        for fold in scheme_folds:
            tr = fold["train_idx"][usable[fold["train_idx"]]]
            va = fold["val_idx"][usable[fold["val_idx"]]]
            official_folds[scheme].append({"fold": fold["fold"], "train_idx": tr, "val_idx": va})

    info = {
        "n_rows_total": int(len(df)),
        "n_cols_official": int(raw_n_cols),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "n_stations_id": int(df["id"].nunique()),
        "n_station_names": int(df["sensor_name"].nunique()),
        "n_dates": int(df["date"].nunique()),
        "set_counts": df["set"].value_counts().to_dict(),
        "fold_counts": {int(k): int(v) for k, v in df["fold"].value_counts().sort_index().items()},
        "n_dev_rows": int(len(dev_df)),
        "n_test_rows": int(len(test_df)),
        "n_dev_usable": int(dev_df["usable"].sum()),
        "n_test_usable": int(test_df["usable"].sum()),
        "n_dev_no_next_day": int((~dev_df["usable"]).sum()),
        "n_test_no_next_day": int((~test_df["usable"]).sum()),
        "n_dev_border_rows_removed": int(border.sum()),
        "dev_date_min": str(dev_df["date"].min().date()),
        "dev_date_max": str(dev_df["date"].max().date()),
        "test_date_min": str(test_df["date"].min().date()),
        "test_date_max": str(test_df["date"].max().date()),
        "duplicates_id_date": int(dev_df.duplicated(["id", "date"]).sum()),
        "missing_base_features": {c: int(df[c].isna().sum()) for c in BASE_FEATURES},
    }
    return dev_df, test_df, official_folds, info


def save_fold_definitions(dev_df, folds):
    """Save a readable table of the official folds after the target alignment."""
    rows = []
    for scheme, scheme_folds in folds.items():
        for f in scheme_folds:
            tr, va = f["train_idx"], f["val_idx"]
            rows.append({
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
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "fold_definitions_used.csv", index=False)
    return table


# ---------------------------------------------------------------------------
# 2. metrics and bootstrap confidence interval
# ---------------------------------------------------------------------------
def regression_metrics(y_true, y_pred):
    """RMSE, MAE, R2 and MAPE (%) for one set of predictions."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    error = y_pred - y_true
    rmse = float(np.sqrt(np.mean(error ** 2)))
    mae = float(np.mean(np.abs(error)))
    ss_res = float(np.sum(error ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    # MAPE is defined because every observed PM2.5 is positive, but values close to 0
    # make MAPE explode. We report it as a diagnostic only.
    mape = float(np.mean(np.abs(error / y_true)) * 100.0)
    return {"rmse": rmse, "mae": mae, "r2": r2, "mape": mape}


def bootstrap_ci(y_true, y_pred, n_boot=10000, seed=SEED, chunk=250):
    """95 % bootstrap confidence interval for RMSE, MAE and R2.

    We resample the out-of-fold (observation, prediction) pairs with replacement
    10,000 times and keep the 2.5 % and 97.5 % quantiles.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    store = {"rmse": np.empty(n_boot), "mae": np.empty(n_boot), "r2": np.empty(n_boot)}
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(b, n))
        yy = y_true[idx]
        pp = y_pred[idx]
        err = pp - yy
        store["rmse"][done:done + b] = np.sqrt(np.mean(err ** 2, axis=1))
        store["mae"][done:done + b] = np.mean(np.abs(err), axis=1)
        ss_res = np.sum(err ** 2, axis=1)
        ss_tot = np.sum((yy - yy.mean(axis=1, keepdims=True)) ** 2, axis=1)
        store["r2"][done:done + b] = 1.0 - ss_res / ss_tot
        done += b
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in store.items()}


# ---------------------------------------------------------------------------
# 3. model helper
# ---------------------------------------------------------------------------
def make_model(params, n_jobs=1):
    """Create an XGBoost regressor with fixed settings plus the given params."""
    all_params = dict(FIXED_PARAMS)
    all_params.update(params)
    all_params["n_jobs"] = n_jobs
    return xgb.XGBRegressor(**all_params)


def cross_validate_config(config_id, params, X, y, splits, xgb_n_jobs=1):
    """Run one configuration on a list of (train_positions, validation_positions) folds.

    Returns the fold metrics table and the out-of-fold predictions for all folds.
    """
    rows = []
    oof_true, oof_pred, oof_pos = [], [], []
    for k, fold in enumerate(splits):
        tr, va = fold["train_idx"], fold["val_idx"]
        model = make_model(params, n_jobs=xgb_n_jobs)
        t0 = time.perf_counter()
        model.fit(X[tr], y[tr])
        train_seconds = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = model.predict(X[va])
        inference_seconds = time.perf_counter() - t1
        m = regression_metrics(y[va], pred)
        rows.append({
            "config_id": config_id,
            "fold": fold["fold"],
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "rmse": m["rmse"],
            "mae": m["mae"],
            "r2": m["r2"],
            "mape": m["mape"],
            "train_seconds": train_seconds,
            "inference_seconds": inference_seconds,
        })
        oof_true.append(y[va])
        oof_pred.append(pred)
        oof_pos.append(va)
    fold_df = pd.DataFrame(rows)
    oof = {
        "y_true": np.concatenate(oof_true),
        "y_pred": np.concatenate(oof_pred),
        "pos": np.concatenate(oof_pos),
    }
    return fold_df, oof


def summarize_cv(fold_df, oof, config_id, scheme):
    """Mean, std, bootstrap CI and runtimes for one configuration and one scheme."""
    ci = bootstrap_ci(oof["y_true"], oof["y_pred"])
    pooled = regression_metrics(oof["y_true"], oof["y_pred"])
    out = {"config_id": config_id, "scheme": scheme}
    for metric in ["rmse", "mae", "r2", "mape"]:
        out[f"{metric}_mean"] = float(fold_df[metric].mean())
        out[f"{metric}_std"] = float(fold_df[metric].std(ddof=1))
    for metric in ["rmse", "mae", "r2"]:
        out[f"{metric}_ci_low"] = ci[metric][0]
        out[f"{metric}_ci_high"] = ci[metric][1]
    out["mape_pooled"] = pooled["mape"]
    out["n_val_total"] = int(len(oof["y_true"]))
    out["mean_train_seconds"] = float(fold_df["train_seconds"].mean())
    out["mean_inference_seconds"] = float(fold_df["inference_seconds"].mean())
    return out


def evaluate_all_schemes(configs, X, y, folds, n_jobs=4):
    """Evaluate every configuration on temporal, spatial and random CV.

    configs: list of (config_id, params).
    """
    jobs = [(config_id, scheme, params) for config_id, params in configs for scheme in ["temporal", "spatial", "random"]]

    def run_job(job):
        config_id, scheme, params = job
        fold_df, oof = cross_validate_config(config_id, params, X, y, folds[scheme], xgb_n_jobs=2)
        fold_df.insert(0, "scheme", scheme)
        return summarize_cv(fold_df, oof, config_id, scheme), fold_df

    results = joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(run_job)(j) for j in jobs)
    summary_df = pd.DataFrame([r[0] for r in results])
    folds_df = pd.concat([r[1] for r in results], ignore_index=True)
    return folds_df, summary_df


# ---------------------------------------------------------------------------
# 4. hyperparameter search and robustness
# ---------------------------------------------------------------------------
def run_hyperparameter_search(X, y, temporal_splits, n_jobs=8):
    """RandomizedSearchCV on the teacher's temporal folds only.

    Only training folds are used for fitting and only the validation folds of the
    temporal scheme give the score. The test rows are not in X here.
    The search space is the professor's search space for G8.
    """
    estimator = make_model(BASELINE_PARAMS, n_jobs=1)
    # scikit-learn wants a list of (train, validation) position tuples
    cv_list = [(fold["train_idx"], fold["val_idx"]) for fold in temporal_splits]
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=SEARCH_SPACE,
        n_iter=N_SEARCH_ITERATIONS,
        scoring="neg_root_mean_squared_error",
        cv=cv_list,  # official temporal folds
        random_state=SEED,
        n_jobs=n_jobs,
        refit=False,
        verbose=0,
    )
    t0 = time.perf_counter()
    search.fit(X, y)
    search_seconds = time.perf_counter() - t0

    rows = []
    for i in range(len(search.cv_results_["params"])):
        p = search.cv_results_["params"][i]
        rows.append({
            "n_estimators": int(p["n_estimators"]),
            "learning_rate": float(p["learning_rate"]),
            "max_depth": int(p["max_depth"]),
            "subsample": float(p["subsample"]),
            "cv_rmse_mean": float(-search.cv_results_["mean_test_score"][i]),
            "cv_rmse_std": float(search.cv_results_["std_test_score"][i]),
            "cv_rmse_ci95_halfwidth": float(search.cv_results_["std_test_score"][i] / np.sqrt(5) * 2.776),
            "mean_fit_seconds": float(search.cv_results_["mean_fit_time"][i]),
        })
    results_df = pd.DataFrame(rows)
    results_df["cv_rank"] = results_df["cv_rmse_mean"].rank(method="first").astype(int)
    results_df = results_df.sort_values("cv_rmse_mean").reset_index(drop=True)
    return search, results_df, search_seconds


def grid_neighbours(value, values):
    """Return the values one grid step below and one grid step above `value`."""
    values = sorted(values)
    i = values.index(value)
    out = []
    if i > 0:
        out.append(values[i - 1])
    if i < len(values) - 1:
        out.append(values[i + 1])
    return out


def robustness_variants(top_configs):
    """For each top configuration, vary one key parameter one step above/below."""
    rows = []
    for config_id, cfg in top_configs.items():
        rows.append({"parent": config_id, "varied_param": "none", "varied_value": np.nan, "params": dict(cfg)})
        for param, values in SEARCH_SPACE.items():
            for new_value in grid_neighbours(cfg[param], values):
                new_cfg = dict(cfg)
                new_cfg[param] = new_value
                rows.append({"parent": config_id, "varied_param": param, "varied_value": new_value, "params": new_cfg})
    return rows


def run_robustness(variants, X, y, temporal_splits, n_jobs=8):
    """Evaluate the robustness variants on the teacher's temporal folds."""

    def run_one(v):
        fold_df, _ = cross_validate_config(v["parent"], v["params"], X, y, temporal_splits, xgb_n_jobs=2)
        return {
            "parent": v["parent"],
            "varied_param": v["varied_param"],
            "varied_value": v["varied_value"],
            "n_estimators": v["params"]["n_estimators"],
            "learning_rate": v["params"]["learning_rate"],
            "max_depth": v["params"]["max_depth"],
            "subsample": v["params"]["subsample"],
            "temporal_rmse_mean": float(fold_df["rmse"].mean()),
            "temporal_rmse_std": float(fold_df["rmse"].std(ddof=1)),
            "temporal_mae_mean": float(fold_df["mae"].mean()),
            "temporal_r2_mean": float(fold_df["r2"].mean()),
        }

    out = joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(run_one)(v) for v in variants)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# 5. training-size sensitivity
# ---------------------------------------------------------------------------
def run_training_size(config_list, X, y, dev_df, temporal_splits, fractions=(0.10, 0.25, 0.50, 0.75, 1.00)):
    """Train on chronological prefixes of the development data and validate on the
    next temporal block.

    The validation block is the last official temporal fold (fold 4 validation,
    2024-02-21 to 2024-12-31). The training pool is the training part of that
    same official fold (all development data before it). For each fraction we
    keep the first fraction of the training pool in chronological order.
    """
    last_fold = temporal_splits[-1]
    pool = np.sort(last_fold["train_idx"])
    va = last_fold["val_idx"]
    rows = []
    for config_id, params in config_list:
        for fraction in fractions:
            n = int(round(fraction * len(pool)))
            tr = pool[:n]
            model = make_model(params, n_jobs=4)
            t0 = time.perf_counter()
            model.fit(X[tr], y[tr])
            train_seconds = time.perf_counter() - t0
            pred = model.predict(X[va])
            m = regression_metrics(y[va], pred)
            rows.append({
                "config_id": config_id,
                "fraction": fraction,
                "n_train": int(n),
                "train_date_start": str(dev_df["date"].iloc[tr].min().date()),
                "train_date_end": str(dev_df["date"].iloc[tr].max().date()),
                "n_val": int(len(va)),
                "val_date_start": str(dev_df["date"].iloc[va].min().date()),
                "val_date_end": str(dev_df["date"].iloc[va].max().date()),
                "rmse": m["rmse"],
                "mae": m["mae"],
                "r2": m["r2"],
                "mape": m["mape"],
                "train_seconds": train_seconds,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. final model, test evaluation and feature importance
# ---------------------------------------------------------------------------
def train_final_model(selected_params, X, y, dev_df):
    """Train the selected configuration on all usable development rows."""
    X_train = pd.DataFrame(X, columns=FEATURES)
    model = make_model(selected_params, n_jobs=4)
    t0 = time.perf_counter()
    model.fit(X_train, y)
    fit_seconds = time.perf_counter() - t0
    return model, fit_seconds


def evaluate_test(model, test_df):
    """Evaluate the final model once on the independent test rows with a valid J+1 target."""
    test_usable = test_df[test_df["usable"]].reset_index(drop=True)
    X_test = test_usable[FEATURES]
    t0 = time.perf_counter()
    pred = model.predict(X_test)
    inference_seconds = time.perf_counter() - t0
    observed = test_usable[TARGET].to_numpy()
    m = regression_metrics(observed, pred)

    pred_df = pd.DataFrame({
        "date": test_usable["date"].dt.strftime("%Y-%m-%d"),
        "target_date": (test_usable["date"] + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"),
        "id": test_usable["id"],
        "sensor_name": test_usable["sensor_name"],
        "latitude": test_usable["latitude"],
        "longitude": test_usable["longitude"],
        "observed_pm25_next_day": observed,
        "predicted_pm25_next_day": pred,
        "residual": pred - observed,
    })

    # error tables that help interpretation
    pred_df["year_month"] = pred_df["date"].str.slice(0, 7)
    monthly = pred_df.groupby("year_month").apply(
        lambda g: pd.Series({
            "n": len(g),
            "rmse": regression_metrics(g["observed_pm25_next_day"], g["predicted_pm25_next_day"])["rmse"],
            "mae": regression_metrics(g["observed_pm25_next_day"], g["predicted_pm25_next_day"])["mae"],
        }),
        include_groups=False,
    ).reset_index()

    bins = [-0.001, 10, 25, 50, np.inf]
    labels = ["<10", "10-25", "25-50", ">50"]
    pred_df["level"] = pd.cut(pred_df["observed_pm25_next_day"], bins=bins, labels=labels)
    by_level = pred_df.groupby("level", observed=False).apply(
        lambda g: pd.Series({
            "n": len(g),
            "rmse": float(np.sqrt(np.mean(g["residual"] ** 2))),
            "mae": float(np.mean(np.abs(g["residual"]))),
            "mean_bias": float(g["residual"].mean()),
        }),
        include_groups=False,
    ).reset_index()

    extras = {
        "bias_mean_error": float(np.mean(pred - observed)),
        "median_abs_error": float(np.median(np.abs(pred - observed))),
        "n_test_obs_above_25": int((observed > 25).sum()),
        "n_test_obs_above_50": int((observed > 50).sum()),
        "prediction_min": float(pred.min()),
        "prediction_max": float(pred.max()),
    }
    return m, extras, pred_df, monthly, by_level, inference_seconds


def compute_feature_importance(selected_params, X, y, temporal_splits, final_model):
    """Gain importance of the final model + permutation importance on temporal validation folds."""
    booster = final_model.get_booster()
    gain = booster.get_score(importance_type="gain")
    weight = booster.get_score(importance_type="weight")
    cover = booster.get_score(importance_type="cover")
    total_gain = booster.get_score(importance_type="total_gain")

    # permutation importance: for each temporal fold, train on the fold and permute on its validation rows
    perm_rows = []
    X_df = pd.DataFrame(X, columns=FEATURES)
    for fold in temporal_splits:
        tr, va = fold["train_idx"], fold["val_idx"]
        model = make_model(selected_params, n_jobs=2)
        model.fit(X_df.iloc[tr], y[tr])
        res = permutation_importance(
            model, X_df.iloc[va], y[va],
            scoring="neg_root_mean_squared_error",
            n_repeats=3, random_state=SEED, n_jobs=1,
        )
        for j, feature in enumerate(FEATURES):
            perm_rows.append({
                "fold": fold["fold"],
                "feature": feature,
                "importance": float(res.importances_mean[j]),
                "importance_std_within_fold": float(res.importances_std[j]),
            })
    perm_df = pd.DataFrame(perm_rows)
    perm_summary = perm_df.groupby("feature")["importance"].agg(["mean", "std"]).reset_index()
    perm_summary = perm_summary.rename(columns={"mean": "perm_importance_mean", "std": "perm_importance_fold_std"})

    fi = pd.DataFrame({
        "feature": FEATURES,
        "gain": [gain.get(f, 0.0) for f in FEATURES],
        "weight": [weight.get(f, 0.0) for f in FEATURES],
        "cover": [cover.get(f, 0.0) for f in FEATURES],
        "total_gain": [total_gain.get(f, 0.0) for f in FEATURES],
    })
    fi = fi.merge(perm_summary, on="feature", how="left")
    family = {f: fam for fam, flist in FEATURE_GROUPS.items() for f in flist}
    fi["family"] = fi["feature"].map(family)
    fi["gain_share_percent"] = 100.0 * fi["gain"] / fi["gain"].sum() if fi["gain"].sum() > 0 else 0.0
    fi["gain_rank"] = fi["gain"].rank(ascending=False, method="first").astype(int)
    fi["perm_rank"] = fi["perm_importance_mean"].rank(ascending=False, method="first").astype(int)
    fi = fi.sort_values("gain", ascending=False).reset_index(drop=True)
    return fi, perm_df


# ---------------------------------------------------------------------------
# 7. figures
# ---------------------------------------------------------------------------
def _style_axis(ax):
    ax.set_facecolor(COL_BG)
    ax.figure.set_facecolor(COL_BG)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(COL_MUTED)
    ax.tick_params(colors=COL_DARK, labelsize=9)
    ax.yaxis.label.set_color(COL_DARK)
    ax.xaxis.label.set_color(COL_DARK)
    ax.title.set_color(COL_DARK)


def _save(fig, name):
    fig.savefig(FIGURES_DIR / name, dpi=150, bbox_inches="tight", facecolor=COL_BG)
    plt.close(fig)


def plot_scheme_cv(folds_df, summary_df, scheme, title, filename):
    """Left: RMSE of each fold per configuration. Right: mean RMSE with std error bar."""
    configs = ["baseline", "top1", "top2", "top3"]
    fold_ids = sorted(folds_df["fold"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    width = 0.2
    x = np.arange(len(fold_ids))
    for i, cid in enumerate(configs):
        sub = folds_df[(folds_df["scheme"] == scheme) & (folds_df["config_id"] == cid)].sort_values("fold")
        ax.bar(x + (i - 1.5) * width, sub["rmse"], width=width * 0.92, label=CONFIG_LABELS[cid],
               color=CONFIG_COLORS[cid])
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {f + 1}" for f in fold_ids])
    ax.set_ylabel("RMSE (µg/m³)")
    ax.set_title(f"{title}\nRMSE per fold", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _style_axis(ax)

    ax = axes[1]
    x = np.arange(len(configs))
    means = [summary_df[(summary_df["scheme"] == scheme) & (summary_df["config_id"] == cid)]["rmse_mean"].iloc[0] for cid in configs]
    stds = [summary_df[(summary_df["scheme"] == scheme) & (summary_df["config_id"] == cid)]["rmse_std"].iloc[0] for cid in configs]
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=[CONFIG_COLORS[c] for c in configs], width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABELS[c].replace(" (selected)", "\n(selected)") for c in configs], fontsize=8)
    ax.set_ylabel("mean RMSE ± std (µg/m³)")
    ax.set_title(f"{title}\nmean RMSE across folds", fontsize=11)
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{m:.2f}", ha="center", va="bottom", fontsize=8, color=COL_DARK)
    _style_axis(ax)
    fig.tight_layout()
    _save(fig, filename)


def make_figures():
    """Create every figure from the saved result tables."""
    results = pd.read_csv(RESULTS_DIR / "results.csv")
    summary = pd.read_csv(RESULTS_DIR / "cv_summary.csv")
    ts = pd.read_csv(RESULTS_DIR / "training_size_sensitivity.csv")
    pred = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    fi = pd.read_csv(RESULTS_DIR / "feature_importance.csv")

    plot_scheme_cv(results, summary, "temporal", "Temporal CV (5 folds, 1-day gap)", "fig_temporal_cv.png")
    plot_scheme_cv(results, summary, "spatial", "Spatial CV (5 folds, grouped by station id)", "fig_spatial_cv.png")
    plot_scheme_cv(results, summary, "random", "Random CV (5 folds, seed 42, diagnostic only)", "fig_random_cv.png")

    # optimism gaps
    fig, ax = plt.subplots(figsize=(7, 3.8))
    configs = ["baseline", "top1", "top2", "top3"]
    x = np.arange(len(configs))
    g1 = []
    g2 = []
    for cid in configs:
        r = summary[(summary["scheme"] == "random") & (summary["config_id"] == cid)]["rmse_mean"].iloc[0]
        t = summary[(summary["scheme"] == "temporal") & (summary["config_id"] == cid)]["rmse_mean"].iloc[0]
        s = summary[(summary["scheme"] == "spatial") & (summary["config_id"] == cid)]["rmse_mean"].iloc[0]
        g1.append(r - t)
        g2.append(r - s)
    ax.bar(x - 0.18, g1, width=0.34, color=COL_ACCENT, label="Random CV − Temporal CV")
    ax.bar(x + 0.18, g2, width=0.34, color=COL_MUTED, label="Random CV − Spatial CV")
    ax.axhline(0, color=COL_DARK, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABELS[c] for c in configs], fontsize=8)
    ax.set_ylabel("RMSE gap (µg/m³)")
    ax.set_title("Optimism gaps of random CV", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _style_axis(ax)
    _save(fig, "fig_validation_comparison.png")

    # training size sensitivity
    fig, ax = plt.subplots(figsize=(7, 4))
    for cid in ["baseline", "top1", "top2", "top3"]:
        sub = ts[ts["config_id"] == cid].sort_values("fraction")
        ax.plot(sub["fraction"] * 100, sub["rmse"], marker="o", color=CONFIG_COLORS[cid], label=CONFIG_LABELS[cid])
    ax.set_xlabel("Training size (% of the development training pool)")
    ax.set_ylabel("Validation RMSE (µg/m³)")
    ax.set_title("Training-size sensitivity (validation = last temporal fold)", fontsize=11)
    ax.set_xticks([10, 25, 50, 75, 100])
    ax.legend(frameon=False, fontsize=8)
    _style_axis(ax)
    _save(fig, "fig_training_size_sensitivity.png")

    # actual vs predicted (test)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    ax.scatter(pred["observed_pm25_next_day"], pred["predicted_pm25_next_day"], s=5, alpha=0.25, color=COL_ACCENT)
    lim = [0, max(pred["observed_pm25_next_day"].max(), pred["predicted_pm25_next_day"].max()) * 1.03]
    ax.plot(lim, lim, color=COL_DARK, linewidth=1, linestyle="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Observed PM2.5 on day J+1 (µg/m³)")
    ax.set_ylabel("Predicted PM2.5 (µg/m³)")
    m = regression_metrics(pred["observed_pm25_next_day"], pred["predicted_pm25_next_day"])
    ax.set_title(f"Final test set, n = {len(pred):,}\nRMSE {m['rmse']:.2f} · MAE {m['mae']:.2f} · R² {m['r2']:.3f}", fontsize=10)
    _style_axis(ax)
    ax = axes[1]
    maxv = 60
    sub = pred[pred["observed_pm25_next_day"] <= maxv]
    ax.scatter(sub["observed_pm25_next_day"], sub["predicted_pm25_next_day"], s=6, alpha=0.25, color=COL_ACCENT)
    ax.plot([0, maxv], [0, maxv], color=COL_DARK, linewidth=1, linestyle="--")
    ax.set_xlim(0, maxv)
    ax.set_ylim(0, maxv)
    ax.set_xlabel("Observed PM2.5 on day J+1 (µg/m³)")
    ax.set_ylabel("Predicted PM2.5 (µg/m³)")
    ax.set_title("Zoom on values up to 60 µg/m³", fontsize=10)
    _style_axis(ax)
    fig.tight_layout()
    _save(fig, "fig_actual_vs_predicted.png")

    # residuals
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    resid = pred["residual"]
    ax = axes[0]
    ax.hist(resid, bins=80, color=COL_ACCENT, alpha=0.85)
    ax.axvline(0, color=COL_DARK, linewidth=1)
    ax.set_xlabel("Residual = predicted − observed (µg/m³)")
    ax.set_ylabel("Number of test rows")
    ax.set_title(f"Residual distribution\nmean {resid.mean():.2f}, median {resid.median():.2f}", fontsize=10)
    _style_axis(ax)
    ax = axes[1]
    ax.scatter(pred["predicted_pm25_next_day"], resid, s=5, alpha=0.25, color=COL_ACCENT)
    ax.axhline(0, color=COL_DARK, linewidth=1)
    ax.set_xlim(0, 80)
    ax.set_ylim(-60, 60)
    ax.set_xlabel("Predicted PM2.5 (µg/m³)")
    ax.set_ylabel("Residual (µg/m³)")
    ax.set_title("Residuals vs predictions", fontsize=10)
    _style_axis(ax)
    ax = axes[2]
    levels = pd.read_csv(RESULTS_DIR / "test_errors_by_level.csv")
    ax.bar(levels["level"], levels["rmse"], color=COL_ACCENT, width=0.6)
    ax.set_xlabel("Observed PM2.5 level (µg/m³)")
    ax.set_ylabel("RMSE (µg/m³)")
    ax.set_title("RMSE by pollution level (test)", fontsize=10)
    for i, row in levels.iterrows():
        ax.text(i, row["rmse"], f"{row['rmse']:.1f}", ha="center", va="bottom", fontsize=8, color=COL_DARK)
    _style_axis(ax)
    fig.tight_layout()
    _save(fig, "fig_residual_analysis.png")

    # feature importance
    fi_sorted = fi.sort_values("gain", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.barh(fi_sorted["feature"], fi_sorted["gain_share_percent"], color=COL_ACCENT)
    ax.set_xlabel("Share of total gain importance (%)")
    ax.set_title("XGBoost gain importance (final model)", fontsize=10)
    _style_axis(ax)
    ax = axes[1]
    fi_perm = fi.sort_values("perm_importance_mean", ascending=True)
    ax.barh(fi_perm["feature"], fi_perm["perm_importance_mean"], xerr=fi_perm["perm_importance_fold_std"], capsize=3, color=COL_MUTED)
    ax.set_xlabel("Increase of RMSE after permutation (µg/m³)")
    ax.set_title("Permutation importance, temporal folds", fontsize=10)
    _style_axis(ax)
    fig.tight_layout()
    _save(fig, "fig_feature_importance.png")


# ---------------------------------------------------------------------------
# 8. main pipeline
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("PM2.5 forecasting - Part 2 - XGBoost (G8)")
    print("=" * 70)
    t_start = time.perf_counter()

    # ---- data -------------------------------------------------------------
    dev_df, test_df, folds, info = prepare_data()
    print(f"teacher dataset: {info['n_rows_total']} rows, {info['n_cols_official']} columns, "
          f"{info['date_min']} to {info['date_max']}, {info['n_stations_id']} station ids")
    print(f"development rows: {info['n_dev_rows']} (usable with J+1 target: {info['n_dev_usable']})")
    print(f"test rows: {info['n_test_rows']} (usable with J+1 target: {info['n_test_usable']})")
    print(f"rows removed because their next-day target is in the test period: {info['n_dev_border_rows_removed']}")
    fold_table = save_fold_definitions(dev_df, folds)
    print(fold_table[fold_table["scheme"] == "temporal"][["fold", "n_train_rows", "n_val_rows", "val_first_date"]].to_string(index=False))

    X = dev_df[FEATURES].to_numpy(dtype=float)
    y = dev_df[TARGET].to_numpy(dtype=float)
    temporal_splits = folds["temporal"]

    # ---- baseline ---------------------------------------------------------
    print("\n[1/7] Baseline XGBoost (100 trees, learning_rate=0.3, max_depth=6, seed=42)")
    base_fold, _ = cross_validate_config("baseline", BASELINE_PARAMS, X, y, temporal_splits, xgb_n_jobs=4)
    print(base_fold[["fold", "n_train", "n_val", "rmse", "mae", "r2"]].to_string(index=False))

    # ---- hyperparameter search -------------------------------------------
    print("\n[2/7] Random search on temporal folds (max 50 evaluations, seed 42)")
    search, search_df, search_seconds = run_hyperparameter_search(X, y, temporal_splits, n_jobs=8)
    print(f"search time: {search_seconds:.1f} s")
    print(search_df.head(5).to_string(index=False))

    top_configs = {}
    for i in range(3):
        row = search_df.iloc[i]
        top_configs[f"top{i + 1}"] = {
            "n_estimators": int(row["n_estimators"]),
            "learning_rate": float(row["learning_rate"]),
            "max_depth": int(row["max_depth"]),
            "subsample": float(row["subsample"]),
        }
    configs = [("baseline", BASELINE_PARAMS)] + list(top_configs.items())
    selected_id = "top1"
    selected_params = top_configs[selected_id]
    print("top 3 configurations:")
    for cid, cfg in top_configs.items():
        print(f"  {cid}: {cfg}")

    # ---- robustness of the top 3 -----------------------------------------
    print("\n[3/7] Robustness check of the top 3 (one grid step above/below)")
    variants = robustness_variants(top_configs)
    robustness_df = run_robustness(variants, X, y, temporal_splits, n_jobs=8)
    print(robustness_df[["parent", "varied_param", "varied_value", "temporal_rmse_mean"]].to_string(index=False))

    # ---- evaluation on the three CV schemes ------------------------------
    print("\n[4/7] Evaluation of baseline and top 3 on temporal, spatial and random CV")
    folds_df, summary_df = evaluate_all_schemes(configs, X, y, folds, n_jobs=4)
    print(summary_df[["config_id", "scheme", "rmse_mean", "rmse_std", "mae_mean", "r2_mean"]].to_string(index=False))

    # optimism gaps
    gap_rows = []
    for cid, _ in configs:
        r = summary_df[(summary_df["scheme"] == "random") & (summary_df["config_id"] == cid)].iloc[0]
        t = summary_df[(summary_df["scheme"] == "temporal") & (summary_df["config_id"] == cid)].iloc[0]
        s = summary_df[(summary_df["scheme"] == "spatial") & (summary_df["config_id"] == cid)].iloc[0]
        gap_rows.append({
            "config_id": cid,
            "random_minus_temporal_rmse": float(r["rmse_mean"] - t["rmse_mean"]),
            "random_minus_spatial_rmse": float(r["rmse_mean"] - s["rmse_mean"]),
            "random_minus_temporal_mae": float(r["mae_mean"] - t["mae_mean"]),
            "random_minus_spatial_mae": float(r["mae_mean"] - s["mae_mean"]),
            "temporal_rmse_mean": float(t["rmse_mean"]),
            "spatial_rmse_mean": float(s["rmse_mean"]),
            "random_rmse_mean": float(r["rmse_mean"]),
        })
    gap_df = pd.DataFrame(gap_rows)

    # ---- training size sensitivity ---------------------------------------
    print("\n[5/7] Training-size sensitivity (10, 25, 50, 75, 100 %)")
    ts_df = run_training_size(configs, X, y, dev_df, temporal_splits)
    print(ts_df[["config_id", "fraction", "n_train", "rmse", "mae"]].to_string(index=False))

    # ---- final model and test --------------------------------------------
    print("\n[6/7] Final model trained on all usable development rows, one test evaluation")
    # only rows with a valid next-day target are used for the final training
    ok = np.isfinite(y)
    final_model, fit_seconds = train_final_model(selected_params, X[ok], y[ok], dev_df)
    test_metrics, test_extras, pred_df, monthly_df, level_df, inference_seconds = evaluate_test(final_model, test_df)
    print("test metrics:", test_metrics)
    print(f"final training time: {fit_seconds:.1f} s, inference time: {inference_seconds:.3f} s "
          f"for {len(pred_df)} rows")

    model_path = RESULTS_DIR / "final_xgboost_model.ubj"
    final_model.save_model(str(model_path))
    model_size = os.path.getsize(model_path)
    n_trees = int(final_model.get_booster().num_boosted_rounds())

    # ---- feature importance ----------------------------------------------
    print("\n[7/7] Feature importance (gain + permutation on temporal folds)")
    fi_df, perm_df = compute_feature_importance(selected_params, X, y, temporal_splits, final_model)
    print(fi_df[["feature", "gain_share_percent", "perm_importance_mean", "perm_importance_fold_std"]].to_string(index=False))

    # ---- save result tables ----------------------------------------------
    results_df = folds_df.copy()
    results_df = results_df[["config_id", "scheme", "fold", "n_train", "n_val", "rmse", "mae", "r2", "mape",
                             "train_seconds", "inference_seconds"]]
    results_df.to_csv(RESULTS_DIR / "results.csv", index=False)
    summary_df[["config_id", "scheme", "rmse_mean", "rmse_std", "rmse_ci_low", "rmse_ci_high",
                "mae_mean", "mae_std", "mae_ci_low", "mae_ci_high",
                "r2_mean", "r2_std", "r2_ci_low", "r2_ci_high",
                "mape_mean", "mape_std", "mape_pooled", "n_val_total",
                "mean_train_seconds", "mean_inference_seconds"]].to_csv(RESULTS_DIR / "cv_summary.csv", index=False)
    gap_df.to_csv(RESULTS_DIR / "optimism_gaps.csv", index=False)
    pred_df.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)
    monthly_df.to_csv(RESULTS_DIR / "test_monthly_errors.csv", index=False)
    level_df.to_csv(RESULTS_DIR / "test_errors_by_level.csv", index=False)
    fi_df.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    perm_df.to_csv(RESULTS_DIR / "permutation_importance_by_fold.csv", index=False)
    ts_df.to_csv(RESULTS_DIR / "training_size_sensitivity.csv", index=False)

    # hyperparameters.csv: one tidy table for search results, robustness and the selected model
    hp_rows = []
    for _, row in search_df.iterrows():
        hp_rows.append({
            "stage": "random_search",
            "label": "search evaluation",
            "parent": "",
            "varied_param": "",
            "varied_value": np.nan,
            "n_estimators": int(row["n_estimators"]),
            "learning_rate": float(row["learning_rate"]),
            "max_depth": int(row["max_depth"]),
            "subsample": float(row["subsample"]),
            "temporal_rmse_mean": float(row["cv_rmse_mean"]),
            "temporal_rmse_std": float(row["cv_rmse_std"]),
            "temporal_mae_mean": np.nan,
            "search_rank": int(row["cv_rank"]),
            "selected": False,
        })
    hp_rows.append({
        "stage": "baseline",
        "label": "professor baseline",
        "parent": "", "varied_param": "", "varied_value": np.nan,
        "n_estimators": BASELINE_PARAMS["n_estimators"],
        "learning_rate": BASELINE_PARAMS["learning_rate"],
        "max_depth": BASELINE_PARAMS["max_depth"],
        "subsample": BASELINE_PARAMS["subsample"],
        "temporal_rmse_mean": float(base_fold["rmse"].mean()),
        "temporal_rmse_std": float(base_fold["rmse"].std(ddof=1)),
        "temporal_mae_mean": float(base_fold["mae"].mean()),
        "search_rank": np.nan,
        "selected": False,
    })
    for cid, cfg in top_configs.items():
        row = search_df.iloc[int(cid.replace("top", "")) - 1]
        hp_rows.append({
            "stage": "top3",
            "label": cid,
            "parent": "", "varied_param": "", "varied_value": np.nan,
            "n_estimators": cfg["n_estimators"],
            "learning_rate": cfg["learning_rate"],
            "max_depth": cfg["max_depth"],
            "subsample": cfg["subsample"],
            "temporal_rmse_mean": float(row["cv_rmse_mean"]),
            "temporal_rmse_std": float(row["cv_rmse_std"]),
            "temporal_mae_mean": np.nan,
            "search_rank": int(row["cv_rank"]),
            "selected": cid == selected_id,
        })
    for _, row in robustness_df.iterrows():
        hp_rows.append({
            "stage": "robustness",
            "label": f"{row['parent']} variant",
            "parent": row["parent"],
            "varied_param": row["varied_param"],
            "varied_value": row["varied_value"],
            "n_estimators": int(row["n_estimators"]),
            "learning_rate": float(row["learning_rate"]),
            "max_depth": int(row["max_depth"]),
            "subsample": float(row["subsample"]),
            "temporal_rmse_mean": float(row["temporal_rmse_mean"]),
            "temporal_rmse_std": float(row["temporal_rmse_std"]),
            "temporal_mae_mean": float(row["temporal_mae_mean"]),
            "search_rank": np.nan,
            "selected": False,
        })
    hp_df = pd.DataFrame(hp_rows)
    hp_df.to_csv(RESULTS_DIR / "hyperparameters.csv", index=False)

    # final test results: one row per reported value
    final_rows = [
        ("n_test_rows", int(len(pred_df))),
        ("test_feature_date_min", str(pred_df["date"].min())),
        ("test_feature_date_max", str(pred_df["date"].max())),
        ("test_target_date_min", str(pred_df["target_date"].min())),
        ("test_target_date_max", str(pred_df["target_date"].max())),
        ("n_test_stations", int(pred_df["id"].nunique())),
        ("n_dev_train_rows", int(dev_df["usable"].sum())),
        ("dev_feature_date_min", info["dev_date_min"]),
        ("dev_feature_date_max", info["dev_date_max"]),
        ("rmse", test_metrics["rmse"]),
        ("mae", test_metrics["mae"]),
        ("r2", test_metrics["r2"]),
        ("mape_percent", test_metrics["mape"]),
        ("bias_mean_error", test_extras["bias_mean_error"]),
        ("median_abs_error", test_extras["median_abs_error"]),
        ("n_test_obs_above_25", test_extras["n_test_obs_above_25"]),
        ("n_test_obs_above_50", test_extras["n_test_obs_above_50"]),
        ("n_estimators", selected_params["n_estimators"]),
        ("learning_rate", selected_params["learning_rate"]),
        ("max_depth", selected_params["max_depth"]),
        ("subsample", selected_params["subsample"]),
        ("random_state", SEED),
        ("n_trees_in_booster", n_trees),
        ("n_features", len(FEATURES)),
        ("model_file", model_path.name),
        ("model_file_size_bytes", model_size),
        ("model_file_size_kb", round(model_size / 1024, 1)),
        ("final_training_seconds", round(fit_seconds, 2)),
        ("inference_seconds", round(inference_seconds, 4)),
        ("inference_samples", int(len(pred_df))),
        ("hyperparameter_search_seconds", round(search_seconds, 1)),
        ("hyperparameter_search_evaluations", int(len(search_df))),
    ]
    final_df = pd.DataFrame(final_rows, columns=["metric", "value"])
    final_df.to_csv(RESULTS_DIR / "final_test_results.csv", index=False)

    # metadata and audit
    metadata = {
        "seed": SEED,
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgb.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "official_data_files": [DATASET_FILE] + list(FOLD_FILES.values()),
        "features": FEATURES,
        "feature_groups": FEATURE_GROUPS,
        "target_definition": "observed PM2.5 (teacher column `target`) of the same station id on the next calendar day (J+1)",
        "baseline_params": BASELINE_PARAMS,
        "search_space": SEARCH_SPACE,
        "top3_configs": top_configs,
        "selected_config_id": selected_id,
        "selected_params": selected_params,
        "search_seconds": search_seconds,
        "total_seconds": None,
        "data_audit": info,
        "test_metrics": test_metrics,
        "test_extras": test_extras,
        "model_file_size_bytes": model_size,
        "n_trees_in_booster": n_trees,
    }

    make_figures()

    metadata["total_seconds"] = round(time.perf_counter() - t_start, 1)
    with open(RESULTS_DIR / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    with open(RESULTS_DIR / "data_audit.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, default=str)

    print(f"\nDone in {metadata['total_seconds']} s. Results in {RESULTS_DIR}, figures in {FIGURES_DIR}.")
    return metadata


if __name__ == "__main__":
    main()
