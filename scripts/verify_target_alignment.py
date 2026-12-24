"""
verify_target_alignment.py - audit of the teacher's `target` column
===================================================================

This small script documents WHY Part 2 rebuilds the target as PM2.5 on the next
calendar day (J+1). It compares the teacher's `target` column with the raw
station PM2.5 observations from Part 1 (`pm25.csv`) on the SAME date and on the
NEXT date, for the same station.

Usage (Windows / Anaconda):
    python scripts/verify_target_alignment.py --raw path\\to\\part1\\pm25.csv

If Part 1 is not available, the teacher's structure checks still run.
The output is written to results/target_alignment_audit.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "official"
RESULTS_DIR = ROOT / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=None, help="path to Part 1 raw pm25.csv (optional)")
    args = parser.parse_args()

    df = pd.read_csv(DATA_DIR / "shared_cleaned_dataset.csv", parse_dates=["date"])
    rows = []

    # 1. structure checks that only need the teacher's file
    rows.append(("structure", "rows", len(df)))
    rows.append(("structure", "columns", df.shape[1]))
    rows.append(("structure", "duplicate_id_date_rows", int(df.duplicated(["id", "date"]).sum())))
    rows.append(("structure", "duplicate_sensor_name_date_rows", int(df.duplicated(["sensor_name", "date"]).sum())))
    rows.append(("structure", "station_ids", int(df["id"].nunique())))
    rows.append(("structure", "station_names", int(df["sensor_name"].nunique())))
    rows.append(("structure", "rows_set_training_fold_minus1", int(((df["set"] == "training") & (df["fold"] == -1)).sum())))
    rows.append(("structure", "rows_set_test_fold_minus1", int(((df["set"] == "test") & (df["fold"] == -1)).sum())))
    rows.append(("structure", "rows_validation_with_fold_minus1", int(((df["set"] == "validation") & (df["fold"] == -1)).sum())))
    next_rows = df[["id", "date"]].copy()
    next_rows["date"] = next_rows["date"] - pd.Timedelta(days=1)
    next_rows["has_next_day_row"] = True
    chk = df.merge(next_rows, on=["id", "date"], how="left")
    rows.append(("structure", "share_rows_with_exact_next_day_row", float(chk["has_next_day_row"].fillna(False).mean())))

    # 2. comparison with the raw observations (only if Part 1 file is given)
    if args.raw is not None and Path(args.raw).exists():
        raw = pd.read_csv(args.raw, parse_dates=["date"])
        raw = raw.drop_duplicates(["sensor_name", "date"])

        same = df[["date", "sensor_name", "target"]].merge(
            raw[["date", "sensor_name", "pm25"]], on=["date", "sensor_name"], how="left")
        same = same.dropna(subset=["pm25"])
        rows.append(("vs_raw_pm25", "matched_same_day_rows", int(len(same))))
        rows.append(("vs_raw_pm25", "corr_target_vs_same_day_pm25", float(same["target"].corr(same["pm25"]))))
        rows.append(("vs_raw_pm25", "share_exact_equal_same_day", float((same["target"] == same["pm25"]).mean())))

        raw_next = raw.copy()
        raw_next["date"] = raw_next["date"] - pd.Timedelta(days=1)
        nxt = df[["date", "sensor_name", "target"]].merge(
            raw_next[["date", "sensor_name", "pm25"]], on=["date", "sensor_name"], how="left")
        nxt = nxt.dropna(subset=["pm25"])
        rows.append(("vs_raw_pm25", "matched_next_day_rows", int(len(nxt))))
        rows.append(("vs_raw_pm25", "corr_target_vs_next_day_pm25", float(nxt["target"].corr(nxt["pm25"]))))
        rows.append(("vs_raw_pm25", "share_exact_equal_next_day", float((nxt["target"] == nxt["pm25"]).mean())))

    out = pd.DataFrame(rows, columns=["section", "check", "value"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS_DIR / "target_alignment_audit.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
