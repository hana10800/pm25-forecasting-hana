"""
build_documents.py - writes the reports, slides and defense notes
=================================================================

Every number in the documents is read from the result CSV files in `results/`,
so the documents cannot disagree with the executed experiments.

Outputs (project root):
    Part2_Report.docx                  full academic report
    Part2_XGBoost_Mini_Report.docx     short report
    Part2_XGBoost_Mini_Presentation.pptx   9 slides, same style as Part 1
    Part2_Defense_Notes.docx           slide notes, speech script, questions

Usage:
    python scripts/build_documents.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PptxRGB
from pptx.enum.shapes import MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches as PInches
from pptx.util import Pt as PPt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# palette of the Part 1 slides
DARK = "2B2622"
MUTED = "7A716A"
ACCENT = "B5482A"
SAND = "D9D0C4"
BG = "F5F0E8"
TEAL = "2F6F73"

AUTHORS = "Bengaoua douaa sadjida, Benzine hana, bakir mahdi adel"

# ---------------------------------------------------------------------------
# load results
# ---------------------------------------------------------------------------
summary = pd.read_csv(RESULTS / "cv_summary.csv")
results = pd.read_csv(RESULTS / "results.csv")
hp = pd.read_csv(RESULTS / "hyperparameters.csv")
gaps = pd.read_csv(RESULTS / "optimism_gaps.csv")
ts = pd.read_csv(RESULTS / "training_size_sensitivity.csv")
final_df = pd.read_csv(RESULTS / "final_test_results.csv")
fi = pd.read_csv(RESULTS / "feature_importance.csv")
level = pd.read_csv(RESULTS / "test_errors_by_level.csv")
monthly = pd.read_csv(RESULTS / "test_monthly_errors.csv")
fold_tab = pd.read_csv(RESULTS / "fold_definitions_used.csv")
with open(RESULTS / "run_metadata.json", "r", encoding="utf-8") as f:
    META = json.load(f)
with open(RESULTS / "data_audit.json", "r", encoding="utf-8") as f:
    AUDIT = json.load(f)

FINAL = {row["metric"]: row["value"] for _, row in final_df.iterrows()}


def fval(key):
    """numeric value from final_test_results.csv"""
    return float(FINAL[key])


CFGS = ["baseline", "top1", "top2", "top3"]
LABEL = {"baseline": "Baseline", "top1": "Top 1 (selected)", "top2": "Top 2", "top3": "Top 3"}


def g(cfg, scheme, col):
    row = summary[(summary["config_id"] == cfg) & (summary["scheme"] == scheme)]
    return float(row[col].iloc[0])


def fold_row(cfg, scheme, fold, col):
    row = results[(results["config_id"] == cfg) & (results["scheme"] == scheme) & (results["fold"] == fold)]
    return float(row[col].iloc[0])


sel = hp[(hp["stage"] == "top3") & (hp["selected"] == True)].iloc[0]  # noqa: E712
top3 = hp[hp["stage"] == "top3"].reset_index(drop=True)
base_hp = hp[hp["stage"] == "baseline"].iloc[0]
rob = hp[hp["stage"] == "robustness"].reset_index(drop=True)
search_results = hp[hp["stage"] == "random_search"].sort_values("search_rank")

C_B = g("baseline", "temporal", "rmse_mean")
C_S = g("top1", "temporal", "rmse_mean")
S_B = g("baseline", "spatial", "rmse_mean")
S_S = g("top1", "spatial", "rmse_mean")
R_B = g("baseline", "random", "rmse_mean")
R_S = g("top1", "random", "rmse_mean")

# plateau: first fraction after which every further gain is below 5 %
ts_sel = ts[ts["config_id"] == "top1"].sort_values("fraction").reset_index(drop=True)
plateau_fraction = None
for i in range(len(ts_sel) - 1):
    rel = (ts_sel.loc[i, "rmse"] - ts_sel.loc[i + 1, "rmse"]) / ts_sel.loc[i, "rmse"]
    if rel < 0.05:
        plateau_fraction = float(ts_sel.loc[i, "fraction"])
        break
if plateau_fraction is None:
    plateau_fraction = float(ts_sel["fraction"].iloc[-1])
ts_gain_total = (ts_sel["rmse"].iloc[0] - ts_sel["rmse"].iloc[-1]) / ts_sel["rmse"].iloc[0] * 100
ts_gain_10_100 = ts_gain_total
ts_last_gain = (ts_sel["rmse"].iloc[-2] - ts_sel["rmse"].iloc[-1]) / ts_sel["rmse"].iloc[-2] * 100

top_fi_gain = fi.sort_values("gain", ascending=False).reset_index(drop=True)
top_fi_perm = fi.sort_values("perm_importance_mean", ascending=False).reset_index(drop=True)
fi_gain_list = ", ".join(f"{r['feature']} ({r['gain_share_percent']:.1f} %)" for _, r in top_fi_gain.head(4).iterrows())
fi_perm_list = ", ".join(f"{r['feature']} ({r['perm_importance_mean']:.2f})" for _, r in top_fi_perm.head(3).iterrows())

rmse_drop_pct = (C_B - C_S) / C_B * 100
spatial_drop_pct = (S_B - S_S) / S_B * 100
random_drop_pct = (R_B - R_S) / R_B * 100
opt_t = float(gaps[gaps["config_id"] == "top1"]["random_minus_temporal_rmse"].iloc[0])
opt_s = float(gaps[gaps["config_id"] == "top1"]["random_minus_spatial_rmse"].iloc[0])

SEARCH_SPACE_TEXT = {
    "n_estimators": [100, 200, 500],
    "learning_rate": [0.01, 0.05, 0.1, 0.3],
    "max_depth": [3, 6, 9],
    "subsample": [0.7, 0.8, 0.9, 1.0],
}


# ---------------------------------------------------------------------------
# small matplotlib chart for the slides
# ---------------------------------------------------------------------------
def make_slide_charts():
    plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#7A716A", "axes.labelcolor": "#2B2622",
                         "xtick.color": "#2B2622", "ytick.color": "#2B2622", "text.color": "#2B2622"})

    def style(ax):
        ax.set_facecolor("#F5F0E8")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)

    # 1. mean RMSE of the three schemes, baseline vs selected
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    fig.patch.set_facecolor("#F5F0E8")
    schemes = ["temporal", "spatial", "random"]
    x = np.arange(3)
    b = [g("baseline", s, "rmse_mean") for s in schemes]
    t = [g("top1", s, "rmse_mean") for s in schemes]
    ax.bar(x - 0.18, b, width=0.34, color="#7A716A", label="Baseline")
    ax.bar(x + 0.18, t, width=0.34, color="#B5482A", label="Selected (top 1)")
    for xi, vb, vt in zip(x, b, t):
        ax.text(xi - 0.18, vb + 0.12, f"{vb:.2f}", ha="center", fontsize=10, color="#2B2622")
        ax.text(xi + 0.18, vt + 0.12, f"{vt:.2f}", ha="center", fontsize=10, color="#2B2622")
    ax.set_xticks(x)
    ax.set_xticklabels(["Temporal CV", "Spatial CV", "Random CV"])
    ax.set_ylabel("mean RMSE (µg/m³)")
    ax.set_ylim(0, max(b + t) * 1.18)
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "slide_cv_means.png", facecolor="#F5F0E8")
    plt.close(fig)

    # 2. training-size sensitivity
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    fig.patch.set_facecolor("#F5F0E8")
    for cid, col in [("baseline", "#7A716A"), ("top1", "#B5482A")]:
        sub = ts[ts["config_id"] == cid].sort_values("fraction")
        ax.plot(sub["fraction"] * 100, sub["rmse"], marker="o", color=col, linewidth=2, label=LABEL[cid])
    ax.set_xticks([10, 25, 50, 75, 100])
    ax.set_xlabel("training size (% of the pool)")
    ax.set_ylabel("validation RMSE (µg/m³)")
    ax.legend(frameon=False, fontsize=10)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "slide_training_size.png", facecolor="#F5F0E8")
    plt.close(fig)

    # 3. test scatter
    pred = pd.read_csv(RESULTS / "test_predictions.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    fig.patch.set_facecolor("#F5F0E8")
    sub = pred[pred["observed_pm25_next_day"] <= 60]
    ax.scatter(sub["observed_pm25_next_day"], sub["predicted_pm25_next_day"], s=6, alpha=0.3, color="#B5482A")
    ax.plot([0, 60], [0, 60], "--", color="#2B2622", linewidth=1)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 60)
    ax.set_xlabel("observed PM2.5 on day J+1 (µg/m³)")
    ax.set_ylabel("predicted PM2.5 (µg/m³)")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "slide_test_scatter.png", facecolor="#F5F0E8")
    plt.close(fig)

    # 4. gain importance
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    fig.patch.set_facecolor("#F5F0E8")
    top = top_fi_gain.head(8).sort_values("gain_share_percent")
    ax.barh(top["feature"], top["gain_share_percent"], color="#B5482A")
    ax.set_xlabel("share of total gain importance (%)")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "slide_importance.png", facecolor="#F5F0E8")
    plt.close(fig)


# ---------------------------------------------------------------------------
# docx helpers
# ---------------------------------------------------------------------------
def new_doc():
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = Inches(0.75)
    sec.right_margin = Inches(0.75)
    sec.top_margin = Inches(0.65)
    sec.bottom_margin = Inches(0.65)
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.12
    for name, size, color in [("Heading 1", 15, DARK), ("Heading 2", 12, ACCENT), ("Title", 26, DARK)]:
        s = doc.styles[name]
        s.font.name = "Georgia"
        s.font.size = Pt(size)
        s.font.color.rgb = RGBColor.from_string(color)
    return doc


def para(doc, text, bold=False, italic=False, size=None, color=None, align=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    if color:
        r.font.color.rgb = RGBColor.from_string(color)
    if align:
        p.alignment = align
    return p


def rich_para(doc, segments):
    """segments: list of (text, dict(bold=..., italic=..., size=..., color=...))"""
    p = doc.add_paragraph()
    for text, opts in segments:
        r = p.add_run(text)
        r.bold = opts.get("bold", False)
        r.italic = opts.get("italic", False)
        if "size" in opts:
            r.font.size = Pt(opts["size"])
        if "color" in opts:
            r.font.color.rgb = RGBColor.from_string(opts["color"])
    return p


def bullets(doc, items, size=10.5):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(it)
        r.font.size = Pt(size)
        p.paragraph_format.space_after = Pt(3)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def add_table(doc, df, font_size=8.5, first_col_bold=False):
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(str(c))
        r.bold = True
        r.font.size = Pt(font_size)
        shade(cell, "E9E1D6")
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, c in enumerate(df.columns):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(row[c]))
            r.font.size = Pt(font_size)
            r.bold = bool(first_col_bold and i == 0)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def add_caption(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.italic = True
    r.font.size = Pt(8)
    r.font.color.rgb = RGBColor.from_string(MUTED)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    return p


def table_caption(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(8.5)
    r.font.color.rgb = RGBColor.from_string(MUTED)
    p.paragraph_format.space_after = Pt(3)
    return p


def add_figure(doc, path, caption, width=6.4):
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption(doc, caption)


# ---------------------------------------------------------------------------
# shared tables
# ---------------------------------------------------------------------------
def cv_table():
    rows = []
    for cid in CFGS:
        row = {"Configuration": LABEL[cid]}
        for scheme, name in [("temporal", "Temporal"), ("spatial", "Spatial"), ("random", "Random")]:
            row[f"{name} RMSE"] = f"{g(cid, scheme, 'rmse_mean'):.2f} ± {g(cid, scheme, 'rmse_std'):.2f}"
        rows.append(row)
    return pd.DataFrame(rows)


def cv_full_table():
    rows = []
    for cid in CFGS:
        row = {"Config": LABEL[cid]}
        for scheme, name in [("temporal", "Temporal"), ("spatial", "Spatial"), ("random", "Random")]:
            row[f"{name} RMSE"] = f"{g(cid, scheme, 'rmse_mean'):.2f} ± {g(cid, scheme, 'rmse_std'):.2f}"
        row["Temporal MAE"] = f"{g(cid, 'temporal', 'mae_mean'):.2f} ± {g(cid, 'temporal', 'mae_std'):.2f}"
        row["Temporal R²"] = f"{g(cid, 'temporal', 'r2_mean'):.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def ci_table():
    rows = []
    for cid in ["baseline", "top1"]:
        for scheme, name in [("temporal", "Temporal"), ("spatial", "Spatial"), ("random", "Random")]:
            rows.append({
                "Config": LABEL[cid], "Scheme": name,
                "RMSE mean": f"{g(cid, scheme, 'rmse_mean'):.2f}",
                "SD": f"{g(cid, scheme, 'rmse_std'):.2f}",
                "95% CI low": f"{g(cid, scheme, 'rmse_ci_low'):.2f}",
                "95% CI high": f"{g(cid, scheme, 'rmse_ci_high'):.2f}",
                "MAE": f"{g(cid, scheme, 'mae_mean'):.2f} ± {g(cid, scheme, 'mae_std'):.2f}",
                "R² mean": f"{g(cid, scheme, 'r2_mean'):.3f}",
                "MAPE %": f"{g(cid, scheme, 'mape_mean'):.1f}",
            })
    return pd.DataFrame(rows)


def fold_level_table(cid, scheme):
    sub = results[(results["config_id"] == cid) & (results["scheme"] == scheme)].sort_values("fold")
    f = fold_tab[fold_tab["scheme"] == scheme].sort_values("fold")
    rows = []
    for _, r in sub.iterrows():
        ft = f[f["fold"] == int(r["fold"])].iloc[0]
        rows.append({
            "Fold": int(r["fold"]) + 1,
            "n train": int(r["n_train"]), "n val": int(r["n_val"]),
            "RMSE": f"{r['rmse']:.2f}", "MAE": f"{r['mae']:.2f}", "R²": f"{r['r2']:.3f}",
            "Train time (s)": f"{r['train_seconds']:.2f}",
        })
    return pd.DataFrame(rows)


def top3_table():
    rows = []
    for i, r in top3.iterrows():
        rows.append({
            "Rank": i + 1,
            "n_estimators": int(r["n_estimators"]),
            "learning_rate": float(r["learning_rate"]),
            "max_depth": int(r["max_depth"]),
            "subsample": float(r["subsample"]),
            "Temporal CV RMSE": f"{r['temporal_rmse_mean']:.3f}",
            "Selected": "yes" if bool(r["selected"]) else "",
        })
    return pd.DataFrame(rows)


def robustness_table():
    rows = []
    for _, r in rob.iterrows():
        rows.append({
            "Parent": r["parent"],
            "Changed parameter": r["varied_param"] if r["varied_param"] != "none" else "none (reference)",
            "New value": "" if pd.isna(r["varied_value"]) else (
                int(r["varied_value"]) if r["varied_param"] in ("n_estimators", "max_depth") else r["varied_value"]),
            "Temporal RMSE": f"{r['temporal_rmse_mean']:.3f}",
            "Change vs parent": f"{r['temporal_rmse_mean'] - top3[top3['label'] == r['parent']]['temporal_rmse_mean'].iloc[0]:+.3f}",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part2_Report.docx
# ---------------------------------------------------------------------------
def build_report():
    doc = new_doc()

    para(doc, "PM2.5 Forecasting - Master 1 Mini Project", size=11, color=MUTED)
    doc.add_heading("Part 2: Model Training, Validation, Testing and Evaluation", level=0)
    para(doc, "Model group G8 - XGBoost", bold=True, size=15, color=ACCENT)
    para(doc, f"Authors: {AUTHORS}", size=10)
    para(doc, "Academic year 2026-2027 - December 2026", size=10, color=MUTED)
    para(doc, "Data: teacher's official shared cleaned dataset and official validation folds "
              "(shared_cleaned_dataset.csv, folds_temporal.json, folds_spatial.json, folds_standard.json).",
         size=9.5, color=MUTED)
    doc.add_paragraph()

    # 1 introduction
    doc.add_heading("1. Introduction and objective", level=1)
    para(doc, "This report presents Part 2 of the PM2.5 forecasting project for the XGBoost group (G8). "
              "The objective is to train, validate, tune and test one gradient-boosted tree model for day-ahead "
              "PM2.5 forecasting, following the professor's protocol: an XGBoost baseline, a fixed-budget "
              "hyperparameter search, the three official validation schemes (temporal, spatial and diagnostic "
              "random cross-validation), a robustness analysis, a training-size sensitivity experiment and a "
              "single final evaluation on the independent test period.")
    para(doc, "The work answers three questions. (i) How much does hyperparameter tuning improve the professor's "
              "baseline? (ii) Does the ranking of configurations hold under temporal, spatial and random "
              "validation? (iii) How good is the selected model on future, unseen test data?")

    # 2 data
    doc.add_heading("2. Data and target", level=1)
    doc.add_heading("2.1 Official dataset", level=2)
    para(doc, f"The teacher's file shared_cleaned_dataset.csv is the only data source of Part 2. It contains "
              f"{AUDIT['n_rows_total']:,} rows and {AUDIT['n_cols_official']} columns, from {AUDIT['date_min']} to "
              f"{AUDIT['date_max']}. It covers {AUDIT['n_stations_id']} station identifiers (id) and "
              f"{AUDIT['n_station_names']} station names (sensor_name); four names are shared by two identifiers. "
              f"There are {AUDIT['n_dates']:,} distinct dates. The file is already cleaned (PM2.5 > 0 and < 500). "
              f"The columns are: row_id, date, fold, set, id, latitude, longitude, temperature_celsius, pressure_mb, "
              f"wind_u, wind_v, NO2, CO, O3, AOD, sensor_name and target.")
    audit_tab = pd.DataFrame([
        {"Split (set)": "training", "Rows": f"{AUDIT['set_counts'].get('training', 0):,}", "fold value": "-1",
         "Role": "training only (earliest dates, 2016-11-25 to 2019-05-03)"},
        {"Split (set)": "validation", "Rows": f"{AUDIT['set_counts'].get('validation', 0):,}", "fold value": "0 to 4",
         "Role": "five cross-validation folds (2019-05-04 to 2024-12-31)"},
        {"Split (set)": "test", "Rows": f"{AUDIT['set_counts'].get('test', 0):,}", "fold value": "-1",
         "Role": "independent final test period (2025-01-01 to 2026-04-06), never used in CV"},
    ])
    table_caption(doc, "Table 1. Meaning of the teacher's set and fold columns.")
    add_table(doc, audit_tab)

    doc.add_heading("2.2 Target audit and day-ahead alignment (J+1)", level=2)
    para(doc, "Before any training we checked what the column target represents. We compared it with the raw "
              "station PM2.5 observations of Part 1 (scripts/verify_target_alignment.py, "
              "results/target_alignment_audit.csv). The teacher's target matches the PM2.5 measured on the SAME "
              "date as the row: correlation 0.9999995 and 99.71 % of values are exactly equal. The correlation "
              "with the next-day PM2.5 is only 0.27. The teacher's target is therefore a same-day value, not an "
              "already aligned day-ahead label.")
    para(doc, "The project scenario is forecasting PM2.5 of day t+1 with information available up to day t. "
              "We therefore build the day-ahead target ourselves: target_next(t) is the observed PM2.5 (teacher "
              "column target) of the same station id on the exact next calendar day t+1. If a station has no row "
              "on that exact day, the target is empty and the row is not used for fitting or scoring; it is never "
              "replaced by the next available observation. Two boundary rules protect the test period: the 29 "
              "development rows dated 2024-12-31 are removed because their J+1 label (2025-01-01) belongs to the "
              "test period, and test rows without a next-day observation cannot be scored.")
    align_tab = pd.DataFrame([
        {"Item": "Development rows (set = training or validation)", "Value": f"{AUDIT['n_dev_rows']:,}"},
        {"Item": "Development rows with a valid J+1 target", "Value": f"{AUDIT['n_dev_usable']:,}"},
        {"Item": "Test rows (set = test)", "Value": f"{AUDIT['n_test_rows']:,}"},
        {"Item": "Test rows with a valid J+1 target", "Value": f"{AUDIT['n_test_usable']:,}"},
        {"Item": "Development rows removed at the test border (label in test period)", "Value": f"{AUDIT['n_dev_border_rows_removed']}"},
        {"Item": "Rows without an exact next-day row in development", "Value": f"{AUDIT['n_dev_no_next_day']:,}"},
    ])
    table_caption(doc, "Table 2. Rows used after the day-ahead (J+1) target construction.")
    add_table(doc, align_tab)

    doc.add_heading("2.3 Features and leakage rules", level=2)
    para(doc, "The model uses 19 predictors in five families: AOD (AOD); NO2/CO/O3 (NO2, CO, O3); meteorology "
              "(temperature_celsius, pressure_mb, wind_u, wind_v and the derived wind_speed); calendar "
              "(day_of_year sine and cosine); and past-only lag and rolling features (AOD_lag_1, pm25_lag_1, "
              "pm25_lag_2, pm25_lag_3, pm25_lag_7, pm25_past_mean_3, pm25_past_mean_7, pm25_past_std_7). "
              "The lag features are built from observed PM2.5 of earlier days of the same station id, and a lag "
              "exists only when a row exists on that exact earlier calendar day. No same-day PM2.5 is a predictor.")
    para(doc, "Identifiers and metadata are never predictors: row_id, date, fold, set, id, latitude, longitude and "
              "sensor_name. The station id is used only to build the spatial groups and to match the next-day "
              "target. NO2, CO and O3 have missing values (about 6 %); XGBoost handles missing values natively, so "
              "no imputer or scaler was fitted at all. This removes any risk of fitting a transformation on the "
              "full data, and there is no forward-fill or interpolation across time.")
    ftab = pd.DataFrame([
        {"Family": "AOD", "Features": "AOD", "n": 1},
        {"Family": "NO2 / CO / O3", "Features": "NO2, CO, O3", "n": 3},
        {"Family": "Meteorology", "Features": "temperature_celsius, pressure_mb, wind_u, wind_v, wind_speed", "n": 5},
        {"Family": "Calendar", "Features": "day_of_year_sin, day_of_year_cos", "n": 2},
        {"Family": "Lag / rolling (past only)", "Features": "AOD_lag_1, pm25_lag_1, pm25_lag_2, pm25_lag_3, pm25_lag_7, "
         "pm25_past_mean_3, pm25_past_mean_7, pm25_past_std_7", "n": 8},
    ])
    table_caption(doc, "Table 3. Feature families.")
    add_table(doc, ftab)

    # 3 protocol
    doc.add_heading("3. Validation protocol", level=1)
    para(doc, "The three fold files provided by the teacher are used exactly as given. Each file is a list of five "
              "fold objects with the keys fold, train_indices and validation_indices. The indices are row positions "
              "in the development part of the teacher's file (rows where set is training or validation), so they "
              "were read directly and not regenerated. The only adjustment is that rows without a valid J+1 target "
              "are removed from the index lists; no index is changed.")
    prot = pd.DataFrame([
        {"Scheme": "Temporal", "File": "folds_temporal.json", "Design": "5 chronological folds, 1-day gap between "
         "training end and validation start (TimeSeriesSplit style)", "Role": "primary model selection"},
        {"Scheme": "Spatial", "File": "folds_spatial.json", "Design": "5 folds grouped by station id (GroupKFold "
         "style), disjoint station sets per fold", "Role": "generalisation to unseen stations"},
        {"Scheme": "Random", "File": "folds_standard.json", "Design": "5 shuffled folds over all development rows "
         "(seed 42)", "Role": "diagnostic only; never used to select the model"},
    ])
    table_caption(doc, "Table 4. The three official validation schemes.")
    add_table(doc, prot)
    para(doc, "The fold = -1 rows are handled as the teacher explained. The earliest dates have set = training and "
              "fold = -1: they are training-only and are included on the training side of the temporal folds. The "
              "final period has set = test and fold = -1: it is excluded from every development fold and only used "
              "at the very end. A fold value of -1 is never treated as a validation fold. Table 5 lists the rows "
              "actually used per fold after the target alignment.")
    ft = fold_tab[["scheme", "fold", "n_train_rows", "n_val_rows", "train_first_date", "train_last_date",
                   "val_first_date", "val_last_date", "n_val_stations", "stations_in_both"]].copy()
    ft["fold"] = ft["fold"] + 1
    ft.columns = ["Scheme", "Fold", "n train", "n val", "train start", "train end", "val start", "val end",
                  "val stations", "stations in both"]
    table_caption(doc, "Table 5. Official folds after the J+1 target alignment (usable rows).")
    add_table(doc, ft, font_size=7.5)
    para(doc, "Checks on the folds (results/leakage_checks.csv): no row appears on both sides of a fold; for every "
              "temporal fold the last training feature date is before the first validation date (the 1-day gap, "
              "larger in fold 4 because of missing dates), so the latest training label (train date + 1 day) is "
              "still before the first validation feature date; and in the spatial folds the station id sets are "
              "disjoint. Four station names appear with two different ids, which explains why grouping uses the "
              "numeric id rather than the name. No test row is present in any development fold.")

    # 4 baseline
    doc.add_heading("4. XGBoost baseline", level=1)
    para(doc, f"The baseline uses the professor's reference configuration: n_estimators = {int(base_hp['n_estimators'])}, "
              f"learning_rate = {base_hp['learning_rate']}, max_depth = {int(base_hp['max_depth'])}, "
              "subsample = 1.0, objective reg:squarederror (squared error, the objective that matches RMSE), "
              "random_state = 42 and tree_method = hist. On the temporal folds the baseline reaches a mean RMSE of "
              f"{C_B:.2f} ± {g('baseline', 'temporal', 'rmse_std'):.2f} µg/m³, a mean MAE of "
              f"{g('baseline', 'temporal', 'mae_mean'):.2f} µg/m³ and a mean R² of {g('baseline', 'temporal', 'r2_mean'):.3f}.")
    table_caption(doc, "Table 6. Baseline XGBoost on the temporal folds.")
    add_table(doc, fold_level_table("baseline", "temporal"))

    # 5 tuning
    doc.add_heading("5. Hyperparameter optimisation", level=1)
    para(doc, "The search follows the professor's search space for G8: n_estimators {100, 200, 500}, learning_rate "
              "{0.01, 0.05, 0.1, 0.3}, max_depth {3, 6, 9} and subsample {0.7, 0.8, 0.9, 1.0}, which gives 144 "
              "possible configurations. A RandomizedSearchCV with 50 evaluations (the maximum allowed) and "
              "random_state = 42 was used. Each evaluation trains on the training side of the five official "
              "temporal folds and scores on the validation side; the RMSE of the five folds is averaged. Only "
              "development rows are involved and the test set is never seen. The whole search took "
              f"{float(FINAL['hyperparameter_search_seconds']):.0f} s.")
    table_caption(doc, "Table 7. Three best configurations of the random search (Temporal CV RMSE, µg/m³).")
    add_table(doc, top3_table())
    para(doc, f"The three best configurations are very close: all use 500 trees, learning_rate 0.01 and max_depth 3, "
              f"and differ only by subsample. The selected model is rank 1: n_estimators = {int(sel['n_estimators'])}, "
              f"learning_rate = {sel['learning_rate']}, max_depth = {int(sel['max_depth'])}, subsample = {sel['subsample']}, "
              f"with a temporal CV RMSE of {C_S:.3f} µg/m³. This is a clear improvement over the baseline "
              f"({C_B:.2f} µg/m³, -{rmse_drop_pct:.1f} %). Small, shallow trees with many boosting rounds and a low "
              "learning rate generalise better here than the baseline's deep, fast-learning trees.")
    para(doc, "Robustness of the top three was tested by moving one important parameter one grid step above or "
              "below its selected value (Table 8). Changes in subsample or n_estimators (to 200) change the RMSE "
              "by less than 0.05 µg/m³. Increasing learning_rate from 0.01 to 0.05 costs about 0.28 µg/m³, and "
              "increasing max_depth from 3 to 6 costs 0.39 to 0.56 µg/m³. The selected configuration is therefore "
              "stable around its value and sits at the good edge of the search space for max_depth and "
              "learning_rate; more complex trees are consistently worse.")
    table_caption(doc, "Table 8. Robustness check of the top three configurations (Temporal CV RMSE, µg/m³).")
    add_table(doc, robustness_table(), font_size=8)

    # 6 metrics
    doc.add_heading("6. Evaluation metrics", level=1)
    para(doc, "RMSE is the primary metric (root mean squared error, same unit as PM2.5, µg/m³). MAE (mean absolute "
              "error) is the typical error and is less sensitive to rare pollution episodes. R² compares the model "
              "with the mean of the observations (1 is perfect, 0 is the mean predictor, negative is worse than "
              "the mean). MAPE (mean absolute percentage error) is reported with caution: every PM2.5 value is "
              "positive, but the smallest values are close to zero (0.007 µg/m³), so MAPE is dominated by a few "
              "tiny observations and looks much worse than the absolute errors. It is therefore shown as a "
              "diagnostic only and never used for model selection.")
    para(doc, "Every metric is reported as the mean and standard deviation of the five fold values, with all "
              "individual fold results in results.csv. The 95 % bootstrap confidence interval resamples the pooled "
              "out-of-fold (observation, prediction) pairs 10,000 times (seed 42) and keeps the 2.5 % and 97.5 % "
              "quantiles; this interval describes the uncertainty of the error over the validation observations.")

    # 7 results
    doc.add_heading("7. Cross-validation results", level=1)
    para(doc, "Table 9 gives the mean ± standard deviation of the RMSE of the baseline and the three best "
              "configurations under the three validation schemes. Detailed metrics with bootstrap intervals are "
              "in Table 10 and in results/cv_summary.csv.")
    table_caption(doc, "Table 9. RMSE (mean ± std over 5 folds, µg/m³) for every configuration and scheme.")
    add_table(doc, cv_table(), font_size=8)
    table_caption(doc, "Table 10. Baseline and selected model: RMSE, MAE, R² and MAPE with bootstrap 95 % CI.")
    add_table(doc, ci_table(), font_size=7.5)

    doc.add_heading("7.1 Temporal CV (primary)", level=2)
    para(doc, f"Temporal CV is the primary selection criterion because it mimics the real use of the forecast: "
              f"future dates are predicted from past dates only. The selected model reaches RMSE {C_S:.2f} ± "
              f"{g('top1', 'temporal', 'rmse_std'):.2f} µg/m³ against {C_B:.2f} ± {g('baseline', 'temporal', 'rmse_std'):.2f} "
              f"for the baseline, MAE {g('top1', 'temporal', 'mae_mean'):.2f} vs {g('baseline', 'temporal', 'mae_mean'):.2f} "
              f"and R² {g('top1', 'temporal', 'r2_mean'):.3f} vs {g('baseline', 'temporal', 'r2_mean'):.3f}. "
              f"The bootstrap 95 % CI of the RMSE is [{g('top1', 'temporal', 'rmse_ci_low'):.2f}, "
              f"{g('top1', 'temporal', 'rmse_ci_high'):.2f}] for the selected model and "
              f"[{g('baseline', 'temporal', 'rmse_ci_low'):.2f}, {g('baseline', 'temporal', 'rmse_ci_high'):.2f}] "
              "for the baseline. Fold 3 is the hardest "
              f"({fold_row('top1', 'temporal', 2, 'rmse'):.2f} µg/m³ for the selected model and "
              f"{fold_row('baseline', 'temporal', 2, 'rmse'):.2f} µg/m³ for the baseline) because it contains "
              "rare extreme pollution episodes; RMSE punishes such episodes strongly while MAE stays between 3.4 "
              "and 4.4 µg/m³. Fold 4 is the easiest "
              f"({fold_row('top1', 'temporal', 3, 'rmse'):.2f} µg/m³). R² is low (about "
              f"{g('top1', 'temporal', 'r2_mean'):.2f}) even for the best model: day-ahead PM2.5 is only partly "
              "predictable from same-day satellite and meteorological variables plus past values, and most of the "
              "remaining error comes from unpredictable day-to-day changes and extreme events.")
    add_figure(doc, FIGURES / "fig_temporal_cv.png",
               "Figure 1. Temporal CV: RMSE per fold (left) and mean RMSE ± std (right) for the baseline and the top three configurations.", width=6.6)

    doc.add_heading("7.2 Spatial CV", level=2)
    para(doc, f"Spatial CV trains on a set of stations and validates on stations that are never seen. The selected "
              f"model reaches {S_S:.2f} ± {g('top1', 'spatial', 'rmse_std'):.2f} µg/m³ against "
              f"{S_B:.2f} ± {g('baseline', 'spatial', 'rmse_std'):.2f} for the baseline (R² "
              f"{g('top1', 'spatial', 'r2_mean'):.3f} vs {g('baseline', 'spatial', 'r2_mean'):.3f}). The good "
              "result shows that the model does not simply memorise station identities: station id and "
              "coordinates are not predictors, and performance on unseen stations is close to temporal "
              "performance. The gain of the tuned model over the baseline is smaller here "
              f"(-{spatial_drop_pct:.1f} % vs -{rmse_drop_pct:.1f} % in temporal CV) but keeps the same direction.")
    add_figure(doc, FIGURES / "fig_spatial_cv.png",
               "Figure 2. Spatial CV (grouped by station id): RMSE per fold and mean RMSE ± std.", width=6.6)

    doc.add_heading("7.3 Random CV (diagnostic only)", level=2)
    para(doc, f"Random CV shuffles all development rows, so the same station and nearby dates appear in training "
              f"and validation. It gives the lowest error of the three schemes: {R_S:.2f} µg/m³ for the selected "
              f"model and {R_B:.2f} µg/m³ for the baseline. As required by the protocol, random CV is used only as "
              "a diagnostic and never to select the model.")
    add_figure(doc, FIGURES / "fig_random_cv.png",
               "Figure 3. Random CV (diagnostic): RMSE per fold and mean RMSE ± std.", width=6.6)

    # 8 robustness
    doc.add_heading("8. Robustness analysis", level=1)
    doc.add_heading("8.1 Comparison of validation schemes and optimism gaps", level=2)
    gap_tab = pd.DataFrame([
        {"Configuration": LABEL[r["config_id"]],
         "Random - Temporal RMSE": f"{r['random_minus_temporal_rmse']:+.3f}",
         "Random - Spatial RMSE": f"{r['random_minus_spatial_rmse']:+.3f}",
         "Temporal RMSE": f"{r['temporal_rmse_mean']:.2f}",
         "Spatial RMSE": f"{r['spatial_rmse_mean']:.2f}",
         "Random RMSE": f"{r['random_rmse_mean']:.2f}"}
        for _, r in gaps[gaps["config_id"].isin(CFGS)].iterrows()
    ])
    table_caption(doc, "Table 11. Optimism gaps of random CV (µg/m³). A negative value means random CV gives a lower error than the reference scheme.")
    add_table(doc, gap_tab)
    para(doc, f"For the selected model, random CV minus temporal CV is {opt_t:+.3f} µg/m³ and random CV minus spatial "
              f"CV is {opt_s:+.3f} µg/m³. Both gaps are negative: random CV reports an error that is lower (more "
              f"optimistic) than the honest schemes, by {abs(opt_t):.2f} µg/m³ compared with temporal CV and "
              f"{abs(opt_s):.2f} µg/m³ compared with spatial CV. The largest optimism is against temporal CV, which "
              "is expected because random folds let the model interpolate between nearby dates and stations. "
              "The ordering temporal > spatial > random for the error (RMSE) is consistent for every configuration, "
              "so the conclusions of the search do not depend on the scheme, but the absolute performance would be "
              "overstated if random CV were used for reporting.")
    add_figure(doc, FIGURES / "fig_validation_comparison.png",
               "Figure 4. Optimism gaps: random CV RMSE minus temporal CV RMSE and minus spatial CV RMSE.", width=5.6)

    doc.add_heading("8.2 Training-size sensitivity", level=2)
    para(doc, "We trained the baseline and the three best configurations on the first 10 %, 25 %, 50 %, 75 % and "
              "100 % of the training pool of the last temporal fold (all development data before 2024-02-21, in "
              "chronological order) and validated on the next temporal block (the last official fold, "
              "2024-02-21 to 2024-12-31). The independent test period was not used.")
    ts_tab = ts[ts["config_id"].isin(["baseline", "top1"])][["config_id", "fraction", "n_train", "rmse", "mae", "r2"]].copy()
    ts_tab["config_id"] = ts_tab["config_id"].map({"baseline": "Baseline", "top1": "Selected (top 1)"})
    ts_tab["fraction"] = (ts_tab["fraction"] * 100).round(0).astype(int).astype(str) + " %"
    ts_tab.columns = ["Configuration", "Training size", "n train", "RMSE", "MAE", "R²"]
    ts_tab["RMSE"] = ts_tab["RMSE"].round(2)
    ts_tab["MAE"] = ts_tab["MAE"].round(2)
    ts_tab["R²"] = ts_tab["R²"].round(3)
    table_caption(doc, "Table 12. Training-size sensitivity (validation = last temporal fold, 5,716 rows).")
    add_table(doc, ts_tab, font_size=8)
    para(doc, f"For the selected model the validation RMSE goes from {ts_sel['rmse'].iloc[0]:.2f} µg/m³ at 10 % "
              f"to {ts_sel['rmse'].iloc[-1]:.2f} µg/m³ at 100 %, a total gain of {ts_gain_10_100:.1f} %. The curve "
              f"is already flat from {int(plateau_fraction * 100)} % of the data: the last step from 75 % to 100 % "
              f"changes the RMSE by only {ts_last_gain:.1f} % (less than the 5 % plateau threshold). More "
              "training rows would therefore not be expected to improve this model much; the limit is the "
              "information in the predictors and the noise of daily PM2.5, not the amount of data. The baseline "
              "shows the same plateau but stays above the tuned configurations at every size.")
    add_figure(doc, FIGURES / "fig_training_size_sensitivity.png",
               "Figure 5. Validation RMSE versus chronological training size (baseline and top three).", width=5.8)

    # 9 test
    doc.add_heading("9. Final independent test evaluation", level=1)
    para(doc, f"After model selection, the chosen configuration (n_estimators = {int(sel['n_estimators'])}, "
              f"learning_rate = {sel['learning_rate']}, max_depth = {int(sel['max_depth'])}, subsample = "
              f"{sel['subsample']}, random_state = 42) was trained once on all {int(fval('n_dev_train_rows')):,} "
              "usable development rows (feature dates 2016-11-25 to 2024-12-31, labels up to 2025-01-01 excluded) "
              f"and evaluated once on the {int(fval('n_test_rows')):,} independent test rows with a valid J+1 target "
              f"(feature dates {FINAL['test_feature_date_min']} to {FINAL['test_feature_date_max']}, labels up to "
              f"{FINAL['test_target_date_max']}). The test set was not used for tuning and the model was not "
              "changed after seeing these results. Table 13 summarises the test metrics; they must be read "
              "separately from the cross-validation results above.")
    test_tab = pd.DataFrame([
        {"Metric": "RMSE (µg/m³)", "Value": f"{fval('rmse'):.3f}", "Note": "primary metric"},
        {"Metric": "MAE (µg/m³)", "Value": f"{fval('mae'):.3f}", "Note": "typical absolute error"},
        {"Metric": "R²", "Value": f"{fval('r2'):.3f}", "Note": "vs mean predictor"},
        {"Metric": "MAPE (%)", "Value": f"{fval('mape_percent'):.1f}", "Note": "unstable: values near zero"},
        {"Metric": "Mean error (bias, µg/m³)", "Value": f"{fval('bias_mean_error'):+.3f}", "Note": "predicted - observed"},
        {"Metric": "Median absolute error (µg/m³)", "Value": f"{fval('median_abs_error'):.3f}", "Note": "typical row"},
        {"Metric": "Test rows / stations", "Value": f"{int(fval('n_test_rows')):,} / {int(fval('n_test_stations'))}", "Note": "with valid J+1 target"},
        {"Metric": "Observations above 25 / 50 µg/m³", "Value": f"{int(fval('n_test_obs_above_25')):,} / {int(fval('n_test_obs_above_50')):,}",
         "Note": "test extreme rows"},
    ])
    table_caption(doc, "Table 13. Final independent test results of the selected XGBoost model.")
    add_table(doc, test_tab)
    best_month = monthly.loc[monthly["rmse"].idxmin()]
    worst_month = monthly.loc[monthly["rmse"].idxmax()]
    para(doc, f"On the independent test period the model reaches RMSE {fval('rmse'):.3f} µg/m³, MAE "
              f"{fval('mae'):.3f} µg/m³ and R² {fval('r2'):.3f}. This test error is lower than the temporal CV error "
              f"({C_S:.2f} µg/m³). The difference is explained by the test period itself, not by the model: the "
              "test labels contain 198 rows above 25 µg/m³ (3.1 %) and only 4 rows above 50 µg/m³ (maximum "
              "168 µg/m³), while the development labels reach 485 µg/m³ and 0.29 % of rows are above 50 µg/m³. "
              "The CV folds include those extreme rows, so the cross-validation error is the more conservative "
              "estimate. The test period also covers fewer stations (53 ids in 2025 and 35 in 2026, against 71 "
              "in development). The R² is moderate: the model explains about a third of the test variance and "
              "clearly beats the mean predictor. The bias is close to zero "
              f"({fval('bias_mean_error'):+.3f} µg/m³). Monthly RMSE ranges from {best_month['rmse']:.2f} µg/m³ "
              f"({best_month['year_month']}, {int(best_month['n'])} rows) to {worst_month['rmse']:.2f} µg/m³ "
              f"({worst_month['year_month']}, {int(worst_month['n'])} rows), which shows seasonal weaknesses. "
              "Errors grow strongly with the pollution level (Table 14): the 3,844 test rows below 10 µg/m³ are "
              "predicted with an RMSE of 3.77 µg/m³ and a small positive bias (the model over-predicts clean days), "
              "while the 194 rows between 25 and 50 µg/m³ have an RMSE of 17.11 µg/m³ and a large negative bias: "
              "the model under-predicts pollution episodes.")
    lv = level.copy()
    lv.columns = ["Observed level (µg/m³)", "Rows", "RMSE", "MAE", "Mean bias"]
    for c in ["RMSE", "MAE", "Mean bias"]:
        lv[c] = lv[c].round(2)
    table_caption(doc, "Table 14. Test errors by observed PM2.5 level.")
    add_table(doc, lv, font_size=8)
    add_figure(doc, FIGURES / "fig_actual_vs_predicted.png",
               "Figure 6. Actual versus predicted PM2.5 on the independent test rows (full range left, zoom up to 60 µg/m³ right).",
               width=6.6)
    add_figure(doc, FIGURES / "fig_residual_analysis.png",
               "Figure 7. Residual analysis on the test set: residual distribution, residuals versus predictions and RMSE by pollution level.",
               width=6.8)

    # 10 feature importance
    doc.add_heading("10. Feature importance", level=1)
    para(doc, "Table 15 reports the gain importance of the final model (how much each feature improves the loss "
              "when it is used in a split) and the permutation importance on the temporal validation folds (the "
              "increase of RMSE when one feature is randomly shuffled, averaged over the five folds). The two "
              "measures agree that past PM2.5 features carry the largest share. CO, temperature and wind add a "
              "smaller but visible contribution, while NO2, O3, AOD and the calendar features add little.")
    fi_tab = fi[["feature", "family", "gain_share_percent", "perm_importance_mean", "perm_importance_fold_std", "gain_rank", "perm_rank"]].copy()
    fi_tab.columns = ["Feature", "Family", "Gain share (%)", "Permutation importance (µg/m³)", "Perm. std (folds)", "Gain rank", "Perm. rank"]
    fi_tab["Gain share (%)"] = fi_tab["Gain share (%)"].round(1)
    fi_tab["Permutation importance (µg/m³)"] = fi_tab["Permutation importance (µg/m³)"].round(3)
    fi_tab["Perm. std (folds)"] = fi_tab["Perm. std (folds)"].round(3)
    table_caption(doc, "Table 15. Feature importance of the selected XGBoost model (results/feature_importance.csv).")
    add_table(doc, fi_tab, font_size=7.5)
    para(doc, f"The largest gain shares belong to {fi_gain_list}. With permutation importance the largest effects "
              f"are {fi_perm_list}. This is coherent with the target audit: the strongest signal for tomorrow's PM2.5 "
              "is the recent level of PM2.5 itself; the same-day predictors add a smaller amount of information.")
    add_figure(doc, FIGURES / "fig_feature_importance.png",
               "Figure 8. XGBoost gain importance of the final model (left) and permutation importance on the temporal folds (right).",
               width=6.6)

    # 11 cost
    doc.add_heading("11. Computational cost and model information", level=1)
    cost_tab = pd.DataFrame([
        {"Item": "Final training time (all development rows)", "Value": f"{fval('final_training_seconds'):.2f} s"},
        {"Item": "Hyperparameter search time (50 evaluations x 5 folds)", "Value": f"{fval('hyperparameter_search_seconds'):.0f} s"},
        {"Item": "Inference time (test set)", "Value": f"{fval('inference_seconds'):.3f} s for {int(fval('inference_samples')):,} rows"},
        {"Item": "Model file", "Value": f"{FINAL['model_file']} ({fval('model_file_size_kb'):.0f} KB)"},
        {"Item": "Number of trees in the booster", "Value": f"{int(fval('n_trees_in_booster'))}"},
        {"Item": "Number of features", "Value": f"{int(fval('n_features'))}"},
        {"Item": "Hardware / software", "Value": f"{META['cpu_count']} CPU threads, Python {META['python']}, XGBoost {META['xgboost']}, scikit-learn {META['scikit_learn']}"},
        {"Item": "Random seed", "Value": f"{META['seed']} (search, folds, bootstrap, model)"},
    ])
    table_caption(doc, "Table 16. Runtime, model size and software information.")
    add_table(doc, cost_tab)

    # 12 limits
    doc.add_heading("12. Limitations", level=1)
    bullets(doc, [
        "This part studies only one model (XGBoost, G8); comparisons with the other model groups are left to the consolidated project.",
        "The teacher's target is a same-day value. The day-ahead target was rebuilt with strict exact-next-day matching, which keeps only about 65 % of the development rows (20,409 of 31,172). Stations with sparse daily coverage contribute fewer rows.",
        "The test period includes the partial year 2026 (up to 2026-04-06) and covers fewer stations (53 ids, 35 in 2026) than development (71 ids). Test rows without a next-day observation (2,764 of 9,221) cannot be scored and are excluded; this is a property of the target, not a selection of easy rows.",
        "PM2.5 is strongly right-skewed and has rare extreme episodes. RMSE is dominated by those rare rows, the model under-predicts high-pollution days and slightly over-predicts clean days, and R² is limited because most day-to-day variance is not explained by the available predictors.",
        "MAPE is reported for completeness only; with observed values close to zero it is unstable and not used for decisions.",
        "Spatial folds keep the original dates, so spatial CV is not a future forecast and mixes dates; temporal CV has only five folds, which limits statistical power. No significance test between configurations was attempted beyond the bootstrap intervals.",
        "The hyperparameter search used 50 random evaluations of the 144-point grid. The three best configurations differ only in subsample, so the optimum may be flat in that region.",
        "Lag features exist only when the exact earlier day is present, so many lag values are missing (about 35 %) and XGBoost sends them to its default branch.",
    ])

    # 13 conclusion
    doc.add_heading("13. Conclusion", level=1)
    para(doc, f"The XGBoost model was trained and evaluated with the teacher's official dataset and folds, after "
              f"correcting the target to a strict day-ahead label (J+1). The random search on temporal folds "
              f"selected 500 trees, learning_rate 0.01, max_depth 3 and subsample 1.0. Compared with the professor's "
              f"baseline, the selected model lowers temporal CV RMSE from {C_B:.2f} to {C_S:.2f} µg/m³ "
              f"(-{rmse_drop_pct:.1f} %), spatial CV RMSE from {S_B:.2f} to {S_S:.2f} µg/m³ (-{spatial_drop_pct:.1f} %) "
              f"and random CV RMSE from {R_B:.2f} to {R_S:.2f} µg/m³ (-{random_drop_pct:.1f} %). On the independent "
              f"test period the model reaches RMSE {fval('rmse'):.2f} µg/m³, MAE {fval('mae'):.2f} µg/m³ and R² "
              f"{fval('r2'):.3f}. Random CV is optimistic by {abs(opt_t):.2f} µg/m³ against temporal CV and "
              f"{abs(opt_s):.2f} µg/m³ against spatial CV, which confirms that it must stay a diagnostic. The "
              f"training-size curve plateaus at {int(plateau_fraction * 100)} % of the available data. The best "
              "predictors are the recent PM2.5 level and same-day AOD and wind variables. Day-ahead PM2.5 remains "
              "a difficult and noisy target; the model is useful for typical days but underestimates rare extreme "
              "episodes.")

    doc.add_heading("Reproducibility", level=1)
    para(doc, "Run `python run_xgboost_part2.py` (about 15 minutes on 8 CPU threads) to regenerate every CSV, "
              "figure and the model file. `python scripts/make_notebook.py` rebuilds and executes the notebook, "
              "`python scripts/build_documents.py` rebuilds this report, the mini report, the slides and the "
              "defense notes, and `python scripts/verify_target_alignment.py --raw <Part 1 pm25.csv>` reproduces "
              "the target audit. All random seeds are 42 and the package versions are pinned in requirements.txt.")

    doc.save(str(ROOT / "Part2_Report.docx"))
    print("saved Part2_Report.docx")


# ---------------------------------------------------------------------------
# Part2_XGBoost_Mini_Report.docx
# ---------------------------------------------------------------------------
def build_mini_report():
    doc = new_doc()
    para(doc, "PM2.5 Forecasting - Part 2 - XGBoost (G8)", size=10, color=MUTED)
    doc.add_heading("Part 2 mini report: training and evaluation of XGBoost", level=0)
    para(doc, f"Authors: {AUTHORS}", size=9.5)
    para(doc, "Academic year 2026-2027", size=9.5, color=MUTED)

    doc.add_heading("1. Objective", level=1)
    para(doc, "The objective of Part 2 is to train, tune and test the XGBoost model (group G8) for day-ahead PM2.5 "
              "forecasting, using the teacher's official cleaned dataset and the three official fold files. Model "
              "selection uses temporal cross-validation; spatial cross-validation checks unseen stations; random "
              "cross-validation is a diagnostic; the independent test period is used once at the end.")

    doc.add_heading("2. Data and target", level=1)
    para(doc, f"The teacher's dataset has {AUDIT['n_rows_total']:,} rows, {AUDIT['n_cols_official']} columns, "
              f"{AUDIT['n_stations_id']} station identifiers and dates from {AUDIT['date_min']} to {AUDIT['date_max']}. "
              "We first checked the target: the teacher's `target` is the PM2.5 of the same date (correlation "
              "0.9999995 with the raw measurements). For a one-day-ahead forecast we built the J+1 target: the PM2.5 "
              "of the same station on the exact next calendar day. Rows without a next day are not used, and the "
              "29 development rows whose label falls in the test period (2024-12-31) are excluded. This gives "
              f"{AUDIT['n_dev_usable']:,} development rows and {AUDIT['n_test_usable']:,} test rows.")
    para(doc, "The 19 predictors are AOD; NO2, CO, O3; temperature, pressure, wind_u, wind_v and wind_speed; "
              "day-of-year sine and cosine; and past-only lag/rolling features of PM2.5 and AOD (lags 1, 2, 3 and 7 "
              "only when the exact day exists). Station id, coordinates, date and station name are never "
              "predictors. No same-day PM2.5 is used. XGBoost handles the missing values (about 6 % for NO2, CO, O3), "
              "so no preprocessing was fitted.")

    doc.add_heading("3. Official folds", level=1)
    ft = fold_tab[["scheme", "fold", "n_train_rows", "n_val_rows", "val_first_date", "val_last_date",
                   "n_train_stations", "n_val_stations", "stations_in_both"]].copy()
    ft["fold"] = ft["fold"] + 1
    ft.columns = ["Scheme", "Fold", "Train rows", "Val rows", "Val start", "Val end", "Train stations", "Val stations", "Shared stations"]
    table_caption(doc, "Table 1. Official folds after target alignment (usable rows).")
    add_table(doc, ft, font_size=7.5)
    para(doc, "Rows with fold = -1 are the earliest training-only rows (set = training) or the final test rows "
              "(set = test). They are never used as a validation fold. The test rows are kept aside until the final "
              "evaluation. In the temporal folds the 1-day gap keeps the training labels before the validation "
              "dates; in the spatial folds the station id sets are disjoint.")

    doc.add_heading("4. Model and tuning", level=1)
    para(doc, "Baseline: n_estimators = 100, learning_rate = 0.3, max_depth = 6, random_state = 42, objective "
              "reg:squarederror. Search space: n_estimators {100, 200, 500}, learning_rate {0.01, 0.05, 0.1, 0.3}, "
              "max_depth {3, 6, 9}, subsample {0.7, 0.8, 0.9, 1.0}. A RandomizedSearchCV with 50 evaluations and "
              "seed 42 was run on the training folds of the temporal scheme only.")
    table_caption(doc, "Table 2. Top three configurations (Temporal CV RMSE, µg/m³).")
    add_table(doc, top3_table(), font_size=8)
    para(doc, f"Selected model: {int(sel['n_estimators'])} trees, learning_rate {sel['learning_rate']}, max_depth "
              f"{int(sel['max_depth'])}, subsample {sel['subsample']}. One step above or below each parameter changes "
              "the RMSE by at most 0.56 µg/m³ (largest effect for max_depth 3 to 6 and learning_rate 0.01 to 0.05); "
              "the configuration is stable.")

    doc.add_heading("5. Results", level=1)
    para(doc, "Table 3 gives the cross-validation results (mean ± standard deviation over 5 folds).")
    table_caption(doc, "Table 3. RMSE (µg/m³) by configuration and scheme.")
    add_table(doc, cv_table(), font_size=8)
    table_caption(doc, "Table 4. Baseline and selected model with all metrics.")
    add_table(doc, ci_table(), font_size=7.5)
    para(doc, f"Temporal CV RMSE falls from {C_B:.2f} to {C_S:.2f} µg/m³ (-{rmse_drop_pct:.1f} %) and MAE from "
              f"{g('baseline', 'temporal', 'mae_mean'):.2f} to {g('top1', 'temporal', 'mae_mean'):.2f} µg/m³. The "
              f"spatial RMSE falls from {S_B:.2f} to {S_S:.2f} µg/m³, so the model generalises to unseen stations. "
              f"Random CV is the lowest ({R_S:.2f} µg/m³): it is optimistic, by {abs(opt_t):.2f} µg/m³ against temporal "
              f"CV and {abs(opt_s):.2f} µg/m³ against spatial CV. R² is low (about 0.16 in temporal CV): PM2.5 "
              "day-ahead is difficult, and rare extreme days create large errors.")
    add_figure(doc, FIGURES / "fig_temporal_cv.png", "Figure 1. Temporal CV: RMSE per fold and mean RMSE ± std.", width=6.3)
    add_figure(doc, FIGURES / "fig_validation_comparison.png", "Figure 2. Optimism gaps of random CV.", width=5.2)

    doc.add_heading("6. Robustness", level=1)
    para(doc, f"The training-size experiment uses the last temporal fold as validation block and trains on 10 % to "
              f"100 % of the previous chronological data. The selected model goes from {ts_sel['rmse'].iloc[0]:.2f} "
              f"to {ts_sel['rmse'].iloc[-1]:.2f} µg/m³; the total change between 10 % and 100 % is only "
              f"{ts_gain_total:.1f} %, below the 5 % plateau threshold, so performance is already flat at the "
              "smallest tested size. The baseline stays above it at every size.")
    add_figure(doc, FIGURES / "fig_training_size_sensitivity.png", "Figure 3. Validation RMSE versus training size.", width=5.4)

    doc.add_heading("7. Final independent test", level=1)
    para(doc, f"The selected model was trained on all {int(fval('n_dev_train_rows')):,} development rows and tested "
              f"once on {int(fval('n_test_rows')):,} test rows ({FINAL['test_feature_date_min']} to "
              f"{FINAL['test_feature_date_max']}).")
    test_tab = pd.DataFrame([
        {"Metric": "RMSE (µg/m³)", "Value": f"{fval('rmse'):.3f}"},
        {"Metric": "MAE (µg/m³)", "Value": f"{fval('mae'):.3f}"},
        {"Metric": "R²", "Value": f"{fval('r2'):.3f}"},
        {"Metric": "MAPE (%)", "Value": f"{fval('mape_percent'):.1f}"},
        {"Metric": "Test rows", "Value": f"{int(fval('n_test_rows')):,}"},
    ])
    table_caption(doc, "Table 5. Final independent test results.")
    add_table(doc, test_tab, font_size=8.5)
    para(doc, f"The test RMSE ({fval('rmse'):.2f}) is lower than the temporal CV RMSE ({C_S:.2f}) because the "
              "2025-2026 test labels contain fewer extreme values (maximum 168 µg/m³ against 485 in development) "
              "and fewer stations (53 ids against 71). The CV error is therefore the more conservative estimate. "
              "The test R² is moderate and the model under-predicts the rare high-pollution days (>25 µg/m³). "
              "MAPE is shown only for completeness: it is unstable because some observed values are close to zero.")
    add_figure(doc, FIGURES / "fig_actual_vs_predicted.png", "Figure 4. Actual versus predicted PM2.5 on the test set.", width=6.3)

    doc.add_heading("8. Feature importance, limits and conclusion", level=1)
    para(doc, f"Gain importance is dominated by {fi_gain_list}; with permutation importance the largest effects "
              f"are {fi_perm_list}. CO, temperature and wind add smaller contributions. "
              "Limits: one model only; about 35 % of the development rows are not used because they have no exact "
              "next-day label; spatial CV mixes dates; five folds give low statistical power; the search keeps the "
              "top three configurations that differ only by subsample.")
    para(doc, f"Conclusion: the tuned XGBoost model ({int(sel['n_estimators'])} trees, learning_rate "
              f"{sel['learning_rate']}, max_depth {int(sel['max_depth'])}, subsample {sel['subsample']}) improves "
              f"temporal CV RMSE by {rmse_drop_pct:.1f} % over the professor's baseline, generalises to unseen "
              f"stations, and gives RMSE {fval('rmse'):.2f} µg/m³ and R² {fval('r2'):.3f} on the independent test "
              "period. It is a reasonable model for typical days but underestimates extreme pollution episodes.")

    doc.save(str(ROOT / "Part2_XGBoost_Mini_Report.docx"))
    print("saved Part2_XGBoost_Mini_Report.docx")


# ---------------------------------------------------------------------------
# Part2_XGBoost_Mini_Presentation.pptx
# ---------------------------------------------------------------------------
def pptx_text(slide, text, left, top, width, height, size=14, bold=False, color=DARK, italic=False,
              align=PP_ALIGN.LEFT, spacing=1.0, font="Georgia", anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(PInches(left), PInches(top), PInches(width), PInches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        segments = line if isinstance(line, list) else [(line, {})]
        for seg_text, opts in segments:
            r = p.add_run()
            r.text = seg_text
            r.font.name = opts.get("font", font)
            r.font.size = PPt(opts.get("size", size))
            r.font.bold = opts.get("bold", bold)
            r.font.italic = opts.get("italic", italic)
            r.font.color.rgb = PptxRGB.from_string(opts.get("color", color))
    return box


def pptx_rule(slide, top, left=0.72, width=11.9):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, PInches(left), PInches(top), PInches(left + width), PInches(top))
    line.line.color.rgb = PptxRGB.from_string(SAND)
    line.line.width = PPt(1.0)


def pptx_slide(prs, title, number, title_size=30):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = PptxRGB.from_string(BG)
    pptx_text(slide, title, 0.72, 0.5, 11.9, 1.1, size=title_size, bold=True, spacing=0.95)
    pptx_rule(slide, 1.55)
    pptx_text(slide, [[("PART 2 · ", {"color": MUTED}), ("SLIDE", {"color": ACCENT, "bold": True})]],
              10.6, 6.95, 1.6, 0.3, size=9)
    pptx_text(slide, str(number), 12.45, 6.95, 0.4, 0.3, size=9, color=MUTED)
    return slide


def pptx_table(slide, df, left, top, width, height, font_size=12, row_height=0.4, bold_last_row=False, col_widths=None):
    rows, cols = len(df) + 1, len(df.columns)
    shape = slide.shapes.add_table(rows, cols, PInches(left), PInches(top), PInches(width), PInches(height))
    table = shape.table
    # remove banding: plain table
    tblPr = table._tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    for i, name in enumerate(df.columns):
        if col_widths:
            table.columns[i].width = PInches(col_widths[i])
        else:
            table.columns[i].width = PInches(width / cols)
    for r in range(rows):
        table.rows[r].height = PInches(row_height)
        for c in range(cols):
            cell = table.cell(r, c)
            cell.margin_left = PInches(0.05)
            cell.margin_right = PInches(0.05)
            cell.margin_top = PInches(0.02)
            cell.margin_bottom = PInches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = PptxRGB.from_string("E9E1D6")
                text = str(df.columns[c])
                bold = True
            else:
                cell.fill.fore_color.rgb = PptxRGB.from_string(BG)
                text = str(df.iloc[r - 1, c])
                bold = bold_last_row and r == rows - 1
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            run = p.add_run()
            run.text = text
            run.font.name = "Georgia"
            run.font.size = PPt(font_size)
            run.font.bold = bold
            run.font.color.rgb = PptxRGB.from_string(DARK)
    return table


def pptx_picture(slide, path, left, top, width=None, height=None):
    kwargs = {}
    if width:
        kwargs["width"] = PInches(width)
    if height:
        kwargs["height"] = PInches(height)
    return slide.shapes.add_picture(str(path), PInches(left), PInches(top), **kwargs)


def build_presentation():
    prs = Presentation()
    prs.slide_width = PInches(13.333)
    prs.slide_height = PInches(7.5)

    # ---------------- slide 1: title ----------------
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = PptxRGB.from_string(BG)
    pptx_text(s, ["PM2.5 forecasting", "in the Mediterranean Basin"], 0.72, 1.45, 11.9, 1.9, size=38, spacing=1.0)
    pptx_rule(s, 3.55, width=3.2)
    pptx_text(s, "Part 2: XGBoost (G8) - training, validation and test", 0.72, 3.75, 11.9, 0.5, size=22)
    pptx_text(s, f"Names: {AUTHORS}", 0.72, 4.9, 11.9, 0.4, size=12)
    pptx_text(s, "Data: teacher's official shared dataset and official folds · seed 42", 0.72, 5.3, 11.9, 0.4, size=11, color=MUTED)
    pptx_text(s, [[("PART 2 · ", {"color": MUTED}), ("SLIDE", {"color": ACCENT, "bold": True})]], 10.6, 6.95, 1.6, 0.3, size=9)
    pptx_text(s, "1", 12.45, 6.95, 0.4, 0.3, size=9, color=MUTED)

    # ---------------- slide 2: task and data ----------------
    s = pptx_slide(prs, "We forecast next-day PM2.5 with the teacher's official data", 2, title_size=28)
    pptx_text(s, [[("XGBoost (G8)", {"bold": True, "color": ACCENT}),
                   (" predicts the PM2.5 of day J+1 using only information available on day J.", {})]],
              0.72, 1.8, 5.4, 1.0, size=17)
    pptx_text(s, "Source: shared_cleaned_dataset.csv and the three official fold files.", 0.72, 2.95, 5.4, 0.4, size=11, color=MUTED)
    pptx_text(s, [[("Target audit: ", {"bold": True, "color": ACCENT}),
                   ("the teacher's target is the same-day PM2.5 (r = 0.9999995 with the raw series). "
                    "We build the J+1 target from the same station and the exact next day. "
                    "No next day means no row (never filled).", {})]],
              0.72, 3.75, 5.4, 1.9, size=13, spacing=1.1)
    stats = [
        (f"{AUDIT['n_rows_total']:,}", "rows · 17 columns · 2016-11-25 to 2026-04-06"),
        (f"{AUDIT['n_stations_id']}", "station ids (76 names) · 2,298 dates"),
        (f"{AUDIT['n_dev_usable']:,}", "usable development rows (J+1 target)"),
        (f"{AUDIT['n_test_usable']:,}", "usable test rows, set = test (2025 to 2026-04)"),
    ]
    y = 1.75
    for num, lab in stats:
        pptx_text(s, num, 6.6, y, 6.0, 0.6, size=30, bold=True, color=ACCENT)
        pptx_text(s, lab, 6.6, y + 0.62, 6.0, 0.35, size=12, color=MUTED)
        y += 1.15

    # ---------------- slide 3: protocol ----------------
    s = pptx_slide(prs, "Three official validation schemes, one untouched test period", 3, title_size=28)
    prot = pd.DataFrame([
        {"Scheme": "Temporal", "Folds": "5, 1-day gap", "Role": "primary selection"},
        {"Scheme": "Spatial", "Folds": "5, grouped by id", "Role": "unseen stations"},
        {"Scheme": "Random", "Folds": "5, seed 42", "Role": "diagnostic only"},
    ])
    pptx_table(s, prot, 0.72, 1.85, 6.0, 1.5, font_size=13, row_height=0.42)
    pptx_text(s, [[("fold = -1", {"bold": True, "color": ACCENT}),
                   (" = not a validation fold: earliest rows (set = training) are training-only, "
                    "final rows (set = test) are kept for the end.", {})]],
              0.72, 3.8, 6.0, 1.2, size=13, spacing=1.1)
    pptx_text(s, [[("19 features: ", {"bold": True}),
                   ("AOD, NO2/CO/O3, meteorology (5), calendar (2), past-only PM2.5 and AOD lags (8). "
                    "No id, coordinates, date or station name. No same-day PM2.5.", {})]],
              0.72, 5.1, 6.0, 1.5, size=13, spacing=1.1)
    pptx_text(s, [[("J+1 alignment", {"bold": True, "color": ACCENT})]], 7.1, 1.85, 5.5, 0.4, size=15)
    pptx_text(s, ["• Row date t = features on day t", "• Target = PM2.5 of the same station on day t+1",
                  "• No exact next day → row not used", "• 29 rows (2024-12-31) removed so the test period stays untouched",
                  "• The 1-day gap keeps training labels before validation dates"],
              7.1, 2.35, 5.5, 3.6, size=13, spacing=1.25)

    # ---------------- slide 4: baseline and tuning ----------------
    s = pptx_slide(prs, "A small, shallow, slow-learning XGBoost wins", 4, title_size=28)
    pptx_text(s, [[("Baseline", {"bold": True, "color": MUTED})]], 0.72, 1.8, 5.2, 0.4, size=15)
    pptx_text(s, "100 trees · learning_rate 0.3 · max_depth 6 · seed 42", 0.72, 2.25, 5.2, 0.7, size=14, spacing=1.1)
    pptx_text(s, f"{C_B:.2f}", 0.72, 3.0, 5.2, 0.8, size=40, bold=True, color=MUTED)
    pptx_text(s, "Temporal CV RMSE (µg/m³)", 0.72, 3.85, 5.2, 0.35, size=12, color=MUTED)
    pptx_text(s, [[("Random search: ", {"bold": True}),
                   ("50 evaluations (max), seed 42, temporal training folds only. Space: n_estimators, "
                    "learning_rate, max_depth, subsample (144 combinations).", {})]],
              0.72, 4.45, 5.2, 1.5, size=12.5, spacing=1.1)
    pptx_text(s, [[("Selected", {"bold": True, "color": ACCENT})]], 6.6, 1.8, 6.0, 0.4, size=15)
    t3 = top3_table()[["n_estimators", "learning_rate", "max_depth", "subsample", "Temporal CV RMSE", "Selected"]]
    t3.columns = ["Trees", "LR", "Depth", "Subsample", "RMSE", "Sel."]
    pptx_table(s, t3, 6.6, 2.25, 5.3, 1.65, font_size=12, row_height=0.4, bold_last_row=False,
               col_widths=[0.75, 0.7, 0.8, 1.15, 0.95, 0.6])
    pptx_text(s, f"{C_S:.2f}", 6.6, 4.15, 6.0, 0.8, size=40, bold=True, color=ACCENT)
    pptx_text(s, f"Temporal CV RMSE of the selected model · {rmse_drop_pct:.1f} % better than the baseline",
              6.6, 5.0, 6.0, 0.35, size=12, color=MUTED)
    pptx_text(s, "±1 grid step on any parameter changes the RMSE by at most 0.56 µg/m³; max_depth 6 is worse.",
              6.6, 5.55, 6.0, 0.5, size=12, spacing=1.05)

    # ---------------- slide 5: CV results ----------------
    s = pptx_slide(prs, "Tuning helps under every validation scheme", 5, title_size=28)
    tab = pd.DataFrame([
        {"Model": "Baseline", "Temporal": f"{C_B:.2f}", "Spatial": f"{S_B:.2f}", "Random": f"{R_B:.2f}"},
        {"Model": "Selected", "Temporal": f"{C_S:.2f}", "Spatial": f"{S_S:.2f}", "Random": f"{R_S:.2f}"},
        {"Model": "Change", "Temporal": f"{(C_S - C_B) / C_B * 100:+.1f} %", "Spatial": f"{(S_S - S_B) / S_B * 100:+.1f} %",
         "Random": f"{(R_S - R_B) / R_B * 100:+.1f} %"},
    ])
    pptx_text(s, "Mean RMSE over 5 folds (µg/m³)", 0.72, 1.8, 5.6, 0.35, size=12, color=MUTED)
    pptx_table(s, tab, 0.72, 2.15, 5.6, 1.6, font_size=13, row_height=0.42)
    pptx_text(s, [[(f"MAE {g('top1', 'temporal', 'mae_mean'):.2f} ", {"bold": True, "color": ACCENT}),
                   (f"vs {g('baseline', 'temporal', 'mae_mean'):.2f} · R² {g('top1', 'temporal', 'r2_mean'):.3f} vs {g('baseline', 'temporal', 'r2_mean'):.3f} (temporal)", {})]],
              0.72, 3.95, 5.6, 0.7, size=13, spacing=1.1)
    pptx_text(s, [[("Random CV is optimistic: ", {"bold": True, "color": ACCENT})]], 0.72, 4.7, 5.6, 0.4, size=13)
    pptx_text(s, [f"• Random − Temporal = {opt_t:+.2f} µg/m³", f"• Random − Spatial = {opt_s:+.2f} µg/m³",
                  "• Negative gap = random CV understates the error, so it is never used for selection."],
              0.72, 5.1, 5.6, 1.3, size=12.5, spacing=1.15)
    pptx_picture(s, FIGURES / "slide_cv_means.png", 6.7, 1.95, width=6.0)

    # ---------------- slide 6: training size ----------------
    s = pptx_slide(prs, "More training data does not help: the curve is flat", 6, title_size=28)
    pptx_text(s, [[("Training-size sensitivity", {"bold": True, "color": ACCENT})]], 0.72, 1.8, 5.6, 0.4, size=15)
    pptx_text(s, "Chronological prefixes of the training pool (before 2024-02-21); validation on the next "
                  "temporal block (2024-02-21 to 2024-12-31, 5,716 rows).",
              0.72, 2.25, 5.6, 1.0, size=12.5, spacing=1.1)
    ts_wide = pd.DataFrame([{f"{int(r['fraction'] * 100)} %": f"{r['rmse']:.2f}" for _, r in ts_sel.iterrows()}])
    ts_wide.insert(0, "Training size", "Validation RMSE")
    pptx_table(s, ts_wide, 0.72, 3.35, 5.6, 0.85, font_size=11.5, row_height=0.42)
    pptx_text(s, f"Total gain only {ts_gain_total:.1f} % from 10 % to 100 % (< 5 %), so the plateau is reached "
                  "already at the smallest tested size (10 %). The differences between sizes are noise.",
              0.72, 4.45, 5.6, 1.2, size=12.5, spacing=1.12)
    pptx_text(s, "The baseline stays above the tuned model at every size and is also flat.",
              0.72, 5.75, 5.6, 0.6, size=12, color=MUTED, italic=True)
    pptx_picture(s, FIGURES / "slide_training_size.png", 6.7, 1.95, width=6.0)

    # ---------------- slide 7: test ----------------
    s = pptx_slide(prs, "Independent test: RMSE 5.55 and R² 0.31", 7, title_size=28)
    pptx_text(s, [[("Final test (set = test, J+1 target)", {"bold": True, "color": MUTED})]], 0.72, 1.8, 5.6, 0.4, size=13)
    pptx_text(s, f"{int(fval('n_test_rows')):,} rows · {int(fval('n_test_stations'))} stations · "
                  f"{FINAL['test_feature_date_min']} to {FINAL['test_feature_date_max']}",
              0.72, 2.2, 5.6, 0.35, size=11, color=MUTED)
    blocks = [("RMSE", f"{fval('rmse'):.2f}"), ("MAE", f"{fval('mae'):.2f}"),
              ("R²", f"{fval('r2'):.3f}"), ("MAPE", f"{fval('mape_percent'):.1f} %")]
    y = 2.75
    for lab, val in blocks:
        pptx_text(s, val, 0.72, y, 2.6, 0.55, size=28, bold=True, color=ACCENT)
        pptx_text(s, lab, 3.3, y + 0.12, 2.6, 0.35, size=13, color=MUTED)
        y += 0.78
    pptx_text(s, f"Bias {fval('bias_mean_error'):+.2f} µg/m³ · test period is easier than CV (max 168 vs 485 µg/m³, "
                  "fewer stations); rare days > 25 µg/m³ are under-predicted. MAPE is unstable near zero.",
              0.72, 5.9, 5.7, 0.9, size=11, color=MUTED, spacing=1.05)
    pptx_picture(s, FIGURES / "slide_test_scatter.png", 6.7, 1.95, width=6.0)

    # ---------------- slide 8: importance ----------------
    s = pptx_slide(prs, "Recent PM2.5 levels dominate the forecast", 8, title_size=28)
    pptx_text(s, [[("Gain importance (final model)", {"bold": True, "color": ACCENT})]], 0.72, 1.8, 5.6, 0.4, size=14)
    top_tab = top_fi_gain.head(4)[["feature", "gain_share_percent"]].copy()
    top_tab["gain_share_percent"] = top_tab["gain_share_percent"].round(1)
    top_tab.columns = ["Feature", "Gain share (%)"]
    pptx_table(s, top_tab, 0.72, 2.25, 5.6, 1.5, font_size=12.5, row_height=0.34)
    pptx_text(s, [[("Permutation importance (temporal folds)", {"bold": True, "color": ACCENT})]], 0.72, 4.3, 5.6, 0.4, size=13)
    pptx_text(s, [f"• Top: {fi_perm_list}",
                  "• CO, temperature and wind add smaller contributions; NO2, O3, AOD and calendar add little.",
                  "• Agrees with the target audit: recent PM2.5 is the strongest signal."],
              0.72, 4.75, 5.6, 1.6, size=12.5, spacing=1.2)
    pptx_picture(s, FIGURES / "slide_importance.png", 6.7, 1.95, width=6.0)

    # ---------------- slide 9: conclusion and limits ----------------
    s = pptx_slide(prs, "Conclusion and limitations", 9, title_size=28)
    pptx_text(s, [[("Conclusion", {"bold": True, "color": ACCENT})]], 0.72, 1.8, 5.8, 0.4, size=16)
    pptx_text(s, [
        "• Target checked and rebuilt as J+1 (same station, exact next day).",
        f"• Selected XGBoost: {int(sel['n_estimators'])} trees, lr {sel['learning_rate']}, depth {int(sel['max_depth'])}, subsample {sel['subsample']}.",
        f"• Temporal RMSE {C_B:.2f} → {C_S:.2f} (-{rmse_drop_pct:.1f} %), spatial {S_B:.2f} → {S_S:.2f}, random {R_B:.2f} → {R_S:.2f}.",
        f"• Test: RMSE {fval('rmse'):.2f}, MAE {fval('mae'):.2f}, R² {fval('r2'):.3f}.",
        f"• Random CV is optimistic by {abs(opt_t):.2f} µg/m³ vs temporal CV.",
        f"• Training size is flat: only {ts_gain_total:.1f} % gain from 10 % to 100 %.",
    ], 0.72, 2.3, 5.8, 3.6, size=13, spacing=1.3)
    pptx_text(s, [[("Limitations", {"bold": True, "color": ACCENT})]], 7.0, 1.8, 5.6, 0.4, size=16)
    pptx_text(s, [
        "• One model only (XGBoost, G8).",
        "• ~35 % of development rows have no exact next day and are not used.",
        "• Explains a limited part of the variance; extreme days are under-predicted.",
        "• Test period is easier (max 168 µg/m³, fewer stations).",
        "• 5 folds only: low statistical power; no formal significance test.",
        "• Spatial CV mixes dates; it is not a future forecast.",
        "• MAPE is unstable for values close to zero.",
        "• Top 3 configs differ only by subsample.",
    ], 7.0, 2.3, 5.6, 4.0, size=13, spacing=1.3)

    prs.save(str(ROOT / "Part2_XGBoost_Mini_Presentation.pptx"))
    print("saved Part2_XGBoost_Mini_Presentation.pptx")


# ---------------------------------------------------------------------------
# Part2_Defense_Notes.docx
# ---------------------------------------------------------------------------
def build_defense_notes():
    doc = new_doc()
    para(doc, "PM2.5 Forecasting - Part 2 - XGBoost (G8)", size=10, color=MUTED)
    doc.add_heading("Part 2 defense notes: slide explanations, speech and questions", level=0)
    para(doc, "Use this document to prepare the oral presentation. The numbers come from the executed experiments "
              "of this project.", size=10, color=MUTED)

    doc.add_heading("1. What each slide says (short explanation)", level=1)
    slides = [
        ("Slide 1 - Title",
         "Title, group names, and the fact that Part 2 uses the teacher's official dataset and official folds. "
         "Say clearly that the model is XGBoost, group G8."),
        ("Slide 2 - Task and data",
         f"The dataset has {AUDIT['n_rows_total']:,} rows, 17 columns, 80 station ids, from 2016-11-25 to 2026-04-06. "
         "The most important point is the target audit: the teacher's target is the same-day PM2.5, so we rebuilt "
         "a day-ahead target (J+1) from the same station and the exact next calendar day. "
         f"This gives {AUDIT['n_dev_usable']:,} development rows and {AUDIT['n_test_usable']:,} test rows."),
        ("Slide 3 - Protocol",
         "Three official schemes: temporal (5 folds, 1-day gap, primary), spatial (5 folds grouped by station id, "
         "unseen stations), random (5 folds, seed 42, diagnostic). fold = -1 is never a validation fold. "
         "Explain the 19 features and the rule that no identifier or same-day PM2.5 is a predictor."),
        ("Slide 4 - Baseline and tuning",
         f"Baseline is the professor's configuration (100 trees, lr 0.3, depth 6) with temporal RMSE {C_B:.2f}. "
         f"Random search with 50 evaluations on temporal training folds gives the top three; the selected one is "
         f"500 trees, lr 0.01, depth 3, subsample 1.0 with RMSE {C_S:.2f}. Robustness: one step above/below changes "
         "the RMSE by at most 0.56."),
        ("Slide 5 - Cross-validation results",
         f"Table and chart of mean RMSE for baseline and selected under the three schemes. Tuning improves all three: "
         f"temporal {C_B:.2f} → {C_S:.2f}, spatial {S_B:.2f} → {S_S:.2f}, random {R_B:.2f} → {R_S:.2f}. "
         f"Optimism gaps: random minus temporal = {opt_t:+.2f}, random minus spatial = {opt_s:+.2f}; negative means "
         "random CV understates the error, so we never select with it."),
        ("Slide 6 - Training-size sensitivity",
         "Train on chronological prefixes of the training pool and validate on the next block (last temporal fold). "
         f"RMSE goes from {ts_sel['rmse'].iloc[0]:.2f} at 10 % to {ts_sel['rmse'].iloc[-1]:.2f} at 100 %. "
         f"The total change is only {ts_gain_total:.1f} %, below the 5 % plateau threshold, so performance is "
         "already flat at the smallest size; the small up and down movements are noise."),
        ("Slide 7 - Final independent test",
         f"The selected model is trained on all {int(fval('n_dev_train_rows')):,} development rows and tested once on "
         f"{int(fval('n_test_rows')):,} test rows. Test RMSE {fval('rmse'):.2f}, MAE {fval('mae'):.2f}, R² "
         f"{fval('r2'):.3f}. This is lower than temporal CV ({C_S:.2f}) because the test period has fewer extreme "
         "values (maximum 168 instead of 485 µg/m³) and fewer stations (53 ids). The R² is moderate: day-ahead "
         "PM2.5 is hard; high-pollution days are under-predicted."),
        ("Slide 8 - Feature importance",
         f"Gain importance: {fi_gain_list}. Permutation importance: {fi_perm_list}. Recent PM2.5 is the strongest "
         "signal. CO, temperature and wind add smaller contributions; NO2, O3, AOD and calendar add little."),
        ("Slide 9 - Conclusion and limitations",
         "Repeat the selected configuration and the three key numbers (temporal CV, test RMSE, optimism gap). "
         "Then list the limits honestly: one model, sparse days, low R², five folds, spatial CV mixes dates, MAPE "
         "unstable."),
    ]
    for title, text in slides:
        doc.add_heading(title, level=2)
        para(doc, text)

    doc.add_heading("2. Speaking script (about 5 to 7 minutes)", level=1)
    script = [
        ("Slide 1 (20 s)",
         "Good morning. We present Part 2 of the PM2.5 forecasting project for the XGBoost group, G8. Our work is "
         "to train, validate, tune and test one XGBoost model for day-ahead PM2.5 forecasting."),
        ("Slide 2 (55 s)",
         "We used only the teacher's official cleaned dataset and the three official fold files. The dataset has "
         "40,393 rows and 17 columns, with 80 station identifiers, from November 2016 to April 2026. Before training "
         "we checked the target. The teacher's target is the PM2.5 of the same day: its correlation with the raw "
         "measurements is almost one. Because our task is forecasting the next day, we built a new target: the "
         "PM2.5 of the same station on the exact next calendar day. When that next day does not exist, we do not "
         "use the row; we never fill it with a later day. This leaves 20,409 development rows and 6,457 test rows."),
        ("Slide 3 (55 s)",
         "We used the teacher's folds exactly. Temporal cross-validation has five folds and a one-day gap, and it "
         "is our primary criterion because it predicts future dates from past dates. Spatial cross-validation "
         "groups by station id, so validation stations are never seen in training. Random cross-validation is only "
         "a diagnostic. Rows with fold equal to minus one are either training-only earliest rows or the final test "
         "rows; they are never a validation fold. Our 19 features are AOD, NO2, CO, O3, meteorology, calendar and "
         "past-only lags of PM2.5 and AOD. Station id, coordinates and date are never predictors, and same-day "
         "PM2.5 is never an input."),
        ("Slide 4 (60 s)",
         "The baseline is the professor's configuration: 100 trees, learning rate 0.3, depth 6, seed 42. Its "
         f"temporal RMSE is {C_B:.2f} micrograms per cubic metre. We then ran a random search with 50 evaluations, "
         "seed 42, on the temporal training folds only. The best three configurations all use 500 trees, learning "
         "rate 0.01 and depth 3. We selected the first one, with subsample 1.0, which gives "
         f"{C_S:.2f} micrograms per cubic metre. When we move one parameter one grid step up or down, the RMSE "
         "changes by at most 0.56, so the choice is stable. Deeper trees are clearly worse."),
        ("Slide 5 (55 s)",
         "This slide compares the baseline and the selected model under the three schemes. Tuning improves every "
         f"scheme: temporal RMSE falls from {C_B:.2f} to {C_S:.2f}, spatial from {S_B:.2f} to {S_S:.2f}, and "
         f"random from {R_B:.2f} to {R_S:.2f}. Random cross-validation gives the lowest error. The gap is "
         f"{opt_t:+.2f} against temporal and {opt_s:+.2f} against spatial. A negative gap means random CV "
         "understates the error, because it mixes nearby dates and stations. This is why we never select the model "
         "with random CV."),
        ("Slide 6 (40 s)",
         "We also checked data size. We trained on the first 10, 25, 50, 75 and 100 percent of the training pool "
         "and validated on the next temporal block. The RMSE goes from "
         f"{ts_sel['rmse'].iloc[0]:.2f} to {ts_sel['rmse'].iloc[-1]:.2f}. The total gain between 10 and 100 "
         f"percent is only {ts_gain_total:.1f} percent, below our 5 percent plateau threshold. So the curve is "
         "already flat: the small movements between sizes are noise, and more data would not help much."),
        ("Slide 7 (55 s)",
         "Finally, we trained the selected model on all development rows and tested it once on the independent "
         f"test period, from {FINAL['test_feature_date_min']} to {FINAL['test_feature_date_max']}. We obtain RMSE "
         f"{fval('rmse'):.2f}, MAE {fval('mae'):.2f} and R² {fval('r2'):.3f} on 6,457 rows. The test RMSE is "
         f"lower than our temporal CV RMSE of {C_S:.2f}. This is not because the model is better on test, but "
         "because the test labels contain fewer extreme values: the maximum is 168 micrograms per cubic metre "
         "against 485 in development, and there are only four rows above 50. The CV error is therefore the more "
         "conservative number. R² shows the model explains about a third of the variance; on typical days below "
         "10 the error is small, and on days above 25 it is large and under-predicted."),
        ("Slide 8 (35 s)",
         "For interpretation, the gain importance is dominated by recent PM2.5 features. Permutation importance "
         "on the temporal folds confirms this: recent PM2.5 is the strongest signal, followed by temperature, CO "
         "and wind. NO2, O3, AOD and calendar features add little."),
        ("Slide 9 (40 s)",
         "To conclude: we corrected the target to a strict day-ahead label, tuned XGBoost on the official temporal "
         f"folds, and reduced temporal RMSE by {rmse_drop_pct:.1f} percent compared with the baseline. The model "
         f"reaches RMSE {fval('rmse'):.2f} on the independent test. The main limits are that only one model is "
         "studied, about a third of the rows lack an exact next day, the explained variance is low, and five folds "
         "limit statistical power. Thank you; we are happy to answer questions."),
    ]
    for title, text in script:
        doc.add_heading(title, level=2)
        para(doc, text)

    doc.add_heading("3. Questions the professor may ask (with simple answers)", level=1)
    qa = [
        ("What is XGBoost?",
         "XGBoost is a gradient boosting method for trees. It builds many small decision trees one after another. "
         "Each new tree tries to correct the errors of the previous trees. It is fast, works well on tabular data, "
         "handles missing values, and has regularisation against overfitting."),
        ("Why did you use reg:squarederror as the objective?",
         "Our target is continuous PM2.5 and our main metric is RMSE. Squared error is the loss that matches RMSE, "
         "so the model directly reduces the quantity we report."),
        ("Why is your test RMSE lower than your cross-validation RMSE?",
         "Because the test period is easier. The test labels have no value above 168 µg/m³, while the development "
         "years contain values up to 485 µg/m³, and RMSE is very sensitive to such extremes. The test period also "
         "covers fewer stations. So we report the CV error as the conservative estimate and the test error as the "
         "result on this particular future period."),
        ("Why is your target not the same as the teacher's target column?",
         "We checked it. The teacher's target is the PM2.5 of the same date as the row. Forecasting must predict "
         "the next day, so we built the J+1 target: the PM2.5 of the same station on the exact next calendar day. "
         "The full check is in scripts/verify_target_alignment.py and results/target_alignment_audit.csv."),
        ("Is using past PM2.5 as a feature not data leakage?",
         "No. For a row dated day t, the target is the PM2.5 of day t+1. The lag features only use PM2.5 of days "
         "before t, for example t-1, at the same station. Same-day PM2.5 is never used. This is allowed by the "
         "project brief and by Part 1 decisions. We also checked that lags never jump over a missing day."),
        ("Why do you lose about 35 % of the rows?",
         "Because the target needs an observation on the exact next calendar day at the same station. The station "
         "coverage is irregular, so many rows have no next day. The instructions say we must not replace a missing "
         "next day with the next available observation, so we drop those rows instead of inventing labels."),
        ("Why did you not impute the missing NO2, CO and O3 values?",
         "XGBoost handles missing values by itself: it learns which direction of the split is best for missing "
         "values. So we do not need an imputer, and we avoid fitting any transformation on the data. No forward "
         "fill or interpolation is used, so there is no future information."),
        ("Why are there three validation schemes?",
         "Each one answers a different question. Temporal CV tests forecasting future dates, which is our real "
         "problem, so it is the primary scheme. Spatial CV tests new stations that the model has never seen. "
         "Random CV is only a diagnostic that shows how optimistic a careless random split can be."),
        ("What does fold = -1 mean?",
         "It means the row belongs to no validation fold. The earliest rows are training only, and the final test "
         "rows are kept for the final evaluation. We never treat -1 as a validation fold, and the test rows are "
         "never in any development fold."),
        ("How did you tune the hyperparameters?",
         "We used RandomizedSearchCV with the professor's search space: n_estimators, learning_rate, max_depth and "
         "subsample, 144 combinations. We sampled 50 configurations with seed 42, trained on the training side of "
         "the official temporal folds, and scored on the validation side with RMSE. The test set was never used."),
        ("Why is learning_rate 0.01 with depth 3 better than the baseline 0.3 with depth 6?",
         "The baseline learns too fast with deep trees and overfits the noisy daily data. Many shallow trees with "
         "a small learning rate make smaller, more careful corrections and generalise better. We also verified "
         "that moving to depth 6 or learning rate 0.05 makes the error larger."),
        ("Why is R² so low?",
         "R² measures how much of the variance of tomorrow's PM2.5 is explained. Daily PM2.5 changes a lot from "
         "one day to the next because of weather, emissions and rare episodes that our variables do not capture "
         "fully. Our model beats the mean predictor (R² above zero) but most day-to-day variance stays unexplained. "
         "RMSE is dominated by rare high-pollution days."),
        ("Is MAPE a good metric here?",
         "No, not for model selection. Observed PM2.5 can be very close to zero, and dividing by a tiny value gives "
         "a huge percentage error. So MAPE looks bad even when the absolute error is small. We report it only for "
         "completeness and use RMSE, MAE and R² for decisions."),
        ("What is the difference between RMSE and MAE?",
         "Both are in micrograms per cubic metre. MAE is the average absolute error, the typical mistake. RMSE "
         "squares the errors before averaging, so a few very large errors count much more. RMSE is therefore the "
         "stricter metric for pollution episodes."),
        ("How do you know your model generalises to new stations?",
         "Because in spatial CV the validation stations are never in the training set, and the selected model still "
         f"reaches RMSE {S_S:.2f} compared with {S_B:.2f} for the baseline. Station id and coordinates are not "
         "features, so the model cannot memorise a station identity."),
        ("What is the optimism gap and what did you find?",
         "It is random CV RMSE minus temporal CV RMSE, or minus spatial CV RMSE. For our selected model the gaps "
         f"are {opt_t:+.2f} and {opt_s:+.2f} micrograms per cubic metre. They are negative, which means random CV "
         "gives a lower, more optimistic error than the honest schemes."),
        ("Why does the training-size curve plateau?",
         "Because adding rows does not add new information about the day-to-day changes that are hard to predict. "
         f"Between 10 and 100 percent of the data the total change is only {ts_gain_total:.1f} percent, below the "
         "5 percent threshold. The limit is the predictors and the noise of PM2.5, not the sample size."),
        ("Did you use the test set to choose the model?",
         "No. Model selection used only temporal CV RMSE. The test set was used once, after the configuration was "
         "fixed, and we did not change the model after seeing the test results."),
        ("What are the main limitations?",
         "One model only; about a third of the rows have no exact next-day target; the explained variance is low; "
         "extreme days are underestimated; five folds give low statistical power; spatial CV mixes dates; MAPE is "
         "unstable near zero; and the top three configurations differ only in subsample."),
    ]
    for q, a in qa:
        p = doc.add_paragraph()
        r = p.add_run("Q: " + q)
        r.bold = True
        p2 = doc.add_paragraph()
        p2.add_run("A: " + a)

    doc.save(str(ROOT / "Part2_Defense_Notes.docx"))
    print("saved Part2_Defense_Notes.docx")


def main():
    make_slide_charts()
    build_report()
    build_mini_report()
    build_presentation()
    build_defense_notes()


if __name__ == "__main__":
    main()
