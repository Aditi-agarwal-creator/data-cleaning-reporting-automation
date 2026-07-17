"""
clean_and_report.py
--------------------
A reusable Data Cleaning & Reporting Automation tool.

Usage (command line):
    python clean_and_report.py --input messy_sales_data.csv --output cleaned_output.csv --report report.html

What it does automatically:
    1. Profiles the raw dataset (missing values, duplicates, outliers)
    2. Cleans it:
       - Strips whitespace and standardizes text casing
       - Removes exact duplicate rows
       - Parses inconsistent date formats into a single standard format
       - Fills missing values (median for numeric, mode/"Unknown" for categorical)
       - Detects and caps extreme outliers (IQR method)
    3. Profiles the cleaned dataset
    4. Generates a self-contained HTML report summarizing what was found and fixed,
       with before/after charts embedded directly in the file.

This script is dataset-agnostic for the column TYPES it operates on: any CSV with
text, numeric, and date-like columns can be run through it. Column names are
auto-detected by dtype rather than hardcoded, aside from a few sensible defaults
you can override with --date-cols and --text-cols.
"""

import argparse
import base64
import io
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")


# =========================================================
# 1. PROFILING
# =========================================================
def profile_data(df: pd.DataFrame) -> dict:
    """Return a dictionary of data-quality metrics for a dataframe."""
    profile = {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "missing_by_col": df.isna().sum().to_dict(),
        "missing_pct_total": round(df.isna().sum().sum() / (df.shape[0] * df.shape[1]) * 100, 2),
    }

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    outlier_counts = {}
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 4:
            continue
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_counts[col] = int(((series < lower) | (series > upper)).sum())
    profile["outliers_by_col"] = outlier_counts
    profile["numeric_cols"] = numeric_cols
    return profile


# =========================================================
# 2. CLEANING
# =========================================================
def _try_parse_dates(series: pd.Series):
    """Parse a column of mixed-format date strings into datetime, trying several formats."""
    formats = ["%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y", "%m/%d/%Y", "%d-%m-%Y"]
    parsed = pd.Series([pd.NaT] * len(series), index=series.index)
    remaining = series.copy()

    for fmt in formats:
        mask = remaining.notna() & parsed.isna()
        if not mask.any():
            break
        attempt = pd.to_datetime(remaining[mask], format=fmt, errors="coerce")
        parsed.loc[mask] = attempt

    # final fallback: let pandas infer whatever is left
    mask = remaining.notna() & parsed.isna()
    if mask.any():
        parsed.loc[mask] = pd.to_datetime(remaining[mask], errors="coerce")

    return parsed


def clean_data(df: pd.DataFrame, date_cols=None, text_cols=None):
    """
    Clean a dataframe automatically. Returns (cleaned_df, log) where log is a
    list of human-readable strings describing every action taken.
    """
    log = []
    df = df.copy()

    text_cols = text_cols or df.select_dtypes(include="object").columns.tolist()
    date_cols = date_cols or [c for c in text_cols if "date" in c.lower()]
    text_cols = [c for c in text_cols if c not in date_cols]

    # --- Step 1: strip whitespace + standardize casing on text columns ---
    for col in text_cols:
        before_sample = df[col].dropna().astype(str)
        changed = ((before_sample.str.strip() != before_sample) |
                   (before_sample.str.title() != before_sample)).sum()
        df[col] = df[col].astype(str).str.strip()
        df.loc[df[col].isin(["nan", "None", ""]), col] = np.nan
        # Title-case any categorical/label-like text field (city, category, name, etc.)
        # Free-text identifier fields like email must NOT be case-standardized.
        if "email" not in col.lower():
            df[col] = df[col].str.title()
        if changed:
            log.append(f"Standardized whitespace/casing in '{col}' ({changed} values affected).")

    # --- Step 2: parse mixed-format dates ---
    for col in date_cols:
        parsed = _try_parse_dates(df[col])
        n_unparsed = parsed.isna().sum() - df[col].isna().sum()
        df[col] = parsed.dt.strftime("%Y-%m-%d")
        log.append(f"Standardized date formats in '{col}' to YYYY-MM-DD"
                    + (f" ({n_unparsed} values could not be parsed and were left blank)." if n_unparsed > 0 else "."))

    # --- Step 3: remove exact duplicate rows ---
    n_dupes = int(df.duplicated().sum())
    if n_dupes:
        df = df.drop_duplicates().reset_index(drop=True)
        log.append(f"Removed {n_dupes} exact duplicate row(s).")
    else:
        log.append("No exact duplicate rows found.")

    # --- Step 4: handle missing values ---
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        n_missing = df[col].isna().sum()
        if n_missing:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            log.append(f"Filled {n_missing} missing value(s) in '{col}' with the column median (₹{median_val:,.0f}).")

    for col in text_cols + date_cols:
        n_missing = df[col].isna().sum()
        if n_missing:
            if col in date_cols:
                log.append(f"Left {n_missing} missing value(s) in '{col}' blank (date cannot be safely imputed).")
                continue
            # For high-cardinality / near-unique columns (e.g. emails, IDs), filling with the
            # mode would create misleading duplicate values — use a clear placeholder instead.
            non_null = df[col].dropna()
            uniqueness_ratio = non_null.nunique() / len(non_null) if len(non_null) else 0
            if uniqueness_ratio > 0.9:
                df[col] = df[col].fillna("Unknown")
                log.append(f"Filled {n_missing} missing value(s) in '{col}' with 'Unknown' "
                            f"(column is near-unique, so a most-common-value fill would create misleading duplicates).")
            else:
                mode_val = non_null.mode()
                fill_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
                df[col] = df[col].fillna(fill_val)
                log.append(f"Filled {n_missing} missing value(s) in '{col}' with the most common value ('{fill_val}').")

    # --- Step 5: outlier detection & capping (winsorization) ---
    for col in numeric_cols:
        series = df[col]
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_outliers = int(((series < lower) | (series > upper)).sum())
        if n_outliers:
            df[col] = series.clip(lower=lower, upper=upper)
            log.append(f"Capped {n_outliers} outlier(s) in '{col}' to the IQR bounds "
                        f"(₹{lower:,.0f} – ₹{upper:,.0f}).")

    return df, log


# =========================================================
# 3. REPORTING
# =========================================================
def _fig_to_base64():
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _missing_values_chart(before_profile, after_profile):
    cols = list(before_profile["missing_by_col"].keys())
    before_vals = [before_profile["missing_by_col"][c] for c in cols]
    after_vals = [after_profile["missing_by_col"].get(c, 0) for c in cols]

    x = np.arange(len(cols))
    width = 0.35
    plt.figure(figsize=(8, 4))
    plt.bar(x - width / 2, before_vals, width, label="Before", color="#D64545")
    plt.bar(x + width / 2, after_vals, width, label="After", color="#1E8E5A")
    plt.xticks(x, cols, rotation=30, ha="right")
    plt.ylabel("Missing Values")
    plt.title("Missing Values by Column — Before vs After")
    plt.legend()
    return _fig_to_base64()


def _summary_bar_chart(before_profile, after_profile):
    labels = ["Duplicate Rows", "Total Missing Values"]
    before_vals = [before_profile["n_duplicate_rows"], sum(before_profile["missing_by_col"].values())]
    after_vals = [after_profile["n_duplicate_rows"], sum(after_profile["missing_by_col"].values())]

    x = np.arange(len(labels))
    width = 0.35
    plt.figure(figsize=(6, 4))
    plt.bar(x - width / 2, before_vals, width, label="Before", color="#D64545")
    plt.bar(x + width / 2, after_vals, width, label="After", color="#1E8E5A")
    plt.xticks(x, labels)
    plt.ylabel("Count")
    plt.title("Overall Data Quality — Before vs After")
    plt.legend()
    return _fig_to_base64()


def generate_html_report(before_profile, after_profile, log, output_path, title="Data Cleaning Report"):
    missing_chart = _missing_values_chart(before_profile, after_profile)
    summary_chart = _summary_bar_chart(before_profile, after_profile)

    log_items = "".join(f"<li>{item}</li>" for item in log)

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: Arial, sans-serif; max-width: 900px; margin: 40px auto; color: #1F2A44; line-height: 1.5; }}
  h1 {{ background: #1F2A44; color: white; padding: 18px 24px; border-radius: 6px; }}
  h2 {{ color: #2F5CE0; border-bottom: 2px solid #E8EEFC; padding-bottom: 6px; margin-top: 36px; }}
  .kpi-row {{ display: flex; gap: 16px; margin: 20px 0; flex-wrap: wrap; }}
  .kpi {{ background: #E8EEFC; border-radius: 8px; padding: 16px 20px; flex: 1; min-width: 160px; }}
  .kpi .label {{ font-size: 13px; color: #6B7280; font-weight: bold; }}
  .kpi .value {{ font-size: 24px; font-weight: bold; color: #1F2A44; }}
  .kpi.good {{ background: #E3F5EC; }}
  .kpi.good .value {{ color: #1E8E5A; }}
  img {{ max-width: 100%; border: 1px solid #eee; border-radius: 6px; margin: 10px 0; }}
  ul.log {{ background: #F4F5F7; padding: 16px 32px; border-radius: 6px; }}
  ul.log li {{ margin-bottom: 6px; }}
  .footer {{ margin-top: 40px; font-size: 12px; color: #6B7280; text-align: center; }}
</style>
</head>
<body>

<h1>{title}</h1>
<p><em>Generated automatically on {datetime.now().strftime("%d %b %Y, %H:%M")}</em></p>

<h2>Summary</h2>
<div class="kpi-row">
  <div class="kpi"><div class="label">Rows (Before → After)</div><div class="value">{before_profile['n_rows']} → {after_profile['n_rows']}</div></div>
  <div class="kpi good"><div class="label">Duplicate Rows Removed</div><div class="value">{before_profile['n_duplicate_rows']}</div></div>
  <div class="kpi good"><div class="label">Missing Values Fixed</div><div class="value">{sum(before_profile['missing_by_col'].values()) - sum(after_profile['missing_by_col'].values())}</div></div>
  <div class="kpi"><div class="label">Data Completeness (After)</div><div class="value">{100 - after_profile['missing_pct_total']:.1f}%</div></div>
</div>

<h2>Before vs After — Overall</h2>
<img src="data:image/png;base64,{summary_chart}" alt="Summary chart">

<h2>Before vs After — Missing Values by Column</h2>
<img src="data:image/png;base64,{missing_chart}" alt="Missing values chart">

<h2>Cleaning Actions Log</h2>
<ul class="log">
{log_items}
</ul>

<div class="footer">Generated automatically by clean_and_report.py — Data Cleaning &amp; Reporting Automation Tool</div>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


# =========================================================
# 4. CLI ENTRY POINT
# =========================================================
def run_pipeline(input_path, output_csv_path, report_path, date_cols=None, text_cols=None):
    print(f"Loading: {input_path}")
    df_raw = pd.read_csv(input_path)

    before_profile = profile_data(df_raw)

    df_clean, log = clean_data(df_raw, date_cols=date_cols, text_cols=text_cols)

    after_profile = profile_data(df_clean)

    df_clean.to_csv(output_csv_path, index=False)
    generate_html_report(before_profile, after_profile, log, report_path)

    print(f"Cleaned data saved to: {output_csv_path}")
    print(f"Report saved to: {report_path}")
    print("\n--- Cleaning Log ---")
    for item in log:
        print(f"  - {item}")

    return df_clean, before_profile, after_profile, log


def main():
    parser = argparse.ArgumentParser(description="Automate data cleaning and generate a visual report.")
    parser.add_argument("--input", required=True, help="Path to the raw input CSV file")
    parser.add_argument("--output", default="cleaned_output.csv", help="Path to save the cleaned CSV")
    parser.add_argument("--report", default="report.html", help="Path to save the HTML report")
    parser.add_argument("--date-cols", nargs="*", default=None, help="Column names to treat as dates")
    parser.add_argument("--text-cols", nargs="*", default=None, help="Column names to treat as text")
    args = parser.parse_args()

    run_pipeline(args.input, args.output, args.report, date_cols=args.date_cols, text_cols=args.text_cols)


if __name__ == "__main__":
    main()
