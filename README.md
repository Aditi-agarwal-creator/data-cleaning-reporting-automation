# Data Cleaning & Reporting Automation

A reusable Python tool that automatically cleans messy datasets and generates a visual HTML report — built as part of a data preprocessing and automation internship task.

## Overview

Instead of manually cleaning one dataset, this project delivers a **general-purpose automation script** (`clean_and_report.py`) that can be pointed at any CSV file. It profiles the data, fixes common quality issues automatically, and produces a self-contained HTML report showing exactly what was found and fixed — no manual reporting work needed.

## What's Inside

| File | Description |
|---|---|
| `clean_and_report.py` | The reusable automation tool — importable as a module or runnable from the command line |
| `Data_Cleaning_Automation_Demo.ipynb` | Notebook demonstrating the tool running end-to-end on the sample dataset |
| `messy_sales_data.csv` | Sample raw dataset with realistic data-quality problems |
| `cleaned_output.csv` | The dataset after automated cleaning |
| `report.html` | The automatically generated HTML report (open directly in any browser) |

## What It Automatically Handles

- **Inconsistent text formatting** — trims stray whitespace, standardizes casing (e.g. `"  delhi"`, `"DELHI"`, `"Delhi"` → all become `"Delhi"`)
- **Mixed date formats** — parses multiple date formats found in the same column (`2025-03-15`, `15/03/2025`, `Mar 15, 2025`) into one consistent format
- **Duplicate rows** — detects and removes exact duplicates
- **Missing values** — numeric columns filled with the median; categorical columns filled with the most common value; near-unique columns (like emails or IDs) are filled with `"Unknown"` instead, to avoid creating misleading duplicate values
- **Outliers** — detected using the IQR method and capped to reasonable bounds (winsorization), rather than being silently dropped

Every action taken is recorded in a plain-language log, so the cleaning process stays fully transparent — nothing happens silently.

## How to Use

**As a command-line tool** (the "automation" part — no notebook needed for routine use):

```bash
pip install pandas numpy matplotlib seaborn

python clean_and_report.py \\
    --input messy_sales_data.csv \\
    --output cleaned_output.csv \\
    --report report.html \\
    --date-cols OrderDate \\
    --text-cols CustomerName City Category Email
```

This can be scheduled to run automatically (e.g. via cron or a data pipeline) whenever a fresh raw data export comes in.

**As a Python module**, inside a notebook or script:

```python
from clean_and_report import clean_data, profile_data, generate_html_report

df = pd.read_csv("your_data.csv")
cleaned_df, log = clean_data(df, date_cols=["Date"], text_cols=["Name", "City"])
```

See `Data_Cleaning_Automation_Demo.ipynb` for a full walkthrough.

## Sample Results (on the included demo dataset)

| Metric | Before | After |
|---|---|---|
| Rows | 442 | 420 |
| Duplicate rows | 22 | 0 |
| Total missing values | 79 | 0 |
| Inconsistent City/Category values | Yes | Standardized |
| Outliers in Amount | 5 extreme values | Capped to IQR bounds |

## Tools & Libraries

- Python — `pandas`, `numpy`
- `matplotlib`, `seaborn` — for charts embedded in the HTML report
- Standard library — `argparse` (CLI), `base64`/`io` (embedding images directly in the report, no external image files needed)

## Key Learnings

- Building reusable, dataset-agnostic data cleaning pipelines rather than one-off scripts
- Practical missing-value strategies (median vs mode vs placeholder, depending on column type)
- Outlier handling via the IQR method
- Automated reporting — generating a shareable, non-technical HTML summary directly from code
- Designing a tool as a CLI + importable module, so it fits into different workflows

---
*Built as part of the "Data Cleaning & Reporting Automation" internship task.*
