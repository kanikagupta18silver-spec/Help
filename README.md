# Masala Dosa Shop — Sales & Footfall Diagnostic Tool

## Problem & Person
- **Shop:** [TODO: real shop name & area near home/college]
- **Person:** [TODO: real owner's name & role]
- **Date collected:** [TODO: YYYY-MM-DD]
- **Problem:** [TODO: 2–3 lines from your real observation & conversation]

## How to Run
Requires Python 3 (no external packages needed):

```powershell
python analyze.py
```

You can also pass a different CSV file:

```powershell
python analyze.py path\to\other.csv
```

Or open [index.html](index.html) in a browser and upload `data.csv` for an interactive dashboard (works offline, no server required).

## Input Format (`data.csv`)
Columns:
`date,slot,day_type,price_inr,wait_mins,footfall_passed,dosas_sold,weather,notes`

- `slot`: e.g. `morning`, `lunch`, `evening`, `night` (or 15-min window)
- `day_type`: `weekday` or `weekend`
- `weather`: `clear`, `cloudy`, `rain`, etc.

Collect **at least 20 real rows** yourself. Malformed rows (missing numbers, negative values, `dosas_sold > footfall_passed`) are skipped and reported cleanly.

## Adjustable Thresholds (in `analyze.py`)
- `LOW_CONVERSION_THRESHOLD = 0.08`
- `LONG_WAIT_THRESHOLD_MINS = 8.0`
- `MIN_ROWS_FOR_MODEL = 10`
- `RIDGE_LAMBDA = 1.0`

## Output
[TODO: paste the real terminal output after filling `data.csv`]

## Demo Video
[TODO: link to 3-minute screen recording running `python analyze.py`]

## What This Tool Gets Wrong (Limitations)
- Small datasets (20–30 rows) can overfit; in-sample `R²` is only a rough guide.
- Does not measure food taste, batter freshness, nearby competition, or word of mouth unless captured in `notes`.
- Linear regression cannot detect curved effects (e.g., price drop helps only up to a point).
