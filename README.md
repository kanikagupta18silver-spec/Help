# Pure Veg Indian Dhaba — Customer & Sales Diagnostic Tool

**Live Demo Options:**
- **Streamlit Cloud (Recommended):** Deploy `app.py` at [share.streamlit.io](https://share.streamlit.io) from repo `kanikagupta18silver-spec/Help`, branch `main`, main file `app.py`.
- **Run Streamlit locally:** `streamlit run app.py`
- **GitHub Pages (`index.html`):** [Open Static Studio](https://kanikagupta18silver-spec.github.io/Help/) *(requires enabling **Settings → Pages → Deploy from branch → `main` / `(root)` → Save** once to avoid 404).*

## Problem & Person
- **Dhaba:** [TODO: real dhaba name & location near home/college]
- **Person:** [TODO: real owner's name & role]
- **Date collected:** [TODO: YYYY-MM-DD]
- **Problem:** [TODO: 2–3 lines from your real observation & conversation]

## How to Run

### 1. Interactive Web Studio (no install / no server)
Double-click [index.html](index.html) (or open it in Chrome/Edge).
- Filter the **30-item 100% pure veg menu** by category (`Snacks`, `Chinese`, `South Indian`, `North Indian`, `Rotis`, `Drinks`).
- Adjust temperature, wait time, cleanliness, luxury, staff behavior, and type customer opinion text.
- See live Buy/Walk-Out probability from **Logistic Regression, Naive Bayes (BoW), k-NN (k=7)**, plus **Ridge** predicted charge & profit.
- Click **Upload real data.csv** to retrain on your real collected rows.

### 2. CLI Prototype (Python 3, zero dependencies)
```powershell
python ml_pipeline.py --list-menu
python ml_pipeline.py --demo --temp 29 --clean 4.2 --luxury 3.5 --behavior 4.3 --wait 6 --opinion "clean tasty spicy friendly quick" --order "Chole Bhature" "Paneer Momos" "Sweet Lassi"
```

### 3. Real CSV Analyzer (`analyze.py`)
```powershell
python analyze.py
```

## Real Data Format (`data.csv`)
Columns:
`date,slot,day_type,price_inr,wait_mins,footfall_passed,dosas_sold,weather,notes`

> Note: `ml_pipeline.py --demo` and the initial browser state use clearly labeled **SIMULATED SANDBOX** data only. Collect **20+ real rows** into `data.csv` before submitting.

## Output
[TODO: paste real output from `python analyze.py`]

## Demo Video
[TODO: link to 3-minute screen recording]

## Limitations
- Small real datasets (20–30 rows) can overfit.
- BoW only matches known words in the fixed vocabulary (no sarcasm or negations like `"not clean"`).
