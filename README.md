# Pure Veg Indian Dhaba — ML & NLP Studio

An interactive customer-conversion, charge, and profit diagnostic prototype for a 100% pure-vegetarian Indian dhaba. Combines a 30-item vegetarian menu with Bag-of-Words NLP and four classical machine learning models to estimate whether an entering customer will order, expected spend, and profit.

## Live Demo
- **Interactive Studio:** [https://kanikagupta18silver-spec.github.io/Help/](https://kanikagupta18silver-spec.github.io/Help/)
- **Streamlit App:** `app.py` (embeds the full-screen interactive studio)

## Features
- **30-Item Pure Veg Menu:** Organized across `Snacks`, `Chinese`, `South Indian`, `North Indian`, `Rotis`, and `Drinks` with per-item price and profit margin.
- **Feature Vector Inputs:** Temperature (°C), wait time (min), cleanliness (1–5), luxury & seating (1–5), staff behavior (1–5), and free-text customer opinion.
- **Bag-of-Words NLP:** Tokenizes customer opinion text into positive/negative sentiment features.
- **4 Algorithms Compared:** Logistic Regression, Naive Bayes (BoW), weighted k-NN (`k=7`), and Ridge Regression (spend & profit).
- **Visual Diagnostic Report:** [Pure_Veg_Dhaba_Report.pdf](Pure_Veg_Dhaba_Report.pdf) summarizes research comparisons, menu economics, model behavior, and operational recommendations.

## Files
| File | Purpose |
| --- | --- |
| `index.html` | Self-contained interactive web studio (works offline, no server required) |
| `app.py` | Full-screen Streamlit wrapper for `index.html` |
| `ml_pipeline.py` | Pure-Python CLI implementation of the BoW NLP and ML pipeline |
| `analyze.py` | Pure-Python CSV analyzer with bad-row validation and Ridge regression |
| `generate_report.py` | Generates `Pure_Veg_Dhaba_Report.pdf` using `matplotlib` |
| `data.csv` | Observation schema (`date,slot,day_type,price_inr,wait_mins,footfall_passed,dosas_sold,weather,notes`) |
| `research.md` | Problem statement and existing-solution comparison |

## Usage
```powershell
# Interactive web app
open index.html
streamlit run app.py

# CLI prototype (simulated sandbox mode)
python ml_pipeline.py --list-menu
python ml_pipeline.py --demo --order "Chole Bhature" "Paneer Momos" "Sweet Lassi"

# Analyze observations in data.csv / regenerate PDF
python analyze.py
python generate_report.py
```

## Notes & Limitations
- The interactive studio and `ml_pipeline.py --demo` train on clearly labeled **in-memory simulated sandbox data** (140 synthetic records) for demonstration; `data.csv` holds the observation header schema for real shop logs.
- Bag-of-Words matches a fixed vocabulary and does not handle negations (e.g., `"not clean"`) or sarcasm.
- Small real-world samples (20–30 rows) can overfit; linear Ridge regression cannot capture curved price or temperature effects.
