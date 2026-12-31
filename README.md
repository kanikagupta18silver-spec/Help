# New Chacha Dhaba — Customer Flow, ML & NLP Studio

A lightweight, offline-first customer-conversion, charge, and profit diagnostic prototype built for a local pure-vegetarian Indian dhaba. Combines a 30-item veg menu with Bag-of-Words NLP and four classical machine learning models to explore why walk-ins convert or leave without ordering.

## Live Demo & Video
- **Interactive Studio (Streamlit):** [https://hnrtuewmktt8byuyqbcxx7.streamlit.app/](https://hnrtuewmktt8byuyqbcxx7.streamlit.app/)
- **3-Minute Demo Video:** [Watch Demo Video on Google Drive](https://drive.google.com/file/d/1RThDBeH86ZLdD4kCdSY_Itvjg-HuAxK7/view?usp=sharing) *(local copy: `2027-01-01 01-15-44.mp4`)*

## Place, Person & Date
- **Dhaba:** New Chacha Dhaba (Local Pure-Veg Indian Dhaba)
- **Location:** 26/2, Near Geeta Bhawan, Shahdara, Delhi – 110032
- **Owner Interviewed:** Krishna (Owner)
- **Field Visit Date:** 30 December 2026 (1:34 PM – 2:00 PM, 26 min)

## Problem & Who Benefits
- **Real Problem:** During busy periods, some customers wait or leave New Chacha Dhaba without ordering. The existing paper register only logs completed orders—not passersby, walk-aways, wait times, or shop-area cleanliness/comfort factors.
- **Who Benefits:** **Krishna** (owner) and staff, by getting simple visibility into peak/slow periods, wait times, and order conversion without expensive restaurant software.

## Why Existing Solutions Do Not Fit
1. **Petpooja POS:** Base plan starts around ₹12,000 + taxes (with higher-tier ops/CRM add-ons and hardware costs). Overkill for a single-counter local dhaba mainly trying to understand walk-aways and wait times.
2. **Paper Register / Basic Spreadsheet:** Free and familiar, but records completed bills only—does not track passersby, missed orders, waiting times, or customer opinion keywords together.

See [research.md](research.md) and [fieldwork.md](fieldwork.md) for full details and sources.

## Fieldwork Photos
| Front View (30 Dec 2026, 1:34 PM) | Inside View / Menu Board (30 Dec 2026, 1:34 PM) |
| :---: | :---: |
| ![Dhaba Front View](Dhaba%20front%20view%20%202026-12-30%20at%201.34%20PM.jpeg) | ![Dhaba Inside View](Inside%20view%20%202026-12-30%20at%201.34%20PM.jpeg) |

## What the Tool Does
- **30-Item Pure Veg Menu:** `Snacks`, `Chinese`, `South Indian`, `North Indian`, `Rotis`, and `Drinks` with price and estimated profit margin.
- **Feature Vector Inputs:** Temperature (°C), wait time (min), cleanliness (1–5), luxury/seating (1–5), staff behavior (1–5), and customer opinion text.
- **Bag-of-Words NLP:** Extracts positive and negative sentiment tokens from customer opinion text.
- **4 Algorithms Compared:** Logistic Regression, Naive Bayes (BoW), weighted k-NN (`k=7`), and Ridge Regression (spend & profit).
- **Bad-Row Validation (`analyze.py`):** Skips and reports missing/non-numeric or impossible rows (e.g., `dosas_sold > footfall_passed`) with line numbers.

## Tech Stack
- **Languages:** Python 3, HTML/CSS/JavaScript
- **Libraries:** `streamlit` (web wrapper), `matplotlib` (PDF report charts); `analyze.py` and `ml_pipeline.py` use Python standard library only.
- **Hosting:** Streamlit Community Cloud

## Folder Structure
```text
help/
├── index.html                                     # Offline interactive web studio
├── app.py                                         # Full-screen Streamlit wrapper for index.html
├── ml_pipeline.py                                 # Pure-Python BoW NLP + 4 ML models (CLI)
├── analyze.py                                     # Slot-level CSV analyzer + Ridge regression
├── generate_final_pdf.py                          # Generates 6-page visual PDF report
├── New_Chacha_Dhaba_Final_Report.pdf              # Final report, visuals, Q&A & demo script
├── data.csv                                       # Current CSV (140 SIMULATED_SANDBOX rows)
├── requirements.txt                               # Streamlit dependency
├── .streamlit/config.toml                         # Dark emerald Streamlit theme
├── research.md                                    # Problem, alternatives & sources
├── fieldwork.md                                   # Visit notes, quotes & collection note
├── reflection.md                                  # Written reflection
├── Dhaba front view  2026-12-30 at 1.34 PM.jpeg   # Fieldwork photo 1 (front view)
├── Inside view  2026-12-30 at 1.34 PM.jpeg        # Fieldwork photo 2 (menu board / inside)
├── 2027-01-01 01-15-44.mp4                        # Screen-recorded demo video
└── ai-chats/                                      # Exported AI chat PDFs
    ├── NLP Model Guidance.pdf
    └── Reliable Dhaba ML Model.pdf
```

## Installation & Setup
```powershell
git clone https://github.com/kanikagupta18silver-spec/Help.git
cd Help
pip install -r requirements.txt
pip install matplotlib   # only needed to regenerate the PDF report
```

## How to Run
```powershell
# 1. Offline interactive studio (Windows PowerShell)
start index.html

# 2. Streamlit web app (local)
streamlit run app.py

# 3. CLI ML & BoW NLP prototype (simulated sandbox mode)
python ml_pipeline.py --list-menu
python ml_pipeline.py --demo --order "Chole Bhature" "Paneer Momos" "Sweet Lassi"

# 4. Regenerate the final visual PDF report
python generate_final_pdf.py

# 5. Slot-level CSV analyzer (requires schema: date,slot,day_type,price_inr,wait_mins,footfall_passed,dosas_sold,weather)
python analyze.py path\to\slot_data.csv
```

## Sample Prototype Output (`ml_pipeline.py --demo`)
> *Generated using in-memory simulated sandbox data for prototype demonstration—not real dhaba sales.*

```text
Input: temp=29.0C, clean=4.2, luxury=3.5, behavior=4.3, wait=6.0m
BoW tokens matched: ['clean', 'tasty', 'spicy', 'friendly', 'quick']

Buy Probability:
  Logistic Regression : 91.0%
  Naive Bayes (BoW)   : 96.7%
  k-NN (k=7)          : 85.7%
  Ensemble Verdict    : LIKELY TO BUY (91.1%)

Expected Charge / Profit:
  Ridge Predicted Spend  : INR 160.9 | Profit: INR 94.1
  k-NN Avg Spend         : INR 183.3 | Profit: INR 107.7
  Selected Menu Basket   : INR 270.0 | Profit: INR 156.0 (Chole Bhature, Paneer Momos, Sweet Lassi)
```
*(Add a screenshot of the live app or terminal run here if desired.)*

## Limitations & What It Gets Wrong
- **Simulated Data in `data.csv`:** Current `data.csv` contains 140 rows labeled `SIMULATED_SANDBOX_NOT_REAL_FIELDWORK`, not verified live register entries. Do **not** use predictions for real pricing, staffing, or inventory decisions until replaced with genuine shop logs.
- **Schema Mismatch:** `analyze.py` expects slot-level columns (`date,slot,day_type,price_inr,wait_mins,footfall_passed,dosas_sold,weather`), which differs from the current `data.csv` sandbox columns.
- **No Negation / Sarcasm in BoW:** Phrases like `"not clean"` still match `"clean"` as positive; Hinglish terms are not yet in the vocabulary.
- **Small Samples & Linearity:** Small datasets (20–30 rows) can overfit, and linear Ridge regression cannot capture curved price or temperature effects.
- **Duplicate Rows:** `analyze.py` does not currently deduplicate repeated CSV rows.
- **Unmeasured Factors:** Taste consistency, nearby competitors, and festival/special-day surges are not captured.
