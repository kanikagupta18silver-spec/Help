"""Generates the complete 6-page visual PDF: New_Chacha_Dhaba_Final_Report.pdf.

Includes:
- Page 1: Executive Summary & Research Conclusions (New Chacha Dhaba)
- Page 2: 30-Item Pure Veg Menu Economics
- Page 3: ML Prototype Results + Actual Current data.csv Distribution (transparently labeled!)
- Page 4: What Is Wrong, Improvements, Shopkeeper Advice & Next Steps
- Page 5: 10-Minute Live Call & Interview Playbook (exact Q&A, bad row, live edit, AI bugs, 10x data)
- Page 6: 3-Minute Screen Recording Demo Script & Commands
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

import ml_pipeline as mp

OUT_PDF = Path("New_Chacha_Dhaba_Final_Report.pdf")
DATA_CSV = Path("data.csv")

BG = "#F8FAF9"
DARK = "#0F1E17"
GREEN = "#10B981"
GREEN_DARK = "#047857"
AMBER = "#F59E0B"
RED = "#EF4444"
BLUE = "#0EA5E9"
MUTED = "#4B5563"
CARD = "#FFFFFF"


def load_csv_rows():
    if not DATA_CSV.exists():
        return [], []
    with DATA_CSV.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
        return (list(rows[0].keys()) if rows else []), rows


def add_header(fig, title, subtitle, page_num, total_pages=6):
    fig.patch.set_facecolor(BG)
    fig.add_artist(plt.Rectangle((0, 0.905), 1, 0.095, transform=fig.transFigure, facecolor=DARK, edgecolor="none"))
    fig.add_artist(plt.Rectangle((0, 0.900), 1, 0.005, transform=fig.transFigure, facecolor=GREEN, edgecolor="none"))
    fig.text(0.05, 0.957, title, color="white", fontsize=15.5, fontweight="bold", va="center")
    fig.text(0.05, 0.925, subtitle, color="#A7F3D0", fontsize=9.0, va="center")
    fig.text(0.95, 0.942, f"Page {page_num} / {total_pages}", color="#D1FAE5", fontsize=9, ha="right", va="center")
    fig.text(0.05, 0.018, "New Chacha Dhaba (Shahdara, Delhi)  |  Final Diagnostic, Interview & Demo Report  |  Live: hnrtuewmktt8byuyqbcxx7.streamlit.app",
             color="#6B7280", fontsize=7.2)


def add_card(ax, title, lines, title_color=DARK, bg=CARD, border="#D1D5DB", fontsize=8.0):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box = FancyBboxPatch((0.012, 0.025), 0.976, 0.95, boxstyle="round,pad=0.0,rounding_size=0.025",
                         facecolor=bg, edgecolor=border, linewidth=1.25)
    ax.add_patch(box)
    ax.text(0.032, 0.90, title, fontsize=9.8, fontweight="bold", color=title_color, va="top")
    avail = 0.72
    step = avail / max(1, len(lines))
    y = 0.76
    for ln in lines:
        ax.text(0.032, y, ln, fontsize=fontsize, color="#1F2937", va="top")
        y -= step


def compute_sandbox_metrics():
    data = mp.generate_sandbox_data()
    X = [mp.build_features(r) for r in data]
    y = [r["bought"] for r in data]
    spends = [r["spend"] for r in data]
    profits = [r["profit"] for r in data]
    Xs, means, stds = mp.standardize(X)
    log_w, log_b = mp.fit_logistic(Xs, y)
    nb_model = mp.fit_naive_bayes(data)
    ridge_sp, sp_mean = mp.fit_ridge(Xs, spends)
    ridge_pr, pr_mean = mp.fit_ridge(Xs, profits)

    def eval_case(temp, clean, lux, beh, wait, op):
        rec = {"temp_c": temp, "cleanliness": clean, "luxury": lux, "behavior": beh, "wait_mins": wait, "opinion": op}
        xr = mp.build_features(rec)
        xs = [(xr[j] - means[j]) / stds[j] for j in range(len(xr))]
        p_log = mp.sigmoid(sum(w * xi for w, xi in zip(log_w, xs)) + log_b)
        p_nb = mp.predict_naive_bayes(nb_model, rec)
        p_knn, _, _ = mp.predict_knn(Xs, y, spends, profits, xs)
        sp_r = max(0.0, sp_mean + sum(w * xi for w, xi in zip(ridge_sp, xs)))
        pr_r = max(0.0, pr_mean + sum(w * xi for w, xi in zip(ridge_pr, xs)))
        return p_log, p_nb, p_knn, (p_log + p_nb + p_knn) / 3.0, sp_r, pr_r

    good = eval_case(29.0, 4.2, 3.5, 4.3, 6.0, "clean tasty spicy friendly quick")
    bad = eval_case(39.0, 1.5, 1.4, 1.8, 18.0, "dirty slow rude crowded expensive cold oily bad")
    core_names = ["Temp (°C)", "Cleanliness", "Luxury", "Behavior", "Wait (min)"]
    core_w = [ridge_pr[i] for i in range(5)]
    return good, bad, core_names, core_w


def main():
    csv_cols, csv_rows = load_csv_rows()
    is_sim_csv = any("SIMULATED" in str(r.get("data_type", "")).upper() for r in csv_rows)
    good, bad, core_names, core_w = compute_sandbox_metrics()

    # Menu stats
    cat_profits, cat_margins = defaultdict(list), defaultdict(list)
    for _, info in mp.MENU.items():
        prof = info["price"] - info["cost"]
        cat_profits[info["cat"]].append(prof)
        cat_margins[info["cat"]].append(100.0 * prof / info["price"])
    cats = list(cat_profits.keys())
    avg_prof = [sum(cat_profits[c]) / len(cat_profits[c]) for c in cats]
    avg_margin = [sum(cat_margins[c]) / len(cat_margins[c]) for c in cats]

    with PdfPages(OUT_PDF) as pdf:
        # ---------- PAGE 1: Executive Summary & Research ----------
        fig = plt.figure(figsize=(8.27, 11.69))
        add_header(fig, "New Chacha Dhaba — Final Project Report",
                   "Research Conclusions, Data Status, ML Prototype, Interview Guide & 3-Min Demo Plan", 1)

        kpis = [
            ("data.csv Rows", f"{len(csv_rows)} (Sim)" if is_sim_csv else f"{len(csv_rows)}", AMBER if is_sim_csv else GREEN_DARK),
            ("Pure Veg Dishes", f"{len(mp.MENU)}", GREEN_DARK),
            ("ML Algorithms", "4 (Ensemble)", BLUE),
            ("Field Visit", "26 min (Real)", GREEN_DARK),
        ]
        for i, (lbl, val, col) in enumerate(kpis):
            ax = fig.add_axes([0.05 + i * 0.23, 0.785, 0.21, 0.085])
            ax.axis("off")
            ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.0,rounding_size=0.08",
                                        facecolor=CARD, edgecolor=col, linewidth=1.6))
            ax.text(0.5, 0.63, val, fontsize=13.5, fontweight="bold", color=col, ha="center", va="center")
            ax.text(0.5, 0.24, lbl, fontsize=7.8, color=MUTED, ha="center", va="center")

        ax1 = fig.add_axes([0.05, 0.565, 0.90, 0.195])
        add_card(ax1, "1. Field Visit & Research Conclusions", [
            "• Place & Person: New Chacha Dhaba, Shahdara, Delhi — Owner: Krishna (visited 30 Dec 2026, 1:34–2:00 PM).",
            "• Core Problem: Register logs orders only — passersby, walk-aways, wait times & untidiness aren't tracked.",
            "• Existing Solution A — Petpooja POS: ~INR 12,000 + taxes base (+ ops/CRM add-ons & hardware). Too complex.",
            "• Existing Solution B — Paper Register: free, but cannot link footfall, wait times, or lost orders together.",
            "• Our Prototype: Offline index.html + Streamlit live app + Python CLI (analyze.py & ml_pipeline.py).",
        ], border=GREEN, fontsize=7.9)

        ax_cost = fig.add_axes([0.24, 0.295, 0.69, 0.22])
        ax_cost.set_facecolor(CARD)
        sols = ["Our Prototype\n(Python + Web)", "Paper Register\n(No Walk-away Data)", "Petpooja Base\n(Software Only)", "Petpooja Base +\nHardware Setup"]
        costs = [0, 0, 14160, 36660]
        bars = ax_cost.barh(sols, costs, color=[GREEN, "#94A3B8", AMBER, RED], height=0.58)
        ax_cost.set_title("First-Year Software / Setup Cost Comparison (INR, incl. 18% GST)", fontsize=9.8, fontweight="bold", pad=10, color=DARK)
        ax_cost.set_xlabel("Approximate INR (Year 1)", fontsize=8.5, color=MUTED)
        ax_cost.grid(axis="x", linestyle="--", alpha=0.4)
        for bar, c in zip(bars, costs):
            ax_cost.text(c + 600, bar.get_y() + bar.get_height() / 2, "INR 0" if c == 0 else f"~INR {c:,}",
                         va="center", fontsize=8.0, fontweight="bold", color=DARK)
        ax_cost.set_xlim(0, 46000)

        ax_note = fig.add_axes([0.05, 0.08, 0.90, 0.165])
        add_card(ax_note, "HONEST DATA ORIGIN NOTE (IMPORTANT FOR LIVE CALL)", [
            "• REAL fieldwork evidence: 2 timestamped photos (1:34 PM, 30 Dec 2026), owner interview (Krishna), reflection.md.",
            f"• Current data.csv status: {len(csv_rows)} rows labeled SIMULATED_SANDBOX_NOT_REAL_FIELDWORK.",
            "• Say this honestly on the call: synthetic data is for prototype demo only — real register counts must replace it",
            "  before the owner trusts any revenue/profit prediction for real business decisions.",
        ], title_color="#B45309", bg="#FFFBEB", border=AMBER, fontsize=7.9)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------- PAGE 2: Pure Veg Menu Economics ----------
        fig = plt.figure(figsize=(8.27, 11.69))
        add_header(fig, "Pure Veg Dhaba — 30-Item Menu Economics",
                   "Estimated Profit & Margin Breakdown Across All 6 Vegetarian Categories", 2)

        ax_p = fig.add_axes([0.08, 0.56, 0.39, 0.28])
        ax_p.set_facecolor(CARD)
        bp = ax_p.bar(cats, avg_prof, color=GREEN, width=0.62)
        ax_p.set_title("Avg Profit per Dish (INR)", fontsize=9.8, fontweight="bold", color=DARK, pad=8)
        ax_p.tick_params(axis="x", rotation=28, labelsize=8)
        ax_p.grid(axis="y", linestyle="--", alpha=0.35)
        for b, v in zip(bp, avg_prof):
            ax_p.text(b.get_x() + b.get_width() / 2, v + 1.8, f"₹{v:.0f}", ha="center", fontsize=7.5, fontweight="bold")
        ax_p.set_ylim(0, max(avg_prof) * 1.2)

        ax_m = fig.add_axes([0.55, 0.56, 0.39, 0.28])
        ax_m.set_facecolor(CARD)
        bm = ax_m.bar(cats, avg_margin, color=AMBER, width=0.62)
        ax_m.set_title("Avg Profit Margin (%)", fontsize=9.8, fontweight="bold", color=DARK, pad=8)
        ax_m.tick_params(axis="x", rotation=28, labelsize=8)
        ax_m.grid(axis="y", linestyle="--", alpha=0.35)
        for b, v in zip(bm, avg_margin):
            ax_m.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", fontsize=7.5, fontweight="bold")
        ax_m.set_ylim(0, 80)

        top_dishes = sorted(mp.MENU.items(), key=lambda kv: kv[1]["price"] - kv[1]["cost"], reverse=True)[:10]
        ax_top = fig.add_axes([0.23, 0.20, 0.70, 0.28])
        ax_top.set_facecolor(CARD)
        bt = ax_top.barh([k for k, _ in top_dishes][::-1], [v["price"] - v["cost"] for _, v in top_dishes][::-1],
                         color=GREEN_DARK, height=0.65)
        ax_top.set_title("Top 10 Highest-Profit Pure Veg Dishes (Prototype Menu, INR/Plate)", fontsize=9.8, fontweight="bold", color=DARK, pad=8)
        ax_top.grid(axis="x", linestyle="--", alpha=0.35)
        for b, v in zip(bt, [v["price"] - v["cost"] for _, v in top_dishes][::-1]):
            ax_top.text(v + 1.5, b.get_y() + b.get_height() / 2, f"INR {v}", va="center", fontsize=8, fontweight="bold")
        ax_top.set_xlim(0, 118)

        ax_mn = fig.add_axes([0.05, 0.06, 0.90, 0.11])
        add_card(ax_mn, "Menu Strategy Insight", [
            "• Highest INR profit dishes: Paneer Tikka (INR 98), Shahi/Kadai Paneer (INR 94), Chilli Paneer & Dal Makhani (INR 88).",
            "• Best combo add-ons (64–67% margin): Rotis/Naans + Masala Chai / Filter Coffee — raise bill size with low food cost.",
        ], border=GREEN, fontsize=8.1)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------- PAGE 3: ML Results + Current data.csv Distribution ----------
        fig = plt.figure(figsize=(8.27, 11.69))
        add_header(fig, "ML Results & Current data.csv Entries",
                   "All Charts Clearly Labeled SIMULATED SANDBOX (140 Rows from Current data.csv)", 3)

        ax_ml = fig.add_axes([0.07, 0.58, 0.43, 0.27])
        ax_ml.set_facecolor(CARD)
        labels = ["Logistic\nReg", "Naive Bayes\n(BoW)", "k-NN\n(k=7)", "Ensemble\nMean"]
        x = range(len(labels))
        ax_ml.bar([i - 0.18 for i in x], [good[i] * 100 for i in range(4)], width=0.34, color=GREEN, label="Good Visit (29°C, 6m)")
        ax_ml.bar([i + 0.18 for i in x], [bad[i] * 100 for i in range(4)], width=0.34, color=RED, label="Walk-out (39°C, 18m)")
        ax_ml.set_xticks(list(x))
        ax_ml.set_xticklabels(labels, fontsize=7.8)
        ax_ml.set_ylim(0, 118)
        ax_ml.axhline(50, color=MUTED, linestyle="--", linewidth=0.9)
        ax_ml.set_title("Buy Probability (%) [SIMULATED]", fontsize=9.3, fontweight="bold", color=DARK)
        ax_ml.legend(fontsize=7.0, loc="upper right")
        ax_ml.grid(axis="y", linestyle="--", alpha=0.3)

        ax_w = fig.add_axes([0.60, 0.58, 0.35, 0.27])
        ax_w.set_facecolor(CARD)
        ax_w.barh(core_names, core_w, color=[GREEN if v >= 0 else RED for v in core_w], height=0.58)
        ax_w.axvline(0, color=DARK, linewidth=0.8)
        ax_w.set_title("Ridge Profit Weights [SIMULATED]", fontsize=9.3, fontweight="bold", color=DARK)
        ax_w.tick_params(axis="y", labelsize=8)
        ax_w.grid(axis="x", linestyle="--", alpha=0.3)

        # Buy/No-buy pie + Spend histogram from actual data.csv
        bought_cnt = sum(1 for r in csv_rows if str(r.get("bought", "0")) == "1")
        no_buy_cnt = max(0, len(csv_rows) - bought_cnt)
        spends_pos = [float(r["spend"]) for r in csv_rows if float(r.get("spend", 0) or 0) > 0]

        ax_pie = fig.add_axes([0.07, 0.31, 0.30, 0.20])
        if csv_rows:
            ax_pie.pie([bought_cnt, no_buy_cnt], labels=[f"Bought ({bought_cnt})", f"Walk-out ({no_buy_cnt})"],
                       colors=[GREEN, RED], autopct="%1.0f%%", textprops={"fontsize": 7.8})
        ax_pie.set_title("data.csv Split [SIMULATED]", fontsize=9.0, fontweight="bold", color=DARK)

        ax_hist = fig.add_axes([0.45, 0.32, 0.50, 0.19])
        ax_hist.set_facecolor(CARD)
        if spends_pos:
            ax_hist.hist(spends_pos, bins=10, color=BLUE, edgecolor="white")
        ax_hist.set_title("Order Spend Distribution (INR, Bought Rows Only) [SIMULATED]", fontsize=8.8, fontweight="bold", color=DARK)
        ax_hist.set_xlabel("Spend (INR)", fontsize=8)
        ax_hist.set_ylabel("Count", fontsize=8)
        ax_hist.grid(axis="y", linestyle="--", alpha=0.3)

        # Sample rows table from data.csv
        ax_tbl = fig.add_axes([0.05, 0.06, 0.90, 0.21])
        ax_tbl.axis("off")
        ax_tbl.text(0.0, 0.97, f"Sample of Current data.csv (First 6 of {len(csv_rows)} rows — SIMULATED_SANDBOX_NOT_REAL_FIELDWORK)",
                    fontsize=8.6, fontweight="bold", color="#B45309", va="top")
        disp_cols = ["temp_c", "cleanliness", "luxury", "behavior", "wait_mins", "opinion", "bought", "spend", "profit"]
        col_widths = [0.085, 0.10, 0.08, 0.09, 0.095, 0.27, 0.08, 0.10, 0.10]
        sample_data = [[r.get(c, "")[:24] for c in disp_cols] for r in csv_rows[:6]] or [[""] * len(disp_cols)]
        tbl = ax_tbl.table(cellText=sample_data, colLabels=disp_cols, colWidths=col_widths, loc="center", bbox=[0.0, 0.04, 1.0, 0.80])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(6.6)
        for (r, _), cell in tbl.get_celld().items():
            cell.set_facecolor(DARK if r == 0 else ("#FFFBEB" if is_sim_csv else CARD))
            if r == 0:
                cell.set_text_props(color="white", fontweight="bold")
            cell.set_edgecolor("#D1D5DB")
        pdf.savefig(fig)
        plt.close(fig)

        # ---------- PAGE 4: Gaps, Improvements, Shopkeeper Tips, Next Steps ----------
        fig = plt.figure(figsize=(8.27, 11.69))
        add_header(fig, "Diagnostics, Improvements & Shopkeeper Advice",
                   "What Is Wrong, What Must Improve, Krishna's Action Tips & What We Can Work On", 4)

        a1 = fig.add_axes([0.05, 0.67, 0.90, 0.195])
        add_card(a1, "1. What Is Wrong / Current Gaps", [
            "• data.csv holds 140 SIMULATED rows, not real register entries — columns also don't match analyze.py.",
            "• BoW NLP misses negation ('not clean' counts as 'clean') and Hinglish terms ('ganda', 'mehenga').",
            "• Exact average wait time & daily walk-away counts weren't logged in Krishna's register.",
            "• Duplicate-row handling isn't implemented yet in analyze.py.",
            "• README.md had a broken link after Pure_Veg_Dhaba_Report.pdf was removed.",
        ], title_color="#991B1B", bg="#FEF2F2", border=RED, fontsize=7.9)

        a2 = fig.add_axes([0.05, 0.45, 0.90, 0.195])
        add_card(a2, "2. What Can & Should Be Improved", [
            "• Replace simulated data.csv with 20+ genuine New Chacha Dhaba slot/order rows & verify manually.",
            "• Align schema between analyze.py and ml_pipeline.py; drop 'dosas_sold' name for 'orders_sold'.",
            "• Upgrade BoW to negation-aware bigrams / TF-IDF + local Hinglish vocabulary.",
            "• Add Leave-One-Out cross-validation (MAE) and duplicate-row warning in analyze.py.",
            "• Add side-by-side What-If Analysis (e.g., Wait 15m -> 7m = estimated +% conversion & +INR profit).",
        ], title_color="#1E40AF", bg="#EFF6FF", border=BLUE, fontsize=7.9)

        a3 = fig.add_axes([0.05, 0.23, 0.90, 0.195])
        add_card(a3, "3. What to Tell Krishna (Shopkeeper) to Improve Right Away", [
            "• Tidy the active front area (from fieldwork observation): cleaner counter/tables reduce walk-outs.",
            "• Track just 3 numbers per slot for 7 days: passersby, orders placed, and approximate wait minutes.",
            "• Cut peak wait times (<8 min): pre-prep dough, momo stuffing, paneer marinades & gravy bases.",
            "• Push high-margin combos: Chole Bhature + Sweet Lassi, or Paneer Momos + Masala Chai.",
            "• Put clear pricing & 1 fast-moving combo on the visible board to catch passersby quickly.",
        ], title_color=GREEN_DARK, bg="#ECFDF5", border=GREEN, fontsize=7.9)

        a4 = fig.add_axes([0.05, 0.06, 0.90, 0.145])
        add_card(a4, "4. What We Can Work On For Sure (Next Milestones)", [
            "• 7-day real register + footpath log at New Chacha Dhaba (20–50 real rows, zero simulated values).",
            "• True What-If simulator + Hinglish sentiment upgrade + automated bad/duplicate-row tests.",
            "• Simple phone-friendly Google Sheet / offline tracker the owner can actually use daily.",
        ], title_color="#92400E", bg="#FFFBEB", border=AMBER, fontsize=7.9)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------- PAGE 5: 10-Min Live Call & Interview Playbook ----------
        fig = plt.figure(figsize=(8.27, 11.69))
        add_header(fig, "Live Call & Interview Playbook (Exact Q&A)",
                   "Prepare for Every Question, Live Code Edit, Bad-Row Test & AI-Bug Discussion", 5)

        q1 = fig.add_axes([0.05, 0.65, 0.90, 0.215])
        add_card(q1, "A. Problem, Origin & What Changed the Plan", [
            "• Why this problem? Visited New Chacha Dhaba (30 Dec 2026, 1:34–2:00 PM) and saw walk-ins leaving without ordering.",
            "• What owner said that changed plan: Krishna's register already tracks orders; the real gap is untracked footfall,",
            "  wait times, walk-aways, and cleanliness — so we pivoted from 'order tracking' to 'conversion + wait diagnostics'.",
            "• Open a row & say its source: Show your 2 real photos + menu board. Be 100% honest that current data.csv holds",
            "  SIMULATED_SANDBOX_NOT_REAL_FIELDWORK rows for demo only, not live register rows.",
        ], border=GREEN, fontsize=7.8)

        q2 = fig.add_axes([0.05, 0.41, 0.90, 0.215])
        add_card(q2, "B. Live Coding Demos (Do These Smoothly on the Call)", [
            "• Feed a bad row: Add a line with 'abc' price, negative wait, or sold > footfall -> run 'python analyze.py'.",
            "  Result: analyze.py skips it and prints 'Line X: could not convert string to float' / 'exceeds footfall_passed'.",
            "• Change a threshold live: Open analyze.py lines 17–20. Change LONG_WAIT_THRESHOLD_MINS = 8.0 -> 4.0",
            "  (or LOW_CONVERSION_THRESHOLD = 0.08 -> 0.20) and re-run to show instant new diagnosis flags.",
            "• Missing values? Blank numeric rows are skipped + reported; blank slot/day_type/weather default to 'unknown'.",
        ], border=BLUE, fontsize=7.8)

        q3 = fig.add_axes([0.05, 0.19, 0.90, 0.195])
        add_card(q3, "C. How Algorithms Work, 10x Data & Real AI Mistakes Caught", [
            "• How it works: 5 numeric sliders + 32-word BoW vector -> Logistic Reg + Naive Bayes + weighted k-NN (buy prob)",
            "  and Ridge Regression (spend & profit, regularized with lambda=60 to prevent overfitting).",
            "• If 10x data (1,400+ rows): Add train/test split, TF-IDF bigrams, time-of-day/seasonality, Random Forest/XGBoost.",
            "• Real AI bugs caught & fixed: (1) UTF-8 BOM '\\ufeffdate' header bug; (2) sparse BoW dominating k-NN distance;",
            "  (3) Ridge lambda=6 overfitting walk-out spend > good visit; (4) Streamlit text_area callback + iframe warning.",
        ], border=AMBER, fontsize=7.7)

        q4 = fig.add_axes([0.05, 0.055, 0.90, 0.11])
        add_card(q4, "D. Biggest Limitation & What Tool Must NOT Be Trusted For", [
            "• Biggest limit: Uses synthetic demo data today + BoW ignores negation ('not clean') & unmeasured taste/competitors.",
            "• Do NOT trust it for: pricing, staffing cuts, inventory orders, or profit forecasts until 30+ real rows are logged.",
        ], title_color="#991B1B", bg="#FEF2F2", border=RED, fontsize=7.5)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------- PAGE 6: 3-Minute Screen Recording Demo Script ----------
        fig = plt.figure(figsize=(8.27, 11.69))
        add_header(fig, "3-Minute Screen Recording Demo Script",
                   "Exact Structure, Timestamps & Commands to Record with Win + G or OBS", 6)

        script_blocks = [
            ("0:00 – 0:30  |  1. Problem & Field Visit", [
                "• Show README.md + 2 real photos of New Chacha Dhaba (front view & menu board).",
                "• Say: 'I visited New Chacha Dhaba (owner Krishna) for 26 min. Register tracks orders, not wait times",
                "  or walk-aways. Untidiness and long waits hurt conversion. Full POS like Petpooja costs ~INR 12k+.'",
            ], GREEN),
            ("0:30 – 1:00  |  2. Approach & Launch the Tool", [
                "• Open terminal: 'python ml_pipeline.py --demo' and open live Streamlit link in browser",
                "  (https://hnrtuewmktt8byuyqbcxx7.streamlit.app/).",
                "• Say: 'We built a zero-install studio combining a 30-item pure-veg menu, 32-word BoW NLP, and 4 ML models.'",
            ], BLUE),
            ("1:00 – 1:40  |  3. Input Data (Honest CSV Demo)", [
                "• Open data.csv in VS Code / Notepad for 5 seconds.",
                "• Point out clearly: 'Right now data.csv holds SIMULATED_SANDBOX rows to test the pipeline; next step is",
                "  replacing it with real register + footpath counts. Here is how analyze.py handles a bad row gracefully.'",
            ], AMBER),
            ("1:40 – 2:25  |  4. Actual Output & One Useful Feature", [
                "• Click 'Family Dinner' preset -> show ~91% LIKELY TO BUY, Charge/Profit KPIs & 4-model bar chart.",
                "• Click 'Walk-out Risk' preset -> show ~18% LIKELY TO WALK OUT + BoW negative tokens highlighted.",
                "• Highlight the 1 most useful feature: instant multi-model + BoW visual feedback showing WHY a visit fails.",
            ], GREEN_DARK),
            ("2:25 – 3:00  |  5. Limitation & Close", [
                "• Show one real limitation live: type 'not clean' -> point out BoW mistakenly flags 'clean' as positive!",
                "• Say: 'Small/synthetic data can overfit and BoW misses negation — don't use for real pricing until real logs.'",
                "• Upload video (YouTube unlisted / Google Drive), paste link into README.md, commit & push.",
            ], RED),
        ]

        y_top = 0.865
        for title, lines, col in script_blocks:
            ax = fig.add_axes([0.05, y_top - 0.142, 0.90, 0.132])
            add_card(ax, title, lines, title_color=col if col != AMBER else "#B45309", border=col, fontsize=7.9)
            y_top -= 0.155

        ax_cmd = fig.add_axes([0.05, 0.05, 0.90, 0.068])
        ax_cmd.axis("off")
        ax_cmd.add_patch(FancyBboxPatch((0.01, 0.05), 0.98, 0.90, boxstyle="round,pad=0.0,rounding_size=0.05",
                                        facecolor=DARK, edgecolor=GREEN, linewidth=1.2))
        ax_cmd.text(0.5, 0.50,
                    "Quick Record: Press Win + G (Xbox Game Bar) -> Capture -> Start Recording  |  Cmd: python ml_pipeline.py --demo",
                    color="#A7F3D0", fontsize=8.0, fontweight="bold", ha="center", va="center")

        pdf.savefig(fig)
        plt.close(fig)

    print(f"Created {OUT_PDF.resolve()} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
