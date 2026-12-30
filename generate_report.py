"""Generates a polished, visual multi-page PDF report: Pure_Veg_Dhaba_Report.pdf.

Pulls menu/models directly from ml_pipeline.py and reads real rows from data.csv.
Simulated sandbox charts are clearly labeled as SIMULATED SANDBOX — NOT REAL FIELDWORK.
"""

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

import ml_pipeline as mp

OUT_PDF = Path("Pure_Veg_Dhaba_Report.pdf")
DATA_CSV = Path("data.csv")

# Theme colors (matching Pure Veg Dhaba studio)
BG = "#F8FAF9"
DARK = "#0F1E17"
GREEN = "#10B981"
GREEN_DARK = "#047857"
AMBER = "#F59E0B"
RED = "#EF4444"
BLUE = "#0EA5E9"
MUTED = "#4B5563"
CARD = "#FFFFFF"
LINE = "#D1FAE5"


def load_real_csv():
    if not DATA_CSV.exists():
        return [], []
    with DATA_CSV.open(newline="", encoding="utf-8-sig") as f:
        r = csv.reader(f)
        rows = list(r)
    if not rows:
        return [], []
    return rows[0], rows[1:]


def add_header(fig, title, subtitle, page_num, total_pages=4):
    fig.patch.set_facecolor(BG)
    # Top banner
    fig.add_artist(plt.Rectangle((0, 0.90), 1, 0.10, transform=fig.transFigure, facecolor=DARK, edgecolor="none"))
    fig.add_artist(plt.Rectangle((0, 0.895), 1, 0.005, transform=fig.transFigure, facecolor=GREEN, edgecolor="none"))
    fig.text(0.05, 0.955, title, color="white", fontsize=16, fontweight="bold", va="center")
    fig.text(0.05, 0.922, subtitle, color="#A7F3D0", fontsize=9.5, va="center")
    fig.text(0.95, 0.938, f"Page {page_num} / {total_pages}", color="#D1FAE5", fontsize=9, ha="right", va="center")
    # Footer
    fig.text(0.05, 0.02, "Pure Veg Indian Dhaba — Customer & Sales Diagnostic Report  |  Generated from ml_pipeline.py + data.csv",
             color="#6B7280", fontsize=7.5)


def add_card(ax, title, lines, title_color=DARK, bg=CARD, border="#D1D5DB", fontsize=8.4):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box = FancyBboxPatch((0.015, 0.03), 0.97, 0.94, boxstyle="round,pad=0.0,rounding_size=0.03",
                         facecolor=bg, edgecolor=border, linewidth=1.3)
    ax.add_patch(box)
    ax.text(0.04, 0.89, title, fontsize=10.2, fontweight="bold", color=title_color, va="top")
    avail = 0.67
    step = avail / max(1, len(lines))
    y = 0.74
    for ln in lines:
        ax.text(0.04, y, ln, fontsize=fontsize, color="#1F2937", va="top")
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
        p_knn, sp_k, pr_k = mp.predict_knn(Xs, y, spends, profits, xs)
        sp_r = max(0.0, sp_mean + sum(w * xi for w, xi in zip(ridge_sp, xs)))
        pr_r = max(0.0, pr_mean + sum(w * xi for w, xi in zip(ridge_pr, xs)))
        return p_log, p_nb, p_knn, (p_log + p_nb + p_knn) / 3.0, sp_r, pr_r

    good = eval_case(29.0, 4.2, 3.5, 4.3, 6.0, "clean tasty spicy friendly quick")
    bad = eval_case(39.0, 1.5, 1.4, 1.8, 18.0, "dirty slow rude crowded expensive cold oily bad")

    core_names = ["Temp (°C)", "Cleanliness", "Luxury", "Staff Behavior", "Wait (min)"]
    core_w = [ridge_pr[i] for i in range(5)]
    return good, bad, core_names, core_w, len(data)


def main():
    headers, real_rows = load_real_csv()
    good, bad, core_names, core_w, n_sandbox = compute_sandbox_metrics()

    # Menu category stats
    cat_prices = defaultdict(list)
    cat_profits = defaultdict(list)
    cat_margins = defaultdict(list)
    for name, info in mp.MENU.items():
        cat = info["cat"]
        prof = info["price"] - info["cost"]
        cat_prices[cat].append(info["price"])
        cat_profits[cat].append(prof)
        cat_margins[cat].append(100.0 * prof / info["price"])

    cats = list(cat_prices.keys())
    avg_prof = [sum(cat_profits[c]) / len(cat_profits[c]) for c in cats]
    avg_margin = [sum(cat_margins[c]) / len(cat_margins[c]) for c in cats]

    with PdfPages(OUT_PDF) as pdf:
        # ---------- PAGE 1: Executive Summary & Research ----------
        fig = plt.figure(figsize=(8.27, 11.69))
        add_header(fig, "Pure Veg Indian Dhaba — Diagnostic Report",
                   "Research Conclusions, Menu Economics, Sandbox ML Prototype & Action Plan", 1)

        # KPI strip
        kpis = [
            ("Real data.csv Rows", f"{len(real_rows)}", RED if len(real_rows) < 20 else GREEN_DARK),
            ("Pure Veg Menu Items", f"{len(mp.MENU)}", GREEN_DARK),
            ("Menu Categories", f"{len(cats)}", BLUE),
            ("ML Algorithms Built", "4 (Ensemble)", AMBER),
        ]
        for i, (lbl, val, col) in enumerate(kpis):
            ax = fig.add_axes([0.05 + i * 0.23, 0.78, 0.21, 0.085])
            ax.axis("off")
            ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        facecolor=CARD, edgecolor=col, linewidth=1.6))
            ax.text(0.5, 0.63, val, fontsize=15, fontweight="bold", color=col, ha="center", va="center")
            ax.text(0.5, 0.24, lbl, fontsize=7.8, color=MUTED, ha="center", va="center")

        # Research cards
        ax1 = fig.add_axes([0.05, 0.56, 0.90, 0.19])
        add_card(ax1, "1. Research Conclusions — Why Local Dhabas Lose Walk-Ins", [
            "• Small pure-veg dhabas often track bills only — never passersby who left, wait time, temp, or opinions.",
            "• Existing Solution A — Petpooja POS: ~INR 12,000/yr + 18% GST base (operations/CRM add-ons raise this",
            "  further) + INR 15,000–30,000 hardware. Too costly and complex for one counter diagnosing walk-outs.",
            "• Existing Solution B — Paper Register / Excel: free, but ignores lost footfall and text feedback.",
            "• Our Solution — Offline zero-install web studio (index.html) + Python CLI (analyze.py / ml_pipeline.py).",
        ], border=GREEN)

        # Cost comparison chart
        ax_cost = fig.add_axes([0.24, 0.29, 0.69, 0.22])
        ax_cost.set_facecolor(CARD)
        sols = ["Our Tool\n(Python + HTML)", "Manual Notebook\n(Limited Insight)", "Petpooja Base\n(Software Only)", "Petpooja Base +\nHardware Setup"]
        costs = [0, 0, 14160, 36660]
        bars = ax_cost.barh(sols, costs, color=[GREEN, "#94A3B8", AMBER, RED], height=0.58)
        ax_cost.set_title("Estimated First-Year Software/Setup Cost Comparison (INR, incl. 18% GST)", fontsize=10, fontweight="bold", pad=10, color=DARK)
        ax_cost.set_xlabel("Approximate INR (Year 1)", fontsize=8.5, color=MUTED)
        ax_cost.grid(axis="x", linestyle="--", alpha=0.4)
        for bar, c in zip(bars, costs):
            lbl = "INR 0 (Free)" if c == 0 else f"~INR {c:,}"
            ax_cost.text(c + 600, bar.get_y() + bar.get_height() / 2, lbl, va="center", fontsize=8.2, fontweight="bold", color=DARK)
        ax_cost.set_xlim(0, 46000)

        # Status notice
        ax_note = fig.add_axes([0.05, 0.08, 0.90, 0.14])
        add_card(ax_note, "IMPORTANT HONESTY NOTE ON DATA STATUS", [
            f"• Current data.csv status: {len(real_rows)} real fieldwork rows collected so far (minimum required: 20).",
            "• All ML charts on Page 3 use clearly labeled SIMULATED SANDBOX records (140 in-memory rows)",
            "  to demonstrate how the models behave — do NOT submit sandbox outputs as real fieldwork.",
            "• Re-run 'python generate_report.py' after filling real rows in data.csv to update this PDF.",
        ], title_color="#B45309", bg="#FFFBEB", border=AMBER, fontsize=8.6)

        pdf.savefig(fig)
        plt.close(fig)

        # ---------- PAGE 2: Pure Veg Menu Economics ----------
        fig = plt.figure(figsize=(8.27, 11.69))
        add_header(fig, "Pure Veg Dhaba — 30-Item Menu Economics",
                   "Real Profit & Margin Breakdown Across All 6 Vegetarian Categories", 2)

        # Average profit INR by category
        ax_p = fig.add_axes([0.08, 0.56, 0.39, 0.28])
        ax_p.set_facecolor(CARD)
        bars_p = ax_p.bar(cats, avg_prof, color=GREEN, width=0.62)
        ax_p.set_title("Avg Profit per Dish (INR)", fontsize=10, fontweight="bold", color=DARK, pad=8)
        ax_p.tick_params(axis="x", rotation=28, labelsize=8)
        ax_p.grid(axis="y", linestyle="--", alpha=0.35)
        for b, v in zip(bars_p, avg_prof):
            ax_p.text(b.get_x() + b.get_width() / 2, v + 1.8, f"₹{v:.0f}", ha="center", fontsize=7.5, fontweight="bold")
        ax_p.set_ylim(0, max(avg_prof) * 1.2)

        # Average margin % by category
        ax_m = fig.add_axes([0.55, 0.56, 0.39, 0.28])
        ax_m.set_facecolor(CARD)
        bars_m = ax_m.bar(cats, avg_margin, color=AMBER, width=0.62)
        ax_m.set_title("Avg Profit Margin (%)", fontsize=10, fontweight="bold", color=DARK, pad=8)
        ax_m.tick_params(axis="x", rotation=28, labelsize=8)
        ax_m.grid(axis="y", linestyle="--", alpha=0.35)
        for b, v in zip(bars_m, avg_margin):
            ax_m.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", fontsize=7.5, fontweight="bold")
        ax_m.set_ylim(0, 80)

        # Top 10 highest profit dishes
        top_dishes = sorted(mp.MENU.items(), key=lambda kv: kv[1]["price"] - kv[1]["cost"], reverse=True)[:10]
        names_t = [k for k, _ in top_dishes][::-1]
        vals_t = [v["price"] - v["cost"] for _, v in top_dishes][::-1]
        ax_top = fig.add_axes([0.23, 0.20, 0.70, 0.28])
        ax_top.set_facecolor(CARD)
        bt = ax_top.barh(names_t, vals_t, color=GREEN_DARK, height=0.65)
        ax_top.set_title("Top 10 Highest-Profit Pure Veg Dishes (INR Profit per Plate)", fontsize=10, fontweight="bold", color=DARK, pad=8)
        ax_top.grid(axis="x", linestyle="--", alpha=0.35)
        for b, v in zip(bt, vals_t):
            ax_top.text(v + 1.5, b.get_y() + b.get_height() / 2, f"INR {v}", va="center", fontsize=8, fontweight="bold")
        ax_top.set_xlim(0, max(vals_t) * 1.18)

        ax_menu_note = fig.add_axes([0.05, 0.06, 0.90, 0.11])
        add_card(ax_menu_note, "Key Menu Takeaway", [
            "• High INR profit: Paneer Tikka (INR 98), Shahi/Kadai Paneer (INR 94), Chilli Paneer & Dal Makhani (INR 88).",
            "• High % margin add-ons: Rotis (64–67%) and Drinks like Masala Chai / Filter Coffee (65–66%) — ideal for combos.",
        ], border=GREEN, fontsize=8.6)

        pdf.savefig(fig)
        plt.close(fig)

        # ---------- PAGE 3: Sandbox ML Visuals & Data Entries ----------
        fig = plt.figure(figsize=(8.27, 11.69))
        add_header(fig, "ML Prototype Results & Data Entries",
                   "SIMULATED SANDBOX Model Verification (140 In-Memory Rows) + Real data.csv Status", 3)

        # Model comparison bar chart
        ax_ml = fig.add_axes([0.08, 0.56, 0.44, 0.28])
        ax_ml.set_facecolor(CARD)
        labels = ["Logistic\nReg", "Naive Bayes\n(BoW)", "k-NN\n(k=7)", "Ensemble\nMean"]
        x = range(len(labels))
        g_vals = [good[i] * 100 for i in range(4)]
        b_vals = [bad[i] * 100 for i in range(4)]
        ax_ml.bar([i - 0.18 for i in x], g_vals, width=0.34, color=GREEN, label="Good Visit (29°C, 6m wait)")
        ax_ml.bar([i + 0.18 for i in x], b_vals, width=0.34, color=RED, label="Walk-out Risk (39°C, 18m)")
        ax_ml.set_xticks(list(x))
        ax_ml.set_xticklabels(labels, fontsize=8)
        ax_ml.set_ylim(0, 115)
        ax_ml.axhline(50, color=MUTED, linestyle="--", linewidth=0.9)
        ax_ml.set_title("Buy Probability by Algorithm (%)\n[SIMULATED SANDBOX]", fontsize=9.5, fontweight="bold", color=DARK)
        ax_ml.legend(fontsize=7.3, loc="upper right")
        ax_ml.grid(axis="y", linestyle="--", alpha=0.3)

        # Ridge profit weights
        ax_w = fig.add_axes([0.61, 0.56, 0.34, 0.28])
        ax_w.set_facecolor(CARD)
        w_cols = [GREEN if v >= 0 else RED for v in core_w]
        ax_w.barh(core_names, core_w, color=w_cols, height=0.58)
        ax_w.axvline(0, color=DARK, linewidth=0.8)
        ax_w.set_title("Ridge Profit Drivers\n(Std. Weight, Sandbox)", fontsize=9.5, fontweight="bold", color=DARK)
        ax_w.tick_params(axis="y", labelsize=8)
        ax_w.grid(axis="x", linestyle="--", alpha=0.3)

        # Predicted charge & profit comparison
        ax_sp = fig.add_axes([0.08, 0.36, 0.87, 0.13])
        ax_sp.axis("off")
        add_card(ax_sp, "Sandbox Test Case Outputs (Expected Charge & Profit)", [
            f"• Good Visit: Buy = {good[3]*100:.1f}%  |  Ridge Charge = INR {good[4]:.1f}  |  Profit = INR {good[5]:.1f}",
            f"• Walk-out Risk: Buy = {bad[3]*100:.1f}%  |  Ridge Charge = INR {bad[4]:.1f}  |  Profit = INR {bad[5]:.1f}",
            f"• Trained on {n_sandbox} in-memory simulated records (BoW vocabulary: {len(mp.VOCAB)} positive/negative words).",
        ], border=BLUE, fontsize=8.4)

        # Real data.csv table
        ax_tbl = fig.add_axes([0.05, 0.08, 0.90, 0.24])
        ax_tbl.axis("off")
        ax_tbl.text(0.0, 0.96, f"Data Entries in data.csv ({len(real_rows)} real row(s) recorded)",
                    fontsize=10.5, fontweight="bold", color=DARK, va="top")
        cols_disp = headers if headers else ["date", "slot", "day_type", "price_inr", "wait_mins", "footfall_passed", "dosas_sold", "weather", "notes"]
        if real_rows:
            tbl = ax_tbl.table(cellText=real_rows[:12], colLabels=cols_disp, loc="center", bbox=[0.0, 0.04, 1.0, 0.78])
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(6.8)
            for (r, c), cell in tbl.get_celld().items():
                if r == 0:
                    cell.set_facecolor(DARK)
                    cell.set_text_props(color="white", fontweight="bold")
                else:
                    cell.set_facecolor(CARD)
                cell.set_edgecolor("#D1D5DB")
        else:
            tbl = ax_tbl.table(cellText=[[""] * len(cols_disp)], colLabels=cols_disp, loc="center", bbox=[0.0, 0.42, 1.0, 0.40])
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(6.8)
            for (r, c), cell in tbl.get_celld().items():
                cell.set_facecolor(DARK if r == 0 else "#FEF3C7")
                if r == 0:
                    cell.set_text_props(color="white", fontweight="bold")
                cell.set_edgecolor("#D1D5DB")
            ax_tbl.text(0.5, 0.52, "(empty — add 20+ real observations from your dhaba visit to data.csv and re-run generate_report.py)",
                        ha="center", va="center", fontsize=8.5, fontweight="bold", color="#92400E")

        pdf.savefig(fig)
        plt.close(fig)

        # ---------- PAGE 4: Gaps, Improvements & Shopkeeper Advice ----------
        fig = plt.figure(figsize=(8.27, 11.69))
        add_header(fig, "Diagnostics, Improvements & Shopkeeper Advice",
                   "What Is Wrong, What Must Improve & Concrete Owner Tips", 4)

        a1 = fig.add_axes([0.05, 0.62, 0.90, 0.23])
        add_card(a1, "1. What Is Wrong / Current Gaps", [
            "• data.csv has 0 real entries yet — without 20+ real observations, predictions are sandbox demos only.",
            "• Missing real fieldwork evidence: 2 timestamped dhaba photos, owner's real name, 3 quotes, 1 surprise.",
            "• Bag-of-Words NLP ignores negation ('not clean' counts as 'clean') and sarcasm.",
            "• Small datasets (20–30 rows) can overfit; linear Ridge cannot model curved price/temp effects.",
            "• Taste consistency, nearby competitors, and highway/footpath visibility aren't measured yet.",
        ], title_color="#991B1B", bg="#FEF2F2", border=RED, fontsize=8.8)

        a2 = fig.add_axes([0.05, 0.35, 0.90, 0.23])
        add_card(a2, "2. What Can & Should Be Improved (Technical + Process)", [
            "• Collect 20–30 real slot rows across peak & slow hours (counts, wait mins, prices, weather, notes).",
            "• Switch BoW to bigram / negation-aware TF-IDF so phrases like 'not fresh' or 'too slow' score correctly.",
            "• Add cross-validation (Leave-One-Out MAE) in analyze.py so small-sample accuracy is honest.",
            "• Align data.csv columns cleanly with ml_pipeline.py (add optional temp_c, cleanliness, luxury, behavior).",
            "• Record real unit costs from the shopkeeper so menu profit margins reflect actual ingredients.",
        ], title_color="#1E40AF", bg="#EFF6FF", border=BLUE, fontsize=8.8)

        a3 = fig.add_axes([0.05, 0.08, 0.90, 0.23])
        add_card(a3, "3. What to Tell the Shopkeeper to Improve Right Away", [
            "• Cut peak wait time (<8 min): pre-prep bhature dough, momo stuffing, paneer marinades & gravy bases.",
            "• Push high-margin veg combos: Chole Bhature + Sweet Lassi, or Paneer Momos + Cold Drink / Masala Chai.",
            "• Fix slow-slot traffic: display bold pure-veg board outside, highlight 1 budget combo (Aloo Tikki / Chow Mein).",
            "• Improve hygiene & comfort cues: visible clean counter, quick table wipe-down, shade/fan during hot afternoons.",
            "• Warm, quick greeting: polite behavior and clear wait-time updates prevent impatient walk-outs.",
        ], title_color=GREEN_DARK, bg="#ECFDF5", border=GREEN, fontsize=8.8)

        pdf.savefig(fig)
        plt.close(fig)

    print(f"Created {OUT_PDF.resolve()} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
