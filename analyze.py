"""Masala Dosa Shop footfall & sales diagnostic tool.

Reads real observations from data.csv, skips/reports malformed rows,
fits a pure-Python Ridge-regularized linear regression model (no external
libraries needed) to predict dosas_sold from numeric factors, and prints
the top drivers plus concrete actions.
"""

import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# --- Easy-to-change thresholds (useful for live tweaks) ---
DATA_FILE = Path("data.csv")
LOW_CONVERSION_THRESHOLD = 0.08   # < 8% passersby buying -> conversion problem
LONG_WAIT_THRESHOLD_MINS = 8.0    # > 8 min wait -> likely losing impatient customers
MIN_ROWS_FOR_MODEL = 10           # minimum valid rows before trusting regression
RIDGE_LAMBDA = 1.0                # L2 regularization strength


REQUIRED_COLUMNS = [
    "date",
    "slot",
    "day_type",
    "price_inr",
    "wait_mins",
    "footfall_passed",
    "dosas_sold",
    "weather",
]


def load_rows(path: Path):
    if not path.exists():
        sys.exit(f"Error: {path} not found.")

    valid = []
    skipped = []

    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            sys.exit(f"Error: {path} is empty.")
        missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing:
            sys.exit(f"Error: missing columns in {path}: {', '.join(missing)}")

        for line_no, raw in enumerate(reader, start=2):
            try:
                price = float(raw["price_inr"].strip())
                wait = float(raw["wait_mins"].strip())
                footfall = int(float(raw["footfall_passed"].strip()))
                sold = int(float(raw["dosas_sold"].strip()))
                if price <= 0 or wait < 0 or footfall < 0 or sold < 0:
                    raise ValueError("negative or non-positive numeric value")
                if footfall > 0 and sold > footfall:
                    raise ValueError("dosas_sold exceeds footfall_passed")
                slot = raw["slot"].strip() or "unknown"
                day_type = raw["day_type"].strip().lower() or "unknown"
                weather = raw["weather"].strip().lower() or "unknown"
                valid.append({
                    "date": raw["date"].strip(),
                    "slot": slot,
                    "day_type": day_type,
                    "price_inr": price,
                    "wait_mins": wait,
                    "footfall_passed": footfall,
                    "dosas_sold": sold,
                    "weather": weather,
                    "notes": (raw.get("notes") or "").strip(),
                    "conversion": (sold / footfall) if footfall > 0 else None,
                    "is_weekend": 1.0 if day_type in {"weekend", "sat", "sun", "holiday"} else 0.0,
                    "is_rain": 1.0 if "rain" in weather else 0.0,
                })
            except (ValueError, AttributeError, TypeError) as exc:
                skipped.append((line_no, str(exc), dict(raw)))

    return valid, skipped


def solve_linear_system(a, b):
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            return None
        m[col], m[pivot] = m[pivot], m[col]
        div = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= div
        for r in range(n):
            if r != col:
                factor = m[r][col]
                for j in range(col, n + 1):
                    m[r][j] -= factor * m[col][j]
    return [m[i][n] for i in range(n)]


def fit_ridge_regression(rows, features, target="dosas_sold", lam=RIDGE_LAMBDA):
    """Standardizes features, fits Ridge linear regression, returns metrics & weights."""
    n = len(rows)
    k = len(features)

    y = [float(r[target]) for r in rows]
    y_mean = statistics.mean(y)
    yc = [yi - y_mean for yi in y]

    means = []
    stds = []
    xs = []
    for feat in features:
        vals = [float(r[feat]) for r in rows]
        mu = statistics.mean(vals)
        sd = statistics.pstdev(vals)
        means.append(mu)
        stds.append(sd)
        xs.append([(v - mu) / sd if sd > 1e-12 else 0.0 for v in vals])

    # Normal equations: (X^T X + lam * I) w = X^T yc
    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k
    for i in range(k):
        for j in range(k):
            xtx[i][j] = sum(xs[i][r] * xs[j][r] for r in range(n))
        xtx[i][i] += lam
        xty[i] = sum(xs[i][r] * yc[r] for r in range(n))

    w_std = solve_linear_system(xtx, xty)
    if w_std is None:
        return None

    preds = [
        y_mean + sum(w_std[i] * xs[i][r] for i in range(k))
        for r in range(n)
    ]
    ss_res = sum((y[r] - preds[r]) ** 2 for r in range(n))
    ss_tot = sum((y[r] - y_mean) ** 2 for r in range(n))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    mae = sum(abs(y[r] - preds[r]) for r in range(n)) / n

    raw_weights = {}
    for i, feat in enumerate(features):
        raw_weights[feat] = (w_std[i] / stds[i]) if stds[i] > 1e-12 else 0.0

    return {
        "features": features,
        "w_std": dict(zip(features, w_std)),
        "w_raw": raw_weights,
        "intercept_y_mean": y_mean,
        "r2": r2,
        "mae": mae,
        "preds": preds,
    }


def group_avg(rows, key_fn, value_fn):
    buckets = defaultdict(list)
    for r in rows:
        val = value_fn(r)
        if val is not None:
            buckets[key_fn(r)].append(val)
    return {k: statistics.mean(v) for k, v in buckets.items() if v}


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_FILE
    rows, skipped = load_rows(path)

    print(f"Loaded {len(rows)} valid rows from {path}")
    if skipped:
        print(f"Skipped {len(skipped)} bad row(s):")
        for line_no, reason, _ in skipped[:10]:
            print(f"  - Line {line_no}: {reason}")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more")

    if not rows:
        print("\nNo valid data rows yet. Add real observations to data.csv and re-run:")
        print("  python analyze.py")
        sys.exit(0)

    total_sold = sum(r["dosas_sold"] for r in rows)
    total_footfall = sum(r["footfall_passed"] for r in rows)
    avg_wait = statistics.mean(r["wait_mins"] for r in rows)
    avg_price = statistics.mean(r["price_inr"] for r in rows)
    overall_conv = (total_sold / total_footfall) if total_footfall > 0 else 0.0

    print("\n--- Summary ---")
    print(f"Total dosas sold:   {total_sold}")
    print(f"Total footfall:     {total_footfall}")
    print(f"Overall conversion: {overall_conv * 100:.1f}%")
    print(f"Avg wait time:      {avg_wait:.1f} min")
    print(f"Avg price:          INR {avg_price:.1f}")

    # Slot breakdown
    by_slot = group_avg(rows, lambda r: r["slot"], lambda r: r["dosas_sold"])
    if by_slot:
        best_slot = max(by_slot, key=by_slot.get)
        worst_slot = min(by_slot, key=by_slot.get)
        print("\n--- Avg dosas sold by slot ---")
        for slot, avg in sorted(by_slot.items(), key=lambda x: -x[1]):
            print(f"  {slot:15s}: {avg:.2f}")
        print(f"Strongest slot: {best_slot} | Weakest slot: {worst_slot}")

    # Diagnostic flags
    actions = []
    if total_footfall > 0 and overall_conv < LOW_CONVERSION_THRESHOLD:
        actions.append(
            f"Low conversion ({overall_conv * 100:.1f}% < {LOW_CONVERSION_THRESHOLD * 100:.0f}%): "
            "People pass by without stopping -> improve visible signage, aroma/display, or combo offer."
        )
    if avg_wait > LONG_WAIT_THRESHOLD_MINS:
        actions.append(
            f"Long wait ({avg_wait:.1f} > {LONG_WAIT_THRESHOLD_MINS:.0f} min): "
            "Pre-heat tava / batch batter & chutney before peak slots to cut wait time."
        )
    if by_slot and len(by_slot) >= 2:
        best_slot = max(by_slot, key=by_slot.get)
        worst_slot = min(by_slot, key=by_slot.get)
        actions.append(
            f"Shift focus from slow slot '{worst_slot}' ({by_slot[worst_slot]:.1f}/row) "
            f"or test a small-plate/price promo there; stock up for '{best_slot}' ({by_slot[best_slot]:.1f}/row)."
        )

    # Ridge linear regression model
    features = ["footfall_passed", "wait_mins", "price_inr", "is_weekend", "is_rain"]
    if len(rows) >= MIN_ROWS_FOR_MODEL:
        model = fit_ridge_regression(rows, features, target="dosas_sold", lam=RIDGE_LAMBDA)
        if model:
            print(f"\n--- Ridge Regression Model (target: dosas_sold) ---")
            print(f"In-sample R^2: {model['r2']:.3f} | MAE: {model['mae']:.2f} dosas")
            print("Standardized factor impact (larger |coef| = stronger driver):")
            for feat, coef in sorted(model["w_std"].items(), key=lambda x: -abs(x[1])):
                direction = "increases" if coef > 0 else "decreases" if coef < 0 else "no clear effect on"
                print(f"  {feat:16s}: {coef:+.3f} ({direction} sales; raw slope {model['w_raw'][feat]:+.3f})")

            # Highlight top controllable factor
            controllable = {k: v for k, v in model["w_std"].items() if k in {"wait_mins", "price_inr"}}
            if controllable:
                top = max(controllable, key=lambda k: abs(controllable[k]))
                if abs(controllable[top]) > 0.1:
                    actions.append(
                        f"Model flags '{top}' as the top controllable driver "
                        f"(std coef {controllable[top]:+.3f}). Test a small 3-day change in {top} and re-log."
                    )
    else:
        print(
            f"\nNote: need at least {MIN_ROWS_FOR_MODEL} valid rows to fit regression "
            f"(currently {len(rows)}). Showing descriptive stats only."
        )

    print("\n--- Diagnosis & Suggested Actions ---")
    if not actions:
        actions.append("No major threshold flags triggered; collect more slots or add competitor/taste notes.")
    for idx, act in enumerate(actions, 1):
        print(f"{idx}. {act}")


if __name__ == "__main__":
    main()
