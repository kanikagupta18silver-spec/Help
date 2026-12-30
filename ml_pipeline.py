"""Pure Veg Indian Dhaba — Bag-of-Words NLP + Multi-Algorithm ML Prototype.

NOTE: --demo uses clearly marked SIMULATED sandbox records in memory only.
It does NOT write fake rows to data.csv and must NOT be submitted as real fieldwork.
"""

import argparse
import math
import random
import re
from collections import Counter

# 100% Pure Vegetarian Menu: name -> {cat, price, cost}
MENU = {
    # Snacks & Street Food
    "French Fries": {"cat": "Snacks", "price": 80, "cost": 30},
    "Soya Chaap": {"cat": "Snacks", "price": 140, "cost": 62},
    "Veg Momos": {"cat": "Snacks", "price": 70, "cost": 28},
    "Fried Momos": {"cat": "Snacks", "price": 90, "cost": 36},
    "Paneer Momos": {"cat": "Snacks", "price": 110, "cost": 48},
    "Paneer Tikka": {"cat": "Snacks", "price": 180, "cost": 82},
    "Aloo Tikki": {"cat": "Snacks", "price": 60, "cost": 24},
    "Pav Bhaji": {"cat": "Snacks", "price": 100, "cost": 42},
    # Chinese (Veg)
    "Veg Chow Mein": {"cat": "Chinese", "price": 90, "cost": 35},
    "Veg Manchurian": {"cat": "Chinese", "price": 120, "cost": 50},
    "Chilli Paneer": {"cat": "Chinese", "price": 160, "cost": 72},
    # South Indian
    "Plain Dosa": {"cat": "South Indian", "price": 60, "cost": 24},
    "Masala Dosa": {"cat": "South Indian", "price": 80, "cost": 34},
    "Mysore Masala Dosa": {"cat": "South Indian", "price": 100, "cost": 42},
    "Rava Dosa": {"cat": "South Indian", "price": 95, "cost": 39},
    # North Indian Sabzi & Combos
    "Chole Bhature": {"cat": "North Indian", "price": 110, "cost": 46},
    "Dal Chawal": {"cat": "North Indian", "price": 90, "cost": 34},
    "Dal Makhani": {"cat": "North Indian", "price": 150, "cost": 62},
    "Shahi Paneer": {"cat": "North Indian", "price": 170, "cost": 76},
    "Kadai Paneer": {"cat": "North Indian", "price": 170, "cost": 76},
    "Mix Veg Sabzi": {"cat": "North Indian", "price": 120, "cost": 50},
    "Aloo Gobhi": {"cat": "North Indian", "price": 110, "cost": 44},
    # Rotis & Breads
    "Tandoori Roti": {"cat": "Rotis", "price": 18, "cost": 6},
    "Butter Naan": {"cat": "Rotis", "price": 40, "cost": 14},
    "Garlic Naan": {"cat": "Rotis", "price": 50, "cost": 18},
    "Lachha Paratha": {"cat": "Rotis", "price": 45, "cost": 16},
    # Drinks
    "Masala Chai": {"cat": "Drinks", "price": 20, "cost": 7},
    "Filter Coffee": {"cat": "Drinks", "price": 35, "cost": 12},
    "Sweet Lassi": {"cat": "Drinks", "price": 50, "cost": 20},
    "Cold Drink": {"cat": "Drinks", "price": 40, "cost": 22},
}

VOCAB = [
    "clean", "hygienic", "tasty", "spicy", "crispy", "fresh", "friendly", "fast",
    "ac", "luxury", "cozy", "music", "hot", "good", "love", "recommend", "quick",
    "dirty", "smelly", "slow", "rude", "crowded", "expensive", "cold",
    "burnt", "noisy", "bad", "stale", "wait", "dusty", "small", "oily",
]


def tokenize_bow(text: str):
    words = re.findall(r"[a-z]+", (text or "").lower())
    counts = Counter(words)
    return [float(counts.get(w, 0)) for w in VOCAB]


def build_features(rec):
    return [
        float(rec["temp_c"]),
        float(rec["cleanliness"]),
        float(rec["luxury"]),
        float(rec["behavior"]),
        float(rec["wait_mins"]),
    ] + tokenize_bow(rec.get("opinion", ""))


def generate_sandbox_data(n=140, seed=42):
    """Generates in-memory SIMULATED Pure Veg Dhaba records for prototyping only."""
    rng = random.Random(seed)
    pos_words = ["clean", "tasty", "crispy", "fresh", "friendly", "fast", "ac", "luxury", "cozy", "good", "spicy", "quick"]
    neg_words = ["dirty", "slow", "rude", "crowded", "expensive", "cold", "noisy", "bad", "stale", "wait", "oily"]
    keys = list(MENU.keys())
    data = []
    for _ in range(n):
        temp = rng.uniform(16, 42)
        clean = rng.uniform(1, 5)
        luxury = rng.uniform(1, 5)
        behavior = rng.uniform(1, 5)
        wait = rng.uniform(2, 20)
        score = 0.55 * clean + 0.35 * luxury + 0.55 * behavior - 0.15 * wait - 0.03 * max(0, temp - 34) - 2.3
        if score >= 0:
            chosen = rng.sample(pos_words, k=rng.randint(1, 3))
            if rng.random() < 0.25:
                chosen.append(rng.choice(neg_words))
        else:
            chosen = rng.sample(neg_words, k=rng.randint(1, 3))
            if rng.random() < 0.25:
                chosen.append(rng.choice(pos_words))
        prob = 1.0 / (1.0 + math.exp(-score))
        bought = 1 if rng.random() < prob else 0
        if bought:
            items = rng.sample(keys, k=rng.randint(1, 4))
            spend = sum(MENU[i]["price"] for i in items)
            cost = sum(MENU[i]["cost"] for i in items)
            profit = spend - cost
        else:
            spend = 0.0
            profit = 0.0
        data.append({
            "temp_c": round(temp, 1),
            "cleanliness": round(clean, 1),
            "luxury": round(luxury, 1),
            "behavior": round(behavior, 1),
            "wait_mins": round(wait, 1),
            "opinion": " ".join(chosen),
            "bought": bought,
            "spend": float(spend),
            "profit": float(profit),
        })
    return data


def standardize(X):
    d, n = len(X[0]), len(X)
    means = [sum(row[j] for row in X) / n for j in range(d)]
    stds = [math.sqrt(sum((row[j] - means[j]) ** 2 for row in X) / n) or 1.0 for j in range(d)]
    return [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X], means, stds


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z))))


def fit_logistic(Xs, y, lr=0.14, epochs=240):
    d, n = len(Xs[0]), len(Xs)
    w, b = [0.0] * d, 0.0
    for _ in range(epochs):
        gw, gb = [0.0] * d, 0.0
        for row, yi in zip(Xs, y):
            err = sigmoid(sum(wi * xi for wi, xi in zip(w, row)) + b) - yi
            for j in range(d):
                gw[j] += err * row[j]
            gb += err
        for j in range(d):
            w[j] -= lr * (gw[j] / n + 0.02 * w[j])
        b -= lr * (gb / n)
    return w, b


def fit_naive_bayes(data):
    cc = Counter(r["bought"] for r in data)
    wc = {0: Counter(), 1: Counter()}
    tot = {0: 0, 1: 0}
    for r in data:
        c = r["bought"]
        toks = re.findall(r"[a-z]+", r.get("opinion", "").lower())
        toks.append("good_cond" if (r["cleanliness"] + r["behavior"] - r["wait_mins"] * 0.3) >= 4.0 else "poor_cond")
        for t in toks:
            wc[c][t] += 1
            tot[c] += 1
    return cc, wc, tot, max(1, len(set(wc[0]) | set(wc[1])))


def predict_naive_bayes(model, rec):
    cc, wc, tot, v = model
    n = cc[0] + cc[1]
    toks = re.findall(r"[a-z]+", rec.get("opinion", "").lower())
    toks.append("good_cond" if (rec["cleanliness"] + rec["behavior"] - rec["wait_mins"] * 0.3) >= 4.0 else "poor_cond")
    logs = {}
    for c in (0, 1):
        lp = math.log((cc[c] + 1) / (n + 2))
        for t in toks:
            lp += math.log((wc[c][t] + 1) / (tot[c] + v))
        logs[c] = lp
    m = max(logs[0], logs[1])
    return math.exp(logs[1] - m) / (math.exp(logs[0] - m) + math.exp(logs[1] - m))


def predict_knn(Xs, y, spends, profits, x_std, k=7):
    dists = [
        (math.sqrt(sum((1.0 if j < 5 else 0.25) * (a - b) ** 2 for j, (a, b) in enumerate(zip(row, x_std)))), yi, sp, pr)
        for row, yi, sp, pr in zip(Xs, y, spends, profits)
    ]
    dists.sort(key=lambda t: t[0])
    top = dists[:min(k, len(dists))]
    return (
        sum(t[1] for t in top) / len(top),
        sum(t[2] for t in top) / len(top),
        sum(t[3] for t in top) / len(top),
    )


def solve_linear(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return [0.0] * n
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= d
        for r in range(n):
            if r != col:
                f = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= f * M[col][j]
    return [M[i][n] for i in range(n)]


def fit_ridge(Xs, y, lam=60.0):
    n, d = len(Xs), len(Xs[0])
    ym = sum(y) / n
    yc = [v - ym for v in y]
    xtx = [[sum(Xs[r][i] * Xs[r][j] for r in range(n)) + (lam if i == j else 0.0) for j in range(d)] for i in range(d)]
    xty = [sum(Xs[r][i] * yc[r] for r in range(n)) for i in range(d)]
    return solve_linear(xtx, xty), ym


def main():
    ap = argparse.ArgumentParser(description="Pure Veg Indian Dhaba ML & BoW NLP Prototype")
    ap.add_argument("--demo", action="store_true", help="Run on in-memory SIMULATED sandbox data")
    ap.add_argument("--list-menu", action="store_true", help="Print the full Pure Veg Dhaba menu")
    ap.add_argument("--temp", type=float, default=29.0)
    ap.add_argument("--clean", type=float, default=4.2)
    ap.add_argument("--luxury", type=float, default=3.5)
    ap.add_argument("--behavior", type=float, default=4.3)
    ap.add_argument("--wait", type=float, default=6.0)
    ap.add_argument("--opinion", type=str, default="clean tasty spicy friendly quick")
    ap.add_argument("--order", nargs="*", default=["Chole Bhature", "Paneer Momos", "Sweet Lassi"])
    args = ap.parse_args()

    if args.list_menu:
        for name, info in MENU.items():
            print(f"[{info['cat']:12s}] {name:20s} INR {info['price']:3d} (profit INR {info['price']-info['cost']})")
        return

    if not args.demo:
        print("Pass --demo to run on clearly labeled SIMULATED sandbox data, or --list-menu to see dishes.")
        print('Example: python ml_pipeline.py --demo --order "Pav Bhaji" "Veg Chow Mein" "Masala Chai"')
        return

    data = generate_sandbox_data()
    print("[SIMULATED SANDBOX DATA — NOT REAL FIELDWORK] Trained on 140 Pure Veg Dhaba records.")

    X = [build_features(r) for r in data]
    y = [r["bought"] for r in data]
    spends = [r["spend"] for r in data]
    profits = [r["profit"] for r in data]
    Xs, means, stds = standardize(X)

    log_w, log_b = fit_logistic(Xs, y)
    nb_model = fit_naive_bayes(data)
    ridge_sp, sp_mean = fit_ridge(Xs, spends)
    ridge_pr, pr_mean = fit_ridge(Xs, profits)

    sample = {
        "temp_c": args.temp,
        "cleanliness": args.clean,
        "luxury": args.luxury,
        "behavior": args.behavior,
        "wait_mins": args.wait,
        "opinion": args.opinion,
    }
    x_raw = build_features(sample)
    x_std = [(x_raw[j] - means[j]) / stds[j] for j in range(len(x_raw))]

    p_log = sigmoid(sum(wi * xi for wi, xi in zip(log_w, x_std)) + log_b)
    p_nb = predict_naive_bayes(nb_model, sample)
    p_knn, sp_knn, pr_knn = predict_knn(Xs, y, spends, profits, x_std)
    p_ens = (p_log + p_nb + p_knn) / 3.0

    sp_ridge = max(0.0, sp_mean + sum(w * xi for w, xi in zip(ridge_sp, x_std)))
    pr_ridge = max(0.0, pr_mean + sum(w * xi for w, xi in zip(ridge_pr, x_std)))

    valid_items = [i for i in args.order if i in MENU]
    unknown_items = [i for i in args.order if i not in MENU]
    basket_spend = sum(MENU[i]["price"] for i in valid_items)
    basket_profit = sum(MENU[i]["price"] - MENU[i]["cost"] for i in valid_items)

    print(f"\nInput: temp={args.temp}C, clean={args.clean}, luxury={args.luxury}, behavior={args.behavior}, wait={args.wait}m")
    print(f"BoW tokens matched: {[w for w in VOCAB if w in args.opinion.lower()]}")
    print("\nBuy Probability:")
    print(f"  Logistic Regression : {p_log * 100:.1f}%")
    print(f"  Naive Bayes (BoW)   : {p_nb * 100:.1f}%")
    print(f"  k-NN (k=7)          : {p_knn * 100:.1f}%")
    print(f"  Ensemble Verdict    : {'LIKELY TO BUY' if p_ens >= 0.5 else 'LIKELY TO WALK OUT'} ({p_ens * 100:.1f}%)")
    print("\nExpected Charge / Profit:")
    print(f"  Ridge Predicted Spend  : INR {sp_ridge:.1f} | Profit: INR {pr_ridge:.1f}")
    print(f"  k-NN Avg Spend         : INR {sp_knn:.1f} | Profit: INR {pr_knn:.1f}")
    print(f"  Selected Menu Basket   : INR {basket_spend:.1f} | Profit: INR {basket_profit:.1f} ({', '.join(valid_items) or 'none'})")
    if unknown_items:
        print(f"  Unknown items skipped  : {', '.join(unknown_items)}")


if __name__ == "__main__":
    main()
