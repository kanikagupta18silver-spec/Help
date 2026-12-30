"""Pure Veg Indian Dhaba — Streamlit ML & NLP Studio.

Reuses ml_pipeline.py directly so menu, Bag-of-Words NLP, and all 4 models stay in sync.
NOTE: Default training uses clearly labeled SIMULATED SANDBOX data until real data.csv is uploaded.
"""

import csv
import io
import re

import streamlit as st

import ml_pipeline as mp

st.set_page_config(
    page_title="Pure Veg Dhaba · ML & NLP Studio",
    page_icon="🟢",
    layout="wide",
)

st.markdown(
    """
    <div style="padding:14px 18px;border-radius:14px;border:1px solid #23332b;
    background:linear-gradient(90deg,#0f1e17,#16241d);margin-bottom:14px;">
      <div style="font-size:1.55rem;font-weight:800;color:#f0fdf4;">
        🟢 Pure Veg Indian Dhaba — ML &amp; NLP Studio
      </div>
      <div style="color:#a7f3d0;font-size:0.9rem;margin-top:2px;">
        100% Pure Vegetarian Menu (30 dishes) · Bag-of-Words + Logistic Regression + Naive Bayes + k-NN + Ridge
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_sandbox_models():
    data = mp.generate_sandbox_data()
    return _fit_all(data), len(data)


def _fit_all(data):
    X = [mp.build_features(r) for r in data]
    y = [r["bought"] for r in data]
    spends = [r["spend"] for r in data]
    profits = [r["profit"] for r in data]
    Xs, means, stds = mp.standardize(X)
    log_w, log_b = mp.fit_logistic(Xs, y)
    nb_model = mp.fit_naive_bayes(data)
    ridge_sp, sp_mean = mp.fit_ridge(Xs, spends)
    ridge_pr, pr_mean = mp.fit_ridge(Xs, profits)
    return {
        "Xs": Xs, "means": means, "stds": stds,
        "y": y, "spends": spends, "profits": profits,
        "log_w": log_w, "log_b": log_b,
        "nb": nb_model,
        "ridge_sp": ridge_sp, "sp_mean": sp_mean,
        "ridge_pr": ridge_pr, "pr_mean": pr_mean,
    }


def parse_uploaded_csv(file_bytes):
    text = file_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text:
        return []
    reader = csv.DictReader(io.StringIO(text))
    rows = []
    for raw in reader:
        try:
            sold = float(raw.get("dosas_sold") or raw.get("orders") or raw.get("bought") or 0)
            price = float(raw.get("price_inr") or 100)
            wait = float(raw.get("wait_mins") or 6)
            rows.append({
                "temp_c": float(raw.get("temp_c") or 29),
                "cleanliness": float(raw.get("cleanliness") or 3.5),
                "luxury": float(raw.get("luxury") or 3.0),
                "behavior": float(raw.get("behavior") or 3.5),
                "wait_mins": wait,
                "opinion": (raw.get("notes") or raw.get("opinion") or "").strip(),
                "bought": 1 if sold > 0 else 0,
                "spend": sold * price,
                "profit": sold * price * 0.58,
            })
        except (ValueError, TypeError):
            continue
    return rows


# Sidebar: data source
with st.sidebar:
    st.header("Data Source")
    uploaded = st.file_uploader("Upload real data.csv (10+ rows to retrain)", type=["csv"])
    if uploaded is not None:
        real_rows = parse_uploaded_csv(uploaded.getvalue())
        if len(real_rows) >= 10:
            bundle = _fit_all(real_rows)
            st.success(f"Using REAL DATA ({len(real_rows)} rows)")
        else:
            st.warning(f"Found only {len(real_rows)} valid rows (need 10+). Showing sandbox.")
            bundle, n_rows = get_sandbox_models()
    else:
        bundle, n_rows = get_sandbox_models()
        st.warning(f"SIMULATED SANDBOX ({n_rows} synthetic rows — not real fieldwork)")

    st.divider()
    st.caption("Dhaba Conditions (Feature Vector)")
    temp_c = st.slider("Temperature (°C)", 12.0, 45.0, 29.0, 0.5)
    wait_mins = st.slider("Wait Time (min)", 1.0, 25.0, 6.0, 0.5)
    cleanliness = st.slider("Cleanliness (1–5)", 1.0, 5.0, 4.2, 0.1)
    luxury = st.slider("Luxury & Seating (1–5)", 1.0, 5.0, 3.5, 0.1)
    behavior = st.slider("Staff Behavior (1–5)", 1.0, 5.0, 4.3, 0.1)


left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.subheader("1. Pure Veg Menu (30 dishes)")
    cats = ["All"] + sorted({v["cat"] for v in mp.MENU.values()})
    chosen_cat = st.segmented_control("Category", cats, default="All")
    visible_items = [
        name for name, info in mp.MENU.items()
        if chosen_cat in (None, "All") or info["cat"] == chosen_cat
    ]
    if "order" not in st.session_state:
        st.session_state["order"] = ["Chole Bhature", "Paneer Momos", "Sweet Lassi"]

    selected = st.multiselect(
        "Select dishes (type or pick)",
        options=visible_items + [i for i in st.session_state["order"] if i not in visible_items],
        default=st.session_state["order"],
        format_func=lambda n: f"{n} (₹{mp.MENU[n]['price']} · profit ₹{mp.MENU[n]['price'] - mp.MENU[n]['cost']})",
    )
    st.session_state["order"] = selected

    st.subheader("2. Customer Opinion & Behavior (BoW NLP)")
    if "opinion_text" not in st.session_state:
        st.session_state["opinion_text"] = "clean tasty spicy friendly quick service"
    p1, p2, p3 = st.columns(3)
    if p1.button("Family Dinner", width="stretch"):
        st.session_state["opinion_text"] = "clean tasty crispy spicy luxury ac cozy friendly fast"
    if p2.button("Walk-out Risk", width="stretch"):
        st.session_state["opinion_text"] = "dirty smelly slow rude crowded expensive cold oily bad"
    if p3.button("Student Rush", width="stretch"):
        st.session_state["opinion_text"] = "hot fresh good tasty wait noisy small"

    opinion = st.text_area(
        "Type customer opinion about food, hygiene, vibe:",
        key="opinion_text",
        height=85,
    )

    with st.expander("View Full 30-Item Pure Veg Menu & Margins"):
        st.dataframe(
            [
                {
                    "Category": v["cat"],
                    "Dish": k,
                    "Price (INR)": v["price"],
                    "Cost (INR)": v["cost"],
                    "Profit (INR)": v["price"] - v["cost"],
                    "Margin (%)": round(100 * (v["price"] - v["cost"]) / v["price"], 1),
                }
                for k, v in mp.MENU.items()
            ],
            width="stretch",
            hide_index=True,
        )

# Run all 4 models on current input vector
sample = {
    "temp_c": temp_c,
    "cleanliness": cleanliness,
    "luxury": luxury,
    "behavior": behavior,
    "wait_mins": wait_mins,
    "opinion": opinion,
}
x_raw = mp.build_features(sample)
x_std = [(x_raw[j] - bundle["means"][j]) / bundle["stds"][j] for j in range(len(x_raw))]

p_log = mp.sigmoid(sum(w * xi for w, xi in zip(bundle["log_w"], x_std)) + bundle["log_b"])
p_nb = mp.predict_naive_bayes(bundle["nb"], sample)
p_knn, sp_knn, pr_knn = mp.predict_knn(bundle["Xs"], bundle["y"], bundle["spends"], bundle["profits"], x_std)
p_ens = (p_log + p_nb + p_knn) / 3.0

sp_ridge = max(0.0, bundle["sp_mean"] + sum(w * xi for w, xi in zip(bundle["ridge_sp"], x_std)))
pr_ridge = max(0.0, bundle["pr_mean"] + sum(w * xi for w, xi in zip(bundle["ridge_pr"], x_std)))

basket_spend = sum(mp.MENU[i]["price"] for i in selected if i in mp.MENU)
basket_profit = sum(mp.MENU[i]["price"] - mp.MENU[i]["cost"] for i in selected if i in mp.MENU)
token_set = set(re.findall(r"[a-z]+", opinion.lower()))
matched_words = [w for w in mp.VOCAB if w in token_set]

with right:
    st.subheader("3. Live Prediction & Profit")
    buy = p_ens >= 0.5
    if buy:
        st.success(f"### LIKELY TO BUY — {p_ens * 100:.1f}%")
    else:
        st.error(f"### LIKELY TO WALK OUT — {p_ens * 100:.1f}%")

    c1, c2, c3 = st.columns(3)
    c1.metric("Model Charge (Ridge)", f"₹{sp_ridge:.0f}")
    c2.metric("Model Profit (Ridge)", f"₹{pr_ridge:.0f}")
    c3.metric("Basket / Profit", f"₹{basket_spend} / ₹{basket_profit}")

    st.markdown("**All Algorithms Compared (Buy Probability)**")
    st.bar_chart(
        {
            "Algorithm": ["Logistic Reg", "Naive Bayes (BoW)", "k-NN (k=7)", "Ensemble Mean"],
            "Buy Probability (%)": [round(p_log * 100, 1), round(p_nb * 100, 1), round(p_knn * 100, 1), round(p_ens * 100, 1)],
        },
        x="Algorithm",
        y="Buy Probability (%)",
        color="#10b981" if buy else "#ef4444",
        height=240,
    )

    st.markdown("**Bag-of-Words Tokens Matched**")
    if matched_words:
        st.write(" ".join(f"`{w}`" for w in matched_words))
    else:
        st.caption("Try words like: clean, tasty, spicy, crispy, luxury, ac, slow, dirty, rude, oily")

    st.markdown("**Live Feature Vector**")
    st.code(
        f"[temp={temp_c}, clean={cleanliness}, luxury={luxury}, behavior={behavior}, wait={wait_mins}, bow_matched={len(matched_words)}, items={len(selected)}]",
        language="text",
    )
