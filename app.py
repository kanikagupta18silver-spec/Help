"""Pure Veg Indian Dhaba — Streamlit ML & NLP Studio.

Clean single-page layout matching index.html (no sidebar / no data-source prompt).
Reuses ml_pipeline.py directly so menu, Bag-of-Words NLP, and all 4 models stay in sync.
NOTE: Trains on clearly labeled in-memory simulated sandbox data from ml_pipeline.py.
"""

import re

import streamlit as st

import ml_pipeline as mp

st.set_page_config(
    page_title="Pure Veg Dhaba · ML & NLP Studio",
    page_icon="🟢",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Header banner (matches index.html style)
st.markdown(
    """
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;
    padding:14px 18px;border-radius:14px;border:1px solid #23332b;
    background:linear-gradient(90deg,#0f1e17,#16241d);margin-bottom:16px;">
      <div>
        <div style="font-size:1.55rem;font-weight:800;color:#f0fdf4;">
          🟢 Pure Veg Indian Dhaba · ML &amp; NLP Studio
        </div>
        <div style="color:#a7f3d0;font-size:0.88rem;margin-top:2px;">
          100% Veg Menu (Snacks, Chinese, South Indian, North Indian, Rotis &amp; Drinks) · BoW + Logistic + Naive Bayes + k-NN + Ridge
        </div>
      </div>
      <div style="font-size:0.76rem;font-weight:600;padding:5px 12px;border-radius:99px;
      background:rgba(245,158,11,0.14);border:1px solid rgba(245,158,11,0.45);color:#fde68a;">
        Simulated Sandbox (140 rows)
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_models():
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
    return {
        "Xs": Xs, "means": means, "stds": stds,
        "y": y, "spends": spends, "profits": profits,
        "log_w": log_w, "log_b": log_b,
        "nb": nb_model,
        "ridge_sp": ridge_sp, "sp_mean": sp_mean,
        "ridge_pr": ridge_pr, "pr_mean": pr_mean,
    }


bundle = get_models()

left, right = st.columns([1.1, 0.9], gap="large")

with left:
    with st.container(border=True):
        st.subheader("1. Pure Veg Menu (30 dishes)")
        cats = ["All", "Snacks", "Chinese", "South Indian", "North Indian", "Rotis", "Drinks"]
        chosen_cat = st.segmented_control("Category", cats, default="All", label_visibility="collapsed")
        visible_items = [
            name for name, info in mp.MENU.items()
            if chosen_cat in (None, "All") or info["cat"] == chosen_cat
        ]
        if "order" not in st.session_state:
            st.session_state["order"] = ["Chole Bhature", "Paneer Momos", "Sweet Lassi"]

        selected = st.multiselect(
            "Pick dishes",
            options=visible_items + [i for i in st.session_state["order"] if i not in visible_items],
            default=st.session_state["order"],
            format_func=lambda n: f"{n} (₹{mp.MENU[n]['price']} · profit ₹{mp.MENU[n]['price'] - mp.MENU[n]['cost']})",
            label_visibility="collapsed",
        )
        st.session_state["order"] = selected

    with st.container(border=True):
        st.subheader("2. Dhaba Conditions (Feature Vector)")
        for k, v in [("temp_c", 29.0), ("wait_mins", 6.0), ("cleanliness", 4.2), ("luxury", 3.5), ("behavior", 4.3)]:
            if k not in st.session_state:
                st.session_state[k] = v
        s1, s2 = st.columns(2)
        with s1:
            temp_c = st.slider("Temperature (°C)", 12.0, 45.0, key="temp_c", step=0.5)
            cleanliness = st.slider("Cleanliness (1–5)", 1.0, 5.0, key="cleanliness", step=0.1)
            behavior = st.slider("Staff Behavior (1–5)", 1.0, 5.0, key="behavior", step=0.1)
        with s2:
            wait_mins = st.slider("Wait Time (min)", 1.0, 25.0, key="wait_mins", step=0.5)
            luxury = st.slider("Luxury & Seating (1–5)", 1.0, 5.0, key="luxury", step=0.1)

    with st.container(border=True):
        st.subheader("3. Customer Opinion & Behavior (Bag-of-Words NLP)")
        if "opinion_text" not in st.session_state:
            st.session_state["opinion_text"] = "clean tasty spicy friendly quick service"

        def apply_preset(text, temp, clean, lux, beh, wait):
            st.session_state["opinion_text"] = text
            st.session_state["temp_c"] = temp
            st.session_state["cleanliness"] = clean
            st.session_state["luxury"] = lux
            st.session_state["behavior"] = beh
            st.session_state["wait_mins"] = wait

        opinion = st.text_area(
            "Customer opinion",
            key="opinion_text",
            height=78,
            label_visibility="collapsed",
        )
        p1, p2, p3 = st.columns(3)
        p1.button(
            "Family Dinner",
            width="stretch",
            on_click=apply_preset,
            args=("clean tasty crispy spicy luxury ac cozy friendly fast", 26.0, 4.8, 4.6, 4.7, 4.0),
        )
        p2.button(
            "Walk-out Risk",
            width="stretch",
            on_click=apply_preset,
            args=("dirty smelly slow rude crowded expensive cold oily bad", 39.0, 1.5, 1.4, 1.8, 18.0),
        )
        p3.button(
            "Student Rush",
            width="stretch",
            on_click=apply_preset,
            args=("hot fresh good tasty wait noisy small", 33.0, 3.2, 2.5, 3.6, 10.0),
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
p_knn, _, _ = mp.predict_knn(bundle["Xs"], bundle["y"], bundle["spends"], bundle["profits"], x_std)
p_ens = (p_log + p_nb + p_knn) / 3.0

sp_ridge = max(0.0, bundle["sp_mean"] + sum(w * xi for w, xi in zip(bundle["ridge_sp"], x_std)))
pr_ridge = max(0.0, bundle["pr_mean"] + sum(w * xi for w, xi in zip(bundle["ridge_pr"], x_std)))

basket_spend = sum(mp.MENU[i]["price"] for i in selected if i in mp.MENU)
basket_profit = sum(mp.MENU[i]["price"] - mp.MENU[i]["cost"] for i in selected if i in mp.MENU)
token_set = set(re.findall(r"[a-z]+", opinion.lower()))
matched_words = [w for w in mp.VOCAB if w in token_set]

with right:
    with st.container(border=True):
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
            height=230,
        )

    with st.container(border=True):
        st.markdown("**Bag-of-Words Tokens Detected**")
        if matched_words:
            st.write(" ".join(f"`{w}`" for w in matched_words))
        else:
            st.caption("Try: clean, tasty, spicy, crispy, luxury, ac, slow, dirty, rude, oily")

    with st.container(border=True):
        st.markdown("**Live Input Feature Vector**")
        st.code(
            f"[temp={temp_c}, clean={cleanliness}, luxury={luxury}, behavior={behavior}, wait={wait_mins}, bow_matched={len(matched_words)}, items={len(selected)}]",
            language="text",
        )
