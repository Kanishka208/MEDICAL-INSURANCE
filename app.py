"""
Medical Insurance Cost Prediction — Interactive Web App
Models: Linear Regression, Decision Tree, Random Forest
Run with: streamlit run app.py

Design: "The Card" — the page is built around the shape of an insurance
card/EOB (explanation-of-benefits) statement: a mono-spaced number field,
a perforated-edge card mockup, and a muted clinical palette instead of a
generic pastel gradient.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Premium Estimator",
    page_icon="+",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# DESIGN TOKENS
# ------------------------------------------------------------
# Color   base #F5F7F5 (pale clinical sage) · surface #FFFFFF
#         ink #1E2A24 (deep forest charcoal) · line #DCE4DE
#         primary #2F6F5E (deep teal, "clinical calm")
#         highlight #D97A3F (muted clay — used ONLY for the single
#         best-model badge and the hero number, nowhere else)
# Type    display: 'Fraunces' (serif, editorial) — headlines only
#         body: 'Inter' — everything else
#         mono: 'IBM Plex Mono' — every number on the page
# Layout  hero = insurance-card mockup · numbered 3-step flow in the
#         sidebar because the workflow genuinely is sequential
# Signature  the perforated "estimate card" that reappears at the
#            hero and at the final prediction result
# ============================================================
matplotlib.rcParams["font.family"] = "sans-serif"

INK = "#1E2A24"
LINE = "#DCE4DE"
PRIMARY = "#2F6F5E"
PRIMARY_DARK = "#204A3F"
HIGHLIGHT = "#D97A3F"
BASE = "#F5F7F5"
SURFACE = "#FFFFFF"
MUTED = "#5C6B63"

MODEL_COLORS = {
    "Linear Regression": "#7FA79A",
    "Decision Tree": "#B8CFC5",
    "Random Forest": "#2F6F5E",
}

INR = "\u20B9"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
    color: {INK};
}}

.stApp {{
    background: {BASE};
}}

/* kill default streamlit top padding so the hero sits high */
.block-container {{
    padding-top: 2rem;
    max-width: 1120px;
}}

h1, h2, h3 {{
    font-family: 'Fraunces', serif;
    color: {INK} !important;
    letter-spacing: -0.01em;
}}

.eyebrow {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: {PRIMARY};
    font-weight: 600;
}}

/* ---------------- HERO ---------------- */
.hero-wrap {{
    display: flex;
    gap: 48px;
    align-items: center;
    padding: 8px 0 36px 0;
    border-bottom: 1px solid {LINE};
    margin-bottom: 32px;
    flex-wrap: wrap;
}}
.hero-copy {{
    flex: 1 1 380px;
    min-width: 300px;
}}
.hero-copy h1 {{
    font-size: 2.6rem;
    line-height: 1.12;
    margin: 10px 0 14px 0;
    font-weight: 600;
}}
.hero-copy p {{
    color: {MUTED};
    font-size: 1.02rem;
    line-height: 1.55;
    max-width: 46ch;
}}

/* the signature element: perforated estimate card */
.est-card {{
    flex: 0 0 320px;
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 14px;
    padding: 26px 26px 22px 26px;
    position: relative;
    box-shadow: 0 10px 30px rgba(30, 42, 36, 0.06);
}}
.est-card::before, .est-card::after {{
    content: "";
    position: absolute;
    width: 22px;
    height: 22px;
    background: {BASE};
    border-radius: 50%;
    top: 50%;
    transform: translateY(-50%);
}}
.est-card::before {{ left: -11px; }}
.est-card::after {{ right: -11px; }}
.est-card-row {{
    display: flex;
    justify-content: space-between;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    color: {MUTED};
    padding: 7px 0;
    border-bottom: 1px dashed {LINE};
}}
.est-card-row:last-of-type {{ border-bottom: none; }}
.est-card-row b {{ color: {INK}; font-weight: 600; }}
.est-headline {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 2.1rem;
    font-weight: 600;
    color: {HIGHLIGHT};
    margin: 14px 0 4px 0;
    letter-spacing: -0.02em;
}}
.est-caption {{
    font-size: 0.72rem;
    color: {MUTED};
    text-transform: uppercase;
    letter-spacing: 0.08em;
}}

/* ---------------- CARDS / SECTIONS ---------------- */
.panel {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 14px;
    padding: 24px 26px;
    margin-bottom: 20px;
}}
.stat-panel {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-top: 3px solid {PRIMARY};
    border-radius: 12px;
    padding: 18px 20px;
}}
.stat-panel.is-best {{
    border-top: 3px solid {HIGHLIGHT};
}}
.stat-panel h4 {{
    font-family: 'Inter', sans-serif;
    font-size: 0.95rem;
    font-weight: 600;
    margin: 0 0 10px 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
}}
.stat-panel .metric-row {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.85rem;
    color: {MUTED};
    display: flex;
    justify-content: space-between;
    padding: 4px 0;
}}
.stat-panel .metric-row b {{
    color: {INK};
}}
.badge {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 0.06em;
    background: {HIGHLIGHT};
    color: white;
    padding: 3px 9px;
    border-radius: 999px;
    text-transform: uppercase;
}}

.result-card {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 14px;
    padding: 34px;
    text-align: center;
    max-width: 420px;
    margin: 0 auto;
    box-shadow: 0 10px 30px rgba(30, 42, 36, 0.06);
}}
.result-card .est-headline {{ font-size: 2.6rem; }}

/* ---------------- SIDEBAR ---------------- */
section[data-testid="stSidebar"] {{
    background: {PRIMARY_DARK};
    border-right: none;
}}
section[data-testid="stSidebar"] * {{
    color: #E7EFEA !important;
}}
section[data-testid="stSidebar"] .eyebrow {{
    color: #9FCBBB;
}}
.step-item {{
    display: flex;
    gap: 12px;
    padding: 10px 0;
    border-bottom: 1px solid rgba(255,255,255,0.10);
}}
.step-num {{
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 600;
    color: #9FCBBB;
    min-width: 20px;
}}
.step-item.done .step-num {{ color: {HIGHLIGHT}; }}
.step-label {{ font-size: 0.86rem; line-height: 1.3; }}

/* ---------------- TABS ---------------- */
.stTabs [data-baseweb="tab-list"] {{
    gap: 2px;
    border-bottom: 1px solid {LINE};
}}
.stTabs [data-baseweb="tab"] {{
    background: transparent;
    border-radius: 0;
    padding: 10px 4px;
    margin-right: 28px;
    color: {MUTED};
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
    letter-spacing: 0.04em;
}}
.stTabs [aria-selected="true"] {{
    color: {PRIMARY} !important;
    border-bottom: 2px solid {PRIMARY} !important;
    font-weight: 600;
}}

/* ---------------- BUTTONS ---------------- */
.stButton>button {{
    background: {PRIMARY};
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.55em 1.5em;
    font-weight: 600;
    font-size: 0.9rem;
}}
.stButton>button:hover {{
    background: {PRIMARY_DARK};
    color: white;
}}

/* dataframe corners */
[data-testid="stDataFrame"] {{
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid {LINE};
}}

hr {{ border-top: 1px solid {LINE}; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def fmt_inr(value):
    """Format a number as Indian Rupees with lakh/crore-style commas."""
    try:
        value = float(value)
    except Exception:
        return str(value)
    is_negative = value < 0
    value = abs(value)
    s = f"{value:,.2f}"
    integer_part, decimal_part = s.split(".")
    integer_part = integer_part.replace(",", "")
    if len(integer_part) > 3:
        last3 = integer_part[-3:]
        rest = integer_part[:-3]
        rest_grouped = ""
        while len(rest) > 2:
            rest_grouped = "," + rest[-2:] + rest_grouped
            rest = rest[:-2]
        rest_grouped = rest + rest_grouped
        integer_part = rest_grouped + "," + last3
    result = f"{INR}{integer_part}.{decimal_part}"
    return f"-{result}" if is_negative else result


# ============================================================
# SIDEBAR — DATA INPUT + STEP TRACKER
# ============================================================
st.sidebar.markdown("<div class='eyebrow'>Premium Estimator</div>", unsafe_allow_html=True)
st.sidebar.markdown("### Workflow")

trained_flag = st.session_state.get("trained", False)
steps = [
    ("1", "Load a dataset", True),
    ("2", "Train the three models", trained_flag),
    ("3", "Estimate a cost", trained_flag),
]
step_html = ""
for num, label, done in steps:
    cls = "step-item done" if done else "step-item"
    step_html += f"<div class='{cls}'><span class='step-num'>{num}</span><span class='step-label'>{label}</span></div>"
st.sidebar.markdown(step_html, unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown("<div class='eyebrow'>Data source</div>", unsafe_allow_html=True)
data_source = st.sidebar.radio(
    "Data source", ["Use sample dataset", "Upload my own CSV"], index=0, label_visibility="collapsed"
)

uploaded_file = None
if data_source == "Upload my own CSV":
    uploaded_file = st.sidebar.file_uploader("Upload insurance.csv", type=["csv"], label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.markdown("<div class='eyebrow'>Training settings</div>", unsafe_allow_html=True)
test_size = st.sidebar.slider("Test set size (%)", 10, 40, 20, step=5) / 100
random_state = st.sidebar.number_input("Random seed", value=42, step=1)
dt_depth = st.sidebar.slider("Decision Tree max depth", 2, 30, 15)
rf_trees = st.sidebar.slider("Random Forest — number of trees", 50, 300, 100, step=10)
rf_depth = st.sidebar.slider("Random Forest max depth", 2, 30, 15)


# ============================================================
# LOAD DATA
# ============================================================
@st.cache_data
def load_sample_data():
    rng = np.random.default_rng(42)
    n = 1000
    age = rng.integers(18, 65, n)
    sex = rng.choice(["male", "female"], n)
    bmi = rng.normal(30, 6, n).clip(15, 55)
    children = rng.integers(0, 5, n)
    smoker = rng.choice(["yes", "no"], n, p=[0.2, 0.8])
    region = rng.choice(["southeast", "southwest", "northeast", "northwest"], n)

    base = 250 * age + 300 * bmi + 400 * children
    smoker_effect = np.where(smoker == "yes", 20000, 0)
    noise = rng.normal(0, 2000, n)
    charges = (base + smoker_effect + noise).clip(1000, None)

    return pd.DataFrame(
        {
            "age": age,
            "sex": sex,
            "bmi": np.round(bmi, 1),
            "children": children,
            "smoker": smoker,
            "region": region,
            "charges": np.round(charges, 2),
        }
    )


if data_source == "Upload my own CSV" and uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    data_label = uploaded_file.name
else:
    df = load_sample_data()
    data_label = "synthetic sample data"


def preprocess(data: pd.DataFrame):
    data = data.copy().dropna()
    target_columns = ["charges", "cost", "price", "medical_cost", "insurance_cost", "premium"]
    target_col = None
    for col in target_columns:
        match = [c for c in data.columns if c.lower() == col.lower()]
        if match:
            target_col = match[0]
            break
    if target_col is None:
        target_col = data.columns[-1]

    X = data.drop(columns=[target_col])
    y = data[target_col]

    encoders = {}
    categorical_cols = X.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le

    return X, y, target_col, encoders


X, y, target_col, encoders = preprocess(df)

# ============================================================
# HERO
# ============================================================
sample_row = df.iloc[0]
hero_target_val = sample_row[target_col] if target_col in sample_row else y.iloc[0]

hero_html = f"""
<div class="hero-wrap">
  <div class="hero-copy">
    <div class="eyebrow">Medical Insurance &middot; ML Capstone</div>
    <h1>Know the number<br>before the bill does.</h1>
    <p>Three models — Linear Regression, Decision Tree, and Random Forest — trained
    side by side on {df.shape[0]:,} records, so you can see not just a prediction,
    but which method actually earns your trust.</p>
  </div>
  <div class="est-card">
    <div class="eyebrow" style="color:{MUTED};">Sample record</div>
    <div class="est-card-row"><span>Age</span><b>{sample_row.get('age', '—')}</b></div>
    <div class="est-card-row"><span>BMI</span><b>{sample_row.get('bmi', '—')}</b></div>
    <div class="est-card-row"><span>Children</span><b>{sample_row.get('children', '—')}</b></div>
    <div class="est-card-row"><span>Smoker</span><b>{sample_row.get('smoker', '—')}</b></div>
    <div class="est-headline">{fmt_inr(hero_target_val)}</div>
    <div class="est-caption">Actual {target_col}</div>
  </div>
</div>
"""
st.markdown(hero_html, unsafe_allow_html=True)

st.markdown(
    f"<div class='eyebrow'>Currently using</div>"
    f"<p style='margin-top:2px; color:{MUTED};'><b style='color:{INK};'>{data_label}</b> "
    f"&nbsp;·&nbsp; {df.shape[0]} rows &nbsp;·&nbsp; {df.shape[1]} columns</p>",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["01 · EXPLORE DATA", "02 · TRAIN & COMPARE", "03 · ESTIMATE YOUR COST"])

# ============================================================
# TAB 1 — DATA OVERVIEW
# ============================================================
with tab1:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("#### Preview")
    st.dataframe(df.head(20), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("#### Summary statistics")
        st.dataframe(df.describe(include="all").transpose(), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown(f"#### Distribution of `{target_col}`")
        fig, ax = plt.subplots(figsize=(6, 4.0))
        fig.patch.set_alpha(0)
        ax.hist(df[target_col].dropna(), bins=25, color=MODEL_COLORS["Random Forest"], edgecolor="white")
        ax.set_xlabel(target_col)
        ax.set_ylabel("Frequency")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# TAB 2 — TRAIN & COMPARE MODELS
# ============================================================
with tab2:
    if "trained" not in st.session_state:
        st.session_state.trained = False

    train_clicked = st.button("Train all three models")
    if train_clicked:
        st.session_state.trained = True

    if st.session_state.trained:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=int(random_state)
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        results = {}

        with st.spinner("Training Linear Regression..."):
            model_lr = LinearRegression()
            model_lr.fit(X_train_scaled, y_train)
            y_pred_lr = model_lr.predict(X_test_scaled)
            results["Linear Regression"] = {
                "r2": r2_score(y_test, y_pred_lr),
                "rmse": np.sqrt(mean_squared_error(y_test, y_pred_lr)),
                "mae": mean_absolute_error(y_test, y_pred_lr),
                "y_pred": y_pred_lr,
                "model": model_lr,
            }

        with st.spinner("Training Decision Tree..."):
            model_dt = DecisionTreeRegressor(random_state=int(random_state), max_depth=dt_depth)
            model_dt.fit(X_train, y_train)
            y_pred_dt = model_dt.predict(X_test)
            results["Decision Tree"] = {
                "r2": r2_score(y_test, y_pred_dt),
                "rmse": np.sqrt(mean_squared_error(y_test, y_pred_dt)),
                "mae": mean_absolute_error(y_test, y_pred_dt),
                "y_pred": y_pred_dt,
                "model": model_dt,
            }

        with st.spinner("Training Random Forest..."):
            model_rf = RandomForestRegressor(
                n_estimators=rf_trees, random_state=int(random_state), max_depth=rf_depth, n_jobs=-1
            )
            model_rf.fit(X_train, y_train)
            y_pred_rf = model_rf.predict(X_test)
            results["Random Forest"] = {
                "r2": r2_score(y_test, y_pred_rf),
                "rmse": np.sqrt(mean_squared_error(y_test, y_pred_rf)),
                "mae": mean_absolute_error(y_test, y_pred_rf),
                "y_pred": y_pred_rf,
                "model": model_rf,
            }

        best_model_name = max(results, key=lambda m: results[m]["r2"])

        st.session_state.results = results
        st.session_state.best_model_name = best_model_name
        st.session_state.scaler = scaler
        st.session_state.X_test = X_test
        st.session_state.y_test = y_test
        st.session_state.feature_names = list(X.columns)

        st.markdown(
            f"<p style='color:{MUTED};'>Best performer: <b style='color:{INK};'>{best_model_name}</b> "
            f"&mdash; highest R&sup2; on the held-out test set.</p>",
            unsafe_allow_html=True,
        )

        st.markdown("#### Test results")
        cols = st.columns(3)
        for i, model_name in enumerate(results.keys()):
            with cols[i]:
                is_best = model_name == best_model_name
                badge = "<span class='badge'>Best</span>" if is_best else ""
                panel_cls = "stat-panel is-best" if is_best else "stat-panel"
                st.markdown(
                    f"<div class='{panel_cls}'>"
                    f"<h4>{model_name}{badge}</h4>"
                    f"<div class='metric-row'><span>R&sup2;</span><b>{results[model_name]['r2']:.4f}</b></div>"
                    f"<div class='metric-row'><span>RMSE</span><b>{fmt_inr(results[model_name]['rmse'])}</b></div>"
                    f"<div class='metric-row'><span>MAE</span><b>{fmt_inr(results[model_name]['mae'])}</b></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("#### Model performance comparison")
        model_names = list(results.keys())
        r2_scores = [results[m]["r2"] for m in model_names]
        rmse_scores = [results[m]["rmse"] for m in model_names]
        mae_scores = [results[m]["mae"] for m in model_names]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.0))
        fig.patch.set_alpha(0)
        colors = [HIGHLIGHT if m == best_model_name else MODEL_COLORS[m] for m in model_names]

        for ax, scores, label, fmt in zip(
            axes,
            [r2_scores, rmse_scores, mae_scores],
            ["R\u00b2 score (higher is better)", "RMSE (lower is better)", "MAE (lower is better)"],
            ["{:.4f}", INR + "{:,.0f}", INR + "{:,.0f}"],
        ):
            ax.bar(model_names, scores, color=colors, alpha=0.95, edgecolor="white")
            ax.set_title(label, fontsize=10.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
            for i, v in enumerate(scores):
                ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=8.5)

        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("#### Actual vs. predicted, per model")
        pred_cols = st.columns(3)
        for i, model_name in enumerate(model_names):
            with pred_cols[i]:
                fig, ax = plt.subplots(figsize=(5, 4.0))
                fig.patch.set_alpha(0)
                ax.scatter(
                    y_test, results[model_name]["y_pred"], alpha=0.55, s=30,
                    color=colors[i], edgecolor="white",
                )
                lims = [y_test.min(), y_test.max()]
                ax.plot(lims, lims, "--", color=HIGHLIGHT, lw=1.6, label="Perfect prediction")
                ax.set_xlabel("Actual")
                ax.set_ylabel("Predicted")
                ax.set_title(model_name, fontsize=10.5)
                ax.spines[["top", "right"]].set_visible(False)
                ax.legend(fontsize=7.5)
                plt.tight_layout()
                st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown(f"#### Residual analysis — {best_model_name}")
        residuals = y_test - results[best_model_name]["y_pred"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
        fig.patch.set_alpha(0)

        axes[0].scatter(results[best_model_name]["y_pred"], residuals, alpha=0.55, s=30, color=PRIMARY, edgecolor="white")
        axes[0].axhline(y=0, color=HIGHLIGHT, linestyle="--", lw=1.6)
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("Residual")
        axes[0].set_title("Residuals vs. predicted values", fontsize=10.5)
        axes[0].spines[["top", "right"]].set_visible(False)

        axes[1].hist(residuals, bins=20, color=PRIMARY, edgecolor="white", alpha=0.9)
        axes[1].axvline(x=0, color=HIGHLIGHT, linestyle="--", lw=1.6, label="Zero error")
        axes[1].set_xlabel("Residual")
        axes[1].set_ylabel("Frequency")
        axes[1].set_title("Distribution of residuals", fontsize=10.5)
        axes[1].spines[["top", "right"]].set_visible(False)
        axes[1].legend(fontsize=8.5)

        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("#### Random Forest — feature importance")
        importance_df = pd.DataFrame(
            {"Feature": X.columns, "Importance": results["Random Forest"]["model"].feature_importances_}
        ).sort_values("Importance", ascending=True)

        fig, ax = plt.subplots(figsize=(9, 4.6))
        fig.patch.set_alpha(0)
        ax.barh(importance_df["Feature"], importance_df["Importance"], color=PRIMARY, edgecolor="white")
        ax.set_xlabel("Importance score")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.markdown(
            f"<div class='panel' style='color:{MUTED};'>Press <b style='color:{INK};'>Train all three models</b> "
            f"to run Linear Regression, Decision Tree, and Random Forest on the current dataset.</div>",
            unsafe_allow_html=True,
        )

# ============================================================
# TAB 3 — PREDICT MY COST
# ============================================================
with tab3:
    if not st.session_state.get("trained", False):
        st.markdown(
            f"<div class='panel' style='color:{MUTED};'>Train the models in "
            f"<b style='color:{INK};'>02 &middot; Train &amp; Compare</b> first — this tab needs a fitted model "
            f"to generate an estimate.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("#### Enter details")
        model_choice = st.selectbox(
            "Model to use for prediction",
            list(st.session_state.results.keys()),
            index=list(st.session_state.results.keys()).index(st.session_state.best_model_name),
        )

        input_data = {}
        input_cols = st.columns(3)
        original_categorical_cols = list(encoders.keys())

        for i, col in enumerate(st.session_state.feature_names):
            with input_cols[i % 3]:
                if col in original_categorical_cols:
                    options = list(encoders[col].classes_)
                    choice = st.selectbox(col, options, key=f"input_{col}")
                    input_data[col] = encoders[col].transform([choice])[0]
                else:
                    col_min = float(X[col].min())
                    col_max = float(X[col].max())
                    col_mean = float(X[col].mean())
                    input_data[col] = st.number_input(
                        col, min_value=col_min, max_value=col_max * 2 if col_max > 0 else 100.0,
                        value=col_mean, key=f"input_{col}"
                    )

        predict_clicked = st.button("Estimate cost")
        st.markdown("</div>", unsafe_allow_html=True)

        if predict_clicked:
            input_df = pd.DataFrame([input_data])[st.session_state.feature_names]
            model = st.session_state.results[model_choice]["model"]

            if model_choice == "Linear Regression":
                input_scaled = st.session_state.scaler.transform(input_df)
                prediction = model.predict(input_scaled)[0]
            else:
                prediction = model.predict(input_df)[0]

            rows_html = ""
            for col in st.session_state.feature_names:
                display_val = input_data[col]
                if col in original_categorical_cols:
                    display_val = encoders[col].inverse_transform([int(display_val)])[0]
                rows_html += f"<div class='est-card-row'><span>{col}</span><b>{display_val}</b></div>"

            st.markdown(
                f"<div class='result-card'>"
                f"<div class='eyebrow'>Estimated {target_col}</div>"
                f"{rows_html}"
                f"<div class='est-headline'>{fmt_inr(prediction)}</div>"
                f"<div class='est-caption'>via {model_choice}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
