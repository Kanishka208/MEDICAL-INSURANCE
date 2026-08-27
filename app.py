"""
Medical Insurance Cost Prediction — Interactive Web App
Models: Linear Regression, Decision Tree, Random Forest
Run with: streamlit run app.py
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
matplotlib.rcParams["font.family"] = "sans-serif"

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Insurance Cost Predictor",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# PASTEL THEME (custom CSS)
# ============================================================
PASTEL_CSS = """
<style>
:root {
    --lavender: #E6E0F8;
    --mint: #D6F5E3;
    --peach: #FDE2D4;
    --pink: #FBD8E3;
    --sky: #D9EEF9;
    --text-dark: #4A4453;
    --accent: #B39DDB;
    --accent-2: #F7A8B8;
}

.stApp {
    background: linear-gradient(160deg, #FBF7FF 0%, #F3FBFA 50%, #FFF8F4 100%);
}

h1, h2, h3, h4 {
    color: var(--text-dark) !important;
    font-family: 'Trebuchet MS', sans-serif;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--lavender) 0%, var(--sky) 100%);
}
section[data-testid="stSidebar"] * {
    color: var(--text-dark) !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: #FFFFFFB0;
    border: 1px solid #E8E1F5;
    padding: 16px 12px;
    border-radius: 16px;
    box-shadow: 0 4px 14px rgba(179, 157, 219, 0.15);
}

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg, var(--accent) 0%, var(--accent-2) 100%);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.6em 1.4em;
    font-weight: 600;
    box-shadow: 0 4px 10px rgba(179, 157, 219, 0.35);
}
.stButton>button:hover {
    filter: brightness(1.08);
    color: white;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    background-color: #FFFFFFA0;
    border-radius: 10px 10px 0 0;
    padding: 8px 18px;
    color: var(--text-dark);
}
.stTabs [aria-selected="true"] {
    background-color: var(--pink) !important;
    font-weight: 700;
}

/* Cards / containers */
.pastel-card {
    background: #FFFFFFB5;
    border-radius: 18px;
    padding: 22px 26px;
    margin-bottom: 18px;
    border: 1px solid #EFE7FA;
    box-shadow: 0 4px 16px rgba(179, 157, 219, 0.12);
}

.best-badge {
    display: inline-block;
    background: linear-gradient(90deg, #FFE29A, #FFB88C);
    color: #5a3e00;
    padding: 4px 14px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.85em;
}

hr {
    border-top: 1px solid #EAE2F7;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}
</style>
"""
st.markdown(PASTEL_CSS, unsafe_allow_html=True)

PASTEL_PALETTE = {
    "Linear Regression": "#A7C7E7",
    "Decision Tree": "#B5E8C4",
    "Random Forest": "#F7B7A3",
    "gold": "#FFD97D",
}

INR = "\u20B9"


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
# SIDEBAR — DATA INPUT
# ============================================================
st.sidebar.markdown("## 💊 Insurance Cost Predictor")
st.sidebar.markdown("Upload your dataset or use the built-in sample data to train and compare models.")

data_source = st.sidebar.radio(
    "Data source",
    ["Use sample dataset", "Upload my own CSV"],
    index=0,
)

uploaded_file = None
if data_source == "Upload my own CSV":
    uploaded_file = st.sidebar.file_uploader("Upload insurance.csv", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Training Settings")
test_size = st.sidebar.slider("Test set size (%)", 10, 40, 20, step=5) / 100
random_state = st.sidebar.number_input("Random seed", value=42, step=1)
dt_depth = st.sidebar.slider("Decision Tree max depth", 2, 30, 15)
rf_trees = st.sidebar.slider("Random Forest — number of trees", 50, 300, 100, step=10)
rf_depth = st.sidebar.slider("Random Forest max depth", 2, 30, 15)

st.sidebar.markdown("---")
st.sidebar.caption("Built for the ML-CAPSTONE project · Linear Regression · Decision Tree · Random Forest")


# ============================================================
# LOAD DATA
# ============================================================
@st.cache_data
def load_sample_data():
    """Generate a realistic synthetic insurance dataset if no file is provided."""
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
    data_label = "sample dataset (synthetic, for demo purposes)"

st.title("💊 Medical Insurance Cost Prediction")
st.markdown(
    f"<div class='pastel-card'>Currently using: <b>{data_label}</b> &nbsp;|&nbsp; "
    f"Rows: <b>{df.shape[0]}</b> &nbsp;|&nbsp; Columns: <b>{df.shape[1]}</b></div>",
    unsafe_allow_html=True,
)

tabs = st.tabs(["📊 Data Overview", "🧠 Train & Compare Models", "🔮 Predict My Cost"])

# ============================================================
# TAB 1 — DATA OVERVIEW
# ============================================================
with tabs[0]:
    st.markdown("### Preview of the dataset")
    st.dataframe(df.head(20), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Summary statistics")
        st.dataframe(df.describe(include="all").transpose(), use_container_width=True)
    with col2:
        target_guess_cols = ["charges", "cost", "price", "medical_cost", "insurance_cost", "premium"]
        target_col_preview = None
        for c in target_guess_cols:
            match = [x for x in df.columns if x.lower() == c.lower()]
            if match:
                target_col_preview = match[0]
                break
        if target_col_preview is None:
            target_col_preview = df.columns[-1]

        st.markdown(f"### Distribution of `{target_col_preview}`")
        fig, ax = plt.subplots(figsize=(6, 4.2))
        ax.hist(df[target_col_preview].dropna(), bins=25, color=PASTEL_PALETTE["Random Forest"], edgecolor="white")
        ax.set_xlabel(target_col_preview)
        ax.set_ylabel("Frequency")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)

# ============================================================
# PREPROCESSING (shared)
# ============================================================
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
# TAB 2 — TRAIN & COMPARE MODELS
# ============================================================
with tabs[1]:
    train_clicked = st.button("🚀 Train all 3 models", use_container_width=False)

    if "trained" not in st.session_state:
        st.session_state.trained = False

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

        # Save to session state so the Predict tab can reuse everything
        st.session_state.results = results
        st.session_state.best_model_name = best_model_name
        st.session_state.scaler = scaler
        st.session_state.X_test = X_test
        st.session_state.y_test = y_test
        st.session_state.feature_names = list(X.columns)

        st.success(f"All models trained! Best model: **{best_model_name}** 🏆")

        # -----------------------------------
        # Metrics cards
        # -----------------------------------
        st.markdown("### Test Results Summary")
        cols = st.columns(3)
        for i, model_name in enumerate(results.keys()):
            with cols[i]:
                badge = "<span class='best-badge'>⭐ BEST</span>" if model_name == best_model_name else ""
                st.markdown(
                    f"<div class='pastel-card'><h4>{model_name} {badge}</h4>"
                    f"<b>R² Score:</b> {results[model_name]['r2']:.4f}<br>"
                    f"<b>RMSE:</b> {fmt_inr(results[model_name]['rmse'])}<br>"
                    f"<b>MAE:</b> {fmt_inr(results[model_name]['mae'])}</div>",
                    unsafe_allow_html=True,
                )

        st.markdown("---")

        # -----------------------------------
        # Graph 1: Model comparison bars
        # -----------------------------------
        st.markdown("### 📈 Model Performance Comparison")
        model_names = list(results.keys())
        r2_scores = [results[m]["r2"] for m in model_names]
        rmse_scores = [results[m]["rmse"] for m in model_names]
        mae_scores = [results[m]["mae"] for m in model_names]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        fig.patch.set_alpha(0)

        colors = [PASTEL_PALETTE["gold"] if m == best_model_name else PASTEL_PALETTE[m] for m in model_names]

        for ax, scores, label, fmt in zip(
            axes,
            [r2_scores, rmse_scores, mae_scores],
            ["R² Score (Higher = Better)", "RMSE (Lower = Better)", "MAE (Lower = Better)"],
            ["{:.4f}", INR + "{:,.0f}", INR + "{:,.0f}"],
        ):
            ax.bar(model_names, scores, color=colors, alpha=0.9, edgecolor="white")
            ax.set_title(label, fontweight="bold")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.25)
            for i, v in enumerate(scores):
                ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=9)

        plt.tight_layout()
        st.pyplot(fig)

        # -----------------------------------
        # Graph 2-4: Actual vs Predicted per model
        # -----------------------------------
        st.markdown("### 🎯 Actual vs Predicted (per model)")
        pred_cols = st.columns(3)
        for i, model_name in enumerate(model_names):
            with pred_cols[i]:
                fig, ax = plt.subplots(figsize=(5, 4.2))
                fig.patch.set_alpha(0)
                ax.scatter(
                    y_test,
                    results[model_name]["y_pred"],
                    alpha=0.6,
                    s=35,
                    color=colors[i],
                    edgecolor="white",
                )
                lims = [y_test.min(), y_test.max()]
                ax.plot(lims, lims, "--", color="#C77B8E", lw=2, label="Perfect Prediction")
                ax.set_xlabel("Actual")
                ax.set_ylabel("Predicted")
                title = model_name + (" ⭐" if model_name == best_model_name else "")
                ax.set_title(title, fontweight="bold", fontsize=11)
                ax.spines[["top", "right"]].set_visible(False)
                ax.legend(fontsize=8)
                plt.tight_layout()
                st.pyplot(fig)

        # -----------------------------------
        # Graph 5: Residuals for best model
        # -----------------------------------
        st.markdown(f"### 📉 Residual Analysis — {best_model_name}")
        residuals = y_test - results[best_model_name]["y_pred"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        fig.patch.set_alpha(0)

        axes[0].scatter(results[best_model_name]["y_pred"], residuals, alpha=0.6, s=35, color="#C6A8E8", edgecolor="white")
        axes[0].axhline(y=0, color="#C77B8E", linestyle="--", lw=2)
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("Residual")
        axes[0].set_title("Residuals vs Predicted", fontweight="bold")
        axes[0].spines[["top", "right"]].set_visible(False)

        axes[1].hist(residuals, bins=20, color="#C6A8E8", edgecolor="white", alpha=0.9)
        axes[1].axvline(x=0, color="#C77B8E", linestyle="--", lw=2, label="Zero Error")
        axes[1].set_xlabel("Residual")
        axes[1].set_ylabel("Frequency")
        axes[1].set_title("Distribution of Residuals", fontweight="bold")
        axes[1].spines[["top", "right"]].set_visible(False)
        axes[1].legend()

        plt.tight_layout()
        st.pyplot(fig)

        # -----------------------------------
        # Graph 6: Feature importance (RF)
        # -----------------------------------
        st.markdown("### 🌲 Random Forest — Feature Importance")
        importance_df = pd.DataFrame(
            {"Feature": X.columns, "Importance": results["Random Forest"]["model"].feature_importances_}
        ).sort_values("Importance", ascending=True)

        fig, ax = plt.subplots(figsize=(9, 5))
        fig.patch.set_alpha(0)
        ax.barh(importance_df["Feature"], importance_df["Importance"], color=PASTEL_PALETTE["Random Forest"], edgecolor="white")
        ax.set_xlabel("Importance Score")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)

    else:
        st.info("Click **Train all 3 models** to run Linear Regression, Decision Tree, and Random Forest on your data.")

# ============================================================
# TAB 3 — PREDICT MY COST
# ============================================================
with tabs[2]:
    if not st.session_state.get("trained", False):
        st.warning("Train the models first in the **Train & Compare Models** tab, then come back here to get a live prediction.")
    else:
        st.markdown("### Enter details to estimate the insurance cost")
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

        if st.button("🔮 Predict Cost"):
            input_df = pd.DataFrame([input_data])[st.session_state.feature_names]
            model = st.session_state.results[model_choice]["model"]

            if model_choice == "Linear Regression":
                input_scaled = st.session_state.scaler.transform(input_df)
                prediction = model.predict(input_scaled)[0]
            else:
                prediction = model.predict(input_df)[0]

            st.markdown(
                f"<div class='pastel-card' style='text-align:center;'>"
                f"<h3>Estimated {target_col.title()}</h3>"
                f"<h1 style='color:#B39DDB;'>{fmt_inr(prediction)}</h1>"
                f"<p>using <b>{model_choice}</b></p></div>",
                unsafe_allow_html=True,
            )
