# Medical Insurance Cost Predictor — Web App

A pastel-themed, interactive Streamlit website version of your ML capstone
notebook. Trains and compares **Linear Regression**, **Decision Tree**, and
**Random Forest**, then lets you enter details to get a live cost prediction.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

## What's inside

- **Data Overview tab** — preview, summary stats, and target distribution
  chart for your dataset (or a built-in synthetic sample if you don't upload
  one).
- **Train & Compare Models tab** — trains all three models with adjustable
  test split, random seed, tree depth, and forest size (sidebar controls),
  then shows the same 6 chart types as your original script (R²/RMSE/MAE
  bars, actual-vs-predicted scatter per model, residual analysis for the
  best model, and Random Forest feature importance) — all restyled in
  pastel colors.
- **Predict My Cost tab** — a form built automatically from your dataset's
  columns; pick a model and get an instant prediction, formatted in ₹.

## Using your own data

In the sidebar, choose **"Upload my own CSV"** and upload your
`insurance.csv`. The app auto-detects the target column (`charges`, `cost`,
`price`, `medical_cost`, `insurance_cost`, `premium`, or falls back to the
last column) and label-encodes any text columns automatically, same as your
original notebook logic.

## Deploying so anyone can visit it as a website

The easiest free option is **Streamlit Community Cloud**:

1. Push this folder (`app.py`, `requirements.txt`) to a GitHub repo (e.g.
   your `Kanishka208/ML-CAPSTONE` repo, or a new one).
2. Go to https://share.streamlit.io, sign in with GitHub, click "New app",
   point it at the repo and `app.py`.
3. It will give you a public URL like
   `https://your-app-name.streamlit.app`.

Other options: Hugging Face Spaces (Streamlit SDK), Render, or Railway —
all support Streamlit apps directly from a GitHub repo with no extra config
beyond `requirements.txt`.
