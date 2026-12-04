from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score

BASE = Path(__file__).parent
FEATURES = ["Year", "month_sin", "month_cos", "lag_1", "lag_12", "park_mean"]

st.set_page_config(page_title="NPS Visits Forecast", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "model_data.csv", parse_dates=["Date"])


@st.cache_resource
def load_model():
    return joblib.load(BASE / "model.joblib")


df = load_data()
model = load_model()

page = st.sidebar.radio(
    "Page",
    ["1. Data exploration", "2. Preprocessing choices",
     "3. Prediction", "4. Model evaluation"],
)
st.sidebar.caption("Data: NPS Visitor Use Statistics (irma.nps.gov/Stats)")

# ---------------- Page 1 ----------------
if page == "1. Data exploration":
    st.title("Data exploration")
    park = st.selectbox("Park unit", sorted(df["UnitCode"].unique()))
    p = df[df["UnitCode"] == park].sort_values("Date")
    st.line_chart(p.set_index("Date")["Visits"])
    c1, c2 = st.columns(2)
    c1.metric("Rows for this park", len(p))
    c2.metric("Average monthly visits", f"{p['Visits'].mean():,.0f}")
    st.subheader("Average visits by month (all parks)")
    st.bar_chart(df.groupby("Month")["Visits"].mean())

# ---------------- Page 2 ----------------
elif page == "2. Preprocessing choices":
    st.title("Preprocessing choices")
    use_log = st.checkbox("Apply log(1 + visits) transform", value=True)
    values = df["LogVisits"] if use_log else df["Visits"]
    fig, ax = plt.subplots()
    ax.hist(values, bins=60)
    ax.set_title("Distribution of the target")
    st.pyplot(fig)
    st.markdown(
        "- Only recreation visits are used.\n"
        "- Negative values and zero-visit months were removed.\n"
        "- Features: month (sin/cos), visits 1 and 12 months earlier, "
        "park average, year.\n"
        "- Time-based split: train up to 2022, test 2023 onwards."
    )

# ---------------- Page 3 ----------------
elif page == "3. Prediction":
    st.title("Predict monthly visits")
    park = st.selectbox("Park unit", sorted(df["UnitCode"].unique()))
    p = df[df["UnitCode"] == park].sort_values("Date")
    last = p.iloc[-1]
    year = st.number_input("Year", 2024, 2035, 2026)
    month = st.slider("Month", 1, 12, 7)
    lag_1 = st.number_input("Visits last month", 0, 10_000_000,
                            int(last["Visits"]))
    lag_12 = st.number_input("Visits same month last year", 0, 10_000_000,
                             int(last["Visits"]))
    row = pd.DataFrame([{
        "Year": year,
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "lag_1": np.log1p(lag_1),
        "lag_12": np.log1p(lag_12),
        "park_mean": last["park_mean"],
    }])[FEATURES]
    if st.button("Predict"):
        pred = np.expm1(model.predict(row)[0])
        st.success(f"Predicted visits: {pred:,.0f}")

# ---------------- Page 4 ----------------
else:
    st.title("Model evaluation")
    st.subheader("Model comparison (test set, 2023 onwards)")
    st.dataframe(pd.read_csv(BASE / "results.csv"))
    test = df[df["Year"] >= 2023]
    pred_log = model.predict(test[FEATURES])
    actual = np.expm1(test["LogVisits"])
    pred = np.expm1(pred_log)
    c1, c2 = st.columns(2)
    c1.metric("R2 (log scale)", f"{r2_score(test['LogVisits'], pred_log):.3f}")
    c2.metric("MAE (visits)", f"{mean_absolute_error(actual, pred):,.0f}")
    fig, ax = plt.subplots()
    ax.scatter(np.log1p(actual), pred_log, s=2, alpha=0.3)
    ax.plot([0, 15], [0, 15], color="red")
    ax.set_xlabel("Actual log visits")
    ax.set_ylabel("Predicted log visits")
    st.pyplot(fig)