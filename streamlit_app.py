"""Streamlit app: predict a food price spike next month.

Run:  streamlit run streamlit_app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="Food Price Spike Predictor", page_icon="🌾", layout="wide")


@st.cache_data
def load_data():
    pq = BASE / "food_price_dataset_2016_2022_labeled.parquet"
    if pq.exists():
        df = pd.read_parquet(pq)
    else:
        df = pd.read_csv(BASE / "food_price_dataset_2016_2022_labeled.csv")
        df["month"] = pd.to_datetime(df["month"])
    if not pd.api.types.is_datetime64_any_dtype(df["month"]):
        df["month"] = pd.to_datetime(df["month"])
    return df


@st.cache_resource
def load_bundle():
    return joblib.load(BASE / "spike_models.joblib")


df = load_data()
bundle = load_bundle()
models = bundle["models"]
thresholds = bundle["thresholds"]
features = bundle["features"]

st.title("🌾 Food Price Spike Predictor")
st.write("Pick a country, commodity, market and month. The app predicts if the price will spike next month.")
st.caption(
    "A spike means the 6-month inflation goes more than one standard deviation above "
    "the normal level of that series (its last 36 months)."
)

# ------------------------------------------------------------------ inputs
sub = df
c1, c2, c3 = st.columns(3)
with c1:
    country = st.selectbox("Country", sorted(sub["country_name"].unique()))
    sub = sub[sub["country_name"] == country]
    commodity = st.selectbox("Commodity", sorted(sub["commodity"].unique()))
    sub = sub[sub["commodity"] == commodity]
with c2:
    admin1 = st.selectbox("District", sorted(sub["admin1"].unique()))
    sub = sub[sub["admin1"] == admin1]
    market = st.selectbox("Market", sorted(sub["market"].unique()))
    sub = sub[sub["market"] == market]
with c3:
    unit = st.selectbox("Unit", sorted(sub["unit"].unique()))
    sub = sub[sub["unit"] == unit]
    variant = st.selectbox("Variety", sorted(sub["commodity_variant"].unique()))
    sub = sub[sub["commodity_variant"] == variant]

months = sorted(sub["month"].unique())
month = st.selectbox("Month", months, index=len(months) - 1, format_func=lambda m: m.strftime("%b %Y"))

row = sub[sub["month"] == month].iloc[0]
month_label = month.strftime("%b %Y")
next_label = (month + pd.offsets.MonthBegin(1)).strftime("%b %Y")

# ------------------------------------------------------------------ prediction
X = row[features].to_frame().T
results = []
for name, model in models.items():
    prob = float(model.predict_proba(X)[0, 1])
    thr = thresholds[name]
    results.append({
        "Model": name,
        "Spike probability": round(prob, 3),
        "Threshold": thr,
        "Prediction": "Spike" if prob >= thr else "No spike",
    })
res = pd.DataFrame(results)
n_spike = int((res["Prediction"] == "Spike").sum())

st.subheader(f"Prediction for {next_label}")
if n_spike == len(res):
    st.error(f"**Likely spike.** All 3 models predict a price spike in {next_label}.")
elif n_spike == 0:
    st.success(f"**No spike expected.** No model predicts a price spike in {next_label}.")
else:
    st.warning(f"**Models disagree.** {n_spike} of 3 models predict a price spike in {next_label}.")

st.dataframe(res, hide_index=True, width="stretch")

# ------------------------------------------------------------------ context
left, right = st.columns([1, 2])
with left:
    st.markdown(f"**Values for {month_label}**")
    info = pd.DataFrame({
        "Value": [
            f"{row['price']:,.1f} {row['currency']} per {row['unit']}",
            f"{row['ret'] * 100:.1f}%",
            f"{row['yoy6'] * 100:.1f}%",
            f"{row['spike_thr'] * 100:.1f}%",
            f"{row['yoy6_z']:.2f}",
        ]
    }, index=["Price", "Change in last month", "6-month inflation", "Spike threshold", "How unusual (z-score)"])
    st.dataframe(info, width="stretch")
with right:
    hist = sub[sub["month"] <= month].sort_values("month").tail(36).copy()
    hist["Price"] = hist["price"]
    st.markdown(f"**Price history, last {len(hist)} months** ({row['currency']} per {row['unit']})")
    st.line_chart(hist.set_index("month")[["Price"]])

# ------------------------------------------------------------------ check
with st.expander("Check: what really happened next month?"):
    actual = "Spike" if row["spike_next"] == 1 else "No spike"
    st.write(f"True answer for {next_label}: **{actual}**")
    if month < pd.Timestamp("2022-12-01"):
        st.caption("This month is in the training period (Jun 2018 – Nov 2022). The models saw this row during training.")
    else:
        st.caption("This month is in the test period (Jan – Nov 2023). The models did not see this row during training.")

with st.expander("Model quality on the 2023 test set"):
    st.dataframe(bundle["test_metrics"], width="stretch")
    st.caption("Models are trained on Jun 2018 – Nov 2022 and tested on Jan – Nov 2023.")
