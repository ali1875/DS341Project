"""Train the three models from DS341_Project_Simple.ipynb and save them for the Streamlit app.

Run:  python train_app_models.py
Output: spike_models.joblib
"""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------- feature lists
TARGET = "spike_next"

TREND = ["ret", "ret_lag1", "ret_lag2", "ret_lag3", "ret_3m", "ret_6m",
         "vol_6m", "vol_12m", "price_vs_12m", "spike_thr"]
SEASON = ["month_sin", "month_cos", "t_index"]
FX = ["fx_ret_1", "fx_ret_3", "fx_vol_6", "fx_ret_6", "fx_ret_12", "fx_abs_1",
      "fx_ret_1_l1", "fx_ret_1_l2", "fx_ret_1_l3", "fx_abs_l1"]
WEATHER = ["rain_z", "rain_z_3m", "temp_z", "rain_z_l1", "rain_z_l2",
           "temp_z_l1", "temp_z_l2", "rain_z_3m_l1"]
OWN = ["ret_l1", "ret_l2", "ret_l3", "ret_l6",
       "spike_now_l1", "spike_now_l2", "spike_now_l3", "spike_now_l6",
       "spike_thr_l1", "spike_thr_l3", "ret_max_6", "ret_min_6", "ret_std_3",
       "spike_cnt_6", "spike_cnt_12", "ret_12m_sum", "thr_rel", "thr_gap", "ret_over_thr"]
PEER = ["cc_ret_others", "cc_spike_others", "cc_ret_l1", "cc_spike_l1",
        "cty_ret_others", "cty_spike_others", "cty_ret_l1", "cty_spike_l1",
        "comm_ret_others", "comm_spike_others", "comm_ret_l1", "comm_spike_l1",
        "reg_ret_others", "reg_spike_others", "reg_ret_l1", "reg_spike_l1",
        "glob_ret", "glob_spike_share", "glob_ret_l1", "glob_spike_l1",
        "ret_vs_cc", "ret_vs_cty", "cc_spike_others_roll3", "cty_spike_others_roll3",
        "glob_spike_share_roll3", "cty_ret_others_roll3"]
NEW = ["yoy", "yoy_l1", "yoy_l2", "yoy_l3", "yoy_ma36", "yoy_sd36", "yoy_z",
       "yoy3", "yoy3_ma", "yoy3_sd", "yoy3_z", "yoy3_l1", "yoy3_l2", "yoy3_l3", "yoy3_l6", "yoy3_l12",
       "yoy6", "yoy6_ma", "yoy6_sd", "yoy6_z", "yoy6_l1", "yoy6_l2", "yoy6_l3", "yoy6_l6", "yoy6_l12",
       "sma3", "sma3_l1", "sma3_slope", "sma6", "sma6_l1", "sma6_slope",
       "sma12", "sma12_l1", "sma12_slope", "sma24", "sma24_l1", "sma24_slope",
       "sma3_sma24_gap", "sma6_sma24_gap", "z12", "z12_l1", "yoy6_thr_at_t"]
CAT = ["countryiso3", "commodity", "pricetype", "income_group", "region"]

NUM = TREND + SEASON + FX + WEATHER + OWN + PEER + NEW

# ---------------------------------------------------------------- data and split
df = pd.read_csv("food_price_dataset_2016_2022_labeled.csv")
train = df[df["month"] < "2022-12-01"].reset_index(drop=True)
test = df[df["month"] > "2022-12-01"].reset_index(drop=True)

X_train, y_train = train[NUM + CAT], train[TARGET]
X_test, y_test = test[NUM + CAT], test[TARGET]

# ---------------------------------------------------------------- preprocessing
num_scaled = Pipeline([("imputer", SimpleImputer(strategy="median")),
                       ("scaler", StandardScaler())])
num_plain = Pipeline([("imputer", SimpleImputer(strategy="median"))])
cat_pipe = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])

pre_scaled = ColumnTransformer([("num", num_scaled, NUM), ("cat", cat_pipe, CAT)])
pre_plain = ColumnTransformer([("num", num_plain, NUM), ("cat", cat_pipe, CAT)])

# ---------------------------------------------------------------- models
lr = Pipeline([("pre", pre_scaled),
               ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", C=0.1, random_state=42))])
dt = Pipeline([("pre", pre_plain),
               ("clf", DecisionTreeClassifier(max_depth=8, min_samples_leaf=100,
                                              class_weight="balanced", random_state=42))])
rf = Pipeline([("pre", pre_plain),
               ("clf", RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=15,
                                              class_weight="balanced_subsample", random_state=42, n_jobs=2))])

lr.fit(X_train, y_train)
dt.fit(X_train, y_train)
rf.fit(X_train, y_train)

models = {"Logistic Regression": lr, "Decision Tree": dt, "Random Forest": rf}
thresholds = {"Logistic Regression": 0.505, "Decision Tree": 0.722, "Random Forest": 0.567}

# ---------------------------------------------------------------- test metrics
rows = []
for name, model in models.items():
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= thresholds[name]).astype(int)
    rows.append({
        "Model": name,
        "Threshold": thresholds[name],
        "Accuracy": round(accuracy_score(y_test, pred), 3),
        "Precision": round(precision_score(y_test, pred), 3),
        "Recall": round(recall_score(y_test, pred), 3),
        "F1": round(f1_score(y_test, pred), 3),
        "PR-AUC": round(average_precision_score(y_test, prob), 3),
        "ROC-AUC": round(roc_auc_score(y_test, prob), 3),
    })
metrics = pd.DataFrame(rows).set_index("Model")
print(metrics)

bundle = {
    "models": models,
    "thresholds": thresholds,
    "features": NUM + CAT,
    "test_metrics": metrics,
    "trained_until": "2022-11",
}
joblib.dump(bundle, "spike_models.joblib")
print("Saved spike_models.joblib")

# ---------------------------------------------------------------- sanity check
key = ["country_name", "commodity", "admin1", "market", "unit", "commodity_variant", "month"]
print("Max rows per UI selection:", df.groupby(key).size().max())
print("Rows:", len(df), "| series:", df["series_id"].nunique())
