# AAPL 2023: predict if tomorrow's close is up or down
# usage: python train.py
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

df = pd.read_csv("data/AAPL.csv", parse_dates=["Date"]).set_index("Date")
close, vol = df["Adj Close"], df["Volume"]


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).rolling(n).mean()
    down = -d.clip(upper=0).rolling(n).mean()
    return 100 - 100 / (1 + up / down)


# features only use today and earlier
feat = pd.DataFrame(index=df.index)
for k in [1, 2, 3, 5]:
    feat[f"ret_{k}d"] = close.pct_change(k)
for n in [5, 10, 20]:
    feat[f"close_vs_ma{n}"] = close / close.rolling(n).mean() - 1
feat["volatility_10d"] = close.pct_change().rolling(10).std()
feat["rsi_14"] = rsi(close)
feat["volume_vs_avg20"] = vol / vol.rolling(20).mean() - 1
feat["high_low_range"] = (df["High"] - df["Low"]) / df["Close"]

# target: 1 if next day's close is higher
target = (close.shift(-1) > close).astype(int)

data = feat.assign(target=target).loc["2023"].dropna()
data = data.iloc[:-1]  # last day of 2023 has no next day in the file
X, y = data.drop(columns="target"), data["target"]
print(f"{len(data)} trading days in 2023, up days: {y.mean():.1%}")

# time split: train Jan-Sep, test Oct-Dec (no shuffling, the model never sees the future)
train_idx = X.index < "2023-10-01"
X_train, X_test, y_train, y_test = X[train_idx], X[~train_idx], y[train_idx], y[~train_idx]
print(f"train {len(X_train)} days, test {len(X_test)} days")

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss"),
}

results = {}
majority = int(y_train.mean() >= 0.5)
base_pred = np.full(len(y_test), majority)
results["Baseline (always predict the majority class)"] = {
    "accuracy": round(accuracy_score(y_test, base_pred), 4),
    "macro_f1": round(f1_score(y_test, base_pred, average="macro"), 4),
}

for name, m in models.items():
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    results[name] = {"accuracy": round(accuracy_score(y_test, pred), 4),
                     "macro_f1": round(f1_score(y_test, pred, average="macro"), 4)}

for k, v in results.items():
    print(f"{k:48s} acc {v['accuracy']:.3f}  macro f1 {v['macro_f1']:.3f}")
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

# confusion matrix + report for XGBoost on the Oct-Dec test set
xgb = models["XGBoost"]
pred = xgb.predict(X_test)
report = classification_report(y_test, pred, target_names=["Down", "Up"], zero_division=0)
print(report)
with open("classification_report.txt", "w") as f:
    f.write(report)

cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Down", "Up"], yticklabels=["Down", "Up"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("XGBoost - AAPL test set (Oct-Dec)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)

# feature importance
imp = pd.Series(xgb.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(6, 4))
imp.plot.barh()
plt.title("XGBoost feature importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)

# price chart with the train/test split
plt.figure(figsize=(9, 4))
c = close.loc["2023"]
plt.plot(c.index, c.values)
plt.axvline(pd.Timestamp("2023-10-01"), color="red", linestyle="--", label="train | test")
plt.title("AAPL adjusted close")
plt.ylabel("USD")
plt.legend()
plt.tight_layout()
plt.savefig("aapl_price.png", dpi=120)
