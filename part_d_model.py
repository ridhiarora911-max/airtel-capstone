import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("outputs/subscriber_features.csv")
df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)

numeric = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
X = pd.get_dummies(df[numeric + ["line", "contract"]], columns=["line", "contract"],
                   drop_first=True).astype(float)
y = df["churned"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def logistic(**extra):
    return LogisticRegression(max_iter=1000, random_state=42, **extra)


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# Leakage scan
leaks = pd.DataFrame({"retention_offer_declined": df["retention_offer_declined"],
                      "cancellation_reason": df["cancellation_reason"].notna().astype(int)})
scan = pd.concat([df[numeric], leaks], axis=1)
scan["avg_resolution_hours"] = scan["avg_resolution_hours"].fillna(scan["avg_resolution_hours"].median())
rows = []
for col in scan.columns:
    a = roc_auc_score(y, scan[col])
    auc = max(a, 1 - a)
    rows.append((col, auc, auc >= 0.90))
leak_scan = pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])
leak_scan.to_csv("outputs/leakage_scan.csv", index=False)

rows = []
X_leaky = pd.concat([X, leaks.astype(float)], axis=1)
for variant, data in [("clean", X), ("with_leaks", X_leaky)]:
    model = pipe(logistic()).fit(data.loc[X_train.index], y_train)
    auc = roc_auc_score(y_test, model.predict_proba(data.loc[X_test.index])[:, 1])
    coef = np.sort(np.abs(model[-1].coef_[0]))
    rows.append((variant, auc, coef[-1], np.median(coef[:-1])))
leak_models = pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                                          "median_abs_other_coefficients"])
leak_models.to_csv("outputs/leakage_model_comparison.csv", index=False)

# Model comparison
models = {"lr": logistic()}
for k in [3, 5, 7, 9, 11]:
    models[f"knn_k{k}"] = KNeighborsClassifier(n_neighbors=k)
models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=42)
models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=42)
models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
for n in [10, 20, 50, 100]:
    models[f"rf_{n}"] = RandomForestClassifier(n_estimators=n, random_state=42)
for rate in [0.1, 0.5]:
    models[f"gb_lr{rate}"] = GradientBoostingClassifier(learning_rate=rate, max_depth=3,
                                                        n_estimators=100, random_state=42)

cv = StratifiedKFold(5, shuffle=True, random_state=42)
rows = []
for name, model in models.items():
    s = cross_validate(pipe(model), X_train, y_train, cv=cv,
                       scoring=["f1", "roc_auc", "accuracy"], return_train_score=True)
    auc_mean, auc_std = s["test_roc_auc"].mean(), s["test_roc_auc"].std(ddof=1)
    rows.append({"model": name, "cv_f1_mean": s["test_f1"].mean(), "cv_f1_std": s["test_f1"].std(ddof=1),
                 "cv_auc_mean": auc_mean, "cv_auc_std": auc_std,
                 "cv_auc_low": auc_mean - 2 * auc_std, "cv_auc_high": auc_mean + 2 * auc_std,
                 "cv_accuracy_mean": s["test_accuracy"].mean(),
                 "train_accuracy_mean": s["train_accuracy"].mean(),
                 "fit_seconds_mean": s["fit_time"].mean()})
comparison = pd.DataFrame(rows)
comparison.to_csv("outputs/model_comparison.csv", index=False)

# Imbalance
prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
A = prep.fit_transform(X_train)
B = prep.transform(X_test)
A_smote, y_smote = SMOTE(random_state=42).fit_resample(A, y_train)
rows = []
for name, model, data, target in [("none", logistic(), A, y_train),
                                  ("class_weight_balanced", logistic(class_weight="balanced"), A, y_train),
                                  ("smote", logistic(), A_smote, y_smote)]:
    model.fit(data, target)
    pred, prob = model.predict(B), model.predict_proba(B)[:, 1]
    rows.append((name, accuracy_score(y_test, pred), precision_score(y_test, pred),
                 recall_score(y_test, pred), f1_score(y_test, pred), roc_auc_score(y_test, prob)))
imbalance = pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"])
imbalance.to_csv("outputs/imbalance_comparison.csv", index=False)

lazy = np.zeros(len(y_test))
save_json({"train_rows": len(y_train), "test_rows": len(y_test),
           "train_churners": int(y_train.sum()), "test_churners": int(y_test.sum()),
           "lazy_accuracy": round(float(accuracy_score(y_test, lazy)), 4),
           "lazy_recall": float(recall_score(y_test, lazy)),
           "smote_train_rows": len(y_smote), "smote_train_churners": int(y_smote.sum())},
          "outputs/split_and_baseline.json")

# Threshold by money
plain = pipe(logistic()).fit(X_train, y_train)
prob = plain.predict_proba(X_test)[:, 1]
rows, doubled = [], []
for i in range(13):
    t = round(0.10 + 0.05 * i, 2)
    pred = prob >= t
    tp = int((pred & (y_test == 1)).sum())
    fp = int((pred & (y_test == 0)).sum())
    fn = int((~pred & (y_test == 1)).sum())
    net = round(tp * 0.35 * 4800 - (tp + fp) * 500, 2)
    rows.append((t, tp, fp, fn, precision_score(y_test, pred, zero_division=0),
                 recall_score(y_test, pred), f1_score(y_test, pred), net))
    doubled.append((t, round(tp * 0.35 * 4800 - (tp + fp) * 1000, 2)))
table = pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall",
                                    "f1", "net_value_inr"])
table.to_csv("outputs/threshold_table.csv", index=False)
pd.DataFrame(doubled, columns=["threshold", "net_value_inr"]).to_csv(
    "outputs/threshold_doubled_cost.csv", index=False)
best = table.loc[table["net_value_inr"].idxmax()]
best_f1 = table.loc[table["f1"].round(10).idxmax()]
T = float(best["threshold"])
save_json({"threshold": T, "net_value_inr": float(best["net_value_inr"]),
           "f1_optimal_threshold": float(best_f1["threshold"]),
           "net_value_at_f1_optimal_inr": float(best_f1["net_value_inr"])},
          "outputs/chosen_threshold.json")

# Coefficients and scores
coefficients = pd.DataFrame({"feature": X.columns, "coefficient": plain[-1].coef_[0]})
coefficients.to_csv("outputs/lr_coefficients.csv", index=False)

oof = cross_val_predict(pipe(logistic()), X, y, cv=cv, method="predict_proba")[:, 1].round(4)
scores = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof})
scores["risk_band"] = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))
scores.to_csv("outputs/churn_scores.csv", index=False)
bands = ["High", "Medium", "Low"]
summary = {"oof_roc_auc": float(roc_auc_score(y, oof)), "threshold": T,
           "rows_per_band": {b: int((scores["risk_band"] == b).sum()) for b in bands},
           "churn_rate_per_band": {b: float(y[scores["risk_band"] == b].mean()) for b in bands}}
save_json(summary, "outputs/churn_scores_summary.json")

for frame in [leak_scan, leak_models,
              comparison[["model", "cv_f1_mean", "cv_auc_mean", "train_accuracy_mean"]],
              imbalance, table, coefficients]:
    print(frame.round(3).to_string(index=False))
print(summary)
rows = []
for r in imbalance.itertuples():
    tp = round(r.recall * y_test.sum())
    contacted = round(tp / r.precision)
    rows.append((r.strategy, tp, contacted, round(tp * 0.35 * 4800 - contacted * 500, 2)))
pd.DataFrame(rows, columns=["strategy", "tp", "contacted", "net_value_inr"]).to_csv(
    "outputs/imbalance_net_value.csv", index=False)