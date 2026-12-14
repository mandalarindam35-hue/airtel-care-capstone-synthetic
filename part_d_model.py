import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

OUT_DIR = Path("outputs")
FEATURES_PATH = OUT_DIR / "subscriber_features.csv"

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CAT_CANDIDATES = ["line", "contract"]
CANDIDATES = NUMERIC_CANDIDATES + CAT_CANDIDATES
TARGET_COL = "churned"
RANDOM_STATE = 42


def load_and_prepare():
    # Read in file order (by subscriber_id); do not sort or shuffle
    df = pd.read_csv(FEATURES_PATH)
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    X = pd.get_dummies(
        df[CANDIDATES], columns=CAT_CANDIDATES, drop_first=True
    ).astype(float)
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    return df, X, y, X_train, X_test, y_train, y_test


def task2_leakage_hunt(df, X_train, X_test, y_train, y_test):
    # Single-feature direction-free ROC-AUC on all 2,388 rows (11 features)
    scan_cols = NUMERIC_CANDIDATES + ["retention_offer_declined", "cancellation_reason"]
    y_all = df[TARGET_COL].astype(int)
    rows = []

    for col in scan_cols:
        if col == "cancellation_reason":
            vals = df[col].fillna("").astype(str).str.strip().ne("").astype(float)
        else:
            vals = df[col].astype(float).copy()
            if col == "avg_resolution_hours":
                vals = vals.fillna(vals.median())

        auc = roc_auc_score(y_all, vals)
        sf_auc = max(auc, 1.0 - auc)
        rows.append({
            "feature": col,
            "single_feature_auc": round(float(sf_auc), 4),
            "flagged": bool(sf_auc >= 0.90),
        })

    leak_df = pd.DataFrame(rows)
    leak_df.to_csv(OUT_DIR / "leakage_scan.csv", index=False)

    # Compare LR on clean vs clean + 2 leaks
    leak_extra = pd.DataFrame({
        "retention_offer_declined": df["retention_offer_declined"].astype(float),
        "cancellation_reason_present": (
            df["cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(float)
        ),
    }, index=df.index)

    X_train_leak = pd.concat([X_train, leak_extra.loc[X_train.index]], axis=1)
    X_test_leak = pd.concat([X_test, leak_extra.loc[X_test.index]], axis=1)

    comp_rows = []
    for variant, Xtr, Xte in [
        ("clean", X_train, X_test),
        ("with_leaks", X_train_leak, X_test_leak),
    ]:
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        )
        pipe.fit(Xtr, y_train)
        prob = pipe.predict_proba(Xte)[:, 1]
        test_auc = roc_auc_score(y_test, prob)
        abs_coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
        max_idx = int(np.argmax(abs_coefs))
        largest = float(abs_coefs[max_idx])
        others = np.delete(abs_coefs, max_idx)
        median_others = float(np.median(others))

        comp_rows.append({
            "variant": variant,
            "test_auc": round(float(test_auc), 4),
            "largest_abs_coefficient": round(largest, 4),
            "median_abs_other_coefficients": round(median_others, 4),
        })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "leakage_model_comparison.csv", index=False)
    return leak_df, comp_df


def task3_model_comparison(X_train, y_train):
    models = [
        ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=RANDOM_STATE)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=RANDOM_STATE)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=RANDOM_STATE)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=RANDOM_STATE)),
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for name, clf in models:
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            clf,
        )
        res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        f1_mean = float(np.mean(res["test_f1"]))
        f1_std = float(np.std(res["test_f1"], ddof=1))
        auc_mean = float(np.mean(res["test_roc_auc"]))
        auc_std = float(np.std(res["test_roc_auc"], ddof=1))

        rows.append({
            "model": name,
            "cv_f1_mean": round(f1_mean, 4),
            "cv_f1_std": round(f1_std, 4),
            "cv_auc_mean": round(auc_mean, 4),
            "cv_auc_std": round(auc_std, 4),
            "cv_auc_low": round(auc_mean - 2 * auc_std, 4),
            "cv_auc_high": round(auc_mean + 2 * auc_std, 4),
            "cv_accuracy_mean": round(float(np.mean(res["test_accuracy"])), 4),
            "train_accuracy_mean": round(float(np.mean(res["train_accuracy"])), 4),
            "fit_seconds_mean": round(float(np.mean(res["fit_time"])), 4),
        })

    mc_df = pd.DataFrame(rows)
    mc_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    return mc_df


def task4_imbalance(X_train, X_test, y_train, y_test):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_tr_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_te_scaled = scaler.transform(imputer.transform(X_test))

    X_smote, y_smote = SMOTE(random_state=RANDOM_STATE).fit_resample(X_tr_scaled, y_train)

    configs = [
        ("none", X_tr_scaled, y_train, LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("class_weight_balanced", X_tr_scaled, y_train, LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ("smote", X_smote, y_smote, LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ]

    rows = []
    for strategy, Xtr, ytr, clf in configs:
        clf.fit(Xtr, ytr)
        prob = clf.predict_proba(X_te_scaled)[:, 1]
        pred = (prob >= 0.5).astype(int)
        rows.append({
            "strategy": strategy,
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
        })

    imb_df = pd.DataFrame(rows)
    imb_df.to_csv(OUT_DIR / "imbalance_comparison.csv", index=False)
    return imb_df, int(len(y_smote)), int(np.sum(y_smote))


def task5_thresholds(lr_pipe, X_test, y_test):
    prob = lr_pipe.predict_proba(X_test)[:, 1]
    y_true = y_test.to_numpy()
    rows = []

    for thr in np.round(np.arange(0.10, 0.71, 0.05), 2):
        pred = (prob >= thr).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        prec = precision_score(y_true, pred, zero_division=0)
        rec = recall_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)
        net_val = tp * 0.35 * 4800 - (tp + fp) * 500

        rows.append({
            "threshold": float(thr),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "net_value_inr": round(float(net_val), 2),
        })

    thr_df = pd.DataFrame(rows)
    thr_df.to_csv(OUT_DIR / "threshold_table.csv", index=False)

    best_net_row = thr_df.loc[thr_df["net_value_inr"].idxmax()]
    max_f1 = thr_df["f1"].max()
    best_f1_row = thr_df[thr_df["f1"] == max_f1].sort_values("threshold").iloc[0]

    chosen = {
        "threshold": float(best_net_row["threshold"]),
        "net_value_inr": float(best_net_row["net_value_inr"]),
        "f1_optimal_threshold": float(best_f1_row["threshold"]),
        "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
    }
    with open(OUT_DIR / "chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)

    return thr_df, chosen


def task6_coefficients_and_scores(df, X, y, lr_pipe, chosen_threshold):
    # Coefficients from LR fitted on training rows (standardised features)
    coefs = lr_pipe.named_steps["logisticregression"].coef_[0]
    coef_df = pd.DataFrame({
        "feature": X.columns.tolist(),
        "coefficient": np.round(coefs, 4),
    })
    coef_df.to_csv(OUT_DIR / "lr_coefficients.csv", index=False)

    oof_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = cross_val_predict(oof_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_probs_rounded = np.round(oof_probs, 4)

    T = chosen_threshold["threshold"]
    bands = np.where(
        oof_probs_rounded >= T,
        "High",
        np.where(oof_probs_rounded >= T / 2.0, "Medium", "Low"),
    )

    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": oof_probs_rounded,
        "risk_band": bands,
    })
    scores_df.to_csv(OUT_DIR / "churn_scores.csv", index=False)

    tmp = scores_df.assign(churned=y.to_numpy())
    rows_per_band = {b: int((tmp["risk_band"] == b).sum()) for b in ["High", "Medium", "Low"]}
    churn_rate_per_band = {
        b: round(float(tmp.loc[tmp["risk_band"] == b, "churned"].mean()), 4)
        for b in ["High", "Medium", "Low"]
    }

    summary = {
        "oof_roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
        "threshold": T,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open(OUT_DIR / "churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return coef_df, scores_df, summary


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, X, y, X_train, X_test, y_train, y_test = load_and_prepare()

    # Task 1 baseline metrics
    lazy_pred = np.zeros(len(y_test), dtype=int)
    split_baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_pred)), 4),
        "lazy_recall": round(float(recall_score(y_test, lazy_pred, zero_division=0)), 4),
    }

    leak_df, leak_comp_df = task2_leakage_hunt(df, X_train, X_test, y_train, y_test)

    mc_df = task3_model_comparison(X_train, y_train)

    imb_df, smote_rows, smote_churners = task4_imbalance(X_train, X_test, y_train, y_test)
    split_baseline["smote_train_rows"] = smote_rows
    split_baseline["smote_train_churners"] = smote_churners
    with open(OUT_DIR / "split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_baseline, f, indent=2)

    lr_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    )
    lr_pipe.fit(X_train, y_train)

    thr_df, chosen = task5_thresholds(lr_pipe, X_test, y_test)

    coef_df, scores_df, summary = task6_coefficients_and_scores(df, X, y, lr_pipe, chosen)
    calls = thr_df["tp"] + thr_df["fp"]
    double_net = thr_df["tp"] * 0.35 * 4800 - calls * 1000
    winner = double_net.idxmax()
    gap = chosen["net_value_inr"] - chosen["net_value_at_f1_optimal_inr"]
    print(f"F1 choice costs INR {gap:,.0f}")
    print(f"At INR 1,000 per call, T = {thr_df.loc[winner, 'threshold']:.2f}")
    print(f"Best expected net value = INR {double_net.loc[winner]:,.0f}")

    print("=== Split & Baseline ===")
    print(json.dumps(split_baseline, indent=2))
    print("\n=== Leakage Model Comparison ===")
    print(leak_comp_df.to_string(index=False))
    print("\n=== Top 5 Models by CV AUC ===")
    print(mc_df.sort_values("cv_auc_mean", ascending=False).head(5)[["model", "cv_f1_mean", "cv_auc_mean", "train_accuracy_mean"]].to_string(index=False))
    print("\n=== Imbalance Comparison ===")
    print(imb_df.to_string(index=False))
    print("\n=== Chosen Threshold ===")
    print(json.dumps(chosen, indent=2))
    print("\n=== Churn Scores Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()