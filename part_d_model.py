import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def load_part_d_feature_table(
    features_path="outputs/subscriber_features.csv",
):
    """Load the ordered Part B subscriber feature table for churn modeling.

    Return the CSV rows exactly as stored: do not sort, shuffle, or reset their
    order. The fixed Part D split and every expected metric depend on this
    subscriber-ID order.

    1. Read outputs/subscriber_features.csv.
    2. Confirm it has 2,388 rows and the churned target column.
    3. Preserve subscriber_id for later score output, but do not model on it.
    4. Do not drop leakage columns here; the leakage scan needs them later.
    5. Return the untouched DataFrame.
    """
    feature_table = pd.read_csv(features_path)
    if len(feature_table) != 2388 or "churned" not in feature_table.columns:
        raise ValueError("Expected 2,388 feature rows with a churned column")
    return feature_table


def prepare_clean_churn_features(feature_table):
    """Build the fixed clean feature matrix and churn target for Part D.

    Return X, y, and subscriber_ids. X must contain the nine allowed numeric
    candidates plus one-hot-encoded line and contract features, for 12 numeric
    columns after encoding. Do not include cancellation_reason or
    retention_offer_declined in this clean feature matrix.

    1. Preserve feature_table row order and extract subscriber_id separately.
    2. Select exactly these numeric candidates:
       tenure_months, monthly_charges_inr, support_calls_30d, autopay,
       tickets_90d, avg_resolution_hours, high_priority_tickets,
       usage_change_pct, usage_3m_avg_gb.
    3. Fill empty tickets_90d and high_priority_tickets with 0 before any
       encoding or split, because an empty count means no ticket.
    4. Leave avg_resolution_hours missing; its 642 missing values must later be
       imputed by a median imputer fitted only on training data.
    5. Add the categorical line and contract columns.
    6. Call pd.get_dummies(..., columns=["line", "contract"], drop_first=True)
       before the split, then convert the result to float.
    7. Extract churned as y.
    8. Assert X has 12 columns and contains no leakage columns.
    9. Return X, y, subscriber_ids.
    """

    df = feature_table.copy()
    subscriber_ids = df["subscriber_id"].copy()

    numeric_cols = [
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

    work = df[numeric_cols + ["line", "contract"]].copy()
    for col in numeric_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    # Fill ticket counts with 0; avg_resolution_hours remains train-imputed.
    work["tickets_90d"] = work["tickets_90d"].fillna(0)
    work["high_priority_tickets"] = work["high_priority_tickets"].fillna(0)

    X = pd.get_dummies(work, columns=["line", "contract"], drop_first=True).astype(
        float
    )
    y = pd.to_numeric(df["churned"], errors="raise").astype(int)

    forbidden = {"cancellation_reason", "retention_offer_declined"}
    assert X.shape[1] == 12, f"Expected 12 columns, got {X.shape[1]}"
    assert not any(any(bad in col for bad in forbidden) for col in X.columns), (
        f"Leakage column found in {list(X.columns)}"
    )

    return X, y, subscriber_ids


def create_fixed_churn_train_test_split(X, y):
    """Create the required deterministic stratified Part D train/test split.

    Return X_train, X_test, y_train, and y_test using the exact split settings.
    Do not fit an imputer, scaler, encoder, or resampler in this function.

    1. Call train_test_split with test_size=0.2.
    2. Set random_state=42.
    3. Set stratify=y.
    4. Return the four split objects unchanged.
    5. Expected counts: 1,910 training rows, 478 test rows, 265 training
       churners, and 66 test churners.
    """
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def calculate_lazy_baseline(y_train, y_test):
    """Calculate the no-churn-prediction baseline on the fixed test set.

    Return the train/test row and churner counts plus lazy_accuracy and
    lazy_recall. The lazy model predicts 0 for every test subscriber.

    1. Count train_rows, test_rows, train_churners, and test_churners.
    2. Create a prediction vector of zeros with the same length as y_test.
    3. Calculate accuracy and recall against y_test.
    4. Return a JSON-serializable dictionary.
    5. Expected lazy_accuracy is about 0.8619 and lazy_recall is 0.
    """
    y_train_arr = np.asarray(y_train, dtype=int)
    y_test_arr = np.asarray(y_test, dtype=int)
    lazy_preds = np.zeros_like(y_test_arr)
    return {
        "train_rows": int(len(y_train_arr)),
        "test_rows": int(len(y_test_arr)),
        "train_churners": int(y_train_arr.sum()),
        "test_churners": int(y_test_arr.sum()),
        "lazy_accuracy": float(accuracy_score(y_test_arr, lazy_preds)),
        "lazy_recall": float(recall_score(y_test_arr, lazy_preds, zero_division=0)),
    }


def write_split_and_baseline_report(
    split_summary, path="outputs/split_and_baseline.json"
):
    """Write outputs/split_and_baseline.json from measured split results.

    Write the initial six keys from calculate_lazy_baseline(). Later, after the
    SMOTE comparison, main() will add smote_train_rows and smote_train_churners
    before rewriting this same file.

    1. Create outputs/ if needed.
    2. Serialize numeric values as native Python int or float values.
    3. Write JSON with indent=2.
    4. Do not hard-code any acceptance number.
    """
    os.makedirs("outputs", exist_ok=True)
    serialized = {
        k: int(v) if isinstance(v, (int, np.integer)) else float(v)
        for k, v in split_summary.items()
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serialized, f, indent=2)
    return serialized


def _build_logistic_pipeline(class_weight=None):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight=class_weight,
                    random_state=42,
                ),
            ),
        ]
    )


def _extract_leak_indicators(df):
    declined = (
        pd.to_numeric(df["retention_offer_declined"], errors="coerce")
        .fillna(0)
        .astype(float)
    )
    reason_non_empty = (
        df["cancellation_reason"].fillna("").astype(str).str.strip() != ""
    ).astype(float)
    return declined, reason_non_empty


def calculate_direction_free_leakage_scan(feature_table):
    """Measure direction-free single-feature AUC for clean and leak candidates."""
    df = feature_table.copy()
    y = pd.to_numeric(df["churned"], errors="raise").astype(int).to_numpy()

    numeric_candidates = [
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
    declined, reason_ind = _extract_leak_indicators(df)

    scan_specs = [
        (col, pd.to_numeric(df[col], errors="coerce")) for col in numeric_candidates
    ] + [
        ("retention_offer_declined", declined),
        ("cancellation_reason", reason_ind),
    ]

    rows = []
    for feat_name, series in scan_specs:
        vals = series.copy()
        if feat_name in ("tickets_90d", "high_priority_tickets"):
            vals = vals.fillna(0.0)
        elif feat_name == "avg_resolution_hours":
            vals = vals.fillna(vals.median())
        raw_auc = float(roc_auc_score(y, vals.to_numpy(dtype=float)))
        auc = max(raw_auc, 1.0 - raw_auc)
        rows.append(
            {
                "feature": feat_name,
                "single_feature_auc": auc,
                "flagged": bool(auc >= 0.90),
            }
        )

    return pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])


def compare_clean_and_leak_logistic_models(
    X_train,
    X_test,
    y_train,
    y_test,
    feature_table,
):
    """Compare clean and intentionally leaked logistic-regression models."""
    declined, reason_ind = _extract_leak_indicators(feature_table)

    X_train_leaks = X_train.copy()
    X_train_leaks["retention_offer_declined"] = declined.loc[X_train.index].to_numpy()
    X_train_leaks["cancellation_reason"] = reason_ind.loc[X_train.index].to_numpy()

    X_test_leaks = X_test.copy()
    X_test_leaks["retention_offer_declined"] = declined.loc[X_test.index].to_numpy()
    X_test_leaks["cancellation_reason"] = reason_ind.loc[X_test.index].to_numpy()

    rows = []
    for variant, X_tr, X_te in [
        ("clean", X_train, X_test),
        ("with_leaks", X_train_leaks, X_test_leaks),
    ]:
        pipe = _build_logistic_pipeline()
        pipe.fit(X_tr, y_train)
        probs = pipe.predict_proba(X_te)[:, 1]
        abs_coefs = np.abs(pipe.named_steps["clf"].coef_[0])
        max_idx = int(np.argmax(abs_coefs))
        other_coefs = np.delete(abs_coefs, max_idx)
        rows.append(
            {
                "variant": variant,
                "test_auc": float(roc_auc_score(y_test, probs)),
                "largest_abs_coefficient": float(abs_coefs[max_idx]),
                "median_abs_other_coefficients": float(np.median(other_coefs)),
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "variant",
            "test_auc",
            "largest_abs_coefficient",
            "median_abs_other_coefficients",
        ],
    )


def compare_model_families_with_cross_validation(X_train, y_train):
    """Cross-validate the 16 required Part D model configurations."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    registry = [
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        (
            "dt_entropy_d4",
            DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42),
        ),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=42)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=42)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42)),
        (
            "gb_lr0.1",
            GradientBoostingClassifier(
                learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42
            ),
        ),
        (
            "gb_lr0.5",
            GradientBoostingClassifier(
                learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42
            ),
        ),
    ]

    rows = []
    for name, estimator in registry:
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", estimator),
            ]
        )
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        auc_mean = float(np.mean(scores["test_roc_auc"]))
        auc_std = float(np.std(scores["test_roc_auc"], ddof=1))
        rows.append(
            {
                "model": name,
                "cv_f1_mean": float(np.mean(scores["test_f1"])),
                "cv_f1_std": float(np.std(scores["test_f1"], ddof=1)),
                "cv_auc_mean": auc_mean,
                "cv_auc_std": auc_std,
                "cv_auc_low": auc_mean - 2.0 * auc_std,
                "cv_auc_high": auc_mean + 2.0 * auc_std,
                "cv_accuracy_mean": float(np.mean(scores["test_accuracy"])),
                "train_accuracy_mean": float(np.mean(scores["train_accuracy"])),
                "fit_seconds_mean": float(np.mean(scores["fit_time"])),
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "model",
            "cv_f1_mean",
            "cv_f1_std",
            "cv_auc_mean",
            "cv_auc_std",
            "cv_auc_low",
            "cv_auc_high",
            "cv_accuracy_mean",
            "train_accuracy_mean",
            "fit_seconds_mean",
        ],
    )


def compare_imbalance_strategies(X_train, X_test, y_train, y_test):
    """Compare uncorrected, class-weighted, and SMOTE logistic regression."""
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_test_scaled = scaler.transform(imputer.transform(X_test))

    clf_none = LogisticRegression(max_iter=1000, random_state=42)
    clf_none.fit(X_train_scaled, y_train)

    clf_bal = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42
    )
    clf_bal.fit(X_train_scaled, y_train)

    smote = SMOTE(random_state=42)
    X_smote, y_smote = smote.fit_resample(X_train_scaled, y_train)
    clf_smote = LogisticRegression(max_iter=1000, random_state=42)
    clf_smote.fit(X_smote, y_smote)

    smote_counts = {
        "smote_train_rows": int(len(y_smote)),
        "smote_train_churners": int(np.sum(y_smote)),
    }

    rows = []
    for strategy, clf in [
        ("none", clf_none),
        ("class_weight_balanced", clf_bal),
        ("smote", clf_smote),
    ]:
        probs = clf.predict_proba(X_test_scaled)[:, 1]
        preds = (probs >= 0.5).astype(int)
        rows.append(
            {
                "strategy": strategy,
                "accuracy": float(accuracy_score(y_test, preds)),
                "precision": float(precision_score(y_test, preds, zero_division=0)),
                "recall": float(recall_score(y_test, preds, zero_division=0)),
                "f1": float(f1_score(y_test, preds, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, probs)),
            }
        )

    imbalance_df = pd.DataFrame(
        rows,
        columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"],
    )
    return imbalance_df, smote_counts


def calculate_inr_outreach_thresholds(y_test, churn_probabilities):
    """Evaluate the 13 fixed outreach thresholds using INR net value."""
    y_arr = np.asarray(y_test, dtype=int)
    probs = np.asarray(churn_probabilities, dtype=float)
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]

    rows = []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        _, fp, fn, tp = confusion_matrix(y_arr, preds, labels=[0, 1]).ravel()
        net_val = float(tp * 0.35 * 4800 - (tp + fp) * 500)
        rows.append(
            {
                "threshold": t,
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "precision": float(precision_score(y_arr, preds, zero_division=0)),
                "recall": float(recall_score(y_arr, preds, zero_division=0)),
                "f1": float(f1_score(y_arr, preds, zero_division=0)),
                "net_value_inr": net_val,
            }
        )

    threshold_table = pd.DataFrame(
        rows,
        columns=[
            "threshold",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1",
            "net_value_inr",
        ],
    )

    best_net_row = threshold_table.loc[threshold_table["net_value_inr"].idxmax()]
    max_f1 = threshold_table["f1"].max()
    best_f1_row = (
        threshold_table[threshold_table["f1"] == max_f1]
        .sort_values("threshold", ascending=True)
        .iloc[0]
    )

    chosen_summary = {
        "threshold": float(best_net_row["threshold"]),
        "net_value_inr": float(best_net_row["net_value_inr"]),
        "f1_optimal_threshold": float(best_f1_row["threshold"]),
        "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
    }
    return threshold_table, chosen_summary


def extract_clean_logistic_coefficients(X_train, y_train):
    """Fit the clean logistic pipeline and return 12 standardized coefficients."""
    pipe = _build_logistic_pipeline()
    pipe.fit(X_train, y_train)
    coefs = pipe.named_steps["clf"].coef_[0]
    return pd.DataFrame(
        {
            "feature": list(X_train.columns),
            "coefficient": [float(c) for c in coefs],
        },
        columns=["feature", "coefficient"],
    )


def generate_out_of_fold_churn_scores(X, y, subscriber_ids, chosen_threshold):
    """Generate leakage-safe probabilities, risk bands, and band summaries."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe = _build_logistic_pipeline()
    oof_probs_raw = cross_val_predict(
        pipe,
        X,
        y,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    oof_probs_rounded = np.round(oof_probs_raw, 4)

    def _assign_band(prob):
        if prob >= chosen_threshold:
            return "High"
        if prob >= chosen_threshold / 2.0:
            return "Medium"
        return "Low"

    bands = [_assign_band(float(p)) for p in oof_probs_rounded]
    churn_scores = pd.DataFrame(
        {
            "subscriber_id": subscriber_ids.to_numpy(),
            "churn_probability": oof_probs_rounded,
            "risk_band": bands,
        },
        columns=["subscriber_id", "churn_probability", "risk_band"],
    )

    y_arr = np.asarray(y, dtype=int)
    band_series = pd.Series(bands)
    rows_per_band = {
        band: int((band_series == band).sum()) for band in ["High", "Medium", "Low"]
    }
    churn_rate_per_band = {
        band: float(y_arr[band_series == band].mean())
        if rows_per_band[band] > 0
        else 0.0
        for band in ["High", "Medium", "Low"]
    }

    churn_scores_summary = {
        "oof_roc_auc": float(roc_auc_score(y_arr, oof_probs_raw)),
        "threshold": float(chosen_threshold),
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    return churn_scores, churn_scores_summary


def main():
    os.makedirs("outputs", exist_ok=True)

    # Stage 1: Load feature table in file order, build clean matrix, split, and lazy baseline
    feature_table = load_part_d_feature_table()
    X, y, subscriber_ids = prepare_clean_churn_features(feature_table)
    X_train, X_test, y_train, y_test = create_fixed_churn_train_test_split(X, y)

    split_summary = calculate_lazy_baseline(y_train, y_test)
    write_split_and_baseline_report(split_summary)

    # Stage 2: Leakage scan and clean vs. leaked logistic comparison
    leakage_scan = calculate_direction_free_leakage_scan(feature_table)
    leakage_scan.to_csv("outputs/leakage_scan.csv", index=False)

    leakage_comp = compare_clean_and_leak_logistic_models(
        X_train, X_test, y_train, y_test, feature_table
    )
    leakage_comp.to_csv("outputs/leakage_model_comparison.csv", index=False)

    # Stage 3: 16-model 5-fold stratified CV comparison
    model_comp = compare_model_families_with_cross_validation(X_train, y_train)
    model_comp.to_csv("outputs/model_comparison.csv", index=False)

    # Stage 4: Imbalance strategies + rewrite split_and_baseline.json with SMOTE counts
    imbalance_df, smote_counts = compare_imbalance_strategies(
        X_train, X_test, y_train, y_test
    )
    imbalance_df.to_csv("outputs/imbalance_comparison.csv", index=False)
    split_summary.update(smote_counts)
    write_split_and_baseline_report(split_summary)

    # Stage 5: Cost-sensitive INR threshold optimization on test split
    clean_pipe = _build_logistic_pipeline()
    clean_pipe.fit(X_train, y_train)
    test_probs = clean_pipe.predict_proba(X_test)[:, 1]
    threshold_table, chosen_summary = calculate_inr_outreach_thresholds(
        y_test, test_probs
    )
    threshold_table.to_csv("outputs/threshold_table.csv", index=False)
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen_summary, f, indent=2)

    # Stage 6: Standardized LR coefficients and out-of-fold churn scores
    coef_df = extract_clean_logistic_coefficients(X_train, y_train)
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    churn_scores, churn_scores_summary = generate_out_of_fold_churn_scores(
        X, y, subscriber_ids, chosen_summary["threshold"]
    )
    churn_scores.to_csv("outputs/churn_scores.csv", index=False)
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(churn_scores_summary, f, indent=2)

    print(f"X.shape: {X.shape}")
    print(json.dumps(split_summary, indent=2))
    print(json.dumps(chosen_summary, indent=2))
    print(json.dumps(churn_scores_summary, indent=2))


if __name__ == "__main__":
    main()
