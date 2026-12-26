"""Train and export the Project 04 Titanic Decision Tree Classifier for Streamlit deployment.

This script reproduces the exact leak-free pipeline from Project 04:
- Dataset: Titanic (891 passengers, 4 features: pclass, sex, age, fare)
- Split: Stratified 80/20 split with random_state=42
- Imputation: Missing ages filled using ONLY the training-set median (28.5 yrs)
- Model: DecisionTreeClassifier(max_depth=4, random_state=42)

Outputs:
- model.joblib        : Trained scikit-learn DecisionTreeClassifier
- model_metadata.json : Feature order, evaluation metrics, and dataset statistics
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

# Keep feature order identical between training and the Streamlit app.
FEATURES = ["pclass", "sex", "age", "fare"]
TARGET = "survived"
RANDOM_STATE = 42
MAX_DEPTH = 4

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "titanic.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
METADATA_PATH = BASE_DIR / "model_metadata.json"


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Place titanic.csv inside the data/ folder."
        )
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.lower()
    required = [TARGET, *FEATURES]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")
    return df[required].copy()


def main() -> None:
    df = load_data()

    # Encode sex: male -> 0, female -> 1 (matches Project 04)
    data = df.copy()
    data["sex"] = data["sex"].map({"male": 0, "female": 1}).astype(int)

    X = data[FEATURES].copy()
    y = data[TARGET].copy()

    # Stratified split BEFORE imputation to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    train_age_median = float(X_train["age"].median())
    train_fare_median = float(X_train["fare"].median())
    X_train["age"] = X_train["age"].fillna(train_age_median)
    X_test["age"] = X_test["age"].fillna(train_age_median)

    # Baseline (most frequent class from y_train)
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_train_pred = baseline.predict(X_train)
    baseline_test_pred = baseline.predict(X_test)
    baseline_test_proba = baseline.predict_proba(X_test)[:, 1]

    # Chosen Project 04 model
    model = DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    test_proba = model.predict_proba(X_test)[:, 1]

    # Reference unconstrained tree (to document overfitting honestly)
    full_tree = DecisionTreeClassifier(max_depth=None, random_state=RANDOM_STATE)
    full_tree.fit(X_train, y_train)
    full_train_pred = full_tree.predict(X_train)
    full_test_pred = full_tree.predict(X_test)
    full_test_proba = full_tree.predict_proba(X_test)[:, 1]

    # 5-fold stratified CV on training set
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")

    cm = confusion_matrix(y_test, test_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    # Save trained model
    joblib.dump(model, MODEL_PATH)

    # Compute dataset statistics for sensible slider ranges & context
    fare_min = float(df["fare"].min())
    fare_max = float(df["fare"].max())
    age_known = df["age"].dropna()

    # Typical median fares by class (for helpful UI hints)
    median_fare_by_class = {
        str(int(k)): round(float(v), 2)
        for k, v in df.groupby("pclass")["fare"].median().items()
    }

    metadata = {
        "model_name": "DecisionTreeClassifier",
        "project": "Project 05 — Titanic Survival Interactive ML Web App",
        "features": FEATURES,
        "target": TARGET,
        "sex_encoding": {"male": 0, "female": 1},
        "hyperparameters": {
            "max_depth": MAX_DEPTH,
            "random_state": RANDOM_STATE,
            "actual_depth": int(model.get_depth()),
            "n_leaves": int(model.get_n_leaves()),
        },
        "dataset": {
            "name": "Titanic Passenger Dataset (1912)",
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "overall_survival_rate": round(float(y.mean()), 4),
            "missing_age_count": int(df["age"].isna().sum()),
            "train_age_median": round(train_age_median, 2),
            "train_fare_median": round(train_fare_median, 2),
            "age_min": round(float(age_known.min()), 2),
            "age_max": round(float(age_known.max()), 2),
            "fare_min": round(fare_min, 2),
            "fare_max": round(fare_max, 2),
            "median_fare_by_class": median_fare_by_class,
        },
        "metrics": {
            "baseline": {
                "train_accuracy": round(float(accuracy_score(y_train, baseline_train_pred)), 4),
                "test_accuracy": round(float(accuracy_score(y_test, baseline_test_pred)), 4),
                "mse_hard": round(float(mean_squared_error(y_test, baseline_test_pred)), 4),
                "mse_prob": round(float(mean_squared_error(y_test, baseline_test_proba)), 4),
                "survived_recall": round(float(recall_score(y_test, baseline_test_pred)), 4),
            },
            "decision_tree": {
                "train_accuracy": round(float(accuracy_score(y_train, train_pred)), 4),
                "test_accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
                "cv_mean": round(float(cv_scores.mean()), 4),
                "cv_std": round(float(cv_scores.std()), 4),
                "mse_hard": round(float(mean_squared_error(y_test, test_pred)), 4),
                "mse_prob": round(float(mean_squared_error(y_test, test_proba)), 4),
                "precision": round(float(precision_score(y_test, test_pred)), 4),
                "recall": round(float(recall_score(y_test, test_pred)), 4),
                "f1": round(float(f1_score(y_test, test_pred)), 4),
                "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            },
            "unconstrained_tree": {
                "depth": int(full_tree.get_depth()),
                "n_leaves": int(full_tree.get_n_leaves()),
                "train_accuracy": round(float(accuracy_score(y_train, full_train_pred)), 4),
                "test_accuracy": round(float(accuracy_score(y_test, full_test_pred)), 4),
                "mse_hard": round(float(mean_squared_error(y_test, full_test_pred)), 4),
                "mse_prob": round(float(mean_squared_error(y_test, full_test_proba)), 4),
                "survived_recall": round(float(recall_score(y_test, full_test_pred)), 4),
            },
        },
        "feature_importances": {
            feat: round(float(imp), 4)
            for feat, imp in zip(FEATURES, model.feature_importances_)
        },
        "versions": {
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    dt = metadata["metrics"]["decision_tree"]
    print(f"Saved model to    : {MODEL_PATH}")
    print(f"Saved metadata to : {METADATA_PATH}")
    print(f"Features order    : {FEATURES}")
    print(
        f"Test accuracy     : {dt['test_accuracy']*100:.2f}% "
        f"(Train: {dt['train_accuracy']*100:.2f}%, 5-Fold CV: {dt['cv_mean']*100:.2f}% +/- {dt['cv_std']*100:.2f} pp)"
    )
    print(f"Confusion matrix  : TN={tn}, FP={fp}, FN={fn}, TP={tp}")


if __name__ == "__main__":
    main()
