"""
NeuroAlert - stroke risk model training script (scikit-learn)

Trains and compares two classifiers on de-identified tabular stroke records,
saves the best model, and writes evaluation metrics to models/metrics.json.

Usage:
    python train_model.py --data data/healthcare-dataset-stroke-data.csv
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Features match Section 6.1 of the NeuroAlert logbook
NUMERIC = ["age", "avg_glucose_level", "bmi"]
CATEGORICAL = ["gender", "hypertension", "heart_disease", "smoking_status"]
TARGET = "stroke"
RANDOM_STATE = 42


def build_pipeline(model):
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", categorical_pipe, CATEGORICAL),
    ])
    return Pipeline([("prep", preprocess), ("model", model)])


def evaluate(pipe, X_test, y_test):
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
    }


def main(data_path):
    df = pd.read_csv(data_path)
    df = df[NUMERIC + CATEGORICAL + [TARGET]]
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]

    # Stratified split keeps the rare stroke cases in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.34, stratify=y, random_state=RANDOM_STATE)

    candidates = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced",
            min_samples_leaf=5, random_state=RANDOM_STATE),
    }

    results = {}
    fitted = {}
    for name, model in candidates.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)
        results[name] = evaluate(pipe, X_test, y_test)
        fitted[name] = pipe

    print(f"{'Model':<22}{'Acc':>8}{'Prec':>8}{'Recall':>8}{'F1':>8}{'ROC-AUC':>9}")
    for name, m in results.items():
        print(f"{name:<22}{m['accuracy']:>8}{m['precision']:>8}"
              f"{m['recall']:>8}{m['f1']:>8}{m['roc_auc']:>9}")

    # Recall is the team's success measure (Section 2.4), so pick by recall,
    # breaking ties with ROC-AUC
    best_name = max(results, key=lambda k: (results[k]["recall"], results[k]["roc_auc"]))
    print(f"\nSaved model: {best_name}")

    Path("models").mkdir(exist_ok=True)
    joblib.dump(fitted[best_name], "models/neuroalert_model.joblib")
    with open("models/metrics.json", "w") as f:
        json.dump({"best_model": best_name, "results": results,
                   "test_size": len(y_test), "stroke_cases_in_test": int(y_test.sum())},
                  f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/healthcare-dataset-stroke-data.csv")
    main(parser.parse_args().data)
