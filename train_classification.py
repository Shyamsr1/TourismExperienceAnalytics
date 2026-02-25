"""
train_classification.py
-----------------------
Binary classification:
HighRating = Rating >= threshold (default 4.0)

Models compared (3):
1) LogisticRegression
2) RandomForestClassifier
3) GradientBoostingClassifier
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


@dataclass
class Config:
    db_path: str = os.environ.get("TOURISM_DB_PATH", os.path.join(os.path.dirname(__file__), "tourism.db"))
    table: str = "tourism_complete"
    out_dir: str = os.environ.get("TOURISM_CLF_DIR", os.path.join(os.path.dirname(__file__), "exports", "classification"))
    test_size: float = 0.2
    random_state: int = 42
    threshold: float = 4.0


FEATURES: List[str] = [
    "VisitYear", "VisitMonth", "VisitMode",
    "AttractionType",
    "AttractionCityName", "AttractionCountry", "AttractionRegion", "AttractionContinent",
    "UserCityName", "UserCountry", "UserRegion", "UserContinent",
]


def load_from_sqlite(cfg: Config) -> pd.DataFrame:
    conn = sqlite3.connect(cfg.db_path)
    try:
        df = pd.read_sql_query(f"SELECT * FROM {cfg.table};", conn)
    finally:
        conn.close()
    df["VisitYear"] = pd.to_numeric(df["VisitYear"], errors="coerce")
    df["VisitMonth"] = pd.to_numeric(df["VisitMonth"], errors="coerce")
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    return df


def build_dataset(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    d = df[df["Rating"].notna()].copy()
    d["HighRating"] = (d["Rating"] >= threshold).astype(int)
    return d[FEATURES + ["HighRating"]].copy()


def make_preprocessor() -> ColumnTransformer:
    num_cols = ["VisitYear", "VisitMonth"]
    cat_cols = [c for c in FEATURES if c not in num_cols]

    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("ohe", OneHotEncoder(handle_unknown="ignore"))])

    return ColumnTransformer(
        transformers=[("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)],
        remainder="drop"
    )


def eval_clf(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "F1": float(f1_score(y_true, y_pred)),
        "ROC_AUC": float(roc_auc_score(y_true, y_proba)),
    }


def train_and_compare(cfg: Config) -> Tuple[pd.DataFrame, str]:
    os.makedirs(cfg.out_dir, exist_ok=True)

    df = load_from_sqlite(cfg)
    data = build_dataset(df, cfg.threshold)

    dataset_path = os.path.join(cfg.out_dir, "classification_dataset.csv")
    data.to_csv(dataset_path, index=False)

    X = data[FEATURES].copy()
    y = data["HighRating"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y
    )

    pre = make_preprocessor()

    candidates = {
        "LogisticRegression": LogisticRegression(solver='saga', max_iter=5000),
        "RandomForest": RandomForestClassifier(n_estimators=350, random_state=cfg.random_state, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=cfg.random_state),
    }

    rows = []
    fitted = {}
    reports = {}

    for name, model in candidates.items():
        pipe = Pipeline([("pre", pre), ("model", model)])
        pipe.fit(X_train, y_train)

        proba = pipe.predict_proba(X_test)[:, 1]
        pred = pipe.predict(X_test)

        rows.append({"Model": name, **eval_clf(y_test, pred, proba)})
        fitted[name] = pipe
        reports[name] = classification_report(y_test, pred, digits=4)

    results = pd.DataFrame(rows).sort_values(by=["ROC_AUC", "F1", "Accuracy"], ascending=False)

    comparison_path = os.path.join(cfg.out_dir, "model_comparison.csv")
    results.to_csv(comparison_path, index=False)

    best_name = results.iloc[0]["Model"]
    model_path = os.path.join(cfg.out_dir, "best_model.joblib")
    joblib.dump(fitted[best_name], model_path)

    report_path = os.path.join(cfg.out_dir, "classification_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Classification Training Report\n\n")
        f.write(f"- Dataset: {os.path.basename(dataset_path)}\n")
        f.write(f"- Target: HighRating (Rating >= {cfg.threshold})\n\n")
        f.write("## Model Comparison (Test Set)\n\n")
        f.write(results.to_markdown(index=False))
        f.write("\n\n")
        f.write(f"## Best Model\n- **{best_name}** (highest ROC_AUC)\n")
        f.write(f"- Saved: {os.path.basename(model_path)}\n\n")
        f.write("## Best Model Detailed Report\n\n```\n")
        f.write(reports[best_name])
        f.write("\n```\n")

    print("✅ Classification complete:", report_path)
    return results, report_path


def main():
    cfg = Config()
    train_and_compare(cfg)


if __name__ == "__main__":
    main()