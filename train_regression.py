"""
train_regression.py
-------------------
- Loads tourism_complete from SQLite
- Builds regression dataset (predict Rating)
- Exports regression_dataset.csv + model_comparison.csv + best_model.joblib + regression_report.md

Models compared (3):
1) Ridge
2) RandomForestRegressor
3) HistGradientBoostingRegressor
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
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor


@dataclass
class Config:
    db_path: str = os.environ.get("TOURISM_DB_PATH", os.path.join(os.path.dirname(__file__), "tourism.db"))
    table: str = "tourism_complete"
    out_dir: str = os.environ.get("TOURISM_REG_DIR", os.path.join(os.path.dirname(__file__), "exports", "regression"))
    target: str = "Rating"
    test_size: float = 0.2
    random_state: int = 42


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


def build_dataset(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["Rating"].notna()].copy()
    return d[FEATURES + ["Rating"]].copy()


def make_preprocessor() -> ColumnTransformer:
    num_cols = ["VisitYear", "VisitMonth"]
    cat_cols = [c for c in FEATURES if c not in num_cols]

    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])

    # Version-safe OneHotEncoder
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", ohe),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        sparse_threshold=0.0,  # ALWAYS makes output dense
    )


def eval_reg(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(mean_squared_error(y_true, y_pred) ** 0.5)
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def train_and_compare(cfg: Config) -> Tuple[pd.DataFrame, str]:
    os.makedirs(cfg.out_dir, exist_ok=True)

    df = load_from_sqlite(cfg)
    data = build_dataset(df)

    dataset_path = os.path.join(cfg.out_dir, "regression_dataset.csv")
    data.to_csv(dataset_path, index=False)

    X = data[FEATURES].copy()
    y = data[cfg.target].astype(float).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.random_state
    )

    pre = make_preprocessor()

    candidates = {
        "Ridge": Ridge(alpha=1.0, random_state=cfg.random_state),
        "RandomForest": RandomForestRegressor(n_estimators=350, random_state=cfg.random_state, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=cfg.random_state),
    }

    rows = []
    fitted = {}

    for name, model in candidates.items():
        pipe = Pipeline([("pre", pre), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({"Model": name, **eval_reg(y_test, pred)})
        fitted[name] = pipe

    results = pd.DataFrame(rows).sort_values(by=["RMSE", "MAE"], ascending=True)

    comparison_path = os.path.join(cfg.out_dir, "model_comparison.csv")
    results.to_csv(comparison_path, index=False)

    best_name = results.iloc[0]["Model"]
    model_path = os.path.join(cfg.out_dir, "best_model.joblib")
    joblib.dump(fitted[best_name], model_path)

    report_path = os.path.join(cfg.out_dir, "regression_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Regression Training Report\n\n")
        f.write(f"- Dataset: {os.path.basename(dataset_path)}\n")
        f.write(f"- Target: {cfg.target}\n")
        f.write(f"- Features: {', '.join(FEATURES)}\n\n")
        f.write("## Model Comparison (Test Set)\n\n")
        f.write(results.to_markdown(index=False))
        f.write("\n\n")
        f.write(f"## Best Model\n- **{best_name}** (lowest RMSE)\n")
        f.write(f"- Saved: {os.path.basename(model_path)}\n")

    print("✅ Regression complete:", report_path)
    return results, report_path


def main():
    cfg = Config()
    train_and_compare(cfg)


if __name__ == "__main__":
    main()