"""Evaluate the committed model against baselines on the notebook-04 hold-out split.

Recreates the exact split used in notebooks 03/04 (test_size=0.2,
random_state=42) and reports metrics in dollars, so the README numbers can be
reproduced without retraining:

    python -m src.evaluate
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "train_cleaned.csv"
MODEL = ROOT / "models" / "model.joblib"
TARGET = "SalePrice"  # stored as log1p(price)
TEST_SIZE = 0.2
SEED = 42


def load_split(path: Path = DATA):
    df = pd.read_csv(path)
    X, y = df.drop(columns=TARGET), df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)


def dollar_metrics(y_log_true: pd.Series, y_log_pred: np.ndarray) -> dict[str, float]:
    true, pred = np.expm1(y_log_true), np.expm1(y_log_pred)
    return {
        "R2": r2_score(true, pred),
        "RMSE_$": float(np.sqrt(mean_squared_error(true, pred))),
        "MAE_$": mean_absolute_error(true, pred),
        "MAPE_%": 100 * mean_absolute_percentage_error(true, pred),
        "RMSE_log": float(np.sqrt(mean_squared_error(y_log_true, y_log_pred))),
    }


def _linear(model) -> Pipeline:
    def cols(X: pd.DataFrame, kind: str) -> list[str]:
        return list(X.select_dtypes(include=kind).columns)

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
         lambda X: cols(X, "number")),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="None")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         lambda X: cols(X, "object")),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def run(model_path: Path = MODEL) -> pd.DataFrame:
    X_train, X_test, y_train, y_test = load_split()
    candidates = {
        "Mean price (baseline)": _linear(DummyRegressor(strategy="mean")),
        "Linear regression": _linear(LinearRegression()),
        "Ridge (alpha=1)": _linear(Ridge(alpha=1.0)),
        "Lasso (alpha=0.001)": _linear(Lasso(alpha=0.001, max_iter=50_000)),
    }
    rows = {}
    for name, est in candidates.items():
        est.fit(X_train, y_train)
        rows[name] = dollar_metrics(y_test, est.predict(X_test))
    rows["XGBoost (committed model)"] = dollar_metrics(y_test, joblib.load(model_path).predict(X_test))
    return pd.DataFrame(rows).T


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    X_train, X_test, *_ = load_split()
    print(f"Rows: train {len(X_train)}, test {len(X_test)}")
    print(run(args.model).round({"R2": 4, "RMSE_$": 0, "MAE_$": 0, "MAPE_%": 2, "RMSE_log": 4}).to_string())


if __name__ == "__main__":
    main()
