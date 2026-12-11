"""Per-prediction explanations from XGBoost's native SHAP contributions.

Uses ``Booster.predict(..., pred_contribs=True)`` (TreeSHAP built into XGBoost)
instead of the ``shap`` package, whose TreeExplainer fails to load models saved
by xgboost 3.x (``could not convert string to float: '[1.2E1]'``).

One-hot columns are summed back to their source feature, so the user sees
"Neighborhood" rather than 25 ``Neighborhood_*`` dummies.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class Explanation:
    base_log_price: float
    contributions: pd.Series  # log-price contribution per original feature, sorted by |value|

    @property
    def log_prediction(self) -> float:
        return self.base_log_price + float(self.contributions.sum())


def _source_feature(transformed_name: str, categorical_cols: list[str]) -> str:
    """Map 'num__GrLivArea' -> 'GrLivArea', 'cat__Neighborhood_NAmes' -> 'Neighborhood'."""
    prefix, _, rest = transformed_name.partition("__")
    if prefix == "cat":
        # Longest match first, so e.g. 'Condition2_X' doesn't match 'Condition'.
        for col in sorted(categorical_cols, key=len, reverse=True):
            if rest == col or rest.startswith(f"{col}_"):
                return col
    return rest


def explain(model: Pipeline, features: pd.DataFrame) -> Explanation:
    """Explain a single-row prediction of the preprocessor + XGBRegressor pipeline."""
    if len(features) != 1:
        raise ValueError(f"explain() expects exactly one row, got {len(features)}")

    preprocessor = model.named_steps["preprocessor"]
    regressor: xgb.XGBRegressor = model.named_steps["regressor"]

    transformed = preprocessor.transform(features)
    names = list(preprocessor.get_feature_names_out())
    categorical_cols = [
        str(c) for name, _, cols in preprocessor.transformers_ if name == "cat" for c in cols
    ]

    contribs = regressor.get_booster().predict(
        xgb.DMatrix(np.asarray(transformed, dtype=float), feature_names=None),
        pred_contribs=True,
    )[0]
    per_column = pd.Series(contribs[:-1], index=names)
    grouped = per_column.groupby(
        [_source_feature(n, categorical_cols) for n in names], sort=False
    ).sum()
    grouped = grouped.reindex(grouped.abs().sort_values(ascending=False).index)
    return Explanation(base_log_price=float(contribs[-1]), contributions=grouped)
