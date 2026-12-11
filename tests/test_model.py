"""Model, preprocessing and explanation tests."""
import joblib
import numpy as np
import pandas as pd
import pytest

from src.evaluate import MODEL, dollar_metrics, load_split
from src.explain import _source_feature, explain
from src.preprocessing import engineer_features


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL)


@pytest.fixture(scope="module")
def split():
    return load_split()


def test_committed_model_matches_reported_metrics(model, split) -> None:
    # Guards against models/model.joblib being silently replaced (e.g. by a
    # full-data retrain) while the README still reports these numbers.
    _, X_test, _, y_test = split
    m = dollar_metrics(y_test, model.predict(X_test))
    assert m["R2"] == pytest.approx(0.9323, abs=0.001)
    assert m["RMSE_$"] == pytest.approx(19_335, abs=50)


def test_explanation_reconstructs_prediction(model, split) -> None:
    _, X_test, _, _ = split
    row = X_test.iloc[[0]]
    exp = explain(model, row)
    assert exp.log_prediction == pytest.approx(model.predict(row)[0], abs=1e-4)
    assert "Neighborhood" in exp.contributions.index          # one-hot grouped back
    assert not any(n.startswith("Neighborhood_") for n in exp.contributions.index)


def test_explain_rejects_multiple_rows(model, split) -> None:
    with pytest.raises(ValueError):
        explain(model, split[1].iloc[:2])


@pytest.mark.parametrize("name, expected", [
    ("num__GrLivArea", "GrLivArea"),
    ("cat__Neighborhood_NAmes", "Neighborhood"),
    ("cat__Condition2_Norm", "Condition2"),
    ("cat__MSZoning_C (all)", "MSZoning"),
])
def test_source_feature(name: str, expected: str) -> None:
    assert _source_feature(name, ["Condition1", "Condition2", "Neighborhood", "MSZoning"]) == expected


def test_engineer_features_derived_columns() -> None:
    raw = pd.DataFrame([{
        "FullBath": 2, "HalfBath": 1, "BsmtFullBath": 1, "BsmtHalfBath": 0,
        "OpenPorchSF": 10, "EnclosedPorch": 0, "3SsnPorch": 0, "ScreenPorch": 5, "WoodDeckSF": 20,
        "YearBuilt": 2000, "YearRemodAdd": 2005, "YrSold": 2010,
    }])
    out = engineer_features(raw).iloc[0]
    assert out["TotalBath"] == 3.5
    assert out["TotalPorchSF"] == 35
    assert (out["HouseAge"], out["RemodAge"]) == (10, 5)
    assert "YrSold" not in out.index
