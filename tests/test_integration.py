from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest


MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models/model.joblib"
)


@pytest.fixture
def production_model():

    if not MODEL_PATH.exists():
        pytest.skip("Production model is not available")

    return joblib.load(MODEL_PATH)


def test_production_model_loading(production_model):

    assert hasattr(production_model, "predict")


def test_production_model_prediction(
    production_model,
    sample_dataframe
):

    predictions = production_model.predict(sample_dataframe)

    assert predictions.shape == (1,)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_production_model_missing_values(
    production_model,
    sample_dataframe
):

    df = sample_dataframe.copy()

    df.loc[0, "bedrooms"] = np.nan
    df.loc[0, "bathrooms"] = np.nan

    predictions = production_model.predict(df)

    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_production_model_reference_prediction(
    production_model,
    sample_dataframe
):

    prediction = production_model.predict(
        sample_dataframe
    )[0]

    assert round(float(prediction), 2) == pytest.approx(
        216.64,
        abs=0.01
    )
    