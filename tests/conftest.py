import importlib

import joblib
import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient
from sklearn.compose import (
    ColumnTransformer,
    TransformedTargetRegressor
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights"
]

CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@pytest.fixture
def sample_listing():

    return {
        "latitude": 51.5111,
        "longitude": -0.19825,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 4.0,
        "neighbourhood_cleansed": "Kensington and Chelsea",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt"
    }


@pytest.fixture
def sample_dataframe(sample_listing):

    return pd.DataFrame([sample_listing])


@pytest.fixture(scope="session")
def test_model_path(tmp_path_factory):

    rng = np.random.default_rng(42)

    n = 100

    X = pd.DataFrame({
        "latitude": rng.uniform(51.3, 51.7, n),
        "longitude": rng.uniform(-0.3, 0.1, n),
        "accommodates": rng.integers(1, 7, n),
        "bathrooms": rng.integers(1, 3, n).astype(float),
        "bedrooms": rng.integers(1, 4, n).astype(float),
        "beds": rng.integers(1, 5, n).astype(float),
        "minimum_nights": rng.integers(1, 8, n).astype(float),
        "neighbourhood_cleansed": rng.choice(
            ["Kensington and Chelsea", "Haringey", "Newham"],
            n
        ),
        "property_type": rng.choice(
            ["Entire rental unit", "Entire home"],
            n
        ),
        "room_type": rng.choice(
            ["Entire home/apt", "Private room"],
            n
        )
    })

    y = (
        50
        + X["accommodates"] * 25
        + X["bedrooms"] * 15
        + rng.uniform(0, 20, n)
    )

    preprocessor = ColumnTransformer([
        (
            "num",
            SimpleImputer(strategy="median"),
            NUMERIC_FEATURES
        ),
        (
            "cat",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore")
                )
            ]),
            CATEGORICAL_FEATURES
        )
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=10,
            max_depth=5,
            random_state=42,
            n_jobs=1
        ))
    ])

    model = TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1
    )

    model.fit(X, y)

    model_path = (
        tmp_path_factory.mktemp("models")
        / "test_model.joblib"
    )

    joblib.dump(model, model_path)

    return model_path


@pytest.fixture
def trained_model(test_model_path):

    return joblib.load(test_model_path)


@pytest.fixture
def api_client(test_model_path, monkeypatch):

    monkeypatch.setenv(
        "MODEL_PATH",
        str(test_model_path)
    )

    api_module = importlib.import_module("src.api")

    monkeypatch.setattr(
        api_module,
        "model",
        joblib.load(test_model_path)
    )

    with TestClient(api_module.app) as client:

        yield client