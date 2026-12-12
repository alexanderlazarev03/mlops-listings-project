import pickle

import numpy as np
import pandas as pd
import pytest

from sklearn.pipeline import Pipeline

from src.train import (
    FEATURES,
    prepare_data,
    build_pipeline,
    evaluate_model,
    save_model,
    validate_saved_model
)


@pytest.fixture
def training_dataset(sample_listing):

    rows = []

    for i in range(40):

        row = sample_listing.copy()

        row["listing_id"] = str(i)
        row["accommodates"] = i % 5 + 1
        row["bedrooms"] = i % 3 + 1
        row["price"] = 100 + i * 5

        row["snapshot_date"] = (
            "2026-06-19"
            if i < 30
            else "2026-09-17"
        )

        rows.append(row)

    return pd.DataFrame(rows)


@pytest.fixture
def prepared_data(training_dataset):

    return prepare_data(training_dataset)


@pytest.fixture
def fitted_pipeline(prepared_data):

    X_train, X_test, y_train, y_test = prepared_data

    model = build_pipeline()

    model.set_params(
        model__regressor__n_estimators=10,
        model__regressor__n_jobs=1
    )

    model.fit(X_train, y_train)

    return model


def test_temporal_split(prepared_data):

    X_train, X_test, y_train, y_test = prepared_data

    assert len(X_train) == 30
    assert len(X_test) == 10

    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)

    assert list(X_train.columns) == FEATURES


def test_duplicate_removal(training_dataset):

    df = pd.concat(
        [training_dataset, training_dataset],
        ignore_index=True
    )

    X_train, X_test, y_train, y_test = prepare_data(df)

    assert len(X_train) + len(X_test) == 40


def test_pipeline_structure():

    pipeline = build_pipeline()

    assert isinstance(pipeline, Pipeline)

    assert "preprocessor" in pipeline.named_steps
    assert "model" in pipeline.named_steps


def test_pipeline_training(
    fitted_pipeline,
    prepared_data
):

    _, X_test, _, _ = prepared_data

    predictions = fitted_pipeline.predict(X_test)

    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_training_metrics(
    fitted_pipeline,
    prepared_data
):

    _, X_test, _, y_test = prepared_data

    metrics = evaluate_model(
        fitted_pipeline,
        X_test,
        y_test
    )

    assert set(metrics) == {"MAE", "RMSE", "R2"}

    assert all(
        np.isfinite(value)
        for value in metrics.values()
    )

    assert metrics["MAE"] >= 0
    assert metrics["RMSE"] >= 0


def test_pickle_serialization(
    fitted_pipeline,
    prepared_data,
    tmp_path
):

    _, X_test, _, y_test = prepared_data

    model_path = tmp_path / "model.pkl"

    metrics = evaluate_model(
        fitted_pipeline,
        X_test,
        y_test
    )

    save_model(
        fitted_pipeline,
        model_path,
        metrics
    )

    assert model_path.exists()

    assert (
        tmp_path / "training_metrics.json"
    ).exists()

    with model_path.open("rb") as file:
        loaded_model = pickle.load(file)

    assert isinstance(loaded_model, Pipeline)

    np.testing.assert_allclose(
        fitted_pipeline.predict(X_test),
        loaded_model.predict(X_test),
        rtol=1e-8,
        atol=1e-8
    )

    validate_saved_model(
        fitted_pipeline,
        model_path,
        X_test
    )

def test_preprocessor_transformation(fitted_pipeline, prepared_data):
    _, X_test, _, _ = prepared_data

    X_test = X_test.copy()
    X_test["bedrooms"] = X_test["bedrooms"].astype(float)
    X_test.iloc[0, X_test.columns.get_loc("bedrooms")] = np.nan

    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(X_test)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    assert transformed.shape[0] == len(X_test)
    assert transformed.shape[1] > 0
    assert np.isfinite(transformed).all()
    assert transformed.shape[1] == len(
        preprocessor.get_feature_names_out()
    )


def test_preprocessor_unknown_category(fitted_pipeline, prepared_data):
    _, X_test, _, _ = prepared_data

    X_test = X_test.copy()

    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    original = preprocessor.transform(X_test)

    X_test["neighbourhood_cleansed"] = "Unknown district"
    X_test["property_type"] = "Unknown property"

    transformed = preprocessor.transform(X_test)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    assert transformed.shape == original.shape
    assert np.isfinite(transformed).all()

    predictions = fitted_pipeline.predict(X_test)

    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all()


def test_empty_temporal_split(training_dataset):
    df = training_dataset.copy()
    df["snapshot_date"] = "2026-06-19"

    with pytest.raises(
        ValueError,
        match="Train or test dataset is empty"
    ):
        prepare_data(df)
