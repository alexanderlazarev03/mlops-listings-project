import joblib
import numpy as np


def test_model_loading(test_model_path):

    assert test_model_path.exists()

    model = joblib.load(test_model_path)

    assert hasattr(model, "predict")


def test_prediction_shape(
    trained_model,
    sample_dataframe
):

    predictions = trained_model.predict(sample_dataframe)

    assert predictions.shape == (1,)


def test_prediction_is_finite(
    trained_model,
    sample_dataframe
):

    predictions = trained_model.predict(sample_dataframe)

    assert np.isfinite(predictions).all()


def test_prediction_is_positive(
    trained_model,
    sample_dataframe
):

    predictions = trained_model.predict(sample_dataframe)

    assert (predictions > 0).all()


def test_missing_values(
    trained_model,
    sample_dataframe
):

    df = sample_dataframe.copy()

    df.loc[0, "bedrooms"] = np.nan
    df.loc[0, "bathrooms"] = np.nan

    predictions = trained_model.predict(df)

    assert np.isfinite(predictions).all()


def test_unknown_category(
    trained_model,
    sample_dataframe
):

    df = sample_dataframe.copy()

    df.loc[0, "neighbourhood_cleansed"] = "Unknown district"

    predictions = trained_model.predict(df)

    assert np.isfinite(predictions).all()


def test_prediction_reproducibility(
    trained_model,
    sample_dataframe
):

    first = trained_model.predict(sample_dataframe)

    second = trained_model.predict(sample_dataframe)

    np.testing.assert_allclose(
        first,
        second,
        rtol=1e-8,
        atol=1e-8
    )