import numpy as np
import pandas as pd
import pytest

from src.predict import predict_batch


def test_batch_prediction(
    tmp_path,
    test_model_path,
    sample_dataframe
):

    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "output.csv"

    sample_dataframe.to_csv(input_path, index=False)

    predict_batch(
        input_path,
        output_path,
        test_model_path
    )

    assert output_path.exists()

    result = pd.read_csv(output_path)

    assert len(result) == len(sample_dataframe)
    assert "predicted_price" in result.columns
    assert np.isfinite(result["predicted_price"]).all()
    assert (result["predicted_price"] > 0).all()


def test_batch_multiple_rows(
    tmp_path,
    test_model_path,
    sample_dataframe
):

    df = pd.concat(
        [sample_dataframe] * 5,
        ignore_index=True
    )

    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "output.csv"

    df.to_csv(input_path, index=False)

    predict_batch(
        input_path,
        output_path,
        test_model_path
    )

    result = pd.read_csv(output_path)

    assert len(result) == 5


def test_batch_missing_feature(
    tmp_path,
    test_model_path,
    sample_dataframe
):

    df = sample_dataframe.drop(columns=["latitude"])

    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "output.csv"

    df.to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="Missing features"):

        predict_batch(
            input_path,
            output_path,
            test_model_path
        )


def test_batch_prediction_consistency(
    tmp_path,
    test_model_path,
    trained_model,
    sample_dataframe
):

    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "output.csv"

    sample_dataframe.to_csv(input_path, index=False)

    predict_batch(
        input_path,
        output_path,
        test_model_path
    )

    result = pd.read_csv(output_path)

    expected = trained_model.predict(sample_dataframe)

    np.testing.assert_allclose(
        result["predicted_price"].to_numpy(),
        expected,
        rtol=1e-8,
        atol=1e-8
    )