import math
import pytest


def test_root(api_client):

    response = api_client.get("/")

    assert response.status_code == 200
    assert response.json()["model"] == "Random Forest Log"


def test_health(api_client):

    response = api_client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_api_prediction(
    api_client,
    sample_listing
):

    response = api_client.post(
        "/predict",
        json=sample_listing
    )

    assert response.status_code == 200

    result = response.json()

    assert "predicted_price" in result
    assert math.isfinite(result["predicted_price"])
    assert result["predicted_price"] > 0


def test_invalid_accommodates(
    api_client,
    sample_listing
):

    sample_listing["accommodates"] = -5

    response = api_client.post(
        "/predict",
        json=sample_listing
    )

    assert response.status_code == 422


def test_missing_required_feature(
    api_client,
    sample_listing
):

    sample_listing.pop("latitude")

    response = api_client.post(
        "/predict",
        json=sample_listing
    )

    assert response.status_code == 422


def test_api_missing_optional_values(
    api_client,
    sample_listing
):

    sample_listing["bedrooms"] = None
    sample_listing["bathrooms"] = None

    response = api_client.post(
        "/predict",
        json=sample_listing
    )

    assert response.status_code == 200

    assert math.isfinite(
        response.json()["predicted_price"]
    )


def test_api_prediction_consistency(
    api_client,
    trained_model,
    sample_listing,
    sample_dataframe
):

    response = api_client.post(
        "/predict",
        json=sample_listing
    )

    assert response.status_code == 200

    expected = round(
        float(
            trained_model.predict(sample_dataframe)[0]
        ),
        2
    )

    assert response.json()["predicted_price"] == pytest.approx(
        expected,
        abs=1e-8
    )