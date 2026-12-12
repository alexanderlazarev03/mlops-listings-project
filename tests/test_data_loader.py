from io import BytesIO
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from botocore.exceptions import ClientError
from src.data_loader import load_data_from_s3


@pytest.fixture
def sample_csv():

    return (
        "listing_id,price,bedrooms\n"
        "2145993,150.5,1\n"
        "846381037872498937,250.0,2\n"
        "1230990949123993577,350.0,3\n"
    ).encode("utf-8")


def test_load_data_from_s3(monkeypatch, sample_csv):

    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "test/listings.csv")
    monkeypatch.setenv(
        "S3_ENDPOINT_URL",
        "https://storage.example.com"
    )
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ru-central1")

    body = BytesIO(sample_csv)

    with patch("src.data_loader.boto3.client") as mock_client:

        client = mock_client.return_value

        client.get_object.return_value = {
            "Body": body
        }

        df = load_data_from_s3()

        mock_client.assert_called_once_with(
            "s3",
            endpoint_url="https://storage.example.com",
            region_name="ru-central1"
        )

        client.get_object.assert_called_once_with(
            Bucket="test-bucket",
            Key="test/listings.csv"
        )

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (3, 3)

    assert df["price"].tolist() == [
        150.5, 250.0, 350.0
    ]

    assert body.closed


def test_s3_preserves_listing_id(sample_csv):

    with patch("src.data_loader.boto3.client") as mock_client:

        mock_client.return_value.get_object.return_value = {
            "Body": BytesIO(sample_csv)
        }

        df = load_data_from_s3()

    assert df["listing_id"].tolist() == [
        "2145993",
        "846381037872498937",
        "1230990949123993577"
    ]

    assert all(
        isinstance(value, str)
        for value in df["listing_id"]
    )


def test_s3_closes_body_on_error():

    body = Mock()

    body.read.return_value = b""

    with patch("src.data_loader.boto3.client") as mock_client:

        mock_client.return_value.get_object.return_value = {
            "Body": body
        }

        with pytest.raises(pd.errors.EmptyDataError):

            load_data_from_s3()

    body.close.assert_called_once()


def test_s3_connection_error():

    with patch("src.data_loader.boto3.client") as mock_client:

        mock_client.return_value.get_object.side_effect = ClientError(
            {
                "Error": {
                    "Code": "AccessDenied",
                    "Message": "Access denied"
                }
            },
            "GetObject"
        )

        with pytest.raises(ClientError, match="AccessDenied"):

            load_data_from_s3()


