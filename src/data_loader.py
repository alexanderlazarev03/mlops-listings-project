import os

from io import BytesIO

import boto3
import pandas as pd


def load_data_from_s3():

    endpoint_url = os.getenv(
        "S3_ENDPOINT_URL",
        "https://storage.yandexcloud.net"
    )

    region = os.getenv(
        "AWS_DEFAULT_REGION",
        "ru-central1"
    )

    bucket = os.getenv(
        "S3_BUCKET",
        "mlops26-course-bucket"
    )

    key = os.getenv(
        "S3_KEY",
        "prepared/listings.csv"
    )

    client = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        region_name=region
    )

    response = client.get_object(
        Bucket=bucket,
        Key=key
    )

    body = response["Body"]

    try:
        df = pd.read_csv(
            BytesIO(body.read()),
            dtype={"listing_id": str}
        )
    finally:
        body.close()

    print("Data successfully loaded from S3")
    print("Dataset shape:", df.shape)

    return df