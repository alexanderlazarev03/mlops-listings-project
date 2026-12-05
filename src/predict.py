import argparse
import pickle
from pathlib import Path

import joblib
import pandas as pd


FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
    "neighbourhood_cleansed",
    "property_type",
    "room_type"
]


def load_model(model_path):

    model_path = Path(model_path)

    if model_path.suffix == ".joblib":
        return joblib.load(model_path)

    with model_path.open("rb") as file:
        return pickle.load(file)


def predict_batch(input_path, output_path, model_path):

    model = load_model(model_path)

    df = pd.read_csv(
        input_path,
        dtype={"listing_id": str}
    )

    missing_features = [
        feature
        for feature in FEATURES
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    predictions = model.predict(df[FEATURES])

    result = df.copy()

    result["predicted_price"] = predictions

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(output_path, index=False)

    print("Predictions:", len(result))
    print("Output saved:", output_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/listings.csv"
    )

    parser.add_argument(
        "--output",
        default="outputs/predictions.csv"
    )

    parser.add_argument(
        "--model",
        default="models/model.pkl"
    )

    args = parser.parse_args()

    predict_batch(
        args.input,
        args.output,
        args.model
    )