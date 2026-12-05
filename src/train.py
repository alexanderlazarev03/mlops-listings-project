import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data_loader import load_data_from_s3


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

TARGET = "price"

SPLIT_DATE = "2026-09-01"

MODEL_PATH = Path(
    os.getenv("MODEL_PATH", "models/model.pkl")
)


def prepare_data(df):

    df = df.drop_duplicates().copy()

    df["snapshot_date"] = pd.to_datetime(
        df["snapshot_date"]
    )

    train = df[df["snapshot_date"] < SPLIT_DATE].copy()

    test = df[df["snapshot_date"] >= SPLIT_DATE].copy()

    if train.empty or test.empty:
        raise ValueError("Train or test dataset is empty")

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    print("Dataset after duplicate removal:", df.shape)
    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    return X_train, X_test, y_train, y_test


def build_pipeline():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    regressor = TransformedTargetRegressor(
        regressor=RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        ),
        func=np.log1p,
        inverse_func=np.expm1
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", regressor)
    ])


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    metrics = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions))
    }

    print("\nModel evaluation:")

    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")

    return metrics


def save_model(model, model_path, metrics):

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = model_path.with_suffix(".tmp")

    with temporary_path.open("wb") as file:
        pickle.dump(
            model,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    temporary_path.replace(model_path)

    metrics_path = model_path.parent / "training_metrics.json"

    with metrics_path.open("w") as file:
        json.dump(metrics, file, indent=4)

    print("Model saved:", model_path)
    print("Metrics saved:", metrics_path)


def validate_saved_model(model, model_path, X_test):

    with model_path.open("rb") as file:
        loaded_model = pickle.load(file)

    np.testing.assert_allclose(
        model.predict(X_test),
        loaded_model.predict(X_test),
        rtol=1e-8,
        atol=1e-8
    )

    print("Model restoration test passed")


def main():

    df = load_data_from_s3()

    X_train, X_test, y_train, y_test = prepare_data(df)

    model = build_pipeline()

    print("\nTraining Random Forest Log...", flush=True)

    model.fit(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test)

    save_model(model, MODEL_PATH, metrics)

    validate_saved_model(model, MODEL_PATH, X_test)

    print("Training completed successfully")


if __name__ == "__main__":
    main()
