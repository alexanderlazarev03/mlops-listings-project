import os
import pickle

from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field


MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(
            Path(__file__).resolve().parents[1]
            / "models/model.pkl"
        )
    )
)


def load_model(model_path):

    if model_path.suffix == ".joblib":

        return joblib.load(model_path)

    with model_path.open("rb") as file:

        return pickle.load(file)


model = load_model(MODEL_PATH)


app = FastAPI(
    title="Airbnb Price Prediction API",
    description="Machine learning service for Airbnb price prediction",
    version="1.0.0"
)


class ListingFeatures(BaseModel):

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)

    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, ge=1)

    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class PredictionResponse(BaseModel):

    predicted_price: float


@app.get("/")
def root():

    return {
        "service": "Airbnb Price Prediction API",
        "model": "Random Forest Log",
        "version": "1.0.0"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(listing: ListingFeatures):

    df = pd.DataFrame([listing.model_dump()])

    prediction = model.predict(df)[0]

    return PredictionResponse(
        predicted_price=round(float(prediction), 2)
    )