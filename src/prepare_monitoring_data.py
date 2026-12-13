from pathlib import Path

import pandas as pd

from src.train import build_pipeline


def main():
    df = pd.read_csv(
        "data/listings.csv",
        dtype={"listing_id": str}
    ).drop_duplicates()

    df["snapshot_date"] = pd.to_datetime(
        df["snapshot_date"]
    )

    features = [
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

    train = df[
        df["snapshot_date"].dt.month == 3
    ].copy()

    baseline = df[
        df["snapshot_date"].dt.month == 6
    ].copy()

    new = df[
        df["snapshot_date"].dt.month == 9
    ].copy()

    assert not train.empty
    assert not baseline.empty
    assert not new.empty

    model = build_pipeline()

    model.fit(
        train[features],
        train["price"]
    )

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    for name, dataset in [
        ("june", baseline),
        ("september", new)
    ]:
        result = pd.DataFrame({
            "actual_price": dataset["price"].to_numpy(),
            "predicted_price": model.predict(
                dataset[features]
            )
        })

        path = output_dir / f"{name}_predictions.csv"

        result.to_csv(path, index=False)

        print("Dataset:", name)
        print("Observations:", len(result))
        print("Mean prediction:", result["predicted_price"].mean())
        print("Saved:", path)
        print("-" * 50)


if __name__ == "__main__":
    main()
