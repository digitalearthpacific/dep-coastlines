"""Fit the cloud model for the current mosaic version and upload it to S3."""

import pandas as pd
from joblib import dump
from prep_training_data import load_training_data
from s3fs import S3FileSystem
from sklearn.ensemble import RandomForestClassifier

from dep_coastlines.cloud_model import SavedModel
from dep_coastlines.config import (
    BUCKET,
    CLOUD_MODEL_KEY,
    CLOUD_MODEL_TRAINING_DATA_KEY,
)


def main() -> None:
    """Fit the cloud model and upload it with its training data, unless the
    model for this version is already on S3."""
    s3 = S3FileSystem()
    model_path = f"{BUCKET}/{CLOUD_MODEL_KEY}"
    if s3.exists(model_path):
        print(f"Using the existing cloud model at s3://{model_path}")
        return

    training_data = load_training_data()
    with s3.open(f"{BUCKET}/{CLOUD_MODEL_TRAINING_DATA_KEY}", "w") as file:
        training_data.to_csv(file, index=False)
    # Uploaded last, so the model only exists once fitting has finished
    with s3.open(model_path, "wb") as file:
        dump(train(training_data), file)
    print(f"Uploaded the cloud model to s3://{model_path}")


def train(training_data: pd.DataFrame) -> SavedModel:
    """Train a model separating cloud and noise from clear pixels.

    Args:
        training_data: Mosaic values at the training points, as returned by
            :func:`prep_training_data.load_training_data`.

    Returns:
        The fitted model, with the data and settings used to train it.
    """
    codes = pd.DataFrame.from_records(
        [
            ("land", 1, 1, 0, 1, "#064a00"),
            ("clean_water", 9, 2, 0, 2, "#ff0000"),
            ("water", 2, 3, 0, 2, "#ff0000"),
            ("deep_ocean", 3, 3, 0, 2, "#ff0000"),
            ("noisy_water", 8, 7, 0, 2, "#00ffff"),
            ("surf", 4, 4, 0, 4, "#ddfeff"),
            ("coast", 5, 5, 0, 5, "#ffe48b"),
            ("cloud", 6, 6, 1, 6, "#a9a9a9"),
            ("noise", 7, 6, 1, 6, "#e16be1"),
            ("bare_terrain", 10, 8, 0, 8, "#0000ff"),
            ("built", 11, 9, 0, 9, "#ff0000"),
        ],
        columns=["code", "intcode", "simplintcode", "cloud", "unified_water", "color"],
    )

    removes = ["shift"]
    training_data = training_data.query("code not in @removes")

    training_data = training_data.join(codes.set_index("code"), on="code")
    training_columns = [
        "blue",
        "blue_mad",
        "count",
        "green",
        "green_mad",
        "nir08",
        "nir08_mad",
        "red",
        "red_mad",
        "swir16",
        "swir16_mad",
        "swir22",
        "swir22_mad",
        "twndwi",
        "twndwi_mad",
        "twndwi_stdev",
    ]
    training_data = training_data.dropna(subset=training_columns)
    X = training_data.loc[:, training_columns].to_numpy()
    response_column = "cloud"
    y = training_data[response_column].to_numpy()

    # A fixed seed so the same training data always gives the same model
    m = RandomForestClassifier(random_state=0)
    full_model = m.fit(X, y)
    return SavedModel(
        model=full_model,
        training_data=training_data,
        predictor_columns=training_columns,
        response_column=response_column,
        codes=codes,
    )


if __name__ == "__main__":
    main()
