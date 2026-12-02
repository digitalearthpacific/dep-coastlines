"""Train the cloud model."""

from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier

from dep_coastlines.cloud_model import SavedModel
from dep_coastlines.config import CLOUD_MODEL_FILE, CLOUD_MODEL_TRAINING_DATA_FILE


def main() -> None:
    """Train the cloud model and save it to the package."""
    output = train(CLOUD_MODEL_TRAINING_DATA_FILE)
    dump(output, CLOUD_MODEL_FILE)


def train(training_data_file: Path | str, random_state: int = 0) -> SavedModel:
    """Train a model separating cloud and noise from clear pixels.

    Args:
        training_data_file: A CSV of mosaic values at training points, as
            written by `prep_training_data.py`.
        random_state: Seed for the random forest, so results can be repeated.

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
    training_data = pd.read_csv(training_data_file).query("code not in @removes")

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

    m = RandomForestClassifier(random_state=random_state)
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
