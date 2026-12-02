from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fit_model import train
from prep_training_data import _cast_all, _split_multiyears
from sklearn.ensemble import RandomForestClassifier

import dep_coastlines.config as config

# A sample of real 0.8.1 training data: up to 20 points per class, plus a few
# with missing values
TRAINING_DATA = Path(__file__).parent / "fixtures" / "cloud_model_training_data.csv"


@pytest.fixture(scope="module")
def saved_model():
    return train(TRAINING_DATA)


def _forest(saved_model) -> RandomForestClassifier:
    # SavedModel types the model loosely, so check it before calling it
    assert isinstance(saved_model.model, RandomForestClassifier)
    return saved_model.model


def test_train_drops_unused_codes_and_missing_values(saved_model):
    training_data = saved_model.training_data
    assert "shift" not in training_data.code.values
    assert training_data[saved_model.predictor_columns].notna().all().all()


def test_train_predicts_cloud(saved_model):
    predictors = saved_model.training_data[saved_model.predictor_columns]
    predictions = _forest(saved_model).predict(predictors.to_numpy())
    assert saved_model.response_column == "cloud"
    assert set(predictions) == {0, 1}


def test_train_is_repeatable(saved_model):
    predictors = saved_model.training_data[saved_model.predictor_columns].to_numpy()
    again = train(TRAINING_DATA)
    np.testing.assert_array_equal(
        _forest(saved_model).predict_proba(predictors),
        _forest(again).predict_proba(predictors),
    )


def test_cloud_model_file_does_not_depend_on_working_directory():
    assert config.CLOUD_MODEL_FILE.is_absolute()
    assert config.CLOUD_MODEL_FILE.parent.is_dir()


def test_split_multiyears():
    points = pd.DataFrame({"time": ["1999", "2000, 2002/2004"]})
    split = _split_multiyears(points)
    assert split.time.tolist() == ["1999", "2000", "2002/2004"]


def test_cast_all():
    points = pd.DataFrame({"time": ["all", "2019"]})
    assert _cast_all(points).time.tolist() == ["2020/2022", "2019"]
