from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fit_model import train
from prep_training_data import _cast_all, _split_multiyears

import dep_coastlines.config as config

# A sample of real 0.8.1 training data: up to 20 points per class, plus a few
# with missing values
TRAINING_DATA = Path(__file__).parent / "fixtures" / "cloud_model_training_data.csv"


@pytest.fixture(scope="module")
def saved_model():
    return train(TRAINING_DATA)


def _predictors(saved_model) -> pd.DataFrame:
    return saved_model.training_data.loc[:, saved_model.predictor_columns]


def test_train_drops_unused_codes_and_missing_values(saved_model):
    assert "shift" not in saved_model.training_data.code.values
    assert _predictors(saved_model).notna().to_numpy().all()


def test_train_predicts_cloud(saved_model):
    predictions = saved_model.model.predict(_predictors(saved_model).to_numpy())
    assert saved_model.response_column == "cloud"
    assert set(predictions) == {0, 1}


def test_train_is_repeatable(saved_model):
    predictors = _predictors(saved_model).to_numpy()
    again = train(TRAINING_DATA)
    np.testing.assert_array_equal(
        saved_model.model.predict_proba(predictors),
        again.model.predict_proba(predictors),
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
