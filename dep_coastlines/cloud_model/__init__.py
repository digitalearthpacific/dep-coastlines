from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


@dataclass
class SavedModel:
    model: RandomForestClassifier
    training_data: pd.DataFrame
    predictor_columns: list[str]
    response_column: str
    codes: pd.DataFrame
