"""Small helpers shared by the BNPL notebooks and project runner."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "Repayment_Status"
ID_COLUMN = "Transaction_ID"


def load_dataset(path):
    """Load a CSV file and return its rows as a DataFrame."""
    return pd.read_csv(path)


def get_feature_columns(data):
    """Return model input columns, leaving out the ID and target."""
    return [column for column in data.columns if column not in (ID_COLUMN, TARGET_COLUMN)]


def validate_input_columns(data, required_columns):
    """Raise a clear error if prediction data does not match the model inputs."""
    missing_columns = [column for column in required_columns if column not in data.columns]
    extra_columns = [column for column in data.columns if column not in required_columns]
    if missing_columns or extra_columns:
        message = []
        if missing_columns:
            message.append(f"Missing columns: {missing_columns}")
        if extra_columns:
            message.append(
                f"Unexpected columns: {extra_columns}. Do not pass Transaction_ID "
                "or Repayment_Status."
            )
        raise ValueError("Invalid input data. " + " ".join(message))


def build_preprocessor(numeric_columns, categorical_columns):
    """Create the data preparation steps used before classification."""
    numeric_steps = Pipeline(
        [
            ("fill_missing", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_steps = Pipeline(
        [
            ("fill_missing", SimpleImputer(strategy="most_frequent")),
            ("one_hot_encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_steps, numeric_columns),
            ("categorical", categorical_steps, categorical_columns),
        ],
        remainder="drop",
    )
