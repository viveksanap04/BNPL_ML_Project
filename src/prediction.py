"""Load the saved BNPL model and predict repayment status for new rows."""

from pathlib import Path

import joblib
import pandas as pd

try:
    from .preprocessing import validate_input_columns
except ImportError:
    from preprocessing import validate_input_columns


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_DIR / "models" / "best_model.pkl"


def predict_repayment_status(new_records, model_path=DEFAULT_MODEL_PATH):
    """Return a predicted status and its probability for each target class."""
    model = joblib.load(model_path)
    required_columns = model.feature_names_in_.tolist()
    validate_input_columns(new_records, required_columns)

    ordered_records = new_records[required_columns]
    predictions = model.predict(ordered_records)
    probabilities = model.predict_proba(ordered_records)
    probability_names = [f"Probability: {label}" for label in model.classes_]

    results = pd.DataFrame(
        probabilities,
        columns=probability_names,
        index=new_records.index,
    )
    results.insert(0, "Predicted_Status", predictions)
    return results


if __name__ == "__main__":
    print(
        "Import predict_repayment_status and pass a DataFrame with the "
        "11 model input columns."
    )
