import json
import pickle
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd
from pandas.api.types import is_scalar
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"


@dataclass(frozen=True)
class PredictionResult:
    prediction: int
    churn_probability: float


class ModelLoadError(RuntimeError):
    pass


def load_model() -> Pipeline:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
    try:
        return joblib.load(MODEL_PATH)
    except (
        OSError,
        EOFError,
        pickle.UnpicklingError,
        ValueError,
        ImportError,
        AttributeError,
        TypeError,
    ) as error:
        raise ModelLoadError(
            f"Saved model at {MODEL_PATH} could not be loaded. "
            "Check the artifact and installed scikit-learn/joblib versions."
        ) from error


def load_metadata() -> dict[str, Any]:
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Model metadata not found: {METADATA_PATH}")

    try:
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid model metadata at {METADATA_PATH}: {error}") from error

    if not isinstance(metadata, dict):
        raise ValueError(f"Model metadata must be a JSON object: {METADATA_PATH}")
    _metadata_columns(metadata, "feature_columns")
    _metadata_columns(metadata, "numeric_features")
    if not set(metadata["numeric_features"]).issubset(metadata["feature_columns"]):
        raise ValueError("Metadata numeric_features must be included in feature_columns.")
    if not isinstance(metadata.get("model_name"), str) or not metadata["model_name"]:
        raise ValueError("Model metadata must contain a model_name.")
    metrics = metadata.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("Model metadata metrics must be a JSON object.")
    for metric in ("accuracy", "precision", "recall", "f1"):
        value = metrics.get(metric)
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"Model metadata metric '{metric}' must be a finite number.")
        try:
            numeric_value = float(value)
        except (OverflowError, ValueError) as error:
            raise ValueError(
                f"Model metadata metric '{metric}' must be a finite number."
            ) from error
        if not isfinite(numeric_value) or not 0.0 <= numeric_value <= 1.0:
            raise ValueError(f"Model metadata metric '{metric}' must be between 0 and 1.")
    return metadata


def _metadata_columns(metadata: Mapping[str, Any], key: str) -> list[str]:
    columns = metadata.get(key)
    if (
        not isinstance(columns, list)
        or not columns
        or any(not isinstance(column, str) or not column for column in columns)
        or len(columns) != len(set(columns))
    ):
        raise ValueError(f"Metadata must contain a non-empty, unique list of {key}.")
    return columns


def validate_customer_input(
    customer: Mapping[str, object],
    metadata: Mapping[str, Any],
) -> pd.DataFrame:
    feature_columns = _metadata_columns(metadata, "feature_columns")
    numeric_features = _metadata_columns(metadata, "numeric_features")
    if not set(numeric_features).issubset(feature_columns):
        raise ValueError("Metadata numeric_features must be included in feature_columns.")
    if not isinstance(customer, Mapping):
        raise TypeError("Customer input must be a mapping of feature names to values.")

    missing = [column for column in feature_columns if column not in customer]
    extra = [column for column in customer if column not in feature_columns]
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing features: {', '.join(missing)}")
        if extra:
            details.append(f"unexpected features: {', '.join(extra)}")
        raise ValueError("Invalid customer input; " + "; ".join(details) + ".")

    for column in feature_columns:
        value = customer[column]
        if not is_scalar(value):
            raise TypeError(f"Customer feature '{column}' must be a scalar value.")
        if pd.isna(value):
            raise ValueError(f"Customer feature '{column}' cannot be missing.")
        if column in numeric_features:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"Customer feature '{column}' must be a finite number.")
            try:
                numeric_value = float(value)
            except (OverflowError, ValueError) as error:
                raise ValueError(
                    f"Customer feature '{column}' must be a finite number."
                ) from error
            if not isfinite(numeric_value):
                raise ValueError(f"Customer feature '{column}' must be a finite number.")

    return pd.DataFrame(
        [{column: customer[column] for column in feature_columns}],
        columns=feature_columns,
    )


def predict_customer(
    customer: Mapping[str, object],
    model: Pipeline | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> PredictionResult:
    loaded_metadata = load_metadata() if metadata is None else metadata
    customer_frame = validate_customer_input(customer, loaded_metadata)
    loaded_model = load_model() if model is None else model

    predictions = loaded_model.predict(customer_frame)
    probabilities = loaded_model.predict_proba(customer_frame)
    classes = list(loaded_model.classes_)
    if 1 not in classes:
        raise ValueError("The loaded model does not expose churn class 1.")
    if len(predictions) != 1 or len(probabilities) != 1:
        raise RuntimeError("The model returned an unexpected number of prediction rows.")

    prediction = int(predictions[0])
    if prediction not in (0, 1):
        raise ValueError(f"The model returned an unexpected churn class: {prediction}.")

    churn_probability = float(probabilities[0][classes.index(1)])
    if not isfinite(churn_probability) or not 0.0 <= churn_probability <= 1.0:
        raise RuntimeError("The model returned an invalid churn probability.")

    return PredictionResult(
        prediction=prediction,
        churn_probability=churn_probability,
    )
