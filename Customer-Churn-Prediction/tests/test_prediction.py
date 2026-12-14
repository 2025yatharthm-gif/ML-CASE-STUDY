import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing import FEATURE_COLUMNS
from src.prediction import (
    ModelLoadError,
    load_metadata,
    load_model,
    predict_customer,
    validate_customer_input,
)


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metadata = load_metadata()
        sample = pd.read_csv(PROJECT_ROOT / "data" / "telco_customer_churn_1000.csv")
        cls.customer = sample[FEATURE_COLUMNS].iloc[0].to_dict()

    def test_customer_input_requires_all_and_only_model_features(self):
        missing_feature = dict(self.customer)
        missing_feature.pop(FEATURE_COLUMNS[0])
        with self.assertRaisesRegex(ValueError, "missing features"):
            validate_customer_input(missing_feature, self.metadata)

        extra_feature = {**self.customer, "UnknownFeature": "value"}
        with self.assertRaisesRegex(ValueError, "unexpected features"):
            validate_customer_input(extra_feature, self.metadata)

    def test_customer_dataframe_uses_metadata_feature_order(self):
        reversed_customer = dict(reversed(list(self.customer.items())))
        customer_frame = validate_customer_input(reversed_customer, self.metadata)

        self.assertEqual(customer_frame.columns.tolist(), self.metadata["feature_columns"])
        self.assertEqual(customer_frame.columns.tolist(), FEATURE_COLUMNS)

    def test_customer_input_rejects_missing_and_invalid_numeric_values(self):
        missing_value = dict(self.customer)
        missing_value["Contract"] = None
        with self.assertRaisesRegex(ValueError, "cannot be missing"):
            validate_customer_input(missing_value, self.metadata)

        invalid_numeric = dict(self.customer)
        invalid_numeric["tenure"] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite number"):
            validate_customer_input(invalid_numeric, self.metadata)

        oversized_numeric = dict(self.customer)
        oversized_numeric["tenure"] = 10**10000
        with self.assertRaisesRegex(ValueError, "finite number"):
            validate_customer_input(oversized_numeric, self.metadata)

    def test_prediction_returns_binary_class_and_valid_churn_probability(self):
        result = predict_customer(self.customer, metadata=self.metadata)

        self.assertIn(result.prediction, (0, 1))
        self.assertGreaterEqual(result.churn_probability, 0.0)
        self.assertLessEqual(result.churn_probability, 1.0)

    @patch("src.prediction.joblib.load", side_effect=pickle.UnpicklingError("invalid artifact"))
    def test_unreadable_model_artifact_has_actionable_error(self, _mock_load):
        with self.assertRaisesRegex(ModelLoadError, "Check the artifact"):
            load_model()

    def test_invalid_metadata_json_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            metadata_path = Path(temporary_directory) / "metadata.json"
            metadata_path.write_text("{", encoding="utf-8")
            with patch("src.prediction.METADATA_PATH", metadata_path):
                with self.assertRaisesRegex(ValueError, "Invalid model metadata"):
                    load_metadata()

    def test_metadata_with_invalid_metric_is_rejected(self):
        metadata = dict(self.metadata)
        metadata["metrics"] = None
        with tempfile.TemporaryDirectory() as temporary_directory:
            metadata_path = Path(temporary_directory) / "metadata.json"
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with patch("src.prediction.METADATA_PATH", metadata_path):
                with self.assertRaisesRegex(ValueError, "metrics must be a JSON object"):
                    load_metadata()


if __name__ == "__main__":
    unittest.main()
