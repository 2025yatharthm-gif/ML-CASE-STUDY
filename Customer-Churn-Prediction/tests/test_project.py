import json
import sys
import unittest
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing import clean_data, load_raw_data, prepare_model_data, stratified_sample


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = clean_data(load_raw_data(PROJECT_ROOT / "data" / "Telco_customer_churn.csv"))

    def test_cleaned_data_has_expected_columns(self):
        self.assertIn("ChurnBinary", self.df.columns)
        self.assertIn("tenure", self.df.columns)
        self.assertIn("TotalCharges", self.df.columns)
        self.assertFalse(self.df["TotalCharges"].isna().any())

    def test_stratified_sample_has_exact_size_and_both_classes(self):
        sample = stratified_sample(self.df, 1000)
        self.assertEqual(len(sample), 1000)
        self.assertEqual(set(sample["ChurnBinary"]), {0, 1})
        source_rate = self.df["ChurnBinary"].mean()
        sample_rate = sample["ChurnBinary"].mean()
        self.assertLess(abs(source_rate - sample_rate), 0.03)

    def test_split_is_stratified(self):
        sample = stratified_sample(self.df, 1000)
        X_train, X_test, y_train, y_test = prepare_model_data(sample)
        self.assertEqual(len(X_train), 800)
        self.assertEqual(len(X_test), 200)
        self.assertEqual(set(y_train), {0, 1})
        self.assertEqual(set(y_test), {0, 1})

    def test_saved_model_and_metadata_load(self):
        model = joblib.load(PROJECT_ROOT / "models" / "churn_model.joblib")
        metadata = json.loads((PROJECT_ROOT / "models" / "metadata.json").read_text())
        sample = pd.read_csv(PROJECT_ROOT / "data" / "telco_customer_churn_1000.csv")
        customer = sample[metadata["feature_columns"]].iloc[[0]]
        prediction = model.predict(customer)
        probability = model.predict_proba(customer)[0][1]
        self.assertIn(int(prediction[0]), [0, 1])
        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)


if __name__ == "__main__":
    unittest.main()
