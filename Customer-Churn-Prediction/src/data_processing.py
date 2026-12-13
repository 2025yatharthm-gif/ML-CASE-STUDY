from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
SAMPLE_SIZE = 1000

FEATURE_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "PaymentMethod",
    "InternetService",
    "TechSupport",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PaperlessBilling",
    "Gender",
    "PhoneService",
]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [column for column in FEATURE_COLUMNS if column not in NUMERIC_FEATURES]


def load_raw_data(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    rename_map = {
        "CustomerID": "customerID",
        "Tenure Months": "tenure",
        "Monthly Charges": "MonthlyCharges",
        "Total Charges": "TotalCharges",
        "Contract": "Contract",
        "Payment Method": "PaymentMethod",
        "Internet Service": "InternetService",
        "Tech Support": "TechSupport",
        "Online Security": "OnlineSecurity",
        "Online Backup": "OnlineBackup",
        "Device Protection": "DeviceProtection",
        "Senior Citizen": "SeniorCitizen",
        "Partner": "Partner",
        "Dependents": "Dependents",
        "Paperless Billing": "PaperlessBilling",
        "Gender": "Gender",
        "Phone Service": "PhoneService",
        "Churn Label": "Churn",
    }
    df = df.rename(columns=rename_map)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned["MonthlyCharges"] = pd.to_numeric(cleaned["MonthlyCharges"], errors="coerce")
    cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="coerce")
    cleaned["Churn"] = cleaned["Churn"].astype(str).str.strip()

    median_total = cleaned["TotalCharges"].median()
    cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(median_total)
    cleaned["MonthlyCharges"] = cleaned["MonthlyCharges"].fillna(cleaned["MonthlyCharges"].median())
    cleaned["tenure"] = cleaned["tenure"].fillna(cleaned["tenure"].median())

    for column in CATEGORICAL_FEATURES:
        cleaned[column] = cleaned[column].astype("object").fillna("Unknown").astype(str).str.strip()

    cleaned = cleaned[cleaned["Churn"].isin(["Yes", "No"])].copy()
    cleaned["ChurnBinary"] = cleaned["Churn"].map({"No": 0, "Yes": 1})
    return cleaned


def stratified_sample(df: pd.DataFrame, sample_size: int = SAMPLE_SIZE) -> pd.DataFrame:
    if len(df) <= sample_size:
        return df.copy()
    if df["ChurnBinary"].nunique() < 2:
        raise ValueError("At least two churn classes are required for stratified sampling.")
    sample, _ = train_test_split(
        df,
        train_size=sample_size,
        random_state=RANDOM_STATE,
        stratify=df["ChurnBinary"],
    )
    return sample.sort_index().reset_index(drop=True)


def prepare_model_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = df[FEATURE_COLUMNS].copy()
    y = df["ChurnBinary"].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test
