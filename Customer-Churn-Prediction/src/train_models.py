import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    clean_data,
    load_raw_data,
    prepare_model_data,
    stratified_sample,
)


def make_pipeline(classifier) -> Pipeline:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def evaluate_model(name, pipeline, X_train, X_test, y_train, y_test, cv):
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
        },
    )
    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "cv_accuracy": float(np.mean(cv_results["test_accuracy"])),
        "cv_precision": float(np.mean(cv_results["test_precision"])),
        "cv_recall": float(np.mean(cv_results["test_recall"])),
        "cv_f1": float(np.mean(cv_results["test_f1"])),
    }
    return pipeline, metrics, confusion_matrix(y_test, predictions)


def plot_confusion_matrix(cm, model_name, output_path: Path):
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Stay", "Churn"])
    ax.set_yticks([0, 1], labels=["Stay", "Churn"])
    for (row, column), value in np.ndenumerate(cm):
        ax.text(column, row, str(value), ha="center", va="center", color="black", fontsize=12)
    fig.colorbar(image, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name} Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    raw_path = PROJECT_ROOT / "data" / "Telco_customer_churn.csv"
    cleaned = clean_data(load_raw_data(raw_path))
    sampled = stratified_sample(cleaned, 1000)

    data_dir = PROJECT_ROOT / "data"
    model_dir = PROJECT_ROOT / "models"
    assets_dir = PROJECT_ROOT / "assets"
    data_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(data_dir / "telco_customer_churn_1000.csv", index=False)

    X_train, X_test, y_train, y_test = prepare_model_data(sampled)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    model_specs = {
        "Logistic Regression": make_pipeline(LogisticRegression(
            solver="liblinear",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )),
        "Decision Tree": make_pipeline(DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
        )),
        "Random Forest": make_pipeline(RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    }

    results = []
    fitted = {}
    confusion_matrices = {}
    for name, pipeline in model_specs.items():
        trained, metrics, cm = evaluate_model(name, pipeline, X_train, X_test, y_train, y_test, cv)
        fitted[name] = trained
        confusion_matrices[name] = cm
        results.append(metrics)
        plot_confusion_matrix(cm, name, assets_dir / f"{name.lower().replace(' ', '_')}_confusion_matrix.png")

    comparison = pd.DataFrame(results).sort_values(
        ["cv_recall", "cv_f1", "cv_accuracy"],
        ascending=False,
    )
    comparison.to_csv(model_dir / "model_comparison.csv", index=False)

    best_row = comparison.iloc[0]
    final_name = best_row["model"]
    final_pipeline = fitted[final_name]
    joblib.dump(final_pipeline, model_dir / "churn_model.joblib")

    metadata = {
        "model_name": final_name,
        "model_version": "1.0",
        "random_state": RANDOM_STATE,
        "sample_size": len(sampled),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "feature_columns": list(X_train.columns),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "metrics": best_row.drop("model").to_dict(),
        "model_comparison": results,
        "selection_rule": "Highest 5-fold cross-validation recall, then F1 and accuracy.",
        "dataset_note": "This dataset has no support-call-count field. TechSupport and OnlineSecurity are used as available customer-support-related features.",
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    final_cm = confusion_matrices[final_name]
    print(comparison.to_string(index=False))
    print(f"\nSelected model: {final_name}")
    print(f"Confusion matrix: {final_cm.tolist()}")


if __name__ == "__main__":
    main()
