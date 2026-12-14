# Customer Churn Prediction System

An end-to-end machine learning application for identifying IBM Telco customers likely to leave. The project includes reproducible data preparation, model training and evaluation, a Jupyter analysis notebook, and a modern Streamlit dashboard.

## Problem statement

Customer churn has a direct cost on recurring revenue and retention operations. This case study trains and compares classifiers that estimate whether a customer is likely to churn, using customer account, service, contract, and billing characteristics.

## Objectives

- Clean and sample the IBM Telco churn dataset reproducibly.
- Apply consistent preprocessing through a saved Scikit-Learn pipeline.
- Compare Logistic Regression, Decision Tree, and Random Forest.
- Select a final model using consistent 5-fold cross-validation and test metrics.
- Save a complete preprocessing-and-classification pipeline.
- Provide an interactive Streamlit dashboard for analytics and prediction.

## Dataset

Source: [IBM Telco Customer Churn](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset).

The original file is retained unchanged at `data/Telco_customer_churn.csv`. It contains 7,043 records. The project creates an exactly 1,000-record stratified sample at `data/telco_customer_churn_1000.csv`.

The original 11 blank `Total Charges` values are converted with `pd.to_numeric(..., errors="coerce")` and imputed using the median. No customer identifier or post-churn outcome field is used as a predictor.

**Evaluation caveat:** numeric missing values are imputed during data cleaning before the sample and train/test split. This means those imputation medians are not isolated to each training fold. The existing model results reflect that methodology; it has been preserved and is not changed by the Streamlit app.

### Support-feature limitation

This dataset does not contain a support-call count or ticket volume. To avoid fabricating one, the project uses the available customer-support-related fields `Tech Support` and `Online Security`. It also includes `Online Backup` and `Device Protection`.

## Data preparation

- Fixed random seed: `42`
- Stratified 1,000-record sample
- Stratified train/test split: 800 training and 200 test records
- Numeric features: tenure, monthly charges, and total charges
- Categorical features: contract, payment method, internet service, technology-support fields, partner/dependents, billing, gender, and phone service
- Numeric preprocessing: median imputation and `StandardScaler`
- Categorical preprocessing: most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")`

## Model results

The following metrics come from execution on the 1,000-record sample.

| Model | Test accuracy | Test precision | Test recall | Test F1 | CV accuracy | CV recall | CV F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 84.5% | 76.2% | 60.4% | 67.4% | 79.9% | 55.6% | 59.4% |
| Random Forest | 81.5% | 73.5% | 47.2% | 57.5% | 79.9% | 50.5% | 57.0% |
| Decision Tree | 81.0% | 69.2% | 50.9% | 58.7% | 76.3% | 47.2% | 51.2% |

**Selected model: Logistic Regression.**

It achieved the highest held-out accuracy, precision, recall, and F1, and the highest cross-validation recall among the three candidates. Recall is the primary selection criterion because missing a customer who will leave can be more costly than an additional retention contact. Logistic Regression also provides stable, interpretable coefficients and performs well in this tabular, transformed feature space.

The held-out confusion matrix is available at `assets/logistic_regression_confusion_matrix.png`.

## Project architecture

```text
repository-root/
|-- .gitignore
`-- Customer-Churn-Prediction/
    |-- app.py
    |-- README.md
    |-- requirements.txt
    |-- data/
    |   |-- Telco_customer_churn.csv
    |   `-- telco_customer_churn_1000.csv
    |-- models/
    |   |-- churn_model.joblib
    |   |-- metadata.json
    |   `-- model_comparison.csv
    |-- assets/
    |   `-- *_confusion_matrix.png
    |-- src/
    |   |-- __init__.py
    |   |-- data_processing.py
    |   |-- prediction.py
    |   `-- train_models.py
    |-- notebooks/
    |   `-- customer_churn_analysis.ipynb
    `-- tests/
        |-- test_project.py
        `-- test_prediction.py
```

## Installation and local setup

Use Python 3.12 for local development and Streamlit Community Cloud deployment. The exact Python version can be selected in the Cloud app's advanced settings.

```bash
# From the outer repository root; omit this line if already in Customer-Churn-Prediction/
cd Customer-Churn-Prediction
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Training

Training is not required to run the app. Running the following command intentionally trains models and regenerates the saved model, metadata, comparison metrics, and confusion-matrix images:

```bash
python3 src/train_models.py
```

## Tests

Run the automated tests and Python compilation checks from this project directory:

```bash
python3 -m unittest discover -s tests -v
python3 -m py_compile app.py src/*.py tests/*.py
```

## Jupyter notebook

The notebook dependencies, including Seaborn, are declared in `requirements.txt`. Launch the notebook from this project directory:

```bash
jupyter notebook notebooks/customer_churn_analysis.ipynb
```

## Run Streamlit locally

From this project directory:

```bash
streamlit run app.py
```

For this checkout, the equivalent command from the outer repository root is `streamlit run Customer-Churn-Prediction/app.py`; this also matches Community Cloud's repository-root working directory.

The app loads the saved `models/churn_model.joblib` pipeline and `models/metadata.json`; it does not train or overwrite model artifacts when started. The prediction module validates customer inputs, orders the 16 features using the metadata, and returns both the binary churn class and the class-1 probability. Preprocessing remains inside the saved scikit-learn pipeline.

## Streamlit Community Cloud deployment

1. Push the repository with the complete `Customer-Churn-Prediction/` directory, including its `data/`, `models/`, and `assets/`.
2. In Streamlit Community Cloud, create an app and select the repository and branch.
3. For this repository layout, set the main file path to `Customer-Churn-Prediction/app.py`. If the project directory is instead the repository root, use `app.py`.
4. Select Python 3.12 in the app's advanced settings.
5. Deploy. The app's `requirements.txt` is next to its nested entrypoint, which Streamlit Community Cloud supports.

No API keys or secrets are required.

## Screenshots

Run the application and add screenshots to `assets/` for a presentation-ready repository. Suggested screenshots:

- Dashboard overview
- Churn prediction form and probability indicator
- Model comparison
- Dataset insights

## Conclusion

The project provides data preparation, model comparison, and a Streamlit inference application. Logistic Regression was selected using the recorded held-out and cross-validation results rather than assumed to be best. The saved pipeline includes the preprocessing used for customer predictions; see the evaluation caveat above when interpreting the reported metrics.
