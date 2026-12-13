# Customer Churn Prediction System

An end-to-end machine learning application for identifying IBM Telco customers likely to leave. The project includes reproducible data preparation, model training and evaluation, a Jupyter analysis notebook, and a modern Streamlit dashboard.

## Problem statement

Customer churn has a direct cost on recurring revenue and retention operations. This case study trains and compares classifiers that estimate whether a customer is likely to churn, using customer account, service, contract, and billing characteristics.

## Objectives

- Clean and sample the IBM Telco churn dataset reproducibly.
- Prevent preprocessing leakage with Scikit-Learn pipelines.
- Compare Logistic Regression, Decision Tree, and Random Forest.
- Select a final model using consistent 5-fold cross-validation and test metrics.
- Save a complete preprocessing-and-classification pipeline.
- Provide an interactive Streamlit dashboard for analytics and prediction.

## Dataset

Source: [IBM Telco Customer Churn](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset).

The original file is retained unchanged as `Telco_customer_churn.csv` in this project. It contains 7,043 records. The project creates an exactly 1,000-record stratified sample at `data/telco_customer_churn_1000.csv`.

The original 11 blank `Total Charges` values are converted with `pd.to_numeric(..., errors="coerce")` and imputed using the median. No customer identifier or post-churn outcome field is used as a predictor.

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
Customer-Churn-Prediction/
|-- Telco_customer_churn.csv
|-- app.py
|-- README.md
|-- requirements.txt
|-- data/
|   `-- telco_customer_churn_1000.csv
|-- models/
|   |-- churn_model.joblib
|   |-- metadata.json
|   `-- model_comparison.csv
|-- assets/
|   `-- *_confusion_matrix.png
|-- src/
|   |-- data_processing.py
|   `-- train_models.py
|-- notebooks/
|   `-- customer_churn_analysis.ipynb
`-- tests/
    `-- test_project.py
```

## Installation

Python 3.11 or 3.12 is recommended for Streamlit Community Cloud compatibility.

```bash
cd "/Users/yatharth/Library/Mobile Documents/com~apple~CloudDocs/ML CASE STUDY/Customer-Churn-Prediction"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
pip install -r requirements.txt
```

## Training

To clean/sample the data, compare models, save the pipeline, and regenerate metrics:

```bash
python3 src/train_models.py
python3 -m unittest discover -s tests -v
```

## Jupyter notebook

Launch and open `notebooks/customer_churn_analysis.ipynb`:

```bash
jupyter notebook
```

## Run Streamlit locally

```bash
streamlit run app.py
```

The app loads `models/churn_model.joblib`; it does not retrain when started.

## Streamlit Community Cloud deployment

1. Push this project folder to a GitHub repository.
2. Open Streamlit Community Cloud and create a new app.
3. Select the repository and branch.
4. Set the main file path to `app.py`.
5. Confirm `requirements.txt` is installed.
6. Deploy.

No API keys or secrets are required.

## Screenshots

Run the application and add screenshots to `assets/` for a presentation-ready repository. Suggested screenshots:

- Dashboard overview
- Churn prediction form and probability indicator
- Model comparison
- Dataset insights

## Conclusion

The project provides a complete, reproducible churn-prediction workflow. Logistic Regression was selected from measured held-out and cross-validation results rather than assumed to be best, and the saved pipeline includes all preprocessing needed for Streamlit predictions.
