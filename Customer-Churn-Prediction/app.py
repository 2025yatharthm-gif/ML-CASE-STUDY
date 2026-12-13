import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"
DATA_PATH = PROJECT_ROOT / "data" / "telco_customer_churn_1000.csv"
COMPARISON_PATH = PROJECT_ROOT / "models" / "model_comparison.csv"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_comparison():
    return pd.read_csv(COMPARISON_PATH)


def page_header(title, subtitle):
    st.markdown(f"## {title}")
    st.caption(subtitle)


def render_dashboard(df, metadata):
    page_header("Customer Analytics", "A focused overview of the sampled customer base")

    total = len(df)
    churned = int(df["ChurnBinary"].sum())
    retained = total - churned
    churn_rate = churned / total
    metrics = metadata["metrics"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{total:,}")
    c2.metric("Churned", f"{churned:,}", f"{churn_rate:.1%}")
    c3.metric("Retained", f"{retained:,}")
    c4.metric("Model accuracy", f"{metrics['accuracy']:.1%}")

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(
            [retained, churned],
            labels=["Retained", "Churned"],
            autopct="%1.1f%%",
            colors=["#1B8A6B", "#E66A5A"],
            startangle=90,
            wedgeprops={"width": 0.38},
        )
        ax.set_title("Customer status")
        st.pyplot(fig, clear_figure=True)

    with right:
        contract = pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
        contract = contract.reindex(["Month-to-month", "One year", "Two year"])
        fig, ax = plt.subplots(figsize=(7, 4))
        contract["Yes"].plot(kind="bar", color="#E66A5A", ax=ax)
        ax.set_ylabel("Churn rate (%)")
        ax.set_xlabel("")
        ax.set_title("Churn rate by contract")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig, clear_figure=True)


def render_prediction(model, metadata):
    page_header("Churn Prediction", "Enter customer attributes to estimate churn risk")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            monthly = st.number_input("Monthly charges ($)", 0.0, 500.0, 70.0, 1.0)
            total = st.number_input("Total charges ($)", 0.0, 15000.0, 850.0, 10.0)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            payment = st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        with col2:
            tech_support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
            online_security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            phone = st.selectbox("Phone service", ["Yes", "No"])
        with col3:
            senior = st.selectbox("Senior citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            gender = st.selectbox("Gender", ["Female", "Male"])

        submitted = st.form_submit_button("Predict churn risk", use_container_width=True)

    if submitted:
        customer = pd.DataFrame([{
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Contract": contract,
            "PaymentMethod": payment,
            "InternetService": internet,
            "TechSupport": tech_support,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "PaperlessBilling": paperless,
            "Gender": gender,
            "PhoneService": phone,
        }])
        customer = customer[metadata["feature_columns"]]
        probability = float(model.predict_proba(customer)[0][1])
        predicted = int(model.predict(customer)[0])

        st.markdown("---")
        result_col, gauge_col = st.columns([1, 1])
        with result_col:
            if predicted == 1:
                st.error("Likely to churn")
                st.write("This customer is estimated to have a higher risk of leaving.")
            else:
                st.success("Likely to stay")
                st.write("This customer is estimated to have a lower current churn risk.")
            st.metric("Churn probability", f"{probability:.1%}")

        with gauge_col:
            fig, ax = plt.subplots(figsize=(6, 2.2))
            ax.barh(["Risk"], [probability], color="#E66A5A", height=0.35)
            ax.barh(["Risk"], [1 - probability], left=[probability], color="#DDE7E3", height=0.35)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
            ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
            ax.set_title("Churn probability")
            ax.spines[["left", "right", "top"]].set_visible(False)
            st.pyplot(fig, clear_figure=True)


def render_performance(metadata, comparison):
    page_header("Model Performance", "Cross-validated and held-out test results")

    final_name = metadata["model_name"]
    metrics = metadata["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    c2.metric("Precision", f"{metrics['precision']:.1%}")
    c3.metric("Recall", f"{metrics['recall']:.1%}")
    c4.metric("F1-score", f"{metrics['f1']:.1%}")

    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("Model comparison")
        display = comparison.copy()
        metric_columns = [column for column in display.columns if column != "model"]
        display[metric_columns] = display[metric_columns].map(lambda value: f"{value:.3f}")
        st.dataframe(display, use_container_width=True, hide_index=True)
    with right:
        st.subheader("Final model")
        st.info(f"**{final_name}**\n\nSelected by highest 5-fold CV recall, then F1 and accuracy.")
        cm_path = PROJECT_ROOT / "assets" / f"{final_name.lower().replace(' ', '_')}_confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), caption="Held-out confusion matrix")


def render_insights(df):
    page_header("Insights", "Patterns supported by the actual 1,000-customer sample")

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(7, 4))
        df["tenure"].hist(by=df["Churn"], bins=12, ax=ax)
        ax.set_title("Tenure distribution by churn status")
        ax.set_xlabel("Tenure (months)")
        ax.set_ylabel("Customers")
        st.pyplot(fig, clear_figure=True)
    with right:
        fig, ax = plt.subplots(figsize=(7, 4))
        for label, group in df.groupby("Churn"):
            ax.hist(group["MonthlyCharges"], bins=15, alpha=0.55, label=f"Churn: {label}")
        ax.set_title("Monthly charges distribution")
        ax.set_xlabel("Monthly charges ($)")
        ax.set_ylabel("Customers")
        ax.legend()
        st.pyplot(fig, clear_figure=True)

    contract_rates = (
        df.assign(ChurnNumber=df["ChurnBinary"])
        .groupby("Contract")["ChurnNumber"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )
    support_rates = (
        df.assign(ChurnNumber=df["ChurnBinary"])
        .groupby("TechSupport")["ChurnNumber"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    i1, i2 = st.columns(2)
    i1.markdown("**Highest contract churn**")
    i1.write(contract_rates.round(1).to_frame("Churn rate (%)"))
    i2.markdown("**Churn rate by tech support**")
    i2.write(support_rates.round(1).to_frame("Churn rate (%)"))


st.set_page_config(
    page_title="ChurnIQ",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #F4F7F6; }
[data-testid="stSidebar"] { background: #12372A; }
[data-testid="stSidebar"] * { color: #F7FBF9 !important; }
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E5ECE8;
    border-radius: 14px;
    padding: 16px;
}
.block-container { padding-top: 1.5rem; max-width: 1250px; }
h1, h2, h3 { color: #16372C; }
</style>
""", unsafe_allow_html=True)


model = load_model()
metadata = load_metadata()
df = load_data()
comparison = load_comparison()

with st.sidebar:
    st.markdown("# ChurnIQ")
    st.caption("Customer retention analytics")
    page = st.radio(
        "Navigation",
        ["Dashboard", "Churn Prediction", "Model Performance", "Insights"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("IBM Telco dataset")
    st.caption(f"Reproducible sample: {len(df):,} customers")

if page == "Dashboard":
    render_dashboard(df, metadata)
elif page == "Churn Prediction":
    render_prediction(model, metadata)
elif page == "Model Performance":
    render_performance(metadata, comparison)
else:
    render_insights(df)
