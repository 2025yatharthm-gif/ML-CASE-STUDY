from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.prediction import (
    ModelLoadError,
    PredictionResult,
    load_metadata as load_prediction_metadata,
    load_model as load_prediction_model,
    predict_customer,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "telco_customer_churn_1000.csv"
COMPARISON_PATH = PROJECT_ROOT / "models" / "model_comparison.csv"


@st.cache_resource
def load_model():
    return load_prediction_model()


@st.cache_data
def load_metadata():
    return load_prediction_metadata()


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_comparison():
    return pd.read_csv(COMPARISON_PATH)


def page_header(title, subtitle):
    st.markdown(f"## {title}")
    st.caption(subtitle)


def show_page_error(message: str, error: Exception) -> None:
    st.error(message)
    st.caption(str(error))


def render_churn_distribution(churn_counts, total):
    retained = int(churn_counts["No"])
    churned = int(churn_counts["Yes"])

    fig, ax = plt.subplots(figsize=(7, 3.4))
    bars = ax.barh(
        ["Retained", "Churned"],
        [retained, churned],
        color=["#167D78", "#D77A65"],
        height=0.56,
    )
    ax.invert_yaxis()
    ax.set_xlim(0, max(retained, churned) * 1.32)
    ax.set_xlabel("Customers")
    ax.xaxis.grid(True, color="#E7ECF2", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor="#344054")
    ax.tick_params(axis="x", colors="#667085")

    for bar, count in zip(bars, [retained, churned]):
        percent = count / total * 100
        ax.text(
            bar.get_width() + total * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,}  ·  {percent:.1f}%",
            va="center",
            ha="left",
            color="#344054",
            fontsize=10,
        )

    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


def render_workflow():
    st.markdown("### How the system works")
    st.caption("A simple path from customer information to a retention decision.")
    st.markdown(
        """
        <div class="workflow-sequence">
          Customer Data <span>→</span> Data Preprocessing <span>→</span>
          ML Model <span>→</span> Churn Prediction <span>→</span> Retention Action
        </div>
        <div class="workflow-grid">
          <div class="workflow-step"><span>01</span><strong>Customer data</strong><p>Account, service, contract, and billing details.</p></div>
          <div class="workflow-step"><span>02</span><strong>Data preprocessing</strong><p>The saved pipeline prepares numeric and categorical inputs.</p></div>
          <div class="workflow-step"><span>03</span><strong>ML model</strong><p>The selected Logistic Regression model estimates churn.</p></div>
          <div class="workflow-step"><span>04</span><strong>Churn prediction</strong><p>Review the predicted class and estimated probability.</p></div>
          <div class="workflow-step"><span>05</span><strong>Retention action</strong><p>Use the estimate to inform a customer-support review.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard(df, metadata, comparison):
    st.markdown(
        '<div class="eyebrow">CUSTOMER RETENTION ANALYTICS · CASE STUDY 181</div>',
        unsafe_allow_html=True,
    )
    st.title("Customer Churn Prediction System")
    st.markdown(
        "Explore churn patterns in the customer sample and understand how the trained "
        "model supports retention decisions."
    )

    metrics = metadata["metrics"]
    metric_columns = st.columns(4)
    metric_columns[0].metric("Dataset size", f"{len(df):,}")
    metric_columns[1].metric("Models trained", f"{comparison['model'].nunique():,}")
    metric_columns[2].metric("Selected model", metadata["model_name"])
    metric_columns[3].metric("Test accuracy", f"{metrics['accuracy']:.1%}")

    st.markdown("### Customer churn overview")
    st.markdown(
        "Customer churn occurs when a customer stops using a company’s service. "
        "The chart shows the observed outcomes in the existing 1,000-customer sample."
    )
    churn_counts = df["Churn"].value_counts().reindex(["No", "Yes"], fill_value=0)
    total = int(churn_counts.sum())
    retained = int(churn_counts["No"])
    churned = int(churn_counts["Yes"])
    if total == 0:
        raise ValueError("The customer dataset must contain churn outcome rows.")

    chart_column, counts_column = st.columns([1.65, 1])
    with chart_column:
        with st.container(border=True):
            st.markdown("#### Customer outcomes")
            render_churn_distribution(churn_counts, total)
    with counts_column:
        with st.container(border=True):
            st.markdown("#### Sample distribution")
            st.metric("Retained customers", f"{retained:,}")
            st.caption(f"{retained / total:.1%} of the sample")
            st.metric("Churned customers", f"{churned:,}")
            st.caption(f"{churned / total:.1%} of the sample")

    st.markdown("### Models evaluated")
    descriptions = {
        "Logistic Regression": "Estimates churn likelihood from a weighted combination of customer features.",
        "Decision Tree": "Uses a sequence of feature-based decisions to assign a churn outcome.",
        "Random Forest": "Combines predictions from multiple decision trees.",
    }
    model_columns = st.columns(comparison["model"].nunique())
    for column, model_name in zip(model_columns, comparison["model"].drop_duplicates()):
        with column:
            with st.container(border=True):
                if model_name == metadata["model_name"]:
                    st.caption("SELECTED MODEL")
                st.markdown(f"#### {model_name}")
                st.write(descriptions[model_name])

    st.info(
        f"**{metadata['model_name']} is selected.** {metadata['selection_rule']} "
        f"Its recorded held-out accuracy is {metrics['accuracy']:.1%}."
    )

    with st.container(border=True):
        render_workflow()


def render_how_it_works():
    page_header(
        "How It Works",
        "From customer attributes to a churn estimate and an informed retention review.",
    )
    with st.container(border=True):
        render_workflow()
    st.markdown("### Interpreting the result")
    st.write(
        "The prediction page returns a churn/stay class and a model-estimated churn "
        "probability. The probability is an estimate, not a guarantee or an automatic "
        "retention action."
    )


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
        customer = {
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
        }
        try:
            result: PredictionResult = predict_customer(customer, model, metadata)
        except (TypeError, ValueError, RuntimeError) as error:
            show_page_error("The prediction could not be generated. Check the customer inputs and model.", error)
            return
        probability = result.churn_probability
        predicted = result.prediction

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
        else:
            st.warning(f"Confusion matrix image is missing: {cm_path}")


def render_insights(df):
    page_header("Insights", "Patterns supported by the actual 1,000-customer sample")

    contract = pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
    contract = contract.reindex(["Month-to-month", "One year", "Two year"])
    fig, ax = plt.subplots(figsize=(7, 4))
    contract["Yes"].plot(kind="bar", color="#D77A65", ax=ax)
    ax.set_ylabel("Customers who churned (%)")
    ax.set_xlabel("Contract")
    ax.set_title("Churn rate by contract")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig, clear_figure=True)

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


def dashboard_page():
    try:
        render_dashboard(load_data(), load_metadata(), load_comparison())
    except (OSError, TypeError, ValueError, KeyError) as error:
        show_page_error("The dashboard could not load its required data or metadata.", error)


def prediction_page():
    try:
        model = load_model()
        metadata = load_metadata()
    except (OSError, ValueError, ModelLoadError) as error:
        show_page_error("Prediction is unavailable because the model or metadata could not be loaded.", error)
        return
    render_prediction(model, metadata)


def performance_page():
    try:
        render_performance(load_metadata(), load_comparison())
    except (OSError, TypeError, ValueError, KeyError) as error:
        show_page_error("Model performance data could not be loaded.", error)


def insights_page():
    try:
        render_insights(load_data())
    except (OSError, TypeError, ValueError, KeyError) as error:
        show_page_error("The customer dataset could not be loaded for Insights.", error)


def how_it_works_page():
    render_how_it_works()


st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: #F5F7FA !important;
    color: #344054 !important;
}
[data-testid="stHeader"] { background: #F5F7FA !important; }
[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E5EAF0;
}
[data-testid="stSidebar"] * { color: #344054 !important; }
[data-testid="stSidebarNav"] a { color: #344054 !important; }
[data-testid="stAppViewContainer"] .stMarkdown p,
[data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p,
[data-testid="stAppViewContainer"] label { color: #475467 !important; }
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 15px 16px;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
}
[data-testid="stMetricLabel"] p { color: #667085 !important; font-size: 0.82rem; }
[data-testid="stMetricValue"] {
    color: #1D2939 !important;
    font-size: 1.35rem !important;
    font-weight: 650;
    line-height: 1.25;
    white-space: normal;
    overflow-wrap: anywhere;
}
[data-testid="stMetricValue"] div {
    color: #1D2939 !important;
    font-size: 1.15rem !important;
    overflow: visible !important;
    text-overflow: clip !important;
    white-space: normal !important;
    overflow-wrap: anywhere;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}
.eyebrow {
    color: #167D78;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    margin-bottom: 0.4rem;
}
h1, h2, h3, h4 { color: #1D2939 !important; }
.eyebrow { color: #167D78 !important; }
.workflow-sequence {
    color: #475467;
    font-size: 0.95rem;
    font-weight: 600;
    line-height: 1.8;
    margin: 0.5rem 0 1rem;
}
.workflow-sequence span { color: #167D78 !important; padding: 0 0.25rem; }
.workflow-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.75rem;
}
.workflow-step {
    background: #F8FAFC;
    border: 1px solid #E5EAF0;
    border-radius: 10px;
    min-height: 118px;
    padding: 0.9rem;
}
.workflow-step span {
    color: #167D78 !important;
    display: block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    margin-bottom: 0.4rem;
}
.workflow-step strong { color: #1D2939 !important; display: block; font-size: 0.9rem; }
.workflow-step p { color: #667085 !important; font-size: 0.8rem; line-height: 1.5; margin: 0.35rem 0 0; }
@media (max-width: 760px) {
    .block-container { padding: 1.25rem 1rem 2rem; }
    div[data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 0.75rem; }
    div[data-testid="column"] { flex: 1 1 220px !important; min-width: 220px !important; }
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("#### Customer Churn")
    st.caption("Prediction System · Case Study 181")

page = st.navigation(
    {
        "Overview": [
            st.Page(dashboard_page, title="Dashboard", default=True),
        ],
        "Workspace": [
            st.Page(prediction_page, title="Churn Prediction"),
            st.Page(performance_page, title="Model Performance"),
            st.Page(insights_page, title="Insights"),
        ],
        "Guide": [
            st.Page(how_it_works_page, title="How It Works"),
        ],
    },
    position="sidebar",
)
page.run()
