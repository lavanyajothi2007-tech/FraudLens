from pathlib import Path
import os

import requests
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# FRAUDLENS CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

try:
    API_BASE_URL = st.secrets["API_BASE_URL"]
except (st.errors.StreamlitSecretNotFoundError, KeyError):
    API_BASE_URL = os.getenv(
        "API_BASE_URL",
        "http://127.0.0.1:8001"
    )

API_BASE_URL = API_BASE_URL.rstrip("/")
API_URL = f"{API_BASE_URL}/predict"
st.set_page_config(
    page_title="FraudLens | Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 8% 3%, rgba(110,145,255,.10), transparent 27%),
        radial-gradient(circle at 95% 8%, rgba(95,220,205,.10), transparent 25%),
        #f5f7fc;
}

[data-testid="stHeader"] {
    background: rgba(245,247,252,.88);
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #101b3c 0%,
        #202c59 55%,
        #293b70 100%
    );
}

[data-testid="stSidebar"] * {
    color: #f4f6ff !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2.5rem;
}

h1, h2, h3 {
    color: #172747;
    font-weight: 800 !important;
}

.page-subtitle {
    color: #66738b;
    font-size: 1rem;
}

.section-line {
    height: 4px;
    border-radius: 8px;
    margin: 12px 0 18px 0;
    background: linear-gradient(
        90deg,
        #4776e6,
        #8056c9,
        #20b8a6
    );
}

.metric-card {
    background: #ffffff;
    border: 1px solid #e6eaf3;
    border-radius: 16px;
    padding: 17px 18px;
    min-height: 116px;
    box-shadow: 0 5px 18px rgba(28,45,85,.06);
    position: relative;
    overflow: hidden;
}

.metric-card:before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    height: 5px;
    width: 100%;
    background: linear-gradient(
        90deg,
        #4776e6,
        #8056c9,
        #20b8a6
    );
}

.metric-label {
    color: #71809a;
    font-size: .86rem;
    font-weight: 600;
    margin-bottom: 8px;
}

.metric-value {
    color: #172747;
    font-size: 1.65rem;
    font-weight: 800;
    line-height: 1.2;
}

.metric-note {
    color: #8994a8;
    font-size: .76rem;
    margin-top: 5px;
}

.info-card {
    background: #ffffff;
    border: 1px solid #e6eaf3;
    border-radius: 15px;
    padding: 17px 19px;
    box-shadow: 0 4px 15px rgba(28,45,85,.045);
}

.small-muted {
    color: #78859b;
    font-size: .88rem;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #e5e9f2;
    border-radius: 12px;
    overflow: hidden;
}

div.stButton > button,
div.stFormSubmitButton > button {
    border: 0;
    border-radius: 10px;
    color: white;
    font-weight: 700;
    background: linear-gradient(100deg,#426fe0,#7855c8);
    padding: .55rem 1.1rem;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    color: white;
    border: 0;
    filter: brightness(1.06);
}

.footer {
    text-align: center;
    color: #98a2b4;
    font-size: .78rem;
    padding-top: 25px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def project_path(relative_path):
    return BASE_DIR / relative_path


def load_csv(relative_path):

    path = project_path(relative_path)

    if not path.exists():
        return None

    try:
        return pd.read_csv(path)

    except Exception as exc:
        st.warning(f"Could not read {relative_path}: {exc}")
        return None


def metric_card(label, value, note=""):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def page_heading(title, subtitle):

    st.title(title)

    st.markdown(
        '<div class="section-line"></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )


def find_column(df, candidates):

    if df is None:
        return None

    lower_map = {
        str(col).lower(): col
        for col in df.columns
    }

    for candidate in candidates:

        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    return None


def read_metric(report, metric_name, default=0.0):

    if report is None or report.empty:
        return default

    name_col = find_column(
        report,
        ["Metric", "Name"]
    )

    value_col = find_column(
        report,
        ["Value", "Score"]
    )

    if name_col and value_col:

        row = report[
            report[name_col].astype(str).str.lower()
            == metric_name.lower()
        ]

        if not row.empty:

            try:
                return float(row.iloc[0][value_col])
            except (ValueError, TypeError):
                return default

    if metric_name in report.columns:

        try:
            return float(report.iloc[0][metric_name])
        except (ValueError, TypeError):
            return default

    return default


def format_percentage(value):
    return f"{value * 100:.2f}%"


# ============================================================
# LOAD PROJECT RESULTS
# ============================================================

model_comparison = load_csv(
    "results/model_comparison.csv"
)

performance_report = load_csv(
    "results/monitoring/performance_report.csv"
)

confusion_matrix = load_csv(
    "results/monitoring/confusion_matrix.csv"
)

shap_importance = load_csv(
    "results/shap/shap_feature_importance.csv"
)

drift_report = load_csv(
    "results/monitoring/drift_report.csv"
)

drift_summary = load_csv(
    "results/monitoring/drift_summary.csv"
)

monitoring_history = load_csv(
    "results/monitoring/monitoring_history.csv"
)


accuracy = read_metric(performance_report, "Accuracy")
precision = read_metric(performance_report, "Precision")
recall = read_metric(performance_report, "Recall")
f1_score = read_metric(performance_report, "F1_Score")
roc_auc = read_metric(performance_report, "ROC_AUC")
pr_auc = read_metric(performance_report, "PR_AUC")


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:white;margin-bottom:0'>🛡️ FraudLens</h2>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='color:#c5d0f2;font-size:.84rem'>"
        "Financial Fraud Detection System"
        "</p>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Fraud Detection",
            "Model Analytics",
            "Explainability",
            "Drift Monitoring",
            "Performance Monitoring"
        ]
    )

    st.markdown("---")

    st.caption(
        "Machine Learning • Explainability • Monitoring"
    )


# ============================================================
# 1. OVERVIEW
# ============================================================

if page == "Overview":

    page_heading(
        "FraudLens Dashboard",
        "An integrated view of fraud detection, model evaluation and monitoring."
    )

    cols = st.columns(4)

    overview_metrics = [
        ("Total Transactions", "284,807", "Original dataset records"),
        ("Fraud Transactions", "492", "0.173% of original records"),
        ("Model Accuracy", format_percentage(accuracy), "XGBoost test result"),
        ("Fraud Recall", format_percentage(recall), "Fraud cases identified")
    ]

    for col, (label, value, note) in zip(cols, overview_metrics):

        with col:
            metric_card(label, value, note)

    st.markdown("### Transaction Distribution")

    left, right = st.columns([1.1, 1])

    with left:

        distribution = pd.DataFrame({
            "Transaction Type": ["Genuine", "Fraud"],
            "Records": [284315, 492]
        })

        fig = px.pie(
            distribution,
            names="Transaction Type",
            values="Records",
            hole=0.62,
            color="Transaction Type",
            color_discrete_map={
                "Genuine": "#4776e6",
                "Fraud": "#e36b79"
            }
        )

        fig.update_layout(
            height=350,
            margin=dict(t=20, b=15, l=10, r=10),
            legend_title_text=""
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.markdown("""
        <div class="info-card">

        <h3>About FraudLens</h3>

        <p class="small-muted">
        FraudLens is an integrated financial fraud detection
        and model monitoring application.
        </p>

        <ul>
            <li>Transaction classification</li>
            <li>Machine learning model comparison</li>
            <li>SHAP explainability</li>
            <li>Data drift monitoring</li>
            <li>Model performance monitoring</li>
            <li>FastAPI prediction service</li>
        </ul>

        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Project Components")

    components = pd.DataFrame({
        "Component": [
            "Data Preprocessing",
            "Model Training",
            "Explainability",
            "Drift Monitoring",
            "API Backend",
            "Dashboard"
        ],
        "Technology": [
            "Pandas / Scikit-learn",
            "Logistic Regression / Random Forest / XGBoost",
            "SHAP",
            "PSI / KS Test",
            "FastAPI",
            "Streamlit / Plotly"
        ],
        "Purpose": [
            "Prepare transaction data",
            "Train and compare classifiers",
            "Explain model predictions",
            "Monitor feature distribution changes",
            "Serve transaction predictions",
            "Present results interactively"
        ]
    })

    st.dataframe(
        components,
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "The dataset is highly imbalanced. Accuracy alone is not sufficient; "
        "Precision, Recall, F1-score and PR-AUC are also important."
    )
# ============================================================
# 2. FRAUD DETECTION
# ============================================================

elif page == "Fraud Detection":

    page_heading(
        "Fraud Detection",
        "Submit transaction features to the trained XGBoost model."
    )

    st.info(
        "Enter Time, Amount and PCA features V1–V28. "
        "For meaningful predictions, use values in the same "
        "format as the training dataset."
    )

    with st.form("fraud_detection_form"):

        st.markdown("### Transaction Details")

        c1, c2 = st.columns(2)

        with c1:

            transaction_time = st.number_input(
                "Transaction Time",
                min_value=0.0,
                value=0.0,
                step=1.0
            )

        with c2:

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=100.0,
                step=10.0
            )

        st.markdown("### PCA Features")

        feature_values = {}

        feature_cols = st.columns(4)

        for index in range(1, 29):

            with feature_cols[(index - 1) % 4]:

                feature_values[f"V{index}"] = st.number_input(
                    f"V{index}",
                    value=0.0,
                    format="%.6f",
                    key=f"feature_v{index}"
                )

        submitted = st.form_submit_button(
            "Analyze Transaction",
            use_container_width=True
        )

    if submitted:

        payload = {
            "features": {
                "Time": float(transaction_time),
                "Amount": float(amount),
                **feature_values
            }
        }

        with st.spinner("Analyzing transaction..."):

            try:

                response = requests.post(
                    API_URL,
                    json=payload,
                    timeout=20
                )

                if response.ok:

                    result = response.json()

                    prediction = int(result["prediction"])

                    probability = float(
                        result.get("fraud_probability", 0)
                    )

                    risk_percentage = float(
                        result.get(
                            "risk_percentage",
                            probability * 100
                        )
                    )

                    if probability > 1:
                        probability /= 100

                    st.markdown("### Prediction Result")

                    a, b, c = st.columns(3)

                    with a:

                        metric_card(
                            "Classification",
                            "FRAUD" if prediction == 1 else "GENUINE",
                            "Model prediction"
                        )

                    with b:

                        metric_card(
                            "Fraud Probability",
                            f"{probability * 100:.2f}%",
                            "Estimated probability"
                        )

                    with c:

                        metric_card(
                            "Risk Percentage",
                            f"{risk_percentage:.2f}%",
                            "Estimated risk score"
                        )

                    if prediction == 1:

                        st.error(
                            "Potentially fraudulent transaction detected. "
                            "Further verification is recommended."
                        )

                    else:

                        st.success(
                            "The model classified this transaction as genuine."
                        )

                    with st.expander("View API Response"):

                        st.json(result)

                else:

                    st.error(
                        f"API Error: {response.status_code}\n"
                        f"{response.text}"
                    )

            except requests.exceptions.ConnectionError:

                st.error(
                    "Cannot connect to FraudLens API. "
                    "Start FastAPI using: "
                    "uvicorn src.api.main:app --reload"
                )

            except requests.exceptions.RequestException as exc:

                st.error(f"Request failed: {exc}")

            except (ValueError, KeyError, TypeError) as exc:

                st.error(f"Unexpected API response: {exc}")


# ============================================================
# 3. MODEL ANALYTICS
# ============================================================

elif page == "Model Analytics":

    page_heading(
        "Model Analytics",
        "Compare the evaluation results of the trained classification models."
    )

    st.markdown("### Model Comparison")

    if model_comparison is None or model_comparison.empty:

        st.warning(
            "Model comparison file not found. "
            "Check results/model_comparison.csv."
        )

    else:

        display_columns = [
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "ROC_AUC",
            "PR_AUC"
        ]

        available_columns = [
            col for col in display_columns
            if col in model_comparison.columns
        ]

        display_df = model_comparison[
            available_columns
        ].copy()

        for col in ["Accuracy", "Precision", "Recall"]:

            if col in display_df.columns:

                display_df[col] = pd.to_numeric(
                    display_df[col],
                    errors="coerce"
                ).map(
                    lambda value:
                    f"{value * 100:.2f}%"
                    if pd.notna(value)
                    else "—"
                )

        for col in ["F1_Score", "ROC_AUC", "PR_AUC"]:

            if col in display_df.columns:

                display_df[col] = pd.to_numeric(
                    display_df[col],
                    errors="coerce"
                ).map(
                    lambda value:
                    f"{value:.4f}"
                    if pd.notna(value)
                    else "—"
                )

        st.dataframe(
            display_df,
            hide_index=True,
            use_container_width=True
        )

        with st.expander("Detailed Classification Results"):

            detail_columns = [
                "Model",
                "True_Negatives",
                "False_Positives",
                "False_Negatives",
                "True_Positives"
            ]

            available_details = [
                col for col in detail_columns
                if col in model_comparison.columns
            ]

            if available_details:

                st.dataframe(
                    model_comparison[available_details],
                    hide_index=True,
                    use_container_width=True
                )

        st.markdown("### Performance Comparison")

        metric_options = [
            metric for metric in [
                "Accuracy",
                "Precision",
                "Recall",
                "F1_Score",
                "ROC_AUC",
                "PR_AUC"
            ]
            if metric in model_comparison.columns
        ]

        if metric_options:

            selected_metric = st.selectbox(
                "Choose evaluation metric",
                metric_options
            )

            chart_df = model_comparison.copy()

            chart_df[selected_metric] = pd.to_numeric(
                chart_df[selected_metric],
                errors="coerce"
            )

            is_percentage = selected_metric in [
                "Accuracy",
                "Precision",
                "Recall"
            ]

            if is_percentage:
                chart_df[selected_metric] *= 100

            fig = px.bar(
                chart_df,
                x="Model",
                y=selected_metric,
                color="Model",
                text=chart_df[selected_metric].map(
                    lambda value:
                    f"{value:.2f}"
                    if pd.notna(value)
                    else ""
                ),
                color_discrete_sequence=[
                    "#4776e6",
                    "#8056c9",
                    "#20b8a6"
                ],
                title=f"{selected_metric} Comparison"
            )

            fig.update_traces(
                textposition="outside",
                cliponaxis=False
            )

            fig.update_layout(
                height=420,
                plot_bgcolor="white",
                paper_bgcolor="white",
                showlegend=False,
                yaxis_title=(
                    "Percentage (%)"
                    if is_percentage
                    else selected_metric
                )
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.info(
            "XGBoost achieved the highest ROC-AUC and PR-AUC. "
            "Random Forest achieved the highest Precision and F1-score. "
            "The preferred model depends on the cost of missed fraud "
            "and false alerts."
        )
# ============================================================
# 4. EXPLAINABILITY
# ============================================================

elif page == "Explainability":

    page_heading(
        "Model Explainability",
        "Understand how model features contribute to fraud predictions."
    )

    st.markdown("### Global Feature Importance")

    if shap_importance is None or shap_importance.empty:

        st.warning(
            "SHAP importance file not found. "
            "Check results/shap/shap_feature_importance.csv."
        )

    else:

        feature_col = find_column(
            shap_importance,
            ["Feature", "feature_name"]
        )

        importance_col = find_column(
            shap_importance,
            [
                "Mean_Absolute_SHAP",
                "SHAP_Value",
                "Importance",
                "Mean_SHAP",
                "mean_abs_shap"
            ]
        )

        if feature_col and importance_col:

            chart_df = shap_importance.copy()

            chart_df[importance_col] = pd.to_numeric(
                chart_df[importance_col],
                errors="coerce"
            )

            chart_df = chart_df.dropna(
                subset=[importance_col]
            )

            chart_df = chart_df.sort_values(
                importance_col,
                ascending=False
            ).head(15)

            fig = px.bar(
                chart_df,
                x=importance_col,
                y=feature_col,
                orientation="h",
                color=importance_col,
                color_continuous_scale=[
                    "#4776e6",
                    "#8056c9",
                    "#20b8a6"
                ],
                title="Top 15 Features by Mean Absolute SHAP Value"
            )

            fig.update_layout(
                height=520,
                yaxis=dict(autorange="reversed"),
                plot_bgcolor="white",
                paper_bgcolor="white",
                coloraxis_showscale=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.markdown("### Feature Importance Table")

            st.dataframe(
                chart_df,
                hide_index=True,
                use_container_width=True
            )

            st.download_button(
                "Download SHAP Feature Importance",
                data=shap_importance.to_csv(index=False),
                file_name="shap_feature_importance.csv",
                mime="text/csv"
            )

        else:

            st.warning(
                "Could not identify Feature and SHAP importance columns."
            )

    st.markdown("---")

    st.markdown("### Individual Transaction Explanation")

    st.write(
        "Select a test transaction to inspect its prediction "
        "and SHAP feature contributions."
    )

    if st.button("Load Individual Explanation"):

        try:

            import shap
            import matplotlib.pyplot as plt

            model_path = project_path(
                "models/xgboost_model.pkl"
            )

            x_test_path = project_path(
                "data/deployment/X_test_sample.csv"
            )

            y_test_path = project_path(
                "data/deployment/y_test_sample.csv"
            )

            if not model_path.exists():
                st.error("XGBoost model file not found.")

            elif not x_test_path.exists():
                st.error("X_test.csv not found.")

            elif not y_test_path.exists():
                st.error("y_test.csv not found.")

            else:

                model = joblib.load(model_path)

                X_test = pd.read_csv(x_test_path)

                y_test = pd.read_csv(y_test_path)

                X_test = X_test[
                    [
                        col for col in X_test.columns
                        if col != "Unnamed: 0"
                    ]
                ]

                y_values = y_test.iloc[:, 0].values

                sample_index = st.number_input(
                    "Test transaction index",
                    min_value=0,
                    max_value=len(X_test) - 1,
                    value=0,
                    step=1
                )

                selected_row = X_test.iloc[
                    int(sample_index)
                ]

                actual_class = int(
                    y_values[int(sample_index)]
                )

                prediction = int(
                    model.predict(
                        selected_row.to_frame().T
                    )[0]
                )

                probability = float(
                    model.predict_proba(
                        selected_row.to_frame().T
                    )[0][1]
                )

                c1, c2, c3 = st.columns(3)

                with c1:

                    metric_card(
                        "Actual Class",
                        "Fraud" if actual_class == 1 else "Genuine"
                    )

                with c2:

                    metric_card(
                        "Predicted Class",
                        "Fraud" if prediction == 1 else "Genuine"
                    )

                with c3:

                    metric_card(
                        "Fraud Probability",
                        f"{probability * 100:.2f}%"
                    )

                explainer = shap.TreeExplainer(model)

                shap_values = explainer.shap_values(
                    selected_row.to_frame().T
                )

                if isinstance(shap_values, list):

                    values = shap_values[-1][0]

                else:

                    values = np.asarray(shap_values)

                    if values.ndim == 3:
                        values = values[0, :, -1]

                    elif values.ndim == 2:
                        values = values[0]

                explanation = pd.DataFrame({
                    "Feature": X_test.columns,
                    "Feature_Value": selected_row.values,
                    "SHAP_Value": values
                })

                explanation["Absolute_SHAP"] = (
                    explanation["SHAP_Value"].abs()
                )

                explanation = explanation.sort_values(
                    "Absolute_SHAP",
                    ascending=False
                )

                st.markdown("### Individual SHAP Contributions")

                top_features = explanation.head(15)

                fig = px.bar(
                    top_features,
                    x="SHAP_Value",
                    y="Feature",
                    orientation="h",
                    color="SHAP_Value",
                    color_continuous_scale=[
                        "#e36b79",
                        "#dce4f5",
                        "#20b8a6"
                    ],
                    title="Feature Contributions for Selected Transaction"
                )

                fig.update_layout(
                    height=520,
                    yaxis=dict(autorange="reversed"),
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    coloraxis_showscale=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.markdown("### Detailed SHAP Values")

                st.dataframe(
                    explanation,
                    hide_index=True,
                    use_container_width=True
                )

                st.download_button(
                    "Download Individual SHAP Report",
                    data=explanation.to_csv(index=False),
                    file_name="individual_shap_report.csv",
                    mime="text/csv"
                )

                st.caption(
                    "Positive SHAP values push the model output "
                    "towards the fraud class; negative values push "
                    "it away. SHAP values explain model behaviour, "
                    "not causation."
                )

        except ImportError:

            st.error(
                "SHAP or Matplotlib is not installed. "
                "Install using: pip install shap matplotlib"
            )

        except Exception as exc:

            st.error(
                f"Could not generate individual explanation: {exc}"
            )
# ============================================================
# 5. ADVANCED DRIFT MONITORING
# ============================================================

elif page == "Drift Monitoring":

    page_heading(
        "Drift Monitoring",
        "Monitor changes in feature distributions using PSI and the KS test."
    )

    st.markdown("### Monitoring Summary")

    if drift_report is None or drift_report.empty:

        st.warning(
            "Drift report not found. "
            "Run src/monitoring/drift_detection.py first."
        )

    else:

        psi_col = find_column(
            drift_report,
            ["PSI", "psi_value"]
        )

        feature_col = find_column(
            drift_report,
            ["Feature", "feature_name"]
        )

        status_col = find_column(
            drift_report,
            ["Drift_Status", "Status"]
        )

        ks_col = find_column(
            drift_report,
            ["KS_Statistic", "KS_Stat"]
        )

        pvalue_col = find_column(
            drift_report,
            ["KS_P_Value", "KS_PValue", "P_Value"]
        )

        statistical_col = find_column(
            drift_report,
            ["Statistical_Drift", "KS_Significant"]
        )

        if psi_col and feature_col:

            drift_df = drift_report.copy()

            drift_df[psi_col] = pd.to_numeric(
                drift_df[psi_col],
                errors="coerce"
            )

            drift_df = drift_df.dropna(
                subset=[psi_col]
            )

            total_features = len(drift_df)

            max_psi = drift_df[psi_col].max()

            avg_psi = drift_df[psi_col].mean()

            stable_count = 0
            warning_count = 0
            critical_count = 0

            if status_col:

                statuses = (
                    drift_df[status_col]
                    .astype(str)
                    .str.lower()
                )

                stable_count = statuses.str.contains(
                    "stable|no significant drift"
                ).sum()

                warning_count = statuses.str.contains(
                    "warning|moderate"
                ).sum()

                critical_count = statuses.str.contains(
                    "critical|significant"
                ).sum()

            else:

                stable_count = (
                    drift_df[psi_col] < 0.10
                ).sum()

                warning_count = (
                    (drift_df[psi_col] >= 0.10)
                    & (drift_df[psi_col] < 0.25)
                ).sum()

                critical_count = (
                    drift_df[psi_col] >= 0.25
                ).sum()

            statistical_count = 0

            if statistical_col:

                statistical_count = (
                    drift_df[statistical_col]
                    .astype(str)
                    .str.lower()
                    .isin(["true", "1", "yes"])
                    .sum()
                )

            elif pvalue_col:

                drift_df[pvalue_col] = pd.to_numeric(
                    drift_df[pvalue_col],
                    errors="coerce"
                )

                statistical_count = (
                    drift_df[pvalue_col] < 0.05
                ).sum()

            cols = st.columns(4)

            with cols[0]:

                metric_card(
                    "Features Monitored",
                    str(total_features),
                    "Total numerical features"
                )

            with cols[1]:

                metric_card(
                    "Maximum PSI",
                    f"{max_psi:.6f}",
                    "Highest observed PSI"
                )

            with cols[2]:

                metric_card(
                    "Average PSI",
                    f"{avg_psi:.6f}",
                    "Average feature PSI"
                )

            with cols[3]:

                metric_card(
                    "KS Significant",
                    str(statistical_count),
                    "Features with p-value < 0.05"
                )

            st.markdown("### PSI Drift Classification")

            a, b, c = st.columns(3)

            with a:

                metric_card(
                    "Stable",
                    str(stable_count),
                    "PSI below 0.10"
                )

            with b:

                metric_card(
                    "Warning",
                    str(warning_count),
                    "PSI from 0.10 to below 0.25"
                )

            with c:

                metric_card(
                    "Critical",
                    str(critical_count),
                    "PSI 0.25 or higher"
                )

            st.markdown("---")

            # PSI CHART

            st.markdown("### Population Stability Index")

            psi_chart = drift_df.sort_values(
                psi_col,
                ascending=False
            )

            fig = px.bar(
                psi_chart,
                x=feature_col,
                y=psi_col,
                color=psi_col,
                color_continuous_scale=[
                    "#20b8a6",
                    "#e9b44c",
                    "#e36b79"
                ],
                title="PSI by Feature"
            )

            fig.add_hline(
                y=0.10,
                line_dash="dash",
                line_color="#e9a23b",
                annotation_text="Warning threshold: 0.10"
            )

            fig.add_hline(
                y=0.25,
                line_dash="dash",
                line_color="#e36b79",
                annotation_text="Critical threshold: 0.25"
            )

            fig.update_layout(
                height=480,
                plot_bgcolor="white",
                paper_bgcolor="white",
                xaxis_title="Feature",
                yaxis_title="PSI"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # KS TEST CHART

            if ks_col:

                st.markdown("### Kolmogorov-Smirnov Test")

                drift_df[ks_col] = pd.to_numeric(
                    drift_df[ks_col],
                    errors="coerce"
                )

                ks_chart = drift_df.dropna(
                    subset=[ks_col]
                ).sort_values(
                    ks_col,
                    ascending=False
                )

                if not ks_chart.empty:

                    fig = px.bar(
                        ks_chart,
                        x=feature_col,
                        y=ks_col,
                        color=ks_col,
                        color_continuous_scale="Purples",
                        title="KS Statistic by Feature"
                    )

                    fig.update_layout(
                        height=430,
                        plot_bgcolor="white",
                        paper_bgcolor="white",
                        coloraxis_showscale=False
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            if pvalue_col:

                st.markdown("### KS Test P-Values")

                drift_df[pvalue_col] = pd.to_numeric(
                    drift_df[pvalue_col],
                    errors="coerce"
                )

                pvalue_chart = drift_df.dropna(
                    subset=[pvalue_col]
                ).sort_values(
                    pvalue_col,
                    ascending=True
                )

                if not pvalue_chart.empty:

                    fig = px.bar(
                        pvalue_chart,
                        x=feature_col,
                        y=pvalue_col,
                        color=pvalue_col,
                        color_continuous_scale="RdYlGn_r",
                        title="KS Test P-Value by Feature"
                    )

                    fig.add_hline(
                        y=0.05,
                        line_dash="dash",
                        line_color="red",
                        annotation_text="Significance level: 0.05"
                    )

                    fig.update_layout(
                        height=430,
                        plot_bgcolor="white",
                        paper_bgcolor="white"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            # DETAILED REPORT

            st.markdown("### Detailed Feature Drift Report")

            st.dataframe(
                drift_df,
                hide_index=True,
                use_container_width=True
            )

            st.download_button(
                "Download Drift Report",
                data=drift_df.to_csv(index=False),
                file_name="drift_report.csv",
                mime="text/csv"
            )

            # DRIFT SUMMARY

            if drift_summary is not None:

                st.markdown("### Drift Summary Report")

                st.dataframe(
                    drift_summary,
                    hide_index=True,
                    use_container_width=True
                )

                st.download_button(
                    "Download Drift Summary",
                    data=drift_summary.to_csv(index=False),
                    file_name="drift_summary.csv",
                    mime="text/csv"
                )

        else:

            st.error(
                "The drift report must contain Feature and PSI columns."
            )

    # MONITORING HISTORY

    st.markdown("---")

    st.markdown("### Monitoring History")

    if monitoring_history is None or monitoring_history.empty:

        st.info(
            "Monitoring history is not available yet. "
            "Run the drift monitoring script more than once "
            "to build monitoring history."
        )

    else:

        st.dataframe(
            monitoring_history,
            hide_index=True,
            use_container_width=True
        )

        history_psi_col = find_column(
            monitoring_history,
            ["Maximum_PSI", "Max_PSI", "Maximum_Psi"]
        )

        history_date_col = find_column(
            monitoring_history,
            ["Timestamp", "Date", "Run_Date"]
        )

        if history_psi_col:

            history_df = monitoring_history.copy()

            history_df[history_psi_col] = pd.to_numeric(
                history_df[history_psi_col],
                errors="coerce"
            )

            if history_date_col:

                fig = px.line(
                    history_df,
                    x=history_date_col,
                    y=history_psi_col,
                    markers=True,
                    title="Maximum PSI Across Monitoring Runs"
                )

            else:

                history_df["Monitoring Run"] = range(
                    1,
                    len(history_df) + 1
                )

                fig = px.line(
                    history_df,
                    x="Monitoring Run",
                    y=history_psi_col,
                    markers=True,
                    title="Maximum PSI Across Monitoring Runs"
                )

            fig.add_hline(
                y=0.10,
                line_dash="dash",
                line_color="#e9a23b"
            )

            fig.add_hline(
                y=0.25,
                line_dash="dash",
                line_color="#e36b79"
            )

            fig.update_layout(
                height=400,
                plot_bgcolor="white",
                paper_bgcolor="white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.download_button(
            "Download Monitoring History",
            data=monitoring_history.to_csv(index=False),
            file_name="monitoring_history.csv",
            mime="text/csv"
        )

    st.info(
        "Interpretation: PSI measures the magnitude of distribution "
        "change using defined bins. KS tests compare distributions "
        "statistically. A statistically significant KS result does "
        "not automatically indicate a practically important drift."
    )

    st.warning(
        "Current reference and test datasets are from a random split "
        "of the same dataset. This is a baseline comparison, not proof "
        "that production data has no drift."
    )


# ============================================================
# 6. PERFORMANCE MONITORING
# ============================================================

elif page == "Performance Monitoring":

    page_heading(
        "Performance Monitoring",
        "Evaluate the trained model using classification metrics and confusion matrix."
    )

    st.markdown("### Model Performance")

    metric_cols = st.columns(4)

    metrics = [
        ("Accuracy", accuracy),
        ("Precision", precision),
        ("Recall", recall),
        ("F1 Score", f1_score)
    ]

    for col, (label, value) in zip(metric_cols, metrics):

        with col:

            metric_card(
                label,
                f"{value * 100:.2f}%",
                "Held-out test evaluation"
            )

    metric_cols2 = st.columns(2)

    with metric_cols2[0]:

        metric_card(
            "ROC-AUC",
            f"{roc_auc:.4f}",
            "Ranking performance"
        )

    with metric_cols2[1]:

        metric_card(
            "PR-AUC",
            f"{pr_auc:.4f}",
            "Precision-recall performance"
        )

    st.markdown("---")

    st.markdown("### Confusion Matrix")

    if confusion_matrix is None or confusion_matrix.empty:

        st.warning(
            "Confusion matrix file not found."
        )

    else:

        cm = confusion_matrix.copy()

        if cm.shape == (2, 2):

            try:

                cm_values = cm.apply(
                    pd.to_numeric,
                    errors="coerce"
                ).fillna(0).values

                fig = go.Figure(
                    data=go.Heatmap(
                        z=cm_values,
                        x=["Predicted Genuine", "Predicted Fraud"],
                        y=["Actual Genuine", "Actual Fraud"],
                        text=cm_values,
                        texttemplate="%{text}",
                        colorscale="Blues",
                        showscale=True
                    )
                )

                fig.update_layout(
                    title="Confusion Matrix",
                    height=430,
                    plot_bgcolor="white",
                    paper_bgcolor="white"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            except Exception:

                st.dataframe(
                    confusion_matrix,
                    use_container_width=True
                )

        else:

            st.dataframe(
                confusion_matrix,
                use_container_width=True
            )

    st.markdown("### Complete Performance Report")

    if performance_report is not None:

        st.dataframe(
            performance_report,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "Download Performance Report",
            data=performance_report.to_csv(index=False),
            file_name="performance_report.csv",
            mime="text/csv"
        )

    st.info(
        "These metrics represent evaluation on the held-out test dataset. "
        "They are not continuous production monitoring measurements."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        FraudLens | Intelligent Financial Fraud Detection & Model Monitoring System
        <br>
        Machine Learning • SHAP Explainability • Data Drift Monitoring
    </div>
    """,
    unsafe_allow_html=True
)