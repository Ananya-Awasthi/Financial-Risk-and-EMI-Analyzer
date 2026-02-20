import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Loan Risk System",
    layout="wide",
    page_icon="🏦"
)

# =========================
# CUSTOM STYLING
# =========================

st.markdown("""
<style>
.main {background-color: #0E1117;}
.block-container {padding-top: 2rem;}
div[data-testid="stMetric"] {
    background-color: #1c1f26;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================

model = joblib.load("model/loan_model.pkl")

# =========================
# HEADER
# =========================

st.title("🏦 Loan Risk Assessment & EMI Simulator")
st.markdown("### Analyze financial risk and simulate EMI impact using ML-powered evaluation.")

st.divider()

# =========================
# INPUT SECTION
# =========================

col1, col2, col3 = st.columns(3)

with col1:
    applicant_income = st.number_input("Applicant Income", min_value=0, step=1000)

with col2:
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0, step=1000)

with col3:
    loan_amount = st.number_input("Loan Amount", min_value=0, step=10000)

loan_term = st.slider(
    "Loan Term (Months)",
    min_value=12,
    max_value=360,
    value=120,
    step=12
)

credit_history = st.selectbox(
    "Credit History",
    [1, 0],
    format_func=lambda x: "Good (1)" if x == 1 else "Bad (0)"
)

st.divider()

# =========================
# MAIN BUTTON
# =========================

if st.button("🚀 Evaluate Loan Profile"):

    total_income = applicant_income + coapplicant_income

    if total_income == 0:
        st.error("Total income cannot be zero.")
        st.stop()

    debt_ratio = loan_amount / total_income

    # EMI CALCULATION
    annual_interest_rate = 8
    monthly_rate = annual_interest_rate / (12 * 100)
    n = loan_term
    P = loan_amount

    emi = (P * monthly_rate * (1 + monthly_rate) ** n) / ((1 + monthly_rate) ** n - 1)
    emi_ratio = emi / total_income

    # MODEL INPUT
    input_data = pd.DataFrame({
        "ApplicantIncome": [applicant_income],
        "CoapplicantIncome": [coapplicant_income],
        "LoanAmount": [loan_amount],
        "Loan_Amount_Term": [loan_term],
        "Credit_History": [credit_history],
        "TotalIncome": [total_income],
        "DebtIncomeRatio": [debt_ratio]
    })

    for col in model.feature_names_in_:
        if col not in input_data.columns:
            input_data[col] = 0

    input_data = input_data[model.feature_names_in_]

    approval_probability = model.predict_proba(input_data)[0][1]
    risk_score = (1 - approval_probability) * 100

    # =========================
    # TABS
    # =========================

    tab1, tab2, tab3 = st.tabs(["📊 Risk", "💰 EMI", "📈 Analytics"])

    # =========================
    # TAB 1 — RISK
    # =========================

    with tab1:

        st.subheader("Risk Assessment")

        st.metric("Risk Score", f"{risk_score:.2f}/100")

        st.progress(int(risk_score))

        if risk_score < 40:
            st.success("Low Risk Applicant")
        elif risk_score < 70:
            st.warning("Medium Risk Applicant")
        else:
            st.error("High Risk Applicant")

        st.markdown("### Financial Health Indicators")

        st.write("**Debt-to-Income Ratio**")
        st.progress(min(int(debt_ratio * 10), 100))

        st.write("**EMI-to-Income Ratio**")
        st.progress(min(int(emi_ratio * 100), 100))

    # =========================
    # TAB 2 — EMI
    # =========================

    with tab2:

        st.subheader("EMI Analysis")

        colA, colB = st.columns(2)

        with colA:
            st.metric("Monthly EMI", f"₹{emi:,.2f}")

        with colB:
            st.metric("EMI to Income Ratio", f"{emi_ratio:.2f}")

        total_payment = emi * loan_term
        total_interest = total_payment - loan_amount

        st.markdown("### Loan Cost Breakdown")
        st.info(f"Total Payment: ₹{total_payment:,.2f}")
        st.info(f"Total Interest Paid: ₹{total_interest:,.2f}")

    # =========================
    # TAB 3 — ANALYTICS
    # =========================

    with tab3:

        st.subheader("EMI Comparison Across Loan Terms")

        terms = list(range(12, 361, 12))
        emi_values = []

        for t in terms:
            emi_calc = (P * monthly_rate * (1 + monthly_rate) ** t) / ((1 + monthly_rate) ** t - 1)
            emi_values.append(emi_calc)

        fig, ax = plt.subplots()
        ax.plot(terms, emi_values)
        ax.set_xlabel("Loan Term (Months)")
        ax.set_ylabel("EMI")
        ax.set_title("EMI vs Loan Term")
        st.pyplot(fig)

        st.info("Longer tenure reduces EMI but increases total interest paid.")

    st.divider()

    # =========================
    # SMART SUGGESTIONS
    # =========================

    st.markdown("### 💡 Smart Improvement Suggestions")

    if debt_ratio > 3:
        st.warning("Reduce loan amount or increase income.")

    if credit_history == 0:
        st.warning("Improve credit history before applying.")

    if emi_ratio > 0.4:
        st.warning("Consider longer tenure to reduce EMI burden.")

    if risk_score < 40:
        st.success("Applicant profile looks financially stable.")