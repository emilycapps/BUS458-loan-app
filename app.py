import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Loan Approval & Lender Optimizer", page_icon="💰", layout="centered")

@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

st.title("💰 Personal Loan Approval & Lender Router")
st.write("Enter applicant details below to predict loan approval likelihood and identify the highest-revenue lending partner.")

with st.form("applicant_form"):
    col1, col2 = st.columns(2)
    with col1:
        fico = st.number_input("FICO Score", min_value=300, max_value=850, value=700)
        income = st.number_input("Monthly Gross Income ($)", min_value=0, value=5500, step=250)
        housing = st.number_input("Monthly Housing Payment ($)", min_value=0, value=1400, step=100)
        loan_amt = st.number_input("Requested Loan Amount ($)", min_value=500, value=15000, step=500)
    with col2:
        emp_status = st.selectbox("Employment Status", ["full_time", "part_time", "unemployed"])
        emp_sector = st.selectbox(
            "Employment Sector",
            [
                "financials", "information_technology", "health_care", "industrials",
                "real_estate", "materials", "utilities", "energy",
                "consumer_staples", "communication_services", "consumer_discretionary", "Unknown"
            ]
        )
        reason = st.selectbox(
            "Loan Reason",
            [
                "credit_card_refinancing", "debt_conslidation", "home_improvement",
                "major_purchase", "cover_an_unexpected_cost", "other"
            ]
        )
        bankrupt = st.selectbox("Ever Bankrupt or Foreclosed?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

    submitted = st.form_submit_button("Evaluate All Lenders")

if submitted:
    bounties = {"A": 250, "B": 350, "C": 150}
    results = []

    # Retrieve exact feature column order from the trained scikit-learn model
    expected_cols = list(model.feature_names_in_)

    for lender, bounty in bounties.items():
        raw_row = pd.DataFrame([{
            "Reason": reason,
            "Requested_Loan_Amount": loan_amt,
            "FICO_score": fico,
            "Employment_Status": emp_status,
            "Employment_Sector": emp_sector,
            "Monthly_Gross_Income": income,
            "Monthly_Housing_Payment": housing,
            "Ever_Bankrupt_or_Foreclose": bankrupt,
            "Lender": lender
        }])

        encoded_row = pd.get_dummies(raw_row, drop_first=True)
        aligned_row = encoded_row.reindex(columns=expected_cols, fill_value=0)

        prob = model.predict_proba(aligned_row)[0][1]
        exp_rev = prob * bounty
        results.append({
            "Lender": f"Lender {lender}",
            "Bounty": f"${bounty}",
            "Approval Probability": f"{prob:.1%}",
            "Expected Payout ($)": round(exp_rev, 2)
        })

    res_df = pd.DataFrame(results).sort_values(by="Expected Payout ($)", ascending=False)
    best = res_df.iloc[0]

    st.success(
        f"**Recommended Lender:** {best['Lender']} "
        f"(Approval Probability: {best['Approval Probability']} | Expected Payout: ${best['Expected Payout ($)']:.2f})"
    )
    st.dataframe(res_df, use_container_width=True, hide_index=True)
