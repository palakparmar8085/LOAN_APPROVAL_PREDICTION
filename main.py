import streamlit as st
import pandas as pd
import numpy as np
import joblib

@st.cache_resource
def load_files():
    model = joblib.load("Loan_Approval_Predictor.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler

model, scaler = load_files()

st.set_page_config(page_title="Loan Approval Prediction", layout="centered")

st.markdown("""
<style>
    .stApp { background-color: #f0ffff; }
    div[data-testid="stForm"] { border: 2px solid #000000; }
    div[data-baseweb="select"] > div { border: 2px solid #cccccc; }
    label { color: #000000 !important; }
    placeholder { color: #aaaaaa; }
    .stTextInput div[data-baseweb="input"] + div { display: none; }
    div.stFormSubmitButton > button {
        background: linear-gradient(90deg, #FF5733, #C70039);
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
    <div style="display: flex; justify-content: center; color: #1B4F72;">
        <h2>🏦Loan Approval Prediction</h2>
    </div>
""", unsafe_allow_html=True)

with st.form("my_form"):
    d_no_of_dependents = st.text_input("Number of Dependents:", placeholder="Enter number of dependents")
    education = st.selectbox("Education Level:", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed:", ["Yes", "No"])
    d_income_annum = st.text_input("Annual Income:", placeholder="Enter annual income")
    d_loan_amount = st.text_input("Loan Amount:", placeholder="Enter loan amount")
    d_loan_term = st.text_input("Loan Term (in months):", placeholder="Enter loan term")
    d_cibil_score = st.text_input("CIBIL Score:", placeholder="Enter your CIBIL score")
    d_residential_assets = st.text_input("Residential Assets Value:", placeholder="Enter residential asset value")
    d_commercial_assets = st.text_input("Commercial Assets Value:", placeholder="Enter commercial asset value")
    d_luxury_assets = st.text_input("Luxury Assets Value:", placeholder="Enter luxury asset value")
    d_bank_asset_value = st.text_input("Bank Asset Value:", placeholder="Enter bank asset value")

    submit_button = st.form_submit_button("Predict", use_container_width=True)

if submit_button:
    try:
        inputs = [d_no_of_dependents, d_income_annum, d_loan_amount, d_loan_term, d_cibil_score, 
                  d_residential_assets, d_commercial_assets, d_luxury_assets, d_bank_asset_value]
        numeric_data = [float(x) for x in inputs]
        edu_val = 1 if education == "Graduate" else 0
        self_emp_val = 1 if self_employed == "Yes" else 0
        final_data = np.array([[
            numeric_data[0], edu_val, self_emp_val, 
            numeric_data[1], numeric_data[2], numeric_data[3], 
            numeric_data[4], numeric_data[5], numeric_data[6], 
            numeric_data[7], numeric_data[8]
        ]])
        prediction = model.predict(scaler.transform(final_data))
        
        if prediction[0] == 1:
            st.markdown("""
                <div style="background-color: #d4edda; padding: 20px; border-radius: 10px; border: 2px solid #28a745; color: #155724; font-size: 20px; font-weight: bold; text-align: center;">
                    🎉 Congratulations! Your Loan is Approved.
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
                <div style="background-color: #f8d7da; padding: 20px; border-radius: 10px; border: 2px solid #dc3545; color: #721c24; font-size: 20px; font-weight: bold; text-align: center;">
                    ❌ Sorry! Your Loan is Rejected.
                </div>
            """, unsafe_allow_html=True)
            
    except ValueError:
        st.markdown("""
            <div style="background-color: #f8d7da; padding: 20px; border-radius: 10px; border: 2px solid #dc3545; color: #721c24; font-size: 20px; font-weight: bold; text-align: center;">
                Error: Please enter valid numeric values in all fields.
            </div>
        """, unsafe_allow_html=True)