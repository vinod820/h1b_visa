import streamlit as st
import joblib
import pandas as pd

model = joblib.load('h1b_model.pkl')

st.title("🇺🇸 H1B Visa Approval Predictor")
st.write("Enter application details to predict approval likelihood.")

employer = st.text_input("Employer Name", "Google LLC")
job_title = st.text_input("Job Title", "Software Engineer")
soc_name = st.text_input("SOC Job Category", "Computer Occupations")
wage = st.number_input("Prevailing Wage (USD)", min_value=10000, max_value=500000, value=100000)
full_time = st.selectbox("Full Time Position?", ["Y", "N"])

if st.button("Predict"):
    input_df = pd.DataFrame([{
        'SOC_NAME': hash(soc_name) % 10000,
        'JOB_TITLE': hash(job_title) % 10000,
        'PREVAILING_WAGE': wage,
        'FULL_TIME_POSITION': 1 if full_time == 'Y' else 0,
        'EMPLOYER_NAME': hash(employer) % 10000
    }])

    proba = model.predict_proba(input_df)[0][1]
    prediction = "DENIED 🔴" if proba >= 0.777 else "CERTIFIED ✅"

    st.subheader(f"Prediction: {prediction}")
    st.metric("Denial Risk Score", f"{proba:.2%}")
    st.progress(float(proba))