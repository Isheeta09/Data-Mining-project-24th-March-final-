import streamlit as st
import numpy as np
import pickle

# Title
st.title("Customer Churn Prediction App")

# Load model and scaler
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Input fields (adjust based on your features later)
tenure = st.slider("Tenure", 0, 100, 10)
monthly_spend = st.number_input("Monthly Spend", 0.0, 1000.0, 100.0)

# Predict button
if st.button("Predict"):
    input_data = np.array([[tenure, monthly_spend]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("⚠️ High Churn Risk")
    else:
        st.success("✅ Low Churn Risk")