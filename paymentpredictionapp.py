import streamlit as st
import joblib
import numpy as np
import os

# Load model and scaler
MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"
METRICS_PATH = "model_metrics.txt"

def load_model():
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    except Exception as e:
        st.error(f"Error loading model/scaler: {e}")
        return None, None

trained_model, scaler = load_model()

def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return f.read()
    return "No metrics available."

model_metrics = load_metrics()

st.set_page_config(page_title="Premium Default Prediction App", layout="centered")
st.title("💼 Premium Default Prediction App")
st.markdown("---")

st.subheader("Enter Policy Details")

perc = st.number_input("Percentage Premium Paid In Cash (0 to 1)", min_value=0.0, max_value=1.0, step=0.01)
age = st.number_input("Age In Days", min_value=5000, max_value=40000)
income = st.number_input("Income", min_value=10000, max_value=10000000)
count1 = st.number_input("Count of 3-6 Months Late", min_value=0.0, max_value=12.0)
count2 = st.number_input("Count of 6-12 Months Late", min_value=0.0, max_value=12.0)
count3 = st.number_input("Count of >12 Months Late", min_value=0.0, max_value=12.0)
aus = st.number_input("Application Underwriting Score", min_value=90.0, max_value=100.0, step=0.01)
nop = st.number_input("Number of Premiums Paid", min_value=1, max_value=60)

s_channel = st.radio("Sourcing Channel", ['A', 'B', 'C', 'D', 'E'])
r_area = st.radio("Residence Area", ['Urban', 'Rural'])

if st.button("Predict"):
    if trained_model is None or scaler is None:
        st.error("Model or scaler not loaded.")
    else:
        try:
            s_channels = ['A', 'B', 'C', 'D', 'E']
            r_areas = ['Urban', 'Rural']
            s_channel_vec = [1 if s_channel == ch else 0 for ch in s_channels]
            r_area_vec = [1 if r_area == area else 0 for area in r_areas]
            features = [perc, age, income, count1, count2, count3, aus, nop] + s_channel_vec + r_area_vec
            X = scaler.transform([features])
            pred = trained_model.predict(X)[0]
            prob = trained_model.predict_proba(X)[0][1]

            if pred == 1:
                st.success(f"✅ Will Pay Next Premium (Confidence: {prob:.2%})")
            else:
                st.warning(f"⚠️ Will Default Next Premium (Confidence: {(1 - prob):.2%})")
        except Exception as e:
            st.error(f"Prediction error: {e}")

st.markdown("---")
st.subheader("📊 Model Metrics")
st.text(model_metrics)
