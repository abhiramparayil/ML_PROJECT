import streamlit as st
import numpy as np
import joblib

# -----------------------------
# Load model & preprocessors
# -----------------------------
model = joblib.load('fitness_level_model.pkl')
scaler = joblib.load('scaler.pkl')

le_gender = joblib.load('le1.pkl')
le_smoking = joblib.load('le2.pkl')
le_alcohol = joblib.load('le3.pkl')
le_medical = joblib.load('le4.pkl')

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Fitness Predictor", layout="centered")

st.title("🏋️ Fitness Level Predictor")
st.markdown("Enter your details to predict fitness level")

# -----------------------------
# INPUT SECTION
# -----------------------------
st.subheader("📋 User Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 10, 100, 25)
    height = st.number_input("Height (cm)", 120, 220, 170)
    weight = st.number_input("Weight (kg)", 30, 150, 65)
    steps = st.number_input("Steps per day", 0, 50000, 5000)
    heart_rate = st.number_input("Heart Rate", 40, 200, 70)
    water = st.number_input("Water Intake (L)", 0.0, 10.0, 2.5)

with col2:
    calories = st.number_input("Calories Burned", 0, 5000, 500)
    sleep = st.number_input("Sleep Hours", 0.0, 12.0, 7.0)
    workout = st.number_input("Workout Frequency (per week)", 0, 14, 3)

    gender = st.selectbox("Gender", le_gender.classes_)
    smoking = st.selectbox("Smoking", le_smoking.classes_)
    alcohol = st.selectbox("Alcohol", le_alcohol.classes_)
    medical = st.selectbox("Medical Condition", le_medical.classes_)

# -----------------------------
# BMI AUTO CALCULATION
# -----------------------------
bmi = weight / ((height / 100) ** 2)
st.info(f"Calculated BMI: **{bmi:.2f}**")

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("🔍 Predict Fitness Level"):

    try:
        # Encode categorical values
        gender_enc = le_gender.transform([gender])[0]
        smoking_enc = le_smoking.transform([smoking])[0]
        alcohol_enc = le_alcohol.transform([alcohol])[0]
        medical_enc = le_medical.transform([medical])[0]

        # Feature order MUST match training
        features = np.array([[ 
            age,
            gender_enc,
            height,
            weight,
            bmi,
            steps,
            calories,
            heart_rate,
            sleep,
            water,
            workout,
            smoking_enc,
            alcohol_enc,
            medical_enc
        ]])

        # Scale
        features_scaled = scaler.transform(features)

        # Predict
        prediction = model.predict(features_scaled)[0]

        # -----------------------------
        # OUTPUT
        # -----------------------------
        st.success(f"🏆 Predicted Fitness Level: **{prediction}**")

    except Exception as e:
        st.error(f"⚠️ Error: {e}")