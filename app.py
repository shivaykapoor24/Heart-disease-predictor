"""
Heart Disease Risk Predictor
Author: Shivay Kapoor

Entry point for the Streamlit app.
UI is kept here; ML logic lives in utils/.
"""

import streamlit as st
from utils.model import load_artifacts, preprocess, predict
from utils.validation import validate_inputs

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="🫀",
    layout="centered",
)

# ── Load ML artifacts once (cached) ────────────────────────────────────────────
@st.cache_resource
def get_artifacts():
    return load_artifacts()

model, scaler, expected_columns = get_artifacts()

# ── Header ──────────────────────────────────────────────────────────────────────
st.title("🫀 Heart Disease Risk Predictor")
st.markdown(
    "Enter your clinical details below. The model will estimate your risk of "
    "heart disease using a **K-Nearest Neighbours** classifier trained on the "
    "[UCI Heart Failure dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)."
)
st.divider()

# ── Input form ──────────────────────────────────────────────────────────────────
st.subheader("Patient Details")

col1, col2 = st.columns(2)

with col1:
    age          = st.slider("Age", 18, 100, 40, help="Patient age in years")
    sex          = st.selectbox("Sex", ["M", "F"], help="Biological sex")
    chest_pain   = st.selectbox(
        "Chest Pain Type",
        ["ATA", "NAP", "TA", "ASY"],
        help="ATA = Atypical Angina · NAP = Non-Anginal · TA = Typical Angina · ASY = Asymptomatic",
    )
    resting_bp   = st.number_input(
        "Resting Blood Pressure (mm Hg)", 80, 200, 120,
        help="Measured at rest",
    )
    cholesterol  = st.number_input(
        "Cholesterol (mg/dL)", 100, 600, 200,
        help="Serum cholesterol level",
    )
    fasting_bs   = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dL",
        [0, 1],
        format_func=lambda x: "Yes (> 120 mg/dL)" if x == 1 else "No (≤ 120 mg/dL)",
    )

with col2:
    resting_ecg  = st.selectbox(
        "Resting ECG",
        ["Normal", "ST", "LVH"],
        help="Normal · ST = ST-T wave abnormality · LVH = Left ventricular hypertrophy",
    )
    max_hr       = st.slider(
        "Max Heart Rate Achieved", 60, 220, 150,
        help="Maximum heart rate recorded during exercise",
    )
    exercise_angina = st.selectbox(
        "Exercise-Induced Angina", ["N", "Y"],
        format_func=lambda x: "Yes" if x == "Y" else "No",
    )
    oldpeak      = st.slider(
        "Oldpeak (ST Depression)", 0.0, 6.0, 1.0, step=0.1,
        help="ST depression induced by exercise relative to rest",
    )
    st_slope     = st.selectbox(
        "ST Slope",
        ["Up", "Flat", "Down"],
        help="Slope of the peak exercise ST segment",
    )

st.divider()

# ── Predict ─────────────────────────────────────────────────────────────────────
if st.button("🔍 Predict Risk", use_container_width=True, type="primary"):

    # Validate
    is_valid, err_msg = validate_inputs(age, resting_bp, cholesterol, max_hr, oldpeak)
    if not is_valid:
        st.error(f"**Please fix the following before predicting:**\n\n{err_msg}")
        st.stop()

    # Build raw input dict (one-hot encoding handled here)
    raw_input = {
        "Age":         age,
        "RestingBP":   resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS":   fasting_bs,
        "MaxHR":       max_hr,
        "Oldpeak":     oldpeak,
        f"Sex_{sex}": 1,
        f"ChestPainType_{chest_pain}": 1,
        f"RestingECG_{resting_ecg}": 1,
        f"ExerciseAngina_{exercise_angina}": 1,
        f"ST_Slope_{st_slope}": 1,
    }

    scaled = preprocess(raw_input, scaler, expected_columns)
    label, prob_low, prob_high = predict(model, scaled)

    # ── Result card ────────────────────────────────────────────────────────────
    st.subheader("Prediction Result")

    if label == 1:
        st.error(
            "### ⚠️ High Risk of Heart Disease\n"
            "The model indicates elevated cardiac risk. **This is not a medical diagnosis.** "
            "Please consult a cardiologist or healthcare professional promptly."
        )
    else:
        st.success(
            "### ✅ Low Risk of Heart Disease\n"
            "The model indicates a lower likelihood of heart disease based on the provided values. "
            "**Continue maintaining a healthy lifestyle** and follow up regularly with your doctor."
        )

    # Probability gauge
    st.markdown("#### Prediction Confidence")
    col_a, col_b = st.columns(2)
    col_a.metric("Low Risk Probability",  f"{prob_low  * 100:.1f}%")
    col_b.metric("High Risk Probability", f"{prob_high * 100:.1f}%")

    st.progress(prob_high, text=f"Risk score: {prob_high * 100:.1f}%")

    # Feature summary
    with st.expander("📋 View submitted values"):
        import pandas as pd
        summary = pd.DataFrame({
            "Feature": [
                "Age", "Sex", "Chest Pain Type", "Resting BP",
                "Cholesterol", "Fasting BS > 120", "Resting ECG",
                "Max HR", "Exercise Angina", "Oldpeak", "ST Slope",
            ],
            "Value": [
                age, sex, chest_pain, f"{resting_bp} mm Hg",
                f"{cholesterol} mg/dL",
                "Yes" if fasting_bs == 1 else "No",
                resting_ecg, f"{max_hr} bpm",
                exercise_angina, oldpeak, st_slope,
            ],
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)

# ── Footer ──────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "⚕️ **Disclaimer:** This tool is for educational purposes only and is not a substitute "
    "for professional medical advice, diagnosis, or treatment."
)
