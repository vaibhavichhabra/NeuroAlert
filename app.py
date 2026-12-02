"""
NeuroAlert - early stroke risk screening app (Streamlit + scikit-learn)

Run:  streamlit run app.py
This is a screening aid for discussion with a doctor. It is not a diagnosis.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("models/neuroalert_model.joblib")
METRICS_PATH = Path("models/metrics.json")
HIGH_RISK_THRESHOLD = 0.5  # chosen during testing; see logbook Section 7.3

st.set_page_config(page_title="NeuroAlert", page_icon="🧠", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return None


st.title("🧠 NeuroAlert")
st.caption("Early stroke risk screening from basic health records")

if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python train_model.py` first.")
    st.stop()

model = load_model()

st.subheader("Enter health details")
col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age (years)", 18, 100, 50)
    gender = st.selectbox("Gender", ["Female", "Male", "Other"])
    avg_glucose_level = st.number_input("Average glucose level (mg/dL)",
                                        min_value=40.0, max_value=350.0,
                                        value=100.0, step=1.0)
with col2:
    bmi = st.number_input("BMI", min_value=10.0, max_value=70.0,
                          value=25.0, step=0.1)
    hypertension = st.radio("Diagnosed hypertension (high blood pressure)?",
                            ["No", "Yes"], horizontal=True)
    heart_disease = st.radio("Diagnosed heart disease?", ["No", "Yes"],
                             horizontal=True)
    smoking_status = st.selectbox("Smoking status",
                                  ["never smoked", "formerly smoked",
                                   "smokes", "Unknown"])

if st.button("Check stroke risk", type="primary"):
    row = pd.DataFrame([{
        "age": float(age),
        "avg_glucose_level": float(avg_glucose_level),
        "bmi": float(bmi),
        "gender": gender,
        "hypertension": 1 if hypertension == "Yes" else 0,
        "heart_disease": 1 if heart_disease == "Yes" else 0,
        "smoking_status": smoking_status,
    }])
    risk = float(model.predict_proba(row)[0, 1])

    st.metric("Estimated stroke risk", f"{risk * 100:.1f}%")
    if risk >= HIGH_RISK_THRESHOLD:
        st.warning("**Higher risk.** Please arrange a medical review with a doctor "
                   "soon to discuss blood pressure, glucose and lifestyle.")
    else:
        st.success("**Lower risk on this screen.** Keep up regular check-ups, "
                   "and see a doctor if you notice sudden symptoms.")

    st.error("**Emergency:** if someone shows sudden face droop, arm weakness, "
             "slurred speech, sudden confusion, vision loss or a severe headache, "
             "call emergency services immediately. Do not wait for this tool.")

with st.expander("About this model"):
    metrics = load_metrics()
    if metrics:
        st.write(f"Best model: **{metrics['best_model']}**")
        st.table(pd.DataFrame(metrics["results"]).T)
    st.write("Trained on a public, de-identified stroke dataset. The dataset is "
             "imbalanced (few stroke cases), so the model is judged mainly on "
             "recall and ROC-AUC rather than accuracy. NeuroAlert supports medical "
             "judgement and does not replace diagnosis.")
