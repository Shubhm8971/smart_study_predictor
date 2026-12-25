from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Page config
st.set_page_config(
    page_title="Smart Study & Exam Predictor",
    page_icon="🎓",
    layout="centered",
)

MODEL_PATH = Path("model.pkl")
DATA_PATH = Path("data.csv")

NUMERIC_FEATURES = [
    "study_hours",
    "attendance",
    "previous_score",
    "sleep_hours",
]
CATEGORICAL_FEATURES = ["extracurricular"]
TARGET_COLUMN = "exam_score"


def _build_training_dataframe() -> pd.DataFrame:
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN])
        if required.issubset(df.columns):
            return df

    # Fallback synthetic dataset matching train.py if data.csv is absent
    rng = np.random.default_rng(42)
    n_samples = 1000
    study_hours = np.round(rng.uniform(1, 10, n_samples), 1)
    attendance = np.round(rng.uniform(50, 100, n_samples), 1)
    previous_score = np.round(rng.uniform(40, 98, n_samples), 1)
    sleep_hours = np.round(rng.uniform(4, 9, n_samples), 1)
    extracurricular = rng.choice(["Yes", "No"], n_samples)

    exam_score = (
        (study_hours * 3.8)
        + (attendance * 0.25)
        + (previous_score * 0.42)
        + (sleep_hours * 1.1)
        + np.where(extracurricular == "Yes", 2.0, 0.0)
        + rng.normal(0, 3.0, n_samples)
    )
    exam_score = np.clip(np.round(exam_score, 1), 0, 100)

    return pd.DataFrame({
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "sleep_hours": sleep_hours,
        "extracurricular": extracurricular,
        "exam_score": exam_score,
    })


def _train_fallback_model() -> Pipeline:
    df = _build_training_dataframe()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(drop="first"), CATEGORICAL_FEATURES),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=100, random_state=42)),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


@st.cache_resource
def load_model() -> tuple[Pipeline, str]:
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH), "Loaded pre-trained model.pkl"
        except Exception:
            pass

    model = _train_fallback_model()
    return model, "Rebuilt model in-app due to pickle/version mismatch"


# Load trained model (with runtime fallback)
model, model_status = load_model()

st.title("🎓 Smart Study & Exam Score Predictor")
st.markdown(
    "Predict final exam performance based on daily study habits, attendance, and past academic metrics."
)
st.caption(model_status)
st.divider()

# Input Section
st.subheader("📊 Enter Student Metrics")

col1, col2 = st.columns(2)

with col1:
    study_hours = st.slider(
        "Daily Study Hours", min_value=0.0, max_value=12.0, value=5.0, step=0.5
    )
    attendance = st.slider(
        "Attendance Percentage (%)",
        min_value=40.0,
        max_value=100.0,
        value=85.0,
        step=1.0,
    )
    extracurricular = st.selectbox(
        "Extracurricular Activities", ["Yes", "No"]
    )

with col2:
    previous_score = st.slider(
        "Previous Exam Score (%)",
        min_value=30.0,
        max_value=100.0,
        value=72.0,
        step=1.0,
    )
    sleep_hours = st.slider(
        "Average Sleep Hours", min_value=3.0, max_value=10.0, value=7.0, step=0.5
    )

# Prediction Button
if st.button("Predict Exam Score", type="primary", use_container_width=True):
    input_data = pd.DataFrame({
        "study_hours": [study_hours],
        "attendance": [attendance],
        "previous_score": [previous_score],
        "sleep_hours": [sleep_hours],
        "extracurricular": [extracurricular],
    })

    prediction = float(np.clip(model.predict(input_data)[0], 0.0, 100.0))

    st.divider()
    st.subheader("🎯 Prediction Result")

    # Display Metrics
    res_col1, res_col2 = st.columns(2)
    res_col1.metric(label="Predicted Final Score", value=f"{prediction:.1f} / 100")

    status = (
        "Pass (Distinction)"
        if prediction >= 75
        else ("Pass" if prediction >= 40 else "At Risk")
    )
    res_col2.metric(label="Academic Standing", value=status)

    # Actionable AI Feedback
    st.markdown("### 💡 Personalized Recommendations")
    if study_hours < 4.0:
        st.warning(
            "• **Increase Study Time:** Increasing daily study from "
            f"{study_hours}h to 5h can boost your score by ~4-6 points."
        )
    if attendance < 75.0:
        st.warning(
            "• **Attendance Alert:** Low attendance correlates strongly with lower exam scores. Aim for >80%."
        )
    if sleep_hours < 6.0:
        st.info(
            "• **Rest Optimization:** Getting 7–8 hours of sleep improves retention and test performance."
        )
    if prediction >= 75:
        st.success(
            "• **Great Trajectory:** Your current habits put you on track for a top-tier score!"
        )