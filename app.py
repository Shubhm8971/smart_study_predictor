import joblib
import pandas as pd
import streamlit as st

# Page config
st.set_page_config(
    page_title="Smart Study & Exam Predictor",
    page_icon="🎓",
    layout="centered",
)

# Load trained model
model = joblib.load("model.pkl")

st.title("🎓 Smart Study & Exam Score Predictor")
st.markdown(
    "Predict final exam performance based on daily study habits, attendance, and past academic metrics."
)
st.divider()

# Sidebar / Input Section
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

    prediction = model.predict(input_data)[0]

    st.divider()
    st.subheader("🎯 Prediction Result")

    # Display Metrics
    res_col1, res_col2 = st.columns(2)
    res_col1.metric(label="Predicted Final Score", value=f"{prediction:.1f} / 100")

    status = "Pass (Distinction)" if prediction >= 75 else ("Pass" if prediction >= 40 else "At Risk")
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