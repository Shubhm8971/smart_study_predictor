# Smart Study & Exam Score Predictor

An end-to-end Machine Learning web application that predicts a student's final exam score (0–100), academic standing (`Pass (Distinction)`, `Pass`, or `At Risk`), and personalized study recommendations based on daily study habits, attendance percentage, prior exam performance, sleep hours, and extracurricular participation.

## Live Demo & Links

* **Live Web App:** [https://smartstudypredictor.streamlit.app/](https://smartstudypredictor.streamlit.app/)
* **GitHub Repository:** [https://github.com/Shubhm8971/smart_study_predictor](https://github.com/Shubhm8971/smart_study_predictor)

## Features & Workflow

* **Data Generation & Preprocessing (`train.py`):** Generates a 1,000-row student dataset (`data.csv`) and builds a leak-free Scikit-Learn `Pipeline` combining `ColumnTransformer`, `StandardScaler` for numeric features (`study_hours`, `attendance`, `previous_score`, `sleep_hours`), and `OneHotEncoder(drop="first")` for `extracurricular`.
* **Model Training & Evaluation:** Trains a `RandomForestRegressor` (`n_estimators=100`, `random_state=42`) on an 80/20 train-test split, evaluates performance with $R^2$ score and Mean Absolute Error (MAE), and serializes the trained pipeline to `model.pkl` via `joblib`.
* **Interactive Streamlit Dashboard (`app.py`):** Provides sliders and selectors for student inputs, displays predicted score and standing metrics, and surfaces rule-based study, attendance, and sleep recommendations.

## Project Structure

```text
smart_study_predictor/
├── app.py              # Interactive Streamlit web application
├── train.py            # Data generation, preprocessing pipeline, training & evaluation
├── model.pkl           # Serialized trained Scikit-Learn pipeline
├── data.csv            # Generated student dataset
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
