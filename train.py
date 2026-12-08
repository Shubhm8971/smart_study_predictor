import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Generate realistic synthetic student data (1,000 records)
np.random.seed(42)
n_samples = 1000

study_hours = np.round(np.random.uniform(1, 10, n_samples), 1)
attendance = np.round(np.random.uniform(50, 100, n_samples), 1)
previous_score = np.round(np.random.uniform(40, 98, n_samples), 1)
sleep_hours = np.round(np.random.uniform(4, 9, n_samples), 1)
extracurricular = np.random.choice(["Yes", "No"], n_samples)

# Realistic target formula with slight random noise
exam_score = (
    (study_hours * 3.8)
    + (attendance * 0.25)
    + (previous_score * 0.42)
    + (sleep_hours * 1.1)
    + np.where(extracurricular == "Yes", 2.0, 0.0)
    + np.random.normal(0, 3.0, n_samples)
)
exam_score = np.clip(np.round(exam_score, 1), 0, 100)

df = pd.DataFrame({
    "study_hours": study_hours,
    "attendance": attendance,
    "previous_score": previous_score,
    "sleep_hours": sleep_hours,
    "extracurricular": extracurricular,
    "exam_score": exam_score,
})
df.to_csv("data.csv", index=False)

# 2. Split Features & Target
X = df.drop("exam_score", axis=1)
y = df["exam_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Data Preprocessing Pipeline
numeric_features = [
    "study_hours",
    "attendance",
    "previous_score",
    "sleep_hours",
]
categorical_features = ["extracurricular"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop="first"), categorical_features),
    ]
)

# 4. Build & Train Model Pipeline
model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=100, random_state=42)),
    ]
)

model_pipeline.fit(X_train, y_train)

# 5. Evaluate Performance
y_pred = model_pipeline.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("Model Training Complete!")
print(f"R² Accuracy Score: {r2 * 100:.2f}%")
print(f"Mean Absolute Error: ±{mae:.2f} marks")

# 6. Save Model
joblib.dump(model_pipeline, "model.pkl")
print("Saved model to model.pkl")