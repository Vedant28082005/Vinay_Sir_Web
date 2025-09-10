import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt
import json

# Load dataset
df = pd.read_csv("synthetic_regression_dataset.csv")

X = df.drop("ExamScore", axis=1)
y = df["ExamScore"]

# Define columns
numeric_features = ["Age", "StudyHours"]
categorical_features = ["StudyMethod", "FavoriteSubject"]

# Preprocessing
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(drop="first")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Model pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", Ridge(alpha=1.0))
])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Metrics
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

metrics = {
    "R2_Score": round(r2, 3),
    "MAE": round(mae, 3),
    "MSE": round(mse, 3),
    "RMSE": round(rmse, 3)
}

print("Model Performance:", metrics)

# Save metrics as JSON
with open("metrics.json", "w") as f:
    json.dump(metrics, f)

# Save model
joblib.dump(model, "regression_model.pkl")

# ---------- Graphs ----------
# 1. Predicted vs Actual
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.7, color="royalblue", edgecolor="white")
plt.plot([y.min(), y.max()], [y.min(), y.max()], "--r", linewidth=2)
plt.xlabel("Actual Scores")
plt.ylabel("Predicted Scores")
plt.title("Predicted vs Actual")
plt.savefig("static/pred_vs_actual.png", bbox_inches="tight")
plt.close()

# 2. Residual Plot
residuals = y_test - y_pred
plt.figure(figsize=(6, 4))
plt.scatter(y_pred, residuals, alpha=0.7, color="darkorange", edgecolor="white")
plt.axhline(0, linestyle="--", color="black", linewidth=2)
plt.xlabel("Predicted Scores")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.savefig("static/residual_plot.png", bbox_inches="tight")
plt.close()
