from flask import Flask, render_template, request
import joblib
import pandas as pd
import json

app = Flask(__name__)

# Load model & metrics
model = joblib.load("regression_model.pkl")
with open("metrics.json", "r") as f:
    metrics = json.load(f)

@app.route("/")
def home():
    return render_template("index.html", metrics=metrics)

@app.route("/predict", methods=["POST"])
def predict():
    age = int(request.form["age"])
    study_method = request.form["study_method"]
    study_hours = int(request.form["study_hours"])
    favorite_subject = request.form["favorite_subject"]

    input_data = pd.DataFrame([[age, study_method, study_hours, favorite_subject]],
                              columns=["Age", "StudyMethod", "StudyHours", "FavoriteSubject"])

    prediction = model.predict(input_data)[0]

    return render_template("index.html", 
                           prediction_text=f"Predicted Exam Score: {prediction:.2f}",
                           metrics=metrics)

if __name__ == "__main__":
    app.run(debug=True)
