from flask import Flask, render_template, request, jsonify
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
    # Get inputs from form
    age = int(request.form["age"])
    study_method = request.form["study_method"]
    study_hours = int(request.form["study_hours"])
    favorite_subject = request.form["favorite_subject"]

    # Prepare dataframe
    input_data = pd.DataFrame(
        [[age, study_method, study_hours, favorite_subject]],
        columns=["Age", "StudyMethod", "StudyHours", "FavoriteSubject"]
    )

    # Run prediction
    prediction = model.predict(input_data)[0]

    # Return as JSON
    return jsonify({"prediction": round(float(prediction), 2)})

if __name__ == "__main__":
    app.run(debug=True)
