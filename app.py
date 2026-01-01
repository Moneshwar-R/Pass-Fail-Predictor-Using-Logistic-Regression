from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load model and feature names
model = joblib.load("model/student_model.pkl")
feature_names = joblib.load("model/feature_names.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        age = float(request.form["age"])
        study_hours = float(request.form["study_hours"])
        attendance = float(request.form["attendance"])
        internet = int(request.form["internet"])
        extracurricular = int(request.form["extracurricular"])

        # Create input dataframe
        input_data = {
            "Age": age,
            "Study_Hours": study_hours,
            "Attendance": attendance,
            "Internet_Yes": internet,
            "Extracurricular_Yes": extracurricular
        }

        input_df = pd.DataFrame([input_data])

        # Add missing columns
        for col in feature_names:
            if col not in input_df.columns:
                input_df[col] = 0

        # Ensure column order
        input_df = input_df[feature_names]

        # Predict
        pred = model.predict(input_df)[0]
        prediction = "PASS ✅" if pred == 1 else "FAIL ❌"


    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)
