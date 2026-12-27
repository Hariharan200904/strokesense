"""StrokeSense web app.

    python app.py      then open http://127.0.0.1:5000
"""

import joblib
import pandas as pd
from flask import Flask, render_template, request

from data import CATEGORIES, FEATURES, NUMBERS, YES_NO
from train import MODEL_PATH

LIMITS = {"age": (18, 100), "avg_glucose_level": (40, 400), "bmi": (10, 80)}
OPTIONS = {
    "gender": {"Female": "Female", "Male": "Male"},
    "ever_married": {"Yes": "Yes", "No": "No"},
    "work_type": {
        "Private": "Private company", "Self-employed": "Self-employed",
        "Govt_job": "Government", "Never_worked": "Never worked",
    },
    "Residence_type": {"Urban": "Urban", "Rural": "Rural"},
    "smoking_status": {
        "never smoked": "Never smoked", "formerly smoked": "Used to smoke",
        "smokes": "Smokes", "Unknown": "Not known",
    },
    "hypertension": {"0": "No", "1": "Yes"},
    "heart_disease": {"0": "No", "1": "Yes"},
}
LABELS = {
    "age": "Age", "avg_glucose_level": "Average glucose (mg/dL)", "bmi": "BMI",
    "hypertension": "High blood pressure", "heart_disease": "Heart disease",
    "gender": "Gender", "ever_married": "Ever married", "work_type": "Work",
    "Residence_type": "Home area", "smoking_status": "Smoking",
}


def read_patient(form):
    """Check the form and return a one-row table. Raises ValueError if it is wrong."""
    patient = {}
    for name in NUMBERS:
        low, high = LIMITS[name]
        try:
            value = float(form.get(name, ""))
        except ValueError:
            raise ValueError(f"{LABELS[name]} must be a number.") from None
        if not low <= value <= high:
            raise ValueError(f"{LABELS[name]} must be between {low} and {high}.")
        patient[name] = value
    for name in YES_NO + CATEGORIES:
        if form.get(name) not in OPTIONS[name]:
            raise ValueError(f"Choose an answer for {LABELS[name].lower()}.")
        patient[name] = int(form[name]) if name in YES_NO else form[name]
    return pd.DataFrame([patient])[FEATURES]


def create_app(model):
    app = Flask(__name__)

    @app.route("/", methods=["GET", "POST"])
    def home():
        result = error = None
        if request.method == "POST":
            try:
                patient = read_patient(request.form)
            except ValueError as problem:
                error = str(problem)
            else:
                risk = float(model.predict_risk(patient)[0])
                effects = [(LABELS[name], effect) for name, effect in model.explain(patient).items()]
                result = {
                    "risk": risk,
                    "average": model.average_risk,
                    "high": risk >= model.threshold,
                    "raises": [name for name, effect in effects if effect > 0.05][:3],
                    "lowers": [name for name, effect in effects if effect < -0.05][:3],
                }
        page = render_template(
            "index.html", labels=LABELS, limits=LIMITS, options=OPTIONS,
            form=request.form, result=result, error=error,
        )
        return page, 400 if error else 200

    return app


if __name__ == "__main__":
    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found. Run: python train.py")
    create_app(joblib.load(MODEL_PATH)).run()
