"""Flask web app that serves the trained ANN (medical insurance charges, regression)."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = keras.models.load_model(os.path.join(BASE_DIR, "model", "insurance_ann.keras"))
PRE = joblib.load(os.path.join(BASE_DIR, "model", "preprocess.joblib"))
FEATURE_COLUMNS, X_SCALER, Y_SCALER = PRE["feature_columns"], PRE["x_scaler"], PRE["y_scaler"]

SEX_OPTIONS = ["female", "male"]
SMOKER_OPTIONS = ["no", "yes"]
REGION_OPTIONS = ["northeast", "northwest", "southeast", "southwest"]

app = Flask(__name__)


def validate(form):
    """Return (clean_values, errors). Checks for empty, non-numeric and out-of-range input."""
    errors, clean = [], {}

    def number(name, label, cast, lo, hi):
        raw = (form.get(name) or "").strip()
        if raw == "":
            errors.append(f"{label} is required."); return
        try:
            val = cast(raw)
        except ValueError:
            errors.append(f"{label} must be a valid {'whole number' if cast is int else 'number'}."); return
        if not (lo <= val <= hi):
            errors.append(f"{label} must be between {lo} and {hi}."); return
        clean[name] = val

    def choice(name, label, options):
        raw = (form.get(name) or "").strip().lower()
        if raw == "":
            errors.append(f"{label} is required.")
        elif raw not in options:
            errors.append(f"{label} must be one of: {', '.join(options)}.")
        else:
            clean[name] = raw

    number("age", "Age", int, 18, 100)
    number("bmi", "BMI", float, 10.0, 60.0)
    number("children", "Number of children", int, 0, 10)
    choice("sex", "Sex", SEX_OPTIONS)
    choice("smoker", "Smoker", SMOKER_OPTIONS)
    choice("region", "Region", REGION_OPTIONS)
    return clean, errors


def predict_charges(v):
    """Same preprocessing as training: one-hot (drop_first), same column order, scale, predict, un-scale."""
    row = pd.DataFrame([{
        "age": v["age"], "bmi": v["bmi"], "children": v["children"],
        "sex": v["sex"], "smoker": v["smoker"], "region": v["region"],
    }])
    enc = pd.get_dummies(row, columns=["sex", "smoker", "region"], dtype=float)
    enc = enc.reindex(columns=FEATURE_COLUMNS, fill_value=0.0)   # same order; dropped dummy -> 0
    scaled = X_SCALER.transform(enc)
    pred_scaled = MODEL.predict(scaled, verbose=0)
    return float(Y_SCALER.inverse_transform(pred_scaled)[0][0])


@app.route("/")
def home():
    return render_template("index.html", values={}, errors=[],
                           sexes=SEX_OPTIONS, smokers=SMOKER_OPTIONS, regions=REGION_OPTIONS)


@app.route("/predict", methods=["POST"])
def predict():
    clean, errors = validate(request.form)
    if errors:
        return render_template("index.html", values=request.form, errors=errors,
                               sexes=SEX_OPTIONS, smokers=SMOKER_OPTIONS, regions=REGION_OPTIONS), 400
    charges = max(predict_charges(clean), 0.0)
    return render_template("result.html", values=clean, charges=f"{charges:,.2f}")


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), debug=False)
