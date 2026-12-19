---
title: Medical Insurance Cost Predictor
emoji: 🏥
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Medical Insurance Cost Predictor (ANN + Flask)

A web application that predicts yearly medical insurance **charges** (a regression problem) from a person's
age, sex, BMI, number of children, smoking status and region. It serves the Artificial Neural Network trained in
AI Lab Task 4 through a Flask web form.

- **Dataset:** Medical Cost Personal Dataset (Kaggle, `insurance.csv`, 1,338 rows, 7 columns)
- **Model:** ANN with 8 inputs -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(1); Adam optimizer, MSE loss, 50 epochs
- **Preprocessing:** duplicate removal, one-hot encoding (`sex`, `smoker`, `region`), StandardScaler on inputs and target
- **Framework:** Python, TensorFlow/Keras, Flask, scikit-learn

## Project structure
```
app.py              Flask application (routes, validation, prediction)
train_model.py      Trains the ANN and saves the model + preprocessing objects
model/              insurance_ann.keras and preprocess.joblib (created by train_model.py)
templates/          index.html (form), result.html (prediction), base.html
static/style.css    Styling
requirements.txt    Python dependencies
Dockerfile          Deployment configuration (Hugging Face Docker Space)
```

## Installation and running locally
1. Install Python 3.10 - 3.12 and clone this repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Download `insurance.csv` from Kaggle (Medical Cost Personal Dataset) and put it in this folder.
4. Train and save the model: `python train_model.py insurance.csv`
5. Start the app: `python app.py`
6. Open http://localhost:7860 in your browser.

## How to use
1. Fill in age, sex, BMI, number of children, smoker and region.
2. Click **Predict charges**.
3. The result page shows the predicted yearly charges. Empty or invalid inputs show a clear error message.

## How prediction works
The form data is validated, converted to the same one-hot columns used in training (same column order), scaled with the
saved `StandardScaler`, passed to the ANN, and the output is converted back to dollars with the saved target scaler.

## Deployment
Deployed as a Docker Space on Hugging Face Spaces (port 7860) using the included `Dockerfile`.

## Acknowledgements
Dataset: "Medical Cost Personal Datasets" by Miri Choi on Kaggle. This project is for educational use only.
