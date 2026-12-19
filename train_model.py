"""
train_model.py  -  Retrains the Lab 4 ANN (insurance charges, regression) and saves
the model + preprocessing objects used by the Flask app.

Usage:  python train_model.py insurance.csv
Outputs (in ./model): insurance_ann.keras, preprocess.joblib
"""
import os, sys, random, warnings
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "insurance.csv"
TARGET, EPOCHS, BATCH_SIZE, SEED = "charges", 50, 32, 42
OUT_DIR = "model"
os.makedirs(OUT_DIR, exist_ok=True)

random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

# 1. Load and clean (same steps as Lab 4)
df = pd.read_csv(CSV_PATH).drop_duplicates().reset_index(drop=True)
print("Data shape:", df.shape)

# 2. One-hot encode the categorical columns (drop_first=True)
y = df[TARGET].values.reshape(-1, 1)
X = pd.get_dummies(df.drop(columns=[TARGET]), columns=["sex", "smoker", "region"],
                   drop_first=True, dtype=float)
feature_columns = list(X.columns)          # saved so the app uses the SAME order
print("Feature columns:", feature_columns)

# 3. Train/test split, then scale (fit on training data only)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
x_scaler, y_scaler = StandardScaler(), StandardScaler()
X_tr_s = x_scaler.fit_transform(X_tr); X_te_s = x_scaler.transform(X_te)
y_tr_s = y_scaler.fit_transform(y_tr);  y_te_s = y_scaler.transform(y_te)

# 4. Build the ANN: 8 -> 64 -> 32 -> 1 (ReLU, Adam, MSE)
model = keras.Sequential([
    layers.Input(shape=(X_tr_s.shape[1],)),
    layers.Dense(64, activation="relu", name="hidden_1"),
    layers.Dense(32, activation="relu", name="hidden_2"),
    layers.Dense(1, name="output"),
], name="ANN_Insurance")
model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mae"])
model.fit(X_tr_s, y_tr_s, validation_split=0.2, epochs=EPOCHS,
          batch_size=BATCH_SIZE, verbose=2)

# 5. Evaluate in original units (dollars)
pred = y_scaler.inverse_transform(model.predict(X_te_s, verbose=0))
rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
print(f"\nTest RMSE: {rmse:.2f} | MAE: {mean_absolute_error(y_te, pred):.2f} | R2: {r2_score(y_te, pred):.4f}")

# 6. Save model + preprocessing objects
model.save(os.path.join(OUT_DIR, "insurance_ann.keras"))
joblib.dump({"feature_columns": feature_columns, "x_scaler": x_scaler, "y_scaler": y_scaler},
            os.path.join(OUT_DIR, "preprocess.joblib"))
print("Saved model/insurance_ann.keras and model/preprocess.joblib")
