
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Load training dataset
train = pd.read_csv("dataset/train.csv")

features = [
    'S1_A', 'S1_V',
    'S2_A', 'S2_V',
    'S3_A', 'S3_V',
    'S4_A', 'S4_V',
    'SolRad', 'T_o',
    'W_Dir', 'W_Speed'
]

X = train[features]

# Split normal data into training and validation
X_fit, X_val = train_test_split(
    X, test_size=0.20, random_state=42
)

# Scale data
scaler = StandardScaler()
X_fit_scaled = scaler.fit_transform(X_fit)
X_val_scaled = scaler.transform(X_val)

# Train Isolation Forest
model = IsolationForest(
    n_estimators=100,
    contamination='auto',
    random_state=42
)

model.fit(X_fit_scaled)

# Calculate threshold using normal validation data
val_scores = model.decision_function(X_val_scaled)
threshold = np.percentile(val_scores, 5)

# Save model, scaler and threshold
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/solar_anomaly_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(threshold, "models/threshold.pkl")

print("Model training completed successfully!")
print("Threshold:", threshold)
print("Model, scaler and threshold saved successfully.")

