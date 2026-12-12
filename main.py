
import pandas as pd
import joblib

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# Load test data
test = pd.read_csv("dataset/test.csv")

features = [
    'S1_A', 'S1_V',
    'S2_A', 'S2_V',
    'S3_A', 'S3_V',
    'S4_A', 'S4_V',
    'SolRad', 'T_o',
    'W_Dir', 'W_Speed'
]

X_test = test[features]
y_test = test['anomaly_class']

# Load saved model, scaler and threshold
model = joblib.load("models/solar_anomaly_model.pkl")
scaler = joblib.load("models/scaler.pkl")
threshold = joblib.load("models/threshold.pkl")

# Scale test data
X_test_scaled = scaler.transform(X_test)

# Calculate anomaly scores
scores = model.decision_function(X_test_scaled)

# Predict using calibrated threshold
y_pred = (scores < threshold).astype(int)

# Actual labels: 0 = Normal, 1 = Anomaly
y_actual = (y_test != 0).astype(int)

# Evaluation
print("Threshold:", threshold)
print("\nAccuracy:", accuracy_score(y_actual, y_pred))

print("\nClassification Report:")
print(classification_report(y_actual, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_actual, y_pred))
