
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

data = pd.read_csv("dataset/test.csv")

features = [
    'S1_A', 'S1_V',
    'S2_A', 'S2_V',
    'S3_A', 'S3_V',
    'S4_A', 'S4_V',
    'SolRad', 'T_o',
    'W_Dir', 'W_Speed'
]

# Identify continuous segments
data["segment_id"] = (
    data["anomaly_class"].ne(data["anomaly_class"].shift())
).cumsum()

# Split complete segments, never individual rows
rng = np.random.RandomState(42)
train_indices = []
test_indices = []

for cls, group in data.groupby("anomaly_class"):
    segments = group["segment_id"].unique()
    rng.shuffle(segments)

    if len(segments) == 1:
        train_indices.extend(
            group.index.tolist()
        )
        print(f"Class {cls}: only one segment - training only")
        continue

    n_test = max(1, round(len(segments) * 0.20))
    n_test = min(n_test, len(segments) - 1)

    test_segments = segments[:n_test]
    train_segments = segments[n_test:]

    train_indices.extend(
        group[group["segment_id"].isin(train_segments)].index
    )
    test_indices.extend(
        group[group["segment_id"].isin(test_segments)].index
    )

X_train = data.loc[train_indices, features]
y_train = data.loc[train_indices, "anomaly_class"]

X_test = data.loc[test_indices, features]
y_test = data.loc[test_indices, "anomaly_class"]

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)

print("\nSegment-based Fault Detection Accuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred, zero_division=0
))

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/fault_type_model.pkl")

print("\nFault Type Model saved successfully!")
