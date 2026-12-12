
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load calculated power data
data = pd.read_csv("dataset/power_data.csv")

# Remove invalid values
data = data.replace([np.inf, -np.inf], np.nan).dropna()

# Sensor features
features = [
    'S1_A', 'S1_V',
    'S2_A', 'S2_V',
    'S3_A', 'S3_V',
    'S4_A', 'S4_V',
    'SolRad', 'T_o',
    'W_Dir', 'W_Speed'
]

# Target: next 30-second DC power
data["Target_Power"] = data["Total_DC_Power"].shift(-1)
data = data.dropna(subset=["Target_Power"])

X = data[features]
y = data["Target_Power"]

# Chronological split
split = int(len(data) * 0.80)

X_train = X.iloc[:split]
X_test = X.iloc[split:]
y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Smaller Random Forest model
model = RandomForestRegressor(
    n_estimators=30,
    max_depth=12,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

# Train model
model.fit(X_train, y_train)

# Predict power
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("SOLAR PV POWER PREDICTION RESULTS")
print("---------------------------------")
print("MAE:", mae, "W")
print("RMSE:", rmse, "W")
print("R2 Score:", r2)

# Save compressed model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/solar_power_model.pkl",
)

size_mb = os.path.getsize(
    "models/solar_power_model.pkl"
) / (1024 * 1024)

print("\nPower prediction model saved successfully!")
print("Model Size:", round(size_mb, 2), "MB")
