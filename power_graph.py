
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Load power dataset
data = pd.read_csv("dataset/power_data.csv")

data = data.replace([np.inf, -np.inf], np.nan).dropna()

features = [
    'S1_A', 'S1_V',
    'S2_A', 'S2_V',
    'S3_A', 'S3_V',
    'S4_A', 'S4_V',
    'SolRad', 'T_o',
    'W_Dir', 'W_Speed'
]

# Create next 30-second power target
data["Target_Power"] = data["Total_DC_Power"].shift(-1)
data = data.dropna(subset=["Target_Power"])

X = data[features]
y = data["Target_Power"]

# Same chronological split used during training
split = int(len(data) * 0.80)

X_test = X.iloc[split:]
y_test = y.iloc[split:]

# Load trained model
model = joblib.load("models/solar_power_model.pkl")

# Predict
y_pred = model.predict(X_test)

actual = y_test.to_numpy()

# Print diagnostic information
print("Actual Power Minimum:", actual.min(), "W")
print("Actual Power Maximum:", actual.max(), "W")
print("Predicted Power Minimum:", y_pred.min(), "W")
print("Predicted Power Maximum:", y_pred.max(), "W")
print("Non-zero actual readings:", np.count_nonzero(actual))

# Find non-zero actual power readings
non_zero_indices = np.flatnonzero(actual > 0)

if len(non_zero_indices) == 0:
    print("No non-zero power readings found in test section.")
else:
    # Select a window around the first non-zero reading
    center = non_zero_indices[0]
    start = max(0, center - 150)
    end = min(len(actual), center + 150)

    plt.figure(figsize=(12, 6))

    plt.plot(
        range(start, end),
        actual[start:end],
        label="Actual Power"
    )

    plt.plot(
        range(start, end),
        y_pred[start:end],
        label="Predicted Power"
    )

    plt.title("Solar PV Actual vs Predicted Power")
    plt.xlabel("Test Samples (30-second intervals)")
    plt.ylabel("DC Power (W)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig("graphs/actual_vs_predicted_power.png")
    plt.show()

    print("Power graph saved successfully!")

