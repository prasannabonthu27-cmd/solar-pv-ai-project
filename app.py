
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os

st.set_page_config(
    page_title="Solar PV AI Dashboard",
    page_icon="☀️",
    layout="wide"
)

st.title("☀️ AI-Based Solar PV Monitoring Dashboard")
st.subheader("Fault Detection | Performance Monitoring | Power Prediction")

# Sensor features
features = [
    'S1_A', 'S1_V',
    'S2_A', 'S2_V',
    'S3_A', 'S3_V',
    'S4_A', 'S4_V',
    'SolRad', 'T_o',
    'W_Dir', 'W_Speed'
]

fault_names = {
    0: "Normal",
    1: "Partial Shading A4",
    2: "Partial Shading A5",
    3: "Induced Mismatch",
    4: "Current Dips",
    5: "Spikes",
    6: "Dropouts",
    7: "Scaling",
    8: "Noise",
    9: "Stuck Sensor"
}

# Check required files
required_files = [
    "dataset/test.csv",
    "models/solar_anomaly_model.pkl",
    "models/scaler.pkl",
    "models/threshold.pkl",
    "models/fault_type_model.pkl",
    "models/solar_power_model.pkl"
]

missing_files = [f for f in required_files if not os.path.exists(f)]

if missing_files:
    st.error("Required files are missing:")
    for file in missing_files:
        st.write(file)
    st.stop()

# Load dataset and models
@st.cache_data
def load_data():
    return pd.read_csv("dataset/test.csv")

data = load_data()

anomaly_model = joblib.load("models/solar_anomaly_model.pkl")
scaler = joblib.load("models/scaler.pkl")
threshold = joblib.load("models/threshold.pkl")
fault_model = joblib.load("models/fault_type_model.pkl")
power_model = joblib.load("models/solar_power_model.pkl")

# Validate data
if not all(col in data.columns for col in features):
    st.error("Required sensor columns are missing from dataset.")
    st.stop()

if data[features].isnull().any().any():
    st.error("Dataset contains missing sensor values.")
    st.stop()

# Calculate DC power
for i in range(1, 5):
    data[f"S{i}_Power"] = data[f"S{i}_A"] * data[f"S{i}_V"]

power_columns = [
    "S1_Power", "S2_Power",
    "S3_Power", "S4_Power"
]

data["Total_DC_Power"] = data[power_columns].sum(axis=1)

# Fault detection
X = data[features]
X_scaled = scaler.transform(X)

scores = anomaly_model.decision_function(X_scaled)
data["Anomaly_Score"] = scores
data["Fault_Status"] = np.where(scores < threshold, "Fault", "Normal")

# Fault type prediction
data["Predicted_Fault_Type"] = fault_model.predict(X)

data["Fault_Name"] = data["Predicted_Fault_Type"].map(fault_names)

# Power prediction
data["Predicted_Power"] = power_model.predict(X)

# Dashboard navigation
st.sidebar.title("Dashboard Menu")

page = st.sidebar.radio(
    "Select Module",
    [
        "Overview",
        "Fault Detection",
        "Fault Type Detection",
        "Power Monitoring",
        "Power Prediction"
    ]
)

# OVERVIEW
if page == "Overview":

    st.header("Solar PV System Overview")

    total_records = len(data)
    fault_count = (data["Fault_Status"] == "Fault").sum()
    normal_count = total_records - fault_count

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records:,}")
    col2.metric("Normal Records", f"{normal_count:,}")
    col3.metric("Detected Faults", f"{fault_count:,}")
    col4.metric(
        "Maximum DC Power",
        f"{data['Total_DC_Power'].max():.2f} W"
    )

    st.subheader("Solar PV Power Overview")

    st.line_chart(data["Total_DC_Power"].head(1000))

    st.subheader("Fault Status Distribution")

    st.bar_chart(data["Fault_Status"].value_counts())

# FAULT DETECTION
elif page == "Fault Detection":

    st.header("AI-Based Solar PV Fault Detection")

    fault_data = data[data["Fault_Status"] == "Fault"]

    col1, col2 = st.columns(2)

    col1.metric("Detected Faults", len(fault_data))
    col2.metric("Normal Records", len(data) - len(fault_data))

    st.subheader("Fault Detection Results")

    st.dataframe(
        data[[
            "timestamp",
            "Anomaly_Score",
            "Fault_Status"
        ]].tail(100),
        use_container_width=True
    )

# FAULT TYPE DETECTION
elif page == "Fault Type Detection":

    st.header("Solar PV Fault Type Classification")

    fault_data = data[data["Fault_Status"] == "Fault"].copy()

    if len(fault_data) > 0:

        st.subheader("Detected Fault Types")

        st.bar_chart(
            fault_data["Fault_Name"].value_counts()
        )

        st.subheader("Fault Details")

        st.dataframe(
            fault_data[[
                "timestamp",
                "Fault_Name",
                "Anomaly_Score"
            ]].tail(100),
            use_container_width=True
        )

    else:
        st.success("No faults detected by the anomaly model.")

# POWER MONITORING
elif page == "Power Monitoring":

    st.header("Solar PV Performance Monitoring")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Maximum DC Power",
        f"{data['Total_DC_Power'].max():.2f} W"
    )

    col2.metric(
        "Average DC Power",
        f"{data['Total_DC_Power'].mean():.2f} W"
    )

    col3.metric(
        "Minimum DC Power",
        f"{data['Total_DC_Power'].min():.2f} W"
    )

    st.subheader("Individual String Power")

    st.line_chart(data[power_columns].head(1000))

    st.subheader("Total DC Power")

    st.line_chart(data["Total_DC_Power"].head(1000))

# POWER PREDICTION
elif page == "Power Prediction":

    st.header("AI-Based Solar PV Power Prediction")

    col1, col2 = st.columns(2)

    col1.metric(
        "Average Predicted Power",
        f"{data['Predicted_Power'].mean():.2f} W"
    )

    col2.metric(
        "Maximum Predicted Power",
        f"{data['Predicted_Power'].max():.2f} W"
    )

    st.subheader("Actual vs Predicted Power")

    graph_data = pd.DataFrame({
        "Actual Power": data["Total_DC_Power"].iloc[:1000].to_numpy(),
        "Predicted Power": data["Predicted_Power"].iloc[:1000].to_numpy()
    })

    st.line_chart(graph_data)

    st.subheader("Power Prediction Details")

    st.dataframe(
        data[[
            "Total_DC_Power",
            "Predicted_Power"
        ]].tail(100),
        use_container_width=True
    )

st.sidebar.success("Solar PV AI System Ready")

st.caption(
    "Academic Project: AI-Based Solar PV Fault Detection, "
    "Performance Monitoring & Power Prediction"
)
