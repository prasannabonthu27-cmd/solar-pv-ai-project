

import pandas as pd

train = pd.read_csv("dataset/train.csv")
test = pd.read_csv("dataset/test.csv")

print("========== TRAIN DATA ==========")
print("Shape:", train.shape)
print("Columns:", train.columns.tolist())
print("Missing values:")
print(train.isnull().sum().to_string())

print("\n========== TEST DATA ==========")
print("Shape:", test.shape)
print("Columns:", test.columns.tolist())
print("Missing values:")
print(test.isnull().sum().to_string())

print("\n========== COLUMN COMPARISON ==========")
print("Same columns:", train.columns.equals(test.columns))

print("\n========== DATA SAMPLE ==========")
print(test.head().to_string())

print("\n========== TRAIN ANOMALY CHECK ==========")

print(train["anomaly_class"].value_counts().sort_index())

print("\n========== TEST ANOMALY CHECK ==========")

print(test["anomaly_class"].value_counts().sort_index())

print("\n========== TRAIN DATA TYPES ==========")

print(train.dtypes)


