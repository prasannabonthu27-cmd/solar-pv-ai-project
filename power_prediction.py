
import pandas as pd

# Load solar PV dataset
data = pd.read_csv("dataset/test.csv")

# Calculate power for each solar string
for i in range(1, 5):
    data[f"S{i}_Power"] = data[f"S{i}_A"] * data[f"S{i}_V"]

# Select power columns
power_columns = [
    "S1_Power",
    "S2_Power",
    "S3_Power",
    "S4_Power"
]

# Calculate total DC power
data["Total_DC_Power"] = data[power_columns].sum(axis=1)

# Display first 10 records
print("\n===== SOLAR PV POWER CALCULATION =====")
print(data[power_columns + ["Total_DC_Power"]].head(10))

# Display non-zero power records
print("\n===== NON-ZERO POWER RECORDS =====")
non_zero = data[data["Total_DC_Power"] > 0]

if not non_zero.empty:
    print(non_zero[power_columns + ["Total_DC_Power"]].head(10))
else:
    print("No non-zero power records found.")

# Calculate power statistics
print("\n===== POWER STATISTICS =====")
print("Maximum DC Power:", data["Total_DC_Power"].max(), "W")
print("Average DC Power:", data["Total_DC_Power"].mean(), "W")
print("Minimum DC Power:", data["Total_DC_Power"].min(), "W")

# Save results
data.to_csv("dataset/power_data.csv", index=False)

print("\nPower calculation completed successfully!")
print("Power data saved in dataset/power_data.csv")
