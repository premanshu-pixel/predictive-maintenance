
import pandas as pd

# Load original dataset
data = pd.read_csv("dataset/ai4i2020.csv")

print("Original Dataset Shape:", data.shape)

# Columns for outlier removal
columns = [
    "Rotational speed [rpm]",
    "Torque [Nm]"
]

# Calculate IQR limits and remove outliers
for col in columns:
    Q1 = data[col].quantile(0.25)
    Q3 = data[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    before = len(data)

    data = data[
        (data[col] >= lower_limit) &
        (data[col] <= upper_limit)
    ]

    removed = before - len(data)

    print(f"\nColumn: {col}")
    print(f"Lower Limit: {lower_limit:.2f}")
    print(f"Upper Limit: {upper_limit:.2f}")
    print(f"Rows Removed: {removed}")

# Save cleaned dataset
data.to_csv("dataset/ai4i2020_cleaned.csv", index=False)

print("\n========== OUTLIER REMOVAL SUMMARY ==========")
print("Original Dataset: 10000 rows")
print("Cleaned Dataset:", data.shape)
print("Total Rows Removed:", 10000 - len(data))
print("Cleaned dataset saved successfully!")
