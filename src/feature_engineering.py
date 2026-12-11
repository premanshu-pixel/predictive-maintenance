
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os

# Load cleaned dataset
data = pd.read_csv("dataset/ai4i2020_cleaned.csv")

print("Original Shape:", data.shape)

# Remove unnecessary identifier columns
data.drop(columns=["UDI", "Product ID"], inplace=True)

# Encode machine type
encoder = LabelEncoder()
data["Type"] = encoder.fit_transform(data["Type"])

# Remove failure mode columns to prevent data leakage
failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]
data.drop(columns=failure_columns, inplace=True)

# Separate features and target
X = data.drop(columns=["Machine failure"])
y = data["Machine failure"]

# Combine processed features and target
processed_data = X.copy()
processed_data["Machine failure"] = y

# Create output directory
os.makedirs("dataset/processed", exist_ok=True)

# Save processed dataset
processed_data.to_csv(
    "dataset/processed/machine_failure_data.csv",
    index=False
)

print("\n========== FEATURE ENGINEERING SUMMARY ==========")
print("Feature Shape:", X.shape)
print("Target Shape:", y.shape)
print("\nFeature Columns:")
print(X.columns.tolist())

print("\nTarget Distribution:")
print(y.value_counts())

print("\nProcessed dataset saved successfully!")
