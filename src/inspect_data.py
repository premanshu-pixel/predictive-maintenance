
import pandas as pd
import os

# Dataset path
file_path = "dataset/ai4i2020.csv"

# Check dataset
if not os.path.exists(file_path):
    print("Dataset not found! Check the dataset folder.")
    exit()

# Load dataset
data = pd.read_csv(file_path)

print("\n========== DATASET OVERVIEW ==========")

# Dataset shape
print("\nDataset Shape:")
print(data.shape)

# First five records
print("\nFirst Five Records:")
print(data.head())

# Column names
print("\nColumn Names:")
print(data.columns.tolist())

# Data types
print("\nData Types:")
print(data.dtypes)

# Missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Duplicate records
print("\nDuplicate Records:")
print(data.duplicated().sum())

# Statistical summary
print("\nStatistical Summary:")
print(data.describe())

# Target distribution
print("\nMachine Failure Distribution:")
print(data["Machine failure"].value_counts())

print("\n========== INSPECTION COMPLETED ==========")
