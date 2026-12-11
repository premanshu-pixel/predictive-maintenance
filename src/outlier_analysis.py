
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
data = pd.read_csv("dataset/ai4i2020.csv")

# Numerical sensor columns
columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

print("\n========== OUTLIER ANALYSIS ==========")

# IQR method
for col in columns:
    Q1 = data[col].quantile(0.25)
    Q3 = data[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = data[
        (data[col] < lower_limit) |
        (data[col] > upper_limit)
    ]

    print(f"\nColumn: {col}")
    print(f"Lower Limit: {lower_limit:.2f}")
    print(f"Upper Limit: {upper_limit:.2f}")
    print(f"Outliers Found: {len(outliers)}")

# Create boxplots
os.makedirs("reports/figures", exist_ok=True)

plt.figure(figsize=(12, 7))
sns.boxplot(data=data[columns])
plt.xticks(rotation=25, ha="right")
plt.title("Outlier Detection in Machine Sensor Data")
plt.tight_layout()

plt.savefig("reports/figures/outlier_boxplots.png")
plt.show()

print("\nOUTLIER ANALYSIS COMPLETED!")
