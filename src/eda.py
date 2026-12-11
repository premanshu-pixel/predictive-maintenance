
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
data = pd.read_csv("dataset/ai4i2020.csv")

# Create folder for charts
os.makedirs("reports/figures", exist_ok=True)

sns.set_theme(style="whitegrid")

# Sensor columns
sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# =====================================
# 1. MACHINE FAILURE DISTRIBUTION
# =====================================

plt.figure(figsize=(7, 5))

sns.countplot(
    data=data,
    x="Machine failure"
)

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig("reports/figures/failure_distribution.png")
plt.show()


# =====================================
# 2. SENSOR DATA DISTRIBUTION
# =====================================

data[sensor_columns].hist(
    figsize=(14, 10),
    bins=30
)

plt.suptitle("Distribution of Machine Sensor Readings")

plt.tight_layout()
plt.savefig("reports/figures/sensor_distributions.png")
plt.show()


# =====================================
# 3. CORRELATION HEATMAP
# =====================================

correlation_columns = sensor_columns + ["Machine failure"]

correlation = data[correlation_columns].corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Sensor and Machine Failure Correlation")

plt.tight_layout()
plt.savefig("reports/figures/correlation_heatmap.png")
plt.show()


# =====================================
# 4. SENSOR COMPARISON
# =====================================

for column in sensor_columns:

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=data,
        x="Machine failure",
        y=column,
        hue="Machine failure",
        legend=False
    )

    plt.title(f"{column} vs Machine Failure")
    plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
    plt.ylabel(column)

    plt.tight_layout()

    filename = column.replace(" ", "_").replace("[", "").replace("]", "")
    plt.savefig(f"reports/figures/{filename}_boxplot.png")

    plt.show()


# =====================================
# 5. FAILURE RATE BY MACHINE TYPE
# =====================================

failure_by_type = (
    data.groupby("Type")["Machine failure"]
    .mean() * 100
)

plt.figure(figsize=(7, 5))

sns.barplot(
    x=failure_by_type.index,
    y=failure_by_type.values
)

plt.title("Machine Failure Rate by Product Type")
plt.xlabel("Machine Type")
plt.ylabel("Failure Rate (%)")

plt.tight_layout()
plt.savefig("reports/figures/failure_by_type.png")
plt.show()


# =====================================
# 6. FAILURE MODE ANALYSIS
# =====================================

failure_modes = ["TWF", "HDF", "PWF", "OSF", "RNF"]

mode_counts = data[failure_modes].sum().sort_values(ascending=False)

plt.figure(figsize=(8, 5))

sns.barplot(
    x=mode_counts.index,
    y=mode_counts.values
)

plt.title("Machine Failure Mode Distribution")
plt.xlabel("Failure Mode")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig("reports/figures/failure_modes.png")
plt.show()


# =====================================
# 7. FAILURE RATE SUMMARY
# =====================================

print("\n========== EDA SUMMARY ==========")

print("\nFailure Rate by Machine Type:")
print(failure_by_type.round(2))

print("\nFailure Mode Counts:")
print(mode_counts)

print("\nSensor Correlation with Machine Failure:")
print(
    correlation["Machine failure"]
    .drop("Machine failure")
    .sort_values(ascending=False)
    .round(3)
)

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Charts saved inside reports/figures/")
