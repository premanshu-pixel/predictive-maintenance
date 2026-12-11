
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

# Load processed dataset
data = pd.read_csv(
    "dataset/processed/machine_failure_data.csv"
)

# Select sensor features only
X = data.drop(columns=["Machine failure"])

# Actual labels are used only for evaluation
y = data["Machine failure"]

# Train Isolation Forest
model = IsolationForest(
    n_estimators=200,
    contamination=0.04,
    random_state=42,
    n_jobs=-1
)

model.fit(X)

# Predict anomalies
# Isolation Forest: -1 = anomaly, 1 = normal
predictions = model.predict(X)

# Convert predictions to:
# 1 = anomaly, 0 = normal
anomaly_predictions = np.where(
    predictions == -1, 1, 0
)

# Evaluate anomaly detection
print("\n========== ISOLATION FOREST RESULTS ==========")

print("\nConfusion Matrix:")
print(confusion_matrix(y, anomaly_predictions))

print("\nClassification Report:")
print(
    classification_report(
        y,
        anomaly_predictions,
        target_names=["Normal", "Failure"]
    )
)

print("\nAnomalies Detected:", anomaly_predictions.sum())

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/isolation_forest.pkl"
)

print("\nIsolation Forest model saved successfully!")
