
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score
)

# Load test data
X_test = pd.read_csv("dataset/processed/X_test.csv")
y_test = pd.read_csv("dataset/processed/y_test.csv").squeeze()

# Load Isolation Forest model
model = joblib.load("models/isolation_forest.pkl")

# Predict anomalies
predictions = model.predict(X_test)

# Convert -1 to failure/anomaly label 1
anomaly_predictions = np.where(predictions == -1, 1, 0)

# Anomaly scores: higher means more anomalous
anomaly_scores = -model.decision_function(X_test)

print("\n       ANOMALY TEST EVALUATION        ")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, anomaly_predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        anomaly_predictions,
        target_names=["Normal", "Failure"],
        zero_division=0
    )
)

print(
    "\nAnomaly Average Precision:",
    round(average_precision_score(y_test, anomaly_scores), 4)
)

import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score
)

# Load test data
X_test = pd.read_csv("dataset/processed/X_test.csv")
y_test = pd.read_csv("dataset/processed/y_test.csv").squeeze()

# Load Isolation Forest model
model = joblib.load("models/isolation_forest.pkl")

# Predict anomalies
predictions = model.predict(X_test)

# Convert -1 to failure/anomaly label 1
anomaly_predictions = np.where(predictions == -1, 1, 0)

# Anomaly scores: higher means more anomalous
anomaly_scores = -model.decision_function(X_test)

print("\n     ANOMALY TEST EVALUATION   ")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, anomaly_predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        anomaly_predictions,
        target_names=["Normal", "Failure"],
        zero_division=0
    )
)

print(
    "\nAnomaly Average Precision:",
    round(average_precision_score(y_test, anomaly_scores), 4)
)
