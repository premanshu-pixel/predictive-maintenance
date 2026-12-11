
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    classification_report
)

# Load model and test data
model = joblib.load("models/xgboost.pkl")

X_test = pd.read_csv("dataset/processed/X_test.csv")
y_test = pd.read_csv("dataset/processed/y_test.csv").squeeze()

# Match feature names used during XGBoost training
X_test.columns = (
    X_test.columns
    .str.replace("[", "(", regex=False)
    .str.replace("]", ")", regex=False)
    .str.replace("<", "_", regex=False)
)

# Predict failure probabilities
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)

# Calculate evaluation metrics
roc_auc = roc_auc_score(y_test, y_prob)
pr_auc = average_precision_score(y_test, y_prob)

print("\n========== ADVANCED EVALUATION ==========")
print(f"ROC-AUC Score: {roc_auc:.4f}")
print(f"PR-AUC Score: {pr_auc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Precision-Recall curve
precision, recall, thresholds = precision_recall_curve(
    y_test, y_prob
)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("XGBoost Precision-Recall Curve")
plt.grid(alpha=0.3)
plt.tight_layout()

os.makedirs("reports/figures", exist_ok=True)
plt.savefig(
    "reports/figures/precision_recall_curve.png",
    dpi=300
)
plt.show()

print("\nPrecision-Recall curve saved successfully!")
