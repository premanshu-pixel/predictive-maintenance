
import pandas as pd
import joblib
import os

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load datasets
X_train = pd.read_csv("dataset/processed/X_train.csv")
X_test = pd.read_csv("dataset/processed/X_test.csv")

y_train = pd.read_csv(
    "dataset/processed/y_train.csv"
).squeeze()

y_test = pd.read_csv(
    "dataset/processed/y_test.csv"
).squeeze()

# Clean feature names for XGBoost
X_train.columns = (
    X_train.columns
    .str.replace("[", "(", regex=False)
    .str.replace("]", ")", regex=False)
    .str.replace("<", "_", regex=False)
)

X_test.columns = X_train.columns

# Create XGBoost model
model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

# Train model
print("Training XGBoost Model...")

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\n========== XGBOOST RESULTS ==========")

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))

print("Precision:", round(
    precision_score(y_test, y_pred, zero_division=0), 4
))

print("Recall:", round(
    recall_score(y_test, y_pred, zero_division=0), 4
))

print("F1 Score:", round(
    f1_score(y_test, y_pred, zero_division=0), 4
))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/xgboost.pkl")

print("\nXGBoost model saved successfully!")
