
import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt
import os

# Load trained XGBoost model
model = joblib.load("models/xgboost.pkl")

# Load test data
X_test = pd.read_csv("dataset/processed/X_test.csv")

# Clean feature names to match XGBoost training
X_test.columns = (
    X_test.columns
    .str.replace("[", "(", regex=False)
    .str.replace("]", ")", regex=False)
    .str.replace("<", "_", regex=False)
)

# Select a sample for SHAP analysis
X_sample = X_test.sample(
    n=min(200, len(X_test)),
    random_state=42
)

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer(X_sample)

# Create output folder
os.makedirs("reports/figures", exist_ok=True)

# Feature importance summary plot
plt.figure()
shap.summary_plot(
    shap_values,
    X_sample,
    show=False
)
plt.tight_layout()
plt.savefig(
    "reports/figures/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Feature importance bar plot
plt.figure()
shap.summary_plot(
    shap_values,
    X_sample,
    plot_type="bar",
    show=False
)
plt.tight_layout()
plt.savefig(
    "reports/figures/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("SHAP analysis completed successfully!")
print("SHAP plots saved in reports/figures/")
