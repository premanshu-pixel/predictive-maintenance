
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Model performance results
data = {
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ],
    "Accuracy": [0.82, 0.9623, 0.9626],
    "Precision": [0.1202, 0.4065, 0.4125],
    "Recall": [0.8734, 0.7975, 0.8354],
    "F1 Score": [0.2113, 0.5385, 0.5523]
}

df = pd.DataFrame(data)

print("\n========== MODEL COMPARISON ==========")
print(df.to_string(index=False))

# Plot comparison
metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

x = np.arange(len(metrics))
width = 0.25

plt.figure(figsize=(12, 6))

for i, model in enumerate(df["Model"]):
    values = df.loc[i, metrics].values.astype(float)

    plt.bar(
        x + (i - 1) * width,
        values,
        width,
        label=model
    )

plt.xticks(x, metrics)
plt.ylabel("Score")
plt.title("Machine Failure Prediction - Model Comparison")
plt.ylim(0, 1.1)
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

os.makedirs("reports/figures", exist_ok=True)

plt.savefig(
    "reports/figures/model_comparison.png",
    dpi=300
)

plt.show()

print("\nComparison chart saved successfully!")
