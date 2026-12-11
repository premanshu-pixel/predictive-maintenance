
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# Load processed dataset
data = pd.read_csv(
    "dataset/processed/machine_failure_data.csv"
)

# Separate features and target
X = data.drop(columns=["Machine failure"])
y = data["Machine failure"]

# Stratified train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("Before SMOTE:")
print("Training distribution:")
print(y_train.value_counts())

print("\nTesting distribution:")
print(y_test.value_counts())

# Apply SMOTE only to training data
smote = SMOTE(random_state=42)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train,
    y_train
)

print("\nAfter SMOTE:")
print(y_train_balanced.value_counts())

# Save datasets
X_train_balanced.to_csv(
    "dataset/processed/X_train.csv", index=False
)

X_test.to_csv(
    "dataset/processed/X_test.csv", index=False
)

y_train_balanced.to_csv(
    "dataset/processed/y_train.csv", index=False
)

y_test.to_csv(
    "dataset/processed/y_test.csv", index=False
)

print("\nData preprocessing completed successfully!")
