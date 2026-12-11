# ⚙️ Intelligent Predictive Maintenance System

### Machine Learning-Based Machine Failure Prediction and Health Monitoring

An intelligent machine maintenance system that uses Machine Learning to predict equipment failure risk, identify unusual sensor patterns, and provide maintenance recommendations based on machine sensor readings.

## 🚀 Project Overview

Unexpected machine failures can cause production delays, equipment damage, and increased maintenance costs.

This project uses the AI4I 2020 Predictive Maintenance Dataset to develop machine learning models that estimate machine failure probability using sensor measurements.

It also includes an interactive Streamlit dashboard for machine health monitoring, prediction history, anomaly detection, and PDF maintenance reports.

## ✨ Key Features

- Machine failure prediction using XGBoost.
- Comparison of Logistic Regression, Random Forest, and XGBoost.
- Sensor-based machine health risk assessment.
- Anomaly detection using Isolation Forest.
- Model explainability using SHAP.
- Interactive Streamlit dashboard.
- Machine prediction history and CSV export.
- Downloadable PDF maintenance reports.
- Rule-based maintenance recommendations.

## 🧠 Machine Learning Models

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 82.00% | 12.02% | 87.34% | 21.13% |
| Random Forest | 96.23% | 40.65% | 79.75% | 53.85% |
| XGBoost | **96.26%** | **41.25%** | **83.54%** | **55.23%** |

XGBoost achieved the best F1 score among the evaluated models.

**Additional evaluation:**
- ROC-AUC: 97.70%
- PR-AUC: 73.36%

Because machine failures are relatively rare, precision, recall, F1 score, and PR-AUC are considered alongside accuracy.

## 📊 Dashboard Features

- Failure probability and risk classification.
- Machine sensor measurement visualization.
- Anomaly detection status.
- Maintenance recommendations.
- Prediction history with trend visualization.
- CSV export of prediction history.
- PDF report generation.

## 🛠️ Technologies Used

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Machine Learning:** Scikit-learn, XGBoost, Imbalanced-learn
- **Model Explainability:** SHAP
- **Dashboard:** Streamlit
- **PDF Reports:** ReportLab
- **Model Persistence:** Joblib
- **Development:** VS Code, Git, GitHub

## 📁 Project Structure

```text
predictive-maintenance/
│
├── dataset/
│   ├── ai4i2020.csv
│   ├── ai4i2020_cleaned.csv
│   └── processed/
│
├── notebooks/
├── src/
├── dashboard/
│   └── app.py
├── models/
├── reports/
│   └── figures/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd predictive-maintenance
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser.

## 📈 Dataset

This project uses the **AI4I 2020 Predictive Maintenance Dataset**.

The dataset contains machine sensor readings, including:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine failure labels

Dataset source: UCI Machine Learning Repository – AI4I 2020 Predictive Maintenance Dataset.

## ⚠️ Important Notes

- The dataset is synthetic and does not represent live industrial sensor streams.
- Predictions are based on manually entered sensor readings.
- Anomaly detection identifies unusual sensor patterns, which do not necessarily indicate machine failure.
- Maintenance recommendations use demonstration rules and should not replace professional industrial inspection.
- The model estimates failure probability; it does not predict exact remaining useful life.

## Future Improvements