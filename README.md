# ⚙️ Intelligent Predictive Maintenance System

### Machine Learning-Based Machine Failure Prediction and Health Monitoring

An intelligent machine maintenance application that uses Machine Learning to predict equipment failure risk, detect unusual sensor patterns, monitor machine health, and generate maintenance recommendations.

---

## 🎓 Internship Details

- **Organization:** CODTECH IT Solutions
- **Intern ID:** CIS662
- **Project:** Intelligent Predictive Maintenance System

---

## 🚀 Project Overview

Unexpected machine failures can cause production delays, equipment damage, and increased maintenance costs.

This project uses the **AI4I 2020 Predictive Maintenance Dataset** to develop machine learning models that predict machine failure using sensor measurements.

The system includes an interactive Streamlit dashboard that allows users to monitor machine health, estimate failure probability, identify unusual sensor patterns, view prediction history, and generate PDF maintenance reports.

## ✨ Key Features

- Machine failure prediction using XGBoost.
- Comparison of Logistic Regression, Random Forest, and XGBoost.
- Sensor-based machine health risk assessment.
- Anomaly detection using Isolation Forest.
- Model explainability using SHAP.
- Interactive Streamlit dashboard.
- Machine prediction history using SQLite.
- CSV export of prediction records.
- Downloadable PDF maintenance reports.
- Rule-based maintenance recommendations.
- Machine health status visualization.
- Failure probability analysis.

## 🧠 Machine Learning Models

Three machine learning algorithms were evaluated.

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 82.00% | 12.02% | 87.34% | 21.13% |
| Random Forest | 96.23% | 40.65% | 79.75% | 53.85% |
| XGBoost | **96.26%** | **41.25%** | **83.54%** | **55.23%** |

### Additional Evaluation Metrics

- ROC-AUC: 97.70%
- PR-AUC: 73.36%

**Best Performing Model: XGBoost**

XGBoost achieved the highest accuracy and F1 score among the evaluated models.

## 📊 Dataset Information

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

The dataset contains machine operating measurements and failure-related information.

### Important Features

- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear
- Machine Failure

The sensor measurements are used as input features for predicting machine failure.

## 🏗️ Project Workflow

1. Dataset collection and loading.
2. Data preprocessing and cleaning.
3. Exploratory Data Analysis.
4. Feature selection and preparation.
5. Training Logistic Regression.
6. Training Random Forest.
7. Training XGBoost.
8. Model evaluation and comparison.
9. Anomaly detection using Isolation Forest.
10. Model explainability using SHAP.
11. Streamlit dashboard development.
12
