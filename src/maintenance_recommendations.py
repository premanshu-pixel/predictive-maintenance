
import pandas as pd
import joblib

# Load trained models
xgb_model = joblib.load("models/xgboost.pkl")
anomaly_model = joblib.load("models/isolation_forest.pkl")

type_mapping = {"H": 0, "L": 1, "M": 2}

print("\n     INTELLIGENT MAINTENANCE SYSTEM     ")

# Take sensor inputs
machine_type = input("Machine Type (H/L/M): ").upper()

if machine_type not in type_mapping:
    raise ValueError("Enter machine type H, L, or M.")

air_temp = float(input("Air Temperature (K): "))
process_temp = float(input("Process Temperature (K): "))
rotational_speed = float(input("Rotational Speed (rpm): "))
torque = float(input("Torque (Nm): "))
tool_wear = float(input("Tool Wear (min): "))

# Validate input ranges
if not (295 <= air_temp <= 305):
    raise ValueError("Air temperature must be between 295 and 305 K.")

if not (305 <= process_temp <= 315):
    raise ValueError("Process temperature must be between 305 and 315 K.")

if not (1000 <= rotational_speed <= 2500):
    raise ValueError("Rotational speed must be between 1000 and 2500 rpm.")

if not (3 <= torque <= 70):
    raise ValueError("Torque must be between 3 and 70 Nm.")

if not (0 <= tool_wear <= 250):
    raise ValueError("Tool wear must be between 0 and 250 minutes.")

# Input for XGBoost
xgb_input = pd.DataFrame([{
    "Type": type_mapping[machine_type],
    "Air temperature (K)": air_temp,
    "Process temperature (K)": process_temp,
    "Rotational speed (rpm)": rotational_speed,
    "Torque (Nm)": torque,
    "Tool wear (min)": tool_wear
}])

# Input for Isolation Forest
anomaly_input = pd.DataFrame([{
    "Type": type_mapping[machine_type],
    "Air temperature [K]": air_temp,
    "Process temperature [K]": process_temp,
    "Rotational speed [rpm]": rotational_speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear
}])

# Predict failure probability
failure_probability = xgb_model.predict_proba(xgb_input)[0][1]

# Detect unusual sensor pattern
anomaly_prediction = anomaly_model.predict(anomaly_input)[0]
anomaly_score = -anomaly_model.decision_function(anomaly_input)[0]

is_anomaly = anomaly_prediction == -1

# Display results
print("\n========== PREDICTION RESULTS ==========")
print(f"Failure Probability: {failure_probability * 100:.2f}%")
print(f"Anomaly Score: {anomaly_score:.4f}")

print("Anomaly Status:",
      "UNUSUAL SENSOR PATTERN" if is_anomaly else "NORMAL SENSOR PATTERN")

# Risk assessment
print("\n         MACHINE HEALTH STATUS ")

if failure_probability >= 0.70:
    print("HIGH FAILURE RISK")
elif failure_probability >= 0.30:
    print("MEDIUM FAILURE RISK")
else:
    print("LOW FAILURE RISK")

# Maintenance recommendations
recommendations = []

if failure_probability >= 0.70:
    recommendations.append("Arrange an immediate machine inspection.")
elif failure_probability >= 0.30:
    recommendations.append("Schedule preventive maintenance.")
else:
    recommendations.append("Continue routine preventive maintenance.")

if is_anomaly:
    recommendations.append("Investigate unusual sensor patterns.")

if torque > 50:
    recommendations.append("Inspect torque and mechanical load.")

if air_temp > 303:
    recommendations.append("Inspect air temperature and cooling.")

if process_temp > 313:
    recommendations.append("Check process temperature and cooling.")

if rotational_speed > 2000:
    recommendations.append("Inspect operating speed and vibration.")

if tool_wear > 200:
    recommendations.append("Inspect tool condition and consider replacement.")

print("\n       MAINTENANCE RECOMMENDATIONS ")

for i, recommendation in enumerate(recommendations, 1):
    print(f"{i}. {recommendation}")

print("\n        ANALYSIS COMPLETED")
