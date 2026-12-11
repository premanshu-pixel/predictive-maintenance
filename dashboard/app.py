
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

from datetime import datetime
from io import BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Intelligent Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. PROFESSIONAL CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background-color: #111c30;
    border-right: 1px solid #263750;
}

h1, h2, h3 {
    color: #f1f5f9 !important;
}

p, label {
    color: #cbd5e1;
}

.metric-card {
    background: linear-gradient(135deg, #17243a, #1e3352);
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #304766;
    min-height: 125px;
}

.metric-title {
    color: #94a3b8;
    font-size: 14px;
    margin-bottom: 10px;
}

.metric-value {
    color: #f8fafc;
    font-size: 27px;
    font-weight: bold;
}

.section-card {
    background-color: #111c30;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #263750;
    margin-bottom: 15px;
}

div[data-testid="stMetric"] {
    background-color: #17243a;
    border: 1px solid #304766;
    padding: 15px;
    border-radius: 12px;
}

div.stButton > button {
    border-radius: 9px;
    font-weight: 600;
}

hr {
    border-color: #263750;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_models():

    xgb = joblib.load("models/xgboost.pkl")
    anomaly = joblib.load("models/isolation_forest.pkl")

    return xgb, anomaly


xgb_model, anomaly_model = load_models()


# ==========================================
# 4. SESSION STATE
# ==========================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


# ==========================================
# 5. PDF REPORT GENERATOR
# ==========================================

def generate_pdf_report(result):

    buffer = BytesIO()

    pdf = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    content = []

    # Report title
    content.append(
        Paragraph(
            "INTELLIGENT PREDICTIVE MAINTENANCE",
            styles["Title"]
        )
    )

    content.append(Spacer(1, 10))

    content.append(
        Paragraph(
            "Machine Health Analysis Report",
            styles["Heading2"]
        )
    )

    content.append(Spacer(1, 10))

    content.append(
        Paragraph(
            f"Report Generated: {result['Date & Time']}",
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 20))

    # Machine information
    content.append(
        Paragraph(
            "1. Machine Information",
            styles["Heading2"]
        )
    )

    machine_data = [
        ["Parameter", "Value"],
        ["Machine Type", result["Machine Type"]],
        ["Air Temperature", f"{result['Air Temperature (K)']} K"],
        ["Process Temperature", f"{result['Process Temperature (K)']} K"],
        ["Rotational Speed", f"{result['Rotational Speed (rpm)']} rpm"],
        ["Torque", f"{result['Torque (Nm)']} Nm"],
        ["Tool Wear", f"{result['Tool Wear (min)']} min"]
    ]

    machine_table = Table(
        machine_data,
        colWidths=[250, 220]
    )

    machine_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8),
        ])
    )

    content.append(machine_table)

    content.append(Spacer(1, 20))

    # Prediction results
    content.append(
        Paragraph(
            "2. AI Prediction Results",
            styles["Heading2"]
        )
    )

    prediction_data = [
        ["Metric", "Result"],
        [
            "Failure Probability",
            f"{result['Failure Probability (%)']:.2f}%"
        ],
        ["Machine Health Risk", result["Risk Level"]],
        ["Anomaly Status", result["Anomaly Status"]],
        ["Anomaly Score", str(result["Anomaly Score"])]
    ]

    prediction_table = Table(
        prediction_data,
        colWidths=[250, 220]
    )

    prediction_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8),
        ])
    )

    content.append(prediction_table)

    content.append(Spacer(1, 20))

    # Recommendations
    content.append(
        Paragraph(
            "3. Maintenance Recommendations",
            styles["Heading2"]
        )
    )

    for recommendation in result["Recommendations"]:

        content.append(
            Paragraph(
                f"- {recommendation}",
                styles["Normal"]
            )
        )

        content.append(Spacer(1, 6))

    content.append(Spacer(1, 20))

    # Disclaimer
    content.append(
        Paragraph(
            "<b>Disclaimer:</b> This report contains machine "
            "learning-based failure risk estimates. These results "
            "are intended for decision support and should be "
            "verified by qualified maintenance personnel.",
            styles["Normal"]
        )
    )

    pdf.build(content)

    buffer.seek(0)

    return buffer


# ==========================================
# 6. HEADER
# ==========================================

st.markdown(
    """
    <h1>⚙️ Intelligent Predictive Maintenance</h1>

    <p style="color:#94a3b8;font-size:17px;">
    AI-powered Machine Failure Prediction and Health Monitoring
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 7. SIDEBAR INPUTS
# ==========================================

st.sidebar.markdown("## ⚙️ Machine Configuration")

st.sidebar.caption(
    "Enter machine sensor measurements"
)

machine_type = st.sidebar.selectbox(
    "Machine Type",
    ["H", "L", "M"]
)

air_temp = st.sidebar.number_input(
    "Air Temperature (K)",
    295.0, 305.0, 300.0
)

process_temp = st.sidebar.number_input(
    "Process Temperature (K)",
    305.0, 315.0, 310.0
)

rotational_speed = st.sidebar.number_input(
    "Rotational Speed (rpm)",
    1000, 2500, 1500
)

torque = st.sidebar.number_input(
    "Torque (Nm)",
    3.0, 70.0, 40.0
)

tool_wear = st.sidebar.number_input(
    "Tool Wear (min)",
    0, 250, 100
)

st.sidebar.divider()

predict_button = st.sidebar.button(
    "🔍 Analyze Machine",
    type="primary",
    use_container_width=True
)

st.sidebar.caption(
    "Models: XGBoost + Isolation Forest"
)

st.sidebar.caption(
    "Dataset: AI4I 2020 Predictive Maintenance"
)


# ==========================================
# 8. MACHINE ANALYSIS
# ==========================================

if predict_button:

    type_mapping = {
        "H": 0,
        "L": 1,
        "M": 2
    }

    # XGBoost input
    xgb_input = pd.DataFrame([{
        "Type": type_mapping[machine_type],
        "Air temperature (K)": air_temp,
        "Process temperature (K)": process_temp,
        "Rotational speed (rpm)": rotational_speed,
        "Torque (Nm)": torque,
        "Tool wear (min)": tool_wear
    }])

    # Isolation Forest input
    anomaly_input = pd.DataFrame([{
        "Type": type_mapping[machine_type],
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    # Failure prediction
    failure_probability = float(
        xgb_model.predict_proba(xgb_input)[0][1]
    )

    # Anomaly prediction
    anomaly_prediction = anomaly_model.predict(
        anomaly_input
    )[0]

    anomaly_score = float(
        -anomaly_model.decision_function(
            anomaly_input
        )[0]
    )

    is_anomaly = anomaly_prediction == -1

    # Risk classification
    if failure_probability >= 0.70:
        risk = "HIGH"

    elif failure_probability >= 0.30:
        risk = "MEDIUM"

    else:
        risk = "LOW"

    # ======================================
    # MAINTENANCE RECOMMENDATIONS
    # ======================================

    recommendations = []

    if risk == "HIGH":

        recommendations.append(
            "Arrange an immediate machine inspection."
        )

    elif risk == "MEDIUM":

        recommendations.append(
            "Schedule preventive maintenance."
        )

    else:

        recommendations.append(
            "Continue routine preventive maintenance."
        )

    if is_anomaly:

        recommendations.append(
            "Investigate unusual sensor patterns."
        )

    if torque > 50:

        recommendations.append(
            "Inspect torque and mechanical load."
        )

    if air_temp > 303:

        recommendations.append(
            "Inspect air temperature and cooling."
        )

    if process_temp > 313:

        recommendations.append(
            "Check process temperature and cooling."
        )

    if rotational_speed > 2000:

        recommendations.append(
            "Inspect operating speed and vibration."
        )

    if tool_wear > 200:

        recommendations.append(
            "Inspect tool condition and consider replacement."
        )

    # ======================================
    # SAVE LATEST RESULT
    # ======================================

    result = {

        "Date & Time": datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        ),

        "Machine Type": machine_type,

        "Air Temperature (K)": air_temp,

        "Process Temperature (K)": process_temp,

        "Rotational Speed (rpm)": rotational_speed,

        "Torque (Nm)": torque,

        "Tool Wear (min)": tool_wear,

        "Failure Probability (%)": round(
            failure_probability * 100, 2
        ),

        "Risk Level": risk,

        "Anomaly Status": (
            "Unusual" if is_anomaly else "Normal"
        ),

        "Anomaly Score": round(
            anomaly_score, 4
        ),

        "Recommendations": recommendations
    }

    st.session_state.latest_result = result

    # Save prediction history
    history_record = {
        key: value
        for key, value in result.items()
        if key != "Recommendations"
    }

    st.session_state.prediction_history.append(
        history_record
    )


# ==========================================
# 9. DISPLAY MACHINE HEALTH
# ==========================================

result = st.session_state.latest_result

if result:

    probability = result["Failure Probability (%)"]

    risk = result["Risk Level"]

    st.markdown("## 📊 Machine Health Overview")

    col1, col2, col3 = st.columns(3)

    risk_color = {
        "LOW": "#4ade80",
        "MEDIUM": "#facc15",
        "HIGH": "#f87171"
    }[risk]

    anomaly_color = (
        "#f87171"
        if result["Anomaly Status"] == "Unusual"
        else "#4ade80"
    )

    with col1:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">
                    Failure Probability
                </div>

                <div class="metric-value">
                    {probability:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">
                    Machine Health Risk
                </div>

                <div class="metric-value"
                     style="color:{risk_color}">
                    {risk}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">
                    Anomaly Status
                </div>

                <div class="metric-value"
                     style="color:{anomaly_color}">
                    {result['Anomaly Status']}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.caption(
        f"Last analyzed: {result['Date & Time']} | "
        f"Machine Type: {result['Machine Type']}"
    )

    st.divider()

    # ======================================
    # 10. FAILURE RISK GAUGE
    # ======================================

    st.markdown("## 🎯 Failure Risk Analysis")

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability,
            number={"suffix": "%"},
            title={
                "text": "Predicted Failure Probability"
            },
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#38bdf8"},
                "bgcolor": "#17243a",
                "steps": [
                    {
                        "range": [0, 30],
                        "color": "#166534"
                    },
                    {
                        "range": [30, 70],
                        "color": "#854d0e"
                    },
                    {
                        "range": [70, 100],
                        "color": "#991b1b"
                    }
                ]
            }
        )
    )

    gauge.update_layout(
        paper_bgcolor="#0b1120",
        font_color="#e2e8f0",
        height=300
    )

    st.plotly_chart(
        gauge,
        use_container_width=True
    )

    # ======================================
    # 11. SENSOR MONITORING
    # ======================================

    st.divider()

    st.markdown("## 🌡️ Sensor Monitoring")

    sensor_data = pd.DataFrame({

        "Sensor": [
            "Air Temperature",
            "Process Temperature",
            "Rotational Speed",
            "Torque",
            "Tool Wear"
        ],

        "Reading": [
            result["Air Temperature (K)"],
            result["Process Temperature (K)"],
            result["Rotational Speed (rpm)"],
            result["Torque (Nm)"],
            result["Tool Wear (min)"]
        ]

    })

    sensor_col1, sensor_col2 = st.columns([2, 1])

    with sensor_col1:

        sensor_fig = go.Figure(
            go.Bar(
                x=sensor_data["Sensor"],
                y=sensor_data["Reading"],
                marker_color="#38bdf8"
            )
        )

        sensor_fig.update_layout(
            title="Machine Sensor Readings",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#111c30",
            font_color="#e2e8f0",
            height=350
        )

        st.plotly_chart(
            sensor_fig,
            use_container_width=True
        )

    with sensor_col2:

        st.markdown("### Current Readings")

        for _, row in sensor_data.iterrows():

            st.metric(
                row["Sensor"],
                row["Reading"]
            )

    # ======================================
    # 12. ANOMALY DETECTION
    # ======================================

    st.divider()

    st.markdown("## 🔍 Anomaly Detection")

    if result["Anomaly Status"] == "Unusual":

        st.warning(
            "Unusual sensor pattern detected. "
            "Further machine inspection is recommended."
        )

    else:

        st.success(
            "No unusual sensor pattern detected."
        )

    st.metric(
        "Anomaly Score",
        f"{result['Anomaly Score']:.4f}"
    )

    # ======================================
    # 13. MAINTENANCE RECOMMENDATIONS
    # ======================================

    st.divider()

    st.markdown(
        "## 🔧 Intelligent Maintenance Recommendations"
    )

    for recommendation in result["Recommendations"]:

        st.info(
            "🔧 " + recommendation
        )

    # ======================================
    # 14. PDF MAINTENANCE REPORT
    # ======================================

    st.divider()

    st.markdown("## 📄 Download Maintenance Report")

    pdf_file = generate_pdf_report(result)

    st.download_button(
        label="📥 Download PDF Maintenance Report",
        data=pdf_file,
        file_name="machine_maintenance_report.pdf",
        mime="application/pdf",
        use_container_width=True
    )

    # ======================================
    # 15. MODEL PERFORMANCE
    # ======================================

    st.divider()

    st.markdown("## 🤖 XGBoost Model Performance")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Accuracy", "96.26%")
    m2.metric("Precision", "41.25%")
    m3.metric("Recall", "83.54%")
    m4.metric("F1 Score", "55.23%")

    st.caption(
        "Metrics are from the evaluated test set, "
        "not from the current individual prediction."
    )

else:

    st.markdown("## 📊 Machine Health Overview")

    st.info(
        "Enter machine sensor readings in the sidebar "
        "and click Analyze Machine to begin."
    )

    st.markdown("## 🚀 System Capabilities")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown(
            """
            <div class="section-card">
                <h3>🤖 Failure Prediction</h3>
                <p>XGBoost estimates machine failure probability.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:

        st.markdown(
            """
            <div class="section-card">
                <h3>🔍 Anomaly Detection</h3>
                <p>Isolation Forest identifies unusual sensor patterns.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:

        st.markdown(
            """
            <div class="section-card">
                <h3>🔧 Maintenance Intelligence</h3>
                <p>Rule-based recommendations support maintenance planning.</p>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# 16. PREDICTION HISTORY
# ==========================================

st.divider()

st.markdown("## 📈 Machine Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Failure Probability Trend")

    chart_df = history_df[
        ["Failure Probability (%)"]
    ].copy()

    chart_df.index = range(
        1, len(chart_df) + 1
    )

    chart_df.index.name = "Prediction Number"

    st.line_chart(chart_df)

    # CSV download
    csv_data = history_df.to_csv(index=False)

    st.download_button(
        label="📥 Download Prediction History (CSV)",
        data=csv_data,
        file_name="prediction_history.csv",
        mime="text/csv"
    )

    # Clear history
    if st.button("🗑️ Clear Prediction History"):

        st.session_state.prediction_history = []

        st.rerun()

else:

    st.info(
        "No prediction history available yet. "
        "Analyze a machine to create your first record."
    )


# ==========================================
# 17. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#64748b;">

        <p>Intelligent Predictive Maintenance System</p>

        <p>
        Machine Learning | XGBoost | Isolation Forest | Streamlit
        </p>

        <p>
        AI-powered Industrial Machine Health Monitoring
        </p>

    </div>
    """,
    unsafe_allow_html=True
)
