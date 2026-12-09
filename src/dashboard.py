import os
import time
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

TELEMETRY_URL = os.getenv("TELEMETRY_URL", "http://localhost:8000/telemetry")

st.set_page_config(page_title="Predictive Maintenance Dashboard", layout="wide")
st.title("Industrial Equipment Predictive Maintenance & Real-Time Alerts")

view = st.empty()

while True:
    try:
        res = requests.get(TELEMETRY_URL, timeout=2).json()
        readings = res.get("readings", [])
        alerts = res.get("alerts", [])
        threshold = res.get("threshold", 0.7)

        with view.container():
            if not readings:
                st.info("Awaiting incoming sensor stream...")
            else:
                df = pd.DataFrame(readings)
                latest = df.iloc[-1]

                # Live KPI Banner
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Active Asset", latest["equipment_id"])
                k2.metric(
                    "24h Failure Risk",
                    f"{latest['failure_probability']*100:.1f}%",
                    delta="ALERT" if latest["alert_triggered"] else "Healthy",
                    delta_color="inverse",
                )
                k3.metric("Temp (°C)", f"{latest['temperature_c']}")
                k4.metric("Vibration (mm/s)", f"{latest['vibration_mms']}")
                k5.metric("Pressure (bar)", f"{latest['pressure_bar']}")

                # Trend Charts
                c1, c2 = st.columns(2)
                with c1:
                    fig_risk = px.line(
                        df,
                        x="timestamp",
                        y="failure_probability",
                        color="equipment_id",
                        title="Predicted Failure Probability (24h Window)",
                    )
                    fig_risk.add_hline(
                        y=threshold,
                        line_dash="dash",
                        line_color="red",
                        annotation_text=f"Threshold ({threshold})",
                    )
                    st.plotly_chart(fig_risk, use_container_width=True)

                with c2:
                    fig_sensor = px.line(
                        df,
                        x="timestamp",
                        y="vibration_mms",
                        color="equipment_id",
                        title="Live Vibration Sensor Stream (mm/s)",
                    )
                    st.plotly_chart(fig_sensor, use_container_width=True)

                # Live Alert Log
                st.subheader("Triggered Failure Alerts (Probability >= 0.70)")
                if alerts:
                    st.dataframe(pd.DataFrame(alerts), use_container_width=True)
                else:
                    st.success("All monitored equipment operating within safe thresholds.")

    except Exception as e:
        st.warning(f"Connecting to inference service... ({e})")

    time.sleep(2)
