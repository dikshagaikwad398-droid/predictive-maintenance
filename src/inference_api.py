import json
import os
from collections import deque
from datetime import datetime, timezone
from typing import Optional

import joblib
import pandas as pd
import requests
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Predictive Maintenance Inference API")

ALERT_THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "0.7"))
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "")

model = joblib.load("models/failure_model.joblib")
with open("models/baseline_stats.json", "r") as f:
    BASELINE_STATS = json.load(f)

telemetry_buffer = deque(maxlen=250)
alert_history = deque(maxlen=50)


class SensorPayload(BaseModel):
    equipment_id: str
    timestamp: Optional[str] = None
    temperature_c: Optional[float] = None
    vibration_mms: Optional[float] = None
    pressure_bar: Optional[float] = None
    rpm: Optional[float] = None
    current_amp: Optional[float] = None


def detect_drift(record: dict) -> list[str]:
    """Flags sensors deviating more than 3.5 standard deviations from training baseline."""
    drifted = []
    for sensor, stats in BASELINE_STATS.items():
        val = record.get(sensor)
        if val is not None and stats["std"] > 0:
            z_score = abs(val - stats["mean"]) / stats["std"]
            if z_score > 3.5:
                drifted.append(f"{sensor} (z={z_score:.1f})")
    return drifted


def send_alert(record: dict):
    """Triggers an alert log and optional external webhook (Slack/Teams/Discord)."""
    alert_event = {
        "timestamp": record["timestamp"],
        "equipment_id": record["equipment_id"],
        "failure_probability": record["failure_probability"],
        "drift_warnings": ", ".join(record["drift_warnings"]) or "None",
        "status": "CRITICAL - ACTION REQUIRED",
    }
    alert_history.appendleft(alert_event)
    print(
        f"[ALERT] {record['equipment_id']} | Failure Risk: {record['failure_probability']*100:.1f}%"
    )

    if WEBHOOK_URL:
        payload = {
            "text": (
                f"CRITICAL ALERT: `{record['equipment_id']}` predicted failure probability "
                f"is *{record['failure_probability']*100:.1f}%* (Threshold: {ALERT_THRESHOLD*100:.0f}%)."
            )
        }
        try:
            requests.post(WEBHOOK_URL, json=payload, timeout=3)
        except requests.RequestException as err:
            print(f"Webhook delivery error: {err}")


@app.post("/ingest")
def ingest_sensor_data(payload: SensorPayload):
    ts = payload.timestamp or datetime.now(timezone.utc).strftime("%H:%M:%S")
    input_df = pd.DataFrame([{
        "temperature_c": payload.temperature_c,
        "vibration_mms": payload.vibration_mms,
        "pressure_bar": payload.pressure_bar,
        "rpm": payload.rpm,
        "current_amp": payload.current_amp,
    }])

    prob = float(model.predict_proba(input_df)[0][1])
    is_alert = prob >= ALERT_THRESHOLD

    record = {
        "equipment_id": payload.equipment_id,
        "timestamp": ts,
        "temperature_c": payload.temperature_c,
        "vibration_mms": payload.vibration_mms,
        "pressure_bar": payload.pressure_bar,
        "rpm": payload.rpm,
        "current_amp": payload.current_amp,
        "failure_probability": round(prob, 4),
        "alert_triggered": is_alert,
    }
    record["drift_warnings"] = detect_drift(record)
    telemetry_buffer.append(record)

    if is_alert:
        send_alert(record)

    return record


@app.get("/telemetry")
def fetch_telemetry():
    return {
        "readings": list(telemetry_buffer),
        "alerts": list(alert_history),
        "threshold": ALERT_THRESHOLD,
    }
