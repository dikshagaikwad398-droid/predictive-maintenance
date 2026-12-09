import os
import time
import numpy as np
import requests

API_URL = os.getenv("API_URL", "http://localhost:8000/ingest")
ASSETS = ["TURBINE-A1", "PUMP-B2", "COMPRESSOR-C3"]


def stream_telemetry():
    rng = np.random.default_rng()
    tick = 0
    print(f"Starting sensor stream -> {API_URL}")

    while True:
        tick += 1
        asset = ASSETS[tick % len(ASSETS)]

        # Simulate progressive wear on TURBINE-A1 every 30 cycles
        wear = max(0.0, (tick % 30 - 14) * 0.3) if asset == "TURBINE-A1" else 0.0

        data = {
            "equipment_id": asset,
            "temperature_c": round(float(rng.normal(65.0 + wear * 4.5, 2.0)), 2),
            "vibration_mms": round(float(rng.normal(2.5 + wear * 0.65, 0.25)), 2),
            "pressure_bar": round(float(rng.normal(6.0 - wear * 0.35, 0.15)), 2),
            "rpm": round(float(rng.normal(1500.0, 30.0)), 1),
            "current_amp": round(float(rng.normal(12.0 + wear * 0.8, 0.4)), 2),
        }

        # Simulate 5% missing sensor packets
        if rng.random() < 0.05:
            data["pressure_bar"] = None

        try:
            requests.post(API_URL, json=data, timeout=2)
        except requests.RequestException:
            print("Waiting for Inference API to become available...")

        time.sleep(1.0)


if __name__ == "__main__":
    stream_telemetry()
