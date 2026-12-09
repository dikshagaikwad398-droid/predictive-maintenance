# predictive-maintenance
End-to-end containerized Predictive Maintenance system using Python, FastAPI, XGBoost, Streamlit, and Docker. Ingests live 5-sensor industrial telemetry streams, handles missing data and sensor drift, predicts 24-hour equipment failure risk, triggers real-time alerts above 0.70 probability, and visualizes health metrics on a live dashboard.
# Industrial Predictive Maintenance Dashboard with Real-Time Alerts

## 1. Project Objective
This project implements an **end-to-end, containerized predictive maintenance solution** for industrial equipment (`TURBINE-A1`, `PUMP-B2`, `COMPRESSOR-C3`). The system ingests real-time streaming sensor telemetry across 5 metrics, applies an XGBoost binary classifier to predict equipment failure within a **24-hour window**, handles missing sensor data and statistical sensor drift, triggers real-time webhook alerts when failure probability exceeds `0.70`, and visualizes asset health on an interactive live dashboard.

---

## 2. System Architecture

```text
┌─────────────────────┐      JSON Stream (HTTP)      ┌──────────────────────────────────┐
│  Sensor Simulator   │ ───────────────────────────> │    FastAPI Inference Engine      │
│  (5 Live Metrics +  │                              │  • Median Imputation & Scaling   │
│   Simulated Wear)   │                              │  • XGBoost 24h Failure Model     │
└─────────────────────┘                              │  • Z-Score Sensor Drift Check    │
                                                     │  • Webhook Alerting (P >= 0.70)  │
                                                     └────────────────┬─────────────────┘
                                                                      │
                                                    ┌─────────────────┴─────────────────┐
                                                    ▼                                   ▼
                                     ┌─────────────────────────────┐     ┌─────────────────────────────┐
                                     │   Webhook Alert Dispatch    │     │  Live Streamlit Dashboard   │
                                     │  (Slack / Teams / Discord)  │     │  (KPIs, Trends & Alert Log) │
                                     └─────────────────────────────┘     └─────────────────────────────┘
```

---

## 3. Project Folder Structure

```text
predictive-maintenance/
├── data/                   # Stores generated historical training data
├── models/                 # Stores trained ML pipeline (.joblib) & baseline drift stats
├── src/
│   ├── __init__.py         # Package initializer
│   ├── train_model.py      # Data generation, preprocessing & XGBoost training
│   ├── inference_api.py    # FastAPI real-time scoring, drift check & webhook alerts
│   ├── sensor_simulator.py # Live streaming sensor data generator (5 metrics)
│   └── dashboard.py        # Streamlit interactive real-time web dashboard
├── requirements.txt        # Pinned Python dependencies
├── Dockerfile              # Container image build & automated model training
├── docker-compose.yml      # Multi-service orchestration (API, Simulator, Dashboard)
├── RUNBOOK.md              # Operational deployment & troubleshooting runbook
└── README.md               # Complete project documentation & execution guide
```

---

## 4. Key Features & Implementation Details

- **Streaming Sensor Ingestion (`src/sensor_simulator.py`):** Streams live telemetry every second across **5 distinct sensor metrics** (`temperature_c`, `vibration_mms`, `pressure_bar`, `rpm`, `current_amp`), simulating random packet drops (missing values) and progressive mechanical degradation on `TURBINE-A1`.
- **Machine Learning Pipeline (`src/train_model.py`):** Uses a `scikit-learn` `Pipeline` combining `SimpleImputer(strategy="median")` for missing values, `StandardScaler()`, and a class-balanced `XGBClassifier` to predict `failure_within_24h`. Saves baseline feature statistics (`models/baseline_stats.json`) for drift monitoring.
- **Real-Time Inference, Drift Detection & Alerting (`src/inference_api.py`):** FastAPI service exposing `/ingest` and `/telemetry` endpoints. Scores incoming events in real time, flags statistical sensor drift (`Z-score > 3.5`), and fires critical alerts (console logs, live dashboard alert table, and optional Slack/Teams/Discord webhooks) whenever predicted failure probability reaches **`>= 0.70`**.
- **Interactive Live Dashboard (`src/dashboard.py`):** Built with Streamlit and Plotly to display real-time KPI cards, 24-hour failure probability curves with a `0.70` red threshold line, live vibration telemetry charts, and a real-time triggered-alert log.

---

## 5. How to Run (Terminal Execution Guide)

Run all commands inside the **VS Code PowerShell Terminal** from the `predictive-maintenance/` root directory with **Docker Desktop** running:

### Step 1: Build and Start All Containers
```powershell
docker compose up --build -d
```
*(Automatically installs dependencies, trains the XGBoost model, and starts `inference-api`, `sensor-simulator`, and `dashboard`).*

### Step 2: Verify Running Services
```powershell
docker compose ps
```

### Step 3: Open Live Web Interfaces
- **Real-Time Predictive Maintenance Dashboard:** `http://localhost:8501`
- **Inference API & Swagger Documentation:** `http://localhost:8000/docs`

### Step 4: Monitor Real-Time Alert Logs (Optional)
```powershell
docker compose logs -f inference-api
```

### Step 5: Stop and Clean Up Containers
```powershell
docker compose down
```
### Step 6: Output
 <img width="950" height="494" alt="image" src="https://github.com/user-attachments/assets/80f2a0d2-ed5e-44dd-b866-0ca94bfd2ecd" />
 <img width="940" height="504" alt="image" src="https://github.com/user-attachments/assets/57ca3e1f-bb1e-449f-9e11-bf1172f3fb6e" />
<img width="940" height="529" alt="image" src="https://github.com/user-attachments/assets/693ee8dd-efc8-470c-98f0-ed691200cfb6" />
<img width="940" height="294" alt="image" src="https://github.com/user-attachments/assets/edcbb52d-4a00-4fb7-97d7-42772415635d" />


 
 

 
 
 



