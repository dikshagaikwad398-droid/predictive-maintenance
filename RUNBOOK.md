# Deployment & Operations Runbook

## 1. Prerequisites
- Windows 10/11 with Docker Desktop installed and running.
- Ports `8000` (API) and `8501` (Dashboard) must be free.

## 2. Build & Start the Pipeline
Open terminal in the root directory (`predictive-maintenance/`) and run:
```powershell
docker compose up --build -d
```
*(This automatically trains the XGBoost model, starts the FastAPI inference engine, begins streaming sensor data, and launches the Streamlit dashboard).*

## 3. Access Endpoints
- **Live Predictive Maintenance Dashboard:** http://localhost:8501
- **Inference API & Swagger Docs:** http://localhost:8000/docs

## 4. Monitoring & Logs
- Check running containers: `docker compose ps`
- View live failure alerts: `docker compose logs -f inference-api`

## 5. Shutdown
```powershell
docker compose down
```
