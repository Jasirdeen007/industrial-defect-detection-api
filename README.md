# Defect Vision API

Steel surface defect detection with YOLOv8m, FastAPI, SQLite logging, Streamlit,
Prometheus, and Docker.

## Project Layout

- `app/` - FastAPI backend, ONNX inference, SQLite logging, and metrics
- `streamlit_app.py` - upload UI for inspection demos
- `monitoring/prometheus.yml` - local Prometheus scrape config
- `models/` - local model drop zone; weights are ignored by Git
- `data/` - runtime SQLite DB directory
- `tests/` - focused pytest checks

## Phase 1 Training

Training was done on Kaggle. The deployable app expects the exported model at:

```text
models/best_int8.onnx
```

## Quick Start

1. Create a venv and install deps:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Run API:

```powershell
python -m uvicorn app.main:app --reload --port 8001
```

3. Run UI:

```powershell
python -m streamlit run streamlit_app.py
```

4. Run Prometheus only:

```powershell
docker compose up prometheus
```

Open:

```text
API docs:   http://localhost:8001/docs
UI:         http://localhost:8501
Prometheus: http://localhost:9090/targets
```

Run tests:

```powershell
python -m pytest -q
```
