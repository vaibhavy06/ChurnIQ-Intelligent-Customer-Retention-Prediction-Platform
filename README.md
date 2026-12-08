# ChurnIQ — Intelligent Customer Retention & Prediction Platform

ChurnIQ is a full-stack ML + MLOps platform that predicts which customers are
likely to churn, explains *why* (SHAP), estimates financial exposure (CLV
heuristics), recommends retention interventions, segments customers, and
monitors the deployed model for drift.

> **Honesty notice:** built on the static IBM Telco Customer Churn dataset
> (7,043 rows, no timestamps, no treatment assignment). All CLV figures,
> retention recommendations and uplift outputs are *heuristics or synthetic
> demonstrations*, not validated business outcomes.

## Architecture

```mermaid
flowchart LR
    subgraph Data
        CSV[Telco CSV] --> ING[Ingestion+Validation]
        ING --> FEAT[Feature Engineering]
    end
    subgraph ML
        FEAT --> TRAIN[Train/Tune/Calibrate]
        TRAIN --> MODEL[(Model Artifacts)]
        MODEL --> SHAP[SHAP Explainability]
        MODEL --> SEG[Segmentation]
    end
    subgraph Serving
        MODEL --> API[FastAPI]
        API --> DB[(PostgreSQL/SQLite)]
        API --> DASH[Streamlit Dashboard]
    end
    subgraph MLOps
        TRAIN --> MLF[MLflow]
        API --> MON[Drift Monitoring]
        MON --> RT[Retraining Policy]
    end
```

## Tech stack

Python 3.11+ · scikit-learn · XGBoost · LightGBM · CatBoost · Optuna · SHAP ·
imbalanced-learn · MLflow · Evidently (PSI-based drift) · FastAPI ·
SQLAlchemy/Alembic · PostgreSQL/SQLite · Streamlit · Docker · GitHub Actions ·
DVC · pytest · Ruff

## Quick start (local)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Prepare data (downloads IBM Telco CSV automatically)
python -m src.data.pipeline

# 2. Train models (baseline first, then all)
python -m src.models.train --models logistic_regression --skip-tuning
python -m src.models.train --models all --n-trials 30 --mlflow

# 3. EDA report
python -m scripts.eda

# 4. API
uvicorn api.main:app --reload          # http://localhost:8000/docs

# 5. Dashboard (second terminal)
streamlit run dashboard/app.py         # http://localhost:8501
```

## Cloud deployment (Render + Neon)

The production target is **Render** (FastAPI + Streamlit) with **Neon
PostgreSQL**. The dashboard is Streamlit — it cannot run on Vercel, so
both services deploy to Render via the `render.yaml` Blueprint.

Trained model artifacts are committed in `artifacts/models/` so Render
serves predictions without retraining. Full steps:
**[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**

```bash
# Render dashboard → New → Blueprint → connect repo → set env vars:
#   DATABASE_URL (Neon), CHURNIQ_ADMIN_TOKEN, CHURNIQ_CORS_ORIGINS,
#   CHURNIQ_API_URL (on dashboard service)
```

Expected URLs (examples):
`churniq-dashboard.onrender.com` · `churniq-api.onrender.com/docs`

## Docker (local)

```bash
docker compose up --build
# API: http://localhost:8000/docs   Dashboard: http://localhost:8501
# Postgres: localhost:5432 (churniq/churniq)
```

## Tests

```bash
pytest tests/unit -q
pytest tests/api -q
pytest tests/integration -q
ruff check src api dashboard database tests
```

## Documentation

- **[System Design](docs/SYSTEM_DESIGN.md)** — architecture, data flows,
  API spec, DB schema, MLOps design, deployment, testing strategy
- **[Deployment Guide](docs/DEPLOYMENT.md)** — Render + Neon + Streamlit
  step-by-step production deployment
- `render.yaml` — Render Blueprint for API + dashboard services
- `PROJECT_STATUS.md` — phase tracking and verification status
- `configs/config.yaml` — all tunable business/model/monitoring parameters

## Project layout

See `PROJECT_STATUS.md` for phase tracking and known limitations.
Key modules: `src/data` (ingestion/validation/quality), `src/features`,
`src/models` (train/evaluate/tuning/validation/predict), `src/explainability`
(SHAP), `src/business` (CLV), `src/retention` (rules + uplift skeleton),
`src/segmentation`, `src/monitoring` (drift/alerts/retraining), `api/`
(FastAPI), `dashboard/` (Streamlit), `database/` (SQLAlchemy + Alembic).

## API endpoints

`GET /health` · `GET /model/info` · `GET /metrics` · `POST /predict` ·
`POST /predict/batch` · `GET /customers/{id}` ·
`GET /customers/{id}/explanation` · `GET /customers/{id}/recommendations` ·
`GET /monitoring/drift` · `GET /monitoring/performance` ·
`POST /admin/retrain` (token-protected via `CHURNIQ_ADMIN_TOKEN`)

## Limitations

- Static dataset: no temporal validation, no real concept-drift detection,
  no genuine uplift estimation (synthetic experiment only, clearly labelled).
- CLV uses transparent heuristic assumptions (configurable in
  `configs/config.yaml`), not empirically validated lifetime value.
- Retention rules are explainable heuristics; effectiveness is unproven.
- SQLite is the default DB for local dev; use Postgres via `DATABASE_URL`.

## License

MIT
