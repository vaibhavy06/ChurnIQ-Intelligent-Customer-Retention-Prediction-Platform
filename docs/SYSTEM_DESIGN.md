# ChurnIQ — System Design Document

Version: 0.1.0 · Status: Production-oriented reference implementation

---

## 1. System Overview

ChurnIQ is an intelligent customer retention platform composed of four
deployable planes:

| Plane | Responsibility | Components |
|---|---|---|
| **Data plane** | Ingest, validate, clean, engineer features | `src/data`, `src/features` |
| **ML plane** | Train, tune, calibrate, explain, segment | `src/models`, `src/explainability`, `src/segmentation`, `src/business`, `src/retention` |
| **Serving plane** | Real-time + batch inference API, persistence | `api/` (FastAPI), `database/` (SQLAlchemy/Alembic) |
| **Experience plane** | Executive, customer, model and MLOps dashboards | `dashboard/` (Streamlit) |
| **Operations plane** | Experiment tracking, drift monitoring, retraining policy | `src/monitoring`, MLflow, DVC, GitHub Actions |

The system answers six business questions: who will churn, with what
probability, why, what it costs, what to do about it, and (experimentally)
whether an intervention works.

---

## 2. High-Level Architecture

```mermaid
flowchart TB
    subgraph Clients
        DASH[Streamlit Dashboard<br/>:8501]
        EXT[External Systems / Scripts]
    end

    subgraph Serving["Serving Plane"]
        API[FastAPI Application<br/>api/main.py]
        DB[(PostgreSQL / SQLite<br/>SQLAlchemy + Alembic)]
    end

    subgraph MLPlane["ML Plane"]
        direction TB
        TRAIN[Training Pipeline<br/>src/models/train.py]
        PRED[Prediction Service<br/>src/models/predict.py]
        XAI[SHAP Explainability<br/>src/explainability]
        BIZ[CLV + Retention Rules<br/>src/business, src/retention]
        SEG[Segmentation<br/>src/segmentation]
        ART[(Model Artifacts<br/>artifacts/models/*.joblib)]
    end

    subgraph DataPlane["Data Plane"]
        ING[Ingestion + Validation<br/>src/data]
        FE[Feature Engineering<br/>src/features]
        RAW[(Raw CSV<br/>data/raw)]
        PROC[(Processed<br/>data/processed)]
    end

    subgraph Ops["Operations Plane"]
        MLF[MLflow<br/>sqlite:///mlflow.db]
        MON[Drift + Alerts<br/>src/monitoring]
        CI[GitHub Actions CI]
    end

    RAW --> ING --> FE --> PROC
    PROC --> TRAIN --> ART
    ART --> PRED
    ART --> XAI
    PRED --> API
    XAI --> API
    BIZ --> API
    SEG --> DASH
    API --> DB
    DASH --> API
    EXT --> API
    TRAIN --> MLF
    API --> MON
    MON -->|retrain proposal| TRAIN
    CI -->|lint/test/build| MLPlane
```

---

## 3. Component Design

### 3.1 Data plane (`src/data`, `src/features`)

| Module | Responsibility |
|---|---|
| `ingestion.py` | Download/load CSV; configurable dataset URL |
| `validation.py` | Schema, dtype, missing-value, duplicate and domain checks; raises `ValidationError` with structured report — never silently drops rows |
| `data_quality.py` | Row/column counts, missing rates, numeric stats, categorical distributions → JSON report |
| `preprocessing.py` | Deterministic cleaning (`TotalCharges` blanks → 0, `Churn` → binary target) |
| `pipeline.py` | DVC-tracked reproducible data stage |
| `features/transformers.py` | `FeatureEngineer` (13 engineered features) + `build_preprocessor` (`ColumnTransformer`: median-impute+scale numerics, most-frequent-impute+one-hot categoricals) |
| `features/engineering.py` | Public API for feature transforms |
| `features/feature_selection.py` | RF importance + mutual information on transformed matrix |

**Leakage control:** preprocessing is always fit on the training split
inside each model `Pipeline`; identifiers and targets are excluded from
model inputs via `LEAK_COLUMNS` and `ColumnTransformer(remainder="drop")`.

### 3.2 ML plane (`src/models`)

| Module | Responsibility |
|---|---|
| `model_factory.py` | Builds `Pipeline(preprocess → estimator)` for logistic regression, decision tree, random forest, XGBoost, LightGBM, CatBoost; imbalance strategies (`class_weight`, `scale_pos_weight`, `smote`) |
| `tuning.py` | Optuna TPE search, stratified 5-fold CV on **train only**, PR-AUC objective |
| `train.py` | Orchestrates split → tune → fit → calibrate → threshold → test-eval → artifact + manifest; optional MLflow logging |
| `calibration.py` | `CalibratedModel` wrapper — Platt scaling or isotonic regression fitted on the validation set |
| `validation.py` | Threshold optimisation (F1 / precision-recall / cost-sensitive) on **validation only**; `risk_level` mapping |
| `evaluate.py` | Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, specificity, Brier, confusion matrix, calibration curve data |
| `predict.py` | Artifact loading (manifest-aware), probability prediction, risk classification |

**Split discipline:** stratified train (≈69%) / validation (≈15%) /
test (≈20%), seed 42. Test metrics are computed exactly once, after all
decisions are frozen.

### 3.3 Intelligence modules

| Module | Responsibility |
|---|---|
| `explainability/shap_analysis.py` | Global SHAP importance (exact or TreeExplainer fallback) |
| `explainability/customer_explanation.py` | Per-customer SHAP contributions, top risk/protective factors, disclaimer that SHAP ≠ causation |
| `business/clv.py` | Heuristic CLV: discounted contribution margin over configurable remaining lifetime; financial exposure = CLV × P(churn) |
| `retention/rules.py` | Rule-based interventions (contract offer, pricing review, onboarding, support outreach, payment migration) with cost + evidence-limitation fields |
| `retention/uplift.py` | Uplift architecture (T-learner) + clearly-labelled synthetic experiment; requires real randomised data for genuine estimates |
| `segmentation/clustering.py` | K-Means (silhouette/Davies-Bouldin k-selection) + agglomerative clustering + PCA coordinates |
| `segmentation/profiling.py` | Cluster profiles → interpretable segment labels |

### 3.4 Serving plane (`api/`, `database/`)

**FastAPI** (`api/main.py`) — stateless service, model artifact loaded once
and cached in-process.

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness + model-loaded status |
| `/model/info` | GET | Active model name, version, threshold, calibrator |
| `/metrics` | GET | Service metrics |
| `/predict` | POST | Single-customer prediction + CLV enrichment, persisted |
| `/predict/batch` | POST | Batch scoring (≤500 customers) |
| `/customers/{id}` | GET | Profile + latest stored prediction |
| `/customers/{id}/explanation` | GET | SHAP explanation (features via query params) |
| `/customers/{id}/recommendations` | GET | Rule-based retention recommendations |
| `/monitoring/drift` | GET | PSI data-drift, prediction-drift, missing-value report |
| `/monitoring/performance` | GET | Stored reports + alert history |
| `/admin/models` | GET | Registered model artifacts (token) |
| `/admin/retrain` | POST | Trigger retraining subprocess (token) |
| `/admin/retrain/status` | GET | Retraining policy decision (token) |

**Persistence** (`database/models.py`) — SQLAlchemy 2.0 models:
`customers`, `predictions`, `model_versions`, `experiments`,
`recommendations`, `monitoring_reports`, `prediction_history`.
Alembic manages schema migrations (`alembic upgrade head`). Default
SQLite for local dev; `DATABASE_URL` switches to PostgreSQL.

### 3.5 Experience plane (`dashboard/`)

Streamlit single-page app with sidebar navigation:

1. **Executive Overview** — KPIs, risk distribution, segments, revenue-at-risk
2. **Customer Intelligence** — search, profile, SHAP, recommendations, batch upload
3. **Model Intelligence** — comparison table, ROC/PR/calibration curves, confusion matrix, artifacts
4. **Retention Intelligence** — exposure-ranked customer table, intervention mix
5. **MLOps Monitoring** — drift reports, alerts, retraining status

All values come from the API or computed modules — no hardcoded metrics.
When the API is unreachable, pages degrade to in-process computation with
an explicit notice.

---

## 4. Data Flow

### Training flow

```
raw CSV → validate_or_raise → clean_dataframe → engineer_features
       → stratified split (train/val/test)
       → per model: Optuna CV tune (train) → fit → calibrate (val)
       → threshold select (val) → evaluate once (test)
       → save Pipeline+metadata artifact → manifest.json → MLflow log
```

### Inference flow

```
POST /predict {customer features}
  → Pydantic validation
  → engineer_features (same transformers as training, inside Pipeline)
  → CalibratedModel.predict_proba → P(churn)
  → threshold → churn_predicted, risk_level
  → estimate_clv → estimated_customer_value, exposure
  → persist Prediction + PredictionHistory rows
  → JSON response
```

---

## 5. MLOps Design

| Concern | Implementation |
|---|---|
| Experiment tracking | MLflow (`--mlflow` flag), sqlite backend `mlflow.db`, experiment `churniq-training` |
| Data versioning | DVC (`dvc.yaml`, `params.yaml`) — pipeline stages `prepare`/`train` |
| Model versioning | Timestamped artifacts + `manifest.json`; `ModelVersion` DB table; champion/challenger roles |
| Promotion policy | `configs/config.yaml → promotion`: min ROC-AUC 0.80, min PR-AUC 0.60, max Brier 0.25, must beat champion; manual approval — never automatic |
| Rollback | Previous artifacts retained on disk; manifest can be repointed |
| Drift | PSI per feature (data drift), PSI on score distribution (prediction drift), missing-value rates; concept drift only assessed when labelled windows exist |
| Retraining | Alert-driven proposal via `should_retrain`; `/admin/retrain` runs pipeline in subprocess |
| Alerting | Append-only JSONL alert log (`artifacts/monitoring/alerts.jsonl`) + DB `monitoring_reports` |

---

## 6. Database Schema

```mermaid
erDiagram
    CUSTOMERS ||--o{ PREDICTIONS : has
    CUSTOMERS {
        int id PK
        string customer_id UK
        string contract
        float tenure
        float monthly_charges
        json attributes
    }
    PREDICTIONS {
        int id PK
        string customer_id FK
        float churn_probability
        bool churn_predicted
        string risk_level
        float threshold
        string model_name
        string model_version
        json top_risk_factors
        float estimated_value
    }
    MODEL_VERSIONS ||--o{ PREDICTIONS : served_by
    MODEL_VERSIONS {
        int id PK
        string name
        string version
        string role "champion|challenger"
        json metrics
        string artifact_path
    }
    EXPERIMENTS {
        int id PK
        string name
        string kind
        json params
        json metrics
        string mlflow_run_id
    }
    RECOMMENDATIONS {
        int id PK
        string customer_id
        string intervention
        float estimated_cost
    }
    MONITORING_REPORTS {
        int id PK
        string report_type
        string status
        json payload
    }
    PREDICTION_HISTORY {
        int id PK
        string endpoint
        int n_records
        string model_version
    }
```

PII minimisation: only `customerID` plus non-identifying attributes are
stored; no names, addresses or payment credentials.

---

## 7. Security & Reliability

- **Secrets**: `.env` (gitignored) + `.env.example`; `CHURNIQ_ADMIN_TOKEN`
  header protects `/admin/*`; fails closed when `ENV=production`.
- **Validation**: Pydantic request schemas, dataset validation before
  training, input bounds on batch size.
- **Error handling**: global exception handler returns structured JSON;
  per-route try/except with logging; no stack traces leaked.
- **Logging**: structured stdout logging; no sensitive values logged.
- **DB**: connection pooling (`pool_pre_ping`), session-per-request
  dependency with rollback on error.
- **Rate limiting**: `rate_limit_per_minute` configured (120) — enforce at
  the edge/reverse proxy in deployment.
- **CORS**: permissive for dev; restrict origins in production.

---

## 8. Deployment Architecture

```mermaid
flowchart LR
    subgraph DockerCompose["docker compose (local/prod-like)"]
        API2[api service<br/>uvicorn :8000]
        DASH2[dashboard service<br/>streamlit :8501]
        DB2[(postgres:16<br/>pgdata volume)]
    end
    API2 --> DB2
    DASH2 -->|CHURNIQ_API_URL| API2
```

| Target | Notes |
|---|---|
| Local dev | `uvicorn` + `streamlit` + SQLite — zero paid infra |
| Streamlit Community Cloud | Dashboard only; point `CHURNIQ_API_URL` at hosted API |
| Render / Fly / AWS ECS | FastAPI container (`Dockerfile`); managed Postgres via `DATABASE_URL` |
| MLflow | sqlite backend locally; Postgres/Databricks backend for teams |

Health checks are defined for all compose services; DB uses
`pg_isready`; API checks `/health`; dashboard checks `/healthz`.

---

## 9. Testing Strategy

| Layer | Coverage |
|---|---|
| Unit (`tests/unit`) | Validation rules, feature engineering, metrics, threshold optimisation, PSI drift, CLV, retention rules, segmentation, uplift labelling — 22 tests |
| Integration (`tests/integration`) | Split integrity, end-to-end logistic training on synthetic data |
| API (`tests/api`) | Health, model info, auth enforcement, monitoring endpoints via `TestClient` + temp SQLite |

CI (`.github/workflows/ci.yml`): checkout → Python 3.11 → install →
`ruff check` → `ruff format --check` → pytest (unit/api/integration) →
Docker build → container startup verification.

---

## 10. Scalability & Extension Path

- **Horizontal scaling**: API is stateless; model artifact can move to an
  artifact store (S3/GCS) with a model-server (KServe/SageMaker) later.
- **Feature store**: engineered features are deterministic; a Feast/HSF
  layer can be added without changing model contracts.
- **Real uplift**: requires randomised retention experiments — the
  `UpliftModel` protocol is ready; swap the synthetic generator for
  experimental data when available.
- **Streaming**: PSI drift functions accept arbitrary windows; swap the
  batch reference for a streaming feature pipeline.
- **Multi-tenancy**: `configs/config.yaml` already isolates business-cost
  assumptions; per-tenant config files are a natural extension.

---

## 11. Known Limitations

1. Static dataset — no timestamps, so no true temporal validation,
   concept drift, or production performance claims.
2. CLV and retention recommendations are configurable heuristics, not
   measured outcomes.
3. Uplift results are synthetic demonstrations only.
4. SHAP values describe model associations, not causal effects.
5. SQLite is the verified DB path; Postgres is configured but requires
   `DATABASE_URL` + `alembic upgrade head` in deployment.
