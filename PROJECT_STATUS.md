# PROJECT_STATUS

## Completed & verified
- Phase 1: repo structure, venv (Python 3.13), requirements, config, git init
- Phase 2: ingestion/validation/quality/preprocessing; IBM Telco CSV downloaded
  (7,043 rows) and validated; EDA report generated (reports/eda/)
- Phase 3: feature engineering + 6 models trained with Optuna tuning,
  Platt calibration, validation-set threshold selection
  - Real test metrics (held-out 20%): logistic ROC-AUC 0.847 / PR-AUC 0.667,
    catboost ROC-AUC 0.847 / PR-AUC 0.662, xgboost 0.846/0.656,
    lightgbm 0.846/0.651, random_forest 0.843/0.651, decision_tree 0.826/0.582
- Phase 4: SHAP explanations (verified via API), CLV, rule-based retention
  (verified via API), K-Means/hierarchical segmentation, uplift skeleton
  (synthetic-only, clearly labelled)
- Phase 5: PSI-based drift detection, prediction drift, missing-value
  reports, alert log, retraining/promotion policy; MLflow tracking verified
  (sqlite backend, experiment 'churniq-training')
- Phase 6: FastAPI (all endpoints verified with curl), SQLAlchemy models,
  Alembic initial migration applied (SQLite)
- Phase 7: Streamlit dashboard — 5 pages, verified serving (HTTP 200)
- Phase 8: 30 tests passing (unit+integration+api), ruff clean,
  Dockerfile + docker-compose + GitHub Actions written

## Verified working
- `python -m src.data.pipeline` — download, validate, clean, quality report
- `python -m src.models.train --models all --n-trials 15` — full run (~17 min)
- `python -m src.models.train --models logistic_regression --skip-tuning --mlflow`
- `uvicorn api.main:app` — /health, /model/info, /predict, /predict/batch,
  /customers/{id}/explanation, /customers/{id}/recommendations,
  /monitoring/drift, /monitoring/performance, /admin/* (token-protected)
- `streamlit run dashboard/app.py` — HTTP 200
- `pytest tests` — 30 passed
- `ruff check` — clean

## Not verified / limitations
- Docker build NOT verified (docker not installed on this machine)
- GitHub Actions workflow written but not run on GitHub yet
- Evidently AI: drift implemented natively (PSI); Evidently JSON reports
  not yet integrated
- DVC configured (dvc.yaml/params.yaml) but `dvc` CLI not installed/run
- No real uplift/experiment data exists; uplift module is architecture +
  labelled synthetic demo only
- Dashboard falls back to in-process computation when API is offline
- Postgres path configured but only SQLite verified locally
