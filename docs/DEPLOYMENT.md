# ChurnIQ — Deployment Guide (Render + Neon)

Target architecture:

```
Browser ──> churniq-dashboard.onrender.com  (Streamlit)
                │  CHURNIQ_API_URL
                ▼
           churniq-api.onrender.com       (FastAPI)
                │                    │
                ▼                    ▼
        model artifacts        Neon PostgreSQL
        (in repo)             (DATABASE_URL)
```

> The dashboard is Streamlit, so both services run on Render.
> Vercel is not used — Streamlit cannot be deployed as a static frontend.

---

## 1. Neon PostgreSQL (database)

1. Create a free account at https://neon.tech and create a project
   (region closest to your Render region, e.g. `us-east-1`/`Ohio`).
2. Copy the **connection string** — it looks like:
   ```
   postgresql://user:password@ep-cool-name-123456.us-east-2.aws.neon.tech/churniq?sslmode=require
   ```
3. Convert it for SQLAlchemy by prefixing the driver:
   ```
   postgresql+psycopg2://user:password@ep-cool-name-123456.us-east-2.aws.neon.tech/churniq?sslmode=require
   ```
4. Keep it secret — you will paste it into Render env vars, never into git.

## 2. Render backend (FastAPI)

1. Push this repo to GitHub (already done).
2. Render dashboard → **New → Blueprint** → connect the repository.
   Render reads `render.yaml` and creates both services.
3. In the `churniq-api` service → **Environment** set:

   | Variable | Value |
   |---|---|
   | `DATABASE_URL` | Neon string from step 1.3 |
   | `CHURNIQ_ADMIN_TOKEN` | a long random secret |
   | `CHURNIQ_CORS_ORIGINS` | `https://churniq-dashboard.onrender.com` |
   | `ENV` | `production` |

4. Deploy. First boot runs `init_db()` (creates tables) and warms the model
   cache. Verify:
   ```
   curl https://churniq-api.onrender.com/health
   curl https://churniq-api.onrender.com/model/info
   ```
   Free-tier cold starts can take ~30–60 s.

### Optional: run Alembic migrations on Neon

Render shell (or locally with the Neon URL):
```bash
DATABASE_URL="postgresql+psycopg2://..." alembic upgrade head
```

## 3. Render dashboard (Streamlit)

1. In the `churniq-dashboard` service → **Environment** set:

   | Variable | Value |
   |---|---|
   | `CHURNIQ_API_URL` | `https://churniq-api.onrender.com` |
   | `DATABASE_URL` | same Neon string (dashboard also reads data) |

2. Deploy. Verify the dashboard loads and pages render.

## 4. Model artifacts

Trained artifacts live in `artifacts/models/` **inside the repo** so
Render serves them without retraining or external storage. They are
versioned by `manifest.json`. To retrain and update:

```bash
python -m src.models.train --models all --n-trials 30 --mlflow
git add artifacts/models && git commit && git push   # Render redeploys
```

Never train inside request handlers — `/admin/retrain` is a separate,
token-protected manual trigger.

## 5. Environment variable reference

| Variable | Service | Purpose |
|---|---|---|
| `DATABASE_URL` | api, dashboard | SQLAlchemy DB URL (Neon/Postgres/SQLite) |
| `CHURNIQ_API_URL` | dashboard | Base URL of the FastAPI service |
| `CHURNIQ_ADMIN_TOKEN` | api | Bearer token for `/admin/*` (`X-Admin-Token` header) |
| `CHURNIQ_CORS_ORIGINS` | api | Comma-separated allowed origins |
| `ENV` | api | `production` makes admin auth fail-closed |
| `MLFLOW_TRACKING_URI` | api (optional) | e.g. `sqlite:///mlflow.db` |
| `PORT` | both | injected by Render — do not set manually |

## 6. Post-deploy verification checklist

- [ ] `GET /health` → `{"status":"ok","model_loaded":true}`
- [ ] `GET /model/info` → returns model name/version/threshold
- [ ] `POST /predict` with a sample customer → probability + risk level
- [ ] `GET /customers/{id}/explanation` → SHAP contributions
- [ ] `GET /monitoring/drift` → drift report JSON
- [ ] Dashboard loads all 5 pages; customer search works
- [ ] `/admin/models` without token → 401; with token → 200
- [ ] Neon tables exist (`customers`, `predictions`, …)

## 7. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| API cold-start timeout | Render free tier sleeps; first request ~60 s. Health check path `/health` is configured. |
| `model_loaded:false` | Artifact files missing from deploy — confirm `artifacts/models/*.joblib` is committed and not gitignored. |
| DB connection errors | `DATABASE_URL` must use `postgresql+psycopg2://` scheme; SSL is auto-enabled (`sslmode=require` added if absent). |
| CORS errors in dashboard | `CHURNIQ_CORS_ORIGINS` must exactly match the dashboard's public URL (no trailing slash). |
| 401 on `/admin/*` | Send header `X-Admin-Token: <CHURNIQ_ADMIN_TOKEN>`. |
| Streamlit blank page | Check `CHURNIQ_API_URL` is set; pages degrade gracefully but API calls need it. |

## 8. CI/CD

`.github/workflows/ci.yml` runs lint + tests + Docker build on every PR.
Render auto-deploys `main` via its GitHub integration — there is no
separate deploy workflow; failed CI does not block Render, so keep
branch protection on `main` if you want gated deploys.
