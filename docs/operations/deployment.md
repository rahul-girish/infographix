# Deployment Guide

Infographix is designed for decoupled cloud deployment across managed services: **Render** (Backend API & Inference Service), **Vercel / Static Hosting** (Frontend), **Supabase** (PostgreSQL), **ClearML Cloud** (Experiment Tracking & Model Registry), **Grafana Cloud** (Monitoring & Alerting), and **Azure Container Apps Jobs** (Automated Retraining).

---

## 1. Database Setup (Supabase PostgreSQL)

1. Provision a Supabase PostgreSQL project and obtain the pooled connection string:
   ```text
   postgresql+psycopg2://postgres.<project>:<password>@<region>.pooler.supabase.com:5432/postgres?sslmode=require
   ```
2. Run Alembic migrations against the production database:
   ```bash
   DATABASE_URL="postgresql+psycopg2://..." \
     PYTHONPATH=. .venv/bin/alembic -c backend/alembic.ini upgrade head
   ```
   This creates `generation_runs`, the 8 governance tables, the 8 default policies, and the PostgreSQL `trg_audit_events_append_only` trigger.
3. Keep `DB_KEEPALIVE_ENABLED=True` on the Backend service to prevent Supabase free-tier 7-day auto-pausing.

---

## 2. Inference Service (Render / Docker)

- **Dockerfile**: `inference_service/Dockerfile` (build context: repository root `.`).
- **Port**: `${PORT:-8001}`
- **Healthcheck**: `GET /health/ready` (returns `200` once ClearML models are verified and loaded).
- **Required Environment Variables**:
  - `CLEARML_API_ACCESS_KEY`, `CLEARML_API_SECRET_KEY`, `CLEARML_PROJECT_NAME=Infographix`
  - Explicit model pinning: `NEURAL_MODEL_ID` (or `NEURAL_LIFECYCLE_STAGE=production`) and `RETRIEVER_MODEL_ID` (or `RETRIEVER_LIFECYCLE_STAGE=production`)
  - `DEFAULT_ENGINE=neural`, `NEURAL_USE_REFINER=true`, `EAGER_LOAD_ADAPTATION_DATA=false` (keeps RAM low by deferring `elements.parquet`)
  - Optional adaptation data source (if `adaptation` engine is used): private S3 (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `S3_BUCKET_NAME`, `S3_OBJECT_KEY`, `ELEMENTS_PARQUET_SHA256`) or `MINIDVC_SNAPSHOT=v3` + OAuth vars
  - Monitoring: `METRICS_ENABLED=true`, `GRAFANA_OTLP_ENDPOINT`, `GRAFANA_INSTANCE_ID`, `GRAFANA_API_KEY`
  - Drift Alert Bridge: `ALERT_WEBHOOK_SECRET`, `GITHUB_DISPATCH_TOKEN`, `GITHUB_REPO`
  - Optional reverse keepalive: `KEEPALIVE_ENABLED=true`, `BACKEND_SERVICE_URL=https://<backend-host>`

---

## 3. Backend API (Render / Docker)

- **Dockerfile**: `backend/Dockerfile` (build context: repository root `.`).
- **Port**: `${PORT:-8000}`
- **Healthcheck**: `GET /api/v1/health`
- **Required Environment Variables**:
  - `DATABASE_URL` (Supabase pooled URL)
  - `INFERENCE_SERVICE_URL=https://<inference-host>`
  - `CORS_ORIGINS=["https://<frontend-host>"]`
  - `KEEPALIVE_ENABLED=true`, `DB_KEEPALIVE_ENABLED=true`
  - Governance (production fail-closed): `GOV_AUTH_MODE=strict`, `GOV_JWT_SECRET`, `GOV_SERVICE_TOKENS`, `GOV_CLEARML_MODE=clearml`

---

## 4. Frontend Web App (Vite Static Build)

1. Set `VITE_API_BASE_URL=https://<backend-host>/api` in your hosting provider (e.g. Vercel, Netlify, Cloudflare Pages).
2. Build command: `npm run build` (working directory: `frontend/`).
3. Output directory: `frontend/dist`.
4. Configure SPA rewrite rules so `/editor/:runId` resolves to `index.html`.

---

## 5. Grafana Cloud Monitoring & Alerting

1. Import `monitoring/grafana_dashboard.json` into Grafana Cloud and bind it to your Grafana Cloud Prometheus data source.
2. Verify metrics arrive every 15 seconds via `GET https://<inference-host>/v1/monitoring/drift` (`grafana_cloud_push.last_push_ok: true`).
3. Create a Grafana Cloud Alert Rule on `infographix_drift_alert_active == 1` (or `infographix_drift_overall_psi >= 0.20`) and configure a Webhook contact point targeting:
   - **URL**: `https://<inference-host>/v1/monitoring/alert-webhook`
   - **Header**: `X-Alert-Secret: <ALERT_WEBHOOK_SECRET>`

---

## 6. Azure Container Apps Retraining Job & GitHub Secrets

1. Build and push `retraining/Dockerfile` to Azure Container Registry (ACR) and attach it to Azure Container Apps Job `infographix-retrain-job` in resource group `infographix-rg` with secrets/env vars from `retraining/.env.example`.
2. Configure the following **GitHub Repository Secrets & Variables** for `.github/workflows/`:

| Scope | Names |
| :--- | :--- |
| **ClearML** | `CLEARML_API_ACCESS_KEY`, `CLEARML_API_SECRET_KEY` |
| **Render CD** | `RENDER_API_KEY`, `RENDER_SERVICE_ID`, `RENDER_DEPLOY_HOOK_URL`, `RENDER_SERVICE_URL` |
| **Retraining** | `SUPABASE_DATABASE_URL`, `AZURE_CREDENTIALS` (secrets); `RETRAIN_FEEDBACK_THRESHOLD`, `SUPABASE_MIN_RATING` (vars) |
| **GitHub Pages** | Enable Pages with source **GitHub Actions** for `.github/workflows/docs.yml` |
