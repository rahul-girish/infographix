# Configuration & Environment Variables

Infographix uses Pydantic `BaseSettings` across its Python services and Vite `VITE_*` variables for the frontend. Never commit `.env` files or secrets to git (`.env`, `backend/.env`, `.mydvc/credentials`, and `clearml.conf` are gitignored).

---

## Backend API (`backend/app/core/config.py`)

Loaded from `backend/.env`.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PROJECT_NAME` | `"Infographix MLOps API"` | OpenAPI title. |
| `API_V1_STR` | `"/api/v1"` | Primary API prefix (also mounted at `/api` as compatibility alias). |
| `PORT` | `8000` | HTTP server port. |
| `DATABASE_URL` | `sqlite:///backend/infographix_local.db` | SQLAlchemy DB URL. Production uses Supabase PostgreSQL (`postgresql+psycopg2://...pooler.supabase.com:5432/postgres?sslmode=require`). |
| `INFERENCE_SERVICE_URL` | `None` | Base URL of the standalone `inference_service` (e.g. `http://127.0.0.1:8001`). **Required** for `/api/v1/generate` (returns `503` if unset). |
| `INFERENCE_TIMEOUT_SECONDS` | `120.0` | HTTP timeout for calls to `inference_service`. |
| `DEFAULT_ENGINE` | `"adaptation"` | Default layout engine forwarded when request omits `engine`. |
| `CORS_ORIGINS` | `["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173", "http://127.0.0.1:3000"]` | Allowed CORS origins (JSON list or comma-separated). |
| `KEEPALIVE_ENABLED` | `True` | Enable background pinger to `INFERENCE_SERVICE_URL/health/live`. |
| `KEEPALIVE_INTERVAL_SECONDS` | `600.0` | Peer keepalive interval (seconds). |
| `KEEPALIVE_TIMEOUT_SECONDS` | `10.0` | Peer keepalive request timeout. |
| `DB_KEEPALIVE_ENABLED` | `True` | Enable daily DB keepalive query on non-SQLite databases (prevents Supabase free-tier auto-pause). |
| `DB_KEEPALIVE_INTERVAL_SECONDS` | `86400.0` | DB keepalive interval (seconds). |

---

## Governance Module (`backend/app/governance/config.py`)

Loaded alongside Backend settings.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GOV_AUTH_MODE` | `"strict"` | `"strict"` (fail-closed; requires Service Token or HS256 JWT) or `"dev"` (also permits `X-Actor-Id` / `X-Actor-Role` headers). |
| `GOV_JWT_SECRET` | `None` | HS256 shared secret for Bearer JWT verification. |
| `GOV_JWT_AUDIENCE` | `None` | Optional expected `aud` JWT claim. |
| `GOV_SERVICE_TOKENS` | `"{}"` | JSON map `{"<token>": {"actor_id": "...", "role": "..."}}` for CI/CD and service actors. |
| `GOV_CLEARML_MODE` | `"mock"` | `"mock"` (offline/test) or `"clearml"` (live ClearML Registry sync). |
| `GOV_CLEARML_PROJECT_NAME` | `"Infographix"` | ClearML project name for live registry adapter. |
| `GOV_SEED_DEFAULT_POLICIES` | `True` | Automatically seed the 8 default policies during app startup lifespan. |

---

## Inference Service (`inference_service/app/config.py`)

Loaded from `inference_service/.env`.

### Core & ClearML Registry

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SERVICE_NAME` | `"Infographix Inference Service"` | Service display name. |
| `SERVICE_VERSION` | `"1.0.0"` | Service version reported in `/health/*`. |
| `PORT` | `8001` | Listening port. |
| `LOG_LEVEL` | `"INFO"` | Python logging level. |
| `CORS_ORIGINS` | `["*"]` | Allowed CORS origins. |
| `CLEARML_API_ACCESS_KEY` | `None` | ClearML Cloud API access key. |
| `CLEARML_API_SECRET_KEY` | `None` | ClearML Cloud API secret key. |
| `CLEARML_API_HOST` | `"https://api.clear.ml"` | ClearML API endpoint. |
| `CLEARML_WEB_HOST` | `"https://app.clear.ml"` | ClearML Web UI URL. |
| `CLEARML_FILES_HOST` | `"https://files.clear.ml"` | ClearML Files server URL. |
| `CLEARML_PROJECT_NAME` | `"Infographix"` | ClearML project containing registered models. |
| `CLEARML_FORCE_DOWNLOAD` | `False` | Bypass local ClearML artifact cache on startup. |
| `CLEARML_CACHE_DIR` | `None` | Optional custom cache directory. |

### Model Selection & Execution

| Variable | Default | Description |
| :--- | :--- | :--- |
| `RETRIEVER_MODEL_FAMILY` | `"poster_layout_retriever"` | ClearML model family for retrieval. |
| `RETRIEVER_MODEL_ID` | `None` | Exact ClearML model ID for retriever (highest precedence). |
| `RETRIEVER_MODEL_VERSION` | `None` | Exact semantic version for retriever. |
| `RETRIEVER_LIFECYCLE_STAGE` | `None` | Lifecycle tag (`staging`, `production`) — must resolve unambiguously to 1 model. |
| `NEURAL_MODEL_FAMILY` | `"poster_layout_generator"` | ClearML model family for neural generator. |
| `NEURAL_MODEL_ID` | `None` | Exact ClearML model ID for neural model. |
| `NEURAL_MODEL_VERSION` | `None` | Exact semantic version for neural model. |
| `NEURAL_LIFECYCLE_STAGE` | `None` | Lifecycle tag (`staging`, `production`) for neural model. |
| `DEFAULT_ENGINE` | `"neural"` | Default engine (`"neural"` or `"adaptation"`). |
| `TORCH_DEVICE` | `"cpu"` | PyTorch execution device. |
| `NEURAL_USE_REFINER` | `True` | Apply `NeuralLayoutRefiner` post-processing to neural outputs. |
| `EAGER_LOAD_ADAPTATION_DATA` | `False` | Load `elements.parquet` at startup even when `DEFAULT_ENGINE=neural`. |
| `SKIP_STARTUP_INIT` | `False` | Skip model loading during FastAPI lifespan (used in unit tests). |

### Adaptation Data (`elements.parquet`)

Precedence order is strictly enforced without silent fallback: Local cache → Private S3 → Direct URL → ClearML Dataset → `minidvc` snapshot.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ELEMENTS_PARQUET_PATH` | `"/app/data_cache/elements.parquet"` | Local file path / cache destination. |
| `ELEMENTS_PARQUET_SHA256` | `None` | Expected SHA-256 hex digest for integrity verification. |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_DEFAULT_REGION` | `None` | Credentials for private S3 bucket. |
| `S3_BUCKET_NAME` / `S3_OBJECT_KEY` | `None` | Private S3 object location for `elements.parquet`. |
| `ELEMENTS_PARQUET_URL` | `None` | Direct HTTPS URL for `elements.parquet`. |
| `CLEARML_DATASET_ID` / `CLEARML_DATASET_NAME` / `CLEARML_DATASET_VERSION` | `None` | ClearML Dataset source. |
| `MINIDVC_SNAPSHOT` | `None` | `minidvc` snapshot name (e.g. `v3`). |
| `MINIDVC_CLIENT_ID` / `MINIDVC_CLIENT_SECRET` / `MINIDVC_REFRESH_TOKEN` | `None` | Google Drive OAuth credentials for `minidvc`. |

### Monitoring, Drift & Alert Webhook

| Variable | Default | Description |
| :--- | :--- | :--- |
| `METRICS_ENABLED` | `True` | Expose `/metrics`, `/v1/monitoring/drift`, `/v1/monitoring/alert-webhook`. |
| `METRICS_AUTH_TOKEN` | `None` | Optional Bearer token protecting `GET /metrics`. |
| `DRIFT_WINDOW_SIZE` | `100` | Sliding window size for online PSI/KS drift computation. |
| `DRIFT_MIN_SAMPLES` | `10` | Minimum requests before drift alerts can fire. |
| `DRIFT_PSI_THRESHOLD` | `0.20` | PSI threshold that sets `infographix_drift_alert_active = 1`. |
| `GRAFANA_OTLP_ENDPOINT` | `None` | Grafana Cloud OTLP base URL (e.g. `https://otlp-gateway-prod-....grafana.net/otlp`). |
| `GRAFANA_INSTANCE_ID` | `None` | Grafana Cloud numeric instance ID (Basic Auth username). |
| `GRAFANA_API_KEY` | `None` | Grafana Cloud Metrics Publisher API token. |
| `GRAFANA_PUSH_INTERVAL_SECONDS` | `15.0` | OTLP push interval (minimum `5.0`). |
| `ALERT_WEBHOOK_SECRET` | `None` | Shared secret for `POST /v1/monitoring/alert-webhook`. |
| `GITHUB_DISPATCH_TOKEN` | `None` | GitHub PAT with `repo` scope to trigger `repository_dispatch`. |
| `GITHUB_REPO` | `"rahul-girish/infographix"` | Target GitHub repository for dispatch events. |
| `ALERT_RETRAIN_COOLDOWN_SECONDS` | `3600.0` | Cooldown window between automated drift-triggered dispatches. |
| `BACKEND_SERVICE_URL` | `None` | Backend URL for reverse keepalive pinger. |
| `KEEPALIVE_ENABLED` | `False` | Enable inference-to-backend keepalive daemon. |
| `KEEPALIVE_INTERVAL_SECONDS` | `300.0` | Keepalive interval (seconds). |
| `KEEPALIVE_TIMEOUT_SECONDS` | `5.0` | Keepalive timeout (seconds). |

---

## Frontend (`frontend/.env.example`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VITE_API_BASE_URL` | `http://localhost:10000/api` (falls back to `"/api"` in code) | Base URL for Axios requests (`postersService` appends `/v1/...`). |

---

## Retraining Container (`retraining/.env.example`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CLEARML_API_ACCESS_KEY` / `CLEARML_API_SECRET_KEY` | Required | ClearML credentials for task tracking, retriever download, and candidate registration. |
| `RETRIEVER_MODEL_VERSION` | `"2.1.0"` | ClearML semantic version of `poster_layout_retriever` to load. |
| `MINIDVC_SNAPSHOT` | `"v3"` | Base `minidvc` feature snapshot to pull. |
| `NEW_MINIDVC_SNAPSHOT` | `"auto"` | New snapshot tag after Supabase ingestion (`auto` increments `vN` → `vN+1`). |
| `PUSH_MINIDVC_SNAPSHOT` | `"true"` | Push newly created snapshot to Google Drive remote. |
| `MINIDVC_CLIENT_ID` / `MINIDVC_CLIENT_SECRET` / `MINIDVC_REFRESH_TOKEN` | Required for remote pull/push | OAuth credentials for `minidvc`. |
| `DATABASE_URL` | Optional | Supabase PostgreSQL URL for HITL run ingestion. |
| `SUPABASE_MIN_RATING` | `4` | Minimum `feedback_rating` to qualify unedited runs as training data. |
| `SUPABASE_OVERSAMPLE_FACTOR` | `3` | Train-only oversampling multiplier for ingested HITL posters. |
| `RETRAIN_FEEDBACK_THRESHOLD` | `100` | Pending valid HITL runs required by `retraining/check_trigger.py` to trigger retraining. |
| `DRIFT_FOCUS_ORIENTATION` / `DRIFT_MIN_ELEMENTS` / `DRIFT_OVERSAMPLE_FACTOR` | Optional | Train-only oversampling controls for drifted production regimes. |
| `MIN_VAL_IOU` / `MAX_VAL_OVERLAP_RATE` / `MIN_VAL_COL_ACC` | `0.08` / `0.12` / `0.60` | Post-training quality gates (exit code `2` on rejection). |
| `SEMANTIC_VERSION` | `"auto"` | Version to register (`auto` bumps patch version from latest ClearML model, starting at `2.2.1`). |
| `PROMOTE_STAGE` | `None` | Optional immediate promotion stage after gate pass. |
| `RENDER_DEPLOY_HOOK_URL` | `None` | Optional Render deploy hook invoked after promotion. |
