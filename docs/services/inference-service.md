# Inference Service

The Inference Service (`inference_service/`) is a standalone, CPU-optimized FastAPI + PyTorch microservice that loads SHA-256 verified models from **ClearML Cloud**, executes layout generation (`neural` and `adaptation` engines), computes online **PSI/KS data drift**, exposes **Prometheus metrics**, pushes telemetry to **Grafana Cloud**, and bridges drift alerts to **GitHub Actions**.

---

## HTTP Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service metadata and endpoint discovery map. |
| `GET` | `/health/live` | Liveness probe (`status: "alive"`, `service`, `version`). |
| `GET` | `/health/ready` | Readiness probe (`200` if ready, `503` otherwise). Reports `model_initialized`, `retriever_initialized`, `data_dependency_ready`, `adaptation_initialized`, `selected_models`, `supported_engines`, `engine_states` (`ready` / `lazy_uninitialized` / `unavailable`), and `error`. |
| `GET` | `/v1/models` | Lists loaded ClearML model provenance (`role`, `model_name`, `model_family`, `clearml_model_id`, `semantic_version`, `architecture`, `checkpoint_sha256`, `lifecycle_status`, `dataset_identifier`, `supported_engines`) and `data_dependency` status. |
| `POST` | `/v1/layouts/generate` | Generates a Konva `PosterDocumentOut` plus provenance, `candidate_templates`, `generation_metrics`, and `request_features`. Maps `ServiceNotReadyError → 503`, `InferenceExecutionError → 422`, unhandled → sanitized `500`. |
| `GET` | `/metrics` | Prometheus text exposition (mounted when `METRICS_ENABLED=true`). Optional Bearer auth via `METRICS_AUTH_TOKEN` (`hmac.compare_digest`). |
| `GET` | `/v1/monitoring/drift` | Returns current rolling-window PSI/KS drift snapshot and `grafana_cloud_push` status (`enabled`, `push_count`, `last_push_ok`, `last_error`). |
| `POST` | `/v1/monitoring/alert-webhook` | Receives Grafana Cloud Alerting webhooks (`Authorization: Bearer` or `X-Alert-Secret` matching `ALERT_WEBHOOK_SECRET`), ignores non-`"firing"` alerts, enforces cooldown (`ALERT_RETRAIN_COOLDOWN_SECONDS`), and dispatches `drift-detected` via GitHub `repository_dispatch`. |

---

## Startup Lifecycle & Model Loading

### Strict ClearML Selector Resolution (`inference_service/app/services/model_loader.py`)
Authenticates via `Task.set_credentials(..., store_conf_file=False)` without writing `clearml.conf` to disk. `_resolve_model_selector` enforces explicit model pinning with **no silent `"latest"` fallback**:

1. `*_MODEL_ID` (exact ClearML model ID) — highest precedence.
2. `*_MODEL_VERSION` (exact semantic version).
3. `*_LIFECYCLE_STAGE` (e.g. `production`) — must resolve unambiguously to a single model in ClearML.

Loaded models are verified against their SHA-256 bundle manifests:
- **`LayoutRetriever`**: Verifies schema columns and compacts `train_poster_dicts_` to 18 compatibility keys to minimize RAM.
- **`TemplateConditionedLayoutModel`**: Sets `torch.set_num_threads(1)` on CPU, validates `CONTENT_FEAT_DIM` (18) and `TEMPLATE_FEAT_DIM` (16), and switches to `.eval()` mode.

!!! note "Model Updates & Rollbacks"
    There is intentionally no runtime hot-reload endpoint. Models are swapped deterministically by updating `NEURAL_MODEL_ID` or `RETRIEVER_MODEL_ID` (automated by `.github/workflows/model-cd-promote.yml`) and redeploying the container.

### Lazy `elements.parquet` Loading (`inference_service/app/services/data_loader.py`)
To stay within low-memory container budgets (e.g. Render), `InferenceManager` only loads `elements.parquet` at startup if `DEFAULT_ENGINE=adaptation` or `EAGER_LOAD_ADAPTATION_DATA=true`. Otherwise, `adaptation` starts in `lazy_uninitialized` state and initializes safely on first request under `_adaptation_lock`.

When loading `elements.parquet`, `data_loader.py` follows strict, non-falling-back precedence:

1. Local cache (`ELEMENTS_PARQUET_PATH`)
2. Private AWS S3 (`S3_BUCKET_NAME` + `S3_OBJECT_KEY`, 2-thread `TransferConfig`)
3. Direct HTTPS URL (`ELEMENTS_PARQUET_URL`)
4. ClearML Dataset (`CLEARML_DATASET_ID` / `CLEARML_DATASET_NAME`)
5. `minidvc` snapshot (`MINIDVC_SNAPSHOT`)

Downloads write to a temporary file, verify `ELEMENTS_PARQUET_SHA256`, atomically swap via `os.replace`, stream in 32,768-row Parquet batches (`use_threads=False`), filter to `valid_poster_ids`, downcast 11 numeric columns to `float32`, cast `category_slug` to `category`, and trim memory (`gc.collect()`, Arrow pool release, `libc.malloc_trim(0)`).

---

## Inference Engines (`inference_service/app/services/inference_manager.py`)

### 1. `neural` Engine (Default)
1. Converts incoming `PosterRequestPayload` into a `PosterRequest` summary and retrieves top-k conditioning templates via `LayoutRetriever`.
2. Builds conditioning template slots (synthesized from `retriever.train_posters_` metadata if `elements.parquet` is not loaded).
3. Runs `TemplateConditionedLayoutModel` inside `torch.inference_mode()`.
4. Optionally refines predicted boxes with `NeuralLayoutRefiner` (`NEURAL_USE_REFINER=true`) to guarantee zero overlap and clean column alignment.
5. Validates and clamps geometry (`validate_and_normalize_geometry`), records Prometheus + drift observations, and emits Konva elements.

### 2. `adaptation` Engine
1. Lazily loads `elements.parquet` and initializes `LayoutAdapter` (returns `503` without silently falling back to `neural` if data is unavailable).
2. Runs Stage 3 hierarchical template decomposition, slot assignment, and HiGHS linear programming column packing across retrieved candidates.
3. Selects the best candidate, records metrics/drift, and emits Konva elements.

---

## Containerization & Running Locally

```bash
# Local development
PYTHONPATH=. .venv/bin/uvicorn inference_service.app.main:app \
  --host 0.0.0.0 --port 8001 --reload

# Docker Compose (from inference_service/)
cd inference_service && docker compose up --build
```

`inference_service/Dockerfile` uses `python:3.12-slim` with `libgomp1`, installs CPU-only PyTorch (`https://download.pytorch.org/whl/cpu`), runs as non-root `appuser` (UID `10001`), mounts named volumes `inference_data_cache` and `clearml_cache` in `inference_service/docker-compose.yml`, and configures a `/health/ready` healthcheck every 30s (`start_period: 45s`).

For Prometheus metrics, Grafana Cloud OTLP push, and PSI/KS drift details, see [Monitoring & Drift Detection](../mlops/monitoring-and-drift.md).
