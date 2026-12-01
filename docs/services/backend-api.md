# Backend API

The Backend API (`backend/`) is a FastAPI v2.0.0 orchestration gateway responsible for delegating layout generation to the standalone [Inference Service](inference-service.md), persisting `GenerationRun` HITL telemetry, converting poster canvases to PDF, and hosting the [Governance Control Plane](../mlops/governance.md).

---

## Application Setup (`backend/app/main.py`)

- **Interactive Docs**: Swagger UI at `/docs`, ReDoc at `/redoc`, root discovery at `GET /`.
- **Dual Prefix Mounting**: The v1 router (`backend/app/api/v1/router.py`) is mounted at both `/api/v1` (`API_V1_STR`) and `/api` for compatibility.
- **CORS**: `CORSMiddleware` configured via `CORS_ORIGINS` (`allow_credentials=True`, `allow_methods=["*"]`, `allow_headers=["*"]`).
- **Structured Governance Errors**: `GovernanceError` and `/governance` `RequestValidationError` responses return a uniform JSON envelope:
  ```json
  {
    "error": {
      "code": "PERMISSION_DENIED",
      "message": "Human-readable message",
      "details": {},
      "correlation_id": "uuid4"
    }
  }
  ```
- **Startup Lifespan**: Ensures tables exist (`Base.metadata.create_all`), seeds the 8 default governance policies when `GOV_SEED_DEFAULT_POLICIES=True`, and configures background keepalive tasks (`PeerKeepAlive` and `DatabaseKeepAlive`).

---

## Core API v1 Endpoints

All endpoints below are available under `/api/v1` (and `/api`). For the 27 governance endpoints under `/api/v1/governance/*`, see [Governance Control Plane](../mlops/governance.md).

### Health

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Runs `SELECT 1` on the database and probes `GET {INFERENCE_SERVICE_URL}/health/ready`. Returns `status: "healthy"` or `"degraded"`, `database`, `inference_service`, and `version: "2.0.0"`. |

### Generation & MLOps Telemetry (`backend/app/api/v1/generation.py`)

| Method | Path | Status | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/generate` | `201` | Generates a poster layout via `inference_service`, persists a sanitized `GenerationRun`, and returns the full poster with client figures re-attached. |
| `GET` | `/api/v1/runs` | `200` | Lists recent runs ordered by `created_at DESC`. Query params: `limit` (`1..200`, default `25`), `edited_only` (`bool`). |
| `GET` | `/api/v1/runs/{run_id}` | `200` | Fetches a single run by UUID. Returns `edited_layout` if present, otherwise `generated_layout`. |
| `PATCH` | `/api/v1/runs/{run_id}` | `200` | Saves HITL `editedLayout` (sets `was_edited=True`, strips inline data URLs, recomputes `bboxNorm`), appends `exportedFormat` (`png`/`pdf`/`svg`), and updates `feedbackRating` (`1..5`) / `feedbackNotes`. |
| `GET` | `/api/v1/runs/export/training-data` | `200` | Exports `(input_payload, request_features, generated_layout, edited_layout, feedback_*)` pairs. Query params: `format` (`jsonl` default or `json`), `edited_only` (`bool`), `limit` (`1..5000`, default `500`). |
| `POST` | `/api/v1/export/pdf` | `200` | Converts a canvas PNG `imageDataUrl` into a 150 DPI single-page `application/pdf` attachment via Pillow and records `"pdf"` in `run.exported_formats` if `runId` is provided. |

---

## Request & Response Schemas (`backend/app/schemas/poster.py`)

### `POST /api/v1/generate` (`PosterGenerateRequest`)

```json
{
  "title": "Neural Layout Synthesis for Scientific Posters",
  "authors": "A. Researcher, B. Collaborator",
  "affiliations": "Department of Computer Science",
  "orientation": "landscape",
  "canvasWidth": 1920,
  "canvasHeight": 1080,
  "preferredColumns": 3,
  "accentColor": "#2563EB",
  "background": "#FFFFFF",
  "engine": "neural",
  "blocks": [
    {
      "id": "blk-1",
      "type": "section",
      "heading": "Introduction",
      "text": "Scientific posters distill dense papers into visual narratives...",
      "priority": 1.0
    },
    {
      "id": "blk-2",
      "type": "figure",
      "caption": "Figure 1: System architecture overview.",
      "imageDataUrl": "data:image/png;base64,...",
      "aspectRatio": 1.6,
      "priority": 1.2
    }
  ]
}
```

- **Supported `ContentBlockInput.type` values**: `section`, `text`, `figure`, `table`, `list`, `caption`.
- **Constraints**: `aspectRatio` (`0.2..5.0`), `tableRows` (`1..20`), `tableCols` (`1..12`), `preferredColumns` (`1..4`), `priority` (`0.1..2.0`), `engine` (`adaptation` or `neural`).

### `GenerationRunOut`
Returns run metadata (`id`, `createdAt`, `updatedAt`, `engine`, `modelName`, `modelVersion`, `retrievedTemplateId`, `candidateTemplates`, `generationMetrics`, `wasEdited`, `exportedFormats`, `feedbackRating`, `feedbackNotes`) plus the Konva-compatible `poster` document (`PosterDocumentSchema`, where each `PosterElementSchema` carries MLOps provenance fields `sourceBlockId`, `semanticRole`, and `bboxNorm`).

---

## Internal Services

### `LayoutPipelineService` (`backend/app/services/layout_pipeline.py`)
- **Pure HTTP Delegation (No Local Fallback)**: Calls `POST {INFERENCE_SERVICE_URL}/v1/layouts/generate` with `timeout=INFERENCE_TIMEOUT_SECONDS` (default `120s`).
  - Missing `INFERENCE_SERVICE_URL` → `HTTP 503 Service Unavailable`.
  - Timeout → `HTTP 504 Gateway Timeout`.
  - Connection error → `HTTP 502 Bad Gateway`.
  - Upstream `400`, `422`, `503` are passed through; other `>=400` map to `502`.
- **Base64 Image Stripping & Re-Attachment**:
  1. Strips `imageDataUrl` from blocks before sending the request to `inference_service` (saving bandwidth and memory).
  2. Persists sanitized `input_payload` and `generated_layout` (no base64 blobs in PostgreSQL).
  3. Re-attaches original `imageDataUrl` onto returned elements where `semanticRole == "figure"` (setting `type: "image"`, `imageFit: "contain"`) and removes matching `semanticRole == "figure_label"` placeholders before returning to the frontend.
- **Provenance Enrichment**: Copies `clearml_model_id`, `retriever_model_id`, and `retriever_version` from the inference response into `generationMetrics`.

### `pdf_export_service.py` & `keepalive.py`
- `export_canvas_png_to_pdf(image_data_url)` decodes the PNG data URL with Pillow, converts to RGB, and serializes a single-page PDF at `150.0` DPI.
- `PeerKeepAlive` pings `{INFERENCE_SERVICE_URL}/health/live` every `KEEPALIVE_INTERVAL_SECONDS` (default `600s`) to prevent free-tier spin-down; `DatabaseKeepAlive` runs a lightweight query every `DB_KEEPALIVE_INTERVAL_SECONDS` (default `86400s`) to prevent Supabase auto-pause.

---

## Running Locally & in Docker

```bash
# Local development
./run_backend.sh

# Docker Compose (repo root)
docker compose up --build
```

`backend/Dockerfile` builds a non-root (`appuser`, UID `10001`) `python:3.12-slim` image with `libpq-dev`, strips tests and `.env*`, exposes `8000`, and starts `uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}`.
