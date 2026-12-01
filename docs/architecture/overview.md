# System Overview

Infographix decouples **interactive web orchestration**, **ML layout inference**, **governance & telemetry persistence**, and **cloud retraining** into independently deployable services backed by a shared ML core library (`src/`).

---

## High-Level Request & MLOps Flow

```mermaid
sequenceDiagram
    actor User
    participant FE as Frontend (React + Konva)
    participant BE as Backend API (:8000)
    participant DB as Supabase PostgreSQL
    participant INF as Inference Service (:8001)
    participant GRAF as Grafana Cloud

    User->>FE: Author blocks + upload figures
    FE->>BE: POST /api/v1/generate
    Note over BE: Strip base64 imageDataUrl<br/>before forwarding
    BE->>INF: POST /v1/layouts/generate
    INF->>INF: LayoutRetriever (MMR) +<br/>Neural Model / LayoutAdapter
    INF-->>INF: Update Prometheus metrics<br/>& Online PSI/KS Drift Monitor
    INF-->>BE: Konva layout + provenance + metrics
    Note over BE: Re-attach base64 images<br/>Sanitize DB copy & save GenerationRun
    BE->>DB: INSERT generation_runs
    BE-->>FE: GenerationRunOut (with images)
    User->>FE: Edit canvas / rate / export PDF
    FE->>BE: PATCH /api/v1/runs/{id} (800ms debounce)
    BE->>DB: UPDATE edited_layout, was_edited=True
    INF-->>GRAF: Periodic OTLP JSON metrics push (15s)
```

---

## Separation of Concerns

### 1. Frontend Web App (`frontend/`)
- Single-page React 19 + TypeScript application using **Konva (`react-konva`)** for interactive 2D poster editing, **Zustand** for draft/editor state (with 50-step undo/redo and `localStorage` persistence), and **Tailwind CSS v4**.
- Never communicates directly with `inference_service` or the database; all API traffic flows through `backend` (`/api/v1/*`).

### 2. Backend API & Governance Control Plane (`backend/`)
- **Orchestration Gateway**: Receives user poster requests, strips heavy inline base64 images before calling `inference_service`, re-attaches them to returned figure slots, persists `GenerationRun` rows (without inline image bloat), and exposes HITL editing (`PATCH /runs/{id}`), training data export (`GET /runs/export/training-data`), and 150 DPI PDF conversion (`POST /export/pdf`).
- **No Local ML Fallback**: `backend/app/services/layout_pipeline.py` is a pure HTTP client to `INFERENCE_SERVICE_URL`. This keeps the backend container slim (no PyTorch or Parquet dependencies).
- **Governance Control Plane** (`backend/app/governance/`): Enforces RBAC, 8 configurable policy gates, human-in-the-loop separation-of-duties approval workflows, shadow regression comparison, drift event tracking, and a DB-trigger-protected append-only audit ledger over ClearML models and `minidvc` datasets.

### 3. Standalone Inference Service (`inference_service/`)
- Dedicated CPU-optimized PyTorch + FastAPI microservice.
- Loads SHA-256 verified `poster_layout_retriever` and `poster_layout_generator` bundles from **ClearML Cloud** using strict, unambiguous selectors (no silent `"latest"` fallback).
- Supports two layout engines:
  - **`neural`** (default): `LayoutRetriever` → `TemplateConditionedLayoutModel` → `NeuralLayoutRefiner` → geometry clamping. Defers loading `elements.parquet` to keep memory footprint low.
  - **`adaptation`**: `LayoutRetriever` → lazy-loaded `elements.parquet` → Stage 3 `LayoutAdapter` (HiGHS LP constraint optimization).
- Hosts Prometheus instrumentation (`/metrics`), online PSI/KS drift detection (`/v1/monitoring/drift`), a zero-dependency **Grafana Cloud OTLP pusher**, and an alert webhook bridge (`/v1/monitoring/alert-webhook`) that dispatches GitHub Actions retraining jobs.

### 4. Core ML Library (`src/`)
Shared Python package imported by training scripts, `inference_service`, `retraining`, and governance adapters:

- `src/schemas/` — Canonical COCO (`coco.py`) and editable `PosterDocument` (`layout_document.py`) schemas.
- `src/features/` — Modular v2 multi-table feature engineering (`posters.parquet`, `elements.parquet`, `relations.parquet`), PyMuPDF leak-free PDF content extraction, visual style features, and runtime request schema.
- `src/clustering/` & `src/models/` — DBSCAN/K-Means/Agglomerative clustering benchmarks and `LayoutRetriever` (group-normalized weighted retrieval + MMR diversity reranking).
- `src/neural_layout/` — Anti-leakage Stage A dataset, Set Transformer + Cross-Attention Stage B model, 9-term multi-task loss, `NeuralLayoutRefiner`, ClearML trainer, and evaluator.
- `src/adaptation/` & `src/rendering/` — Hierarchical template decomposition, HiGHS LP vertical column optimizer, and HTML/SVG/PDF renderers.
- `src/registry/` — ClearML Native Model Registry (`clearml_registry.py`) and Phase 3 SemVer + Quality Gates (`model_versioning.py`).

### 5. Automated Retraining & CI/CD (`retraining/`, `.github/workflows/`, `.mydvc/`)
- **Data Versioning**: Custom `minidvc` content-addressed store (`.mydvc/`) backed by Google Drive (`v0` raw splits → `v1`–`v3` processed features → auto-incremented `vN` on HITL ingestion).
- **Retraining Loop**: Triggered on a 6-hour schedule (when unconsumed Supabase HITL runs reach threshold `100`), on Grafana `drift-detected` webhook dispatch, or manually via `workflow_dispatch`. Runs in an **Azure Container Apps Job** (`infographix-retrain-job`), gates candidates on validation IoU/overlap/column accuracy, registers passing models in ClearML, and only marks Supabase runs consumed after passing gates.

---

## Repository Directory Map

```text
infographix/
├── backend/                # FastAPI gateway, Alembic migrations, Governance module, tests
├── configs/                # Feature pipeline YAML configuration (pipeline.yaml)
├── docs/                   # MkDocs documentation source (this site)
├── frontend/               # React 19 + Vite + Konva + Zustand web studio
├── inference_service/      # Standalone ML serving FastAPI service, metrics, drift monitor
├── monitoring/             # Grafana Cloud dashboard JSON
├── notebooks/              # EDA, feature engineering, neural training & evaluation notebooks
├── retraining/             # Azure Container Apps retraining job, Supabase ingest, trigger CLI
├── scripts/                # CLI utilities (feature pipeline, training, Phase 3 versioning, drift sim)
├── src/                    # Shared ML library (features, retrieval, neural_layout, adaptation, registry)
├── tests/                  # Unit tests for features & Phase 3 model versioning
├── .github/workflows/      # model-ci, model-train-register, model-cd-promote, automated-retrain-trigger, docs
├── .mydvc/                 # minidvc project config & dataset manifests (v0..v3)
├── docker-compose.yml      # Local Docker Compose for backend
├── mkdocs.yml              # MkDocs Material configuration
└── requirements.txt        # Full Python environment dependencies
```
