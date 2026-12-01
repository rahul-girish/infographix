# Infographix

**Infographix** is an AI-powered scientific poster generation and MLOps platform built on **SciPostLayout v2** (7,855 posters, 192,657 valid elements, 676,383 spatial relations). It transforms researcher-provided content — titles, authors, sections, figures, tables, lists, and captions — into structured, editable, publication-grade scientific posters while operating a complete production MLOps loop: experiment tracking, versioned model registries, policy-gated governance, online data drift monitoring, human-in-the-loop (HITL) data collection, and automated cloud retraining.

---

## Platform Architecture at a Glance

```mermaid
flowchart LR
    UI["Frontend Web App<br/>React 19 + Konva + Zustand"] -->|REST /api/v1| BE["Backend API<br/>FastAPI + Governance + PDF"]
    BE -->|POST /v1/layouts/generate| INF["Inference Service<br/>FastAPI + PyTorch + Retriever"]
    BE -->|SQLAlchemy / Alembic| DB[("Supabase PostgreSQL<br/>generation_runs + 8 gov tables")]
    INF -->|Load SHA-256 bundles| CML["ClearML Cloud<br/>Native Model Registry"]
    INF -->|OTLP JSON /metrics| GRAF["Grafana Cloud<br/>Monitoring & PSI Drift Alerts"]
    GRAF -->|Alert Webhook| INF
    INF -->|repository_dispatch| GHA["GitHub Actions<br/>CI/CD & Retrain Trigger"]
    GHA -->|Start Job| ACA["Azure Container Apps Job<br/>retraining/retrain.py"]
    ACA -->|HITL Runs| DB
    ACA -->|Snapshots| DVC["minidvc<br/>.mydvc/ + Google Drive"]
    ACA -->|Register Candidate| CML
```

---

## Core Subsystems

| Subsystem | Location | Role |
| :--- | :--- | :--- |
| **Frontend Web App** | `frontend/` | Interactive poster creation form, Konva canvas editor, auto-save HITL telemetry, PNG/PDF export, and layout regeneration. |
| **Backend API & Governance** | `backend/` | FastAPI orchestration gateway, `generation_runs` telemetry persistence, PDF export, keepalive daemons, and the MLOps Governance Control Plane. |
| **Inference Service** | `inference_service/` | Standalone ML serving microservice loading SHA-256 verified ClearML bundles for `neural` and `adaptation` engines, Prometheus metrics, and online PSI/KS drift monitoring. |
| **Core ML Pipeline** | `src/` | Multi-table v2 feature engineering, `LayoutRetriever` (MMR), DBSCAN/clustering benchmarks, Stage A/B Neural Layout Model, Stage 3 HiGHS LP adaptation, and HTML/SVG/PDF renderers. |
| **Automated Retraining** | `retraining/` | Containerized Azure Container Apps Job that pulls `minidvc` snapshots, ingests approved Supabase HITL edits, trains with drift-aware oversampling, enforces quality gates, and registers candidates in ClearML. |
| **CI/CD & Monitoring** | `.github/workflows/`, `monitoring/` | Automated testing, candidate training, gated ClearML-to-Render CD promotion, Grafana dashboard (`grafana_dashboard.json`), and scheduled/drift-triggered retraining. |

---

## Quick Navigation

- **New to the project?** Start with the [Quickstart Guide](getting-started/quickstart.md) and [Configuration Reference](getting-started/configuration.md).
- **Understanding the system?** Read the [System Overview](architecture/overview.md) and [Database & Migrations](architecture/database.md).
- **Integrating or modifying services?** See [Backend API](services/backend-api.md), [Inference Service](services/inference-service.md), and [Frontend Web App](services/frontend.md).
- **Working on ML models?** Explore [Features & Data](ml-pipeline/features-and-data.md), [Retrieval & Clustering](ml-pipeline/retrieval-and-clustering.md), [Neural Layout Model](ml-pipeline/neural-layout.md), and [Adaptation & Rendering](ml-pipeline/adaptation-and-rendering.md).
- **Operating MLOps?** Check [Model Registry & Versioning](mlops/model-registry-versioning.md), [Governance Control Plane](mlops/governance.md), [Monitoring & Drift Detection](mlops/monitoring-and-drift.md), and [Retraining & CI/CD](mlops/retraining-and-cicd.md).
