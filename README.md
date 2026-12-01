# Infographix

**AI-Powered Scientific Poster Generation & Production MLOps Platform**  
Built on **SciPostLayout v2** (7,855 posters, 192,657 valid elements, 676,383 spatial relations), Infographix transforms researcher-provided text, figures, tables, lists, and captions into structured, editable scientific posters backed by an end-to-end MLOps lifecycle: ClearML model registry, policy-gated governance, Prometheus + Grafana Cloud drift monitoring, Supabase HITL data collection, and automated Azure Container Apps retraining.

---

## Documentation

Full technical and MLOps documentation is maintained with **MkDocs Material** in [`docs/`](docs/) and configured in [`mkdocs.yml`](mkdocs.yml).

```bash
# Preview the documentation site locally
uv pip install -r requirements-docs.txt
.venv/bin/mkdocs serve
```

Key sections:
- **[Quickstart](docs/getting-started/quickstart.md)** & **[Configuration Reference](docs/getting-started/configuration.md)**
- **[System Overview](docs/architecture/overview.md)** & **[Database & Migrations](docs/architecture/database.md)**
- **[Backend API](docs/services/backend-api.md)**, **[Inference Service](docs/services/inference-service.md)**, & **[Frontend Web App](docs/services/frontend.md)**
- **[ML Pipeline](docs/ml-pipeline/features-and-data.md)** (Features, Retrieval & Clustering, Neural Layout Model, Stage 3 Adaptation & Rendering)
- **[MLOps](docs/mlops/governance.md)** (ClearML Registry & Phase 3 Versioning, Governance Control Plane, Monitoring & Drift, Automated Retraining & CI/CD)
- **[Deployment Guide](docs/operations/deployment.md)** & **[Testing Guide](docs/operations/testing.md)**

---

## Architecture Overview

| Component | Directory | Stack & Responsibility |
| :--- | :--- | :--- |
| **Frontend Web App** | `frontend/` | React 19, TypeScript, Vite 8, Tailwind CSS v4, Konva (`react-konva`), Zustand — interactive poster studio, auto-saving HITL editor, PNG/PDF export. |
| **Backend API & Governance** | `backend/` | FastAPI, SQLAlchemy 2.0, Alembic (Supabase PostgreSQL / SQLite) — `/api/v1/generate`, `/runs`, `/export/pdf`, and the RBAC/policy-gated `/api/v1/governance/*` control plane. |
| **Inference Service** | `inference_service/` | Standalone FastAPI + CPU PyTorch service — loads SHA-256 verified ClearML bundles (`neural` & `adaptation` engines), Prometheus `/metrics`, online PSI/KS drift monitoring, Grafana Cloud OTLP push, and alert webhook bridge. |
| **Core ML Library** | `src/` | Multi-table v2 feature pipeline, `LayoutRetriever` (MMR), DBSCAN benchmarks, Set Transformer + Cross-Attention `TemplateConditionedLayoutModel`, `NeuralLayoutRefiner`, HiGHS LP `LayoutAdapter`, HTML/SVG/PDF renderers, and ClearML/Phase 3 registry tools. |
| **Automated Retraining** | `retraining/` | Containerized Azure Container Apps Job — pulls `minidvc` snapshots (`.mydvc/`), ingests approved Supabase HITL runs into `train`, runs drift-aware oversampling + neural training, enforces quality gates, and registers candidates in ClearML. |
| **CI/CD & Monitoring** | `.github/workflows/`, `monitoring/` | Automated testing (`model-ci.yml`), candidate training (`model-train-register.yml`), gated Render CD (`model-cd-promote.yml`), 6-hour/drift-triggered retraining (`automated-retrain-trigger.yml`), Grafana dashboard (`monitoring/grafana_dashboard.json`), and MkDocs Pages deployment (`docs.yml`). |

---

## Quickstart (Local Development)

### 1. Environment Setup (Ubuntu 24.04 / WSL2)

```bash
sudo apt update && sudo apt install -y python3.12 poppler-utils
curl -LsSf https://astral.sh/uv/install.sh | sh

uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2. Configure & Migrate

```bash
cp inference_service/.env.example inference_service/.env
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env

PYTHONPATH=. .venv/bin/alembic -c backend/alembic.ini upgrade head
```

### 3. Run All Services

```bash
# Terminal 1 — Inference Service (:8001)
PYTHONPATH=. .venv/bin/uvicorn inference_service.app.main:app --host 0.0.0.0 --port 8001 --reload

# Terminal 2 — Backend API (:8000)
./run_backend.sh

# Terminal 3 — Frontend Web App (:5173)
cd frontend && npm install && npm run dev
```

### 4. Run Tests

```bash
PYTHONPATH=. .venv/bin/pytest backend/tests inference_service/tests retraining/test_retrain.py tests/
```

See [docs/getting-started/quickstart.md](docs/getting-started/quickstart.md) and [docs/operations/testing.md](docs/operations/testing.md) for complete setup, dataset download, and testing instructions.
