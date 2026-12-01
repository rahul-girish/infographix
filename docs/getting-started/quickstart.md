# Quickstart

This guide walks through setting up the local development environment, running the three runtime tiers (**Inference Service**, **Backend API**, and **Frontend Web App**), and verifying everything with the test suite.

---

## Prerequisites

- **OS**: Ubuntu 24.04 (or Windows with WSL2 `wsl --install -d Ubuntu-24.04`)
- **Python**: 3.12+ and [`uv`](https://docs.astral.sh/uv/)
- **Node.js**: 20+ and `npm` (for `frontend/`)
- **System libraries**: `poppler-utils` (`pdftotext`, `pdfimages`) if running offline PDF feature extraction or Stage A dataset tests; `libgomp1` for PyTorch CPU inference.

```bash
sudo apt update && sudo apt install -y python3.12 poppler-utils
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## 1. Python Virtual Environment

Create and activate the project virtual environment at `.venv`:

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

To also build or preview this documentation site locally:

```bash
uv pip install -r requirements-docs.txt
mkdocs serve
```

---

## 2. Configure Credentials & Environment

Copy the example environment files for each service you intend to run locally:

```bash
cp inference_service/.env.example inference_service/.env
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env
```

At minimum for local end-to-end execution:

1. **ClearML Cloud** (required by `inference_service` to download registered model bundles):
   - Set `CLEARML_API_ACCESS_KEY` and `CLEARML_API_SECRET_KEY` in `inference_service/.env` (or run `.venv/bin/clearml-init` for CLI/training workflows).
   - Set explicit model selectors in `inference_service/.env` (e.g., `RETRIEVER_LIFECYCLE_STAGE=production`, `NEURAL_LIFECYCLE_STAGE=production`, or exact ClearML model IDs/versions).
2. **Backend API** (`backend/.env`):
   - Point `INFERENCE_SERVICE_URL=http://127.0.0.1:8001`.
   - Leave `DATABASE_URL` unset to use local SQLite (`backend/infographix_local.db`), or set your Supabase PostgreSQL URL.
   - For local governance testing without JWTs, set `GOV_AUTH_MODE=dev`.
3. **Frontend** (`frontend/.env`):
   - Set `VITE_API_BASE_URL=http://localhost:8000/api` (or match the port your backend is listening on; note `frontend/vite.config.ts` proxies `/api` to `http://localhost:10000` by default).

See the full [Configuration & Env Vars](configuration.md) reference for every variable.

---

## 3. Run the Database Migrations

Apply the Alembic migration (`001_governance_foundation`) to create `generation_runs`, the 8 governance tables, default seeded policies, and append-only audit triggers:

```bash
PYTHONPATH=. .venv/bin/alembic -c backend/alembic.ini upgrade head
```

---

## 4. Start All Three Services Locally

Open three terminals from the repository root:

=== "Terminal 1 — Inference Service (Port 8001)"

    ```bash
    PYTHONPATH=. .venv/bin/uvicorn inference_service.app.main:app \
      --host 0.0.0.0 --port 8001 --reload
    ```

    Verify readiness:
    ```bash
    curl http://127.0.0.1:8001/health/ready
    ```

=== "Terminal 2 — Backend API (Port 8000)"

    ```bash
    ./run_backend.sh
    # Equivalent to:
    # PYTHONPATH=. .venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
    ```

    Open interactive OpenAPI docs at `http://127.0.0.1:8000/docs` or verify:
    ```bash
    curl http://127.0.0.1:8000/api/v1/health
    ```

=== "Terminal 3 — Frontend Web App (Port 5173)"

    ```bash
    cd frontend
    npm install
    npm run dev
    ```

    Open the poster studio at `http://localhost:5173`.

!!! tip "Windows WSL2 Helper Scripts"
    `run_backend.ps1`, `run_backend.bat`, `run_frontend.ps1`, and `run_frontend.bat` wrap the WSL2 Ubuntu-24.04 launch commands for Windows developers.

---

## 5. Run Core Tests

```bash
# Backend & Governance tests (uses isolated temp SQLite + mocked ClearML/Inference)
PYTHONPATH=. .venv/bin/pytest backend/tests

# Inference service & Prometheus/drift tests
PYTHONPATH=. .venv/bin/pytest inference_service/tests

# Retraining pipeline tests
PYTHONPATH=. .venv/bin/pytest retraining/test_retrain.py

# Feature pipeline & Phase 3 model versioning tests
PYTHONPATH=. .venv/bin/pytest tests/
```

See the [Testing Guide](../operations/testing.md) for the complete matrix including Stage A/B/3 ML tests.

---

## 6. Optional: Download SciPostLayout v2 Dataset (ML Training)

Only required if you are running feature extraction or training locally (~66 GB free disk space):

```bash
uv pip install huggingface_hub
mkdir -p data/raw/scipostlayout data/interim
hf download omron-sinicx/scipostlayout_v2 --repo-type dataset --local-dir data/raw/scipostlayout
unzip data/raw/scipostlayout/scipostlayout.zip -d data/interim/scipostlayout
```

Alternatively, pull pre-processed feature Parquets via `minidvc` (`v3` snapshot). See [Features & Data](../ml-pipeline/features-and-data.md).
