# Testing Guide

Infographix maintains isolated unit and integration test suites across every subsystem. All core CI tests run offline using temporary SQLite databases, mocked ClearML/S3/Render endpoints, and synthetic poster fixtures.

---

## Quick Test Matrix

Run all commands from the repository root with `PYTHONPATH=.` and the `.venv` virtual environment activated.

| Subsystem | Command | What It Verifies |
| :--- | :--- | :--- |
| **Backend & Governance** | `PYTHONPATH=. .venv/bin/pytest backend/tests` | 16 tests covering `/api/v1/health`, `/generate`, `/runs`, HITL edits, JSONL training export, PDF export, keepalive daemons, RBAC, HS256 JWT, 8 policies, lifecycle FSM, shadow regression blocking, audit immutability triggers, `.mydvc` ingest, and Alembic `upgrade`/`downgrade`. |
| **Inference Service** | `PYTHONPATH=. .venv/bin/pytest inference_service/tests` | 29 tests (`test_inference_service.py` + `test_prometheus_metrics.py`) covering ClearML bundle checksum verification, `neural` & `adaptation` engines, lazy `elements.parquet` S3/cache loading, geometry clamping, Prometheus `/metrics`, online PSI/KS drift alerts, Grafana OTLP serialization, and alert-webhook GitHub dispatch cooldown. |
| **Retraining Pipeline** | `PYTHONPATH=. .venv/bin/pytest retraining/test_retrain.py` | Patch SemVer auto-bumping, train-only drift-aware oversampling (never touching `dev`/`test`), quality gate pass/reject, Supabase HITL ingestion + decorative role filtering + delayed consumption + `minidvc` snapshot/push. |
| **Features & Phase 3 Versioning** | `PYTHONPATH=. .venv/bin/pytest tests/` | Feature pipeline helpers, poster/relation/schema/validation tests (`tests/features/`), and Phase 3 SemVer/quality-gate/governance-client tests (`tests/test_model_versioning_phase3.py`). |
| **Core ML Pipeline (`src/`)** | `PYTHONPATH=. .venv/bin/python -m unittest src/test_clearml_registry.py src/test_stage3_pipeline.py src/test_neural_model_stage_b.py` | ClearML registry bundle verification, Stage 3 HiGHS LP layout adaptation, and Stage B neural model forward/loss/refiner behavior. |
| **Frontend Lint & Build** | `cd frontend && npm run lint && npm run build` | ESLint rules, TypeScript `tsc -b` type-checking, and Vite production bundle build. |
| **Documentation Build** | `.venv/bin/mkdocs build --strict` | Validates all Markdown links, anchors, YAML config, and navigation entries with zero warnings. |

---

## Additional ML Verification Suites

The following `src/test_*.py` modules test additional ML stages (some require local SciPostLayout data or `poppler-utils`):

- `src/test_v2_pipeline.py` — End-to-end v2 feature pipeline verification
- `src/test_coco_dbscan.py` — COCO schema & DBSCAN clustering checks
- `src/test_dataset_stage_a.py` — Stage A anti-leakage dataset checks (`pdftotext`/`pdfimages`)
- `src/test_postprocess.py` — `NeuralLayoutRefiner` zero-overlap & alignment checks
- `src/test_model_registry.py` — Legacy local registry compatibility check

---

## CI Coverage (`.github/workflows/model-ci.yml`)

Every pull request and push to `main` automatically runs:

1. `tests/features`
2. `src/test_clearml_registry.py`
3. `src/test_stage3_pipeline.py`
4. `inference_service/tests/test_inference_service.py`
5. `src/test_model_registry.py`
6. `src/test_neural_model_stage_b.py`
7. Docker Buildx verification of `inference_service/Dockerfile`
