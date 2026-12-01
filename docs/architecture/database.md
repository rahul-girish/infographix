# Database & Migrations

Infographix uses **SQLAlchemy 2.0** (`DeclarativeBase`) and **Alembic** migrations supporting both **Supabase PostgreSQL** (production, with native `JSONB` columns and connection pooling) and **SQLite** (local development & isolated pytest runs, with `PRAGMA foreign_keys=ON`).

---

## Engine Configuration (`backend/app/db/session.py`)

- **PostgreSQL (Supabase)**: `pool_pre_ping=True`, `pool_size=10`, `max_overflow=20`. Structured JSON columns use `JSON().with_variant(JSONB, "postgresql")`.
- **SQLite**: `connect_args={"check_same_thread": False}` with a `connect` event listener that enforces `PRAGMA foreign_keys=ON`.
- **Keepalive**: `DatabaseKeepAlive` (`backend/app/services/keepalive.py`) executes `SELECT id FROM generation_runs LIMIT 1` every 24 hours on non-SQLite databases to prevent Supabase free-tier auto-pausing.

---

## Entity Relationship Diagram

```mermaid
erDiagram
    generation_runs {
        uuid id PK
        datetime created_at
        string engine
        string model_version
        boolean was_edited
        int feedback_rating
    }
    governed_datasets {
        uuid id PK
        string dataset_name
        string dataset_version
        string source_type
        string storage_system
        string checksum_sha256
        uuid parent_dataset_id FK
    }
    governed_models {
        uuid id PK
        string clearml_model_id UK
        string model_family
        string semantic_version
        uuid dataset_id FK
        string checkpoint_sha256
        string lifecycle_status
        boolean was_ever_production
        string compliance_status
        string drift_status
    }
    approval_requests {
        uuid id PK
        uuid model_id FK
        uuid baseline_model_id FK
        string target_stage
        string request_type
        string status
        string requested_by
        boolean automated_check_passed
    }
    approval_decisions {
        uuid id PK
        uuid request_id FK
        string decision
        string decided_by
        string decided_role
    }
    drift_events {
        uuid id PK
        string monitoring_run_id UK
        uuid model_id FK
        uuid dataset_id FK
        string drift_status
        boolean is_mock
    }
    governance_policies {
        uuid id PK
        string policy_key UK
        string model_family
        string enforcement_mode
        boolean is_enabled
    }
    governance_role_assignments {
        uuid id PK
        string actor_id UK
        string role
        boolean is_active
    }
    audit_events {
        uuid id PK
        datetime timestamp
        string actor_id
        string action
        string entity_type
        string entity_id
        string outcome
        string correlation_id
    }

    governed_datasets ||--o{ governed_datasets : "parent_dataset_id"
    governed_datasets ||--o{ governed_models : "dataset_id (RESTRICT)"
    governed_models ||--o{ approval_requests : "model_id (CASCADE)"
    governed_models ||--o{ approval_requests : "baseline_model_id (SET NULL)"
    approval_requests ||--o{ approval_decisions : "request_id (CASCADE)"
    governed_models ||--o{ drift_events : "model_id (CASCADE)"
    governed_datasets ||--o{ drift_events : "dataset_id (SET NULL)"
```

---

## Table Reference

### 1. `generation_runs` (`backend/app/models/generation_run.py`)
Stores every poster generation request, model output, human-in-the-loop (HITL) edit, export record, and user rating. Inline base64 `imageDataUrl` strings are stripped before persistence to keep row payloads compact.

| Column | Type | Notes |
| :--- | :--- | :--- |
| `id` | `UUID` (PK) | Run identifier. |
| `created_at` / `updated_at` | `DateTime` | `created_at` is indexed for recent-runs queries. |
| `title`, `authors`, `orientation` | `String` | Poster metadata. |
| `engine`, `model_name`, `model_version` | `String` | Execution engine (`neural` or `adaptation`) and model provenance. |
| `retrieved_template_id` | `String` | Top-1 retrieved SciPostLayout template ID. |
| `candidate_templates` | `JSONB` | Top-k MMR candidates returned by `LayoutRetriever`. |
| `generation_metrics` | `JSONB` | Quality metrics + `clearml_model_id`, `retriever_model_id`, `retriever_version`. |
| `input_payload`, `request_features` | `JSONB` | Sanitized user request and extracted `PosterRequest` summary features. |
| `generated_layout`, `edited_layout` | `JSONB` | Raw model output and HITL edited Konva document (with `bboxNorm`). |
| `was_edited` | `Boolean` (indexed) | `True` once user saves canvas edits via `PATCH /api/v1/runs/{run_id}`. |
| `exported_formats` | `JSONB` | List of formats exported (`png`, `pdf`, `svg`). |
| `feedback_rating`, `feedback_notes` | `Integer`, `Text` | Optional 1–5 star rating and qualitative notes. |

### 2. Retraining Tracking Table (`retraining_consumed_runs`)
Created idempotently by `retraining/supabase_ingest.py` in the same Supabase database. Records `run_id` values that have already been ingested into a passing retrained model so subsequent retraining runs never duplicate or prematurely consume HITL runs.

### 3. Governance Tables (`backend/app/governance/models.py`)

| Table | Purpose & Key Constraints |
| :--- | :--- |
| `governed_datasets` | Versioned dataset catalog. Unique `(dataset_name, dataset_version)`. Tracks `source_type` (`scipostlayout`, `hitl_export`, `hybrid`, `mock`), `storage_system` (`minidvc`, `s3`, `clearml_dataset`, `local`), `checksum_sha256`, `split_config`, `quality_summary`, and lineage via self-FK `parent_dataset_id`. |
| `governed_models` | Registered models governed across `candidate` → `staging` → `production` → `archived`. Unique `clearml_model_id` and `(model_family, semantic_version)`. FK `dataset_id` uses `ON DELETE RESTRICT`. Tracks `was_ever_production`, `compliance_status`, `drift_status`, immutable provenance (`checkpoint_sha256`, `clearml_training_task_id`, `git_commit`), and mutable metadata (`owner`, `description`, `tags`). |
| `governance_policies` | Configurable policy rules. Unique `policy_key`. Supports global (`model_family IS NULL`) or family-scoped rules with `enforcement_mode` (`blocking` or `warning`) and JSON `config`. |
| `approval_requests` | Promotion and rollback approval requests (`pending`, `approved`, `executed`, `rejected`, `cancelled`, `invalidated`). Stores `automated_check_passed`, `automated_check_summary`, and `shadow_comparison_report`. |
| `approval_decisions` | Reviewer decisions (`approved`, `rejected`) linked to `approval_requests` (`ON DELETE CASCADE`), enforcing separation of duties. |
| `drift_events` | Idempotent (`monitoring_run_id` unique) drift records tied to a governed model and optional dataset, recording `drift_status`, `drift_metrics`, `threshold_config`, and `policy_action_taken`. |
| `governance_role_assignments` | Persisted RBAC role overrides per `actor_id` (unique) with soft-revocation (`is_active`). |
| `audit_events` | **Append-only** immutable ledger with zero foreign keys. Protected at both the SQLAlchemy ORM layer (`before_update`, `before_delete`, `Session.do_orm_execute`) and the database trigger layer. |

---

## Alembic Migrations

Configuration lives in `backend/alembic.ini` and `backend/alembic/env.py` (which defaults `sqlalchemy.url` to `settings.DATABASE_URL`).

```bash
# Apply all migrations
PYTHONPATH=. .venv/bin/alembic -c backend/alembic.ini upgrade head

# Check current revision
PYTHONPATH=. .venv/bin/alembic -c backend/alembic.ini current

# Roll back governance tables (preserves generation_runs)
PYTHONPATH=. .venv/bin/alembic -c backend/alembic.ini downgrade base
```

### Revision `001_governance_foundation`
1. Idempotently creates `generation_runs` (if absent) and all 8 governance tables.
2. Seeds the 8 default `governance_policies`.
3. Installs database-level immutability triggers on `audit_events`:
   - **PostgreSQL**: `prevent_audit_events_mutation()` + `trg_audit_events_append_only` (`BEFORE UPDATE OR DELETE`).
   - **SQLite**: `trg_audit_events_no_update` and `trg_audit_events_no_delete`.
