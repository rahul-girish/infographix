# Governance Control Plane

The MLOps Governance Control Plane (`backend/app/governance/`) is a policy-driven, audit-logged control plane layered over the ClearML Native Model Registry and `minidvc` dataset manifests. It enforces RBAC, separation of duties, shadow regression comparisons, drift-aware promotion blocks, and an immutable audit ledger.

---

## Authentication & RBAC (`auth.py`, `constants.py`, `services/rbac_service.py`)

### Authentication Precedence (`get_current_actor`)
1. **Scoped Service Token**: `X-Governance-Token` or `Authorization: Bearer <token>` matched against `GOV_SERVICE_TOKENS` using `hmac.compare_digest`.
2. **HS256 Bearer JWT**: Verified using stdlib HMAC-SHA256 (`GOV_JWT_SECRET`, optional `GOV_JWT_AUDIENCE`; validates `alg=HS256`, signature, `exp`, `nbf`, `aud`, `sub`). Role is resolved from `governance_role_assignments` in the DB first, then the JWT `gov_role`/`role` claim, defaulting to `viewer`.
3. **Dev Headers (non-production only)**: `X-Actor-Id` and `X-Actor-Role` accepted **only** when `GOV_AUTH_MODE=dev`. Default `GOV_AUTH_MODE=strict` is fail-closed.

Every request carries or generates an `X-Correlation-Id` (UUID4) propagated to all audit entries and error responses.

### Roles & Permissions

| Role | Permissions |
| :--- | :--- |
| `viewer` | `governance:read` |
| `ml_engineer` | `governance:read`, `dataset:write`, `model:register`, `model:update_metadata`, `model:promote_staging`, `model:archive_non_prod`, `approval:request`, `drift:record` |
| `reviewer` | `governance:read`, `approval:decide` |
| `admin` | All permissions above + `model:promote_production`, `model:rollback`, `model:archive_production`, `model:demote_production`, `policy:write`, `rbac:manage` |

Every denied permission check is recorded in `audit_events` (`action="auth.access_denied"`, `outcome="denied"`) via an isolated session (`AuditService.record_isolated`) before returning `403 PERMISSION_DENIED`.

---

## Model Lifecycle State Machine (`services/model_service.py`)

```mermaid
stateDiagram-v2
    [*] --> candidate : POST /models
    candidate --> staging : promote-staging (policy gates)
    candidate --> archived : archive
    staging --> production : promote-production (approved + shadow check)
    staging --> archived : archive
    production --> staging : demote-staging (admin)
    production --> archived : archive (admin)
    archived --> production : rollback (was_ever_production + SHA-256 + approval/override)
```

Key lifecycle invariants:
- **Single Active Stage**: Promoting a model to `staging` or `production` automatically archives the previous active model in the same `model_family` when uniqueness is enabled.
- **Rollback Safety**: Only models with `was_ever_production=True` and a valid 64-char SHA-256 can be rolled back from `archived` to `production`, requiring either an approved rollback request or admin `emergency_override=True`.
- **Atomic ClearML Sync**: `_commit_with_clearml_sync` wraps ClearML lifecycle tag updates with compensating rollback if the ClearML API call fails.
- **Provenance Immutability**: `PATCH /models/{id}` only permits editing `owner`, `description`, and `tags` — never checksums, dataset lineage, or metrics.

---

## Default Seeded Policies (`constants.py`, `services/policy_service.py`)

Eight policies are seeded automatically by Alembic (`001_governance_foundation`) and app startup (`GOV_SEED_DEFAULT_POLICIES=True`):

| Policy Key | Scope | Enforcement | Rule Summary |
| :--- | :--- | :--- | :--- |
| `require_dataset_lineage` | Global | `blocking` | Requires linked `dataset_id` (legacy fallback for `0.1.0`). |
| `require_artifact_integrity` | Global | `blocking` | Requires 64-char SHA-256 + ClearML bundle checksum verification on `staging`/`production`. |
| `require_reproducibility_metadata` | Global | `blocking` | Requires `clearml_training_task_id`, `git_commit`, and `environment_summary`. |
| `generator_quality_gates` | `poster_layout_generator` | `blocking` | `min_val_iou_mean >= 0.25`, `max_canvas_violation_rate <= 0.05`, `max_unintended_overlap_mean_area <= 0.15`. |
| `retriever_quality_gates` | `poster_layout_retriever` | `blocking` | `require_train_only: true`, `min_train_posters >= 100`. |
| `production_approval_policy` | Global | `blocking` | `require_human_approval: true`, `allow_self_approval: false`, `single_active_staging: true`, `single_active_production: true`. |
| `shadow_comparison_policy` | Global | `blocking` | Compares candidate against active production baseline; blocks on IoU regression (`max_allowed_iou_drop: 0.0`). |
| `drift_response_policy` | Global | `blocking` | Blocks promotion on `critical` drift and marks active model degraded. |

Updating any policy via `PATCH /policies/{policy_key}` automatically invalidates affected `pending` approval requests.

---

## Approval Workflow & Audit Immutability

- **Separation of Duties (`services/approval_service.py`)**:
  - `POST /models/{id}/approval-requests` evaluates all applicable policies, runs `PolicyService.compute_shadow_comparison` against the active production model (attaching metric deltas and regression verdict), and supersedes any stale `approved` requests.
  - `POST /approval-requests/{id}/decide` enforces `decided_by != requested_by` and refuses `approved` if `automated_check_passed` is `False`.
- **Append-Only Audit Ledger (`services/audit_service.py`)**:
  - `audit_events` has zero foreign keys so historical records survive entity changes.
  - Mutating or deleting audit rows raises `AuditImmutabilityError` via SQLAlchemy ORM listeners (`before_update`, `before_delete`, `do_orm_execute`) **and** is blocked at the database layer by PostgreSQL/SQLite triggers.

---

## Governance API Reference (`/api/v1/governance`)

| Group | Method & Path | Permission |
| :--- | :--- | :--- |
| **Identity** | `GET /me`, `GET /overview` | `governance:read` |
| **Datasets** | `POST /datasets`, `POST /datasets/ingest-manifest` | `dataset:write` |
| | `GET /datasets`, `GET /datasets/{dataset_id}` | `governance:read` |
| **Models** | `POST /models` | `model:register` |
| | `GET /models`, `GET /models/{model_id}`, `POST /models/{model_id}/evaluate`, `GET /models/{model_id}/promotion-gate` | `governance:read` |
| | `PATCH /models/{model_id}` | `model:update_metadata` |
| | `POST /models/{model_id}/promote-staging` | `model:promote_staging` |
| | `POST /models/{model_id}/promote-production` | `model:promote_production` |
| | `POST /models/{model_id}/demote-staging` | `model:demote_production` |
| | `POST /models/{model_id}/rollback` | `model:rollback` |
| | `POST /models/{model_id}/archive` | `model:archive_non_prod` (or `model:archive_production` if `production`) |
| **Approvals** | `POST /models/{model_id}/approval-requests`, `POST /approval-requests/{id}/cancel` | `approval:request` |
| | `GET /approval-requests`, `GET /approval-requests/{id}` | `governance:read` |
| | `POST /approval-requests/{id}/decide` | `approval:decide` |
| **Drift** | `POST /drift-events` | `drift:record` |
| | `GET /drift-events` | `governance:read` |
| **Policies** | `GET /policies`, `GET /policies/{policy_key}` | `governance:read` |
| | `PATCH /policies/{policy_key}` | `policy:write` |
| **RBAC** | `GET /roles` | `governance:read` |
| | `PUT /roles/{actor_id}`, `DELETE /roles/{actor_id}` | `rbac:manage` |
| **Audit** | `GET /audit-events` (filters: `action`, `entity_type`, `entity_id`, `actor_id`, `outcome`, `correlation_id`, `related_model_version`, `since`, `until`) | `governance:read` |
