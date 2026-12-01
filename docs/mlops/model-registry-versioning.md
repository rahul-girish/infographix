# Model Registry & Versioning

Infographix manages model artifacts through the **ClearML Native Model Registry** (`src/registry/clearml_registry.py`) paired with **Phase 3 Model Versioning & Quality Gates** (`src/registry/model_versioning.py`), ensuring every deployed model is immutable, SHA-256 verified, SemVer-tracked, and tied to its training provenance.

---

## ClearML Native Model Registry (`src/registry/clearml_registry.py`)

Uses ClearML `OutputModel`, `InputModel`, `Model.query_models`, and `APIClient` inside the `Infographix` ClearML Cloud workspace. (The older local filesystem registry `src/registry/model_registry.py` is deprecated and emits `DeprecationWarning` on registration.)

### Registered Model Families

| Model Family | Schema Version | Contents |
| :--- | :--- | :--- |
| `poster_layout_generator` | `v1.0.0` | Weights-only PyTorch checkpoint (`TemplateConditionedLayoutModel`), architecture config, feature/preprocessing schema, runtime metadata, SHA-256 manifest. |
| `poster_layout_retriever` | `v2.0.0` | Serialized `LayoutRetriever` fitted strictly on `train`, schema columns, compatibility metadata, SHA-256 manifest. |
| `poster_layout_clusterer` | `v1.1.0-clearml` | DBSCAN (PCA-15, `eps=4.8`, `min_samples=15`) archetype model (`src/registry/register_clearml_production_model.py`). |

### Lifecycle Stages
Models transition through four lifecycle tags managed independently of ClearML's `Published` flag:

`candidate` → `staging` → `production` → `archived`

### Registering & Loading Models

```python
from src.registry.clearml_registry import (
    register_model,
    query_registered_models,
    load_registered_model,
    set_model_lifecycle_status,
)

# Register a trained checkpoint as a verified immutable bundle
model_id = register_model(
    checkpoint_path="models/checkpoints/neural_layout/best_model.pt",
    training_task_id="<clearml_task_id>",
    semantic_version="2.2.1",
    dataset_identifier="SciPostLayout v2.0.0",
    lifecycle_status="candidate",
)

# Query registered models
models = query_registered_models(semantic_version="2.2.1")

# Download, verify SHA-256 checksums, and reconstruct in .eval() mode
model, manifest = load_registered_model(
    semantic_version="2.2.1",   # or exact model_id="..."
    device="cpu",
    return_manifest=True,
)
```

End-to-end registration and round-trip SHA-256 verification script:

```bash
PYTHONPATH=. .venv/bin/python -u scripts/register_and_verify_clearml_model.py
```

---

## Phase 3 Model Versioning & Quality Gates (`src/registry/model_versioning.py`)

Phase 3 bridges ClearML registration with the [Governance Control Plane](governance.md) via SemVer enforcement, family-specific quality gates, and a typed HTTP client.

### Semantic Versioning Helpers
- `normalize_semantic_version(version)` — validates and normalizes `MAJOR.MINOR.PATCH`.
- `parse_semantic_version(version)` & `is_newer_version(candidate, baseline)` — deterministic version comparison.

### Default Quality Gates (`DEFAULT_QUALITY_GATES`)

`evaluate_quality_gates(metrics, model_family, custom_gates)` returns `QualityGateResult(passed, model_family, metrics, violations, warnings)`:

| Model Family | Hard Gate (Blocks Registration/Promotion) | Warning Threshold |
| :--- | :--- | :--- |
| `poster_layout_generator` | `val_iou_mean >= 0.25`, `canvas_violation_rate <= 0.05` | `unintended_overlap_rate <= 0.15`, `val_loss_total <= 8.0` |
| `poster_layout_retriever` | `ndcg_at_5 >= 0.60`, `train_only_verified == True` | — |
| `poster_layout_clusterer` | `train_silhouette >= 0.15` | `train_noise_ratio <= 0.15` |

### `ModelVersioningClient` & CLI (`scripts/version_and_register_model.py`)

`ModelVersioningClient(governance_base_url, service_token, project_name)` automates:
1. `verify_and_gate()` — runs quality gates and builds the governance registration payload (`build_governance_registration_payload`) with 64-hex `checkpoint_sha256`, `git_commit`, `clearml_model_id`, `clearml_training_task_id`, `dataset_id`, `retriever_model_id`/`retriever_version`, `environment_summary`, and `metrics_summary`.
2. `register_to_governance()` — `POST /api/v1/governance/models`.
3. `promote_to_staging()` — `POST /api/v1/governance/models/{id}/promote-staging`.
4. `promote_to_production()` — orchestrates the 3-step approval workflow (`approval-requests` → reviewer `decide` → `promote-production`).

```bash
# Dry-run quality gate and governance payload check
PYTHONPATH=. .venv/bin/python scripts/version_and_register_model.py \
  --family poster_layout_generator \
  --version 2.2.1 \
  --dataset-id <dataset_uuid> \
  --task-id <clearml_task_id> \
  --checkpoint-sha256 <64_char_hex> \
  --dry-run
```

Environment variables supported by the CLI: `GOV_API_URL` and `GOV_SERVICE_TOKEN`.
