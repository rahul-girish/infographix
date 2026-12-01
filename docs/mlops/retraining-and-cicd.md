# Retraining & CI/CD

Infographix automates testing, candidate training, gated production promotion, and closed-loop cloud retraining via **GitHub Actions** (`.github/workflows/`) and a containerized **Azure Container Apps Job** (`retraining/`).

---

## Automated Retraining Loop (`retraining/`)

```mermaid
flowchart TD
    TRIG1["6-Hour Cron Schedule<br/>check_trigger.py >= 100 HITL runs"] --> GHA["GitHub Actions<br/>automated-retrain-trigger.yml"]
    TRIG2["Grafana Drift Alert<br/>repository_dispatch: drift-detected"] --> GHA
    TRIG3["Manual workflow_dispatch"] --> GHA
    GHA -->|az containerapp job start<br/>(deduplicated)| ACA["Azure Container Apps Job<br/>retraining/retrain.py"]
    ACA --> DVC["1. minidvc pull/checkout v3"]
    DVC --> ING["2. Ingest Supabase HITL Runs<br/>(split='train' only) + push vN+1"]
    ING --> TRAIN["3. Drift-Aware Oversampling +<br/>Lightweight Neural Training"]
    TRAIN --> GATE{"4. Quality Gates<br/>IoU >= 0.08, Overlap <= 0.12,<br/>Col Acc >= 0.60"}
    GATE -->|Pass| REG["5. Register ClearML Candidate<br/>Mark Supabase Runs Consumed"]
    GATE -->|Fail| EXIT2["Exit Code 2<br/>(Runs Remain Unconsumed)"]
```

### 1. Trigger Evaluation (`retraining/check_trigger.py`)
Counts unconsumed, valid HITL runs in Supabase (`was_edited = TRUE AND edited_layout IS NOT NULL` OR `feedback_rating >= SUPABASE_MIN_RATING`, default `4`) using `count_pending_valid_feedback()`. Compares against `RETRAIN_FEEDBACK_THRESHOLD` (default `100`), supports `--force` (used for drift alerts and manual runs), and writes `should_retrain`, `trigger_reason`, and `pending_valid_count` to `$GITHUB_OUTPUT`.

### 2. Supabase HITL Ingestion (`retraining/supabase_ingest.py`)
- Left-joins `generation_runs` against `retraining_consumed_runs` (auto-created idempotently).
- Maps run UUIDs to deterministic `int64` `poster_id` values in `[5_000_000_000, 8_999_999_999]`.
- Strips decorative canvas roles (`header_background`, `figure_label`, `table_label`, `background`).
- Computes canonical features using `src/features/{relations,posters,pdf_content}` and merges rows **strictly into `split="train"`** (`source_split="supabase_hitl"`), never contaminating `dev` or `test`.
- Snapshots and pushes the updated feature directory via `minidvc snapshot <vN> <dir>` and `minidvc push <vN>`.
- **Failure-safe consumption**: `mark_runs_as_consumed()` is called **only after** the retrained model passes quality gates and registers in ClearML.

### 3. Training & Quality Gates (`retraining/retrain.py`)
1. Pulls base `minidvc` snapshot (`MINIDVC_SNAPSHOT`, default `v3`).
2. Loads `LayoutRetriever` from ClearML (`RETRIEVER_MODEL_VERSION`, default `2.1.0`, or `--fit-local-retriever`).
3. Applies train-only oversampling (`apply_drift_aware_train_sampling`) for ingested HITL posters (`SUPABASE_OVERSAMPLE_FACTOR=3`) and optional drifted regimes (`DRIFT_FOCUS_ORIENTATION`, `DRIFT_MIN_ELEMENTS`, `DRIFT_OVERSAMPLE_FACTOR`).
4. Trains lightweight `TemplateConditionedLayoutModel` (`d_model=96`, `num_heads=4`, `encoder_layers=2`, `decoder_layers=2`, `ffn_dim=192`, `bbox_parameterization="bounded"`, `use_anchor_conditioning=True`, `include_order_index=False`, AdamW + cosine warmup, early stopping patience `6`) tracked in ClearML.
5. Evaluates `best_model.pt` on `dev` (raw + `NeuralLayoutRefiner`) against gates:
   - `MIN_VAL_IOU` (`0.08`)
   - `MAX_VAL_OVERLAP_RATE` (`0.12`)
   - `MIN_VAL_COL_ACC` (`0.60`)
6. On pass: auto-bumps patch version (`SEMANTIC_VERSION=auto`, initial `2.2.1`), registers in ClearML (`candidate`), optionally promotes (`PROMOTE_STAGE`) and pings `RENDER_DEPLOY_HOOK_URL`, marks Supabase runs consumed, and uploads `retrain_summary.json` to ClearML.
7. On gate failure: exits with status code `2` (unless `--allow-gate-reject`).

### Container Build (`retraining/Dockerfile`)
Two-stage Docker build: Stage 1 compiles `minidvc` from `https://github.com/rahul-girish/minidvc.git` on `debian:bookworm-slim`; Stage 2 installs CPU PyTorch (GPU-overridable via `ARG TORCH_INDEX_URL`), `retraining/requirements.txt`, `src/`, `retraining/`, and `.mydvc/{project,manifests}` (excluding credentials and tests) under non-root `appuser` with `ENTRYPOINT ["python", "-u", "-m", "retraining.retrain"]`.

---

## GitHub Actions Workflows (`.github/workflows/`)

| Workflow | Triggers | Summary |
| :--- | :--- | :--- |
| **`model-ci.yml`**<br/>*Model & Inference CI* | `pull_request`, `push` to `main` | Runs `tests/features`, `src/test_clearml_registry.py`, `src/test_stage3_pipeline.py`, `inference_service/tests/test_inference_service.py`, `src/test_model_registry.py`, and `src/test_neural_model_stage_b.py` on Python 3.12 via `uv`, then verifies `inference_service/Dockerfile` builds cleanly with Docker Buildx. |
| **`model-train-register.yml`**<br/>*Train & Register Candidate* | `workflow_dispatch` | Runs `scripts/train_neural_layout_local.py` (configurable `semantic_version`, `epochs`, `min_val_iou`, `runner_label`), enforces `val_iou_mean >= min_val_iou`, registers `candidate` in ClearML, and verifies round-trip SHA-256 download via `load_registered_model(..., force_download=True)`. |
| **`model-cd-promote.yml`**<br/>*Promote Model & Deploy to Render* | `workflow_dispatch` (GitHub Environment `staging` / `production`) | Resolves exact ClearML model ID, verifies bundle SHA-256 & reconstruction, optionally archives previous models in `target_stage`, promotes in ClearML, updates `NEURAL_MODEL_ID` or `RETRIEVER_MODEL_ID` on Render via Render API, triggers deploy, polls Render deploy until `live` (600s), and polls `${RENDER_SERVICE_URL}/health/ready` (360s) + `/v1/models` to verify the exact promoted ID is live. |
| **`automated-retrain-trigger.yml`**<br/>*Automated Azure Retraining Trigger* | `schedule` (`0 */6 * * *`), `repository_dispatch` (`drift-detected`, `feedback-threshold`), `workflow_dispatch` | Runs `retraining.check_trigger`; if triggered, logs into Azure (`azure/login@v2`), deduplicates against any active `Running`/`Processing` job execution, and launches Azure Container Apps Job `infographix-retrain-job` in resource group `infographix-rg`. |
| **`docs.yml`**<br/>*Deploy MkDocs Site* | `push` to `main` (docs/config changes), `workflow_dispatch` | Builds the MkDocs Material documentation site with `mkdocs build --strict` and deploys to GitHub Pages. |
