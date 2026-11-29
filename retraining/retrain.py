"""End-to-End Cloud Retraining Entrypoint for Infographix (Azure Container Apps Jobs / Docker).

Workflow:
  1. Pulls versioned dataset snapshot (`posters.parquet`, `elements.parquet`) via `minidvc`
     if not already present locally.
  2. Loads the deterministic `poster_layout_retriever` from ClearML Model Registry
     (with optional local train-only fitting via `--fit-local-retriever`).
  3. Optionally applies drift-aware oversampling on the `train` split only (e.g., when
     triggered by production drift toward dense landscape posters).
  4. Trains the lightweight `TemplateConditionedLayoutModel` (~613K params, bounded + anchor)
     with ClearML experiment tracking.
  5. Evaluates best checkpoint on `dev` (both raw neural and `NeuralLayoutRefiner`), checks
     quality gates, auto-bumps semantic version if `SEMANTIC_VERSION=auto`, and registers
     an immutable bundle in ClearML Model Registry.
  6. Optionally promotes lifecycle status and triggers the Render Deploy Hook.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retraining.supabase_ingest import (
    ingest_supabase_into_parquets,
    mark_runs_as_consumed,
    version_and_push_minidvc_snapshot,
)
from src.models.layout_retrieval import LayoutRetriever
from src.neural_layout.dataset import PosterLayoutDataset, collate_layout_batch
from src.neural_layout.evaluator import LayoutEvaluator
from src.neural_layout.layout_model import TemplateConditionedLayoutModel
from src.neural_layout.losses import LossWeights
from src.neural_layout.postprocess import NeuralLayoutRefiner
from src.neural_layout.trainer import LayoutTrainer, TrainingConfig, set_seed
from src.registry.clearml_registry import (
    DEFAULT_MODEL_FAMILY,
    DEFAULT_PROJECT_NAME,
    load_registered_retriever,
    normalize_version,
    query_registered_models,
    register_model,
    set_model_lifecycle_status,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [retrain] %(message)s",
)
logger = logging.getLogger("retrain")


def _env_str(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def _env_int(key: str, default: int) -> int:
    val = os.environ.get(key)
    return int(val) if val is not None and val.strip() != "" else default


def _env_float(key: str, default: float) -> float:
    val = os.environ.get(key)
    return float(val) if val is not None and val.strip() != "" else default


def _env_bool(key: str, default: bool) -> bool:
    val = os.environ.get(key)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def compute_next_patch_version(
    existing_versions: list[str],
    default_initial: str = "2.2.1",
) -> str:
    """Compute the next patch semantic version (X.Y.Z+1) from registered ClearML versions."""
    parsed: list[tuple[int, int, int]] = []
    for raw in existing_versions:
        try:
            norm = normalize_version(raw)
            major, minor, patch = (int(p) for p in norm.split("."))
            parsed.append((major, minor, patch))
        except Exception:
            continue
    if not parsed:
        return normalize_version(default_initial)
    major, minor, patch = max(parsed)
    return f"{major}.{minor}.{patch + 1}"


def resolve_semantic_version(
    requested: str,
    project_name: str = DEFAULT_PROJECT_NAME,
    model_family: str = DEFAULT_MODEL_FAMILY,
) -> str:
    """Resolve explicit semantic version or auto-bump patch version from ClearML registry."""
    if requested.lower() != "auto":
        return normalize_version(requested)
    registered = query_registered_models(
        project_name=project_name,
        model_family=model_family,
        include_archived=True,
    )
    versions = [str(m.get("semantic_version", "")) for m in registered if m.get("semantic_version")]
    next_ver = compute_next_patch_version(versions)
    logger.info("Auto-resolved next semantic version: v%s (from %d registered models)", next_ver, len(versions))
    return next_ver


def ensure_dataset_available(features_dir: Path, snapshot: str) -> None:
    """Ensure posters.parquet and elements.parquet exist, pulling from minidvc if absent."""
    posters_path = features_dir / "posters.parquet"
    elements_path = features_dir / "elements.parquet"
    if posters_path.exists() and elements_path.exists():
        logger.info("Using existing dataset at %s", features_dir)
        return

    client_id = _env_str("MINIDVC_CLIENT_ID")
    client_secret = _env_str("MINIDVC_CLIENT_SECRET")
    refresh_token = _env_str("MINIDVC_REFRESH_TOKEN")
    if not (client_id and client_secret and refresh_token):
        raise RuntimeError(
            f"Dataset missing at {features_dir} and MINIDVC_CLIENT_ID/SECRET/REFRESH_TOKEN are not set."
        )

    logger.info("Pulling dataset snapshot '%s' via minidvc...", snapshot)
    subprocess.run(
        ["minidvc", "auth", client_id, client_secret, refresh_token],
        cwd=str(PROJECT_ROOT),
        check=True,
    )
    subprocess.run(["minidvc", "pull", snapshot], cwd=str(PROJECT_ROOT), check=True)
    subprocess.run(["minidvc", "checkout", snapshot], cwd=str(PROJECT_ROOT), check=True)

    if not (posters_path.exists() and elements_path.exists()):
        raise FileNotFoundError(
            f"minidvc checkout '{snapshot}' completed but {posters_path} or {elements_path} is still missing."
        )


def apply_drift_aware_train_sampling(
    posters_df: pd.DataFrame,
    focus_orientation: str = "",
    min_elements: int = 0,
    oversample_factor: int = 1,
    boost_poster_ids: list[int] | None = None,
    boost_factor: int = 1,
    max_train_samples: int = 0,
    seed: int = 42,
) -> pd.DataFrame:
    """Optionally oversample newly ingested HITL posters and/or drifted regimes in train split only."""
    train_df = posters_df[posters_df["split"] == "train"].copy()
    other_df = posters_df[posters_df["split"] != "train"].copy()

    if boost_poster_ids and boost_factor > 1:
        hitl_matched = train_df[train_df["poster_id"].isin(boost_poster_ids)]
        if len(hitl_matched) > 0:
            train_df = pd.concat([train_df, *([hitl_matched] * (boost_factor - 1))], ignore_index=True)
            logger.info(
                "Supabase HITL oversampling: boosted %d user-approved posters by %dx (train size now %d)",
                len(hitl_matched),
                boost_factor,
                len(train_df),
            )

    if oversample_factor > 1 and (focus_orientation or min_elements > 0):
        mask = pd.Series(True, index=train_df.index)
        if focus_orientation in ("landscape", "portrait"):
            mask &= train_df["orientation"] == focus_orientation
        if min_elements > 0:
            mask &= train_df["total_element_count"] >= min_elements
        matched = train_df[mask]
        if len(matched) > 0:
            extras = [matched] * (oversample_factor - 1)
            train_df = pd.concat([train_df, *extras], ignore_index=True)
            logger.info(
                "Drift-aware oversampling: boosted %d matching train posters by %dx (train size now %d)",
                len(matched),
                oversample_factor,
                len(train_df),
            )

    if max_train_samples > 0 and len(train_df) > max_train_samples:
        train_df = train_df.sample(n=max_train_samples, random_state=seed).reset_index(drop=True)
        logger.info("Subsampled train split to %d posters (max_train_samples)", len(train_df))

    return pd.concat([train_df, other_df], ignore_index=True)


def evaluate_model_on_dataset(
    model: TemplateConditionedLayoutModel,
    dataset: PosterLayoutDataset,
    device: str,
    batch_size: int = 16,
) -> tuple[dict[str, float], dict[str, float]]:
    """Evaluate both raw neural predictions and column-grid refined predictions."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_layout_batch)
    evaluator = LayoutEvaluator()
    refiner = NeuralLayoutRefiner()

    raw_acc: dict[str, float] = {}
    ref_acc: dict[str, float] = {}
    n_batches = 0
    with torch.no_grad():
        for batch in loader:
            b_dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            preds = model(
                b_dev["content_feats"],
                b_dev["template_feats"],
                b_dev["content_mask"],
                b_dev["template_mask"],
            )
            preds_ref = refiner.refine_batch(preds, b_dev)
            m_raw = evaluator.evaluate_batch(preds, b_dev)
            m_ref = evaluator.evaluate_batch(preds_ref, b_dev)
            for k, v in m_raw.items():
                raw_acc[k] = raw_acc.get(k, 0.0) + v
            for k, v in m_ref.items():
                ref_acc[k] = ref_acc.get(k, 0.0) + v
            n_batches += 1

    raw_summary = {k: round(v / max(1, n_batches), 5) for k, v in raw_acc.items()}
    ref_summary = {k: round(v / max(1, n_batches), 5) for k, v in ref_acc.items()}
    return raw_summary, ref_summary


def check_quality_gate(
    metrics: dict[str, float],
    min_val_iou: float,
    max_val_overlap_rate: float,
    min_val_col_acc: float,
) -> tuple[bool, list[str]]:
    """Verify candidate model meets minimum quality criteria before registration."""
    reasons: list[str] = []
    iou = float(metrics.get("iou_mean", 0.0))
    overlap = float(metrics.get("unintended_overlap_rate", 1.0))
    col_acc = float(metrics.get("column_accuracy", 0.0))

    if iou < min_val_iou:
        reasons.append(f"val iou_mean {iou:.4f} < min_val_iou {min_val_iou:.4f}")
    if overlap > max_val_overlap_rate:
        reasons.append(
            f"val unintended_overlap_rate {overlap:.4f} > max_val_overlap_rate {max_val_overlap_rate:.4f}"
        )
    if col_acc < min_val_col_acc:
        reasons.append(f"val column_accuracy {col_acc:.4f} < min_val_col_acc {min_val_col_acc:.4f}")

    return len(reasons) == 0, reasons


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infographix Cloud Retraining Job")
    parser.add_argument("--features-dir", type=Path, default=Path(_env_str("FEATURES_DIR", "data/processed/features/v1")))
    parser.add_argument("--minidvc-snapshot", type=str, default=_env_str("MINIDVC_SNAPSHOT", "v3"))
    parser.add_argument("--retriever-version", type=str, default=_env_str("RETRIEVER_MODEL_VERSION", "2.1.0"))
    parser.add_argument("--retriever-model-id", type=str, default=_env_str("RETRIEVER_MODEL_ID", "") or None)
    parser.add_argument("--fit-local-retriever", action="store_true", default=_env_bool("FIT_LOCAL_RETRIEVER", False))

    parser.add_argument("--semantic-version", type=str, default=_env_str("SEMANTIC_VERSION", "auto"))
    parser.add_argument("--epochs", type=int, default=_env_int("RETRAIN_EPOCHS", 15))
    parser.add_argument("--batch-size", type=int, default=_env_int("RETRAIN_BATCH_SIZE", 16))
    parser.add_argument("--lr", type=float, default=_env_float("RETRAIN_LR", 1e-3))
    parser.add_argument("--seed", type=int, default=_env_int("RETRAIN_SEED", 42))
    parser.add_argument("--max-train-samples", type=int, default=_env_int("MAX_TRAIN_SAMPLES", 0))
    parser.add_argument("--max-val-samples", type=int, default=_env_int("MAX_VAL_SAMPLES", 0))

    # Supabase HITL ingestion & minidvc dataset versioning
    parser.add_argument("--database-url", type=str, default=_env_str("DATABASE_URL", ""))
    parser.add_argument("--supabase-min-rating", type=int, default=_env_int("SUPABASE_MIN_RATING", 4))
    parser.add_argument("--supabase-oversample-factor", type=int, default=_env_int("SUPABASE_OVERSAMPLE_FACTOR", 3))
    parser.add_argument("--new-minidvc-snapshot", type=str, default=_env_str("NEW_MINIDVC_SNAPSHOT", "auto"))
    parser.add_argument("--push-minidvc-snapshot", action="store_true", default=_env_bool("PUSH_MINIDVC_SNAPSHOT", True))
    parser.add_argument("--skip-supabase-ingest", action="store_true", default=_env_bool("SKIP_SUPABASE_INGEST", False))
    parser.add_argument("--skip-minidvc-push", action="store_true", default=_env_bool("SKIP_MINIDVC_PUSH", False))

    # Drift-aware adaptation controls
    parser.add_argument("--trigger-reason", type=str, default=_env_str("DRIFT_TRIGGER_REASON", "manual"))
    parser.add_argument("--drift-focus-orientation", type=str, default=_env_str("DRIFT_FOCUS_ORIENTATION", ""))
    parser.add_argument("--drift-min-elements", type=int, default=_env_int("DRIFT_MIN_ELEMENTS", 0))
    parser.add_argument("--drift-oversample-factor", type=int, default=_env_int("DRIFT_OVERSAMPLE_FACTOR", 1))

    # Quality gates & ClearML registration
    parser.add_argument("--min-val-iou", type=float, default=_env_float("MIN_VAL_IOU", 0.08))
    parser.add_argument("--max-val-overlap", type=float, default=_env_float("MAX_VAL_OVERLAP_RATE", 0.12))
    parser.add_argument("--min-val-col-acc", type=float, default=_env_float("MIN_VAL_COL_ACC", 0.60))
    parser.add_argument("--skip-clearml", action="store_true", default=_env_bool("SKIP_CLEARML", False))
    parser.add_argument("--skip-register", action="store_true", default=_env_bool("SKIP_REGISTER", False))
    parser.add_argument("--promote-stage", type=str, default=_env_str("PROMOTE_STAGE", "candidate"))
    parser.add_argument("--render-deploy-hook", type=str, default=_env_str("RENDER_DEPLOY_HOOK_URL", ""))
    parser.add_argument(
        "--fail-on-gate-reject",
        action="store_true",
        default=_env_bool("FAIL_ON_GATE_REJECT", True),
    )
    parser.add_argument("--allow-gate-reject", action="store_true", default=False)
    parser.add_argument("--output-dir", type=Path, default=Path(_env_str("RETRAIN_OUTPUT_DIR", "outputs/retraining")))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    t_start = time.perf_counter()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.output_dir / "checkpoints"

    logger.info("Starting Infographix Cloud Retraining | device=%s | trigger=%s", device, args.trigger_reason)

    # 1. Ensure base dataset is available
    ensure_dataset_available(args.features_dir, args.minidvc_snapshot)

    # 1b. Ingest user-approved posters from Supabase -> update Parquets -> version & push via minidvc
    active_snapshot = args.minidvc_snapshot
    ingested_posters = 0
    ingested_elements = 0
    ingested_pids: list[int] = []
    consumed_pairs: list[tuple[str, int]] = []
    if args.database_url and not args.skip_supabase_ingest:
        ingested_posters, ingested_elements, ingested_pids, consumed_pairs = ingest_supabase_into_parquets(
            features_dir=args.features_dir,
            database_url=args.database_url,
            min_rating=args.supabase_min_rating,
        )
        if ingested_posters > 0 and args.push_minidvc_snapshot and not args.skip_minidvc_push:
            active_snapshot = version_and_push_minidvc_snapshot(
                features_dir=args.features_dir,
                base_snapshot=args.minidvc_snapshot,
                project_root=PROJECT_ROOT,
                requested_snapshot=args.new_minidvc_snapshot,
            )
            logger.info("Published new dataset snapshot '%s' via minidvc.", active_snapshot)

    posters_df = pd.read_parquet(args.features_dir / "posters.parquet")
    elements_df = pd.read_parquet(args.features_dir / "elements.parquet")

    # 2. Load deterministic retriever from ClearML (or fit locally if explicitly requested)
    retriever_manifest: dict[str, Any] = {}
    if args.fit_local_retriever:
        train_p = posters_df[posters_df["split"] == "train"]
        retriever = LayoutRetriever().fit(train_p)
        logger.info("Fitted local LayoutRetriever on %d train posters.", len(train_p))
    else:
        retriever, retriever_manifest = load_registered_retriever(
            model_id=args.retriever_model_id,
            semantic_version=args.retriever_version if args.retriever_model_id is None else None,
            return_manifest=True,
        )
        logger.info(
            "Loaded ClearML retriever: %s (v%s)",
            retriever_manifest.get("full_model_name"),
            retriever_manifest.get("semantic_version"),
        )

    # 3. Apply optional drift-aware train-only oversampling & subsetting
    sampled_posters_df = apply_drift_aware_train_sampling(
        posters_df=posters_df,
        focus_orientation=args.drift_focus_orientation,
        min_elements=args.drift_min_elements,
        oversample_factor=args.drift_oversample_factor,
        boost_poster_ids=ingested_pids,
        boost_factor=args.supabase_oversample_factor,
        max_train_samples=args.max_train_samples,
        seed=args.seed,
    )
    if args.max_val_samples > 0:
        dev_mask = sampled_posters_df["split"] == "dev"
        dev_sub = sampled_posters_df[dev_mask].head(args.max_val_samples)
        sampled_posters_df = pd.concat([sampled_posters_df[~dev_mask], dev_sub], ignore_index=True)

    train_dataset = PosterLayoutDataset(
        posters_df=sampled_posters_df,
        elements_df=elements_df,
        retriever_model=retriever,
        split="train",
        include_order_index=False,
    )
    val_dataset = PosterLayoutDataset(
        posters_df=sampled_posters_df,
        elements_df=elements_df,
        retriever_model=retriever,
        split="dev",
        include_order_index=False,
    )
    logger.info("Datasets ready -> train=%d | dev=%d", len(train_dataset), len(val_dataset))

    # 4. Build lightweight TemplateConditionedLayoutModel (~613K params)
    loss_weights = LossWeights(
        w_box=8.0,
        w_size=0.5,
        w_giou=2.0,
        w_bound=1.0,
        w_overlap=0.3,
        w_col=0.5,
        w_aspect=0.5,
        w_order=0.5,
        w_macro=0.3,
    )
    exec_env = "azure_gpu" if device == "cuda" else "azure_cpu"
    config = TrainingConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=1e-4,
        num_epochs=args.epochs,
        grad_clip_norm=2.0,
        optimizer_name="adamw",
        scheduler_name="cosine_warmup",
        warmup_epochs=min(2, max(0, args.epochs - 1)),
        use_amp=(device == "cuda"),
        early_stopping_patience=6,
        checkpoint_freq=5,
        num_workers=0,
        d_model=96,
        num_heads=4,
        encoder_layers=2,
        decoder_layers=2,
        ffn_dim=192,
        dropout=0.05,
        bbox_parameterization="bounded",
        use_anchor_conditioning=True,
        min_box_width=0.01,
        min_box_height=0.005,
        include_order_index=False,
        use_hungarian_matching=False,
        retriever_model_id=args.retriever_model_id or getattr(retriever, "clearml_model_id", None),
        retriever_version=args.retriever_version,
        loss_weights=loss_weights,
        checkpoint_dir=ckpt_dir,
        project_name=DEFAULT_PROJECT_NAME,
        task_name=f"Automated Retraining ({args.trigger_reason}, {exec_env})",
        tags=["neural_layout", "automated_retraining", "lightweight", exec_env, f"trigger:{args.trigger_reason}"],
        log_to_clearml=not args.skip_clearml,
        execution_env=exec_env,
        dataset_version=f"SciPostLayout v2 + Supabase HITL ({active_snapshot})",
        device=device,
    )

    model = TemplateConditionedLayoutModel(
        content_dim=18,
        template_dim=16,
        d_model=config.d_model,
        num_heads=config.num_heads,
        encoder_layers=config.encoder_layers,
        decoder_layers=config.decoder_layers,
        ffn_dim=config.ffn_dim,
        num_columns=5,
        dropout=config.dropout,
        bbox_parameterization=config.bbox_parameterization,
        use_anchor_conditioning=config.use_anchor_conditioning,
        min_box_width=config.min_box_width,
        min_box_height=config.min_box_height,
    )

    # Manage ClearML Task lifecycle here so it stays open for final summary artifact upload
    clearml_task = None
    if not args.skip_clearml:
        try:
            from clearml import Task

            clearml_task = Task.init(
                project_name=config.project_name,
                task_name=config.task_name,
                task_type=config.task_type,
                reuse_last_task_id=False,
                tags=config.tags,
                auto_connect_frameworks=False,
            )
        except Exception as exc:
            logger.warning("Could not initialize ClearML Task: %s", exc)
            clearml_task = None
    trainer = LayoutTrainer(
        model=model,
        config=config,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        clearml_task=clearml_task,
    )
    clearml_task_id = str(clearml_task.id) if clearml_task is not None else (
        str(trainer.clearml_task.id) if trainer.clearml_task is not None else None
    )
    try:
        trainer.train()

        # 5. Enforce best checkpoint existence and evaluate on dev (raw + column-grid refined)
        best_ckpt = ckpt_dir / "best_model.pt"
        if not best_ckpt.exists():
            raise FileNotFoundError(
                f"Training completed but expected checkpoint was not found: {best_ckpt}"
            )
        state = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])

        raw_eval, ref_eval = evaluate_model_on_dataset(model, val_dataset, device=device, batch_size=args.batch_size)
        gate_passed, gate_reasons = check_quality_gate(
            raw_eval,
            min_val_iou=args.min_val_iou,
            max_val_overlap_rate=args.max_val_overlap,
            min_val_col_acc=args.min_val_col_acc,
        )
        logger.info("Dev Raw Evaluation    : %s", raw_eval)
        logger.info("Dev Refined Evaluation: %s", ref_eval)
        logger.info("Quality Gate Passed   : %s %s", gate_passed, gate_reasons if not gate_passed else "")

        registered_model_id: str | None = None
        resolved_version: str | None = None
        render_triggered = False
        champion_comparison: dict[str, Any] = {}

        if not args.skip_clearml:
            try:
                prod_models = query_registered_models(
                    project_name=DEFAULT_PROJECT_NAME,
                    model_family=DEFAULT_MODEL_FAMILY,
                    lifecycle_status="production",
                )
                if prod_models:
                    champion_comparison = {
                        "champion_model_id": prod_models[0].get("model_id"),
                        "champion_name": prod_models[0].get("name"),
                        "champion_version": prod_models[0].get("semantic_version"),
                        "challenger_iou_mean": raw_eval.get("iou_mean"),
                        "challenger_overlap_rate": raw_eval.get("unintended_overlap_rate"),
                        "challenger_column_accuracy": raw_eval.get("column_accuracy"),
                    }
            except Exception as exc:
                logger.warning("Could not query current production champion from ClearML: %s", exc)

        if gate_passed and not args.skip_clearml and not args.skip_register and clearml_task_id:
            resolved_version = resolve_semantic_version(args.semantic_version)
            registered_model_id = register_model(
                checkpoint_path=best_ckpt,
                training_task_id=clearml_task_id,
                semantic_version=resolved_version,
                dataset_identifier=f"SciPostLayout v2 + Supabase HITL ({active_snapshot})",
                validation_metrics={**raw_eval, "refined_overlap_rate": ref_eval.get("unintended_overlap_rate", 0.0)},
                lifecycle_status="candidate",
                comment=f"Automated cloud retraining (trigger={args.trigger_reason}, env={exec_env})",
            )
            logger.info("Registered ClearML model v%s -> ID=%s", resolved_version, registered_model_id)

            if args.promote_stage in ("staging", "production"):
                set_model_lifecycle_status(target_status=args.promote_stage, model_id=registered_model_id)
                logger.info("Promoted model %s to lifecycle stage '%s'", registered_model_id, args.promote_stage)

            if args.render_deploy_hook:
                resp = requests.post(args.render_deploy_hook, timeout=15)
                render_triggered = 200 <= resp.status_code < 300
                logger.info("Render deploy hook HTTP %s (triggered=%s)", resp.status_code, render_triggered)

        # Mark Supabase runs consumed ONLY after training + evaluation succeeded (idempotent, failure-safe)
        marked_consumed = 0
        if gate_passed and consumed_pairs and args.database_url and not args.skip_supabase_ingest:
            marked_consumed = mark_runs_as_consumed(
                database_url=args.database_url,
                consumed_pairs=consumed_pairs,
                dataset_snapshot=active_snapshot,
                clearml_task_id=clearml_task_id,
            )

        summary = {
            "status": "passed" if gate_passed else "gate_rejected",
            "trigger_reason": args.trigger_reason,
            "device": device,
            "elapsed_seconds": round(time.perf_counter() - t_start, 2),
            "base_minidvc_snapshot": args.minidvc_snapshot,
            "active_minidvc_snapshot": active_snapshot,
            "supabase_ingested_posters": ingested_posters,
            "supabase_ingested_elements": ingested_elements,
            "supabase_marked_consumed": marked_consumed,
            "clearml_task_id": clearml_task_id,
            "registered_model_id": registered_model_id,
            "semantic_version": resolved_version,
            "gate_passed": gate_passed,
            "gate_reasons": gate_reasons,
            "champion_vs_challenger": champion_comparison,
            "dev_raw_metrics": raw_eval,
            "dev_refined_metrics": ref_eval,
            "render_deploy_triggered": render_triggered,
        }
        summary_path = args.output_dir / "retrain_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        logger.info("Wrote retraining summary to %s", summary_path)

        # Persist retrain_summary.json as a ClearML artifact (ephemeral Azure containers discard local files)
        if clearml_task is not None:
            try:
                clearml_task.upload_artifact(
                    name="retrain_summary",
                    artifact_object=summary_path,
                    wait_on_upload=True,
                )
                logger.info("Uploaded retrain_summary.json artifact to ClearML task %s", clearml_task.id)
            except Exception as exc:
                logger.warning("Failed to upload retrain_summary artifact to ClearML: %s", exc)
    finally:
        if clearml_task is not None:
            try:
                clearml_task.close()
            except Exception:
                pass

    if not gate_passed and args.fail_on_gate_reject and not args.allow_gate_reject:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
