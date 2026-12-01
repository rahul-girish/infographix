"""Runtime bridge connecting public /health and /generate endpoints to governed_models."""

from __future__ import annotations

import logging
from typing import Any, Optional

from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from backend.app.governance.config import governance_settings
from backend.app.governance.models import GovernancePolicy, GovernedDataset, GovernedModel

logger = logging.getLogger(__name__)

MODEL_FAMILIES = ("poster_layout_retriever", "poster_layout_generator")


def _clean_semver(version: Optional[str]) -> str:
    raw = (version or "").strip()
    if raw.lower().startswith("v"):
        raw = raw[1:]
    return raw


def _serialize_public_model(model: Optional[GovernedModel]) -> Optional[dict[str, Any]]:
    if model is None:
        return None
    ds_label: Optional[str] = None
    if model.dataset is not None:
        ds_label = f"{model.dataset.dataset_name}:{model.dataset.dataset_version}"
    elif model.legacy_dataset_identifier:
        ds_label = model.legacy_dataset_identifier
    return {
        "id": str(model.id),
        "model_name": model.model_name,
        "model_family": model.model_family,
        "semantic_version": model.semantic_version,
        "lifecycle_status": model.lifecycle_status,
        "compliance_status": model.compliance_status,
        "drift_status": model.drift_status,
        "dataset_version": ds_label,
    }


def get_public_governance_status(db: Session) -> dict[str, Any]:
    """Return a safe, non-sensitive governance summary for GET /api/v1/health."""
    try:
        active_policies = (
            db.query(func.count(GovernancePolicy.id))
            .filter(GovernancePolicy.is_enabled.is_(True))
            .scalar()
            or 0
        )
        datasets_count = (
            db.query(func.count(GovernedDataset.id))
            .filter(GovernedDataset.is_active.is_(True))
            .scalar()
            or 0
        )
        total_models = db.query(func.count(GovernedModel.id)).scalar() or 0

        production_models: dict[str, Optional[dict[str, Any]]] = {}
        latest_candidates: dict[str, Optional[dict[str, Any]]] = {}
        has_any_prod = False
        has_degraded_prod = False

        for family in MODEL_FAMILIES:
            prod = (
                db.query(GovernedModel)
                .filter(
                    GovernedModel.model_family == family,
                    GovernedModel.lifecycle_status == "production",
                )
                .order_by(desc(GovernedModel.updated_at))
                .first()
            )
            production_models[family] = _serialize_public_model(prod)
            if prod is not None:
                has_any_prod = True
                if prod.compliance_status == "non_compliant" or prod.drift_status == "critical":
                    has_degraded_prod = True
            else:
                cand = (
                    db.query(GovernedModel)
                    .filter(
                        GovernedModel.model_family == family,
                        GovernedModel.lifecycle_status.in_(("staging", "candidate")),
                    )
                    .order_by(desc(GovernedModel.registered_at))
                    .first()
                )
                latest_candidates[family] = _serialize_public_model(cand)

        if has_degraded_prod:
            overall_status = "degraded"
        elif has_any_prod:
            overall_status = "compliant"
        elif active_policies > 0:
            overall_status = "policies_active"
        else:
            overall_status = "uninitialized"

        return {
            "enabled": True,
            "clearml_mode": governance_settings.GOV_CLEARML_MODE,
            "runtime_enforcement": governance_settings.GOV_ENFORCE_RUNTIME_COMPLIANCE,
            "overall_status": overall_status,
            "active_policies_count": int(active_policies),
            "governed_datasets_count": int(datasets_count),
            "governed_models_count": int(total_models),
            "production_models": production_models,
            "non_production_candidates": latest_candidates,
        }
    except Exception as exc:
        logger.warning("Could not query public governance summary: %s", exc)
        return {
            "enabled": True,
            "clearml_mode": governance_settings.GOV_CLEARML_MODE,
            "runtime_enforcement": governance_settings.GOV_ENFORCE_RUNTIME_COMPLIANCE,
            "overall_status": "unavailable",
            "active_policies_count": 0,
            "governed_datasets_count": 0,
            "governed_models_count": 0,
            "production_models": {fam: None for fam in MODEL_FAMILIES},
            "non_production_candidates": {},
        }


def resolve_generation_governance(
    db: Session,
    requested_engine: str,
) -> tuple[str, dict[str, Any]]:
    """Evaluate active governed production model health prior to invoking inference."""
    effective_engine = requested_engine or "adaptation"
    precheck: dict[str, Any] = {
        "requested_engine": effective_engine,
        "effective_engine": effective_engine,
        "fallback_triggered": False,
        "fallback_reason": None,
    }

    if effective_engine != "neural" or not governance_settings.GOV_ENFORCE_RUNTIME_COMPLIANCE:
        return effective_engine, precheck

    try:
        prod_gen = (
            db.query(GovernedModel)
            .filter(
                GovernedModel.model_family == "poster_layout_generator",
                GovernedModel.lifecycle_status == "production",
            )
            .order_by(desc(GovernedModel.updated_at))
            .first()
        )
        if prod_gen is not None and (
            prod_gen.compliance_status == "non_compliant" or prod_gen.drift_status == "critical"
        ):
            reasons: list[str] = []
            if prod_gen.drift_status == "critical":
                reasons.append("critical data drift")
            if prod_gen.compliance_status == "non_compliant":
                reasons.append("non-compliant policy state")
            reason_str = " & ".join(reasons)
            precheck.update(
                {
                    "effective_engine": "adaptation",
                    "fallback_triggered": True,
                    "fallback_reason": (
                        f"Governed neural generator {prod_gen.model_name} flagged for {reason_str}; "
                        "automatically switched to constraint-verified adaptation engine."
                    ),
                    "blocked_governed_model_id": str(prod_gen.id),
                    "blocked_model_version": prod_gen.semantic_version,
                }
            )
            return "adaptation", precheck
    except Exception as exc:
        logger.warning("Governance pre-check skipped due to DB error: %s", exc)

    return effective_engine, precheck


def attach_run_governance_provenance(
    db: Session,
    result: dict[str, Any],
    precheck: dict[str, Any],
) -> dict[str, Any]:
    """Attach governed model lineage & compliance status onto generationMetrics['governance']."""
    metrics = dict(result.get("generationMetrics") or {})
    engine = str(result.get("engine") or precheck.get("effective_engine") or "adaptation")
    primary_family = (
        "poster_layout_generator" if engine == "neural" else "poster_layout_retriever"
    )

    matched: Optional[GovernedModel] = None
    try:
        candidate_clearml_ids = [
            cid
            for cid in (
                metrics.get("clearml_model_id") if engine == "neural" else metrics.get("retriever_model_id"),
                metrics.get("clearml_model_id"),
                metrics.get("retriever_model_id"),
            )
            if isinstance(cid, str) and cid.strip()
        ]
        for cid in candidate_clearml_ids:
            matched = (
                db.query(GovernedModel)
                .filter(GovernedModel.clearml_model_id == cid.strip())
                .first()
            )
            if matched is not None:
                break

        if matched is None:
            raw_ver = (
                result.get("modelVersion")
                if engine == "neural"
                else (metrics.get("retriever_version") or result.get("modelVersion"))
            )
            clean_ver = _clean_semver(str(raw_ver)) if raw_ver else ""
            if clean_ver:
                matched = (
                    db.query(GovernedModel)
                    .filter(
                        GovernedModel.model_family == primary_family,
                        GovernedModel.semantic_version == clean_ver,
                    )
                    .first()
                )

        if matched is None:
            matched = (
                db.query(GovernedModel)
                .filter(
                    GovernedModel.model_family == primary_family,
                    GovernedModel.lifecycle_status == "production",
                )
                .order_by(desc(GovernedModel.updated_at))
                .first()
            )
    except Exception as exc:
        logger.warning("Governance provenance lookup skipped: %s", exc)

    pub = _serialize_public_model(matched)
    gov_meta: dict[str, Any] = {
        "governed": pub is not None,
        "requested_engine": precheck.get("requested_engine", engine),
        "effective_engine": engine,
        "fallback_triggered": bool(precheck.get("fallback_triggered", False)),
        "fallback_reason": precheck.get("fallback_reason"),
    }
    if pub is not None:
        gov_meta.update(
            {
                "governed_model_id": pub["id"],
                "model_name": pub["model_name"],
                "model_family": pub["model_family"],
                "semantic_version": pub["semantic_version"],
                "lifecycle_status": pub["lifecycle_status"],
                "compliance_status": pub["compliance_status"],
                "drift_status": pub["drift_status"],
                "dataset_version": pub["dataset_version"],
            }
        )
    metrics["governance"] = gov_meta
    return metrics
