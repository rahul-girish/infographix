"""Prometheus /metrics scrape endpoint, drift report, and Grafana alert webhook bridge."""

from __future__ import annotations

import hmac
import logging
import threading
import time
from typing import Any

import requests
from fastapi import APIRouter, HTTPException, Request, Response, status

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Monitoring"])

_ALERT_LOCK = threading.Lock()
_LAST_DISPATCH_MONO: float = 0.0


@router.get("/metrics", include_in_schema=True)
def prometheus_metrics(request: Request) -> Response:
    """Expose service and ML telemetry in Prometheus text exposition format."""
    settings = request.app.state.settings
    expected_token = (getattr(settings, "METRICS_AUTH_TOKEN", None) or "").strip()
    if expected_token:
        auth_header = request.headers.get("authorization", "")
        prefix = "Bearer "
        provided = auth_header[len(prefix) :].strip() if auth_header.startswith(prefix) else ""
        if not provided or not hmac.compare_digest(provided, expected_token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing metrics bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    metrics = request.app.state.metrics
    payload, content_type = metrics.render_prometheus()
    return Response(content=payload, media_type=content_type)


@router.get("/v1/monitoring/drift")
def drift_status(request: Request) -> dict:
    """Return current rolling-window data drift report and Grafana Cloud push status."""
    drift_monitor = getattr(request.app.state, "drift_monitor", None)
    pusher = getattr(request.app.state, "grafana_pusher", None)
    report = drift_monitor.get_snapshot() if drift_monitor is not None else {"ready": False}
    report["grafana_cloud_push"] = {
        "enabled": pusher is not None,
        "push_count": getattr(pusher, "push_count", 0),
        "last_push_ok": getattr(pusher, "last_push_ok", None),
        "last_error": getattr(pusher, "last_error", None),
    }
    return report


@router.post("/v1/monitoring/alert-webhook")
async def grafana_alert_webhook(request: Request) -> dict[str, Any]:
    """Receive Grafana Cloud Alerting webhook and dispatch GitHub Actions retraining.

    Translates Grafana's alert JSON into GitHub's `repository_dispatch` API
    (`event_type: "drift-detected"`) with shared-secret authentication and cooldown.
    """
    global _LAST_DISPATCH_MONO
    settings = request.app.state.settings

    expected_secret = (getattr(settings, "ALERT_WEBHOOK_SECRET", None) or "").strip()
    if expected_secret:
        auth_header = request.headers.get("authorization", "")
        header_secret = request.headers.get("x-alert-secret", "").strip()
        provided = (
            auth_header[len("Bearer ") :].strip()
            if auth_header.startswith("Bearer ")
            else header_secret
        )
        if not provided or not hmac.compare_digest(provided, expected_secret):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing alert webhook secret.",
            )

    try:
        payload = await request.json()
    except Exception:
        payload = {}

    alert_status = str(payload.get("status", "firing")).lower()
    if alert_status != "firing":
        return {"status": "ignored", "reason": f"alert status is '{alert_status}', not 'firing'"}

    gh_token = (getattr(settings, "GITHUB_DISPATCH_TOKEN", None) or "").strip()
    gh_repo = (getattr(settings, "GITHUB_REPO", "") or "").strip()
    if not gh_token or not gh_repo:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GITHUB_DISPATCH_TOKEN or GITHUB_REPO is not configured on inference_service.",
        )

    cooldown = float(getattr(settings, "ALERT_RETRAIN_COOLDOWN_SECONDS", 3600.0))
    now = time.monotonic()
    with _ALERT_LOCK:
        if _LAST_DISPATCH_MONO > 0.0 and (now - _LAST_DISPATCH_MONO) < cooldown:
            remaining = round(cooldown - (now - _LAST_DISPATCH_MONO), 1)
            return {"status": "cooldown_active", "retry_after_seconds": remaining}
        _LAST_DISPATCH_MONO = now

    drift_monitor = getattr(request.app.state, "drift_monitor", None)
    drift_snap = drift_monitor.get_snapshot() if drift_monitor is not None else {}
    dispatch_url = f"https://api.github.com/repos/{gh_repo}/dispatches"
    dispatch_body = {
        "event_type": "drift-detected",
        "client_payload": {
            "source": "grafana_alert_webhook",
            "alert_title": str(payload.get("title") or payload.get("ruleName") or "Data Drift Alert"),
            "overall_psi": drift_snap.get("overall_psi", 0.0),
            "window_samples": drift_snap.get("window_samples", 0),
        },
    }

    resp = requests.post(
        dispatch_url,
        json=dispatch_body,
        headers={
            "Authorization": f"Bearer {gh_token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        timeout=15.0,
    )
    if resp.status_code not in (200, 201, 202, 204):
        with _ALERT_LOCK:
            _LAST_DISPATCH_MONO = 0.0
        logger.error("GitHub repository_dispatch failed: HTTP %s %s", resp.status_code, resp.text[:200])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"GitHub repository_dispatch failed with HTTP {resp.status_code}.",
        )

    logger.info("Dispatched GitHub Actions retraining event 'drift-detected' to %s", gh_repo)
    return {"status": "dispatched", "event_type": "drift-detected", "repo": gh_repo}
