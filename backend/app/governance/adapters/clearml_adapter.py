"""ClearML Native Model Registry adapter with deterministic offline mock fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from backend.app.governance.config import governance_settings


@dataclass
class ClearMLVerificationResult:
    verified: bool
    is_mock: bool
    clearml_model_id: str
    lifecycle_status: str
    details: dict[str, Any]


class ClearMLRegistryProtocol(Protocol):
    """Interface decoupling governance services from ClearML network SDK calls."""

    def verify_model_artifact(
        self, *, clearml_model_id: str, expected_sha256: str
    ) -> ClearMLVerificationResult: ...

    def sync_lifecycle_status(
        self,
        *,
        clearml_model_id: str,
        target_status: str,
        model_family: str,
    ) -> ClearMLVerificationResult: ...


class MockClearMLRegistryAdapter:
    """Offline deterministic adapter clearly marked as mock for dev & automated tests."""

    def __init__(self) -> None:
        self._synced_stages: dict[str, str] = {}

    def verify_model_artifact(
        self, *, clearml_model_id: str, expected_sha256: str
    ) -> ClearMLVerificationResult:
        return ClearMLVerificationResult(
            verified=bool(clearml_model_id and len(expected_sha256) == 64),
            is_mock=True,
            clearml_model_id=clearml_model_id,
            lifecycle_status=self._synced_stages.get(clearml_model_id, "unknown"),
            details={
                "mock_adapter": True,
                "checked_sha256": expected_sha256,
            },
        )

    def sync_lifecycle_status(
        self,
        *,
        clearml_model_id: str,
        target_status: str,
        model_family: str,
    ) -> ClearMLVerificationResult:
        self._synced_stages[clearml_model_id] = target_status
        return ClearMLVerificationResult(
            verified=True,
            is_mock=True,
            clearml_model_id=clearml_model_id,
            lifecycle_status=target_status,
            details={"mock_adapter": True, "model_family": model_family},
        )


class LiveClearMLRegistryAdapter:
    """Lightweight ClearML REST adapter (no PyTorch or src/ dependencies required in backend)."""

    def __init__(
        self,
        *,
        api_host: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        import os

        self.api_host = (
            api_host
            or governance_settings.CLEARML_API_HOST
            or os.getenv("CLEARML_API_HOST")
            or "https://api.clear.ml"
        ).strip().rstrip("/")
        self.access_key = (
            access_key
            if access_key is not None
            else (governance_settings.CLEARML_API_ACCESS_KEY or os.getenv("CLEARML_API_ACCESS_KEY", ""))
        ).strip()
        self.secret_key = (
            secret_key
            if secret_key is not None
            else (governance_settings.CLEARML_API_SECRET_KEY or os.getenv("CLEARML_API_SECRET_KEY", ""))
        ).strip()
        self.timeout_seconds = timeout_seconds

    def _authenticate(self) -> str:
        import requests

        if not self.access_key or not self.secret_key:
            raise RuntimeError(
                "CLEARML_API_ACCESS_KEY and CLEARML_API_SECRET_KEY must be set when GOV_CLEARML_MODE='clearml'."
            )
        resp = requests.get(
            f"{self.api_host}/auth.login",
            auth=(self.access_key, self.secret_key),
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        body = resp.json()
        token = ((body.get("data") or {}).get("token") or "").strip()
        if not token:
            raise RuntimeError("ClearML /auth.login succeeded without returning a session token.")
        return token

    def _post_api(self, token: str, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        import requests

        resp = requests.post(
            f"{self.api_host}/{endpoint.lstrip('/')}",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json=payload,
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        body = resp.json()
        meta = body.get("meta") or {}
        result_code = meta.get("result_code", resp.status_code)
        if int(result_code) >= 400:
            msg = meta.get("result_msg") or f"ClearML {endpoint} failed with code {result_code}"
            raise RuntimeError(msg)
        return body.get("data") or {}

    def verify_model_artifact(
        self, *, clearml_model_id: str, expected_sha256: str
    ) -> ClearMLVerificationResult:
        token = self._authenticate()
        data = self._post_api(token, "models.get_by_id", {"model": clearml_model_id})
        model_doc = data.get("model") or {}
        meta = model_doc.get("metadata") or {}

        sha_entry = meta.get("checkpoint_sha256")
        recorded_sha = (
            sha_entry.get("value") if isinstance(sha_entry, dict) else sha_entry
        ) or ""
        verified = bool(recorded_sha) and str(recorded_sha).lower() == expected_sha256.lower()

        stage_entry = meta.get("lifecycle_status")
        stage = (stage_entry.get("value") if isinstance(stage_entry, dict) else stage_entry) or ""
        if not stage:
            for tag in model_doc.get("tags") or []:
                if isinstance(tag, str) and tag.startswith("stage:"):
                    stage = tag.split(":", 1)[1]
                    break

        return ClearMLVerificationResult(
            verified=verified,
            is_mock=False,
            clearml_model_id=clearml_model_id,
            lifecycle_status=str(stage or "unknown"),
            details={
                "clearml_recorded_sha256": str(recorded_sha),
                "tags": list(model_doc.get("tags") or []),
                "uri": model_doc.get("uri") or "",
            },
        )

    def sync_lifecycle_status(
        self,
        *,
        clearml_model_id: str,
        target_status: str,
        model_family: str,
    ) -> ClearMLVerificationResult:
        token = self._authenticate()
        data = self._post_api(token, "models.get_by_id", {"model": clearml_model_id})
        model_doc = data.get("model") or {}
        existing_tags = [
            t for t in (model_doc.get("tags") or []) if isinstance(t, str) and not t.startswith("stage:")
        ]
        family_tag = f"family:{model_family}"
        if model_family and family_tag not in existing_tags:
            existing_tags.append(family_tag)
        new_tags = existing_tags + [f"stage:{target_status}"]

        self._post_api(
            token,
            "models.edit",
            {"model": clearml_model_id, "tags": new_tags},
        )
        try:
            self._post_api(
                token,
                "models.add_or_update_metadata",
                {
                    "model": clearml_model_id,
                    "metadata": {
                        "lifecycle_status": {
                            "key": "lifecycle_status",
                            "type": "str",
                            "value": target_status,
                        }
                    },
                    "replace": False,
                },
            )
        except Exception:
            # Tag update (`stage:<target_status>`) is authoritative in ClearML query filters
            pass

        return ClearMLVerificationResult(
            verified=True,
            is_mock=False,
            clearml_model_id=clearml_model_id,
            lifecycle_status=target_status,
            details={"tags": new_tags, "model_family": model_family},
        )


_default_mock_adapter = MockClearMLRegistryAdapter()


def get_clearml_adapter() -> ClearMLRegistryProtocol:
    """Return live ClearML adapter or deterministic mock adapter based on GOV_CLEARML_MODE."""
    if governance_settings.GOV_CLEARML_MODE == "clearml":
        return LiveClearMLRegistryAdapter()
    return _default_mock_adapter
