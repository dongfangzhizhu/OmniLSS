# SPDX-License-Identifier: LicenseRef-OmniLSS-Commercial
"""Runnable Pro service: commercial workflows in a separate process.

Route C keeps the public library GPL and puts commercial value in this
independent distribution.  This module is the process entry point: it exposes
Pro's own audit/sharding workflows and proxies core fits strictly through
``OmniLSSCoreClient`` (gRPC IPC).  It deliberately has no import of ``omnilss``.
"""

from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Any, Callable

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from .client import OmniLSSCoreClient
from .compliance_audit import (
    compute_psi,
    create_lineage_manifest,
    verify_lineage_manifest,
)
from .panel_scheduler import plan_panel_shards

CoreClientFactory = Callable[[], Any]


class PanelShardRequest(BaseModel):
    groups: dict[str, dict[str, Any]] = Field(default_factory=dict)
    n_shards: int = 1


class DriftRequest(BaseModel):
    reference: list[float]
    current: list[float]
    bins: int = 10


class LineageRequest(BaseModel):
    model_id: str
    family: str
    formula: str
    data_fingerprints: dict[str, str] = Field(default_factory=dict)
    audit_metrics: dict[str, Any] = Field(default_factory=dict)


class CoreFitRequest(BaseModel):
    formula: str
    family: str
    data: dict[str, Any]
    method: str = "RS"
    max_iter: int = 20


def _default_core_client_factory() -> OmniLSSCoreClient:
    """Build the IPC client from the deployment environment (no core import)."""
    cert_path = os.environ.get("OMNILSS_CORE_ROOT_CERT_PATH")
    root_cert = Path(cert_path).read_bytes() if cert_path else None
    return OmniLSSCoreClient(
        host=os.environ.get("OMNILSS_CORE_HOST", "localhost"),
        port=int(os.environ.get("OMNILSS_CORE_PORT", "50051")),
        tls=os.environ.get("OMNILSS_CORE_TLS", "0") == "1",
        root_cert=root_cert,
        api_token=os.environ.get("OMNILSS_CORE_TOKEN") or None,
    )


def create_app(
    *,
    api_key: str | None = None,
    core_client_factory: CoreClientFactory | None = None,
) -> FastAPI:
    """Create the Pro ASGI app.  Protected routes are fail-closed without a key."""
    configured_key = (
        api_key if api_key is not None else os.environ.get("OMNILSS_PRO_API_KEY")
    )
    client_factory = core_client_factory or _default_core_client_factory
    app = FastAPI(title="OmniLSS Pro", version="0.1.0")

    def _require_key(x_api_key: str | None = Header(default=None)) -> None:
        if not configured_key:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"type": "pro_api_key_not_configured"},
            )
        if not x_api_key or not hmac.compare_digest(x_api_key, configured_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"type": "pro_api_key_rejected"},
            )

    @app.get("/health")
    def health() -> dict[str, Any]:
        # Liveness only: no disk scan, no core round-trip (keeps probes cheap).
        return {"status": "ok", "tier": "pro", "core_transport": "grpc"}

    @app.post("/v1/panel/shards", dependencies=[Depends(_require_key)])
    def panel_shards(request: PanelShardRequest) -> dict[str, Any]:
        if not request.groups:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"type": "empty_panel_groups"},
            )
        if not 1 <= request.n_shards <= 64:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"type": "shard_count_out_of_range", "limit": 64},
            )
        shards = plan_panel_shards(request.groups, request.n_shards)
        return {
            "shards": shards,
            "group_count": len(request.groups),
            "n_shards": request.n_shards,
        }

    @app.post("/v1/audit/drift", dependencies=[Depends(_require_key)])
    def audit_drift(request: DriftRequest) -> dict[str, Any]:
        if not 2 <= request.bins <= 100:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"type": "bin_count_out_of_range", "limit": 100},
            )
        try:
            psi = compute_psi(request.reference, request.current, bins=request.bins)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"type": "drift_input_invalid", "message": str(exc)},
            ) from exc
        return {"psi": psi, "bins": request.bins}

    @app.post("/v1/audit/lineage", dependencies=[Depends(_require_key)])
    def audit_lineage(request: LineageRequest) -> dict[str, Any]:
        manifest = create_lineage_manifest(
            model_id=request.model_id,
            family=request.family,
            formula=request.formula,
            data_fingerprints=request.data_fingerprints,
            audit_metrics=request.audit_metrics,
        )
        return {"manifest": manifest, "verified": verify_lineage_manifest(manifest)}

    @app.post("/v1/core/fit", dependencies=[Depends(_require_key)])
    def core_fit(request: CoreFitRequest) -> dict[str, Any]:
        """Fit through Core's gRPC boundary; Pro never imports the core package."""
        if not 1 <= request.max_iter <= 1000:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"type": "max_iter_out_of_range", "limit": 1000},
            )
        try:
            client = client_factory()
            result = client.fit(
                formula=request.formula,
                family=request.family,
                data=request.data,
                method=request.method,
                max_iter=request.max_iter,
            )
            close = getattr(client, "close", None)
            if callable(close):
                close()
        except Exception as exc:
            # Core's own error text may mention internals; report the class only.
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail={"type": "core_ipc_error", "error": type(exc).__name__},
            ) from exc
        return {"result": result, "core_transport": "grpc"}

    return app


app = create_app()
