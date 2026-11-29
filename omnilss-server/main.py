"""Unified FastAPI server entrypoint delegating to ``omnilss.api.http.fastapi_server``."""

from __future__ import annotations

import os
from typing import Any

from fastapi import Header

from omnilss.api.grpc.server import REGISTRY
from omnilss.api.http import fastapi_server
from omnilss.api.http.fastapi_server import (
    DistributionSelectRequest,
    FitRequest,
    MAX_CANDIDATE_FAMILIES,
    MAX_JSON_BODY_BYTES,
    PredictRequest,
    RATE_LIMIT_MAX_CLIENTS,
    RATE_LIMIT_MAX_REQUESTS,
    RATE_LIMIT_WINDOW_SECONDS,
    _RATE_LIMIT_STATE,
    create_app,
    validate_http_bind_security,
)

# Fail-closed check when an external launcher explicitly configures a non-loopback host.
_BIND_HOST = os.getenv("OMNILSS_BIND_HOST", "")
if _BIND_HOST:
    validate_http_bind_security(_BIND_HOST, os.getenv("OMNILSS_API_TOKEN", ""))


def _check_auth(authorization: str = Header(default="")) -> None:
    fastapi_server.check_auth(authorization)


def _check_content_length(content_length: str | None) -> bool:
    return fastapi_server._check_content_length(
        content_length, max_bytes=MAX_JSON_BODY_BYTES
    )


def _check_rate_limit(client: str, now: float | None = None) -> bool:
    return fastapi_server._check_rate_limit(
        client,
        now=now,
        max_requests=RATE_LIMIT_MAX_REQUESTS,
        max_clients=RATE_LIMIT_MAX_CLIENTS,
    )


app = create_app(
    registry_getter=lambda: REGISTRY,
    max_body_bytes=MAX_JSON_BODY_BYTES,
    auth_dependency=_check_auth,
)
app.title = "omnilss-server"

_HANDLERS = app._omnilss_handlers  # type: ignore[attr-defined]


def fit(req: FitRequest, _: None = None) -> dict[str, Any]:
    return _HANDLERS["fit"](req, None)


def predict(req: PredictRequest, _: None = None) -> dict[str, Any]:
    return _HANDLERS["predict"](req, None)


def diagnostics(model_id: str, _: None = None) -> dict[str, Any]:
    return _HANDLERS["diagnostics"](model_id, None)


def list_models(_: None = None) -> dict[str, list[str]]:
    return _HANDLERS["list_models"](None)


def delete_model(model_id: str, _: None = None) -> dict[str, Any]:
    return _HANDLERS["delete_model"](model_id, None)


def distributions_select(
    req: DistributionSelectRequest, _: None = None
) -> dict[str, Any]:
    return _HANDLERS["distributions_select"](req, None)


def submit_fit_job(req: FitRequest, _: None = None) -> dict[str, Any]:
    return _HANDLERS["submit_fit_job"](req, None)


def get_fit_job(job_id: str, _: None = None) -> dict[str, Any]:
    return _HANDLERS["get_fit_job"](job_id, None)
