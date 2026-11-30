# SPDX-License-Identifier: GPL-3.0-or-later
"""Unified hardened FastAPI REST boundary for OmniLSS Core.

Shares the persistent SQLite model registry with ``omnilss.api.grpc.server``,
enforces streaming body-size limits (including ``Transfer-Encoding: chunked``),
timing-safe Bearer token auth, fail-closed non-loopback bind guards, bounded
family admission, and an optional asynchronous job queue for long fits.
"""

from __future__ import annotations

from collections.abc import Callable
import hmac
import json
import math
import os
import time
from typing import Any

try:  # Keep importing this module safe when optional web extras are absent.
    from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
    from fastapi.responses import JSONResponse, PlainTextResponse
    from pydantic import BaseModel

    _FASTAPI_INSTALLED = True
except Exception:  # pragma: no cover - exercised only without FastAPI installed
    _FASTAPI_INSTALLED = False
    Depends = None  # type: ignore[assignment]
    FastAPI = None  # type: ignore[assignment,misc]
    Header = None  # type: ignore[assignment]
    HTTPException = RuntimeError  # type: ignore[assignment,misc]
    Request = Any  # type: ignore[assignment,misc]
    status = None  # type: ignore[assignment]
    JSONResponse = None  # type: ignore[assignment,misc]
    PlainTextResponse = None  # type: ignore[assignment,misc]
    BaseModel = object  # type: ignore[assignment,misc]

from .job_queue import FitJobManager

MAX_JSON_BODY_BYTES = 1_000_000  # 1 MiB
RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_MAX_REQUESTS = 300
RATE_LIMIT_MAX_CLIENTS = 10_000
MAX_CANDIDATE_FAMILIES = 25
#: Highest ``k=`` (basis dimension) a request may ask for.  ``te(x, k=5000)``
#: builds an n x 5000 design matrix from a 1 MiB payload.
MAX_BASIS_DIMENSION = 30

_RATE_LIMIT_STATE: dict[str, list[float]] = {}


def _prune_rate_limit_state(
    now: float, *, max_clients: int = RATE_LIMIT_MAX_CLIENTS
) -> None:
    """Drop expired client buckets and enforce an upper bound on tracked clients."""
    stale_clients = [
        key
        for key, timestamps in _RATE_LIMIT_STATE.items()
        if not timestamps or (now - timestamps[-1]) >= RATE_LIMIT_WINDOW_SECONDS
    ]
    for key in stale_clients:
        _RATE_LIMIT_STATE.pop(key, None)

    if len(_RATE_LIMIT_STATE) > max_clients:
        overflow = len(_RATE_LIMIT_STATE) - max_clients
        oldest = sorted(
            _RATE_LIMIT_STATE.items(),
            key=lambda item: item[1][-1] if item[1] else -1.0,
        )[:overflow]
        for key, _ in oldest:
            _RATE_LIMIT_STATE.pop(key, None)


def _check_rate_limit(
    client: str,
    now: float | None = None,
    *,
    max_requests: int | None = None,
    max_clients: int | None = None,
) -> bool:
    """Return True when the request is allowed, False when rate-limited."""
    req_limit = RATE_LIMIT_MAX_REQUESTS if max_requests is None else int(max_requests)
    client_limit = RATE_LIMIT_MAX_CLIENTS if max_clients is None else int(max_clients)
    ts = time.monotonic() if now is None else float(now)
    if len(_RATE_LIMIT_STATE) >= client_limit and client not in _RATE_LIMIT_STATE:
        _prune_rate_limit_state(ts, max_clients=client_limit)

    window = [
        t
        for t in _RATE_LIMIT_STATE.get(client, [])
        if ts - t < RATE_LIMIT_WINDOW_SECONDS
    ]
    if len(window) >= req_limit:
        _RATE_LIMIT_STATE[client] = window
        return False
    window.append(ts)
    _RATE_LIMIT_STATE[client] = window

    if len(_RATE_LIMIT_STATE) > client_limit:
        _prune_rate_limit_state(ts, max_clients=client_limit)
    return True


def _check_content_length(
    content_length: str | None, *, max_bytes: int | None = None
) -> bool:
    """Return False when Content-Length exceeds the configured limit."""
    limit = MAX_JSON_BODY_BYTES if max_bytes is None else int(max_bytes)
    if content_length and content_length.isdigit():
        return int(content_length) <= limit
    return True


def validate_http_bind_security(host: str, token: str) -> None:
    """Fail-closed bind guard: refuse non-loopback HTTP binds without an API token."""
    if not token and str(host).strip() not in {"127.0.0.1", "localhost", "::1"}:
        raise RuntimeError(
            "OMNILSS_API_TOKEN is not set; refusing to bind HTTP service on non-loopback "
            f"host {host!r}. Set OMNILSS_API_TOKEN or bind to 127.0.0.1."
        )


def check_auth(
    authorization: str = Header(default="") if _FASTAPI_INSTALLED else "",
) -> None:
    """Timing-safe Bearer token check when OMNILSS_API_TOKEN is configured."""
    api_token = os.getenv("OMNILSS_API_TOKEN", "")
    if not api_token:
        return
    expected = f"Bearer {api_token}"
    if not hmac.compare_digest(authorization or "", expected):
        if _FASTAPI_INSTALLED:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)
        raise PermissionError("Unauthorized")


_check_auth = check_auth


if _FASTAPI_INSTALLED:

    class FitRequest(BaseModel):
        formula: str
        family: str
        data: dict[str, Any]
        sigma_formula: str = "~ 1"
        nu_formula: str | None = None
        tau_formula: str | None = None
        parameter_formulas: dict[str, str] | None = None
        method: str = "RS"
        max_iter: int | None = None
        verbose: bool = False

    class PredictRequest(BaseModel):
        model_id: str
        newdata: dict[str, Any]

    class DistributionSelectRequest(BaseModel):
        formula: str
        data: dict[str, Any]
        candidate_families: list[str] = ["NO"]
        sigma_formula: str = "~ 1"
        method: str = "RS"
        gaic_k: float = 2.0

else:  # pragma: no cover
    FitRequest = Any  # type: ignore[assignment,misc]
    PredictRequest = Any  # type: ignore[assignment,misc]
    DistributionSelectRequest = Any  # type: ignore[assignment,misc]


async def _send_json_error(
    send: Any, status_code: int, payload: dict[str, Any]
) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": int(status_code),
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


class _StreamingBodyLimitMiddleware:
    """Pure ASGI middleware enforcing streaming request size and per-client rate limits."""

    def __init__(
        self,
        app: Any,
        *,
        max_body_bytes: int = MAX_JSON_BODY_BYTES,
        max_requests: Callable[[], int] | None = None,
        max_clients: Callable[[], int] | None = None,
    ) -> None:
        self.app = app
        self.max_body_bytes = int(max_body_bytes)
        self._max_requests = max_requests
        self._max_clients = max_clients

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", ())
        }
        if not _check_content_length(
            headers.get("content-length"), max_bytes=self.max_body_bytes
        ):
            await _send_json_error(send, 413, {"error": "request body too large"})
            return

        client_info = scope.get("client")
        client_host = client_info[0] if client_info else "unknown"
        if not _check_rate_limit(
            client_host,
            max_requests=self._max_requests() if self._max_requests else None,
            max_clients=self._max_clients() if self._max_clients else None,
        ):
            await _send_json_error(send, 429, {"error": "rate limit exceeded"})
            return

        method = str(scope.get("method", "GET")).upper()
        if method not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        chunks: list[bytes] = []
        total = 0
        saw_request = False
        while True:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                return
            if msg_type == "http.request":
                saw_request = True
                chunk = message.get("body", b"")
                total += len(chunk)
                if total > self.max_body_bytes:
                    await _send_json_error(
                        send, 413, {"error": "request body too large"}
                    )
                    return
                chunks.append(chunk)
                if not message.get("more_body", False):
                    break
            else:
                break

        full_body = b"".join(chunks) if saw_request else b""
        delivered = False

        async def _replay_receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {
                    "type": "http.request",
                    "body": full_body,
                    "more_body": False,
                }
            return await receive()

        await self.app(scope, _replay_receive, send)


def _execute_fit_payload(payload: dict[str, Any], registry: Any) -> dict[str, Any]:
    """Validate and run a synchronous fit + persistent save against ``registry``."""
    from ... import gamlss
    from ...family_capabilities import require_production_family_route
    from ...formula_parser import basis_dimensions_exceeding, has_smooth_terms

    family = str(payload.get("family", "")).strip()
    formula = str(payload.get("formula", "")).strip()
    if not family or not formula:
        raise ValueError("fit requires non-empty family and formula")
    method = str(payload.get("method", "RS")).strip() or "RS"
    sigma_formula = str(payload.get("sigma_formula") or "~ 1")
    nu_formula = payload.get("nu_formula")
    tau_formula = payload.get("tau_formula")
    param_formulas = dict(payload.get("parameter_formulas") or {})
    if nu_formula:
        param_formulas["nu"] = str(nu_formula)
    if tau_formula:
        param_formulas["tau"] = str(tau_formula)

    if method.upper() == "CG":
        formulas_to_check = [formula, sigma_formula, *param_formulas.values()]
        if any(has_smooth_terms(str(f)) for f in formulas_to_check if f):
            raise ValueError(
                "method='CG' does not support penalized smooth terms; use method='RS' or method='auto'."
            )

    # An unbounded `k` lets a caller ask for an n x k design matrix: `te(x, k=5000)`
    # on a 1 MiB request is a cheap denial of service.  The master plan requires
    # this cap (Stage 3, Week 19-21) and the library intentionally does not impose
    # one, so it belongs here, at the request boundary.
    oversized = basis_dimensions_exceeding(
        [formula, sigma_formula, *param_formulas.values()], MAX_BASIS_DIMENSION
    )
    if oversized:
        raise ValueError(
            "basis dimension k exceeds the service limit "
            f"({MAX_BASIS_DIMENSION}): {sorted(oversized)}"
        )

    require_production_family_route(family, method, route="http")

    raw_max_iter = payload.get("max_iter")
    if raw_max_iter is not None and not (1 <= int(raw_max_iter) <= 1000):
        raise ValueError("max_iter must be between 1 and 1000")

    data = payload.get("data")
    if not isinstance(data, dict):
        raise ValueError("fit requires data as a JSON object")

    kwargs: dict[str, Any] = {
        "formula": formula,
        "family": family,
        "data": dict(data),
        "sigma_formula": sigma_formula,
        "method": method,
        "verbose": bool(payload.get("verbose", False)),
    }
    if "weights" in kwargs["data"]:
        kwargs["weights"] = kwargs["data"].pop("weights")
    if param_formulas:
        kwargs["parameter_formulas"] = param_formulas
    if raw_max_iter is not None:
        kwargs["max_iter"] = int(raw_max_iter)

    model = gamlss(**kwargs)
    model_id = registry.save(model)
    slots = dict(getattr(model, "additional_slots", {}) or {})
    converged = slots.get(
        "rs_converged", slots.get("cg_converged", slots.get("converged", True))
    )
    return {
        "success": True,
        "model_id": model_id,
        "deviance": float(model.g_dev),
        "iterations": int(model.iter),
        "converged": bool(converged),
    }


def _extract_fit_payload(req: FitRequest) -> dict[str, Any]:
    return {
        "formula": req.formula,
        "family": req.family,
        "data": req.data,
        "sigma_formula": req.sigma_formula,
        "nu_formula": req.nu_formula,
        "tau_formula": req.tau_formula,
        "parameter_formulas": req.parameter_formulas,
        "method": req.method,
        "max_iter": req.max_iter,
        "verbose": req.verbose,
    }


def create_app(
    *,
    registry_getter: Callable[[], Any] | None = None,
    job_manager: FitJobManager | None = None,
    max_body_bytes: int = MAX_JSON_BODY_BYTES,
    auth_dependency: Callable[..., None] | None = None,
):
    """Build the unified hardened FastAPI service application."""
    if not _FASTAPI_INSTALLED:  # pragma: no cover
        raise RuntimeError(
            "FastAPI runtime is unavailable. Install with `pip install fastapi uvicorn`."
        )

    from ... import gamlss
    from ...family_capabilities import (
        ProductionFamilyRejectedError,
        capability_matrix,
        method_route_capability_report,
        require_production_family_route,
    )
    from ...formula_parser import has_smooth_terms
    from ...prediction import PredictionSchemaError
    from ..grpc import server as grpc_server

    get_registry = registry_getter or (lambda: grpc_server.REGISTRY)
    jobs = job_manager or FitJobManager()
    auth_dep = auth_dependency or check_auth

    def _error_detail(exc: Exception) -> dict[str, Any] | str:
        text = grpc_server._error_text(exc)
        try:
            payload = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            if isinstance(exc, ValueError):
                return str(exc)
            return text
        return payload if isinstance(payload, dict) else text

    def _registry_health_counts(reg: Any) -> dict[str, int]:
        if hasattr(reg, "health_summary"):
            return dict(reg.health_summary())
        return dict(grpc_server._audit_metrics(reg.audit()))

    app = FastAPI(title="OmniLSS REST API", version="v1")
    app.add_middleware(_StreamingBodyLimitMiddleware, max_body_bytes=max_body_bytes)
    app.state.job_manager = jobs

    audit_metrics = {
        "audit_requests_total": 0,
        "metrics_requests_total": 0,
        "cleanup_requests_total": 0,
        "cleanup_deleted_models_total": 0,
        "unhealthy_models": 0,
    }

    @app.get("/health")
    def health() -> dict[str, Any]:
        reg = get_registry()
        counts = _registry_health_counts(reg)
        unhealthy = int(counts["unhealthy_models"])
        return {
            "status": "degraded" if unhealthy else "ok",
            "service": "omnilss-fastapi",
            "model_count": int(counts["total_models"]),
            "unhealthy_model_count": unhealthy,
        }

    @app.get("/models")
    def list_models(_: None = Depends(auth_dep)) -> dict[str, list[str]]:
        return {"model_ids": get_registry().list_ids()}

    @app.get("/models/audit")
    def audit_models(_: None = Depends(auth_dep)) -> dict[str, Any]:
        entries = get_registry().audit()
        unhealthy = [
            item
            for item in entries
            if not item["integrity_ok"] or not item["capability_ok"]
        ]
        metrics = grpc_server._audit_metrics(entries)
        audit_metrics["audit_requests_total"] += 1
        audit_metrics["unhealthy_models"] = len(unhealthy)
        return {
            "status": "degraded" if unhealthy else "ok",
            "models": entries,
            "unhealthy_model_count": len(unhealthy),
            "metrics": metrics,
        }

    @app.get("/models/audit/metrics")
    def audit_metrics_endpoint(_: None = Depends(auth_dep)) -> dict[str, int]:
        counts = _registry_health_counts(get_registry())
        audit_metrics["metrics_requests_total"] += 1
        return {**audit_metrics, **counts}

    @app.get("/metrics")
    def prometheus_metrics() -> Any:
        counts = _registry_health_counts(get_registry())
        audit_metrics["metrics_requests_total"] += 1
        lines = [
            "# HELP omnilss_registry_models_total Registered model artifacts.",
            "# TYPE omnilss_registry_models_total gauge",
            f"omnilss_registry_models_total {counts['total_models']}",
            "# HELP omnilss_registry_healthy_models Registered healthy artifacts.",
            "# TYPE omnilss_registry_healthy_models gauge",
            f"omnilss_registry_healthy_models {counts['healthy_models']}",
            "# HELP omnilss_registry_unhealthy_models Registered unhealthy artifacts.",
            "# TYPE omnilss_registry_unhealthy_models gauge",
            f"omnilss_registry_unhealthy_models {counts['unhealthy_models']}",
            "# HELP omnilss_registry_integrity_failures Artifact hash failures.",
            "# TYPE omnilss_registry_integrity_failures gauge",
            f"omnilss_registry_integrity_failures {counts['integrity_failures']}",
            "# HELP omnilss_registry_capability_failures Capability replay failures.",
            "# TYPE omnilss_registry_capability_failures gauge",
            f"omnilss_registry_capability_failures {counts['capability_failures']}",
        ]
        return PlainTextResponse(
            "\n".join(lines) + "\n", media_type="text/plain; version=0.0.4"
        )

    @app.post("/models/audit/cleanup")
    def cleanup_audit(_: None = Depends(auth_dep)) -> dict[str, Any]:
        reg = get_registry()
        entries = reg.audit()
        removed = []
        audit_metrics["cleanup_requests_total"] += 1
        for item in entries:
            if not item["integrity_ok"] or not item["capability_ok"]:
                if reg.delete(item["model_id"]):
                    removed.append(item["model_id"])
        audit_metrics["cleanup_deleted_models_total"] += len(removed)
        return {
            "deleted_model_ids": removed,
            "deleted_count": len(removed),
            "reason": "unhealthy_artifact",
        }

    @app.get("/capabilities")
    def capabilities(_: None = Depends(auth_dep)) -> dict[str, Any]:
        return capability_matrix()

    @app.get("/route-capability")
    def route_capability(
        family: str,
        method: str,
        strict: bool = False,
        formula: str | None = None,
        sigma_formula: str | None = None,
        nu_formula: str | None = None,
        tau_formula: str | None = None,
        _: None = Depends(auth_dep),
    ) -> dict[str, Any]:
        formulas = {
            key: value
            for key, value in {
                "mu": formula,
                "sigma": sigma_formula,
                "nu": nu_formula,
                "tau": tau_formula,
            }.items()
            if value
        }
        return method_route_capability_report(
            family, method, strict=strict, formulas=formulas
        )

    @app.delete("/models/{model_id}")
    def delete_model(model_id: str, _: None = Depends(auth_dep)) -> dict[str, Any]:
        deleted = get_registry().delete(model_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="model not found")
        return {"deleted": True, "model_id": model_id}

    @app.get("/diagnostics/{model_id}")
    def diagnostics(model_id: str, _: None = Depends(auth_dep)) -> dict[str, Any]:
        try:
            model = get_registry().load(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model not found") from exc
        return {"deviance": float(model.g_dev), "iter": int(model.iter)}

    @app.post("/fit")
    def fit(req: FitRequest, _: None = Depends(auth_dep)) -> dict[str, Any]:
        """Fit a model synchronously in the threadpool via shared production admission."""
        payload = _extract_fit_payload(req)
        try:
            return _execute_fit_payload(payload, get_registry())
        except ProductionFamilyRejectedError as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "type": "production_family_rejected",
                    "family": req.family,
                    "method": req.method,
                    "message": str(exc),
                },
            ) from exc
        except ValueError as exc:
            msg = str(exc)
            if "does not support penalized smooth terms" in msg:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "type": "method_capability_error",
                        "code": "smooth_terms_unsupported_for_method",
                        "method": "CG",
                        "message": msg,
                    },
                ) from exc
            if "basis dimension k exceeds" in msg:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "type": "request_limit_error",
                        "code": "basis_dimension_exceeded",
                        "limit": MAX_BASIS_DIMENSION,
                        "message": msg,
                    },
                ) from exc
            raise HTTPException(status_code=400, detail=msg) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/jobs/fit", status_code=202)
    def submit_fit_job(req: FitRequest, _: None = Depends(auth_dep)) -> dict[str, Any]:
        """Submit an asynchronous fit job executed by the bounded worker pool."""
        payload = _extract_fit_payload(req)
        family = str(payload.get("family", "")).strip()
        formula = str(payload.get("formula", "")).strip()
        method = str(payload.get("method", "RS")).strip() or "RS"
        if not family or not formula:
            raise HTTPException(
                status_code=400, detail="fit requires non-empty family and formula"
            )
        if payload.get("max_iter") is not None and not (
            1 <= int(payload["max_iter"]) <= 1000
        ):
            raise HTTPException(
                status_code=400, detail="max_iter must be between 1 and 1000"
            )
        try:
            require_production_family_route(family, method, route="http")
        except ProductionFamilyRejectedError as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "type": "production_family_rejected",
                    "family": family,
                    "method": method,
                    "message": str(exc),
                },
            ) from exc

        reg = get_registry()
        try:
            return jobs.submit(
                _execute_fit_payload,
                payload,
                reg,
                safe_error_fn=_error_detail,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

    @app.get("/jobs/{job_id}")
    def get_fit_job(job_id: str, _: None = Depends(auth_dep)) -> dict[str, Any]:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job

    def _run_predict(model_id: str, newdata: dict[str, Any]) -> dict[str, Any]:
        try:
            model = get_registry().load(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model not found") from exc
        try:
            params = model.predict_params(newdata)
            return {
                "success": True,
                "model_id": model_id,
                "params": {
                    k: v.tolist() if hasattr(v, "tolist") else list(v)
                    for k, v in params.items()
                },
            }
        except PredictionSchemaError as exc:
            raise HTTPException(status_code=400, detail=exc.to_dict()) from exc
        except KeyError as exc:
            raise HTTPException(
                status_code=400, detail="Missing variable in newdata"
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/predict")
    def predict(req: PredictRequest, _: None = Depends(auth_dep)) -> dict[str, Any]:
        return _run_predict(req.model_id, req.newdata)

    @app.post("/models/{model_id}/predict")
    def predict_by_id(
        model_id: str, payload: dict[str, Any], _: None = Depends(auth_dep)
    ) -> dict[str, Any]:
        newdata = payload.get("newdata", payload)
        if not isinstance(newdata, dict):
            raise HTTPException(
                status_code=400, detail="predict requires newdata as a JSON object"
            )
        return _run_predict(model_id, newdata)

    @app.post("/distributions/select")
    def distributions_select(
        req: DistributionSelectRequest, _: None = Depends(auth_dep)
    ) -> dict[str, Any]:
        if len(req.candidate_families) > MAX_CANDIDATE_FAMILIES:
            raise HTTPException(
                status_code=400,
                detail=f"too many candidate families: {len(req.candidate_families)} > {MAX_CANDIDATE_FAMILIES}",
            )
        if str(req.method).upper() == "CG":
            if any(has_smooth_terms(v) for v in (req.formula, req.sigma_formula) if v):
                raise HTTPException(
                    status_code=400,
                    detail={
                        "type": "method_capability_error",
                        "code": "smooth_terms_unsupported_for_method",
                        "method": "CG",
                        "message": "method='CG' does not support penalized smooth terms; use method='RS' or method='auto'.",
                    },
                )
        n_obs = max(
            (len(v) for v in req.data.values() if hasattr(v, "__len__")), default=1
        )
        rows: list[dict[str, Any]] = []
        for family in req.candidate_families:
            try:
                require_production_family_route(family, req.method, route="http")
                fit_data = dict(req.data)
                kwargs: dict[str, Any] = {
                    "formula": req.formula,
                    "family": family,
                    "data": fit_data,
                    "sigma_formula": req.sigma_formula,
                    "method": req.method,
                }
                if "weights" in fit_data:
                    kwargs["weights"] = fit_data.pop("weights")
                model = gamlss(**kwargs)
                deviance = float(model.g_dev)
                parameter_count = sum(
                    len(v) for v in getattr(model, "coefficients", {}).values()
                )
                rows.append(
                    {
                        "family": family,
                        "deviance": deviance,
                        "aic": deviance + 2.0 * parameter_count,
                        "bic": deviance + math.log(max(n_obs, 2)) * parameter_count,
                        "gaic": deviance + float(req.gaic_k) * parameter_count,
                        "parameter_count": parameter_count,
                        "iterations": int(model.iter),
                    }
                )
            except ProductionFamilyRejectedError:
                rows.append({"family": family, "error": "family_not_admitted"})
            except Exception:
                rows.append({"family": family, "error": "fit_failed"})

        successful = [row for row in rows if "deviance" in row]
        if not successful:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "no candidate family fit succeeded",
                    "candidates": rows,
                },
            )
        ranked = sorted(successful, key=lambda row: row["gaic"])
        return {
            "selected_family": ranked[0]["family"],
            "best": ranked[0],
            "candidates": rows,
        }

    app._omnilss_handlers = {  # type: ignore[attr-defined]
        "fit": fit,
        "predict": predict,
        "diagnostics": diagnostics,
        "list_models": list_models,
        "delete_model": delete_model,
        "distributions_select": distributions_select,
        "submit_fit_job": submit_fit_job,
        "get_fit_job": get_fit_job,
    }
    return app


__all__ = [
    "DistributionSelectRequest",
    "FitJobManager",
    "FitRequest",
    "MAX_CANDIDATE_FAMILIES",
    "MAX_JSON_BODY_BYTES",
    "PredictRequest",
    "RATE_LIMIT_MAX_CLIENTS",
    "RATE_LIMIT_MAX_REQUESTS",
    "RATE_LIMIT_WINDOW_SECONDS",
    "_RATE_LIMIT_STATE",
    "_check_auth",
    "_check_content_length",
    "_check_rate_limit",
    "check_auth",
    "create_app",
    "validate_http_bind_security",
]
