"""gRPC service implementation for OmniLSS API boundary.

This module provides a minimal but functional gRPC server implementation.
If generated protobuf stubs are unavailable, importing this module still works,
while `serve()` will raise a clear runtime error.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import logging
import os
import sqlite3
import tempfile
import threading
import time
import uuid
import zipfile
from concurrent import futures
from pathlib import Path
from typing import Any

from ... import gamlss
from ...formula_parser import basis_dimensions_exceeding
from ...family_capabilities import (
    CAPABILITY_MATRIX_VERSION,
    ProductionFamilyRejectedError,
    require_production_family_route,
    method_route_capability_report,
)
from ...prediction import PredictionSchemaError
from ...serialization import (
    compare_model_capability_snapshot,
    load_model_json,
    save_model_json,
    validate_model_json,
)

MODEL_STORE = Path(
    os.getenv(
        "OMNILSS_MODEL_STORE_DIR",
        str(Path(tempfile.gettempdir()) / "omnilss-grpc-models"),
    )
)
MODEL_STORE.mkdir(parents=True, exist_ok=True)
MODEL_DB = Path(
    os.getenv("OMNILSS_MODEL_DB_PATH", str(MODEL_STORE / "registry.sqlite3"))
)
_INITIAL_MODEL_STORE = MODEL_STORE
_INITIAL_MODEL_DB = MODEL_DB


_MODEL_REGISTRY_SCHEMA_VERSION = 2


class ArtifactCapabilityRejectedError(ValueError):
    """Raised when an artifact no longer matches runtime capability policy."""

    def __init__(self, report: dict[str, Any]) -> None:
        self.report = dict(report)
        super().__init__("model artifact capability replay failed")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "artifact_capability_error",
            "code": "capability_replay_failed",
            "message": "model artifact is incompatible with the current capability registry",
            "report": self.report,
        }


class ArtifactIntegrityError(ValueError):
    """Raised when a persisted model artifact no longer matches its hash."""

    def __init__(self, expected: str | None, actual: str | None) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__("model artifact integrity check failed")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "artifact_integrity_error",
            "code": "artifact_hash_mismatch",
            "message": "model artifact failed its integrity check",
        }


def _artifact_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_family_capability(path: Path) -> dict[str, Any]:
    """Read the saved family capability snapshot from a model artifact."""

    with zipfile.ZipFile(path, "r") as zf:
        meta = json.loads(zf.read("meta.json").decode("utf-8"))
    capability = meta.get("family_capability", {})
    return dict(capability) if isinstance(capability, dict) else {}


def _artifact_capability_replay_report(path: Path) -> dict[str, Any]:
    """Replay artifact and capability compatibility against this runtime."""

    validation = validate_model_json(path)
    if not validation["ok"]:
        return {
            "ok": False,
            "family": None,
            "artifact_capability": {},
            "runtime_capability": None,
            "changes": [
                {
                    "code": "artifact_validation_failed",
                    "errors": validation["errors"],
                }
            ],
            "artifact_validation": validation,
        }
    return dict(compare_model_capability_snapshot(path))


class _ModelRegistry:
    """Bounded persistent model registry for the gRPC & HTTP services.

    SQLite (WAL mode) is the single source of truth so multiple workers share
    model visibility immediately.  ``self._paths`` is kept as a best-effort
    mirror for compatibility, while every read/write/eviction operates on SQLite
    and writes artifacts atomically via ``os.replace``.
    """

    MAX_MODELS = 200
    MAX_MODELS_PER_TENANT = 100
    TTL_SECONDS = 3600

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._paths: dict[str, tuple[Path, float]] = {}
        self._max_models_per_tenant = max(
            1,
            int(
                os.getenv(
                    "OMNILSS_MAX_MODELS_PER_TENANT", str(self.MAX_MODELS_PER_TENANT)
                )
            ),
        )
        env_store = os.getenv("OMNILSS_MODEL_STORE_DIR")
        if MODEL_STORE != _INITIAL_MODEL_STORE:
            self._store_dir = Path(MODEL_STORE)
        elif env_store:
            self._store_dir = Path(env_store)
        else:
            self._store_dir = Path(MODEL_STORE)
        self._store_dir.mkdir(parents=True, exist_ok=True)

        env_db = os.getenv("OMNILSS_MODEL_DB_PATH")
        if MODEL_DB != _INITIAL_MODEL_DB:
            self._db_path = Path(MODEL_DB)
        elif env_db:
            self._db_path = Path(env_db)
        elif env_store:
            self._db_path = self._store_dir / "registry.sqlite3"
        else:
            self._db_path = Path(MODEL_DB)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

        # Several pytest-xdist workers import this module at collection time and
        # all run the schema DDL against the same file.  Without a busy timeout
        # SQLite raises "database is locked" within milliseconds (observed in
        # CI); 30s lets the competing writer finish instead of failing a test.
        self._db = sqlite3.connect(self._db_path, check_same_thread=False, timeout=30.0)
        self._db.execute("PRAGMA busy_timeout = 30000")
        # journal_mode=WAL takes an exclusive lock and can return SQLITE_BUSY
        # immediately (busy_timeout does not cover it).  WAL is persistent in
        # the file, so a worker that loses this race can safely skip it.
        try:
            self._db.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError:
            pass
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._ensure_schema()
        self._db.commit()
        rows = self._db.execute("SELECT id, path, created_at FROM models").fetchall()
        for model_id, path, created_at in rows:
            artifact_path = Path(path)
            self._paths[str(model_id)] = (artifact_path, float(created_at))
            if artifact_path.exists():
                try:
                    self._refresh_capability_snapshot(str(model_id), artifact_path)
                except ArtifactIntegrityError as exc:
                    self._record_artifact_failure(str(model_id), exc.to_dict())
            else:
                self._db.execute("DELETE FROM models WHERE id = ?", (str(model_id),))
        self._db.commit()

    def _ensure_schema(self) -> None:
        """Create or migrate the persistent registry schema in place."""

        self._db.execute(
            "CREATE TABLE IF NOT EXISTS models ("
            "id TEXT PRIMARY KEY, "
            "path TEXT NOT NULL, "
            "created_at REAL NOT NULL, "
            "schema_version INTEGER NOT NULL DEFAULT 1, "
            "family TEXT, "
            "capability_matrix_version INTEGER, "
            "implementation_status TEXT, "
            "capability_json TEXT, "
            "capability_report_json TEXT, "
            "capability_ok INTEGER, "
            "artifact_hash TEXT, "
            "tenant_id TEXT NOT NULL DEFAULT 'default'"
            ")"
        )
        existing = {row[1] for row in self._db.execute("PRAGMA table_info(models)")}
        migrations = {
            "schema_version": (
                "ALTER TABLE models ADD COLUMN "
                "schema_version INTEGER NOT NULL DEFAULT 1"
            ),
            "family": "ALTER TABLE models ADD COLUMN family TEXT",
            "capability_matrix_version": (
                "ALTER TABLE models ADD COLUMN capability_matrix_version INTEGER"
            ),
            "implementation_status": "ALTER TABLE models ADD COLUMN implementation_status TEXT",
            "capability_json": "ALTER TABLE models ADD COLUMN capability_json TEXT",
            "capability_report_json": "ALTER TABLE models ADD COLUMN capability_report_json TEXT",
            "capability_ok": "ALTER TABLE models ADD COLUMN capability_ok INTEGER",
            "artifact_hash": "ALTER TABLE models ADD COLUMN artifact_hash TEXT",
            "tenant_id": "ALTER TABLE models ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'default'",
        }
        for column, statement in migrations.items():
            if column not in existing:
                self._db.execute(statement)

    def _refresh_capability_snapshot(self, model_id: str, path: Path) -> None:
        """Persist artifact capability metadata and current replay status."""

        actual_hash = _artifact_hash(path)
        expected_row = self._db.execute(
            "SELECT artifact_hash FROM models WHERE id = ?", (model_id,)
        ).fetchone()
        expected_hash = expected_row[0] if expected_row else None
        if expected_hash and expected_hash != actual_hash:
            raise ArtifactIntegrityError(expected_hash, actual_hash)

        try:
            report = _artifact_capability_replay_report(path)
            capability = _artifact_family_capability(path) if report.get("ok") else {}
        except Exception as exc:  # pragma: no cover - defensive for corrupt legacy rows
            capability = {}
            report = {
                "ok": False,
                "family": None,
                "artifact_capability": {},
                "runtime_capability": None,
                "changes": [
                    {
                        "code": "capability_replay_failed",
                        "message": str(exc),
                    }
                ],
            }
        self._db.execute(
            "UPDATE models SET "
            "schema_version = ?, "
            "family = ?, "
            "capability_matrix_version = ?, "
            "implementation_status = ?, "
            "capability_json = ?, "
            "capability_report_json = ?, "
            "capability_ok = ? "
            ", artifact_hash = ? "
            "WHERE id = ?",
            (
                _MODEL_REGISTRY_SCHEMA_VERSION,
                capability.get("name") or report.get("family"),
                CAPABILITY_MATRIX_VERSION,
                capability.get("implementation_status"),
                json.dumps(capability, ensure_ascii=False, sort_keys=True),
                json.dumps(report, ensure_ascii=False, sort_keys=True),
                1 if report.get("ok") else 0,
                actual_hash,
                model_id,
            ),
        )

    def _record_artifact_failure(self, model_id: str, report: dict[str, Any]) -> None:
        """Persist a load/audit failure without dropping the registry row."""
        self._db.execute(
            "UPDATE models SET schema_version = ?, capability_ok = 0, "
            "capability_report_json = ? WHERE id = ?",
            (
                _MODEL_REGISTRY_SCHEMA_VERSION,
                json.dumps(
                    {"ok": False, "issues": [report]},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                model_id,
            ),
        )

    def save(self, model: Any, *, tenant_id: str = "default") -> str:
        with self._lock:
            self._evict_expired()
            tenant = str(tenant_id or "default").strip() or "default"
            while True:
                t_row = self._db.execute(
                    "SELECT COUNT(*) FROM models WHERE tenant_id = ?", (tenant,)
                ).fetchone()
                t_count = int(t_row[0]) if t_row else 0
                if t_count < self._max_models_per_tenant:
                    break
                oldest_tenant = self._db.execute(
                    "SELECT id FROM models WHERE tenant_id = ? "
                    "ORDER BY created_at ASC, id ASC LIMIT 1",
                    (tenant,),
                ).fetchone()
                if oldest_tenant is None:
                    break
                self._remove(str(oldest_tenant[0]))

            while True:
                g_row = self._db.execute("SELECT COUNT(*) FROM models").fetchone()
                g_count = int(g_row[0]) if g_row else 0
                if g_count < self.MAX_MODELS:
                    break
                oldest_global = self._db.execute(
                    "SELECT id FROM models ORDER BY created_at ASC, id ASC LIMIT 1"
                ).fetchone()
                if oldest_global is None:
                    break
                self._remove(str(oldest_global[0]))

            model_id = str(uuid.uuid4())
            store_dir = (
                Path(MODEL_STORE)
                if MODEL_STORE != _INITIAL_MODEL_STORE
                else self._store_dir
            )
            store_dir.mkdir(parents=True, exist_ok=True)
            path = store_dir / f"{model_id}.omnilss"
            tmp_path = store_dir / f".{model_id}.{uuid.uuid4().hex}.tmp"
            try:
                save_model_json(model, tmp_path)
                os.replace(tmp_path, path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

            created_at = time.time()
            self._paths[model_id] = (path, created_at)
            self._db.execute(
                "INSERT INTO models(id, path, created_at, schema_version, artifact_hash, tenant_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    model_id,
                    str(path),
                    created_at,
                    _MODEL_REGISTRY_SCHEMA_VERSION,
                    _artifact_hash(path),
                    tenant,
                ),
            )
            self._refresh_capability_snapshot(model_id, path)
            self._db.commit()
            return model_id

    def load(self, model_id: str):
        with self._lock:
            self._evict_expired()
            row_entry = self._db.execute(
                "SELECT path, created_at FROM models WHERE id = ?", (model_id,)
            ).fetchone()
            if row_entry is None:
                self._paths.pop(model_id, None)
                raise KeyError(model_id)
            path = Path(row_entry[0])
            created_at = float(row_entry[1])
            self._paths[model_id] = (path, created_at)
            if not path.exists():
                self._paths.pop(model_id, None)
                self._db.execute("DELETE FROM models WHERE id = ?", (model_id,))
                self._db.commit()
                raise KeyError(model_id)
            self._refresh_capability_snapshot(model_id, path)
            row = self._db.execute(
                "SELECT capability_ok, capability_report_json FROM models WHERE id = ?",
                (model_id,),
            ).fetchone()
            self._db.commit()
            if row is None or not bool(row[0]):
                try:
                    report = json.loads(row[1]) if row and row[1] else {}
                except (TypeError, json.JSONDecodeError):
                    report = {"ok": False, "changes": []}
                raise ArtifactCapabilityRejectedError(report)
            return load_model_json(path)

    def list_ids(self, *, tenant_id: str | None = None) -> list[str]:
        with self._lock:
            self._evict_expired()
            if tenant_id is not None:
                rows = self._db.execute(
                    "SELECT id FROM models WHERE tenant_id = ? ORDER BY id",
                    (str(tenant_id),),
                ).fetchall()
            else:
                rows = self._db.execute("SELECT id FROM models ORDER BY id").fetchall()
            return [str(r[0]) for r in rows]

    def health_summary(self) -> dict[str, int]:
        """Return lightweight registry health counts without full-disk SHA-256 reads."""
        with self._lock:
            rows = self._db.execute(
                "SELECT path, artifact_hash, capability_ok FROM models"
            ).fetchall()
            total = len(rows)
            healthy = 0
            unhealthy = 0
            integrity_failures = 0
            capability_failures = 0
            for path_str, stored_hash, capability_ok in rows:
                exists = Path(path_str).exists()
                int_ok = bool(stored_hash and exists)
                cap_ok = bool(capability_ok)
                if not int_ok:
                    integrity_failures += 1
                if not cap_ok:
                    capability_failures += 1
                if int_ok and cap_ok:
                    healthy += 1
                else:
                    unhealthy += 1
            return {
                "total_models": total,
                "healthy_models": healthy,
                "unhealthy_models": unhealthy,
                "integrity_failures": integrity_failures,
                "capability_failures": capability_failures,
            }

    def audit(self) -> list[dict[str, Any]]:
        """Return persisted artifact health without loading model payloads."""
        with self._lock:
            rows = self._db.execute(
                "SELECT id, path, artifact_hash, capability_ok, capability_report_json "
                "FROM models ORDER BY id"
            ).fetchall()
            result = []
            for model_id, path, stored_hash, capability_ok, report_json in rows:
                artifact_path = Path(path)
                actual_hash = (
                    _artifact_hash(artifact_path) if artifact_path.exists() else None
                )
                try:
                    report = json.loads(report_json) if report_json else {}
                except (TypeError, json.JSONDecodeError):
                    report = {"ok": False, "issues": [{"code": "invalid_audit_report"}]}
                result.append(
                    {
                        "model_id": str(model_id),
                        "exists": artifact_path.exists(),
                        "artifact_hash": stored_hash,
                        "actual_hash": actual_hash,
                        "integrity_ok": bool(
                            stored_hash and actual_hash == stored_hash
                        ),
                        "capability_ok": bool(capability_ok),
                        "report": report,
                    }
                )
            return result

    def delete(self, model_id: str) -> bool:
        with self._lock:
            row = self._db.execute(
                "SELECT path FROM models WHERE id = ?", (model_id,)
            ).fetchone()
            if row is None and model_id not in self._paths:
                return False
            self._remove(model_id)
            return True

    def _evict_expired(self) -> None:
        cutoff = time.time() - self.TTL_SECONDS
        rows = self._db.execute(
            "SELECT id FROM models WHERE created_at < ?", (cutoff,)
        ).fetchall()
        for (model_id,) in rows:
            self._remove(str(model_id))

    def _remove(self, model_id: str) -> None:
        path, _created_at = self._paths.pop(model_id, (None, 0.0))
        if path is None:
            row = self._db.execute(
                "SELECT path FROM models WHERE id = ?", (model_id,)
            ).fetchone()
            if row is not None:
                path = Path(row[0])
        if path is not None:
            path.unlink(missing_ok=True)
        self._db.execute("DELETE FROM models WHERE id = ?", (model_id,))
        self._db.commit()


def _audit_metrics(entries: list[dict[str, Any]]) -> dict[str, int]:
    """Build the shared audit metric fields used by HTTP and gRPC."""
    return {
        "total_models": len(entries),
        "healthy_models": sum(
            1 for item in entries if item["integrity_ok"] and item["capability_ok"]
        ),
        "unhealthy_models": sum(
            1
            for item in entries
            if not item["integrity_ok"] or not item["capability_ok"]
        ),
        "integrity_failures": sum(1 for item in entries if not item["integrity_ok"]),
        "capability_failures": sum(1 for item in entries if not item["capability_ok"]),
    }


REGISTRY = _ModelRegistry()
_LOGGER = logging.getLogger(__name__)
_startup_audit = REGISTRY.audit()
_LOGGER.info("OmniLSS registry audit at startup: %s", _audit_metrics(_startup_audit))
_SERVICE_METRICS = {
    "audit_requests_total": 0,
    "metrics_requests_total": 0,
    "cleanup_requests_total": 0,
    "cleanup_deleted_models_total": 0,
}


def _to_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


# Phase 5.3: DoS limits (gRPC service).
MAX_SAMPLE_N = 100_000
MAX_BATCH_FITS = 100
MAX_ITER = 1000
MAX_JSON_BODY_BYTES = 1_000_000  # 1 MiB
MAX_GRPC_MESSAGE_BYTES = 64 * 1024 * 1024  # 64 MiB
#: Highest ``k=`` (basis dimension) a fit request may ask for; the HTTP tier
#: enforces the same cap.  See formula_parser.basis_dimensions_exceeding.
MAX_BASIS_DIMENSION = 30


def _from_json(text: str) -> dict[str, Any]:
    # Phase 5.3: bound the JSON payload size before parsing.
    if len(text.encode("utf-8")) > MAX_JSON_BODY_BYTES:
        raise ValueError(f"JSON payload too large (>{MAX_JSON_BODY_BYTES} bytes)")
    parsed = json.loads(text) if text else {}
    if not isinstance(parsed, dict):
        raise ValueError("payload must be a JSON object")
    return parsed


def _error_text(exc: Exception) -> str:
    """Return a machine-readable error string for gRPC response fields."""

    if isinstance(exc, ProductionFamilyRejectedError):
        return _to_json(exc.to_dict())
    if isinstance(exc, ArtifactCapabilityRejectedError):
        return _to_json(exc.to_dict())
    if isinstance(exc, ArtifactIntegrityError):
        return _to_json(exc.to_dict())
    if isinstance(exc, PredictionSchemaError):
        return _to_json({"type": "prediction_schema_error", **exc.to_dict()})
    if isinstance(exc, ValueError) and "does not support penalized smooth terms" in str(
        exc
    ):
        return _to_json(
            {
                "type": "method_capability_error",
                "code": "smooth_terms_unsupported_for_method",
                "method": "CG",
                "message": str(exc),
            }
        )
    # Our own request-limit message: structured so a client can act on it, and
    # safe to echo because the text is ours rather than an internal leak.
    if isinstance(exc, ValueError) and "basis dimension k exceeds" in str(exc):
        return _to_json(
            {
                "type": "request_limit_error",
                "code": "basis_dimension_exceeded",
                "limit": MAX_BASIS_DIMENSION,
                "message": str(exc),
            }
        )
    # Phase 5.4: never leak raw exception text to clients; return the error
    # class name so operators can correlate logs without exposing internals.
    return f"{type(exc).__name__} error"


def _grpc_runtime_gaps() -> list[str]:
    """Return missing runtime pieces required by generated gRPC stubs."""
    gaps: list[str] = []
    if importlib.util.find_spec("grpc") is None:
        gaps.append("grpcio")
    if importlib.util.find_spec("google") is None:
        gaps.append("protobuf")
    elif importlib.util.find_spec("google.protobuf") is None:
        gaps.append("protobuf")
    for module in (
        "omnilss.api.grpc.generated.capability_pb2",
        "omnilss.api.grpc.generated.capability_pb2_grpc",
        "omnilss.api.grpc.generated.fit_pb2",
        "omnilss.api.grpc.generated.fit_pb2_grpc",
        "omnilss.api.grpc.generated.predict_pb2",
        "omnilss.api.grpc.generated.predict_pb2_grpc",
        "omnilss.api.grpc.generated.sample_pb2",
        "omnilss.api.grpc.generated.sample_pb2_grpc",
    ):
        if importlib.util.find_spec(module) is None:
            gaps.append(module)
    return gaps


def create_service():
    """Create gRPC service class instance from generated stubs."""
    gaps = _grpc_runtime_gaps()
    if gaps:
        raise RuntimeError(
            "OmniLSS gRPC runtime is incomplete. Missing: "
            + ", ".join(gaps)
            + ". Install the grpc extra (`pip install 'omnilss[grpc]'`) and "
            "ensure generated stubs exist under omnilss.api.grpc.generated."
        )

    from .generated import (
        capability_pb2,
        capability_pb2_grpc,
        fit_pb2,
        fit_pb2_grpc,
        predict_pb2,
        predict_pb2_grpc,
        sample_pb2,
        sample_pb2_grpc,
    )

    class OmniLSSService(
        fit_pb2_grpc.FitServiceServicer,
        predict_pb2_grpc.PredictServiceServicer,
        sample_pb2_grpc.SampleServiceServicer,
        capability_pb2_grpc.CapabilityServiceServicer,
    ):
        def CapabilityMatrix(self, request, context):  # noqa: N802, ARG002
            try:
                from ...family_capabilities import capability_matrix

                return capability_pb2.CapabilityMatrixResponse(
                    matrix_json=_to_json(capability_matrix()),
                    success=True,
                    error="",
                )
            except Exception as exc:
                return capability_pb2.CapabilityMatrixResponse(
                    matrix_json="{}", success=False, error=_error_text(exc)
                )

        def RouteCapability(self, request, context):  # noqa: N802, ARG002
            try:
                family = str(request.family).strip()
                method = str(request.method).strip()
                formulas = {
                    key: value
                    for key, value in {
                        "mu": str(request.formula).strip(),
                        "sigma": str(request.sigma_formula).strip(),
                        "nu": str(request.nu_formula).strip(),
                        "tau": str(request.tau_formula).strip(),
                    }.items()
                    if value
                }
                if not family or not method:
                    raise ValueError(
                        "route capability checks require non-empty family and method"
                    )
                return capability_pb2.RouteCapabilityResponse(
                    report_json=_to_json(
                        method_route_capability_report(
                            family,
                            method,
                            strict=bool(request.strict),
                            formulas=formulas,
                        )
                    ),
                    success=True,
                    error="",
                )
            except Exception as exc:
                return capability_pb2.RouteCapabilityResponse(
                    report_json="{}", success=False, error=_error_text(exc)
                )

        def Version(self, request, context):  # noqa: N802, ARG002
            """Phase 8.1: report the server/runtime versions and x64 precision."""
            try:
                from ... import __version__
                import sys as _sys

                x64 = "true"
                try:
                    import jax

                    x64 = "true" if bool(jax.config.jax_enable_x64) else "false"
                except Exception:
                    x64 = "unknown"
                return capability_pb2.VersionResponse(
                    version=str(__version__),
                    python_version=f"{_sys.version_info.major}.{_sys.version_info.minor}.{_sys.version_info.micro}",
                    jax_version="",
                    x64_enabled=x64,
                    success=True,
                    error="",
                )
            except Exception as exc:
                return capability_pb2.VersionResponse(
                    version="", success=False, error=_error_text(exc)
                )

        def Health(self, request, context):  # noqa: N802, ARG002
            """Health probe with lightweight metadata summary (no full-disk hashing)."""
            try:
                summary = (
                    REGISTRY.health_summary()
                    if hasattr(REGISTRY, "health_summary")
                    else _audit_metrics(REGISTRY.audit())
                )
                unhealthy = int(summary["unhealthy_models"])
                return capability_pb2.HealthResponse(
                    status="degraded" if unhealthy else "ok",
                    model_count=int(summary["total_models"]),
                    success=True,
                    error=(
                        ""
                        if not unhealthy
                        else f"{unhealthy} model artifacts require audit attention"
                    ),
                )
            except Exception as exc:
                return capability_pb2.HealthResponse(
                    status="degraded",
                    model_count=0,
                    success=False,
                    error=_error_text(exc),
                )

        def AuditModels(self, request, context):  # noqa: N802, ARG002
            try:
                _SERVICE_METRICS["audit_requests_total"] += 1
                audit = REGISTRY.audit()
                unhealthy = sum(
                    1
                    for item in audit
                    if not item["integrity_ok"] or not item["capability_ok"]
                )
                return capability_pb2.AuditModelsResponse(
                    audit_json=_to_json(
                        {
                            "status": "degraded" if unhealthy else "ok",
                            "models": audit,
                            "unhealthy_model_count": unhealthy,
                            "metrics": _audit_metrics(audit),
                        }
                    ),
                    success=True,
                    error="",
                )
            except Exception as exc:
                return capability_pb2.AuditModelsResponse(
                    audit_json="{}", success=False, error=_error_text(exc)
                )

        def CleanupUnhealthyModels(self, request, context):  # noqa: N802, ARG002
            try:
                _SERVICE_METRICS["cleanup_requests_total"] += 1
                audit = REGISTRY.audit()
                removed = []
                for item in audit:
                    if not item["integrity_ok"] or not item["capability_ok"]:
                        if REGISTRY.delete(item["model_id"]):
                            removed.append(item["model_id"])
                _SERVICE_METRICS["cleanup_deleted_models_total"] += len(removed)
                return capability_pb2.CleanupUnhealthyModelsResponse(
                    result_json=_to_json(
                        {
                            "deleted_model_ids": removed,
                            "deleted_count": len(removed),
                            "reason": "unhealthy_artifact",
                        }
                    ),
                    success=True,
                    error="",
                )
            except Exception as exc:
                return capability_pb2.CleanupUnhealthyModelsResponse(
                    result_json="{}", success=False, error=_error_text(exc)
                )

        def Metrics(self, request, context):  # noqa: N802, ARG002
            try:
                _SERVICE_METRICS["metrics_requests_total"] += 1
                summary = (
                    REGISTRY.health_summary()
                    if hasattr(REGISTRY, "health_summary")
                    else _audit_metrics(REGISTRY.audit())
                )
                return capability_pb2.MetricsResponse(
                    metrics_json=_to_json({**_SERVICE_METRICS, **summary}),
                    success=True,
                    error="",
                )
            except Exception as exc:
                return capability_pb2.MetricsResponse(
                    metrics_json="{}", success=False, error=_error_text(exc)
                )

        def ListModels(self, request, context):  # noqa: N802, ARG002
            try:
                return fit_pb2.ListModelsResponse(
                    model_ids=REGISTRY.list_ids(), success=True, error=""
                )
            except Exception as exc:
                return fit_pb2.ListModelsResponse(
                    model_ids=[], success=False, error=_error_text(exc)
                )

        def DeleteModel(self, request, context):  # noqa: N802
            try:
                deleted = REGISTRY.delete(str(request.model_id))
                return fit_pb2.DeleteModelResponse(
                    deleted=bool(deleted), success=True, error=""
                )
            except Exception as exc:
                return fit_pb2.DeleteModelResponse(
                    deleted=False, success=False, error=_error_text(exc)
                )

        def _fit_one(self, request):
            data = _from_json(request.data_json)
            method = str(request.method or "RS").strip() or "RS"
            require_production_family_route(request.family, method, route="service")
            # Same request-boundary cap as the HTTP tier: an unbounded `k`
            # turns a small payload into an n x k design matrix.
            oversized = basis_dimensions_exceeding(
                [
                    request.formula,
                    request.sigma_formula,
                    getattr(request, "nu_formula", None),
                    getattr(request, "tau_formula", None),
                ],
                MAX_BASIS_DIMENSION,
            )
            if oversized:
                raise ValueError(
                    "basis dimension k exceeds the service limit "
                    f"({MAX_BASIS_DIMENSION}): {sorted(oversized)}"
                )
            kwargs: dict[str, Any] = {
                "formula": request.formula,
                "family": request.family,
                "data": data,
            }
            if request.sigma_formula:
                kwargs["sigma_formula"] = request.sigma_formula
            if request.nu_formula:
                kwargs.setdefault("parameter_formulas", {})["nu"] = request.nu_formula
            if request.tau_formula:
                kwargs.setdefault("parameter_formulas", {})["tau"] = request.tau_formula
            kwargs["method"] = method
            if request.max_iter > 0:
                kwargs["max_iter"] = min(int(request.max_iter), MAX_ITER)
            kwargs["verbose"] = bool(request.verbose)
            # The data envelope carries optional observation weights.  Keep
            # them out of the covariate mapping before forwarding the explicit
            # fitting argument so the generated protobuf contract stays
            # backward-compatible.
            if "weights" in data:
                kwargs["weights"] = data.pop("weights")

            model = gamlss(**kwargs)
            model_id = REGISTRY.save(model)
            # Fail-closed convergence reporting: prefer the model's first-class
            # flag, fall back to the per-route slots, and never claim success
            # when nothing reported an outcome (the previous default of `True`
            # told clients a fit converged even when no route had said so).
            status_fn = getattr(model, "convergence_status", None)
            if callable(status_fn):
                converged = status_fn()
            else:
                slots = dict(getattr(model, "additional_slots", {}) or {})
                converged = slots.get(
                    "rs_converged",
                    slots.get("cg_converged", slots.get("converged")),
                )
            if converged is None:
                converged = False
            return fit_pb2.FitResponse(
                model_id=model_id,
                success=True,
                error="",
                deviance=float(model.g_dev),
                iterations=int(model.iter),
                converged=bool(converged),
            )

        def Fit(self, request, context):  # noqa: N802, ARG002
            try:
                return self._fit_one(request)
            except Exception as exc:
                return fit_pb2.FitResponse(
                    model_id="", success=False, error=_error_text(exc)
                )

        def BatchFit(self, request, context):  # noqa: N802, ARG002
            try:
                if len(request.requests) > MAX_BATCH_FITS:
                    return fit_pb2.BatchFitResponse(
                        responses=[],
                        success=False,
                        error=f"batch too large: {len(request.requests)} > {MAX_BATCH_FITS}",
                    )
                responses = []
                for fit_request in request.requests:
                    try:
                        responses.append(self._fit_one(fit_request))
                    except Exception as exc:
                        responses.append(
                            fit_pb2.FitResponse(
                                model_id="", success=False, error=_error_text(exc)
                            )
                        )
                failed = [resp for resp in responses if not resp.success]
                error = ""
                if failed:
                    error = f"{len(failed)} of {len(responses)} fits failed"
                return fit_pb2.BatchFitResponse(
                    responses=responses,
                    success=not failed,
                    error=error,
                )
            except Exception as exc:
                return fit_pb2.BatchFitResponse(
                    responses=[], success=False, error=_error_text(exc)
                )

        def Predict(self, request, context):  # noqa: N802
            try:
                model = REGISTRY.load(request.model_id)
                if request.newdata_json:
                    newdata = _from_json(request.newdata_json)
                else:
                    newdata = {
                        col.name: list(map(float, col.values))
                        for col in request.newdata_columns
                    }
                params = model.predict_params(newdata)
                as_json = {k: list(map(float, v)) for k, v in params.items()}
                param_vectors = [
                    predict_pb2.ParamVector(name=name, values=values)
                    for name, values in as_json.items()
                ]
                return predict_pb2.PredictResponse(
                    params_json=_to_json(as_json),
                    params=param_vectors,
                    success=True,
                    error="",
                )
            except Exception as exc:
                return predict_pb2.PredictResponse(
                    params_json="{}", success=False, error=_error_text(exc)
                )

        def Sample(self, request, context):  # noqa: N802
            try:
                import inspect

                import jax
                import numpy as np

                model = REGISTRY.load(request.model_id)
                n = min(max(0, int(request.n)), MAX_SAMPLE_N)
                if n == 0:
                    return sample_pb2.SampleResponse(
                        samples_json=_to_json({"samples": []}),
                        success=True,
                        error="",
                    )

                seed = int.from_bytes(os.urandom(8), "little") & 0x7FFFFFFF
                rng = np.random.default_rng(seed)
                family = model.family
                fitted = getattr(model, "fitted_values", {}) or {}
                param_arrays: dict[str, np.ndarray] = {}
                n_fit: int | None = None
                for p in family.parameters:
                    if p in fitted:
                        arr = np.asarray(fitted[p], dtype=np.float64).reshape(-1)
                        if arr.size > 0:
                            param_arrays[p] = arr
                            n_fit = (
                                int(arr.size)
                                if n_fit is None
                                else min(n_fit, int(arr.size))
                            )

                if param_arrays and n_fit and n_fit > 0:
                    obs_idx = rng.integers(0, n_fit, size=n)
                    sampled_params = {
                        p: arr[obs_idx] for p, arr in param_arrays.items()
                    }
                else:
                    sampled_params = {}

                rng_fn = getattr(family, "r", None)
                if rng_fn is not None:
                    sig = inspect.signature(rng_fn)
                    try:
                        if "key" in sig.parameters:
                            samples_arr = np.asarray(
                                rng_fn(jax.random.PRNGKey(seed), n, **sampled_params)
                            ).reshape(-1)
                        else:
                            samples_arr = np.asarray(
                                rng_fn(n, **sampled_params)
                            ).reshape(-1)
                        if samples_arr.size != n:
                            raise ValueError("unexpected sample shape")
                        samples = [float(v) for v in samples_arr]
                    except Exception:
                        samples = []
                        for i in range(n):
                            row_p = {p: float(v[i]) for p, v in sampled_params.items()}
                            if "key" in sig.parameters:
                                draw = rng_fn(
                                    jax.random.PRNGKey(int(rng.integers(0, 2**31 - 1))),
                                    1,
                                    **row_p,
                                )
                            else:
                                draw = rng_fn(1, **row_p)
                            samples.append(float(np.asarray(draw).reshape(-1)[0]))
                else:
                    q_fn = getattr(family, "q", None)
                    if q_fn is None:
                        raise NotImplementedError(
                            f"Family {family.name} does not support sampling"
                        )
                    u = rng.uniform(0.0, 1.0, n)
                    try:
                        q_arr = np.asarray(q_fn(u, **sampled_params)).reshape(-1)
                        if q_arr.size != n:
                            raise ValueError("unexpected quantile shape")
                        samples = [float(v) for v in q_arr]
                    except Exception:
                        samples = [
                            float(
                                q_fn(
                                    float(u[i]),
                                    **{
                                        p: float(v[i])
                                        for p, v in sampled_params.items()
                                    },
                                )
                            )
                            for i in range(n)
                        ]

                return sample_pb2.SampleResponse(
                    samples_json=_to_json({"samples": samples}), success=True, error=""
                )
            except Exception as exc:
                return sample_pb2.SampleResponse(
                    samples_json="{}", success=False, error=_error_text(exc)
                )

    return (
        OmniLSSService(),
        fit_pb2_grpc,
        predict_pb2_grpc,
        sample_pb2_grpc,
        capability_pb2_grpc,
    )


def _validate_api_token(host: str, token: str) -> None:
    """Phase 5.1 default-deny: without a token, refuse non-loopback binds."""
    if not token and host not in {"127.0.0.1", "localhost", "::1"}:
        raise RuntimeError(
            "OMNILSS_API_TOKEN is not set; refusing to start the gRPC server "
            "on a non-loopback interface (Phase 5.1 default-deny). Set "
            "OMNILSS_API_TOKEN or bind host to 127.0.0.1."
        )


def _validate_tls_files(cert_path: str, key_path: str) -> tuple[bytes, bytes]:
    """Validate configured TLS files before creating gRPC credentials."""
    if not cert_path or not key_path:
        raise RuntimeError(
            "OMNILSS_TLS_CERT and OMNILSS_TLS_KEY must be configured together"
        )
    cert = Path(cert_path)
    key = Path(key_path)
    if not cert.is_file() or not key.is_file():
        raise RuntimeError("configured TLS certificate and key files must exist")
    cert_bytes = cert.read_bytes()
    key_bytes = key.read_bytes()
    if not cert_bytes or not key_bytes:
        raise RuntimeError("configured TLS certificate and key files must not be empty")
    if b"BEGIN CERTIFICATE" not in cert_bytes:
        raise RuntimeError("OMNILSS_TLS_CERT is not a PEM certificate")
    if b"PRIVATE KEY" not in key_bytes:
        raise RuntimeError("OMNILSS_TLS_KEY is not a PEM private key")
    return cert_bytes, key_bytes


def serve(host: str = "0.0.0.0", port: int = 50051):
    try:
        import grpc
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("grpcio is required to run OmniLSS gRPC server") from exc

    # Phase 5.1: authentication defaults to denied.  Without OMNILSS_API_TOKEN
    # the server refuses to start on a non-loopback interface; set the token
    # (or bind 127.0.0.1 explicitly) to run it.
    api_token = os.getenv("OMNILSS_API_TOKEN", "")
    _validate_api_token(host, api_token)

    (
        service,
        fit_pb2_grpc,
        predict_pb2_grpc,
        sample_pb2_grpc,
        capability_pb2_grpc,
    ) = create_service()

    class _TokenAuthInterceptor(grpc.ServerInterceptor):
        def __init__(self, token: str) -> None:
            self._token = token

        def intercept_service(self, continuation, handler_call_details):
            if not self._token:
                return continuation(handler_call_details)
            metadata = dict(handler_call_details.invocation_metadata or [])
            provided = str(metadata.get("authorization", ""))
            expected = f"Bearer {self._token}"
            if not hmac.compare_digest(provided, expected):

                def _abort(_request, context):
                    context.abort(grpc.StatusCode.UNAUTHENTICATED, "Invalid token")

                return grpc.unary_unary_rpc_method_handler(_abort)
            return continuation(handler_call_details)

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=8),
        interceptors=[_TokenAuthInterceptor(api_token)],
        options=[
            ("grpc.max_receive_message_length", MAX_GRPC_MESSAGE_BYTES),
            ("grpc.max_send_message_length", MAX_GRPC_MESSAGE_BYTES),
        ],
    )
    fit_pb2_grpc.add_FitServiceServicer_to_server(service, server)
    predict_pb2_grpc.add_PredictServiceServicer_to_server(service, server)
    sample_pb2_grpc.add_SampleServiceServicer_to_server(service, server)
    capability_pb2_grpc.add_CapabilityServiceServicer_to_server(service, server)

    # Phase 5.2 / Stage 3A: TLS + optional mTLS when OMNILSS_TLS_CA_CERT is configured.
    tls_cert = os.getenv("OMNILSS_TLS_CERT", "")
    tls_key = os.getenv("OMNILSS_TLS_KEY", "")
    tls_ca = os.getenv("OMNILSS_TLS_CA_CERT", "")
    if tls_cert or tls_key:
        cert_bytes, key_bytes = _validate_tls_files(tls_cert, tls_key)
        if tls_ca:
            ca_path = Path(tls_ca)
            if not ca_path.is_file():
                raise RuntimeError("configured OMNILSS_TLS_CA_CERT file must exist")
            ca_bytes = ca_path.read_bytes()
            if b"BEGIN CERTIFICATE" not in ca_bytes:
                raise RuntimeError("OMNILSS_TLS_CA_CERT is not a PEM certificate")
            creds = grpc.ssl_server_credentials(
                ((key_bytes, cert_bytes),),
                root_certificates=ca_bytes,
                require_client_auth=True,
            )
        else:
            creds = grpc.ssl_server_credentials(((key_bytes, cert_bytes),))
        server.add_secure_port(f"{host}:{port}", creds)
    else:
        server.add_insecure_port(f"{host}:{port}")
    server.start()
    return server
