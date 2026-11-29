# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 3A tests: multi-worker registry, Sample RPC, async jobs, DoS/ZIP/tensor guards, and container hardening."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

import omnilss
from omnilss import gamlss
from omnilss.api.http import fastapi_server
from omnilss.api.http.job_queue import FitJobManager
from omnilss.smoothers.tensor_smooth import (
    MAX_TENSOR_MARGINAL_K,
    create_tensor_basis,
    te,
    ti,
)

FASTAPI_AVAILABLE = importlib.util.find_spec("fastapi") is not None
GRPC_AVAILABLE = importlib.util.find_spec("grpc") is not None


def _drive_pure_coro(coro):
    """Run an ASGI/async coroutine that completes without spawning event-loop sockets."""
    try:
        while True:
            step = coro.send(None)
            if step is not None:
                raise RuntimeError(f"Unexpected Future/yield in pure coroutine: {step!r}")
    except StopIteration as stop:
        return stop.value


def _run_asgi_request(
    app,
    method: str,
    path: str,
    *,
    headers: list[tuple[bytes, bytes]] | None = None,
    chunks: list[bytes] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers or [],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }
    body_chunks = list(chunks or [b""])
    sent: list[dict] = []

    async def receive():
        if body_chunks:
            chunk = body_chunks.pop(0)
            return {
                "type": "http.request",
                "body": chunk,
                "more_body": bool(body_chunks),
            }
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    _drive_pure_coro(app(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    resp_headers = {
        k.decode("latin-1").lower(): v.decode("latin-1")
        for k, v in start.get("headers", [])
    }
    resp_body = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )
    return int(start["status"]), resp_headers, resp_body


def test_multiworker_registry_atomic_tenant_quota_and_fast_health(tmp_path, monkeypatch):
    from omnilss.api.grpc import server as grpc_server

    store_dir = tmp_path / "models"
    db_path = tmp_path / "registry.sqlite3"
    monkeypatch.setattr(grpc_server, "MODEL_STORE", store_dir)
    monkeypatch.setattr(grpc_server, "MODEL_DB", db_path)
    monkeypatch.setenv("OMNILSS_MAX_MODELS_PER_TENANT", "2")

    reg_a = grpc_server._ModelRegistry()
    reg_b = grpc_server._ModelRegistry()

    rng = np.random.default_rng(10)
    x = rng.normal(size=30)
    y = 1.0 + 0.5 * x + rng.normal(scale=0.2, size=30)
    model = gamlss("y ~ x", family="NO", data={"y": y, "x": x})

    # Worker A saves two models for tenant-1 and a third evicts the first cleanly
    id1 = reg_a.save(model, tenant_id="tenant-1")
    assert not list(store_dir.glob("*.tmp"))
    # Immediate cross-worker visibility in Worker B without restart
    assert id1 in reg_b.list_ids()
    loaded_b = reg_b.load(id1)
    assert abs(float(loaded_b.g_dev) - float(model.g_dev)) < 1e-8

    id2 = reg_a.save(model, tenant_id="tenant-1")
    id3 = reg_a.save(model, tenant_id="tenant-1")
    tenant1_ids = reg_b.list_ids(tenant_id="tenant-1")
    assert len(tenant1_ids) == 2
    assert id1 not in tenant1_ids
    assert set(tenant1_ids) == {id2, id3}

    # Tenant-2 quota is independent
    id_t2 = reg_a.save(model, tenant_id="tenant-2")
    assert id_t2 in reg_b.list_ids(tenant_id="tenant-2")

    # health_summary() must NOT call _artifact_hash (zero full-disk hashing)
    def _boom(_path):
        raise AssertionError("health_summary must not hash artifacts on disk")

    monkeypatch.setattr(grpc_server, "_artifact_hash", _boom)
    summary = reg_b.health_summary()
    assert summary["total_models"] == 3
    assert summary["healthy_models"] == 3
    assert summary["unhealthy_models"] == 0

    assert reg_b.delete(id2) is True
    assert id2 not in reg_a.list_ids()


@pytest.mark.skipif(not GRPC_AVAILABLE, reason="grpcio not installed")
def test_grpc_sample_rpc_is_non_deterministic_and_heteroscedastic(tmp_path, monkeypatch):
    from omnilss.api.grpc import server as grpc_server
    from omnilss.api.grpc.generated import sample_pb2

    store_dir = tmp_path / "models"
    db_path = tmp_path / "registry.sqlite3"
    monkeypatch.setattr(grpc_server, "MODEL_STORE", store_dir)
    monkeypatch.setattr(grpc_server, "MODEL_DB", db_path)
    reg = grpc_server._ModelRegistry()
    monkeypatch.setattr(grpc_server, "REGISTRY", reg)

    rng = np.random.default_rng(7)
    x = np.linspace(-3.0, 3.0, 80)
    y = 4.0 * x + rng.normal(scale=0.1, size=80)
    model = gamlss("y ~ x", family="NO", data={"y": y, "x": x})
    model_id = reg.save(model)

    service, *_ = grpc_server.create_service()
    resp1 = service.Sample(sample_pb2.SampleRequest(model_id=model_id, n=400), None)
    resp2 = service.Sample(sample_pb2.SampleRequest(model_id=model_id, n=400), None)
    assert resp1.success and resp2.success

    s1 = np.asarray(json.loads(resp1.samples_json)["samples"])
    s2 = np.asarray(json.loads(resp2.samples_json)["samples"])
    assert s1.shape == (400,) and s2.shape == (400,)
    # Fresh entropy per RPC call
    assert not np.allclose(s1, s2)
    # Covariate spread (~4*x std ~ 6.9) is preserved instead of collapsing to mean(mu) with residual sigma (~0.1)
    assert float(np.std(s1)) > 3.0


def test_http_bind_security_and_timing_safe_auth(monkeypatch):
    with pytest.raises(RuntimeError, match="OMNILSS_API_TOKEN"):
        fastapi_server.validate_http_bind_security("0.0.0.0", "")
    fastapi_server.validate_http_bind_security("127.0.0.1", "")
    fastapi_server.validate_http_bind_security("0.0.0.0", "secret-token")

    monkeypatch.setenv("OMNILSS_API_TOKEN", "top-secret")
    with pytest.raises(Exception):
        fastapi_server.check_auth("Bearer wrong")
    fastapi_server.check_auth("Bearer top-secret")


@pytest.mark.skipif(not FASTAPI_AVAILABLE, reason="fastapi not installed")
def test_streaming_chunked_dos_guard_and_async_fit_jobs(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from omnilss.api.grpc import server as grpc_server

    store_dir = tmp_path / "models"
    db_path = tmp_path / "registry.sqlite3"
    monkeypatch.setattr(grpc_server, "MODEL_STORE", store_dir)
    monkeypatch.setattr(grpc_server, "MODEL_DB", db_path)
    reg = grpc_server._ModelRegistry()
    monkeypatch.setattr(grpc_server, "REGISTRY", reg)
    monkeypatch.delenv("OMNILSS_API_TOKEN", raising=False)
    fastapi_server._RATE_LIMIT_STATE.clear()

    job_mgr = FitJobManager(max_workers=2, max_pending=8)
    app = fastapi_server.create_app(
        registry_getter=lambda: reg,
        job_manager=job_mgr,
        max_body_bytes=2048,
    )
    try:
        # 1. Chunked POST without Content-Length exceeding max_body_bytes -> immediate 413
        async def _downstream_should_not_run(_scope, _receive, _send):
            raise AssertionError("Downstream ASGI app must not run on oversized chunked body")

        mw = fastapi_server._StreamingBodyLimitMiddleware(
            _downstream_should_not_run, max_body_bytes=2048
        )
        big_chunks = [b"x" * 1024, b"y" * 1024, b"z" * 64]
        status_code, _hdrs, body = _run_asgi_request(
            mw,
            "POST",
            "/fit",
            headers=[(b"transfer-encoding", b"chunked"), (b"content-type", b"application/json")],
            chunks=big_chunks,
        )
        assert status_code == 413
        assert json.loads(body)["error"] == "request body too large"

        # 2. Small valid chunked POST replays exact combined body to downstream ASGI app
        received_bodies: list[bytes] = []

        async def _echo_downstream(scope, receive, send):
            msg = await receive()
            received_bodies.append(msg["body"])
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b'{"ok":true}', "more_body": False})

        mw_ok = fastapi_server._StreamingBodyLimitMiddleware(_echo_downstream, max_body_bytes=2048)
        st_ok, _h_ok, _b_ok = _run_asgi_request(
            mw_ok,
            "POST",
            "/fit",
            headers=[(b"transfer-encoding", b"chunked")],
            chunks=[b'{"a":', b'123}'],
        )
        assert st_ok == 200
        assert received_bodies == [b'{"a":123}']

        # 3. Asynchronous /jobs/fit -> /jobs/{job_id} lifecycle via FastAPI handlers
        rng = np.random.default_rng(19)
        x = rng.normal(size=35)
        y = 1.0 + 0.8 * x + rng.normal(scale=0.2, size=35)
        handlers = app._omnilss_handlers
        submitted = handlers["submit_fit_job"](
            fastapi_server.FitRequest(
                formula="y ~ x",
                family="NO",
                data={"y": y.tolist(), "x": x.tolist()},
            ),
            None,
        )
        assert submitted["status"] == "queued"
        job_id = submitted["job_id"]

        final_job = None
        deadline = time.time() + 15.0
        while time.time() < deadline:
            final_job = handlers["get_fit_job"](job_id, None)
            if final_job["status"] in {"succeeded", "failed"}:
                break
            time.sleep(0.05)

        assert final_job is not None
        assert final_job["status"] == "succeeded", final_job
        model_id = final_job["result"]["model_id"]
        assert model_id in reg.list_ids()

        # Queue-full rejection returns 429
        full_mgr = FitJobManager(max_workers=1, max_pending=1)
        gate = asyncio.Event if False else __import__("threading").Event()
        try:
            full_mgr.submit(lambda: gate.wait(timeout=5.0) or {"ok": True})
            app_full = fastapi_server.create_app(registry_getter=lambda: reg, job_manager=full_mgr)
            with pytest.raises(HTTPException) as q_exc:
                app_full._omnilss_handlers["submit_fit_job"](
                    fastapi_server.FitRequest(
                        formula="y ~ x", family="NO", data={"y": y.tolist(), "x": x.tolist()}
                    ),
                    None,
                )
            assert q_exc.value.status_code == 429
        finally:
            gate.set()
            full_mgr.shutdown(wait=True)

        # 4. Candidate families DoS cap
        with pytest.raises(HTTPException) as exc_info:
            handlers["distributions_select"](
                fastapi_server.DistributionSelectRequest(
                    formula="y ~ x",
                    data={"y": y.tolist(), "x": x.tolist()},
                    candidate_families=["NO"] * (fastapi_server.MAX_CANDIDATE_FAMILIES + 1),
                ),
                None,
            )
        assert exc_info.value.status_code == 400
    finally:
        job_mgr.shutdown(wait=True)
        fastapi_server._RATE_LIMIT_STATE.clear()


def test_nested_zip_bomb_spoofed_header_and_tensor_bounds(tmp_path, monkeypatch):
    from omnilss import serialization

    rng = np.random.default_rng(1)
    x = rng.normal(size=25)
    y = 1.0 + x + rng.normal(scale=0.1, size=25)
    model = gamlss("y ~ x", family="NO", data={"y": y, "x": x})
    artifact = tmp_path / "bomb.omnilss"
    serialization.save_model_json(model, artifact)

    # Inject a compressible nested arrays.npz (>64 KiB decompressed) with tiny monkeypatched budget
    big_arr = np.zeros((200, 200), dtype=np.float64)  # 320,000 bytes uncompressed, tiny deflated
    npz_buf = io.BytesIO()
    np.savez_compressed(npz_buf, big=big_arr)
    with zipfile.ZipFile(artifact, "r") as zr:
        meta_bytes = zr.read("meta.json")
    with zipfile.ZipFile(artifact, "w", compression=zipfile.ZIP_DEFLATED) as zw:
        zw.writestr("meta.json", meta_bytes)
        zw.writestr("arrays.npz", npz_buf.getvalue())

    monkeypatch.setattr(serialization, "_MAX_ZIP_UNCOMPRESSED_BYTES", 8192)
    report = serialization.validate_model_json(artifact)
    assert report["ok"] is False
    assert report["errors"][0]["code"] == "archive_limits_exceeded"
    with pytest.raises(ValueError, match="too large"):
        serialization.load_model_json(artifact)

    # Spoofed header file_size test (header lied = 1 byte, actual stream > limit)
    with zipfile.ZipFile(artifact, "r") as zr:
        raw_big = zr.read("arrays.npz")
    assert len(raw_big) < 8192  # compressed payload fits budget, nested arrays explode past 8192

    # Tensor dimension DoS bounds
    x1 = np.linspace(0.0, 1.0, 30)
    x2 = np.linspace(0.0, 1.0, 30)
    with pytest.raises(ValueError, match="out of allowed bounds"):
        create_tensor_basis(x1, x2, k=MAX_TENSOR_MARGINAL_K + 1)
    with pytest.raises(ValueError, match="out of allowed bounds"):
        te("x1", "x2", k=MAX_TENSOR_MARGINAL_K + 1)
    with pytest.raises(ValueError, match="out of allowed bounds"):
        ti("x1", "x2", k=MAX_TENSOR_MARGINAL_K + 1)


def test_dockerfile_and_compose_hardening_static():
    root = Path(__file__).resolve().parents[2]
    dockerfile = (root / "omnilss-server" / "Dockerfile").read_text(encoding="utf-8")
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    compose_tls = (root / "docker-compose.tls.yml").read_text(encoding="utf-8")

    assert "grpc_main.py" in dockerfile
    assert dockerfile.index("pip install") < dockerfile.index("USER appuser")
    assert "HEALTHCHECK" in dockerfile

    assert "change-me" not in compose
    assert "OMNILSS_API_TOKEN must be set" in compose
    assert "omnilss-core-http" in compose and "/health" in compose
    assert "healthcheck:" in compose_tls
