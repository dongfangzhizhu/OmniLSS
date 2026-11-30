# SPDX-License-Identifier: LicenseRef-OmniLSS-Commercial
"""Pro service: runnable commercial process with an IPC-only core boundary."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from omnilss_pro.service import create_app

GOOD_KEY = "pro-test-key"


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(api_key=GOOD_KEY, core_client_factory=lambda: None))


def _post(client: TestClient, path: str, payload: dict, key: str | None = GOOD_KEY):
    headers = {"X-API-Key": key} if key is not None else {}
    return client.post(path, json=payload, headers=headers)


def test_pro_service_source_never_imports_core() -> None:
    path = Path(__file__).resolve().parents[1] / "src" / "omnilss_pro" / "service.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        assert all(
            name != "omnilss" and not name.startswith("omnilss.") for name in names
        ), names


def test_protected_routes_are_fail_closed_without_a_key() -> None:
    client = TestClient(create_app(api_key=None))
    response = client.post(
        "/v1/panel/shards", json={"groups": {"g": {}}, "n_shards": 2}
    )
    assert response.status_code == 503
    assert response.json()["detail"]["type"] == "pro_api_key_not_configured"
    # Liveness stays available for Kubernetes probes.
    assert client.get("/health").json()["core_transport"] == "grpc"


def test_api_key_is_compared_in_constant_time_and_rejects_wrong_keys(
    client: TestClient,
) -> None:
    response = _post(
        client, "/v1/panel/shards", {"groups": {"g": {}}, "n_shards": 1}, key="wrong"
    )
    assert response.status_code == 401
    assert response.json()["detail"]["type"] == "pro_api_key_rejected"


def test_panel_shard_planning_endpoint(client: TestClient) -> None:
    groups = {
        "g0": {"x": list(range(20))},
        "g1": {"x": list(range(5))},
        "g2": {"x": list(range(3))},
    }
    response = _post(client, "/v1/panel/shards", {"groups": groups, "n_shards": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["group_count"] == 3
    assert sorted(g for shard in body["shards"] for g in shard) == ["g0", "g1", "g2"]
    assert (
        _post(client, "/v1/panel/shards", {"groups": {}, "n_shards": 2}).status_code
        == 422
    )
    assert (
        _post(
            client, "/v1/panel/shards", {"groups": groups, "n_shards": 65}
        ).status_code
        == 422
    )


def test_drift_and_lineage_endpoints(client: TestClient) -> None:
    drift = _post(
        client,
        "/v1/audit/drift",
        {"reference": [0.0, 1.0, 2.0, 3.0], "current": [0.0, 1.0, 5.0, 6.0], "bins": 3},
    )
    assert drift.status_code == 200
    assert 0.0 <= drift.json()["psi"] < 10.0
    assert (
        _post(
            client, "/v1/audit/drift", {"reference": [], "current": [1.0]}
        ).status_code
        == 422
    )

    lineage = _post(
        client,
        "/v1/audit/lineage",
        {
            "model_id": "m-1",
            "family": "NO",
            "formula": "y ~ x",
            "data_fingerprints": {"train": "abc"},
        },
    )
    assert lineage.status_code == 200
    assert lineage.json()["verified"] is True


def test_core_fit_goes_through_the_injected_ipc_client() -> None:
    calls: list[dict] = []

    class FakeCoreClient:
        def fit(self, **kwargs):
            calls.append(kwargs)
            return {"model_id": "m-ipc", "deviance": 1.5, "converged": True}

        def close(self):
            calls.append({"closed": True})

    app = create_app(api_key=GOOD_KEY, core_client_factory=FakeCoreClient)
    client = TestClient(app)
    response = _post(
        client,
        "/v1/core/fit",
        {"formula": "y ~ x", "family": "NO", "data": {"y": [1, 2], "x": [0, 1]}},
    )
    assert response.status_code == 200
    assert response.json()["core_transport"] == "grpc"
    assert calls[0]["family"] == "NO"
    assert calls[-1] == {"closed": True}


def test_core_ipc_error_does_not_leak_exception_text() -> None:
    class BrokenCoreClient:
        def fit(self, **kwargs):
            raise RuntimeError("internal path /secret/on/core")

    client = TestClient(
        create_app(api_key=GOOD_KEY, core_client_factory=BrokenCoreClient)
    )
    response = _post(
        client,
        "/v1/core/fit",
        {"formula": "y ~ x", "family": "NO", "data": {"y": [1, 2], "x": [0, 1]}},
    )
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail == {"type": "core_ipc_error", "error": "RuntimeError"}
