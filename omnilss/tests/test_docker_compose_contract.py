"""Compose must follow the same route-C boundary as the Helm charts.

The server Dockerfile switched to a repository-root build context, so a
``build: ./omnilss-server`` in compose silently became stale.  The Pro service
had the same problem in a different form: it still ran the integration test as
its command and passed Core's ``OMNILSS_API_TOKEN`` under a name the Pro client
never reads.
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> dict:
    with (ROOT / name).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_core_services_build_from_the_repository_root() -> None:
    compose = _load("docker-compose.yml")
    for name in ("omnilss-core-grpc", "omnilss-core-http"):
        build = compose["services"][name]["build"]
        assert build == {
            "context": ".",
            "dockerfile": "omnilss-server/Dockerfile",
        }, f"{name} uses a stale build context; the Dockerfile installs ./omnilss"


def test_no_service_runs_tests_as_its_runtime_command() -> None:
    compose = _load("docker-compose.yml")
    for name, service in compose["services"].items():
        command = service.get("command", "")
        assert "pytest" not in str(
            command
        ), f"{name} still runs a test suite as its container command"


def test_pro_service_wires_its_own_credential_and_the_core_token() -> None:
    compose = _load("docker-compose.yml")
    pro = compose["services"]["omnilss-pro"]
    env = pro["environment"]
    assert "OMNILSS_CORE_TOKEN" in env, "the Pro client reads OMNILSS_CORE_TOKEN"
    assert "OMNILSS_PRO_API_KEY" in env, "Pro's inbound routes are fail-closed"
    assert "OMNILSS_API_TOKEN" not in env, "Core's inbound token was silently ignored"
    assert pro["depends_on"]["omnilss-core-grpc"]["condition"] == "service_healthy"
    assert "8001:8001" in pro["ports"]
    assert "/health" in str(pro["healthcheck"]["test"])


def test_tls_overlay_supplies_the_core_ca_to_pro() -> None:
    tls = _load("docker-compose.tls.yml")
    pro = tls["services"]["omnilss-pro"]
    assert pro["environment"]["OMNILSS_CORE_TLS"] == "1"
    assert pro["environment"]["OMNILSS_CORE_ROOT_CERT_PATH"].endswith("server.crt")
    assert any(volume.endswith(":ro") for volume in pro["volumes"])

    service_source = (
        ROOT / "omnilss-pro" / "src" / "omnilss_pro" / "service.py"
    ).read_text(encoding="utf-8")
    assert (
        "OMNILSS_CORE_ROOT_CERT_PATH" in service_source
    ), "the compose overlay sets a variable the Pro client never reads"


def test_images_still_pin_the_same_digest() -> None:
    """The compose-level fix must not reintroduce floating base tags."""
    digests = set()
    for name in ("omnilss-server/Dockerfile", "omnilss-pro/Dockerfile"):
        text = (ROOT / name).read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.startswith("FROM python:3.11-slim@sha256:"):
                digests.add(line.split("@sha256:")[1].strip())
    assert len(digests) == 1, f"Core/Pro base images drifted: {digests}"
