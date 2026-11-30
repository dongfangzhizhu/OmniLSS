# SPDX-License-Identifier: LicenseRef-OmniLSS-Commercial
"""Pro deployment contract for route C: a separate process with IPC-only egress."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
PRO_CHART = ROOT / "deploy" / "helm" / "omnilss-pro"
CORE_CHART = ROOT / "deploy" / "helm" / "omnilss"
TOYAML = re.compile(r"toYaml\s+\.Values\.([A-Za-z0-9_.]+)")


def _values(chart: Path) -> dict:
    with (chart / "values.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _templates(chart: Path) -> dict[str, str]:
    return {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted((chart / "templates").glob("*.yaml"))
    }


def _leaves(node: dict, prefix: str = "") -> list[str]:
    out: list[str] = []
    for key, value in node.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.extend(_leaves(value, path))
        else:
            out.append(path)
    return out


def test_pro_chart_has_a_runnable_deployment_and_service() -> None:
    assert (PRO_CHART / "Chart.yaml").is_file()
    text = _templates(PRO_CHART)
    deployment = text.get("deployment.yaml") or ""
    assert re.search(r"^kind: Deployment$", deployment, re.MULTILINE)
    assert re.search(r"^kind: Service$", text.get("service.yaml", ""), re.MULTILINE)
    assert "uvicorn" in (ROOT / "omnilss-pro" / "Dockerfile").read_text(
        encoding="utf-8"
    )


def test_pro_values_are_not_dead_configuration() -> None:
    text = "\n".join(_templates(PRO_CHART).values())
    roots = [match.rstrip(".") for match in TOYAML.findall(text)]
    dead = [
        leaf
        for leaf in _leaves(_values(PRO_CHART))
        if not any(leaf == root or leaf.startswith(root + ".") for root in roots)
        and f".Values.{leaf}" not in text
    ]
    assert not dead, f"unrendered Pro values: {dead}"


def test_pro_ipc_credentials_and_core_endpoint_are_wired() -> None:
    deployment = _templates(PRO_CHART)["deployment.yaml"]
    for name in ("OMNILSS_CORE_HOST", "OMNILSS_CORE_PORT", "OMNILSS_CORE_TLS"):
        assert f"name: {name}" in deployment, f"{name} not wired into the Pro container"
    assert (
        "OMNILSS_PRO_API_KEY" in deployment
    ), "the service is fail-closed without a key; the chart must offer a Secret source"
    assert "secretKeyRef:" in deployment
    # The commercial process must not mount or install the GPL package.
    assert "omnilss-src" not in deployment and "pip install" not in deployment


def test_pro_egress_is_restricted_to_core_grpc_and_dns() -> None:
    text = _templates(PRO_CHART)["networkpolicy.yaml"]
    assert text.lstrip().startswith("{{- if .Values.networkPolicy.enabled }}")
    assert "\n  egress:" in text
    egress = text.split("\n  egress:", 1)[1]
    egress = re.sub(r"^[ \t]*#[^\n]*\n", "", egress, flags=re.MULTILINE)
    blocks = [
        block
        for block in re.split(r"^    - ", egress, flags=re.MULTILINE)
        if block.strip() and not block.lstrip().startswith("{{-")
    ]
    assert len(blocks) >= 2
    for block in blocks:
        assert "to:" in block, f"egress rule without a destination: {block[:80]}"
        assert "ports:" in block, f"egress rule without ports: {block[:80]}"
    assert "app.kubernetes.io/name: omnilss-grpc" in egress
    assert "{{ .Values.core.grpcPort }}" in egress
    # Ingress rules likewise must name their sources.
    ingress = text.split("\n  ingress:", 1)[1].split("\n  egress:", 1)[0]
    assert "- from:" in ingress


def test_core_chart_can_allow_a_separate_pro_release_on_grpc() -> None:
    """Pro is a distinct Helm release; core's default-deny would block it."""
    core_values = _values(CORE_CHART)
    ingress = core_values["networkPolicy"]["ingress"]
    assert (
        "grpcAdditionalPodLabels" in ingress
    ), "no documented way for a Pro release to reach Core's gRPC port"
    core_np = _templates(CORE_CHART)["networkpolicy.yaml"]
    assert ".Values.networkPolicy.ingress.grpcAdditionalPodLabels" in core_np
    # The default must remain deny-by-default.
    assert ingress["grpcAdditionalPodLabels"] == {}
    assert ingress["grpcAdditionalNamespaceLabels"] == {}


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm binary not installed")
@pytest.mark.parametrize("chart", [PRO_CHART, CORE_CHART])
def test_helm_lint(chart: Path) -> None:
    result = subprocess.run(
        [shutil.which("helm"), "lint", str(chart)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
