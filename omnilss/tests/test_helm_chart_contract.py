"""Helm chart contract gate.

The chart under ``deploy/helm/omnilss`` is the only place where the service
tier's runtime guarantees (non-root, read-only root filesystem, mTLS mount,
default-deny network policy, autoscaling) are turned into manifests.  Nothing
in the test suite used to read it, so two regressions slipped through:

* ``autoscaling.enabled: true`` was set in ``values.yaml`` while no HPA
  template existed -- the value was dead configuration (capability present,
  entry point missing);
* ``containerSecurityContext.capabilities.drop`` and
  ``networkPolicy.ingress.*`` were hardcoded in the templates, so changing the
  values had no effect;
* the NetworkPolicy listed ``ingress: - ports:`` without ``from:``, which
  Kubernetes reads as "allow every source on these ports" -- a policy that
  looks like a guard but denies nothing.

These tests are static (no ``helm``/``kubectl`` binary required) except for the
last one, which renders the chart when Helm happens to be installed.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

CHART = Path(__file__).resolve().parents[2] / "deploy" / "helm" / "omnilss"
TEMPLATES = CHART / "templates"

# ``toYaml .Values.<path>`` covers every leaf below <path>; the leaf scanner has
# to know that or it reports false positives for resources.*/capabilities.*.
_TOYAML = re.compile(r"toYaml\s+\.Values\.([A-Za-z0-9_.]+)")


def _values() -> dict:
    with (CHART / "values.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _template_text() -> dict[str, str]:
    return {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(TEMPLATES.glob("*.yaml"))
    }


def _deployment_templates() -> dict[str, str]:
    """Templates whose top-level ``kind`` really is a Deployment.

    ``hpa.yaml`` also contains the string ``kind: Deployment`` -- inside
    ``scaleTargetRef`` -- so a naive substring match would treat it as one.
    """
    return {
        name: text
        for name, text in _template_text().items()
        if re.search(r"^kind: Deployment$", text, re.MULTILINE)
    }


def _leaves(node: dict, prefix: str = "") -> list[str]:
    found: list[str] = []
    for key, value in node.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            found.extend(_leaves(value, path))
        else:
            found.append(path)
    return found


def test_every_values_key_is_rendered_by_a_template() -> None:
    """No value may be dead configuration.

    A key in ``values.yaml`` that no template reads is silently ignored by
    Helm, so operators believe they configured something they did not.
    """
    text = "\n".join(_template_text().values())
    subtree_roots = [match.rstrip(".") for match in _TOYAML.findall(text)]

    dead: list[str] = []
    for leaf in _leaves(_values()):
        if any(
            leaf == root or leaf.startswith(root + ".") for root in subtree_roots
        ):
            continue
        if f".Values.{leaf}" in text:
            continue
        # Allowed indirection: the chart may hand a subtree to a range/local.
        dead.append(leaf)

    assert not dead, (
        "values.yaml entries that no template reads (dead configuration): "
        f"{sorted(dead)}"
    )


def test_autoscaling_values_drive_a_hpa_for_both_tiers() -> None:
    values = _values()
    assert values["autoscaling"]["enabled"] is True, (
        "this contract asserts the shipped default; flip the value and the "
        "expectation together if that is deliberate"
    )

    hpa = _template_text().get("hpa.yaml")
    assert hpa is not None, "autoscaling.enabled=true but no templates/hpa.yaml"

    assert hpa.lstrip().startswith("{{- if .Values.autoscaling.enabled }}"), (
        "the HPA template must be gated on autoscaling.enabled"
    )
    assert "autoscaling/v2" in hpa, "HPA must use autoscaling/v2 (v1 is removed)"
    assert "{{ $.Values.autoscaling.minReplicas }}" in hpa
    assert "{{ $.Values.autoscaling.maxReplicas }}" in hpa
    assert "{{ $.Values.autoscaling.targetCPUUtilizationPercentage }}" in hpa

    # Both Deployments must be scaled, and the target names must match the
    # names the Deployment templates actually create.
    deployments = _deployment_templates()
    created = {
        match.group(1)
        for text in deployments.values()
        for match in re.finditer(
            r"^  name: \{\{ \.Release\.Name \}\}-(\w+)$", text, re.MULTILINE
        )
    }
    assert created == {"grpc", "http"}, f"unexpected Deployment names: {created}"

    # The HPA is generated once per tier, so the tier list has to name them.
    # Helm's ``list`` is whitespace-fed (``list "http" "grpc"``), not comma-fed.
    tier_list = re.search(r"range \$tier := list ([^}]*)", hpa)
    assert tier_list, "hpa.yaml must iterate over the tiers it scales"
    scaled = set(re.findall(r'"(\w+)"', tier_list.group(1)))
    assert scaled == created, f"HPA targets {scaled} do not cover Deployments {created}"
    assert "name: {{ $.Release.Name }}-{{ $tier }}" in hpa, (
        "HPA scaleTargetRef must resolve to the Deployment name"
    )


def test_deployments_do_not_pin_replicas_when_autoscaling_is_enabled() -> None:
    """A fixed ``replicas`` fights the HPA on every ``helm upgrade``."""
    deployments = _deployment_templates()
    assert deployments, "no Deployment templates found"
    for name, text in deployments.items():
        assert "{{- if not .Values.autoscaling.enabled }}" in text, (
            f"{name} sets spec.replicas unconditionally, which resets the HPA "
            "scale on every upgrade"
        )


def test_container_security_context_is_value_driven() -> None:
    values = _values()
    assert values["podSecurityContext"]["runAsNonRoot"] is True
    assert values["containerSecurityContext"]["allowPrivilegeEscalation"] is False
    assert values["containerSecurityContext"]["readOnlyRootFilesystem"] is True
    assert values["containerSecurityContext"]["capabilities"]["drop"] == ["ALL"]

    deployments = _deployment_templates()
    assert deployments, "no Deployment templates found"
    for name, text in deployments.items():
        for key in (
            "runAsNonRoot",
            "runAsUser",
            "readOnlyRootFilesystem",
            "allowPrivilegeEscalation",
        ):
            assert f".Values." in text and key in text, f"{name} lost {key}"
        # ``drop: ["ALL"]`` hardcoded means the value cannot be overridden and
        # the dead-configuration gate above would have to be bypassed.
        assert 'drop: ["ALL"]' not in text, (
            f"{name} hardcodes capabilities.drop; render the value instead"
        )
        assert "toYaml .Values.containerSecurityContext.capabilities" in text


def test_network_policy_denies_by_default() -> None:
    """Every ingress rule must name its sources.

    ``ingress: - ports: ...`` without ``from:`` is an allow-from-anywhere rule;
    the chart shipped exactly that while claiming to guard the tier.
    """
    text = _template_text().get("networkpolicy.yaml")
    assert text is not None, "networkpolicy.yaml is missing"
    assert text.lstrip().startswith("{{- if .Values.networkPolicy.enabled }}")

    # Slice the ingress block between the top-level ``ingress:`` and ``egress:``
    # keys; the scalar list items under policyTypes must not leak in.
    assert "\n  ingress:" in text, "no top-level ingress section"
    tail = text.split("\n  ingress:", 1)[1]
    ingress_section = re.split(r"^  egress:", tail, maxsplit=1, flags=re.MULTILINE)[0]
    # Comments between rules would otherwise land at the head of a block and
    # hide the ``from:`` that follows them.
    ingress_section = re.sub(r"^[ \t]*#[^\n]*\n", "", ingress_section, flags=re.MULTILINE)
    blocks = [
        block
        for block in re.split(r"^    - ", ingress_section, flags=re.MULTILINE)
        if block.strip() and not block.lstrip().startswith("{{-")
    ]
    assert blocks, "no ingress rules found"
    for rule in blocks:
        assert rule.lstrip().startswith("from:"), (
            "ingress rule without a `from:` selector is allow-from-anywhere in "
            f"Kubernetes:\n{rule}"
        )
        assert "ports:" in rule, f"ingress rule without ports:\n{rule}"
        assert "port: {{" in rule, (
            "ingress ports must come from values, not literals, or the policy "
            f"diverges from the Service:\n{rule}"
        )

    assert "- Egress" in text, "the policy must also govern egress"
    assert "dnsPort" in text, "egress must allow DNS explicitly"


def test_image_tag_is_not_a_floating_latest() -> None:
    values = _values()
    tag = str(values["image"]["tag"]).strip()
    assert tag and tag != "latest", "pin an explicit image tag"
    assert values["image"]["pullPolicy"] in {"IfNotPresent", "Always"}


def test_chart_metadata_is_complete() -> None:
    with (CHART / "Chart.yaml").open(encoding="utf-8") as handle:
        chart = yaml.safe_load(handle)
    for key in ("apiVersion", "name", "version", "description"):
        assert chart.get(key), f"Chart.yaml is missing {key}"
    values = _values()
    assert str(chart["version"]) == str(values["image"]["tag"]), (
        "chart version and image tag drifted apart; the chart tag is what "
        "operators pin"
    )


def _helm_binary() -> str | None:
    """``HELM_BIN`` wins so CI can point at a pinned download."""
    import os

    override = os.environ.get("HELM_BIN")
    if override and Path(override).exists():
        return override
    return shutil.which("helm")


@pytest.mark.skipif(
    _helm_binary() is None,
    reason="helm binary not installed (set HELM_BIN to enable the render gate)",
)
def test_chart_renders_with_helm(tmp_path: Path) -> None:
    out = tmp_path / "rendered.yaml"
    result = subprocess.run(
        [_helm_binary(), "template", "release", str(CHART)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    out.write_text(result.stdout, encoding="utf-8")

    kinds = [doc.get("kind") for doc in yaml.safe_load_all(result.stdout) if doc]
    assert kinds.count("HorizontalPodAutoscaler") == 2
    assert kinds.count("Deployment") == 2
    assert "NetworkPolicy" in kinds

    for doc in yaml.safe_load_all(result.stdout):
        if not doc or doc.get("kind") != "Deployment":
            continue
        assert "replicas" not in doc["spec"], (
            "autoscaling.enabled=true must leave replicas to the HPA"
        )
