"""License metadata must match what the code files claim.

The Stage-3A clean-room split is described in the master plan as "Apache-2.0
core vs GPL-3.0 R-compat".  Three files contradicted that description in
opposite directions:

* ``tools/clean_room_audit.py`` declared ``Apache-2.0 OR
  LicenseRef-OmniLSS-Commercial`` while ``omnilss/pyproject.toml`` says
  ``GPL-3.0-or-later`` -- a tool shipped inside a GPL distribution claiming to
  be the license of a package that does not exist yet;
* ``omnilss-r-compat`` docstrings claimed the legacy code was "isolated from
  Apache-2.0 core" although the package is a two-file re-export shim that
  imports ``omnilss``;
* ``omnilss-pro/pyproject.toml`` declared no license at all.

Relicensing is a legal decision, not a code edit, so these tests do not demand
Apache-2.0.  They demand **consistency**: an SPDX header may not disagree with
the package it lives in, and the shim may not hide its dependency.

Route C was chosen on 2026-12-01: the public library stays GPL-3.0-or-later and
the commercial tier is an independent distribution that reaches the core only
over gRPC.  ``test_route_c_boundary_is_declared_in_metadata`` makes that
decision fail-closed instead of leaving it as a sentence in an architecture doc.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

try:  # Python 3.11+
    import tomllib as _toml
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as _toml

_SPDX = re.compile(r"SPDX-License-Identifier:\s*(.+)")

# package metadata file -> source trees whose SPDX headers it governs
PACKAGES: dict[str, tuple[str, ...]] = {
    "omnilss/pyproject.toml": (
        "omnilss/src",
        "tools",
        "scripts",
    ),
    "omnilss-r-compat/pyproject.toml": ("omnilss-r-compat/src",),
    "omnilss-pro/pyproject.toml": ("omnilss-pro/src",),
}


def _project(pyproject: str) -> dict:
    with (ROOT / pyproject).open("rb") as handle:
        return _toml.load(handle)["project"]


def _declared_license_identifiers(pyproject: str) -> set[str]:
    """Return the SPDX identifiers a package's metadata allows.

    ``license`` may be ``{text = "..."}`` (legacy) or a bare SPDX string
    (PEP 639); ``A OR B`` declares dual licensing, so each side is legal.
    """
    project = _project(pyproject)
    raw = project.get("license")
    if isinstance(raw, dict):
        raw = raw.get("text")
    assert isinstance(raw, str) and raw.strip(), (
        f"{pyproject} declares no license; the tier's copyleft scope has to be "
        "knowable from metadata alone"
    )
    return {part.strip() for part in re.split(r"\bOR\b", raw) if part.strip()}


def _python_files(tree: str):
    base = ROOT / tree
    if not base.exists():
        return
    for path in base.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        yield path


@pytest.mark.parametrize("pyproject", sorted(PACKAGES))
def test_spdx_headers_agree_with_package_license(pyproject: str) -> None:
    allowed = _declared_license_identifiers(pyproject)
    offenders: list[str] = []
    for tree in PACKAGES[pyproject]:
        for path in _python_files(tree):
            head = path.read_text(encoding="utf-8", errors="replace").split("\n", 5)[:5]
            for line in head:
                match = _SPDX.search(line)
                if not match:
                    continue
                declared = {part.strip() for part in re.split(r"\bOR\b", match.group(1))}
                if not declared <= allowed:
                    offenders.append(
                        f"{path.relative_to(ROOT)} declares {match.group(1).strip()!r}, "
                        f"{pyproject} allows {sorted(allowed)}"
                    )
    assert not offenders, "SPDX headers disagree with pyproject:\n" + "\n".join(offenders)


def test_core_license_is_still_copyleft_until_the_split_lands() -> None:
    """Guards against a premature "we are Apache-2.0 now" claim.

    When the clean-room split is actually delivered, ``omnilss/pyproject.toml``
    will say so and this assertion flips together with the code move.
    """
    allowed = _declared_license_identifiers("omnilss/pyproject.toml")
    assert "GPL-3.0-or-later" in allowed, (
        "core license changed; if the Apache-2.0 split was delivered, update "
        "this test and docs/architecture/30-day-feature-freeze.md together"
    )
    # The R-port residue must still be physically inside the core package.
    assert (ROOT / "omnilss" / "src" / "omnilss" / "gamlss_5.py").exists(), (
        "a file this test used to see inside omnilss is gone; if the R-port "
        "residue was moved out, the clean-room split has progressed and this "
        "assertion must be replaced with the new layout"
    )


def test_r_compat_is_a_shim_and_says_so() -> None:
    """A re-export shim must declare the dependency it re-exports from."""
    project = _project("omnilss-r-compat/pyproject.toml")
    deps = project.get("dependencies") or []
    assert any(str(dep).startswith("omnilss>=") for dep in deps), (
        "omnilss-r-compat imports `omnilss` at call time; without a declared "
        f"dependency the package installs and then fails at first use: {deps}"
    )

    registry = (
        ROOT / "omnilss-r-compat" / "src" / "omnilss_r_compat" / "registry.py"
    ).read_text(encoding="utf-8")
    assert "re-export shim" in registry, (
        "registry.py must describe itself honestly; the docstring is the only "
        "place a reader learns this is not a physical split"
    )


def test_pro_tier_declares_a_non_osi_license() -> None:
    allowed = _declared_license_identifiers("omnilss-pro/pyproject.toml")
    assert not any("GPL" in item for item in allowed), (
        "the commercial tier must not inherit the core's copyleft license"
    )
    # The SPDX ref used by the pro sources themselves; a plain "Proprietary"
    # string here would disagree with every header in the package.
    assert allowed == {"LicenseRef-OmniLSS-Commercial"}


def test_route_c_boundary_is_declared_in_metadata() -> None:
    """Chosen route C: GPL core, commercial Pro with no core package dependency.

    Without the dependency assertion the "IPC only" boundary is only a source
    convention: a single ``omnilss`` entry in Pro's dependency list would pull
    the GPL core into every commercial install and invalidate the decision.
    """
    core = _declared_license_identifiers("omnilss/pyproject.toml")
    assert core == {"GPL-3.0-or-later"}, (
        f"route C keeps the public core copyleft; unexpected change: {sorted(core)}"
    )

    pro_deps = [str(dep) for dep in _project("omnilss-pro/pyproject.toml").get("dependencies") or []]
    assert not [dep for dep in pro_deps if dep.lower().startswith("omnilss")], (
        f"Pro must reach the core over gRPC, not as a package dependency: {pro_deps}"
    )

    for pyproject in PACKAGES:
        declared = _declared_license_identifiers(pyproject)
        assert not [item for item in declared if "Apache-2.0" in item], (
            f"route C does not create an Apache-2.0 tier: {pyproject} declares {sorted(declared)}"
        )
