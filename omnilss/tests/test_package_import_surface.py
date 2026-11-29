"""The importable surface of ``omnilss`` must be exactly what survives.

The Stage-0 cleanup deleted ~30 modules (``omnilss/smooth/``,
``omnilss/runtime/``, ``omnilss/inference/``, ``omnilss/validation/``,
``omnilss/core/laplace.py``, ``omnilss/core/mixture.py``,
``omnilss/api/public/``, ``omnilss/fitting_jit.py``,
``omnilss/memory_optimization.py``, ...) together with the tests that covered
them.  Nothing checked that the remaining tree still imports as a whole, so a
leftover ``from omnilss.runtime import ...`` would only surface when the
importing module happened to be exercised.

These tests fail closed in both directions:

* every surviving module must import (no dangling references to deleted code);
* the deleted packages must stay deleted (no accidental resurrection through a
  stray ``__init__.py``), because the architecture doc now points at this test
  as the authority on what is importable.
"""

from __future__ import annotations

import importlib
import os
import pkgutil
import re
import subprocess
import sys
from pathlib import Path

import pytest

import omnilss

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT / "omnilss" / "src"

DELETED_PACKAGES = (
    "omnilss.smooth",
    "omnilss.smooth.spline",
    "omnilss.smooth.penalties",
    "omnilss.smooth.tensor_spline",
    "omnilss.runtime",
    "omnilss.runtime.backend",
    "omnilss.runtime.config",
    "omnilss.runtime.errors",
    "omnilss.runtime.observability",
    "omnilss.runtime.optimizer",
    "omnilss.runtime.profiling",
    "omnilss.inference",
    "omnilss.validation.hardening",
    "omnilss.validation.reproducibility",
    "omnilss.validation.statistical",
    "omnilss.core.laplace",
    "omnilss.core.mixture",
    "omnilss.core.likelihood",
    "omnilss.core.losses",
    "omnilss.api.public",
    "omnilss.fitting_jit",
    "omnilss.memory_optimization",
    "omnilss.algorithms.cg_algorithm_full",
)


def _all_modules() -> list[str]:
    return sorted(
        name
        for _, name, _ in pkgutil.walk_packages(omnilss.__path__, "omnilss.")
    )


def test_every_surviving_module_imports(tmp_path: Path, monkeypatch) -> None:
    """Walk the package and import each module in isolation-safe order.

    ``omnilss.api.grpc.server`` builds a module-level model registry that writes
    SQLite at import time, so the DB path is redirected into ``tmp_path`` --
    otherwise two concurrent test processes collide on the same file and this
    test reports a lock error instead of an import error.
    """
    monkeypatch.setenv(
        "OMNILSS_MODEL_DB_PATH", str(tmp_path / "import-surface.sqlite3")
    )
    monkeypatch.setenv(
        "OMNILSS_MODEL_STORE_DIR", str(tmp_path / "import-surface-models")
    )

    modules = _all_modules()
    assert len(modules) > 200, (
        f"only {len(modules)} modules discovered under {omnilss.__path__}; the "
        "walk itself is broken, not the package"
    )

    failures: list[str] = []
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - the message is the assertion
            failures.append(f"{name}: {type(exc).__name__}: {exc}")

    assert not failures, "modules failed to import:\n" + "\n".join(failures)


@pytest.mark.parametrize("name", DELETED_PACKAGES)
def test_deleted_packages_stay_deleted(name: str) -> None:
    # ``find_spec`` on a child of a missing parent raises instead of returning
    # None, so "gone" has to be checked through the exception too.
    try:
        spec = importlib.util.find_spec(name)
    except ModuleNotFoundError:
        spec = None
    assert spec is None, (
        f"{name} is importable again; the Stage-0 cleanup intended to remove it "
        "and docs/architecture/30-day-feature-freeze.md now documents its absence"
    )


def test_no_source_file_references_a_deleted_module() -> None:
    """Static sweep: a string reference is enough to break at runtime."""
    deleted_roots = {
        "omnilss.smooth",
        "omnilss.runtime",
        "omnilss.inference",
        "omnilss.validation",
        "omnilss.api.public",
        "omnilss.core.laplace",
        "omnilss.core.mixture",
        "omnilss.core.likelihood",
        "omnilss.core.losses",
        "omnilss.fitting_jit",
        "omnilss.memory_optimization",
        "omnilss.algorithms.cg_algorithm_full",
    }
    pattern = re.compile(
        r"(?:from\s+|import\s+)(omnilss\.[A-Za-z0-9_.]+)"
    )

    offenders: list[str] = []
    for path in SOURCE_ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in pattern.finditer(text):
            target = match.group(1)
            if any(
                target == root or target.startswith(root + ".")
                for root in deleted_roots
            ):
                offenders.append(f"{path.relative_to(ROOT)} -> {target}")

    assert not offenders, "references to deleted modules:\n" + "\n".join(sorted(set(offenders)))


def test_core_package_does_not_import_the_commercial_tier() -> None:
    """The core is GPL; importing the proprietary tier would taint it."""
    needle = re.compile(r"^\s*(?:from|import)\s+omnilss_pro\b", re.MULTILINE)
    offenders: list[str] = []
    for path in SOURCE_ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        if needle.search(path.read_text(encoding="utf-8", errors="replace")):
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"core imports omnilss_pro (IPC boundary broken): {offenders}"
