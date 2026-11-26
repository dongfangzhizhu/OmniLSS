"""WP-0.4 tests: import cold-start latency, lazy exports, precision policy, capabilities."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

import pytest

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")


def _run_fresh_python(code: str) -> str:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["JAX_PLATFORMS"] = "cpu"
    env.pop("JAX_ENABLE_X64", None)
    env.pop("OMNILSS_FORCE_X32", None)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{existing_pp}" if existing_pp else SRC_DIR
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return proc.stdout.strip()


def test_import_omnilss_fast_and_lazy() -> None:
    """`import omnilss` must stay fast and must not eagerly import heavy stacks."""
    code = """
import json, sys, time
t0 = time.perf_counter()
import omnilss
elapsed = time.perf_counter() - t0
print(json.dumps({
    "elapsed": elapsed,
    "jax_loaded": "jax" in sys.modules,
    "scipy_stats_loaded": "scipy.stats" in sys.modules,
    "pandas_loaded": "pandas" in sys.modules,
    "version": omnilss.__version__,
}))
"""
    # Warm the OS filesystem cache once so cold AV/disk effects don't skew subprocess timing.
    _run_fresh_python("import omnilss")
    best = min(json.loads(_run_fresh_python(code))["elapsed"] for _ in range(2))
    info = json.loads(_run_fresh_python(code))
    assert min(best, info["elapsed"]) < 1.5, f"import omnilss took {info['elapsed']:.3f}s"
    assert info["jax_loaded"] is False
    assert info["scipy_stats_loaded"] is False
    assert info["pandas_loaded"] is False
    assert isinstance(info["version"], str) and len(info["version"]) > 0


def test_x64_enabled_both_import_orders() -> None:
    """x64 policy must hold whether `omnilss` is imported before or after `jax`."""
    out_before = _run_fresh_python(
        "import omnilss, jax; print(jax.config.jax_enable_x64)"
    )
    out_after = _run_fresh_python(
        "import jax, omnilss; print(jax.config.jax_enable_x64)"
    )
    assert out_before == "True"
    assert out_after == "True"


def test_all_exports_resolvable_and_dir_complete() -> None:
    """Every `__all__` symbol must resolve via PEP 562 without submodule shadowing."""
    import omnilss

    all_names = list(omnilss.__all__)
    dir_names = set(dir(omnilss))
    assert set(all_names).issubset(dir_names)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ImportWarning)
        # Resolve a sibling attribute from .edf first, then verify `omnilss.edf`
        # still resolves to the callable rather than being shadowed by the submodule.
        assert callable(omnilss.edfAll)
        assert callable(omnilss.edf)

        for name in all_names:
            val = getattr(omnilss, name)
            # Soft-optional exports may only be None if an optional extra is absent,
            # never AttributeError.
            assert hasattr(omnilss, name) or val is None

    for core_name in (
        "gamlss",
        "gamlss_ml",
        "NO",
        "GA",
        "PO",
        "BEINF",
        "vcov",
        "rvcov",
        "wp",
        "config",
        "GAIC",
        "IC",
        "quantile_residuals",
        "predict",
        "predict_params",
        "check_installation",
    ):
        assert getattr(omnilss, core_name) is not None

    with pytest.raises(AttributeError):
        _ = omnilss.definitely_nonexistent_symbol_xyz


def test_submodule_import_does_not_shadow_callable_export() -> None:
    """Importing `omnilss.fitDist` first must not shadow `from omnilss import fitDist`."""
    code = """
import importlib
mod = importlib.import_module("omnilss.fitDist")
from omnilss import fitDist
assert mod is not fitDist
assert callable(fitDist)
print("ok")
"""
    assert _run_fresh_python(code) == "ok"


def test_family_capabilities_lazy_init() -> None:
    """Importing family_capabilities must not eagerly scan all AST definitions."""
    code = """
import json
import omnilss.family_capabilities as fc
loaded_before = bool(fc._DEFAULT_CAPABILITIES._loaded)
no_cap = fc.get_family_capability("NO")
loaded_after = bool(fc._DEFAULT_CAPABILITIES._loaded)
print(json.dumps({
    "before": loaded_before,
    "after": loaded_after,
    "count": len(fc._DEFAULT_CAPABILITIES),
    "no_name": no_cap.name,
}))
"""
    info = json.loads(_run_fresh_python(code))
    assert info["before"] is False
    assert info["after"] is True
    assert info["count"] >= 140
    assert info["no_name"] == "NO"
