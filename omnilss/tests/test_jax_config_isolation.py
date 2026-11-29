"""Importing ``omnilss`` is allowed to change JAX's defaults -- and must.

``omnilss._precision`` sets ``JAX_ENABLE_X64=true`` at import time because the
whole package is written in float64.  That mutation is process-wide, so a
subprocess spawned *after* the import inherits it.  The isolation test therefore
has to scrub the variable before checking JAX's untouched default -- asserting
on the inherited environment only proved that the test runner had imported
``omnilss`` at some point.
"""

from __future__ import annotations

import os
import subprocess
import sys


def _isolated_env() -> dict[str, str]:
    """Environment with the X64 decision removed, so JAX reports its own default."""
    return {
        key: value for key, value in os.environ.items() if key != "JAX_ENABLE_X64"
    }


def test_jax_x64_default_without_omnilss_import() -> None:
    code = "import jax; print(jax.config.read('jax_enable_x64'))"
    out = subprocess.check_output(
        [sys.executable, "-c", code], text=True, env=_isolated_env()
    ).strip()
    assert out in {"False", "0"}


def test_importing_omnilss_enables_x64_for_the_process() -> None:
    """The counterpart guarantee: our users never opt in manually.

    Nothing else pins x64, so this import-time side effect in ``_precision.py``
    is the only thing standing between a fresh install and silently truncated
    float64 arithmetic.
    """
    code = "import omnilss, jax; print(jax.config.read('jax_enable_x64'))"
    out = subprocess.check_output(
        [sys.executable, "-c", code], text=True, env=_isolated_env()
    ).strip()
    assert out in {"True", "1"}, (
        "importing omnilss no longer turns on JAX x64; float64 arithmetic in the "
        "package would silently degrade to float32"
    )
