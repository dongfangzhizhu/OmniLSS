"""Global numerical precision policy for omnilss.

Enables JAX float64 (x64) at import time so that every ``jnp.asarray(..., dtype=jnp.float64)``
in the codebase actually produces float64 instead of silently truncating to float32.

This module MUST be imported before any other omnilss module touches JAX.
``omnilss/__init__.py`` imports it first; tests and tools that import
``omnilss`` directly inherit the policy.  For isolated use, import this
module before importing anything else from omnilss.
"""

from __future__ import annotations

import os as _os
import sys as _sys

# Configure float64 (x64) without forcing an eager ``import jax`` at module load.
# If JAX has already been imported in the host process, update its live config;
# otherwise set ``JAX_ENABLE_X64=true`` so the first subsequent ``import jax``
# initializes in x64 mode. Set ``OMNILSS_FORCE_X32=1`` to opt out.
if _os.environ.get("OMNILSS_FORCE_X32", "").strip().lower() not in {"1", "true", "yes"}:
    _os.environ["JAX_ENABLE_X64"] = "true"
    _jax_mod = _sys.modules.get("jax")
    if _jax_mod is not None:
        _jax_mod.config.update("jax_enable_x64", True)
        del _jax_mod
