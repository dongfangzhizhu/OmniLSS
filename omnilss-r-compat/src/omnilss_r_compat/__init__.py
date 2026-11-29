# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone GPL-3.0-or-later plugin exposing legacy R gamlss compatibility symbols."""

from __future__ import annotations

from typing import Any

from .registry import (
    LICENSE_SPDX,
    R_COMPAT_LEGACY_SYMBOLS,
    list_r_compat_symbols,
    r_compat_manifest,
    resolve_r_compat_symbol,
)

__all__ = [
    "LICENSE_SPDX",
    "R_COMPAT_LEGACY_SYMBOLS",
    "list_r_compat_symbols",
    "r_compat_manifest",
    "resolve_r_compat_symbol",
]


def __getattr__(name: str) -> Any:
    if name in R_COMPAT_LEGACY_SYMBOLS:
        return resolve_r_compat_symbol(name)
    raise AttributeError(f"module 'omnilss_r_compat' has no attribute {name!r}")
