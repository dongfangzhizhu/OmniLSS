# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the standalone omnilss-r-compat GPL plugin surface."""

from __future__ import annotations

import pytest

import omnilss_r_compat
from omnilss_r_compat import (
    LICENSE_SPDX,
    R_COMPAT_LEGACY_SYMBOLS,
    list_r_compat_symbols,
    r_compat_manifest,
    resolve_r_compat_symbol,
)


def test_r_compat_manifest_and_license() -> None:
    assert LICENSE_SPDX == "GPL-3.0-or-later"
    manifest = r_compat_manifest()
    assert manifest["package"] == "omnilss-r-compat"
    assert manifest["license"] == "GPL-3.0-or-later"
    assert manifest["symbol_count"] == len(R_COMPAT_LEGACY_SYMBOLS)
    assert manifest["symbols"] == list_r_compat_symbols()


def test_r_compat_lazy_symbol_resolution() -> None:
    fit_dist = resolve_r_compat_symbol("fitDist")
    shasho = omnilss_r_compat.SHASHo
    assert callable(fit_dist)
    assert callable(shasho)

    with pytest.raises(KeyError, match="Unknown R compatibility symbol"):
        resolve_r_compat_symbol("NO_SUCH_LEGACY_SYMBOL")
