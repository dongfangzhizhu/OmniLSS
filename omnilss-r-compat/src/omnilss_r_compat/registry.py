# SPDX-License-Identifier: GPL-3.0-or-later
"""Registry of R gamlss legacy compatibility symbols re-exported from ``omnilss``.

Note on the split: ``omnilss-r-compat`` is a *thin re-export shim* over
``omnilss`` (see ``dependencies`` in its ``pyproject.toml``), not a physical
relocation of GPL-derived code.  The legacy implementations still live in
``omnilss``, which is itself distributed under GPL-3.0-or-later, so installing
``omnilss`` alone does **not** avoid GPL obligations yet.
"""

from __future__ import annotations

import importlib
from typing import Any

LICENSE_SPDX = "GPL-3.0-or-later"

R_COMPAT_LEGACY_SYMBOLS: dict[str, tuple[str, str]] = {
    "HistDist": ("omnilss.histDist", "histDist"),
    "gamlssVGD": ("omnilss.gamlssVGD", "gamlssVGD"),
    "quantSheets": ("omnilss.quantSheets", "quantSheets"),
    "centilesPLOT": ("omnilss.centilesPLOT", "centilesPLOT"),
    "worm_plot": ("omnilss.worm_plot", "wp"),
    "stepGAIC": ("omnilss.stepwise_all", "stepGAIC"),
    "chooseDist": ("omnilss.chooseDistParallel", "chooseDist"),
    "fitDist": ("omnilss.fitDist", "fitDist"),
    "SHASHo": ("omnilss.distributions_o_alias_compat", "SHASHo"),
    "BCPEo": ("omnilss.distributions_o_alias_compat", "BCPEo"),
    "BCTo": ("omnilss.distributions_o_alias_compat", "BCTo"),
    "BCCGo": ("omnilss.distributions_o_alias_compat", "BCCGo"),
    "ZABB": ("omnilss.distributions_zero_alias_compat", "ZABB"),
    "ZIBB": ("omnilss.distributions_zero_alias_compat", "ZIBB"),
    "SICHEL": ("omnilss.distributions_b6", "SICHEL"),
    "DEL": ("omnilss.distributions_b6", "DEL"),
    "PIG": ("omnilss.distributions_b6", "PIG"),
    "GIG": ("omnilss.distributions_b1", "GIG"),
}


def list_r_compat_symbols() -> list[str]:
    """Return sorted list of legacy R-compatible symbol names."""
    return sorted(R_COMPAT_LEGACY_SYMBOLS)


def resolve_r_compat_symbol(name: str) -> Any:
    """Lazily resolve a legacy R-compatible symbol from ``omnilss``."""
    target = R_COMPAT_LEGACY_SYMBOLS.get(name)
    if target is None:
        raise KeyError(f"Unknown R compatibility symbol: {name!r}")
    module_name, attr_name = target
    mod = importlib.import_module(module_name)
    return getattr(mod, attr_name)


def r_compat_manifest() -> dict[str, Any]:
    """Return license and surface metadata for the optional R-compat plugin."""
    return {
        "package": "omnilss-r-compat",
        "license": LICENSE_SPDX,
        "symbol_count": len(R_COMPAT_LEGACY_SYMBOLS),
        "symbols": list_r_compat_symbols(),
    }


__all__ = [
    "LICENSE_SPDX",
    "R_COMPAT_LEGACY_SYMBOLS",
    "list_r_compat_symbols",
    "r_compat_manifest",
    "resolve_r_compat_symbol",
]
