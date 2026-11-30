"""Lightweight protocol and global registry for custom user smoothers.

Allows users to define custom basis builders, penalty matrices, and out-of-sample
prediction evaluators without modifying core formula/admission internals.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .smoother_admission import ADMITTED_SMOOTHERS

_RESERVED_NAMES = frozenset(ADMITTED_SMOOTHERS) | frozenset(
    {
        "s",
        "offset",
        "te",
        "ti",
        "ga",
        "ba",
        "lo",
        "random",
        "ri",
        "pcat",
        "fp",
        "bfp",
        "cy",
        "pvc",
        "pbm",
        "pbz",
        "pbo",
        "pbc",
        "pbp",
        "scs",
        "fk",
        "tr",
        "nn",
        "gmrf",
        "factor",
    }
)


@dataclass(frozen=True)
class CustomSmootherSpec:
    """Protocol for registering custom additive smoother terms in OmniLSS."""

    name: str
    build_basis: Callable[
        [np.ndarray, Mapping[str, Any]], tuple[np.ndarray, dict[str, Any]]
    ]
    build_penalty: Callable[[int, Mapping[str, Any]], np.ndarray]
    predict_basis: Callable[[np.ndarray, Mapping[str, Any]], np.ndarray]
    default_order: int = 2
    default_method: str = "GCV"


_CUSTOM_SMOOTHERS: dict[str, CustomSmootherSpec] = {}


def register_smoother(
    spec_or_name: CustomSmootherSpec | str,
    build_basis: (
        Callable[[np.ndarray, Mapping[str, Any]], tuple[np.ndarray, dict[str, Any]]]
        | None
    ) = None,
    build_penalty: Callable[[int, Mapping[str, Any]], np.ndarray] | None = None,
    predict_basis: Callable[[np.ndarray, Mapping[str, Any]], np.ndarray] | None = None,
    *,
    default_order: int = 2,
    default_method: str = "GCV",
) -> CustomSmootherSpec:
    """Register a custom smoother term callable for use inside formulas."""
    if isinstance(spec_or_name, CustomSmootherSpec):
        spec = spec_or_name
    else:
        if build_basis is None or build_penalty is None or predict_basis is None:
            raise ValueError(
                "register_smoother(name, build_basis, build_penalty, predict_basis) "
                "requires all three callbacks unless passing a CustomSmootherSpec"
            )
        spec = CustomSmootherSpec(
            name=str(spec_or_name).strip(),
            build_basis=build_basis,
            build_penalty=build_penalty,
            predict_basis=predict_basis,
            default_order=int(default_order),
            default_method=str(default_method),
        )

    sname = spec.name.strip()
    if not sname or not sname.isidentifier():
        raise ValueError(
            f"Custom smoother name must be a valid identifier, got {spec.name!r}"
        )
    if sname in _RESERVED_NAMES:
        raise ValueError(
            f"Cannot override built-in or reserved smoother name {sname!r}"
        )
    _CUSTOM_SMOOTHERS[sname] = spec
    return spec


def unregister_smoother(name: str) -> None:
    """Remove a previously registered custom smoother by name."""
    _CUSTOM_SMOOTHERS.pop(str(name).strip(), None)


def is_custom_smoother_registered(name: str) -> bool:
    """Return True if ``name`` is a registered custom smoother."""
    return str(name).strip() in _CUSTOM_SMOOTHERS


def get_custom_smoother(name: str) -> CustomSmootherSpec | None:
    """Return ``CustomSmootherSpec`` if registered, else ``None``."""
    return _CUSTOM_SMOOTHERS.get(str(name).strip())


def list_custom_smoothers() -> list[str]:
    """Return sorted names of registered custom smoothers."""
    return sorted(_CUSTOM_SMOOTHERS.keys())


__all__ = [
    "CustomSmootherSpec",
    "get_custom_smoother",
    "is_custom_smoother_registered",
    "list_custom_smoothers",
    "register_smoother",
    "unregister_smoother",
]
