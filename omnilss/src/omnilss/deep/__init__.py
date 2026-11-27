"""Deep GAMLSS module."""

from __future__ import annotations

try:
    from .deep_gamlss import (
        ParameterNetwork,
        TabularResNetBlock,
        TabularResNet,
        DeepGAMLSS,
        fit_deep_gamlss,
        predict_deep_gamlss,
    )
    from .wide_deep import (
        WideDeepGAMLSS,
        WideDeepGAMLSSResult,
        fit_wide_deep_gamlss,
        predict_wide_deep_gamlss,
    )
except ImportError as exc:  # optional dependency gate
    _IMPORT_ERROR = exc

    def _missing(*args, **kwargs):
        raise ImportError(
            "Deep GAMLSS requires optional dependencies. "
            "Install with: pip install omnilss[deep]"
        ) from _IMPORT_ERROR

    ParameterNetwork = _missing  # type: ignore
    TabularResNetBlock = _missing  # type: ignore
    TabularResNet = _missing  # type: ignore
    DeepGAMLSS = _missing  # type: ignore
    WideDeepGAMLSS = _missing  # type: ignore
    WideDeepGAMLSSResult = _missing  # type: ignore
    fit_deep_gamlss = _missing  # type: ignore
    predict_deep_gamlss = _missing  # type: ignore
    fit_wide_deep_gamlss = _missing  # type: ignore
    predict_wide_deep_gamlss = _missing  # type: ignore

__all__ = [
    "ParameterNetwork",
    "TabularResNetBlock",
    "TabularResNet",
    "DeepGAMLSS",
    "WideDeepGAMLSS",
    "WideDeepGAMLSSResult",
    "fit_deep_gamlss",
    "predict_deep_gamlss",
    "fit_wide_deep_gamlss",
    "predict_wide_deep_gamlss",
]
