"""Shared model metric helpers for algorithm backends."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from ..smooth_fitting import compute_smooth_edf


def df_fit_with_smooth_edf(
    coefficients: Mapping[str, Any],
    estimable_parameters: Iterable[str],
    design_matrices: Mapping[str, Any],
    weights: Any,
    smooth_infos: Mapping[str, Any],
    iterative_weights: Mapping[str, Any] | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute fitted degrees of freedom with smooth EDF adjustments.

    Penalized smooth terms should contribute their effective degrees of freedom,
    not the full nominal number of basis coefficients.  When iterative Fisher
    weights are supplied, EDF is computed at ``prior_weights * iterative_weights``.
    """

    df_fit = 0.0
    smooth_edf: dict[str, float] = {}
    w = np.asarray(weights, dtype=np.float64)
    iter_map = iterative_weights or {}

    for parameter in estimable_parameters:
        coef_count = float(len(np.asarray(coefficients.get(parameter, [0]))))
        smooth_info = smooth_infos.get(parameter)
        smooth_fits = (
            getattr(smooth_info, "smooth_fits", None)
            if smooth_info is not None
            else None
        )
        if smooth_fits:
            smooth_columns = float(
                sum(
                    end - start
                    for start, end in (smooth.basis_columns for smooth in smooth_fits)
                )
            )
            w_eff = w
            iter_w = iter_map.get(parameter)
            if iter_w is not None:
                iter_arr = np.asarray(iter_w, dtype=np.float64)
                if iter_arr.shape == w.shape and np.all(np.isfinite(iter_arr)):
                    w_eff = w * np.maximum(iter_arr, 0.0)
            parameter_edf = float(
                compute_smooth_edf(
                    np.asarray(design_matrices[parameter], dtype=np.float64),
                    w_eff,
                    smooth_fits,
                )
            )
            df_fit += (coef_count - smooth_columns) + parameter_edf
            smooth_edf[parameter] = parameter_edf
        else:
            df_fit += coef_count
            smooth_edf[parameter] = 0.0

    return float(df_fit), smooth_edf
