"""Hessian stabilization utilities for iterative solvers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HessianStabilizationResult:
    matrix: np.ndarray
    lambda_value: float
    condition_number: float
    was_regularized: bool
    # False means the input matrix contained NaN/Inf. Callers must treat this
    # as a failed linear solve instead of trusting matrix: silently replacing
    # non-finite entries (the old nan_to_num behaviour) invented a different,
    # finite Hessian and hid numerical divergence.
    is_finite: bool = True


def stabilize_hessian(
    hessian: np.ndarray,
    base_lambda: float = 1e-8,
    max_lambda: float = 1e3,
    condition_threshold: float = 1e10,
) -> HessianStabilizationResult:
    """Apply Levenberg-style ``H + λI`` regularization.

    The returned matrix is finite and positive-definite enough for stable solves.
    """
    H = np.asarray(hessian, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError("hessian must be a square matrix")

    if not np.all(np.isfinite(H)):
        # Fail-closed: report the failure instead of masking it. The caller
        # propagates this into the RS termination report (non_finite_deviance /
        # step halving) where it can never be counted as convergence.
        return HessianStabilizationResult(
            matrix=H,
            lambda_value=0.0,
            condition_number=float("inf"),
            was_regularized=False,
            is_finite=False,
        )

    n = H.shape[0]
    identity = np.eye(n, dtype=np.float64)
    lambda_value = 0.0
    regularized = False

    if H.size == 0:
        cond = 1.0
    else:
        try:
            _ = np.linalg.cholesky(H)
            cond = float(np.linalg.cond(H))
            need_reg = (not np.isfinite(cond)) or cond > condition_threshold
        except np.linalg.LinAlgError:
            cond = float("inf")
            need_reg = True

        if need_reg:
            regularized = True
            lambda_value = base_lambda
            while lambda_value <= max_lambda:
                candidate = H + lambda_value * identity
                try:
                    _ = np.linalg.cholesky(candidate)
                    H = candidate
                    cond = float(np.linalg.cond(H))
                    break
                except np.linalg.LinAlgError:
                    lambda_value *= 10.0
            else:
                lambda_value = max_lambda
                H = H + lambda_value * identity
                cond = float(np.linalg.cond(H))

    return HessianStabilizationResult(
        matrix=H,
        lambda_value=float(lambda_value),
        condition_number=cond,
        was_regularized=regularized,
    )
