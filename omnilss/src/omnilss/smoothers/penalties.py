"""Penalty matrices for penalized regression splines.

R source: gamlss/R/pb.R
References:
- Eilers & Marx (1996). Flexible smoothing with B-splines and penalties.

R reference: `gamlss/R/pb.R::{pb, pb.control}` (difference-penalty and edf calculations).
"""

from __future__ import annotations

from typing import Optional

import jax.numpy as jnp
import numpy as np
from scipy import linalg as sp_linalg

# ---------------------------------------------------------------------------
# Core penalty construction (pure numpy, device-agnostic)
# ---------------------------------------------------------------------------


def difference_penalty(n_basis: int, order: int = 2) -> np.ndarray:
    """Difference penalty matrix D of shape (n_basis-order, n_basis).

    R equivalent: diff(diag(r), diff=order)
    """
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}")
    D = np.eye(n_basis)
    for _ in range(order):
        D = np.diff(D, axis=0)
    return D


def penalty_matrix(n_basis: int, order: int = 2) -> np.ndarray:
    """Full penalty matrix P = D^T D of shape (n_basis, n_basis)."""
    D = difference_penalty(n_basis, order)
    return D.T @ D


# ---------------------------------------------------------------------------
# Effective df and lambda search — all numpy/scipy, no JAX device ops
# ---------------------------------------------------------------------------


def _edf_numpy(
    X: np.ndarray,
    P: np.ndarray,
    lambda_: float,
    w: Optional[np.ndarray] = None,
) -> float:
    """Compute edf = tr(H) using numpy/scipy Cholesky.

    H = X (X^T W X + lambda P)^{-1} X^T W
    """
    if w is None:
        Xw = X
    else:
        Xw = X * w[:, None]
    A = Xw.T @ X + lambda_ * P
    A_sym = 0.5 * (A + A.T)
    try:
        c, low = sp_linalg.cho_factor(A_sym, lower=True, check_finite=False)
        Ainv_P = sp_linalg.cho_solve((c, low), P, check_finite=False)
        edf = X.shape[1] - lambda_ * np.trace(Ainv_P)
    except sp_linalg.LinAlgError:
        try:
            Ainv_P = sp_linalg.solve(A_sym, P, assume_a="pos", check_finite=False)
            edf = X.shape[1] - lambda_ * np.trace(Ainv_P)
        except sp_linalg.LinAlgError:
            edf = float("nan")
    return float(edf)


def effective_df(
    X: np.ndarray | jnp.ndarray,
    penalty: np.ndarray | jnp.ndarray,
    lambda_: float,
    weights: Optional[np.ndarray | jnp.ndarray] = None,
) -> float:
    """Effective degrees of freedom for penalized regression."""
    X_np = np.asarray(X, dtype=np.float64)
    P_np = np.asarray(penalty, dtype=np.float64)
    w_np = None if weights is None else np.asarray(weights, dtype=np.float64)
    return _edf_numpy(X_np, P_np, float(lambda_), w_np)


def find_lambda_for_df(
    X: np.ndarray | jnp.ndarray,
    penalty: np.ndarray | jnp.ndarray,
    target_df: float,
    weights: Optional[np.ndarray | jnp.ndarray] = None,
    lambda_min: float = 1e-10,
    lambda_max: float = 1e10,
    tol: float = 1e-4,
    max_iter: int = 60,
) -> float:
    """Exact log-space bisection search for lambda achieving ``target_df``.

    Uses spectral diagonalization ``tr((I + lambda * M)^{-1})`` when ``X^T W X``
    is full-rank (O(1) matrix solve instead of 60 per-step Cholesky factorizations),
    with fast Cholesky fallback for rank-deficient designs.
    """
    X_np = np.asarray(X, dtype=np.float64)
    P_np = np.asarray(penalty, dtype=np.float64)
    w_np = None if weights is None else np.asarray(weights, dtype=np.float64)
    P_sym = 0.5 * (P_np + P_np.T)

    Xw = X_np if w_np is None else (X_np * w_np[:, None])
    G = 0.5 * ((Xw.T @ X_np) + (Xw.T @ X_np).T)
    evals_g, evecs_g = np.linalg.eigh(G)
    max_eig = float(np.max(evals_g)) if evals_g.size else 0.0
    keep = evals_g > max(max_eig, 1e-12) * 1e-12

    log_lo = float(np.log(max(lambda_min, 1e-30)))
    log_hi = float(np.log(max(lambda_max, 1e-30)))

    if evals_g.size > 0 and bool(np.all(keep)):
        T = evecs_g[:, keep] / np.sqrt(evals_g[keep])[None, :]
        M = T.T @ P_sym @ T
        gamma = np.maximum(np.linalg.eigvalsh(0.5 * (M + M.T)), 0.0)

        def _edf_at(lam: float) -> float:
            return float(np.sum(1.0 / (1.0 + lam * gamma)))

    else:

        def _edf_at(lam: float) -> float:
            return _edf_numpy(X_np, P_sym, lam, w_np)

    edf_lo = _edf_at(lambda_max)
    edf_hi = _edf_at(lambda_min)

    if target_df < edf_lo - 1e-9 or target_df > edf_hi + 1e-9:
        raise ValueError(
            f"target_df={target_df:.4f} is outside achievable range "
            f"[{edf_lo:.4f}, {edf_hi:.4f}]"
        )
    if target_df <= edf_lo:
        return float(lambda_max)
    if target_df >= edf_hi:
        return float(lambda_min)

    for _ in range(max_iter):
        log_mid = 0.5 * (log_lo + log_hi)
        lam_mid = float(np.exp(log_mid))
        edf_mid = _edf_at(lam_mid)
        if abs(edf_mid - target_df) < tol or (log_hi - log_lo) < 1e-12:
            return lam_mid
        if edf_mid > target_df:
            log_lo = log_mid
        else:
            log_hi = log_mid
    return float(np.exp(0.5 * (log_lo + log_hi)))
