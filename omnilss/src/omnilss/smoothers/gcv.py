"""GCV (Generalized Cross-Validation) for smoothing parameter selection.

This module implements the GCV criterion for automatic selection of smoothing
parameters (λ) in penalized regression splines.

GCV is a computationally efficient approximation to leave-one-out cross-validation
that doesn't require refitting the model n times.

References
----------
Craven, P., & Wahba, G. (1978). Smoothing noisy data with spline functions.
    Numerische mathematik, 31(4), 377-403.
Wood, S. N. (2017). Generalized Additive Models: An Introduction with R (2nd ed.).
    Chapman and Hall/CRC.

R reference: `gamlss/R/pb.R::pb.control` (GCV-style λ selection for spline smoothers).
"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar


def trace_hat_matrix_efficient(X: np.ndarray, S: np.ndarray, lam: float) -> float:
    """高效计算 tr(H)，不构建完整 n×n 帽子矩阵。

    tr(H) = ||L⁻¹ X'||_F²，其中 L 是 Cholesky 因子。
    复杂度 O(np²) 而非 O(n²p)。
    """
    A = X.T @ X + lam * S
    try:
        L = np.linalg.cholesky(A)
        LInv_Xt = np.linalg.solve(L, X.T)
        return float(np.sum(LInv_Xt**2))
    except np.linalg.LinAlgError:
        H = X @ np.linalg.solve(A, X.T)
        return float(np.trace(H))


def compute_hat_matrix(X: np.ndarray, S: np.ndarray, lambda_: float) -> np.ndarray:
    """Compute the hat matrix H = X(X'X + λS)^(-1)X'.

    The hat matrix maps observed values to fitted values: ŷ = Hy

    Parameters
    ----------
    X : np.ndarray
        Design matrix of shape (n, p)
    S : np.ndarray
        Penalty matrix of shape (p, p)
    lambda_ : float
        Smoothing parameter

    Returns
    -------
    H : np.ndarray
        Hat matrix of shape (n, n)

    Notes
    -----
    For numerical stability, we use the Cholesky decomposition when possible.
    """
    n, p = X.shape

    # Compute X'X + λS
    XtX = X.T @ X
    penalized_XtX = XtX + lambda_ * S

    try:
        # Try Cholesky decomposition for numerical stability
        L = np.linalg.cholesky(penalized_XtX)
        # Solve (X'X + λS)^(-1)X' using forward and backward substitution
        XtX_inv_Xt = np.linalg.solve(L.T, np.linalg.solve(L, X.T))
    except np.linalg.LinAlgError:
        # Fall back to direct inversion if Cholesky fails
        warnings.warn("Cholesky decomposition failed, using direct inversion")
        XtX_inv_Xt = np.linalg.solve(penalized_XtX, X.T)

    # H = X(X'X + λS)^(-1)X'
    H = X @ XtX_inv_Xt

    return H


def compute_effective_df(H: np.ndarray) -> float:
    """Compute effective degrees of freedom: tr(H).

    Parameters
    ----------
    H : np.ndarray
        Hat matrix of shape (n, n)

    Returns
    -------
    edf : float
        Effective degrees of freedom

    Notes
    -----
    The effective degrees of freedom measures the model complexity.
    For ordinary least squares, edf = p (number of parameters).
    For penalized regression, edf < p due to shrinkage.
    """
    return np.trace(H)


def compute_gcv_score(
    y: np.ndarray,
    X: np.ndarray,
    S: np.ndarray,
    lambda_: float,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Compute the GCV score for a given smoothing parameter in O(np^2 + p^3).

    GCV(λ) = n * RSS_w(λ) / (n - tr(A(λ)^{-1} X'WX))²
    """
    from scipy.linalg import cho_factor, cho_solve

    X_np = np.asarray(X, dtype=np.float64)
    y_np = np.asarray(y, dtype=np.float64)
    S_np = np.asarray(S, dtype=np.float64)
    n, p = X_np.shape

    if lambda_ <= 0 or not np.isfinite(lambda_):
        return float(np.inf)

    if weights is None:
        w_np = np.ones(n, dtype=np.float64)
    else:
        w_np = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)

    sqrt_w = np.sqrt(w_np)
    Xw = X_np * sqrt_w[:, None]
    XtWX = Xw.T @ Xw
    Xty = X_np.T @ (w_np * y_np)
    S_sym = 0.5 * (S_np + S_np.T)
    A = 0.5 * ((XtWX + lambda_ * S_sym) + (XtWX + lambda_ * S_sym).T)

    try:
        c, lower = cho_factor(A, lower=True)
        beta = cho_solve((c, lower), Xty)
        edf = float(np.trace(cho_solve((c, lower), XtWX)))
    except Exception:
        from omnilss.smoothing_selection import _cholesky_with_jitter

        c = _cholesky_with_jitter(A)
        beta = cho_solve((c, True), Xty)
        edf = float(np.trace(cho_solve((c, True), XtWX)))

    residuals = y_np - X_np @ beta
    rss = float(np.sum(w_np * (residuals**2)))

    denominator = float(n) - edf
    if denominator <= 0 or not np.isfinite(denominator):
        return float(np.inf)

    return float(n * rss / (denominator**2))


def optimize_lambda_gcv(
    y: np.ndarray,
    X: np.ndarray,
    S: np.ndarray,
    lambda_range: Tuple[float, float] = (1e-6, 1e6),
    log_space: bool = True,
    weights: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Find the optimal smoothing parameter by minimizing GCV."""
    if log_space:
        from omnilss.smoothing_selection import _fast_gcv

        result = _fast_gcv(
            X=np.asarray(X, dtype=np.float64),
            y=np.asarray(y, dtype=np.float64),
            S=np.asarray(S, dtype=np.float64),
            weights=(
                np.asarray(weights, dtype=np.float64) if weights is not None else None
            ),
            lambda_min=float(lambda_range[0]),
            lambda_max=float(lambda_range[1]),
        )
        lambda_opt = float(result.lambda_opt)
        gcv_opt = compute_gcv_score(y, X, S, lambda_opt, weights=weights)
        if not np.isfinite(gcv_opt):
            gcv_opt = float(result.criterion_value)
    else:

        def objective(lambda_):
            return compute_gcv_score(y, X, S, lambda_, weights=weights)

        result = minimize_scalar(objective, bounds=lambda_range, method="bounded")
        lambda_opt = float(result.x)
        gcv_opt = float(result.fun)

    return float(lambda_opt), float(gcv_opt)


def gcv_multiple_smooths(
    y: np.ndarray,
    X_list: list[np.ndarray],
    S_list: list[np.ndarray],
    lambda_init: Optional[list[float]] = None,
    max_iter: int = 20,
    tol: float = 1e-4,
) -> list[float]:
    """用坐标下降 + GCV 优化多个平滑参数。

    每轮依次优化 λ_i，固定其余 λ_j（坐标下降）。
    修复原版：原版传入的是 S_full（全局惩罚矩阵），
    导致每轮坐标步优化的目标函数完全相同，坐标下降失效。
    """
    n_smooths = len(X_list)
    if lambda_init is None:
        lambdas = [1.0] * n_smooths
    else:
        lambdas = list(lambda_init)

    X_full = np.hstack(X_list)

    # 预计算各平滑项的列偏移
    col_offsets = []
    offset = 0
    for X in X_list:
        col_offsets.append(offset)
        offset += X.shape[1]
    total_cols = X_full.shape[1]

    def build_S_total(idx_vary: int, lam_i: float) -> np.ndarray:
        """构建完整块对角惩罚矩阵。第 idx_vary 块用 lam_i，其余用当前 lambdas。"""
        S_total = np.zeros((total_cols, total_cols))
        for j, S_j in enumerate(S_list):
            c = col_offsets[j]
            p = S_j.shape[0]
            lam_j = lam_i if j == idx_vary else lambdas[j]
            S_total[c : c + p, c : c + p] = lam_j * S_j
        return S_total

    def gcv_with_full_S(y, X, S_total):
        """用 λ=1 计算 GCV，因为 λ 已吸收进 S_total。
        用 lstsq + 自适应 ridge 提高数値稳定性。
        """
        n_obs = len(y)
        XtX = X.T @ X
        # 自适应尘脊正则化
        diag_scale = max(float(np.max(np.abs(np.diag(XtX)))), 1e-8)
        ridge = max(1e-8 * diag_scale, 1e-10)
        A = XtX + S_total + ridge * np.eye(XtX.shape[0])

        # 用 lstsq 高效计算 tr(H) 和拟合値（处理潜在奇异矩阵）
        LInv_Xt, _, _, _ = np.linalg.lstsq(A, X.T, rcond=None)
        edf = float(np.sum(X * LInv_Xt.T))  # tr(H) = sum(X * (A^-1 X')')
        Xy = X.T @ y
        beta_hat, _, _, _ = np.linalg.lstsq(A, Xy, rcond=None)
        y_hat = X @ beta_hat

        rss = float(np.sum((y - y_hat) ** 2))
        denom = n_obs - edf
        if denom <= 0:
            return np.inf
        return n_obs * rss / (denom**2)

    # 坐标下降主循环
    for iteration in range(max_iter):
        lambdas_old = lambdas.copy()

        for i in range(n_smooths):

            def score_i(log_lam_i, _i=i):
                lam_i = 10.0**log_lam_i
                S_total = build_S_total(_i, lam_i)
                return gcv_with_full_S(y, X_full, S_total)

            result = minimize_scalar(
                score_i, bounds=(-6.0, 6.0), method="bounded", options={"xatol": 1e-5}
            )
            lambdas[i] = 10.0**result.x

        # 检查收敛
        max_change = max(
            abs(lambdas[j] - lambdas_old[j]) / (lambdas_old[j] + 1e-8)
            for j in range(n_smooths)
        )
        if max_change < tol:
            break

    return lambdas
