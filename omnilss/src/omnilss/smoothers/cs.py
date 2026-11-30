"""Natural cubic smoothing splines (cs) smoother for GAMLSS.

Implements exact Reinsch (1967) / Demmler-Reinsch natural cubic smoothing splines
matching the penalized integrated squared second-derivative objective of R's
``smooth.spline()`` and ``gamlss::cs()``.

References
----------
- Reinsch, C. H. (1967). Smoothing by spline functions. Numerische Mathematik, 10(3), 177-183.
- Demmler, A., & Reinsch, C. (1975). Oscillation matrices with spline smoothing.
- Green, P. J., & Silverman, B. W. (1994). Nonparametric Regression and Generalized Linear Models.
- R reference: ``gamlss/R/cubicSplines-10-08-12.R::{cs, gamlss.cs}``, ``stats::smooth.spline()``.
"""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Literal, Optional

import numpy as np
from scipy import linalg as sp_linalg
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

_CS_SVD_CACHE: OrderedDict[tuple[bytes, bytes], tuple[np.ndarray, np.ndarray]] = (
    OrderedDict()
)
_CS_SVD_LOCK = threading.Lock()
_CS_SVD_CACHE_MAX = 16


def _get_reinsch_svd(u: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cached Demmler-Reinsch SVD factored by mean weight for fast RS iterations."""
    m = len(u)
    w_scale = max(float(np.mean(W)), 1e-12)
    W_norm = np.ascontiguousarray(W / w_scale, dtype=np.float64)
    u_contig = np.ascontiguousarray(u, dtype=np.float64)
    cache_key = (u_contig.tobytes(), W_norm.tobytes())

    with _CS_SVD_LOCK:
        hit = _CS_SVD_CACHE.get(cache_key)
        if hit is not None:
            _CS_SVD_CACHE.move_to_end(cache_key)
            U_c, d_base_c = hit
            return U_c, d_base_c / w_scale

    Q, R = _build_reinsch_qr(u_contig)
    L_R = sp_linalg.cholesky(R, lower=True)
    B = sp_linalg.solve_triangular(L_R, Q.T, lower=True).T
    inv_sqrt_w_norm = 1.0 / np.sqrt(W_norm)
    A_norm = inv_sqrt_w_norm[:, None] * B

    U, sing_vals, _ = np.linalg.svd(A_norm, full_matrices=True)
    d_base = np.zeros(m, dtype=np.float64)
    d_base[: m - 2] = np.square(sing_vals)
    U.setflags(write=False)
    d_base.setflags(write=False)

    with _CS_SVD_LOCK:
        _CS_SVD_CACHE[cache_key] = (U, d_base)
        _CS_SVD_CACHE.move_to_end(cache_key)
        while len(_CS_SVD_CACHE) > _CS_SVD_CACHE_MAX:
            _CS_SVD_CACHE.popitem(last=False)

    return U, d_base / w_scale


class _LinearSplineWrapper:
    """Callable fallback spline for degenerate inputs with <= 2 unique x points."""

    def __init__(self, intercept: float, slope: float = 0.0) -> None:
        self.intercept = float(intercept)
        self.slope = float(slope)

    def __call__(self, x_new: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_new, dtype=np.float64)
        return self.intercept + self.slope * arr


class _NaturalCubicSpline:
    """Natural cubic spline wrapper with exact linear extrapolation beyond knots."""

    def __init__(self, u: np.ndarray, f_hat: np.ndarray) -> None:
        self._inner = CubicSpline(u, f_hat, bc_type="natural", extrapolate=False)
        deriv = self._inner.derivative()
        self._u0 = float(u[0])
        self._u1 = float(u[-1])
        self._y0 = float(f_hat[0])
        self._y1 = float(f_hat[-1])
        self._slope0 = float(deriv(self._u0))
        self._slope1 = float(deriv(self._u1))

    def __call__(self, x_new: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_new, dtype=np.float64)
        clipped = np.clip(arr, self._u0, self._u1)
        out = np.asarray(self._inner(clipped), dtype=np.float64)
        left = arr < self._u0
        right = arr > self._u1
        if np.any(left):
            out = np.where(left, self._y0 + self._slope0 * (arr - self._u0), out)
        if np.any(right):
            out = np.where(right, self._y1 + self._slope1 * (arr - self._u1), out)
        return out


class CSResult:
    """Result from Reinsch natural cubic smoothing spline fitting.

    Attributes
    ----------
    fitted_values : np.ndarray
        Fitted values at input ``x``, shape ``(n,)``.
    edf : float
        Effective degrees of freedom ``tr(S(lambda))``.
    lambda_ : float
        Reinsch smoothing penalty parameter ``lambda >= 0``.
    spline : CubicSpline | _LinearSplineWrapper
        Fitted natural cubic spline callable for prediction/extrapolation.
    selection_method : str, optional
        Method used for smoothing parameter selection.
    criterion_value : float, optional
        Value of the optimization criterion (GCV, REML, or AIC).
    """

    def __init__(
        self,
        fitted_values: np.ndarray,
        edf: float,
        lambda_: float,
        spline: object,
        selection_method: Optional[str] = None,
        criterion_value: Optional[float] = None,
    ) -> None:
        self.fitted_values = np.asarray(fitted_values, dtype=np.float64)
        self.edf = float(edf)
        self.lambda_ = float(lambda_)
        self.spline = spline
        self.selection_method = selection_method
        self.criterion_value = criterion_value
        self.residuals: Optional[np.ndarray] = None
        self.rss: Optional[float] = None
        self.r_squared: Optional[float] = None

    def predict(self, x_new: np.ndarray) -> np.ndarray:
        """Predict at new x values using natural linear boundary extrapolation."""
        return np.asarray(
            self.spline(np.asarray(x_new, dtype=np.float64).ravel()), dtype=np.float64
        )


def _collapse_sorted_points(
    x_sorted: np.ndarray,
    y_sorted: np.ndarray,
    w_sorted: np.ndarray,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Collapse duplicate or near-duplicate sorted x values by weighted averaging."""
    n = len(x_sorted)
    group_ids = np.empty(n, dtype=np.int64)
    group_ids[0] = 0
    gid = 0
    last_x = x_sorted[0]
    for i in range(1, n):
        if x_sorted[i] - last_x > tol * max(1.0, abs(last_x)):
            gid += 1
            last_x = x_sorted[i]
        group_ids[i] = gid

    m = gid + 1
    W = np.bincount(group_ids, weights=w_sorted, minlength=m).astype(np.float64)
    u = (np.bincount(group_ids, weights=w_sorted * x_sorted, minlength=m) / W).astype(
        np.float64
    )
    y_bar = (
        np.bincount(group_ids, weights=w_sorted * y_sorted, minlength=m) / W
    ).astype(np.float64)
    rss_pure = float(np.sum(w_sorted * np.square(y_sorted - y_bar[group_ids])))
    return u, y_bar, W, group_ids, rss_pure


def _build_reinsch_qr(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build dense Reinsch incidence matrix Q (m x m-2) and tridiagonal R ((m-2) x (m-2))."""
    m = len(u)
    h = np.maximum(np.diff(u), 1e-12)
    inv_h = 1.0 / h

    Q = np.zeros((m, m - 2), dtype=np.float64)
    idx = np.arange(m - 2)
    Q[idx, idx] = inv_h[:-1]
    Q[idx + 1, idx] = -(inv_h[:-1] + inv_h[1:])
    Q[idx + 2, idx] = inv_h[1:]

    R = np.zeros((m - 2, m - 2), dtype=np.float64)
    diag_r = (h[:-1] + h[1:]) / 3.0
    np.fill_diagonal(R, diag_r)
    if m - 3 > 0:
        off_r = h[1:-1] / 6.0
        idx_off = np.arange(m - 3)
        R[idx_off, idx_off + 1] = off_r
        R[idx_off + 1, idx_off] = off_r
    return Q, R


def _solve_reinsch_banded(
    u: np.ndarray,
    y_bar: np.ndarray,
    W: np.ndarray,
    lam: float,
) -> tuple[np.ndarray, float]:
    """O(m) pentadiagonal Reinsch solve for large unique-x grids (m > 1000)."""
    m = len(u)
    k = m - 2
    h = np.maximum(np.diff(u), 1e-12)
    inv_h = 1.0 / h
    inv_w = 1.0 / W

    # Build sparse pentadiagonal system A_b = R + lam * Q^T W^{-1} Q directly.
    q0 = inv_h[:-1]
    q1 = -(inv_h[:-1] + inv_h[1:])
    q2 = inv_h[1:]
    rhs = q0 * y_bar[:-2] + q1 * y_bar[1:-1] + q2 * y_bar[2:]

    diag = (h[:-1] + h[1:]) / 3.0 + lam * (
        q0 * q0 * inv_w[:-2] + q1 * q1 * inv_w[1:-1] + q2 * q2 * inv_w[2:]
    )
    ab = np.zeros((3, k), dtype=np.float64)
    ab[2, :] = diag
    if k > 1:
        ab[1, 1:] = h[1:-1] / 6.0 + lam * (
            q1[:-1] * q0[1:] * inv_w[1:-2] + q2[:-1] * q1[1:] * inv_w[2:-1]
        )
    if k > 2:
        ab[0, 2:] = lam * (q2[:-2] * q0[2:] * inv_w[2:-2])

    cb = sp_linalg.cholesky_banded(ab, lower=False)
    gamma = sp_linalg.cho_solve_banded((cb, False), rhs)

    Qg = np.zeros(m, dtype=np.float64)
    Qg[:-2] += q0 * gamma
    Qg[1:-1] += q1 * gamma
    Qg[2:] += q2 * gamma
    f_hat = y_bar - lam * inv_w * Qg

    # Approximate edf using banded diagonal trace proxy of (W + lam K)^{-1} W
    # Solve for diagonal sensitivity via random Rademacher probes (deterministic seed) only if needed.
    # For fixed-df on large m, 32 Hutchinson probes on pentadiagonal system takes < 5ms.
    rng = np.random.default_rng(0)
    probes = rng.choice([-1.0, 1.0], size=(m, 32))
    inv_sqrt_w = np.sqrt(inv_w)
    sqrt_w = np.sqrt(W)
    Z = inv_sqrt_w[:, None] * probes
    q_rhs = q0[:, None] * Z[:-2] + q1[:, None] * Z[1:-1] + q2[:, None] * Z[2:]
    g_p = sp_linalg.cho_solve_banded((cb, False), q_rhs)
    Qg_p = np.zeros((m, 32), dtype=np.float64)
    Qg_p[:-2] += q0[:, None] * g_p
    Qg_p[1:-1] += q1[:, None] * g_p
    Qg_p[2:] += q2[:, None] * g_p
    S_p = sqrt_w[:, None] * (Z - lam * inv_w[:, None] * Qg_p)
    edf = float(np.clip(np.mean(np.sum(probes * S_p, axis=0)), 2.0, float(m)))
    return f_hat, edf


def fit_cubic_spline(
    x: np.ndarray,
    y: np.ndarray,
    weights: Optional[np.ndarray] = None,
    df: Optional[float] = None,
    spar: Optional[float] = None,
    method: Literal["GCV", "REML", "AIC", "auto"] = "GCV",
    lambda_: Optional[float] = None,
) -> CSResult:
    """Fit an exact Reinsch natural cubic smoothing spline.

    Minimizes the penalized weighted least squares criterion:
        sum_i w_i (y_i - f(x_i))^2 + lambda * integral (f''(t))^2 dt

    Parameters
    ----------
    x : np.ndarray
        Predictor variable, shape ``(n,)``.
    y : np.ndarray
        Response variable, shape ``(n,)``.
    weights : np.ndarray, optional
        Observation weights, shape ``(n,)``. Defaults to ones.
    df : float, optional
        Additional equivalent degrees of freedom above 2 (R ``gamlss::cs()``
        convention: target total trace is ``df + 2``).
    spar : float, optional
        Dimensionless smoothing factor controlling ``lambda``.
    method : {"GCV", "REML", "AIC", "auto"}, default="GCV"
        Smoothing parameter selection criterion used when ``lambda_``, ``spar``,
        and ``df`` are all ``None``.
    lambda_ : float, optional
        Explicit Reinsch penalty weight ``lambda >= 0``. Takes highest precedence
        (used when reconstructing a saved model state for prediction).

    Returns
    -------
    CSResult
        Fitted natural cubic smoothing spline result.
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(x_arr)

    if len(y_arr) != n:
        raise ValueError(f"x and y must have same length: {n} vs {len(y_arr)}")
    if n == 0:
        raise ValueError("x and y must be non-empty")

    if weights is None:
        w_arr = np.ones(n, dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64).ravel()
        if len(w_arr) != n:
            raise ValueError(f"weights must have length {n}, got {len(w_arr)}")
    w_arr = np.where(np.isfinite(w_arr), np.maximum(w_arr, 1e-12), 1e-12)

    order = np.argsort(x_arr, kind="mergesort")
    x_sorted = x_arr[order]
    y_sorted = y_arr[order]
    w_sorted = w_arr[order]

    u, y_bar, W, group_ids, rss_pure = _collapse_sorted_points(
        x_sorted, y_sorted, w_sorted
    )
    m = len(u)

    # Degenerate unique grid (<= 2 knots): natural cubic spline reduces to linear/constant
    if m <= 2:
        if m == 1:
            c0 = float(y_bar[0])
            c1 = 0.0
            edf_val = 1.0
        else:
            slope = float((y_bar[1] - y_bar[0]) / max(u[1] - u[0], 1e-12))
            c0 = float(y_bar[0] - slope * u[0])
            c1 = slope
            edf_val = 2.0
        spline_obj = _LinearSplineWrapper(c0, c1)
        fv = spline_obj(x_arr)
        res = CSResult(
            fitted_values=fv,
            edf=edf_val,
            lambda_=0.0 if lambda_ is None else float(max(lambda_, 0.0)),
            spline=spline_obj,
            selection_method="degenerate_linear",
            criterion_value=None,
        )
        residuals = y_arr - fv
        res.residuals = residuals
        res.rss = float(np.sum(w_arr * np.square(residuals)))
        ss_tot = float(
            np.sum(w_arr * np.square(y_arr - np.average(y_arr, weights=w_arr)))
        )
        res.r_squared = 1.0 - res.rss / ss_tot if ss_tot > 0 else 0.0
        return res

    criterion_value: Optional[float] = None
    if m <= 1000:
        inv_sqrt_w = 1.0 / np.sqrt(W)
        sqrt_w = np.sqrt(W)
        U, d = _get_reinsch_svd(u, W)
        z = U.T @ (sqrt_w * y_bar)

        d_pos = d[: m - 2]
        pos_mask = d_pos > 1e-18
        d_med = float(np.median(d_pos[pos_mask])) if np.any(pos_mask) else 1.0
        lam_scale = 1.0 / max(d_med, 1e-12)

        def _edf(lam: float) -> float:
            return float(np.sum(1.0 / (1.0 + lam * d)))

        def _criterion(log_lam: float, crit: str) -> float:
            lam = float(np.exp(np.clip(log_lam, -45.0, 45.0)))
            ld = lam * d
            shrink = ld / (1.0 + ld)
            edf_val = float(np.sum(1.0 / (1.0 + ld)))
            wrss = rss_pure + float(np.sum(np.square(shrink * z)))
            if crit == "GCV":
                denom = max(1.0 - edf_val / float(n), 1e-8)
                return float((wrss / float(n)) / (denom * denom))
            if crit == "AIC":
                return float(
                    np.log(max(wrss / float(n), 1e-300)) + 2.0 * edf_val / float(n)
                )
            # REML objective following Wood (2011) / Wahba marginal likelihood
            ld_pos = lam * d_pos
            log_det = float(np.sum(np.log1p(ld_pos))) - float(m - 2) * float(
                np.log(max(lam, 1e-300))
            )
            pen_rss = rss_pure + float(
                np.sum((ld_pos / (1.0 + ld_pos)) * np.square(z[: m - 2]))
            )
            dof_eff = max(float(n) - 2.0, 1.0)
            return 0.5 * (log_det + dof_eff * float(np.log(max(pen_rss, 1e-300))))

        if lambda_ is not None:
            lam_opt = max(float(lambda_), 0.0)
            selection_method = "fixed_lambda"
        elif spar is not None:
            # Map dimensionless spar onto log-lambda around median spectral scale;
            # larger spar yields heavier smoothing (larger lambda).
            lam_opt = float(lam_scale * (10.0 ** (6.0 * (float(spar) - 0.5))))
            selection_method = "fixed_spar"
        elif df is not None:
            # R gamlss::cs(df=...) targets df + 2 total degrees of freedom.
            target_df = float(np.clip(float(df) + 2.0, 2.0 + 1e-6, float(m) - 1e-6))
            log_lo = float(np.log(lam_scale)) - 35.0
            log_hi = float(np.log(lam_scale)) + 35.0
            while _edf(np.exp(log_lo)) < target_df and log_lo > -60.0:
                log_lo -= 10.0
            while _edf(np.exp(log_hi)) > target_df and log_hi < 60.0:
                log_hi += 10.0
            for _ in range(70):
                log_mid = 0.5 * (log_lo + log_hi)
                edf_mid = _edf(float(np.exp(log_mid)))
                if abs(edf_mid - target_df) < 1e-7:
                    break
                if edf_mid > target_df:
                    log_lo = log_mid
                else:
                    log_hi = log_mid
            lam_opt = float(np.exp(0.5 * (log_lo + log_hi)))
            selection_method = "fixed_df"
        else:
            crit = "GCV" if method == "auto" else str(method).upper()
            if crit not in {"GCV", "REML", "AIC"}:
                crit = "GCV"
            center = float(np.log(lam_scale))
            grid = np.linspace(center - 18.0, center + 18.0, 49)
            vals = np.array([_criterion(g, crit) for g in grid], dtype=np.float64)
            best_idx = int(np.argmin(vals))
            lo_b = float(grid[max(best_idx - 1, 0)])
            hi_b = float(grid[min(best_idx + 1, len(grid) - 1)])
            if hi_b <= lo_b:
                best_log = float(grid[best_idx])
                criterion_value = float(vals[best_idx])
            else:
                opt = minimize_scalar(
                    lambda ll: _criterion(float(ll), crit),
                    bounds=(lo_b, hi_b),
                    method="bounded",
                    options={"xatol": 1e-6},
                )
                best_log = float(opt.x)
                criterion_value = float(opt.fun)
            lam_opt = float(np.exp(best_log))
            selection_method = crit

        g_hat = z / (1.0 + lam_opt * d)
        f_hat = inv_sqrt_w * (U @ g_hat)
        edf = _edf(lam_opt)
    else:
        # Large unique grid (m > 1000): O(m) pentadiagonal Reinsch solver
        if lambda_ is not None:
            lam_opt = max(float(lambda_), 0.0)
            f_hat, edf = _solve_reinsch_banded(u, y_bar, W, lam_opt)
            selection_method = "fixed_lambda"
        elif spar is not None:
            h_mean = float(np.mean(np.diff(u)))
            lam_opt = float((h_mean**3) * (10.0 ** (6.0 * (float(spar) - 0.5))))
            f_hat, edf = _solve_reinsch_banded(u, y_bar, W, lam_opt)
            selection_method = "fixed_spar"
        elif df is not None:
            target_df = float(np.clip(float(df) + 2.0, 2.0 + 1e-3, float(m) - 1e-3))
            log_lo, log_hi = -30.0, 30.0
            for _ in range(32):
                log_mid = 0.5 * (log_lo + log_hi)
                _, edf_mid = _solve_reinsch_banded(u, y_bar, W, float(np.exp(log_mid)))
                if abs(edf_mid - target_df) < 1e-2:
                    break
                if edf_mid > target_df:
                    log_lo = log_mid
                else:
                    log_hi = log_mid
            lam_opt = float(np.exp(0.5 * (log_lo + log_hi)))
            f_hat, edf = _solve_reinsch_banded(u, y_bar, W, lam_opt)
            selection_method = "fixed_df"
        else:
            crit = "GCV" if method == "auto" else str(method).upper()
            h_mean = float(np.mean(np.diff(u)))
            grid = np.log(max(h_mean**3, 1e-12)) + np.linspace(-14.0, 14.0, 25)
            best_score = float("inf")
            lam_opt = float(np.exp(grid[len(grid) // 2]))
            f_hat = y_bar.copy()
            edf = float(m)
            for ll in grid:
                cand_lam = float(np.exp(ll))
                f_c, edf_c = _solve_reinsch_banded(u, y_bar, W, cand_lam)
                wrss_c = rss_pure + float(np.sum(W * np.square(y_bar - f_c)))
                if crit == "AIC":
                    score = float(
                        np.log(max(wrss_c / float(n), 1e-300)) + 2.0 * edf_c / float(n)
                    )
                else:
                    denom = max(1.0 - edf_c / float(n), 1e-8)
                    score = float((wrss_c / float(n)) / (denom * denom))
                if score < best_score:
                    best_score = score
                    lam_opt = cand_lam
                    f_hat = f_c
                    edf = edf_c
            criterion_value = best_score
            selection_method = crit

    spline = _NaturalCubicSpline(u, f_hat)

    # Map fitted values back to the original input ordering
    fv_sorted = f_hat[group_ids]
    fv = np.empty(n, dtype=np.float64)
    fv[order] = fv_sorted

    result = CSResult(
        fitted_values=fv,
        edf=edf,
        lambda_=lam_opt,
        spline=spline,
        selection_method=selection_method,
        criterion_value=criterion_value,
    )
    residuals = y_arr - fv
    result.residuals = residuals
    result.rss = float(np.sum(w_arr * np.square(residuals)))
    ss_tot = float(np.sum(w_arr * np.square(y_arr - np.average(y_arr, weights=w_arr))))
    result.r_squared = 1.0 - result.rss / ss_tot if ss_tot > 0 else 0.0
    return result
