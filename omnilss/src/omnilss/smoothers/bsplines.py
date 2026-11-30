"""B-splines basis functions for GAMLSS smoothers.

This module implements B-splines basis functions using the Cox-de Boor recursion formula.
B-splines are the foundation for P-splines and other smoothing methods.

R source: gamlss/R/pb.R, mgcv package
References:
- de Boor, C. (1978). A Practical Guide to Splines.
- Eilers, P. H. C., & Marx, B. D. (1996). Flexible smoothing with B-splines and penalties.

R reference: `gamlss/R/pb.R` (basis construction used by `pb`/`ps`); related behavior mirrors `splines::bs`.
"""

from __future__ import annotations

from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np


def _bspline_basis_numpy_core(
    x: np.ndarray,
    knots: np.ndarray,
    degree: int,
) -> np.ndarray:
    """Vectorized pure-NumPy Cox-de Boor B-spline basis (shape ``(n, m - degree - 1)``)."""
    m = knots.shape[0]
    n_basis = m - degree - 1
    if n_basis <= 0:
        raise ValueError(f"Not enough knots: need at least {degree + 2}, got {m}")
    eps = 1e-10

    left_cond = x[:, None] >= knots[:-1][None, :]
    right_cond = x[:, None] < knots[1:][None, :]
    at_right = np.abs(x - knots[-1]) < eps
    ends_at_right = np.abs(knots[1:] - knots[-1]) < eps
    B = np.where(
        (left_cond & right_cond) | (at_right[:, None] & ends_at_right[None, :]),
        1.0,
        0.0,
    )

    for p in range(1, degree + 1):
        m_curr = n_basis + degree - p
        d_left = knots[p : p + m_curr] - knots[:m_curr]
        d_right = knots[p + 1 : p + 1 + m_curr] - knots[1 : 1 + m_curr]
        safe_dl = np.where(d_left > eps, d_left, 1.0)
        safe_dr = np.where(d_right > eps, d_right, 1.0)
        w_left = np.where(
            d_left > eps, (x[:, None] - knots[:m_curr][None, :]) / safe_dl[None, :], 0.0
        )
        w_right = np.where(
            d_right > eps,
            (knots[p + 1 : p + 1 + m_curr][None, :] - x[:, None]) / safe_dr[None, :],
            0.0,
        )
        B = w_left * B[:, :-1] + w_right * B[:, 1:]

    return np.ascontiguousarray(B, dtype=np.float64)


def bspline_basis_numpy(
    x: np.ndarray,
    knots: np.ndarray,
    degree: int = 3,
    derivative: int = 0,
) -> np.ndarray:
    """Vectorized pure-NumPy B-spline basis evaluation without JAX dispatch overhead."""
    x_arr = np.atleast_1d(np.asarray(x, dtype=np.float64)).ravel()
    k_arr = np.atleast_1d(np.asarray(knots, dtype=np.float64)).ravel()
    if derivative > 1:
        raise NotImplementedError("Higher-order derivatives not yet implemented")
    if derivative == 0:
        return _bspline_basis_numpy_core(x_arr, k_arr, degree)
    if degree == 0:
        n_basis = k_arr.shape[0] - 1
        if n_basis <= 0:
            raise ValueError(f"Not enough knots: need at least 2, got {k_arr.shape[0]}")
        return np.zeros((x_arr.shape[0], n_basis), dtype=np.float64)

    B_low = _bspline_basis_numpy_core(x_arr, k_arr, degree - 1)
    n_basis = k_arr.shape[0] - degree - 1
    eps = 1e-10
    d_left = k_arr[degree : degree + n_basis] - k_arr[:n_basis]
    d_right = k_arr[degree + 1 : degree + 1 + n_basis] - k_arr[1 : 1 + n_basis]
    safe_dl = np.where(d_left > eps, d_left, 1.0)
    safe_dr = np.where(d_right > eps, d_right, 1.0)
    t_left = np.where(d_left > eps, degree / safe_dl, 0.0)[None, :] * B_low[:, :-1]
    t_right = np.where(d_right > eps, degree / safe_dr, 0.0)[None, :] * B_low[:, 1:]
    return np.ascontiguousarray(t_left - t_right, dtype=np.float64)


def bspline_basis(
    x: jnp.ndarray,
    knots: jnp.ndarray,
    degree: int = 3,
    derivative: int = 0,
) -> jnp.ndarray:
    """Compute B-spline basis functions using vectorized Cox-de Boor recursion."""
    if derivative > 1:
        raise NotImplementedError("Higher-order derivatives not yet implemented")
    if not isinstance(x, jax.core.Tracer) and not isinstance(knots, jax.core.Tracer):
        return jnp.asarray(
            bspline_basis_numpy(
                np.asarray(x), np.asarray(knots), degree=degree, derivative=derivative
            ),
            dtype=jnp.float64,
        )

    x = jnp.atleast_1d(jnp.asarray(x, dtype=jnp.float64))
    knots = jnp.atleast_1d(jnp.asarray(knots, dtype=jnp.float64))

    m = len(knots)
    n_basis = m - degree - 1

    if n_basis <= 0:
        raise ValueError(f"Not enough knots: need at least {degree + 2}, got {m}")

    if derivative == 0:
        return _bspline_basis_recursive(x, knots, degree, n_basis)
    return _bspline_derivative(x, knots, degree, derivative, n_basis)


def _bspline_basis_recursive(
    x: jnp.ndarray,
    knots: jnp.ndarray,
    degree: int,
    n_basis: int,
) -> jnp.ndarray:
    """Vectorized Cox-de Boor B-spline evaluation for traced JAX arrays."""
    eps = 1e-10
    left_cond = x[:, None] >= knots[:-1][None, :]
    right_cond = x[:, None] < knots[1:][None, :]
    at_right_boundary = jnp.abs(x - knots[-1]) < eps
    interval_ends_at_boundary = jnp.abs(knots[1:] - knots[-1]) < eps
    basis_prev = jnp.where(
        (left_cond & right_cond)
        | (at_right_boundary[:, None] & interval_ends_at_boundary[None, :]),
        1.0,
        0.0,
    )

    for p in range(1, degree + 1):
        m_curr = n_basis + degree - p
        d_left = knots[p : p + m_curr] - knots[:m_curr]
        d_right = knots[p + 1 : p + 1 + m_curr] - knots[1 : 1 + m_curr]
        safe_dl = jnp.where(d_left > eps, d_left, 1.0)
        safe_dr = jnp.where(d_right > eps, d_right, 1.0)
        w_left = jnp.where(
            d_left > eps, (x[:, None] - knots[:m_curr][None, :]) / safe_dl[None, :], 0.0
        )
        w_right = jnp.where(
            d_right > eps,
            (knots[p + 1 : p + 1 + m_curr][None, :] - x[:, None]) / safe_dr[None, :],
            0.0,
        )
        basis_prev = w_left * basis_prev[:, :-1] + w_right * basis_prev[:, 1:]

    return basis_prev


def _bspline_derivative(
    x: jnp.ndarray,
    knots: jnp.ndarray,
    degree: int,
    derivative: int,
    n_basis: int,
) -> jnp.ndarray:
    """Compute derivatives of B-spline basis functions."""
    if derivative == 0:
        return _bspline_basis_recursive(x, knots, degree, n_basis)
    if derivative > 1:
        raise NotImplementedError("Higher-order derivatives not yet implemented")
    if degree == 0:
        return jnp.zeros((len(x), n_basis), dtype=jnp.float64)

    basis_lower = _bspline_basis_recursive(x, knots, degree - 1, n_basis + 1)
    eps = 1e-10
    d_left = knots[degree : degree + n_basis] - knots[:n_basis]
    d_right = knots[degree + 1 : degree + 1 + n_basis] - knots[1 : 1 + n_basis]
    safe_dl = jnp.where(d_left > eps, d_left, 1.0)
    safe_dr = jnp.where(d_right > eps, d_right, 1.0)
    t_left = (
        jnp.where(d_left > eps, degree / safe_dl, 0.0)[None, :] * basis_lower[:, :-1]
    )
    t_right = (
        jnp.where(d_right > eps, degree / safe_dr, 0.0)[None, :] * basis_lower[:, 1:]
    )
    return t_left - t_right


def create_knots(
    x: np.ndarray,
    n_knots: Optional[int] = None,
    degree: int = 3,
    boundary: Optional[Tuple[float, float]] = None,
    inter: Optional[int] = None,
    spacing: str = "quantile",
) -> np.ndarray:
    """Create knot sequence for B-splines.

    Parameters
    ----------
    x : np.ndarray
        Data points
    n_knots : int, optional
        Number of interior knots. If None, uses default based on inter or sample size.
    degree : int, default=3
        Degree of the B-spline
    boundary : tuple, optional
        (lower, upper) boundary knots. If None, uses min and max of x.
    inter : int, optional
        Number of intervals (R gamlss::pb() style). If provided, overrides n_knots.
        R default is inter=20, which creates approximately inter + degree basis functions.
    spacing : {"quantile", "equidistant"}, default="quantile"
        Knot placement strategy:
        - "quantile": repeated boundary knots + quantile interior knots.
        - "equidistant": Eilers & Marx (1996) / R ``gamlss::pb()`` equidistant
          extended knots over ``[x_min - 0.01*span, x_max + 0.01*span]``.

    Returns
    -------
    knots : np.ndarray
        Full knot sequence including boundary knots
    """
    if spacing not in ("quantile", "equidistant"):
        raise ValueError(
            f"spacing must be 'quantile' or 'equidistant', got {spacing!r}"
        )

    if boundary is None:
        x_min, x_max = float(np.min(x)), float(np.max(x))
    else:
        x_min, x_max = float(boundary[0]), float(boundary[1])

    if spacing == "equidistant":
        if inter is not None:
            n_inter = int(inter)
        elif n_knots is not None:
            n_inter = int(n_knots) + 1
        else:
            n_inter = 20
        if n_inter < 1:
            raise ValueError(f"inter must be >= 1, got {n_inter}")
        span = x_max - x_min
        if not np.isfinite(span) or span <= 0.0:
            span = 1.0
        xmin = x_min - 0.01 * span
        xmax = x_max + 0.01 * span
        dx = (xmax - xmin) / float(n_inter)
        return xmin + np.arange(-degree, n_inter + degree + 1, dtype=np.float64) * dx

    # If inter is specified (R gamlss::pb() style), use it to determine n_knots
    if inter is not None:
        # R's inter parameter creates inter intervals
        # Number of interior knots = inter - 1 (knots at interval boundaries)
        n_knots = inter - 1
    elif n_knots is None:
        # Default: match R gamlss::pb() default of inter=20
        # This gives 19 interior knots, approximately 20 + degree basis functions
        n_knots = 19  # inter - 1 where inter=20 (R default)

    # Create interior knots at evenly spaced quantiles
    if n_knots > 0:
        quantiles = np.linspace(0, 1, n_knots + 2)[1:-1]
        interior_knots = np.quantile(x, quantiles)
    else:
        interior_knots = np.array([])

    # Create full knot sequence with boundary multiplicities
    knots = np.concatenate(
        [
            np.repeat(x_min, degree + 1),
            interior_knots,
            np.repeat(x_max, degree + 1),
        ]
    )

    return knots


def bspline_design_matrix(
    x: np.ndarray,
    n_knots: Optional[int] = None,
    degree: int = 3,
    boundary: Optional[Tuple[float, float]] = None,
    derivative: int = 0,
    inter: Optional[int] = None,
    spacing: str = "quantile",
) -> Tuple[jnp.ndarray, np.ndarray]:
    """Create B-spline design matrix for regression.

    Parameters
    ----------
    x : np.ndarray
        Predictor variable
    n_knots : int, optional
        Number of interior knots
    degree : int, default=3
        Degree of the B-spline
    boundary : tuple, optional
        (lower, upper) boundary knots
    derivative : int, default=0
        Order of derivative
    inter : int, optional
        Number of intervals (R gamlss::pb() style). If provided, overrides n_knots.
        R default is inter=20.
    spacing : {"quantile", "equidistant"}, default="quantile"
        Knot placement strategy passed to :func:`create_knots`.

    Returns
    -------
    design_matrix : jnp.ndarray
        B-spline design matrix, shape (n, n_basis)
    knots : np.ndarray
        Knot sequence used
    """
    knots = create_knots(
        x,
        n_knots=n_knots,
        degree=degree,
        boundary=boundary,
        inter=inter,
        spacing=spacing,
    )
    design_matrix = bspline_basis_numpy(
        np.asarray(x, dtype=np.float64), knots, degree=degree, derivative=derivative
    )

    return jnp.asarray(design_matrix, dtype=jnp.float64), knots
