"""GAMLSS fitting with smooth terms support.

This module extends the GAMLSS fitting framework to support smooth terms
using P-splines and other smoothers, leveraging JAX for efficient computation.

R source: gamlss/R/gamlss-5.R, gamlss/R/add.r
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import jax.numpy as jnp
import numpy as np

from .formula_parser import build_design_matrix, parse_formula
from .smoother_admission import (
    ADMITTED_SMOOTHERS,  # noqa: F401 - re-exported for tests/back-compat
    RELEASE1_CAPABILITIES,  # noqa: F401 - re-exported for tests/back-compat
    UnsupportedSmootherError,  # noqa: F401 - re-exported for tests/back-compat
    check_smoother_admission,
)
from .smoothers.pb import fit_pspline
from .smoothers.penalties import _edf_numpy


@dataclass
class SmoothFitInfo:
    """Information about a fitted smooth term.

    Attributes
    ----------
    term_index : int
        Index of the smooth term in the formula
    variable : str
        Variable name
    smoother : str
        Smoother type (pb, ps, cs, etc.)
    lambda_ : float
        Smoothing parameter
    edf : float
        Effective degrees of freedom
    penalty : jnp.ndarray
        Penalty matrix D^T D
    basis_columns : tuple[int, int]
        (start, end) column indices in design matrix
    basis_smoother : str, optional
        Concrete basis smoother used for prediction when the formula alias is s().
    selection_method : str, optional
        Method used for lambda selection (e.g., "GCV", "REML", "AIC")
    criterion_value : float, optional
        Value of the optimization criterion
    """

    term_index: int
    variable: str
    smoother: str
    lambda_: float
    edf: float
    penalty: jnp.ndarray
    basis_columns: tuple[int, int]
    basis_smoother: Optional[str] = None
    selection_method: Optional[str] = None
    criterion_value: Optional[float] = None
    knots: Optional[np.ndarray] = None
    degree: Optional[int] = None
    order: Optional[int] = None
    # Phase 3.1 (design.md Property 8): how lambda was determined.
    # "user_fixed" (explicit lambda), "df_target" (from df), or
    # "method_selected" (chosen by selection_method).  The saved Smooth Model
    # State must retain this origin after any lambda/EDF update.
    lambda_origin: Optional[str] = None
    # Phase 3.5 (design.md Property 10): reconstruction state for cs().
    # cs() stores fitted values as a single design column; prediction on
    # newdata rebuilds the scipy UnivariateSpline from this saved state
    # (x, y, w, s) instead of any implicit column alignment.
    cs_state: Optional[dict[str, object]] = None
    target_df: Optional[float] = None
    re_levels: Optional[tuple[str, ...]] = None


@dataclass
class SmoothDesignInfo:
    """Design matrix with smooth term information.

    Attributes
    ----------
    X : np.ndarray
        Full design matrix (linear + smooth basis)
    smooth_fits : list[SmoothFitInfo]
        Information about fitted smooth terms
    linear_columns : int
        Number of linear columns (including intercept)
    has_intercept : bool
        Whether design matrix includes intercept
    """

    X: np.ndarray
    smooth_fits: list[SmoothFitInfo]
    linear_columns: int
    has_intercept: bool


def build_smooth_design(
    formula: str,
    data: Mapping[str, Any],
    weights: Optional[np.ndarray] = None,
) -> SmoothDesignInfo:
    """Build design matrix with smooth terms.

    This function parses the formula, builds the design matrix including
    smooth basis functions, and fits the smooth terms to get initial
    smoothing parameters.

    Parameters
    ----------
    formula : str
        Formula string with possible smooth terms
    data : dict
        Data dictionary
    weights : np.ndarray, optional
        Observation weights

    Returns
    -------
    info : SmoothDesignInfo
        Design matrix and smooth term information

    Examples
    --------
    >>> data = {'y': y, 'x1': x1, 'x2': x2}
    >>> info = build_smooth_design("y ~ x1 + pb(x2, df=5)", data)
    >>> info.X.shape
    (100, 20)  # intercept + x1 + 18 basis functions
    """
    # Parse formula
    parsed = parse_formula(formula)

    # Phase 3.7: tensor-product smoothers (te/ti) are not Release-1 admitted;
    # reject them fail-closed instead of silently dropping the term.
    for tensor_term in getattr(parsed, "tensor_terms", ()) or ():
        check_smoother_admission(getattr(tensor_term, "smoother", "te"))

    # Build design matrix
    X, smooth_info = build_design_matrix(parsed, data, fit_smooths=True)

    # Get response
    y = np.asarray(data[parsed.response])
    n = len(y)

    if weights is None:
        weights = np.ones(n)

    # Count linear columns from actual built matrix (accounts for multi-column
    # factor encodings and interactions rather than assuming 1 col per linear term).
    total_smooth_cols = sum(
        smooth_info[f"smooth_{i}"]["basis"].shape[1]
        for i in range(len(parsed.smooth_terms))
        if f"smooth_{i}" in smooth_info
    ) + sum(
        smooth_info[f"tensor_{i}"]["basis"].shape[1]
        for i in range(len(parsed.tensor_terms))
        if f"tensor_{i}" in smooth_info
    )
    linear_columns = int(X.shape[1] - total_smooth_cols)

    # Fit smooth terms to get initial smoothing parameters
    smooth_fits = []
    current_col = linear_columns

    for i, smooth_term in enumerate(parsed.smooth_terms):
        smooth_key = f"smooth_{i}"
        if smooth_key not in smooth_info:
            continue

        info = smooth_info[smooth_key]
        x_smooth = np.asarray(data[smooth_term.variable])

        # Get number of basis columns for this smooth term
        n_basis = info["basis"].shape[1]

        # Fit smooth term to get initial lambda
        smoother_type = smooth_term.smoother

        # For s() function, determine actual smoother to use
        if smoother_type == "s":
            # Check if smoother was specified in kwargs (as bs= or smoother=)
            if hasattr(smooth_term, "kwargs") and "smoother" in smooth_term.kwargs:
                smoother_type = smooth_term.kwargs["smoother"]
            elif hasattr(smooth_term, "kwargs") and "bs" in smooth_term.kwargs:
                smoother_type = smooth_term.kwargs["bs"]
            else:
                smoother_type = "pb"  # Default to pb

        # Phase 3.7: Release 1 admission gate — pb/ps/cs only; every other
        # smoother (lo/random/re/ri/pcat/fp/bfp/cy/pvc/pbm/pbz/pbo/pbc/pbp/scs)
        # is rejected fail-closed until its full capability chain is validated.
        check_smoother_admission(smoother_type)

        # Determine the method to use
        # If smooth_term has a method attribute (from s() function), use it
        if hasattr(smooth_term, "method"):
            fit_method = smooth_term.method
        else:
            fit_method = "ML"  # Default for legacy terms

        if smoother_type == "pb":
            # P-splines (pb). R gamlss::pb(df=k) adds 2 for the linear basis (df + 2),
            # whereas mgcv-style s(x, df=k) preserves the explicit k target.
            if smooth_term.df is not None:
                pb_target_df = (
                    float(smooth_term.df) + 2.0
                    if smooth_term.smoother == "pb"
                    else float(smooth_term.df)
                )
                result = fit_pspline(
                    x_smooth,
                    y,
                    weights=weights,
                    df=pb_target_df,
                    degree=info.get("degree", 3),
                )
            elif smooth_term.lambda_ is not None:
                result = fit_pspline(
                    x_smooth,
                    y,
                    weights=weights,
                    lambda_=smooth_term.lambda_,
                    degree=info.get("degree", 3),
                )
            else:
                # Use the method from smooth_term (auto, GCV, REML, AIC, etc.)
                result = fit_pspline(
                    x_smooth,
                    y,
                    weights=weights,
                    method=fit_method,
                    degree=info.get("degree", 3),
                )
        elif smoother_type == "ps":
            # P-splines smooth (ps): bare ps(x) follows R gamlss::ps() default df=3
            # (internal target_df = df + 2 = 5); s(x, bs='ps', ...) or explicit method=... uses method selection.
            from omnilss.smoothers.ps import fit_pspline_smooth

            ps_explicit_method = bool(
                smooth_term.smoother == "s"
                or ("method" in (getattr(smooth_term, "kwargs", None) or {}))
            )
            if smooth_term.df is not None:
                ps_lambda_origin = "df_target"
                ps_target_df: Optional[float] = float(smooth_term.df) + 2.0
                result = fit_pspline_smooth(
                    x_smooth,
                    y,
                    weights=weights,
                    df=smooth_term.df,
                    ps_intervals=info.get("ps_intervals", 20),
                    degree=info.get("degree", 3),
                )
            elif smooth_term.lambda_ is not None:
                ps_lambda_origin = "user_fixed"
                ps_target_df = None
                result = fit_pspline_smooth(
                    x_smooth,
                    y,
                    weights=weights,
                    lambda_=smooth_term.lambda_,
                    ps_intervals=info.get("ps_intervals", 20),
                    degree=info.get("degree", 3),
                )
            elif not ps_explicit_method:
                ps_lambda_origin = "df_target"
                ps_target_df = 5.0
                result = fit_pspline_smooth(
                    x_smooth,
                    y,
                    weights=weights,
                    df=3.0,
                    ps_intervals=info.get("ps_intervals", 20),
                    degree=info.get("degree", 3),
                )
            else:
                ps_lambda_origin = "method_selected"
                ps_target_df = None
                result = fit_pspline_smooth(
                    x_smooth,
                    y,
                    weights=weights,
                    method=fit_method,
                    ps_intervals=info.get("ps_intervals", 20),
                    degree=info.get("degree", 3),
                )
        elif smoother_type == "cs":
            # Cubic smoothing spline
            from omnilss.smoothers.cs import fit_cubic_spline

            # Determine method for cs
            cs_method = (
                fit_method if fit_method in ["GCV", "REML", "AIC", "auto"] else "GCV"
            )

            # R's cs() default is df=3, which becomes df=5 after adding 2 internally
            # If no df is specified, use R's default
            cs_df = float(smooth_term.df) if smooth_term.df is not None else 3.0

            cs_result = fit_cubic_spline(
                x_smooth,
                y,
                weights=weights,
                df=cs_df,
                method=cs_method,
            )

            # For cs(), we use the fitted values directly as the "basis"
            # This is different from pb/ps which use B-spline basis functions
            cs_fitted = cs_result.fitted_values.reshape(-1, 1)

            # Replace the placeholder basis with actual fitted values
            X = np.hstack([X, cs_fitted])
            fitted_col_idx = int(X.shape[1] - 1)

            # Create a dummy penalty matrix (cs uses internal smoothing)
            from omnilss.smoothers.penalties import penalty_matrix

            dummy_P = penalty_matrix(1, order=2)

            smooth_fits.append(
                SmoothFitInfo(
                    term_index=i,
                    variable=smooth_term.variable,
                    smoother=smooth_term.smoother,
                    lambda_=cs_result.lambda_,
                    edf=cs_result.edf,
                    penalty=dummy_P,
                    basis_columns=(current_col, current_col + 1),
                    selection_method=cs_result.selection_method,
                    criterion_value=cs_result.criterion_value,
                    lambda_origin="df_target",
                    target_df=float(cs_df) + 2.0,
                    cs_state={
                        "x": np.asarray(x_smooth, dtype=np.float64).tolist(),
                        "y": np.asarray(y, dtype=np.float64).tolist(),
                        "w": (
                            np.asarray(weights, dtype=np.float64).tolist()
                            if weights is not None
                            else None
                        ),
                        "s": float(cs_result.lambda_),
                        "degree": 3,
                        "solver": "reinsch",
                        "df": float(cs_df),
                        "placeholder_col": int(current_col),
                        "fitted_col": fitted_col_idx,
                    },
                )
            )
            current_col += 1
            continue
        elif smoother_type == "re":
            # Random-intercept ridge smoother: re(group) / s(group, bs="re")
            # Note: build_design_matrix() has already appended the one-hot Z
            # columns from info["basis"] into X.
            from .smoothers.penalties import find_lambda_for_df
            from .smoothing_selection import _fast_reml

            Z = np.asarray(info["basis"], dtype=np.float64)
            n_groups = int(Z.shape[1])
            levels = tuple(str(v) for v in (info.get("levels") or ()))
            if len(levels) != n_groups:
                group_vals = np.asarray(data[smooth_term.variable]).astype(str)
                levels = tuple(str(v) for v in np.unique(group_vals))
            P_re = np.eye(n_groups, dtype=np.float64)

            target_df_re: Optional[float] = None
            criterion_re: Optional[float] = None
            if smooth_term.lambda_ is not None:
                lambda_re = max(float(smooth_term.lambda_), 1e-8)
                lambda_origin_re = "user_fixed"
                sel_method_re = "fixed_lambda"
            elif smooth_term.df is not None:
                target_df_re = float(
                    np.clip(
                        float(smooth_term.df), 0.5, max(float(n_groups) - 1e-3, 0.5)
                    )
                )
                lambda_re = float(
                    find_lambda_for_df(
                        jnp.asarray(Z, dtype=jnp.float64),
                        jnp.asarray(P_re, dtype=jnp.float64),
                        target_df_re,
                        jnp.asarray(weights, dtype=jnp.float64),
                    )
                )
                lambda_origin_re = "df_target"
                sel_method_re = "fixed_df"
            else:
                lambda_origin_re = "method_selected"
                sel_method_re = (
                    fit_method
                    if fit_method in {"REML", "ML", "GCV", "GAIC"}
                    else "REML"
                )
                try:
                    reml_res = _fast_reml(Z, y, P_re, weights)
                    lambda_re = float(np.clip(reml_res.lambda_opt, 1e-6, 1e6))
                    criterion_re = float(reml_res.criterion_value)
                except Exception:
                    lambda_re = 1.0

            edf_re = _edf_numpy(Z, P_re, lambda_re, weights)
            X_re_end = current_col + n_groups

            smooth_fits.append(
                SmoothFitInfo(
                    term_index=i,
                    variable=smooth_term.variable,
                    smoother=smooth_term.smoother,
                    lambda_=lambda_re,
                    edf=edf_re,
                    penalty=jnp.asarray(P_re, dtype=jnp.float64),
                    basis_columns=(current_col, X_re_end),
                    basis_smoother="re",
                    selection_method=sel_method_re,
                    criterion_value=criterion_re,
                    order=0,
                    lambda_origin=lambda_origin_re,
                    target_df=target_df_re,
                    re_levels=levels,
                )
            )
            current_col = X_re_end
            continue

        else:
            from .custom_smoother import get_custom_smoother

            custom_spec = get_custom_smoother(smoother_type)
            if custom_spec is None:
                # 未知的平滑器类型
                raise NotImplementedError(f"Smoother '{smoother_type}' not implemented")

            from .smoothers.penalties import find_lambda_for_df
            from .smoothing_selection import _fast_gcv, _fast_reml

            Z = np.asarray(info["basis"], dtype=np.float64)
            n_cols_c = int(Z.shape[1])
            custom_state = dict(info.get("custom_state") or {})
            P_custom = np.asarray(
                (
                    info.get("penalty")
                    if info.get("penalty") is not None
                    else custom_spec.build_penalty(n_cols_c, custom_state)
                ),
                dtype=np.float64,
            )
            target_df_c: Optional[float] = None
            criterion_c: Optional[float] = None
            if smooth_term.lambda_ is not None:
                lambda_c = max(float(smooth_term.lambda_), 1e-8)
                lambda_origin_c = "user_fixed"
                sel_method_c = "fixed_lambda"
            elif smooth_term.df is not None:
                target_df_c = float(
                    np.clip(
                        float(smooth_term.df), 0.5, max(float(n_cols_c) - 1e-3, 0.5)
                    )
                )
                lambda_c = float(
                    find_lambda_for_df(
                        jnp.asarray(Z, dtype=jnp.float64),
                        jnp.asarray(P_custom, dtype=jnp.float64),
                        target_df_c,
                        jnp.asarray(weights, dtype=jnp.float64),
                    )
                )
                lambda_origin_c = "df_target"
                sel_method_c = "fixed_df"
            else:
                lambda_origin_c = "method_selected"
                req = (
                    fit_method
                    if fit_method in {"GCV", "REML", "ML"}
                    else custom_spec.default_method
                )
                sel_method_c = str(req).upper()
                try:
                    if sel_method_c == "GCV":
                        sel_res = _fast_gcv(Z, y, P_custom, weights)
                    else:
                        sel_res = _fast_reml(Z, y, P_custom, weights)
                    lambda_c = float(np.clip(sel_res.lambda_opt, 1e-6, 1e6))
                    criterion_c = float(sel_res.criterion_value)
                except Exception:
                    lambda_c = 1.0

            edf_c = _edf_numpy(Z, P_custom, lambda_c, weights)
            X_c_end = current_col + n_cols_c
            smooth_fits.append(
                SmoothFitInfo(
                    term_index=i,
                    variable=smooth_term.variable,
                    smoother=smooth_term.smoother,
                    lambda_=lambda_c,
                    edf=edf_c,
                    penalty=jnp.asarray(P_custom, dtype=jnp.float64),
                    basis_columns=(current_col, X_c_end),
                    basis_smoother=smoother_type,
                    selection_method=sel_method_c,
                    criterion_value=criterion_c,
                    order=int(custom_spec.default_order),
                    lambda_origin=lambda_origin_c,
                    cs_state={"custom_smoother": smoother_type, "state": custom_state},
                    target_df=target_df_c,
                )
            )
            current_col = X_c_end
            continue

        # Store smooth fit info (pb / ps path), including basis metadata
        # required for schema-safe prediction after JSON load.
        smooth_fits.append(
            SmoothFitInfo(
                term_index=i,
                variable=smooth_term.variable,
                smoother=smooth_term.smoother,  # Use original smoother name (could be 's')
                lambda_=result.lambda_,
                edf=result.edf,
                penalty=result.penalty,
                basis_columns=(current_col, current_col + n_basis),
                basis_smoother=smoother_type,
                selection_method=(
                    result.selection_method
                    if hasattr(result, "selection_method")
                    else None
                ),
                criterion_value=(
                    result.criterion_value
                    if hasattr(result, "criterion_value")
                    else None
                ),
                knots=np.asarray(getattr(result, "knots", []), dtype=np.float64),
                degree=int(getattr(result, "degree", info.get("degree", 3))),
                order=int(getattr(result, "order", info.get("order", 2))),
                lambda_origin=(
                    ps_lambda_origin
                    if smoother_type == "ps"
                    else (
                        "user_fixed"
                        if smooth_term.lambda_ is not None
                        else (
                            "df_target"
                            if smooth_term.df is not None
                            else "method_selected"
                        )
                    )
                ),
                target_df=(
                    ps_target_df
                    if smoother_type == "ps"
                    else (
                        (
                            float(smooth_term.df) + 2.0
                            if smooth_term.smoother in {"ps", "pb"}
                            else float(smooth_term.df)
                        )
                        if smooth_term.df is not None
                        else None
                    )
                ),
            )
        )

        # Update column counter
        current_col += n_basis

    return SmoothDesignInfo(
        X=X,
        smooth_fits=smooth_fits,
        linear_columns=linear_columns,
        has_intercept=parsed.has_intercept,
    )


def _penalized_wls_numpy(
    X_np: np.ndarray,
    z_np: np.ndarray,
    w_np: np.ndarray,
    penalties: list[tuple[int, int, Any, float]],
) -> np.ndarray:
    """Fast pure-NumPy penalized WLS solver without JAX conversion overhead."""
    from scipy import linalg as sp_linalg

    p = X_np.shape[1]
    sqrt_w = np.sqrt(w_np)
    Xw = X_np * sqrt_w[:, None]
    XtWX = Xw.T @ Xw

    penalty_total = np.zeros((p, p), dtype=np.float64)
    for start, end, P, lambda_ in penalties:
        P_np = np.asarray(P, dtype=np.float64)
        penalty_total[start:end, start:end] += float(lambda_) * P_np

    A = 0.5 * ((XtWX + penalty_total) + (XtWX + penalty_total).T)
    b = Xw.T @ (z_np * sqrt_w)

    try:
        c, low = sp_linalg.cho_factor(
            A + np.eye(p) * 1e-10, lower=True, check_finite=False
        )
        beta_np = sp_linalg.cho_solve((c, low), b, check_finite=False)
    except sp_linalg.LinAlgError:
        try:
            beta_np = sp_linalg.solve(
                A + np.eye(p) * 1e-10, b, assume_a="pos", check_finite=False
            )
        except sp_linalg.LinAlgError:
            beta_np = sp_linalg.lstsq(A, b)[0]

    return np.asarray(beta_np, dtype=np.float64)


def penalized_wls_no_jit(
    X: jnp.ndarray,
    z: jnp.ndarray,
    w: jnp.ndarray,
    penalties: list[tuple[int, int, jnp.ndarray, float]],
) -> jnp.ndarray:
    """Penalized weighted least squares (numpy-based, no JAX scatter overhead).

    Solves: (X^T W X + sum_i lambda_i P_i) beta = X^T W z
    """
    beta_np = _penalized_wls_numpy(
        np.asarray(X, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
        np.asarray(w, dtype=np.float64),
        penalties,
    )
    return jnp.array(beta_np)


def fit_penalized_wls(
    X: np.ndarray,
    z: np.ndarray,
    w: np.ndarray,
    smooth_fits: list[SmoothFitInfo],
    auto_lambda: bool = True,
    lambda_method: str = "GCV",
) -> np.ndarray:
    """Fit penalized weighted least squares with optional automatic lambda selection.

    This is a wrapper that handles the conversion between numpy and JAX arrays.
    If auto_lambda is True and any smooth term has lambda_ = None or lambda_ <= 0,
    it will automatically select the optimal lambda using GCV or REML.

    Parameters
    ----------
    X : np.ndarray
        Design matrix
    z : np.ndarray
        Working response
    w : np.ndarray
        Weights
    smooth_fits : list[SmoothFitInfo]
        Smooth term information
    auto_lambda : bool, default=True
        Whether to automatically select lambda for terms with lambda_ = None or <= 0
    lambda_method : str, default="GCV"
        Method for automatic lambda selection: "GCV" or "REML"

    Returns
    -------
    beta : np.ndarray
        Fitted coefficients

    Notes
    -----
    Automatic lambda selection is performed per smooth term using the specified method.
    This resolves the major pain point where users had to manually specify df.

    Examples
    --------
    >>> # Automatic lambda selection (new feature!)
    >>> beta = fit_penalized_wls(X, z, w, smooth_fits, auto_lambda=True)
    >>>
    >>> # Manual lambda (backward compatible)
    >>> beta = fit_penalized_wls(X, z, w, smooth_fits, auto_lambda=False)
    """
    # Automatic lambda selection if requested
    if auto_lambda:
        from .smooth_selection import select_lambda

        for smooth in smooth_fits:
            # Check if lambda needs to be selected
            if smooth.lambda_ is None or smooth.lambda_ <= 0:
                start, end = smooth.basis_columns

                # Extract the columns for this smooth term
                X_smooth = X[:, start:end]

                # Get the penalty matrix
                S_smooth = np.array(smooth.penalty)

                # Select optimal lambda
                try:
                    lambda_opt, _ = select_lambda(
                        X_smooth, z, w, S_smooth, method=lambda_method, verbose=False
                    )

                    # Update the smooth fit info
                    smooth.lambda_ = float(lambda_opt)

                except Exception as e:
                    # If selection fails, use a default value
                    import warnings

                    warnings.warn(
                        f"Automatic lambda selection failed for smooth term "
                        f"at columns {start}:{end}. Using default lambda=1.0. "
                        f"Error: {e}",
                        UserWarning,
                    )
                    smooth.lambda_ = 1.0

    # Fast path: no smooth penalties -> weighted least squares directly.
    # This avoids JAX conversion/scatter setup overhead for T6 WLS optimization.
    if len(smooth_fits) == 0:
        sqrt_w = np.sqrt(np.asarray(w, dtype=np.float64))
        Xw = np.asarray(X, dtype=np.float64) * sqrt_w[:, None]
        zw = np.asarray(z, dtype=np.float64) * sqrt_w
        beta_np, *_ = np.linalg.lstsq(Xw, zw, rcond=None)
        return np.asarray(beta_np, dtype=np.float64)

    # Prepare penalties and fit directly in pure NumPy
    penalties = []
    for smooth in smooth_fits:
        start, end = smooth.basis_columns
        lambda_val = (
            smooth.lambda_ if smooth.lambda_ is not None and smooth.lambda_ > 0 else 1.0
        )
        penalties.append(
            (
                start,
                end,
                np.asarray(smooth.penalty, dtype=np.float64),
                float(lambda_val),
            )
        )

    return _penalized_wls_numpy(
        np.asarray(X, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
        np.asarray(w, dtype=np.float64),
        penalties,
    )


def _as_square_penalty(penalty: Any, ncols: int) -> np.ndarray:
    """Normalize penalty (D of shape (m, p) or S = D^T D of shape (p, p)) to (p, p)."""
    P = np.asarray(penalty, dtype=np.float64)
    if P.ndim == 2 and P.shape[0] != ncols and P.shape[1] == ncols:
        P = P.T @ P
    return 0.5 * (P + P.T)


def _normalize_selection_method(method: Optional[str], default: str = "ML") -> str:
    """Canonicalize selection method names (e.g. 'GCV (legacy)' -> 'GCV')."""
    raw = (method or default).strip().upper()
    if raw.startswith("GCV"):
        return "GCV"
    if raw.startswith("REML"):
        return "REML"
    if raw.startswith("GAIC") or raw in {"AIC", "BIC"}:
        return "GAIC"
    if raw == "ML":
        return "ML"
    return raw


def update_smooth_lambdas(
    X: np.ndarray,
    y: np.ndarray,
    beta: np.ndarray,
    w: np.ndarray,
    smooth_fits: list[SmoothFitInfo],
    method: Optional[str] = "ML",
) -> list[SmoothFitInfo]:
    """Update smoothing parameters for smooth terms.

    Uses ML, GAIC, GCV, or REML to update lambda values. When ``method`` is
    ``None``, each term uses its own ``smooth.selection_method`` (default ``ML``).
    """
    updated_fits = []
    w_eff = np.maximum(np.asarray(w, dtype=np.float64), 0.0)

    for smooth in smooth_fits:
        # Phase 3.2 / design.md Property 8: user-fixed lambdas are never
        # re-estimated during RS iterations.  DF-targeted lambdas for pb/ps/re
        # are re-solved at the current IRLS effective weights w_eff so the
        # achieved EDF remains locked to target_df (matching R gamlss.ps).
        if smooth.lambda_origin == "user_fixed":
            updated_fits.append(smooth)
            continue
        if smooth.lambda_origin == "df_target":
            smoother_kind = smooth.basis_smoother or smooth.smoother
            from .custom_smoother import is_custom_smoother_registered

            if smooth.target_df is not None and (
                smoother_kind in {"ps", "pb", "re"}
                or is_custom_smoother_registered(str(smoother_kind))
            ):
                start, end = smooth.basis_columns
                ncols = end - start
                X_smooth = X[:, start:end]
                P_sq = _as_square_penalty(smooth.penalty, ncols)
                try:
                    from .smoothers.penalties import find_lambda_for_df

                    lambda_new = float(
                        find_lambda_for_df(
                            X_smooth, P_sq, float(smooth.target_df), w_eff
                        )
                    )
                    edf_new = _edf_numpy(X_smooth, P_sq, lambda_new, w_eff)
                    if not (np.isfinite(lambda_new) and np.isfinite(edf_new)):
                        lambda_new = smooth.lambda_
                        edf_new = smooth.edf
                except Exception:
                    lambda_new = smooth.lambda_
                    edf_new = smooth.edf
                updated_fits.append(
                    SmoothFitInfo(
                        term_index=smooth.term_index,
                        variable=smooth.variable,
                        smoother=smooth.smoother,
                        lambda_=lambda_new,
                        edf=edf_new,
                        penalty=P_sq,
                        basis_columns=smooth.basis_columns,
                        basis_smoother=smooth.basis_smoother,
                        selection_method="fixed_df",
                        criterion_value=smooth.criterion_value,
                        knots=smooth.knots,
                        degree=smooth.degree,
                        order=smooth.order,
                        lambda_origin=smooth.lambda_origin,
                        cs_state=smooth.cs_state,
                        target_df=smooth.target_df,
                        re_levels=smooth.re_levels,
                    )
                )
            else:
                updated_fits.append(smooth)
            continue

        start, end = smooth.basis_columns
        ncols = end - start

        # Extract smooth basis columns and normalized square penalty
        X_smooth = X[:, start:end]
        beta_smooth = beta[start:end]
        P_sq = _as_square_penalty(smooth.penalty, ncols)

        # Compute fitted values and residuals
        fv = X @ beta
        residuals = y - fv
        y_partial = residuals + X_smooth @ beta_smooth

        term_method = _normalize_selection_method(
            method if method is not None else smooth.selection_method,
            default="ML",
        )

        if term_method == "ML":
            # ML / Fellner-Schall update: lambda = sigma^2 / tau^2
            n_eff = max(int(np.count_nonzero(w_eff > 0)), 1)

            sig2 = float(np.sum(w_eff * (residuals**2))) / max(
                float(n_eff) - smooth.edf, 1.0
            )
            sig2 = max(sig2, 1e-10)

            eig_P = np.linalg.eigvalsh(P_sq)
            largest_P = float(np.max(np.abs(eig_P))) if eig_P.size else 0.0
            rank_P = (
                int(np.count_nonzero(eig_P > largest_P * 1e-10)) if largest_P > 0 else 0
            )
            fallback_order = int(smooth.order) if smooth.order is not None else 2
            null_dim = max(ncols - rank_P, 0) if rank_P > 0 else fallback_order

            pen_quad = max(float(beta_smooth @ (P_sq @ beta_smooth)), 0.0)
            tau2 = pen_quad / max(smooth.edf - float(null_dim), 1e-2)
            tau2 = max(tau2, 1e-7)

            lambda_new = float(np.clip(sig2 / tau2, 1e-7, 1e7))
            if not np.isfinite(lambda_new):
                lambda_new = smooth.lambda_

            try:
                edf_new = _edf_numpy(X_smooth, P_sq, lambda_new, w_eff)
                if not np.isfinite(edf_new):
                    edf_new = smooth.edf
            except Exception:
                edf_new = smooth.edf

            updated_fits.append(
                SmoothFitInfo(
                    term_index=smooth.term_index,
                    variable=smooth.variable,
                    smoother=smooth.smoother,
                    lambda_=lambda_new,
                    edf=edf_new,
                    penalty=P_sq,
                    basis_columns=smooth.basis_columns,
                    basis_smoother=smooth.basis_smoother,
                    selection_method="ML",
                    criterion_value=smooth.criterion_value,
                    knots=smooth.knots,
                    degree=smooth.degree,
                    order=smooth.order,
                    lambda_origin=smooth.lambda_origin,
                    cs_state=smooth.cs_state,
                    target_df=smooth.target_df,
                    re_levels=smooth.re_levels,
                )
            )
        elif term_method == "GCV":
            from .smoothers.gcv import optimize_lambda_gcv

            try:
                lambda_new, gcv_score = optimize_lambda_gcv(
                    y=y_partial,
                    X=X_smooth,
                    S=P_sq,
                    lambda_range=(1e-7, 1e7),
                    weights=w_eff,
                )

                edf_new = _edf_numpy(X_smooth, P_sq, lambda_new, w_eff)

                if (
                    not np.isfinite(lambda_new)
                    or not np.isfinite(edf_new)
                    or not np.isfinite(gcv_score)
                ):
                    lambda_new = smooth.lambda_
                    edf_new = smooth.edf
                    gcv_score = 0.0

            except Exception:
                lambda_new = smooth.lambda_
                edf_new = smooth.edf
                gcv_score = 0.0

            updated_fits.append(
                SmoothFitInfo(
                    term_index=smooth.term_index,
                    variable=smooth.variable,
                    smoother=smooth.smoother,
                    lambda_=lambda_new,
                    edf=edf_new,
                    penalty=P_sq,
                    basis_columns=smooth.basis_columns,
                    basis_smoother=smooth.basis_smoother,
                    selection_method="GCV",
                    criterion_value=gcv_score,
                    knots=smooth.knots,
                    degree=smooth.degree,
                    order=smooth.order,
                    lambda_origin=smooth.lambda_origin,
                    cs_state=smooth.cs_state,
                    target_df=smooth.target_df,
                    re_levels=smooth.re_levels,
                )
            )

        elif term_method == "REML":
            from .smoothers.reml import optimize_lambda_reml

            try:
                lambda_new, reml_score = optimize_lambda_reml(
                    y=y_partial,
                    X=X_smooth,
                    S=P_sq,
                    lambda_range=(1e-7, 1e7),
                    weights=w_eff,
                )

                edf_new = _edf_numpy(X_smooth, P_sq, lambda_new, w_eff)

                if (
                    not np.isfinite(lambda_new)
                    or not np.isfinite(edf_new)
                    or not np.isfinite(reml_score)
                ):
                    lambda_new = smooth.lambda_
                    edf_new = smooth.edf
                    reml_score = 0.0

            except Exception:
                lambda_new = smooth.lambda_
                edf_new = smooth.edf
                reml_score = 0.0

            updated_fits.append(
                SmoothFitInfo(
                    term_index=smooth.term_index,
                    variable=smooth.variable,
                    smoother=smooth.smoother,
                    lambda_=lambda_new,
                    edf=edf_new,
                    penalty=P_sq,
                    basis_columns=smooth.basis_columns,
                    basis_smoother=smooth.basis_smoother,
                    selection_method="REML",
                    criterion_value=reml_score,
                    knots=smooth.knots,
                    degree=smooth.degree,
                    order=smooth.order,
                    lambda_origin=smooth.lambda_origin,
                    cs_state=smooth.cs_state,
                    target_df=smooth.target_df,
                    re_levels=smooth.re_levels,
                )
            )

        elif term_method == "GAIC":
            from scipy.optimize import minimize_scalar

            k = 2.0

            def gaic_objective(log_lambda):
                lambda_val = 10**log_lambda

                try:
                    XtX = X_smooth.T @ (w_eff[:, None] * X_smooth)
                    Xty = X_smooth.T @ (w_eff * y_partial)
                    penalized_XtX = XtX + lambda_val * P_sq

                    try:
                        beta_new = np.linalg.solve(penalized_XtX, Xty)
                    except np.linalg.LinAlgError:
                        beta_new = np.linalg.lstsq(penalized_XtX, Xty, rcond=None)[0]

                    fv_new = X_smooth @ beta_new
                    residuals_new = y_partial - fv_new
                    deviance = np.sum(w_eff * residuals_new**2)

                    edf_val = _edf_numpy(X_smooth, P_sq, lambda_val, w_eff)
                    if not np.isfinite(edf_val):
                        return 1e10

                    gaic = deviance + k * edf_val
                    return gaic if np.isfinite(gaic) else 1e10

                except Exception:
                    return 1e10

            try:
                result = minimize_scalar(
                    gaic_objective,
                    bounds=(-7, 7),
                    method="bounded",
                )

                lambda_new = 10**result.x
                gaic_score = result.fun

                edf_new = _edf_numpy(X_smooth, P_sq, lambda_new, w_eff)

                if (
                    not np.isfinite(lambda_new)
                    or not np.isfinite(edf_new)
                    or not np.isfinite(gaic_score)
                ):
                    lambda_new = smooth.lambda_
                    edf_new = smooth.edf
                    gaic_score = 0.0

            except Exception:
                lambda_new = smooth.lambda_
                edf_new = smooth.edf
                gaic_score = 0.0

            updated_fits.append(
                SmoothFitInfo(
                    term_index=smooth.term_index,
                    variable=smooth.variable,
                    smoother=smooth.smoother,
                    lambda_=lambda_new,
                    edf=edf_new,
                    penalty=P_sq,
                    basis_columns=smooth.basis_columns,
                    basis_smoother=smooth.basis_smoother,
                    selection_method="GAIC",
                    criterion_value=gaic_score,
                    knots=smooth.knots,
                    degree=smooth.degree,
                    order=smooth.order,
                    lambda_origin=smooth.lambda_origin,
                    cs_state=smooth.cs_state,
                    target_df=smooth.target_df,
                    re_levels=smooth.re_levels,
                )
            )

        else:
            updated_fits.append(smooth)

    return updated_fits


def compute_joint_smooth_edf(
    X: np.ndarray,
    w: np.ndarray,
    smooth_fits: list[SmoothFitInfo],
) -> tuple[float, list[float]]:
    """Compute joint and per-term effective degrees of freedom across all smooth blocks.

    Projects weighted smooth bases onto the orthogonal complement of parametric/linear
    columns via Frisch-Waugh-Lovell orthogonalization so shared intercept directions
    (e.g. ``B @ 1 = 1``) are never double-counted between parametric and smooth blocks.
    """
    if not smooth_fits:
        return 0.0, []

    X_np = np.asarray(X, dtype=np.float64)
    n, p_total = X_np.shape
    w_np = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
    if np.all(w_np <= 0.0):
        w_np = np.ones(n, dtype=np.float64)
    sqrt_w = np.sqrt(w_np)

    smooth_col_indices: set[int] = set()
    block_slices: list[tuple[int, int]] = []
    block_fit_indices: list[int] = []
    pen_blocks: list[np.ndarray] = []
    sm_matrices: list[np.ndarray] = []
    cs_edfs: dict[int, float] = {}

    col_cursor = 0
    for idx, smooth in enumerate(smooth_fits):
        start, end = smooth.basis_columns
        ncols = end - start
        smooth_col_indices.update(range(start, end))
        smoother_kind = smooth.basis_smoother or smooth.smoother
        if (
            smoother_kind == "cs"
            and ncols == 1
            and smooth.edf is not None
            and np.isfinite(smooth.edf)
        ):
            cs_edfs[idx] = float(smooth.edf)
            continue
        P_sq = _as_square_penalty(smooth.penalty, ncols)
        lam = float(smooth.lambda_) if smooth.lambda_ is not None else 0.0
        sm_matrices.append(X_np[:, start:end])
        pen_blocks.append(max(lam, 0.0) * P_sq)
        block_slices.append((col_cursor, col_cursor + ncols))
        block_fit_indices.append(idx)
        col_cursor += ncols

    lin_cols = [idx for idx in range(p_total) if idx not in smooth_col_indices]
    if cs_edfs and not sm_matrices:
        per_term = [
            (
                max(cs_edfs[idx] - (1.0 if lin_cols else 0.0), 1.0)
                if idx in cs_edfs
                else 0.0
            )
            for idx in range(len(smooth_fits))
        ]
        return float(sum(per_term)), per_term

    if col_cursor == 0:
        return 0.0, [0.0 for _ in smooth_fits]

    X_sm_w = np.hstack(sm_matrices) * sqrt_w[:, None]
    if lin_cols:
        X_lin_w = X_np[:, lin_cols] * sqrt_w[:, None]
        u, s, _ = np.linalg.svd(X_lin_w, full_matrices=False)
        keep = s > (max(float(np.max(s)), 0.0) * 1e-12)
        if np.any(keep):
            Q_lin = u[:, keep]
            Z = X_sm_w - Q_lin @ (Q_lin.T @ X_sm_w)
        else:
            Z = X_sm_w
    else:
        Z = X_sm_w

    G = 0.5 * ((Z.T @ Z) + (Z.T @ Z).T)
    S_joint = np.zeros((col_cursor, col_cursor), dtype=np.float64)
    for (s_idx, e_idx), pen_block in zip(block_slices, pen_blocks):
        S_joint[s_idx:e_idx, s_idx:e_idx] = pen_block

    A = 0.5 * ((G + S_joint) + (G + S_joint).T)
    eigvals, eigvecs = np.linalg.eigh(A)
    max_eig = float(np.max(eigvals)) if eigvals.size else 0.0
    if max_eig <= 0.0:
        per_term = [
            (
                max(cs_edfs[idx] - (1.0 if lin_cols else 0.0), 1.0)
                if idx in cs_edfs
                else 0.0
            )
            for idx in range(len(smooth_fits))
        ]
        return float(sum(per_term)), per_term

    thresh = max(max_eig, 1e-12) * 1e-12
    inv_eig = np.where(eigvals > thresh, 1.0 / eigvals, 0.0)
    A_pinv = (eigvecs * inv_eig) @ eigvecs.T
    F_sm = A_pinv @ G

    per_term = [0.0 for _ in smooth_fits]
    for fit_idx, (s_idx, e_idx) in zip(block_fit_indices, block_slices):
        block_edf = float(np.trace(F_sm[s_idx:e_idx, s_idx:e_idx]))
        block_edf = float(np.clip(block_edf, 0.0, float(e_idx - s_idx)))
        per_term[fit_idx] = block_edf
    for fit_idx, raw_cs_edf in cs_edfs.items():
        per_term[fit_idx] = max(raw_cs_edf - (1.0 if lin_cols else 0.0), 1.0)

    total_edf = float(sum(per_term))
    return total_edf, per_term


def compute_smooth_edf(
    X: np.ndarray,
    w: np.ndarray,
    smooth_fits: list[SmoothFitInfo],
) -> float:
    """Compute total effective degrees of freedom for smooth terms jointly."""
    total_edf, _ = compute_joint_smooth_edf(X, w, smooth_fits)
    return total_edf
