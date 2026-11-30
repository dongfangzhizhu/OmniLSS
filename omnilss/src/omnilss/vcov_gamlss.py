"""R-aligned covariance interfaces.

R source reference:
- file: `gamlss/R/vcov-gamlss.R`
- functions: `vcov.gamlss`
"""

from __future__ import annotations

from typing import Any
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from .model import GAMLSSModel
from .operations import coef

_MIXED_PARAM_ORDER_DEFAULT = ("mu", "sigma", "nu", "tau")


def _require_gamlss_method(object: GAMLSSModel) -> None:
    """Validate that the object is a GAMLSSModel."""
    if not hasattr(object, "g_dev"):
        raise TypeError("object must be a GAMLSSModel")


def _flatten_coefficients(
    object: GAMLSSModel,
) -> tuple[np.ndarray, list[tuple[str, int]]]:
    """Flatten estimable parameter coefficients into a single vector with layout."""
    family = getattr(object, "family", None)
    estimable = tuple(getattr(family, "estimable_parameters", None) or ())
    param_order = estimable if estimable else tuple(getattr(object, "par", ()))

    blocks: list[np.ndarray] = []
    layout: list[tuple[str, int]] = []
    for parameter in param_order:
        raw = coef(object, parameter)
        if raw is None:
            continue
        values = np.asarray(raw, dtype=np.float64).ravel()
        blocks.append(values)
        layout.append((parameter, values.size))
    flat = np.concatenate(blocks) if blocks else np.array([], dtype=np.float64)
    return flat, layout


def _extract_vcov_context(
    object: GAMLSSModel,
    layout: list[tuple[str, int]],
) -> dict[str, Any]:
    """Collect designs, offsets, weights, fixed parameters, and smooth penalties."""
    family = object.family
    y_np = np.asarray(object.y, dtype=np.float64).ravel()
    n = int(getattr(object, "n", y_np.size) or y_np.size)
    weights = (
        np.asarray(object.weights, dtype=np.float64).ravel()
        if getattr(object, "weights", None) is not None
        else np.ones(n, dtype=np.float64)
    )
    offsets_src = getattr(object, "offsets", None) or {}
    designs: dict[str, np.ndarray] = {}
    offsets: dict[str, np.ndarray] = {}
    layout_names = {p for p, _ in layout}

    offset_cursor = 0
    smooth_blocks: list[tuple[int, int, np.ndarray]] = []
    slots = getattr(object, "additional_slots", None) or {}
    smooth_infos = slots.get("smooth_infos") or {}

    for param, size in layout:
        designs[param] = np.asarray(object.design_matrices[param], dtype=np.float64)
        off = offsets_src.get(param)
        offsets[param] = (
            np.asarray(off, dtype=np.float64).ravel()
            if off is not None
            else np.zeros(n, dtype=np.float64)
        )
        sinfo = smooth_infos.get(param)
        sfits = getattr(sinfo, "smooth_fits", None) or []
        for sf in sfits:
            s_col, e_col = sf.basis_columns
            lam = float(getattr(sf, "lambda_", 0.0) or 0.0)
            if lam <= 0.0:
                continue
            ncols = e_col - s_col
            P_mat = np.asarray(sf.penalty, dtype=np.float64)
            if P_mat.ndim == 2 and P_mat.shape[0] != ncols and P_mat.shape[1] == ncols:
                P_mat = P_mat.T @ P_mat
            P_mat = 0.5 * (P_mat + P_mat.T)
            smooth_blocks.append(
                (offset_cursor + s_col, offset_cursor + e_col, lam * P_mat)
            )
        offset_cursor += size

    # Fixed parameters (e.g. bd for binomial/ZIBI, or nu.fix=TRUE)
    fixed_params: dict[str, np.ndarray] = {}
    fitted_map = getattr(object, "fitted_values", None) or {}
    data_map = (getattr(object, "call", None) or {}).get("data")
    candidate_fixed = list(getattr(family, "parameters", ()) or ()) + list(
        getattr(family, "fixed_parameters", ()) or ()
    )
    for fp in candidate_fixed:
        if fp in layout_names or fp in fixed_params:
            continue
        if fp in fitted_map:
            fixed_params[fp] = np.asarray(fitted_map[fp], dtype=np.float64).ravel()
        elif isinstance(data_map, dict) and fp in data_map:
            fixed_params[fp] = np.broadcast_to(
                np.asarray(data_map[fp], dtype=np.float64), (n,)
            ).copy()
        elif hasattr(family, fp):
            val = getattr(family, fp)
            if val is not None:
                fixed_params[fp] = np.broadcast_to(
                    np.asarray(val, dtype=np.float64), (n,)
                ).copy()

    return {
        "family": family,
        "y": y_np,
        "n": n,
        "weights": weights,
        "designs": designs,
        "offsets": offsets,
        "fixed_params": fixed_params,
        "smooth_blocks": smooth_blocks,
    }


def _build_nll_callables(
    object: GAMLSSModel,
    layout: list[tuple[str, int]],
):
    """Build pure-JAX per-observation weighted NLL and total penalized NLL callables."""
    ctx = _extract_vcov_context(object, layout)
    family = ctx["family"]
    y_jax = jnp.asarray(ctx["y"], dtype=jnp.float64)
    w_jax = jnp.asarray(ctx["weights"], dtype=jnp.float64)
    sqrt_w_jax = jnp.sqrt(jnp.maximum(w_jax, 0.0))
    designs_jax = {
        k: jnp.asarray(v, dtype=jnp.float64) for k, v in ctx["designs"].items()
    }
    offsets_jax = {
        k: jnp.asarray(v, dtype=jnp.float64) for k, v in ctx["offsets"].items()
    }
    fixed_jax = {
        k: jnp.asarray(v, dtype=jnp.float64) for k, v in ctx["fixed_params"].items()
    }
    smooth_jax = [
        (s, e, jnp.asarray(mat, dtype=jnp.float64))
        for s, e, mat in ctx["smooth_blocks"]
    ]

    def per_obs_score_loss(flat_coef: jnp.ndarray) -> jnp.ndarray:
        cursor = 0
        param_vals: dict[str, jnp.ndarray] = dict(fixed_jax)
        for param, size in layout:
            beta = flat_coef[cursor : cursor + size]
            eta = designs_jax[param] @ beta + offsets_jax[param]
            param_vals[param] = family.link_inverses[param](eta)
            cursor += size
        dev_inc = jnp.asarray(
            family.g_dev_inc(y=y_jax, **param_vals), dtype=jnp.float64
        )
        return 0.5 * sqrt_w_jax * dev_inc

    def total_penalized_nll(flat_coef: jnp.ndarray) -> jnp.ndarray:
        cursor = 0
        param_vals: dict[str, jnp.ndarray] = dict(fixed_jax)
        for param, size in layout:
            beta = flat_coef[cursor : cursor + size]
            eta = designs_jax[param] @ beta + offsets_jax[param]
            param_vals[param] = family.link_inverses[param](eta)
            cursor += size
        dev_inc = jnp.asarray(
            family.g_dev_inc(y=y_jax, **param_vals), dtype=jnp.float64
        )
        nll = 0.5 * jnp.sum(w_jax * dev_inc)
        for s_idx, e_idx, pen_mat in smooth_jax:
            b_slice = flat_coef[s_idx:e_idx]
            nll = nll + 0.5 * jnp.dot(b_slice, pen_mat @ b_slice)
        return nll

    return ctx, per_obs_score_loss, total_penalized_nll


def _family_negative_loglik(
    object: GAMLSSModel,
    flat_coef: np.ndarray,
    layout: list[tuple[str, int]],
) -> float:
    """Compute penalized negative log-likelihood including offsets, fixed params, and smooth penalties."""
    ctx = _extract_vcov_context(object, layout)
    family = ctx["family"]
    offset = 0
    parameter_values: dict[str, np.ndarray] = dict(ctx["fixed_params"])
    for parameter, size in layout:
        beta = flat_coef[offset : offset + size]
        eta = ctx["designs"][parameter] @ beta + ctx["offsets"][parameter]
        parameter_values[parameter] = np.asarray(
            family.link_inverses[parameter](jnp.asarray(eta, dtype=jnp.float64)),
            dtype=np.float64,
        )
        offset += size

    deviance = np.asarray(
        family.g_dev_inc(y=ctx["y"], **parameter_values), dtype=np.float64
    )
    total = float(np.sum(0.5 * ctx["weights"] * deviance))
    for s_idx, e_idx, pen_mat in ctx["smooth_blocks"]:
        b_slice = flat_coef[s_idx:e_idx]
        total += 0.5 * float(b_slice @ (pen_mat @ b_slice))
    return total


def _numerical_hessian(
    flat_coef: np.ndarray,
    objective: callable,
) -> np.ndarray:
    """Compute numerical Hessian using central differences."""
    n = flat_coef.size
    hessian = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return hessian
    eps = np.cbrt(np.finfo(np.float64).eps)
    steps = np.maximum(np.abs(flat_coef) * eps, 1e-4)
    f0 = objective(flat_coef)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for i in range(n):
            ei = np.zeros(n, dtype=np.float64)
            ei[i] = steps[i]
            f_plus = objective(flat_coef + ei)
            f_minus = objective(flat_coef - ei)
            hessian[i, i] = (f_plus - 2.0 * f0 + f_minus) / (steps[i] ** 2)
            for j in range(i + 1, n):
                ej = np.zeros(n, dtype=np.float64)
                ej[j] = steps[j]
                f_pp = objective(flat_coef + ei + ej)
                f_pm = objective(flat_coef + ei - ej)
                f_mp = objective(flat_coef - ei + ej)
                f_mm = objective(flat_coef - ei - ej)
                value = (f_pp - f_pm - f_mp + f_mm) / (4.0 * steps[i] * steps[j])
                hessian[i, j] = value
                hessian[j, i] = value
    return hessian


def _stabilize_covariance_from_hessian(hessian: np.ndarray) -> np.ndarray:
    """Convert an information/Hessian matrix into a finite SPD covariance matrix."""
    hessian_array = np.asarray(hessian, dtype=np.float64)
    if hessian_array.size == 0:
        return hessian_array.reshape(0, 0)
    sym = 0.5 * (hessian_array + hessian_array.T)
    safe_hessian = np.nan_to_num(sym, nan=0.0, posinf=1e12, neginf=-1e12)
    eigvals, evecs = np.linalg.eigh(safe_hessian)
    if eigvals.size > 0 and float(np.min(eigvals)) > 1e-12:
        cov = (evecs / eigvals[None, :]) @ evecs.T
        if np.isfinite(cov).all():
            return 0.5 * (cov + cov.T)

    warnings.warn(
        "Observed Hessian is not positive definite; applying eigenvalue floor stabilization.",
        RuntimeWarning,
        stacklevel=2,
    )
    max_abs = float(np.max(np.abs(eigvals))) if eigvals.size else 1.0
    floor = max(1e-6, 1e-8 * max_abs)
    eigvals_safe = np.maximum(eigvals, floor)
    cov = (evecs / eigvals_safe[None, :]) @ evecs.T
    if np.isfinite(cov).all():
        return 0.5 * (cov + cov.T)

    diagonal = np.abs(np.diag(safe_hessian))
    diagonal = np.where(np.isfinite(diagonal), diagonal, 0.0)
    diagonal = np.maximum(diagonal, 1e-8)
    return np.diag(1.0 / diagonal).astype(np.float64, copy=False)


def _compute_observed_hessian(
    object: GAMLSSModel,
    flat_coef: np.ndarray,
    layout: list[tuple[str, int]],
) -> np.ndarray:
    """Compute exact Hessian via jax.hessian, falling back to central FD if needed."""
    try:
        _, _, total_nll_fn = _build_nll_callables(object, layout)
        hess_jax = jax.hessian(total_nll_fn)(jnp.asarray(flat_coef, dtype=jnp.float64))
        hess_np = np.asarray(hess_jax, dtype=np.float64)
        if (
            hess_np.shape == (flat_coef.size, flat_coef.size)
            and np.isfinite(hess_np).all()
        ):
            return 0.5 * (hess_np + hess_np.T)
    except Exception:
        pass
    return _numerical_hessian(
        flat_coef,
        lambda beta: _family_negative_loglik(object, beta, layout),
    )


def _robust_meat_matrix(
    object: GAMLSSModel,
    flat_coef: np.ndarray,
    layout: list[tuple[str, int]],
) -> np.ndarray:
    """R get.K() empirical outer-product-of-scores meat matrix: (n / max(n - K, 1)) * G^T G."""
    k_dim = flat_coef.size
    if k_dim == 0:
        return np.zeros((0, 0), dtype=np.float64)

    ctx, per_obs_fn, _ = _build_nll_callables(object, layout)
    n = max(int(ctx["n"]), 1)
    G: np.ndarray | None = None
    try:
        jac_np = np.asarray(
            jax.jacfwd(per_obs_fn)(jnp.asarray(flat_coef, dtype=jnp.float64)),
            dtype=np.float64,
        )
        if jac_np.shape == (n, k_dim) and np.isfinite(jac_np).all():
            G = jac_np
    except Exception:
        G = None

    if G is None:
        family = ctx["family"]
        sqrt_w = np.sqrt(np.maximum(ctx["weights"], 0.0))

        def eval_per_obs(beta_arr: np.ndarray) -> np.ndarray:
            cursor = 0
            pvals: dict[str, np.ndarray] = dict(ctx["fixed_params"])
            for param, size in layout:
                b = beta_arr[cursor : cursor + size]
                eta = ctx["designs"][param] @ b + ctx["offsets"][param]
                pvals[param] = np.asarray(
                    family.link_inverses[param](jnp.asarray(eta, dtype=jnp.float64)),
                    dtype=np.float64,
                )
                cursor += size
            return (
                0.5
                * sqrt_w
                * np.asarray(family.g_dev_inc(y=ctx["y"], **pvals), dtype=np.float64)
            )

        G = np.zeros((n, k_dim), dtype=np.float64)
        eps = np.cbrt(np.finfo(np.float64).eps)
        steps = np.maximum(np.abs(flat_coef) * eps, 1e-5)
        for j in range(k_dim):
            ej = np.zeros(k_dim, dtype=np.float64)
            ej[j] = steps[j]
            G[:, j] = (eval_per_obs(flat_coef + ej) - eval_per_obs(flat_coef - ej)) / (
                2.0 * steps[j]
            )
        G = np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)

    df_denom = max(n - k_dim, 1)
    meat = (G.T @ G) * (float(n) / float(df_denom))
    return 0.5 * (meat + meat.T)


def vcov(
    object: GAMLSSModel,
    type: str = "vcov",
    robust: bool = False,
) -> Any:
    """R reference: `gamlss/R/vcov-gamlss.R::vcov.gamlss`."""

    _require_gamlss_method(object)
    valid_types = {"vcov", "cor", "se", "coef", "all"}
    if type not in valid_types:
        raise ValueError(f"type must be one of {sorted(valid_types)}")

    flat_coef, layout = _flatten_coefficients(object)
    stored = (getattr(object, "additional_slots", None) or {}).get("vcov")
    if stored is None:
        if flat_coef.size and getattr(object.family, "link_inverses", None):
            hessian = _compute_observed_hessian(object, flat_coef, layout)
            cov = _stabilize_covariance_from_hessian(hessian)
        else:
            cov = np.full((flat_coef.size, flat_coef.size), np.nan, dtype=np.float64)
    else:
        cov = np.asarray(stored, dtype=np.float64)

    if (
        robust
        and flat_coef.size
        and np.isfinite(cov).all()
        and getattr(object.family, "link_inverses", None)
    ):
        meat = _robust_meat_matrix(object, flat_coef, layout)
        cov = cov @ meat @ cov
        cov = 0.5 * (cov + cov.T)

    if cov.size:
        diag = np.diag(cov)
        diag = np.where(np.isnan(diag), np.nan, np.maximum(diag, 0.0))
        se = np.sqrt(diag)
    else:
        se = np.array([], dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        cor = cov / np.outer(se, se) if cov.size else cov

    if type == "vcov":
        return cov
    if type == "cor":
        return cor
    if type == "se":
        return se
    if type == "coef":
        return flat_coef
    return {"coef": flat_coef, "se": se, "vcov": cov, "cor": cor}


def get_K(object: GAMLSSModel) -> int:
    """Return total flattened coefficient count (backward-compatible R helper)."""

    _require_gamlss_method(object)
    flat_coef, _ = _flatten_coefficients(object)
    return int(flat_coef.size)


def rvcov(object: GAMLSSModel) -> np.ndarray:
    """R reference: `gamlss/R/get-K-rvcov-16-06-2913.R::rvcov` Huber-White sandwich covariance."""

    return np.asarray(vcov(object, type="vcov", robust=True), dtype=np.float64)


__all__ = [
    "get_K",
    "rvcov",
    "vcov",
]
