# SPDX-License-Identifier: GPL-3.0-or-later
"""JAX-native RS (Rigby-Stasinopoulos) fitting core.

This module provides a fully JAX-traced implementation of the RS algorithm
that runs end-to-end on GPU/TPU without host-device round-trips.

Architecture
------------
The outer convergence loop uses ``jax.lax.while_loop`` so the entire
fitting procedure compiles to a single XLA computation.  The inner IRLS
step for each parameter uses ``jax.lax.fori_loop`` with a fixed iteration
count (``max_inner``), which avoids dynamic shapes inside the JIT boundary.

Key design decisions
--------------------
* **Params layout**: a single ``jnp.ndarray`` of shape ``[n_params, n]``
  holds all parameter arrays.  Axis 0 indexes parameters in the order
  defined by ``FamilyJAXSpec.param_names``.
* **Design matrices**: a tuple of arrays ``(X0, X1, ...)`` one per
  parameter.  Shapes are ``[n, p_k]`` where ``p_k`` may differ.
* **Static shapes**: ``p_k`` (columns per parameter) must be known at
  compile time.  They are passed as ``static_argnames`` to ``jax.jit``.
* **No Python objects inside JIT**: all family math is captured in
  ``FamilyJAXSpec`` closures before tracing.
* **No nested JIT**: IRLS logic is inlined directly into the while_loop
  body to avoid nested jit/while_loop issues.

Public API
----------
``jax_rs_fit_core``
    The main JIT-compiled fitting function.
``JaxRSResult``
    Named tuple returned by ``jax_rs_fit_core``.
"""

from __future__ import annotations

from collections import OrderedDict
import math
import threading
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .jax_family_specs import FamilyJAXSpec
from ..links import log_link, logit_link

# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


class JaxRSResult(NamedTuple):
    """Output of ``jax_rs_fit_core``.

    Attributes
    ----------
    params : jnp.ndarray
        Final parameter arrays, shape ``[n_params, n]``.
    etas : jnp.ndarray
        Final linear predictors, shape ``[n_params, n]``.
    betas : list[jnp.ndarray]
        Final coefficient vectors, one per parameter.
    g_dev : float
        Final global deviance (scalar).
    iterations : int
        Number of outer iterations performed.
    converged : bool
        Whether the outer loop converged within ``max_outer``.
    """

    params: jnp.ndarray
    etas: jnp.ndarray
    betas: list
    g_dev: float
    iterations: int
    converged: bool
    eta_clip_ratio: float


class PenalizedJaxRSResult(NamedTuple):
    """Output of penalised JAX RS fitting kernels.

    Attributes
    ----------
    params : jnp.ndarray
        Final parameter arrays, shape ``[n_params, n]``.
    etas : jnp.ndarray
        Final linear predictors, shape ``[n_params, n]``.
    betas : list[jnp.ndarray]
        Final penalised coefficient vectors, one per parameter.
    g_dev : float
        Final unpenalised global deviance (scalar).
    p_dev : float
        Final penalised deviance ``g_dev + sum_k beta_k^T P_k beta_k``.
    edf : float
        Total effective degrees of freedom across all estimable parameters.
    iterations : int
        Number of outer iterations performed.
    converged : bool
        Whether the outer loop converged within ``max_outer``.
    eta_clip_ratio : float
        Fraction of valid (positive-weight) eta entries resting on safety bounds.
    """

    params: jnp.ndarray
    etas: jnp.ndarray
    betas: list
    g_dev: float
    p_dev: float
    edf: float
    iterations: int
    converged: bool
    eta_clip_ratio: float


# ---------------------------------------------------------------------------
# Core: one IRLS step for parameter k (pure function, no @jax.jit)
# ---------------------------------------------------------------------------


def _compute_irls_working_system(
    y,
    eta_c,
    params_c,
    obs_weights,
    score_fn,
    hessian_fn,
    link_deriv,
    n_params,
):
    """Evaluate clipped IRLS working weights ``W`` and working response ``z``."""
    eps = jnp.finfo(jnp.float64).eps
    param_list = [params_c[k] for k in range(n_params)]

    score = score_fn(y, *param_list)
    hess = hessian_fn(y, *param_list)

    score = jnp.where(jnp.isfinite(score), score, 0.0)
    hess = jnp.where(hess < -eps, hess, -eps)

    dtheta_deta = link_deriv(eta_c)
    dtheta_deta = jnp.where(jnp.abs(dtheta_deta) < eps, eps, dtheta_deta)
    deta_dtheta = 1.0 / dtheta_deta

    ww = -hess * jnp.square(dtheta_deta)
    ww = jnp.clip(ww, 1e-10, 1e10)
    ww = jnp.where(jnp.isfinite(ww), ww, 1e-10)

    denom = deta_dtheta * ww
    denom = jnp.where(jnp.abs(denom) < eps, eps, denom)
    z = eta_c + score / denom
    z = jnp.where(jnp.isfinite(z), z, eta_c)

    W = ww * jnp.maximum(obs_weights, 0.0)
    return W, z


def _solve_wls_normal_equations(
    X_k: jnp.ndarray,
    W: jnp.ndarray,
    rhs_vec: jnp.ndarray,
    *,
    P_k: jnp.ndarray | None = None,
    ridge: float = 1e-10,
) -> jnp.ndarray:
    """Solve ``(X^T W X + P + ridge*I) beta = X^T W rhs`` with lazy SVD fallback."""
    p_k = X_k.shape[1]
    eye_k = jnp.eye(p_k, dtype=jnp.float64)
    XtWX = (X_k * W[:, None]).T @ X_k
    XtWz = X_k.T @ (W * rhs_vec)
    A = XtWX + ridge * eye_k
    if P_k is not None:
        A = A + P_k
    beta_solve = jnp.linalg.solve(A, XtWz)
    return jax.lax.cond(
        jnp.all(jnp.isfinite(beta_solve)),
        lambda _: beta_solve,
        lambda _: jnp.linalg.lstsq(A, XtWz, rcond=None)[0],
        operand=None,
    )


def _irls_step_inline(
    y,
    X_k,
    eta_k,
    params,
    obs_weights,
    score_fn,
    hessian_fn,
    link_fn,
    link_inv,
    link_deriv,
    param_idx,
    n_params,
    max_inner,
    eta_lo=-10.0,
    eta_hi=10.0,
    eta_clip_scale=3.0,
):
    """Run up to ``max_inner`` early-stopping IRLS iterations for parameter ``param_idx``."""

    def cond(carry):
        eta_c, _params_c, inner_it, delta_eta = carry
        return jnp.logical_and(
            jnp.logical_and(inner_it < max_inner, delta_eta > 1e-6),
            jnp.all(jnp.isfinite(eta_c)),
        )

    def body(carry):
        eta_c, params_c, inner_it, _delta = carry
        W, z = _compute_irls_working_system(
            y=y,
            eta_c=eta_c,
            params_c=params_c,
            obs_weights=obs_weights,
            score_fn=score_fn,
            hessian_fn=hessian_fn,
            link_deriv=link_deriv,
            n_params=n_params,
        )

        beta = _solve_wls_normal_equations(X_k, W, z, P_k=None, ridge=1e-10)

        eta_raw = X_k @ beta
        eta_new = jnp.clip(eta_raw, eta_lo, eta_hi)
        theta_new = link_inv(eta_new)
        theta_new = jnp.where(jnp.isfinite(theta_new), theta_new, params_c[param_idx])
        params_new = params_c.at[param_idx].set(theta_new)
        eta_new = link_fn(theta_new)
        delta = jnp.max(jnp.abs(eta_new - eta_c))

        return eta_new, params_new, inner_it + 1, delta

    eta_final, params_final, _, _ = jax.lax.while_loop(
        cond,
        body,
        (
            eta_k,
            params,
            jnp.array(0, dtype=jnp.int32),
            jnp.asarray(jnp.inf, dtype=jnp.float64),
        ),
    )
    return eta_final, params_final


def _irls_step_penalized_inline(
    y,
    X_k,
    P_k,
    eta_k,
    beta_k,
    params,
    obs_weights,
    score_fn,
    hessian_fn,
    link_fn,
    link_inv,
    link_deriv,
    param_idx,
    n_params,
    max_inner,
    eta_lo=-10.0,
    eta_hi=10.0,
    ridge=1e-8,
):
    """Run up to ``max_inner`` early-stopping penalised IRLS iterations for parameter ``param_idx``."""

    def cond(carry):
        eta_c, _params_c, _beta_c, inner_it, delta_eta = carry
        return jnp.logical_and(
            jnp.logical_and(inner_it < max_inner, delta_eta > 1e-6),
            jnp.all(jnp.isfinite(eta_c)),
        )

    def body(carry):
        eta_c, params_c, _beta_c, inner_it, _delta = carry
        W, z = _compute_irls_working_system(
            y=y,
            eta_c=eta_c,
            params_c=params_c,
            obs_weights=obs_weights,
            score_fn=score_fn,
            hessian_fn=hessian_fn,
            link_deriv=link_deriv,
            n_params=n_params,
        )

        beta = _solve_wls_normal_equations(X_k, W, z, P_k=P_k, ridge=ridge)

        eta_raw = X_k @ beta
        eta_new = jnp.clip(eta_raw, eta_lo, eta_hi)
        theta_new = link_inv(eta_new)
        theta_new = jnp.where(jnp.isfinite(theta_new), theta_new, params_c[param_idx])
        params_new = params_c.at[param_idx].set(theta_new)
        eta_new = link_fn(theta_new)
        delta = jnp.max(jnp.abs(eta_new - eta_c))

        return eta_new, params_new, beta, inner_it + 1, delta

    eta_final, params_final, beta_final, _, _ = jax.lax.while_loop(
        cond,
        body,
        (
            eta_k,
            params,
            beta_k,
            jnp.array(0, dtype=jnp.int32),
            jnp.asarray(jnp.inf, dtype=jnp.float64),
        ),
    )
    return eta_final, params_final, beta_final


def _compute_penalized_edf(
    y,
    Xs,
    Ps,
    final_params,
    final_etas,
    obs_weights,
    spec: FamilyJAXSpec,
    ridge: float = 1e-8,
):
    """Compute total effective degrees of freedom across all parameters inside XLA."""
    n_params = len(spec.param_names)
    edf_total = jnp.zeros((), dtype=jnp.float64)
    for k in range(n_params):
        p_k = Xs[k].shape[1]
        W_k, _ = _compute_irls_working_system(
            y=y,
            eta_c=final_etas[k],
            params_c=final_params,
            obs_weights=obs_weights,
            score_fn=spec.score_fns[k],
            hessian_fn=spec.hessian_fns[k],
            link_deriv=spec.link_deriv_fns[k],
            n_params=n_params,
        )
        XtWX_k = (Xs[k] * W_k[:, None]).T @ Xs[k]
        A_k = XtWX_k + Ps[k] + ridge * jnp.eye(p_k, dtype=jnp.float64)
        hat_mat = jnp.linalg.solve(A_k, XtWX_k)
        edf_k = jnp.where(
            jnp.all(jnp.isfinite(hat_mat)),
            jnp.clip(jnp.trace(hat_mat), 0.0, float(p_k)),
            float(p_k),
        )
        edf_total = edf_total + edf_k
    return edf_total


def _safe_log_value(value):
    eps = jnp.finfo(jnp.float64).eps
    return jnp.log(jnp.maximum(value, eps))


def _default_init_etas(
    y: jnp.ndarray,
    spec: FamilyJAXSpec,
    obs_weights: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Build data-aware cold-start etas, ignoring zero-weight padded rows."""
    eps = jnp.finfo(jnp.float64).eps
    if obs_weights is None:
        y_mean = jnp.mean(y)
        y_pos_mean = jnp.mean(jnp.maximum(y, eps))
        y_std = jnp.maximum(jnp.std(y), eps)
    else:
        w_pos = jnp.maximum(obs_weights, 0.0)
        w_sum = jnp.maximum(jnp.sum(w_pos), eps)
        y_mean = jnp.sum(w_pos * y) / w_sum
        y_pos_mean = jnp.sum(w_pos * jnp.maximum(y, eps)) / w_sum
        y_var = jnp.sum(w_pos * jnp.square(y - y_mean)) / w_sum
        y_std = jnp.maximum(jnp.sqrt(jnp.maximum(y_var, 0.0)), eps)
    etas = []
    for k, param in enumerate(spec.param_names):
        configured = spec.init_etas[k] if k < len(spec.init_etas) else jnp.nan
        if math.isnan(float(configured)):
            if param == "mu":
                if spec.link_fns[k] is log_link:
                    eta0 = _safe_log_value(y_pos_mean)
                elif spec.link_fns[k] is logit_link:
                    eta0 = jnp.asarray(0.0, dtype=jnp.float64)
                else:
                    eta0 = y_mean
            elif param == "sigma":
                eta0 = _safe_log_value(y_std)
            else:
                lo, hi = (
                    spec.eta_bounds[k] if k < len(spec.eta_bounds) else (-10.0, 10.0)
                )
                eta0 = jnp.asarray((lo + hi) / 2.0, dtype=jnp.float64)
        else:
            eta0 = jnp.asarray(configured, dtype=jnp.float64)
        etas.append(jnp.full(y.shape, eta0, dtype=jnp.float64))
    return jnp.stack(etas, axis=0)


_KERNEL_CACHE_MAXSIZE = 64
_KERNEL_CACHE_LOCK = threading.Lock()
_COMPILED_RS_KERNELS: OrderedDict[tuple, object] = OrderedDict()


def _lru_cache_get(cache: OrderedDict, lock: threading.Lock, key: Any) -> Any | None:
    with lock:
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
        return val


def _lru_cache_put(
    cache: OrderedDict,
    lock: threading.Lock,
    key: Any,
    val: Any,
    maxsize: int = _KERNEL_CACHE_MAXSIZE,
) -> None:
    with lock:
        cache[key] = val
        cache.move_to_end(key)
        while len(cache) > maxsize:
            cache.popitem(last=False)


def _get_compiled_rs_kernel(
    spec: FamilyJAXSpec,
    n_params: int,
    max_outer: int,
    max_inner: int,
):
    """Return module-level cached @jax.jit RS fitting kernel with zero array closures."""
    key = (
        spec.name,
        tuple(spec.param_names),
        id(spec.loglik_fn),
        int(n_params),
        int(max_outer),
        int(max_inner),
    )
    cached = _lru_cache_get(_COMPILED_RS_KERNELS, _KERNEL_CACHE_LOCK, key)
    if cached is not None:
        return cached

    loglik_fn = spec.loglik_fn
    score_fns = spec.score_fns
    hessian_fns = spec.hessian_fns
    link_fns = spec.link_fns
    link_inv_fns = spec.link_inv_fns
    link_deriv_fns = spec.link_deriv_fns
    eta_bounds = spec.eta_bounds

    @jax.jit
    def _kernel(y, Xs, init_params, init_etas, obs_weights, tol_arr):
        valid_mask = obs_weights > 0.0
        mask_f = jnp.where(valid_mask, 1.0, 0.0)

        def compute_gdev(params):
            param_list = [params[k] for k in range(n_params)]
            ll = loglik_fn(y, *param_list)
            ll = jnp.where(jnp.isfinite(ll), ll, jnp.nan)
            return -2.0 * jnp.sum(obs_weights * ll)

        init_gdev = compute_gdev(init_params)
        init_failed = jnp.logical_not(jnp.isfinite(init_gdev))

        init_state = (
            init_params,
            init_etas,
            init_gdev,
            init_gdev + 1.0,
            jnp.array(0, dtype=jnp.int32),
            init_failed,
            jnp.array(False),
        )

        def cond_fn(state):
            _, _, g_dev, g_dev_old, it, _failed, stagnated = state
            not_converged = jnp.abs(g_dev_old - g_dev) > tol_arr
            not_maxed = it < max_outer
            nonfinite = jnp.logical_not(jnp.isfinite(g_dev) & jnp.isfinite(g_dev_old))
            return jnp.logical_and(
                jnp.logical_and(not_converged, not_maxed),
                jnp.logical_and(jnp.logical_not(nonfinite), jnp.logical_not(stagnated)),
            )

        def body_fn(state):
            params, etas, g_dev, _, it, _failed, _stagnated = state
            new_params = params
            new_etas = etas
            any_accepted = jnp.array(False)

            for k in range(n_params):
                if k < len(eta_bounds):
                    eta_lo, eta_hi = eta_bounds[k]
                else:
                    eta_lo, eta_hi = -10.0, 10.0

                old_params_k = new_params
                old_etas_k = new_etas
                old_gdev_k = compute_gdev(old_params_k)

                eta_k_new, candidate_params = _irls_step_inline(
                    y=y,
                    X_k=Xs[k],
                    eta_k=old_etas_k[k],
                    params=old_params_k,
                    obs_weights=obs_weights,
                    score_fn=score_fns[k],
                    hessian_fn=hessian_fns[k],
                    link_fn=link_fns[k],
                    link_inv=link_inv_fns[k],
                    link_deriv=link_deriv_fns[k],
                    param_idx=k,
                    n_params=n_params,
                    max_inner=max_inner,
                    eta_lo=eta_lo,
                    eta_hi=eta_hi,
                )

                candidate_gdev = compute_gdev(candidate_params)

                def halve_cond(carry):
                    _eta_try, _params_try, gdev_try, count = carry
                    return jnp.logical_and(gdev_try > old_gdev_k + 1e-6, count < 8)

                def halve_body(carry):
                    eta_try, _params_try, _gdev_try, count = carry
                    eta_halved = 0.5 * (old_etas_k[k] + eta_try)
                    theta_halved = link_inv_fns[k](eta_halved)
                    params_halved = old_params_k.at[k].set(theta_halved)
                    gdev_halved = compute_gdev(params_halved)
                    return eta_halved, params_halved, gdev_halved, count + 1

                eta_accept, params_accept, gdev_accept, _ = jax.lax.while_loop(
                    halve_cond,
                    halve_body,
                    (
                        eta_k_new,
                        candidate_params,
                        candidate_gdev,
                        jnp.array(0, dtype=jnp.int32),
                    ),
                )

                rejected_k = gdev_accept > old_gdev_k + 1e-6
                any_accepted = jnp.logical_or(any_accepted, jnp.logical_not(rejected_k))
                new_params, new_etas = jax.lax.cond(
                    rejected_k,
                    lambda _: (old_params_k, old_etas_k),
                    lambda _: (params_accept, old_etas_k.at[k].set(eta_accept)),
                    operand=None,
                )

            new_gdev = compute_gdev(new_params)

            def halve_step(_):
                halved_etas = (etas + new_etas) / 2.0
                halved_params = jnp.stack(
                    [link_inv_fns[k](halved_etas[k]) for k in range(n_params)]
                )
                halved_gdev = compute_gdev(halved_params)

                outer_rev = halved_gdev >= g_dev
                return jax.lax.cond(
                    outer_rev,
                    lambda _: (params, etas, g_dev, jnp.array(True)),
                    lambda _: (
                        halved_params,
                        halved_etas,
                        halved_gdev,
                        jnp.array(False),
                    ),
                    operand=None,
                )

            final_params, final_etas, final_gdev, outer_reverted = jax.lax.cond(
                new_gdev > g_dev + 1e-6,
                halve_step,
                lambda _: (new_params, new_etas, new_gdev, jnp.array(False)),
                operand=None,
            )

            failed = jnp.logical_not(jnp.isfinite(final_gdev))
            step_stagnated = jnp.logical_or(
                jnp.logical_not(any_accepted), outer_reverted
            )
            return (
                final_params,
                final_etas,
                final_gdev,
                g_dev,
                it + 1,
                failed,
                step_stagnated,
            )

        (
            final_params,
            final_etas,
            final_gdev,
            final_gdev_old,
            final_it,
            failed,
            stagnated,
        ) = jax.lax.while_loop(cond_fn, body_fn, init_state)

        converged_flag = jnp.logical_and(
            jnp.logical_and(
                jnp.abs(final_gdev_old - final_gdev) <= tol_arr,
                jnp.logical_not(failed),
            ),
            jnp.logical_not(stagnated),
        )

        betas = tuple(
            _solve_wls_normal_equations(
                Xs[k], mask_f, final_etas[k], P_k=None, ridge=1e-10
            )
            for k in range(n_params)
        )
        clipped = jnp.zeros((), dtype=jnp.float64)
        for k in range(n_params):
            lo, hi = eta_bounds[k] if k < len(eta_bounds) else (-10.0, 10.0)
            eta_k = final_etas[k]
            clipped = clipped + jnp.sum(
                ((eta_k <= lo + 1e-12) | (eta_k >= hi - 1e-12)) & valid_mask
            )
        n_valid_obs = jnp.maximum(jnp.sum(mask_f), 1.0)
        eta_clip_ratio = clipped / (float(n_params) * n_valid_obs)
        return (
            final_params,
            final_etas,
            betas,
            final_gdev,
            final_it,
            failed,
            converged_flag,
            eta_clip_ratio,
        )

    _lru_cache_put(_COMPILED_RS_KERNELS, _KERNEL_CACHE_LOCK, key, _kernel)
    return _kernel


_COMPILED_PENALIZED_RS_KERNELS: OrderedDict[tuple, object] = OrderedDict()


def _get_compiled_penalized_rs_kernel(
    spec: FamilyJAXSpec,
    n_params: int,
    max_outer: int,
    max_inner: int,
):
    """Return module-level cached @jax.jit penalised RS fitting kernel."""
    key = (
        spec.name,
        tuple(spec.param_names),
        id(spec.loglik_fn),
        int(n_params),
        int(max_outer),
        int(max_inner),
    )
    cached = _lru_cache_get(_COMPILED_PENALIZED_RS_KERNELS, _KERNEL_CACHE_LOCK, key)
    if cached is not None:
        return cached

    loglik_fn = spec.loglik_fn
    score_fns = spec.score_fns
    hessian_fns = spec.hessian_fns
    link_fns = spec.link_fns
    link_inv_fns = spec.link_inv_fns
    link_deriv_fns = spec.link_deriv_fns
    eta_bounds = spec.eta_bounds

    @jax.jit
    def _penalized_kernel(y, Xs, Ps, init_params, init_etas, obs_weights, tol_arr):
        valid_mask = obs_weights > 0.0
        mask_f = jnp.where(valid_mask, 1.0, 0.0)
        w_pos = jnp.maximum(obs_weights, 0.0)

        def compute_gdev(params):
            param_list = [params[k] for k in range(n_params)]
            ll = loglik_fn(y, *param_list)
            ll = jnp.where(jnp.isfinite(ll), ll, jnp.nan)
            return -2.0 * jnp.sum(w_pos * ll)

        def compute_penalty_quad(betas_t):
            quad = jnp.zeros((), dtype=jnp.float64)
            for k in range(n_params):
                quad = quad + betas_t[k] @ (Ps[k] @ betas_t[k])
            return quad

        init_betas = tuple(
            _solve_wls_normal_equations(
                Xs[k], mask_f, init_etas[k], P_k=None, ridge=1e-10
            )
            for k in range(n_params)
        )
        init_gdev = compute_gdev(init_params)
        init_pdev = init_gdev + compute_penalty_quad(init_betas)
        init_failed = jnp.logical_not(jnp.isfinite(init_pdev))

        init_state = (
            init_params,
            init_etas,
            init_betas,
            init_pdev,
            init_pdev + 1.0,
            jnp.array(0, dtype=jnp.int32),
            init_failed,
            jnp.array(False),
        )

        def cond_fn(state):
            _, _, _, p_dev, p_dev_old, it, _failed, stagnated = state
            not_converged = jnp.abs(p_dev_old - p_dev) > tol_arr
            not_maxed = it < max_outer
            nonfinite = jnp.logical_not(jnp.isfinite(p_dev) & jnp.isfinite(p_dev_old))
            return jnp.logical_and(
                jnp.logical_and(not_converged, not_maxed),
                jnp.logical_and(jnp.logical_not(nonfinite), jnp.logical_not(stagnated)),
            )

        def body_fn(state):
            params, etas, betas, p_dev, _, it, _failed, _stagnated = state
            new_params = params
            new_etas = etas
            new_betas = betas
            any_accepted = jnp.array(False)

            for k in range(n_params):
                if k < len(eta_bounds):
                    eta_lo, eta_hi = eta_bounds[k]
                else:
                    eta_lo, eta_hi = -10.0, 10.0

                old_params_k = new_params
                old_etas_k = new_etas
                old_betas_k = new_betas
                old_pdev_k = compute_gdev(old_params_k) + compute_penalty_quad(
                    old_betas_k
                )

                eta_k_new, candidate_params, beta_k_new = _irls_step_penalized_inline(
                    y=y,
                    X_k=Xs[k],
                    P_k=Ps[k],
                    eta_k=old_etas_k[k],
                    beta_k=old_betas_k[k],
                    params=old_params_k,
                    obs_weights=w_pos,
                    score_fn=score_fns[k],
                    hessian_fn=hessian_fns[k],
                    link_fn=link_fns[k],
                    link_inv=link_inv_fns[k],
                    link_deriv=link_deriv_fns[k],
                    param_idx=k,
                    n_params=n_params,
                    max_inner=max_inner,
                    eta_lo=eta_lo,
                    eta_hi=eta_hi,
                )
                candidate_betas = old_betas_k[:k] + (beta_k_new,) + old_betas_k[k + 1 :]
                candidate_pdev = compute_gdev(candidate_params) + compute_penalty_quad(
                    candidate_betas
                )

                def halve_cond(carry):
                    _eta_t, _beta_t, _params_t, pdev_t, count = carry
                    return jnp.logical_and(pdev_t > old_pdev_k + 1e-6, count < 8)

                def halve_body(carry):
                    eta_t, beta_t, _params_t, _pdev_t, count = carry
                    eta_h = 0.5 * (old_etas_k[k] + eta_t)
                    beta_h = 0.5 * (old_betas_k[k] + beta_t)
                    theta_h = link_inv_fns[k](eta_h)
                    params_h = old_params_k.at[k].set(theta_h)
                    betas_h = old_betas_k[:k] + (beta_h,) + old_betas_k[k + 1 :]
                    pdev_h = compute_gdev(params_h) + compute_penalty_quad(betas_h)
                    return eta_h, beta_h, params_h, pdev_h, count + 1

                eta_acc, beta_acc, params_acc, pdev_acc, _ = jax.lax.while_loop(
                    halve_cond,
                    halve_body,
                    (
                        eta_k_new,
                        beta_k_new,
                        candidate_params,
                        candidate_pdev,
                        jnp.array(0, dtype=jnp.int32),
                    ),
                )

                def _reject(_):
                    return old_params_k, old_etas_k, old_betas_k

                def _accept(_):
                    return (
                        params_acc,
                        old_etas_k.at[k].set(eta_acc),
                        old_betas_k[:k] + (beta_acc,) + old_betas_k[k + 1 :],
                    )

                rejected_k = pdev_acc > old_pdev_k + 1e-6
                any_accepted = jnp.logical_or(any_accepted, jnp.logical_not(rejected_k))
                new_params, new_etas, new_betas = jax.lax.cond(
                    rejected_k,
                    _reject,
                    _accept,
                    operand=None,
                )

            new_pdev = compute_gdev(new_params) + compute_penalty_quad(new_betas)

            def halve_step(_):
                halved_etas = (etas + new_etas) / 2.0
                halved_betas = tuple(
                    0.5 * (betas[k] + new_betas[k]) for k in range(n_params)
                )
                halved_params = jnp.stack(
                    [link_inv_fns[k](halved_etas[k]) for k in range(n_params)]
                )
                halved_pdev = compute_gdev(halved_params) + compute_penalty_quad(
                    halved_betas
                )

                outer_rev = halved_pdev >= p_dev
                return jax.lax.cond(
                    outer_rev,
                    lambda _: (params, etas, betas, p_dev, jnp.array(True)),
                    lambda _: (
                        halved_params,
                        halved_etas,
                        halved_betas,
                        halved_pdev,
                        jnp.array(False),
                    ),
                    operand=None,
                )

            final_params, final_etas, final_betas, final_pdev, outer_reverted = (
                jax.lax.cond(
                    new_pdev > p_dev + 1e-6,
                    halve_step,
                    lambda _: (
                        new_params,
                        new_etas,
                        new_betas,
                        new_pdev,
                        jnp.array(False),
                    ),
                    operand=None,
                )
            )

            failed = jnp.logical_not(jnp.isfinite(final_pdev))
            step_stagnated = jnp.logical_or(
                jnp.logical_not(any_accepted), outer_reverted
            )
            return (
                final_params,
                final_etas,
                final_betas,
                final_pdev,
                p_dev,
                it + 1,
                failed,
                step_stagnated,
            )

        (
            final_params,
            final_etas,
            final_betas,
            final_pdev,
            final_pdev_old,
            final_it,
            failed,
            stagnated,
        ) = jax.lax.while_loop(cond_fn, body_fn, init_state)

        converged_flag = jnp.logical_and(
            jnp.logical_and(
                jnp.abs(final_pdev_old - final_pdev) <= tol_arr,
                jnp.logical_not(failed),
            ),
            jnp.logical_not(stagnated),
        )

        final_gdev = compute_gdev(final_params)
        final_edf = _compute_penalized_edf(
            y=y,
            Xs=Xs,
            Ps=Ps,
            final_params=final_params,
            final_etas=final_etas,
            obs_weights=w_pos,
            spec=spec,
        )

        clipped = jnp.zeros((), dtype=jnp.float64)
        for k in range(n_params):
            lo, hi = eta_bounds[k] if k < len(eta_bounds) else (-10.0, 10.0)
            eta_k = final_etas[k]
            clipped = clipped + jnp.sum(
                ((eta_k <= lo + 1e-12) | (eta_k >= hi - 1e-12)) & valid_mask
            )
        n_valid_obs = jnp.maximum(jnp.sum(mask_f), 1.0)
        eta_clip_ratio = clipped / (float(n_params) * n_valid_obs)
        return (
            final_params,
            final_etas,
            final_betas,
            final_gdev,
            final_pdev,
            final_edf,
            final_it,
            failed,
            converged_flag,
            eta_clip_ratio,
        )

    _lru_cache_put(
        _COMPILED_PENALIZED_RS_KERNELS, _KERNEL_CACHE_LOCK, key, _penalized_kernel
    )
    return _penalized_kernel


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _normalize_penalties(
    penalties: tuple[jnp.ndarray | None, ...] | None,
    Xs: tuple[jnp.ndarray, ...],
    spec: FamilyJAXSpec,
) -> tuple[jnp.ndarray, ...]:
    """Normalize per-parameter penalty matrices to dense ``[p_k, p_k]`` arrays."""
    n_params = len(spec.param_names)
    if penalties is None:
        return tuple(
            jnp.zeros((Xs[k].shape[1], Xs[k].shape[1]), dtype=jnp.float64)
            for k in range(n_params)
        )
    if len(penalties) != n_params:
        raise ValueError(
            f"Expected {n_params} penalty matrices for spec '{spec.name}', got {len(penalties)}."
        )
    normalized: list[jnp.ndarray] = []
    for k, (x_k, p_raw) in enumerate(zip(Xs, penalties, strict=True)):
        p_k = int(x_k.shape[1])
        if p_raw is None:
            normalized.append(jnp.zeros((p_k, p_k), dtype=jnp.float64))
        else:
            p_arr = jnp.asarray(p_raw, dtype=jnp.float64)
            if p_arr.shape != (p_k, p_k):
                raise ValueError(
                    f"Penalty matrix for '{spec.param_names[k]}' has shape {p_arr.shape}, expected {(p_k, p_k)}."
                )
            normalized.append(p_arr)
    return tuple(normalized)


def _prepare_rs_inputs(
    y: jnp.ndarray,
    Xs: tuple,
    init_params: jnp.ndarray | None,
    init_etas: jnp.ndarray | None,
    obs_weights: jnp.ndarray | None,
    spec: FamilyJAXSpec | None,
) -> tuple[jnp.ndarray, tuple[jnp.ndarray, ...], jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    if spec is None:
        raise ValueError("spec must be provided.")

    y_arr = jnp.asarray(y, dtype=jnp.float64)
    n_params = len(spec.param_names)
    n_obs = y_arr.shape[0]

    if obs_weights is None:
        w_arr = jnp.ones(n_obs, dtype=jnp.float64)
    else:
        w_arr = jnp.asarray(obs_weights, dtype=jnp.float64)

    if init_etas is None:
        init_etas_arr = _default_init_etas(y_arr, spec, obs_weights=w_arr)
    else:
        init_etas_arr = jnp.asarray(init_etas, dtype=jnp.float64)

    if init_params is None:
        init_params_arr = jnp.stack(
            [spec.link_inv_fns[k](init_etas_arr[k]) for k in range(n_params)]
        )
    else:
        init_params_arr = jnp.asarray(init_params, dtype=jnp.float64)

    if len(Xs) != n_params:
        raise ValueError(
            f"Expected {n_params} design matrices for spec '{spec.name}', "
            f"got {len(Xs)}."
        )
    if init_params_arr.shape[0] != n_params:
        raise ValueError(
            f"init_params.shape[0]={init_params_arr.shape[0]} != n_params={n_params}."
        )

    Xs_jax = tuple(jnp.asarray(X, dtype=jnp.float64) for X in Xs)
    return y_arr, Xs_jax, init_params_arr, init_etas_arr, w_arr


def jax_rs_fit_penalized_core(
    y: jnp.ndarray,
    Xs: tuple,
    penalties: tuple[jnp.ndarray | None, ...] | None = None,
    init_params: jnp.ndarray | None = None,
    init_etas: jnp.ndarray | None = None,
    obs_weights: jnp.ndarray | None = None,
    spec: FamilyJAXSpec | None = None,
    max_outer: int = 20,
    max_inner: int = 1,
    tol: float = 1e-4,
    eta_clip_scale: float = 3.0,
) -> PenalizedJaxRSResult:
    """Fit a penalised GAMLSS model using the JAX-native RS algorithm."""
    del eta_clip_scale
    y_arr, Xs_jax, init_params_arr, init_etas_arr, w_arr = _prepare_rs_inputs(
        y, Xs, init_params, init_etas, obs_weights, spec
    )
    assert spec is not None
    n_params = len(spec.param_names)
    Ps_jax = _normalize_penalties(penalties, Xs_jax, spec)
    kernel = _get_compiled_penalized_rs_kernel(
        spec, n_params, int(max_outer), int(max_inner)
    )
    (
        final_params,
        final_etas,
        betas_tuple,
        final_gdev,
        final_pdev,
        final_edf,
        final_it,
        failed,
        converged_flag,
        eta_clip_ratio,
    ) = kernel(
        y_arr,
        Xs_jax,
        Ps_jax,
        init_params_arr,
        init_etas_arr,
        w_arr,
        jnp.asarray(tol, dtype=jnp.float64),
    )

    return PenalizedJaxRSResult(
        params=final_params,
        etas=final_etas,
        betas=list(betas_tuple),
        g_dev=float(final_gdev),
        p_dev=float(final_pdev),
        edf=float(final_edf),
        iterations=int(final_it),
        converged=bool(converged_flag) and (not bool(failed)),
        eta_clip_ratio=float(eta_clip_ratio),
    )


def jax_rs_fit_core(
    y: jnp.ndarray,
    Xs: tuple,
    init_params: jnp.ndarray | None = None,
    init_etas: jnp.ndarray | None = None,
    obs_weights: jnp.ndarray | None = None,
    spec: FamilyJAXSpec | None = None,
    max_outer: int = 20,
    max_inner: int = 1,
    tol: float = 1e-4,
    eta_clip_scale: float = 3.0,
    penalties: tuple[jnp.ndarray | None, ...] | None = None,
) -> JaxRSResult:
    """Fit a GAMLSS model using the JAX-native RS algorithm.

    This function compiles the entire fitting loop to XLA and runs it
    on the available device (CPU/GPU/TPU) without host-device round-trips.

    Parameters
    ----------
    y : jnp.ndarray, shape [n]
        Response variable.
    Xs : tuple of jnp.ndarray
        Design matrices, one per estimable parameter.  ``Xs[k]`` has shape
        ``[n, p_k]``.  Must be in the same order as ``spec.param_names``.
    init_params : jnp.ndarray, shape [n_params, n]
        Initial parameter values.  Row ``k`` corresponds to
        ``spec.param_names[k]``.
    init_etas : jnp.ndarray, shape [n_params, n]
        Initial linear predictors (``g(init_params[k])``).
    obs_weights : jnp.ndarray, shape [n]
        Observation weights (use ``jnp.ones(n)`` for unweighted).
    spec : FamilyJAXSpec
        Family specification from ``jax_family_specs.get_jax_spec``.
    max_outer : int, default 20
        Maximum outer RS iterations.
    max_inner : int, default 1
        Fixed inner IRLS iterations per parameter per outer step.
        The default intentionally matches the stable RS update cadence;
        larger values can oscillate for some families.
    tol : float, default 1e-4
        Convergence tolerance on absolute change in global deviance.
    penalties : tuple of array or None, optional
        Optional quadratic penalty matrices ``P_k`` per parameter. When
        supplied, fits with :func:`jax_rs_fit_penalized_core` and returns the
        matching :class:`JaxRSResult` view.

    Returns
    -------
    JaxRSResult
        Named tuple with ``params``, ``etas``, ``betas``, ``g_dev``,
        ``iterations``, ``converged``.

    Notes
    -----
    The first call triggers JIT compilation (cold time).  Subsequent calls
    with the same shapes and ``spec`` reuse the compiled XLA computation
    (warm time).

    For families not in ``supported_families()``, use ``method='RS'``
    (the NumPy-based path) instead.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from omnilss.algorithms.jax_family_specs import get_jax_spec
    >>> from omnilss.algorithms.jax_rs_core import jax_rs_fit_core
    >>>
    >>> spec = get_jax_spec("NO")
    >>> n = 1000
    >>> y = jnp.array(...)          # [n]
    >>> X = jnp.ones((n, 1))        # intercept-only
    >>> Xs = (X, X)                 # one per parameter (mu, sigma)
    >>> init_params = jnp.stack([jnp.full(n, y.mean()),
    ...                           jnp.full(n, y.std())])
    >>> init_etas = jnp.stack([spec.link_fns[0](init_params[0]),
    ...                         spec.link_fns[1](init_params[1])])
    >>> result = jax_rs_fit_core(y, Xs, init_params, init_etas,
    ...                          jnp.ones(n), spec)
    >>> print(result.g_dev)
    """
    if penalties is not None:
        pen_res = jax_rs_fit_penalized_core(
            y=y,
            Xs=Xs,
            penalties=penalties,
            init_params=init_params,
            init_etas=init_etas,
            obs_weights=obs_weights,
            spec=spec,
            max_outer=max_outer,
            max_inner=max_inner,
            tol=tol,
            eta_clip_scale=eta_clip_scale,
        )
        return JaxRSResult(
            params=pen_res.params,
            etas=pen_res.etas,
            betas=pen_res.betas,
            g_dev=pen_res.g_dev,
            iterations=pen_res.iterations,
            converged=pen_res.converged,
            eta_clip_ratio=pen_res.eta_clip_ratio,
        )

    y_arr, Xs_jax, init_params_arr, init_etas_arr, w_arr = _prepare_rs_inputs(
        y, Xs, init_params, init_etas, obs_weights, spec
    )
    assert spec is not None
    n_params = len(spec.param_names)

    # Module-level cached kernel entrypoint
    kernel = _get_compiled_rs_kernel(spec, n_params, int(max_outer), int(max_inner))
    (
        final_params,
        final_etas,
        betas_tuple,
        final_gdev,
        final_it,
        failed,
        converged_flag,
        eta_clip_ratio,
    ) = kernel(
        y_arr,
        Xs_jax,
        init_params_arr,
        init_etas_arr,
        w_arr,
        jnp.asarray(tol, dtype=jnp.float64),
    )

    return JaxRSResult(
        params=final_params,
        etas=final_etas,
        betas=list(betas_tuple),
        g_dev=float(final_gdev),
        iterations=int(final_it),
        converged=bool(converged_flag) and (not bool(failed)),
        eta_clip_ratio=float(eta_clip_ratio),
    )


class PenalizedAutoLambdaResult(NamedTuple):
    """Return value from :func:`jax_rs_fit_penalized_auto_lambda`."""

    params: jnp.ndarray
    etas: jnp.ndarray
    betas: list
    lambdas: list[float]
    g_dev: float
    p_dev: float
    edf: float
    outer_lambda_iters: int
    iterations: int
    converged: bool


_COMPILED_AUTO_LAMBDA_KERNELS: OrderedDict[tuple, object] = OrderedDict()


def _get_compiled_auto_lambda_kernel(
    spec: FamilyJAXSpec,
    n_params: int,
    max_outer: int,
    max_inner: int,
    max_lambda_iters: int,
    slice_meta: tuple[tuple[bool, int, int, int], ...],
):
    """Cached XLA-compiled Fellner-Schall penalized RS + smoothing-parameter solver."""
    key = (
        spec.name,
        tuple(spec.param_names),
        id(spec.loglik_fn),
        int(n_params),
        int(max_outer),
        int(max_inner),
        int(max_lambda_iters),
        slice_meta,
    )
    cached = _lru_cache_get(_COMPILED_AUTO_LAMBDA_KERNELS, _KERNEL_CACHE_LOCK, key)
    if cached is not None:
        return cached

    pen_kernel = _get_compiled_penalized_rs_kernel(spec, n_params, max_outer, max_inner)

    @jax.jit
    def _auto_lam_kernel(
        y,
        Xs,
        base_Ps,
        init_lambdas,
        init_params,
        init_etas,
        obs_weights,
        tol_arr,
        lam_tol_arr,
    ):
        w_pos = jnp.maximum(obs_weights, 0.0)

        # Initial RS solve at init_lambdas so outer loop starts on the IRLS manifold
        init_Ps = tuple(
            (init_lambdas[k] if slice_meta[k][0] else 0.0) * base_Ps[k]
            for k in range(n_params)
        )
        (
            p0,
            e0,
            b0,
            g0,
            pd0,
            edf0,
            it0,
            failed0,
            conv0,
            _clip0,
        ) = pen_kernel(y, Xs, init_Ps, init_params, init_etas, w_pos, tol_arr)

        init_state = (
            init_lambdas,
            p0,
            e0,
            b0,
            g0,
            pd0,
            edf0,
            it0.astype(jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(False),
            conv0,
            failed0,
        )

        def cond_fn(st):
            _lam, _p, _e, _b, _g, _pd, _edf, _rsit, lam_it, lam_conv, _conv, failed = st
            return (
                (lam_it < max_lambda_iters)
                & jnp.logical_not(lam_conv)
                & jnp.logical_not(failed)
            )

        def body_fn(st):
            lambdas, params, etas, betas, _g, _pd, _edf, tot_it, lam_it, _lc, _c, _f = (
                st
            )
            Ps_cur = tuple(
                (lambdas[k] if slice_meta[k][0] else 0.0) * base_Ps[k]
                for k in range(n_params)
            )
            new_lam_list = []
            max_dlog = jnp.zeros((), dtype=jnp.float64)

            for k in range(n_params):
                active_k, s_col, e_col, null_dim_k = slice_meta[k]
                if not active_k:
                    new_lam_list.append(lambdas[k])
                    continue
                p_k = int(Xs[k].shape[1])
                W_k, z_k = _compute_irls_working_system(
                    y=y,
                    eta_c=etas[k],
                    params_c=params,
                    obs_weights=w_pos,
                    score_fn=spec.score_fns[k],
                    hessian_fn=spec.hessian_fns[k],
                    link_deriv=spec.link_deriv_fns[k],
                    n_params=n_params,
                )
                XtWX_k = (Xs[k] * W_k[:, None]).T @ Xs[k]
                A_k = XtWX_k + Ps_cur[k] + 1e-8 * jnp.eye(p_k, dtype=jnp.float64)
                hat_k = jnp.linalg.solve(A_k, XtWX_k)
                edf_k = jnp.clip(
                    jnp.trace(hat_k[s_col:e_col, s_col:e_col]),
                    0.0,
                    float(e_col - s_col),
                )

                resid_k = z_k - etas[k]
                n_eff_k = jnp.maximum(jnp.sum(W_k > 0.0), 1.0)
                sig2_k = jnp.maximum(
                    jnp.sum(W_k * jnp.square(resid_k))
                    / jnp.maximum(n_eff_k - edf_k, 1.0),
                    1e-10,
                )
                pen_quad_k = jnp.maximum(betas[k] @ (base_Ps[k] @ betas[k]), 0.0)
                tau2_k = jnp.maximum(
                    pen_quad_k / jnp.maximum(edf_k - float(null_dim_k), 1e-2),
                    1e-7,
                )
                lam_next_k = jnp.clip(sig2_k / tau2_k, 1e-7, 1e7)
                lam_next_k = jnp.where(jnp.isfinite(lam_next_k), lam_next_k, lambdas[k])
                dlog_k = jnp.abs(
                    jnp.log(lam_next_k) - jnp.log(jnp.maximum(lambdas[k], 1e-12))
                )
                max_dlog = jnp.maximum(max_dlog, dlog_k)
                new_lam_list.append(lam_next_k)

            next_lambdas = jnp.stack(new_lam_list, axis=0)
            Ps_next = tuple(
                (next_lambdas[k] if slice_meta[k][0] else 0.0) * base_Ps[k]
                for k in range(n_params)
            )
            p_n, e_n, b_n, g_n, pd_n, edf_n, it_n, failed_n, conv_n, _clip_n = (
                pen_kernel(y, Xs, Ps_next, params, etas, w_pos, tol_arr)
            )
            lam_conv = max_dlog <= lam_tol_arr
            return (
                next_lambdas,
                p_n,
                e_n,
                b_n,
                g_n,
                pd_n,
                edf_n,
                tot_it + it_n.astype(jnp.int32),
                lam_it + 1,
                lam_conv,
                conv_n,
                failed_n,
            )

        return jax.lax.while_loop(cond_fn, body_fn, init_state)

    _lru_cache_put(
        _COMPILED_AUTO_LAMBDA_KERNELS, _KERNEL_CACHE_LOCK, key, _auto_lam_kernel
    )
    return _auto_lam_kernel


def jax_rs_fit_penalized_auto_lambda(
    y: jnp.ndarray,
    Xs: tuple,
    base_penalties: tuple[jnp.ndarray | None, ...],
    smooth_slices: tuple[tuple[int, int, int] | None, ...] | None = None,
    spec: FamilyJAXSpec | None = None,
    *,
    init_lambdas: tuple[float, ...] | jnp.ndarray | None = None,
    max_lambda_iters: int = 8,
    max_outer: int = 20,
    max_inner: int = 1,
    tol: float = 1e-4,
    lambda_tol: float = 1e-3,
    obs_weights: jnp.ndarray | None = None,
) -> PenalizedAutoLambdaResult:
    """Fit a penalized GAMLSS model in pure XLA with Fellner-Schall automatic lambda selection."""
    if spec is None:
        raise ValueError("spec must be provided.")
    y_arr, Xs_jax, init_params_arr, init_etas_arr, w_arr = _prepare_rs_inputs(
        y, Xs, None, None, obs_weights, spec
    )
    n_params = len(spec.param_names)
    base_Ps = _normalize_penalties(base_penalties, Xs_jax, spec)

    meta_list: list[tuple[bool, int, int, int]] = []
    for k in range(n_params):
        p_k = int(Xs_jax[k].shape[1])
        if (
            smooth_slices is not None
            and k < len(smooth_slices)
            and smooth_slices[k] is not None
        ):
            s_col, e_col, ndim = smooth_slices[k]
            meta_list.append((True, int(s_col), int(e_col), int(ndim)))
        else:
            P_np = np.asarray(base_Ps[k], dtype=np.float64)
            active_k = bool(np.any(P_np != 0.0))
            if active_k:
                eig_P = np.linalg.eigvalsh(0.5 * (P_np + P_np.T))
                largest = float(np.max(np.abs(eig_P))) if eig_P.size else 0.0
                rank_P = (
                    int(np.count_nonzero(eig_P > largest * 1e-10)) if largest > 0 else 0
                )
                ndim = max(p_k - rank_P, 0)
            else:
                ndim = 0
            meta_list.append((active_k, 0, p_k, ndim))
    slice_meta = tuple(meta_list)

    if init_lambdas is None:
        init_lam_arr = jnp.ones((n_params,), dtype=jnp.float64)
    else:
        init_lam_arr = jnp.asarray(init_lambdas, dtype=jnp.float64)

    kernel = _get_compiled_auto_lambda_kernel(
        spec,
        n_params,
        int(max_outer),
        int(max_inner),
        int(max_lambda_iters),
        slice_meta,
    )
    (
        final_lambdas,
        final_params,
        final_etas,
        final_betas,
        final_gdev,
        final_pdev,
        final_edf,
        total_rs_it,
        lam_iters,
        _lam_conv,
        conv_flag,
        failed_flag,
    ) = kernel(
        y_arr,
        Xs_jax,
        base_Ps,
        init_lam_arr,
        init_params_arr,
        init_etas_arr,
        w_arr,
        jnp.asarray(tol, dtype=jnp.float64),
        jnp.asarray(lambda_tol, dtype=jnp.float64),
    )

    return PenalizedAutoLambdaResult(
        params=final_params,
        etas=final_etas,
        betas=list(final_betas),
        lambdas=[float(v) for v in np.asarray(final_lambdas, dtype=np.float64)],
        g_dev=float(final_gdev),
        p_dev=float(final_pdev),
        edf=float(final_edf),
        outer_lambda_iters=int(lam_iters),
        iterations=int(total_rs_it),
        converged=bool(conv_flag) and (not bool(failed_flag)),
    )


__all__ = [
    "JaxRSResult",
    "PenalizedAutoLambdaResult",
    "PenalizedJaxRSResult",
    "_compute_penalized_edf",
    "_default_init_etas",
    "_irls_step_inline",
    "_irls_step_penalized_inline",
    "jax_rs_fit_core",
    "jax_rs_fit_penalized_auto_lambda",
    "jax_rs_fit_penalized_core",
]
