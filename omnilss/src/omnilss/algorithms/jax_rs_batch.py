# SPDX-License-Identifier: GPL-3.0-or-later
"""Batched entry points for JAX-native RS fitting.

Provides vectorized (`jax.vmap`), chunked (`jax.lax.scan` over `vmap` batches),
penalised, fixed-shape bucketed, and warm-start smoothing-path kernels for
large-scale independent and panel GAMLSS fitting.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import threading
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .jax_family_specs import FamilyJAXSpec, family_to_jax_spec
from .jax_rs_core import (
    _KERNEL_CACHE_MAXSIZE,
    JaxRSResult,
    PenalizedJaxRSResult,
    _compute_penalized_edf,
    _default_init_etas,
    _irls_step_inline,
    _irls_step_penalized_inline,
    _lru_cache_get,
    _lru_cache_put,
    jax_rs_fit_core,
    jax_rs_fit_penalized_core,
)

DEFAULT_BUCKETS: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)

_CRITERION_CODES: dict[str, int] = {
    "GCV": 0,
    "AIC": 1,
    "BIC": 2,
    "GAIC": 3,
}


class BucketedBatchStats(NamedTuple):
    """Summary metrics for a bucket-compiled heterogeneous batch execution."""

    buckets_used: tuple[int, ...]
    bucket_counts: dict[int, int]
    n_models: int
    total_valid_obs: int
    total_padded_obs: int
    padding_efficiency: float
    n_kernel_groups: int


@dataclass
class BatchLambdaPathResult:
    """Result container for warm-started ``vmap(scan)`` smoothing path selection."""

    lambdas: np.ndarray
    criterion: str
    path_g_dev: np.ndarray
    path_p_dev: np.ndarray
    path_edf: np.ndarray
    path_criterion: np.ndarray
    path_iterations: np.ndarray
    path_converged: np.ndarray
    best_indices: np.ndarray
    best_lambdas: np.ndarray
    best_results: list[PenalizedJaxRSResult]


def _is_design_tuple(value: Any) -> bool:
    """Return True when ``value`` looks like one model's design tuple."""
    return (
        isinstance(value, (tuple, list))
        and bool(value)
        and all(
            hasattr(item, "shape") and getattr(item, "ndim", None) == 2
            for item in value
        )
    )


def _normalize_designs(
    Xs_per_model: Any, k_models: int
) -> list[tuple[jnp.ndarray, ...]]:
    """Normalize a broadcast or per-model design specification."""
    if _is_design_tuple(Xs_per_model):
        design = tuple(jnp.asarray(x, dtype=jnp.float64) for x in Xs_per_model)
        return [design for _ in range(k_models)]

    if not isinstance(Xs_per_model, Sequence) or len(Xs_per_model) != k_models:
        raise ValueError(
            "Xs_per_model must be one design tuple broadcast to all models or "
            f"a sequence of {k_models} design tuples."
        )

    designs: list[tuple[jnp.ndarray, ...]] = []
    for idx, design in enumerate(Xs_per_model):
        if not _is_design_tuple(design):
            raise ValueError(f"Xs_per_model[{idx}] is not a valid design tuple.")
        designs.append(tuple(jnp.asarray(x, dtype=jnp.float64) for x in design))
    return designs


def _coerce_family_spec(spec: Any) -> FamilyJAXSpec:
    if isinstance(spec, FamilyJAXSpec):
        return spec
    if hasattr(spec, "g_dev_inc") and hasattr(spec, "parameters"):
        return family_to_jax_spec(spec)
    raise TypeError(
        f"Expected FamilyJAXSpec or FamilyDefinition, got {type(spec).__name__}"
    )


def _normalize_family_specs(family_specs: Any, k_models: int) -> list[FamilyJAXSpec]:
    """Normalize one family spec / FamilyDefinition or one per model."""
    if isinstance(family_specs, FamilyJAXSpec) or (
        hasattr(family_specs, "g_dev_inc") and hasattr(family_specs, "parameters")
    ):
        coerced = _coerce_family_spec(family_specs)
        return [coerced for _ in range(k_models)]
    if not isinstance(family_specs, Sequence) or len(family_specs) != k_models:
        raise ValueError(
            "family_specs must be a FamilyJAXSpec/FamilyDefinition or a sequence of one per model."
        )
    return [_coerce_family_spec(s) for s in family_specs]


def _normalize_weights(obs_weights: Any, ys: jnp.ndarray) -> jnp.ndarray:
    """Normalize observation weights to shape ``[K, n]``."""
    k_models, n_obs = ys.shape
    if obs_weights is None:
        return jnp.ones((k_models, n_obs), dtype=jnp.float64)

    weights = jnp.asarray(obs_weights, dtype=jnp.float64)
    if weights.ndim == 1:
        if weights.shape[0] != n_obs:
            raise ValueError(f"obs_weights length {weights.shape[0]} != n={n_obs}.")
        return jnp.broadcast_to(weights[None, :], (k_models, n_obs))
    if weights.ndim == 2 and weights.shape == (k_models, n_obs):
        return weights
    raise ValueError(
        "obs_weights must be None, shape [n], or shape [K, n]; "
        f"got shape {weights.shape}."
    )


def _is_penalty_tuple(value: Any, n_params: int) -> bool:
    return (
        isinstance(value, (tuple, list))
        and len(value) == n_params
        and all(
            item is None or (hasattr(item, "ndim") and getattr(item, "ndim", None) == 2)
            for item in value
        )
    )


def _normalize_penalties_per_model(
    penalties: Any,
    designs: Sequence[tuple[jnp.ndarray, ...]],
    specs: Sequence[FamilyJAXSpec],
) -> list[tuple[jnp.ndarray | None, ...] | None]:
    """Normalize optional penalties to a list of per-model penalty tuples."""
    k_models = len(designs)
    if penalties is None:
        return [None] * k_models

    first_n_params = len(specs[0].param_names)
    if _is_penalty_tuple(penalties, first_n_params) and (
        k_models != first_n_params
        or any(item is None for item in penalties)
        or (hasattr(penalties[0], "shape") and penalties[0].ndim == 2)
    ):
        # Distinguishes a broadcast (P_0, P_1, ...) tuple from a K-list of tuples.
        if all(
            item is None or (hasattr(item, "ndim") and int(getattr(item, "ndim")) == 2)
            for item in penalties
        ):
            return [tuple(penalties) for _ in range(k_models)]

    if not isinstance(penalties, Sequence) or len(penalties) != k_models:
        raise ValueError(
            f"penalties must be None, a broadcast tuple, or a sequence of {k_models} penalty tuples."
        )

    out: list[tuple[jnp.ndarray | None, ...] | None] = []
    for idx, pen in enumerate(penalties):
        if pen is None:
            out.append(None)
            continue
        n_params = len(specs[idx].param_names)
        if not isinstance(pen, (tuple, list)) or len(pen) != n_params:
            raise ValueError(
                f"penalties[{idx}] must have {n_params} entries for family {specs[idx].name}."
            )
        out.append(tuple(pen))
    return out


def _coerce_dense_penalty_tuple(
    pen_raw: tuple[Any, ...] | None,
    design: tuple[jnp.ndarray, ...],
) -> tuple[jnp.ndarray, ...]:
    """Convert None entries in one model's penalty tuple to zero ``[p_k, p_k]`` matrices."""
    dense: list[jnp.ndarray] = []
    for k, x_mat in enumerate(design):
        p_k = int(x_mat.shape[1])
        p_item = None if pen_raw is None else pen_raw[k]
        if p_item is None:
            dense.append(jnp.zeros((p_k, p_k), dtype=jnp.float64))
        else:
            p_arr = jnp.asarray(p_item, dtype=jnp.float64)
            if p_arr.shape != (p_k, p_k):
                raise ValueError(
                    f"Penalty matrix for param {k} has shape {p_arr.shape}, expected {(p_k, p_k)}."
                )
            dense.append(p_arr)
    return tuple(dense)


def _normalize_init_etas_batch(
    init_etas: Any,
    y_batch: jnp.ndarray,
    weight_batch: jnp.ndarray,
    spec: FamilyJAXSpec,
    indices: Sequence[int] | None = None,
) -> jnp.ndarray:
    """Resolve ``init_etas`` into shape ``[len(indices), n_params, n_obs]``."""
    n_params = len(spec.param_names)
    k_group, n_obs = y_batch.shape
    if init_etas is None:
        return _compute_default_init_etas_batch(y_batch, weight_batch, spec)

    arr = jnp.asarray(init_etas, dtype=jnp.float64)
    if arr.ndim == 2:
        if arr.shape != (n_params, n_obs):
            raise ValueError(
                f"init_etas shape {arr.shape} != expected {(n_params, n_obs)}."
            )
        return jnp.broadcast_to(arr[None, :, :], (k_group, n_params, n_obs))
    if arr.ndim == 3:
        sub = arr[jnp.asarray(indices)] if indices is not None else arr
        if sub.shape != (k_group, n_params, n_obs):
            raise ValueError(
                f"init_etas slice shape {sub.shape} != expected {(k_group, n_params, n_obs)}."
            )
        return sub
    raise ValueError(
        f"init_etas must have shape [n_params, n] or [K, n_params, n], got {arr.shape}."
    )


def _validate_batch_inputs(
    ys: jnp.ndarray,
    designs: Sequence[tuple[jnp.ndarray, ...]],
    specs: Sequence[FamilyJAXSpec],
) -> None:
    """Validate batch dimensions before fitting."""
    _, n_obs = ys.shape
    for idx, (design, spec) in enumerate(zip(designs, specs, strict=True)):
        if len(design) != len(spec.param_names):
            raise ValueError(
                f"Model {idx} expected {len(spec.param_names)} design matrices for "
                f"family {spec.name}, got {len(design)}."
            )
        for param_idx, x_mat in enumerate(design):
            if x_mat.shape[0] != n_obs:
                raise ValueError(
                    f"Model {idx} design {param_idx} has n={x_mat.shape[0]}, "
                    f"expected {n_obs}."
                )


def _same_design_shapes(
    designs: Sequence[tuple[jnp.ndarray, ...]], indices: Sequence[int]
) -> bool:
    """Return True when a group can share one vmapped XLA program."""
    if not indices:
        return False
    reference = tuple(x.shape for x in designs[indices[0]])
    return all(tuple(x.shape for x in designs[idx]) == reference for idx in indices)


# ---------------------------------------------------------------------------
# Vectorized initialization & single-model traced solvers
# ---------------------------------------------------------------------------

_BATCH_CACHE_LOCK = threading.Lock()
_DEFAULT_INIT_KERNELS: OrderedDict[tuple, object] = OrderedDict()


def _compute_default_init_etas_batch(
    y_batch: jnp.ndarray, weight_batch: jnp.ndarray, spec: FamilyJAXSpec
) -> jnp.ndarray:
    key = (spec.name, tuple(spec.param_names), spec.init_etas)
    fn = _lru_cache_get(_DEFAULT_INIT_KERNELS, _BATCH_CACHE_LOCK, key)
    if fn is None:

        @jax.jit
        def _init_fn(ys_b, ws_b):
            return jax.vmap(
                lambda y_i, w_i: _default_init_etas(y_i, spec, obs_weights=w_i)
            )(ys_b, ws_b)

        fn = _init_fn
        _lru_cache_put(
            _DEFAULT_INIT_KERNELS, _BATCH_CACHE_LOCK, key, fn, _KERNEL_CACHE_MAXSIZE
        )
    return fn(y_batch, weight_batch)


def _make_single_fit_fn(
    spec: FamilyJAXSpec,
    n_params: int,
    max_outer: int,
    max_inner: int,
    *,
    penalized: bool,
):
    """Build a pure single-model RS function shared by batch vmap & scan paths."""
    loglik_fn = spec.loglik_fn
    score_fns = spec.score_fns
    hessian_fns = spec.hessian_fns
    link_fns = spec.link_fns
    link_inv_fns = spec.link_inv_fns
    link_deriv_fns = spec.link_deriv_fns
    eta_bounds = spec.eta_bounds

    def _run_single(y, obs_weights, Xs, Ps, init_etas, tol_arr):
        valid_mask = obs_weights > 0.0
        mask_f = jnp.where(valid_mask, 1.0, 0.0)
        w_pos = jnp.maximum(obs_weights, 0.0)
        init_params = jnp.stack(
            [link_inv_fns[k](init_etas[k]) for k in range(n_params)]
        )

        def compute_gdev(params):
            param_list = [params[k] for k in range(n_params)]
            ll = loglik_fn(y, *param_list)
            ll = jnp.where(jnp.isfinite(ll), ll, jnp.nan)
            return -2.0 * jnp.sum(w_pos * ll)

        if not penalized:
            init_gdev = compute_gdev(init_params)
            init_failed = jnp.logical_not(jnp.isfinite(init_gdev))
            init_state = (
                init_params,
                init_etas,
                init_gdev,
                init_gdev + 1.0,
                jnp.array(0, dtype=jnp.int32),
                init_failed,
            )

            def cond_fn(state):
                _, _, g_dev, g_dev_old, it, _failed = state
                not_converged = jnp.abs(g_dev_old - g_dev) > tol_arr
                not_maxed = it < max_outer
                nonfinite = jnp.logical_not(
                    jnp.isfinite(g_dev) & jnp.isfinite(g_dev_old)
                )
                return jnp.logical_and(
                    jnp.logical_and(not_converged, not_maxed),
                    jnp.logical_not(nonfinite),
                )

            def body_fn(state):
                params, etas, g_dev, _, it, _failed = state
                new_params = params
                new_etas = etas

                for k in range(n_params):
                    eta_lo, eta_hi = (
                        eta_bounds[k] if k < len(eta_bounds) else (-10.0, 10.0)
                    )
                    old_params_k = new_params
                    old_etas_k = new_etas
                    old_gdev_k = compute_gdev(old_params_k)

                    eta_k_new, candidate_params = _irls_step_inline(
                        y=y,
                        X_k=Xs[k],
                        eta_k=old_etas_k[k],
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

                    new_params, new_etas = jax.lax.cond(
                        gdev_accept > old_gdev_k + 1e-6,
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
                    return jax.lax.cond(
                        halved_gdev >= g_dev,
                        lambda _: (params, etas, g_dev),
                        lambda _: (halved_params, halved_etas, halved_gdev),
                        operand=None,
                    )

                final_params, final_etas, final_gdev = jax.lax.cond(
                    new_gdev > g_dev + 1e-6,
                    halve_step,
                    lambda _: (new_params, new_etas, new_gdev),
                    operand=None,
                )
                failed = jnp.logical_not(jnp.isfinite(final_gdev))
                return final_params, final_etas, final_gdev, g_dev, it + 1, failed

            final_params, final_etas, final_gdev, _, final_it, failed = (
                jax.lax.while_loop(cond_fn, body_fn, init_state)
            )
            betas = tuple(
                jnp.linalg.lstsq(
                    Xs[k] * mask_f[:, None], final_etas[k] * mask_f, rcond=None
                )[0]
                for k in range(n_params)
            )
            clipped = jnp.zeros((), dtype=final_etas[0].dtype)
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
                jnp.logical_and(final_it < max_outer, jnp.logical_not(failed)),
                eta_clip_ratio,
            )

        # Penalised path
        def compute_penalty_quad(betas_t):
            quad = jnp.zeros((), dtype=jnp.float64)
            for k in range(n_params):
                quad = quad + betas_t[k] @ (Ps[k] @ betas_t[k])
            return quad

        init_betas = tuple(
            jnp.linalg.lstsq(
                Xs[k] * mask_f[:, None], init_etas[k] * mask_f, rcond=None
            )[0]
            for k in range(n_params)
        )
        init_pdev = compute_gdev(init_params) + compute_penalty_quad(init_betas)
        init_failed = jnp.logical_not(jnp.isfinite(init_pdev))
        init_state = (
            init_params,
            init_etas,
            init_betas,
            init_pdev,
            init_pdev + 1.0,
            jnp.array(0, dtype=jnp.int32),
            init_failed,
        )

        def pen_cond_fn(state):
            _, _, _, p_dev, p_dev_old, it, _failed = state
            not_converged = jnp.abs(p_dev_old - p_dev) > tol_arr
            not_maxed = it < max_outer
            nonfinite = jnp.logical_not(jnp.isfinite(p_dev) & jnp.isfinite(p_dev_old))
            return jnp.logical_and(
                jnp.logical_and(not_converged, not_maxed),
                jnp.logical_not(nonfinite),
            )

        def pen_body_fn(state):
            params, etas, betas, p_dev, _, it, _failed = state
            new_params = params
            new_etas = etas
            new_betas = betas

            for k in range(n_params):
                eta_lo, eta_hi = eta_bounds[k] if k < len(eta_bounds) else (-10.0, 10.0)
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

                new_params, new_etas, new_betas = jax.lax.cond(
                    pdev_acc > old_pdev_k + 1e-6,
                    lambda _: (old_params_k, old_etas_k, old_betas_k),
                    lambda _: (
                        params_acc,
                        old_etas_k.at[k].set(eta_acc),
                        old_betas_k[:k] + (beta_acc,) + old_betas_k[k + 1 :],
                    ),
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
                return jax.lax.cond(
                    halved_pdev >= p_dev,
                    lambda _: (params, etas, betas, p_dev),
                    lambda _: (halved_params, halved_etas, halved_betas, halved_pdev),
                    operand=None,
                )

            final_params, final_etas, final_betas, final_pdev = jax.lax.cond(
                new_pdev > p_dev + 1e-6,
                halve_step,
                lambda _: (new_params, new_etas, new_betas, new_pdev),
                operand=None,
            )
            failed = jnp.logical_not(jnp.isfinite(final_pdev))
            return (
                final_params,
                final_etas,
                final_betas,
                final_pdev,
                p_dev,
                it + 1,
                failed,
            )

        (
            final_params,
            final_etas,
            final_betas,
            final_pdev,
            _,
            final_it,
            failed,
        ) = jax.lax.while_loop(pen_cond_fn, pen_body_fn, init_state)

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
        clipped = jnp.zeros((), dtype=final_etas[0].dtype)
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
            jnp.logical_and(final_it < max_outer, jnp.logical_not(failed)),
            eta_clip_ratio,
        )

    return _run_single


# Preserve exact 6-tuple cache key in _COMPILED_BATCH_RS_KERNELS for contract tests
_COMPILED_BATCH_RS_KERNELS: OrderedDict[tuple, object] = OrderedDict()
_COMPILED_PENALIZED_BATCH_KERNELS: OrderedDict[tuple, object] = OrderedDict()
_COMPILED_CHUNKED_KERNELS: OrderedDict[int, object] = OrderedDict()
_COMPILED_LAMBDA_PATH_KERNELS: OrderedDict[tuple, object] = OrderedDict()


def _get_compiled_batch_kernel(
    spec: FamilyJAXSpec,
    n_params: int,
    max_outer: int,
    max_inner: int,
):
    """Module-level cached vmapped JIT kernel for same-family/same-shape batches."""
    key = (
        spec.name,
        tuple(spec.param_names),
        id(spec.loglik_fn),
        int(n_params),
        int(max_outer),
        int(max_inner),
    )
    cached = _lru_cache_get(_COMPILED_BATCH_RS_KERNELS, _BATCH_CACHE_LOCK, key)
    if cached is not None:
        return cached

    single_fit = _make_single_fit_fn(
        spec, n_params, int(max_outer), int(max_inner), penalized=False
    )

    @jax.jit
    def _run_batch(y_batch, weight_batch, Xs_batch, init_etas_batch, tol_arr):
        return jax.vmap(
            lambda y_i, w_i, Xs_i, eta_i: single_fit(
                y_i, w_i, Xs_i, None, eta_i, tol_arr
            ),
            in_axes=(0, 0, tuple(0 for _ in range(n_params)), 0),
        )(y_batch, weight_batch, Xs_batch, init_etas_batch)

    _lru_cache_put(
        _COMPILED_BATCH_RS_KERNELS,
        _BATCH_CACHE_LOCK,
        key,
        _run_batch,
        _KERNEL_CACHE_MAXSIZE,
    )
    return _run_batch


def _get_compiled_penalized_batch_kernel(
    spec: FamilyJAXSpec,
    n_params: int,
    max_outer: int,
    max_inner: int,
):
    """Module-level cached vmapped JIT kernel with heterogeneous per-model penalties."""
    key = (
        spec.name,
        tuple(spec.param_names),
        id(spec.loglik_fn),
        int(n_params),
        int(max_outer),
        int(max_inner),
    )
    cached = _lru_cache_get(_COMPILED_PENALIZED_BATCH_KERNELS, _BATCH_CACHE_LOCK, key)
    if cached is not None:
        return cached

    single_fit = _make_single_fit_fn(
        spec, n_params, int(max_outer), int(max_inner), penalized=True
    )

    @jax.jit
    def _run_penalized_batch(
        y_batch, weight_batch, Xs_batch, Ps_batch, init_etas_batch, tol_arr
    ):
        return jax.vmap(
            lambda y_i, w_i, Xs_i, Ps_i, eta_i: single_fit(
                y_i, w_i, Xs_i, Ps_i, eta_i, tol_arr
            ),
            in_axes=(
                0,
                0,
                tuple(0 for _ in range(n_params)),
                tuple(0 for _ in range(n_params)),
                0,
            ),
        )(y_batch, weight_batch, Xs_batch, Ps_batch, init_etas_batch)

    _lru_cache_put(
        _COMPILED_PENALIZED_BATCH_KERNELS,
        _BATCH_CACHE_LOCK,
        key,
        _run_penalized_batch,
        _KERNEL_CACHE_MAXSIZE,
    )
    return _run_penalized_batch


def _run_chunked_scan_vmap(
    kernel: Any,
    batch_args: tuple[Any, ...],
    k_valid: int,
    chunk_size: int | None,
    tail_args: tuple[Any, ...] = (),
):
    """Execute ``kernel(*batch_args, *tail_args)`` either directly or in fixed ``chunk_size`` scan slices."""
    if chunk_size is None or chunk_size <= 0 or k_valid <= chunk_size:
        return kernel(*batch_args, *tail_args)

    n_chunks = (k_valid + chunk_size - 1) // chunk_size
    pad = n_chunks * chunk_size - k_valid

    def _pad_and_chunk(arr):
        if pad > 0:
            tail = jnp.repeat(arr[-1:], pad, axis=0)
            arr = jnp.concatenate([arr, tail], axis=0)
        return arr.reshape((n_chunks, chunk_size, *arr.shape[1:]))

    chunked_args = jax.tree_util.tree_map(_pad_and_chunk, batch_args)

    chunk_fn = _lru_cache_get(_COMPILED_CHUNKED_KERNELS, _BATCH_CACHE_LOCK, id(kernel))
    if chunk_fn is None:

        @jax.jit
        def _scan_chunks(c_args, t_args):
            def _step(carry, slc):
                return carry, kernel(*slc, *t_args)

            _, stacked = jax.lax.scan(_step, None, c_args)
            return jax.tree_util.tree_map(
                lambda x: x.reshape((-1, *x.shape[2:])), stacked
            )

        chunk_fn = _scan_chunks
        _lru_cache_put(
            _COMPILED_CHUNKED_KERNELS,
            _BATCH_CACHE_LOCK,
            id(kernel),
            chunk_fn,
            _KERNEL_CACHE_MAXSIZE,
        )

    flat_out = chunk_fn(chunked_args, tail_args)
    return jax.tree_util.tree_map(lambda x: x[:k_valid], flat_out)


def _unpack_vmap_results(
    raw_out: tuple,
    k_models: int,
    n_params: int,
    *,
    penalized: bool,
) -> list[JaxRSResult | PenalizedJaxRSResult]:
    if penalized:
        params_b, etas_b, betas_b, gdev_b, pdev_b, edf_b, it_b, conv_b, clip_b = raw_out
        params_np = np.asarray(params_b, dtype=np.float64)
        etas_np = np.asarray(etas_b, dtype=np.float64)
        betas_np = [np.asarray(betas_b[k], dtype=np.float64) for k in range(n_params)]
        gdev_np = np.asarray(gdev_b, dtype=np.float64)
        pdev_np = np.asarray(pdev_b, dtype=np.float64)
        edf_np = np.asarray(edf_b, dtype=np.float64)
        it_np = np.asarray(it_b, dtype=np.int64)
        conv_np = np.asarray(conv_b, dtype=bool)
        clip_np = np.asarray(clip_b, dtype=np.float64)
        return [
            PenalizedJaxRSResult(
                params=jnp.asarray(params_np[i], dtype=jnp.float64),
                etas=jnp.asarray(etas_np[i], dtype=jnp.float64),
                betas=[
                    jnp.asarray(betas_np[k][i], dtype=jnp.float64)
                    for k in range(n_params)
                ],
                g_dev=float(gdev_np[i]),
                p_dev=float(pdev_np[i]),
                edf=float(edf_np[i]),
                iterations=int(it_np[i]),
                converged=bool(conv_np[i]),
                eta_clip_ratio=float(clip_np[i]),
            )
            for i in range(k_models)
        ]

    params_b, etas_b, betas_b, gdev_b, it_b, conv_b, clip_b = raw_out
    params_np = np.asarray(params_b, dtype=np.float64)
    etas_np = np.asarray(etas_b, dtype=np.float64)
    betas_np = [np.asarray(betas_b[k], dtype=np.float64) for k in range(n_params)]
    gdev_np = np.asarray(gdev_b, dtype=np.float64)
    it_np = np.asarray(it_b, dtype=np.int64)
    conv_np = np.asarray(conv_b, dtype=bool)
    clip_np = np.asarray(clip_b, dtype=np.float64)
    return [
        JaxRSResult(
            params=jnp.asarray(params_np[i], dtype=jnp.float64),
            etas=jnp.asarray(etas_np[i], dtype=jnp.float64),
            betas=[
                jnp.asarray(betas_np[k][i], dtype=jnp.float64) for k in range(n_params)
            ],
            g_dev=float(gdev_np[i]),
            iterations=int(it_np[i]),
            converged=bool(conv_np[i]),
            eta_clip_ratio=float(clip_np[i]),
        )
        for i in range(k_models)
    ]


def _vmap_same_family_group(
    ys: jnp.ndarray,
    designs: Sequence[tuple[jnp.ndarray, ...]],
    weights: jnp.ndarray,
    spec: FamilyJAXSpec,
    indices: Sequence[int],
    *,
    penalties: Sequence[tuple[jnp.ndarray | None, ...] | None],
    init_etas: Any,
    chunk_size: int | None,
    max_outer: int,
    max_inner: int,
    tol: float,
    force_penalized_output: bool = False,
) -> list[JaxRSResult | PenalizedJaxRSResult]:
    """Fit a same-family/same-shape batch with a cached ``jax.vmap`` (or chunked scan) kernel."""
    n_params = len(spec.param_names)
    k_group = len(indices)
    idx_arr = jnp.asarray(indices)
    y_batch = ys[idx_arr]
    weight_batch = weights[idx_arr]
    Xs_batch = tuple(
        jnp.stack([designs[idx][k] for idx in indices]) for k in range(n_params)
    )
    init_etas_batch = _normalize_init_etas_batch(
        init_etas, y_batch, weight_batch, spec, indices=indices
    )
    tol_arr = jnp.asarray(tol, dtype=jnp.float64)

    has_group_penalties = force_penalized_output or any(
        penalties[idx] is not None and any(p is not None for p in penalties[idx] or ())
        for idx in indices
    )

    if has_group_penalties:
        dense_pens = [
            _coerce_dense_penalty_tuple(penalties[idx], designs[idx]) for idx in indices
        ]
        Ps_batch = tuple(
            jnp.stack([dense_pens[local_idx][k] for local_idx in range(k_group)])
            for k in range(n_params)
        )
        kernel = _get_compiled_penalized_batch_kernel(
            spec, n_params, int(max_outer), int(max_inner)
        )
        raw_out = _run_chunked_scan_vmap(
            kernel,
            (y_batch, weight_batch, Xs_batch, Ps_batch, init_etas_batch),
            k_group,
            chunk_size,
            tail_args=(tol_arr,),
        )
        return _unpack_vmap_results(raw_out, k_group, n_params, penalized=True)

    kernel = _get_compiled_batch_kernel(spec, n_params, int(max_outer), int(max_inner))
    raw_out = _run_chunked_scan_vmap(
        kernel,
        (y_batch, weight_batch, Xs_batch, init_etas_batch),
        k_group,
        chunk_size,
        tail_args=(tol_arr,),
    )
    return _unpack_vmap_results(raw_out, k_group, n_params, penalized=False)


def batch_jax_rs_fit(
    ys: jnp.ndarray,
    Xs_per_model: list,
    family_specs: list[FamilyJAXSpec] | FamilyJAXSpec,
    obs_weights: jnp.ndarray | None = None,
    max_outer: int = 20,
    max_inner: int = 1,
    tol: float = 1e-4,
    *,
    penalties: Any = None,
    init_etas: Any = None,
    chunk_size: int | None = None,
    return_penalized: bool = False,
) -> list[JaxRSResult | PenalizedJaxRSResult]:
    """Fit K independent or penalised GAMLSS models with the JAX RS core."""
    ys = jnp.asarray(ys, dtype=jnp.float64)
    if ys.ndim == 1:
        ys = ys[None, :]
    if ys.ndim != 2:
        raise ValueError(f"ys must have shape [K, n] or [n], got {ys.shape}.")

    k_models = ys.shape[0]
    designs = _normalize_designs(Xs_per_model, k_models)
    specs = _normalize_family_specs(family_specs, k_models)
    weights = _normalize_weights(obs_weights, ys)
    _validate_batch_inputs(ys, designs, specs)
    penalties_list = _normalize_penalties_per_model(penalties, designs, specs)

    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for idx, spec in enumerate(specs):
        grouped_indices[spec.name].append(idx)

    results: list[JaxRSResult | PenalizedJaxRSResult | None] = [None] * k_models
    for _family_name, indices in grouped_indices.items():
        if len(indices) > 1 and _same_design_shapes(designs, indices):
            group_results = _vmap_same_family_group(
                ys,
                designs,
                weights,
                specs[indices[0]],
                indices,
                penalties=penalties_list,
                init_etas=init_etas,
                chunk_size=chunk_size,
                max_outer=max_outer,
                max_inner=max_inner,
                tol=tol,
                force_penalized_output=return_penalized,
            )
            for idx, result in zip(indices, group_results, strict=True):
                results[idx] = result
            continue

        for idx in indices:
            init_i = None
            if init_etas is not None:
                arr_i = jnp.asarray(init_etas, dtype=jnp.float64)
                init_i = arr_i if arr_i.ndim == 2 else arr_i[idx]
            pen_i = penalties_list[idx]
            if return_penalized or (
                pen_i is not None and any(p is not None for p in pen_i)
            ):
                results[idx] = jax_rs_fit_penalized_core(
                    y=ys[idx],
                    Xs=designs[idx],
                    penalties=pen_i,
                    init_etas=init_i,
                    obs_weights=weights[idx],
                    spec=specs[idx],
                    max_outer=max_outer,
                    max_inner=max_inner,
                    tol=tol,
                )
            else:
                results[idx] = jax_rs_fit_core(
                    y=ys[idx],
                    Xs=designs[idx],
                    init_etas=init_i,
                    obs_weights=weights[idx],
                    spec=specs[idx],
                    max_outer=max_outer,
                    max_inner=max_inner,
                    tol=tol,
                )

    return [result for result in results if result is not None]


# ---------------------------------------------------------------------------
# Bucketed fixed-shape compilation for variable-length panels
# ---------------------------------------------------------------------------


def _resolve_bucket_size(n_obs: int, sorted_buckets: tuple[int, ...]) -> int:
    for b in sorted_buckets:
        if b >= n_obs:
            return b
    b = sorted_buckets[-1] if sorted_buckets else 16
    while b < n_obs:
        b *= 2
    return b


def batch_jax_rs_fit_bucketed(
    ys_list: Sequence[Any],
    Xs_list: Sequence[tuple[Any, ...]],
    family_specs: list[FamilyJAXSpec] | FamilyJAXSpec,
    *,
    obs_weights_list: Sequence[Any] | None = None,
    penalties_list: Sequence[tuple[Any, ...] | None] | None = None,
    init_etas_list: Sequence[Any | None] | None = None,
    buckets: Sequence[int] | None = None,
    chunk_size: int | None = None,
    max_outer: int = 20,
    max_inner: int = 1,
    tol: float = 1e-4,
    return_stats: bool = False,
    return_penalized: bool = False,
) -> (
    list[JaxRSResult | PenalizedJaxRSResult]
    | tuple[list[JaxRSResult | PenalizedJaxRSResult], BucketedBatchStats]
):
    """Fit heterogeneous-length models via fixed-shape power-of-two padding buckets."""
    k_models = len(ys_list)
    if k_models == 0:
        empty_stats = BucketedBatchStats((), {}, 0, 0, 0, 1.0, 0)
        return ([], empty_stats) if return_stats else []

    if len(Xs_list) != k_models:
        raise ValueError(f"len(Xs_list)={len(Xs_list)} != len(ys_list)={k_models}.")
    specs = _normalize_family_specs(family_specs, k_models)

    sorted_buckets = (
        tuple(sorted({int(b) for b in buckets if int(b) > 0}))
        if buckets is not None
        else DEFAULT_BUCKETS
    )

    bucket_groups: dict[tuple, list[int]] = defaultdict(list)
    lengths: list[int] = []
    bucket_counts: dict[int, int] = defaultdict(int)
    total_valid_obs = 0
    total_padded_obs = 0

    for idx in range(k_models):
        y_i = np.asarray(ys_list[idx], dtype=np.float64)
        n_i = int(y_i.shape[0])
        if n_i == 0:
            raise ValueError(f"Model {idx} has empty response array.")
        lengths.append(n_i)
        design_i = Xs_list[idx]
        if len(design_i) != len(specs[idx].param_names):
            raise ValueError(
                f"Model {idx} expected {len(specs[idx].param_names)} design matrices, got {len(design_i)}."
            )
        p_sig = tuple(int(np.asarray(x).shape[1]) for x in design_i)
        pen_i = None if penalties_list is None else penalties_list[idx]
        has_pen = bool(
            return_penalized
            or (pen_i is not None and any(p is not None for p in pen_i))
        )
        bucket_n = _resolve_bucket_size(n_i, sorted_buckets)
        bucket_counts[bucket_n] += 1
        total_valid_obs += n_i
        total_padded_obs += bucket_n
        bucket_groups[(specs[idx].name, p_sig, has_pen, bucket_n)].append(idx)

    results: list[JaxRSResult | PenalizedJaxRSResult | None] = [None] * k_models

    for (fam_name, p_sig, has_pen, bucket_n), grp_indices in bucket_groups.items():
        del fam_name, p_sig
        spec = specs[grp_indices[0]]
        n_params = len(spec.param_names)
        k_grp = len(grp_indices)

        y_pad_arr = np.empty((k_grp, bucket_n), dtype=np.float64)
        w_pad_arr = np.zeros((k_grp, bucket_n), dtype=np.float64)
        X_pad_lists: list[list[np.ndarray]] = [[] for _ in range(n_params)]
        group_penalties: list[tuple[jnp.ndarray | None, ...] | None] = []

        use_group_init = init_etas_list is not None and all(
            init_etas_list[idx] is not None for idx in grp_indices
        )
        init_etas_pad_arr = (
            np.empty((k_grp, n_params, bucket_n), dtype=np.float64)
            if use_group_init
            else None
        )

        for local_i, idx in enumerate(grp_indices):
            y_i = np.asarray(ys_list[idx], dtype=np.float64)
            n_i = lengths[idx]
            y_pad_arr[local_i, :n_i] = y_i
            if n_i < bucket_n:
                # Pad with y_i[0] so tail values always lie inside distribution support
                y_pad_arr[local_i, n_i:] = y_i[0]

            if obs_weights_list is not None and obs_weights_list[idx] is not None:
                w_i = np.asarray(obs_weights_list[idx], dtype=np.float64)
                w_pad_arr[local_i, :n_i] = w_i
            else:
                w_pad_arr[local_i, :n_i] = 1.0

            for param_k, x_raw in enumerate(Xs_list[idx]):
                x_np = np.asarray(x_raw, dtype=np.float64)
                x_pad = np.zeros((bucket_n, x_np.shape[1]), dtype=np.float64)
                x_pad[:n_i, :] = x_np
                X_pad_lists[param_k].append(x_pad)

            if init_etas_pad_arr is not None:
                eta_raw = np.asarray(init_etas_list[idx], dtype=np.float64)
                init_etas_pad_arr[local_i, :, :n_i] = eta_raw
                if n_i < bucket_n:
                    init_etas_pad_arr[local_i, :, n_i:] = eta_raw[:, :1]

            if has_pen:
                pen_i = None if penalties_list is None else penalties_list[idx]
                group_penalties.append(pen_i)

        Xs_group_jnp = tuple(
            jnp.asarray(np.stack(X_pad_lists[k], axis=0), dtype=jnp.float64)
            for k in range(n_params)
        )
        y_group_jnp = jnp.asarray(y_pad_arr, dtype=jnp.float64)
        w_group_jnp = jnp.asarray(w_pad_arr, dtype=jnp.float64)
        init_etas_jnp = (
            jnp.asarray(init_etas_pad_arr, dtype=jnp.float64)
            if init_etas_pad_arr is not None
            else _compute_default_init_etas_batch(y_group_jnp, w_group_jnp, spec)
        )
        tol_arr = jnp.asarray(tol, dtype=jnp.float64)

        if has_pen:
            dense_pens = [
                _coerce_dense_penalty_tuple(
                    group_penalties[local_i],
                    tuple(Xs_list[grp_indices[local_i]][k] for k in range(n_params)),
                )
                for local_i in range(k_grp)
            ]
            Ps_group_jnp = tuple(
                jnp.stack([dense_pens[local_i][k] for local_i in range(k_grp)])
                for k in range(n_params)
            )
            kernel = _get_compiled_penalized_batch_kernel(
                spec, n_params, int(max_outer), int(max_inner)
            )
            raw_out = _run_chunked_scan_vmap(
                kernel,
                (y_group_jnp, w_group_jnp, Xs_group_jnp, Ps_group_jnp, init_etas_jnp),
                k_grp,
                chunk_size,
                tail_args=(tol_arr,),
            )
            grp_res = _unpack_vmap_results(raw_out, k_grp, n_params, penalized=True)
        else:
            kernel = _get_compiled_batch_kernel(
                spec, n_params, int(max_outer), int(max_inner)
            )
            raw_out = _run_chunked_scan_vmap(
                kernel,
                (y_group_jnp, w_group_jnp, Xs_group_jnp, init_etas_jnp),
                k_grp,
                chunk_size,
                tail_args=(tol_arr,),
            )
            grp_res = _unpack_vmap_results(raw_out, k_grp, n_params, penalized=False)

        for local_i, (orig_idx, r) in enumerate(zip(grp_indices, grp_res, strict=True)):
            del local_i
            n_i = lengths[orig_idx]
            if isinstance(r, PenalizedJaxRSResult):
                results[orig_idx] = PenalizedJaxRSResult(
                    params=r.params[:, :n_i],
                    etas=r.etas[:, :n_i],
                    betas=r.betas,
                    g_dev=r.g_dev,
                    p_dev=r.p_dev,
                    edf=r.edf,
                    iterations=r.iterations,
                    converged=r.converged,
                    eta_clip_ratio=r.eta_clip_ratio,
                )
            else:
                results[orig_idx] = JaxRSResult(
                    params=r.params[:, :n_i],
                    etas=r.etas[:, :n_i],
                    betas=r.betas,
                    g_dev=r.g_dev,
                    iterations=r.iterations,
                    converged=r.converged,
                    eta_clip_ratio=r.eta_clip_ratio,
                )

    final_results = [r for r in results if r is not None]
    if not return_stats:
        return final_results

    stats = BucketedBatchStats(
        buckets_used=tuple(sorted(bucket_counts)),
        bucket_counts=dict(sorted(bucket_counts.items())),
        n_models=k_models,
        total_valid_obs=total_valid_obs,
        total_padded_obs=total_padded_obs,
        padding_efficiency=(
            float(total_valid_obs) / float(total_padded_obs)
            if total_padded_obs > 0
            else 1.0
        ),
        n_kernel_groups=len(bucket_groups),
    )
    return final_results, stats


# ---------------------------------------------------------------------------
# Warm-started smoothing lambda path selection via vmap(jax.lax.scan)
# ---------------------------------------------------------------------------


def _get_compiled_lambda_path_kernel(
    spec: FamilyJAXSpec,
    n_params: int,
    max_outer: int,
    max_inner: int,
    criterion_code: int,
    gaic_k: float,
):
    """Module-level cached ``jax.vmap(jax.lax.scan)`` smoothing path kernel."""
    key = (
        spec.name,
        tuple(spec.param_names),
        id(spec.loglik_fn),
        int(n_params),
        int(max_outer),
        int(max_inner),
        int(criterion_code),
        float(gaic_k),
    )
    cached = _lru_cache_get(_COMPILED_LAMBDA_PATH_KERNELS, _BATCH_CACHE_LOCK, key)
    if cached is not None:
        return cached

    single_pen_fit = _make_single_fit_fn(
        spec, n_params, int(max_outer), int(max_inner), penalized=True
    )

    def _score_criterion(gdev, edf, n_eff):
        if criterion_code == 1:  # AIC
            score = gdev + 2.0 * edf
        elif criterion_code == 2:  # BIC
            score = gdev + jnp.log(jnp.maximum(n_eff, 2.0)) * edf
        elif criterion_code == 3:  # GAIC
            score = gdev + float(gaic_k) * edf
        else:  # 0: GCV
            denom = jnp.maximum(1.0 - edf / jnp.maximum(n_eff, 1.0), 1e-3)
            raw = gdev / jnp.square(denom)
            score = jnp.where((edf < 0.95 * n_eff) & jnp.isfinite(gdev), raw, jnp.inf)
        return jnp.where(jnp.isfinite(score), score, jnp.inf)

    def _single_model_path(
        y, obs_weights, Xs, base_Ps, init_etas_0, lambda_grid, tol_arr
    ):
        n_eff = jnp.sum(jnp.where(obs_weights > 0.0, 1.0, 0.0))

        def _scan_step(carry_etas, lam_m):
            Ps_m = tuple(base_Ps[k] * lam_m for k in range(n_params))
            (
                params_m,
                etas_m,
                betas_m,
                gdev_m,
                pdev_m,
                edf_m,
                it_m,
                conv_m,
                clip_m,
            ) = single_pen_fit(y, obs_weights, Xs, Ps_m, carry_etas, tol_arr)
            crit_m = _score_criterion(gdev_m, edf_m, n_eff)
            next_etas = jnp.where(jnp.all(jnp.isfinite(etas_m)), etas_m, carry_etas)
            return next_etas, (
                params_m,
                etas_m,
                betas_m,
                gdev_m,
                pdev_m,
                edf_m,
                crit_m,
                it_m,
                conv_m,
                clip_m,
            )

        _, path_out = jax.lax.scan(_scan_step, init_etas_0, lambda_grid)
        (
            params_path,
            etas_path,
            betas_path,
            gdev_path,
            pdev_path,
            edf_path,
            crit_path,
            it_path,
            conv_path,
            clip_path,
        ) = path_out

        best_idx = jnp.argmin(crit_path)
        return (
            params_path[best_idx],
            etas_path[best_idx],
            tuple(betas_path[k][best_idx] for k in range(n_params)),
            gdev_path[best_idx],
            pdev_path[best_idx],
            edf_path[best_idx],
            it_path[best_idx],
            conv_path[best_idx],
            clip_path[best_idx],
            best_idx,
            gdev_path,
            pdev_path,
            edf_path,
            crit_path,
            it_path,
            conv_path,
        )

    @jax.jit
    def _run_path_batch(
        y_batch,
        weight_batch,
        Xs_batch,
        base_Ps_batch,
        init_etas_batch,
        lambda_grid,
        tol_arr,
    ):
        return jax.vmap(
            _single_model_path,
            in_axes=(
                0,
                0,
                tuple(0 for _ in range(n_params)),
                tuple(0 for _ in range(n_params)),
                0,
                None,
                None,
            ),
        )(
            y_batch,
            weight_batch,
            Xs_batch,
            base_Ps_batch,
            init_etas_batch,
            lambda_grid,
            tol_arr,
        )

    _lru_cache_put(
        _COMPILED_LAMBDA_PATH_KERNELS,
        _BATCH_CACHE_LOCK,
        key,
        _run_path_batch,
        _KERNEL_CACHE_MAXSIZE,
    )
    return _run_path_batch


def batch_jax_rs_lambda_path(
    ys: jnp.ndarray,
    Xs_per_model: Any,
    base_penalties: Any,
    family_spec: FamilyJAXSpec | Any,
    lambda_grid: Sequence[float],
    obs_weights: jnp.ndarray | None = None,
    init_etas: Any = None,
    *,
    criterion: str = "GCV",
    gaic_k: float = 2.0,
    chunk_size: int | None = None,
    max_outer: int = 20,
    max_inner: int = 1,
    tol: float = 1e-4,
) -> BatchLambdaPathResult:
    """Evaluate a smoothing-parameter grid with warm-starting across K models via ``vmap(scan)``."""
    lam_np = np.asarray(lambda_grid, dtype=np.float64)
    if lam_np.ndim != 1 or lam_np.size == 0:
        raise ValueError("lambda_grid must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(lam_np)) or np.any(lam_np < 0.0):
        raise ValueError("lambda_grid values must be finite and non-negative.")
    # Descending sort warms up from stiff/smooth to wiggly fits along the scan
    lam_sorted = np.sort(lam_np)[::-1]

    crit_key = str(criterion).upper().strip()
    if crit_key not in _CRITERION_CODES:
        raise ValueError(
            f"Unsupported criterion {criterion!r}; choose from {sorted(_CRITERION_CODES)}."
        )
    criterion_code = _CRITERION_CODES[crit_key]

    spec = _coerce_family_spec(family_spec)
    n_params = len(spec.param_names)

    ys_arr = jnp.asarray(ys, dtype=jnp.float64)
    if ys_arr.ndim == 1:
        ys_arr = ys_arr[None, :]
    if ys_arr.ndim != 2:
        raise ValueError(f"ys must have shape [K, n] or [n], got {ys_arr.shape}.")

    k_models = ys_arr.shape[0]
    designs = _normalize_designs(Xs_per_model, k_models)
    specs = [spec for _ in range(k_models)]
    weights = _normalize_weights(obs_weights, ys_arr)
    _validate_batch_inputs(ys_arr, designs, specs)

    if not _same_design_shapes(designs, list(range(k_models))):
        raise ValueError(
            "batch_jax_rs_lambda_path requires uniform design shapes across the batch; "
            "use fit_panel_gamlss or batch by bucket first."
        )

    pen_list = _normalize_penalties_per_model(base_penalties, designs, specs)
    dense_pens = [
        _coerce_dense_penalty_tuple(pen_list[i], designs[i]) for i in range(k_models)
    ]

    Xs_batch = tuple(
        jnp.stack([designs[i][k] for i in range(k_models)]) for k in range(n_params)
    )
    Ps_batch = tuple(
        jnp.stack([dense_pens[i][k] for i in range(k_models)]) for k in range(n_params)
    )
    init_etas_batch = _normalize_init_etas_batch(init_etas, ys_arr, weights, spec)

    lam_jnp = jnp.asarray(lam_sorted, dtype=jnp.float64)
    tol_arr = jnp.asarray(tol, dtype=jnp.float64)
    kernel = _get_compiled_lambda_path_kernel(
        spec,
        n_params,
        int(max_outer),
        int(max_inner),
        criterion_code,
        float(gaic_k),
    )
    raw_out = _run_chunked_scan_vmap(
        kernel,
        (ys_arr, weights, Xs_batch, Ps_batch, init_etas_batch),
        k_models,
        chunk_size,
        tail_args=(lam_jnp, tol_arr),
    )

    (
        params_b,
        etas_b,
        betas_b,
        gdev_b,
        pdev_b,
        edf_b,
        it_b,
        conv_b,
        clip_b,
        best_idx_b,
        path_gdev_b,
        path_pdev_b,
        path_edf_b,
        path_crit_b,
        path_it_b,
        path_conv_b,
    ) = raw_out

    best_results = _unpack_vmap_results(
        (params_b, etas_b, betas_b, gdev_b, pdev_b, edf_b, it_b, conv_b, clip_b),
        k_models,
        n_params,
        penalized=True,
    )
    best_indices_np = np.asarray(best_idx_b, dtype=np.int64)
    best_lambdas_np = lam_sorted[best_indices_np]

    return BatchLambdaPathResult(
        lambdas=lam_sorted,
        criterion=crit_key,
        path_g_dev=np.asarray(path_gdev_b, dtype=np.float64),
        path_p_dev=np.asarray(path_pdev_b, dtype=np.float64),
        path_edf=np.asarray(path_edf_b, dtype=np.float64),
        path_criterion=np.asarray(path_crit_b, dtype=np.float64),
        path_iterations=np.asarray(path_it_b, dtype=np.int64),
        path_converged=np.asarray(path_conv_b, dtype=bool),
        best_indices=best_indices_np,
        best_lambdas=best_lambdas_np,
        best_results=[
            res for res in best_results if isinstance(res, PenalizedJaxRSResult)
        ],
    )


__all__ = [
    "BatchLambdaPathResult",
    "BucketedBatchStats",
    "DEFAULT_BUCKETS",
    "batch_jax_rs_fit",
    "batch_jax_rs_fit_bucketed",
    "batch_jax_rs_lambda_path",
]
