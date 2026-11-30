# SPDX-License-Identifier: GPL-3.0-or-later
"""Integration layer: bridge between gamlss() and the JAX RS core.

This module provides ``gamlss_rs_jax``, a drop-in replacement for the
NumPy-based RS path that uses ``jax_rs_fit_core`` under the hood.

Usage (via gamlss() entry point)::

    model = gamlss("y ~ x", family=NO(), data=data, method="RS_JAX")

The function:
1. Reuses all existing formula parsing and design-matrix helpers.
2. Reuses all existing initialisation helpers (_initial_mu_beta, etc.).
3. Calls ``jax_rs_fit_core`` for the actual fitting.
4. Wraps the result in a ``GAMLSSModel`` identical to the NumPy path.

Families supported: NO, GA, PO, BI, WEI, TF.
For other families, a ``ValueError`` is raised with a helpful message.
"""

from __future__ import annotations

from collections.abc import Mapping
import time
from dataclasses import asdict
from typing import Any

import jax.numpy as jnp
import numpy as np

from ..controls import GAMLSSControl, GLIMControl, gamlss_control, glim_control
from ..distributions import resolve_family
from ..model import GAMLSSModel
from .jax_family_specs import family_to_jax_spec, get_jax_spec, supported_families
from .jax_rs_batch import batch_jax_rs_fit_bucketed
from .jax_rs_core import jax_rs_fit_core

# ---------------------------------------------------------------------------
# Shared prep & packaging helpers
# ---------------------------------------------------------------------------


def _prepare_single_rs_jax_inputs(
    *,
    formula: str,
    family: Any,
    data: Mapping[str, Any],
    sigma_formula: str,
    parameter_formulas: Mapping[str, str] | None,
    weights: Any | None,
    contrasts: Any | None,
) -> dict[str, Any]:
    """Resolve family, formulas, design matrices, spec, and cold-start state."""
    from ..fitting import (
        _build_design_matrix,
        _has_smooth_terms,
        _initial_mu_beta,
        _initial_parameter_value,
        _initial_sigma,
        _parse_formula_core,
        _resolve_fixed_parameter_values,
        _resolve_parameter_formulas,
    )
    from ..formula_parser import parse_formula

    fam = resolve_family(family)
    supported_upper = {s.upper() for s in supported_families()}
    has_custom_jax = getattr(fam, "log_prob_fn", None) is not None
    if fam.name.upper() not in supported_upper and not has_custom_jax:
        raise ValueError(
            f"Family '{fam.name}' is not supported by method='RS_JAX'. "
            f"Supported families: {supported_families()}. "
            f"Use method='RS' instead."
        )

    response_name = _parse_formula_core(formula).response
    resolved_formulas = _resolve_parameter_formulas(
        response=response_name,
        family=fam,
        mu_formula=formula,
        sigma_formula=sigma_formula,
        parameter_formulas=parameter_formulas,
    )

    for param, fml in resolved_formulas.items():
        if _has_smooth_terms(fml):
            raise ValueError(
                f"method='RS_JAX' does not support smooth terms (found in "
                f"formula for '{param}': '{fml}'). Use method='RS' instead."
            )
        if parse_formula(fml).offset_terms:
            raise ValueError(
                f"method='RS_JAX' does not support offset() terms (found in "
                f"formula for '{param}': '{fml}'). Use method='RS' instead."
            )

    y = np.asarray(data[response_name], dtype=np.float64)
    n = len(y)
    w = (
        np.ones(n, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )

    fixed_parameter_values = _resolve_fixed_parameter_values(fam, data, n, y)

    design_matrices_np: dict[str, np.ndarray] = {}
    factor_spec: dict[str, dict[str, Any]] = {}
    predictor_labels: dict[str, list[str]] = {}

    for param in fam.estimable_parameters:
        _, X_param, labels_param = _build_design_matrix(
            resolved_formulas[param], data, contrasts, factor_spec
        )
        design_matrices_np[param] = X_param
        predictor_labels[param] = labels_param

    init_t0 = time.perf_counter()
    X_mu = design_matrices_np["mu"]
    eps = np.finfo(np.float64).eps

    if fam.name == "BI":
        bd_vec = np.asarray(
            fixed_parameter_values.get("bd", np.ones(n, dtype=np.float64)),
            dtype=np.float64,
        )
        bd_safe = np.maximum(bd_vec, 1.0)
        beta_mu = np.zeros(X_mu.shape[1], dtype=np.float64)
        if X_mu.shape[1] > 0:
            p0 = np.clip(np.average(y / bd_safe, weights=w), 1e-6, 1.0 - 1e-6)
            beta_mu[0] = float(np.log(p0 / (1.0 - p0)))
        for _ in range(8):
            eta_work = X_mu @ beta_mu
            p_work = np.clip(1.0 / (1.0 + np.exp(-eta_work)), 1e-6, 1.0 - 1e-6)
            ww = np.clip(bd_safe * p_work * (1.0 - p_work) * w, 1e-10, 1e10)
            z = eta_work + (y - bd_safe * p_work) / np.clip(
                bd_safe * p_work * (1.0 - p_work), 1e-10, None
            )
            sqrt_ww = np.sqrt(ww)
            beta_next, _, _, _ = np.linalg.lstsq(
                X_mu * sqrt_ww[:, None], z * sqrt_ww, rcond=None
            )
            if np.max(np.abs(beta_next - beta_mu)) < 1e-8:
                beta_mu = beta_next
                break
            beta_mu = beta_next
    elif fam.name in {"WEI", "WEI3"}:
        beta_mu, _, _, _ = np.linalg.lstsq(X_mu, np.log(np.maximum(y, eps)), rcond=None)
    else:
        beta_mu = _initial_mu_beta(
            fam,
            X_mu,
            y,
            w,
            fixed_parameter_values=fixed_parameter_values,
        )

    beta_norm_first_step = float(np.linalg.norm(beta_mu))
    beta_explosion_threshold = 1e4
    beta_fallback_applied = False
    if (
        not np.isfinite(beta_norm_first_step)
        or beta_norm_first_step > beta_explosion_threshold
    ):
        beta_mu = _initial_mu_beta(
            fam,
            X_mu,
            y,
            w,
            fixed_parameter_values=fixed_parameter_values,
        )
        beta_norm_first_step = float(np.linalg.norm(beta_mu))
        beta_fallback_applied = True
    eta_mu = X_mu @ beta_mu
    mu = np.asarray(fam.link_inverses["mu"](jnp.asarray(eta_mu)), dtype=np.float64)

    init_params_list: list[np.ndarray] = [mu]
    init_etas_list: list[np.ndarray] = [eta_mu]

    for param in fam.estimable_parameters:
        if param == "mu":
            continue
        if param == "sigma":
            init_val = _initial_sigma(
                fam, y, mu, w, fixed_parameter_values=fixed_parameter_values
            )
        else:
            init_val = _initial_parameter_value(fam, param, y, mu, w)

        X_param = design_matrices_np[param]
        eta_init = np.full(
            n,
            float(np.asarray(fam.link_functions[param](jnp.asarray([init_val])))[0]),
            dtype=np.float64,
        )
        beta_init, _, _, _ = np.linalg.lstsq(X_param, eta_init, rcond=None)
        eta_param = X_param @ beta_init
        param_val = np.asarray(
            fam.link_inverses[param](jnp.asarray(eta_param)), dtype=np.float64
        )

        init_params_list.append(param_val)
        init_etas_list.append(eta_param)

    spec_kwargs: dict[str, Any] = {}
    if fam.name.upper() in {"BI", "ZIBI", "ZABI"} and "bd" in fixed_parameter_values:
        bd_arr = fixed_parameter_values["bd"]
        if np.all(bd_arr == bd_arr[0]):
            spec_kwargs["bd"] = float(bd_arr[0])
    if getattr(fam, "log_prob_fn", None) is not None:
        spec = family_to_jax_spec(fam)
    else:
        spec = get_jax_spec(fam.name, **spec_kwargs)

    warm_start_time = time.perf_counter() - init_t0

    return {
        "family": fam,
        "spec": spec,
        "spec_kwargs": spec_kwargs,
        "response_name": response_name,
        "resolved_formulas": resolved_formulas,
        "y": y,
        "n": n,
        "w": w,
        "data": data,
        "fixed_parameter_values": fixed_parameter_values,
        "design_matrices_np": design_matrices_np,
        "factor_spec": factor_spec,
        "predictor_labels": predictor_labels,
        "init_params_np": np.stack(init_params_list, axis=0),
        "init_etas_np": np.stack(init_etas_list, axis=0),
        "warm_start_time": warm_start_time,
        "beta_norm_first_step": beta_norm_first_step,
        "beta_explosion_threshold": beta_explosion_threshold,
        "beta_fallback_applied": beta_fallback_applied,
    }


def _build_rs_jax_model(
    *,
    prep: dict[str, Any],
    result: Any,
    control: GAMLSSControl,
    max_inner: int,
    core_rs_time: float,
    host_device_sync_time: float,
    routing_decision: dict[str, Any] | None,
) -> GAMLSSModel:
    """Wrap a fitted ``JaxRSResult`` and prep metadata into a ``GAMLSSModel``."""
    from ..fitting import (
        _build_rqres_callable,
        _compute_residuals,
        _fixed_parameter_term,
        _parse_formula_core,
    )

    fam = prep["family"]
    y = prep["y"]
    n = prep["n"]
    w = prep["w"]
    data = prep["data"]
    response_name = prep["response_name"]
    resolved_formulas = prep["resolved_formulas"]
    fixed_parameter_values = prep["fixed_parameter_values"]
    design_matrices_np = prep["design_matrices_np"]
    factor_spec = prep["factor_spec"]
    predictor_labels = prep["predictor_labels"]

    param_names = list(fam.estimable_parameters)
    fitted_vals_np: dict[str, np.ndarray] = {}
    etas_np: dict[str, np.ndarray] = {}
    betas_np: dict[str, np.ndarray] = {}

    for k, param in enumerate(param_names):
        fitted_vals_np[param] = np.asarray(result.params[k], dtype=np.float64)
        etas_np[param] = np.asarray(result.etas[k], dtype=np.float64)
        betas_np[param] = np.asarray(result.betas[k], dtype=np.float64)

    for param, val in fixed_parameter_values.items():
        fitted_vals_np[param] = val

    p_total = int(sum(design_matrices_np[p].shape[1] for p in fam.estimable_parameters))
    suggested_backend = "numpy" if p_total <= 4 else "jax"

    y_jax = jnp.asarray(y, dtype=jnp.float64)
    w_jax = jnp.asarray(w, dtype=jnp.float64)
    fitted_values_jax = {
        p: jnp.asarray(fitted_vals_np[p], dtype=jnp.float64) for p in fam.parameters
    }
    coefficients_jax = {
        p: jnp.asarray(betas_np[p], dtype=jnp.float64) for p in fam.estimable_parameters
    }
    linear_predictors_jax = {
        p: jnp.asarray(etas_np[p], dtype=jnp.float64) for p in fam.estimable_parameters
    }
    for param, val in fixed_parameter_values.items():
        linear_predictors_jax[param] = jnp.asarray(val, dtype=jnp.float64)

    design_matrices_jax = {
        p: jnp.asarray(design_matrices_np[p], dtype=jnp.float64)
        for p in fam.estimable_parameters
    }
    for param in fixed_parameter_values:
        design_matrices_jax[param] = jnp.zeros((n, 1), dtype=jnp.float64)

    working_vectors_jax = {
        p: linear_predictors_jax.get(p, jnp.zeros(n, dtype=jnp.float64))
        for p in fam.parameters
    }
    iterative_weights_jax = {p: jnp.ones(n, dtype=jnp.float64) for p in fam.parameters}
    offsets_jax = {p: jnp.zeros(n, dtype=jnp.float64) for p in fam.parameters}

    terms: dict[str, Any] = {}
    for param in fam.parameters:
        if param in fixed_parameter_values:
            terms[param] = _fixed_parameter_term(response_name, param)
        else:
            terms[param] = {
                "term_labels": predictor_labels.get(param, []),
                "response": response_name,
                "intercept": bool(
                    _parse_formula_core(resolved_formulas[param]).has_intercept
                ),
                "formula": resolved_formulas[param],
            }

    rqres_callable = _build_rqres_callable(fam)
    mu_final = fitted_vals_np.get("mu", np.zeros(n))
    sigma_final = fitted_vals_np.get("sigma", None)

    def _compute_lazy_residuals():
        if rqres_callable is not None:
            return rqres_callable(
                **{"y": y, **fitted_vals_np, **fixed_parameter_values}
            )
        return _compute_residuals(fam, y, mu_final, sigma_final)

    df_fit = float(sum(betas_np[p].size for p in fam.estimable_parameters))

    converged_flag = bool(result.converged)
    if not np.isfinite(float(result.g_dev)):
        converged_flag = False
        termination_reason = "non_finite_deviance"
    elif converged_flag:
        termination_reason = "relative_deviance_converged"
    else:
        termination_reason = "max_iterations_reached"

    return GAMLSSModel(
        par=tuple(fam.parameters),
        family=fam,
        df_fit=df_fit,
        g_dev=result.g_dev,
        n=n,
        y=y_jax,
        fitted_values=fitted_values_jax,
        coefficients=coefficients_jax,
        linear_predictors=linear_predictors_jax,
        working_vectors=working_vectors_jax,
        iterative_weights=iterative_weights_jax,
        offsets=offsets_jax,
        formulas=dict(resolved_formulas),
        terms=terms,
        design_matrices=design_matrices_jax,
        weights=w_jax,
        residuals=None,
        _residuals_factory=_compute_lazy_residuals,
        rqres=rqres_callable,
        iter=result.iterations,
        converged=converged_flag,
        termination_reason=termination_reason,
        type=fam.type,
        parameters=tuple(fam.parameters),
        call={
            "data": data,
            "formula": resolved_formulas["mu"],
            "parameter_formulas": dict(resolved_formulas),
            "method": "RS_JAX",
        },
        control={"n.cyc": control.n_cyc, **asdict(control)},
        additional_slots={
            "factor_levels": {
                name: list(spec["levels"]) for name, spec in factor_spec.items()
            },
            "factor_contrasts": {
                name: spec["scheme"] for name, spec in factor_spec.items()
            },
            "method": "RS_JAX",
            "G.deviance": result.g_dev,
            "P.deviance": result.g_dev,
            "noObs": int(n),
            "aic": result.g_dev + 2.0 * df_fit,
            "sbc": result.g_dev + np.log(max(n, 1)) * df_fit,
            "df.residual": float(n - df_fit),
            "converged": result.converged,
            "cycles": result.iterations,
            "rs_jax_max_inner": max_inner,
            "method_routing": routing_decision,
            "timing_split": {
                "warm_start": float(prep["warm_start_time"]),
                "core_rs": float(core_rs_time),
                "host_device_sync": float(host_device_sync_time),
            },
            "beta_norm_first_step": prep["beta_norm_first_step"],
            "beta_explosion_threshold": prep["beta_explosion_threshold"],
            "beta_fallback_applied": prep["beta_fallback_applied"],
            "eta_clip_ratio": float(result.eta_clip_ratio),
            "device_aware_suggested_backend": suggested_backend,
            "p_total": p_total,
        },
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def gamlss_rs_jax(
    formula: str,
    family: Any,
    data: Mapping[str, Any],
    sigma_formula: str = "~1",
    parameter_formulas: Mapping[str, str] | None = None,
    weights: Any | None = None,
    control: GAMLSSControl | None = None,
    i_control: GLIMControl | None = None,
    max_inner: int = 1,
    verbose: bool = False,
    routing_decision: dict[str, Any] | None = None,
    contrasts: Any | None = None,
) -> GAMLSSModel:
    """Fit a GAMLSS model using the JAX-native RS algorithm."""
    control = gamlss_control() if control is None else control
    i_control = glim_control() if i_control is None else i_control
    del i_control

    prep = _prepare_single_rs_jax_inputs(
        formula=formula,
        family=family,
        data=data,
        sigma_formula=sigma_formula,
        parameter_formulas=parameter_formulas,
        weights=weights,
        contrasts=contrasts,
    )
    fam = prep["family"]
    spec = prep["spec"]
    n = prep["n"]

    y_jax = jnp.asarray(prep["y"], dtype=jnp.float64)
    w_jax = jnp.asarray(prep["w"], dtype=jnp.float64)
    Xs_jax = tuple(
        jnp.asarray(prep["design_matrices_np"][p], dtype=jnp.float64)
        for p in fam.estimable_parameters
    )
    init_params_jax = jnp.asarray(prep["init_params_np"], dtype=jnp.float64)
    init_etas_jax = jnp.asarray(prep["init_etas_np"], dtype=jnp.float64)

    if verbose:
        print(
            f"[RS_JAX] Family: {fam.name}, n={n}, "
            f"params={list(fam.estimable_parameters)}"
        )

    core_t0 = time.perf_counter()
    result = jax_rs_fit_core(
        y=y_jax,
        Xs=Xs_jax,
        init_params=init_params_jax,
        init_etas=init_etas_jax,
        obs_weights=w_jax,
        spec=spec,
        max_outer=control.n_cyc,
        max_inner=max_inner,
        eta_clip_scale=3.0,
        tol=control.c_crit,
    )

    if verbose:
        print(
            f"[RS_JAX] Converged={result.converged}, "
            f"iterations={result.iterations}, deviance={result.g_dev:.6f}"
        )

    core_rs_time = time.perf_counter() - core_t0
    sync_t0 = time.perf_counter()
    _ = jnp.asarray(result.g_dev).block_until_ready()
    host_device_sync_time = time.perf_counter() - sync_t0

    return _build_rs_jax_model(
        prep=prep,
        result=result,
        control=control,
        max_inner=max_inner,
        core_rs_time=core_rs_time,
        host_device_sync_time=host_device_sync_time,
        routing_decision=routing_decision,
    )


def gamlss_rs_jax_batch(
    formula: str,
    families: Any,
    datasets: Mapping[str, Any] | list[Mapping[str, Any]],
    sigma_formula: str = "~1",
    parameter_formulas: Mapping[str, str] | None = None,
    weights: Any | list[Any] | None = None,
    control: GAMLSSControl | None = None,
    i_control: GLIMControl | None = None,
    max_inner: int = 1,
    verbose: bool = False,
    *,
    buckets: tuple[int, ...] | None = None,
    chunk_size: int | None = None,
) -> list[GAMLSSModel]:
    """Fit multiple JAX RS models through the formula integration layer using bucketed ``vmap``."""
    dataset_list = list(datasets) if isinstance(datasets, list) else [datasets]
    k_models = len(dataset_list)

    if isinstance(families, list):
        if len(families) != k_models:
            raise ValueError("families must be one value or one family per dataset.")
        family_list = families
    else:
        family_list = [families for _ in range(k_models)]

    if isinstance(weights, list):
        if len(weights) != k_models:
            raise ValueError(
                "weights must be one value or one weight vector per dataset."
            )
        weights_list = weights
    else:
        weights_list = [weights for _ in range(k_models)]

    if k_models <= 1:
        return [
            gamlss_rs_jax(
                formula=formula,
                family=family_list[idx],
                data=dataset_list[idx],
                sigma_formula=sigma_formula,
                parameter_formulas=parameter_formulas,
                weights=weights_list[idx],
                control=control,
                i_control=i_control,
                max_inner=max_inner,
                verbose=verbose,
            )
            for idx in range(k_models)
        ]

    eff_control = gamlss_control() if control is None else control
    eff_i_control = glim_control() if i_control is None else i_control
    del eff_i_control

    preps = [
        _prepare_single_rs_jax_inputs(
            formula=formula,
            family=family_list[idx],
            data=dataset_list[idx],
            sigma_formula=sigma_formula,
            parameter_formulas=parameter_formulas,
            weights=weights_list[idx],
            contrasts=None,
        )
        for idx in range(k_models)
    ]

    grouped: dict[tuple, list[int]] = {}
    for idx, prep in enumerate(preps):
        spec = prep["spec"]
        gkey = (
            spec.name,
            tuple(sorted(prep["spec_kwargs"].items())),
            id(spec.loglik_fn),
        )
        grouped.setdefault(gkey, []).append(idx)

    raw_results: list[Any] = [None] * k_models
    fit_t0 = time.perf_counter()
    for _gkey, grp_indices in grouped.items():
        grp_preps = [preps[i] for i in grp_indices]
        grp_spec = grp_preps[0]["spec"]
        grp_fam = grp_preps[0]["family"]
        grp_res = batch_jax_rs_fit_bucketed(
            ys_list=[p["y"] for p in grp_preps],
            Xs_list=[
                tuple(
                    p["design_matrices_np"][pname]
                    for pname in grp_fam.estimable_parameters
                )
                for p in grp_preps
            ],
            family_specs=grp_spec,
            obs_weights_list=[p["w"] for p in grp_preps],
            init_etas_list=[p["init_etas_np"] for p in grp_preps],
            buckets=buckets,
            chunk_size=chunk_size,
            max_outer=eff_control.n_cyc,
            max_inner=max_inner,
            tol=eff_control.c_crit,
            return_stats=False,
            return_penalized=False,
        )
        for orig_i, r in zip(grp_indices, grp_res, strict=True):
            raw_results[orig_i] = r

    fit_elapsed = time.perf_counter() - fit_t0
    per_model_fit_time = fit_elapsed / max(k_models, 1)

    return [
        _build_rs_jax_model(
            prep=preps[idx],
            result=raw_results[idx],
            control=eff_control,
            max_inner=max_inner,
            core_rs_time=per_model_fit_time,
            host_device_sync_time=0.0,
            routing_decision=None,
        )
        for idx in range(k_models)
    ]


__all__ = ["gamlss_rs_jax", "gamlss_rs_jax_batch"]
