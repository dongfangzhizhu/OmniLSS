# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-function family specifications for JAX-native RS fitting.

Each ``FamilyJAXSpec`` bundles the mathematical primitives of a GAMLSS
distribution family as plain callables that JAX can trace through
``jax.jit``, ``jax.lax.while_loop``, and ``jax.lax.fori_loop``.

The key design constraint: **no Python objects inside the JIT boundary**.
All family-specific constants are captured via closures or
``functools.partial`` before the spec is constructed.

Supported families (Phase 1):
    NO  — Normal
    GA  — Gamma
    PO  — Poisson
    BI  — Binomial (Bernoulli when bd=1)
    WEI — Weibull
    TF  — Student-t (3-parameter)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln, digamma, polygamma

from ..links import (
    identity_link,
    identity_inverse,
    identity_derivative,
    log_link,
    log_inverse,
    log_derivative,
    logit_link,
    logit_inverse,
    logit_derivative,
)
from ..links import get_link as _get_link

_DEFAULT_ETA_BOUNDS_BY_LINK: dict[str, tuple[float, float]] = {
    "identity": (-1e6, 1e6),
    "log": (-8.0, 8.0),
    "logshiftto2": (-8.0, 8.0),
    "logit": (-10.0, 10.0),
    "probit": (-6.0, 6.0),
    "cloglog": (-10.0, 4.0),
    "sqrt": (1e-4, 1e3),
    "inverse": (-1e4, 1e4),
    "1/mu^2": (1e-4, 1e4),
}


def _resolve_eta_bounds_for_family(
    family: Any,
    estimable: tuple[str, ...],
    override: Sequence[tuple[float, float]] | Mapping[str, tuple[float, float]] | None,
) -> tuple[tuple[float, float], ...]:
    if isinstance(override, Sequence) and not isinstance(override, (str, bytes)):
        return tuple((float(lo), float(hi)) for lo, hi in override)
    fam_bounds = getattr(family, "eta_bounds", None) or {}
    bound_map = dict(fam_bounds)
    if isinstance(override, Mapping):
        bound_map.update(override)
    link_names = getattr(family, "links", None) or {}
    resolved: list[tuple[float, float]] = []
    for pname in estimable:
        if pname in bound_map:
            lo, hi = bound_map[pname]
            resolved.append((float(lo), float(hi)))
        else:
            lname = str(link_names.get(pname, "identity")).lower().strip()
            resolved.append(_DEFAULT_ETA_BOUNDS_BY_LINK.get(lname, (-10.0, 10.0)))
    return tuple(resolved)


def family_to_jax_spec(
    family: Any,
    *,
    eta_bounds: (
        Sequence[tuple[float, float]] | Mapping[str, tuple[float, float]] | None
    ) = None,
    init_etas: Sequence[float] | None = None,
) -> FamilyJAXSpec:
    """Convert any ``CustomFamily`` or ``FamilyDefinition`` into a ``FamilyJAXSpec``."""
    all_params = tuple(family.parameters)
    fixed_set = set(getattr(family, "fixed_parameters", None) or ())
    estimable = tuple(p for p in all_params if p not in fixed_set)
    fixed_defaults = dict(getattr(family, "fixed_parameter_defaults", None) or {})

    link_fns_list = []
    link_inv_list = []
    link_deriv_list = []
    link_names = getattr(family, "links", None) or {}
    link_fn_map = getattr(family, "link_functions", None) or {}
    link_inv_map = getattr(family, "link_inverses", None) or {}
    link_deriv_map = getattr(family, "link_derivatives", None) or {}

    for pname in estimable:
        if pname in link_fn_map and pname in link_inv_map and pname in link_deriv_map:
            link_fns_list.append(link_fn_map[pname])
            link_inv_list.append(link_inv_map[pname])
            link_deriv_list.append(link_deriv_map[pname])
        else:
            lname = str(link_names.get(pname, "identity"))
            lf, li, ld = _get_link(lname)
            link_fns_list.append(lf)
            link_inv_list.append(li)
            link_deriv_list.append(ld)

    n_est = len(estimable)
    log_prob_scalar = getattr(family, "log_prob_fn", None)

    if callable(log_prob_scalar):
        if len(fixed_set) == 0:
            est_scalar_logprob = log_prob_scalar
        else:
            est_indices_lp = {p: i for i, p in enumerate(estimable)}

            def est_scalar_logprob(y_i, *est_vals):
                full = [
                    (
                        est_vals[est_indices_lp[p]]
                        if p in est_indices_lp
                        else jnp.asarray(fixed_defaults.get(p, 1.0), dtype=jnp.float64)
                    )
                    for p in all_params
                ]
                return log_prob_scalar(y_i, *full)

        _vmap_lp = jax.vmap(est_scalar_logprob, in_axes=(0,) + (0,) * n_est)

        def loglik_fn(y, *est_params):
            return _vmap_lp(y, *est_params)

        score_overrides = getattr(family, "score_override_map", None) or {}
        hess_overrides = getattr(family, "hessian_override_map", None) or {}
        hessian_mode = str(getattr(family, "hessian_mode", "clamped"))

        score_fns_list = []
        hess_fns_list = []
        est_indices = {p: i for i, p in enumerate(estimable)}

        def _with_full_params(fn):
            if len(fixed_set) == 0:
                return fn

            def wrapped(y_arr, *est_params):
                full = [
                    (
                        est_params[est_indices[p]]
                        if p in est_indices
                        else jnp.full_like(y_arr, fixed_defaults.get(p, 1.0))
                    )
                    for p in all_params
                ]
                return fn(y_arr, *full)

            return wrapped

        for k, pname in enumerate(estimable):
            argnum = k + 1
            grad_k = jax.grad(est_scalar_logprob, argnums=argnum)
            hess_k = jax.grad(grad_k, argnums=argnum)
            vmap_grad_k = jax.vmap(grad_k, in_axes=(0,) + (0,) * n_est)
            vmap_hess_k = jax.vmap(hess_k, in_axes=(0,) + (0,) * n_est)

            if pname in score_overrides:
                s_fn = _with_full_params(score_overrides[pname])
            else:

                def s_fn(y_arr, *est_params, _vg=vmap_grad_k):
                    return _vg(y_arr, *est_params)

            if pname in hess_overrides:
                h_fn = _with_full_params(hess_overrides[pname])
            elif hessian_mode == "observed":

                def h_fn(y_arr, *est_params, _vh=vmap_hess_k):
                    return _vh(y_arr, *est_params)

            elif hessian_mode == "scoring":

                def h_fn(y_arr, *est_params, _s=s_fn):
                    sv = _s(y_arr, *est_params)
                    return -jnp.maximum(sv * sv, 1e-12)

            else:

                def h_fn(y_arr, *est_params, _s=s_fn, _vh=vmap_hess_k):
                    hv = _vh(y_arr, *est_params)
                    sv = _s(y_arr, *est_params)
                    fallback = -jnp.maximum(sv * sv, 1e-6)
                    return jnp.where(jnp.isfinite(hv) & (hv < -1e-10), hv, fallback)

            score_fns_list.append(s_fn)
            hess_fns_list.append(h_fn)
    else:
        g_dev_inc = family.g_dev_inc
        est_indices = {p: i for i, p in enumerate(estimable)}

        def loglik_fn(y, *est_params):
            kw = {"y": y}
            for p in all_params:
                kw[p] = (
                    est_params[est_indices[p]]
                    if p in est_indices
                    else jnp.full_like(y, fixed_defaults.get(p, 1.0))
                )
            return -0.5 * g_dev_inc(**kw)

        s_map = getattr(family, "score_functions", None) or {}
        h_map = getattr(family, "hessian_functions", None) or {}
        score_fns_list = []
        hess_fns_list = []
        for k, pname in enumerate(estimable):
            if pname in s_map:
                fn = s_map[pname]

                def _s(y_arr, *est_params, _fn=fn):
                    kw = {"y": y_arr}
                    for p in all_params:
                        kw[p] = (
                            est_params[est_indices[p]]
                            if p in est_indices
                            else jnp.full_like(y_arr, fixed_defaults.get(p, 1.0))
                        )
                    return _fn(**kw)

                score_fns_list.append(_s)
            if pname in h_map:
                fn = h_map[pname]

                def _h(y_arr, *est_params, _fn=fn):
                    kw = {"y": y_arr}
                    for p in all_params:
                        kw[p] = (
                            est_params[est_indices[p]]
                            if p in est_indices
                            else jnp.full_like(y_arr, fixed_defaults.get(p, 1.0))
                        )
                    return _fn(**kw)

                hess_fns_list.append(_h)
            if pname not in s_map or pname not in h_map:

                def _scalar_ll(y_s, *est_vals):
                    kw = {"y": y_s}
                    for p in all_params:
                        kw[p] = (
                            est_vals[est_indices[p]]
                            if p in est_indices
                            else jnp.asarray(
                                fixed_defaults.get(p, 1.0), dtype=jnp.float64
                            )
                        )
                    return -0.5 * jnp.reshape(
                        jnp.asarray(g_dev_inc(**kw), dtype=jnp.float64), ()
                    )

                s_ad, h_ad = _make_ad_score_hessian(_scalar_ll, k, n_est)
                if pname not in s_map:
                    score_fns_list.append(s_ad)
                if pname not in h_map:
                    hess_fns_list.append(h_ad)

    resolved_bounds = _resolve_eta_bounds_for_family(family, estimable, eta_bounds)
    resolved_init_etas = (
        tuple(float(v) for v in init_etas)
        if init_etas is not None
        else tuple(math.nan for _ in estimable)
    )
    return FamilyJAXSpec(
        name=str(family.name),
        param_names=estimable,
        link_fns=tuple(link_fns_list),
        link_inv_fns=tuple(link_inv_list),
        link_deriv_fns=tuple(link_deriv_list),
        score_fns=tuple(score_fns_list),
        hessian_fns=tuple(hess_fns_list),
        loglik_fn=loglik_fn,
        eta_bounds=resolved_bounds,
        init_etas=resolved_init_etas,
    )


def register_jax_spec(name: str, builder: Callable[..., FamilyJAXSpec]) -> None:
    """Register a dynamic ``FamilyJAXSpec`` builder under ``name``."""
    key = str(name).upper()
    _SPEC_BUILDERS[key] = builder
    for cache_key in [k for k in _SPEC_CACHE if k == key or k.startswith(f"{key}_")]:
        _SPEC_CACHE.pop(cache_key, None)


def unregister_jax_spec(name: str) -> None:
    """Remove a registered ``FamilyJAXSpec`` builder."""
    key = str(name).upper()
    _SPEC_BUILDERS.pop(key, None)
    for cache_key in [k for k in _SPEC_CACHE if k == key or k.startswith(f"{key}_")]:
        _SPEC_CACHE.pop(cache_key, None)


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------


class FamilyJAXSpec(NamedTuple):
    """Immutable specification of a GAMLSS family for JAX-native fitting.

    All callables must be pure functions compatible with ``jax.jit``.
    Tuple ordering of ``param_names`` determines the axis-0 ordering of
    the ``params`` array (shape ``[n_params, n_obs]``) used inside the
    JAX RS core.

    Attributes
    ----------
    name : str
        Family name, e.g. ``"NO"``.
    param_names : tuple[str, ...]
        Estimable parameter names in canonical order.
    link_fns : tuple[Callable, ...]
        Forward link functions ``g(theta) -> eta``, one per parameter.
    link_inv_fns : tuple[Callable, ...]
        Inverse link functions ``g^{-1}(eta) -> theta``, one per parameter.
    link_deriv_fns : tuple[Callable, ...]
        Derivatives of the inverse link ``dtheta/deta``, one per parameter.
    score_fns : tuple[Callable, ...]
        Score functions ``dl/dtheta_k(y, *params) -> [n]``, one per parameter.
        Signature: ``(y, p0, p1, ...) -> array`` where ``p0, p1, ...`` are
        the parameter arrays in ``param_names`` order.
    hessian_fns : tuple[Callable, ...]
        Diagonal Hessian functions ``d2l/dtheta_k^2(y, *params) -> [n]``.
        Same signature as ``score_fns``.
    loglik_fn : Callable
        Per-observation log-likelihood ``log p(y | p0, p1, ...) -> [n]``.
    eta_bounds : tuple[tuple[float, float], ...]
        (lo, hi) clip bounds for the linear predictor of each parameter.
        Prevents overflow in link_inv during IRLS.  Defaults to (-10, 10)
        for log/logit links and (-1e6, 1e6) for identity links.
    """

    name: str
    param_names: tuple[str, ...]
    link_fns: tuple[Callable, ...]
    link_inv_fns: tuple[Callable, ...]
    link_deriv_fns: tuple[Callable, ...]
    score_fns: tuple[Callable, ...]
    hessian_fns: tuple[Callable, ...]
    loglik_fn: Callable
    eta_bounds: tuple = ((-10.0, 10.0),)  # overridden per family
    init_etas: tuple[float, ...] = ()  # cold-start eta defaults; NaN means data-derived


# ---------------------------------------------------------------------------
# Helper: build score/hessian via JAX autodiff from a log-pdf
# ---------------------------------------------------------------------------


def _make_ad_score_hessian(
    logpdf_fn: Callable,
    param_idx: int,
    n_params: int,
) -> tuple[Callable, Callable]:
    """Return (score_fn, hessian_fn) for parameter at ``param_idx``.

    ``logpdf_fn`` must have signature ``(y, p0, p1, ...) -> scalar``.
    The returned functions have signature ``(y, p0, p1, ...) -> [n]``.
    """
    # argnums offset by 1 because y is arg 0
    argnums = param_idx + 1

    _grad = jax.grad(logpdf_fn, argnums=argnums)
    _hess = jax.grad(_grad, argnums=argnums)

    # Vectorise over observations without nested jax.jit (outer RS core compiles).
    _score_vmap = jax.vmap(
        lambda *args: _grad(*args),
        in_axes=(0,) + (0,) * n_params,
    )
    _hess_vmap = jax.vmap(
        lambda *args: _hess(*args),
        in_axes=(0,) + (0,) * n_params,
    )

    def score_fn(y, *params):
        return _score_vmap(y, *params)

    def hessian_fn(y, *params):
        return _hess_vmap(y, *params)

    return score_fn, hessian_fn


# ---------------------------------------------------------------------------
# NO — Normal distribution
# ---------------------------------------------------------------------------


def make_no_spec() -> FamilyJAXSpec:
    """Build ``FamilyJAXSpec`` for the Normal (NO) distribution.

    Parameters: mu (identity link), sigma (log link).
    Score and Hessian are analytic (closed-form).
    """
    eps = jnp.finfo(jnp.float64).eps

    def loglik(y, mu, sigma):
        sigma = jnp.maximum(sigma, eps)
        return (
            -0.5 * jnp.log(2.0 * math.pi)
            - jnp.log(sigma)
            - 0.5 * jnp.square((y - mu) / sigma)
        )

    # Analytic score
    def score_mu(y, mu, sigma):
        sigma = jnp.maximum(sigma, eps)
        return (y - mu) / jnp.square(sigma)

    def score_sigma(y, mu, sigma):
        sigma = jnp.maximum(sigma, eps)
        return -1.0 / sigma + jnp.square(y - mu) / jnp.power(sigma, 3.0)

    # Analytic (expected) Hessian — per-observation (constant for NO)
    def hess_mu(y, mu, sigma):
        sigma = jnp.maximum(sigma, eps)
        return -jnp.ones_like(y) / jnp.square(sigma)

    def hess_sigma(y, mu, sigma):
        sigma = jnp.maximum(sigma, eps)
        return -2.0 * jnp.ones_like(y) / jnp.square(sigma)

    return FamilyJAXSpec(
        name="NO",
        param_names=("mu", "sigma"),
        link_fns=(identity_link, log_link),
        link_inv_fns=(identity_inverse, log_inverse),
        link_deriv_fns=(identity_derivative, log_derivative),
        score_fns=(score_mu, score_sigma),
        hessian_fns=(hess_mu, hess_sigma),
        loglik_fn=loglik,
        # eta bounds: identity mu (wide); log sigma: exp(-6)≈0.002, exp(6)≈400
        eta_bounds=((-1e6, 1e6), (-6.0, 6.0)),
        init_etas=(math.nan, math.nan),
    )


# ---------------------------------------------------------------------------
# GA — Gamma distribution
# ---------------------------------------------------------------------------


def make_ga_spec() -> FamilyJAXSpec:
    """Build ``FamilyJAXSpec`` for the Gamma (GA) distribution.

    Parameters: mu (log link), sigma (log link).
    Parameterisation: E[Y]=mu, Var[Y]=sigma^2 * mu^2.
    """
    eps = jnp.finfo(jnp.float64).eps

    def loglik(y, mu, sigma):
        y = jnp.maximum(y, eps)
        mu = jnp.maximum(mu, eps)
        sigma = jnp.maximum(sigma, eps)
        shape = 1.0 / jnp.square(sigma)
        scale = mu * jnp.square(sigma)
        return (
            (shape - 1.0) * jnp.log(y)
            - y / scale
            - gammaln(shape)
            - shape * jnp.log(scale)
        )

    def score_mu(y, mu, sigma):
        mu = jnp.maximum(mu, eps)
        sigma = jnp.maximum(sigma, eps)
        return (y - mu) / (jnp.square(mu) * jnp.square(sigma))

    def score_sigma(y, mu, sigma):
        mu = jnp.maximum(mu, eps)
        sigma = jnp.maximum(sigma, eps)
        y = jnp.maximum(y, eps)
        shape = 1.0 / jnp.square(sigma)
        return (2.0 / jnp.power(sigma, 3.0)) * (
            (y / mu)
            - jnp.log(y)
            + jnp.log(mu)
            + jnp.log(jnp.square(sigma))
            - 1.0
            + digamma(shape)
        )

    def hess_mu(y, mu, sigma):
        mu = jnp.maximum(mu, eps)
        sigma = jnp.maximum(sigma, eps)
        return -jnp.ones_like(y) / (jnp.square(mu) * jnp.square(sigma))

    def hess_sigma(y, mu, sigma):
        sigma = jnp.maximum(sigma, eps)
        shape = 1.0 / jnp.square(sigma)
        # Asymptotic Euler-Maclaurin expansion avoids 4/sigma^4 - 4/sigma^6 * trigamma(1/sigma^2)
        # catastrophic cancellation when sigma < 0.1 (shape > 100).
        asymp = (
            -2.0 * shape
            - (2.0 / 3.0)
            + (2.0 / 15.0) / jnp.square(shape)
            - (2.0 / 21.0) / jnp.power(shape, 4.0)
        )
        direct = (4.0 / jnp.power(sigma, 4.0)) - (
            4.0 / jnp.power(sigma, 6.0)
        ) * polygamma(1, shape)
        return jnp.where(shape > 100.0, asymp, direct)

    return FamilyJAXSpec(
        name="GA",
        param_names=("mu", "sigma"),
        link_fns=(log_link, log_link),
        link_inv_fns=(log_inverse, log_inverse),
        link_deriv_fns=(log_derivative, log_derivative),
        score_fns=(score_mu, score_sigma),
        hessian_fns=(hess_mu, hess_sigma),
        loglik_fn=loglik,
        # eta bounds: log mu: exp(-6)≈0.002, exp(10)≈22000; log sigma: exp(-6)..exp(3)≈20
        eta_bounds=((-6.0, 10.0), (-6.0, 3.0)),
        init_etas=(math.nan, 0.0),
    )


# ---------------------------------------------------------------------------
# PO — Poisson distribution
# ---------------------------------------------------------------------------


def make_po_spec() -> FamilyJAXSpec:
    """Build ``FamilyJAXSpec`` for the Poisson (PO) distribution.

    Single parameter: mu (log link).
    """
    eps = jnp.finfo(jnp.float64).eps

    def loglik(y, mu):
        mu = jnp.maximum(mu, eps)
        return y * jnp.log(mu) - mu - gammaln(y + 1.0)

    def score_mu(y, mu):
        mu = jnp.maximum(mu, eps)
        return y / mu - 1.0

    def hess_mu(y, mu):
        mu = jnp.maximum(mu, eps)
        # Use expected (Fisher) Hessian: E[-d2l/dmu2] = 1/mu
        # This is more stable than the observed Hessian -y/mu^2
        return -jnp.ones_like(y) / mu

    return FamilyJAXSpec(
        name="PO",
        param_names=("mu",),
        link_fns=(log_link,),
        link_inv_fns=(log_inverse,),
        link_deriv_fns=(log_derivative,),
        score_fns=(score_mu,),
        hessian_fns=(hess_mu,),
        loglik_fn=loglik,
        # eta bounds: log mu: exp(-6)≈0.002, exp(8)≈3000
        eta_bounds=((-6.0, 8.0),),
        init_etas=(math.nan,),
    )


# ---------------------------------------------------------------------------
# BI — Binomial distribution
# ---------------------------------------------------------------------------


def make_bi_spec(bd: float = 1.0) -> FamilyJAXSpec:
    """Build ``FamilyJAXSpec`` for the Binomial (BI) distribution.

    Parameters
    ----------
    bd : float
        Binomial denominator (number of trials).  Defaults to 1 (Bernoulli).
        For general binomial, pass the fixed denominator value.
        When ``bd`` varies per observation, use the NumPy RS path instead.

    Single estimable parameter: mu (logit link).
    """
    eps = jnp.finfo(jnp.float64).eps
    _bd = float(bd)

    def loglik(y, mu):
        mu = jnp.clip(mu, eps, 1.0 - eps)
        if _bd == 1.0:
            return y * jnp.log(mu) + (1.0 - y) * jnp.log(1.0 - mu)
        bd_arr = jnp.asarray(_bd, dtype=jnp.float64)
        y_counts = jnp.where((y > 0.0) & (y < 1.0), jnp.round(y * bd_arr), y)
        log_comb = (
            gammaln(bd_arr + 1.0)
            - gammaln(y_counts + 1.0)
            - gammaln(bd_arr - y_counts + 1.0)
        )
        return (
            log_comb + y_counts * jnp.log(mu) + (bd_arr - y_counts) * jnp.log(1.0 - mu)
        )

    def score_mu(y, mu):
        mu = jnp.clip(mu, eps, 1.0 - eps)
        if _bd == 1.0:
            return y / mu - (1.0 - y) / (1.0 - mu)
        bd_arr = jnp.asarray(_bd, dtype=jnp.float64)
        y_counts = jnp.where((y > 0.0) & (y < 1.0), jnp.round(y * bd_arr), y)
        return (y_counts - bd_arr * mu) / (mu * (1.0 - mu))

    def hess_mu(y, mu):
        mu = jnp.clip(mu, eps, 1.0 - eps)
        if _bd == 1.0:
            # Expected (Fisher) Hessian for Bernoulli: -1/(mu*(1-mu))
            return -jnp.ones_like(y) / (mu * (1.0 - mu))
        bd_arr = jnp.asarray(_bd, dtype=jnp.float64)
        return -bd_arr * jnp.ones_like(y) / (mu * (1.0 - mu))

    return FamilyJAXSpec(
        name="BI",
        param_names=("mu",),
        link_fns=(logit_link,),
        link_inv_fns=(logit_inverse,),
        link_deriv_fns=(logit_derivative,),
        score_fns=(score_mu,),
        hessian_fns=(hess_mu,),
        loglik_fn=loglik,
        # eta bounds: logit mu: sigmoid(-8)≈0.0003, sigmoid(8)≈0.9997
        eta_bounds=((-8.0, 8.0),),
        init_etas=(0.0,),
    )


# ---------------------------------------------------------------------------
# WEI — Weibull distribution
# ---------------------------------------------------------------------------


def make_wei_spec() -> FamilyJAXSpec:
    """Build ``FamilyJAXSpec`` for the Weibull (WEI) distribution.

    Parameters: mu (log link, scale λ), sigma (log link, shape k).
    Uses R's parameterisation: dweibull(x, scale=mu, shape=sigma).
    Hessian uses Fisher information (expected), matching R gamlss.
    """
    eps = jnp.finfo(jnp.float64).eps

    def loglik(y, mu, sigma):
        y = jnp.maximum(y, eps)
        mu = jnp.maximum(mu, eps)
        sigma = jnp.maximum(sigma, eps)
        return (
            jnp.log(sigma)
            - jnp.log(mu)
            + (sigma - 1.0) * (jnp.log(y) - jnp.log(mu))
            - jnp.power(y / mu, sigma)
        )

    # AD-based score (exact)
    def _loglik_scalar(y_s, mu_s, sigma_s):
        y_s = jnp.maximum(y_s, eps)
        mu_s = jnp.maximum(mu_s, eps)
        sigma_s = jnp.maximum(sigma_s, eps)
        return (
            jnp.log(sigma_s)
            - jnp.log(mu_s)
            + (sigma_s - 1.0) * (jnp.log(y_s) - jnp.log(mu_s))
            - jnp.power(y_s / mu_s, sigma_s)
        )

    _score_mu_scalar = jax.grad(_loglik_scalar, argnums=1)
    _score_sigma_scalar = jax.grad(_loglik_scalar, argnums=2)
    _score_mu_vmap = jax.vmap(_score_mu_scalar)
    _score_sigma_vmap = jax.vmap(_score_sigma_scalar)

    def score_mu(y, mu, sigma):
        return _score_mu_vmap(
            jnp.asarray(y, dtype=jnp.float64),
            jnp.asarray(mu, dtype=jnp.float64),
            jnp.asarray(sigma, dtype=jnp.float64),
        )

    def score_sigma(y, mu, sigma):
        return _score_sigma_vmap(
            jnp.asarray(y, dtype=jnp.float64),
            jnp.asarray(mu, dtype=jnp.float64),
            jnp.asarray(sigma, dtype=jnp.float64),
        )

    # Expected (Fisher) Hessian — matches R gamlss WEI
    def hess_mu(y, mu, sigma):
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.asarray(sigma, dtype=jnp.float64)
        val = -jnp.square(sigma) / jnp.square(mu)
        return jnp.where(val < -eps, val, -eps) * jnp.ones_like(y)

    def hess_sigma(y, mu, sigma):
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        # R uses constant 1.82368 ≈ trigamma(1) empirical value
        val = -1.82368 / jnp.square(sigma)
        return jnp.where(val < -eps, val, -eps) * jnp.ones_like(y)

    return FamilyJAXSpec(
        name="WEI",
        param_names=("mu", "sigma"),
        link_fns=(log_link, log_link),
        link_inv_fns=(log_inverse, log_inverse),
        link_deriv_fns=(log_derivative, log_derivative),
        score_fns=(score_mu, score_sigma),
        hessian_fns=(hess_mu, hess_sigma),
        loglik_fn=loglik,
        # eta bounds: log mu: exp(-6)..exp(10); log sigma (shape): exp(-3)..exp(4)≈55
        eta_bounds=((-6.0, 10.0), (-3.0, 4.0)),
        init_etas=(math.nan, 0.0),
    )


# ---------------------------------------------------------------------------
# TF — Student-t distribution (3 parameters)
# ---------------------------------------------------------------------------


def make_tf_spec() -> FamilyJAXSpec:
    """Build ``FamilyJAXSpec`` for the Student-t (TF) distribution.

    Parameters: mu (identity), sigma (log), nu (log, degrees of freedom).
    Scores are handwritten to avoid repeated AD tracing in the RS loop.
    Hessians use stable diagonal Fisher-information approximations for IRLS.
    """
    eps = jnp.finfo(jnp.float64).eps

    def _cast(y, mu, sigma, nu):
        return (
            jnp.asarray(y, dtype=jnp.float64),
            jnp.asarray(mu, dtype=jnp.float64),
            jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps),
            jnp.maximum(jnp.asarray(nu, dtype=jnp.float64), eps),
        )

    def loglik(y, mu, sigma, nu):
        y, mu, sigma, nu = _cast(y, mu, sigma, nu)
        z = (y - mu) / sigma
        return (
            gammaln((nu + 1.0) / 2.0)
            - gammaln(nu / 2.0)
            - 0.5 * jnp.log(nu * math.pi)
            - jnp.log(sigma)
            - ((nu + 1.0) / 2.0) * jnp.log1p(jnp.square(z) / nu)
        )

    def score_mu(y, mu, sigma, nu):
        y, mu, sigma, nu = _cast(y, mu, sigma, nu)
        resid = y - mu
        denom = nu * jnp.square(sigma) + jnp.square(resid)
        return resid * (nu + 1.0) / jnp.maximum(denom, eps)

    def score_sigma(y, mu, sigma, nu):
        y, mu, sigma, nu = _cast(y, mu, sigma, nu)
        resid2 = jnp.square(y - mu)
        denom = nu * jnp.square(sigma) + resid2
        return -1.0 / sigma + (nu + 1.0) * resid2 / (sigma * jnp.maximum(denom, eps))

    def score_nu(y, mu, sigma, nu):
        y, mu, sigma, nu = _cast(y, mu, sigma, nu)
        z2 = jnp.square((y - mu) / sigma)
        return (
            0.5 * digamma((nu + 1.0) / 2.0)
            - 0.5 * digamma(nu / 2.0)
            - 0.5 / nu
            - 0.5 * jnp.log1p(z2 / nu)
            + (nu + 1.0) * z2 / (2.0 * nu * jnp.maximum(nu + z2, eps))
        )

    def hess_mu(y, mu, sigma, nu):
        y, mu, sigma, nu = _cast(y, mu, sigma, nu)
        val = -(nu + 1.0) / ((nu + 3.0) * jnp.square(sigma))
        return jnp.minimum(val, -eps) * jnp.ones_like(y)

    def hess_sigma(y, mu, sigma, nu):
        y, mu, sigma, nu = _cast(y, mu, sigma, nu)
        val = -(2.0 * nu) / ((nu + 3.0) * jnp.square(sigma))
        return jnp.minimum(val, -eps) * jnp.ones_like(y)

    def hess_nu(y, mu, sigma, nu):
        y, mu, sigma, nu = _cast(y, mu, sigma, nu)
        v2 = 0.5 * nu
        v3 = 0.5 * (nu + 1.0)
        val = 0.25 * (
            polygamma(1, v3)
            - polygamma(1, v2)
            + (2.0 * (nu + 5.0)) / (nu * (nu + 1.0) * (nu + 3.0))
        )
        return jnp.minimum(val, -1e-15) * jnp.ones_like(y)

    # TF nu link: log with clip to avoid extreme values
    def nu_link(nu):
        nu = jnp.maximum(jnp.asarray(nu, dtype=jnp.float64), eps)
        return jnp.log(nu)

    def nu_inverse(eta):
        return jnp.maximum(jnp.exp(jnp.clip(eta, -10.0, 10.0)), eps)

    def nu_derivative(eta):
        return jnp.maximum(jnp.exp(jnp.clip(eta, -10.0, 10.0)), eps)

    return FamilyJAXSpec(
        name="TF",
        param_names=("mu", "sigma", "nu"),
        link_fns=(identity_link, log_link, nu_link),
        link_inv_fns=(identity_inverse, log_inverse, nu_inverse),
        link_deriv_fns=(identity_derivative, log_derivative, nu_derivative),
        score_fns=(score_mu, score_sigma, score_nu),
        hessian_fns=(hess_mu, hess_sigma, hess_nu),
        loglik_fn=loglik,
        # eta bounds: identity mu (wide); log sigma: exp(-6)..exp(6); log nu: exp(-1)..exp(6)
        eta_bounds=((-1e6, 1e6), (-6.0, 6.0), (-1.0, 6.0)),
        init_etas=(math.nan, math.nan, math.log(7.0)),
    )


# Deliberately imported after the core spec definitions: the flagship builders
# use function-local imports of ``FamilyJAXSpec`` to break the cycle when this
# module is imported first.  Keep the late import.
from .jax_flagship_specs import (  # noqa: E402
    FLAGSHIP_SPEC_BUILDERS,
    make_bccg_spec,
    make_bcpe_spec,
    make_bct_spec,
    make_be_spec,
    make_beinf_spec,
    make_gu_spec,
    make_ig_spec,
    make_jsu_spec,
    make_lo_spec,
    make_logno_spec,
    make_nbi_spec,
    make_nbii_spec,
    make_pe_spec,
    make_shash_spec,
    make_wei3_spec,
    make_zabi_spec,
    make_zaga_spec,
    make_zibi_spec,
    make_zip_spec,
)

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_SPEC_BUILDERS: dict[str, Callable[[], FamilyJAXSpec]] = {
    "NO": make_no_spec,
    "GA": make_ga_spec,
    "PO": make_po_spec,
    "BI": make_bi_spec,
    "WEI": make_wei_spec,
    "TF": make_tf_spec,
    **FLAGSHIP_SPEC_BUILDERS,
}

_SPEC_CACHE: dict[str, FamilyJAXSpec] = {}


def get_jax_spec(family_name: str, **kwargs) -> FamilyJAXSpec:
    """Return a cached ``FamilyJAXSpec`` for the given family name."""
    lookup = (
        str(family_name).upper()
        if str(family_name).upper() in _SPEC_BUILDERS
        else family_name
    )
    key = lookup if not kwargs else f"{lookup}_{kwargs}"
    if key not in _SPEC_CACHE:
        if lookup not in _SPEC_BUILDERS:
            supported = ", ".join(sorted(_SPEC_BUILDERS))
            raise KeyError(
                f"Family '{family_name}' is not supported by the JAX RS core. "
                f"Supported: {supported}. Use method='RS' for other families."
            )
        builder = _SPEC_BUILDERS[lookup]
        _SPEC_CACHE[key] = builder(**kwargs) if kwargs else builder()
    return _SPEC_CACHE[key]


def supported_families() -> list[str]:
    """Return the list of families supported by the JAX RS core."""
    return sorted(_SPEC_BUILDERS.keys())


__all__ = [
    "FamilyJAXSpec",
    "family_to_jax_spec",
    "get_jax_spec",
    "make_bccg_spec",
    "make_bcpe_spec",
    "make_bct_spec",
    "make_be_spec",
    "make_beinf_spec",
    "make_bi_spec",
    "make_ga_spec",
    "make_gu_spec",
    "make_ig_spec",
    "make_jsu_spec",
    "make_lo_spec",
    "make_logno_spec",
    "make_nbi_spec",
    "make_nbii_spec",
    "make_no_spec",
    "make_pe_spec",
    "make_po_spec",
    "make_shash_spec",
    "make_tf_spec",
    "make_wei_spec",
    "make_wei3_spec",
    "make_zabi_spec",
    "make_zaga_spec",
    "make_zibi_spec",
    "make_zip_spec",
    "register_jax_spec",
    "supported_families",
    "unregister_jax_spec",
]
