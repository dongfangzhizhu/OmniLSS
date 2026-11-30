# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-JAX FamilyJAXSpec builders for the 19 additional flagship distributions.

Combined with the 6 core specs in :mod:`.jax_family_specs` (``NO``, ``GA``,
``PO``, ``BI``, ``WEI``, ``TF``), these complete the 25 flagship pure-JAX
distributions shared across single-model ``RS_JAX``, ``batch_jax_rs_fit``,
``fit_panel_gamlss``, ``WideDeepGAMLSS``, and ``bayes`` HMC.

Every kernel here runs strictly inside JAX XLA (zero NumPy/SciPy calls) under
``float64`` precision with double-``where`` NaN-gradient guards at support/point
boundaries.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax.scipy.special import betainc, digamma, gammaln, gammainc, ndtr, polygamma

from ..links import (
    identity_derivative,
    identity_inverse,
    identity_link,
    log_derivative,
    log_inverse,
    log_link,
    logit_derivative,
    logit_inverse,
    logit_link,
)


def _log_t_cdf_pos_val(arg: jnp.ndarray, df: jnp.ndarray) -> jnp.ndarray:
    """Pure-JAX ``log(pt(arg, df))`` for ``arg > 0`` via incomplete beta identity."""
    arg = jnp.asarray(arg, dtype=jnp.float64)
    df = jnp.maximum(jnp.asarray(df, dtype=jnp.float64), 1e-12)
    x_beta = df / (df + arg * arg)
    tail = 0.5 * betainc(df * 0.5, 0.5, x_beta)
    return jnp.log(jnp.maximum(1.0 - tail, 1e-300))


@jax.custom_jvp
def _log_student_t_cdf_pos(arg: jnp.ndarray, df: jnp.ndarray) -> jnp.ndarray:
    """Differentiable pure-JAX ``log(pt(arg, df))`` for ``arg > 0`` (BCT truncation)."""
    return _log_t_cdf_pos_val(arg, df)


@_log_student_t_cdf_pos.defjvp
def _log_student_t_cdf_pos_jvp(primals, tangents):
    arg, df = primals
    arg_dot, df_dot = tangents
    arg = jnp.asarray(arg, dtype=jnp.float64)
    df = jnp.maximum(jnp.asarray(df, dtype=jnp.float64), 1e-12)
    primal_out = _log_t_cdf_pos_val(arg, df)

    log_pdf = (
        gammaln(0.5 * (df + 1.0))
        - gammaln(0.5 * df)
        - 0.5 * jnp.log(df * math.pi)
        - 0.5 * (df + 1.0) * jnp.log1p((arg * arg) / df)
    )
    d_arg = jnp.exp(log_pdf - primal_out) * arg_dot

    step = 1e-4 * jnp.maximum(jnp.abs(df), 1.0)
    d_df = (
        (_log_t_cdf_pos_val(arg, df + step) - _log_t_cdf_pos_val(arg, df - step))
        / (2.0 * step)
    ) * df_dot
    return primal_out, d_arg + d_df


def _ga_hess_sigma_formula(sigma: jnp.ndarray) -> jnp.ndarray:
    """Exact expected Fisher information (-I_sigma_sigma) for Gamma(mu, sigma)."""
    shape = 1.0 / jnp.square(sigma)
    asymp = (
        -2.0 * shape
        - (2.0 / 3.0)
        + (2.0 / 15.0) / jnp.square(shape)
        - (2.0 / 21.0) / jnp.power(shape, 4.0)
    )
    direct = (4.0 / jnp.power(sigma, 4.0)) - (4.0 / jnp.power(sigma, 6.0)) * polygamma(
        1, shape
    )
    return jnp.where(shape > 100.0, asymp, direct)


def _make_ad_flagship_spec(
    *,
    name: str,
    param_names: tuple[str, ...],
    scalar_logpdf: Callable[..., jnp.ndarray],
    link_fns: tuple[Callable[..., jnp.ndarray], ...],
    link_inv_fns: tuple[Callable[..., jnp.ndarray], ...],
    link_deriv_fns: tuple[Callable[..., jnp.ndarray], ...],
    eta_bounds: tuple[tuple[float, float], ...],
    init_etas: tuple[float, ...],
    use_observed_hess: Sequence[bool] | None = None,
    hessian_overrides: dict[int, Callable[..., jnp.ndarray]] | None = None,
    score_overrides: dict[int, Callable[..., jnp.ndarray]] | None = None,
) -> Any:
    """Build a pure-JAX FamilyJAXSpec from a scalar log-pdf with safe Hessians."""
    from .jax_family_specs import FamilyJAXSpec

    n_params = len(param_names)
    obs_flags = (
        tuple(bool(v) for v in use_observed_hess)
        if use_observed_hess is not None
        else (True,) * n_params
    )
    h_ov = hessian_overrides or {}
    s_ov = score_overrides or {}
    in_axes = (0,) + (0,) * n_params
    loglik_vmap = jax.vmap(scalar_logpdf, in_axes=in_axes)

    def loglik_fn(y, *params):
        return loglik_vmap(
            jnp.asarray(y, dtype=jnp.float64),
            *[jnp.asarray(p, dtype=jnp.float64) for p in params],
        )

    score_fns_list: list[Callable[..., jnp.ndarray]] = []
    hess_fns_list: list[Callable[..., jnp.ndarray]] = []

    for k in range(n_params):
        argnum = k + 1
        grad_k = jax.grad(scalar_logpdf, argnums=argnum)
        vmap_grad_k = jax.vmap(grad_k, in_axes=in_axes)

        if k in s_ov:
            s_fn = s_ov[k]
        else:

            def s_fn(y, *params, _vg=vmap_grad_k):
                return _vg(
                    jnp.asarray(y, dtype=jnp.float64),
                    *[jnp.asarray(p, dtype=jnp.float64) for p in params],
                )

        score_fns_list.append(s_fn)

        if k in h_ov:
            h_fn = h_ov[k]
        elif obs_flags[k]:
            hess_k = jax.grad(grad_k, argnums=argnum)
            vmap_hess_k = jax.vmap(hess_k, in_axes=in_axes)

            def h_fn(y, *params, _vh=vmap_hess_k, _sf=s_fn):
                ya = jnp.asarray(y, dtype=jnp.float64)
                pa = [jnp.asarray(p, dtype=jnp.float64) for p in params]
                hv = _vh(ya, *pa)
                sv = _sf(ya, *pa)
                bhhh = -jnp.maximum(jnp.square(sv), 1e-6)
                return jnp.where(jnp.isfinite(hv) & (hv < -1e-8), hv, bhhh)

        else:

            def h_fn(y, *params, _sf=s_fn):
                ya = jnp.asarray(y, dtype=jnp.float64)
                pa = [jnp.asarray(p, dtype=jnp.float64) for p in params]
                sv = _sf(ya, *pa)
                return -jnp.maximum(jnp.square(sv), 1e-6)

        hess_fns_list.append(h_fn)

    return FamilyJAXSpec(
        name=name,
        param_names=param_names,
        link_fns=link_fns,
        link_inv_fns=link_inv_fns,
        link_deriv_fns=link_deriv_fns,
        score_fns=tuple(score_fns_list),
        hessian_fns=tuple(hess_fns_list),
        loglik_fn=loglik_fn,
        eta_bounds=eta_bounds,
        init_etas=init_etas,
    )


def make_logno_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Log-Normal (LOGNO: Y ~ exp(N(mu, sigma^2)))."""
    from .jax_family_specs import FamilyJAXSpec

    eps = float(jnp.finfo(jnp.float64).eps)
    log_2pi = math.log(2.0 * math.pi)

    def _safe_logy_sigma(y, sigma):
        y = jnp.asarray(y, dtype=jnp.float64)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        in_supp = y > 0.0
        safe_y = jnp.where(in_supp, y, 1.0)
        return in_supp, jnp.log(safe_y), sigma

    def loglik(y, mu, sigma):
        in_supp, log_y, sigma = _safe_logy_sigma(y, sigma)
        mu = jnp.asarray(mu, dtype=jnp.float64)
        z = (log_y - mu) / sigma
        ll = -log_y - jnp.log(sigma) - 0.5 * log_2pi - 0.5 * jnp.square(z)
        return jnp.where(in_supp, ll, -jnp.inf)

    def score_mu(y, mu, sigma):
        _, log_y, sigma = _safe_logy_sigma(y, sigma)
        mu = jnp.asarray(mu, dtype=jnp.float64)
        return (log_y - mu) / jnp.square(sigma)

    def score_sigma(y, mu, sigma):
        _, log_y, sigma = _safe_logy_sigma(y, sigma)
        mu = jnp.asarray(mu, dtype=jnp.float64)
        return -1.0 / sigma + jnp.square(log_y - mu) / jnp.power(sigma, 3.0)

    def hess_mu(y, mu, sigma):
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        return -jnp.ones_like(jnp.asarray(y, dtype=jnp.float64)) / jnp.square(sigma)

    def hess_sigma(y, mu, sigma):
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        return (
            -2.0 * jnp.ones_like(jnp.asarray(y, dtype=jnp.float64)) / jnp.square(sigma)
        )

    return FamilyJAXSpec(
        name="LOGNO",
        param_names=("mu", "sigma"),
        link_fns=(identity_link, log_link),
        link_inv_fns=(identity_inverse, log_inverse),
        link_deriv_fns=(identity_derivative, log_derivative),
        score_fns=(score_mu, score_sigma),
        hessian_fns=(hess_mu, hess_sigma),
        loglik_fn=loglik,
        eta_bounds=((-1e6, 1e6), (-8.0, 6.0)),
        init_etas=(math.nan, math.nan),
    )


def make_lo_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Logistic (LO) distribution."""
    from .jax_family_specs import FamilyJAXSpec

    eps = float(jnp.finfo(jnp.float64).eps)
    fisher_sigma_const = -(3.0 + math.pi * math.pi) / 9.0

    def loglik(y, mu, sigma):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu = jnp.asarray(mu, dtype=jnp.float64)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        z = (y - mu) / sigma
        # Overflow-safe logistic log-pdf: -log(sigma) - z - 2*log(1 + exp(-z))
        return -jnp.log(sigma) - z - 2.0 * jax.nn.softplus(-z)

    def score_mu(y, mu, sigma):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu = jnp.asarray(mu, dtype=jnp.float64)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        z = (y - mu) / sigma
        return jnp.tanh(0.5 * z) / sigma

    def score_sigma(y, mu, sigma):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu = jnp.asarray(mu, dtype=jnp.float64)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        z = (y - mu) / sigma
        return (-1.0 + z * jnp.tanh(0.5 * z)) / sigma

    def hess_mu(y, mu, sigma):
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        return -jnp.ones_like(jnp.asarray(y, dtype=jnp.float64)) / (
            3.0 * jnp.square(sigma)
        )

    def hess_sigma(y, mu, sigma):
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        return (
            fisher_sigma_const
            * jnp.ones_like(jnp.asarray(y, dtype=jnp.float64))
            / jnp.square(sigma)
        )

    return FamilyJAXSpec(
        name="LO",
        param_names=("mu", "sigma"),
        link_fns=(identity_link, log_link),
        link_inv_fns=(identity_inverse, log_inverse),
        link_deriv_fns=(identity_derivative, log_derivative),
        score_fns=(score_mu, score_sigma),
        hessian_fns=(hess_mu, hess_sigma),
        loglik_fn=loglik,
        eta_bounds=((-1e6, 1e6), (-8.0, 6.0)),
        init_etas=(math.nan, math.nan),
    )


def make_gu_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Gumbel (GU) distribution (R GU.R)."""
    from .jax_family_specs import FamilyJAXSpec

    eps = float(jnp.finfo(jnp.float64).eps)
    euler_gamma = 0.5772156649015329
    fisher_sigma_const = -((1.0 - euler_gamma) ** 2 + (math.pi**2) / 6.0)

    def loglik(y, mu, sigma):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu = jnp.asarray(mu, dtype=jnp.float64)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        z = (y - mu) / sigma
        exp_z = jnp.exp(jnp.minimum(z, 500.0))
        return -jnp.log(sigma) + z - exp_z

    def score_mu(y, mu, sigma):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu = jnp.asarray(mu, dtype=jnp.float64)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        z = (y - mu) / sigma
        exp_z = jnp.exp(jnp.minimum(z, 500.0))
        return (-1.0 + exp_z) / sigma

    def score_sigma(y, mu, sigma):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu = jnp.asarray(mu, dtype=jnp.float64)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        z = (y - mu) / sigma
        exp_z = jnp.exp(jnp.minimum(z, 500.0))
        return (-1.0 - z + z * exp_z) / sigma

    def hess_mu(y, mu, sigma):
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        return -jnp.ones_like(jnp.asarray(y, dtype=jnp.float64)) / jnp.square(sigma)

    def hess_sigma(y, mu, sigma):
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        return (
            fisher_sigma_const
            * jnp.ones_like(jnp.asarray(y, dtype=jnp.float64))
            / jnp.square(sigma)
        )

    return FamilyJAXSpec(
        name="GU",
        param_names=("mu", "sigma"),
        link_fns=(identity_link, log_link),
        link_inv_fns=(identity_inverse, log_inverse),
        link_deriv_fns=(identity_derivative, log_derivative),
        score_fns=(score_mu, score_sigma),
        hessian_fns=(hess_mu, hess_sigma),
        loglik_fn=loglik,
        eta_bounds=((-1e6, 1e6), (-8.0, 6.0)),
        init_etas=(math.nan, math.nan),
    )


def make_ig_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Inverse Gaussian (IG) distribution."""
    from .jax_family_specs import FamilyJAXSpec

    eps = float(jnp.finfo(jnp.float64).eps)
    log_2pi = math.log(2.0 * math.pi)

    def loglik(y, mu, sigma):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        in_supp = y > 0.0
        safe_y = jnp.where(in_supp, y, 1.0)
        ll = (
            -0.5 * log_2pi
            - jnp.log(sigma)
            - 1.5 * jnp.log(safe_y)
            - jnp.square(safe_y - mu)
            / (2.0 * jnp.square(sigma) * jnp.square(mu) * safe_y)
        )
        return jnp.where(in_supp, ll, -jnp.inf)

    def score_mu(y, mu, sigma):
        y = jnp.maximum(jnp.asarray(y, dtype=jnp.float64), eps)
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        return (y - mu) / (jnp.power(mu, 3.0) * jnp.square(sigma))

    def score_sigma(y, mu, sigma):
        y = jnp.maximum(jnp.asarray(y, dtype=jnp.float64), eps)
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        return -1.0 / sigma + jnp.square(y - mu) / (
            jnp.square(mu) * jnp.power(sigma, 3.0) * y
        )

    def hess_mu(y, mu, sigma):
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        return -jnp.ones_like(jnp.asarray(y, dtype=jnp.float64)) / (
            jnp.power(mu, 3.0) * jnp.square(sigma)
        )

    def hess_sigma(y, mu, sigma):
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        return (
            -2.0 * jnp.ones_like(jnp.asarray(y, dtype=jnp.float64)) / jnp.square(sigma)
        )

    return FamilyJAXSpec(
        name="IG",
        param_names=("mu", "sigma"),
        link_fns=(log_link, log_link),
        link_inv_fns=(log_inverse, log_inverse),
        link_deriv_fns=(log_derivative, log_derivative),
        score_fns=(score_mu, score_sigma),
        hessian_fns=(hess_mu, hess_sigma),
        loglik_fn=loglik,
        eta_bounds=((-8.0, 8.0), (-8.0, 6.0)),
        init_etas=(math.nan, math.nan),
    )


def make_wei3_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Weibull Type 3 (WEI3: E[Y] = mu)."""
    eps = float(jnp.finfo(jnp.float64).eps)

    def _scalar_logpdf(y, mu, sigma):
        mu = jnp.maximum(mu, eps)
        sigma = jnp.maximum(sigma, eps)
        safe_y = jnp.where(y > 0.0, y, 1.0)
        scale = mu / jnp.exp(gammaln(1.0 + 1.0 / sigma))
        ll = (
            jnp.log(sigma)
            - jnp.log(scale)
            + (sigma - 1.0) * (jnp.log(safe_y) - jnp.log(scale))
            - jnp.power(safe_y / scale, sigma)
        )
        return jnp.where(y > 0.0, ll, -jnp.inf)

    def hess_mu(y, mu, sigma):
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        return -jnp.square(sigma / mu) * jnp.ones_like(
            jnp.asarray(y, dtype=jnp.float64)
        )

    return _make_ad_flagship_spec(
        name="WEI3",
        param_names=("mu", "sigma"),
        scalar_logpdf=_scalar_logpdf,
        link_fns=(log_link, log_link),
        link_inv_fns=(log_inverse, log_inverse),
        link_deriv_fns=(log_derivative, log_derivative),
        eta_bounds=((-8.0, 8.0), (-6.0, 4.0)),
        init_etas=(math.nan, 0.0),
        use_observed_hess=(False, True),
        hessian_overrides={0: hess_mu},
    )


def make_nbi_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Negative Binomial Type I (NBI)."""
    from .jax_family_specs import FamilyJAXSpec

    eps = float(jnp.finfo(jnp.float64).eps)

    def loglik(y, mu, sigma):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        in_supp = (y >= 0.0) & (y == jnp.floor(y))
        ys = jnp.where(in_supp, y, 0.0)
        size = 1.0 / sigma
        ll = (
            gammaln(ys + size)
            - gammaln(size)
            - gammaln(ys + 1.0)
            + size * jnp.log(size / (size + mu))
            + ys * jnp.log(mu / (size + mu))
        )
        return jnp.where(in_supp, ll, -jnp.inf)

    def score_mu(y, mu, sigma):
        y = jnp.maximum(jnp.asarray(y, dtype=jnp.float64), 0.0)
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        return (y - mu) / (mu * (1.0 + sigma * mu))

    def score_sigma(y, mu, sigma):
        y = jnp.maximum(jnp.asarray(y, dtype=jnp.float64), 0.0)
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        size = 1.0 / sigma
        return -(size * size) * (
            digamma(y + size)
            - digamma(size)
            + jnp.log(size / (size + mu))
            + (mu - y) / (size + mu)
        )

    def hess_mu(y, mu, sigma):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        return -jnp.ones_like(y) / (mu * (1.0 + sigma * mu))

    def hess_sigma(y, mu, sigma):
        s = score_sigma(y, mu, sigma)
        return -jnp.maximum(jnp.square(s), 1e-12)

    return FamilyJAXSpec(
        name="NBI",
        param_names=("mu", "sigma"),
        link_fns=(log_link, log_link),
        link_inv_fns=(log_inverse, log_inverse),
        link_deriv_fns=(log_derivative, log_derivative),
        score_fns=(score_mu, score_sigma),
        hessian_fns=(hess_mu, hess_sigma),
        loglik_fn=loglik,
        eta_bounds=((-8.0, 10.0), (-10.0, 6.0)),
        init_etas=(math.nan, -1.0),
    )


def make_nbii_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Negative Binomial Type II (NBII)."""
    from .jax_family_specs import FamilyJAXSpec

    eps = float(jnp.finfo(jnp.float64).eps)

    def loglik(y, mu, sigma):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        in_supp = (y >= 0.0) & (y == jnp.floor(y))
        ys = jnp.where(in_supp, y, 0.0)
        size = mu / sigma
        log_nb = (
            gammaln(ys + size)
            - gammaln(size)
            - gammaln(ys + 1.0)
            + size * jnp.log(size / (size + mu))
            + ys * jnp.log(mu / (size + mu))
        )
        log_pois = -mu + ys * jnp.log(mu) - gammaln(ys + 1.0)
        ll = jnp.where(sigma < 1e-4, log_pois, log_nb)
        return jnp.where(in_supp, ll, -jnp.inf)

    def score_mu(y, mu, sigma):
        y = jnp.maximum(jnp.asarray(y, dtype=jnp.float64), 0.0)
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        size = mu / sigma
        return (1.0 / sigma) * (digamma(y + size) - digamma(size) - jnp.log1p(sigma))

    def score_sigma(y, mu, sigma):
        y = jnp.maximum(jnp.asarray(y, dtype=jnp.float64), 0.0)
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        size = mu / sigma
        term1 = -(mu / jnp.square(sigma)) * (
            digamma(y + size) - digamma(size) - jnp.log1p(sigma)
        )
        term2 = (y - mu) / (sigma * (1.0 + sigma))
        return term1 + term2

    def hess_mu(y, mu, sigma):
        # Exact Fisher info E[-d^2 l / dmu^2] falls back from trigamma diff when >= 0
        s = score_mu(y, mu, sigma)
        mu_s = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma_s = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        ys = jnp.maximum(jnp.asarray(y, dtype=jnp.float64), 0.0)
        size = mu_s / sigma_s
        obs = jnp.square(1.0 / sigma_s) * (polygamma(1, ys + size) - polygamma(1, size))
        fisher = -1.0 / (mu_s * (1.0 + sigma_s))
        fallback = -jnp.maximum(jnp.square(s), 1e-12)
        return jnp.where(obs < -1e-12, obs, jnp.minimum(fisher, fallback))

    def hess_sigma(y, mu, sigma):
        s = score_sigma(y, mu, sigma)
        return -jnp.maximum(jnp.square(s), 1e-12)

    return FamilyJAXSpec(
        name="NBII",
        param_names=("mu", "sigma"),
        link_fns=(log_link, log_link),
        link_inv_fns=(log_inverse, log_inverse),
        link_deriv_fns=(log_derivative, log_derivative),
        score_fns=(score_mu, score_sigma),
        hessian_fns=(hess_mu, hess_sigma),
        loglik_fn=loglik,
        eta_bounds=((-8.0, 10.0), (-10.0, 6.0)),
        init_etas=(math.nan, -1.0),
    )


def make_zip_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Zero-Inflated Poisson (ZIP)."""
    eps = float(jnp.finfo(jnp.float64).eps)

    def _scalar_logpdf(y, mu, sigma):
        mu = jnp.maximum(mu, eps)
        sigma = jnp.clip(sigma, eps, 1.0 - eps)
        in_supp = (y >= 0.0) & (y == jnp.floor(y))
        ys = jnp.where(in_supp, y, 0.0)
        is_zero = ys == 0.0
        log_zero = jnp.logaddexp(jnp.log(sigma), jnp.log1p(-sigma) - mu)
        log_pos = jnp.log1p(-sigma) - mu + ys * jnp.log(mu) - gammaln(ys + 1.0)
        ll = jnp.where(is_zero, log_zero, log_pos)
        return jnp.where(in_supp, ll, -jnp.inf)

    return _make_ad_flagship_spec(
        name="ZIP",
        param_names=("mu", "sigma"),
        scalar_logpdf=_scalar_logpdf,
        link_fns=(log_link, logit_link),
        link_inv_fns=(log_inverse, logit_inverse),
        link_deriv_fns=(log_derivative, logit_derivative),
        eta_bounds=((-8.0, 10.0), (-10.0, 10.0)),
        init_etas=(math.nan, -1.5),
    )


def make_zaga_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Zero-Adjusted Gamma (ZAGA)."""
    from .jax_family_specs import FamilyJAXSpec

    eps = float(jnp.finfo(jnp.float64).eps)

    def loglik(y, mu, sigma, nu):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        nu = jnp.clip(jnp.asarray(nu, dtype=jnp.float64), eps, 1.0 - eps)
        safe_y = jnp.where(y > 0.0, y, 1.0)
        shape = 1.0 / jnp.square(sigma)
        scale = mu * jnp.square(sigma)
        log_ga = (
            (shape - 1.0) * jnp.log(safe_y)
            - safe_y / scale
            - gammaln(shape)
            - shape * jnp.log(scale)
        )
        log_zero = jnp.log(nu)
        log_pos = jnp.log1p(-nu) + log_ga
        ll = jnp.where(y == 0.0, log_zero, log_pos)
        return jnp.where(y < 0.0, -jnp.inf, ll)

    def score_mu(y, mu, sigma, nu):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        safe_y = jnp.where(y > 0.0, y, 1.0)
        s = (safe_y - mu) / (jnp.square(mu) * jnp.square(sigma))
        return jnp.where(y > 0.0, s, 0.0)

    def score_sigma(y, mu, sigma, nu):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        safe_y = jnp.where(y > 0.0, y, 1.0)
        shape = 1.0 / jnp.square(sigma)
        s = (2.0 / jnp.power(sigma, 3.0)) * (
            (safe_y / mu)
            - jnp.log(safe_y)
            + jnp.log(mu)
            + jnp.log(jnp.square(sigma))
            - 1.0
            + digamma(shape)
        )
        return jnp.where(y > 0.0, s, 0.0)

    def score_nu(y, mu, sigma, nu):
        y = jnp.asarray(y, dtype=jnp.float64)
        nu = jnp.clip(jnp.asarray(nu, dtype=jnp.float64), eps, 1.0 - eps)
        return jnp.where(y == 0.0, 1.0 / nu, -1.0 / (1.0 - nu))

    def hess_mu(y, mu, sigma, nu):
        mu = jnp.maximum(jnp.asarray(mu, dtype=jnp.float64), eps)
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        nu = jnp.clip(jnp.asarray(nu, dtype=jnp.float64), eps, 1.0 - eps)
        return (
            -(1.0 - nu)
            / (jnp.square(mu) * jnp.square(sigma))
            * jnp.ones_like(jnp.asarray(y, dtype=jnp.float64))
        )

    def hess_sigma(y, mu, sigma, nu):
        sigma = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float64), eps)
        nu = jnp.clip(jnp.asarray(nu, dtype=jnp.float64), eps, 1.0 - eps)
        return (
            (1.0 - nu)
            * _ga_hess_sigma_formula(sigma)
            * jnp.ones_like(jnp.asarray(y, dtype=jnp.float64))
        )

    def hess_nu(y, mu, sigma, nu):
        nu = jnp.clip(jnp.asarray(nu, dtype=jnp.float64), eps, 1.0 - eps)
        return (
            -1.0 / (nu * (1.0 - nu)) * jnp.ones_like(jnp.asarray(y, dtype=jnp.float64))
        )

    return FamilyJAXSpec(
        name="ZAGA",
        param_names=("mu", "sigma", "nu"),
        link_fns=(log_link, log_link, logit_link),
        link_inv_fns=(log_inverse, log_inverse, logit_inverse),
        link_deriv_fns=(log_derivative, log_derivative, logit_derivative),
        score_fns=(score_mu, score_sigma, score_nu),
        hessian_fns=(hess_mu, hess_sigma, hess_nu),
        loglik_fn=loglik,
        eta_bounds=((-8.0, 10.0), (-6.0, 4.0), (-10.0, 10.0)),
        init_etas=(math.nan, 0.0, -1.0),
    )


def _make_binomial_zero_spec(name: str, *, altered: bool, bd: float = 1.0) -> Any:
    """Shared pure-JAX builder for ZIBI / ZABI with fixed binomial denominator bd."""
    eps = float(jnp.finfo(jnp.float64).eps)
    bd_val = float(max(bd, 1.0))

    def _scalar_logpdf(y, mu, nu):
        mu = jnp.clip(mu, eps, 1.0 - eps)
        nu = jnp.clip(nu, eps, 1.0 - eps)
        in_supp = (y >= 0.0) & (y <= bd_val) & (y == jnp.floor(y))
        ys = jnp.where(in_supp, y, 0.0)
        log_base = (
            math.lgamma(bd_val + 1.0)
            - gammaln(ys + 1.0)
            - gammaln(bd_val - ys + 1.0)
            + ys * jnp.log(mu)
            + (bd_val - ys) * jnp.log1p(-mu)
        )
        log_f0 = bd_val * jnp.log1p(-mu)
        if altered:
            # 1 - f0 computed safely from log_f0 = bd*log1p(-mu) <= 0
            log_1mf0 = jnp.log(-jnp.expm1(jnp.minimum(log_f0, -1e-15)))
            log_pos = jnp.log1p(-nu) + log_base - log_1mf0
            ll = jnp.where(ys == 0.0, jnp.log(nu), log_pos)
        else:
            log_at0 = jnp.logaddexp(jnp.log(nu), jnp.log1p(-nu) + log_f0)
            log_pos = jnp.log1p(-nu) + log_base
            ll = jnp.where(ys == 0.0, log_at0, log_pos)
        return jnp.where(in_supp, ll, -jnp.inf)

    return _make_ad_flagship_spec(
        name=name,
        param_names=("mu", "nu"),
        scalar_logpdf=_scalar_logpdf,
        link_fns=(logit_link, logit_link),
        link_inv_fns=(logit_inverse, logit_inverse),
        link_deriv_fns=(logit_derivative, logit_derivative),
        eta_bounds=((-10.0, 10.0), (-10.0, 10.0)),
        init_etas=(math.nan, -1.5),
    )


def make_zibi_spec(bd: float = 1.0) -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Zero-Inflated Binomial (ZIBI)."""
    return _make_binomial_zero_spec("ZIBI", altered=False, bd=bd)


def make_zabi_spec(bd: float = 1.0) -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Zero-Altered Binomial (ZABI)."""
    return _make_binomial_zero_spec("ZABI", altered=True, bd=bd)


def make_be_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Beta (BE: mean/precision parameterization)."""
    from .jax_family_specs import FamilyJAXSpec

    eps = float(jnp.finfo(jnp.float64).eps)

    def _ab(mu, sigma):
        mu = jnp.clip(jnp.asarray(mu, dtype=jnp.float64), eps, 1.0 - eps)
        sigma = jnp.clip(jnp.asarray(sigma, dtype=jnp.float64), 1e-4, 1.0 - 1e-4)
        s2 = jnp.square(sigma)
        phi = (1.0 - s2) / s2
        return (
            jnp.maximum(mu * phi, eps),
            jnp.maximum((1.0 - mu) * phi, eps),
            phi,
            sigma,
        )

    def loglik(y, mu, sigma):
        y = jnp.asarray(y, dtype=jnp.float64)
        a, b, _, _ = _ab(mu, sigma)
        in_supp = (y > 0.0) & (y < 1.0)
        ys = jnp.where(in_supp, y, 0.5)
        ll = (
            gammaln(a + b)
            - gammaln(a)
            - gammaln(b)
            + (a - 1.0) * jnp.log(ys)
            + (b - 1.0) * jnp.log1p(-ys)
        )
        return jnp.where(in_supp, ll, -jnp.inf)

    def score_mu(y, mu, sigma):
        y = jnp.clip(jnp.asarray(y, dtype=jnp.float64), eps, 1.0 - eps)
        a, b, phi, _ = _ab(mu, sigma)
        return phi * (jnp.log(y) - jnp.log1p(-y) - digamma(a) + digamma(b))

    def score_sigma(y, mu, sigma):
        y = jnp.clip(jnp.asarray(y, dtype=jnp.float64), eps, 1.0 - eps)
        mu_c = jnp.clip(jnp.asarray(mu, dtype=jnp.float64), eps, 1.0 - eps)
        a, b, _, sig_c = _ab(mu_c, sigma)
        dphi_dsig = -2.0 / jnp.power(sig_c, 3.0)
        dl_da = jnp.log(y) - digamma(a) + digamma(a + b)
        dl_db = jnp.log1p(-y) - digamma(b) + digamma(a + b)
        return dphi_dsig * (mu_c * dl_da + (1.0 - mu_c) * dl_db)

    def hess_mu(y, mu, sigma):
        a, b, phi, _ = _ab(mu, sigma)
        info = jnp.square(phi) * (polygamma(1, a) + polygamma(1, b))
        return -jnp.maximum(info, eps) * jnp.ones_like(
            jnp.asarray(y, dtype=jnp.float64)
        )

    def hess_sigma(y, mu, sigma):
        mu_c = jnp.clip(jnp.asarray(mu, dtype=jnp.float64), eps, 1.0 - eps)
        a, b, _, sig_c = _ab(mu_c, sigma)
        dphi_dsig = -2.0 / jnp.power(sig_c, 3.0)
        quad = (
            jnp.square(mu_c) * polygamma(1, a)
            + jnp.square(1.0 - mu_c) * polygamma(1, b)
            - polygamma(1, a + b)
        )
        info = jnp.square(dphi_dsig) * jnp.maximum(quad, eps)
        return -jnp.maximum(info, eps) * jnp.ones_like(
            jnp.asarray(y, dtype=jnp.float64)
        )

    return FamilyJAXSpec(
        name="BE",
        param_names=("mu", "sigma"),
        link_fns=(logit_link, logit_link),
        link_inv_fns=(logit_inverse, logit_inverse),
        link_deriv_fns=(logit_derivative, logit_derivative),
        score_fns=(score_mu, score_sigma),
        hessian_fns=(hess_mu, hess_sigma),
        loglik_fn=loglik,
        eta_bounds=((-10.0, 10.0), (-8.0, 8.0)),
        init_etas=(math.nan, -1.0),
    )


def make_beinf_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Beta Inflated (BEINF: [0, 1])."""
    from .jax_family_specs import FamilyJAXSpec

    eps = float(jnp.finfo(jnp.float64).eps)

    def _params(mu, sigma, nu, tau):
        mu = jnp.clip(jnp.asarray(mu, dtype=jnp.float64), eps, 1.0 - eps)
        sigma = jnp.clip(jnp.asarray(sigma, dtype=jnp.float64), 1e-4, 1.0 - 1e-4)
        nu = jnp.maximum(jnp.asarray(nu, dtype=jnp.float64), eps)
        tau = jnp.maximum(jnp.asarray(tau, dtype=jnp.float64), eps)
        s2 = jnp.square(sigma)
        phi = (1.0 - s2) / s2
        a = jnp.maximum(mu * phi, eps)
        b = jnp.maximum((1.0 - mu) * phi, eps)
        return mu, sigma, nu, tau, a, b, phi

    def loglik(y, mu, sigma, nu, tau):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu, sigma, nu, tau, a, b, _ = _params(mu, sigma, nu, tau)
        in_mid = (y > 0.0) & (y < 1.0)
        ym = jnp.where(in_mid, y, 0.5)
        log_denom = jnp.log1p(nu + tau)
        log_beta = (
            gammaln(a + b)
            - gammaln(a)
            - gammaln(b)
            + (a - 1.0) * jnp.log(ym)
            + (b - 1.0) * jnp.log1p(-ym)
        )
        log_0 = jnp.log(nu) - log_denom
        log_1 = jnp.log(tau) - log_denom
        log_c = log_beta - log_denom
        ll = jnp.where(y == 0.0, log_0, jnp.where(y == 1.0, log_1, log_c))
        return jnp.where((y < 0.0) | (y > 1.0), -jnp.inf, ll)

    def score_mu(y, mu, sigma, nu, tau):
        y = jnp.asarray(y, dtype=jnp.float64)
        _, _, _, _, a, b, phi = _params(mu, sigma, nu, tau)
        in_mid = (y > 0.0) & (y < 1.0)
        ym = jnp.where(in_mid, y, 0.5)
        s = phi * (jnp.log(ym) - jnp.log1p(-ym) - digamma(a) + digamma(b))
        return jnp.where(in_mid, s, 0.0)

    def score_sigma(y, mu, sigma, nu, tau):
        y = jnp.asarray(y, dtype=jnp.float64)
        mu_c, sig_c, _, _, a, b, _ = _params(mu, sigma, nu, tau)
        in_mid = (y > 0.0) & (y < 1.0)
        ym = jnp.where(in_mid, y, 0.5)
        dphi_dsig = -2.0 / jnp.power(sig_c, 3.0)
        dl_da = jnp.log(ym) - digamma(a) + digamma(a + b)
        dl_db = jnp.log1p(-ym) - digamma(b) + digamma(a + b)
        return jnp.where(in_mid, dphi_dsig * (mu_c * dl_da + (1.0 - mu_c) * dl_db), 0.0)

    def score_nu(y, mu, sigma, nu, tau):
        y = jnp.asarray(y, dtype=jnp.float64)
        _, _, nu_c, tau_c, _, _, _ = _params(mu, sigma, nu, tau)
        denom = 1.0 + nu_c + tau_c
        return jnp.where(y == 0.0, 1.0 / nu_c - 1.0 / denom, -1.0 / denom)

    def score_tau(y, mu, sigma, nu, tau):
        y = jnp.asarray(y, dtype=jnp.float64)
        _, _, nu_c, tau_c, _, _, _ = _params(mu, sigma, nu, tau)
        denom = 1.0 + nu_c + tau_c
        return jnp.where(y == 1.0, 1.0 / tau_c - 1.0 / denom, -1.0 / denom)

    def hess_mu(y, mu, sigma, nu, tau):
        _, _, nu_c, tau_c, a, b, phi = _params(mu, sigma, nu, tau)
        pc = 1.0 / (1.0 + nu_c + tau_c)
        info = pc * jnp.square(phi) * (polygamma(1, a) + polygamma(1, b))
        return -jnp.maximum(info, eps) * jnp.ones_like(
            jnp.asarray(y, dtype=jnp.float64)
        )

    def hess_sigma(y, mu, sigma, nu, tau):
        mu_c, sig_c, nu_c, tau_c, a, b, _ = _params(mu, sigma, nu, tau)
        pc = 1.0 / (1.0 + nu_c + tau_c)
        dphi_dsig = -2.0 / jnp.power(sig_c, 3.0)
        quad = (
            jnp.square(mu_c) * polygamma(1, a)
            + jnp.square(1.0 - mu_c) * polygamma(1, b)
            - polygamma(1, a + b)
        )
        info = pc * jnp.square(dphi_dsig) * jnp.maximum(quad, eps)
        return -jnp.maximum(info, eps) * jnp.ones_like(
            jnp.asarray(y, dtype=jnp.float64)
        )

    def hess_nu(y, mu, sigma, nu, tau):
        _, _, nu_c, tau_c, _, _, _ = _params(mu, sigma, nu, tau)
        denom = 1.0 + nu_c + tau_c
        return (
            -(1.0 + tau_c)
            / (nu_c * jnp.square(denom))
            * jnp.ones_like(jnp.asarray(y, dtype=jnp.float64))
        )

    def hess_tau(y, mu, sigma, nu, tau):
        _, _, nu_c, tau_c, _, _, _ = _params(mu, sigma, nu, tau)
        denom = 1.0 + nu_c + tau_c
        return (
            -(1.0 + nu_c)
            / (tau_c * jnp.square(denom))
            * jnp.ones_like(jnp.asarray(y, dtype=jnp.float64))
        )

    return FamilyJAXSpec(
        name="BEINF",
        param_names=("mu", "sigma", "nu", "tau"),
        link_fns=(logit_link, logit_link, log_link, log_link),
        link_inv_fns=(logit_inverse, logit_inverse, log_inverse, log_inverse),
        link_deriv_fns=(
            logit_derivative,
            logit_derivative,
            log_derivative,
            log_derivative,
        ),
        score_fns=(score_mu, score_sigma, score_nu, score_tau),
        hessian_fns=(hess_mu, hess_sigma, hess_nu, hess_tau),
        loglik_fn=loglik,
        eta_bounds=((-10.0, 10.0), (-8.0, 8.0), (-10.0, 6.0), (-10.0, 6.0)),
        init_etas=(math.nan, -1.0, -1.5, -1.5),
    )


def make_pe_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Power Exponential (PE) distribution."""
    eps = float(jnp.finfo(jnp.float64).eps)

    def _scalar_logpdf(y, mu, sigma, nu):
        sigma = jnp.maximum(sigma, eps)
        nu = jnp.maximum(nu, eps)
        log_c = 0.5 * (
            -(2.0 / nu) * math.log(2.0) + gammaln(1.0 / nu) - gammaln(3.0 / nu)
        )
        c = jnp.exp(log_c)
        z = (y - mu) / sigma
        # Smooth double-where around z=0 so |z|^nu gradient is finite for all nu > 0
        z_safe = jnp.sqrt(jnp.square(z / c) + 1e-30)
        return (
            -jnp.log(sigma)
            + jnp.log(nu)
            - log_c
            - 0.5 * jnp.power(z_safe, nu)
            - (1.0 + 1.0 / nu) * math.log(2.0)
            - gammaln(1.0 / nu)
        )

    return _make_ad_flagship_spec(
        name="PE",
        param_names=("mu", "sigma", "nu"),
        scalar_logpdf=_scalar_logpdf,
        link_fns=(identity_link, log_link, log_link),
        link_inv_fns=(identity_inverse, log_inverse, log_inverse),
        link_deriv_fns=(identity_derivative, log_derivative, log_derivative),
        eta_bounds=((-1e6, 1e6), (-6.0, 6.0), (-1.5, 3.0)),
        init_etas=(math.nan, math.nan, math.log(2.0)),
        use_observed_hess=(False, False, True),
    )


def _boxcox_z_scalar(
    y: jnp.ndarray, mu: jnp.ndarray, sigma: jnp.ndarray, nu: jnp.ndarray
) -> jnp.ndarray:
    use_log = jnp.abs(nu) < 1e-6
    safe_nu = jnp.where(use_log, 1e-6, nu)
    ratio = y / mu
    log_r = jnp.log(ratio)
    z_bc = (jnp.power(ratio, safe_nu) - 1.0) / (safe_nu * sigma)
    z_tay = (log_r + 0.5 * nu * jnp.square(log_r)) / sigma
    return jnp.where(use_log, z_tay, z_bc)


def make_bccg_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Box-Cox Cole and Green (BCCG)."""
    eps = float(jnp.finfo(jnp.float64).eps)
    log_2pi = math.log(2.0 * math.pi)

    def _scalar_logpdf(y, mu, sigma, nu):
        in_supp = y > 0.0
        ys = jnp.where(in_supp, y, 1.0)
        mu = jnp.maximum(mu, eps)
        sigma = jnp.maximum(sigma, eps)
        z = _boxcox_z_scalar(ys, mu, sigma, nu)
        use_log = jnp.abs(nu) < 1e-6
        safe_abs_nu = jnp.where(use_log, 1e-6, jnp.abs(nu))
        arg = 1.0 / (sigma * safe_abs_nu)
        trunc = jnp.where(use_log, 0.0, jnp.log(jnp.maximum(ndtr(arg), eps)))
        ll = (
            -0.5 * log_2pi
            - jnp.log(sigma)
            - nu * jnp.log(mu)
            + (nu - 1.0) * jnp.log(ys)
            - 0.5 * jnp.square(z)
            - trunc
        )
        return jnp.where(in_supp, ll, -jnp.inf)

    return _make_ad_flagship_spec(
        name="BCCG",
        param_names=("mu", "sigma", "nu"),
        scalar_logpdf=_scalar_logpdf,
        link_fns=(identity_link, log_link, identity_link),
        link_inv_fns=(identity_inverse, log_inverse, identity_inverse),
        link_deriv_fns=(identity_derivative, log_derivative, identity_derivative),
        eta_bounds=((1e-4, 1e6), (-6.0, 4.0), (-5.0, 5.0)),
        init_etas=(math.nan, math.nan, 0.1),
        use_observed_hess=(False, False, False),
    )


def make_bcpe_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Box-Cox Power Exponential (BCPE)."""
    eps = float(jnp.finfo(jnp.float64).eps)

    def _scalar_logpdf(y, mu, sigma, nu, tau):
        in_supp = y > 0.0
        ys = jnp.where(in_supp, y, 1.0)
        mu = jnp.maximum(mu, eps)
        sigma = jnp.maximum(sigma, eps)
        tau = jnp.maximum(tau, eps)
        z = _boxcox_z_scalar(ys, mu, sigma, nu)

        log_c = 0.5 * (
            -(2.0 / tau) * math.log(2.0) + gammaln(1.0 / tau) - gammaln(3.0 / tau)
        )
        c = jnp.exp(log_c)
        z_safe = jnp.sqrt(jnp.square(z / c) + 1e-30)
        log_fz = (
            jnp.log(tau)
            - log_c
            - 0.5 * jnp.power(z_safe, tau)
            - (1.0 + 1.0 / tau) * math.log(2.0)
            - gammaln(1.0 / tau)
        )
        jacobian = -jnp.log(sigma) - nu * jnp.log(mu) + (nu - 1.0) * jnp.log(ys)

        use_log = jnp.abs(nu) < 1e-6
        safe_abs_nu = jnp.where(use_log, 1e-6, jnp.abs(nu))
        t_trunc = 1.0 / (sigma * safe_abs_nu)
        s_trunc = 0.5 * jnp.power(t_trunc / c, tau)
        cdf_trunc = 0.5 * (1.0 + gammainc(1.0 / tau, s_trunc))
        log_ftrunc = jnp.where(use_log, 0.0, jnp.log(jnp.maximum(cdf_trunc, eps)))
        return jnp.where(in_supp, jacobian + log_fz - log_ftrunc, -jnp.inf)

    # First-order grad via BHHH (gammainc has no 2nd-order rule w.r.t. shape 1/tau in JAX)
    return _make_ad_flagship_spec(
        name="BCPE",
        param_names=("mu", "sigma", "nu", "tau"),
        scalar_logpdf=_scalar_logpdf,
        link_fns=(identity_link, log_link, identity_link, log_link),
        link_inv_fns=(identity_inverse, log_inverse, identity_inverse, log_inverse),
        link_deriv_fns=(
            identity_derivative,
            log_derivative,
            identity_derivative,
            log_derivative,
        ),
        eta_bounds=((1e-4, 1e6), (-6.0, 4.0), (-5.0, 5.0), (-1.0, 3.0)),
        init_etas=(math.nan, math.nan, 0.1, math.log(2.0)),
        use_observed_hess=(False, False, False, False),
    )


def make_bct_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Box-Cox t (BCT) distribution."""
    eps = float(jnp.finfo(jnp.float64).eps)

    def _scalar_logpdf(y, mu, sigma, nu, tau):
        in_supp = y > 0.0
        ys = jnp.where(in_supp, y, 1.0)
        mu = jnp.maximum(mu, eps)
        sigma = jnp.maximum(sigma, eps)
        tau = jnp.maximum(tau, eps)
        z = _boxcox_z_scalar(ys, mu, sigma, nu)

        log_norm = (
            gammaln(0.5 * (tau + 1.0))
            - gammaln(0.5 * tau)
            - 0.5 * jnp.log(tau * math.pi)
        )
        jacobian = -jnp.log(sigma) - nu * jnp.log(mu) + (nu - 1.0) * jnp.log(ys)
        kernel = -0.5 * (tau + 1.0) * jnp.log1p(jnp.square(z) / tau)

        use_log = jnp.abs(nu) < 1e-6
        safe_abs_nu = jnp.where(use_log, 1e-6, jnp.abs(nu))
        arg = 1.0 / (sigma * safe_abs_nu)
        trunc = jnp.where(use_log, 0.0, _log_student_t_cdf_pos(arg, tau))
        return jnp.where(in_supp, log_norm + jacobian + kernel - trunc, -jnp.inf)

    # First-order grad via BHHH (_log_student_t_cdf_pos custom_jvp has 1st-order AD rule)
    return _make_ad_flagship_spec(
        name="BCT",
        param_names=("mu", "sigma", "nu", "tau"),
        scalar_logpdf=_scalar_logpdf,
        link_fns=(identity_link, log_link, identity_link, log_link),
        link_inv_fns=(identity_inverse, log_inverse, identity_inverse, log_inverse),
        link_deriv_fns=(
            identity_derivative,
            log_derivative,
            identity_derivative,
            log_derivative,
        ),
        eta_bounds=((1e-4, 1e6), (-6.0, 4.0), (-5.0, 5.0), (-0.5, 5.0)),
        init_etas=(math.nan, math.nan, 0.1, math.log(10.0)),
        use_observed_hess=(False, False, False, False),
    )


def make_shash_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Sinh-Arcsinh (SHASH) distribution."""
    eps = float(jnp.finfo(jnp.float64).eps)
    log_2pi = math.log(2.0 * math.pi)

    def _scalar_logpdf(y, mu, sigma, nu, tau):
        sigma = jnp.maximum(sigma, eps)
        nu = jnp.maximum(nu, eps)
        tau = jnp.maximum(tau, eps)
        z = (y - mu) / sigma
        asinh_z = jnp.arcsinh(z)
        e_pos = jnp.exp(jnp.clip(tau * asinh_z, -500.0, 500.0))
        e_neg = jnp.exp(jnp.clip(-nu * asinh_z, -500.0, 500.0))
        r = 0.5 * (e_pos - e_neg)
        c = 0.5 * (tau * e_pos + nu * e_neg)
        return (
            -jnp.log(sigma)
            - 0.5 * log_2pi
            - 0.5 * jnp.log1p(jnp.square(z))
            + jnp.log(jnp.maximum(c, eps))
            - 0.5 * jnp.square(r)
        )

    return _make_ad_flagship_spec(
        name="SHASH",
        param_names=("mu", "sigma", "nu", "tau"),
        scalar_logpdf=_scalar_logpdf,
        link_fns=(identity_link, log_link, log_link, log_link),
        link_inv_fns=(identity_inverse, log_inverse, log_inverse, log_inverse),
        link_deriv_fns=(
            identity_derivative,
            log_derivative,
            log_derivative,
            log_derivative,
        ),
        eta_bounds=((-1e6, 1e6), (-6.0, 6.0), (-3.0, 3.0), (-3.0, 3.0)),
        init_etas=(math.nan, math.nan, 0.0, 0.0),
        use_observed_hess=(False, False, False, False),
    )


def make_jsu_spec() -> Any:
    """Build pure-JAX ``FamilyJAXSpec`` for Johnson SU (JSU) distribution (mean/sd parameterization)."""
    eps = float(jnp.finfo(jnp.float64).eps)
    log_2pi = math.log(2.0 * math.pi)

    def _scalar_logpdf(y, mu, sigma, nu, tau):
        sigma = jnp.maximum(sigma, eps)
        tau = jnp.maximum(tau, eps)
        rtau = 1.0 / tau
        huge = rtau < 1e-7
        safe_rtau = jnp.where(huge, 1e-7, rtau)
        w = jnp.where(huge, 1.0, jnp.exp(jnp.minimum(jnp.square(safe_rtau), 500.0)))
        omega = -nu * rtau
        c = jnp.power(
            jnp.maximum(0.5 * (w - 1.0) * (w * jnp.cosh(2.0 * omega) + 1.0), eps), -0.5
        )
        loc = mu + c * sigma * jnp.sqrt(w) * jnp.sinh(omega)
        z = (y - loc) / (c * sigma)
        r = -nu + jnp.arcsinh(z) / rtau
        return (
            -jnp.log(sigma)
            - jnp.log(c)
            - jnp.log(rtau)
            - 0.5 * jnp.log1p(jnp.square(z))
            - 0.5 * log_2pi
            - 0.5 * jnp.square(r)
        )

    return _make_ad_flagship_spec(
        name="JSU",
        param_names=("mu", "sigma", "nu", "tau"),
        scalar_logpdf=_scalar_logpdf,
        link_fns=(identity_link, log_link, identity_link, log_link),
        link_inv_fns=(identity_inverse, log_inverse, identity_inverse, log_inverse),
        link_deriv_fns=(
            identity_derivative,
            log_derivative,
            identity_derivative,
            log_derivative,
        ),
        eta_bounds=((-1e6, 1e6), (-6.0, 6.0), (-8.0, 8.0), (-2.5, 4.0)),
        init_etas=(math.nan, math.nan, 0.0, 0.0),
        use_observed_hess=(False, False, False, False),
    )


FLAGSHIP_SPEC_BUILDERS: dict[str, Callable[..., Any]] = {
    "LOGNO": make_logno_spec,
    "WEI3": make_wei3_spec,
    "NBI": make_nbi_spec,
    "NBII": make_nbii_spec,
    "ZAGA": make_zaga_spec,
    "ZIP": make_zip_spec,
    "ZIBI": make_zibi_spec,
    "ZABI": make_zabi_spec,
    "BE": make_be_spec,
    "BEINF": make_beinf_spec,
    "IG": make_ig_spec,
    "BCCG": make_bccg_spec,
    "BCPE": make_bcpe_spec,
    "BCT": make_bct_spec,
    "SHASH": make_shash_spec,
    "JSU": make_jsu_spec,
    "PE": make_pe_spec,
    "LO": make_lo_spec,
    "GU": make_gu_spec,
}

__all__ = [
    "FLAGSHIP_SPEC_BUILDERS",
    "make_bccg_spec",
    "make_bcpe_spec",
    "make_bct_spec",
    "make_be_spec",
    "make_beinf_spec",
    "make_gu_spec",
    "make_ig_spec",
    "make_jsu_spec",
    "make_lo_spec",
    "make_logno_spec",
    "make_nbi_spec",
    "make_nbii_spec",
    "make_pe_spec",
    "make_shash_spec",
    "make_wei3_spec",
    "make_zabi_spec",
    "make_zaga_spec",
    "make_zibi_spec",
    "make_zip_spec",
]
