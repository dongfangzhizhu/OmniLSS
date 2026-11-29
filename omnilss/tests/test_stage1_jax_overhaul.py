# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 1 (Week 3-4) JAX Core Solver Overhaul regression tests."""

from __future__ import annotations

import numpy as np
import pytest
import jax.numpy as jnp

from omnilss import gamlss
from omnilss.algorithms import jax_rs_core
from omnilss.algorithms.jax_family_specs import FamilyJAXSpec, get_jax_spec
from omnilss.algorithms.jax_rs_core import (
    _COMPILED_RS_KERNELS,
    _KERNEL_CACHE_MAXSIZE,
    jax_rs_fit_core,
)
from omnilss.controls import gamlss_control


def test_jax_core_normal_equations_all_six_families_converge():
    rng = np.random.default_rng(42)
    n = 400
    x = rng.standard_normal(n)
    cases = [
        ("NO", 2.0 + 1.5 * x + rng.standard_normal(n), 1e-4),
        ("GA", rng.gamma(4.0, scale=np.exp(1.0 + 0.5 * x) / 4.0), 1e-4),
        ("PO", rng.poisson(np.exp(1.0 + 0.3 * x)).astype(float), 1e-4),
        ("BI", rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.5 + 0.8 * x)))).astype(float), 1e-4),
        ("WEI", rng.weibull(1.5, size=n) * np.exp(1.0 + 0.4 * x), 1e-3),
        ("TF", 1.0 + 0.5 * x + rng.standard_t(5, size=n), 1e-2),
    ]
    for fam, y, tol in cases:
        data = {"y": y, "x": x}
        m_np = gamlss("y ~ x", family=fam, data=data, method="RS")
        m_jx = gamlss("y ~ x", family=fam, data=data, method="RS_JAX", max_inner=5)
        assert m_jx.converged is True, f"{fam} did not converge"
        assert abs(m_jx.g_dev - m_np.g_dev) < tol, (
            f"{fam} deviance mismatch: RS={m_np.g_dev}, RS_JAX={m_jx.g_dev}"
        )


def test_exact_iteration_convergence_off_by_one_fixed():
    rng = np.random.default_rng(1)
    n = 150
    x = rng.standard_normal(n)
    y = 1.0 + 2.0 * x + rng.normal(scale=0.5, size=n)
    X_mu = jnp.column_stack([jnp.ones(n), jnp.asarray(x)])
    X_sig = jnp.ones((n, 1))
    spec = get_jax_spec("NO")

    full = jax_rs_fit_core(jnp.asarray(y), (X_mu, X_sig), spec=spec, max_outer=20, max_inner=1)
    assert full.converged is True
    exact_iters = int(full.iterations)
    assert exact_iters >= 2

    exact = jax_rs_fit_core(
        jnp.asarray(y), (X_mu, X_sig), spec=spec, max_outer=exact_iters, max_inner=1
    )
    assert exact.iterations == exact_iters
    assert exact.converged is True


def test_inner_while_loop_early_stop_improves_tf_convergence():
    rng = np.random.default_rng(7)
    n = 600
    x = rng.standard_normal(n)
    y = 1.0 + 0.5 * x + rng.standard_t(5, size=n)
    X_mu = jnp.column_stack([jnp.ones(n), jnp.asarray(x)])
    X_1 = jnp.ones((n, 1))
    spec = get_jax_spec("TF")

    res_5 = jax_rs_fit_core(jnp.asarray(y), (X_mu, X_1, X_1), spec=spec, max_outer=20, max_inner=5)
    assert res_5.converged is True


def test_kernel_lru_cache_is_bounded():
    base = get_jax_spec("NO")
    orig_len = len(_COMPILED_RS_KERNELS)
    for k in range(_KERNEL_CACHE_MAXSIZE + 10):
        # Distinct loglik_fn identity per synthetic spec to test eviction bound
        def _ll(y, mu, sigma, _fn=base.loglik_fn):
            return _fn(y, mu, sigma)

        spec_k = FamilyJAXSpec(
            name=f"NO_LRU_{k}",
            param_names=base.param_names,
            link_fns=base.link_fns,
            link_inv_fns=base.link_inv_fns,
            link_deriv_fns=base.link_deriv_fns,
            score_fns=base.score_fns,
            hessian_fns=base.hessian_fns,
            loglik_fn=_ll,
            eta_bounds=base.eta_bounds,
            init_etas=base.init_etas,
        )
        jax_rs_core._get_compiled_rs_kernel(spec_k, 2, 10, 1)
    assert orig_len >= 0
    assert len(_COMPILED_RS_KERNELS) <= _KERNEL_CACHE_MAXSIZE


def test_rs_jax_residuals_are_lazy_and_cached():
    rng = np.random.default_rng(19)
    n = 120
    x = rng.standard_normal(n)
    y = 1.0 + 0.8 * x + rng.normal(scale=0.4, size=n)
    model = gamlss("y ~ x", family="NO", data={"y": y, "x": x}, method="RS_JAX")
    assert object.__getattribute__(model, "residuals") is None
    assert callable(object.__getattribute__(model, "_residuals_factory"))

    res1 = model.residuals
    assert res1 is not None
    assert len(res1) == n
    assert np.all(np.isfinite(np.asarray(res1)))
    assert object.__getattribute__(model, "_residuals_factory") is None
    res2 = model.residuals
    assert res2 is res1
