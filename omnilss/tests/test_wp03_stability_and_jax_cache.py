"""WP-0.3 verification tests: numerical guardrails, JAX JIT cache reuse, and DeepGAMLSS fixes."""
from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from omnilss.algorithms.jax_family_specs import get_jax_spec  # noqa: E402
from omnilss.algorithms.jax_rs_batch import (  # noqa: E402
    _COMPILED_BATCH_RS_KERNELS,
    batch_jax_rs_fit,
)
from omnilss.algorithms.jax_rs_core import (  # noqa: E402
    _COMPILED_RS_KERNELS,
    jax_rs_fit_core,
)
from omnilss.core.links import LogitLink  # noqa: E402
from omnilss.deep import fit_deep_gamlss, predict_deep_gamlss  # noqa: E402
from omnilss.distributions import NO, PO  # noqa: E402
from omnilss.links import (  # noqa: E402
    log_derivative,
    log_inverse,
    logshiftto2_derivative,
    logshiftto2_inverse,
    logit_inverse,
)


def test_links_overflow_and_gradient_guardrails() -> None:
    assert np.isfinite(float(log_inverse(jnp.array(800.0))))
    assert np.isfinite(float(log_derivative(jnp.array(800.0))))
    assert np.isfinite(float(logshiftto2_inverse(jnp.array(800.0))))
    assert np.isfinite(float(logshiftto2_derivative(jnp.array(800.0))))

    grad_fn = jax.grad(lambda z: logit_inverse(z))
    g_neg = float(grad_fn(jnp.array(-800.0)))
    g_pos = float(grad_fn(jnp.array(800.0)))
    assert np.isfinite(g_neg) and g_neg == pytest.approx(0.0, abs=1e-12)
    assert np.isfinite(g_pos) and g_pos == pytest.approx(0.0, abs=1e-12)

    core_grad = float(jax.grad(lambda z: LogitLink().inverse(z))(jnp.array(-800.0)))
    assert np.isfinite(core_grad) and core_grad == pytest.approx(0.0, abs=1e-12)


def test_po_fisher_expected_hessian_negative_at_zero_count() -> None:
    po = PO()
    y = jnp.array([0.0, 1.0, 5.0])
    mu = jnp.array([1.0, 2.0, 3.0])
    h = np.asarray(po.hessian_functions["mu"](y=y, mu=mu), dtype=float)
    np.testing.assert_allclose(h, np.array([-1.0, -0.5, -1.0 / 3.0]), rtol=1e-12)
    assert np.all(h < 0.0)


def test_ga_hess_sigma_small_sigma_no_cancellation() -> None:
    from scipy.special import polygamma as sp_polygamma

    spec = get_jax_spec("GA")
    hess_sigma = spec.hessian_fns[1]

    y = jnp.array([1.5, 2.0, 3.0])
    mu = jnp.array([1.5, 2.0, 3.0])
    for sig_val in (1e-4, 1e-3, 1e-2, 0.2):
        sig = jnp.full(3, sig_val, dtype=jnp.float64)
        got = float(hess_sigma(y, mu, sig)[0])
        assert np.isfinite(got)
        assert got < 0.0
        if sig_val < 0.05:
            expected_asymp = -2.0 / (sig_val**2) - 2.0 / 3.0 + (2.0 / 15.0) * (sig_val**4)
            assert got == pytest.approx(expected_asymp, rel=1e-10)
        else:
            ref = 4.0 / (sig_val**4) - 4.0 / (sig_val**6) * float(
                sp_polygamma(1, 1.0 / (sig_val**2))
            )
            assert got == pytest.approx(ref, rel=1e-12)


def test_jax_rs_core_zero_recompilation_on_repeated_same_shape_calls() -> None:
    spec = get_jax_spec("NO")
    rng = np.random.default_rng(12)
    n = 200
    x = rng.normal(size=n)
    X_mu = jnp.column_stack([jnp.ones(n), jnp.asarray(x)])
    X_sig = jnp.ones((n, 1))
    Xs = (X_mu, X_sig)

    res_list = []
    cache_sizes = []
    key = (spec.name, tuple(spec.param_names), id(spec.loglik_fn), 2, 20, 1)
    before = int(_COMPILED_RS_KERNELS[key]._cache_size()) if key in _COMPILED_RS_KERNELS else 0
    for k in range(4):
        y = jnp.asarray(1.5 + 4.5 * x + rng.normal(0.0, 0.4, size=n))
        res = jax_rs_fit_core(y=y, Xs=Xs, spec=spec, max_outer=20, max_inner=1, tol=1e-4)
        res_list.append(res)
        kernel = _COMPILED_RS_KERNELS[key]
        cache_sizes.append(int(kernel._cache_size()))

    # At most 1 new compiled XLA entry for (n=200, p=(2,1)), zero recompilations on calls 2..4
    assert cache_sizes[0] >= 1
    assert cache_sizes[0] - before <= 1
    assert all(size == cache_sizes[0] for size in cache_sizes)
    # Unclipped true large slope beta_mu[1] ~ 4.5 should be recovered cleanly
    assert float(res_list[0].betas[0][1]) == pytest.approx(4.5, abs=0.25)

    # Batch vmap also caches cleanly across repeated calls
    ys = jnp.stack([jnp.asarray(1.0 + 2.0 * x + rng.normal(0.0, 0.3, n)) for _ in range(5)])
    b_key = (spec.name, tuple(spec.param_names), id(spec.loglik_fn), 2, 15, 1)
    b_before = (
        int(_COMPILED_BATCH_RS_KERNELS[b_key]._cache_size())
        if b_key in _COMPILED_BATCH_RS_KERNELS
        else 0
    )
    batch_jax_rs_fit(ys, Xs, spec, max_outer=15, max_inner=1)
    b_after_first = int(_COMPILED_BATCH_RS_KERNELS[b_key]._cache_size())
    batch_jax_rs_fit(ys, Xs, spec, max_outer=15, max_inner=1)
    assert b_after_first >= 1
    assert b_after_first - b_before <= 1
    assert int(_COMPILED_BATCH_RS_KERNELS[b_key]._cache_size()) == b_after_first


def test_deep_gamlss_dropout_and_batch_norm_both_architectures() -> None:
    rng = np.random.default_rng(123)
    X = jnp.asarray(rng.normal(size=(120, 3)))
    y = jnp.asarray(1.0 + 2.0 * X[:, 0] - 0.5 * X[:, 1] + rng.normal(0.0, 0.3, 120))

    for shared in (False, True):
        model, params, hist = fit_deep_gamlss(
            X,
            y,
            family=NO(),
            hidden_dims=(16, 8),
            use_batch_norm=True,
            dropout_rate=0.2,
            shared_layers=shared,
            learning_rate=0.01,
            n_epochs=15,
            batch_size=32,
            validation_split=0.2,
            verbose=False,
        )
        assert np.all(np.isfinite(hist["loss"]))
        assert np.all(np.isfinite(hist["val_loss"]))
        preds = predict_deep_gamlss(model, params, X[:10])
        assert np.all(np.isfinite(preds["mu"]))
        assert np.all(preds["sigma"] > 0.0)
