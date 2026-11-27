"""Tests for WP-1.3: JAX-first custom distributions, custom smoothers, and lazy exports."""

from __future__ import annotations

import subprocess
import sys

import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
import pytest

from omnilss import (
    CustomFamily,
    FamilyDefinition,
    JAXDistribution,
    NO,
    family_to_jax_spec,
    gamlss,
    list_custom_smoothers,
    make_custom_family,
    predict,
    predict_params,
    predict_quantiles,
    register_family,
    register_smoother,
    residuals,
    summary,
    unregister_family,
    unregister_smoother,
    vcov,
)
from omnilss.algorithms.jax_rs_batch import batch_jax_rs_fit
from omnilss.smoother_admission import UnsupportedSmootherError


class CustomNormal(JAXDistribution):
    name = "CustomNO_WP13"
    parameters = ("mu", "sigma")
    links = {"mu": "identity", "sigma": "log"}

    @staticmethod
    def log_prob(y, mu, sigma):
        s = jnp.maximum(sigma, 1e-8)
        return -0.5 * jnp.log(2.0 * jnp.pi) - jnp.log(s) - 0.5 * ((y - mu) / s) ** 2

    @staticmethod
    def cdf(y, mu, sigma):
        return 0.5 * (1.0 + jsp.erf((y - mu) / (jnp.maximum(sigma, 1e-8) * jnp.sqrt(2.0))))

    @staticmethod
    def quantile(p, mu, sigma):
        return mu + sigma * jnp.sqrt(2.0) * jsp.erfinv(2.0 * jnp.clip(p, 1e-12, 1.0 - 1e-12) - 1.0)


class CustomLaplace(JAXDistribution):
    name = "CustomLaplace_WP13"
    parameters = ("mu", "sigma")
    links = {"mu": "identity", "sigma": "log"}
    hessian_mode = "scoring"

    @staticmethod
    def log_prob(y, mu, sigma):
        s = jnp.maximum(sigma, 1e-8)
        return -jnp.log(2.0 * s) - jnp.sqrt((y - mu) ** 2 + 1e-4) / s


def test_custom_normal_matches_builtin_across_engines() -> None:
    rng = np.random.default_rng(2026)
    n = 120
    x = np.linspace(-1.5, 1.5, n)
    mu_true = 2.0 + 1.4 * x
    sigma_true = np.exp(-0.5 + 0.35 * x)
    y = mu_true + sigma_true * rng.standard_normal(n)
    data = {"y": y, "x": x}

    fam = CustomNormal()
    assert isinstance(fam, CustomFamily)
    assert isinstance(fam, FamilyDefinition)

    ref = gamlss("y ~ x", sigma_formula="~ x", family=NO(), data=data)
    m_rs = gamlss("y ~ x", sigma_formula="~ x", family=fam, data=data, method="RS")
    m_cg_hess = gamlss(
        "y ~ x", sigma_formula="~ x", family=fam, data=data, method="CG"
    )
    m_cg_irls = gamlss(
        "y ~ x",
        sigma_formula="~ x",
        family=fam,
        data=data,
        method="CG",
        cg_backend="irls_cross",
    )
    m_mixed = gamlss("y ~ x", sigma_formula="~ x", family=fam, data=data, method="MIXED")
    m_jax = gamlss("y ~ x", sigma_formula="~ x", family=fam, data=data, method="RS_JAX")
    m_lbfgs = gamlss("y ~ x", sigma_formula="~ x", family=fam, data=data, method="LBFGS", max_iter=50)
    m_joint = gamlss("y ~ x", sigma_formula="~ x", family=fam, data=data, method="JOINT")

    for model in (m_rs, m_cg_hess, m_cg_irls, m_mixed, m_jax, m_joint):
        assert np.isfinite(model.g_dev)
        assert abs(float(model.g_dev) - float(ref.g_dev)) < 1e-2
        np.testing.assert_allclose(model.coefficients["mu"], ref.coefficients["mu"], atol=1e-2)
        np.testing.assert_allclose(model.coefficients["sigma"], ref.coefficients["sigma"], atol=2e-2)

    assert np.isfinite(m_lbfgs.g_dev)

    # Downstream methods (summary, vcov, residuals, predict_params, predict_quantiles)
    s_text = str(summary(m_rs))
    assert "OmniLSS Summary" in s_text and "mu" in s_text
    v = vcov(m_rs)
    assert v.shape[0] == v.shape[1] == 4
    assert np.all(np.isfinite(residuals(m_rs, what="z-scores")))
    q_pred = predict_quantiles(m_rs, {"x": np.array([-1.0, 0.0, 1.0])}, quantiles=[0.1, 0.5, 0.9])
    assert len(q_pred) == 3


def test_custom_laplace_and_batch_vmap_fitting() -> None:
    rng = np.random.default_rng(7)
    k_models = 12
    n = 80
    x = np.linspace(-1.0, 1.0, n)
    X_mu = np.column_stack([np.ones(n), x])
    X_sig = np.ones((n, 1))
    ys = 1.5 + 0.8 * x[None, :] + 0.6 * rng.laplace(size=(k_models, n))

    lap = CustomLaplace()
    m_lap = gamlss("y ~ x", sigma_formula="~ 1", family=lap, data={"y": ys[0], "x": x})
    assert m_lap.converged
    assert np.isfinite(m_lap.g_dev)

    # Pass CustomFamily directly OR via family_to_jax_spec into batch_jax_rs_fit (jax.vmap)
    spec = lap.to_jax_spec()
    assert spec.name == "CustomLaplace_WP13"
    results = batch_jax_rs_fit(
        ys=jnp.asarray(ys),
        Xs_per_model=(jnp.asarray(X_mu), jnp.asarray(X_sig)),
        family_specs=lap,
        max_outer=60,
        tol=1e-4,
    )
    assert len(results) == k_models
    assert all(r.converged and np.isfinite(r.g_dev) for r in results)
    mean_slope = float(np.mean([float(r.betas[0][1]) for r in results]))
    assert abs(mean_slope - 0.8) < 0.25


def test_three_and_four_param_custom_families_overrides_and_registry() -> None:
    rng = np.random.default_rng(99)
    n = 150
    x = np.linspace(-1.0, 1.0, n)
    y_t = 1.0 + 0.9 * x + 0.7 * rng.standard_t(df=5.0, size=n)

    def student_t_log_prob(y, mu, sigma, nu):
        s = jnp.maximum(sigma, 1e-6)
        df = jnp.maximum(nu, 1e-2)
        z = (y - mu) / s
        return (
            jsp.gammaln(0.5 * (df + 1.0))
            - jsp.gammaln(0.5 * df)
            - 0.5 * jnp.log(df * jnp.pi)
            - jnp.log(s)
            - 0.5 * (df + 1.0) * jnp.log1p((z * z) / df)
        )

    t_fam = make_custom_family(
        name="CustomT_WP13",
        parameters=("mu", "sigma", "nu"),
        links={"mu": "identity", "sigma": "log", "nu": "log"},
        log_prob=student_t_log_prob,
        hessian_mode="clamped",
        hessian_overrides={
            "mu": lambda y, mu, sigma, nu: -(nu + 1.0)
            / ((nu + 3.0) * jnp.square(jnp.maximum(sigma, 1e-6)))
            * jnp.ones_like(y),
        },
        init_fn=lambda y_arr: {"nu": 6.0},
    )
    register_family(t_fam)
    try:
        fit_t_rs = gamlss(
            "y ~ x",
            sigma_formula="~ 1",
            nu_formula="~ 1",
            family="CustomT_WP13",
            data={"y": y_t, "x": x},
            method="RS",
        )
        fit_t_jax = gamlss(
            "y ~ x",
            sigma_formula="~ 1",
            nu_formula="~ 1",
            family="CustomT_WP13",
            data={"y": y_t, "x": x},
            method="RS_JAX",
        )
        assert np.isfinite(fit_t_rs.g_dev) and fit_t_rs.converged
        assert np.isfinite(fit_t_jax.g_dev) and fit_t_jax.converged
        assert abs(fit_t_rs.g_dev - fit_t_jax.g_dev) < 0.5
        preds_t = predict_params(fit_t_rs, {"x": np.array([-0.5, 0.5])})
        assert set(preds_t) >= {"mu", "sigma", "nu"}
    finally:
        unregister_family("CustomT_WP13")

    # 4-parameter sinh-arcsinh skewed heavy-tailed custom family (mu, sigma, nu, tau)
    def shash_log_prob(y, mu, sigma, nu, tau):
        s = jnp.maximum(sigma, 1e-6)
        t = jnp.maximum(tau, 1e-3)
        z = (y - mu) / s
        r = t * jnp.arcsinh(z) - nu
        sr = jnp.sinh(r)
        cr = jnp.cosh(r)
        return (
            -0.5 * jnp.log(2.0 * jnp.pi)
            - jnp.log(s)
            + jnp.log(t)
            + jnp.log(cr)
            - 0.5 * jnp.log1p(z * z)
            - 0.5 * (sr * sr)
        )

    shash_fam = make_custom_family(
        name="CustomSHASH_WP13",
        parameters=("mu", "sigma", "nu", "tau"),
        links={"mu": "identity", "sigma": "log", "nu": "identity", "tau": "log"},
        log_prob=shash_log_prob,
        hessian_mode="scoring",
        init_fn=lambda y_arr: {"nu": 0.1, "tau": 1.0},
    )
    y_skew = 2.0 + 0.5 * x + rng.normal(scale=0.6, size=n) + 0.25 * rng.exponential(scale=0.5, size=n)
    fit_4p = gamlss(
        "y ~ x",
        sigma_formula="~ 1",
        nu_formula="~ 1",
        tau_formula="~ 1",
        family=shash_fam,
        data={"y": y_skew, "x": x},
        method="RS",
    )
    assert np.isfinite(fit_4p.g_dev)
    assert set(fit_4p.fitted_values) == {"mu", "sigma", "nu", "tau"}


def test_custom_smoother_protocol_gcv_and_newdata_prediction() -> None:
    def fourier_basis(x, kwargs):
        k = int(kwargs.get("k", 4))
        lo, hi = float(np.min(x)), float(np.max(x))
        scale = max(hi - lo, 1e-8)
        z = 2.0 * np.pi * (x - lo) / scale
        cols = []
        for m in range(1, k + 1):
            cols.append(np.sin(m * z))
            cols.append(np.cos(m * z))
        return np.column_stack(cols), {"k": k, "lo": lo, "scale": scale}

    def fourier_penalty(n_basis, state):
        freqs = np.repeat(np.arange(1, state["k"] + 1, dtype=np.float64) ** 4, 2)
        return np.diag(freqs[:n_basis])

    def fourier_predict(x_new, state):
        z = 2.0 * np.pi * (x_new - state["lo"]) / state["scale"]
        cols = []
        for m in range(1, state["k"] + 1):
            cols.append(np.sin(m * z))
            cols.append(np.cos(m * z))
        return np.column_stack(cols)

    register_smoother("fourier_wp13", fourier_basis, fourier_penalty, fourier_predict)
    try:
        assert "fourier_wp13" in list_custom_smoothers()
        rng = np.random.default_rng(10)
        x = np.linspace(0.0, 1.0, 100)
        y = np.sin(2.0 * np.pi * x) + 0.15 * rng.standard_normal(100)

        m_df = gamlss(
            "y ~ fourier_wp13(x, df=4, k=4)",
            family=NO(),
            data={"y": y, "x": x},
        )
        m_gcv = gamlss(
            "y ~ fourier_wp13(x, method='GCV', k=4)",
            family=NO(),
            data={"y": y, "x": x},
        )
        assert m_df.converged and m_gcv.converged
        assert abs(m_df.get_smooth_info("mu")[0]["edf"] - 4.0) < 0.75

        x_new = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
        preds = predict(m_gcv, newdata={"x": x_new})
        assert preds.shape == (5,) and np.all(np.isfinite(preds))
        assert np.corrcoef(preds, np.sin(2.0 * np.pi * x_new))[0, 1] > 0.98

        # Built-in un-admitted R smoothers must remain fail-closed
        with pytest.raises(UnsupportedSmootherError):
            gamlss("y ~ lo(x)", family=NO(), data={"y": y, "x": x})
    finally:
        unregister_smoother("fourier_wp13")
        assert "fourier_wp13" not in list_custom_smoothers()


def test_wp13_lazy_import_preservation() -> None:
    code = "\n".join(
        [
            "import sys, omnilss",
            "heavy = [m for m in ('jax', 'scipy.stats', 'pandas', 'matplotlib', 'sklearn') if m in sys.modules]",
            "assert not heavy, f'Eagerly imported: {heavy}'",
            "for name in ('CustomFamily', 'JAXDistribution', 'make_custom_family', 'register_family', 'unregister_family', 'family_to_jax_spec', 'CustomSmootherSpec', 'register_smoother', 'unregister_smoother', 'list_custom_smoothers'):",
            "    assert name in omnilss.__all__",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
