# SPDX-License-Identifier: GPL-3.0-or-later
"""WP-2.3 tests: JAX Bayesian bridge, Laplace warm-start, preconditioned HMC, NumPyro/BlackJAX."""

from __future__ import annotations

from types import ModuleType, SimpleNamespace
import subprocess
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from omnilss import (
    BayesianModelSpec,
    BlackJAXBridge,
    GA,
    JAXDistribution,
    LaplacePosterior,
    NO,
    NumPyroBridge,
    PO,
    PosteriorSamples,
    TF,
    build_bayesian_spec,
    coef,
    gamlss,
    laplace_approximation,
    sample_hmc,
    sample_posterior,
    to_blackjax_logdensity,
    to_numpyro_model,
    vcov,
)


def test_laplace_matches_exact_conjugate_normal_posterior_and_vcov() -> None:
    rng = np.random.default_rng(11)
    n = 180
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    y = 1.2 + 2.1 * x1 - 0.9 * x2 + rng.normal(0.0, 0.6, size=n)
    data = {"y": y, "x1": x1, "x2": x2}

    model = gamlss("y ~ x1 + x2", sigma_formula="~ 1", family=NO(), data=data, method="RS")

    # Flat prior: Laplace matches frequentist MLE & vcov
    lap_flat = model.laplace_approximation(prior_scale=None, refine_map=True)
    assert isinstance(lap_flat, LaplacePosterior)
    np.testing.assert_allclose(lap_flat.mean["mu"], np.asarray(coef(model, "mu")), rtol=1e-5)
    np.testing.assert_allclose(lap_flat.cov, np.asarray(vcov(model)), rtol=1e-3, atol=1e-5)

    # Informative Gaussian prior: conditional precision of mu matches Q_0 + sigma^-2 X^T X
    sigma_prior = 2.0
    lap_inf = laplace_approximation(model, prior_scale={"mu": sigma_prior, "sigma": 5.0})
    X_mu = np.column_stack([np.ones(n), x1, x2])
    sigma_hat = float(np.exp(lap_inf.mean["sigma"][0]))
    expected_prec_mu = (X_mu.T @ X_mu) / (sigma_hat**2) + np.eye(3) / (sigma_prior**2)
    got_prec = np.linalg.inv(lap_inf.cov)[:3, :3]
    np.testing.assert_allclose(got_prec, expected_prec_mu, rtol=1e-3, atol=1e-3)

    assert np.isfinite(lap_inf.log_evidence)
    ci = lap_inf.credible_intervals(0.95)
    assert ci["mu"]["lower"][1] < 2.1 < ci["mu"]["upper"][1]
    assert ci["mu"]["lower"][2] < -0.9 < ci["mu"]["upper"][2]
    assert "LaplacePosterior" in lap_inf.summary()

    draws = lap_inf.sample(n_samples=200, seed=3)
    assert draws["mu"].shape == (200, 3)
    pred_p = lap_inf.predict_posterior_params(
        newdata={"x1": np.array([0.0, 1.0]), "x2": np.array([0.0, -1.0])},
        n_samples=80,
        seed=4,
    )
    assert pred_p["mu"].shape == (80, 2)
    assert np.all(pred_p["sigma"] > 0.0)


def test_smooth_gmrf_prior_and_hmc_posterior_convergence() -> None:
    rng = np.random.default_rng(22)
    n = 120
    x = np.linspace(0.0, 1.0, n)
    y_no = 1.0 + np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.25, size=n)
    m_smooth = gamlss("y ~ pb(x)", sigma_formula="~ 1", family=NO(), data={"y": y_no, "x": x}, method="RS")

    spec_sm = build_bayesian_spec(m_smooth, prior_scale=10.0, include_smooth_prior=True)
    assert isinstance(spec_sm, BayesianModelSpec)
    assert len(spec_sm.smooth_blocks) >= 1
    assert np.linalg.norm(spec_sm.prior_precision) > 1.0

    # HMC on NO parametric + GA skewed models
    x1 = rng.normal(0.0, 1.0, size=140)
    y_ga = rng.gamma(shape=4.0, scale=np.exp(0.7 + 0.4 * x1) / 4.0)
    m_ga = gamlss("y ~ x1", sigma_formula="~ 1", family=GA(), data={"y": y_ga, "x1": x1}, method="RS")

    post_ga = m_ga.sample_posterior(
        backend="jax_hmc", num_warmup=250, num_draws=300, num_chains=4, seed=5
    )
    assert isinstance(post_ga, PosteriorSamples)
    assert post_ga.backend == "jax_hmc"
    assert 0.45 <= post_ga.accept_rate <= 0.98
    assert max(float(np.max(v)) for v in post_ga.rhat.values()) < 1.08
    assert min(float(np.min(v)) for v in post_ga.ess.values()) > 30.0

    ci = post_ga.credible_intervals(0.95)
    np.testing.assert_allclose(ci["mu"]["mean"], post_ga.laplace.mean["mu"], atol=0.1)
    assert ci["mu"]["lower"][1] < 0.4 < ci["mu"]["upper"][1]

    arviz_d = post_ga.to_arviz_dict()
    assert arviz_d["beta_mu"].shape == (4, 300, 2)
    assert "PosteriorSamples" in post_ga.summary()

    qs = post_ga.predict_posterior_quantiles(
        [0.1, 0.5, 0.9], newdata={"x1": np.array([-1.0, 0.0, 1.0])}, max_draws=200
    )
    assert np.all(qs[0.1] < qs[0.5]) and np.all(qs[0.5] < qs[0.9])

    # HMC on penalized smooth pb(x) model
    post_sm = sample_hmc(
        m_smooth, num_warmup=150, num_draws=150, num_chains=2, seed=9
    )
    assert np.all(np.isfinite(post_sm.flat_samples))
    assert 0.40 <= post_sm.accept_rate <= 0.99


def test_bayesian_bridge_multifamily_3param_offsets_weights_and_custom_jax() -> None:
    rng = np.random.default_rng(33)
    n = 150
    x = rng.normal(0.0, 1.0, size=n)
    log_exp = rng.uniform(-0.5, 0.5, size=n)
    w = 1.0 + 0.3 * (np.arange(n) % 3)

    # PO with offset + weights
    mu_po = np.exp(0.5 + 0.4 * x + log_exp)
    y_po = rng.poisson(mu_po).astype(np.float64)
    m_po = gamlss(
        "y ~ x + offset(log_exp)",
        family=PO(),
        data={"y": y_po, "x": x, "log_exp": log_exp},
        weights=w,
        method="RS",
    )
    post_po = sample_posterior(
        m_po, backend="jax_hmc", num_warmup=150, num_draws=150, num_chains=2, seed=1
    )
    assert np.all(np.isfinite(post_po.flat_samples))
    preds_po = post_po.predict_posterior_params(
        newdata={"x": np.array([0.0, 1.0]), "log_exp": np.array([0.0, 0.5])},
        max_draws=50,
    )
    assert preds_po["mu"].shape == (50, 2)
    assert np.all(preds_po["mu"] > 0.0)

    # 3-param TF
    y_tf = 1.0 + 0.7 * x + rng.standard_t(df=5, size=n) * 0.5
    m_tf = gamlss(
        "y ~ x",
        sigma_formula="~ 1",
        parameter_formulas={"nu": "~ 1"},
        family=TF(),
        data={"y": y_tf, "x": x},
        method="RS",
    )
    post_tf = m_tf.sample_posterior(
        backend="jax_hmc", num_warmup=120, num_draws=120, num_chains=2, seed=2
    )
    assert set(post_tf.samples) == {"mu", "sigma", "nu"}
    assert np.all(np.isfinite(post_tf.flat_samples))

    # Custom WP-1.3 JAXDistribution
    class _CustomNormalBayes(JAXDistribution):
        name = "CustomNormal_WP23"
        parameters = ("mu", "sigma")
        links = {"mu": "identity", "sigma": "log"}

        @staticmethod
        def log_prob(y, mu, sigma):
            s = jnp.maximum(sigma, 1e-8)
            z = (y - mu) / s
            return -0.5 * jnp.log(2.0 * jnp.pi) - jnp.log(s) - 0.5 * z * z

    y_cn = 2.0 + 1.1 * x + rng.normal(0.0, 0.4, size=n)
    m_cn = gamlss("y ~ x", family=_CustomNormalBayes(), data={"y": y_cn, "x": x}, method="RS")
    lap_cn = m_cn.laplace_approximation()
    assert lap_cn.mean["mu"][1] == pytest.approx(1.1, abs=0.2)


def test_blackjax_bridge_logdensity_whitening_and_mocked_nuts(monkeypatch) -> None:
    rng = np.random.default_rng(44)
    n = 120
    x = rng.normal(0.0, 1.0, size=n)
    y = 1.0 + 1.5 * x + rng.normal(0.0, 0.5, size=n)
    model = gamlss("y ~ x", family=NO(), data={"y": y, "x": x}, method="RS")

    for whiten in (False, True):
        bridge = model.to_blackjax_logdensity(whiten=whiten)
        assert isinstance(bridge, BlackJAXBridge)
        lp, grad = jax.value_and_grad(bridge.logdensity_fn)(bridge.initial_position)
        assert np.isfinite(float(lp))
        assert float(jnp.max(jnp.abs(grad))) < 1e-5
        unpacked = bridge.unpack_position(bridge.initial_position)
        np.testing.assert_allclose(unpacked["mu"], bridge.laplace.mean["mu"], rtol=1e-6)

    # Helpful ImportError when blackjax absent
    monkeypatch.delitem(sys.modules, "blackjax", raising=False)
    real_import = __import__

    def _block_blackjax(name, *args, **kwargs):
        if name == "blackjax":
            raise ImportError("no blackjax")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _block_blackjax)
    with pytest.raises(ImportError, match="omnilss\\[bayes\\]"):
        to_blackjax_logdensity(model).run_nuts(num_warmup=5, num_samples=5, num_chains=1)
    monkeypatch.undo()

    # Lightweight NamedTuple pytree stub verifying BlackJAXBridge.run_nuts integration
    from typing import NamedTuple

    class _BJState(NamedTuple):
        position: jnp.ndarray

    class _BJInfo(NamedTuple):
        acceptance_rate: float

    def _window_adaptation(alg_fn, logdensity):
        del alg_fn, logdensity

        def _run(key, init_pos, num_steps=10):
            del key, num_steps
            return (_BJState(position=init_pos), {"step_size": 0.1}), None

        return _BJRun(_run)

    class _BJRun:
        def __init__(self, run_fn):
            self.run = run_fn

    def _nuts(logdensity, **params):
        del logdensity, params

        def _step(key, state):
            noise = 0.02 * jax.random.normal(key, shape=state.position.shape, dtype=jnp.float64)
            return _BJState(position=state.position + noise), _BJInfo(acceptance_rate=0.82)

        return SimpleNamespace(step=_step)

    stub_blackjax = ModuleType("blackjax")
    stub_blackjax.window_adaptation = _window_adaptation  # type: ignore[attr-defined]
    stub_blackjax.nuts = _nuts  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "blackjax", stub_blackjax)

    post_bj = sample_posterior(
        model, backend="blackjax", num_warmup=10, num_draws=20, num_chains=2, seed=0
    )
    assert post_bj.backend == "blackjax"
    assert post_bj.flat_samples.shape == (2, 20, 3)


def test_numpyro_bridge_model_fn_init_values_and_mocked_nuts(monkeypatch) -> None:
    rng = np.random.default_rng(55)
    n = 100
    x = np.linspace(0.0, 1.0, n)
    y = 1.0 + np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.25, size=n)
    model = gamlss("y ~ pb(x)", family=NO(), data={"y": y, "x": x}, method="RS")

    bridge = model.to_numpyro_model()
    assert isinstance(bridge, NumPyroBridge)
    np.testing.assert_allclose(
        np.asarray(bridge.init_params["beta_mu"]), bridge.laplace.mean["mu"], rtol=1e-6
    )

    # Helpful ImportError when numpyro absent
    real_import = __import__

    def _block_numpyro(name, *args, **kwargs):
        if name.startswith("numpyro"):
            raise ImportError("no numpyro")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _block_numpyro)
    with pytest.raises(ImportError, match="omnilss\\[bayes\\]"):
        bridge.sample_nuts(num_warmup=5, num_samples=5, num_chains=1)
    monkeypatch.undo()

    # Lightweight stub verifying model_fn tracing (sample/factor/deterministic) and sample_nuts
    events: list[tuple[str, str]] = []

    stub_np = ModuleType("numpyro")

    def _sample(name, dist_obj):
        events.append(("sample", name))
        return dist_obj.loc

    def _factor(name, log_prob):
        assert jnp.isfinite(log_prob)
        events.append(("factor", name))

    def _deterministic(name, value):
        events.append(("deterministic", name))
        return value

    stub_np.sample = _sample  # type: ignore[attr-defined]
    stub_np.factor = _factor  # type: ignore[attr-defined]
    stub_np.deterministic = _deterministic  # type: ignore[attr-defined]

    class _NormalDist:
        def __init__(self, loc, scale):
            self.loc = loc
            self.scale = scale

        def to_event(self, n_ev):
            del n_ev
            return self

    stub_dist = ModuleType("numpyro.distributions")
    stub_dist.Normal = _NormalDist  # type: ignore[attr-defined]

    class _NUTS:
        def __init__(self, fn, init_strategy=None, **kw):
            del init_strategy, kw
            self.fn = fn

    class _MCMC:
        def __init__(self, kernel, num_warmup=10, num_samples=20, num_chains=2, progress_bar=False):
            del num_warmup, progress_bar
            self.kernel = kernel
            self.num_samples = num_samples
            self.num_chains = num_chains

        def run(self, rng_key):
            del rng_key
            self.kernel.fn()

        def get_samples(self, group_by_chain=True):
            del group_by_chain
            return {
                k: jnp.broadcast_to(
                    v[None, None, :], (self.num_chains, self.num_samples, v.shape[0])
                )
                for k, v in bridge.init_params.items()
            }

    stub_infer = ModuleType("numpyro.infer")
    stub_infer.NUTS = _NUTS  # type: ignore[attr-defined]
    stub_infer.MCMC = _MCMC  # type: ignore[attr-defined]
    stub_infer.init_to_value = lambda values=None: values  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "numpyro", stub_np)
    monkeypatch.setitem(sys.modules, "numpyro.distributions", stub_dist)
    monkeypatch.setitem(sys.modules, "numpyro.infer", stub_infer)

    post_np = to_numpyro_model(model).sample_nuts(
        num_warmup=5, num_samples=12, num_chains=2, seed=0
    )
    assert post_np.backend == "numpyro"
    assert ("sample", "beta_mu") in events
    assert ("factor", "obs_loglik") in events
    assert any(kind == "factor" and nm.startswith("smooth_prior_mu") for kind, nm in events)
    assert ("deterministic", "fitted_mu") in events
    assert post_np.flat_samples.shape[0] == 2 and post_np.flat_samples.shape[1] == 12


def test_wp23_lazy_exports_no_eager_jax() -> None:
    code = """
import sys
import omnilss
for forbidden in ("jax", "numpyro", "blackjax"):
    assert forbidden not in sys.modules, f"{forbidden} eagerly imported on import omnilss"
expected = [
    "BayesianModelSpec",
    "BlackJAXBridge",
    "LaplacePosterior",
    "NumPyroBridge",
    "PosteriorSamples",
    "build_bayesian_spec",
    "laplace_approximation",
    "sample_hmc",
    "sample_posterior",
    "to_blackjax_logdensity",
    "to_numpyro_model",
]
for sym in expected:
    assert sym in omnilss.__all__, f"{sym} missing from __all__"
    assert getattr(omnilss, sym) is not None
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
