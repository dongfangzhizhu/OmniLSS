# SPDX-License-Identifier: GPL-3.0-or-later
"""WP-2.2 tests: Production DeepGAMLSS (TabularResNet) and Structured Wide & Deep GAMLSS."""

from __future__ import annotations

import os
import subprocess
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from omnilss import GA, JAXDistribution, NO, SHASH, TF, gamlss
from omnilss.deep import (
    DeepGAMLSS,
    TabularResNet,
    WideDeepGAMLSS,
    WideDeepGAMLSSResult,
    fit_deep_gamlss,
    fit_wide_deep_gamlss,
    predict_deep_gamlss,
    predict_wide_deep_gamlss,
)


def test_tabular_resnet_and_deep_gamlss_enhancements() -> None:
    rng = np.random.default_rng(101)
    n = 180
    X = rng.normal(0.0, 1.0, size=(n, 4))
    mu_true = 1.5 + np.sin(1.8 * X[:, 0]) + 0.5 * X[:, 1] * X[:, 2]
    y = mu_true + rng.normal(0.0, 0.35, size=n)
    weights = 1.0 + 0.2 * (np.arange(n) % 3)

    net = TabularResNet(hidden_dim=16, n_blocks=2, dropout_rate=0.1, zero_init_output=True)
    v = net.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)}, jnp.ones((4, 4)), training=True)
    out0 = net.apply(v, jnp.asarray(X[:8], dtype=jnp.float64), training=False)
    assert out0.shape == (8,)
    np.testing.assert_allclose(np.asarray(out0), 0.0, atol=1e-12)

    model, params, history = fit_deep_gamlss(
        jnp.asarray(X, dtype=jnp.float64),
        jnp.asarray(y, dtype=jnp.float64),
        family=NO(),
        hidden_dims=(24, 24),
        activation="silu",
        dropout_rate=0.05,
        shared_layers=True,
        learning_rate=0.01,
        n_epochs=45,
        batch_size=64,
        validation_split=0.2,
        early_stopping_patience=15,
        verbose=False,
        backbone="resnet",
        weights=jnp.asarray(weights, dtype=jnp.float64),
        weight_decay=1e-3,
        use_cosine_schedule=True,
        restore_best_weights=True,
    )
    assert isinstance(model, DeepGAMLSS)
    assert np.all(np.isfinite(history["loss"]))
    assert np.all(np.isfinite(history["val_loss"]))
    assert history["loss"][-1] < history["loss"][0]
    preds = predict_deep_gamlss(model, params, jnp.asarray(X[:20], dtype=jnp.float64))
    assert np.all(np.isfinite(preds["mu"]))
    assert np.all(preds["sigma"] > 0.0)


def test_wide_deep_stage1_warmstart_exact_epoch0_alignment() -> None:
    rng = np.random.default_rng(202)
    n = 160
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    y = 1.2 + 2.0 * x1 - 0.8 * x2 + rng.normal(0.0, 0.4, size=n)
    data = {"y": y, "x1": x1, "x2": x2}

    res0 = fit_wide_deep_gamlss(
        "y ~ x1 + x2",
        family=NO(),
        data=data,
        sigma_formula="~ 1",
        deep_features=("x1", "x2"),
        backbone="resnet",
        hidden_dims=(16, 16),
        stage1_warm_start=True,
        zero_init_deep_head=True,
        validation_split=0.0,
        n_epochs=0,
    )
    assert isinstance(res0, WideDeepGAMLSSResult)
    ref = gamlss("y ~ x1 + x2", sigma_formula="~ 1", family=NO(), data=data, method="RS")

    comps = predict_wide_deep_gamlss(res0, data, return_components=True)
    for p in ("mu", "sigma"):
        np.testing.assert_allclose(comps[p]["deep"], 0.0, atol=1e-12)
        np.testing.assert_allclose(
            comps[p]["wide"], np.asarray(ref.linear_predictors[p]), rtol=1e-4, atol=1e-4
        )

    assert res0.score_nll(data, y) == pytest.approx(res0.history["stage1_train_nll"], rel=1e-6)


def test_wide_deep_beats_wide_baseline_and_preserves_interpretability() -> None:
    rng = np.random.default_rng(303)
    n = 450
    x_lin = rng.normal(0.0, 1.0, size=n)
    z = np.linspace(-1.0, 1.0, n)
    u1 = rng.uniform(-2.0, 2.0, size=n)
    u2 = rng.uniform(-2.0, 2.0, size=n)

    mu_true = (
        1.0
        + 1.5 * x_lin
        + 0.7 * np.sin(2.5 * z)
        + 1.2 * np.sin(u1 * u2)
    )
    sigma_true = np.exp(-1.1 + 0.4 * np.tanh(u1 - u2))
    y = mu_true + sigma_true * rng.normal(0.0, 1.0, size=n)

    data = {"y": y, "x_lin": x_lin, "z": z, "u1": u1, "u2": u2}

    res = fit_wide_deep_gamlss(
        "y ~ x_lin + pb(z, inter=8)",
        family=NO(),
        data=data,
        sigma_formula="~ 1",
        deep_features=("u1", "u2"),
        backbone="resnet",
        hidden_dims=(32, 32),
        dropout_rate=0.05,
        stage1_warm_start=True,
        orthogonalize_deep=True,
        orth_reg_weight=0.2,
        wide_learning_rate=3e-3,
        deep_learning_rate=3e-3,
        n_epochs=80,
        batch_size=128,
        validation_split=0.2,
        early_stopping_patience=25,
        restore_best_weights=True,
        random_seed=7,
    )

    stage1_val = res.history["stage1_val_nll"]
    best_val = min(res.history["val_nll"])
    assert stage1_val is not None
    assert best_val < stage1_val - 0.1

    # Linear slope on x_lin stays accurately recovered in interpretable wide branch
    x_idx = res.wide_column_names["mu"].index("x_lin")
    slope_est = res.structured_betas["mu"][x_idx]
    assert slope_est == pytest.approx(1.5, abs=0.25)

    # Exact additive eta identity & low wide-deep correlation via orthogonality reg
    comps = res.predict_components(data)
    for p in ("mu", "sigma"):
        np.testing.assert_allclose(
            comps[p]["wide"] + comps[p]["deep"],
            comps[p]["total_eta"],
            rtol=1e-7,
            atol=1e-7,
        )
    vdecomp = res.variance_decomposition(data)
    assert vdecomp["mu"]["deep_share"] > 0.05
    assert abs(vdecomp["mu"]["wide_deep_corr"]) < 0.35
    assert "WideDeepGAMLSSResult" in res.summary()
    assert res.to_dict()["family_name"] == "NO"


def test_wide_deep_multifamily_and_custom_jax_distribution() -> None:
    rng = np.random.default_rng(404)
    n = 220
    x = rng.normal(0.0, 1.0, size=n)
    u = rng.uniform(-1.5, 1.5, size=n)

    # 1. Gamma (2-param positive)
    y_ga = rng.gamma(shape=4.0, scale=np.exp(0.5 + 0.3 * x + 0.3 * u**2) / 4.0)
    res_ga = fit_wide_deep_gamlss(
        "y ~ x",
        family=GA(),
        data={"y": y_ga, "x": x, "u": u},
        sigma_formula="~ 1",
        deep_features=("u",),
        hidden_dims=(16, 16),
        n_epochs=30,
        validation_split=0.2,
    )
    preds_ga = res_ga.predict_params({"x": x[:15], "u": u[:15]})
    assert np.all(preds_ga["mu"] > 0.0) and np.all(preds_ga["sigma"] > 0.0)
    qs_ga = res_ga.predict_quantiles({"x": x[:15], "u": u[:15]}, [0.1, 0.5, 0.9])
    assert qs_ga.shape == (15, 3)
    assert np.all(qs_ga[:, 0] < qs_ga[:, 1]) and np.all(qs_ga[:, 1] < qs_ga[:, 2])

    # 2. Student-t TF (3-param)
    y_tf = 1.0 + 0.8 * x + 0.4 * np.tanh(u) + rng.standard_t(df=5, size=n) * 0.5
    res_tf = fit_wide_deep_gamlss(
        "y ~ x",
        family=TF(),
        data={"y": y_tf, "x": x, "u": u},
        sigma_formula="~ 1",
        parameter_formulas={"nu": "~ 1"},
        deep_features=("u",),
        hidden_dims=(16, 16),
        n_epochs=25,
        validation_split=0.2,
    )
    preds_tf = res_tf.predict_params({"x": x[:10], "u": u[:10]})
    assert np.all(np.isfinite(preds_tf["mu"]))
    assert np.all(preds_tf["sigma"] > 0.0) and np.all(preds_tf["nu"] > 0.0)

    # 3. 4-param SHASH (tests multi-param Stage 1 fallback + 4-head AD gradients)
    y_sh = 0.5 + 0.7 * x + 0.25 * u**2 + rng.normal(0.0, 0.4, size=n)
    res_sh = fit_wide_deep_gamlss(
        "y ~ x",
        family=SHASH(),
        data={"y": y_sh, "x": x, "u": u},
        sigma_formula="~ 1",
        parameter_formulas={"nu": "~ 1", "tau": "~ 1"},
        deep_features=("u",),
        hidden_dims=(16, 16),
        n_epochs=20,
        validation_split=0.2,
    )
    preds_sh = res_sh.predict_params({"x": x[:10], "u": u[:10]})
    assert set(preds_sh) == {"mu", "sigma", "nu", "tau"}
    assert all(np.all(np.isfinite(arr)) for arr in preds_sh.values())

    # 4. Custom JAXDistribution subclass
    class _CustomLaplaceWD(JAXDistribution):
        name = "CustomLaplace_WP22"
        parameters = ("mu", "sigma")
        links = {"mu": "identity", "sigma": "log"}

        @staticmethod
        def log_prob(y, mu, sigma):
            s = jnp.maximum(sigma, 1e-8)
            return -jnp.log(2.0 * s) - jnp.abs(y - mu) / s

    y_lap = 1.0 + 0.9 * x + 0.5 * np.sin(2.0 * u) + rng.laplace(0.0, 0.4, size=n)
    res_lap = fit_wide_deep_gamlss(
        "y ~ x",
        family=_CustomLaplaceWD(),
        data={"y": y_lap, "x": x, "u": u},
        deep_features=("u",),
        hidden_dims=(16, 16),
        n_epochs=25,
        validation_split=0.2,
    )
    assert np.all(np.isfinite(res_lap.history["loss"]))
    assert np.isfinite(res_lap.score_nll({"x": x[:20], "u": u[:20]}, y_lap[:20]))


def test_wide_deep_freeze_wide_epochs_and_deep_params_subset() -> None:
    rng = np.random.default_rng(505)
    n = 150
    x = rng.normal(0.0, 1.0, size=n)
    u = rng.uniform(-1.0, 1.0, size=n)
    y = 2.0 + 1.0 * x + 0.6 * u**2 + rng.normal(0.0, 0.3, size=n)
    data = {"y": y, "x": x, "u": u}

    res = fit_wide_deep_gamlss(
        "y ~ x",
        family=NO(),
        data=data,
        deep_features=("u",),
        deep_params=("mu",),
        hidden_dims=(16, 16),
        freeze_wide_epochs=5,
        n_epochs=20,
        validation_split=0.2,
    )
    comps = res.predict_components(data)
    np.testing.assert_allclose(comps["sigma"]["deep"], 0.0, atol=1e-12)
    assert np.std(comps["mu"]["deep"]) > 1e-4


def test_wide_deep_shared_trunk_and_mlp_backbone() -> None:
    rng = np.random.default_rng(606)
    n = 160
    x = rng.normal(0.0, 1.0, size=n)
    u = rng.normal(0.0, 1.0, size=(n, 3))
    y = 1.0 + x + np.sin(u[:, 0] * u[:, 1]) + rng.normal(0.0, 0.35, size=n)

    for bb in ("mlp", "resnet"):
        res = fit_wide_deep_gamlss(
            "y ~ x",
            family=NO(),
            data={"y": y, "x": x},
            X_deep=u,
            backbone=bb,
            hidden_dims=(16, 16),
            shared_deep_trunk=True,
            n_epochs=20,
            validation_split=0.2,
        )
        preds = res.predict_mean({"x": x[:12]}, X_deep=u[:12])
        assert preds.shape == (12,) and np.all(np.isfinite(preds))
        with pytest.raises(ValueError, match="external X_deep"):
            res.predict_params({"x": x[:12]})


def test_wp22_optional_exports_no_eager_flax_or_jax() -> None:
    src_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "src")
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir
    code = """
import sys
import omnilss
for forbidden in ("jax", "flax", "optax"):
    assert forbidden not in sys.modules, f"{forbidden} eagerly loaded on import omnilss"
for name in (
    "WideDeepGAMLSS",
    "WideDeepGAMLSSResult",
    "TabularResNet",
    "TabularResNetBlock",
    "fit_wide_deep_gamlss",
    "predict_wide_deep_gamlss",
):
    assert hasattr(omnilss, name)
    assert getattr(omnilss, name) is not None
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
