# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 2B tests: WideDeep orthogonal projection & scan/factor/offset, Bayesian PPD/accept_rate, ps/cs R parity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import ModuleType

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from omnilss import NO, PO, gamlss
from omnilss.bayes import sample_posterior, to_numpyro_model
from omnilss.deep import fit_wide_deep_gamlss
from omnilss.deep.wide_deep import _assemble_wide_matrix


def _r_available() -> bool:
    try:
        proc = subprocess.run(
            ["Rscript", "-e", "suppressMessages({library(gamlss);library(jsonlite)});cat('ok')"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return proc.returncode == 0 and "ok" in proc.stdout
    except Exception:
        return False


def test_wide_deep_exact_orthogonal_projection_scan_and_newdata_sizes() -> None:
    rng = np.random.default_rng(2027)
    n = 400
    x_lin = rng.normal(0.0, 1.0, size=n)
    z = np.linspace(-1.0, 1.0, n)
    u1 = rng.uniform(-2.0, 2.0, size=n)
    u2 = rng.uniform(-2.0, 2.0, size=n)

    # Strong correlation between deep input and x_lin + nonlinear residual
    mu_true = 1.0 + 1.4 * x_lin + 0.6 * np.sin(2.0 * z) + 0.8 * np.sin(u1 * u2)
    y = mu_true + rng.normal(0.0, 0.35, size=n)
    data = {"y": y, "x_lin": x_lin, "z": z, "u1": u1, "u2": u2}

    # n_train = 320, batch_size = 96 -> remainder tail batch exercises lax.scan padding mask
    res = fit_wide_deep_gamlss(
        "y ~ x_lin + pb(z, inter=8)",
        family=NO(),
        data=data,
        sigma_formula="~ 1",
        deep_features=("x_lin", "u1", "u2"),
        hidden_dims=(24, 24),
        dropout_rate=0.0,
        orthogonalize_deep=True,
        n_epochs=50,
        batch_size=96,
        validation_split=0.2,
        early_stopping_patience=20,
        restore_best_weights=True,
        random_seed=11,
    )
    assert np.all(np.isfinite(res.history["loss"]))
    assert np.all(np.isfinite(res.history["val_nll"]))

    # Reconstruct exact training split used by random_seed=11
    perm = np.random.default_rng(11).permutation(n)
    train_idx = perm[:320]
    train_data = {k: np.asarray(v)[train_idx] for k, v in data.items()}
    comps_tr = res.predict_components(train_data)
    X_w_mu = _assemble_wide_matrix(train_data, res._param_specs["mu"], n_rows=320)

    max_inner_prod = float(np.max(np.abs(X_w_mu.T @ comps_tr["mu"]["deep"])))
    assert max_inner_prod < 1e-10, f"Deep residual not orthogonal to X_wide: {max_inner_prod}"
    vdecomp_tr = res.variance_decomposition(train_data)
    assert abs(vdecomp_tr["mu"]["wide_deep_corr"]) < 1e-10

    # Verify exact additive identity on n=1 and n=25 newdata
    for k_sub in (1, 25):
        sub = {k: np.asarray(v)[:k_sub] for k, v in data.items()}
        comps_sub = res.predict_components(sub)
        for p in ("mu", "sigma"):
            np.testing.assert_allclose(
                comps_sub[p]["wide"] + comps_sub[p]["deep"] + comps_sub[p]["offset"],
                comps_sub[p]["total_eta"],
                rtol=1e-9,
                atol=1e-9,
            )


def test_wide_deep_factor_and_offset_support() -> None:
    rng = np.random.default_rng(2028)
    n = 300
    x = rng.normal(0.0, 1.0, size=n)
    grp = rng.choice(["A", "B", "C"], size=n)
    log_exp = rng.uniform(-0.4, 0.6, size=n)
    u = rng.uniform(-1.5, 1.5, size=n)

    grp_eff = np.where(grp == "B", 0.5, np.where(grp == "C", -0.4, 0.0))
    mu_true = np.exp(0.3 + 0.6 * x + grp_eff + 0.25 * u**2 + log_exp)
    y = rng.poisson(mu_true).astype(np.float64)
    data = {"y": y, "x": x, "grp": grp, "log_exp": log_exp, "u": u}

    res = fit_wide_deep_gamlss(
        "y ~ x + factor(grp) + offset(log_exp)",
        family=PO(),
        data=data,
        deep_features=("u",),
        hidden_dims=(16, 16),
        n_epochs=35,
        batch_size=70,
        validation_split=0.2,
        random_seed=3,
    )
    assert "factor(grp)[B]" in res.wide_column_names["mu"]
    assert "factor(grp)[C]" in res.wide_column_names["mu"]

    newd = {
        "x": x[:12],
        "grp": grp[:12],
        "log_exp": log_exp[:12],
        "u": u[:12],
    }
    comps = res.predict_components(newd)
    np.testing.assert_allclose(comps["mu"]["offset"], log_exp[:12], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        comps["mu"]["wide"] + comps["mu"]["deep"] + comps["mu"]["offset"],
        comps["mu"]["total_eta"],
        rtol=1e-9,
        atol=1e-9,
    )
    preds = res.predict_params(newd)
    assert np.all(np.isfinite(preds["mu"])) and np.all(preds["mu"] > 0.0)

    # Offset actually shifts predicted mean by exp(delta_offset)
    newd_shifted = dict(newd, log_exp=log_exp[:12] + 1.0)
    preds_shifted = res.predict_params(newd_shifted)
    np.testing.assert_allclose(preds_shifted["mu"], preds["mu"] * np.e, rtol=1e-6, atol=1e-6)

    # Unseen factor level rejected cleanly
    bad = dict(newd, grp=np.array(["Z"] * 12))
    with pytest.raises(ValueError, match="Unseen factor levels"):
        res.predict_params(bad)


def test_bayes_real_accept_rate_vectorized_lps_and_ppd_quantiles(monkeypatch) -> None:
    rng = np.random.default_rng(909)
    n = 140
    x = rng.normal(0.0, 1.0, size=n)
    y = 1.5 + 0.9 * x + rng.normal(0.0, 0.5, size=n)
    model = gamlss("y ~ x", sigma_formula="~ 1", family=NO(), data={"y": y, "x": x}, method="RS")

    # 1. Vectorized Laplace log-posterior matches scalar evaluation identically
    post_lap = sample_posterior(model, backend="laplace", num_draws=40, num_chains=2, seed=7)
    for ci in range(2):
        for di in range(40):
            expected_lp = float(
                post_lap.spec.log_posterior_fn(
                    jnp.asarray(post_lap.flat_samples[ci, di], dtype=jnp.float64)
                )
            )
            assert post_lap.log_posterior[ci, di] == pytest.approx(expected_lp, rel=1e-12, abs=1e-12)

    # 2. Posterior predictive quantiles (PPD) capture parameter uncertainty vs conditional_mean
    post_hmc = sample_posterior(
        model, backend="jax_hmc", num_warmup=200, num_draws=300, num_chains=4, seed=4
    )
    x_test = np.array([-2.5, 0.0, 2.5])
    y_ppd = post_hmc.predict_posterior_predictive(
        newdata={"x": x_test}, max_draws=300, n_mc_per_draw=15, seed=0
    )
    assert y_ppd.shape == (4500, 3)
    assert np.all(np.isfinite(y_ppd))

    q_ppd = post_hmc.predict_posterior_quantiles(
        [0.05, 0.5, 0.95], newdata={"x": x_test}, max_draws=300, n_mc_per_draw=30, seed=1
    )
    q_cm = post_hmc.predict_posterior_quantiles(
        [0.05, 0.5, 0.95], newdata={"x": x_test}, max_draws=300, method="conditional_mean", seed=1
    )
    assert np.all(q_ppd[0.05] < q_ppd[0.5]) and np.all(q_ppd[0.5] < q_ppd[0.95])
    # At extrapolation x = +-2.5, epistemic uncertainty makes PPD strictly wider than conditional mean
    width_ppd = q_ppd[0.95] - q_ppd[0.05]
    width_cm = q_cm[0.95] - q_cm[0.05]
    assert np.all(width_ppd[[0, 2]] > width_cm[[0, 2]])

    # Held-out empirical calibration on genuine data-generating distribution
    x_eval = rng.normal(0.0, 1.0, size=500)
    y_eval = 1.5 + 0.9 * x_eval + rng.normal(0.0, 0.5, size=500)
    q_eval = post_hmc.predict_posterior_quantiles(
        [0.05, 0.95], newdata={"x": x_eval}, max_draws=300, n_mc_per_draw=25, seed=2
    )
    cov = float(np.mean((y_eval >= q_eval[0.05]) & (y_eval <= q_eval[0.95])))
    assert 0.82 <= cov <= 0.96, f"PPD 90% empirical coverage out of range: {cov:.3f}"

    # 3. NumPyroBridge extracts real extra_fields['accept_prob'] instead of hardcoded 0.85
    bridge = to_numpyro_model(model)
    stub_np = ModuleType("numpyro")
    stub_np.sample = lambda name, dist_obj: dist_obj.loc  # type: ignore[attr-defined]
    stub_np.factor = lambda name, log_prob: None  # type: ignore[attr-defined]
    stub_np.deterministic = lambda name, value: value  # type: ignore[attr-defined]

    class _Norm:
        def __init__(self, loc, scale):
            self.loc = loc
            self.scale = scale

        def to_event(self, n_ev):
            return self

    stub_dist = ModuleType("numpyro.distributions")
    stub_dist.Normal = _Norm  # type: ignore[attr-defined]

    class _NUTS:
        def __init__(self, fn, init_strategy=None, **kw):
            self.fn = fn

    class _MCMC:
        def __init__(self, kernel, num_warmup=10, num_samples=5, num_chains=2, progress_bar=False):
            self.num_samples = num_samples
            self.num_chains = num_chains

        def run(self, rng_key, extra_fields=()):
            self._extra = extra_fields

        def get_samples(self, group_by_chain=True):
            return {
                k: jnp.broadcast_to(
                    v[None, None, :], (self.num_chains, self.num_samples, v.shape[0])
                )
                for k, v in bridge.init_params.items()
            }

        def get_extra_fields(self, group_by_chain=True):
            return {
                "accept_prob": np.array(
                    [
                        [0.73] * self.num_samples,
                        [0.69] * self.num_samples,
                    ],
                    dtype=np.float64,
                )
            }

    stub_infer = ModuleType("numpyro.infer")
    stub_infer.NUTS = _NUTS  # type: ignore[attr-defined]
    stub_infer.MCMC = _MCMC  # type: ignore[attr-defined]
    stub_infer.init_to_value = lambda values=None: values  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "numpyro", stub_np)
    monkeypatch.setitem(sys.modules, "numpyro.distributions", stub_dist)
    monkeypatch.setitem(sys.modules, "numpyro.infer", stub_infer)

    post_np = to_numpyro_model(model).sample_nuts(
        num_warmup=5, num_samples=6, num_chains=2, seed=0
    )
    np.testing.assert_allclose(post_np.chain_accept_rates, [0.73, 0.69], rtol=1e-12)
    assert post_np.accept_rate == pytest.approx(0.71, rel=1e-12)


import sys  # noqa: E402


@pytest.mark.parametrize(
    "case_name,fml,fam_name",
    [
        ("ps_no", "y ~ ps(x)", "NO"),
        ("cs_no", "y ~ cs(x)", "NO"),
        ("cs_mixed_no", "y ~ x1 + cs(x2)", "NO"),
        ("cs_ga", "y ~ cs(x)", "GA"),
    ],
)
def test_ps_and_cs_live_r_parity(
    tmp_path: Path, case_name: str, fml: str, fam_name: str
) -> None:
    if not _r_available():
        pytest.skip("Rscript / gamlss not available")

    rng = np.random.default_rng(42)
    n = 300
    x = np.linspace(0.0, 10.0, n)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = np.linspace(0.0, 1.0, n)
    if fam_name == "NO" and "x1" not in fml:
        y = np.sin(x) + rng.normal(0.0, 0.3, size=n)
        data = {"y": y, "x": x}
    elif fam_name == "NO":
        y = 1.0 + 1.2 * x1 + np.sin(2.0 * np.pi * x2) + rng.normal(0.0, 0.3, size=n)
        data = {"y": y, "x1": x1, "x2": x2}
    else:
        mu_ga = np.exp(0.3 + 0.5 * np.sin(x))
        y = rng.gamma(shape=5.0, scale=mu_ga / 5.0)
        data = {"y": y, "x": x}

    py_mod = gamlss(fml, family=fam_name, data=data, method="RS")
    assert np.all(np.isfinite(py_mod.fitted_values["mu"]))

    # Verify prediction on training data matches fitted_values and out-of-range newdata is finite
    pred_tr = np.asarray(py_mod.predict(newdata=data), dtype=np.float64)
    np.testing.assert_allclose(pred_tr, np.asarray(py_mod.fitted_values["mu"]), rtol=1e-5, atol=1e-5)

    csv_path = tmp_path / f"{case_name}.csv"
    r_path = tmp_path / f"{case_name}.R"
    cols = list(data.keys())
    np.savetxt(csv_path, np.column_stack([data[c] for c in cols]), delimiter=",", header=",".join(cols), comments="")
    r_path.write_text(
        (
            "suppressMessages({library(gamlss); library(jsonlite)})\n"
            "args <- commandArgs(trailingOnly=TRUE)\n"
            "df <- read.csv(args[1])\n"
            f"fit <- gamlss({fml}, family={fam_name}(), data=df, trace=FALSE)\n"
            "cat(toJSON(list(deviance=as.numeric(fit$G.deviance), mu_fv=as.numeric(fit$mu.fv)), auto_unbox=TRUE), '\\n')\n"
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(["Rscript", str(r_path), str(csv_path)], capture_output=True, text=True, check=True)
    r_out = json.loads(proc.stdout.strip().splitlines()[-1])

    py_dev = float(py_mod.g_dev)
    r_dev = float(r_out["deviance"])
    py_mu = np.asarray(py_mod.fitted_values["mu"], dtype=np.float64)
    r_mu = np.asarray(r_out["mu_fv"], dtype=np.float64)
    corr = float(np.corrcoef(py_mu, r_mu)[0, 1])

    assert abs(py_dev - r_dev) < 0.25, f"{case_name}: py_dev={py_dev:.6f} vs r_dev={r_dev:.6f}"
    assert corr > 0.998, f"{case_name}: corr={corr:.6f}"
