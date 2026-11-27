# SPDX-License-Identifier: GPL-3.0-or-later
"""WP-2.1 tests: penalized/bucketed/chunked vmap+scan panel batch GAMLSS engine."""

from __future__ import annotations

import subprocess
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

import omnilss
from omnilss import (
    BatchLambdaPathResult,
    BucketedBatchStats,
    GA,
    JAXDistribution,
    NO,
    PO,
    PanelBatchResult,
    PenalizedJaxRSResult,
    WEI,
    batch_jax_rs_fit,
    batch_jax_rs_fit_bucketed,
    batch_jax_rs_lambda_path,
    fit_panel_gamlss,
    gamlss,
    gamlss_rs_jax_batch,
)
from omnilss.algorithms.jax_family_specs import get_jax_spec
from omnilss.algorithms.jax_rs_batch import _COMPILED_BATCH_RS_KERNELS
from omnilss.algorithms.jax_rs_core import jax_rs_fit_core, jax_rs_fit_penalized_core
from omnilss.algorithms.jax_rs_integration import gamlss_rs_jax
from omnilss.algorithms.panel_batch import _build_fast_bspline_basis, _make_safe_knots
from omnilss.smoothers.penalties import penalty_matrix


def test_penalized_jax_rs_matches_numpy_rs_with_pb_fixed_lambda() -> None:
    rng = np.random.default_rng(2026)
    n = 150
    x = np.linspace(0.0, 1.0, n)
    y = 1.5 + np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.25, size=n)

    lam = 15.0
    model_np = gamlss(
        f"y ~ pb(x, lambda={lam})",
        sigma_formula="~ 1",
        family=NO(),
        data={"y": y, "x": x},
        method="RS",
    )

    X_mu = np.asarray(model_np.design_matrices["mu"], dtype=np.float64)
    X_sig = np.asarray(model_np.design_matrices["sigma"], dtype=np.float64)
    n_basis = X_mu.shape[1] - 1
    P_mu = np.zeros((X_mu.shape[1], X_mu.shape[1]), dtype=np.float64)
    P_mu[1:, 1:] = lam * penalty_matrix(n_basis, order=2)

    res_jax = jax_rs_fit_penalized_core(
        y=jnp.asarray(y, dtype=jnp.float64),
        Xs=(
            jnp.asarray(X_mu, dtype=jnp.float64),
            jnp.asarray(X_sig, dtype=jnp.float64),
        ),
        penalties=(jnp.asarray(P_mu, dtype=jnp.float64), None),
        spec=get_jax_spec("NO"),
        max_outer=30,
        max_inner=1,
        tol=1e-6,
    )

    assert res_jax.converged
    assert abs(res_jax.g_dev - float(model_np.g_dev)) < 0.05
    np.testing.assert_allclose(
        np.asarray(res_jax.params[0]),
        np.asarray(model_np.fitted_values["mu"]),
        rtol=2e-2,
        atol=2e-2,
    )
    assert 2.0 < res_jax.edf < X_mu.shape[1] + 1.0


def test_batch_heterogeneous_penalties_in_single_vmap() -> None:
    rng = np.random.default_rng(77)
    n = 90
    k_models = 6
    x = np.linspace(0.0, 1.0, n)
    knots = _make_safe_knots(x, inter=8, degree=3)
    B = _build_fast_bspline_basis(x, knots, degree=3)
    X_mu = np.column_stack([np.ones(n), B])
    X_sig = np.ones((n, 1))
    S = np.zeros((X_mu.shape[1], X_mu.shape[1]), dtype=np.float64)
    S[1:, 1:] = penalty_matrix(B.shape[1], order=2)

    ys = np.stack(
        [np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.3, size=n) for _ in range(k_models)],
        axis=0,
    )
    lambdas = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    penalties = [(jnp.asarray(lam * S), None) for lam in lambdas]
    spec = get_jax_spec("NO")
    Xs = (jnp.asarray(X_mu), jnp.asarray(X_sig))

    batched = batch_jax_rs_fit(
        ys=jnp.asarray(ys),
        Xs_per_model=Xs,
        family_specs=spec,
        penalties=penalties,
        max_outer=25,
        max_inner=1,
        tol=1e-5,
        return_penalized=True,
    )
    assert len(batched) == k_models
    assert all(isinstance(r, PenalizedJaxRSResult) for r in batched)

    for idx, lam in enumerate(lambdas):
        single = jax_rs_fit_penalized_core(
            y=jnp.asarray(ys[idx]),
            Xs=Xs,
            penalties=(jnp.asarray(lam * S), None),
            spec=spec,
            max_outer=25,
            max_inner=1,
            tol=1e-5,
        )
        np.testing.assert_allclose(batched[idx].g_dev, single.g_dev, rtol=1e-7)
        np.testing.assert_allclose(batched[idx].p_dev, single.p_dev, rtol=1e-7)
        np.testing.assert_allclose(batched[idx].edf, single.edf, rtol=1e-5)
        np.testing.assert_allclose(
            np.asarray(batched[idx].params), np.asarray(single.params), rtol=1e-5, atol=1e-5
        )

    assert batched[0].edf > batched[-1].edf


def test_bucketed_compilation_matches_unpadded_fits_across_families() -> None:
    rng = np.random.default_rng(91)
    lengths = [25, 42, 70, 115, 190]

    for fam_name, fam_obj in (("NO", NO()), ("GA", GA()), ("PO", PO()), ("WEI", WEI())):
        spec = get_jax_spec(fam_name)
        n_params = len(spec.param_names)
        ys_list = []
        Xs_list = []
        ws_list = []
        for idx, n_i in enumerate(lengths):
            x = rng.normal(0.0, 1.0, size=n_i)
            eta = 0.8 + 0.3 * x
            if fam_name == "NO":
                y = eta + rng.normal(0.0, 0.4, size=n_i)
            elif fam_name == "GA":
                y = rng.gamma(shape=5.0, scale=np.exp(eta) / 5.0)
            elif fam_name == "PO":
                y = rng.poisson(np.exp(0.4 + 0.3 * x)).astype(np.float64)
            else:
                y = np.exp(0.6 + 0.25 * x) * rng.weibull(1.8, size=n_i)
            X_mu = np.column_stack([np.ones(n_i), x])
            design = (X_mu,) if n_params == 1 else (X_mu, np.ones((n_i, 1)))
            ys_list.append(y)
            Xs_list.append(design)
            ws_list.append(1.0 + 0.2 * ((idx + np.arange(n_i)) % 3))

        bucketed_res, stats = batch_jax_rs_fit_bucketed(
            ys_list=ys_list,
            Xs_list=Xs_list,
            family_specs=fam_obj,
            obs_weights_list=ws_list,
            max_outer=25,
            max_inner=1,
            tol=1e-5,
            return_stats=True,
        )

        assert isinstance(stats, BucketedBatchStats)
        assert stats.buckets_used == (32, 64, 128, 256)
        assert stats.n_models == len(lengths)
        assert stats.total_valid_obs == sum(lengths)
        assert 0.5 < stats.padding_efficiency <= 1.0

        for n_i, y_i, design_i, w_i, b_res in zip(
            lengths, ys_list, Xs_list, ws_list, bucketed_res, strict=True
        ):
            single = jax_rs_fit_core(
                y=jnp.asarray(y_i),
                Xs=tuple(jnp.asarray(d) for d in design_i),
                obs_weights=jnp.asarray(w_i),
                spec=spec,
                max_outer=25,
                max_inner=1,
                tol=1e-5,
            )
            assert b_res.params.shape == (n_params, n_i)
            assert b_res.etas.shape == (n_params, n_i)
            np.testing.assert_allclose(b_res.g_dev, single.g_dev, rtol=1e-7, atol=1e-7)
            np.testing.assert_allclose(
                np.asarray(b_res.params), np.asarray(single.params), rtol=1e-4, atol=1e-4
            )
            np.testing.assert_allclose(
                b_res.eta_clip_ratio, single.eta_clip_ratio, atol=1e-12
            )


def test_chunked_scan_vmap_matches_unchunked_non_divisible_batch() -> None:
    rng = np.random.default_rng(14)
    k_models = 10
    n_obs = 60
    x = np.linspace(-1.0, 1.0, n_obs)
    knots = _make_safe_knots(x, inter=6, degree=3)
    B = _build_fast_bspline_basis(x, knots, degree=3)
    X_mu = np.column_stack([np.ones(n_obs), B])
    X_sig = np.ones((n_obs, 1))
    P_mu = np.zeros((X_mu.shape[1], X_mu.shape[1]), dtype=np.float64)
    P_mu[1:, 1:] = 5.0 * penalty_matrix(B.shape[1], order=2)

    ys = np.stack(
        [1.0 + 0.5 * np.cos(3.0 * x) + rng.normal(0.0, 0.3, n_obs) for _ in range(k_models)],
        axis=0,
    )
    spec = get_jax_spec("NO")
    Xs = (jnp.asarray(X_mu), jnp.asarray(X_sig))

    # Unpenalized
    res_full = batch_jax_rs_fit(ys, (jnp.asarray(np.column_stack([np.ones(n_obs), x])), jnp.asarray(X_sig)), spec, chunk_size=None)
    res_chunk = batch_jax_rs_fit(ys, (jnp.asarray(np.column_stack([np.ones(n_obs), x])), jnp.asarray(X_sig)), spec, chunk_size=3)
    for r0, r1 in zip(res_full, res_chunk, strict=True):
        np.testing.assert_allclose(r0.g_dev, r1.g_dev, rtol=1e-10)
        np.testing.assert_allclose(np.asarray(r0.params), np.asarray(r1.params), rtol=1e-10)

    # Penalized
    pen_full = batch_jax_rs_fit(
        ys, Xs, spec, penalties=(jnp.asarray(P_mu), None), chunk_size=None, return_penalized=True
    )
    pen_chunk = batch_jax_rs_fit(
        ys, Xs, spec, penalties=(jnp.asarray(P_mu), None), chunk_size=3, return_penalized=True
    )
    for r0, r1 in zip(pen_full, pen_chunk, strict=True):
        np.testing.assert_allclose(r0.p_dev, r1.p_dev, rtol=1e-10)
        np.testing.assert_allclose(r0.edf, r1.edf, rtol=1e-10)


def test_warm_start_and_lambda_path_vmap_scan() -> None:
    rng = np.random.default_rng(305)
    n_obs = 80
    k_models = 12
    x = np.linspace(0.0, 1.0, n_obs)
    f_true = np.sin(2.0 * np.pi * x)

    # Warm start reduces outer iterations vs cold start
    X_lin = (
        jnp.asarray(np.column_stack([np.ones(n_obs), x])),
        jnp.asarray(np.ones((n_obs, 1))),
    )
    ys_lin = jnp.asarray(
        np.stack([2.0 + 1.5 * x + rng.normal(0.0, 0.3, n_obs) for _ in range(k_models)])
    )
    spec = get_jax_spec("NO")
    cold = batch_jax_rs_fit(ys_lin, X_lin, spec, max_outer=20, tol=1e-5)
    warm_etas = jnp.stack([r.etas for r in cold], axis=0)
    warm = batch_jax_rs_fit(ys_lin, X_lin, spec, init_etas=warm_etas, max_outer=20, tol=1e-5)
    assert all(w.iterations <= c.iterations for w, c in zip(warm, cold, strict=True))
    for w, c in zip(warm, cold, strict=True):
        np.testing.assert_allclose(w.g_dev, c.g_dev, rtol=1e-8)

    # vmap(scan) lambda path over smoothing grid
    knots = _make_safe_knots(x, inter=10, degree=3)
    B = _build_fast_bspline_basis(x, knots, degree=3)
    X_sm = np.column_stack([np.ones(n_obs), B])
    S_sm = np.zeros((X_sm.shape[1], X_sm.shape[1]), dtype=np.float64)
    S_sm[1:, 1:] = penalty_matrix(B.shape[1], order=2)

    ys_curve = np.stack(
        [f_true + rng.normal(0.0, 0.25, size=n_obs) for _ in range(k_models)], axis=0
    )
    lam_grid = [1e-4, 1e-2, 0.5, 5.0, 50.0, 1e4]

    for crit in ("GCV", "AIC", "BIC"):
        path_res = batch_jax_rs_lambda_path(
            ys=jnp.asarray(ys_curve),
            Xs_per_model=(jnp.asarray(X_sm), jnp.asarray(np.ones((n_obs, 1)))),
            base_penalties=(jnp.asarray(S_sm), None),
            family_spec=spec,
            lambda_grid=lam_grid,
            criterion=crit,
            max_outer=25,
            tol=1e-5,
        )
        assert isinstance(path_res, BatchLambdaPathResult)
        assert np.all(np.diff(path_res.lambdas) < 0)
        assert path_res.path_g_dev.shape == (k_models, len(lam_grid))
        assert path_res.best_lambdas.shape == (k_models,)
        # EDF increases monotonically as lambda decreases along the scan
        assert np.all(np.diff(path_res.path_edf, axis=1) >= -0.25)

    gcv_res = batch_jax_rs_lambda_path(
        ys=jnp.asarray(ys_curve),
        Xs_per_model=(jnp.asarray(X_sm), jnp.asarray(np.ones((n_obs, 1)))),
        base_penalties=(jnp.asarray(S_sm), None),
        family_spec=spec,
        lambda_grid=lam_grid,
        criterion="GCV",
        chunk_size=5,
        max_outer=25,
        tol=1e-5,
    )
    extreme_over = batch_jax_rs_fit(
        jnp.asarray(ys_curve),
        (jnp.asarray(X_sm), jnp.asarray(np.ones((n_obs, 1)))),
        spec,
        penalties=(jnp.asarray(1e4 * S_sm), None),
        return_penalized=True,
    )
    mse_selected = np.mean([(np.asarray(r.params[0]) - f_true) ** 2 for r in gcv_res.best_results])
    mse_over = np.mean([(np.asarray(r.params[0]) - f_true) ** 2 for r in extreme_over])
    assert mse_selected < 0.2 * mse_over


def test_fit_panel_gamlss_long_format_smooth_global_warmstart_and_custom_family() -> None:
    rng = np.random.default_rng(808)
    group_ids = [f"G_{i:02d}" for i in range(15)]
    g_col = []
    x_col = []
    t_col = []
    y_col = []
    newdata_by_group = {}

    for idx, gid in enumerate(group_ids):
        n_g = 30 + (idx % 5) * 16
        x_g = rng.normal(0.0, 1.0, size=n_g)
        t_g = np.linspace(0.0, 1.0, n_g)
        mu_g = 1.0 + (0.6 + 0.05 * idx) * x_g + 0.8 * np.sin(2.0 * np.pi * t_g)
        y_g = mu_g + rng.normal(0.0, 0.25, size=n_g)
        g_col.extend([gid] * n_g)
        x_col.extend(x_g.tolist())
        t_col.extend(t_g.tolist())
        y_col.extend(y_g.tolist())
        newdata_by_group[gid] = {
            "x": rng.normal(0.0, 1.0, size=10),
            "t": np.linspace(0.1, 0.9, 10),
        }

    panel = {
        "store_id": np.asarray(g_col),
        "x": np.asarray(x_col, dtype=np.float64),
        "t": np.asarray(t_col, dtype=np.float64),
        "y": np.asarray(y_col, dtype=np.float64),
    }

    res = fit_panel_gamlss(
        "y ~ x + pb(t, inter=6)",
        family=NO(),
        data=panel,
        group_col="store_id",
        sigma_formula="~ 1",
        lambda_grid=[1e3, 100.0, 10.0, 1.0, 0.1],
        smooth_criterion="GCV",
        warm_start="global",
        max_outer=18,
    )

    assert isinstance(res, PanelBatchResult)
    assert len(res.group_ids) == 15
    assert np.all(res.converged)
    assert res.selected_lambdas is not None and len(res.selected_lambdas) == 15
    assert "PanelBatchResult" in res.summary()
    records = res.to_records()
    assert len(records) == 15 and "selected_lambda" in records[0]
    g0 = res.get_group("G_00")
    assert g0["group_id"] == "G_00"
    assert g0["params"]["mu"].shape[0] == 30

    preds = res.predict_params(newdata_by_group)
    assert len(preds) == 15
    for gid in group_ids:
        assert np.all(np.isfinite(preds[gid]["mu"]))
        assert np.all(preds[gid]["sigma"] > 0.0)

    # WP-1.3 custom JAXDistribution family works directly inside fit_panel_gamlss
    class _PanelCustomNormal(JAXDistribution):
        name = "PanelCustomNormal_WP21"
        parameters = ("mu", "sigma")
        links = {"mu": "identity", "sigma": "log"}

        @staticmethod
        def log_prob(y, mu, sigma):
            s = jnp.maximum(sigma, 1e-8)
            z = (y - mu) / s
            return -0.5 * jnp.log(2.0 * jnp.pi) - jnp.log(s) - 0.5 * z * z

    custom_res = fit_panel_gamlss(
        "y ~ x",
        family=_PanelCustomNormal(),
        data=panel,
        group_col="store_id",
        sigma_formula="~ 1",
        chunk_size=8,
        max_outer=20,
    )
    assert custom_res.family_name == "PanelCustomNormal_WP21"
    assert np.all(np.isfinite(custom_res.g_dev))
    assert np.all(custom_res.converged)


def test_gamlss_rs_jax_batch_uses_bucketed_vmap(monkeypatch) -> None:
    from omnilss.algorithms import jax_rs_integration

    rng = np.random.default_rng(512)
    datasets = []
    for n_g in (35, 55, 80):
        x = rng.normal(0.0, 1.0, size=n_g)
        y = 1.5 + 0.8 * x + rng.normal(0.0, 0.3, size=n_g)
        datasets.append({"y": y, "x": x})

    expected = [
        gamlss_rs_jax("y ~ x", family=NO(), data=ds, sigma_formula="~ 1")
        for ds in datasets
    ]

    def _forbid_single_core(*args, **kwargs):
        raise AssertionError("single-model jax_rs_fit_core should not run for k>1 batch")

    monkeypatch.setattr(jax_rs_integration, "jax_rs_fit_core", _forbid_single_core)

    batched = gamlss_rs_jax_batch(
        "y ~ x", families=NO(), datasets=datasets, sigma_formula="~ 1"
    )
    assert len(batched) == 3
    for m_b, m_e in zip(batched, expected, strict=True):
        np.testing.assert_allclose(m_b.g_dev, m_e.g_dev, rtol=1e-8)
        np.testing.assert_allclose(
            np.asarray(m_b.coefficients["mu"]),
            np.asarray(m_e.coefficients["mu"]),
            rtol=1e-7,
        )


def test_10k_panel_scale_chunked_vmap() -> None:
    rng = np.random.default_rng(10_000)
    k_models = 10_000
    n_obs = 40
    x = np.linspace(-1.0, 1.0, n_obs)
    slopes = rng.uniform(0.3, 1.5, size=(k_models, 1))
    ys = 1.0 + slopes * x[None, :] + rng.normal(0.0, 0.35, size=(k_models, n_obs))

    X_mu = jnp.asarray(np.column_stack([np.ones(n_obs), x]), dtype=jnp.float64)
    X_sig = jnp.ones((n_obs, 1), dtype=jnp.float64)
    spec = get_jax_spec("NO")

    cache_before = len(_COMPILED_BATCH_RS_KERNELS)
    results = batch_jax_rs_fit(
        ys=jnp.asarray(ys, dtype=jnp.float64),
        Xs_per_model=(X_mu, X_sig),
        family_specs=spec,
        max_outer=12,
        max_inner=1,
        tol=1e-4,
        chunk_size=512,
    )
    assert len(results) == k_models
    assert all(np.isfinite(r.g_dev) and r.converged for r in results)
    # Only the cached compiled batch kernel should be registered (at most +1 if not yet warm)
    assert len(_COMPILED_BATCH_RS_KERNELS) <= cache_before + 1


def test_wp21_lazy_exports_no_eager_jax() -> None:
    code = """
import sys
import omnilss
assert "jax" not in sys.modules, "import omnilss eagerly imported jax"
assert "pandas" not in sys.modules, "import omnilss eagerly imported pandas"
expected = [
    "batch_jax_rs_fit",
    "batch_jax_rs_fit_bucketed",
    "batch_jax_rs_lambda_path",
    "BatchLambdaPathResult",
    "BucketedBatchStats",
    "PenalizedJaxRSResult",
    "fit_panel_gamlss",
    "PanelBatchResult",
    "gamlss_rs_jax_batch",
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
