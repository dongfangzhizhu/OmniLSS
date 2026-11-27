"""Tests for WP-1.2: Diagnostics toolkit, 4-in-1 plot(), worm_plot, centiles viz, LR_test, compare_models."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import omnilss
from omnilss import (
    BI,
    BEINF,
    NO,
    PO,
    LR_test,
    compare_models,
    gaic_weights,
    gamlss,
    get_rqres,
    likelihood_ratio_test,
    plot,
    plot_centiles,
    plot_diagnostics,
    worm_plot,
)
from omnilss.centilesPLOT import plot_centiles_interactive
from omnilss.model import GAMLSSModel
from omnilss.worm_plot import wp_data, wp_interactive

HAS_PLOTLY = importlib.util.find_spec("plotly") is not None


def _fit_gaussian_growth() -> tuple[GAMLSSModel, GAMLSSModel, GAMLSSModel, dict[str, np.ndarray]]:
    rng = np.random.default_rng(1234)
    n = 120
    age = np.linspace(1.0, 18.0, n)
    grp = np.array(["A" if i % 3 == 0 else ("B" if i % 3 == 1 else "C") for i in range(n)])
    mu_true = 10.0 + 1.8 * age - 0.03 * (age**2)
    sigma_true = np.exp(-0.2 + 0.04 * age)
    y = mu_true + sigma_true * rng.standard_normal(n)
    data = {"y": y, "age": age, "age2": age**2, "grp": grp}
    m0 = gamlss("y ~ 1", sigma_formula="~ 1", family=NO(), data=data)
    m1 = gamlss("y ~ age", sigma_formula="~ 1", family=NO(), data=data)
    m2 = gamlss("y ~ age + age2", sigma_formula="~ age", family=NO(), data=data)
    return m0, m1, m2, data


def test_plot_4in1_panel_and_model_method() -> None:
    _, m1, m2, _ = _fit_gaussian_growth()
    diag = plot_diagnostics(m2, xvar="age")
    assert diag.fitted_x.shape == (120,)
    assert diag.residual_y.shape == (120,)
    assert diag.index_x.shape == (120,)
    assert diag.summary_stats["filliben"] > 0.90

    fig = plot(m2, xvar="age", ts=True, summaries=True, show=False)
    assert isinstance(fig, plt.Figure)
    assert len(fig.axes) == 4
    titles = [ax.get_title() for ax in fig.axes]
    assert titles[0] == "Residuals vs Fitted Values"
    assert titles[1] == "Residuals vs age"
    assert titles[2] == "Density Estimate"
    assert titles[3] == "Normal Q-Q Plot"
    plt.close(fig)

    fig_method = m1.plot(show=False)
    assert isinstance(fig_method, plt.Figure)
    assert len(fig_method.axes) == 4
    plt.close(fig_method)


def test_discrete_and_mixed_randomized_rqres_and_plots() -> None:
    rng = np.random.default_rng(77)
    n = 90
    x = np.linspace(-1.0, 1.0, n)

    # Poisson discrete count model
    y_po = rng.poisson(np.exp(0.8 + 0.5 * x))
    m_po = gamlss("y ~ x", family=PO(), data={"y": y_po, "x": x})
    samples = get_rqres(m_po, howmany=4, order=False, seed=42)
    assert samples.shape == (n, 4)
    assert np.all(np.isfinite(samples))

    diag_a1 = plot_diagnostics(m_po, xvar="x", randomized=True, seed=11)
    diag_a2 = plot_diagnostics(m_po, xvar="x", randomized=True, seed=11)
    diag_b = plot_diagnostics(m_po, xvar="x", randomized=True, seed=12)
    np.testing.assert_allclose(diag_a1.residual_y, diag_a2.residual_y)
    assert not np.allclose(diag_a1.residual_y, diag_b.residual_y)

    fig_po = plot(m_po, randomized=True, seed=11, show=False)
    assert len(fig_po.axes) == 4
    plt.close(fig_po)

    # Binomial discrete with bd > 1
    bd = np.full(n, 10.0)
    p_true = 1.0 / (1.0 + np.exp(-(0.2 + 0.9 * x)))
    y_bi = rng.binomial(10, p_true)
    m_bi = gamlss("y ~ x", family=BI(), data={"y": y_bi, "x": x, "bd": bd})
    bi_samples = get_rqres(m_bi, howmany=3, order=True, seed=99)
    assert bi_samples.shape == (n, 3)
    assert np.all(np.isfinite(bi_samples))
    assert np.all(np.diff(bi_samples, axis=0) >= -1e-12)

    # Mixed [0, 1] zero-and-one inflated Beta
    y_beinf = rng.uniform(0.05, 0.95, size=n)
    y_beinf[:8] = 0.0
    y_beinf[-8:] = 1.0
    m_beinf = gamlss("y ~ x", family=BEINF(), data={"y": y_beinf, "x": x})
    beinf_samples = get_rqres(m_beinf, howmany=3, seed=5)
    assert beinf_samples.shape == (n, 3)
    assert np.all(np.isfinite(beinf_samples))


def test_worm_plot_multipanel_categorical_and_cubic_diagnostics() -> None:
    m0, _, m2, data = _fit_gaussian_growth()

    # Single panel cubic fit and diagnostics
    single = wp_data(m2)
    assert single.cubic_coeffs is not None and len(single.cubic_coeffs) == 4
    assert 0.0 <= single.outside_fraction <= 1.0
    assert single.diagnostics is not None
    assert "issues" in single.diagnostics

    # Multi-panel continuous by column name
    multi_cont = wp_data(m2, xvar="age", n_inter=4)
    assert multi_cont.n_panels == 4
    assert all(p.cubic_coeffs is not None for p in multi_cont.panels)

    # Multi-panel categorical by string column name
    multi_cat = wp_data(m2, xvar="grp")
    assert multi_cat.n_panels == 3
    assert [p.group_label for p in multi_cat.panels] == ["grp=A", "grp=B", "grp=C"]

    fig_wp = worm_plot(m0, xvar="grp", cubic=True, show=False)
    assert isinstance(fig_wp, plt.Figure)
    plt.close(fig_wp)

    fig_m = m2.worm_plot(xvar=data["age"], n_inter=3, show=False)
    assert isinstance(fig_m, plt.Figure)
    plt.close(fig_m)

    if HAS_PLOTLY:
        pfig = wp_interactive(m2, xvar="grp", cubic=True)
        assert len(pfig.data) > 0


def test_plot_centiles_and_model_method() -> None:
    _, _, m2, _ = _fit_gaussian_growth()
    fig = plot_centiles(m2, xvar="age", cent=[5, 50, 95], show=False)
    assert isinstance(fig, plt.Figure)
    ax = fig.axes[0]
    assert len(ax.lines) == 3
    assert len(ax.collections) == 1
    plt.close(fig)

    fig_m = m2.plot_centiles("age", cent=[10, 50, 90], include_observed=False, show=False)
    assert isinstance(fig_m, plt.Figure)
    assert len(fig_m.axes[0].lines) == 3
    assert len(fig_m.axes[0].collections) == 0
    plt.close(fig_m)

    if HAS_PLOTLY:
        pfig = plot_centiles_interactive(m2, xvar="age", cent=[5, 50, 95])
        assert len(pfig.data) == 4


def test_lr_test_and_compare_models_enhancements() -> None:
    m0, m1, m2, data = _fit_gaussian_growth()

    lr = LR_test(m0, m2)
    lr2 = likelihood_ratio_test(m1, m2)
    assert lr.chi_square > 0.0
    assert lr.df > 0.0
    assert 0.0 <= lr.p_value < 0.01
    assert lr2.p_value < 0.05
    d = lr.to_dict()
    assert set(d) == {
        "chi_square",
        "df",
        "p_value",
        "null_deviance",
        "alternative_deviance",
        "null_df_fit",
        "alternative_df_fit",
    }
    assert "Likelihood Ratio Test" in str(lr)

    # Tolerance guard for tiny floating-point overshoot (<= 1e-9)
    from dataclasses import replace

    noisy_alt = replace(
        m0,
        g_dev=float(m0.g_dev) + 1e-11,
        df_fit=float(m0.df_fit) + 1.0,
    )
    noisy_lr = LR_test(m0, noisy_alt)
    assert noisy_lr.chi_square == 0.0
    assert noisy_lr.p_value == pytest.approx(1.0)

    # Compare models + GAIC weights
    cmp = compare_models(
        m0, m1, m2, k=2.0, names=["Null", "Linear", "Quadratic"], sort_by="aic"
    )
    assert len(cmp.rows) == 3
    assert cmp.rows[0].name == "Quadratic"
    assert cmp.rows[0].delta_gaic == pytest.approx(0.0)
    assert sum(r.weight or 0.0 for r in cmp.rows) == pytest.approx(1.0)
    assert "Quadratic" in str(cmp)
    df_cmp = cmp.to_dataframe()
    assert list(df_cmp["name"])[0] == "Quadratic"

    w = gaic_weights(m0, m1, m2, names=["Null", "Linear", "Quadratic"])
    assert sum(r.weight for r in w.rows) == pytest.approx(1.0)
    assert "GAIC Model Weights" in str(w)
    df_w = w.to_dataframe()
    assert len(df_w) == 3

    # Live R parity for LR.test on m0 vs m1 when R + gamlss are available
    if shutil.which("Rscript"):
        payload = json.dumps(
            {"y": data["y"].tolist(), "age": data["age"].tolist()}
        )
        r_code = f"""
        suppressPackageStartupMessages({{ library(gamlss); library(jsonlite) }})
        d <- fromJSON('{payload}')
        df <- data.frame(y=d$y, age=d$age)
        m0 <- gamlss(y ~ 1, family=NO(), data=df, trace=FALSE)
        m1 <- gamlss(y ~ age, family=NO(), data=df, trace=FALSE)
        res <- LR.test(m0, m1, print=FALSE)
        cat(toJSON(list(chi=unname(res$chi), df=unname(res$df), pval=unname(res$p.val)), auto_unbox=TRUE))
        """
        proc = subprocess.run(
            ["Rscript", "-e", r_code],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            r_res = json.loads(proc.stdout.strip().splitlines()[-1])
            py_lr = LR_test(m0, m1)
            assert py_lr.chi_square == pytest.approx(r_res["chi"], rel=1e-2, abs=1e-2)
            assert py_lr.df == pytest.approx(r_res["df"], abs=1e-3)
            assert py_lr.p_value == pytest.approx(r_res["pval"], abs=1e-4)


def test_wp12_lazy_import_preservation() -> None:
    code = "\n".join(
        [
            "import sys, omnilss",
            "heavy = [m for m in ('matplotlib', 'plotly', 'jax', 'scipy.stats', 'pandas', 'sklearn') if m in sys.modules]",
            "assert not heavy, f'Eagerly imported: {heavy}'",
            "for name in ('plot', 'worm_plot', 'worm_plot_interactive', 'plot_centiles', 'plot_centiles_interactive', 'LR_test'):",
            "    assert hasattr(omnilss, name), f'Missing {name}'",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
