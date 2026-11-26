"""WP-0.2 verification tests: Mixed/BI/randomized quantile residuals, worm plot alignment, and JAX vcov/rvcov."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile

import jax
import numpy as np
import pytest
from scipy.special import ndtri
from scipy.stats import binom, kstest

jax.config.update("jax_enable_x64", True)

import omnilss  # noqa: E402
from omnilss._fitting_residuals import _build_rqres_callable, _generic_rqres  # noqa: E402
from omnilss.diagnostics import quantile_residuals  # noqa: E402
from omnilss.distribution_registry import resolve  # noqa: E402
from omnilss.distributions import BI, NO  # noqa: E402
from omnilss.model import GAMLSSModel  # noqa: E402
from omnilss.vcov_gamlss import get_K, rvcov, vcov  # noqa: E402
from omnilss.worm_plot import wp_data  # noqa: E402


def test_mixed_family_rqres_beinf_zaga_zaig() -> None:
    rng = np.random.default_rng(7)
    n = 400
    # BEINF sample with atoms at 0, 1 and continuous interior (0, 1)
    u = rng.uniform(size=n)
    p0, p1 = 0.2 / 1.5, 0.3 / 1.5
    y_beinf = np.where(u < p0, 0.0, np.where(u > 1.0 - p1, 1.0, rng.beta(2.0, 2.0, size=n)))
    fam_beinf = resolve("BEINF")
    res_mid = _generic_rqres(
        fam_beinf,
        {
            "y": y_beinf,
            "mu": np.full(n, 0.5),
            "sigma": np.full(n, 0.45),
            "nu": np.full(n, 0.2),
            "tau": np.full(n, 0.3),
        },
    )
    assert abs(float(np.mean(res_mid))) < 0.25
    interior = (y_beinf > 0.0) & (y_beinf < 1.0)
    expected_interior = ndtri(
        np.asarray(fam_beinf.p(y_beinf[interior], 0.5, 0.45, 0.2, 0.3), dtype=float)
    )
    np.testing.assert_allclose(res_mid[interior], expected_interior, atol=1e-12)

    res_r1 = _generic_rqres(
        fam_beinf,
        {
            "y": y_beinf,
            "mu": np.full(n, 0.5),
            "sigma": np.full(n, 0.45),
            "nu": np.full(n, 0.2),
            "tau": np.full(n, 0.3),
        },
        randomized=True,
        seed=1,
    )
    res_r2 = _generic_rqres(
        fam_beinf,
        {
            "y": y_beinf,
            "mu": np.full(n, 0.5),
            "sigma": np.full(n, 0.45),
            "nu": np.full(n, 0.2),
            "tau": np.full(n, 0.3),
        },
        randomized=True,
        seed=2,
    )
    # Continuous points stay deterministic; atoms vary across seeds
    np.testing.assert_allclose(res_r1[interior], res_r2[interior], atol=1e-12)
    assert not np.allclose(res_r1[~interior], res_r2[~interior])
    assert kstest(res_r1, "norm").pvalue > 0.01

    # ZAGA randomized residuals should be standard normal
    zaga = resolve("ZAGA")
    y_zaga = np.where(rng.uniform(size=n) < 0.25, 0.0, rng.gamma(4.0, 0.5, size=n))
    res_zaga = _generic_rqres(
        zaga,
        {"y": y_zaga, "mu": np.full(n, 2.0), "sigma": np.full(n, 0.5), "nu": np.full(n, 0.25)},
        randomized=True,
        seed=11,
    )
    assert np.isfinite(res_zaga).all()
    assert abs(float(np.mean(res_zaga))) < 0.2


def test_bi_rqres_supports_bd_gt_1_and_randomized_diagnostics() -> None:
    fam_bi = resolve("BI")
    fn = _build_rqres_callable(fam_bi)
    assert fn is not None
    y = np.array([0.0, 2.0, 5.0, 10.0])
    mu = np.full(4, 0.35)
    bd = np.full(4, 10.0)
    res = np.asarray(fn(y=y, mu=mu, bd=bd), dtype=float)
    lows = np.where(y <= 0, 0.0, binom.cdf(y - 1, 10, 0.35))
    highs = binom.cdf(y, 10, 0.35)
    expected = ndtri(0.5 * (lows + highs))
    np.testing.assert_allclose(res, expected, atol=1e-10)

    rng = np.random.default_rng(5)
    x = rng.normal(size=80)
    y_po = rng.poisson(3.0, size=80).astype(float)
    m = omnilss.gamlss("y ~ x", family="PO", data={"y": y_po, "x": x})
    qr_mid = quantile_residuals(m, randomized=False)
    qr_r1 = quantile_residuals(m, randomized=True, seed=10)
    qr_r2 = quantile_residuals(m, randomized=True, seed=20)
    assert not np.allclose(qr_mid.residuals, qr_r1.residuals)
    assert not np.allclose(qr_r1.residuals, qr_r2.residuals)


def test_worm_plot_joint_finite_mask_and_length_mismatch() -> None:
    rng = np.random.default_rng(9)
    n = 50
    x = np.linspace(0.0, 1.0, n)
    y = 1.0 + 2.0 * x + rng.normal(0.0, 0.2, n)
    m = omnilss.gamlss("y ~ x", family="NO", data={"y": y, "x": x})
    # Inject a NaN residual to verify joint alignment with xvar
    res_with_nan = np.asarray(m.residuals, dtype=float).copy()
    res_with_nan[0] = np.nan
    m_mod = GAMLSSModel(**{**m.__dict__, "residuals": res_with_nan})
    mp = wp_data(m_mod, xvar=x, n_inter=3)
    assert sum(p.n for p in mp.panels) == n - 1
    with pytest.raises(ValueError, match="does not match"):
        wp_data(m_mod, xvar=x[:-1], n_inter=3)


def test_vcov_and_rvcov_jax_sandwich_and_offsets_match_live_r() -> None:
    rng = np.random.default_rng(42)
    n = 150
    x = np.linspace(0.0, 1.0, n)
    # Mild heteroscedasticity so robust sandwich differs meaningfully from Fisher/Hessian vcov
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2 + 0.3 * x, n)
    m = omnilss.gamlss("y ~ x", family="NO", data={"y": y, "x": x})
    V = vcov(m)
    VR = rvcov(m)
    VR_via_flag = vcov(m, robust=True)
    assert get_K(m) == 3
    assert V.shape == (3, 3) and VR.shape == (3, 3)
    np.testing.assert_allclose(VR, VR_via_flag, rtol=1e-12, atol=1e-12)
    assert not np.allclose(V, VR)

    # Fixed-parameter / offset negative loglik path stays finite
    y_bi = rng.binomial(10, 0.4, size=60).astype(float)
    x_bi = rng.normal(size=60)
    m_bi = omnilss.gamlss("y ~ x", family="BI", data={"y": y_bi, "x": x_bi, "bd": np.full(60, 10.0)})
    V_bi = vcov(m_bi)
    assert V_bi.shape == (2, 2) and np.isfinite(V_bi).all()

    if shutil.which("Rscript") is None:
        return
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
        json.dump({"x": x.tolist(), "y": y.tolist()}, tf)
        path = tf.name
    code = (
        f'suppressPackageStartupMessages(library(gamlss)); '
        f'd <- jsonlite::fromJSON("{path.replace(chr(92), "/")}"); '
        "df <- data.frame(x = d$x, y = d$y); "
        "m <- suppressWarnings(gamlss(y ~ x, data = df, family = NO())); "
        'cat(jsonlite::toJSON(list(vcov_se=sqrt(diag(vcov(m))), rvcov_se=sqrt(diag(rvcov(m)))), auto_unbox=TRUE))'
    )
    proc = subprocess.run(["Rscript", "-e", code], capture_output=True, text=True, check=True)
    r_res = json.loads(proc.stdout.strip().splitlines()[-1])
    py_se = np.sqrt(np.diag(V))
    py_rse = np.sqrt(np.diag(VR))
    np.testing.assert_allclose(py_se, np.asarray(r_res["vcov_se"], dtype=float), rtol=2e-2)
    np.testing.assert_allclose(py_rse, np.asarray(r_res["rvcov_se"], dtype=float), rtol=3e-2)
