# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 1 (Week 1-2) P0 mathematical, formula, distribution & inference regression tests."""

from __future__ import annotations

import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from omnilss import gamlss
from omnilss.algorithms.jax_family_specs import make_bi_spec, make_tf_spec
from omnilss.distributions_b16 import BCCGo
from omnilss.formula_parser import parse_formula
from omnilss.gamlss_cens import cens_d
from omnilss.gamlss_tr import trun_d, trun_p
from omnilss.prediction_runtime import predict_mean
from omnilss.smooth_fitting import build_smooth_design
from omnilss.vcov_gamlss import _stabilize_covariance_from_hessian, vcov


def test_factor_plus_smooth_basis_columns_match_design_matrix():
    rng = np.random.default_rng(123)
    n = 80
    g = np.array(["a", "b", "c", "d"] * (n // 4))
    x = rng.uniform(0.0, 1.0, size=n)
    y = rng.normal(loc=x, scale=0.2, size=n)

    info = build_smooth_design("y ~ factor(g) + pb(x)", {"y": y, "g": g, "x": x})
    # 1 intercept + 3 factor dummy columns = 4 linear columns
    assert info.linear_columns == 4
    s_col, e_col = info.smooth_fits[0].basis_columns
    assert s_col == 4
    assert e_col == info.X.shape[1]


def test_formula_parser_preserves_nested_minus_one_and_handles_zero_and_inter():
    f1 = parse_formula("y ~ x + pb(x, lambda=1e-1)")
    assert f1.has_intercept is True
    assert f1.smooth_terms[0].lambda_ == pytest.approx(0.1)

    f2 = parse_formula("y ~ x + I(z - 1)")
    assert f2.has_intercept is True
    assert [t.variable for t in f2.linear_terms] == ["x", "I(z - 1)"]

    f3 = parse_formula("y ~ 0 + x")
    assert f3.has_intercept is False
    assert [t.variable for t in f3.linear_terms] == ["x"]

    f4 = parse_formula("y ~ x1 + x2 - 1")
    assert f4.has_intercept is False

    # inter=15 should not raise TypeError in build_smooth_design
    x = np.linspace(0.0, 1.0, 40)
    y = np.sin(2.0 * np.pi * x)
    info = build_smooth_design("y ~ pb(x, inter=15)", {"y": y, "x": x})
    assert info.X.shape[0] == 40
    assert info.X.shape[1] > 10


def test_formula_parser_does_not_silently_drop_smooth_interaction():
    f = parse_formula("y ~ pb(x) * z")
    # fullmatch prevents matching pb(x) while silently discarding "* z"
    assert len(f.smooth_terms) == 0
    assert len(f.linear_terms) == 1
    assert f.linear_terms[0].variable == "pb(x) * z"


def test_bi_spec_bd_gt_1_preserves_count_y_equal_1():
    spec = make_bi_spec(bd=10.0)
    y = jnp.array([0.0, 1.0, 5.0, 10.0], dtype=jnp.float64)
    mu = jnp.array([0.2, 0.2, 0.5, 0.8], dtype=jnp.float64)
    # y=1 out of bd=10 trials -> P(Y=1) = 10 * 0.2 * 0.8^9
    expected_y1 = math.log(10.0) + math.log(0.2) + 9.0 * math.log(0.8)
    ll = spec.loglik_fn(y, mu)
    assert float(ll[1]) == pytest.approx(expected_y1, rel=1e-12, abs=1e-12)
    # Score at y=1 out of bd=10: (1 - 10*0.2) / (0.2*0.8) = -1 / 0.16 = -6.25
    sc = spec.score_fns[0](y, mu)
    assert float(sc[1]) == pytest.approx(-6.25, rel=1e-12, abs=1e-12)


def test_tf_spec_hess_nu_uses_exact_trigamma_fisher_info():
    spec = make_tf_spec()
    y = jnp.array([0.0, 1.0], dtype=jnp.float64)
    mu = jnp.zeros_like(y)
    sigma = jnp.ones_like(y)
    nu = jnp.array([5.0, 12.0], dtype=jnp.float64)
    h = np.asarray(spec.hessian_fns[2](y, mu, sigma, nu), dtype=float)
    from scipy.special import polygamma as sp_polygamma

    expected = 0.25 * (
        sp_polygamma(1, 0.5 * (np.asarray(nu) + 1.0))
        - sp_polygamma(1, 0.5 * np.asarray(nu))
        + (2.0 * (np.asarray(nu) + 5.0))
        / (np.asarray(nu) * (np.asarray(nu) + 1.0) * (np.asarray(nu) + 3.0))
    )
    np.testing.assert_allclose(h, expected, rtol=1e-12, atol=1e-12)


def test_interval_censoring_mixed_statuses_has_finite_jax_gradient():
    fn = cens_d("NO", type="interval")
    y_mat = jnp.array(
        [
            [0.5, 0.5, 1.0],  # event (t2 == t1)
            [0.2, 1.3, 3.0],  # interval
            [1.0, 1.0, 0.0],  # right-censored (t2 == t1)
            [-0.4, -0.4, 2.0],  # left-censored (t2 == t1)
        ],
        dtype=jnp.float64,
    )
    grad_mu = jax.grad(lambda m: jnp.sum(fn(y_mat, log=True, mu=m, sigma=1.0)))(0.3)
    assert jnp.isfinite(grad_mu)


def test_discrete_both_truncation_pmf_sums_to_one():
    fd = trun_d([1.0, 5.0], family="PO", type="both")
    fp = trun_p([1.0, 5.0], family="PO", type="both")
    support = np.array([2.0, 3.0, 4.0])
    probs = np.asarray(fd(support, mu=3.2), dtype=float)
    assert np.sum(probs) == pytest.approx(1.0, rel=1e-12, abs=1e-12)
    cdf_top = float(fp(4.0, mu=3.2))
    assert cdf_top == pytest.approx(1.0, rel=1e-12, abs=1e-12)


def test_bccgo_domain_and_nu_zero_gradient_are_exact():
    fam = BCCGo()
    y_arr = np.array([-1.0, 0.0, 1.5])
    lp_neg = float(fam.d(y_arr, 1.5, 0.3, 0.0, log=True)[0])
    assert lp_neg == -math.inf

    grad_nu0 = jax.grad(
        lambda nu: jnp.sum(fam.d(jnp.array([1.2, 1.8]), 1.5, 0.3, nu, log=True))
    )(0.0)
    assert jnp.isfinite(grad_nu0)


def test_rs_smooth_model_reports_penalized_deviance_and_delta_beta():
    rng = np.random.default_rng(7)
    x = np.linspace(-2.0, 2.0, 120)
    y = np.sin(x) + rng.normal(scale=0.3, size=x.size)
    m = gamlss("y ~ pb(x)", family="NO", data={"y": y, "x": x})
    assert m.additional_slots["P.deviance"] > m.additional_slots["G.deviance"]
    # Converged beta_l2_delta should be small, not the raw norm of coef
    assert m.additional_slots["beta_l2_delta"] < 1e-2


def test_vcov_indefinite_hessian_warns_and_avoids_zero_se():
    indefinite_h = np.array([[2.0, 0.0], [0.0, -1.5]], dtype=np.float64)
    with pytest.warns(RuntimeWarning, match="not positive definite"):
        cov = _stabilize_covariance_from_hessian(indefinite_h)
    se = np.sqrt(np.diag(cov))
    assert np.all(np.isfinite(se))
    assert np.all(se > 0.0)

    # Smoke-check robust vcov (jacfwd path)
    rng = np.random.default_rng(11)
    x = rng.normal(size=80)
    y = 1.0 + 0.5 * x + rng.normal(scale=0.5, size=80)
    m = gamlss("y ~ x", family="NO", data={"y": y, "x": x})
    r_se = vcov(m, type="se", robust=True)
    assert np.all(np.isfinite(r_se)) and np.all(r_se > 0.0)


def test_predict_mean_computes_true_expectations_for_wei_and_logno():
    rng = np.random.default_rng(99)
    n = 150
    x = rng.uniform(-1.0, 1.0, size=n)
    scale = np.exp(0.8 + 0.3 * x)
    shape = 1.5
    y_wei = scale * rng.weibull(shape, size=n)
    m_wei = gamlss("y ~ x", family="WEI", data={"y": y_wei, "x": x})
    nd = {"x": np.array([-0.5, 0.0, 0.5])}
    p_wei = m_wei.predict_params(nd)
    expected_wei = np.asarray(p_wei["mu"]) * math.gamma(1.0 + 1.0 / float(p_wei["sigma"][0]))
    np.testing.assert_allclose(predict_mean(m_wei, nd), expected_wei, rtol=1e-6)

    y_logno = np.exp(0.5 + 0.4 * x + rng.normal(scale=0.4, size=n))
    m_logno = gamlss("y ~ x", family="LOGNO", data={"y": y_logno, "x": x})
    p_logno = m_logno.predict_params(nd)
    expected_logno = np.exp(np.asarray(p_logno["mu"]) + 0.5 * np.square(np.asarray(p_logno["sigma"])))
    np.testing.assert_allclose(predict_mean(m_logno, nd), expected_logno, rtol=1e-10)
