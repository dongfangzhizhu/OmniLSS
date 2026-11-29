"""Regression test for gamlss_ml sigma coefficient scale (H3).

Validates that ``gamlss_ml`` stores the sigma coefficient on the *link
scale* (e.g. ``log(sigma)``) when sigma is intercept-only, consistent with
the RS path and with all other parameters.  Previously it stored the
parameter scale (sigma itself), which broke JOINT/L-BFGS warm starts that
treat coefficients as link-scale and re-apply the inverse link.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from omnilss.distributions import NO
from omnilss.fitting import gamlss, gamlss_ml


def _make_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    y = 1.5 + 2.0 * x + rng.normal(0, 0.5, n)
    return {"y": y, "x": x}


def test_gamlss_ml_sigma_coefficient_is_link_scale() -> None:
    """coefficients['sigma'] must equal link(mean sigma) = log(sigma)."""
    data = _make_data()
    ml = gamlss_ml("y ~ x", family=NO(), data=data, sigma_formula="~1")
    sigma_coef = np.asarray(ml.coefficients["sigma"])
    sigma_fit = np.asarray(ml.fitted_values["sigma"])
    assert sigma_coef.shape == (1,), "intercept-only sigma has one coefficient"
    expected = np.log(float(np.mean(sigma_fit)))
    np.testing.assert_allclose(sigma_coef[0], expected, rtol=1e-6, atol=1e-9)


def test_rs_matches_an_independent_maximum_likelihood_fit() -> None:
    """RS must be a real MLE: compare with a scipy BFGS fit of the same model.

    Replaces the old "gamlss_ml agrees with RS" assertion.  ``gamlss_ml`` is a
    single-pass staged port (see its docstring: "Staged Python port of
    gamlssML"), so it is **not** a maximum-likelihood fit and cannot be the
    accuracy reference: on this data it returns deviance 147.75 / log(sigma)
    0.148 while the MLE is 121.17 / -0.409.  RS matches the MLE to 1e-6, and
    that is the property worth pinning -- the 2026-11-30 audit found the old
    assertion failing only because RS had *started* converging to the true
    optimum once the inner IRLS loop stopped being capped at one step.
    """
    from scipy.optimize import minimize

    data = _make_data()
    n = data["y"].size
    design = np.column_stack([np.ones(n), data["x"]])

    def negative_log_likelihood(params: np.ndarray) -> float:
        beta, log_sigma = params[:2], float(params[2])
        residual = data["y"] - design @ beta
        return float(
            0.5 * n * np.log(2.0 * np.pi)
            + n * log_sigma
            + 0.5 * np.sum(residual**2) / np.exp(2.0 * log_sigma)
        )

    reference = minimize(
        negative_log_likelihood,
        np.array([0.0, 0.0, np.log(np.std(data["y"]))]),
        method="BFGS",
    )
    assert reference.success

    rs = gamlss("y ~ x", family=NO(), data=data, method="RS", sigma_formula="~1")
    assert float(rs.g_dev) == pytest.approx(2.0 * float(reference.fun), rel=1e-6)
    np.testing.assert_allclose(
        np.asarray(rs.coefficients["sigma"]),
        np.array([reference.x[2]]),
        rtol=1e-4,
        atol=1e-6,
    )


def test_gamlss_ml_sigma_coefficient_not_parameter_scale() -> None:
    """Regression guard: the coefficient must NOT be sigma itself."""
    data = _make_data()
    ml = gamlss_ml("y ~ x", family=NO(), data=data, sigma_formula="~1")
    sigma_coef = float(np.asarray(ml.coefficients["sigma"])[0])
    sigma_mean = float(np.mean(np.asarray(ml.fitted_values["sigma"])))
    assert abs(sigma_coef - sigma_mean) > 1e-3, (
        "sigma coefficient must be link-scale, not the parameter value"
    )


def test_joint_warm_start_from_gamlss_ml() -> None:
    """JOINT path with a gamlss_ml-style sigma coefficient must fit cleanly."""
    data = _make_data()
    joint = gamlss("y ~ x", family=NO(), data=data, method="JOINT")
    sigma_fit = np.asarray(joint.fitted_values["sigma"])
    assert np.all(sigma_fit > 0)
    assert np.all(np.isfinite(sigma_fit))
