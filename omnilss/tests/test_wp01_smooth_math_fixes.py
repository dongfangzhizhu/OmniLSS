"""WP-0.1 verification tests: GCV/REML/PB-ML, weights passthrough, and joint EDF."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import omnilss  # noqa: E402
from omnilss.smooth_fitting import build_smooth_design, compute_joint_smooth_edf  # noqa: E402
from omnilss.smoothers.bsplines import bspline_basis  # noqa: E402
from omnilss.smoothers.gcv import compute_gcv_score, optimize_lambda_gcv  # noqa: E402
from omnilss.smoothers.pb import _fit_ml  # noqa: E402
from omnilss.smoothers.penalties import difference_penalty, penalty_matrix  # noqa: E402
from omnilss.smoothers.reml import compute_reml_score, optimize_lambda_reml  # noqa: E402
from omnilss.smoothing_selection import (  # noqa: E402
    _fast_gcv,
    _fast_reml,
    compute_reml_score_exact,
)


def _sine_basis(n: int = 150, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.3, n)
    knots = np.concatenate([np.zeros(3), np.linspace(0.0, 1.0, 21), np.ones(3)])
    X = np.array(bspline_basis(x, knots, degree=3), dtype=np.float64)
    p = X.shape[1]
    D = difference_penalty(p, order=2)
    S = penalty_matrix(p, order=2)
    return x, y, X, D, S


def test_fast_gcv_matches_direct_unpenalized_rss() -> None:
    _, y, X, _, S = _sine_basis()
    rng = np.random.default_rng(1)
    weights = rng.uniform(0.5, 2.5, size=len(y))

    for w in (np.ones_like(y), weights):
        res_fast = _fast_gcv(X, y, S, weights=w, lambda_min=1e-6, lambda_max=1e6)
        lam_dir, gcv_dir = optimize_lambda_gcv(
            y, X, S, lambda_range=(1e-6, 1e6), weights=w
        )
        assert res_fast.lambda_opt > 1e-4
        assert res_fast.edf < X.shape[1] - 1.0
        assert res_fast.criterion_value == pytest.approx(gcv_dir, rel=1e-5)
        assert lam_dir == pytest.approx(res_fast.lambda_opt, rel=1e-5)
        direct_score = compute_gcv_score(y, X, S, res_fast.lambda_opt, weights=w)
        assert res_fast.criterion_value == pytest.approx(direct_score, rel=1e-5)


def test_reml_matches_exact_and_accepts_weights() -> None:
    _, y, X, _, S = _sine_basis()
    rng = np.random.default_rng(2)
    weights = rng.uniform(0.4, 2.0, size=len(y))

    for w in (np.ones_like(y), weights):
        lam_reml, score_reml = optimize_lambda_reml(
            y, X, S, lambda_range=(1e-6, 1e6), weights=w
        )
        exact = compute_reml_score_exact(y, X, S, lam_reml, weights=w)
        fast = _fast_reml(X, y, S, weights=w, lambda_min=1e-6, lambda_max=1e6)
        assert lam_reml > 1e-3  # must not collapse to 1e-6 lower bound
        assert score_reml == pytest.approx(exact, rel=1e-6)
        assert fast.lambda_opt == pytest.approx(lam_reml, rel=1e-4)
        assert compute_reml_score(y, X, S, lam_reml, weights=w) == pytest.approx(
            exact, rel=1e-6
        )


def test_pb_fit_ml_is_genuine_and_respects_order() -> None:
    _, y, X, _, _ = _sine_basis()
    p = X.shape[1]
    for order in (1, 2, 3):
        D = difference_penalty(p, order=order)
        P = penalty_matrix(p, order=order)
        lam, beta, edf = _fit_ml(
            jnp.asarray(X),
            jnp.asarray(y),
            jnp.ones(len(y), dtype=jnp.float64),
            jnp.asarray(D),
            jnp.asarray(P),
            order=order,
            max_iter=30,
            tol=1e-6,
        )
        assert np.isfinite(lam) and 1e-7 <= lam <= 1e7
        assert np.all(np.isfinite(beta))
        assert order <= edf < p


def test_rs_persists_real_weights_and_computes_joint_edf() -> None:
    np.random.seed(0)
    n = 150
    x1 = np.linspace(0.0, 1.0, n)
    x2 = np.linspace(-1.0, 1.0, n)
    y = (
        np.sin(2.0 * np.pi * x1)
        + 0.5 * (x2**2)
        + np.random.normal(0.0, 0.3, n)
    )
    m = omnilss.gamlss("y ~ pb(x1) + pb(x2)", family="NO", data={"y": y, "x1": x1, "x2": x2})

    iw_mu = np.asarray(m.iterative_weights["mu"], dtype=np.float64)
    assert not np.allclose(iw_mu, 1.0)
    per_term = omnilss.edf(m, print=False)
    assert set(per_term) == {"x1", "x2"}
    assert sum(per_term.values()) == pytest.approx(
        m.additional_slots["smooth_edf"]["mu"], rel=1e-10
    )
    assert m.df_fit == pytest.approx(sum(per_term.values()) + 2.0, rel=1e-10)

    # Direct check of joint EDF orthogonalization vs collinear intercept
    design_info = build_smooth_design("y ~ pb(x1) + pb(x2)", {"y": y, "x1": x1, "x2": x2})
    tot, parts = compute_joint_smooth_edf(design_info.X, np.ones(n), design_info.smooth_fits)
    assert tot == pytest.approx(sum(parts), rel=1e-12)
    assert tot < design_info.X.shape[1] - design_info.linear_columns


def test_no_pb_df_fit_close_to_live_r() -> None:
    if shutil.which("Rscript") is None:
        pytest.skip("Rscript not available")
    np.random.seed(0)
    n = 150
    x = np.linspace(0.0, 1.0, n)
    y = np.sin(2.0 * np.pi * x) + np.random.normal(0.0, 0.3, n)
    m = omnilss.gamlss("y ~ pb(x)", family="NO", data={"y": y, "x": x})

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
        json.dump({"x": x.tolist(), "y": y.tolist()}, tf)
        path = tf.name
    code = (
        f'suppressPackageStartupMessages(library(gamlss)); '
        f'd <- jsonlite::fromJSON("{path.replace(chr(92), "/")}"); '
        "df <- data.frame(x = d$x, y = d$y); "
        "m <- suppressWarnings(gamlss(y ~ pb(x), data = df, family = NO())); "
        'cat(jsonlite::toJSON(list(df=unname(m$df.fit), dev=unname(m$G.deviance)), auto_unbox=TRUE))'
    )
    proc = subprocess.run(["Rscript", "-e", code], capture_output=True, text=True, check=True)
    r_res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert abs(float(m.df_fit) - float(r_res["df"])) < 2.0
    assert abs(float(m.deviance) - float(r_res["dev"])) / max(abs(float(r_res["dev"])), 1.0) < 0.25
