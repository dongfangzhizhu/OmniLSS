# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 2C tests: vectorized B-splines, spectral df, <40ms CPU RS smoothing, XLA auto-lambda, PIG/GIG loops, and __all__ convergence."""

from __future__ import annotations

import subprocess
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

import omnilss
from omnilss import gamlss
from omnilss.algorithms.jax_family_specs import get_jax_spec
from omnilss.algorithms.jax_rs_core import (
    PenalizedAutoLambdaResult,
    jax_rs_fit_penalized_auto_lambda,
)
from omnilss.gig import qGIG
from omnilss.pig import pPIG, qPIG
from omnilss.smoothers.bsplines import bspline_basis, bspline_basis_numpy, create_knots
from omnilss.smoothers.penalties import _edf_numpy, find_lambda_for_df, penalty_matrix


def test_single_model_cpu_speed_kpi_under_40ms() -> None:
    rng = np.random.RandomState(42)
    n = 300
    x = np.linspace(0.0, 10.0, n)
    y = np.sin(x) + rng.normal(0.0, 0.3, size=n)
    data = {"y": y, "x": x}

    # Numerical parity preserved
    assert float(gamlss("y ~ pb(x)", family="NO", data=data).g_dev) == pytest.approx(106.655441, abs=1e-4)
    assert float(gamlss("y ~ ps(x)", family="NO", data=data).g_dev) == pytest.approx(252.047848, abs=0.2)

    # Isolate NumPy/SciPy timing from prior XLA CPU thread-pool spin-wait in pytest
    code = """
import json, time
import numpy as np
from omnilss import gamlss

rng = np.random.RandomState(42)
n = 300
x = np.linspace(0.0, 10.0, n)
y = np.sin(x) + rng.normal(0.0, 0.3, size=n)
data = {"y": y, "x": x}

for fml in ("y ~ x", "y ~ pb(x)", "y ~ ps(x)", "y ~ cs(x)"):
    gamlss(fml, family="NO", data=data)

timings = {}
for fml in ("y ~ x", "y ~ pb(x)", "y ~ ps(x)", "y ~ cs(x)"):
    ts = []
    for _ in range(7):
        t0 = time.perf_counter()
        gamlss(fml, family="NO", data=data)
        ts.append((time.perf_counter() - t0) * 1000.0)
    timings[fml] = float(np.median(ts))

assert timings["y ~ x"] < 20.0, f"y ~ x took {timings['y ~ x']:.2f} ms"
assert timings["y ~ pb(x)"] < 40.0, f"y ~ pb(x) took {timings['y ~ pb(x)']:.2f} ms"
assert timings["y ~ ps(x)"] < 40.0, f"y ~ ps(x) took {timings['y ~ ps(x)']:.2f} ms"
assert timings["y ~ cs(x)"] < 50.0, f"y ~ cs(x) took {timings['y ~ cs(x)']:.2f} ms"
print(json.dumps(timings))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_vectorized_bspline_basis_numpy_and_traced_parity() -> None:
    x = np.linspace(0.0, 10.0, 300)
    knots = create_knots(x, inter=20, degree=3, spacing="equidistant")

    # Speed and exactness on NumPy path
    t0 = time.perf_counter()
    B_np = bspline_basis_numpy(x, knots, degree=3)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert B_np.shape == (300, 23)
    assert elapsed_ms < 10.0
    # Partition of unity over interior & boundary
    np.testing.assert_allclose(np.sum(B_np, axis=1), 1.0, atol=1e-12)

    # First derivative matches central finite differences
    dB_np = bspline_basis_numpy(x[10:-10], knots, degree=3, derivative=1)
    eps = 1e-6
    fd = (bspline_basis_numpy(x[10:-10] + eps, knots, degree=3) - bspline_basis_numpy(x[10:-10] - eps, knots, degree=3)) / (2.0 * eps)
    np.testing.assert_allclose(dB_np, fd, rtol=1e-5, atol=1e-6)

    # Traced JAX bspline_basis matches NumPy path identically
    traced_fn = jax.jit(lambda xv, kv: bspline_basis(xv, kv, degree=3))
    B_jax = np.asarray(traced_fn(jnp.asarray(x), jnp.asarray(knots)))
    np.testing.assert_allclose(B_jax, B_np, rtol=1e-12, atol=1e-12)

    traced_d = jax.jit(lambda xv, kv: bspline_basis(xv, kv, degree=3, derivative=1))
    dB_jax = np.asarray(traced_d(jnp.asarray(x[10:-10]), jnp.asarray(knots)))
    np.testing.assert_allclose(dB_jax, dB_np, rtol=1e-12, atol=1e-12)


def test_spectral_find_lambda_for_df_exact_and_weighted() -> None:
    rng = np.random.default_rng(7)
    n = 200
    x = np.linspace(0.0, 1.0, n)
    knots = create_knots(x, inter=16, degree=3, spacing="equidistant")
    B = bspline_basis_numpy(x, knots, degree=3)
    P = penalty_matrix(B.shape[1], order=2)
    w = rng.uniform(0.4, 2.0, size=n)

    for target in (4.5, 8.0, 12.0):
        lam = find_lambda_for_df(B, P, target_df=target, weights=w)
        edf = _edf_numpy(B, P, lam, w)
        assert abs(edf - target) < 1e-4

    with pytest.raises(ValueError, match="outside achievable range"):
        find_lambda_for_df(B, P, target_df=100.0, weights=w)


def test_xla_penalized_auto_lambda_convergence_and_speed() -> None:
    rng = np.random.RandomState(42)
    n = 300
    x = np.linspace(0.0, 10.0, n)
    y = np.sin(x) + rng.normal(0.0, 0.3, size=n)
    data = {"y": y, "x": x}

    knots = create_knots(x, inter=20, degree=3, spacing="equidistant")
    B = bspline_basis_numpy(x, knots, degree=3)
    X_mu = np.column_stack([np.ones(n), B])
    X_si = np.ones((n, 1), dtype=np.float64)
    P_mu = np.zeros((X_mu.shape[1], X_mu.shape[1]), dtype=np.float64)
    P_mu[1:, 1:] = penalty_matrix(B.shape[1], order=2)
    P_si = np.zeros((1, 1), dtype=np.float64)

    spec = get_jax_spec("NO")
    y_j = jnp.asarray(y, dtype=jnp.float64)
    Xs = (jnp.asarray(X_mu, dtype=jnp.float64), jnp.asarray(X_si, dtype=jnp.float64))
    base_Ps = (jnp.asarray(P_mu, dtype=jnp.float64), jnp.asarray(P_si, dtype=jnp.float64))

    res = jax_rs_fit_penalized_auto_lambda(
        y_j,
        Xs,
        base_penalties=base_Ps,
        smooth_slices=((1, X_mu.shape[1], 2), None),
        spec=spec,
        max_lambda_iters=8,
    )
    assert isinstance(res, PenalizedAutoLambdaResult)
    assert res.converged
    assert res.lambdas[0] > 0.1

    # Isolate XLA timing from prior OpenBLAS/SciPy thread-pool activation in pytest
    code = """
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from omnilss.algorithms.jax_family_specs import get_jax_spec
from omnilss.algorithms.jax_rs_core import jax_rs_fit_penalized_auto_lambda
from omnilss.smoothers.bsplines import bspline_basis_numpy, create_knots
from omnilss.smoothers.penalties import penalty_matrix

rng = np.random.RandomState(42)
n = 300
x = np.linspace(0.0, 10.0, n)
y = np.sin(x) + rng.normal(0.0, 0.3, size=n)
knots = create_knots(x, inter=20, degree=3, spacing="equidistant")
B = bspline_basis_numpy(x, knots, degree=3)
X_mu = np.column_stack([np.ones(n), B])
X_si = np.ones((n, 1), dtype=np.float64)
P_mu = np.zeros((X_mu.shape[1], X_mu.shape[1]), dtype=np.float64)
P_mu[1:, 1:] = penalty_matrix(B.shape[1], order=2)
P_si = np.zeros((1, 1), dtype=np.float64)
spec = get_jax_spec("NO")
y_j = jnp.asarray(y, dtype=jnp.float64)
Xs = (jnp.asarray(X_mu, dtype=jnp.float64), jnp.asarray(X_si, dtype=jnp.float64))
base_Ps = (jnp.asarray(P_mu, dtype=jnp.float64), jnp.asarray(P_si, dtype=jnp.float64))

jax_rs_fit_penalized_auto_lambda(
    y_j, Xs, base_penalties=base_Ps, smooth_slices=((1, X_mu.shape[1], 2), None), spec=spec, max_lambda_iters=8
)
ts = []
for _ in range(5):
    t0 = time.perf_counter()
    res_w = jax_rs_fit_penalized_auto_lambda(
        y_j, Xs, base_Ps, ((1, X_mu.shape[1], 2), None), spec=spec, max_lambda_iters=8
    )
    _ = res_w.g_dev
    ts.append((time.perf_counter() - t0) * 1000.0)
med = float(np.median(ts))
assert med < 20.0, f"XLA auto-lambda took {med:.2f} ms ({ts})"
print(f"XLA auto-lambda median={med:.2f} ms")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"

    ref_model = gamlss("y ~ pb(x)", family="NO", data=data)
    assert abs(float(res.g_dev) - float(ref_model.g_dev)) < 0.5


def test_pig_and_gig_optimized_loops_preserve_accuracy() -> None:
    q_vals = jnp.array([0.0, 1.0, 3.0, 7.0], dtype=jnp.float64)
    cdf_vals = pPIG(q_vals, mu=2.0, sigma=0.5)
    assert np.all(np.isfinite(cdf_vals))
    assert np.all(np.diff(np.asarray(cdf_vals)) > 0.0)

    probs = jnp.array([0.0, 0.25, 0.5, 0.9, 1.0 - 1e-10], dtype=jnp.float64)
    qs = np.asarray(qPIG(probs, mu=2.0, sigma=0.5))
    assert qs[0] == 0.0
    assert np.isinf(qs[-1])
    for idx in (1, 2, 3):
        c_here = float(pPIG(qs[idx], mu=2.0, sigma=0.5))
        assert c_here >= float(probs[idx]) - 1e-12

    gig_p = jnp.array([0.0, 0.1, 0.5, 0.9, 1.0], dtype=jnp.float64)
    gig_q = np.asarray(qGIG(gig_p, mu=2.0, sigma=0.8, nu=-0.5))
    assert gig_q[0] == 0.0
    assert np.isinf(gig_q[-1])
    assert np.all(np.diff(gig_q[1:-1]) > 0.0)


def test_top_level_all_converged_and_lazy_backcompat() -> None:
    assert 60 <= len(omnilss.__all__) <= 105, f"Unexpected __all__ size: {len(omnilss.__all__)}"
    # Flagship API & 25 JAX distributions are exported
    for sym in ("gamlss", "NO", "SHASH", "fit_panel_gamlss", "fit_wide_deep_gamlss", "sample_posterior"):
        assert sym in omnilss.__all__

    # Legacy symbols remain lazily importable via PEP 562 without eager heavy imports
    code = """
import sys
import omnilss
for heavy in ("jax", "scipy.stats", "pandas"):
    assert heavy not in sys.modules, f"{heavy} eagerly imported"
from omnilss import fitDist, SHASHo
assert callable(fitDist) and callable(SHASHo)
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
