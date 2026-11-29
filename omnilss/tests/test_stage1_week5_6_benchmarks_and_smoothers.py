"""Stage 1 (Week 5-6) regression tests: smoothers, R alignment, and benchmark hardening."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BENCHMARKS_DIR = _REPO_ROOT / "benchmarks"
if str(_BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCHMARKS_DIR))

from omnilss import gamlss
from omnilss.smoothers.bsplines import bspline_design_matrix
from omnilss.smoothers.cs import fit_cubic_spline


def test_pb_equidistant_extended_knots_and_partition_of_unity() -> None:
    rng = np.random.default_rng(7)
    x = rng.uniform(-2.0, 5.0, size=150)
    X, knots = bspline_design_matrix(x, inter=20, degree=3, spacing="equidistant")

    assert X.shape == (150, 23)
    assert len(knots) == 20 + 2 * 3 + 1
    diffs = np.diff(knots)
    np.testing.assert_allclose(diffs, diffs[0], rtol=1e-12, atol=1e-12)
    row_sums = np.sum(np.asarray(X), axis=1)
    assert float(np.max(np.abs(row_sums - 1.0))) < 1e-12


def test_reinsch_cs_exact_edf_linearity_weights_selection_and_extrapolation() -> None:
    rng = np.random.default_rng(11)
    x = np.linspace(0.0, 4.0, 80)

    # 1. Zero residual on exact linear function
    y_lin = 2.0 + 3.0 * x
    res_lin = fit_cubic_spline(x, y_lin, df=4)
    assert float(np.max(np.abs(res_lin.residuals))) < 1e-10

    # 2. Exact target edf = df + 2 (R gamlss::cs convention)
    y_sine = np.sin(x) + rng.normal(0.0, 0.15, size=len(x))
    res_df3 = fit_cubic_spline(x, y_sine, df=3)
    res_df8 = fit_cubic_spline(x, y_sine, df=8)
    assert res_df3.edf == pytest.approx(5.0, abs=1e-3)
    assert res_df8.edf == pytest.approx(10.0, abs=1e-3)

    # 3. Weights pull fitted curve toward high-weight observation
    y_w = y_lin.copy()
    mid = len(x) // 2
    y_w[mid] += 5.0
    w_low = np.ones_like(x)
    w_high = np.ones_like(x)
    w_high[mid] = 100.0
    fit_low = fit_cubic_spline(x, y_w, weights=w_low, df=4)
    fit_high = fit_cubic_spline(x, y_w, weights=w_high, df=4)
    assert abs(fit_high.fitted_values[mid] - y_w[mid]) < abs(fit_low.fitted_values[mid] - y_w[mid])

    # 4. Automatic GCV / REML / AIC selection recovers smooth signal
    for method in ("GCV", "REML", "AIC"):
        res_auto = fit_cubic_spline(x, y_sine, method=method)
        assert res_auto.r_squared is not None and res_auto.r_squared > 0.85

    # 5. Natural boundary linear extrapolation (f'' = 0 outside [min(x), max(x)])
    x_ext_left = np.array([-3.0, -2.0, -1.0])
    x_ext_right = np.array([5.0, 6.0, 7.0])
    np.testing.assert_allclose(np.diff(res_df3.predict(x_ext_left), 2), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.diff(res_df3.predict(x_ext_right), 2), 0.0, atol=1e-10)


def _run_r_no_smooth(formula: str, x: np.ndarray, y: np.ndarray, tmp_path: Path) -> dict | None:
    if shutil.which("Rscript") is None:
        return None
    check = subprocess.run(
        ["Rscript", "-e", "suppressMessages({library(gamlss);library(jsonlite)});cat('ok')"],
        capture_output=True,
        text=True,
        check=False,
    )
    if check.returncode != 0 or "ok" not in check.stdout:
        return None

    csv_path = tmp_path / "data.csv"
    r_path = tmp_path / "fit.R"
    np.savetxt(csv_path, np.column_stack([y, x]), delimiter=",", header="y,x", comments="")
    r_path.write_text(
        (
            "suppressMessages({library(gamlss); library(jsonlite)})\n"
            "args <- commandArgs(trailingOnly=TRUE)\n"
            "df <- read.csv(args[1])\n"
            f"fit <- gamlss({formula}, family='NO', data=df, trace=FALSE)\n"
            "cat(toJSON(list(deviance=as.numeric(fit$G.deviance), mu_fv=as.numeric(fit$mu.fv)), auto_unbox=TRUE), '\\n')\n"
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(["Rscript", str(r_path), str(csv_path)], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "formula,min_corr,max_rel_dev",
    [("y ~ pb(x)", 0.995, 0.02), ("y ~ pb(x, df=5)", 0.999, 0.01)],
)
def test_pb_live_r_parity(
    tmp_path: Path, formula: str, min_corr: float, max_rel_dev: float
) -> None:
    rng = np.random.default_rng(123)
    n = 120
    x = np.linspace(0.0, 2.0 * np.pi, n)
    y = np.sin(x) + 0.25 * rng.standard_normal(n)

    r_out = _run_r_no_smooth(formula, x, y, tmp_path)
    if r_out is None:
        pytest.skip("Rscript / gamlss not available")

    model = gamlss(formula, family="NO", data={"y": y, "x": x})
    py_fv = np.asarray(model.fitted_values["mu"], dtype=np.float64)
    r_fv = np.asarray(r_out["mu_fv"], dtype=np.float64)
    corr = float(np.corrcoef(py_fv, r_fv)[0, 1])
    rel_dev = abs(float(model.g_dev) - float(r_out["deviance"])) / max(abs(float(r_out["deviance"])), 1.0)

    assert model.converged is True
    assert corr > min_corr
    assert rel_dev < max_rel_dev


def test_cs_live_r_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n = 120
    x = np.linspace(0.0, 2.0 * np.pi, n)
    y = np.sin(x) + 0.25 * rng.standard_normal(n)

    r_out = _run_r_no_smooth("y ~ cs(x, df=3)", x, y, tmp_path)
    if r_out is None:
        pytest.skip("Rscript / gamlss not available")

    r_fv = np.asarray(r_out["mu_fv"], dtype=np.float64)
    r_dev = float(r_out["deviance"])

    # Direct Reinsch natural cubic spline matches R gamlss::cs() tightly
    cs_res = fit_cubic_spline(x, y, df=3)
    sig_direct = float(np.sqrt(np.mean(np.square(y - cs_res.fitted_values))))
    dev_direct = float(n * (np.log(2.0 * np.pi * sig_direct * sig_direct) + 1.0))
    assert float(np.corrcoef(cs_res.fitted_values, r_fv)[0, 1]) > 0.9999
    assert float(np.max(np.abs(cs_res.fitted_values - r_fv))) < 1e-3
    assert abs(dev_direct - r_dev) < 0.1

    # Full gamlss() fit aligns mu fitted values and noise scale sigma
    model = gamlss("y ~ cs(x, df=3)", family="NO", data={"y": y, "x": x})
    py_fv = np.asarray(model.fitted_values["mu"], dtype=np.float64)
    assert float(np.corrcoef(py_fv, r_fv)[0, 1]) > 0.999
    sig_r = float(np.sqrt(np.mean(np.square(y - r_fv))))
    sig_py = float(np.mean(np.asarray(model.fitted_values["sigma"], dtype=np.float64)))
    assert abs(sig_py - sig_r) < 0.01


def test_benchmark_hardening_helpers() -> None:
    import comprehensive_r_consistency_test as crc
    import gpu_crossover_sweep as gcs
    import wp14_r_vs_omnilss_benchmark as wp14

    # 1. Fail closed on NaN mismatch
    err_nan = crc._errors(np.array([1.0, np.nan, 3.0]), np.array([1.0, 2.0, 3.0]), abs_tol=1e-2, rel_tol=1e-2)
    assert err_nan["nonfinite_mismatch"] == 1
    assert crc._within_tolerance(err_nan, 1e-2, 1e-2) is False

    # 2. Strict check rejects large dev_diff even if rel_err == 0
    assert crc._within_tolerance({"max_absolute_error": 100.0, "max_relative_error": 0.0}, 1e-3, 1e-3) is False
    err_big = crc._errors(np.array([1000.0]), np.array([1050.0]), abs_tol=1e-3, rel_tol=1e-3)
    assert crc._within_tolerance(err_big, 1e-3, 1e-3) is False

    # 3. GPU crossover excludes non-converged or mismatched-deviance RS_JAX rows
    analysis = gcs.infer_thresholds(
        [
            {
                "family": "NO",
                "n": 1000,
                "p": 2,
                "status": "ok",
                "rs_p50_ms": 10.0,
                "rs_jax_p50_ms": 2.0,
                "rs_jax_converged": False,
                "abs_deviance_diff": 0.0,
            },
            {
                "family": "NO",
                "n": 5000,
                "p": 2,
                "status": "ok",
                "rs_p50_ms": 20.0,
                "rs_jax_p50_ms": 3.0,
                "rs_jax_converged": True,
                "abs_deviance_diff": 1.5,
            },
            {
                "family": "NO",
                "n": 10000,
                "p": 2,
                "status": "ok",
                "rs_p50_ms": 30.0,
                "rs_jax_p50_ms": 4.0,
                "rs_jax_converged": True,
                "abs_deviance_diff": 1e-5,
            },
        ]
    )
    assert analysis["recommended_gpu_crossover_n"]["NO"] == 10000.0

    # 4. Hardware tier classification
    assert wp14._classify_hardware_tier("cpu", ["CpuDevice(id=0)"]) == "cpu"
    assert wp14._classify_hardware_tier("gpu", ["CudaDevice(id=0, NVIDIA GeForce RTX 3060)"]) == "consumer_gpu_fp64_1_64"
    assert wp14._classify_hardware_tier("gpu", ["CudaDevice(id=0, NVIDIA A100-SXM4-80GB)"]) == "datacenter_gpu_fp64_1_2"
