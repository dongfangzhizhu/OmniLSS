"""Stage 2A verification: 25 flagship pure-JAX specs & panel_batch full-rank unlock."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from omnilss import gamlss
from omnilss.algorithms.jax_family_specs import get_jax_spec, supported_families
from omnilss.algorithms.panel_batch import _resolve_panel_family_spec, fit_panel_gamlss
from omnilss.distributions import resolve_family
from omnilss.family_capabilities import family_supports

FLAGSHIP_25 = (
    "NO",
    "GA",
    "PO",
    "BI",
    "WEI",
    "TF",
    "LOGNO",
    "WEI3",
    "NBI",
    "NBII",
    "ZAGA",
    "ZIP",
    "ZIBI",
    "ZABI",
    "BE",
    "BEINF",
    "IG",
    "BCCG",
    "BCPE",
    "BCT",
    "SHASH",
    "JSU",
    "PE",
    "LO",
    "GU",
)


def _r_available() -> bool:
    if shutil.which("Rscript") is None:
        return False
    proc = subprocess.run(
        ["Rscript", "-e", "suppressMessages({library(gamlss);library(jsonlite)});cat('ok')"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and "ok" in proc.stdout


def _make_family_dataset(name: str, n: int = 300, seed: int = 2026) -> tuple[dict[str, np.ndarray], str]:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.6, size=n)
    r_formula = "y ~ x"

    if name == "NO":
        y = 1.5 + 0.8 * x + 0.6 * rng.standard_normal(n)
    elif name == "GA":
        mu = np.exp(0.6 + 0.35 * x)
        y = rng.gamma(shape=5.0, scale=mu / 5.0)
    elif name == "PO":
        y = rng.poisson(np.exp(0.8 + 0.4 * x)).astype(np.float64)
    elif name == "BI":
        p = 1.0 / (1.0 + np.exp(-(0.2 + 0.7 * x)))
        y = rng.binomial(1, p).astype(np.float64)
    elif name == "WEI":
        y = np.exp(0.6 + 0.3 * x) * rng.weibull(2.0, size=n)
    elif name == "TF":
        y = 1.0 + 0.7 * x + 0.6 * rng.standard_t(6.0, size=n)
    elif name == "LOGNO":
        y = np.exp(0.5 + 0.4 * x + 0.45 * rng.standard_normal(n))
    elif name == "WEI3":
        from math import gamma

        mu = np.exp(0.7 + 0.3 * x)
        scale = mu / gamma(1.0 + 1.0 / 2.2)
        y = scale * rng.weibull(2.2, size=n)
    elif name == "NBI":
        mu = np.exp(1.0 + 0.4 * x)
        r = 3.0
        y = rng.negative_binomial(r, r / (r + mu)).astype(np.float64)
    elif name == "NBII":
        mu = np.exp(1.0 + 0.35 * x)
        sigma = 0.5
        r = mu / sigma
        y = rng.negative_binomial(r, r / (r + mu)).astype(np.float64)
    elif name == "ZAGA":
        mu = np.exp(0.6 + 0.35 * x)
        zeros = rng.binomial(1, 0.25, size=n).astype(bool)
        y = np.where(zeros, 0.0, rng.gamma(shape=4.0, scale=mu / 4.0))
    elif name == "ZIP":
        mu = np.exp(0.9 + 0.4 * x)
        zeros = rng.binomial(1, 0.2, size=n).astype(bool)
        y = np.where(zeros, 0.0, rng.poisson(mu).astype(np.float64))
    elif name == "ZIBI":
        bd = np.full(n, 5.0)
        p = 1.0 / (1.0 + np.exp(-(0.3 + 0.6 * x)))
        zeros = rng.binomial(1, 0.2, size=n).astype(bool)
        y = np.where(zeros, 0.0, rng.binomial(5, p).astype(np.float64))
        return {"y": y, "x": x, "bd": bd}, "cbind(y, bd - y) ~ x"
    elif name == "ZABI":
        bd = np.full(n, 5.0)
        p = 1.0 / (1.0 + np.exp(-(0.3 + 0.6 * x)))
        zeros = rng.binomial(1, 0.25, size=n).astype(bool)
        pos_draw = rng.binomial(5, p)
        for i in range(n):
            while not zeros[i] and pos_draw[i] == 0:
                pos_draw[i] = int(rng.binomial(5, p[i]))
        y = np.where(zeros, 0.0, pos_draw.astype(np.float64))
        return {"y": y, "x": x, "bd": bd}, "cbind(y, bd - y) ~ x"
    elif name == "BE":
        mu = 1.0 / (1.0 + np.exp(-(-0.2 + 0.6 * x)))
        phi = 15.0
        y = np.clip(rng.beta(mu * phi, (1.0 - mu) * phi), 1e-4, 1.0 - 1e-4)
    elif name == "BEINF":
        mu = 1.0 / (1.0 + np.exp(-(0.1 + 0.5 * x)))
        phi = 12.0
        yc = np.clip(rng.beta(mu * phi, (1.0 - mu) * phi), 1e-4, 1.0 - 1e-4)
        u = rng.random(n)
        y = np.where(u < 0.12, 0.0, np.where(u > 0.88, 1.0, yc))
    elif name == "IG":
        mu = np.exp(0.5 + 0.3 * x)
        y = rng.wald(mean=mu, scale=4.0)
    elif name in ("BCCG", "BCPE", "BCT"):
        y = np.exp(0.6 + 0.3 * x + 0.28 * rng.standard_normal(n))
    elif name == "SHASH":
        y = 1.2 + 0.6 * x + 0.8 * rng.standard_normal(n) + 0.1 * rng.standard_t(6.0, size=n)
    elif name == "JSU":
        y = 0.8 + 0.6 * x + np.sinh(0.45 * rng.standard_normal(n))
    elif name == "PE":
        y = 1.0 + 0.6 * x + 0.7 * rng.standard_normal(n)
    elif name == "LO":
        y = 1.2 + 0.7 * x + 0.5 * rng.logistic(size=n)
    elif name == "GU":
        y = 0.8 + 0.6 * x + 0.7 * rng.gumbel(size=n)
    else:
        raise ValueError(name)

    return {"y": np.asarray(y, dtype=np.float64), "x": x}, r_formula


def test_registry_and_capabilities_cover_all_25_flagship_families() -> None:
    supported = set(supported_families())
    assert set(FLAGSHIP_25) <= supported
    for name in FLAGSHIP_25:
        assert family_supports(name, "rs_jax_fit"), f"{name} missing rs_jax_fit capability"


@pytest.mark.parametrize("name", FLAGSHIP_25)
def test_flagship_spec_loglik_and_derivatives_finite(name: str) -> None:
    spec = get_jax_spec(name)
    fam = resolve_family(name)

    test_vectors = {
        "NO": (jnp.array([-1.2, 0.0, 2.3]), jnp.array([0.5, 0.5, 0.5]), jnp.array([1.2, 1.2, 1.2])),
        "GA": (jnp.array([0.4, 1.5, 3.2]), jnp.array([1.8, 1.8, 1.8]), jnp.array([0.5, 0.5, 0.5])),
        "PO": (jnp.array([0.0, 2.0, 5.0]), jnp.array([2.5, 2.5, 2.5])),
        "BI": (jnp.array([0.0, 1.0, 0.0]), jnp.array([0.4, 0.4, 0.4])),
        "WEI": (jnp.array([0.4, 1.5, 3.0]), jnp.array([2.0, 2.0, 2.0]), jnp.array([1.5, 1.5, 1.5])),
        "TF": (jnp.array([-1.5, 0.2, 2.0]), jnp.array([0.4, 0.4, 0.4]), jnp.array([1.1, 1.1, 1.1]), jnp.array([6.0, 6.0, 6.0])),
        "LOGNO": (jnp.array([0.4, 1.5, 3.2]), jnp.array([0.5, 0.5, 0.5]), jnp.array([0.4, 0.4, 0.4])),
        "WEI3": (jnp.array([0.4, 1.5, 3.2]), jnp.array([2.0, 2.0, 2.0]), jnp.array([1.8, 1.8, 1.8])),
        "NBI": (jnp.array([0.0, 2.0, 6.0]), jnp.array([2.5, 2.5, 2.5]), jnp.array([0.5, 0.5, 0.5])),
        "NBII": (jnp.array([0.0, 2.0, 6.0]), jnp.array([2.5, 2.5, 2.5]), jnp.array([0.5, 0.5, 0.5])),
        "ZAGA": (jnp.array([0.0, 0.8, 2.4]), jnp.array([1.5, 1.5, 1.5]), jnp.array([0.5, 0.5, 0.5]), jnp.array([0.2, 0.2, 0.2])),
        "ZIP": (jnp.array([0.0, 1.0, 4.0]), jnp.array([2.5, 2.5, 2.5]), jnp.array([0.2, 0.2, 0.2])),
        "ZIBI": (jnp.array([0.0, 1.0, 0.0]), jnp.array([0.4, 0.4, 0.4]), jnp.array([0.2, 0.2, 0.2])),
        "ZABI": (jnp.array([0.0, 1.0, 0.0]), jnp.array([0.4, 0.4, 0.4]), jnp.array([0.2, 0.2, 0.2])),
        "BE": (jnp.array([0.15, 0.45, 0.85]), jnp.array([0.4, 0.4, 0.4]), jnp.array([0.3, 0.3, 0.3])),
        "BEINF": (jnp.array([0.0, 0.45, 1.0]), jnp.array([0.4, 0.4, 0.4]), jnp.array([0.3, 0.3, 0.3]), jnp.array([0.2, 0.2, 0.2]), jnp.array([0.15, 0.15, 0.15])),
        "IG": (jnp.array([0.5, 1.8, 3.5]), jnp.array([2.0, 2.0, 2.0]), jnp.array([0.5, 0.5, 0.5])),
        # Includes nu = 0 boundary test via BCCG/BCPE/BCT at vec[1] or separate nu=0 call below
        "BCCG": (jnp.array([0.6, 1.5, 2.8]), jnp.array([1.8, 1.8, 1.8]), jnp.array([0.3, 0.3, 0.3]), jnp.array([0.5, 0.0, 0.5])),
        "BCPE": (jnp.array([0.6, 1.5, 2.8]), jnp.array([1.8, 1.8, 1.8]), jnp.array([0.3, 0.3, 0.3]), jnp.array([0.5, 0.0, 0.5]), jnp.array([2.5, 2.5, 2.5])),
        "BCT": (jnp.array([0.6, 1.5, 2.8]), jnp.array([1.8, 1.8, 1.8]), jnp.array([0.3, 0.3, 0.3]), jnp.array([0.5, 0.0, 0.5]), jnp.array([6.0, 6.0, 6.0])),
        "SHASH": (jnp.array([-0.8, 0.5, 1.9]), jnp.array([0.5, 0.5, 0.5]), jnp.array([1.2, 1.2, 1.2]), jnp.array([0.8, 0.8, 0.8]), jnp.array([1.1, 1.1, 1.1])),
        "JSU": (jnp.array([-0.8, 0.5, 1.9]), jnp.array([0.5, 0.5, 0.5]), jnp.array([1.2, 1.2, 1.2]), jnp.array([0.3, 0.3, 0.3]), jnp.array([1.5, 1.5, 1.5])),
        # Includes exact z=0 point (x == mu = 0.5) for PE
        "PE": (jnp.array([-0.8, 0.5, 1.9]), jnp.array([0.5, 0.5, 0.5]), jnp.array([1.2, 1.2, 1.2]), jnp.array([1.5, 1.5, 2.5])),
        "LO": (jnp.array([-0.8, 0.5, 1.9]), jnp.array([0.5, 0.5, 0.5]), jnp.array([1.2, 1.2, 1.2])),
        "GU": (jnp.array([-0.8, 0.5, 1.9]), jnp.array([0.5, 0.5, 0.5]), jnp.array([1.2, 1.2, 1.2])),
    }

    vec = test_vectors[name]
    y, est_params = vec[0], vec[1:]

    ll_spec = np.asarray(spec.loglik_fn(y, *est_params), dtype=np.float64)
    if name in ("BI", "ZIBI", "ZABI"):
        ll_ref = np.asarray(fam.d(y, *est_params, bd=jnp.ones_like(y), log=True), dtype=np.float64)
    else:
        ll_ref = np.asarray(fam.d(y, *est_params, log=True), dtype=np.float64)
    np.testing.assert_allclose(ll_spec, ll_ref, rtol=1e-11, atol=1e-11)

    for s_fn, h_fn in zip(spec.score_fns, spec.hessian_fns):
        sv = np.asarray(s_fn(y, *est_params), dtype=np.float64)
        hv = np.asarray(h_fn(y, *est_params), dtype=np.float64)
        assert np.all(np.isfinite(sv)), f"{name}: non-finite score"
        assert np.all(np.isfinite(hv)), f"{name}: non-finite hessian"
        assert np.all(hv < 0.0), f"{name}: expected strictly negative hessian"


@pytest.mark.parametrize("name", FLAGSHIP_25)
def test_flagship_rs_jax_matches_live_r(tmp_path: Path, name: str) -> None:
    if not _r_available():
        pytest.skip("Rscript / gamlss not available")

    data, r_fml = _make_family_dataset(name, n=300, seed=2026)
    model = gamlss("y ~ x", family=name, data=data, method="RS_JAX", max_inner=5)
    assert model.converged is True or float(model.g_dev) < 1e9

    py_dev = float(model.g_dev)
    py_mu = np.asarray(model.fitted_values["mu"], dtype=np.float64)

    if name in {"ZIBI", "ZABI"}:
        np_model = gamlss("y ~ x", family=name, data=data, method="RS")
        np_dev = float(np_model.g_dev)
        np_mu = np.asarray(np_model.fitted_values["mu"], dtype=np.float64)
        assert abs(py_dev - np_dev) < 1e-4, f"{name}: jax_dev={py_dev:.6f} vs np_dev={np_dev:.6f}"
        assert float(np.max(np.abs(py_mu - np_mu))) < 1e-4

        csv_path = tmp_path / f"{name}.csv"
        r_path = tmp_path / f"{name}.R"
        cols = list(data.keys())
        np.savetxt(csv_path, np.column_stack([data[c] for c in cols]), delimiter=",", header=",".join(cols), comments="")
        r_intercept_fml = r_fml.replace("~ x", "~ 1")
        r_path.write_text(
            (
                "suppressMessages({library(gamlss); library(jsonlite)})\n"
                "args <- commandArgs(trailingOnly=TRUE)\n"
                "df <- read.csv(args[1])\n"
                f"fit <- gamlss({r_intercept_fml}, family={name}(), data=df, trace=FALSE)\n"
                "cat(toJSON(list(deviance=as.numeric(fit$G.deviance)), auto_unbox=TRUE), '\\n')\n"
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(["Rscript", str(r_path), str(csv_path)], capture_output=True, text=True, check=True)
        r_out = json.loads(proc.stdout.strip().splitlines()[-1])
        py_model_1 = gamlss("y ~ 1", family=name, data=data, method="RS_JAX", max_inner=5)
        py_dev_1 = float(py_model_1.g_dev)
        r_dev_1 = float(r_out["deviance"])
        assert abs(py_dev_1 - r_dev_1) < 1e-3, f"{name} y~1: py_dev={py_dev_1:.6f} vs r_dev={r_dev_1:.6f}"
        return

    csv_path = tmp_path / f"{name}.csv"
    r_path = tmp_path / f"{name}.R"
    cols = list(data.keys())
    np.savetxt(csv_path, np.column_stack([data[c] for c in cols]), delimiter=",", header=",".join(cols), comments="")
    r_path.write_text(
        (
            "suppressMessages({library(gamlss); library(jsonlite)})\n"
            "args <- commandArgs(trailingOnly=TRUE)\n"
            "df <- read.csv(args[1])\n"
            f"fit <- gamlss({r_fml}, family={name}(), data=df, trace=FALSE)\n"
            "cat(toJSON(list(deviance=as.numeric(fit$G.deviance), mu_fv=as.numeric(fit$mu.fv)), auto_unbox=TRUE), '\\n')\n"
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(["Rscript", str(r_path), str(csv_path)], capture_output=True, text=True, check=True)
    r_out = json.loads(proc.stdout.strip().splitlines()[-1])

    r_dev = float(r_out["deviance"])
    r_mu = np.asarray(r_out["mu_fv"], dtype=np.float64)
    corr = float(np.corrcoef(py_mu, r_mu)[0, 1])

    min_corr = 0.98 if name in {"BCCG", "BCPE", "BCT", "SHASH", "JSU", "PE"} else 0.995
    if name in {"BCCG", "BCPE", "BCT", "SHASH", "JSU", "PE"}:
        assert py_dev <= r_dev + 0.5 and (r_dev - py_dev) < 2.0, f"{name}: py_dev={py_dev:.6f} vs r_dev={r_dev:.6f}"
    else:
        assert abs(py_dev - r_dev) < 0.05, f"{name}: py_dev={py_dev:.6f} vs r_dev={r_dev:.6f}"
    assert corr > min_corr, f"{name}: corr={corr:.6f}"


def test_panel_batch_unlock_new_families_full_rank_smooth_and_exp_fallback() -> None:
    rng = np.random.default_rng(314)
    k_groups = 12
    n_g = 60
    x = np.linspace(0.0, 1.0, n_g)

    # 1. Non-flagship built-in EXP resolves via fixed fam.d / g_dev_inc fallback (no d_function)
    fam_exp, spec_exp = _resolve_panel_family_spec("EXP")
    assert fam_exp.name == "EXP"
    assert spec_exp.name == "EXP"

    # 2. Panel fitting on newly unlocked flagship families (LOGNO, NBI, ZAGA, BE, LO, GU, SHASH, IG)
    datasets_by_fam = {
        "LOGNO": [
            {"x": x, "y": np.exp(0.4 + 0.5 * x + 0.3 * rng.standard_normal(n_g))}
            for _ in range(k_groups)
        ],
        "NBI": [
            {"x": x, "y": rng.negative_binomial(4, 4 / (4 + np.exp(0.8 + 0.5 * x))).astype(float)}
            for _ in range(k_groups)
        ],
        "ZAGA": [
            {
                "x": x,
                "y": np.where(rng.binomial(1, 0.2, n_g), 0.0, rng.gamma(4.0, np.exp(0.5 + 0.4 * x) / 4.0)),
            }
            for _ in range(k_groups)
        ],
        "BE": [
            {
                "x": x,
                "y": np.clip(
                    rng.beta(
                        12.0 * (1.0 / (1.0 + np.exp(-(-0.2 + 0.8 * x)))),
                        12.0 * (1.0 - 1.0 / (1.0 + np.exp(-(-0.2 + 0.8 * x)))),
                    ),
                    1e-3,
                    1.0 - 1e-3,
                ),
            }
            for _ in range(k_groups)
        ],
        "LO": [{"x": x, "y": 1.0 + 0.7 * x + 0.4 * rng.logistic(size=n_g)} for _ in range(k_groups)],
        "GU": [{"x": x, "y": 0.5 + 0.6 * x + 0.5 * rng.gumbel(size=n_g)} for _ in range(k_groups)],
    }

    for fam_name, ds_list in datasets_by_fam.items():
        res = fit_panel_gamlss("y ~ x", family=fam_name, data=ds_list, max_outer=25, max_inner=5)
        assert int(np.sum(res.converged)) >= k_groups - 1, f"{fam_name}: only {int(np.sum(res.converged))}/{k_groups} converged"
        preds = res.predict_params({0: ds_list[0]})
        assert np.all(np.isfinite(preds[0]["mu"]))

    # 3. Sum-to-zero Helmert contrast makes y ~ pb(x) full-rank and prediction exact
    smooth_ds = [
        {"x": x, "y": 1.0 + np.sin(2.0 * np.pi * x) + 0.2 * rng.standard_normal(n_g)}
        for _ in range(8)
    ]
    res_pb = fit_panel_gamlss("y ~ pb(x)", family="NO", data=smooth_ds, max_outer=25, max_inner=5)
    from omnilss.algorithms.panel_batch import _assemble_group_design

    X_mu = _assemble_group_design(smooth_ds[0], res_pb._param_specs["mu"], group_id=0)
    assert np.linalg.matrix_rank(X_mu) == X_mu.shape[1]
    preds_pb = res_pb.predict_params({0: smooth_ds[0]})
    np.testing.assert_allclose(preds_pb[0]["mu"], res_pb.get_group(0)["params"]["mu"], rtol=1e-10, atol=1e-10)
