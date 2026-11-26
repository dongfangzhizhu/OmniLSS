"""WP-1.1 end-to-end tests for the unified Formula DSL, DataFrame prediction,
smoother EDF / re() admission, OmniLSSRegressor, and formatted summary output.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import omnilss  # noqa: E402
from omnilss.prediction import PredictionSchemaError  # noqa: E402


def _run_r_reference(script: str) -> dict[str, Any]:
    rscript = shutil.which("Rscript")
    if rscript is None:
        pytest.skip("Rscript not installed; live R check skipped")
    proc = subprocess.run(
        [rscript, "-e", script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        pytest.skip(f"Rscript unavailable: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def test_gamlss_multiparameter_formulas_and_dataframe_input() -> None:
    rng = np.random.default_rng(1101)
    n = 160
    x1 = rng.uniform(-1.0, 1.0, n)
    x2 = rng.uniform(-1.0, 1.0, n)
    mu = 1.5 + 0.8 * x1
    sigma = np.exp(-0.4 + 0.25 * x2)
    y = mu + sigma * rng.standard_t(df=5.0, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})

    m_kw = omnilss.gamlss(
        formula="y ~ x1",
        sigma_formula="~ x2",
        nu_formula="~ 1",
        family="TF",
        data=df,
    )
    m_dict = omnilss.gamlss(
        formula={"mu": "y ~ x1", "sigma": "~ x2", "nu": "~ 1"},
        family="TF",
        data=df,
    )
    assert m_kw.converged is True
    assert m_dict.converged is True
    np.testing.assert_allclose(m_kw.g_dev, m_dict.g_dev, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        np.asarray(m_kw.coef("mu")), np.asarray(m_dict.coef("mu")), atol=1e-10
    )

    with pytest.raises(ValueError, match="Conflicting"):
        omnilss.gamlss(
            formula={"mu": "y ~ x1", "nu": "~ x2"},
            nu_formula="~ 1",
            family="TF",
            data=df,
        )


def test_dataframe_prediction_offset_link_and_zero_leakage_save_load(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(1102)
    n = 120
    x = np.linspace(0.0, 1.0, n)
    off = rng.normal(0.0, 0.4, n)
    grp = np.array([f"g{i % 4}" for i in range(n)])
    grp_eff = np.array([{"g0": -0.5, "g1": -0.1, "g2": 0.2, "g3": 0.4}[g] for g in grp])
    y = np.sin(2.0 * np.pi * x) + 0.5 * x + grp_eff + off + rng.normal(0.0, 0.2, n)
    df_train = pd.DataFrame({"y": y, "x": x, "off": off, "grp": grp})

    model = omnilss.gamlss(
        "y ~ pb(x) + re(grp) + offset(off)",
        family="NO",
        data=df_train,
    )
    assert model.converged is True

    df_new = pd.DataFrame(
        {
            "x": np.array([0.1, 0.5, 0.9]),
            "off": np.array([0.2, -0.3, 0.4]),
            "grp": np.array(["g0", "g2", "g3"]),
        }
    )
    pred_top = np.asarray(omnilss.predict(model, newdata=df_new, what="mu", type="response"))
    pred_method = np.asarray(model.predict(df_new, what="mu", type="response"))
    pred_params = np.asarray(model.predict_params(df_new)["mu"])
    pred_link = np.asarray(omnilss.predict_response(model, df_new, type="link"))
    pred_link_rich = np.asarray(
        omnilss.predict(model, newdata=df_new, what="mu", type="link")
    )

    np.testing.assert_allclose(pred_top, pred_params, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pred_method, pred_params, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pred_link, pred_link_rich, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pred_link, pred_params, rtol=1e-12, atol=1e-12)

    # Save without training data and reload: prediction must still match identically.
    artifact = tmp_path / "wp11_smooth_re.oml"
    model.save(artifact, include_training_data=False)
    reloaded = type(model).load(artifact)
    assert reloaded.call.get("training_data_omitted") is True
    pred_reloaded = np.asarray(reloaded.predict(df_new, what="mu", type="response"))
    np.testing.assert_allclose(pred_reloaded, pred_params, rtol=1e-10, atol=1e-10)

    # Unseen random-effect level must fail closed with PredictionSchemaError.
    df_bad = pd.DataFrame(
        {
            "x": np.array([0.2, 0.6]),
            "off": np.array([0.0, 0.1]),
            "grp": np.array(["g0", "g_unseen"]),
        }
    )
    with pytest.raises(PredictionSchemaError) as excinfo:
        reloaded.predict_params(df_bad)
    assert excinfo.value.code == "unseen_re_levels"


def test_live_r_alignment_ps_cs_edf_and_re_smoother() -> None:
    r_script = r"""
    suppressPackageStartupMessages({
      library(gamlss)
      library(jsonlite)
    })
    set.seed(1103)
    n <- 120
    x <- seq(0, 1, length.out = n)
    grp <- factor(rep(paste0("G", 1:6), length.out = n))
    grp_eff <- c(G1 = -0.6, G2 = -0.3, G3 = -0.1, G4 = 0.1, G5 = 0.3, G6 = 0.6)
    y_smooth <- sin(2 * pi * x) + rnorm(n, 0, 0.25)
    y_re <- 1.0 + 0.7 * x + as.numeric(grp_eff[as.character(grp)]) + rnorm(n, 0, 0.2)

    m_ps <- gamlss(y ~ ps(x, df = 5), family = NO(), data = data.frame(y = y_smooth, x = x),
                   control = gamlss.control(trace = FALSE, n.cyc = 100))
    m_cs <- gamlss(y ~ cs(x, df = 5), family = NO(), data = data.frame(y = y_smooth, x = x),
                   control = gamlss.control(trace = FALSE, n.cyc = 100))
    m_re <- gamlss(y ~ x + random(grp), family = NO(), data = data.frame(y = y_re, x = x, grp = grp),
                   control = gamlss.control(trace = FALSE, n.cyc = 100))

    cat(toJSON(list(
      x = x,
      grp = as.character(grp),
      y_smooth = y_smooth,
      y_re = y_re,
      ps = list(dev = as.numeric(m_ps$G.deviance)[1], df = as.numeric(m_ps$df.fit)[1], fv = as.numeric(fitted(m_ps))),
      cs = list(dev = as.numeric(m_cs$G.deviance)[1], df = as.numeric(m_cs$df.fit)[1], fv = as.numeric(fitted(m_cs))),
      re = list(dev = as.numeric(m_re$G.deviance)[1], df = as.numeric(m_re$df.fit)[1], fv = as.numeric(fitted(m_re)))
    ), auto_unbox = TRUE, digits = 12))
    """
    ref = _run_r_reference(r_script)
    x = np.asarray(ref["x"], dtype=np.float64)
    y_smooth = np.asarray(ref["y_smooth"], dtype=np.float64)
    y_re = np.asarray(ref["y_re"], dtype=np.float64)
    grp = np.asarray(ref["grp"])

    ctrl = omnilss.gamlss_control(n_cyc=100, c_crit=1e-4)
    m_ps = omnilss.gamlss("y ~ ps(x, df=5)", family="NO", data={"y": y_smooth, "x": x}, control=ctrl)
    m_cs = omnilss.gamlss("y ~ cs(x, df=5)", family="NO", data={"y": y_smooth, "x": x}, control=ctrl)
    m_re = omnilss.gamlss("y ~ x + re(grp)", family="NO", data={"y": y_re, "x": x, "grp": grp}, control=ctrl)

    # ps(x, df=5) now locks df_fit to R's 8.0 (intercept + slope + 5 smooth + sigma).
    assert abs(float(m_ps.df_fit) - float(ref["ps"]["df"])) < 0.2
    assert np.corrcoef(np.asarray(m_ps.fitted("mu")), np.asarray(ref["ps"]["fv"]))[0, 1] > 0.995

    # cs(x, df=5) reports spline EDF rather than single-column 3.0.
    assert abs(float(m_cs.df_fit) - float(ref["cs"]["df"])) <= 1.5
    assert np.corrcoef(np.asarray(m_cs.fitted("mu")), np.asarray(ref["cs"]["fv"]))[0, 1] > 0.995

    # re(grp) aligns closely with R's random(grp) fitted curve & df_fit.
    assert m_re.converged is True
    assert np.corrcoef(np.asarray(m_re.fitted("mu")), np.asarray(ref["re"]["fv"]))[0, 1] > 0.995
    assert abs(float(m_re.df_fit) - float(ref["re"]["df"])) <= 1.5
    assert abs(float(m_re.g_dev) - float(ref["re"]["dev"])) <= 3.0


def test_omnillss_regressor_sklearn_pipeline_gridsearch_and_save_load(
    tmp_path: Path,
) -> None:
    sklearn = pytest.importorskip("sklearn")
    assert sklearn is not None
    from sklearn.base import clone
    from sklearn.model_selection import GridSearchCV, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from omnilss import GAMLSSRegressor, OmniLSSRegressor

    assert GAMLSSRegressor is OmniLSSRegressor

    rng = np.random.default_rng(1104)
    n = 150
    X_df = pd.DataFrame(
        {
            "age": rng.uniform(0.0, 10.0, n),
            "bmi": rng.normal(0.0, 1.0, n),
        }
    )
    y = 2.0 + 0.5 * X_df["age"].to_numpy() - 0.3 * X_df["bmi"].to_numpy() + rng.normal(
        0.0, 0.3 + 0.05 * X_df["age"].to_numpy()
    )

    reg = OmniLSSRegressor(family="NO", sigma_formula="~ age")
    cloned = clone(reg)
    assert cloned.get_params() == reg.get_params()

    reg.fit(X_df, y)
    assert reg.feature_names_in_ == ["age", "bmi"]
    preds = reg.predict(X_df[:5])
    dist = reg.predict_dist(X_df[:5])
    quants = reg.predict_quantiles(X_df[:5], quantiles=[0.1, 0.5, 0.9])
    assert preds.shape == (5,)
    assert dist["family"] == "NO"
    assert set(dist["params"]) == {"mu", "sigma"}
    assert np.all(quants[0.1] < quants[0.5])
    assert np.all(quants[0.5] < quants[0.9])
    assert np.isfinite(reg.score(X_df, y))
    assert "OmniLSS Summary" in str(reg.summary())

    # Pipeline + GridSearchCV + cross_val_score on numpy arrays
    X_np = X_df.to_numpy()
    pipe = Pipeline([("scaler", StandardScaler()), ("est", OmniLSSRegressor(family="NO"))])
    pipe.fit(X_np, y)
    assert pipe.predict(X_np[:4]).shape == (4,)

    cv_scores = cross_val_score(OmniLSSRegressor(family="NO"), X_np, y, cv=3)
    assert len(cv_scores) == 3 and np.all(np.isfinite(cv_scores))

    gs = GridSearchCV(
        OmniLSSRegressor(family="NO"),
        param_grid={"fit_intercept": [True, False]},
        cv=2,
    )
    gs.fit(X_np, y)
    assert hasattr(gs, "best_estimator_")
    assert not np.any(np.isnan(gs.cv_results_["mean_test_score"]))

    # Save / Load round-trip
    reg_path = tmp_path / "reg_model.oml"
    reg.save(reg_path)
    loaded_reg = OmniLSSRegressor.load(reg_path)
    np.testing.assert_allclose(loaded_reg.predict(X_df[:6]), reg.predict(X_df[:6]), rtol=1e-10)


def test_summary_formatting_and_model_accessors() -> None:
    rng = np.random.default_rng(1105)
    n = 80
    x = rng.normal(size=n)
    y = 1.0 + 2.0 * x + rng.normal(scale=0.5, size=n)
    model = omnilss.gamlss("y ~ x", family="NO", data={"y": y, "x": x})

    s = omnilss.summary(model)
    rendered = str(s)
    assert "OmniLSS Summary" in rendered
    assert "Parameter 'mu'" in rendered
    assert "(Intercept)" in rendered
    assert "Global Deviance" in rendered
    assert "AIC:" in rendered
    assert "EDF (df_fit):" in rendered
    assert s.to_dict()["family"] == "NO"

    np.testing.assert_allclose(np.asarray(model.coef("mu")), np.asarray(omnilss.coef(model, "mu")))
    np.testing.assert_allclose(np.asarray(model.fitted("mu")), np.asarray(omnilss.fitted(model, "mu")))
    assert np.all(np.isfinite(np.asarray(omnilss.residuals(model))))
    assert abs(float(omnilss.AIC(model)) - float(omnilss.GAIC(model, k=2.0))) < 1e-12


def test_import_omnilss_does_not_preload_sklearn_jax_or_pandas() -> None:
    code = (
        "import sys, omnilss; "
        "loaded = [m for m in ('sklearn', 'jax', 'pandas') if m in sys.modules]; "
        "assert not loaded, f'eager imports detected: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
