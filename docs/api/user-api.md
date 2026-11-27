# OmniLSS User API Reference

[中文版本](user-api_cn.md)

This reference summarizes the primary user-facing entry points stabilized across
Phase 0 and Phase 1 (`WP-0.1` through `WP-1.4`). All top-level symbols in
`omnilss` are lazily loaded via PEP 562 (`import omnilss` keeps cold startup at
~0.06s without preloading `jax`, `scipy.stats`, `pandas`, `matplotlib`, or
`scikit-learn`).

## 1. Formula DSL & Core Fitting (`gamlss`)

```python
from omnilss import gamlss, NO, GA, PO, BI, BEINF, ZAGA

# Keyword parameter formulas
model = gamlss(
    "y ~ pb(x) + re(group) + offset(log_exp)",
    sigma_formula="~ x",
    nu_formula="~ 1",
    tau_formula="~ 1",
    family=NO(),
    data=df,  # dict of arrays or pandas.DataFrame
)

# Multi-parameter formula dictionary
model = gamlss(
    {"mu": "y ~ ps(x, df=5)", "sigma": "~ x"},
    family="GA",
    data=df,
    method="RS",  # "RS" (default), "CG", "MIXED", "RS_JAX", "LBFGS", "JOINT"
)
```

### Supported Formula Terms

- **Smoothers (7-capability admitted)**:
  - `pb(x)` / `s(x)`: Penalized B-splines (automatic `GCV`/`REML`/`ML` or `df=...` / `lambda=...`).
  - `ps(x, df=...)`: Eilers–Marx P-splines with weighted IRLS `df_target`.
  - `cs(x, df=...)`: Cubic smoothing splines with saved-state `newdata` evaluation.
  - `re(group)` / `s(group, bs='re')`: Ridge-penalized random intercepts (fail-closed on unseen groups during `newdata` prediction).
- **Fixed Offsets**: `offset(expr)` in any parameter formula (propagated through fitting and `predict(..., type="link")`).
- **Custom Smoothers**: registered via `register_smoother(...)`.

## 2. Scikit-Learn Wrapper (`OmniLSSRegressor`)

```python
from omnilss import OmniLSSRegressor  # alias: GAMLSSRegressor
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipe = Pipeline([
    ("scale", StandardScaler()),
    ("model", OmniLSSRegressor(family="NO", method="RS", sigma_formula="~ x0")),
])
pipe.fit(X_train, y_train)
mean_pred = pipe.predict(X_test)
dist_params = pipe.named_steps["model"].predict_params(X_test)
quantiles = pipe.named_steps["model"].predict_quantiles(X_test, quantiles=[0.05, 0.5, 0.95])
```

Supports `sklearn.base.clone`, `GridSearchCV`, `cross_val_score`, `sample_weight`, `pandas.DataFrame` feature-name preservation, `summary()`, and pickle-free `save()` / `load()`.

## 3. Prediction, Inference & Serialization

```python
from omnilss import (
    summary, coef, fitted, residuals, vcov, logLik, AIC, GAIC,
    predict, predict_params, predict_response, predict_quantiles,
    save_model_json, load_model_json,
)

print(summary(model))         # Aligned multi-parameter table with Wald p-values
print(model.coef("mu"))       # Coefficient vector for "mu"
se = np.sqrt(np.diag(vcov(model, robust=True)))  # Huber-White sandwich SEs

params = predict_params(model, newdata)
q_tbl = predict_quantiles(model, newdata, quantiles=[0.05, 0.5, 0.95])
eta_mu = predict(model, newdata=newdata, what="mu", type="link")

save_model_json(model, "model.zip")
restored = load_model_json("model.zip")
```

## 4. Diagnostics, Visualization & Model Comparison

```python
from omnilss import (
    plot, plot_diagnostics,
    worm_plot, worm_plot_interactive, wp_data,
    centiles, plot_centiles, plot_centiles_interactive,
    quantile_residuals, get_rqres,
    LR_test, compare_models, gaic_weights,
)

fig_diag = model.plot(xvar="x", randomized=True, seed=0)       # 4-in-1 panel
fig_wp = model.worm_plot(xvar="group", cubic=True)            # Multi-panel + cubic fit
wp_stats = wp_data(model, xvar="group")                       # van Buuren & Fredriks stats
fig_cent = model.plot_centiles("x", cent=[5, 50, 95])         # Centile curves

lr = LR_test(null_model, alt_model)
print(lr)
cmp = compare_models(null_model, alt_model, names=["Null", "Alt"], sort_by="aic")
print(cmp.to_dataframe())
```

## 5. Custom JAX-First Extensions

```python
import jax.numpy as jnp
from omnilss import JAXDistribution, register_family, make_custom_family, register_smoother

class MyLaplace(JAXDistribution):
    name = "MyLaplace"
    parameters = ("mu", "sigma")
    links = {"mu": "identity", "sigma": "log"}
    hessian_mode = "scoring"

    @staticmethod
    def log_prob(y, mu, sigma):
        s = jnp.maximum(sigma, 1e-8)
        return -jnp.log(2.0 * s) - jnp.sqrt((y - mu) ** 2 + 1e-4) / s

fam = MyLaplace()  # Works across RS, CG, MIXED, RS_JAX, JOINT, batch_jax_rs_fit
```

See [Custom Extensions Guide](../tutorials/tutorial-custom-extensions.md) for 3–4
parameter families, analytic overrides, and custom penalized smoothers.
