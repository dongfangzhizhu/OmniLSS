# OmniLSS

[中文版本](README_cn.md)

**Differentiable Distributional Regression in JAX** — a Python implementation of GAMLSS (Generalized Additive Models for Location, Scale and Shape) built from scratch on JAX / NumPy / SciPy, with live-R parity verification, automatic differentiation, `vmap` batch fitting, neural network integration, and scikit-learn compatibility.

## Highlights

- **146 Registered Distribution Families (22 Production-Safe Admitted)**: `NO`, `GA`, `PO`, `BI`, `WEI`, `NBI`, `LOGNO`, `BE`, `BEINF`, `ZAGA`, `BCT`, `BCPE`, `TF`, and more — backed by live R `gamlss` derivative, `d/p/q/r`, deviance, and `newdata` parity gates.
- **Fast PEP 562 Lazy Startup**: `import omnilss` completes in ~`0.06s` without preloading `jax`, `scipy.stats`, `pandas`, `matplotlib`, or `scikit-learn`, and enforces `jax_enable_x64=True` by default.
- **Unified Formula DSL & Scikit-Learn API**:
  - Multi-parameter formulas (`nu_formula`, `tau_formula`, dictionary `formula={"mu": ..., "sigma": ...}`), `pandas.DataFrame` training & prediction, fixed `offset(...)`, weighted smoothers (`pb`, `ps`, `cs`), and ridge random effects `re(group)`.
  - `OmniLSSRegressor` (`GAMLSSRegressor` alias) supporting `sklearn.base.clone`, `Pipeline`, `GridSearchCV`, `cross_val_score`, `sample_weight`, `predict_params`, `predict_quantiles`, `summary`, and pickle-free JSON persistence.
- **Diagnostic Toolkit & Interactive Visualization**: 4-in-1 `plot()` diagnostic panel, vectorized randomized quantile residuals (`Mixed` / `BI(bd>1)` / `seed`), multi-panel continuous & categorical `worm_plot` with van Buuren–Fredriks cubic diagnostics, `plot_centiles` / `plot_centiles_interactive`, `LR_test`, and `compare_models` / `gaic_weights`.
- **JAX-First Extensibility (~15 Lines)**: Subclass `JAXDistribution` (or `make_custom_family`) with only a scalar `log_prob(y, ...)` to get automatic JAX AD derivatives across `RS`, `CG`, `MIXED`, `RS_JAX`, `JOINT`, `LBFGS`, and batched `jax.vmap`; extend penalized smoothers cleanly with `register_smoother`.

## Installation

```bash
pip install omnilss

# Optional extras
pip install "omnilss[plot,sklearn,deep,server]"
```

From source using [`uv`](https://docs.astral.sh/uv/):

```bash
uv pip install -e "./omnilss[all]"
```

## Quick Start

```python
import numpy as np
from omnilss import gamlss, NO, summary, compare_models

rng = np.random.default_rng(42)
n = 300
x = rng.normal(size=n)
y = 2.0 + 3.0 * x + np.exp(-0.4 + 0.3 * x) * rng.standard_normal(n)
data = {"y": y, "x": x}

m0 = gamlss("y ~ x", family=NO(), data=data)
m1 = gamlss("y ~ pb(x)", sigma_formula="~ x", family=NO(), data=data)

print(summary(m1))
print(compare_models(m0, m1, names=["Linear", "Smooth+Hetero"]))

# Diagnostics & centiles
fig = m1.plot(xvar="x", show=False)
fig_wp = m1.worm_plot(xvar="x", show=False)
fig_cent = m1.plot_centiles("x", show=False)

# Predict parameters and quantiles on newdata
newdata = {"x": np.array([0.0, 1.0, 2.0])}
params = m1.predict_params(newdata)
q = m1.predict_quantiles(newdata, quantiles=[0.05, 0.5, 0.95])
```

## Custom JAX-First Distribution (~15 Lines)

```python
import jax.numpy as jnp
from omnilss import JAXDistribution, gamlss

class SmoothLaplace(JAXDistribution):
    name = "SmoothLaplace"
    parameters = ("mu", "sigma")
    links = {"mu": "identity", "sigma": "log"}
    hessian_mode = "scoring"

    @staticmethod
    def log_prob(y, mu, sigma):
        s = jnp.maximum(sigma, 1e-8)
        return -jnp.log(2.0 * s) - jnp.sqrt((y - mu) ** 2 + 1e-4) / s

model = gamlss("y ~ x", sigma_formula="~ x", family=SmoothLaplace(), data=data)
```

## scikit-learn Integration

```python
from omnilss import OmniLSSRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", OmniLSSRegressor(family="NO", sigma_formula="~ x0")),
])
pipe.fit(X_train, y_train)
quantiles = pipe.named_steps["model"].predict_quantiles(X_test, quantiles=[0.05, 0.5, 0.95])
```

## Benchmark Summary vs Live R `gamlss` (CPU float64)

Measured with `python benchmarks/wp14_r_vs_omnilss_benchmark.py --out-dir docs/benchmarks` against live R 4.6.0 (`gamlss` 5.5.0) on Intel CPU (20 logical cores, JAX 0.6.2 CPU backend, zero GPU extrapolation):

- **Single-model deviance parity (`RS` vs R, `n=1k..20k`)**: `NO`, `GA`, `PO`, `WEI` achieve `|dDev| <= 4.73e-05` (`TF <= 2.16e-04`).
- **Single-model CPU throughput (`n=20,000`, `y ~ x1 + x2`)**:
  - `NO`: R `0.0900s` vs OmniLSS `RS` `0.0394s` (**2.28x**) vs `RS_JAX` warm `0.0141s` (**6.37x**).
  - `WEI`: R `0.4400s` vs OmniLSS `RS` `0.2176s` (**2.02x**) vs `RS_JAX` warm `0.0245s` (**17.93x**).
- **Batched `jax.vmap` panel fitting (`K=1,000` independent models, `panel_n=100`)**:
  - `NO`: `1,960.9 models/s` (`0.5100s` warm vs R `for`-loop `2.5200s`, **4.9x**, `mean |dDev| = 2.46e-05`).
  - `GA`: `1,837.8 models/s` (`0.5441s` warm vs R `for`-loop `3.6300s`, **6.7x**, `mean |dDev| = 2.47e-05`).

See [the full WP-1.4 benchmark report](../docs/benchmarks/wp14-r-vs-omnilss-benchmark.md) and [User API Reference](../docs/api/user-api.md).

## License

GNU General Public License v3 or later (`GPL-3.0-or-later`).
