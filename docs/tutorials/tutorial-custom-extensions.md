# Custom Distributions & Smoothers Developer Guide

[中文版本](tutorial-custom-extensions_cn.md)

OmniLSS provides a **JAX-first** extension protocol so you can define custom
1–4+ parameter distributions and custom penalized additive smoothers in ~15–20
lines of Python without editing framework internals.

## 1. Define a Custom Distribution in ~15 Lines

Subclass `JAXDistribution` and implement only `log_prob(y, ...)` in pure
`jax.numpy`. OmniLSS automatically derives first and second derivatives via JAX
AD and enables fitting across **`RS`**, **`CG`**, **`MIXED`**, **`RS_JAX`**,
**`LBFGS`**, **`JOINT`**, and **`batch_jax_rs_fit`** (`jax.vmap`).

```python
import jax.numpy as jnp
from omnilss import JAXDistribution, gamlss, register_family

class LaplaceDist(JAXDistribution):
    name = "LaplaceDist"
    parameters = ("mu", "sigma")
    links = {"mu": "identity", "sigma": "log"}
    hessian_mode = "scoring"

    @staticmethod
    def log_prob(y, mu, sigma):
        sigma = jnp.maximum(sigma, 1e-8)
        return -jnp.log(2.0 * sigma) - jnp.sqrt((y - mu) ** 2 + 1e-4) / sigma

lap = LaplaceDist()  # Returns CustomFamily (subclass of FamilyDefinition)
model = gamlss("y ~ x", sigma_formula="~ x", family=lap, data={"y": y, "x": x})
```

Register globally for string lookup (`family="LaplaceDist"`) and `RS_JAX`:

```python
register_family(LaplaceDist)
model = gamlss("y ~ x", family="LaplaceDist", data=data, method="RS_JAX")
```

### Multi-Parameter Families (3–4+ Parameters) & Functional Builder

Use `make_custom_family` or `JAXDistribution` for multi-parameter families:

```python
from omnilss import make_custom_family
import jax.scipy.special as jsp

student_t = make_custom_family(
    name="MyT",
    parameters=("mu", "sigma", "nu"),
    links={"mu": "identity", "sigma": "log", "nu": "log"},
    log_prob=lambda y, mu, sigma, nu: (
        jsp.gammaln(0.5 * (nu + 1.0))
        - jsp.gammaln(0.5 * nu)
        - 0.5 * jnp.log(nu * jnp.pi)
        - jnp.log(sigma)
        - 0.5 * (nu + 1.0) * jnp.log1p(((y - mu) / sigma) ** 2 / nu)
    ),
    init_fn=lambda y: {"nu": 8.0},
)
```

### Optional Hooks & Derivative Control

- **`hessian_mode`**:
  - `"clamped"` (default): exact JAX AD second derivative where concave (`h < -1e-10`), smoothly falling back to `-max(score^2, 1e-6)` to keep IRLS weights strictly positive.
  - `"scoring"`: Gauss-Newton / Fisher scoring `-max(score^2, 1e-12)`.
  - `"observed"`: raw JAX AD second derivative.
- **`score_overrides` / `hessian_overrides`** (or `score_<param>` / `hessian_<param>` methods on `JAXDistribution`): override any parameter's score or Fisher expectation analytically.
- **`cdf`, `quantile`, `sample`**: optional `p`/`q`/`r` callables enabling `predict_quantiles`, quantile residuals, and `centiles`.
- **`init_fn(y)`**: optional dict returning data-driven parameter-scale starting values.
- **Batched `jax.vmap`**: pass a `CustomFamily` (or `family.to_jax_spec()`) directly to `batch_jax_rs_fit(ys, Xs, family)`.

## 2. Register a Custom Penalized Smoother

Provide three callbacks (`build_basis`, `build_penalty`, `predict_basis`) via
`register_smoother(...)`:

```python
import numpy as np
from omnilss import register_smoother, gamlss, predict

def fourier_basis(x, kwargs):
    k = int(kwargs.get("k", 4))
    lo, hi = float(np.min(x)), float(np.max(x))
    scale = max(hi - lo, 1e-8)
    z = 2.0 * np.pi * (x - lo) / scale
    cols = [fn(m * z) for m in range(1, k + 1) for fn in (np.sin, np.cos)]
    return np.column_stack(cols), {"k": k, "lo": lo, "scale": scale}

def fourier_penalty(n_basis, state):
    freqs = np.repeat(np.arange(1, state["k"] + 1, dtype=np.float64) ** 4, 2)
    return np.diag(freqs[:n_basis])

def fourier_predict(x_new, state):
    z = 2.0 * np.pi * (x_new - state["lo"]) / state["scale"]
    cols = [fn(m * z) for m in range(1, state["k"] + 1) for fn in (np.sin, np.cos)]
    return np.column_stack(cols)

register_smoother("fourier", fourier_basis, fourier_penalty, fourier_predict)
fit = gamlss("y ~ fourier(x, df=4)", data={"y": y, "x": x})
preds = predict(fit, newdata={"x": x_new})
```

Unregistered experimental/non-admitted R smoothers (e.g., `lo`, `te`) remain
fail-closed (`UnsupportedSmootherError`). Use `unregister_smoother("fourier")`
and `unregister_family("MyT")` to clean up dynamic registrations.
