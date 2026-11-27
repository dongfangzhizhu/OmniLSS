# 自定义分布与自定义平滑器开发者指南

[English Version](tutorial-custom-extensions.md)

OmniLSS 提供 **JAX-First** 的极简扩展协议：只需约 15–20 行代码定义纯函数式 `log_prob(y, ...)` 或基函数/惩罚矩阵三件套，即可无缝接入全部拟合与预测引擎，无需修改框架内部代码。

## 一、 15–20 行定义自定义分布

继承 `JAXDistribution` 并以纯 `jax.numpy` 实现标量 `log_prob(y, ...)`。OmniLSS 通过 JAX 自动微分自动生成一阶得分（score）与二阶海森（Hessian），并原生兼容 **`RS`**、**`CG`**、**`MIXED`**、**`RS_JAX`**、**`LBFGS`**、**`JOINT`** 与 **`batch_jax_rs_fit`**（`jax.vmap` 批量拟合）。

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

lap = LaplaceDist()  # 返回 CustomFamily（FamilyDefinition 子类）
model = gamlss("y ~ x", sigma_formula="~ x", family=lap, data={"y": y, "x": x})
```

如需按字符串名称（`family="LaplaceDist"`）或 `method="RS_JAX"` 全局调用：

```python
register_family(LaplaceDist)
model = gamlss("y ~ x", family="LaplaceDist", data=data, method="RS_JAX")
```

### 多参数（3–4 参）自定义分布与函数式工厂

对于多参数分布（如三参数 Student-t 或四参数偏态重尾分布），可使用 `JAXDistribution` 或 `make_custom_family`：

```python
import jax.scipy.special as jsp
from omnilss import make_custom_family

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

### 可选高级钩子与导数控制

- **`hessian_mode`**：
  - `"clamped"`（默认）：在局部凹区间直接使用 JAX AD 精确二阶导数，在非凹点自动退避到 `-max(score^2, 1e-6)`，确保 IRLS 工作权重严格为正。
  - `"scoring"`：Fisher 得分近似 `-max(score^2, 1e-12)`。
  - `"observed"`：原始观测二阶 AD 导数。
- **`score_overrides` / `hessian_overrides`**（或 `JAXDistribution` 上的 `score_<param>` / `hessian_<param>` 方法）：对特定参数覆盖为解析导数或解析 Fisher 期望信息。
- **`cdf`、`quantile`、`sample`**：可选提供以开启 `predict_quantiles`、分位数残差及生长曲线 `centiles`。
- **`init_fn(y)`**：返回数据驱动的参数尺度初始值字典。
- **批量 `jax.vmap`**：直接将 `CustomFamily` 或 `family.to_jax_spec()` 传入 `batch_jax_rs_fit(ys, Xs, family)`。

## 二、 注册自定义惩罚平滑器

通过 `register_smoother` 注册三个回调（`build_basis`、`build_penalty`、`predict_basis`）即可自动参与 `GCV` / `REML` / 固定 `df` 自由度选择与 `newdata` 预测：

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

未注册或未准入的内置试验平滑器（如 `lo`、`te`）仍保持 fail-closed 拦截（`UnsupportedSmootherError`）；可用 `unregister_smoother` / `unregister_family` 清理自定义注册。
