# OmniLSS

[English Version](README.md)

**基于 JAX 的可微分布回归库** — 以 JAX / NumPy / SciPy 从零实现的 GAMLSS（广义可加位置、尺度与形状模型），兼具 Live R 精度对齐、自动微分扩展、`vmap` 批量面板拟合、`scikit-learn` 封装与深度分布网络能力。

## 核心亮点

- **146 个已注册分布族（22 个生产准入）**：涵盖 `NO`、`GA`、`PO`、`BI`、`WEI`、`NBI`、`LOGNO`、`BE`、`BEINF`、`ZAGA`、`BCT`、`BCPE`、`TF` 等，经 R `gamlss` 导数、`d/p/q/r`、偏差与样本外预测门禁验证。
- **极速懒加载冷启动**：基于 PEP 562 按需导出，`import omnilss` 耗时约 `0.06s`（不预加载 `jax`、`scipy.stats`、`pandas`、`matplotlib`、`sklearn`），默认全局开启 `float64`。
- **统一 Formula DSL 与 `scikit-learn` 封装**：支持 `nu_formula`/`tau_formula`/字典 `formula`、`DataFrame`、固定偏置 `offset(...)`、`pb`/`ps`/`cs`/`re` 平滑器与 `OmniLSSRegressor`（`clone`、`Pipeline`、`GridSearchCV`、无 pickle JSON 存取）。
- **完整诊断与可视化工具包**：经典 4 合 1 `plot()` 面板、支持 `Mixed`/`BI(bd>1)` 与固定 `seed` 的向量化随机分位残差、支持连续/分类协变量与三次趋势诊断的 `worm_plot`、`plot_centiles` 生长曲线、`LR_test` 与 `compare_models`。
- **15 行 JAX-First 自定义扩展**：仅实现标量 `log_prob(y, ...)` 即可自动获得 AD 一/二阶导数，直接运行于 `RS`、`CG`、`MIXED`、`RS_JAX`、`JOINT` 与 `batch_jax_rs_fit`（`vmap`），支持 `register_smoother` 自定义平滑器。

## 安装

```bash
pip install omnilss

# 按需安装可视化、sklearn、深度学习或服务扩展
pip install "omnilss[plot,sklearn,deep,server]"
```

## 快速上手

```python
import numpy as np
from omnilss import gamlss, NO, summary

rng = np.random.default_rng(42)
x = rng.normal(size=300)
y = 2.0 + 3.0 * x + np.exp(-0.4 + 0.3 * x) * rng.standard_normal(300)

model = gamlss("y ~ pb(x)", sigma_formula="~ x", family=NO(), data={"y": y, "x": x})
print(summary(model))
fig = model.plot(xvar="x", show=False)
q = model.predict_quantiles({"x": np.array([0.0, 1.0])}, quantiles=[0.05, 0.5, 0.95])
```

详见 [用户级 API 参考](../docs/api/user-api_cn.md)、[自定义扩展开发者指南](../docs/tutorials/tutorial-custom-extensions_cn.md) 与 [WP-1.4 R vs OmniLSS 基准测试报告](../docs/benchmarks/wp14-r-vs-omnilss-benchmark.md)。

## 开源协议

GNU General Public License v3 or later (`GPL-3.0-or-later`)。
