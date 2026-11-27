# OmniLSS

[English Version](README.md)

**基于 JAX 的可微分布回归引擎（Differentiable Distributional Regression in JAX）** — 以 JAX / NumPy / SciPy 从零构建的广义可加位置、尺度与形状模型（GAMLSS）完整实现，具备 Live R 精度对齐校验、自动微分自定义扩展、`jax.vmap` 面板批量拟合、深度神经网络混合接口以及生产级 REST / gRPC 服务边界。

## 核心能力与已验证状态

> 以下指标均直接来自 [`docs/development/`](docs/development/) 与 [`docs/benchmarks/`](docs/benchmarks/) 下机器可复跑生成的工件，而非静态估算。

- **146 个已注册分布族（0 占位符，22 个生产级准入）**：`NO`、`NO2`、`GU`、`RG`、`LO`、`PE`、`NET`、`EXP`、`GA`、`IG`、`IGAMMA`、`LOGNO`、`LOGNO2`、`WEI`、`BE`、`BEINF`、`ZAGA`、`PO`、`GEOM`、`NBI`、`NBII`、`BI` 全部通过 Live R 导数、`d/p/q/r`、样本外预测与无 pickle JSON 序列化门禁。
- **100% 范围内 R 表面符号覆盖（11 个 R 包 `1,036 / 1,036`）**：涵盖 `gamlss`、`gamlss.dist`、`gamlss.cens`、`gamlss.tr`、`gamlss.mx`、`gamlss.add`、`gamlss.spatial`、`gamlss.foreach`、`gamlss.prepdata`、`gamlss.ggplots` 与 `gamlss.data`。
- **统一用户接口与 `scikit-learn` 兼容性（`WP-1.1`）**：
  - `gamlss()` 支持 `nu_formula`、`tau_formula` 与字典多参数公式，`pandas.DataFrame` 零预加载训练预测、`offset(...)`、`pb`/`ps`/`cs` 加权自由度对齐与 `re(group)` 7 项准入；
  - `OmniLSSRegressor`（兼容 `GAMLSSRegressor`）支持 `clone`、`Pipeline`、`GridSearchCV`、`cross_val_score`、`sample_weight` 与 `predict_quantiles`；内置排版对齐的 `SummaryResult` 与 `.coef()` / `.fitted()` 访问器。
- **诊断可视化与 JAX-First 自定义扩展（`WP-1.2`, `WP-1.3`）**：
  - 经典 4 合 1 `plot()` 诊断面板、支持 `Mixed`/`BI(bd>1)` 与 `seed` 的向量化随机分位残差、连续/分类多面板 `worm_plot`（含 van Buuren–Fredriks 三次回归诊断）、`plot_centiles`、`LR_test` 与 `compare_models`；
  - 15 行继承 `JAXDistribution`（或调用 `make_custom_family`）提供 `log_prob(y, ...)` 即可全通 `RS`、`CG`、`MIXED`、`RS_JAX`、`JOINT`、`LBFGS` 与 `batch_jax_rs_fit`（`vmap`），配合 `register_smoother` 自定义惩罚平滑器（[自定义扩展开发指南](docs/tutorials/tutorial-custom-extensions_cn.md)）。
- **极速懒加载冷启动**：基于 PEP 562 按需导出，`import omnilss` 耗时约 `0.0594s`（`-X importtime` `15.8ms`），零预加载 `jax`/`scipy.stats`/`pandas`/`matplotlib`/`sklearn`。

## 快速开始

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

## Live R 4.6.0 实测性能与精度对比（CPU float64）

由 `python benchmarks/wp14_r_vs_omnilss_benchmark.py --out-dir docs/benchmarks` 实测（Intel CPU 20 逻辑核，JAX 0.6.2 CPU 后端，无跨设备外推）：

- **单模型 `NO`（`n=20,000`）**：R `0.0900s` vs OmniLSS `RS` `0.0394s`（**2.28x**） vs `RS_JAX` 稳态 `0.0141s`（**6.37x**），偏差对齐 `|dDev| = 4.72e-05`。
- **单模型 `WEI`（`n=20,000`）**：R `0.4400s` vs OmniLSS `RS` `0.2176s`（**2.02x**） vs `RS_JAX` 稳态 `0.0245s`（**17.93x**），偏差对齐 `|dDev| = 1.67e-05`。
- **大规模面板批量（`batch_jax_rs_fit` `vmap`, `K=1,000`, `panel_n=100`）**：
  - `NO`：`1,960.9 models/s`（稳态 `0.5100s` vs R `for` 循环 `2.5200s`，**4.9x 加速**，平均 `|dDev| = 2.46e-05`）。
  - `GA`：`1,837.8 models/s`（稳态 `0.5441s` vs R `for` 循环 `3.6300s`，**6.7x 加速**，平均 `|dDev| = 2.47e-05`）。

完整报告见 [`docs/benchmarks/wp14-r-vs-omnilss-benchmark.md`](docs/benchmarks/wp14-r-vs-omnilss-benchmark.md)。

## 重要文档

- [用户级 API 参考](docs/api/user-api_cn.md) | [自定义分布与平滑器开发指南](docs/tutorials/tutorial-custom-extensions_cn.md)
- [WP-1.4 R vs OmniLSS Benchmark 报告](docs/benchmarks/wp14-r-vs-omnilss-benchmark.md)
- [全面审计与路线图](docs/development/post-audit-roadmap-2026-11-25.md) | [变更日志](CHANGELOG_cn.md)

## 开源协议

GNU General Public License v3 or later (`GPL-3.0-or-later`)。
