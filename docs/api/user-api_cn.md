# OmniLSS 用户级 API 参考

[English Version](user-api.md)

本文档汇总 Phase 0 至 Phase 1（`WP-0.1` ~ `WP-1.4`）沉淀的核心用户接口。所有
`omnilss` 顶层导出均基于 PEP 562 延迟加载，`import omnilss` 冷启动约 `0.06s`，不预加载
`jax`、`scipy.stats`、`pandas`、`matplotlib` 或 `scikit-learn`。

## 一、 Formula DSL 与核心拟合入口（`gamlss`）

```python
from omnilss import gamlss, NO

# 关键字参数公式
model = gamlss(
    "y ~ pb(x) + re(group) + offset(log_exp)",
    sigma_formula="~ x",
    nu_formula="~ 1",
    tau_formula="~ 1",
    family=NO(),
    data=df,  # 支持 dict 或 pandas.DataFrame
)

# 字典形态多参数公式
model = gamlss(
    {"mu": "y ~ ps(x, df=5)", "sigma": "~ x"},
    family="GA",
    data=df,
    method="RS",  # 支持 "RS"（默认）、"CG"、"MIXED"、"RS_JAX"、"LBFGS"、"JOINT"
)
```

### 支持的公式项

- **已准入平滑器（完整 7 项能力）**：`pb(x)` / `s(x)`、`ps(x, df=...)`、`cs(x, df=...)`、`re(group)`（`newdata` 未见分组 fail-closed）。
- **固定偏置项**：任意分布参数公式中的 `offset(expr)`（覆盖拟合与 `predict(..., type="link")`）。
- **自定义平滑器**：通过 `register_smoother(...)` 动态注册。

## 二、 Scikit-Learn 兼容封装（`OmniLSSRegressor`）

```python
from omnilss import OmniLSSRegressor  # 兼容别名：GAMLSSRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipe = Pipeline([
    ("scale", StandardScaler()),
    ("model", OmniLSSRegressor(family="NO", method="RS", sigma_formula="~ x0")),
])
pipe.fit(X_train, y_train)
dist_params = pipe.named_steps["model"].predict_params(X_test)
quantiles = pipe.named_steps["model"].predict_quantiles(X_test, quantiles=[0.05, 0.5, 0.95])
```

完整兼容 `clone`、`GridSearchCV`、`cross_val_score`、`sample_weight`、`DataFrame` 列名与无 pickle `save()` / `load()`。

## 三、 预测、推断与序列化

- `summary(model)`：对齐多参数统计表与 Wald 双边 $p$ 值。
- `coef(model)` / `model.coef()`、`fitted(model)` / `model.fitted()`、`vcov(model, robust=True)`（JAX 观测信息阵 & Huber-White 夹心矩阵）。
- `predict`、`predict_params`、`predict_response`、`predict_quantiles`。
- `save_model_json` / `load_model_json`（无 pickle ZIP+JSON 往返）。

## 四、 诊断可视化与模型对比

- `plot(model)` / `model.plot()`：4 合 1 经典诊断面板（支持 `randomized` 与 `seed`）。
- `worm_plot` / `worm_plot_interactive` / `wp_data`：连续变量分位与分类因子分组蠕虫图，附 van Buuren & Fredriks 三次回归诊断指标。
- `plot_centiles` / `plot_centiles_interactive` / `model.plot_centiles()`：生长曲线与参照分位包络可视化。
- `LR_test`、`compare_models(..., k=..., names=..., sort_by=...)`、`gaic_weights`。

## 五、 JAX-First 自定义扩展接口

- 分布扩展：`CustomFamily`、`JAXDistribution`、`make_custom_family`、`register_family`、`unregister_family`、`family_to_jax_spec`、`batch_jax_rs_fit`。
- 平滑器扩展：`CustomSmootherSpec`、`register_smoother`、`unregister_smoother`、`list_custom_smoothers`。

详见 [自定义分布与平滑器开发者指南](../tutorials/tutorial-custom-extensions_cn.md)。
