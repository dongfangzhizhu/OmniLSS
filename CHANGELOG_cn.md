# 中文版本：Changelog

[English version](CHANGELOG.md)

> 当前中文页提供与英文原文同步的 Phase 0 / Phase 1 变更摘要；完整历史细节以 [CHANGELOG.md](CHANGELOG.md) 为准。

## [Unreleased] - 2026-11-27（Phase 0 与 Phase 1 WP-1.1 ~ WP-1.4 完成）

### 新增（Added）
- **Phase 1 用户 API、诊断包、扩展协议与基准发布（`WP-1.1` ~ `WP-1.4`）**：
  - 统一 `gamlss()` 多参数公式（`nu_formula`、`tau_formula`、字典 `formula`）、`DataFrame` 训练/预测、`offset(...)`、`ps`/`cs` 加权自由度与 `re(group)` 7 项准入、`OmniLSSRegressor` 完整 `scikit-learn` 契约以及对齐表格 `SummaryResult`（`WP-1.1`）。
  - 经典 4 合 1 `plot()` 诊断面板、`Mixed`/`BI(bd>1)` 向量化随机分位残差、多分组/分类因子 `worm_plot` 与三次形态诊断、`plot_centiles` 生长曲线、`LR_test` 与 `compare_models` 模型对比表（`WP-1.2`）。
  - JAX-First 15 行自定义分布协议（`CustomFamily` / `JAXDistribution` / `make_custom_family`，全通 `RS` / `CG` / `MIXED` / `RS_JAX` / `JOINT` / `vmap`）与 `register_smoother` 平滑器扩展协议（`WP-1.3`）。
  - Live R 4.6.0 对比 `OmniLSS`（CPU `RS` / `RS_JAX` / `batch_jax_rs_fit` `vmap`）标准化 Benchmark 报告、`user-api` 文档与 PyPI 打包校验（`WP-1.4`）。
- **Phase 0 数值地基与冷启动优化（`WP-0.1` ~ `WP-0.5`）**：平滑 GCV/REML/联合 EDF 修复、真实 JAX Hessian `vcov`/`rvcov`、零重编译 JIT 核缓存与 `DeepGAMLSS` 状态修复、PEP 562 懒加载冷启动降至 `0.0594s`，以及 16 分布族与 `offset` / 权重 Live R 对齐矩阵。

## [0.3.0] - 2026-05-17

### 新增（Added）
- 新增联合 Fisher 组装工具与 family 级交叉信息块构建能力，用于多参数 GAMLSS 的一致性验证。
- 新增 CG 预热与路由/性能/夹具回放相关的稳定化测试与基线夹具（R golden + performance snapshot）。

### 变更（Changed）
- `gamlss(..., method="CG")` 接入可配置 RS warm-start，并暴露 warm-start 诊断槽位。
- `fit_penalized_wls` 在线性无平滑项场景增加 NumPy 快路径，减少不必要的 JAX 转换开销。

### 修复（Fixed）
- 改进 CG 信息块提取后的 roundtrip 校验，避免 Fisher 形状不一致时静默通过。

### 验证（Validation）
- 覆盖联合 Fisher、cross-information、CG warm-start、HTTP `/fit` 并发、R golden 回放和性能快照冻结测试。

### 已知限制（Known limitations）
- 受环境影响，JAX x64 相关 warning 在部分运行环境中仍会出现；发布门禁以测试通过与约束校验为准。

## 翻译状态

- [ ] 完成全文中文翻译（当前仅维护 v0.3.0 稳定化所需关键条目）
- [x] v0.3.0 关键发布条目与英文版本对齐
