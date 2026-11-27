# 中文版本：OmniLSS 文档

[English version](index.md)

OmniLSS 是基于 Python/JAX 的广义加性位置、尺度与形状模型（GAMLSS）实现，完整对齐
R `gamlss` 核心生态（11 个范围内 R 包 1,036/1,036 符号 100% 表面覆盖、0 未验证符号、
22 个生产准入分布族）。

## 从这里开始

- [快速上手教程](tutorials/quickstart_cn.md)：安装、`uv` 环境管理、模型拟合与 22 个生产准入族。
- [分布族与能力门禁](tutorials/tutorial-families_cn.md)：146 个分布族与 fail-closed 准入体系。
- [拟合算法（RS / CG / MIXED / HYBRID / RS_JAX）](tutorials/tutorial-fitting-algorithms_cn.md)
- [平滑器与随机效应](tutorials/tutorial-smoothers_cn.md)：`pb`、`ps`、`cs`、`cy`、`lo`、`re`。
- [预测与序列化](tutorials/tutorial-prediction_cn.md)：`predict_params`、`predict_quantiles`、JSON 往返。
- [模型选择与诊断](tutorials/tutorial-model-selection_cn.md)：GAIC、LR/VC 检验、分位残差与蠕虫图。
- [自定义分布与平滑器开发指南](tutorials/tutorial-custom-extensions_cn.md)：15 行 `JAXDistribution` 扩展与 `register_smoother`。
- [用户级 API 参考](api/user-api_cn.md)：Formula DSL、`OmniLSSRegressor`、4 合 1 诊断图、`LR_test`/`compare_models` 与 JAX 扩展。
- [WP-1.4 R vs OmniLSS 实测性能与精度对比报告](benchmarks/wp14-r-vs-omnilss-benchmark.md)：Live R 4.6.0 单模型与 `vmap` 批量拟合对比。
- [WP-2.1 万级面板与分桶/惩罚基准报告](benchmarks/wp21-panel-scale-benchmark.md)：`K=10,000` `vmap`/`scan` 吞吐与 GCV $\lambda$ 网格性能测试。
- [垂直行业实战样板](tutorials/tutorial-industry-showcases_cn.md)：非寿险精算定价/尾部风险、儿科 `BCT`/`BCPE` 生长曲线与风电面板概率预测。
- [R 一致性与 Golden 工件体系](tutorials/tutorial-r-consistency_cn.md)
- [gRPC 与 HTTP 托管服务](tutorials/tutorial-grpc-serving_cn.md)
