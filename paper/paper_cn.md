[English Version (JOSS Manuscript)](paper.md)
---
title: 'OmniLSS: 基于 JAX 加速的 Python 广义可加位置尺度与形状模型（GAMLSS）'
tags:
  - Python
  - JAX
  - statistical modeling
  - GAMLSS
  - distributional regression
  - Bayesian inference
---

# 摘要（Summary）

**OmniLSS** 是一个构建于 NumPy、SciPy 与 JAX [@jax2018] 之上的高性能 Python 分布式回归框架（GAMLSS）[@rigby2005]。它支持通过线性协变量、惩罚样条平滑项、随机效应、深度残差网络以及贝叶斯后验同时对响应分布的位置（$\mu$）、尺度（$\sigma$）、偏度（$\nu$）和峰度（$\tau$）四个参数联合建模，并将严谨统计推理引入现代 Python 科学计算与硬件加速工作流。

在精确复现 R `gamlss` [@stasinopoulos2007] 核心算法（Rigby-Stasinopoulos `RS`、Cole-Green `CG`、Wood (2011) 精确 REML/GCV 平滑选择 [@wood2011]、随机化分位数残差 [@dunn1996]、去趋势 Worm Plot [@vanbuuren2001] 及 Huber-White 三明治稳健协方差）的基础上，OmniLSS 进一步打造了三大 JAX 原生技术护城河：（1）基于固定形状分桶与 `jax.vmap`/`jax.lax.scan` 的万级面板批量引擎；（2）结合预归一化 `TabularResNet` [@gorishniy2021] 与宽深正交正则的结构化加性神经网络 `WideDeepGAMLSS` [@rugamer2023]；（3）融合牛顿精化 Laplace 近似、纯 JAX 预条件多链 HMC 及 NumPyro [@phan2019] / BlackJAX [@cabezas2024] 一键导出的贝叶斯桥接模块。

# 研究动机（Statement of Need）

尽管 R 语言 `gamlss` 生态 [@stasinopoulos2007] 长期以来是分布回归领域的统计金标准，现代机器学习工程、精算定价系统、临床生长发育曲线平台与可再生能源概率预测流水线正全面转向 Python 与自动微分栈。实践者普遍面临三大痛点：

1. **单线程 R 解释器难以扩展至成千上万组独立队列**：面向海量门店、保单分群或风电场站的面板建模在 R 循环中耗时高昂，缺少批量图编译加速；
2. **纯黑盒神经网络缺乏监管级可解释性与平滑结构约束**：精算、风控与医疗场景要求显式参数斜率与惩罚样条同非线性高阶交互共存；
3. **频率派探索到贝叶斯不确定性量化的割裂**：研究者往往需要人工重写全套概率模型才能使用 GMRF 先验 [@klein2015] 与 NUTS 采样器。

OmniLSS 在保持极速冷启动（`import omnilss` 约 `59.4 ms`，零预加载 `jax`/`scipy.stats`/`pandas`）与严格 R 黄金对照门禁的同时，完整打通了上述三大闭环。

# 软件架构与统计方法论（Software Architecture and Methodology）

OmniLSS 同时提供 R 风格 Formula DSL（`gamlss("y ~ pb(x)", ...)`）与符合 `scikit-learn` 契约的 `OmniLSSRegressor`，收录 146 族分布与 22 种连接函数（各符号对齐层级由机器校验清单追踪）。P 样条（`pb`/`ps` [@eilers1996]）、三次平滑样条（`cs`）与随机效应（`re`）基于 $p \times p$ 谱分解规避 $O(n^2)$ 帽子矩阵分配；`vcov`/`rvcov` 优先通过 `jax.hessian` 获取精确观测信息矩阵；`plot()`、`worm_plot()`、`plot_centiles()`、`LR_test()` 与 `compare_models()` 构成完整诊断套件；用户亦可通过 `JAXDistribution` 与 `register_smoother` 在 20 行代码内声明全新 2–4 参自定义分布或惩罚平滑器。

# 超越传统 GAMLSS 的 JAX 原生能力（JAX-Native Capabilities）

- **向量化与分桶面板批量引擎（`fit_panel_gamlss`, `batch_jax_rs_fit_bucketed`）**：在模块级 XLA 内核中封装 `while_loop` / `fori_loop` 收敛循环，支持 `vmap` 批内各模型独立异构惩罚矩阵、2 的幂次变长分桶填充、`chunk_size` 分块 `jax.lax.scan` 调度，以及沿降序 $\lambda$ 网格前向暖启动的 `vmap(scan)` 平滑路径筛选。
- **结构化加性神经网络（`WideDeepGAMLSS`）**：宽分支承接线性可解释项与 `pb()`/`ps()` 平滑样条，深分支配备 `TabularResNet` [@gorishniy2021] 或 MLP 残差头，采用“两阶段 RS 热启动 + 深分支零初始化 + 双速率 Optax AdamW + 宽深正交惩罚 [@rugamer2023]”。
- **JAX 生态贝叶斯桥接（`laplace_approximation`, `sample_posterior`, `to_numpyro_model`, `to_blackjax_logdensity`）**：自动汇总先验权重、偏置项、平滑惩罚矩阵 $\lambda P_k$（GMRF 先验 [@klein2015]）与牛顿精化 Laplace 因子，提供纯 JAX 多链预条件 HMC（内置 split-$\hat{R}$ 与 Geyer ESS 诊断）及 NumPyro [@phan2019] / BlackJAX [@cabezas2024] 原生 NUTS 接口。

# 验证与实测基准（Validation and Benchmarking）

在 `Windows-10`（Python 3.10.19、JAX 0.6.2 `float64` CPU）上对比 `R 4.6.0`（`gamlss 5.5.0`）：

- **单模型 R 对齐与加速（WP-1.4）**：在 `NO`/`GA`/`PO`/`WEI`/`TF` 上 NumPy RS 与 R 全局偏差差 $|\Delta D| \le 2.2 \times 10^{-4}$；在 $n=20{,}000$ 样本下，编译稳态 `RS_JAX` 相对 R 获得 `NO` **$6.37\times$**、`GA` **$6.93\times$**、`WEI` **$17.93\times$** 加速；
- **万级面板与平滑网格吞吐（WP-2.1）**：针对 $K=10{,}000$ 组模型（$n=50$, `chunk_size=512`），`NO` 稳态耗 `3.35 s`（**`2,985.7 models/s`**，`100%` 收敛），`GA` 稳态 `4.10 s`（**`2,437.8 models/s`**）；在 $K=1{,}000$ 组带 6 点 GCV 网格的 `pb(t)` 面板（单图执行 `6,000` 次惩罚拟合）上仅耗 **`1.32 s`**（**`4,530.3 fits/s`**）；
- **全仓自动化门禁**：跨核心包、FastAPI 服务、商业 gRPC 边界与基准脚本共收集 **6,000+ 测试用例**，锁定分布/连接/公式/预测契约与 R 符号覆盖棘轮。

# 垂直行业落地样板（Vertical Domain Applications）

1. **非寿险精算定价与尾部风险（[examples/showcase_actuarial_pricing.py](../examples/showcase_actuarial_pricing.py)）**：结合带暴露量偏置 `NBI` 索赔频率、异方差 `GA` 索赔强度、`ZAGA` vs `ZAIG` 零调整模型优选、复合风险 Monte Carlo（$VaR_{95}$、$VaR_{99}$、$ES_{99}$ 与超赔再保纯保费）、HMC 贝叶斯保费置信区间与车联网 `WideDeepGAMLSS` 增强（验证集 NLL 由 Stage 1 的 `8.1311` 降至 `8.0768`）；
2. **儿科生长参考曲线与多风场新能源预测（[examples/showcase_growth_and_energy.py](../examples/showcase_growth_and_energy.py)）**：四参数 `BCT` / `BCPE` 生长百分位曲线（80%/94% 实证覆盖率分别达 `0.796` / `0.944`，Worm Plot 越界率 `0.000`）与 `fit_panel_gamlss` 异构多风场日内概率预测（`K=200` 场站 `100%` 收敛）。

# 局限性与开源治理（Limitations and Governance）

各分布族与平滑器的 R 对齐深度依证据分层在机器产物中明确界定，并非所有 146 族均值均与 R 字节级一致；单次极小样本拟合建议优先采用默认 NumPy `RS` 以规避 JIT 编译开销。商业级调度与 AutoML 治理（`omnilss-pro`）严格通过跨进程 gRPC 边界与 GPL-3.0 核心解耦。

# 致谢与参考文献（Acknowledgements & References）

详见 [English Manuscript](paper.md) 与文献库 [paper.bib](paper.bib)。
