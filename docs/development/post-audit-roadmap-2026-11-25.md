# OmniLSS 深度评审后分阶段演进与落地开发计划（30 / 60 / 90 天）

> **基准状态**：分支 `main`（commit `c40c323`，版本 `0.4.0`），基于代码库实际实现与 live Python (`JAX 0.6.2 CPU x64`, `NumPy 2.2.6`, `SciPy 1.15.3`) / R (`R 4.6.0`, `gamlss 5.5.0`, `gamlss.dist 6.1.1`) 对比实测制定。
> **核心定位**：OmniLSS 当前处于“**架构野心超出核心统计实现校准度的高级原型阶段**”，重点已不再是继续横向堆砌分布族名称或脚本工具，而是通过 **Phase 0 统计严谨性与数值/JAX 地基重构**、**Phase 1 MVP API 与诊断/性能基准闭环**、**Phase 2 JAX 原生差异化护城河**，完成从“原型”向“可对外发布 v0.1 MVP”及“高价值垂直行业首选引擎”的跃迁。

---

## 一、 致命风险清单（Top 5）

| 优先级 | 风险名称 | 根因定位（实际文件与符号） | 实测后果与影响 | 对应工作包 |
|---|---|---|---|---|
| **R1** | **平滑参数选择数学失真与权重丢失** | `smoothing_selection.py` `_fast_gcv` L141 错误使用 penalized RSS；`smoothers/reml.py` `compute_reml_score` 省略 `-log\|λS\|_+` 且遗漏 `weights`；`smoothers/gcv.py` `compute_gcv_score` 构造 $O(n^2)$ 帽子矩阵且遗漏 `weights`；`smoothers/pb.py` `_fit_ml` 调用 `_fast_gcv`；`smooth_fitting.py` 忽略局部平滑 `order`/IRLS 权重与联合 EDF；`rs_algorithm.py` 硬编码 `method="GCV"` 且未持久化真实 `last_working_weights` | 嘈杂正弦函数 ($n=150$) 下 `smoothers/reml.py` 退化打到下界 $\lambda = 1.00 \times 10^{-6}$，`_fast_gcv` 出现 $\lambda = 0.0$ / 过拟合；模型 `df_fit` 与 R `gamlss` 严重偏离 | **WP-0.1** |
| **R2** | **分位数残差（混合/离散分布）与协方差/稳健标准误失真** | `_fitting_residuals.py` `_generic_rqres` 将 `Mixed` 当成 `Discrete` 处理并调用 `y - 1.0`；`BI` 硬编码 `bd=1`；未接入 `randomized`/`seed`；`diagnostics.py` 忽略随机化参数；`cg_algorithm_v2.py` 与 `jax_rs_integration.py` 未传递 `nu`/`tau`；`vcov_gamlss.py` 遗漏 `offsets`/固定参数/平滑惩罚项且 `rvcov` 直接退化为普通 `vcov` | `BEINF` ($n=100$) 残差均值 `-0.761`、`frac <= 0` 高达 `0.950`；`np.allclose(vcov(m), rvcov(m)) == True`（与 R `get.K` 稳健夹心估计彻底背离） | **WP-0.2** |
| **R3** | **JAX 每次调用 100% 重编译与数值边界/DeepGAMLSS 崩溃** | `jax_rs_core.py:jax_rs_fit_core` 与 `jax_rs_batch.py:_vmap_same_family_group` 在函数体内部定义 `@jax.jit` 并闭包捕获数组；`jax_family_specs.py` 存在嵌套 `jax.jit` 与 `make_ga_spec.hess_sigma` 相消；`ad.py` 存在 `dummy_size=10` 无效预热；`links.py` `log_inverse`/`logit_inverse` 缺溢出/梯度截断；`distributions.py` `PO.d2ldm2` 非 Fisher 期望 Hessian；`rs_algorithm.py` `dmu_deta + 1e-15`；`deep/deep_gamlss.py` `Dropout`/`BatchNorm` 未接线 PRNG 与 `batch_stats` | 4 次相同 `(n=500, p=2, NO)` 调用耗时 `[1.5268, 0.2495, 0.3246, 0.2389]` s 每次重编译；`log_inverse(800)` 返回 `inf`；`jax.grad(logit_inverse)(-800.0)` 返回 `nan`；`PO().hessian_functions['mu'](0.0, 1.0)` 返回 `-0.0`；`DeepGAMLSS(dropout_rate=0.2)` 触发 `InvalidRngError` 崩溃 | **WP-0.3** |
| **R4** | **冷启动慢、API 碎片化与 R 对齐门禁覆盖深度不足** | `import omnilss` 冷启动 30.98s（热启动 2.12s）；模型/平滑器/诊断/Formula/Sklearn 包装分散且部分脚本测试弱；多参数（3-4 参）家族与加权/偏置 R 对齐缺乏 CI 硬阻断 | 开发者与数据科学家上手阻力大，发行版包体积/导入延迟过高 | **WP-0.4, WP-0.5, Phase 1** |
| **R5** | **盲目追赶 R 100+ 分布长尾而忽视 JAX 原生护城河** | 大量冗余脚本维护成本高，而用户真正为 Python+JAX 买单的是批量并行 `vmap`、可微神经网络混合（DeepGAMLSS）与端到端贝叶斯/不确定性量化桥接 | 若仅做 R `gamlss` 的慢速 Python 复制品，无法与 R `gamlss`、`Liesel`、`XGBoostLSS` 形成代差竞争 | **Phase 2** |

---

## 二、 分阶段详细演进路线图

### Phase 0（0–30 天，P0 立刻执行）：统计严谨性与 JAX/数值地基加固

> **目标**：彻底清零阻塞发布的“静默算错、静默重编译、极端输入 NaN/崩溃”三大类硬缺陷，打通 R `gamlss` 核心对齐基准。

#### WP-0.1：平滑参数选择（GCV / REML / ML）、权重传递与自由度对齐
- **涉及文件与核心改造**：
  1. `omnilss/src/omnilss/smoothing_selection.py`：
     - 修复 `_fast_gcv` 第 141 行错误使用带惩罚 RSS 的缺陷，严格依据无偏估计残差平方和公式 $\mathrm{RSS}_w = \|W^{1/2}(y - X\hat{\beta})\|_2^2 = y^\top W y - \sum_j z_j^2 \frac{1 + 2\lambda d_j}{(1 + \lambda d_j)^2}$ 计算（并保护低秩 `XtWX` 奇异场景）；
     - 新增/完善基于特征谱分解与 Wood (2011) 逻辑的精确 `compute_reml_score_exact(y, X, S, lambda_, weights=None)`。
  2. `omnilss/src/omnilss/smoothers/reml.py`：
     - 重写 `compute_reml_score(y, X, S, lambda_, weights=None)`：支持 `weights`，消除 $O(n^2)$ 帽子矩阵 $H$ 显式构造，严格实现 Wood (2011) REML 目标函数 $\frac{1}{2}\left(\log|X^\top W X + \lambda S| - \log|\lambda S|_+ + (n - r)\log\frac{\mathrm{PRSS}}{n - r}\right)$；
     - 优化 `optimize_lambda_reml(..., weights=None)` 在 `log_space=True` 下使用特征分解以 $O(p)$ 单步评估搜索最优 $\lambda$。
  3. `omnilss/src/omnilss/smoothers/gcv.py`：
     - 为 `compute_gcv_score` 和 `optimize_lambda_gcv` 增加 `weights=None` 参数；
     - 移除 `compute_gcv_score` 内显式调用 `compute_hat_matrix` 导致的 $O(n^2)$ 内存与算力开销，改用 $p \times p$ Cholesky / 特征谱计算 $\mathrm{tr}(H) = \mathrm{tr}((X^\top W X + \lambda S)^{-1} X^\top W X)$ 及 $O(np^2 + p^3)$ 残差计算。
  4. `omnilss/src/omnilss/smooth_selection.py`：
     - 修复 `reml_score` 缺失惩罚对数行列式符号/常数问题，确保 `gcv_score` 全程在 $O(np^2 + p^3)$ 空间内完成而不物化 $n \times n$ 矩阵。
  5. `omnilss/src/omnilss/smoothers/pb.py`：
     - 将 `_fit_ml` 中调用 `_fast_gcv` 的临时替代改造为真正的 REML / 经验贝叶斯方差分量迭代估计，并正确透传差分阶数 `order`。
  6. `omnilss/src/omnilss/smooth_fitting.py`：
     - 更新 `update_smooth_lambdas`：兼容 `(p-d, p)` 差分矩阵与 `(p, p)` 惩罚矩阵，尊重每个平滑项的 `smooth.order` 与 `smooth.selection_method`（支持从上层传入 `method=None` 时按项选择），并将完整工作权重 `w` 传入 GCV/REML；
     - 实现联合加权有效自由度计算 `compute_joint_smooth_edf` 并更新 `compute_smooth_edf`，统一在全设计矩阵上求解联合惩罚系统的等效自由度。
  7. `omnilss/src/omnilss/algorithms/rs_algorithm.py`、`omnilss/src/omnilss/algorithms/_model_metrics.py`、`omnilss/src/omnilss/edf.py`：
     - `rs_algorithm.py` 移除第 1509 行硬编码 `method="GCV"`，透传平滑项各自选定的选择准则，传入综合权重 `w * last_working_weights[param]`，并在第 1698–1714 行将真实的 `last_working_weights` 与 `last_working_response` 写入 `model.iterative_weights` / `model.working_vectors`，并将综合有效权重传入 `df_fit_with_smooth_edf`；
     - `_model_metrics.py` 与 `edf.py` 统一使用先验权重与迭代权重乘积 `prior_w * iter_w` 及联合 `compute_joint_smooth_edf`。
- **验收标准**：
  - [x] `test_reml.py`、`test_gcv.py`、`test_smooth_lambda_updates.py`、`test_smooth_selection.py`、`test_smooth_auto_lambda.py`、`test_smooth_fitting.py`、`test_edf_and_family_groups.py`、`test_r_consistency_smooth.py`、`test_wp01_smooth_math_fixes.py` 全部通过；
  - [x] `noisy sine (n=150, NO)` 下 `reml.py` 与 `_fast_gcv` 不再退化至极值 $\lambda = 10^{-6}$ 或过拟合，`df_fit` 与 R `gamlss` 对齐；
  - [x] 显式无 $n \times n$ 矩阵分配。

#### WP-0.2：分位数残差、Worm Plot 对齐与真实 JAX Hessian 协方差 / 夹心稳健估计
- **涉及文件与核心改造**：
  1. `omnilss/src/omnilss/_fitting_residuals.py`：
     - 用向量化 `scipy.special.ndtri` 替换 `_normal_quantile` 的 Python 逐元素循环；
     - 修复 `_generic_rqres` 对 `Mixed` 类分布（如 `BEINF`, `BEINF0`, `BEZI`, `BEINF1`, `BEOI`, `ZAGA`, `ZAIG`）的原子点处理（准确区分零/一概率质量区间与连续内部支持点）；
     - 修复 `_discrete_midpoint_rqres` 对 `BI` 分布硬编码 Bernoulli (`bd=1`) 的问题，支持任意 `bd > 1`；
     - 为 `_build_rqres_callable` 接入 `randomized` 与 `seed` 控制参数（默认保持 `randomized=False` 中点残差以保证确定性向后兼容）。
  2. `omnilss/src/omnilss/diagnostics.py` & `omnilss/src/omnilss/worm_plot.py`：
     - `diagnostics.py:quantile_residuals` 接入 `randomized` 和 `seed`，并正确汇总所有已拟合参数与固定参数；
     - `worm_plot.py` 在过滤非有限值时同步对 `res` 与 `xvar` 进行联合布尔掩码过滤，若输入长度不一致则显式抛出异常。
  3. `omnilss/src/omnilss/algorithms/cg_algorithm_v2.py` & `omnilss/src/omnilss/algorithms/jax_rs_integration.py`：
     - 调用残差函数前组装并传入完整参数字典（包含 `nu`, `tau` 及固定参数），消除 3/4 参分布参数丢失。
  4. `omnilss/src/omnilss/vcov_gamlss.py`：
     - `_flatten_coefficients` 按 `family.estimable_parameters` 准确扁平化待估计系数；
     - `_family_negative_loglik` 补全 `offsets`、先验权重、固定参数以及平滑惩罚二次型 $\frac{1}{2}\sum \lambda \beta^\top S \beta$；
     - 优先使用 `jax.hessian` 精确计算观测信息矩阵，必要时平滑降级到稳定有限差分；
     - 保留 `get_K(object) -> int` 向后兼容签名，新增 `_robust_meat_matrix(object)` 实现与 R `get.K` 一致的稳健肉矩阵 $K = \frac{n}{n - p_{\mathrm{tot}}} G^\top G$，使 `rvcov` 与 `vcov(..., robust=True)` 返回真实的 Huber-White 夹心协方差矩阵 $V K V$。
- **验收标准**：
  - [x] `test_generic_rqres.py`、`test_vcov_gamlss_helpers.py`、`test_diagnostics.py`、`test_worm_plot.py`、`test_wp02_residuals_vcov.py` 全部通过；
  - [x] `BEINF`, `ZAGA`, `BI(bd=10)` 残差均值/分布符合理论近似且 `randomized=True` 下分位呈现标准正态分布；
  - [x] `vcov` 与 `rvcov` 在 `NO` 回归上与 R `gamlss::vcov` / `rvcov` 数值精度对齐，且 `rvcov` 不再与 `vcov` 恒等。

#### WP-0.3：数值稳定性护栏、消除 JAX 重编译与修复 DeepGAMLSS
- **涉及文件与核心改造**：
  1. `omnilss/src/omnilss/links.py` & `omnilss/src/omnilss/core/links/__init__.py`：
     - `log_inverse`、`log_derivative`、`logshiftto2_*` 加入安全域裁剪 `jnp.clip(eta, -700.0, 700.0)`；
     - `logit_inverse`（两处）切换为数值稳定的 `jax.nn.sigmoid`，消除极限负输入下反向梯度 `NaN`。
  2. `omnilss/src/omnilss/algorithms/rs_algorithm.py` & `omnilss/src/omnilss/distributions.py`：
     - `rs_algorithm.py` 第 556、736 行改用带符号保护的 `link_deriv = 1.0 / dmu_deta` 分母保护（避免正零偏置对负导数产生符号翻转或零抵消）；
     - `distributions.py` 中 `PO` 的 `mu` 增加下界裁剪并改用 Fisher 期望 Hessian `-1 / mu`（与 R `PO.R` 一致，防止 `y=0` 处二阶导退化为 `0`）。
  3. `omnilss/src/omnilss/algorithms/stabilized_hessian.py` & `omnilss/src/omnilss/core/optimizer.py` & `omnilss/src/omnilss/core/lbfgs_optimizer.py`：
     - `stabilized_hessian.py` 增加 Cholesky 快速路径后再按需条件数正则化；
     - `optimizer.py` 与 `lbfgs_optimizer.py` 增加非有限 `loss` 早停与真实状态返回，修复 L-BFGS 末轮损失汇报。
  4. `omnilss/src/omnilss/algorithms/jax_rs_core.py`、`jax_rs_batch.py`、`jax_family_specs.py`、`ad.py`：
     - 将 `jax_rs_fit_core` 与 `_vmap_same_family_group` 内的 `@jax.jit` 提升至模块顶层静态缓存（仅依赖形状与静态分布超参），动态数组 `y, Xs, init_params, init_etas, obs_weights, tol, eta_clip_scale` 作为实参传入；
     - 移除 `it == 0` 时对 `beta` 的 `[-3, 3]` 截断；
     - 将 `betas` 回代及 `eta_clip_ratio` 统计纳入 JIT 内计算；
     - 修复 `jax_family_specs.py` 中 `make_ga_spec.hess_sigma` 在小 $\sigma$ 下的灾难性相消，移除 `_make_ad_score_hessian` 内部多余嵌套 `jax.jit`；
     - 移除 `ad.py` 中 `dummy_size = 10` 的无意义静态预热编译。
  5. `omnilss/src/omnilss/deep/deep_gamlss.py`：
     - 修复 `DeepGAMLSS` `shared_layers=True` 下 `Dropout` / `BatchNorm` 状态管理与线性预测器 `eta` 裁剪；
     - 修复 `fit_deep_gamlss` 与 `predict_deep_gamlss`：正确传递 `rngs={"dropout": ...}`、`mutable=["batch_stats"]`、`train=True/False`、梯度全局范数裁剪、epoch 批内打乱，以及固定分布参数默认填充。
- **验收标准**：
  - [x] `jax_rs_fit_core` 相同形状连续调用第 2–4 次实现 `0` 次重编译（耗时较首次冷编译显著下降）；
  - [x] `log_inverse(800)` 有限、`jax.grad(logit_inverse)(-800.0)` 有限、`PO.hessian` 在 `y=0` 处严格为负、`DeepGAMLSS` 开启 `dropout_rate=0.2` 与 `use_batch_norm=True` 正常训练预测。

#### WP-0.4：导入冷启动瘦身与跨平台/依赖治理（Week 3–4）——已完成
- **涉及文件与核心改造**：
  1. `omnilss/src/omnilss/_precision.py`：移除导入期 `import jax`，改为设置 `JAX_ENABLE_X64="true"` 并在 `"jax" in sys.modules` 时同步调用 `jax.config.update("jax_enable_x64", True)`（支持 `OMNILSS_FORCE_X32=1` 显式退出），同时覆盖“先 `omnilss` 后 `jax`”与“先 `jax` 后 `omnilss`”两种导入顺序。
  2. `omnilss/src/omnilss/family_capabilities.py`：将 `_DEFAULT_CAPABILITIES` 改为 `_LazyCapabilityRegistry`（只读 `Mapping` 代理），推迟 146 个分布的 AST 扫描构建至首次查询。
  3. `omnilss/src/omnilss/__init__.py` & `omnilss/src/omnilss/DropAddStepGAIC_Parallel.py`：将 986 个热导入符号与 35 个软可选符号转为 PEP 562 `_LAZY_EXPORTS` / `_SOFT_OPTIONAL_EXPORTS` 按需加载（保留精确字面量 `__all__` 供覆盖率 AST 门禁扫描）；新增 `_OmniLSSPackage` 避免子模块导入（如 `omnilss.fitDist`、`omnilss.edf`）遮蔽同名顶层函数导出；顺势解除 `DropAddStepGAIC_Parallel` 与 `stepGAIC_03_10_13` 在延迟导入顺序下的循环依赖。
  4. `omnilss/pyproject.toml`：新增 `[plot]` extra（`matplotlib>=3.5.0`，同步纳入 `all`），补充 `[tool.ruff]` 与 `[tool.mypy]` 基线配置。
- **验收标准**：
  - [x] `import omnilss` 独立子进程冷/温启动总耗时降至 **`0.0594s`**（`-X importtime` 模块累计 `15.8ms`），且未触发 `jax`、`scipy.stats` 与 `pandas` 预加载；
  - [x] `test_wp04_import_perf_and_precision.py`（5/5）、`test_x64_precision.py`、`test_operations.py` 全量通过，`all` 全部 `__all__` 导出可无误解析。

#### WP-0.5：R `gamlss` 精度/统计行为自动对齐矩阵扩展与 `offset()` 修复（Week 4）——已完成
- **涉及文件与核心改造**：
  1. **修复端到端 `offset(...)` 缺失漏洞**：在 `formula_parser.py` 新增 `offset(...)` 解析（通过 `InitVar` 保留 `ParsedFormula` 的 P3-1 冻结数据类字段）与 `evaluate_formula_offset`；在 `_fitting_utils.py` 放行 `offset` 表达式变量提取并将含偏置公式排除出常数仅截距特判；在 `algorithms/rs_algorithm.py`、`algorithms/cg_algorithm_v2.py` 接入每参数真实 `offsets` 初始化、`rs_step` 传递及 `model.offsets` 持久化；在 `algorithms/jax_rs_integration.py` 对 `RS_JAX` 显式快速失败拒绝；在 `design_schema.py`、`prediction.py` 与 `predict_gamlss_23_12_21.py` 支持 `newdata` 偏置预测与缺失变量报错。
  2. **构建自动化 R 对齐矩阵（`omnilss/tests/test_wp05_r_alignment_matrix.py`）**：单批次 Live R 4.6.0（`gamlss` 5.5.0）对照覆盖：
     - 16 个核心分布（`PO`, `EXP`, `NO`, `GA`, `BI`, `WEI`, `NBI`, `LOGNO`, `ZAGA`, `ZAIG`, `ZIP`, `TF`, `BCT`, `BCPE`, `JSU`, `BEINF`）偏差、`df_fit`、AIC、`mu` 系数与有限分位数残差矩；
     - 非均匀先验 `weights`（`NO`, `GA`, `PO`, `BI`）与 `vcov`/`rvcov` 夹心标准误对齐；
     - `offset(...)`（`NO`, `PO` 对数暴露量, `GA`）拟合、标准误与 `predict_params`/`predict` 对齐，以及 `y ~ 1 + offset(off)` 和 `RS_JAX`/缺失变量门禁；
     - 平滑器 `pb(x)` / `ps(x, df=5)` / `cs(x, df=5)` 拟合曲线对齐。
  3. **已知与 R 差异边界记录**：R `gamlss` 5.5-0 自带的 `rvcov()` 在 `BI()` 上因 `get.K` 漏传 `bd` 会直接报错（OmniLSS 可正常给出有限稳健标准误）；固定自由度模式下 `ps(x, df=5)` 仍采用初始 `w=1` 选定 $\lambda$（实测 `df_fit ~ 11.1` vs R `8.0`），`cs(x, df=5)` 因设计阵仅存单列样条基导致 `df_fit = 3.0` vs R `8.0`，以上两项平滑自由度计费差异明确留作 **Phase 1（WP-1.1）** 重点打磨项。
- **验收标准**：
  - [x] `test_wp05_r_alignment_matrix.py` 29 项 Live R 对齐与边界测试全部通过（`29 passed, 0 skipped`）；
  - [x] 16 核心分布全部收敛、`|dDev| <= 1e-2`（其中 12 个严格族 `<= 1e-3`）、`df_fit` 零偏差、`weights`/`vcov`/`rvcov`/`offset`/`pb` 全项对齐 R 4.6.0。

---

### Phase 1（30–60 天，P1）：v0.1 MVP 打包、统一 API 体验与公开基准发布

#### WP-1.1：用户级 API 统一（Formula DSL 与 Scikit-Learn 风格双向封装）
- **核心任务**（已批准实施范围）：
  1. 规范化 `gamlss(formula=..., sigma_formula=..., nu_formula=..., tau_formula=..., family=..., data=...)` 主入口（支持字典形态多参数公式与 `pandas.DataFrame` 零预加载兼容），统一平滑器写法（`pb(x)`, `ps(x)`, `cs(x)`, `re(group)`, `offset(...)`）与预测接口 `predict(model, newdata=..., what="mu", type="response")`（确保 `newdata` 与 `DataFrame` 仅基于已保存状态重建基函数、含 `offset()` link 预测且零数据泄漏）。
  2. 对齐 `cs(x, df=...)` 与 `ps(x, df=...)` 加权 `df_target` 自由度计费；打通 `re(group)` 完整 7 项准入能力链（解析、基函数、惩罚、`lambda_edf`、拟合、JSON 序列化/`newdata` 未见分组 fail-closed 预测、Live R `random()` 对照）并纳入 `ADMITTED_SMOOTHERS`。
  3. 落地/完善 `OmniLSSRegressor`（保留 `GAMLSSRegressor` 兼容别名，严格遵守 `scikit-learn` `BaseEstimator`/`clone`/`Pipeline`/`GridSearchCV` 契约，支持 `fit`/`predict`/`predict_mean`/`predict_params`/`predict_dist`/`predict_quantiles`/`score`/`summary`/`save`/`load`）。
  4. 提供清晰的 `summary(model)`（含对齐表格 `SummaryResult.__str__` 与列名）、`coef(model)`、`fitted(model)`、`residuals(model)`、`AIC(model)` / `GAIC(model)` 输出体验。

#### WP-1.2：诊断工具包与交互式可视化完善
- **核心任务**：
  1. 补全经典 `plot(model)` 4 合 1 诊断面板（残差 vs 拟合值、残差 vs 索引、密度核估计、正态 Q-Q 图）。
  2. 完善多分组/多参数去趋势 `worm_plot`（含 95% 置信包络带与分组特征识别）及 `centiles`（分位生长曲线 / 参考区间图）。
  3. 增加基于 `df`/`GAIC` 惩罚比较与似然比检验的 `LR.test` / 模型对比工具。

#### WP-1.3：自定义分布与自定义平滑器开发者指南及扩展接口
- **核心任务**：
  1. 定义精简透明的 JAX-First 分布扩展基类/注册协议（仅需提供 `log_prob` 即可通过 JAX AD 自动生成一/二阶导数及 Fisher/观测 Hessian，并允许按需覆盖解析导数）。
  2. 编写端到端示例与单元测试验证“用户 20 行代码定义全新 2–4 参自定义分布即可直接运行 `RS`/`CG`/批量 `vmap`/Newton”。

#### WP-1.4：R `gamlss` 对比性能 & 精度 Benchmark 报告 + v0.1 PyPI 预发布准备
- **核心任务**：
  1. 建立标准化 Benchmark 脚本：单模型大图景（CPU & GPU，对比 R `gamlss`、纯 NumPy 后端与 JAX 编译态 JIT）、大规模面板批量拟合（`vmap` 1000+ 组时间序列/保险分组对比 R `for` 循环）。
  2. 清理冗余开发期脚本与历史占位文档，确保 `coverage` / `contract_freeze` / 全部 pytest 测试全绿，完成 v0.1 Release Candidate 打包、README 重写与完整 API 文档构建。

---

### Phase 2（60–90 天，P2）：建立 JAX 原生技术护城河与高价值垂直行业样板间

> **战略核心**：避免与 R `gamlss` 拼“几百个冷门长尾分布数量”，也避免与 `Liesel` 拼纯粹手写 MCMC 图语法。OmniLSS 的独特护城河是 **“极速可批量向量化 (`vmap`/`scan`) 的频率派分布回归 + 无缝平滑演化至可微深度分布网络（Deep GAMLSS）与端到端 JAX 贝叶斯校准”**。

#### WP-2.1：大规模批量 GAMLSS 引擎（`vmap` / `scan` 面板与分层批量引擎）
- 深化 `batch_jax_rs_fit`：统一异构平滑惩罚项、暖启动路径追踪与固定形状分组桶（Bucketed Compilation），面向 **万级时空/门店/保单队列** 提供毫秒级吞吐能力，这是 R 单线程解释器完全无法企及的护城河。

#### WP-2.2：Deep GAMLSS 生产级强化（Flax / Optax 架构与结构化加性混合模型）
- 推进结构化加性神经网络（Structured Additive Neural Network / Wide & Deep GAMLSS）：允许一部分协变量保持可解释参数项 / `pb()` 平滑项（满足监管可解释性），同时允许非线性/高维表征走 Flax MLP/ResNet 分支共同输出分布参数 $(\mu, \sigma, \nu, \tau)$，并实现稳健的两阶段预热初始化。

#### WP-2.3：JAX 生态贝叶斯桥接（NumPyro / BlackJAX 一键转换）
- 利用 Phase 0 校准好的精确对数似然、平滑高斯先验矩阵 $\lambda S$ 与 RS 极大似然/REML 解作为冷启动 MAP / Laplace 近似初始化器，提供 `to_numpyro_model()` / 采样导出原型，打通“先极速频率派探索调参、关键参数再用 NUTS 精细量化后验不确定性”的工程闭环。

#### WP-2.4：高价值垂直行业实战案例与开源/学术推广资产
- 结合 OmniLSS 现有强项分布（零膨胀/混合/偏态正分布 `ZAGA`/`ZAIG`/`BEINF`/`NBI`/`GA`，分位生长曲线族 `BCT`/`BCPE`/`LMS`），打磨 2 个端到端 Showcase：
  1. **精算与风控（保险频率-严重度 Tweedie/ZAGA/NBI 联合建模与分保/尾部 VaR-ES 测算）**；
  2. **医疗生长曲线与新能源/金融极值预测（BCT/BCPE 年龄分位数曲线 & 批处理风电/光伏概率负荷预测）**。
- 整理方法论与 Benchmark 数据，启动 **JOSS（Journal of Open Source Software）论文** 写作准备，确立开源技术品牌、企业级咨询与 Open-Core 高级并行调度能力变现路径。

---

## 三、 开发推进追踪表（Progress Log）

| 工作包 | 所属阶段 | 状态 | 核心指标 / 关键产出验证 |
|---|---|---|---|
| **WP-0.1** | Phase 0 | `[x]` 已完成 | 平滑 GCV/REML/PB-ML/IRLS 权重与联合 EDF 修复并对齐 R `gamlss`（`test_wp01_smooth_math_fixes.py` 等 13 套平滑测试全过） |
| **WP-0.2** | Phase 0 | `[x]` 已完成 | 向量化分位数残差（含 `Mixed`/`BI(bd>1)`/`randomized`）、Worm Plot 与 JAX `vcov`/`rvcov` 夹心矩阵（`test_wp02_residuals_vcov.py` 等 5 套测试全过） |
| **WP-0.3** | Phase 0 | `[x]` 已完成 | Link/PO 护栏、消除 JAX `jax_rs_fit_core`/batch 重编译、GA `hess_sigma` 修复、`DeepGAMLSS` 状态/PRNG 修复（`test_wp03_stability_and_jax_cache.py` 等 7 套测试全过） |
| **WP-0.4** | Phase 0 | `[x]` 已完成 | PEP 562 懒加载、零代价 x64、懒能力注册表与 extras 拆包；`import omnilss` 耗时降至 **0.0594s**（`-X importtime` `15.8ms`），消除 `DropAddStepGAIC` 循环导入与子模块遮蔽 |
| **WP-0.5** | Phase 0 | `[x]` 已完成 | 补齐端到端 `offset(...)` 拟合/预测与检验，构建 16 分布 + `weights`/`vcov`/`rvcov`/`offset`/`pb,ps,cs` Live R 4.6.0 对齐矩阵（`test_wp05_r_alignment_matrix.py` 29/29 全过） |
| **WP-1.1** | Phase 1 | `[x]` 已完成 | 统一 `gamlss` 多参数/字典公式与 DataFrame 预测、`ps`/`cs` EDF 对齐、`re(group)` 7 项能力准入、`OmniLSSRegressor` sklearn 全套契约与 `SummaryResult` 对齐排版（18 套测试 `367 passed, 0 skipped`） |
| **WP-1.2** | Phase 1 | `[x]` 已完成 | 4 合 1 `plot()` 诊断面板、`Mixed`/`BI(bd>1)` 随机分位残差、多分组/因子与三次趋势 `worm_plot`、`plot_centiles` 生长曲线、`LR_test` & `compare_models`（9 套 `253 passed, 0 failed`） |
| **WP-1.3** | Phase 1 | `[x]` 已完成 | JAX-First `CustomFamily`/`JAXDistribution`/`make_custom_family`（`RS`/`CG`/`MIXED`/`RS_JAX`/`JOINT`/`vmap` 全通）、`register_smoother` 扩展协议与双语教程（11 套 `156 passed, 0 failed`） |
| **WP-1.4** | Phase 1 | `[x]` 已完成 | R vs OmniLSS CPU/GPU/Batch Benchmark 报告与 v0.1 发布包（实测基准报告、双语文档/README/API 指南重构与 0.4.0 离线构包验收） |
| **WP-2.1** | Phase 2 | `[x]` 已完成 | 万级队列 `vmap` 批量平滑与加性 GAMLSS 引擎（惩罚 IRLS / 固定形状分桶 / 分块 `scan` / `vmap(scan)` 暖启动路径与 `fit_panel_gamlss`） |
| **WP-2.2** | Phase 2 | `[x]` 已完成 | 可解释平滑器 + 神经网络混合 Deep GAMLSS（`TabularResNet`、`WideDeepGAMLSS` 两阶段热启动、正交正则与多家族验证） |
| **WP-2.3** | Phase 2 | `[x]` 已完成 | NumPyro / BlackJAX Laplace 热启动贝叶斯桥接（平滑 GMRF 先验、纯 JAX 预条件 HMC 与双引擎导出接口） |
| **WP-2.4** | Phase 2 | `[x]` 已完成 | 精算定价与医疗生长曲线/能源预测行业方案 & JOSS 论文草稿（2 个端到端行业样板、双语指南、Open-Core 路线与完整 JOSS 手稿/文献库） |

---

## 四、 Phase 0（WP-0.1 ~ WP-0.5）实测对比与验证记录

### 1. 核心问题修复前后实测对比（CPU float64 / R 4.6.0 参考）

| 检查项 | 审计前基线（Before） | 修复后实测（After） | 验证来源 |
|---|---|---|---|
| `import omnilss` 冷/温启动耗时 | 温启动 `2.597s` / 冷启动 `30.98s`（`-X importtime` `2209.8ms`，预加载 `jax`/`scipy.stats`/`pandas`/146 族 AST） | 子进程总耗时 **`0.0594s`**（`-X importtime` **`15.8ms`**，提速 >139x），`jax`/`scipy.stats`/`pandas` 零预加载 | `test_wp04_import_perf_and_precision.py` & `-X importtime` |
| `jax_rs_fit_core` 连续 4 次同形调用 (`n=500, p=2, NO`) | `[1.5268, 0.2495, 0.3246, 0.2389]` s（每次重编译） | `[0.3985, 0.0013, 0.0013, 0.0011]` s（热调用提速 ~217x，缓存复用 `cache_size == 1`） | `test_wp03_stability_and_jax_cache.py` & benchmark probe |
| `smoothers/reml.py` (`noisy sine, n=150`) | `lambda = 1.00e-06`（触及搜索下界） | `lambda = 8.1479`（Wood 2011 exact REML = `-170.2610`，非下界退化） | `test_wp01_smooth_math_fixes.py` |
| `_fast_gcv` (`noisy sine, n=150`) | `lambda = 3.381e-2, edf = 19.49` / `0.0, edf = 23.00` | `lambda = 23.0273, edf = 6.4457`（与直接计算 `compute_gcv_score` `< 1e-5` 一致） | `test_wp01_smooth_math_fixes.py` |
| `BEINF` 混合分布分位数残差 | `mean = -0.761, max = 0.063, frac<=0 = 0.950` | `mean = -0.0242, max = 1.2816, frac<=0 = 0.54`（`randomized=True` 通过 KS 正态检验） | `test_wp02_residuals_vcov.py` |
| `vcov` vs `rvcov` (`NO, n=150`) | `np.allclose(vcov(m), rvcov(m)) == True` | `vcov_se = [0.07492, 0.12955, 0.05774]` vs `rvcov_se = [0.07823, 0.14556, 0.05714]`（`equal: False`，对齐 R `vcov`/`rvcov` SE `< 2e-2` / `< 3e-2`） | `test_wp02_residuals_vcov.py` |
| `offset(...)` 公式支持 (`y ~ x + offset(off)`) | `ValueError: missing variable 'offset'`，`rs_fit` 硬编码 `offset=None` | `NO`/`PO(log(exposure))`/`GA` 偏差与系数 `< 1e-3`、SE `< 1e-3`、`predict` `< 1e-4` 对齐 R 4.6.0；`RS_JAX` 快速失败 | `test_wp05_r_alignment_matrix.py` |
| 16 核心分布族 + 权重 + 平滑器 R 4.6.0 对齐 | 仅少数分散单测对照 | 16 族全部收敛（Deviance 12 族 `<= 1e-3`、4 族 `<= 4e-4`），`weights` `vcov`/`rvcov` 相对误差 `<= 1e-3`，`pb`/`ps`/`cs` 曲线相关 `>= 0.995` | `test_wp05_r_alignment_matrix.py` |
| 极端数值护栏 | `log_inverse(800)=inf`, `grad(logit_inverse)(-800)=nan`, `PO.hess_mu(0, 1)=-0.0` | `log_inverse(800)=1.0142e304`, `grad(logit_inverse)(-800)=0.0`, `PO.hess_mu(0, 1)=-1.0` | `test_wp03_stability_and_jax_cache.py` |
| `DeepGAMLSS(dropout_rate=0.2, use_batch_norm=True)` | `InvalidRngError` 崩溃，共享层忽略 `use_batch_norm` | `shared_layers=False/True` 均正常训练、早停并输出有限预测参数 | `test_wp03_stability_and_jax_cache.py` |

### 2. 测试集与工具链门禁实测结果（Phase 0 结项基线）

- **WP-0.1 ~ WP-0.5 核心验证与操作接口测试套**：
  - `test_wp04_import_perf_and_precision.py`、`test_wp05_r_alignment_matrix.py`、`test_operations.py`、`test_p3_contracts.py`、`test_r_consistency_gamlss_step_calib.py`：**`234 passed, 0 skipped, 0 failed`**（exit code `0`）。
- **分层收集门禁（`tools/tiered_collection.py --mode collect --strict-skips`）**：4 层合计 **`collected=5976`**（`omnilss=5930`, `omnilss-server=11`, `omnilss-pro=25`, `benchmarks=10`），`errors=0, skipped=0, failed=0`。
- **仓库 Provenance 与契约门禁（全部 exit code `0`）**：
  - `tools/generate_symbol_coverage.py --check` (`OK`, `R exports: 1080`, `surface matched: 1039`, `missing: 41`, `family-linked: 531`)
  - `tools/coverage_diff_report.py` (`OK`, `new: 0`, `resolved: 0`)
  - `tools/milestone_manifest.py --check` (`OK`, `environment_pinned=True`, 含 `--require-r` 与 `--verify-coverage` 更新后的 `docs/development/milestone-manifest-m0.json`)
  - `tools/contract_freeze.py --check` (`OK`)
  - `tools/ondil_contract_scan.py --check` (`families=22, order_mismatches=0, support_mismatches=0`)

---

## 五、 Phase 1（WP-1.1）实测与验收记录

1. **Formula DSL 与 `DataFrame` / `offset()` 统一入口**：
   - `gamlss()` 新增一等参数 `nu_formula`、`tau_formula` 与字典形态多参数 `formula={"mu": ..., "sigma": ..., "nu": ..., "tau": ...}`（保留 `parameter_formulas` 优先级并检测显式冲突）；
   - 通过无 `pandas` 启动依赖的 `_normalize_data_mapping` / `_normalize_newdata` 打通 `pandas.DataFrame` 训练与预测（覆盖 `predict`、`model.predict`、`predict_params`、`predict_response`、`predict_quantiles`），并修复 `predict_response(..., type="link")` 遗漏 `offset(...)` 以及 `fit_intercept=False` 截距标志硬编码缺陷。
2. **平滑器自由度对齐与 `re(group)` 完整 7 项准入**：
   - `ps(x, df=5)` 在 `df_target` 模式下随 IRLS 有效工作权重重解 $\lambda$，与 Live R 4.6.0 `df_fit` 对齐（偏差 `< 0.2`，曲线相关 `> 0.995`）；`cs(x, df=5)` 修复单列 EDF 计费（与 R 偏差 `<= 1.5`）；
   - `re(group)` / `s(group, bs='re')` 打通解析、one-hot 基函数、单位脊惩罚、`lambda_edf`、拟合、JSON 序列化/`newdata` 未见分组 fail-closed（`PredictionSchemaError(code="unseen_re_levels")`）及 Live R `random()` 对照（曲线相关 `> 0.995`，`df_fit` 偏差 `<= 1.5`，`g_dev` 偏差 `<= 3.0`），正式纳入 `ADMITTED_SMOOTHERS`。
3. **Scikit-Learn 兼容封装（`OmniLSSRegressor` / `GAMLSSRegressor`）与输出体验**：
   - 修复 `DataFrame` 列名丢失、`method`/`algorithm` 对齐与 `__init__` 变参破坏 `clone()` 问题，完整支持 `sklearn.base.clone`、`Pipeline`、`GridSearchCV`、`cross_val_score`、`sample_weight`、`predict_dist`、`predict_quantiles`、`score`、`summary` 及无 pickle ZIP+JSON `save`/`load`；
   - `SummaryResult` 新增对齐表格 `__str__()`、列名解析与 `to_dict()`，向量化双边 $p$ 值计算，`GAMLSSModel` 补充 `.coef()` / `.fitted()` 访问器；`import omnilss` 仍零预加载 `sklearn`/`jax`/`pandas`。
4. **测试与门禁结果**：
   - WP-1.1 专项及核心回归 18 套测试（含 `test_wp11_unified_api.py`、`test_v01_public_api.py`、`test_operations.py`、`test_prediction*`、`test_smooth*`、`test_wp01`~`test_wp05`、`test_p3_contracts.py`）：**`367 passed, 0 skipped, 0 failed`**（exit code `0`）；
   - 4 层收集门禁（`tools/tiered_collection.py --mode collect --strict-skips`）：**`collected=5986`**（`omnilss=5940`, `omnilss-server=11`, `omnilss-pro=25`, `benchmarks=10`），`errors=0, skipped=0, failed=0`。

---

## 六、 Phase 1（WP-1.2）实测与验收记录

1. **4 合 1 诊断面板与向量化随机分位残差**：
   - `omnilss/src/omnilss/plot.py` 新增经典 2x2 `plot()` 诊断图（Residuals vs Fitted、Residuals vs Index/`xvar`、Kernel Density vs `N(0, 1)`、Normal Q-Q 含 Filliben $r$ 统计注释框）并在 `GAMLSSModel.plot()` 暴露快捷方法；
   - `qq_stats`、`rqres_plot`、`worm_plot_data` 全量切换为向量化 `scipy.special.ndtri`/`ndtr`，`_draw_one_rqres` 对 `discrete`/`mixed` 族统一复用 `_build_rqres_callable`（全面覆盖 `PO`、`BI(bd>1)` 与 `BEINF` 零一原子点质量），`plot_diagnostics` 新增 `randomized`、`seed`、字符串列名 `xvar` 与有限值联合掩码对齐。
2. **多分组 / 因子 Worm Plot 增强与生长曲线可视化**：
   - `omnilss/src/omnilss/worm_plot.py` 扩展 `WormPlotData` 增加 `cubic_coeffs`、`outside_fraction` 与 van Buuren & Fredriks (2001) 三次回归形态诊断 `diagnostics`；`wp_data`/`wp`/`wp_interactive`（含 `GAMLSSModel.worm_plot()`）支持连续变量分位数切分、分类因子按水平分组、字符串列名查找与随机化残差叠加三次拟合曲线；
   - `omnilss/src/omnilss/centilesPLOT.py` 新增 `plot_centiles()`（及 `GAMLSSModel.plot_centiles()`）与交互式 `plot_centiles_interactive()`，顶层 `omnilss/__init__.py` 懒导出 `plot`、`worm_plot`、`worm_plot_interactive`、`plot_centiles`、`plot_centiles_interactive`、`LR_test` 并保持零预加载。
3. **似然比检验与多模型对比增强**：
   - `LR_test_12_06_2013.py` 切换至 `scipy.special.gammaincc`，增加 `1e-9` 浮点误差护栏、`to_dict()` 与格式化 `__str__()`；
   - `MODEL_comparison.py` 增强 `compare_models()` 与 `gaic_weights()`（支持 `k`、`names`、`sort_by`、`gaic`/`delta_gaic`/`weight`、`to_dict()`、`to_dataframe()` 与对齐表格 `__str__()`）。
4. **测试与门禁结果**：
   - `test_wp12_diagnostics_and_viz.py`（6/6 全过，含 Live R 4.6.0 `LR.test` 数值对齐与子进程懒导入校验）、`test_r_consistency_gamlss_diagnostics_b1.py` + `test_wp02_residuals_vcov.py` + `test_wp04_import_perf_and_precision.py`（15 passed）、`test_worm_plot.py` + `test_diagnostics.py` + `test_diagnostics_simple.py`（`MPLBACKEND=Agg`，35 passed，3 optional `plotly` skipped）、`test_operations.py`（188 passed）、`test_p3_contracts.py`（9 passed）：合计 **`253 passed, 0 failed`**（`3 skipped` 为可选依赖 `plotly`）；
   - 4 层收集门禁（`tools/tiered_collection.py --mode collect --strict-skips`）：**`collected=5992`**（`omnilss=5946`, `omnilss-server=11`, `omnilss-pro=25`, `benchmarks=10`），`errors=0, skipped=0, failed=0`；`milestone_manifest.py --check`、`generate_symbol_coverage.py --check` 与 `contract_freeze.py --check` 全部通过（exit code `0`）。

---

## 七、 Phase 1（WP-1.3）实测与验收记录

1. **JAX-First 自定义分布协议与全求解器打通**：
   - 新增 [omnilss/src/omnilss/custom_family.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/custom_family.py)：提供不改写冻结 `FamilyDefinition` 17 字段的 `CustomFamily(FamilyDefinition)`、极简声明式基类 `JAXDistribution`、函数式工厂 `make_custom_family` 与双注册协同函数 `register_family` / `unregister_family`；支持 `hessian_mode`（`clamped` / `scoring` / `observed`）、解析 `score_overrides` / `hessian_overrides`、可选 `cdf`/`quantile`/`sample` 与 `init_fn(y)`，并通过 `jax.jit(jax.vmap(...))` + 0D 标量直通同时兼顾 NumPy IRLS 速度与 `cg_derivatives` 嵌套 AD 微分；
   - 在 `distribution_registry.py`、`algorithms/jax_family_specs.py`（`family_to_jax_spec` / `register_jax_spec`）、`algorithms/jax_rs_integration.py`（允许自定义 JAX 分布走 `RS_JAX`）、`algorithms/jax_rs_batch.py`（`batch_jax_rs_fit` 原生接纳 `FamilyDefinition` / `CustomFamily`）、`_fitting_init.py`（接入 `init_fn(y)`、identity/log/logit 初值护栏及修复自定义族 `_initial_sigma` 零残差坍缩），以及修复 `core/lbfgs_optimizer.py` 中 `LBFGSOptimizer.optimize` 遗留的 `value_fn` 误引用。
2. **自定义惩罚平滑器协议（`register_smoother`）**：
   - 新增 [omnilss/src/omnilss/custom_smoother.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/custom_smoother.py)（`CustomSmootherSpec`、`register_smoother`、`unregister_smoother`、`list_custom_smoothers`，禁止覆盖内置保留名）；
   - 在不改写冻结 `ADMITTED_SMOOTHERS` 的前提下打通 `smoother_admission.py`、`formula_parser.py`、`smooth_fitting.py`（支持 `df_target`、GCV、REML 与固定 `lambda_`）及 `prediction.py`（基于已保存状态重建预测基函数），同时保持未准入内置平滑器（如 `lo`、`te`）继续 fail-closed。
3. **顶层懒导出与中英文开发者指南**：
   - `omnilss/__init__.py` 新增 10 个扩展 API 懒导出项（`CustomFamily`、`JAXDistribution`、`make_custom_family`、`register_family`、`unregister_family`、`family_to_jax_spec`、`CustomSmootherSpec`、`register_smoother`、`unregister_smoother`、`list_custom_smoothers`），保持 `import omnilss` 零预加载 `jax`/`scipy.stats`/`pandas`/`matplotlib`/`sklearn`；
   - 新增 [docs/tutorials/tutorial-custom-extensions.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/docs/tutorials/tutorial-custom-extensions.md) 与 [docs/tutorials/tutorial-custom-extensions_cn.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/docs/tutorials/tutorial-custom-extensions_cn.md)。
4. **测试与门禁结果**：
   - 新增 [omnilss/tests/test_wp13_custom_extensions.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/tests/test_wp13_custom_extensions.py) + `test_wp03_stability_and_jax_cache.py`：**`10 passed, 0 failed`**（验证 2 参 `CustomNormal` 在 `RS` / `CG(full_hessian)` / `CG(irls_cross)` / `MIXED` / `RS_JAX` / `JOINT` 均精确对齐 `NO()` `g_dev=223.5242` 且 `LBFGS` 正常输出、`CustomLaplace` `batch_jax_rs_fit` `K=12` `jax.vmap` 批量拟合、3 参 Student-t 与 4 参 SHASH 自定义族、自定义 Fourier 平滑器 `df`/`GCV` + `newdata` 预测及子进程懒导入）；
   - 其余 9 套回归与契约测试（`test_ad_family_closure.py`、`test_jax_rs_core.py`、`test_jax_rs_batch.py`、`test_smoother_admission.py`、`test_smooth_fitting.py`、`test_prediction.py`、`test_wp04_import_perf_and_precision.py`、`test_p3_contracts.py`、`test_wp11_unified_api.py`）：**`146 passed, 5 skipped, 0 failed`**（共 11 套 **`156 passed, 0 failed`**，5 个跳测为原 JAX/batch 套件中的预设条件跳测）；
   - 4 层收集门禁（`tools/tiered_collection.py --mode collect --strict-skips`）：**`collected=5997`**（`omnilss=5951`, `omnilss-server=11`, `omnilss-pro=25`, `benchmarks=10`），`errors=0, skipped=0, failed=0`；`milestone_manifest.py --check`、`generate_symbol_coverage.py --check` 与 `contract_freeze.py --check` 全部通过（exit code `0`）。

---

## 八、 Phase 1（WP-1.4）实测与验收记录

1. **R `gamlss` vs OmniLSS 实测基准套件与报告**：
   - 新增 [benchmarks/wp14_r_vs_omnilss_benchmark.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/benchmarks/wp14_r_vs_omnilss_benchmark.py)，产出 [docs/benchmarks/wp14-r-vs-omnilss-benchmark.json](https://github.com/dongfangzhizhu/OmniLSS/blob/main/docs/benchmarks/wp14-r-vs-omnilss-benchmark.json) 与 [docs/benchmarks/wp14-r-vs-omnilss-benchmark.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/docs/benchmarks/wp14-r-vs-omnilss-benchmark.md)；
   - 环境：`Windows-10-10.0.26300-SP0`，Intel 20 逻辑核，Python `3.10.19` / NumPy `2.2.6` / SciPy `1.15.3` / JAX `0.6.2`（CPU `TFRT_CPU_0`），`R version 4.6.0 (2026-04-24 ucrt)` / `gamlss 5.5.0`；
   - Track A（单模型 `y ~ x1 + x2`）：在 `n=20000` 上，`NO`（RS `2.28x` / `RS_JAX` warm `6.37x`，`|dDev|=4.72e-05`）、`GA`（`RS_JAX` warm `6.93x`，`|dDev|=1.39e-05`）、`PO`（`RS_JAX` warm `1.29x`，RS `|dDev|=3.25e-05`）、`WEI`（RS `2.02x` / `RS_JAX` warm `17.93x`，RS `|dDev|=1.67e-05`）；`TF` 3 参族 RS 与 R 对齐（`|dDev|=2.16e-04 / 4.54e-05 / 1.38e-04`），同时如实标注实验性 `RS_JAX` 单内步默认配置在 `TF` 上的偏差；
   - Track B（面板批量 `batch_jax_rs_fit` `jax.vmap` vs R `for`-loop，`panel_n=100`）：`NO` 在 `K=100/500/1000` 达 `1,803.8 / 2,022.3 / 1,960.9 models/s`（**`5.0x / 5.1x / 4.9x`** 加速，`mean |dDev| <= 2.48e-05`）；`GA` 在 `K=100/500/1000` 达 `1,500.0 / 1,821.7 / 1,837.8 models/s`（**`5.7x / 6.7x / 6.7x`** 加速，`mean |dDev| <= 2.49e-05`）。
2. **双语 README / PyPI 首页 / API 文档与发布验收同步**：
   - 新增 [docs/api/user-api.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/docs/api/user-api.md) 与 [docs/api/user-api_cn.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/docs/api/user-api_cn.md)；
   - 重构根级 [README.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/README.md)、[README_cn.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/README_cn.md) 与包级 [omnilss/README.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/README.md)、[omnilss/README_cn.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/README_cn.md)（清除过时的 "80+ Distribution Families" 与 "30-day stabilization" 描述，统一 146/22 分布矩阵与 0.06s 懒启动）；
   - 同步更新 `docs/index.md`、`docs/index_cn.md`（修复失效的 `benchmarks/device-method-selection.md` 链接）、`mkdocs.yml`、`CHANGELOG.md`、`CHANGELOG_cn.md` 与 `docs/release/v0.1-acceptance.md`（第 14–15 项）。
3. **离线构包与元数据校验**：
   - `python -m build --no-isolation` 产出 `omnilss-0.4.0.tar.gz` 与 `omnilss-0.4.0-py3-none-any.whl`（327 个条目，确认包含 `omnilss/py.typed`、`omnilss/custom_family.py`、`omnilss/custom_smoother.py`），`twine check` 均 `PASSED`，构包临时目录已清理。
4. **测试与门禁结果**：
   - 新增 [omnilss/tests/test_wp14_benchmark_and_release.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/tests/test_wp14_benchmark_and_release.py) 联跑 `test_v01_public_api.py`、`test_wp04_import_perf_and_precision.py`、`test_p3_contracts.py`、`test_e02_release_blockers.py`：**`26 passed, 0 failed`**；
   - 子项目实跑（`tools/tiered_collection.py --tier omnilss-server --tier omnilss-pro --mode run`）：`omnilss-server=11`、`omnilss-pro=25`（`errors=0, failed=0, skipped=1, result: OK`）；
   - 4 层收集门禁（`tools/tiered_collection.py --mode collect --strict-skips`）：**`collected=6001`**（`omnilss=5955`, `omnilss-server=11`, `omnilss-pro=25`, `benchmarks=10`），`errors=0, skipped=0, failed=0`；`milestone_manifest.py --check`、`generate_symbol_coverage.py --check`（R exports 1080 / matched 1039 / missing 41）、`coverage_diff_report.py`、`contract_freeze.py --check` 与 `highfreq_family_freeze.py --check` 全部 `result: OK`（exit code `0`）。

---

## 九、 Phase 2（WP-2.1）实测与验收记录

1. **惩罚 IRLS 内核与零权重填充掩码（[omnilss/src/omnilss/algorithms/jax_rs_core.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/jax_rs_core.py)）**：
   - 保持现有 7 字段 `JaxRSResult` 与 `_COMPILED_RS_KERNELS` 6 元组缓存键不变的前提下，改造 `_default_init_etas(..., obs_weights=...)` 及最终 `betas`/`eta_clip_ratio` 按 `obs_weights > 0` 掩码归零尾部填充观测；
   - 新增 `_irls_step_penalized_inline`（求解 $(X^\top W X + P_k + \text{ridge}\,I)\beta = X^\top W z$）、`_compute_penalized_edf`、`PenalizedJaxRSResult` 与 `jax_rs_fit_penalized_core`（支持惩罚偏差递减步长回溯，并同步通过可选 `penalties` 参数接入 `jax_rs_fit_core`）。
2. **分桶编译、异构惩罚 `vmap`、分块 `lax.scan` 与暖启动平滑路径（[omnilss/src/omnilss/algorithms/jax_rs_batch.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/jax_rs_batch.py)）**：
   - 将 `_get_compiled_batch_kernel` 升级为动态接收 `init_etas_batch`，确保冷/暖启动复用同一 XLA 编译条目；新增 `_get_compiled_penalized_batch_kernel` 支持同批 `jax.vmap` 内各模型独立异构平滑惩罚矩阵 $P_{i,k}$；
   - 新增分块 `jax.lax.scan` 调度（`chunk_size` 控制显存/编译上限）；
   - 新增 `batch_jax_rs_fit_bucketed`（`BucketedBatchStats`、默认 2 的幂次填充桶 `(16, 32, ..., 8192)`、`y_i[0]` 同支撑集安全填充 + 零权重屏蔽，并将完整观测切片返回）；
   - 新增 `batch_jax_rs_lambda_path`（`BatchLambdaPathResult`），以单个 `jax.vmap(jax.lax.scan)` 图按降序 $\lambda$ 网格前向暖启动求整条正则化路径，支持 XLA 内置 `GCV` / `AIC` / `BIC` / `GAIC` 选择。
3. **高层面板与分组公式引擎 & 顶层懒导出（[omnilss/src/omnilss/algorithms/panel_batch.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/panel_batch.py)、`jax_rs_integration.py`、`__init__.py`）**：
   - 新增 `fit_panel_gamlss` 与 `PanelBatchResult`（`summary()`、`to_records()`、`to_dict()`、`get_group()`、`predict_params()`），原生支持长表 `group_col` 与分组字典列表、基于 `SciPy BSpline.design_matrix` 的高效 B 样条、`pb()`/`ps()`/`s()`、`warm_start="global"` 池化热启动，以及 WP-1.3 `JAXDistribution` 自定义分布族；
   - 将 `gamlss_rs_jax_batch` 升级为通过共享冷启动准备与 `batch_jax_rs_fit_bucketed` 的真正批量 `vmap` 路径（`k_models > 1` 零逐模型回调）；
   - 在 `omnilss/__init__.py` 新增 9 个 WP-2.1 懒导出符号并保持 `import omnilss` 零 `jax`/`pandas` 预加载。
4. **万级面板基准（[benchmarks/wp21_panel_scale_benchmark.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/benchmarks/wp21_panel_scale_benchmark.py) -> [docs/benchmarks/wp21-panel-scale-benchmark.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/docs/benchmarks/wp21-panel-scale-benchmark.md)）**：
   - **Scenario 1（定长分块 `vmap`，`chunk_size=512`, `n=50`, CPU）**：`NO`（`K=10,000`）稳态 **`3.3493s` / `2,985.7 models/s`**（`100.0%` 收敛）；`GA`（`K=10,000`）稳态 **`4.1020s` / `2,437.8 models/s`**（`100.0%` 收敛）；
   - **Scenario 2（变长分桶编译，`K=2,000`, $n_g \sim \text{Uniform}(20, 220)$）**：4 个固定桶 `[32, 64, 128, 256]`，`NO` 填充效率 **`70.3%`**、稳态 **`0.8665s` / `2,308.2 models/s`**；`GA` 填充效率 **`70.6%`**、稳态 **`1.1001s` / `1,818.0 models/s`**（均为 `100.0%` 收敛）；
   - **Scenario 3（惩罚 `pb(t)` 12 列基 + `vmap(scan)` 6 点 GCV 路径）**：`K=1,000` 组（合计 **`6,000`** 次惩罚 GAMLSS 拟合）稳态 **`1.3244s`**（**`755.0 groups/s` / `4,530.3 fits/s`**，`100.0%` 收敛）。
5. **测试与门禁结果**：
   - 新增 [omnilss/tests/test_wp21_batch_panel_engine.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/tests/test_wp21_batch_panel_engine.py)（9 项，含 10,000 模型分块测试、变长分桶、异构惩罚、`vmap(scan)` $\lambda$ 路径、长表 `fit_panel_gamlss` + 自定义族及懒加载子进程校验）联跑 `test_wp03` / `test_jax_rs_core` / `test_jax_rs_batch` / `test_wp04` / `test_wp13` / `test_p3_contracts`：**`90 passed, 5 skipped, 0 failed`**（5 个跳测为 `test_jax_rs_core.py` 既定条件跳过）；
   - 子项目实跑（`tools/tiered_collection.py --tier omnilss-server --tier omnilss-pro --mode run`）：`omnilss-server=11`、`omnilss-pro=25`（`errors=0, failed=0, skipped=1, result: OK`）；
   - 4 层收集门禁（`tools/tiered_collection.py --mode collect --strict-skips`）：**`collected=6010`**（`omnilss=5964`, `omnilss-server=11`, `omnilss-pro=25`, `benchmarks=10`），`errors=0, skipped=0, failed=0`；`milestone_manifest.py --check`、`generate_symbol_coverage.py --check`、`coverage_diff_report.py`、`contract_freeze.py --check` 与 `highfreq_family_freeze.py --check` 全部 `result: OK`（exit code `0`）。

---

## 十、 Phase 2（WP-2.2）实测与验收记录

1. **生产级 Deep GAMLSS 主干与优化器加固（[omnilss/src/omnilss/deep/deep_gamlss.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/deep/deep_gamlss.py)）**：
   - 新增基于预归一化残差结构的 `TabularResNetBlock` 与 `TabularResNet`（支持 `zero_init_output`、`include_output_head` 与 `LayerNorm`/`Dropout`）；抽取共享链接边界裁剪 `_safe_clip_eta_for_family` 与激活函数解析 `_resolve_activation`；
   - 在保持 100% 向后兼容的前提下，扩展 `DeepGAMLSS(backbone="mlp"|"resnet")` 与 `fit_deep_gamlss`（支持加权负对数似然 `weights`、AdamW `weight_decay`、余弦学习率调度，以及在早停验证集上自动恢复真实最优检查点 `restore_best_weights`）。
2. **结构化加性混合神经网络 Wide & Deep GAMLSS（[omnilss/src/omnilss/deep/wide_deep.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/deep/wide_deep.py)）**：
   - 新增 Flax 模块 `WideDeepGAMLSS`：宽分支承担线性可解释项与 penalized `pb()`/`ps()`/`s()` B 样条平滑项（由 `wide_{param}` 参数向量与平滑二次惩罚矩阵显式控制），深分支采用独立或共享主干的 `TabularResNet`/`MLP` 并支持输出头零初始化；
   - 新增 `fit_wide_deep_gamlss`、`predict_wide_deep_gamlss` 与 `WideDeepGAMLSSResult`（提供 `predict_components()`、`predict_params()`、`predict_mean()`、`predict_quantiles()`、`score_nll()`、`variance_decomposition()`、`summary()`、`to_dict()`）：
     - **两阶段热启动与无泄漏预处理**：仅在训练集切分内拟合 Stage 1 结构化 `gamlss`（必要时自动降级至边际分布初始化）并将混合 $\lambda$ 与线性预测器精准投影至宽分支初值；零初始化深分支确保 epoch 0 NLL 与 Stage 1 对齐；
     - **多速率 Optax + 冻结调度 + 正交化正则**：通过 `optax.multi_transform` 分离宽分支（Adam）与深分支（AdamW + Warmup Cosine），支持 `freeze_wide_epochs` 无重编译渐变与宽深相关性正交惩罚（`orthogonalize_deep=True`）。
3. **可选依赖与懒导出接线（[deep/__init__.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/deep/__init__.py)、[omnilss/__init__.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/__init__.py)）**：
   - 在 `omnilss.deep` 与 `omnilss.__init__.__getattr__`（`_OPTIONAL_EXPORTS`）注册 `WideDeepGAMLSS`、`WideDeepGAMLSSResult`、`TabularResNet`、`TabularResNetBlock`、`fit_wide_deep_gamlss`、`predict_wide_deep_gamlss` 等 9 项导出，保持 `import omnilss` 零预加载 `jax`/`flax`/`optax`。
4. **测试与门禁结果**：
   - 新增 [omnilss/tests/test_wp22_wide_deep_gamlss.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/tests/test_wp22_wide_deep_gamlss.py)（7 项：验证 `TabularResNet`、Stage 1 epoch 0 精确对齐、交互非线性+异方差场景下验证集 NLL 显著优于 Stage 1 且线性斜率准确恢复、正交低相关分解、`GA`/`TF`/`SHASH` 与自定义 `JAXDistribution` 跨族端到端训练、子集 `deep_params`、`freeze_wide_epochs`、共享主干/MLP/external `X_deep` 及懒导入门禁）；
   - 联跑 `test_deep_gamlss.py`、`test_deep_optional_dependency.py`、`test_wp03_stability_and_jax_cache.py`、`test_wp04_import_perf_and_precision.py` 与 `test_p3_contracts.py`：**`38 passed, 0 failed`**；
   - 子项目实跑（`tools/tiered_collection.py --tier omnilss-server --tier omnilss-pro --mode run`）：`omnilss-server=11`、`omnilss-pro=25`（`errors=0, failed=0, skipped=1, result: OK`）；
   - 4 层收集门禁（`tools/tiered_collection.py --mode collect --strict-skips`）：**`collected=6017`**（`omnilss=5971`, `omnilss-server=11`, `omnilss-pro=25`, `benchmarks=10`），`errors=0, skipped=0, failed=0`；`milestone_manifest.py --check`、`generate_symbol_coverage.py --check`、`coverage_diff_report.py`、`contract_freeze.py --check` 与 `highfreq_family_freeze.py --check` 全部 `result: OK`（exit code `0`）。

---

## 十一、 Phase 2（WP-2.3）实测与验收记录

1. **贝叶斯对数后验规范与 Smooth GMRF 先验提取（[omnilss/src/omnilss/bayes.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/bayes.py)）**：
   - 复用 `vcov_gamlss.py` 的 `_flatten_coefficients` 与 `_extract_vcov_context`，将设计矩阵、权重、偏置项 `offset(...)`、固定参数与平滑惩罚二次型 $\lambda P_k$ 无缝封装为 `BayesianModelSpec` 与可微分 `loglik_fn` / `log_prior_fn` / `log_posterior_fn`（支持自动探测归一化 `family.d(log=True)` 与 `-0.5 * g_dev_inc` 回退及边界 `-inf` 护栏）。
2. **MAP 牛顿精化与 Laplace 高斯后验 + 纯 JAX 预条件 HMC**：
   - 新增 `laplace_approximation()` 与 `LaplacePosterior`（从频率派 RS 解出发执行带线搜索的 `jax.hessian` 阻尼牛顿精化、计算对称协方差、Cholesky 因子及对数边际似然 `log_evidence`，提供 `sample()`、`credible_intervals()` 与 `predict_posterior_params()`）；
   - 新增基于 Laplace Cholesky 白化的纯 JAX 多链 `sample_hmc()` 与 `PosteriorSamples`（`jax.vmap` 并行链 + `jax.lax.scan` 蛙跳积分 + 预热期 Robbins-Monro 步长自适应，内置 split-$\hat{R}$ 与 FFT Geyer ESS 诊断、`predict_posterior_quantiles()` 与 `to_arviz_dict()`）。
3. **NumPyro / BlackJAX 一键桥接、模型方法与可选 extra 接线**：
   - 新增 `to_blackjax_logdensity()`（`BlackJAXBridge`，支持原始/白化双空间 `logdensity_fn`、Laplace 逆质量矩阵与 `run_nuts()`）与 `to_numpyro_model()`（`NumPyroBridge`，含平滑 `numpyro.factor` 与 `init_to_value` MAP 初值、及 `sample_nuts()`）和统一入口 `sample_posterior(backend="auto"|"jax_hmc"|"laplace"|"numpyro"|"blackjax")`；
   - 在 [model.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/model.py) 新增 `GAMLSSModel.{laplace_approximation, sample_posterior, to_numpyro_model, to_blackjax_logdensity}` 4 个懒调用方法，在 [omnilss/pyproject.toml](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/pyproject.toml) 新增 `bayes` extra，在 [omnilss/__init__.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/__init__.py) 新增 11 项懒导出且保持零 `jax`/`numpyro`/`blackjax` 预加载。
4. **测试与门禁结果**：
   - 新增 [omnilss/tests/test_wp23_bayesian_bridge.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/tests/test_wp23_bayesian_bridge.py)（6 项：验证平直先验精确对齐 `vcov`/`coef`、共轭正态先验精确后验精度、平滑 `pb(x)` GMRF 先验、正态/偏态 `GA` 多链 HMC 收敛 `Rhat < 1.08` & `ESS > 30`、带偏置+权重 `PO` / 3 参 `TF` / WP-1.3 `JAXDistribution`、BlackJAX 白化梯度归零与依赖检查及 NumPyro 生成追踪桩与懒导入隔离）；
   - 联跑 `test_wp02_residuals_vcov.py`、`test_wp04_import_perf_and_precision.py`、`test_p3_contracts.py` 与 `test_wp14_benchmark_and_release.py`：**`28 passed, 0 failed`**；
   - 子项目实跑（`tools/tiered_collection.py --tier omnilss-server --tier omnilss-pro --mode run`）：`omnilss-server=11`、`omnilss-pro=25`（`errors=0, failed=0, skipped=1, result: OK`）；
   - 4 层收集门禁（`tools/tiered_collection.py --mode collect --strict-skips`）：**`collected=6023`**（`omnilss=5977`, `omnilss-server=11`, `omnilss-pro=25`, `benchmarks=10`），`errors=0, skipped=0, failed=0`；`milestone_manifest.py --check`、`generate_symbol_coverage.py --check`、`coverage_diff_report.py`、`contract_freeze.py --check` 与 `highfreq_family_freeze.py --check` 全部 `result: OK`（exit code `0`）。

---

## 十二、 Phase 2（WP-2.4）实测与验收记录

> **全路线图收官**：随着 **WP-2.4** 完成，`post-audit-roadmap-2026-11-25.md` 规划的 **Phase 0（WP-0.1~0.5）、Phase 1（WP-1.1~1.4）、Phase 2（WP-2.1~2.4）共计 13 个工作包已 100% 闭环落地**。

1. **高价值垂直行业实战样板与实测指标**：
   - **样板一 — 非寿险精算定价、再保尾部测算与车联网混合费率（[examples/showcase_actuarial_pricing.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/examples/showcase_actuarial_pricing.py)）**：`n=600` 保单实测 `NBI` 含偏置频率（`g_dev=677.28, df=4.00`）、异方差 `GA` 严重度（`g_dev=7160.75, df=8.11`）、`ZAGA` vs `ZAIG` 优选（`ZAGA AIC=1811.82`, weight `1.000`）、5,000 模拟年复合分布偿付能力尾部测算（`mean=273,047.8`, `VaR95=321,972.7`, `VaR99=345,727.3`, `ES99=358,490.0`, `XL_PurePrem=733.87`）、贝叶斯 HMC 置信区间（`accept=0.921`, `veh_power=0.3139 [0.2743, 0.3553]`）与 `WideDeepGAMLSS` 车联网增强（Stage 1 `val_nll=8.1311` -> Stage 2 `best_val_nll=8.0768`）；
   - **样板二 — 儿科生长曲线（`BCT`/`BCPE`）与多风场新能源面板预测（[examples/showcase_growth_and_energy.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/examples/showcase_growth_and_energy.py)）**：`n=500` 儿童队列 `BCT`/`BCPE` 曲线单调无交叉，80%/94% 实证覆盖率分别为 `0.796` / `0.944`，`worm_outside=0.000`；`K=200` 异构风电场站 `fit_panel_gamlss` 达成 `100.0%` 收敛（桶 `[64, 128, 256]`，填充效率 `0.694`，样本外 80% 区间覆盖率 `0.752`）。
2. **JOSS 投稿级学术手稿、文献库与 Open-Core 路线同步**：
   - 升级 [paper/paper.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/paper/paper.md)、[paper/paper_cn.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/paper/paper_cn.md) 与 [paper/paper.bib](https://github.com/dongfangzhizhu/OmniLSS/blob/main/paper/paper.bib)（完整 YAML Frontmatter、方法学与 WP-1.4/2.1/2.2/2.3/2.4 实测佐证、12 篇规范 BibTeX 引用一一校核）；
   - 新增双语实战教程 [docs/tutorials/tutorial-industry-showcases.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/docs/tutorials/tutorial-industry-showcases.md) 与 [docs/tutorials/tutorial-industry-showcases_cn.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/docs/tutorials/tutorial-industry-showcases_cn.md)，同步更新 [docs/commercialization-assessment.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/docs/commercialization-assessment.md) 第 3.1 节 Open-Core 分层与 [mkdocs.yml](https://github.com/dongfangzhizhu/OmniLSS/blob/main/mkdocs.yml)、[docs/index.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/docs/index.md)、[docs/index_cn.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/docs/index_cn.md)。
3. **测试与门禁结果**：
   - 新增 [omnilss/tests/test_wp24_showcases_and_paper.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/tests/test_wp24_showcases_and_paper.py)（3 项：双行业实战脚本、JOSS YAML/章节/文献零遗漏校验）联跑 `test_wp14_benchmark_and_release.py`、`test_wp04_import_perf_and_precision.py` 与 `test_p3_contracts.py`：**`21 passed, 0 failed`**；
   - 子项目实跑（`tools/tiered_collection.py --tier omnilss-server --tier omnilss-pro --mode run`）：`omnilss-server=11`、`omnilss-pro=25`（`errors=0, failed=0, skipped=1, result: OK`）；
   - 4 层收集门禁（`tools/tiered_collection.py --mode collect --strict-skips`）：**`collected=6026`**（`omnilss=5980`, `omnilss-server=11`, `omnilss-pro=25`, `benchmarks=10`），`errors=0, skipped=0, failed=0`；`milestone_manifest.py --check`、`generate_symbol_coverage.py --check`、`coverage_diff_report.py`、`contract_freeze.py --check` 与 `highfreq_family_freeze.py --check` 全部 `result: OK`（exit code `0`）。




