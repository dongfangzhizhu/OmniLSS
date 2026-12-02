# OmniLSS 24 周技术重构与商业化落地总规划（Master Development Plan）

> **规划基准说明**：本规划完全基于当前仓库可执行源码的深度审计与 `.venv` + `Rscript` 实测数据制定，不采信任何历史宣传性文档。  
> **战略定位（已确认）**：
> 1. **阶段优先级**：前 14 周以建立**顶级学术开源声誉（JOSS 论文 + 可复现基准 + 纯 JAX 面板/Wide&Deep/Bayes 引擎）**为核心，第 15–24 周完成洁净室合规拆分与商业化二期 MVP 验证。
> 2. **许可证路径**：**洁净室拆分（Clean-Room Split）**——将纯 JAX 核心引擎（`jax_rs_core` / `panel_batch` / `wide_deep` / `bayes`）独立重构为 **Apache-2.0（或商业双许可）** 核心包；原 1:1 移植的 R `gamlss` 兼容代码保留在独立可选的 `omnilss-r-compat`（**GPLv3+**）包中。
> 3. **团队与周期**：1–2 名核心工程师（配合 AI 辅助开发），**6 个月（24 周）**分 4 个阶段推进。

---

## 一、 执行摘要与北极星目标

### 1.1 核心战略判断
经过对核心代码（118,371 行）、测试套件（10.4 万行）及竞品（`ondil`、`gamlss-python`、`R/gamlss`、`R/gamlss2`）的源码级对照，项目的真实护城河与短板如下：
- **唯一具备壁垒的技术资产（The Moat）**：
  1. **分桶 XLA `vmap(lax.scan)` 大规模面板分布回归引擎**（[jax_rs_core.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/jax_rs_core.py)、[jax_rs_batch.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/jax_rs_batch.py)、[panel_batch.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/panel_batch.py)）——在本地 CPU 上实测 200 组线性模型预热后仅 **73 ms（约 2,700 models/s）**、200 组 `pb(x)` 面板仅 **3.26 s**，这是 `R/gamlss`、`R/gamlss2`、`ondil` 与 `gamlss-python` 均不具备的工程代差。
  2. **可微结构化加性宽深网络 `WideDeepGAMLSS`**（[wide_deep.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/deep/wide_deep.py)）与 **Laplace 预条件 JAX 贝叶斯桥**（[bayes.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/bayes.py)）。
- **必须立刻止损的伪资产与反模式**：
  - 放弃以纯 Python/NumPy 循环“全量复刻 R 146 个分布”（其中 19 个为克隆 `NO`/`PO` 的空桩，仅 22 个通过生产准入，单模型 `pb(x)` 耗时 **851 ms vs R 80 ms**，慢 10.6 倍）。
  - 放弃直接在当前空壳 [omnilss-pro](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss-pro/src/omnilss_pro)（481 行无护城河的 gRPC 封装）与 GPLv3 传染性代码之上打包商业化产品。

### 1.2 24 周演进路线图

```mermaid
flowchart LR
    S0["Stage 0 (Week 0)<br/>深度仓库清理<br/>已在本轮完成"] --> S1["Stage 1 (Weeks 1-6)<br/>止血与科学可靠<br/>P0数学修复+JAX内核重塑+诚实基准"]
    S1 --> S2["Stage 2 (Weeks 7-14)<br/>护城河突破与学术发布<br/>25个纯JAX分布+正交WideDeep+JOSS投稿"]
    S2 --> S3A["Stage 3A (Weeks 15-18)<br/>洁净室去GPL拆分<br/>Apache-2.0核心 vs GPLv3 R兼容包"]
    S3A --> S3B["Stage 3B (Weeks 19-24)<br/>生产级服务硬化与商业MVP<br/>多Worker隔离+安全加固+行业试点"]
```

---

## 二、 基线诊断快照与关键决策记录（ADR）纠偏

### 2.1 当前代码与实测基线

| 维度 | 审计发现（源码与实测事实） | 对应文件 |
|---|---|---|
| **代码冗余度** | 118,371 行源码、1,007 个 `__all__` 导出；4 套 CG 实现、3 套平滑器体系、多组伪并行文件（实为串行） | [fitting.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/fitting.py), [algorithms/__init__.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/__init__.py) |
| **分布覆盖真相** | 注册 146 个名称，含 19 个克隆 `NO`/`PO` 空桩、5 个重复别名；生产准入 22 个；`RS_JAX` 仅支持 **6 个** | [family_capabilities.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/family_capabilities.py), [gen_family_builder.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/gen_family_builder.py) |
| **单模型性能** | 500 行 `NO pb(x)`：R `gamlss` **80.0 ms** vs OmniLSS `RS` **851.3 ms**（慢 10.6x） | [rs_algorithm.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/rs_algorithm.py) |
| **`RS_JAX` CPU 实测 ($n=50\text{k}$)** | 6 个分布全快于 NumPy `RS`（1.23x–16.1x）；但 `TF` 未收敛（`dev_diff=37.44`），且 `PO`/`BI` 的 CPU `rqres` 占总耗时 90%+ | [jax_rs_integration.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/jax_rs_integration.py) |
| **面板批量性能** | `fit_panel_gamlss` 200 组线性热态 **73 ms**，200 组 `pb(x)` 冷态 **3.26 s**；但因属性名写错 `d_function` 错失通用 JAX 分布 | [panel_batch.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/panel_batch.py#L109-L115) |
| **基准与测试公信力** | `three_way_comparison.py` 把 R 启动/读 CSV 计入耗时并虚构偏差断言；CI 仅跑 165/628（26.3%）测试；32 个 R 测试重复同一数组 | [three_way_comparison.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/benchmarks/three_way_comparison.py), [.github/workflows/ci.yml](https://github.com/dongfangzhizhu/OmniLSS/blob/main/.github/workflows/ci.yml) |

### 2.2 必须回写修正的 7 条历史技术决策记录（ADR Appendix）

1. **ADR-01（warm-start vs 纯 JAX 冷启动）**：历史记录“纯 JAX 常数初始值第一步 WLS 必定爆炸”已过时。当前 `jax_rs_integration.py` 已改用 2–9 ms OLS warm-start（不再跑 NumPy RS），且 `.venv` 实测纯 `jax_rs_fit_core` 在不传热启动时 6 个内置分布全部收敛且 `eta_clip_ratio = 0.000`。
2. **ADR-02（`max_inner=1` 的原因）**：原记录“R `glim.fit` 每次外层只做 1 步 IRLS、多次内迭代必振荡”**与 R 源码直接矛盾**。[R/gamlss/R/gamlss-5.R](https://github.com/dongfangzhizhu/OmniLSS/blob/main/R/gamlss/R/gamlss-5.R#L209,L1263) 中 `glim.control` 默认 `cyc = 50`（最多 50 步内迭代）。实测 `max_inner=5` 在 6 分布上均无振荡且收敛更快，并将原本 `max_inner=1` 不收敛的 `TF` 恢复收敛。
3. **ADR-03（step-halving 回退保持旧值）**：“收敛点附近 score 不为零”违反极大似然驻点 $\nabla\ell=0$ 定理；且回退保持旧值令 `final_gdev == g_dev`，使外层 `|Δdev| < tol` 触发**假收敛（Stagnation Misreported as Converged）**。
4. **ADR-04（WEI 均值参数化）**：R [WEI.R](https://github.com/dongfangzhizhu/OmniLSS/blob/main/R/gamlss.dist/R/WEI.R#L41) 确实为 $E[Y] = \mu\,\Gamma(1+1/\sigma)$（`WEI3` 才是 $E[Y]=\mu$）。须同步修复 [prediction_runtime.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/prediction_runtime.py#L38-L50) 中 `predict_mean()` 对非均值分布直接返回 `mu` 的残留 Bug。
5. **ADR-05（`build_ad_family` 定位）**：[ad.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/ad.py) `grad(grad(logpdf))` 产出的只是**逐点观测 Hessian**（非对数凹分布可为正导致 IRLS 发散，需手写期望 Fisher 或退化为 BHHH `-(score)^2`），属于降低维护成本的实用工程封装，并非学术壁垒级创新。
6. **ADR-06（CPU 性能与 `TF` 慢因）**：当前 `RS_JAX` 在 CPU $n=50\text{k}$ 上 6 分布全部快于 NumPy `RS`；用未 JIT AD 跑出 4.13 s 的是 NumPy `RS` 下的 `distributions.py::TF()`，而非 `jax_family_specs.py::make_tf_spec()`（后者手写导数仅 257 ms，但因简陋近似 `hess_nu = -0.5/(nu+1)^2` 导致 `dev_diff=37.44` 未收敛）。
7. **ADR-07（RTX 3060 GPU 慢因）**：“小矩阵 `p=2` 单模型顺序 IRLS 不适合 GPU，GPU 优势在于大批量并行”方向完全正确；但 **`jax.lax.while_loop` 内绝不存在每步 `block_until_ready()` 同步**。RTX 3060 慢的三大真实根因是：**消费卡 FP64 算力 1:64 阉割** + **`jnp.linalg.lstsq` 在 GPU 上触发高开销 cuSOLVER SVD** + **事后 CPU `rqres` 残差占去大量总耗时**。

---

## 三、 24 周分阶段执行计划

### Stage 0（Week 0 — 已完成）：仓库深度瘦身与坏味道清理

本轮已按“深度瘦身”标准完成以下无用/临时/死代码文件清理（全程未触碰 `R/`、`ondil/`、`gamlss-python/`、`.venv/`、`debianjaxgpu/`、`paper/`）：

| 清理类别 | 清理明细 | 数量与体积 |
|---|---|---|
| **临时日志与缓存** | `tmp/`（临时日志与调试 JSON）、`.hypothesis/` 缓存、各子工程 `__pycache__/` | **1,744 个文件（28.84 MB）** |
| **零断言打印脚本** | `omnilss/tests/` 下 19 个无 `def test_` / `class Test` 的纯 `print` 脚本（`test_*_dpqr.py`、`test_verbose*.py`、`test_diagnostics_demo.py` 等） | **19 个文件（73.3 KB）** |
| **一次性诊断脚本** | 整个 `benchmarks/diagnostic/` 目录，并同步清零 [tiered_collection.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/tools/tiered_collection.py) 的 `BENCHMARK_KNOWN_EXCLUSIONS` | **36 个文件（129.6 KB）** |
| **零引用死源码与空壳** | `inference/`、`core/likelihood/`、`core/losses/`、`smooth/`、`core/mixture.py`、`core/laplace.py`、`algorithms/cg_algorithm_full.py`、`fitting_jit.py`、`memory_optimization.py`、`runtime/`、`validation/`、`api/public/` | **33 个源码文件（82.7 KB）** |
| **孤立死模块自测** | 上述死模块的 13 个专属测试文件（保留 `test_week2_numerical_stability.py`），并同步更新 [.github/workflows/ci.yml](https://github.com/dongfangzhizhu/OmniLSS/blob/main/.github/workflows/ci.yml) 与 [core/\_\_init\_\_.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/core/__init__.py) | **13 个测试文件（25.2 KB）** |
| **总计** | **已安全清理并验证 4 层收集门禁全绿（0 errors）** | **1,845 个文件（29.15 MB）** |

---

### Stage 1（Weeks 1–6）：技术与学术止血（P0 数学修复 + JAX 内核重塑 + 诚实基准）

#### Week 1–2：修复静默破坏数值正确性的 P0 级数学与语法硬伤
1. **修复公式与平滑器对齐致命 Bug**：
   - [smooth_fitting.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/smooth_fitting.py#L156-L157)：`linear_columns` 必须按真实展开列数（`factor(g)` 占 $L-1$ 列）累计，彻底杜绝 P-spline 惩罚矩阵错加到因子哑变量列上。
   - [formula_parser.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/formula_parser.py#L231-L260,L542)：废弃全局 `rhs.replace("-1", "")`（改用词法/AST 截距项识别，修复 `pb(x, lambda=1e-1)` 与 `I(z - 1)` 损坏及 `y ~ 0 + x` 失效）；用 `re.fullmatch` 修复 `pb(x) * z` 静默丢项；`inter`/`ps_intervals`/`k` 强制 `int()` 转换；对未真正接通的 `lo/fp/pbm/pbz` 2 列假基矩阵直接 fail-closed 报错或接入真实实现。
2. **修复分布、删失与截断数学错误**：
   - [jax_family_specs.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/jax_family_specs.py#L581,L596)：修复二项 `BI` 在 `bd > 1` 时 `y <= 1.0` 将“1 次成功”篡改为“全部成功 `bd` 次”的灾难性 Bug（仅接收计数或显式 `proportion=True`）。
   - [gamlss_cens.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/gamlss_cens.py#L132-L134)：使用“安全占位差值”（如 `jnp.where(status == 3.0, t2, t1 + 1.0)`）彻底消除 `jnp.where` 内部 `log(0)` 的 JAX 反向传播 NaN 梯度 Bug。
   - [gamlss_tr.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/gamlss_tr.py#L89-L91)：修正离散双侧截断归一化为 `fam.p(p1 - 1) - fam.p(p0)` 与 CDF/分位数统一；右尾用 `lower_tail=False, log_p=True` 防止相消误差。
   - [distributions_b16.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/distributions_b16.py#L671-L696)：修复 `BCCGo` 先 clamp `y` 再判断 `y > 0` 的次序错误及 $\nu=0$ 梯度 NaN。
3. **修复 RS / 平滑器 / 推断基础理论错误**：
   - [rs_algorithm.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/rs_algorithm.py)：step-halving 时同步插值 `coef` 保证 $\eta = X\beta + \text{offset}$ 恒成立；计算真实惩罚偏差 `P.deviance = g_dev + sum(lam * beta^T P beta)`；修复 `_beta_l2_delta` 计算前后差范数；将 `termination_reason` 从误导性的 `"relative_deviance_converged"` 改为 `"absolute_deviance_converged"`。
   - [smoothers/pb.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/smoothers/pb.py)：默认改用等距扩展 B-spline 节点（对齐 Eilers-Marx 1996 与 R `pb()`），消除与 R 偏差 `0.69` 的系统性失配。
   - [smoothers/cs.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/smoothers/cs.py)：下线错误的 `UnivariateSpline(..., k=5, w=ws)` 假实现，替换为 Reinsch 自然立方平滑样条并在 RS 内层随 working weights 更新（或在此之前于准入层显式禁用）。
   - [vcov_gamlss.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/vcov_gamlss.py#L258,L311,L384)：`jax.jacrev` 改为 `jax.jacfwd`（复杂度 $O(N) \to O(p)$）；检验 Hessian 正定性并在非正定时走修正/报错，严禁把负方差静默截断为 `SE = 0`。
   - [prediction_runtime.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/prediction_runtime.py#L38-L50)：`predict_mean` 按分布家族真期望分发（如 `WEI` 返回 $\mu\,\Gamma(1+1/\sigma)$，`LOGNO` 返回 $\exp(\mu+\sigma^2/2)$，`ZAGA` 返回 $(1-\nu)\mu$）。
   - **清理欺诈性路径**：删除 [fitting.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/fitting.py#L2064-L2474) 不可达死代码；修复或下线不做 MLE 的 `gamlss_ml` 与实际调用牛顿法的 [lbfgs_algorithm.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/lbfgs_algorithm.py)；修复 [family_capabilities.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/family_capabilities.py#L564-L588) 永远不返回 `IMPLEMENTED` 的逻辑。

#### Week 3–4：JAX 核心求解器重塑（`jax_rs_core.py` & `jax_rs_integration.py`）
1. **消除 GPU 性能杀手与惰性计算尾部开销**：
   - 将 `_irls_step_inline` 中的 `jnp.linalg.lstsq(X_w, z_w)`（GPU SVD）替换为**正规方程 `XtWX = (X_k * W[:, None]).T @ X_k` + Cholesky/`jnp.linalg.solve`**，仅在 `~all(isfinite)` 时通过 `lax.cond` 回退 `lstsq`（同时去掉惩罚路径 L265 在 `jnp.where` 中急切求值的冗余 `lstsq`）。
   - 将 `_build_rs_jax_model` 中的 CPU `rqres` 残差计算改为**惰性属性/按需计算**，立刻消除 `PO`/`BI`/`TF` 上 100–134 ms 的无效前置开销。
2. **修复内层收敛与 `TF` 精度问题**：
   - 将 `_irls_step_inline` 升级为带内层早停（`abs(dev_in_old - dev_in) < tol_inner`）与内层步长回溯的 `jax.lax.while_loop`（默认 `max_inner=10` 或复用 `i_control.cyc`）。
   - 将 `make_tf_spec` 的 `hess_nu` 替换为精确 trigamma 期望 Fisher 信息：
     $$I_{\nu\nu} = \frac{1}{4}\left[\psi_1\!\left(\frac{\nu}{2}\right) - \psi_1\!\left(\frac{\nu+1}{2}\right)\right] - \frac{\nu+5}{2\nu(\nu+1)(\nu+3)}$$
     确保 `TF` 在 `RS_JAX` 上与 R `gamlss` 偏差 `< 1e-4`。
   - 区分“线搜索失败/原地停滞（`stagnated`）”与真正收敛（增加得分/梯度无穷范数容差校验，修复 `final_it == max_outer` 的 off-by-one 判定）。
3. **封顶 XLA 编译缓存**：将 `_COMPILED_RS_KERNELS` 与 `_COMPILED_BATCH_*` 改为有界 `OrderedDict`/LRU 缓存（`maxsize=64`），移除 `id(loglik_fn)`（改用不可变结构签名键）并把 `max_outer` / `max_inner` / `tol` 作为动态数组入参而非编译期键，根除内存泄漏与 ABA 问题。

#### Week 5–6：重建可信基准测试与真实 CI 门禁
1. **彻底重写四大争议基准脚本**：
   - [three_way_comparison.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/benchmarks/three_way_comparison.py)：读取 R 内部 `proc.time()` 耗时而非子进程总时长；对齐 `ondil` 与 R/OmniLSS 的 `sigma` 公式；强制计算并校验 `deviance` 与系数误差。
   - [wp14_r_vs_omnilss_benchmark.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/benchmarks/wp14_r_vs_omnilss_benchmark.py) 与 [gpu_crossover_sweep.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/benchmarks/gpu_crossover_sweep.py)：统一启用 `JAX_ENABLE_X64=true`、用 `jax.block_until_ready(device_array)` 替代误用的 `effects_barrier()`、对齐预热次数与收敛容差，并在报告中**显式区分 CPU / 消费级 GPU (RTX 1:64 FP64) / 数据中心 GPU (A100 1:2 FP64)** 三类硬件边界。
   - [comprehensive_r_consistency_test.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/benchmarks/comprehensive_r_consistency_test.py)：移除静默丢弃 NaN 的掩码过滤，用 `AND` 逻辑替代宽松 `OR` 容差，补齐全参数（`mu, sigma, nu, tau`）一致性校验。
2. **净化测试套件与 CI 门禁**：
   - 合并/重写 32 个 `"central"` 与 `"tail"` 输入完全相同的复制粘贴测试文件，收紧 28 个 `rtol >= 0.1` 的异常宽松测试，补齐真实尾部分位与拟合对比。
   - 升级 [.github/workflows/ci.yml](https://github.com/dongfangzhizhu/OmniLSS/blob/main/.github/workflows/ci.yml) 与 [release.yml](https://github.com/dongfangzhizhu/OmniLSS/blob/main/.github/workflows/release.yml)：将 CI 覆盖率从 26.3% 提升至全量核心测试，并在 `release.yml` 的 8 路分片中安装锁定版本的 R 环境，杜绝静默跳过；`mypy` 由 `continue-on-error: true` 转为核心模块强门禁。

---

### Stage 2（Weeks 7–14）：核心护城河突破与 JOSS 顶级学术发布

#### Week 7–10：统一纯 JAX 一等引擎（25 个旗舰分布 + 单模型惩罚 XLA 化）
1. **解放 `panel_batch` 的 6 分布枷锁**：
   - 修复 [panel_batch.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/panel_batch.py#L109-L115) 将 `fam.d_function` 改为 `fam.d` / `family_to_jax_spec`；在面板基矩阵构造中引入可识别性约束（sum-to-zero 或截距正交化），解决截距列与无约束 B-spline 的严格秩亏。
2. **打造 25 个纯 JAX 旗舰分布内核（零 SciPy/NumPy 回退）**：
   - 优先覆盖精算、能源、生物统计与金融风控高频分布：`NO, GA, LOGNO, WEI, WEI3, PO, BI, NBI, NBII, ZAGA, ZIP, ZIBI, ZABI, BE, BEINF, IG, TF, BCCG, BCPE, BCT, SHASH, JSU, PE, LO, GU`。
   - 每个分布均提供纯 JAX `log_prob` + 解析得分 + 期望 Fisher 信息（禁止粗糙近似），并统一服务于 **单模型 `RS`、`fit_panel_gamlss`、`WideDeepGAMLSS` 与 `bayes.sample_hmc`**，同时修复 `pig.py`/`SICHEL`/`gig.py` 的定长超大循环问题。
3. **单模型带平滑器 XLA 化**：
   - 将 [jax_rs_core.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/jax_rs_core.py#L864) 的 `jax_rs_fit_penalized_core` 接入主 `gamlss(..., method="RS")`（含 `pb(x)` + XLA 内 GCV/REML 自动寻优 $\lambda$），目标是让单模型 `y ~ pb(x)` 在 CPU 上从 **851 ms** 降至 **< 40 ms（反超 R 的 80 ms）**。
   - **API 收敛**：将顶层 `omnilss/__init__.py` 从 1,007 个膨胀导出整理为约 50 个核心高频公共 API，其余保留子模块导入。

#### Week 11–12：Wide&Deep 与贝叶斯推断理论升级
1. **`WideDeepGAMLSS` 升级**（[wide_deep.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/deep/wide_deep.py)）：
   - 将仅作用于 mini-batch 均值的软正交惩罚，升级为基于 Stage-1 样条基的**精确正交投影层**（Rügamer et al., 2023：$P_\perp = I - X_W (X_W^T X_W)^+ X_W^T$），使结构化线性/样条效应与深度残差项在数学上严格可辨识。
   - 消除每个 mini-batch 4 次 `float()` 同步与尾批变长导致的重复 JIT 编译（改用固定 batch padding + mask 或 `lax.scan` epoch 循环），支持 `factor()` 与 `offset()`。
2. **贝叶斯桥严谨化**（[bayes.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/bayes.py)）：
   - 移除 `NumPyroBridge` 中硬编码的 `accept_rate = 0.85`（改读真实 NUTS `accept_prob`）；向量化后验评估（消除 `chains × draws` 双重 Python 循环）；修复 `predict_posterior_quantiles` 为真正的**后验预测分布分位数**（包含响应采样不确定性，而非条件分位数均值）。

#### Week 13–14：JOSS 论文投稿与社区 `v0.5.0` 发布
- 基于诚实且全量可复现的基准测试（对标 `R/gamlss`、`R/gamlss2`、`ondil`、`gamlss-python`，分别在单模型、万级面板、Wide&Deep、GPU 吞吐四象限展示真实强项与适用边界），完善 [paper/paper.md](https://github.com/dongfangzhizhu/OmniLSS/blob/main/paper/paper.md) 与 [paper/paper.bib](https://github.com/dongfangzhizhu/OmniLSS/blob/main/paper/paper.bib)。
- 完成 Zenodo 归档 DOI、全链路英文教程与公开 Benchmark 复现仓库，提交 JOSS 审稿并发布 `v0.5.0`。

---

### Stage 3（Weeks 15–24）：洁净室去 GPL 拆分与二期商业化 MVP

> **2026-12-01 路线决策（覆盖本阶段 Weeks 15–18 的 Apache-2.0 目标）**：
> 已选择 **C 方案** —— 公开层 `omnilss` 保持 `GPL-3.0-or-later`，不再做 Apache-2.0
> 净室拆分；商业化只在独立发行包 `omnilss-pro`（`LicenseRef-OmniLSS-Commercial`）
> 中实现，且只经 gRPC IPC 访问核心，禁止包依赖或源码 import。
> 原「Apache-2.0 核心与 GPL 兼容包完成物理拆分」验收项据此改为
> 「GPL 核心 + Pro 仅经 IPC 访问的边界可验证」。
> 评估数据、被否的 A/B 路线与生效门禁见 `docs/architecture/stage3-clean-room-split.md`。
> Weeks 19–24 的服务硬化与商业 MVP 继续按原文执行；C 路线的可运行商业进程
> 与私有化 Helm 边界已落在 `omnilss-pro/src/omnilss_pro/service.py` 与
> `deploy/helm/omnilss-pro/`（见 `DEVELOPMENT_PLAN.md` D2.324）。

#### Week 15–18：法律与架构洁净室拆分（Clean-Room Apache-2.0 Core）（已由上述决策取消）
- **物理隔离与合规边界**：
  - **`omnilss`（`v1.0.0`，Apache-2.0 / 商业双许可）**：仅包含基于公开学术文献独立编写的纯 JAX 内核（`jax_rs_core`、`jax_rs_batch`、`panel_batch`、`25 个纯 JAX 分布`、等距 `pb` + REML/GCV、`wide_deep`、`bayes`、现代 `Formula` 与预测引擎）。严格审计 git 历史与实现来源，确保**零 R `gamlss` 源码逐行翻译残留**。
  - **`omnilss-r-compat`（`GPL-3.0-or-later` 独立可选插件包）**：承接所有遗留 R `gamlss` 移植接口（`HistDist`、`gamlssVGD`、其余 100+ R 翻译分布、`R` 兼容符号包装）。普通科研与企业用户安装 `pip install omnilss` 即可完全规避 GPL 传染风险。

#### Week 19–21：生产级服务硬化与安全工程（解决全部并发/安全隐患）
1. **统一服务入口与修复容器交付**：
   - 删除或合并分裂的 [omnilss-server/main.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss-server/main.py) 与 [fastapi_server.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/api/http/fastapi_server.py)，收敛为单一 FastAPI + gRPC 服务包。
   - 修复 `omnilss-server/Dockerfile` 漏拷贝 `grpc_main.py`、非 root `pip install` PATH 断裂、固定基础镜像 SHA256 摘要，并修复 `docker-compose.yml` token 与 TLS 健康检查。
2. **多 Worker 并发与异步任务队列**：
   - 将重量级 `fit`/`batch_fit` 从 asyncio 事件循环剥离至有界 Worker 任务队列（`ProcessPool`/Ray/Celery），返回 `job_id` 异步查询，确保 `/health` 与推理延迟毫秒级隔离。
   - 将 `_ModelRegistry` 从单进程内存字典 `self._paths` 改造为以 SQLite（WAL 模式）/PostgreSQL 为唯一事实源 + 原子临时文件 `os.replace` 写入 + 按租户配额淘汰。
3. **安全闭环加固**：
   - HTTP/gRPC 默认 **fail-closed 鉴权**（未配置密钥拒绝绑定非 loopback 地址，支持 mTLS）；全部 Token 比对改用 `hmac.compare_digest` 消除时序侧信道；
   - 修复 `Transfer-Encoding: chunked` 绕过 1 MiB 请求体限制（改为流式读取字节计数器）；限制 `candidate_families` 数量与公式基函数维数上限（如 `te()` `k <= 30`）；
   - 将 `/health` 与 `/metrics` 与磁盘全量 SHA-256 审计解耦；修复 gRPC `Sample` 硬编码种子 `42` 与协变量均值化问题；加强 ZIP 炸弹检测（覆盖嵌套 `arrays.npz` 并按实际解压字节截断）。

#### Week 22–24：商业化二期 MVP（`omnilss-pro` 重建）与种子客户试点
- **重建有真实 IP 的 `omnilss-pro`（替换当前 481 行空壳）**：
  - 聚焦高客单价垂直工作流模块（例如保险精算分群定价 / 新能源电站概率预测 / 量化尾部风控）：
    1. **多卡 / 分片万级面板调度器**（跨 GPU `pmap`/`shard_map` + 失败组自动重试与降级）；
    2. **合规与可解释审计包**（Wide vs Deep 方差归因、监管因子敏感性报表、模型血缘锁定与校准漂移监控）；
    3. **企业私有化 VPC / Helm 部署套件**（基于 Apache-2.0 内核 + 商业许可扩展，彻底消除金融机构法务顾虑）。
- **设计伙伴试点**：依托 JOSS 论文与开源社区带来的行业用户，筛选 2–3 家精算或能源预测团队开展免费/低价 POC 试点，验证付费转化率后再扩充商业化团队。

---

## 四、 阶段验收门禁（KPI）与风险控制矩阵

| 阶段 | 技术验收指标 | 学术验收指标 | 商业与合规验收指标 |
|---|---|---|---|
| **Stage 1 (W6)** | 0 个 P0 数学 Bug；`TF` `RS_JAX` 与 R `deviance` 差 `< 1e-4`；XLA 缓存内存有界且无泄漏；`vcov` 提速 $\ge 10\times$ | 全部 benchmark 强制 x64 + 进程内 R 计时 + 零 NaN 过滤；CI 执行全部有效核心测试且无虚高放宽容差 | 停止在损坏的 `omnilss-pro` 上投入研发；ADR 决策文档 100% 与源码对齐 |
| **Stage 2 (W14)** | 25 个旗舰分布 100% 纯 JAX 通过拟合与预测；单模型 `NO pb(x)` CPU `< 40 ms`（快于 R）；万级面板 `fit_panel_gamlss` 零报错 | **JOSS 论文完成投稿**；Wide&Deep 严格正交识别可复现；贝叶斯后验预测分位数覆盖率通过校准测试 | 社区版本 `v0.5.0` 发布；API 导出收敛至 ~50 个核心符号；收获首批垂直行业种子用户 |
| **Stage 3 (W24)** | 服务支持多 Worker 并发、异步作业队列、fail-closed 鉴权与流式限流；Docker Compose 开箱即跑 | 核心包独立性经第三方代码相似度扫描通过 | **Apache-2.0 核心与 GPL 兼容包完成物理拆分**；完成 2–3 个企业级 POC 试点验证变现闭环 |

### 关键风险与对策
1. **洁净室拆分工作量失控风险**：仅对 **25 个核心高价值分布 + 面板/Wide&Deep/Bayes 引擎**做洁净室重写，其余 100+ 长尾分布直接留在 `omnilss-r-compat`（GPLv3），工作量可控在 4 周内。
2. **消费级 GPU 性能误导用户风险**：在文档与自动路由（`config.py`）中明确区分硬件能力——CPU 与消费级卡（FP64 1:64）默认仅对**批量面板 `vmap` 与 `WideDeep`**启用加速，单模型中小样本默认走高效路径或单精度混合预热+FP64 精修，避免重蹈 RTX 3060 负加速覆辙。
3. **学术与商业双线分散精力**：严格遵守“W1–W14 学术优先、W15–W24 商业拆壳”，在前 14 周不写任何计费/销售周边代码，确保每一行核心引擎代码同时服务于 JOSS 论文与后续商业壁垒。
