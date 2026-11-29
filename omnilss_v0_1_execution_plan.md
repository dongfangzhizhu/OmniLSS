# OmniLSS v0.1.0 产品化发布与 30/45/60 天执行指南（Antigravity IDE 专用）

> **文档用途**：本文件作为 [OmniLSS](https://github.com/dongfangzhizhu/OmniLSS) 仓库的直接工程执行规范，用于指导 Antigravity IDE（及协作者）以**“最快交付可用分布回归产品”**为唯一北极星，完成 30 天 `v0.1.0` 发布、45 天双行业标杆落地与 60 天 `v0.2.0` 迭代。
> **核心策略切换**：从“复刻完整 R `gamlss` 统计软件”转向**“交付一个让专业用户用几行 Python 就能跑通、结果可信赖、可与 R 对照的多参数分布回归产品”**。

---

## 0. 给 Antigravity IDE 的全局执行红线（Guardrails）

在执行本计划的任何任务前，IDE 代理必须严格遵守以下边界，**严禁越界重构**：

1. **禁止大爆炸重构**：不得大面积重命名目录（如合并 `smooth/` 与 `smoothers/`）、不得重写整个 `rs_algorithm.py` 架构、不得改动不影响 `v0.1.0` 的抽象层。
2. **禁止范围蔓延（P2 全面冻结）**：严禁新增低频分布族、严禁扩展 R Symbol 覆盖率、严禁改动 `omnilss-pro/`、`omnilss-server/`、`api/grpc/`、`api/http/`、`multivariate/`、`online/`、`automl/`，严禁将 GPU 调优作为阻塞项。
3. **以真实仓库路径为准**：本计划已对齐代码库实际路径（见下表），执行前必须先核对目标文件，禁止凭空新建与现有模块冲突的平行文件。
4. **数值异常必须 Fail-Closed**：任何拟合或矩阵求解路径禁止静默用 `nan_to_num` 吞掉 `NaN`/`Inf`；必须向上层传播警告或触发步长减半，并在结果对象中暴露 `converged` 与 `warnings`。
5. **以“用户能跑通”为唯一验收标准**：每个阶段结束必须通过自动化 `pytest` 与干净环境端到端脚本验收，不以“模块代码写完”算完成。

---

## 1. 产品定位与三阶段总目标

### 1.1 里程碑总览（30 / 45 / 60 天）

| 里程碑 | 时间节点 | 核心交付物 | 成功判据 |
| :--- | :--- | :--- | :--- |
| **目标 1：`v0.1.0` 发布** | **第 30 天** | PyPI `omnilss` + GitHub Release `v0.1.0`（Linux CPU & Windows CPU） | 专业用户可通过 `pip install omnilss` 用几行代码完成拟合、诊断、分位数预测、保存加载，且 7 个核心模型通过 R Golden Tests |
| **目标 2：双行业示范** | **第 45 天** | `examples/industry/insurance/`（4 份 Notebook）+ `examples/industry/healthcare/`（4 份 Notebook + `BCCG`/`BCPE`/`BCT` 专项准入报告） | 精算与医学统计用户可直接复用真实业务范式，无运行报错 |
| **目标 3：`v0.2.0` 迭代** | **第 60 天** | 基于 5–10 名种子用户真实脏数据反馈的 `v0.2.0` | 关闭首批用户高频 Issue，决定下一阶段投入方向（Deep / Bayesian / GPU / 垂直行业） |

### 1.2 `v0.1.0` 产品定义与目标用户

* **定位**：**Python Distributional Regression Framework** —— 预测完整条件分布（位置、尺度、形状参数分别建模），支持线性项、P-spline 平滑项与简单随机截距，提供参数估计/SE、分位数预测、残差诊断与 R `gamlss` 结果对照。
* **明确不做**：不做 R `gamlss` 全量替代、不做 146 分布全覆盖、不做 GPU 优先框架、不做大型 AutoML、不做企业级模型服务平台。
* **目标用户优先级**：
  * **P0**：统计研究人员、数据科学家（非正态分布回归、异方差、分位数预测）。
  * **P1**：精算与保险风险建模人员（优先用已准入的 `PO`/`NBI`/`NBII`/`GA`/`WEI`/`ZAGA` 建立首个完整行业案例）。
  * **P1**：医学统计与流行病学研究人员（**分两层推进**：`v0.1.0` 先用已准入分布做人群分布/参考区间建模；`BCCG`/`BCPE`/`BCT` 生长曲线分布作为 30–45 天专项准入任务，不阻塞 `v0.1.0`）。

### 1.3 研发资源时间预算（未来 30 天严格执行）

* **35% 核心统计可靠性**：数值护栏、RS 稳定收敛、残差与自由度正确性。
* **25% 统一 API 与用户体验**：Formula API、`GAMLSSRegressor`、统一预测/摘要/安全序列化。
* **20% R 对齐与测试**：7 个核心模型 Golden Tests、Linux/Windows CPU CI。
* **15% 文档与发布**：安装指南、3 个端到端教程、中英文 README、PyPI 发布。
* **5% 性能基线**：仅做 CPU Benchmark（1k / 10k / 100k 样本，对比 R vs OmniLSS NumPy vs OmniLSS JAX CPU）。

---

## 2. `v0.1.0` 功能分级与代码库路径映射

### 2.1 P0 核心能力清单（发布阻塞项，锚定真实源码路径）

| 模块 | `v0.1.0` 交付要求 | 仓库实际源码路径 |
| :--- | :--- | :--- |
| **分布族（12–15 个）** | 从现有 22 个生产准入族精选首批白名单并锁定验证 | [distributions.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/distributions.py)、`omnilss/src/omnilss/distribution_registry.py`、[core/distributions/protocol.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/core/distributions/protocol.py) |
| **参数体系** | `mu`, `sigma`, `nu`, `tau` 多参数建模 | `omnilss/src/omnilss/core/params/`、[model.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/model.py) |
| **Formula 与 Sklearn API** | 多参数 Formula 为主入口 + `GAMLSSRegressor` 轻量入口 | `omnilss/src/omnilss/api/formula/`、`omnilss/src/omnilss/api/sklearn/`、[fitting.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/fitting.py) |
| **Link Functions** | 常用链接函数及自包含边界裁剪（无外部溢出依赖） | [core/links/__init__.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/core/links/__init__.py) |
| **默认优化器（RS）** | 唯一生产级默认算法，稳定收敛 + 异常 fail-closed | [algorithms/rs_algorithm.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/rs_algorithm.py)、[algorithms/jax_rs_core.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/jax_rs_core.py)、[algorithms/stabilized_hessian.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/stabilized_hessian.py) |
| **P-spline 平滑** | `pb()` 稳定平滑拟合与 `edf` 计算 | [smoother_fits.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/smoother_fits.py)、`omnilss/src/omnilss/smoothers/` |
| **统计推断与评价** | 参数估计、标准误（SE）、协方差、Global Deviance、AIC、GAIC、EDF | [model.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/model.py)、`omnilss/src/omnilss/algorithms/_model_metrics.py` |
| **预测接口** | `predict_params`、`predict_mean`、`predict_quantiles`、`predict_distribution` | [fitting.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/fitting.py)、[model.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/model.py) |
| **残差与诊断** | Quantile Residuals（支持离散随机化）、Q-Q、Worm Plot、ACF、PIT/Calibration | [_fitting_residuals.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/_fitting_residuals.py)、[diagnostics.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/diagnostics.py)、[ggplots_diag.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/ggplots_diag.py) |
| **安全序列化** | `model.save("model.oml")` / `load()`，非任意对象 pickle | `omnilss/src/omnilss/api/public/` 及现有序列化模块 |
| **R Golden Tests & CI** | 7 个核心模型 R 对齐 + Linux/Windows CPU CI | [.github/workflows/ci.yml](https://github.com/dongfangzhizhu/OmniLSS/blob/main/.github/workflows/ci.yml)、[tests/test_consistency_families.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/tests/test_consistency_families.py) |

### 2.2 首批正式支持分布白名单（15 个）

* **P0（11 个，必须 100% 通过端到端验证）**：`NO`（基础正态）、`GA`（正偏连续）、`WEI`（生存/持续时间）、`IG`（正值偏态）、`LOGNO`（对数正态）、`PO`（计数）、`NBI`（过度离散计数）、`NBII`（负二项）、`ZAGA`（零值+正连续混合）、`BE`（比例）、`BI`（二项）。
* **P1（4 个，按实测通过情况纳入）**：`BEINF`（含边界比例）、`GU`（偏态连续）、`LO`（重尾）、`IGAMMA`（正值）。
* **其余分布**：保留在代码库中，在文档与运行时明确标注为 `experimental`，不纳入 `v0.1.0` 支持承诺。

### 2.3 P1（保留但绝不阻塞 `v0.1.0`）与 P2（立即冻结）

* **P1（不阻塞）**：`CG`（实验）、`L-BFGS`（保留）、`MIXED`（非默认）、`REML`/`GCV`（保留并重点核验——*注：须顺手修复 [smoothers/reml.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/smoothers/reml.py) 遗漏 `-log|λS|_+` 的公式缺陷，避免用户调用时静默过拟合*）、简单随机截距、Tensor Spline（暂缓全面验证）、Deep GAMLSS（实验）、GPU 批量拟合（实验接口）。
* **P2（完全冻结）**：新增低频分布、R Symbol 覆盖率扩张、冷门绘图、全量 R 平滑器复刻、`omnilss-server/` 与 `omnilss-pro/`、大型 AutoML、完整贝叶斯框架、全面 GPU 化、大规模多元分布。

---

## 3. 30 天分阶段实施计划（以发布为终点倒排）

### 第一阶段（第 1～7 天）：收缩范围、建立稳定基线、清零数值阻塞项

#### Task 1.1：发布范围冻结文档（E01）
在仓库新增以下 3 个规范文件，作为全队与 CI 的唯一真相源：
* `docs/release/v0.1-scope.md`（明确支持/暂不支持分布、默认 RS、平滑器、OS 支持与 API 稳定性承诺）
* `docs/release/v0.1-acceptance.md`（15 项发版验收标准）
* `docs/release/v0.1-supported-features.md`（面向用户的能力矩阵，严禁混入实验特性）

#### Task 1.2：连通端到端主链路（E03 / E04）
验证并打通单一核心流水线（不重写底层，只修断点）：
`Input Data -> Formula Parser -> Design Matrix -> Distribution/Family -> Link Functions -> RS Optimizer -> Model Result (coef / SE / AIC / GAIC / EDF / residuals / predict / quantiles)`。

#### Task 1.3：定点修复 7 项发布阻塞 Bug（E02）
Antigravity IDE 按以下文件清单逐项提交小步 PR，每修一项补齐对应单元测试：
1. **Link 函数边界保护**（[core/links/__init__.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/core/links/__init__.py)）：
   * `LogLink.inverse` 增加 `eta` 上界裁剪防止 `exp` 溢出；
   * `SoftplusLink.transform` 增加大值渐近分支防 `expm1` 溢出；
   * `SoftplusLink.derivative` 改用 `jax.nn.sigmoid(eta)` 防止大负值下 `exp(-eta)` 溢出产生 `NaN`。
2. **基础分布保护与冷启动**（[distributions.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/distributions.py)）：
   * 为 `NO()` 的一阶/二阶导数补齐 `sigma = jnp.maximum(sigma, eps)`；
   * 移除 `BE()` 在模块导入期执行的 `jit(vmap(_be_log_pdf_single, ...))` 预热，改为首次调用惰性编译。
3. **Hessian 数值稳定与 fail-closed**（[algorithms/stabilized_hessian.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/stabilized_hessian.py)）：
   * 删除 `np.nan_to_num(H, nan=0.0, posinf=1e12, neginf=-1e12)` 的静默掩盖，遇到非有限矩阵返回失败标记并触发外层步长减半；
   * 用“优先尝试 Cholesky，失败再按 10x 递增阻尼”替代每次必跑的 $O(p^3)$ `np.linalg.cond(H)`。
4. **JAX RS 梯度异常与收敛判定**（[algorithms/rs_algorithm.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/rs_algorithm.py)、[algorithms/jax_rs_core.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/algorithms/jax_rs_core.py)）：
   * 统一非有限 deviance / 梯度异常的 fail-closed 行为，并将告警写入 `result.warnings`。
5. **REML 公式缺陷修补**（[smoothers/reml.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/smoothers/reml.py)）：
   * 补齐 `compute_reml_score` 中缺失的惩罚矩阵广义对数行列式 $-\log|\lambda S|_+$ 及尺度参数项，防止用户选用 REML 时 $\lambda \to 0$ 静默过拟合。
6. **`from_scipy()` 边界与子项目隔离**：明确标注 `from_scipy()` 的非 JAX 微分边界；确保 `omnilss-pro`/`omnilss-server` 测试故障不阻塞核心包 `omnilss` CI。
7. **R golden 工件漂移与版本对齐**：锁定 R golden 参考生成脚本；确认 `omnilss/pyproject.toml` 版本号策略（当前为 `0.4.0`，若公开发布定为 `v0.1.0`，需统一 `pyproject.toml`、`__version__` 与 CHANGELOG）。

* **阶段 1 验收**：锁定基线 SHA；`NO`、`GA`、`PO` 跑通全流程；极端输入（`eta=±1000`, `sigma=0`, 病态矩阵）无静默数值失败；核心 `pytest` 全绿。

---

### 第二阶段（第 8～14 天）：统一用户 API、结果对象与安全持久化

#### Task 2.1：双入口统一建模 API（E05）
不牺牲 GAMLSS 多参数公式能力，提供清晰的双入口：
```python
# 入口 A：多参数 Formula API（核心主入口）
from omnilss import gamlss

model = gamlss(
    formula={"mu": "y ~ age + pb(x)", "sigma": "~ pb(age)"},
    family="NO",
    data=df,
    method="RS",
)
print(model.summary())

# 入口 B：Sklearn 风格轻量入口（简单模型快速上手）
from omnilss import GAMLSSRegressor

reg = GAMLSSRegressor(family="NO", method="RS")
reg.fit(X, y)
params = reg.predict_params(X_test)
```

#### Task 2.2：统一预测接口与统计摘要对象（E06）
* **预测接口**（在 `GAMLSSModel` / `GAMLSSRegressor` 上统一方法名与返回类型）：
  * `model.predict_params(X_test)` -> 各分布参数预测字典/DataFrame
  * `model.predict_mean(X_test)` -> 条件均值
  * `model.predict_quantiles(X_test, quantiles=[0.05, 0.50, 0.95])` -> 分位数预测
  * `model.predict_distribution(X_test)` -> 统一分布参数结果对象（保持轻量，暂不做复杂概率运算体系）
* **统计摘要对象**（`result = model.summary()`）：必须显式暴露 `coefficients`、`standard_errors`、`global_deviance`、`aic`、`edf`、`converged`、`iterations`、`warnings`。

#### Task 2.3：安全模型持久化（E09）
实现 `model.save("model.oml")` 与 `GAMLSSRegressor.load("model.oml")`（及 `gamlss` 模型加载）：
* **格式约束**：采用结构化安全格式（如 JSON 元数据 + `.npz`/Safetensors 数值数组打包），**禁止使用 `pickle`/`cloudpickle` 作为对外持久化协议**。
* **必须保留**：公式定义、分布名、平滑器节点与配置、系数/超参、OmniLSS 版本号；验证保存前后预测一致，且支持不依赖原始训练数据预测。

* **阶段 2 验收**：模拟零背景 Python 用户按脚本顺序完成“安装 → 数据准备 → 建模 → 拟合 → summary → 预测 → 分位数 → 诊断 → 保存/加载”9 步闭环。

---

### 第三阶段（第 15～21 天）：统计诊断、7 模型 R Golden Tests 与 CPU Benchmark

#### Task 3.1：残差修正与 4 合一诊断接口（E08）
* **残差修正**（[_fitting_residuals.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/_fitting_residuals.py)）：
  * 离散分布（`PO`, `BI`, `GEOM`, `NBI`, `NBII` 等）默认提供 Dunn–Smyth 随机化分位数残差 $u_i \sim \text{Uniform}(F(y_i-1), F(y_i))$（强制支持固定 `seed` 参数），保留 `method="midpoint"` 仅作确定性单测；
  * 用向量化 `scipy.special.ndtri` / `jax.scipy.special.ndtri` 替换标量 Python 循环 `statistics.NormalDist().inv_cdf`。
* **统一诊断报告**（整合 [diagnostics.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/diagnostics.py) 与 [ggplots_diag.py](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/src/omnilss/ggplots_diag.py)）：对外提供一键诊断报告，覆盖核心四图（**Q-Q Plot**、**Worm Plot**、**残差 ACF**、**PIT / Calibration**）并附带 `converged` 与 `AIC` 摘要头。

#### Task 3.2：7 个核心模型 R Golden Test Suite（E07）
在 `omnilss/tests/` 中建立小而强、由 R 独立生成参考值的 Golden Tests（禁止跳过）：

| 模型 | 核心校验指标 |
| :--- | :--- |
| `NO` 线性模型 | 参数估计值、标准误（SE）、AIC |
| `NO` + `pb()` P-spline | 平滑拟合曲线、有效自由度（EDF） |
| `GA` 多参数模型 | `mu`/`sigma` 参数、Global Deviance |
| `PO` 计数模型 | 参数估计、均值与分位数预测 |
| `NBI` 过度离散计数模型 | 参数估计、标准误（SE） |
| `ZAGA` 零调整连续模型 | 混合参数（`mu`/`sigma`/`nu`）及预测 |
| `BE` 比例模型 | 边界稳定性与预测值 |

#### Task 3.3：CPU 性能基线（E12，P1）
仅测 CPU，对比 **R `gamlss` vs OmniLSS NumPy vs OmniLSS JAX CPU**，测试 `N = 1,000 / 10,000 / 100,000` 三个规模，输出包含运行时间、首次编译时间、峰值内存、收敛率与参数误差的可复现报告（存于 `benchmarks/results/v0.1_cpu_baseline.md`）。

* **阶段 3 验收**：7 个 R Golden Tests 100% 通过；4 合一诊断图无报错生成；CPU Benchmark 脚本可在干净环境一键复现。

---

### 第四阶段（第 22～30 天）：跨平台打包、文档与 `v0.1.0` 发布

#### Task 4.1：包整理与 Linux/Windows CPU CI（E10）
* 审查 [omnilss/pyproject.toml](https://github.com/dongfangzhizhu/OmniLSS/blob/main/omnilss/pyproject.toml) 核心依赖与 optional dependencies（确保基础 `pip install omnilss` 不拉取 `flax`/`fastapi`/`grpc` 等重依赖）；
* 在 [.github/workflows/ci.yml](https://github.com/dongfangzhizhu/OmniLSS/blob/main/.github/workflows/ci.yml) 中配置 **Linux CPU + Windows CPU**（Python 3.10–3.12）双平台安装与核心测试矩阵（NVIDIA GPU 明确标注为实验支持）；
* 清理根目录内部协作痕迹（`.codex/`、`.workbuddy/`、`HANDOFF.md` 等不打入发布包），并在发版前确认最终开源许可证策略（当前 `GPL-3.0-or-later`，建议评估核心库改用 `Apache-2.0` 以降低企业采用阻力）。

#### Task 4.2：精简高质文档（E11）
只写以下文档，确保每段代码都在 CI 中可运行：
```text
docs/
  getting-started.md
  installation.md          # 明确 Linux CPU / Windows CPU 安装步骤
  user-guide/
    distributions.md
    formulas.md
    smoothers.md
    prediction.md
    diagnostics.md
    model-selection.md
  tutorials/
    continuous-regression.md     # 完整案例 1：正态/正偏连续回归
    count-regression.md          # 完整案例 2：计数与过度离散回归
    zero-inflated-regression.md  # 完整案例 3：零膨胀/零调整回归
  reference/
    api.md
    supported-distributions.md
```

#### Task 4.3：正式发版与 5–10 名种子用户验证（E13）
* 发布 GitHub Release `v0.1.0` 与 PyPI `omnilss`，同步更新中英文 `README`。
* 主动邀请 **5–10 名真实专业用户**（2–3 名统计学者、2–3 名医学统计/流行病学人员、2–3 名精算/数据科学人员）用真实任务测试，结构化记录安装阻塞、API 查找困难、与 R 差异及关键缺失统计量。

---

## 4. 第 31～45 天：双垂直行业标杆案例（不扩张无关底层）

### 4.1 案例一：保险赔付频率与金额建模（E14，优先开展）
完全复用 `v0.1.0` 已准入分布（`PO`, `NBI`, `NBII`, `GA`, `WEI`, `ZAGA`），使用公开或合成理赔数据交付 4 份可运行 Notebook：
```text
examples/industry/insurance/
  claim_frequency.ipynb       # PO / NBI / NBII 赔付次数建模
  claim_severity.ipynb        # GA / WEI 赔付金额建模与分位数预测
  zero_inflated_claims.ipynb  # ZAGA 零赔付比例与金额联合建模
  model_comparison.ipynb      # 候选分布 AIC/GAIC 与 Worm Plot 对比
```

### 4.2 案例二：医学人群参考曲线与生长曲线（E15 / E16，分两层推进）
* **第一层（基于 `v0.1.0` 已有分布）**：完成不同年龄组身高/体重/BMI 条件分布、人群分位数与离群分析。
* **第二层（`BCCG`/`BCPE`/`BCT` 专项准入）**：单独执行 DPQR 数值测试、R `gamlss` 参数/SE 对齐、连续年龄分位数曲线校验与分性别验证，输出专项准入报告后交付 4 份 Notebook：
```text
examples/industry/healthcare/
  anthropometric_distribution.ipynb  # 第一层：现有分布人群统计建模
  growth_curve_bccg.ipynb            # 第二层：BCCG LMS 生长曲线
  growth_curve_bcpe.ipynb            # 第二层：BCPE 生长曲线
  growth_curve_validation.ipynb      # R 对照与分年龄段 Worm Plot 校验
```

---

## 5. 第 46～60 天：`v0.2.0` 反馈驱动迭代

1. 汇总 5–10 名种子用户在真实脏数据上提交的所有收敛失败、数值警告、API 困惑与 R 差异 Issue。
2. 优先修复高频痛点并纳入自动化回归测试，发布 `v0.2.0`（含 `BCCG`/`BCPE`/`BCT` 正式准入）。
3. 基于真实用户需求投票，决定下一阶段投入优先级（Deep GAMLSS / 贝叶斯桥接 / GPU 批量拟合 / 企业服务）。

---

## 6. GitHub Milestone `OmniLSS v0.1.0` Epics 总表

| Epic | 任务名称 | 优先级 | 目标阶段 | 核心交付标准 |
| :--- | :--- | :--- | :--- | :--- |
| **E01** | `v0.1` 功能范围冻结 | P0 | 第 1 周 | `docs/release/v0.1-*.md` 3 份白名单文档 |
| **E02** | 数值稳定性与 REML/残差阻塞修复 | P0 | 第 1 周 | Link/NO/Hessian/REML 边界与极端值测试全通过 |
| **E03** | Distribution Protocol 统一 | P0 | 第 1 周 | 12–15 个首批分布按统一协议执行 |
| **E04** | RS 拟合流程稳定与 fail-closed | P0 | 第 1 周 | 核心模型稳定收敛，零静默数值失败 |
| **E05** | 多参数 Formula API + `GAMLSSRegressor` | P0 | 第 2 周 | 双入口完整建模流程跑通 |
| **E06** | 统一预测与统计摘要 API | P0 | 第 2 周 | `predict_*` 与 `summary()` 完整暴露指标与警告 |
| **E07** | 7 模型核心 R Golden Tests | P0 | 第 3 周 | `NO`/`NO+pb`/`GA`/`PO`/`NBI`/`ZAGA`/`BE` 全绿 |
| **E08** | 诊断工具统一（Q-Q/Worm/ACF/PIT） | P0 | 第 3 周 | 随机分位数残差生效，一键诊断报告可生成 |
| **E09** | 安全模型序列化（`save`/`load`） | P0 | 第 2 周 | 非 pickle 安全格式，保存加载预测一致 |
| **E10** | Windows/Linux CPU CI 与依赖精简 | P0 | 第 4 周 | 双平台安装与核心测试全通过 |
| **E11** | 文档与 3 个端到端教程 | P0 | 第 4 周 | 文档示例在干净环境 100% 可运行 |
| **E12** | CPU 性能基线 Benchmark | P1 | 第 3 周 | R / NumPy / JAX CPU 三方对比报告 |
| **E13** | PyPI 与 GitHub Release 发布 | P0 | 第 4 周 | `v0.1.0` 正式上线并启动种子用户验证 |
| **E14** | 保险理赔行业案例（4 份 Notebook） | P1 | 第 31–45 天 | `examples/industry/insurance/` 端到端可运行 |
| **E15** | `BCCG`/`BCPE`/`BCT` 专项准入验证 | P1 | 第 31–45 天 | DPQR + R 对齐 + 分位曲线专项准入报告 |
| **E16** | 医学人群与生长曲线案例（4 份 Notebook） | P1 | 第 31–45 天 | `examples/industry/healthcare/` 端到端可运行 |

---

## 7. `v0.1.0` 发布前最终验收清单（15 项全绿方可发版）

- [ ] 1. 首批 12–15 个生产分布有明确白名单文档（`docs/release/v0.1-supported-features.md`）
- [ ] 2. `NO`、`GA`、`PO` 等全部 P0 核心模型可从原始数据完整拟合
- [ ] 3. 多参数 Formula API 与 `GAMLSSRegressor` 均可正常使用
- [ ] 4. 参数估计值与标准误（SE）经过 R 对照验证
- [ ] 5. `Global Deviance`、`AIC`、`GAIC`、`EDF` 统计定义明确且与 R 对齐
- [ ] 6. `predict_params`、`predict_mean`、`predict_quantiles`、`predict_distribution` 均正常
- [ ] 7. Quantile Residuals 正确（离散分布支持固定种子的 Dunn–Smyth 随机化且向量化）
- [ ] 8. Q-Q Plot、Worm Plot、ACF、PIT/Calibration 核心诊断可用
- [ ] 9. 所有数值异常（`NaN`/`Inf`/奇异 Hessian）均 fail-closed 暴露警告，无静默掩盖
- [ ] 10. 模型安全保存与加载通过预测一致性测试（无不安全 pickle 反序列化）
- [ ] 11. 7 个核心模型 R Golden Tests 在 CI 中全部通过且零跳过
- [ ] 12. Windows CPU 安装与核心测试在 CI 中通过
- [ ] 13. Linux CPU 安装与核心测试在 CI 中通过
- [ ] 14. 文档中全部 3 个完整教程（连续/计数/零膨胀）在干净环境可一键运行
- [ ] 15. PyPI `omnilss` 上传验证通过且 GitHub Release `v0.1.0` 正式发布
