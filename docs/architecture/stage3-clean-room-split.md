# Stage 3 洁净室拆分方案（2026-12-01，待决策稿）

> 本文件是**方案**，不是完成报告。所有数字均来自当前工作树实测（HEAD `68f8d6c`）。
> 计划出处：`docs/OMNILSS_MASTER_DEVELOPMENT_PLAN.md` Stage 3 / Weeks 15–18。

## 1. 一句话结论

**当前不存在 Apache-2.0 核心，也不存在「装 `omnilss` 就规避 GPL」的路径。**
`omnilss/pyproject.toml` 仍是 `GPL-3.0-or-later`，`R/` 移植实现仍在主包内；
`omnilss-r-compat` 只有 2 个源文件，靠 `importlib` 从 `omnilss` 转发 18 个符号，
是再导出 shim，不是物理拆分。**改 SPDX 头不等于完成拆分**，只是错误声明。

## 2. 事实基线（实测）

| 项目 | 实测值 | 出处 |
|---|---|---|
| `omnilss/src/omnilss` Python 文件 | 290 | 目录遍历 |
| 顶层平铺模块 | 209 | 同上 |
| `distributions_*` 模块 | 31 | 同上 |
| 带 SPDX 头的文件 | 32（全部 `GPL-3.0-or-later`） | grep |
| 净室审计「候选核心」文件 | 7 | `tools/clean_room_audit.py --json` |
| 这 7 个文件总行数 | 5,912 | `wc` 累加 |
| `omnilss-r-compat` 源文件 | 2（`__init__.py` / `registry.py`） | 目录遍历 |
| shim 转发符号 | 18 | `R_COMPAT_LEGACY_SYMBOLS` |
| 旗舰族 builder | 19（模块注释称 + 6 core spec = 25） | `FLAGSHIP_SPEC_BUILDERS` |
| 依赖 `links.py` 的模块 | 41 | AST 依赖扫描 |
| 依赖 `penalties.py` / `bsplines.py` | 15 / 11 | 同上 |
| 依赖 `dpqr_functions.py` 的模块 | 50 | 同上 |

**候选核心 7 文件**：`algorithms/jax_rs_core.py`(1514)、`jax_rs_batch.py`(1553)、
`jax_family_specs.py`(927)、`jax_flagship_specs.py`(1281)、`smoothers/bsplines.py`(332)、
`smoothers/penalties.py`(155)、`api/http/job_queue.py`(150)。
它们的外部依赖只有 `..links` / `jax` / `numpy` / `scipy`（`job_queue` 无依赖），
即**最小可迁移闭集是 7 + `links.py` = 6,288 行**。

**关键反例**：`dpqr_functions.py` 被 50 个模块依赖，`fitting.py`(2484 行) 还要
`custom_smoother` / `design_schema` / `formula_parser` / `predict_gamlss_23_12_21` 等。
所以「把 R 代码搬到一个子目录」不是拆分；必须先把依赖方向倒过来。

## 3. 法律前置（必须先决策，代码无法替你决定）

阶段计划要求 Apache-2.0 / 商业双许可核心，并「零 R 源码逐行翻译残留」。
当前 32 个带 SPDX 头的文件全是 GPL，候选核心里 `bsplines.py` / `penalties.py` /
`links.py` 都带 **R reference** 注释。三条可选路线：

- **A. 真净室重写（计划书路线）**：只用公开文献重写核心 25 族 + RS/CG/面板/WideDeep/Bayes
  + 等距 pb + REML/GCV + Formula/预测引擎；每个文件附来源清单（论文/公式/作者/日期），
  旧 GPL 实现整体留在 `omnilss-r-compat`。完成后由第三方做代码相似度扫描。
  **优点**：法律路径最干净。**代价**：约 4 周，且不能靠脚本自动生成。
- **B. 取得版权人书面同意改双许可**：若全部贡献者同意，可把现有文件 relicence。
  **前提**：完整贡献者清单 + 书面授权；目前仓库里没有这份证据。
- **C. 放弃 Apache-2.0 目标**：公开层保持 GPL-3.0-or-later，商业化只在独立进程的
  `omnilss-pro` 中做（现有一半已是这样）。**优点**：最快。**代价**：金融机构法务顾虑
  不消除，与阶段验收 KPI 不符。

**建议**：先把 A 限制在 §2 的 6,288 行闭集做「试点净室」，用 P0 门禁证明可审计，
再决定是否扩到 25 族；不要在最外围 31 个 `distributions_*` 上开工。

## 4. 目标结构与依赖方向

```
omnilss-core   (Apache-2.0 / 商业双许可, 待法律确认)
  links.py, algorithms/jax_rs_core.py, jax_rs_batch.py,
  jax_family_specs.py, jax_flagship_specs.py,
  smoothers/bsplines.py, smoothers/penalties.py, api/http/job_queue.py
        ▲                       ▲
        │ 只向下依赖            │ 只向下依赖
omnilss (GPL-3.0-or-later)   omnilss-pro (LicenseRef-OmniLSS-Commercial)
  R 移植族 / dpqr_functions    仅 gRPC IPC，禁止 import omnilss
  fitting / formula / predict
        │
        └── omnilss-r-compat (GPL-3.0-or-later)：物理承接 legacy 实现，
            对上兼容 R 符号名，对下可依赖 core，绝不反向依赖 omnilss。
```

**硬规则（与现有 `clean_room_audit` 一致并扩展）**：
1. core 不得 import 任何 legacy 前缀（`FORBIDDEN_LEGACY_IMPORT_PREFIXES` 已有 19 项）。
2. core 不得 import `omnilss` 或 `omnilss_pro`。
3. pro 不得 import `omnilss`（现有门禁已验）。
4. r-compat 可以 import core，**不可**被 core import；兼容 shim 的目标是最终变成实体实现。

## 5. 分阶段执行与门禁

| 阶段 | 动作 | 完成判据（可自动） |
|---|---|---|
| P0 来源清单 | 对 6,288 行逐文件写 provenance：作者、commit 范围、公式出处、是否参照 R 源码 | 每个文件有 manifest 条目；缺一条 fails；**法律结论仍需人签** |
| P1 包骨架 | 新建 `omnilss-core/` 发行包，先只放 `links.py` + `bsplines.py` + `penalties.py` + `job_queue.py` | 独立 `pip install -e omnilss-core` 后可 import；SPDX 与 pyproject 一致；license 测试绿 |
| P2 算法下沉 | 搬 4 个 JAX 算法文件；保留 `omnilss.algorithms.*` 的再导出别名 | 41 个 `links` 消费者、15 个 `penalties`、11 个 `bsplines` 消费者全部通过；`test_package_import_surface` 无悬空引用 |
| P3 依赖倒置 | 把 `dpqr_functions` 的 50 个消费者逐个改为只依赖 core 的族规格接口 | core→legacy import 静态扫描为 0；r-compat 不再需要 import `omnilss` 才能解析符号 |
| P4 兼容层实体化 | 18 个 R 符号的实现搬到 r-compat，`omnilss` 只留薄别名 | `omnilss-r-compat` 单独安装可跑其 1 个测试；`omnilss` 不再包含 R 移植实现 |
| P5 验收 | 第三方相似度扫描、JOSS 与 Stage-3 KPI 对齐 | 扫描报告入库；CI 全绿；发布流水线 lint 门禁（现 black/ruff 已净空）通过 |

每步都必须按仓库纪律提交：`feat → 再生工件 → chore`，否则工件内嵌的
`python_source_commit` 会立刻 stale。

## 6. 明确不验证 / 不声称

- **本文件没有法律结论**：Apache-2.0 是否可用，取决于 §3 的 A/B/C 决策与授权证据。
- 没有做第三方代码相似度扫描；AST 依赖扫描和 R-reference 注释计数**不能**替代它。
- `omnilss-pro` 仍是原型，Helm 套件与 VPC 私有化尚未做完。
- GPU parity 工件仍是 CPU 生成（`gpu_available=false`），需在 WSL GPU 环境重跑。
- 2–3 家企业 POC 没有开始；本方案不含销售/变现验证。

## 7. 立即需要拍板的问题

1. §3 走 A / B / C 哪条？若 A，试点闭集是否就按 §2 的 6,288 行？
2. 双许可中的商业条款是否复用 `LicenseRef-OmniLSS-Commercial`，还是另立 SKU？
3. 是否允许在 P0 完成前就建立 `omnilss-core` 空包骨架（SPDX 先标 GPL，
   法律结论下来后再翻）？——**建议不允许**，避免又出现「头改了、实现没改」的假完成。
