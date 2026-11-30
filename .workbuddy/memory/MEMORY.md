# OmniLSS 项目长期记忆（精简版）

> 只留"会重复踩"的判据。具体某族修了什么，看 `DEVELOPMENT_PLAN.md` 与按日日志。

## 环境
- `.venv/Scripts/python.exe`（Win 3.10.16 / JAX 0.6.2 CPU x64），`uv` 管理；`debianjaxgpu/` 是 WSL GPU 环境，**勿动**。
- `gamlss-python/`、`ondil/` **只作参考，严禁引入代码或依赖**。`R/` 是 vendored R 源码（gitignored），但**不可全信**（NBII.R 分支与活 R 相反）——语义以活 R `deparse(body())` 为准。

## 跑测试 / 工件
- 全量 600 文件 >1.5h，**8 分片**跑；**compact/回合切换会杀掉后台进程组**（表现为同秒结束、`EXIT=127/3`、截断，不是 FAILED）。长套件用**前台分批（≤10min）**或上下文短的稳定会话；输出必须实时写文件，别用 `capture_output=True`。
- 并发分片撞 `database is locked`：`omnilss.api.grpc.server` 模块级 `REGISTRY` 在 import 时写固定 `registry.sqlite3` → collection 整片 Interrupted（EXIT=2）。处置：设独立 `OMNILSS_MODEL_DB_PATH`（或 `tests/conftest.py` 按 `PYTEST_XDIST_WORKER` 隔离）。别改源码掩盖。
- 改 `omnilss/src` 或 `omnilss/tests` → 必须再生工件：`generate_coverage_artifacts.py --date` + `coverage_diff_report.py`（→ `result: OK`）+ `milestone_manifest.py --write`。**测试改完要最后再生成一次**。
- **工件再生的两个必给参数**（否则 `--check` 必挂）：`milestone_manifest.py --write <json> --collection-report <tiered_collection --json 的输出> --` 且整条链要在 `JAX_ENABLE_X64=true` 下跑（否则 `jax_enable_x64 False != True`）；`m1..m4 / layered_parity / milestone_manifest` 的 `--write` **都没有默认路径**。
- 分片跑 pytest 必须加 `--basetemp=/tmp/pt_<组>`：pytest 收尾清理旧 numbered tmpdir 会撞 WorkBuddy sandbox 的 bulk-delete guard，`SystemExit: 1` 把汇总行吃掉（日志里只剩 FAILED 列表）。
- **别再传 `-q`**：`omnilss/pyproject.toml` 的 addopts 已含 `-q`，命令行再加 = `-qq` → pytest **不打印 `N passed`**，只剩 warnings summary（曾被误判成 sandbox 吃掉汇总行）。
- 格式门禁两套标准并存：`[tool.ruff] line-length=100` 但**无 `[tool.black]`**（默认 88）→ `black --check` 42 文件红、换 100 列变 202 文件；`ci.yml` 的 lint job 有 `continue-on-error` 才没暴露，`release.yml` 是 fail-closed。见 DEVELOPMENT_PLAN D2.319。
- 工件嵌 `python_source_commit`（`git log -1 -- <module>`）→ 必须「feat 提交 → 再生成 → chore 提交」，chore 不动源文件。
- `coverage_diff_report.py --update-baseline` 会提前 return；之后必须再跑一次**无参**版本。
- `Write` 对「已存在但未 Read」的文件会静默不写 → 先 Read 或改完 `wc -l` 复核。
- `test_performance_benchmarks.py` 的 0.5s 是负载计时器不是正确性门禁：归属判定用「旧版源码跑同一批」或 median A/B，不改阈值。
- pytest 9 的 FAILED 行带 ` - <reason>` 后缀，回传 id 要 `split(" - ")[0]`。

## R parity 判据
- **活 R 对照是唯一可信 parity 证据**；bridge 用 `tests._r_bridge_helper`，family 传字符串名，`stop()` → RuntimeError。R 桥拼名要 exports 精确优先 + 大小写兜底（11 个族 R 名小写尾 `o`）。
- **rel 方向**：我们更高=缺陷；我们更低=先疑 R 提前停（两步判定：R 轨迹 + R 的 d* 评我们系数）。登记表 `_RSDEV_R_STOPPED_EARLY`，数字漂移退回 fail。
- 登记数字只在**全族流**有效；`--families` 子集会移位假警报。判 parity 前先验 R 自身自洁。
- 收敛判据是**纯绝对** deviance 变化（R `gamlss-5.R:305`），带相对项会把发散起点报成收敛。
- 算法对齐粒度是**内层循环结构**（`cyc=50`、cc=0.001、减半 break），不是外层。docstring 声称"matching R"必须逐条核源码。
- 单步制度：要观测起点/固定参数差异必须 `n.cyc=1 + i.control=glim.control(cyc=1)`。

## 收敛 / 数值
- `converged=True` 只是步长塌缩 ≠ 极小；判据是「沿梯度走一步能否降 deviance」。
- 加预算反而更差 = 发散，入口常是初值。地板正当性唯一判据：活 R 在边界另一侧是否有定义。
- `g_dev` 已是完整 deviance，别再乘 2。plateau 只是症状，根因常在别的参数。
- **AD 二阶导 ≠ IRLS 需要的二阶导**：`grad(grad(logpdf))` 是观测信息，可为正 → working weight 变负 → 发散。R 对一切数值微分族固定 `d2ldx2 = -(dldx)^2`；运行时构造族用 `build_ad_family(..., hessian_from_score=True)`。
- 截断似然在参数角落无上界（loglik→+inf）→ 数值差分散 → `scipy` 报 ABNORMAL 停在初值。用解析 score 做 `jac=True`。
- 数值库：JAX `betaln` 自带 3.5e-8 误差（手写 `_lbeta`）；`norm.ppf` 尾部 1e-5 内退化，q 类 roundtrip 断言要掩码。**跨库同名函数先做精度对照**（R `besselK(x,nu)` vs scipy `kv(nu,x)`）。
- 特殊函数取 log 必须用**指数缩放变体**（`kve`/`ive`），`maximum(x,eps)` 钳制会让 log 静默常数化（SICHEL 密度偏 1e4）。

## 族与参数传递陷阱
- `*.start` 是**参数尺度**（非 link），eta = `linkfun(mu.start)`。`mu.fix=TRUE` 是跳过子模型（停在 initial），不是给初值。
- 初值三分支（mu/sigma/nu）要**一起补**：只补 mu 不补 sigma 会落 eps 地板。通用 `target=y` fallback 只对 identity-link 安全（log-link 族漏分支 → exp(y) 爆炸）。
- 族对象 `.name` 大小写 ≠ registry key（`EXGAUS` vs `exGAUS`），分支按 `.name` 匹配，漏名/写错 = 静默 fallback。
- 标量内核**禁用** `_prepare_jax_args`（会 flatten 成 1-D → deviance 变 n 倍）；只用 `jnp.broadcast_arrays`。
- 响应域 `family$y.valid` 只能由活 R dump 生成（`tools/generate_response_domain_golden.py`），手加条目=漏检。`TRUE` 的族不要自己加限制：假拒绝比漏检更糟。
- 域闸在 `fitting.py` 最前面：用不合法数据测"更靠后的报错"会先撞 `ResponseDomainError`。
- 同一密度两实现（`dpqr_functions` vs `distributions._log_density`）必须同步改；"密度对、导数错"根因常在密度。
- kernel 基准 ≠ 工作流基准：任何「替换内核」验收都要测真实拟合工作流（Bessel 原生核单调用 1.7×，整拟合 39× 回退）。

## 部署
- `omnilss-server/Dockerfile` 以**仓库根**为构建上下文（装本地 core 源码；PyPI 没有 `omnilss==0.4.0`）；改它必须同步根 `docker-compose.yml` 的 `build.context`，否则整套 compose 静默建不起来。
- Docker Hub 直连不通；WSL Debian 有 docker/compose，可用 `docker.m.daocloud.io` 镜像解析 digest / 构建；仓库 Dockerfile 保留 canonical `python:3.11-slim@sha256:703284...`。

## 计划基线
- 计划入口：`docs/OMNILSS_MASTER_DEVELOPMENT_PLAN.md`（24 周）；技术台账 `DEVELOPMENT_PLAN.md` §23；交接 `HANDOFF.md`（已过时，以 git log + 计划为准）。
- 许可路线已选 **C**（2026-12-01）：公开层保持 GPL-3.0-or-later，商业层 `omnilss-pro` 独立进程、仅 gRPC IPC；A/B 净室拆分不启动。决策记录 `docs/architecture/stage3-clean-room-split.md`。
