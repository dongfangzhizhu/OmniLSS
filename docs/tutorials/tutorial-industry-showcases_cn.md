# 垂直行业实战样板（精算定价、临床生长曲线与新能源面板预测）

[English version](tutorial-industry-showcases.md)

本指南介绍位于 `examples/` 下的两个端到端垂直行业可运行样板，展示如何将传统 GAMLSS 可解释统计建模（Phase 0/1）与 OmniLSS 的 JAX 批量面板、Wide & Deep 与贝叶斯引擎（Phase 2）串联落地。

---

## 样板一：非寿险精算定价、再保尾部测算与车联网混合费率

脚本路径：[`examples/showcase_actuarial_pricing.py`](https://github.com/dongfangzhizhu/OmniLSS/blob/main/examples/showcase_actuarial_pricing.py)

```bash
python examples/showcase_actuarial_pricing.py
```

### 核心流程

1. **索赔频率建模（`NBI` + 暴露量偏置 `offset(log_exposure)`）**：`gamlss("claim_count ~ pb(driver_age) + veh_power + offset(log_exposure)", family=NBI())`。
2. **异方差索赔强度（`GA`）**：`gamlss("claim_sev ~ pb(driver_age) + veh_power", sigma_formula="~ veh_power", family=GA())`。
3. **零调整总损失分布甄选（`ZAGA` vs `ZAIG`）**：利用 `compare_models(..., names=["ZAGA", "ZAIG"])` 比较零调整伽马与零调整逆高斯。
4. **组合尾部分位与超赔再保险定价**：基于拟合后的 `NBI` 频率与 `GA` 严重度开展 5,000 模拟年复合分布蒙特卡洛，计算 $VaR_{95}$、$VaR_{99}$、期望短缺 $ES_{99}$ 及超赔纯保费。
5. **贝叶斯资本不确定性与车联网 Wide & Deep 费率**：
   - 使用 `sample_posterior(..., backend="jax_hmc")`（`WP-2.3`）输出严重度费率因子后验置信区间；
   - 使用 `fit_wide_deep_gamlss`（`WP-2.2`）在保持车辆功率线性费率可解释性的同时吸收车联网非线性交互项。

### 实测输出（`n=600` 保单，`5,000` 模拟年）

- 频率模型（`NBI`）：`g_dev=677.28, df=4.00`；严重度模型（`GA`）：`g_dev=7160.75, df=8.11`
- 零调整对比：`ZAGA`（`AIC=1811.82`，权重 `1.000`）显著优于 `ZAIG`（`AIC=1852.78`）
- 组合尾部风险：`mean=273,047.8`，`VaR95=321,972.7`，`VaR99=345,727.3`，`ES99=358,490.0`，`XL_PurePrem=733.87`
- 贝叶斯 HMC（`GA`）：接受率 `0.921`，`veh_power` 系数后验均值 `0.3139`（95% CI `[0.2743, 0.3553]`）
- Wide & Deep（`GA`）：Stage 1 `val_nll=8.1311` -> Stage 2 `best_val_nll=8.0768`（`deep_share=0.081`）

---

## 样板二：儿科生长发育曲线（`BCT`/`BCPE`）与多风场新能源面板预测

脚本路径：[`examples/showcase_growth_and_energy.py`](https://github.com/dongfangzhizhu/OmniLSS/blob/main/examples/showcase_growth_and_energy.py)

```bash
python examples/showcase_growth_and_energy.py
```

### 核心流程

1. **临床儿童生长百分位曲线（`BCT` vs `BCPE`）**：
   - 对 500 名儿童（0.5–18 岁）BMI 队列拟合 4 参数 `BCT` 与 `BCPE` 模型，通过 `compare_models` 对比权重，并用 `predict_quantiles` 生成单调无交叉的 `3%~97%` 参考曲线及 `wp_data` Worm Plot 去趋势诊断。
2. **异构多风场新能源概率面板预测（`fit_panel_gamlss`, `WP-2.1`）**：
   - 使用单个分桶 `vmap` + `scan` 流程同时拟合 `K=200` 个不同长度风电场站序列（`"power ~ wind_speed + pb(hour, inter=6)"`, `sigma_formula="~ wind_speed"`, `warm_start="global"`, GCV $\lambda$ 网格），并在每场站末 12 小时样本外评估 80% 预测区间覆盖率。

### 实测输出

- 生长曲线模型对比（`n=500`）：`BCT`（`AIC=2083.93`，权重 `0.413`）vs `BCPE`（`AIC=2083.22`，权重 `0.587`）
- 分位曲线校准：`monotone=True`，80% 实证覆盖率 `0.796`，94% 实证覆盖率 `0.944`，Worm Plot 越界率 `0.000`
- 能源面板（`K=200` 场站）：收敛率 **`100.0%`**，桶 `[64, 128, 256]`（填充效率 `0.694`），样本外 80% 区间覆盖率 `0.752`，`holdout_mae=3.05`
