# Vertical Industry Showcases (Actuarial Pricing, Growth Curves & Energy Panels)

[中文版本](tutorial-industry-showcases_cn.md)

This guide documents the two reproducible domain pipelines under `examples/`, bringing
together classical GAMLSS interpretability (Phase 0/1) with OmniLSS's JAX-native
panel, Wide & Deep, and Bayesian engines (Phase 2).

---

## Showcase 1: Non-Life Insurance Pricing, Reinsurance Tail Risk & Telematics

Script: [`examples/showcase_actuarial_pricing.py`](https://github.com/dongfangzhizhu/OmniLSS/blob/main/examples/showcase_actuarial_pricing.py)

```bash
python examples/showcase_actuarial_pricing.py
```

### Workflow Stages

1. **Claim Frequency (`NBI` + Exposure Offset)**:
   `gamlss("claim_count ~ pb(driver_age) + veh_power + offset(log_exposure)", family=NBI())`
2. **Heteroscedastic Severity (`GA`)**:
   `gamlss("claim_sev ~ pb(driver_age) + veh_power", sigma_formula="~ veh_power", family=GA())`
3. **Zero-Adjusted Aggregate Loss (`ZAGA` vs `ZAIG`)**:
   Compares zero-adjusted Gamma and Inverse Gaussian aggregate losses via `compare_models(..., names=["ZAGA", "ZAIG"])`.
4. **Portfolio Solvency & Excess-of-Loss Pricing**:
   Runs compound Negative-Binomial + Gamma Monte Carlo across 5,000 simulated portfolio years
   to compute $VaR_{95}$, $VaR_{99}$, Expected Shortfall $ES_{99}$, and XL stop-loss pure premium.
5. **Bayesian Capital Uncertainty & Telematics Wide & Deep Tariff**:
   - Samples severity coefficients via `sample_posterior(model, backend="jax_hmc")` (`WP-2.3`);
   - Augments `claim_sev ~ veh_power` with telematics ResNet features via `fit_wide_deep_gamlss(...)` (`WP-2.2`).

### Verified Live Output (`n=600` policies, `5,000` MC years)

- Frequency (`NBI`): `g_dev=677.28, df=4.00`
- Severity (`GA`): `g_dev=7160.75, df=8.11`
- Zero-Adjusted Selection: `ZAGA` (`AIC=1811.82`, weight `1.000`) vs `ZAIG` (`AIC=1852.78`)
- Portfolio Tail: `mean=273,047.8`, `VaR95=321,972.7`, `VaR99=345,727.3`, `ES99=358,490.0`, `XL_PurePrem=733.87`
- Bayes HMC (`GA`): `accept=0.921`, `veh_power` slope posterior `0.3139` (`95% CI [0.2743, 0.3553]`)
- Wide & Deep (`GA`): Stage 1 `val_nll=8.1311` -> Stage 2 `best_val_nll=8.0768` (`deep_share=0.081`)

---

## Showcase 2: Pediatric Growth Curves (`BCT`/`BCPE`) & Multi-Site Energy Panels

Script: [`examples/showcase_growth_and_energy.py`](https://github.com/dongfangzhizhu/OmniLSS/blob/main/examples/showcase_growth_and_energy.py)

```bash
python examples/showcase_growth_and_energy.py
```

### Workflow Stages

1. **Clinical Growth Reference Centiles (`BCT` vs `BCPE`)**:
   - Fits 4-parameter Box-Cox $t$ (`BCT`) and Box-Cox Power Exponential (`BCPE`) LMS curves on pediatric BMI (`n=500`, age `0.5..18`);
   - Extracts strictly monotone `3%, 10%, 25%, 50%, 75%, 90%, 97%` reference centiles with `predict_quantiles()`;
   - Audits calibration with empirical band coverage and detrended Worm Plot diagnostics (`wp_data`).
2. **Heterogeneous Multi-Site Wind-Power Panel (`fit_panel_gamlss`, `WP-2.1`)**:
   - Jointly fits `K=200` variable-length wind-farm series (`48..140` hours each + 12-hour holdout) using
     `"power ~ wind_speed + pb(hour, inter=6)"`, `sigma_formula="~ wind_speed"`, `warm_start="global"`,
     GCV $\lambda$-path scanning, and buckets `(64, 128, 256)`.

### Verified Live Output

- Growth Model Comparison (`n=500`): `BCT` (`AIC=2083.93`, weight `0.413`) vs `BCPE` (`AIC=2083.22`, weight `0.587`)
- Growth Centiles: `monotone=True`, empirical `[10%, 90%]` coverage `0.796`, `[3%, 97%]` coverage `0.944`, `worm_outside=0.000`
- Energy Panel (`K=200` farms): `converged=100.0%`, buckets `[64, 128, 256]` (`padding_efficiency=0.694`), `holdout_cov80=0.752`, `holdout_mae=3.05`
