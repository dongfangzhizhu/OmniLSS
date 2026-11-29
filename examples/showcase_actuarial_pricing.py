# SPDX-License-Identifier: GPL-3.0-or-later
"""Vertical Industry Showcase 1: Actuarial Insurance Pricing, Zero-Adjusted Loss & Tail Risk.

Demonstrates an end-to-end non-life insurance pricing & solvency workflow:
1. Claim Frequency  : Negative Binomial (NBI) with exposure offset + smooth driver-age spline.
2. Claim Severity   : Gamma (GA) heteroscedastic regression for positive claim sizes.
3. Total Loss Model : Zero-Adjusted Gamma (ZAGA) vs Zero-Adjusted IG (ZAIG) comparison.
4. Portfolio Tail Risk : Compound frequency-severity Monte Carlo for VaR_95, VaR_99, ES_99 & XL layer.
5. Capital & Telematics : Bayesian HMC parameter credible intervals (WP-2.3) + Wide & Deep tariff (WP-2.2).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_OMNILSS_SRC = _REPO_ROOT / "omnilss" / "src"
if str(_OMNILSS_SRC) not in sys.path:
    sys.path.insert(0, str(_OMNILSS_SRC))

import numpy as np
from scipy.stats import norm as scipy_norm

from omnilss import (
    GA,
    NBI,
    ZAGA,
    ZAIG,
    compare_models,
    gamlss,
    gamlss_control,
    sample_posterior,
)
from omnilss.deep import fit_wide_deep_gamlss


def _simulate_motor_portfolio(n_policies: int, seed: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    driver_age = rng.uniform(19.0, 72.0, size=n_policies)
    veh_power = rng.normal(0.0, 1.0, size=n_policies)
    exposure_yr = rng.uniform(0.35, 1.0, size=n_policies)
    log_exposure = np.log(exposure_yr)

    telematics_u1 = rng.uniform(-1.5, 1.5, size=n_policies)
    telematics_u2 = rng.uniform(-1.5, 1.5, size=n_policies)

    # Nonlinear young/senior driver risk curve + vehicle power effect
    age_std = (driver_age - 42.0) / 15.0
    eta_freq = -1.6 + 0.45 * np.exp(-0.8 * age_std) + 0.35 * veh_power + log_exposure
    mu_freq = np.exp(eta_freq)
    sigma_freq = 0.45
    shape_nb = 1.0 / sigma_freq
    rate_nb = shape_nb / mu_freq
    lam_mix = rng.gamma(shape=shape_nb, scale=1.0 / rate_nb)
    claim_count = rng.poisson(lam_mix).astype(np.float64)

    # Severity portfolio (positive claims)
    n_sev = max(180, int(round(0.75 * n_policies)))
    sev_age = rng.uniform(19.0, 72.0, size=n_sev)
    sev_power = rng.normal(0.0, 1.0, size=n_sev)
    sev_u1 = rng.uniform(-1.5, 1.5, size=n_sev)
    sev_u2 = rng.uniform(-1.5, 1.5, size=n_sev)
    sev_age_std = (sev_age - 42.0) / 15.0
    mu_sev = np.exp(7.1 + 0.25 * (sev_age_std**2) + 0.30 * sev_power + 0.35 * np.sin(sev_u1 * sev_u2))
    sigma_sev = np.exp(-0.85 + 0.18 * sev_power)
    shape_sev = 1.0 / (sigma_sev**2)
    claim_sev = rng.gamma(shape=shape_sev, scale=mu_sev / shape_sev)

    # Zero-adjusted annual aggregate loss (in $1,000 units for natural log-link scaling)
    p_zero = 1.0 / (1.0 + np.exp(-(-0.5 + 0.025 * (driver_age - 42.0) - 0.3 * veh_power)))
    is_zero = rng.binomial(1, p_zero).astype(bool)
    mu_pos = np.exp(0.8 + 0.35 * veh_power)
    shape_pos = 1.0 / (0.50**2)
    pos_loss = rng.gamma(shape=shape_pos, scale=mu_pos / shape_pos)
    total_loss = np.where(is_zero, 0.0, np.maximum(pos_loss, 1e-3))

    policy_data = {
        "claim_count": claim_count,
        "driver_age": driver_age,
        "veh_power": veh_power,
        "exposure_yr": exposure_yr,
        "log_exposure": log_exposure,
        "total_loss": total_loss,
    }
    sev_data = {
        "claim_sev": claim_sev,
        "driver_age": sev_age,
        "veh_power": sev_power,
        "telematics_u1": sev_u1,
        "telematics_u2": sev_u2,
    }
    return policy_data, sev_data


def run_actuarial_showcase(*, seed: int = 42, fast: bool = False) -> dict[str, Any]:
    """Run the full Actuarial Pricing, Reinsurance Tail Risk, Bayes & Wide-Deep Showcase."""
    n_policies = 240 if fast else 600
    n_sim = 1500 if fast else 5000
    policy_data, sev_data = _simulate_motor_portfolio(n_policies=n_policies, seed=seed)

    # 1. Frequency (NBI with offset) & 2. Heteroscedastic Severity (GA)
    m_freq = gamlss(
        "claim_count ~ pb(driver_age) + veh_power + offset(log_exposure)",
        sigma_formula="~ 1",
        family=NBI(),
        data=policy_data,
        method="RS",
    )
    # 严选体量（n_sev=180）下 GA + pb() 需要 21 个外层循环才满足 R 的绝对
    # deviance 判据（默认 n_cyc=20 恰好差一轮）。这里显式给 30 轮，而不是把
    # 断言放宽：实测 20/50/100/200 轮的 deviance 分别是
    # 2906.1623 / 2906.1629 / 2906.1629 / 2906.1629，多给预算并不会让结果变差，
    # 说明这是「差一轮」而不是发散。
    m_sev = gamlss(
        "claim_sev ~ pb(driver_age) + veh_power",
        sigma_formula="~ veh_power",
        family=GA(),
        data=sev_data,
        method="RS",
        control=gamlss_control(n_cyc=30),
    )

    # 3. Zero-adjusted aggregate loss: ZAGA vs ZAIG comparison
    ctrl = gamlss_control(n_cyc=40)
    m_zaga = gamlss(
        "total_loss ~ veh_power",
        sigma_formula="~ 1",
        parameter_formulas={"nu": "~ driver_age"},
        family=ZAGA(),
        data=policy_data,
        control=ctrl,
        method="RS",
    )
    m_zaig = gamlss(
        "total_loss ~ veh_power",
        sigma_formula="~ 1",
        parameter_formulas={"nu": "~ driver_age"},
        family=ZAIG(),
        data=policy_data,
        control=ctrl,
        method="RS",
    )
    comp = compare_models(m_zaga, m_zaig, names=["ZAGA", "ZAIG"])

    # 4. Compound Portfolio Tail Risk (VaR_95, VaR_99, ES_99 & XL Reinsurance Layer)
    rng_mc = np.random.default_rng(seed + 101)
    freq_mu = np.asarray(m_freq.fitted_values["mu"], dtype=np.float64)
    freq_sigma = max(float(np.mean(np.asarray(m_freq.fitted_values["sigma"]))), 1e-4)
    sev_mu_policies = np.asarray(
        m_sev.predict(newdata=policy_data, what="mu", type="response"), dtype=np.float64
    )
    sev_sig_policies = np.asarray(
        m_sev.predict(newdata=policy_data, what="sigma", type="response"), dtype=np.float64
    )

    # Simulate total portfolio annual aggregate loss across n_sim years
    nb_shape = 1.0 / freq_sigma
    portfolio_losses = np.empty(n_sim, dtype=np.float64)
    g_shape_pol = 1.0 / np.maximum(sev_sig_policies**2, 1e-4)
    g_scale_pol = sev_mu_policies / g_shape_pol
    for s_idx in range(n_sim):
        lam_s = rng_mc.gamma(shape=nb_shape, scale=freq_mu / nb_shape)
        counts_s = rng_mc.poisson(lam_s)
        total_s = 0.0
        nonzero = np.nonzero(counts_s)[0]
        if nonzero.size > 0:
            rep_idx = np.repeat(nonzero, counts_s[nonzero])
            total_s = float(
                np.sum(rng_mc.gamma(shape=g_shape_pol[rep_idx], scale=g_scale_pol[rep_idx]))
            )
        portfolio_losses[s_idx] = total_s

    mean_loss = float(np.mean(portfolio_losses))
    var_95 = float(np.quantile(portfolio_losses, 0.95))
    var_99 = float(np.quantile(portfolio_losses, 0.99))
    tail_99 = portfolio_losses[portfolio_losses >= var_99]
    es_99 = float(np.mean(tail_99)) if tail_99.size > 0 else var_99
    xl_retention = var_95
    xl_pure_premium = float(np.mean(np.maximum(portfolio_losses - xl_retention, 0.0)))

    # 5a. Bayesian HMC Capital Uncertainty on Severity Tariff
    m_sev_lin = gamlss(
        "claim_sev ~ driver_age + veh_power",
        sigma_formula="~ veh_power",
        family=GA(),
        data=sev_data,
        method="RS",
    )
    bayes_post = sample_posterior(
        m_sev_lin,
        backend="jax_hmc",
        num_warmup=80 if fast else 200,
        num_draws=100 if fast else 250,
        num_chains=2,
        seed=seed,
    )
    ci_mu = bayes_post.credible_intervals(0.95)["mu"]

    # 5b. Wide & Deep Telematics Tariff (Linear + Spline wide vs Telematics ResNet)
    wd_res = fit_wide_deep_gamlss(
        "claim_sev ~ veh_power",
        family=GA(),
        data=sev_data,
        sigma_formula="~ veh_power",
        deep_features=("telematics_u1", "telematics_u2"),
        backbone="resnet",
        hidden_dims=(16, 16),
        n_epochs=20 if fast else 45,
        validation_split=0.2,
        orthogonalize_deep=True,
        orth_reg_weight=0.1,
        random_seed=seed,
    )
    vdecomp = wd_res.variance_decomposition(sev_data)

    return {
        "n_policies": n_policies,
        "n_mc_years": n_sim,
        "frequency_nbi": {
            "g_dev": float(m_freq.g_dev),
            "df_fit": float(m_freq.df_fit),
            "converged": bool(m_freq.converged),
        },
        "severity_ga": {
            "g_dev": float(m_sev.g_dev),
            "df_fit": float(m_sev.df_fit),
            "converged": bool(m_sev.converged),
        },
        "zero_adjusted_comparison": {
            row.name or row.family: {
                "deviance": float(row.deviance),
                "aic": float(row.aic),
                "weight": float(row.weight or 0.0),
            }
            for row in comp.rows
        },
        "tail_risk": {
            "mean_loss": mean_loss,
            "var_95": var_95,
            "var_99": var_99,
            "es_99": es_99,
            "xl_retention": xl_retention,
            "xl_pure_premium": xl_pure_premium,
        },
        "bayesian_severity_hmc": {
            "accept_rate": float(bayes_post.accept_rate),
            "veh_power_mean": float(ci_mu["mean"][2]),
            "veh_power_ci95": [float(ci_mu["lower"][2]), float(ci_mu["upper"][2])],
        },
        "wide_deep_telematics": {
            "stage1_val_nll": float(wd_res.history["stage1_val_nll"]),
            "best_val_nll": float(min(wd_res.history["val_nll"])),
            "mu_deep_share": float(vdecomp["mu"]["deep_share"]),
            "mu_wide_deep_corr": float(vdecomp["mu"]["wide_deep_corr"]),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = run_actuarial_showcase(seed=args.seed, fast=args.fast)
    print("=== OmniLSS Showcase 1: Actuarial Pricing & Tail Risk ===")
    print(f"Policies: {summary['n_policies']} | MC Years: {summary['n_mc_years']}")
    print(f"Frequency (NBI) : g_dev={summary['frequency_nbi']['g_dev']:.2f}, df={summary['frequency_nbi']['df_fit']:.2f}")
    print(f"Severity  (GA)  : g_dev={summary['severity_ga']['g_dev']:.2f}, df={summary['severity_ga']['df_fit']:.2f}")
    print(f"ZAGA vs ZAIG    : {summary['zero_adjusted_comparison']}")
    tr = summary["tail_risk"]
    print(
        f"Portfolio Tail  : mean={tr['mean_loss']:.1f}, VaR95={tr['var_95']:.1f}, "
        f"VaR99={tr['var_99']:.1f}, ES99={tr['es_99']:.1f}, XL_PurePrem={tr['xl_pure_premium']:.2f}"
    )
    bh = summary["bayesian_severity_hmc"]
    print(
        f"Bayes HMC (GA)  : accept={bh['accept_rate']:.3f}, "
        f"veh_power={bh['veh_power_mean']:.4f} CI95={bh['veh_power_ci95']}"
    )
    wd = summary["wide_deep_telematics"]
    print(
        f"Wide&Deep (GA)  : Stage1 val_nll={wd['stage1_val_nll']:.4f} -> "
        f"Best val_nll={wd['best_val_nll']:.4f} (deep_share={wd['mu_deep_share']:.3f})"
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
