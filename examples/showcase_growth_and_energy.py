# SPDX-License-Identifier: GPL-3.0-or-later
"""Vertical Industry Showcase 2: Pediatric Growth Curves (BCT/BCPE) & Multi-Site Energy Panel Forecasting.

Part A — Pediatric Growth Reference Curves
------------------------------------------
Fits 4-parameter Box-Cox t (BCT) and Box-Cox Power Exponential (BCPE) LMS curves,
compares AIC/weights, validates empirical centile coverage (3%..97%), and computes
detrended Worm Plot diagnostics.

Part B — Multi-Site Renewable Energy Probabilistic Forecasting (WP-2.1)
-----------------------------------------------------------------------
Simultaneously fits K heterogeneous wind/solar stations with diurnal splines
``pb(hour, inter=6)``, ``warm_start="global"``, and GCV lambda path selection via
``fit_panel_gamlss``, verifying out-of-sample 80% interval calibration & throughput.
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
    BCPE,
    BCT,
    NO,
    compare_models,
    fit_panel_gamlss,
    gamlss,
    gamlss_control,
    predict_quantiles,
)
from omnilss.worm_plot import wp_data


def run_growth_and_energy_showcase(*, seed: int = 42, fast: bool = False) -> dict[str, Any]:
    """Run both Pediatric Growth Curve (BCT/BCPE) and Multi-Site Energy Panel workflows."""
    rng = np.random.default_rng(seed)

    # ── Part A: Pediatric BMI Growth Curves (BCT vs BCPE) ───────────────────
    n_children = 260 if fast else 500
    age = np.sort(rng.uniform(0.5, 18.0, size=n_children))
    # Characteristic adiposity rebound around age 5 followed by adolescent rise
    age_centered = age - 5.5
    median_bmi = 15.6 + 0.04 * (age_centered**2) - 0.12 * age_centered + 0.8 * np.sin(age / 3.0)
    median_bmi = np.maximum(median_bmi, 13.5)
    # Right-skewed heavy-tailed positive variation
    log_noise = 0.095 * (rng.standard_t(df=7, size=n_children) + 0.18 * (rng.normal(size=n_children) ** 2 - 1.0))
    bmi = np.maximum(median_bmi * np.exp(log_noise), 10.0)
    growth_data = {"bmi": bmi, "age": age}

    ctrl = gamlss_control(n_cyc=45)
    m_bct = gamlss(
        "bmi ~ pb(age)",
        sigma_formula="~ 1",
        parameter_formulas={"nu": "~ 1", "tau": "~ 1"},
        family=BCT(),
        data=growth_data,
        control=ctrl,
        method="RS",
    )
    m_bcpe = gamlss(
        "bmi ~ pb(age)",
        sigma_formula="~ 1",
        parameter_formulas={"nu": "~ 1", "tau": "~ 1"},
        family=BCPE(),
        data=growth_data,
        control=ctrl,
        method="RS",
    )
    growth_comp = compare_models(m_bct, m_bcpe, names=["BCT", "BCPE"])

    centile_probs = [0.03, 0.10, 0.25, 0.50, 0.75, 0.90, 0.97]
    age_grid = np.linspace(1.0, 17.5, 25)
    centiles_grid = predict_quantiles(m_bct, {"age": age_grid}, quantiles=centile_probs)
    centiles_obs = predict_quantiles(m_bct, growth_data, quantiles=[0.03, 0.10, 0.90, 0.97])

    cov_80 = float(np.mean((bmi >= centiles_obs[0.10]) & (bmi <= centiles_obs[0.90])))
    cov_94 = float(np.mean((bmi >= centiles_obs[0.03]) & (bmi <= centiles_obs[0.97])))
    worm = wp_data(m_bct)

    # Check strict ordering of predicted centiles along the grid
    centile_monotone = all(
        bool(np.all(centiles_grid[centile_probs[i]] < centiles_grid[centile_probs[i + 1]]))
        for i in range(len(centile_probs) - 1)
    )

    # ── Part B: Multi-Site Renewable Energy Probabilistic Panel (WP-2.1) ────
    k_farms = 30 if fast else 200
    n_holdout = 12
    train_groups: list[dict[str, np.ndarray]] = []
    test_by_group: dict[int, dict[str, np.ndarray]] = {}
    group_ids = list(range(k_farms))

    for gid in group_ids:
        n_train = int(rng.integers(48, 141))
        n_total = n_train + n_holdout
        # Multi-day hourly time series so training covers full 0..23h diurnal cycle
        hour = np.mod(np.arange(n_total, dtype=np.float64), 24.0)
        wind = rng.uniform(1.5, 13.0, size=n_total)
        site_bias = rng.normal(0.0, 4.0)
        slope = rng.uniform(1.4, 2.8)
        diurnal = 3.5 * np.sin(2.0 * np.pi * hour / 24.0 + gid * 0.1)
        mu_kw = 18.0 + site_bias + slope * wind + diurnal
        sig_kw = np.exp(0.3 + 0.12 * wind)
        power = mu_kw + sig_kw * rng.normal(0.0, 1.0, size=n_total)

        train_groups.append(
            {
                "power": power[:n_train],
                "wind_speed": wind[:n_train],
                "hour": hour[:n_train],
            }
        )
        test_by_group[gid] = {
            "power": power[n_train:],
            "wind_speed": wind[n_train:],
            "hour": hour[n_train:],
        }

    panel_res = fit_panel_gamlss(
        "power ~ wind_speed + pb(hour, inter=6)",
        family=NO(),
        data=train_groups,
        group_ids=group_ids,
        sigma_formula="~ wind_speed",
        lambda_grid=[100.0, 10.0, 1.0, 0.1],
        smooth_criterion="GCV",
        warm_start="global",
        buckets=(64, 128, 256),
        chunk_size=64,
        max_outer=25,
    )

    preds_ho = panel_res.predict_params(test_by_group)
    z80 = float(scipy_norm.ppf(0.90))
    inside_80: list[bool] = []
    mae_list: list[float] = []
    for gid in group_ids:
        y_ho = test_by_group[gid]["power"]
        mu_ho = preds_ho[gid]["mu"]
        sig_ho = preds_ho[gid]["sigma"]
        lo = mu_ho - z80 * sig_ho
        hi = mu_ho + z80 * sig_ho
        inside_80.extend(((y_ho >= lo) & (y_ho <= hi)).tolist())
        mae_list.append(float(np.mean(np.abs(y_ho - mu_ho))))

    return {
        "growth_curves": {
            "n_children": n_children,
            "bct_bcpe_comparison": {
                row.name or row.family: {
                    "deviance": float(row.deviance),
                    "aic": float(row.aic),
                    "weight": float(row.weight or 0.0),
                }
                for row in growth_comp.rows
            },
            "centile_monotone": centile_monotone,
            "empirical_cov_80": cov_80,
            "empirical_cov_94": cov_94,
            "worm_outside_fraction": float(worm.outside_fraction),
            "median_bmi_10yr": float(centiles_grid[0.50][len(age_grid) // 2]),
        },
        "energy_panel": {
            "k_farms": k_farms,
            "converged_pct": float(100.0 * np.mean(panel_res.converged)),
            "buckets_used": list(panel_res.bucket_summary.buckets_used),
            "padding_efficiency": float(panel_res.bucket_summary.padding_efficiency),
            "models_per_sec": float(panel_res.timing["models_per_sec"]),
            "fit_s": float(panel_res.timing["fit_s"]),
            "holdout_cov_80": float(np.mean(inside_80)),
            "holdout_mae": float(np.mean(mae_list)),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = run_growth_and_energy_showcase(seed=args.seed, fast=args.fast)
    gc = summary["growth_curves"]
    ep = summary["energy_panel"]
    print("=== OmniLSS Showcase 2: Pediatric Growth Curves & Energy Panel ===")
    print(f"Growth Cohort  : n={gc['n_children']}, BCT vs BCPE={gc['bct_bcpe_comparison']}")
    print(
        f"Growth Centiles: monotone={gc['centile_monotone']}, "
        f"cov80={gc['empirical_cov_80']:.3f}, cov94={gc['empirical_cov_94']:.3f}, "
        f"worm_outside={gc['worm_outside_fraction']:.3f}"
    )
    print(
        f"Energy Panel   : K={ep['k_farms']} farms, converged={ep['converged_pct']:.1f}%, "
        f"buckets={ep['buckets_used']} (pad_eff={ep['padding_efficiency']:.3f}), "
        f"throughput={ep['models_per_sec']:.1f} models/s, "
        f"holdout_cov80={ep['holdout_cov_80']:.3f}, holdout_mae={ep['holdout_mae']:.2f}"
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
