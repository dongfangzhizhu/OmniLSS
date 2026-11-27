---
title: 'OmniLSS: JAX-Accelerated Generalized Additive Models for Location, Scale and Shape in Python'
tags:
  - Python
  - JAX
  - statistical modeling
  - GAMLSS
  - distributional regression
  - Bayesian inference
authors:
  - name: OmniLSS contributors
    orcid: 0000-0000-0000-0000
    affiliation: 1
affiliations:
  - name: Independent Research Group
    index: 1
date: 2026-11-28
bibliography: paper.bib
---

> *[中文版本 (Chinese Translation)](paper_cn.md)*

# Summary

OmniLSS is a Python package for Generalized Additive Models for Location, Scale and
Shape (GAMLSS) [@rigby2005] built on NumPy, SciPy, and JAX [@jax2018]. It brings
multi-parameter distributional regression---where location ($\mu$), scale ($\sigma$),
skewness ($\nu$), and kurtosis ($\tau$) are modeled simultaneously via linear effects,
penalized splines, random effects, neural networks, and Bayesian posteriors---into
modern Python scientific computing and accelerator workflows.

Beyond faithfully reproducing core R `gamlss` [@stasinopoulos2007] estimators
(Rigby-Stasinopoulos RS, Cole-Green CG, REML/GCV smoothing selection [@wood2011],
randomized quantile residuals [@dunn1996], detrended worm plots [@vanbuuren2001],
and Huber-White sandwich covariances), OmniLSS establishes three JAX-native extensions:
(1) bucket-compiled `jax.vmap` / `jax.lax.scan` panel fitting at multi-thousand-model
scale, (2) Structured Additive Wide & Deep GAMLSS [@rugamer2023] with pre-norm
`TabularResNet` [@gorishniy2021] and orthogonality regularization, and (3) a Bayesian
bridge combining Newton-polished Laplace approximations, pure-JAX preconditioned HMC,
and zero-boilerplate exporters to NumPyro [@phan2019] and BlackJAX [@cabezas2024].

# Statement of Need

While the R `gamlss` ecosystem [@stasinopoulos2007] defines the statistical gold
standard for distributional regression, production machine learning, quantitative
insurance pricing, clinical growth-chart pipelines, and probabilistic energy forecasting
increasingly standardize on Python and hardware-accelerated array libraries.
Practitioners in these settings face three persistent gaps:

1. **Single-model R interpreters cannot scale to thousands of independent cohorts.**
   Fitting per-store, per-tariff, or per-wind-farm GAMLSS models sequentially in R
   requires seconds to minutes per grid search and lacks vectorized batch compilation.
2. **Pure neural networks sacrifice parametric interpretability and smoothness.**
   Risk-regulated domains require auditable parametric slopes and penalized splines
   alongside high-dimensional nonlinear interactions.
3. **Transitioning from fast frequentist exploration to Bayesian uncertainty requires
   manual model re-coding.** Practitioners rarely have an automated bridge from REML/RS
   estimates to Gaussian Markov Random Field (GMRF) priors [@klein2015] and well-preconditioned MCMC.

OmniLSS resolves all three bottlenecks inside a lazy-loading Python library (59.4 ms cold
import without preloading `jax`, `scipy.stats`, or `pandas`) backed by explicit R
golden-artifact regression gates and an Open-Core gRPC service boundary.

# Software Architecture and Methodology

OmniLSS exposes both an R-aligned formula DSL (`gamlss("y ~ pb(x)", ...)`) supporting
146 distributions and 22 link functions (tracked with per-symbol parity provenance) and
a `scikit-learn`-compatible `OmniLSSRegressor` estimator. Penalized P-splines [@eilers1996]
(`pb()`, `ps()`), cubic splines (`cs()`), and random effects (`re()`) avoid $O(n^2)$ hat
matrices via $p \times p$ eigendecomposition for REML [@wood2011] and unweighted/weighted
GCV, while Fisher/Huber-White sandwich covariances (`vcov`/`rvcov`) leverage `jax.hessian`
with fallbacks. Diagnostic panels (`plot()`, `worm_plot()`, `plot_centiles()`,
`LR_test()`, and `compare_models()`) verify distributional calibration, and custom
2--4 parameter families (`JAXDistribution`) and smoothers (`register_smoother`) can be
authored declaratively in under 20 lines of code using JAX autodiff.

# JAX-Native Capabilities Beyond Classical GAMLSS

- **Vectorized & Bucketed Panel Engine (`fit_panel_gamlss`, `batch_jax_rs_fit_bucketed`)**:
  Fuses the RS loop into module-cached XLA graphs using `jax.lax.while_loop` and
  `jax.lax.fori_loop`, supports heterogeneous per-model smoothing penalties inside
  `jax.vmap`, pads variable-length cohorts into power-of-two buckets with zero-weight
  masking, chunks arbitrarily large workloads through `jax.lax.scan`, and evaluates
  decreasing $\lambda$ grids via warm-started `vmap(scan)`.
- **Structured Additive Neural Networks (`WideDeepGAMLSS`)**:
  Pairs an interpretable GAMLSS formula wide branch (`pb()`/`ps()` splines + linear terms)
  with a Flax/Optax `TabularResNet` [@gorishniy2021] or MLP deep residual branch,
  initialized via a two-stage RS warm-start with zero-initialized deep heads, dual-rate
  Optax scheduling, and wide-deep orthogonality regularization [@rugamer2023].
- **JAX Bayesian Bridge (`laplace_approximation`, `sample_posterior`, `to_numpyro_model`, `to_blackjax_logdensity`)**:
  Translates fitted `GAMLSSModel` likelihoods, offsets, weights, and smooth penalty
  matrices $\lambda P_k$ into proper GMRF priors [@klein2015], performs `jax.hessian`
  damped-Newton MAP refinement, runs pure-JAX Cholesky-whitened multi-chain HMC with
  split-$\hat{R}$ and ESS diagnostics, and exports directly to NumPyro NUTS [@phan2019]
  and BlackJAX [@cabezas2024].

# Validation and Benchmarking

All benchmarks and parity checks distinguish cold XLA compilation time from warm
steady-state execution on CPU (`float64`, `Windows-10`, Python 3.10.19, JAX 0.6.2)
against live `R 4.6.0` (`gamlss 5.5.0`):

- **Single-model R Parity & Speed (WP-1.4)**: Across `NO`, `GA`, `PO`, `WEI`, and `TF`
  ($n \in [1000, 20000]$), NumPy RS agrees with R global deviance within
  $|\Delta D| \le 2.2 \times 10^{-4}$, while compiled warm `RS_JAX` achieves $6.37\times$
  (`NO`), $6.93\times$ (`GA`), and $17.93\times$ (`WEI`) speedups over R at $n=20{,}000$.
- **Panel Batch & 10,000-Series Scale (WP-2.1)**: On $K=10{,}000$ independent series
  ($n=50$, `chunk_size=512`), chunked `jax.vmap` completes in $3.35\text{ s}$ warm for `NO`
  ($2{,}985.7\text{ models/s}$, $100\%$ converged) and $4.10\text{ s}$ for `GA`
  ($2{,}437.8\text{ models/s}$). On $K=1{,}000$ nonlinear spline series over a 6-point GCV
  $\lambda$ grid ($6{,}000$ penalized fits in a single `vmap(scan)` graph), warm evaluation
  completes in $1.32\text{ s}$ ($4{,}530.3\text{ fits/s}$).
- **Automated Gate Suite**: Continuous verification covers over 6,000 collected test
  cases across core, server, commercial gRPC boundary, and benchmark tiers, enforcing frozen
  family/link/formula/prediction contracts and R symbol coverage tracking.

# Vertical Domain Applications

Two self-contained showcase pipelines demonstrate domain workflows under `examples/`:

1. **Non-Life Insurance Pricing & Tail Risk (`examples/showcase_actuarial_pricing.py`)**:
   Combines Negative Binomial (`NBI`) claim frequency with `offset(log_exposure)`,
   heteroscedastic Gamma (`GA`) claim severity, Zero-Adjusted Gamma vs Inverse-Gaussian
   (`ZAGA` vs `ZAIG`) model selection, Monte Carlo compound portfolio solvency (`VaR95`,
   `VaR99`, `ES99`, and excess-of-loss pure premium), Bayesian HMC tariff credible
   intervals, and telematics `WideDeepGAMLSS` augmentation (improving `GA` validation NLL
   from $8.1311$ Stage 1 to $8.0768$).
2. **Pediatric Growth Curves & Wind-Farm Panel Forecasting (`examples/showcase_growth_and_energy.py`)**:
   Compares 4-parameter `BCT` and `BCPE` centile curves (`80%` empirical coverage $0.796$,
   `94%` coverage $0.944$, worm-plot outlier fraction $0.000$) alongside bucketed
   multi-site wind-power panel regression (`K=200` heterogeneous stations, $100\%$
   convergence, `fit_panel_gamlss`).

# Limitations and Governance

R parity coverage varies by family tier and is explicitly inventoried in machine-checked
provenance manifests rather than claimed uniformly across all 146 exported families. Single
small fits without repeated structure can be slower under JAX JIT due to compilation
overhead; therefore, NumPy `RS` remains the conservative default unless dataset size or
batch structure justifies XLA dispatch. Commercial orchestration and AutoML governance layers
(`omnilss-pro`) interact strictly across an out-of-process gRPC boundary to preserve GPL-3.0
license clarity.

# Acknowledgements

OmniLSS builds upon the foundational statistical methodology established by R. A. Rigby,
D. M. Stasinopoulos, R. A. Cole, P. J. Green, S. van Buuren, and S. N. Wood, as well as the
open-source JAX, Flax, Optax, NumPyro, and BlackJAX developer communities.

# References
