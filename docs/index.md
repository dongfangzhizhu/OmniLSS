# OmniLSS Documentation

[中文版本](index_cn.md)

OmniLSS is a Python/JAX implementation of generalized additive models for
location, scale, and shape (GAMLSS). This documentation set focuses on the
maintained project references that are present in this repository: algorithm
routing, device-aware configuration, validation gates, benchmark methodology,
architecture decisions, and development environment setup.

## Start here

- [Quickstart Tutorial](tutorials/quickstart.md) walks through installation,
  fitting, prediction, and the 22 admitted `production_safe` families.
- [Algorithm API](api/algorithms.md) documents `method="RS"`, `method="RS_JAX"`,
  `method="CG"`, and `method="auto"` routing.
- [User API Reference](api/user-api.md) summarizes Formula DSL (`nu_formula`/`tau_formula`/dict/`DataFrame`),
  `OmniLSSRegressor`, diagnostics (`plot`, `worm_plot`, `plot_centiles`, `LR_test`, `compare_models`),
  and JAX-first custom extensions.
- [Custom Extensions Guide](tutorials/tutorial-custom-extensions.md) shows how to define
  15-line `JAXDistribution` families and `register_smoother` penalized smoothers.
- [Configuration API](api/config.md) documents device-aware routing thresholds
  and configuration-file overrides.
- [CG algorithm integrity validation](validation/cg-algorithm-integrity.md)
  records the current cross-derivative implementation status and release gates.
- [WP-1.4 R vs OmniLSS Benchmark Report](benchmarks/wp14-r-vs-omnilss-benchmark.md)
  records live R 4.6.0 vs OmniLSS (`RS`, `RS_JAX`, and `batch_jax_rs_fit` `vmap`) accuracy and latency.
- [WP-2.1 10K Panel Scale Benchmark Report](benchmarks/wp21-panel-scale-benchmark.md)
  records bucketed compilation, 10,000-group `vmap`/`scan` throughput, and GCV lambda-path scaling.
- [Vertical Industry Showcases](tutorials/tutorial-industry-showcases.md)
  documents end-to-end actuarial pricing/tail risk, pediatric `BCT`/`BCPE` growth curves, and wind-power panel pipelines.

## Documentation maintenance policy

The `docs/` tree should contain maintained references, validation reports, and
architecture records. One-off sprint notes, dated closure checklists, and
placeholder pages should be kept out of the published documentation once their
content has been consolidated into the maintained references above.
