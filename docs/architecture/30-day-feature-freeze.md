# 30-Day Architecture Freeze

[中文版本](30-day-feature-freeze_cn.md)

## Objective

OmniLSS is in a complexity-control phase. For the next 30 days, the project goal
is **architecture stabilization**, not feature expansion.

## Freeze Scope

Do not add:

- new distributions
- new optimizers
- new formula syntax
- new wrappers
- new smoothing methods
- GUI, SaaS, AutoML, or broad platform features

Allowed work:

- refactor existing architecture
- unify protocols
- improve tests
- document decisions
- reduce coupling and mutation

## Dependency Direction

New code must follow a single directional graph:

```text
api -> core
smooth -> core
deep -> core
```

`core` must not import internals from `api`, `smooth`, or `deep`.

## Transitional Package Boundaries

The target namespace is being introduced incrementally to avoid breaking current
users:

```text
omnilss.core.distributions
omnilss.core.likelihood
omnilss.core.optimization
omnilss.core.params
omnilss.core.links
omnilss.core.constraints
omnilss.core.losses
omnilss.smooth.spline
omnilss.smooth.tensor_spline
omnilss.smooth.penalties
omnilss.api.formula
omnilss.api.sklearn
omnilss.api.grpc
```

Legacy modules remain importable until migration tests prove parity.

> **Status (2026-11-30):** this section is historical. The Stage-0 cleanup
> deleted the transitional shells (`omnilss/smooth/`, `omnilss/runtime/`,
> `omnilss/inference/`, `omnilss/validation/`, `omnilss/core/laplace.py`,
> `omnilss/core/mixture.py`, `omnilss/api/public/`, `omnilss/fitting_jit.py`,
> `omnilss/memory_optimization.py`). What remains is `omnilss.algorithms.*`,
> `omnilss.smoothers.*`, `omnilss.api.{formula,grpc,http,sklearn}` and
> `omnilss.core.{distributions,optimization,params,links,constraints}`. Read the
> list above as the design intent of the freeze, not as an import contract —
> `test_package_import_surface.py` is the current authority on what is
> importable.

