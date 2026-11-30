# SPDX-License-Identifier: GPL-3.0-or-later
"""High-level vectorized panel and hierarchical batch GAMLSS engine.

Turns multi-group / multi-series / multi-policy tabular panels into bucketed
``jax.vmap`` + ``jax.lax.scan`` XLA computations, with optional penalized
P-splines, ``vmap(scan)`` warm-started lambda selection, and global-to-group
warm-starting.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import time
from typing import Any

import jax.numpy as jnp
import numpy as np
from scipy.interpolate import BSpline

from ..distributions import resolve_family
from ..formula_parser import parse_formula
from ..smoother_admission import check_smoother_admission
from ..smoothers.penalties import penalty_matrix
from .jax_family_specs import (
    FamilyJAXSpec,
    family_to_jax_spec,
    get_jax_spec,
    supported_families,
)
from .jax_rs_batch import (
    DEFAULT_BUCKETS,
    BucketedBatchStats,
    _compute_default_init_etas_batch,
    _resolve_bucket_size,
    batch_jax_rs_fit_bucketed,
    batch_jax_rs_lambda_path,
)
from .jax_rs_core import JaxRSResult, PenalizedJaxRSResult, jax_rs_fit_core


@dataclass
class _SmoothTermPlan:
    variable: str
    smoother: str
    degree: int
    order: int
    inter: int
    fixed_lambda: float | None
    col_start: int
    col_end: int
    knots: np.ndarray | None
    per_group_knots: dict[Any, np.ndarray] = field(default_factory=dict)
    contrast: np.ndarray | None = None


def _sum_to_zero_contrast(n_basis: int) -> np.ndarray:
    """Return deterministic orthonormal Helmert contrast C of shape (n_basis, n_basis - 1) with 1^T C = 0."""
    cols = []
    for k in range(1, n_basis):
        v = np.zeros(n_basis, dtype=np.float64)
        v[:k] = 1.0
        v[k] = -float(k)
        v /= float(np.linalg.norm(v))
        cols.append(v)
    return np.column_stack(cols)


@dataclass
class _ParamDesignSpec:
    param_name: str
    has_intercept: bool
    linear_vars: tuple[str, ...]
    smooth_terms: tuple[_SmoothTermPlan, ...]
    n_cols: int
    has_penalties: bool


def _make_safe_knots(x: np.ndarray, inter: int = 10, degree: int = 3) -> np.ndarray:
    """Create a strictly valid clamped B-spline knot vector."""
    x_clean = np.asarray(x, dtype=np.float64)
    x_clean = x_clean[np.isfinite(x_clean)]
    if x_clean.size == 0:
        lo, hi = -1.0, 1.0
    else:
        lo = float(np.min(x_clean))
        hi = float(np.max(x_clean))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo <= 1e-12:
        center = 0.0 if not np.isfinite(lo) else lo
        lo, hi = center - 1.0, center + 1.0

    n_interior = max(int(inter) - 1, 1)
    if x_clean.size > 2 and np.ptp(x_clean) > 1e-12:
        quantiles = np.linspace(0.0, 1.0, n_interior + 2)[1:-1]
        interior = np.quantile(x_clean, quantiles)
        interior = np.clip(interior, lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))
        interior = np.maximum.accumulate(interior)
    else:
        interior = np.linspace(lo, hi, n_interior + 2)[1:-1]

    return np.concatenate(
        [
            np.repeat(lo, degree + 1),
            interior,
            np.repeat(hi, degree + 1),
        ]
    ).astype(np.float64)


def _build_fast_bspline_basis(
    x: np.ndarray, knots: np.ndarray, degree: int = 3
) -> np.ndarray:
    """Build B-spline basis via SciPy's compiled sparse design_matrix."""
    lo = float(knots[degree])
    hi = float(knots[-(degree + 1)])
    x_clamped = np.clip(np.asarray(x, dtype=np.float64), lo, hi)
    return BSpline.design_matrix(x_clamped, knots, k=degree).toarray()


def _resolve_panel_family_spec(family: Any) -> tuple[Any, FamilyJAXSpec]:
    fam = resolve_family(family)
    if getattr(fam, "log_prob_fn", None) is not None:
        return fam, family_to_jax_spec(fam)
    if fam.name.upper() in {s.upper() for s in supported_families()}:
        return fam, get_jax_spec(fam.name)
    if (
        getattr(fam, "d", None) is not None
        or getattr(fam, "g_dev_inc", None) is not None
    ):
        return fam, family_to_jax_spec(fam)
    raise ValueError(
        f"Family '{fam.name}' is not supported by panel JAX batch fitting."
    )


def _extract_group_slices(
    data: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    group_col: str | None,
    group_ids: Sequence[Any] | None,
    required_vars: set[str],
) -> tuple[list[Any], list[dict[str, np.ndarray]]]:
    """Normalize either long-format tabular data or a list of per-group dicts."""
    if isinstance(data, Mapping) or hasattr(data, "columns"):
        if group_col is None:
            raise ValueError(
                "group_col is required when data is a single panel mapping/DataFrame."
            )
        groups_raw = np.asarray(data[group_col])
        n_total = int(groups_raw.shape[0])
        col_arrays: dict[str, np.ndarray] = {
            var: np.asarray(data[var], dtype=np.float64)
            for var in sorted(required_vars)
        }
        for var, arr in col_arrays.items():
            if arr.shape[0] != n_total:
                raise ValueError(
                    f"Column '{var}' length {arr.shape[0]} != group column length {n_total}."
                )

        order_ids: list[Any] = []
        id_to_rows: dict[Any, list[int]] = defaultdict(list)
        for row_idx, g_raw in enumerate(groups_raw):
            g_id = g_raw.item() if isinstance(g_raw, np.generic) else g_raw
            if g_id not in id_to_rows:
                order_ids.append(g_id)
            id_to_rows[g_id].append(row_idx)

        datasets: list[dict[str, np.ndarray]] = []
        for g_id in order_ids:
            idx_arr = np.asarray(id_to_rows[g_id], dtype=np.int64)
            datasets.append({var: arr[idx_arr] for var, arr in col_arrays.items()})
        return order_ids, datasets

    if not isinstance(data, Sequence):
        raise TypeError(
            "data must be a mapping/DataFrame (with group_col) or a sequence of per-group mappings."
        )

    dataset_list: list[dict[str, np.ndarray]] = []
    for g_idx, ds in enumerate(data):
        if not isinstance(ds, Mapping) and not hasattr(ds, "columns"):
            raise TypeError(f"data[{g_idx}] must be a mapping or DataFrame.")
        dataset_list.append(
            {
                var: np.asarray(ds[var], dtype=np.float64)
                for var in sorted(required_vars)
            }
        )

    if group_ids is not None:
        if len(group_ids) != len(dataset_list):
            raise ValueError(
                f"len(group_ids)={len(group_ids)} != len(data)={len(dataset_list)}."
            )
        resolved_ids = list(group_ids)
    else:
        resolved_ids = list(range(len(dataset_list)))
    return resolved_ids, dataset_list


def _assemble_group_design(
    ds: Mapping[str, np.ndarray],
    param_spec: _ParamDesignSpec,
    *,
    group_id: Any | None = None,
) -> np.ndarray:
    """Build one group's design matrix ``[n_g, p_k]`` from a saved ``_ParamDesignSpec``."""
    cols: list[np.ndarray] = []
    any_key = next(iter(ds))
    n_g = int(np.asarray(ds[any_key]).shape[0])

    if param_spec.has_intercept:
        cols.append(np.ones((n_g, 1), dtype=np.float64))
    for var in param_spec.linear_vars:
        cols.append(np.asarray(ds[var], dtype=np.float64).reshape(n_g, 1))
    for sm in param_spec.smooth_terms:
        knots = sm.knots if sm.knots is not None else sm.per_group_knots[group_id]
        basis = _build_fast_bspline_basis(ds[sm.variable], knots, degree=sm.degree)
        if sm.contrast is not None:
            basis = basis @ sm.contrast
        cols.append(basis)

    if not cols:
        return np.zeros((n_g, 0), dtype=np.float64)
    return np.hstack(cols)


def _assemble_penalty_matrix(
    param_spec: _ParamDesignSpec,
) -> tuple[np.ndarray | None, bool]:
    """Assemble base block-diagonal penalty matrix for one parameter."""
    if not param_spec.smooth_terms:
        return None, False

    p_k = param_spec.n_cols
    P = np.zeros((p_k, p_k), dtype=np.float64)
    has_unfixed = False
    for sm in param_spec.smooth_terms:
        n_raw_basis = sm.inter + sm.degree
        S_sub = penalty_matrix(n_raw_basis, order=sm.order)
        if sm.contrast is not None:
            S_sub = sm.contrast.T @ S_sub @ sm.contrast
        if sm.fixed_lambda is not None:
            P[sm.col_start : sm.col_end, sm.col_start : sm.col_end] += (
                float(sm.fixed_lambda) * S_sub
            )
        else:
            has_unfixed = True
            P[sm.col_start : sm.col_end, sm.col_start : sm.col_end] += S_sub
    return P, has_unfixed


@dataclass
class PanelBatchResult:
    """Result container for large-scale panel / grouped GAMLSS estimation."""

    group_ids: list[Any]
    family_name: str
    param_names: tuple[str, ...]
    formulas: dict[str, str]
    n_obs: np.ndarray
    g_dev: np.ndarray
    p_dev: np.ndarray
    edf: np.ndarray
    aic: np.ndarray
    bic: np.ndarray
    iterations: np.ndarray
    converged: np.ndarray
    eta_clip_ratio: np.ndarray
    selected_lambdas: np.ndarray | None
    betas: dict[str, np.ndarray | list[np.ndarray]]
    params: list[np.ndarray]
    etas: list[np.ndarray]
    bucket_summary: BucketedBatchStats
    timing: dict[str, float]
    _param_specs: dict[str, _ParamDesignSpec] = field(repr=False, default_factory=dict)
    _family_spec: FamilyJAXSpec | None = field(repr=False, default=None)

    def _index_map(self) -> dict[Any, int]:
        return {gid: idx for idx, gid in enumerate(self.group_ids)}

    def get_group(self, group_id: Any) -> dict[str, Any]:
        """Return fitted metrics, coefficients, and vectors for a single group."""
        idx_map = self._index_map()
        if group_id not in idx_map:
            raise KeyError(f"Unknown group_id {group_id!r}.")
        idx = idx_map[group_id]
        beta_dict: dict[str, np.ndarray] = {}
        for pname, b_val in self.betas.items():
            beta_dict[pname] = np.asarray(b_val[idx], dtype=np.float64)
        return {
            "group_id": group_id,
            "n_obs": int(self.n_obs[idx]),
            "g_dev": float(self.g_dev[idx]),
            "p_dev": float(self.p_dev[idx]),
            "edf": float(self.edf[idx]),
            "aic": float(self.aic[idx]),
            "bic": float(self.bic[idx]),
            "iterations": int(self.iterations[idx]),
            "converged": bool(self.converged[idx]),
            "eta_clip_ratio": float(self.eta_clip_ratio[idx]),
            "selected_lambda": (
                None
                if self.selected_lambdas is None
                else float(self.selected_lambdas[idx])
            ),
            "betas": beta_dict,
            "params": {
                pname: self.params[idx][k] for k, pname in enumerate(self.param_names)
            },
            "etas": {
                pname: self.etas[idx][k] for k, pname in enumerate(self.param_names)
            },
        }

    def to_records(self) -> list[dict[str, Any]]:
        """Return one summary record dict per group (DataFrame-friendly)."""
        records: list[dict[str, Any]] = []
        for idx, gid in enumerate(self.group_ids):
            rec: dict[str, Any] = {
                "group_id": gid,
                "n_obs": int(self.n_obs[idx]),
                "g_dev": float(self.g_dev[idx]),
                "p_dev": float(self.p_dev[idx]),
                "edf": float(self.edf[idx]),
                "aic": float(self.aic[idx]),
                "bic": float(self.bic[idx]),
                "iterations": int(self.iterations[idx]),
                "converged": bool(self.converged[idx]),
                "eta_clip_ratio": float(self.eta_clip_ratio[idx]),
            }
            if self.selected_lambdas is not None:
                rec["selected_lambda"] = float(self.selected_lambdas[idx])
            records.append(rec)
        return records

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_name": self.family_name,
            "param_names": list(self.param_names),
            "formulas": dict(self.formulas),
            "n_groups": len(self.group_ids),
            "bucket_summary": self.bucket_summary._asdict(),
            "timing": dict(self.timing),
            "records": self.to_records(),
        }

    def predict_params(
        self, newdata_by_group: Mapping[Any, Mapping[str, Any]]
    ) -> dict[Any, dict[str, np.ndarray]]:
        """Predict distribution parameters on unseen data using saved basis knots."""
        if self._family_spec is None:
            raise RuntimeError("Missing FamilyJAXSpec metadata for prediction.")
        idx_map = self._index_map()
        preds: dict[Any, dict[str, np.ndarray]] = {}

        for gid, new_ds in newdata_by_group.items():
            if gid not in idx_map:
                raise KeyError(f"Unknown group_id {gid!r} in newdata_by_group.")
            idx = idx_map[gid]
            group_preds: dict[str, np.ndarray] = {}
            for k, pname in enumerate(self.param_names):
                p_spec = self._param_specs[pname]
                X_new = _assemble_group_design(new_ds, p_spec, group_id=gid)
                beta_k = np.asarray(self.betas[pname][idx], dtype=np.float64)
                eta_k = X_new @ beta_k
                theta_k = np.asarray(
                    self._family_spec.link_inv_fns[k](
                        jnp.asarray(eta_k, dtype=jnp.float64)
                    ),
                    dtype=np.float64,
                )
                group_preds[pname] = theta_k
            preds[gid] = group_preds
        return preds

    def summary(self) -> str:
        """Format a compact panel fit summary report."""
        k_groups = len(self.group_ids)
        conv_count = int(np.sum(self.converged))
        conv_pct = 100.0 * conv_count / max(k_groups, 1)
        lines = [
            f"PanelBatchResult(family={self.family_name}, groups={k_groups})",
            f"  Formulas   : {self.formulas}",
            (
                f"  Convergence: {conv_count}/{k_groups} ({conv_pct:.1f}%) | "
                f"median g_dev={float(np.median(self.g_dev)):.2f} | "
                f"median AIC={float(np.median(self.aic)):.2f} | "
                f"median EDF={float(np.median(self.edf)):.2f}"
            ),
            (
                f"  Buckets    : {list(self.bucket_summary.buckets_used)} "
                f"(padding efficiency {self.bucket_summary.padding_efficiency * 100:.1f}%)"
            ),
            (
                f"  Throughput : {self.timing.get('models_per_sec', 0.0):,.1f} models/s "
                f"(total={self.timing.get('total_s', 0.0):.3f}s, "
                f"fit={self.timing.get('fit_s', 0.0):.3f}s)"
            ),
        ]
        if self.selected_lambdas is not None:
            lines.append(
                f"  Lambdas    : min={float(np.min(self.selected_lambdas)):.4g}, "
                f"median={float(np.median(self.selected_lambdas)):.4g}, "
                f"max={float(np.max(self.selected_lambdas)):.4g}"
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def fit_panel_gamlss(
    formula: str,
    family: Any,
    data: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    group_col: str | None = None,
    group_ids: Sequence[Any] | None = None,
    sigma_formula: str = "~ 1",
    parameter_formulas: Mapping[str, str] | None = None,
    weights_col: str | None = None,
    weights: Sequence[Any] | None = None,
    lambda_grid: Sequence[float] | None = None,
    smooth_criterion: str = "GCV",
    smooth_inter: int = 10,
    shared_knots: bool = True,
    warm_start: str = "none",
    buckets: Sequence[int] | None = None,
    chunk_size: int | None = None,
    max_outer: int = 20,
    max_inner: int = 1,
    tol: float = 1e-4,
) -> PanelBatchResult:
    """Fit large multi-group panel GAMLSS models with bucketed ``vmap`` + ``scan``."""
    t_start = time.perf_counter()
    if warm_start not in ("none", "global"):
        raise ValueError(f"warm_start must be 'none' or 'global', got {warm_start!r}.")

    fam, spec = _resolve_panel_family_spec(family)
    param_names = tuple(spec.param_names)

    # Resolve formulas
    parsed_mu = parse_formula(formula)
    response_name = parsed_mu.response
    formulas: dict[str, str] = {"mu": formula}
    if "sigma" in param_names:
        formulas["sigma"] = sigma_formula
    if parameter_formulas:
        for pname, fml in parameter_formulas.items():
            if pname in param_names:
                formulas[pname] = fml
    for pname in param_names:
        if pname not in formulas:
            formulas[pname] = "~ 1"

    def _parse_param_formula(fml_str: str):
        stripped = fml_str.strip()
        lhs_fml = (
            f"{response_name} {stripped}" if stripped.startswith("~") else stripped
        )
        return parse_formula(lhs_fml)

    parsed_map = {pname: _parse_param_formula(formulas[pname]) for pname in param_names}
    required_vars: set[str] = {response_name}
    if weights_col is not None:
        required_vars.add(weights_col)

    any_smooth = False
    for pname, parsed in parsed_map.items():
        if getattr(parsed, "offset_terms", None):
            raise ValueError(
                f"fit_panel_gamlss does not support offset() terms (found in '{pname}')."
            )
        if getattr(parsed, "tensor_terms", None):
            for t_term in parsed.tensor_terms:
                check_smoother_admission(getattr(t_term, "smoother", "te"))
        for l_term in parsed.linear_terms:
            required_vars.add(l_term.variable)
        for s_term in parsed.smooth_terms:
            smoother = s_term.smoother
            if smoother == "s":
                smoother = str(
                    s_term.kwargs.get("bs", s_term.kwargs.get("smoother", "pb"))
                )
            if smoother not in ("pb", "ps"):
                check_smoother_admission(smoother)
                raise ValueError(
                    f"fit_panel_gamlss supports 'pb'/'ps'/'s' smoothers; got '{s_term.smoother}'."
                )
            any_smooth = True
            required_vars.add(s_term.variable)

    if lambda_grid is not None and not any_smooth:
        raise ValueError(
            "lambda_grid requires at least one smooth term (pb/ps/s) in the formulas."
        )

    resolved_ids, datasets = _extract_group_slices(
        data, group_col, group_ids, required_vars
    )
    k_groups = len(datasets)
    if k_groups == 0:
        raise ValueError("No groups found in panel input.")

    # Build per-parameter design plans & knots
    param_specs: dict[str, _ParamDesignSpec] = {}
    has_unfixed_smooth = False

    for pname in param_names:
        parsed = parsed_map[pname]
        col_cursor = (1 if parsed.has_intercept else 0) + len(parsed.linear_terms)
        smooth_plans: list[_SmoothTermPlan] = []
        for s_term in parsed.smooth_terms:
            smoother = s_term.smoother
            if smoother == "s":
                smoother = str(
                    s_term.kwargs.get("bs", s_term.kwargs.get("smoother", "pb"))
                )
            degree = int(s_term.kwargs.get("degree", 3))
            order = int(s_term.kwargs.get("order", 2))
            inter = int(s_term.kwargs.get("inter", smooth_inter))
            n_basis = inter + degree
            contrast = (
                _sum_to_zero_contrast(n_basis)
                if (parsed.has_intercept and n_basis > 1)
                else None
            )
            n_eff = n_basis - 1 if contrast is not None else n_basis
            fixed_lam = float(s_term.lambda_) if s_term.lambda_ is not None else None
            if fixed_lam is None:
                has_unfixed_smooth = True

            global_knots: np.ndarray | None = None
            per_grp_knots: dict[Any, np.ndarray] = {}
            if shared_knots:
                pooled_x = np.concatenate([ds[s_term.variable] for ds in datasets])
                global_knots = _make_safe_knots(pooled_x, inter=inter, degree=degree)
            else:
                for gid, ds in zip(resolved_ids, datasets, strict=True):
                    per_grp_knots[gid] = _make_safe_knots(
                        ds[s_term.variable], inter=inter, degree=degree
                    )

            smooth_plans.append(
                _SmoothTermPlan(
                    variable=s_term.variable,
                    smoother=smoother,
                    degree=degree,
                    order=order,
                    inter=inter,
                    fixed_lambda=fixed_lam,
                    col_start=col_cursor,
                    col_end=col_cursor + n_eff,
                    knots=global_knots,
                    per_group_knots=per_grp_knots,
                    contrast=contrast,
                )
            )
            col_cursor += n_eff

        param_specs[pname] = _ParamDesignSpec(
            param_name=pname,
            has_intercept=bool(parsed.has_intercept),
            linear_vars=tuple(t.variable for t in parsed.linear_terms),
            smooth_terms=tuple(smooth_plans),
            n_cols=col_cursor,
            has_penalties=bool(smooth_plans),
        )

    base_penalties: tuple[np.ndarray | None, ...] = tuple(
        _assemble_penalty_matrix(param_specs[pname])[0] for pname in param_names
    )

    # Assemble per-group arrays
    ys_list: list[np.ndarray] = []
    Xs_list: list[tuple[np.ndarray, ...]] = []
    obs_weights_list: list[np.ndarray] | None = (
        [] if (weights_col is not None or weights is not None) else None
    )

    if weights is not None and len(weights) != k_groups:
        raise ValueError(f"len(weights)={len(weights)} != {k_groups} groups.")

    for g_idx, (gid, ds) in enumerate(zip(resolved_ids, datasets, strict=True)):
        y_g = np.asarray(ds[response_name], dtype=np.float64)
        ys_list.append(y_g)
        Xs_list.append(
            tuple(
                _assemble_group_design(ds, param_specs[pname], group_id=gid)
                for pname in param_names
            )
        )
        if obs_weights_list is not None:
            if weights is not None and weights[g_idx] is not None:
                obs_weights_list.append(np.asarray(weights[g_idx], dtype=np.float64))
            elif weights_col is not None:
                obs_weights_list.append(np.asarray(ds[weights_col], dtype=np.float64))
            else:
                obs_weights_list.append(np.ones(y_g.shape[0], dtype=np.float64))

    # Optional global pooled warm start
    init_etas_list: list[np.ndarray] | None = None
    if warm_start == "global":
        y_pool = np.concatenate(ys_list)
        w_pool = (
            np.concatenate(obs_weights_list)
            if obs_weights_list is not None
            else np.ones_like(y_pool)
        )
        Xs_pool = tuple(
            np.vstack([Xs_list[g][k] for g in range(k_groups)])
            for k in range(len(param_names))
        )
        n_total = y_pool.shape[0]
        if n_total > 2000:
            sub_idx = np.linspace(0, n_total - 1, 2000, dtype=np.int64)
            y_pool_sub = y_pool[sub_idx]
            w_pool_sub = w_pool[sub_idx]
            Xs_pool_sub = tuple(X_k[sub_idx] for X_k in Xs_pool)
        else:
            y_pool_sub = y_pool
            w_pool_sub = w_pool
            Xs_pool_sub = Xs_pool

        warm_pen: tuple[jnp.ndarray | None, ...] | None = None
        if any_smooth:
            lam_warm = (
                float(np.median(np.asarray(lambda_grid, dtype=np.float64)))
                if lambda_grid is not None
                else 1.0
            )
            warm_pen = tuple(
                (
                    None
                    if p_mat is None
                    else jnp.asarray(p_mat * lam_warm, dtype=jnp.float64)
                )
                for p_mat in base_penalties
            )

        global_fit = jax_rs_fit_core(
            y=jnp.asarray(y_pool_sub, dtype=jnp.float64),
            Xs=tuple(jnp.asarray(X_k, dtype=jnp.float64) for X_k in Xs_pool_sub),
            obs_weights=jnp.asarray(w_pool_sub, dtype=jnp.float64),
            spec=spec,
            max_outer=max_outer,
            max_inner=max_inner,
            tol=tol,
            penalties=warm_pen,
        )
        global_betas = [np.asarray(b, dtype=np.float64) for b in global_fit.betas]
        init_etas_list = []
        for g in range(k_groups):
            eta_rows = []
            for k in range(len(param_names)):
                lo, hi = (
                    spec.eta_bounds[k] if k < len(spec.eta_bounds) else (-10.0, 10.0)
                )
                eta_raw = Xs_list[g][k] @ global_betas[k]
                eta_rows.append(np.clip(eta_raw, lo, hi))
            init_etas_list.append(np.stack(eta_rows, axis=0))

    prep_s = time.perf_counter() - t_start
    fit_t0 = time.perf_counter()

    sorted_buckets = (
        tuple(sorted({int(b) for b in buckets if int(b) > 0}))
        if buckets is not None
        else DEFAULT_BUCKETS
    )

    use_lambda_path = any_smooth and (lambda_grid is not None or has_unfixed_smooth)
    selected_lambdas_arr: np.ndarray | None = None

    if use_lambda_path:
        eff_grid = (
            tuple(float(v) for v in lambda_grid)
            if lambda_grid is not None
            else (1e4, 1e3, 1e2, 10.0, 1.0, 0.1)
        )
        n_params = len(param_names)
        lengths = [int(y_g.shape[0]) for y_g in ys_list]
        bucket_groups: dict[int, list[int]] = defaultdict(list)
        bucket_counts: dict[int, int] = defaultdict(int)
        total_valid_obs = 0
        total_padded_obs = 0
        for idx, n_i in enumerate(lengths):
            b_n = _resolve_bucket_size(n_i, sorted_buckets)
            bucket_groups[b_n].append(idx)
            bucket_counts[b_n] += 1
            total_valid_obs += n_i
            total_padded_obs += b_n

        fit_results: list[PenalizedJaxRSResult | None] = [None] * k_groups
        selected_lambdas_arr = np.empty(k_groups, dtype=np.float64)

        for bucket_n, grp_indices in sorted(bucket_groups.items()):
            k_grp = len(grp_indices)
            y_pad = np.empty((k_grp, bucket_n), dtype=np.float64)
            w_pad = np.zeros((k_grp, bucket_n), dtype=np.float64)
            X_pad_lists: list[list[np.ndarray]] = [[] for _ in range(n_params)]
            eta_pad_arr = (
                np.empty((k_grp, n_params, bucket_n), dtype=np.float64)
                if init_etas_list is not None
                else None
            )
            for local_i, idx in enumerate(grp_indices):
                n_i = lengths[idx]
                y_i = ys_list[idx]
                y_pad[local_i, :n_i] = y_i
                if n_i < bucket_n:
                    y_pad[local_i, n_i:] = y_i[0]
                if obs_weights_list is not None:
                    w_pad[local_i, :n_i] = obs_weights_list[idx]
                else:
                    w_pad[local_i, :n_i] = 1.0
                for k in range(n_params):
                    xp = np.zeros(
                        (bucket_n, param_specs[param_names[k]].n_cols), dtype=np.float64
                    )
                    xp[:n_i, :] = Xs_list[idx][k]
                    X_pad_lists[k].append(xp)
                if eta_pad_arr is not None and init_etas_list is not None:
                    eta_pad_arr[local_i, :, :n_i] = init_etas_list[idx]
                    if n_i < bucket_n:
                        eta_pad_arr[local_i, :, n_i:] = init_etas_list[idx][:, :1]

            y_j = jnp.asarray(y_pad, dtype=jnp.float64)
            w_j = jnp.asarray(w_pad, dtype=jnp.float64)
            Xs_j = tuple(
                jnp.asarray(np.stack(X_pad_lists[k], axis=0), dtype=jnp.float64)
                for k in range(n_params)
            )
            init_j = (
                jnp.asarray(eta_pad_arr, dtype=jnp.float64)
                if eta_pad_arr is not None
                else _compute_default_init_etas_batch(y_j, w_j, spec)
            )
            path_out = batch_jax_rs_lambda_path(
                ys=y_j,
                Xs_per_model=[
                    tuple(Xs_j[k][i] for k in range(n_params)) for i in range(k_grp)
                ],
                base_penalties=base_penalties,
                family_spec=spec,
                lambda_grid=eff_grid,
                obs_weights=w_j,
                init_etas=init_j,
                criterion=smooth_criterion,
                chunk_size=chunk_size,
                max_outer=max_outer,
                max_inner=max_inner,
                tol=tol,
            )
            for local_i, idx in enumerate(grp_indices):
                n_i = lengths[idx]
                r = path_out.best_results[local_i]
                fit_results[idx] = PenalizedJaxRSResult(
                    params=r.params[:, :n_i],
                    etas=r.etas[:, :n_i],
                    betas=r.betas,
                    g_dev=r.g_dev,
                    p_dev=r.p_dev,
                    edf=r.edf,
                    iterations=r.iterations,
                    converged=r.converged,
                    eta_clip_ratio=r.eta_clip_ratio,
                )
                selected_lambdas_arr[idx] = float(path_out.best_lambdas[local_i])

        bucket_stats = BucketedBatchStats(
            buckets_used=tuple(sorted(bucket_counts)),
            bucket_counts=dict(sorted(bucket_counts.items())),
            n_models=k_groups,
            total_valid_obs=total_valid_obs,
            total_padded_obs=total_padded_obs,
            padding_efficiency=(
                float(total_valid_obs) / float(total_padded_obs)
                if total_padded_obs > 0
                else 1.0
            ),
            n_kernel_groups=len(bucket_groups),
        )
        raw_results: list[JaxRSResult | PenalizedJaxRSResult] = [
            r for r in fit_results if r is not None
        ]
    else:
        penalties_for_groups = (
            [base_penalties for _ in range(k_groups)] if any_smooth else None
        )
        raw_results, bucket_stats = batch_jax_rs_fit_bucketed(
            ys_list=ys_list,
            Xs_list=Xs_list,
            family_specs=spec,
            obs_weights_list=obs_weights_list,
            penalties_list=penalties_for_groups,
            init_etas_list=init_etas_list,
            buckets=sorted_buckets,
            chunk_size=chunk_size,
            max_outer=max_outer,
            max_inner=max_inner,
            tol=tol,
            return_stats=True,
            return_penalized=any_smooth,
        )

    fit_s = time.perf_counter() - fit_t0
    total_s = time.perf_counter() - t_start

    n_obs_arr = np.asarray([int(y_g.shape[0]) for y_g in ys_list], dtype=np.int64)
    g_dev_arr = np.asarray([r.g_dev for r in raw_results], dtype=np.float64)
    if any_smooth:
        p_dev_arr = np.asarray(
            [getattr(r, "p_dev", r.g_dev) for r in raw_results], dtype=np.float64
        )
        edf_arr = np.asarray(
            [getattr(r, "edf", 0.0) for r in raw_results], dtype=np.float64
        )
    else:
        p_dev_arr = g_dev_arr.copy()
        total_p = float(sum(param_specs[p].n_cols for p in param_names))
        edf_arr = np.full(k_groups, total_p, dtype=np.float64)

    aic_arr = g_dev_arr + 2.0 * edf_arr
    bic_arr = g_dev_arr + np.log(np.maximum(n_obs_arr, 1)) * edf_arr
    iter_arr = np.asarray([r.iterations for r in raw_results], dtype=np.int64)
    conv_arr = np.asarray([r.converged for r in raw_results], dtype=bool)
    clip_arr = np.asarray([r.eta_clip_ratio for r in raw_results], dtype=np.float64)

    betas_out: dict[str, np.ndarray | list[np.ndarray]] = {}
    for k, pname in enumerate(param_names):
        betas_out[pname] = np.stack(
            [np.asarray(r.betas[k], dtype=np.float64) for r in raw_results], axis=0
        )

    return PanelBatchResult(
        group_ids=resolved_ids,
        family_name=fam.name,
        param_names=param_names,
        formulas=formulas,
        n_obs=n_obs_arr,
        g_dev=g_dev_arr,
        p_dev=p_dev_arr,
        edf=edf_arr,
        aic=aic_arr,
        bic=bic_arr,
        iterations=iter_arr,
        converged=conv_arr,
        eta_clip_ratio=clip_arr,
        selected_lambdas=selected_lambdas_arr,
        betas=betas_out,
        params=[np.asarray(r.params, dtype=np.float64) for r in raw_results],
        etas=[np.asarray(r.etas, dtype=np.float64) for r in raw_results],
        bucket_summary=bucket_stats,
        timing={
            "prep_s": float(prep_s),
            "fit_s": float(fit_s),
            "total_s": float(total_s),
            "models_per_sec": float(k_groups / max(fit_s, 1e-9)),
        },
        _param_specs=param_specs,
        _family_spec=spec,
    )


__all__ = [
    "PanelBatchResult",
    "fit_panel_gamlss",
]
