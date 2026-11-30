# SPDX-License-Identifier: GPL-3.0-or-later
"""Structured Additive Neural Networks (Wide & Deep GAMLSS).

Combines an interpretable GAMLSS parametric + penalized B-spline "wide" branch
with a flexible Flax ``TabularResNet`` / MLP "deep" residual branch for every
selected distribution parameter, initialized via a two-stage GAMLSS warm-start
and stabilized with orthogonality regularization and multi-rate Optax AdamW.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import re
from typing import Any, Callable, Optional

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .._fitting_utils import _eval_linear_term
from ..algorithms.panel_batch import _build_fast_bspline_basis, _make_safe_knots
from ..distributions import resolve_family
from ..formula_parser import evaluate_formula_offset, parse_formula
from ..smoother_admission import check_smoother_admission
from ..smoothers.penalties import penalty_matrix
from .deep_gamlss import (
    TabularResNet,
    _resolve_activation,
    _safe_clip_eta_for_family,
)


class _MLPTrunk(nn.Module):
    hidden_dims: Sequence[int] = (64, 64)
    activation: Callable = nn.silu
    dropout_rate: float = 0.1
    use_layer_norm: bool = True

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        h = x
        for dim in self.hidden_dims:
            h = nn.Dense(int(dim))(h)
            if self.use_layer_norm:
                h = nn.LayerNorm()(h)
            h = self.activation(h)
            if self.dropout_rate > 0:
                h = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(h)
        return h


class _MLPRegressor(nn.Module):
    hidden_dims: Sequence[int] = (64, 64)
    activation: Callable = nn.silu
    dropout_rate: float = 0.1
    use_layer_norm: bool = True
    zero_init_output: bool = True

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        h = _MLPTrunk(
            hidden_dims=self.hidden_dims,
            activation=self.activation,
            dropout_rate=self.dropout_rate,
            use_layer_norm=self.use_layer_norm,
        )(x, training=training)
        if self.zero_init_output:
            out = nn.Dense(
                1,
                kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.zeros,
                name="output",
            )(h)
        else:
            out = nn.Dense(1, name="output")(h)
        return out.squeeze(-1)


class WideDeepGAMLSS(nn.Module):
    """Structured additive + neural network hybrid model for GAMLSS parameters."""

    family: Any
    wide_dims: tuple[tuple[str, int], ...]
    deep_params: tuple[str, ...] = ()
    backbone: str = "resnet"
    hidden_dims: Sequence[int] = (64, 64)
    activation: Callable | str = nn.silu
    dropout_rate: float = 0.1
    use_layer_norm: bool = True
    shared_deep_trunk: bool = False
    zero_init_deep_head: bool = True

    def setup(self) -> None:
        self.param_names = tuple(self.family.estimable_parameters)
        self.wide_dim_map = dict(self.wide_dims)
        self.wide_weights = {
            p: self.param(
                f"wide_{p}",
                nn.initializers.zeros,
                (self.wide_dim_map[p],),
                jnp.float64,
            )
            for p in self.param_names
        }
        act_fn = _resolve_activation(self.activation)
        bb = str(self.backbone).lower().strip()
        if bb not in ("resnet", "mlp"):
            raise ValueError(
                f"Unsupported backbone {self.backbone!r}; choose 'resnet' or 'mlp'."
            )

        if self.deep_params:
            res_dim = int(self.hidden_dims[0]) if self.hidden_dims else 64
            res_blocks = max(1, len(self.hidden_dims))
            if self.shared_deep_trunk:
                if bb == "resnet":
                    self.shared_trunk = TabularResNet(
                        hidden_dim=res_dim,
                        n_blocks=res_blocks,
                        activation=act_fn,
                        dropout_rate=self.dropout_rate,
                        use_layer_norm=self.use_layer_norm,
                        include_output_head=False,
                        name="shared_trunk",
                    )
                else:
                    self.shared_trunk = _MLPTrunk(
                        hidden_dims=self.hidden_dims,
                        activation=act_fn,
                        dropout_rate=self.dropout_rate,
                        use_layer_norm=self.use_layer_norm,
                        name="shared_trunk",
                    )
                self.deep_heads = {
                    p: nn.Dense(
                        1,
                        kernel_init=(
                            nn.initializers.zeros
                            if self.zero_init_deep_head
                            else nn.initializers.lecun_normal()
                        ),
                        bias_init=nn.initializers.zeros,
                        name=f"deep_head_{p}",
                    )
                    for p in self.deep_params
                }
            else:
                if bb == "resnet":
                    self.deep_nets = {
                        p: TabularResNet(
                            hidden_dim=res_dim,
                            n_blocks=res_blocks,
                            activation=act_fn,
                            dropout_rate=self.dropout_rate,
                            use_layer_norm=self.use_layer_norm,
                            zero_init_output=self.zero_init_deep_head,
                            include_output_head=True,
                            name=f"deep_net_{p}",
                        )
                        for p in self.deep_params
                    }
                else:
                    self.deep_nets = {
                        p: _MLPRegressor(
                            hidden_dims=self.hidden_dims,
                            activation=act_fn,
                            dropout_rate=self.dropout_rate,
                            use_layer_norm=self.use_layer_norm,
                            zero_init_output=self.zero_init_deep_head,
                            name=f"deep_net_{p}",
                        )
                        for p in self.deep_params
                    }

    def __call__(
        self,
        X_wide: Mapping[str, jnp.ndarray],
        X_deep: Optional[jnp.ndarray] = None,
        training: bool = False,
        return_components: bool = False,
        offsets: Optional[Mapping[str, jnp.ndarray]] = None,
        orth_proj_betas: Optional[Mapping[str, jnp.ndarray]] = None,
        project_orthogonal: bool = False,
        sample_weights: Optional[jnp.ndarray] = None,
    ):
        params: dict[str, jnp.ndarray] = {}
        components: dict[str, dict[str, jnp.ndarray]] = {}

        shared_h = None
        if self.shared_deep_trunk and self.deep_params and X_deep is not None:
            shared_h = self.shared_trunk(X_deep, training=training)

        for p in self.param_names:
            w_p = self.wide_weights[p]
            X_w_p = jnp.asarray(X_wide[p], dtype=jnp.float64)
            eta_wide = X_w_p @ w_p
            if p in self.deep_params and X_deep is not None:
                if self.shared_deep_trunk:
                    eta_deep_raw = jnp.asarray(
                        self.deep_heads[p](shared_h).squeeze(-1), dtype=jnp.float64
                    )
                else:
                    eta_deep_raw = jnp.asarray(
                        self.deep_nets[p](X_deep, training=training), dtype=jnp.float64
                    )
                if project_orthogonal:
                    eta_deep = _orthogonal_project_deep(
                        X_w_p, eta_deep_raw, sample_weights
                    )
                elif (
                    orth_proj_betas is not None
                    and p in orth_proj_betas
                    and X_w_p.shape[1] > 0
                ):
                    eta_deep = eta_deep_raw - X_w_p @ jnp.asarray(
                        orth_proj_betas[p], dtype=jnp.float64
                    )
                else:
                    eta_deep = eta_deep_raw
            else:
                eta_deep_raw = jnp.zeros_like(eta_wide)
                eta_deep = eta_deep_raw

            if offsets is not None and p in offsets:
                eta_offset = jnp.asarray(offsets[p], dtype=jnp.float64)
            else:
                eta_offset = jnp.zeros_like(eta_wide)

            eta_total = _safe_clip_eta_for_family(
                self.family, p, eta_wide + eta_deep + eta_offset
            )
            theta = self.family.link_inverses[p](eta_total)
            params[p] = theta
            components[p] = {
                "wide": eta_wide,
                "deep": eta_deep,
                "deep_raw": eta_deep_raw,
                "offset": eta_offset,
                "total_eta": eta_total,
                "fitted": theta,
            }

        if return_components:
            return params, components
        return params


def _orthogonal_project_deep(
    X_w: jnp.ndarray,
    f_raw: jnp.ndarray,
    w_mask: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Project raw deep residual ``f_raw`` onto orthogonal complement of ``X_w``."""
    X_mat = jnp.asarray(X_w, dtype=jnp.float64)
    f_vec = jnp.asarray(f_raw, dtype=jnp.float64)
    if X_mat.ndim != 2 or X_mat.shape[1] == 0:
        return f_vec

    if w_mask is None:
        m = jnp.ones((X_mat.shape[0],), dtype=jnp.float64)
    else:
        m = jnp.maximum(jnp.asarray(w_mask, dtype=jnp.float64), 0.0)

    Xw = X_mat * m[:, None]
    G = 0.5 * ((Xw.T @ X_mat) + (Xw.T @ X_mat).T)
    rhs = Xw.T @ f_vec
    evals, evecs = jnp.linalg.eigh(G)
    tol = jnp.maximum(jnp.max(evals), 1.0) * 1e-10
    safe_e = jnp.where(evals > tol, evals, 1.0)
    inv_e = jnp.where(evals > tol, 1.0 / safe_e, 0.0)
    gamma = evecs @ (inv_e * (evecs.T @ rhs))
    return f_vec - X_mat @ gamma


def _solve_weighted_proj_np(
    X_w: np.ndarray, f_raw: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """Exact training-set weighted least-squares projection via eigendecomposition."""
    if X_w.ndim != 2 or X_w.shape[1] == 0:
        return np.zeros((0,), dtype=np.float64)
    w_pos = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
    Xw = X_w * w_pos[:, None]
    G = 0.5 * ((Xw.T @ X_w) + (Xw.T @ X_w).T)
    rhs = Xw.T @ np.asarray(f_raw, dtype=np.float64)
    evals, evecs = np.linalg.eigh(G)
    tol = max(float(np.max(evals)) if evals.size else 0.0, 1.0) * 1e-10
    inv_e = np.where(evals > tol, 1.0 / np.where(evals > tol, evals, 1.0), 0.0)
    return evecs @ (inv_e * (evecs.T @ rhs))


@dataclass
class _WideLinearTerm:
    expr: str
    is_factor: bool
    base_var: str | None
    levels: tuple[Any, ...]
    col_names: tuple[str, ...]


@dataclass
class _WideSmoothTerm:
    variable: str
    smoother: str
    degree: int
    order: int
    inter: int
    fixed_lambda: float | None
    col_start: int
    col_end: int
    knots: np.ndarray


@dataclass
class _WideParamSpec:
    param_name: str
    has_intercept: bool
    linear_vars: tuple[str, ...]
    smooth_terms: tuple[_WideSmoothTerm, ...]
    n_cols: int
    col_names: tuple[str, ...]
    linear_terms: tuple[_WideLinearTerm, ...] = ()
    offset_terms: tuple[str, ...] = ()


def _parse_wide_specs(
    response_name: str,
    formulas: Mapping[str, str],
    train_data: Mapping[str, Any],
    *,
    smooth_inter: int,
) -> dict[str, _WideParamSpec]:
    specs: dict[str, _WideParamSpec] = {}
    n_rows = int(len(train_data[response_name]))
    for pname, raw_fml in formulas.items():
        stripped = raw_fml.strip()
        lhs_fml = (
            f"{response_name} {stripped}" if stripped.startswith("~") else stripped
        )
        parsed = parse_formula(lhs_fml)

        offset_terms = tuple(getattr(parsed, "offset_terms", None) or ())
        if offset_terms:
            evaluate_formula_offset(parsed, train_data, n_rows)

        if getattr(parsed, "tensor_terms", None):
            for t_term in parsed.tensor_terms:
                check_smoother_admission(getattr(t_term, "smoother", "te"))

        col_names: list[str] = []
        cursor = 0
        if parsed.has_intercept:
            col_names.append("(Intercept)")
            cursor += 1

        lin_vars: list[str] = []
        lin_terms: list[_WideLinearTerm] = []
        for l_term in parsed.linear_terms:
            expr = l_term.variable.strip()
            m_fac = re.fullmatch(r"factor\s*\(([^)]+)\)", expr)
            is_categorical = False
            base_var: str | None = None
            if m_fac:
                base_var = m_fac.group(1).strip()
                if base_var not in train_data:
                    raise KeyError(
                        f"Predictor '{base_var}' for '{pname}' missing from data."
                    )
                is_categorical = True
            elif expr in train_data and not np.issubdtype(
                np.asarray(train_data[expr]).dtype, np.number
            ):
                base_var = expr
                is_categorical = True

            if is_categorical and base_var is not None:
                arr = np.asarray(train_data[base_var])
                if len(arr) != n_rows:
                    raise ValueError(f"Variable '{base_var}' has wrong length")
                levels = tuple(np.unique(arr).tolist())
                c_names = tuple(f"factor({base_var})[{lvl}]" for lvl in levels[1:])
                lin_terms.append(
                    _WideLinearTerm(
                        expr=expr,
                        is_factor=True,
                        base_var=base_var,
                        levels=levels,
                        col_names=c_names,
                    )
                )
                lin_vars.append(base_var)
                col_names.extend(c_names)
                cursor += len(c_names)
            else:
                _eval_linear_term(expr, train_data, n_rows)
                lin_terms.append(
                    _WideLinearTerm(
                        expr=expr,
                        is_factor=False,
                        base_var=expr if expr in train_data else None,
                        levels=(),
                        col_names=(expr,),
                    )
                )
                lin_vars.append(expr)
                col_names.append(expr)
                cursor += 1

        smooth_plans: list[_WideSmoothTerm] = []
        for s_term in parsed.smooth_terms:
            if s_term.variable not in train_data:
                raise KeyError(
                    f"Smooth predictor '{s_term.variable}' for '{pname}' missing from data."
                )
            smoother = s_term.smoother
            if smoother == "s":
                smoother = str(
                    s_term.kwargs.get("bs", s_term.kwargs.get("smoother", "pb"))
                )
            if smoother not in ("pb", "ps"):
                check_smoother_admission(smoother)
                raise ValueError(
                    f"fit_wide_deep_gamlss supports 'pb'/'ps'/'s' smoothers; got '{s_term.smoother}'."
                )
            degree = int(s_term.kwargs.get("degree", 3))
            order = int(s_term.kwargs.get("order", 2))
            inter = int(s_term.kwargs.get("inter", smooth_inter))
            n_basis = inter + degree
            fixed_lam = float(s_term.lambda_) if s_term.lambda_ is not None else None
            knots = _make_safe_knots(
                train_data[s_term.variable], inter=inter, degree=degree
            )
            for j in range(n_basis):
                col_names.append(f"{smoother}({s_term.variable})_{j}")
            smooth_plans.append(
                _WideSmoothTerm(
                    variable=s_term.variable,
                    smoother=smoother,
                    degree=degree,
                    order=order,
                    inter=inter,
                    fixed_lambda=fixed_lam,
                    col_start=cursor,
                    col_end=cursor + n_basis,
                    knots=knots,
                )
            )
            cursor += n_basis

        specs[pname] = _WideParamSpec(
            param_name=pname,
            has_intercept=bool(parsed.has_intercept),
            linear_vars=tuple(lin_vars),
            smooth_terms=tuple(smooth_plans),
            n_cols=cursor,
            col_names=tuple(col_names),
            linear_terms=tuple(lin_terms),
            offset_terms=offset_terms,
        )
    return specs


def _infer_wide_n_rows(data: Mapping[str, Any], spec: _WideParamSpec) -> int:
    for lt in spec.linear_terms:
        if lt.base_var is not None and lt.base_var in data:
            return len(data[lt.base_var])
        if lt.expr in data:
            return len(data[lt.expr])
    for v in spec.linear_vars:
        if v in data:
            return len(data[v])
    if spec.smooth_terms:
        return len(data[spec.smooth_terms[0].variable])
    first_key = next(iter(data))
    return len(data[first_key])


def _assemble_wide_matrix(
    data: Mapping[str, Any], spec: _WideParamSpec, n_rows: int | None = None
) -> np.ndarray:
    if n_rows is None:
        n_rows = _infer_wide_n_rows(data, spec)

    cols: list[np.ndarray] = []
    if spec.has_intercept:
        cols.append(np.ones((n_rows, 1), dtype=np.float64))

    if spec.linear_terms:
        for lt in spec.linear_terms:
            if lt.is_factor and lt.base_var is not None:
                if lt.base_var not in data:
                    raise KeyError(
                        f"Factor predictor '{lt.base_var}' missing from data."
                    )
                arr = np.asarray(data[lt.base_var])
                if len(arr) != n_rows:
                    raise ValueError(
                        f"Variable '{lt.base_var}' has length {len(arr)}, expected {n_rows}."
                    )
                unknown = sorted(set(arr.tolist()) - set(lt.levels))
                if unknown:
                    raise ValueError(
                        f"Unseen factor levels {unknown!r} for '{lt.base_var}' (known: {list(lt.levels)!r})."
                    )
                for lvl in lt.levels[1:]:
                    cols.append((arr == lvl).astype(np.float64).reshape(n_rows, 1))
            else:
                cols.append(
                    np.asarray(
                        _eval_linear_term(lt.expr, data, n_rows), dtype=np.float64
                    ).reshape(n_rows, 1)
                )
    else:
        for var in spec.linear_vars:
            cols.append(np.asarray(data[var], dtype=np.float64).reshape(n_rows, 1))

    for sm in spec.smooth_terms:
        basis = _build_fast_bspline_basis(
            np.asarray(data[sm.variable], dtype=np.float64), sm.knots, degree=sm.degree
        )
        cols.append(basis)

    if not cols:
        return np.zeros((n_rows, 0), dtype=np.float64)
    return np.hstack(cols)


def _assemble_wide_offset(
    data: Mapping[str, Any], spec: _WideParamSpec, n_rows: int
) -> np.ndarray:
    if not spec.offset_terms:
        return np.zeros(n_rows, dtype=np.float64)
    offset = np.zeros(n_rows, dtype=np.float64)
    for expr in spec.offset_terms:
        term_val = np.asarray(_eval_linear_term(expr, data, n_rows), dtype=np.float64)
        if term_val.shape != (n_rows,) or not np.all(np.isfinite(term_val)):
            raise ValueError(f"offset({expr}) evaluated to invalid values.")
        offset = offset + term_val
    return offset


def _assemble_wide_penalty(
    spec: _WideParamSpec,
    learned_lambdas: Sequence[float] | None = None,
    default_lambda: float = 10.0,
) -> np.ndarray:
    P = np.zeros((spec.n_cols, spec.n_cols), dtype=np.float64)
    for idx, sm in enumerate(spec.smooth_terms):
        n_basis = sm.col_end - sm.col_start
        S_sub = penalty_matrix(n_basis, order=sm.order)
        if sm.fixed_lambda is not None:
            lam = float(sm.fixed_lambda)
        elif learned_lambdas is not None and idx < len(learned_lambdas):
            lam = float(learned_lambdas[idx])
        else:
            lam = float(default_lambda)
        P[sm.col_start : sm.col_end, sm.col_start : sm.col_end] += lam * S_sub
    return P


def _normalize_orth_columns(X_mat: np.ndarray) -> np.ndarray:
    """Standardize non-constant columns to zero-mean unit-RMS for orthogonality penalty."""
    if X_mat.shape[1] == 0:
        return np.zeros((X_mat.shape[0], 1), dtype=np.float64)
    cols: list[np.ndarray] = []
    for j in range(X_mat.shape[1]):
        col = X_mat[:, j]
        std = float(np.std(col))
        if std < 1e-8:
            cols.append(np.ones_like(col))
        else:
            cols.append((col - float(np.mean(col))) / std)
    return np.column_stack(cols)


def _resolve_deep_features(
    data: Mapping[str, Any],
    X_deep: Any | None,
    deep_features: Sequence[str] | None,
    response_name: str,
    n_samples: int,
) -> tuple[np.ndarray | None, tuple[str, ...] | None, bool]:
    if X_deep is not None:
        arr = np.asarray(X_deep, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[0] != n_samples:
            raise ValueError(
                f"X_deep row count {arr.shape[0]} != response length {n_samples}."
            )
        names = (
            tuple(deep_features)
            if deep_features is not None
            else tuple(f"deep_{i}" for i in range(arr.shape[1]))
        )
        return arr, names, False

    if deep_features is not None:
        if len(deep_features) == 0:
            return None, (), False
        cols = [
            np.asarray(data[col], dtype=np.float64).reshape(n_samples)
            for col in deep_features
        ]
        return np.column_stack(cols), tuple(deep_features), True

    # Default: all 1D numeric predictor columns present in data except response
    inferred_names: list[str] = []
    inferred_cols: list[np.ndarray] = []
    keys = list(data.columns) if hasattr(data, "columns") else list(data.keys())
    for col in keys:
        if col == response_name:
            continue
        raw = np.asarray(data[col])
        if raw.ndim != 1 or raw.shape[0] != n_samples:
            continue
        if np.issubdtype(raw.dtype, np.number):
            inferred_names.append(str(col))
            inferred_cols.append(raw.astype(np.float64))

    if not inferred_cols:
        return None, None, False
    return np.column_stack(inferred_cols), tuple(inferred_names), True


def _marginal_init_betas(
    family: Any,
    y_train: np.ndarray,
    X_wide_train: Mapping[str, np.ndarray],
    wide_specs: Mapping[str, _WideParamSpec],
) -> dict[str, np.ndarray]:
    """Fallback marginal intercept initialization when Stage 1 GAMLSS is skipped."""
    y_mean = float(np.mean(y_train))
    y_pos = float(np.mean(np.maximum(y_train, 1e-6)))
    y_std = max(float(np.std(y_train)), 1e-3)
    links = getattr(family, "links", None) or {}
    betas: dict[str, np.ndarray] = {}
    for p in family.estimable_parameters:
        beta = np.zeros(wide_specs[p].n_cols, dtype=np.float64)
        if wide_specs[p].has_intercept and wide_specs[p].n_cols > 0:
            lname = str(links.get(p, "identity")).lower().strip()
            if p == "mu":
                if "log" in lname and "logit" not in lname:
                    beta[0] = float(np.log(max(y_pos, 1e-6)))
                elif "logit" in lname:
                    p0 = np.clip(y_mean, 1e-4, 1.0 - 1e-4)
                    beta[0] = float(np.log(p0 / (1.0 - p0)))
                else:
                    beta[0] = y_mean
            elif p == "sigma":
                beta[0] = float(np.log(y_std)) if "log" in lname else y_std
            elif p == "nu" and "log" in lname:
                beta[0] = float(np.log(5.0))
        betas[p] = beta
    return betas


@dataclass
class WideDeepGAMLSSResult:
    """Trained Structured Additive Wide & Deep GAMLSS artifact."""

    family: Any
    family_name: str
    param_names: tuple[str, ...]
    formulas: dict[str, str]
    deep_params: tuple[str, ...]
    deep_features: tuple[str, ...] | None
    backbone: str
    model: WideDeepGAMLSS
    variables: Any
    structured_betas: dict[str, np.ndarray]
    wide_column_names: dict[str, list[str]]
    history: dict[str, Any]
    deep_mean: np.ndarray | None
    deep_std: np.ndarray | None
    stage1_model: Any | None
    best_epoch: int
    _param_specs: dict[str, _WideParamSpec] = field(repr=False, default_factory=dict)
    _fixed_defaults: dict[str, Any] = field(repr=False, default_factory=dict)
    _uses_data_deep_cols: bool = field(repr=False, default=True)
    _response_name: str = field(repr=False, default="y")
    _orth_proj_betas: dict[str, np.ndarray] = field(repr=False, default_factory=dict)

    def _infer_n_rows(
        self, newdata: Mapping[str, Any], X_deep: Any | None = None
    ) -> int:
        if self._response_name in newdata:
            return len(newdata[self._response_name])
        for spec in self._param_specs.values():
            for lt in getattr(spec, "linear_terms", ()) or ():
                if lt.base_var is not None and lt.base_var in newdata:
                    return len(newdata[lt.base_var])
                if lt.expr in newdata:
                    return len(newdata[lt.expr])
            if spec.linear_vars:
                for lv in spec.linear_vars:
                    if lv in newdata:
                        return len(newdata[lv])
            if spec.smooth_terms:
                return len(newdata[spec.smooth_terms[0].variable])
        if X_deep is not None:
            return int(np.asarray(X_deep).shape[0])
        first_key = next(iter(newdata))
        return len(newdata[first_key])

    def _prepare_predict_inputs_with_offsets(
        self, newdata: Mapping[str, Any], X_deep: Any | None = None
    ) -> tuple[dict[str, jnp.ndarray], jnp.ndarray | None, dict[str, jnp.ndarray]]:
        n_rows = self._infer_n_rows(newdata, X_deep=X_deep)
        X_wide_jnp = {
            p: jnp.asarray(
                _assemble_wide_matrix(newdata, self._param_specs[p], n_rows=n_rows),
                dtype=jnp.float64,
            )
            for p in self.param_names
        }
        offsets_jnp = {
            p: jnp.asarray(
                _assemble_wide_offset(newdata, self._param_specs[p], n_rows),
                dtype=jnp.float64,
            )
            for p in self.param_names
        }

        if not self.deep_params or self.deep_mean is None or self.deep_std is None:
            return X_wide_jnp, None, offsets_jnp

        if X_deep is not None:
            deep_raw = np.asarray(X_deep, dtype=np.float64)
            if deep_raw.ndim == 1:
                deep_raw = deep_raw[:, None]
        elif self._uses_data_deep_cols and self.deep_features:
            deep_raw = np.column_stack(
                [
                    np.asarray(newdata[col], dtype=np.float64).reshape(n_rows)
                    for col in self.deep_features
                ]
            )
        else:
            raise ValueError(
                "Model was fit with an external X_deep matrix; pass X_deep explicitly to predict."
            )

        deep_norm = (deep_raw - self.deep_mean) / self.deep_std
        return X_wide_jnp, jnp.asarray(deep_norm, dtype=jnp.float64), offsets_jnp

    def _prepare_predict_inputs(
        self, newdata: Mapping[str, Any], X_deep: Any | None = None
    ) -> tuple[dict[str, jnp.ndarray], jnp.ndarray | None]:
        X_wide_jnp, X_deep_jnp, _ = self._prepare_predict_inputs_with_offsets(
            newdata, X_deep=X_deep
        )
        return X_wide_jnp, X_deep_jnp

    def _orth_proj_jnp(self) -> dict[str, jnp.ndarray] | None:
        if not self._orth_proj_betas:
            return None
        return {
            p: jnp.asarray(v, dtype=jnp.float64)
            for p, v in self._orth_proj_betas.items()
        }

    def predict_components(
        self, newdata: Mapping[str, Any], X_deep: Any | None = None
    ) -> dict[str, dict[str, np.ndarray]]:
        """Predict additive decomposition ``wide``, ``deep``, ``offset``, ``total_eta``, ``fitted`` per parameter."""
        X_w, X_d, offs = self._prepare_predict_inputs_with_offsets(
            newdata, X_deep=X_deep
        )
        _, comps = self.model.apply(
            self.variables,
            X_w,
            X_d,
            training=False,
            return_components=True,
            offsets=offs,
            orth_proj_betas=self._orth_proj_jnp(),
            project_orthogonal=False,
        )
        return {
            p: {k: np.asarray(v, dtype=np.float64) for k, v in p_dict.items()}
            for p, p_dict in comps.items()
        }

    def predict_params(
        self, newdata: Mapping[str, Any], X_deep: Any | None = None
    ) -> dict[str, np.ndarray]:
        """Predict fitted distribution parameters on response scale."""
        X_w, X_d, offs = self._prepare_predict_inputs_with_offsets(
            newdata, X_deep=X_deep
        )
        preds = self.model.apply(
            self.variables,
            X_w,
            X_d,
            training=False,
            return_components=False,
            offsets=offs,
            orth_proj_betas=self._orth_proj_jnp(),
            project_orthogonal=False,
        )
        return {p: np.asarray(val, dtype=np.float64) for p, val in preds.items()}

    def predict_mean(
        self, newdata: Mapping[str, Any], X_deep: Any | None = None
    ) -> np.ndarray:
        """Predict expected mean parameter ``mu`` on response scale."""
        return self.predict_params(newdata, X_deep=X_deep)["mu"]

    def predict_quantiles(
        self,
        newdata: Mapping[str, Any],
        probs: Sequence[float],
        X_deep: Any | None = None,
    ) -> np.ndarray:
        """Predict distributional quantiles of shape ``(n_obs, len(probs))``."""
        params = self.predict_params(newdata, X_deep=X_deep)
        q_fn = getattr(self.family, "q", None)
        if q_fn is None:
            raise ValueError(
                f"Family '{self.family_name}' has no quantile function 'q'."
            )
        n_obs = len(params[self.param_names[0]])
        probs_arr = np.asarray(probs, dtype=np.float64)
        out = np.empty((n_obs, probs_arr.size), dtype=np.float64)
        call_params = {**self._fixed_defaults, **params}
        for j, q_val in enumerate(probs_arr):
            out[:, j] = np.asarray(q_fn(float(q_val), **call_params), dtype=np.float64)
        return out

    def score_nll(
        self,
        newdata: Mapping[str, Any],
        y: Any,
        X_deep: Any | None = None,
        weights: Any | None = None,
    ) -> float:
        """Evaluate mean negative log-likelihood on held-out observations."""
        params = self.predict_params(newdata, X_deep=X_deep)
        y_arr = jnp.asarray(y, dtype=jnp.float64)
        call_params = {
            **{k: jnp.asarray(v) for k, v in self._fixed_defaults.items()},
            **{k: jnp.asarray(v, dtype=jnp.float64) for k, v in params.items()},
        }
        ll = jnp.asarray(
            self.family.d(x=y_arr, log=True, **call_params), dtype=jnp.float64
        )
        if weights is None:
            return float(-jnp.mean(ll))
        w = jnp.maximum(jnp.asarray(weights, dtype=jnp.float64), 0.0)
        return float(-jnp.sum(w * ll) / jnp.maximum(jnp.sum(w), 1e-12))

    def variance_decomposition(
        self, newdata: Mapping[str, Any], X_deep: Any | None = None
    ) -> dict[str, dict[str, float]]:
        """Quantify wide vs deep eta variance shares and correlation per parameter."""
        comps = self.predict_components(newdata, X_deep=X_deep)
        report: dict[str, dict[str, float]] = {}
        for p, cdict in comps.items():
            w = cdict["wide"]
            d = cdict["deep"]
            tot = cdict["total_eta"]
            var_w = float(np.var(w))
            var_d = float(np.var(d))
            var_tot = float(np.var(tot))
            denom = var_w + var_d
            if float(np.std(w)) > 1e-12 and float(np.std(d)) > 1e-12:
                corr = float(np.corrcoef(w, d)[0, 1])
            else:
                corr = 0.0
            report[p] = {
                "wide_var": var_w,
                "deep_var": var_d,
                "total_var": var_tot,
                "wide_share": float(var_w / denom) if denom > 1e-12 else 1.0,
                "deep_share": float(var_d / denom) if denom > 1e-12 else 0.0,
                "wide_deep_corr": corr,
            }
        return report

    def summary(self) -> str:
        """Return formatted summary of Wide & Deep structure, coefficients, and metrics."""
        lines = [
            f"WideDeepGAMLSSResult(family={self.family_name}, backbone={self.backbone})",
            f"  Param formulas : {self.formulas}",
            f"  Deep params    : {self.deep_params} | features={len(self.deep_features or ())}",
            f"  Best epoch     : {self.best_epoch}",
        ]
        if "stage1_train_nll" in self.history:
            s1_tr = self.history["stage1_train_nll"]
            s1_va = self.history.get("stage1_val_nll")
            tr_end = self.history["nll"][-1] if self.history["nll"] else s1_tr
            va_best = (
                min(self.history["val_nll"]) if self.history.get("val_nll") else s1_va
            )
            lines.append(f"  Train NLL      : Stage1={s1_tr:.4f} -> Final={tr_end:.4f}")
            if s1_va is not None and va_best is not None:
                lines.append(
                    f"  Val NLL        : Stage1={s1_va:.4f} -> Best={va_best:.4f}"
                )
        lines.append("  Structured wide coefficients:")
        for p in self.param_names:
            betas = self.structured_betas[p]
            names = self.wide_column_names[p]
            preview = ", ".join(
                f"{nm}={val:.4f}" for nm, val in list(zip(names, betas))[:5]
            )
            if len(betas) > 5:
                preview += f", ... (+{len(betas) - 5} cols)"
            lines.append(f"    {p}: {preview}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_name": self.family_name,
            "param_names": list(self.param_names),
            "formulas": dict(self.formulas),
            "deep_params": list(self.deep_params),
            "deep_features": list(self.deep_features or ()),
            "backbone": self.backbone,
            "best_epoch": int(self.best_epoch),
            "structured_betas": {
                p: v.tolist() for p, v in self.structured_betas.items()
            },
            "wide_column_names": dict(self.wide_column_names),
            "history": dict(self.history),
        }

    def __str__(self) -> str:
        return self.summary()


def fit_wide_deep_gamlss(
    formula: str,
    family: Any,
    data: Mapping[str, Any],
    *,
    sigma_formula: str = "~ 1",
    parameter_formulas: Mapping[str, str] | None = None,
    deep_features: Sequence[str] | None = None,
    X_deep: Any | None = None,
    deep_params: Sequence[str] | None = None,
    backbone: str = "resnet",
    hidden_dims: Sequence[int] = (64, 64),
    activation: Callable | str = "silu",
    dropout_rate: float = 0.1,
    use_layer_norm: bool = True,
    shared_deep_trunk: bool = False,
    zero_init_deep_head: bool = True,
    stage1_warm_start: bool = True,
    stage1_method: str = "RS",
    freeze_wide_epochs: int = 0,
    orthogonalize_deep: bool = True,
    orth_reg_weight: float = 0.1,
    wide_learning_rate: float = 5e-3,
    deep_learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    n_epochs: int = 80,
    batch_size: Optional[int] = None,
    validation_split: float = 0.2,
    early_stopping_patience: int = 12,
    restore_best_weights: bool = True,
    smooth_inter: int = 10,
    clip_grad_norm: float = 5.0,
    weights: Any | None = None,
    random_seed: int = 0,
    verbose: bool = False,
) -> WideDeepGAMLSSResult:
    """Fit a Structured Additive Wide & Deep GAMLSS hybrid model."""
    fam = resolve_family(family)
    param_names = tuple(fam.estimable_parameters)

    parsed_mu = parse_formula(formula)
    response_name = parsed_mu.response
    y_all = np.asarray(data[response_name], dtype=np.float64)
    n_samples = int(y_all.shape[0])

    w_all = (
        np.ones(n_samples, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    if w_all.shape[0] != n_samples:
        raise ValueError(f"weights length {w_all.shape[0]} != {n_samples}.")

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

    eff_deep_params = (
        tuple(p for p in deep_params if p in param_names)
        if deep_params is not None
        else param_names
    )

    deep_mat_raw, resolved_deep_names, uses_data_deep_cols = _resolve_deep_features(
        data, X_deep, deep_features, response_name, n_samples
    )

    # Train/validation index split before fitting Stage 1, knots, or scaler
    rng = np.random.default_rng(random_seed)
    if validation_split > 0.0 and n_samples >= 10:
        n_val = max(1, int(round(n_samples * validation_split)))
        n_val = min(n_val, n_samples - 2)
        perm = rng.permutation(n_samples)
        train_idx = perm[: n_samples - n_val]
        val_idx = perm[n_samples - n_val :]
    else:
        train_idx = np.arange(n_samples, dtype=np.int64)
        val_idx = np.empty(0, dtype=np.int64)

    n_train = int(train_idx.shape[0])

    # Extract only required scalar columns from data safely for train & val
    train_data_np: dict[str, np.ndarray] = {}
    val_data_np: dict[str, np.ndarray] = {}
    data_keys = list(data.columns) if hasattr(data, "columns") else list(data.keys())
    for col in data_keys:
        col_arr = np.asarray(data[col])
        if col_arr.ndim == 1 and col_arr.shape[0] == n_samples:
            train_data_np[col] = col_arr[train_idx]
            if val_idx.size > 0:
                val_data_np[col] = col_arr[val_idx]

    y_train = y_all[train_idx]
    w_train = w_all[train_idx]
    y_val = y_all[val_idx] if val_idx.size > 0 else None
    w_val = w_all[val_idx] if val_idx.size > 0 else None

    wide_specs = _parse_wide_specs(
        response_name, formulas, train_data_np, smooth_inter=smooth_inter
    )

    X_wide_train = {
        p: _assemble_wide_matrix(train_data_np, wide_specs[p], n_rows=n_train)
        for p in param_names
    }
    offset_train = {
        p: _assemble_wide_offset(train_data_np, wide_specs[p], n_train)
        for p in param_names
    }
    X_wide_val = (
        {
            p: _assemble_wide_matrix(
                val_data_np, wide_specs[p], n_rows=int(val_idx.size)
            )
            for p in param_names
        }
        if val_idx.size > 0
        else None
    )
    offset_val = (
        {
            p: _assemble_wide_offset(val_data_np, wide_specs[p], int(val_idx.size))
            for p in param_names
        }
        if val_idx.size > 0
        else None
    )

    # Standardize deep features on train split only
    deep_mean: np.ndarray | None = None
    deep_std: np.ndarray | None = None
    X_deep_train_jnp: jnp.ndarray | None = None
    X_deep_val_jnp: jnp.ndarray | None = None
    if deep_mat_raw is not None and eff_deep_params:
        deep_tr_raw = deep_mat_raw[train_idx]
        deep_mean = np.mean(deep_tr_raw, axis=0)
        deep_std_raw = np.std(deep_tr_raw, axis=0)
        deep_std = np.where(deep_std_raw < 1e-8, 1.0, deep_std_raw)
        X_deep_train_jnp = jnp.asarray(
            (deep_tr_raw - deep_mean) / deep_std, dtype=jnp.float64
        )
        if val_idx.size > 0:
            X_deep_val_jnp = jnp.asarray(
                (deep_mat_raw[val_idx] - deep_mean) / deep_std, dtype=jnp.float64
            )
    else:
        eff_deep_params = ()

    # Stage 1: Classical structured GAMLSS warm-start
    stage1_model = None
    learned_lambdas_map: dict[str, list[float]] = {}
    stage1_betas: dict[str, np.ndarray] | None = None

    if stage1_warm_start:
        try:
            from ..fitting import gamlss as _fit_gamlss

            def _stage1_safe_fml(fml_str: str) -> str:
                # Core formula_parser treats numeric inter= as float forlinspace; strip inter= for Stage 1
                # because Stage 2 projects eta_stage1 onto WideDeep's own basis.
                cleaned = re.sub(r",\s*inter\s*=\s*[^,)]+", "", fml_str)
                cleaned = re.sub(r"\(\s*inter\s*=\s*[^,)]+,\s*", "(", cleaned)
                return cleaned

            extra_fmls = {
                p: _stage1_safe_fml(fml)
                for p, fml in formulas.items()
                if p not in ("mu", "sigma")
            }
            stage1_model = _fit_gamlss(
                formula=_stage1_safe_fml(formulas["mu"]),
                sigma_formula=_stage1_safe_fml(formulas.get("sigma", "~ 1")),
                parameter_formulas=extra_fmls or None,
                family=fam,
                data=train_data_np,
                weights=w_train,
                method=stage1_method,
            )
            if np.isfinite(float(stage1_model.g_dev)):
                smooth_slots = (
                    stage1_model.additional_slots.get("smooth_fits", {})
                    if isinstance(getattr(stage1_model, "additional_slots", None), dict)
                    else {}
                )
                for p in param_names:
                    p_smooths = smooth_slots.get(p, [])
                    learned_lambdas_map[p] = [
                        float(getattr(sf, "lambda_", 10.0)) for sf in p_smooths
                    ]
        except Exception:
            stage1_model = None

    P_dict_np = {
        p: _assemble_wide_penalty(
            wide_specs[p], learned_lambdas=learned_lambdas_map.get(p)
        )
        for p in param_names
    }

    if stage1_model is not None and np.isfinite(float(stage1_model.g_dev)):
        stage1_betas = {}
        w_tr_pos = np.maximum(w_train, 0.0)
        for p in param_names:
            eta_s1 = np.asarray(stage1_model.linear_predictors[p], dtype=np.float64)
            X_p = X_wide_train[p]
            P_p = P_dict_np[p]
            Xw = X_p * w_tr_pos[:, None]
            A = Xw.T @ X_p + P_p + 1e-8 * np.eye(X_p.shape[1], dtype=np.float64)
            rhs = Xw.T @ (eta_s1 - offset_train[p])
            try:
                stage1_betas[p] = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                stage1_betas[p] = np.linalg.lstsq(A, rhs, rcond=None)[0]
    else:
        stage1_betas = _marginal_init_betas(fam, y_train, X_wide_train, wide_specs)

    # Fixed parameters needed by family.d
    fixed_defaults: dict[str, Any] = {}
    for fp in getattr(fam, "fixed_parameters", ()) or ():
        if hasattr(fam, fp):
            val = getattr(fam, fp)
            if val is not None:
                fixed_defaults[fp] = val
    fixed_defaults_jnp = {k: jnp.asarray(v) for k, v in fixed_defaults.items()}

    # Build Flax model & initialize variables
    wide_dims_tuple = tuple((p, wide_specs[p].n_cols) for p in param_names)
    wd_model = WideDeepGAMLSS(
        family=fam,
        wide_dims=wide_dims_tuple,
        deep_params=eff_deep_params,
        backbone=backbone,
        hidden_dims=hidden_dims,
        activation=activation,
        dropout_rate=dropout_rate,
        use_layer_norm=use_layer_norm,
        shared_deep_trunk=shared_deep_trunk,
        zero_init_deep_head=zero_init_deep_head,
    )

    X_wide_train_jnp = {
        p: jnp.asarray(X_wide_train[p], dtype=jnp.float64) for p in param_names
    }
    offsets_train_jnp = {
        p: jnp.asarray(offset_train[p], dtype=jnp.float64) for p in param_names
    }
    X_orth_train_jnp = {
        p: jnp.asarray(_normalize_orth_columns(X_wide_train[p]), dtype=jnp.float64)
        for p in param_names
    }
    y_train_jnp = jnp.asarray(y_train, dtype=jnp.float64)
    w_train_jnp = jnp.asarray(w_train, dtype=jnp.float64)
    P_dict_jnp = {p: jnp.asarray(P_dict_np[p], dtype=jnp.float64) for p in param_names}

    X_wide_val_jnp = (
        {p: jnp.asarray(X_wide_val[p], dtype=jnp.float64) for p in param_names}
        if X_wide_val is not None
        else None
    )
    offsets_val_jnp = (
        {p: jnp.asarray(offset_val[p], dtype=jnp.float64) for p in param_names}
        if offset_val is not None
        else None
    )
    y_val_jnp = jnp.asarray(y_val, dtype=jnp.float64) if y_val is not None else None
    w_val_jnp = jnp.asarray(w_val, dtype=jnp.float64) if w_val is not None else None

    key = jax.random.PRNGKey(random_seed)
    init_key, loop_key = jax.random.split(key)
    X_w_sample = {p: X_wide_train_jnp[p][:2] for p in param_names}
    X_d_sample = X_deep_train_jnp[:2] if X_deep_train_jnp is not None else None
    off_sample = {p: offsets_train_jnp[p][:2] for p in param_names}
    if dropout_rate > 0 and eff_deep_params:
        init_rngs: Any = {
            "params": init_key,
            "dropout": jax.random.fold_in(init_key, 1),
        }
        variables = wd_model.init(
            init_rngs, X_w_sample, X_d_sample, training=True, offsets=off_sample
        )
    else:
        variables = wd_model.init(
            init_key, X_w_sample, X_d_sample, training=False, offsets=off_sample
        )

    # Inject Stage 1 warm-start wide betas
    params_init = dict(variables["params"])
    for p in param_names:
        params_init[f"wide_{p}"] = jnp.asarray(stage1_betas[p], dtype=jnp.float64)
    variables = {**variables, "params": params_init}

    smooth_scale = 0.5 / max(float(n_train), 1.0)
    use_exact_orth = bool(orthogonalize_deep and eff_deep_params)
    eff_orth_weight = float(orth_reg_weight) if use_exact_orth else 0.0

    def _compute_train_proj_gammas(vars_in) -> dict[str, jnp.ndarray]:
        _, comps_tr = wd_model.apply(
            vars_in,
            X_wide_train_jnp,
            X_deep_train_jnp,
            training=False,
            return_components=True,
            offsets=offsets_train_jnp,
            project_orthogonal=False,
        )
        w_pos_tr = jnp.maximum(w_train_jnp, 0.0)
        gammas: dict[str, jnp.ndarray] = {}
        for p in eff_deep_params:
            X_w_p = X_wide_train_jnp[p]
            if X_w_p.shape[1] == 0:
                gammas[p] = jnp.zeros((0,), dtype=jnp.float64)
                continue
            Xw = X_w_p * w_pos_tr[:, None]
            G = 0.5 * ((Xw.T @ X_w_p) + (Xw.T @ X_w_p).T)
            rhs = Xw.T @ comps_tr[p]["deep_raw"]
            evals, evecs = jnp.linalg.eigh(G)
            tol = jnp.maximum(jnp.max(evals), 1.0) * 1e-10
            safe_e = jnp.where(evals > tol, evals, 1.0)
            inv_e = jnp.where(evals > tol, 1.0 / safe_e, 0.0)
            gammas[p] = evecs @ (inv_e * (evecs.T @ rhs))
        return gammas

    def _compute_loss(
        param_weights,
        X_w_b,
        X_orth_b,
        X_d_b,
        off_b,
        y_b,
        w_b,
        dropout_key,
        is_training: bool,
        *,
        project_orth: bool = False,
        orth_gammas: Optional[Mapping[str, jnp.ndarray]] = None,
    ):
        vars_in = {"params": param_weights}
        apply_kwargs: dict[str, Any] = {
            "training": is_training,
            "return_components": True,
            "offsets": off_b,
            "project_orthogonal": project_orth,
            "sample_weights": w_b,
            "orth_proj_betas": orth_gammas,
        }
        if (
            is_training
            and dropout_rate > 0
            and eff_deep_params
            and dropout_key is not None
        ):
            apply_kwargs["rngs"] = {"dropout": dropout_key}

        pred_params, comps = wd_model.apply(vars_in, X_w_b, X_d_b, **apply_kwargs)
        nll_kwargs = {**fixed_defaults_jnp, **pred_params}
        log_lik = jnp.asarray(fam.d(x=y_b, log=True, **nll_kwargs), dtype=jnp.float64)
        w_pos = jnp.maximum(w_b, 0.0)
        w_sum = jnp.maximum(jnp.sum(w_pos), 1e-12)
        nll = -jnp.sum(w_pos * log_lik) / w_sum

        pen_quad = jnp.zeros((), dtype=jnp.float64)
        for p in param_names:
            w_vec = param_weights[f"wide_{p}"]
            pen_quad = pen_quad + smooth_scale * (w_vec @ (P_dict_jnp[p] @ w_vec))

        orth_metric = jnp.zeros((), dtype=jnp.float64)
        if eff_orth_weight > 0.0 and X_orth_b is not None:
            for p in eff_deep_params:
                cross = (X_orth_b[p].T @ (w_pos * comps[p]["deep"])) / w_sum
                orth_metric = orth_metric + jnp.mean(jnp.square(cross))
            orth_metric = eff_orth_weight * orth_metric

        # Exact orthogonal projection enforces zero wide-deep inner product structurally;
        # no soft correlation penalty needed when project_orth=True.
        total_loss = (
            nll
            + pen_quad
            + (jnp.zeros((), dtype=jnp.float64) if project_orth else orth_metric)
        )
        return total_loss, (nll, pen_quad, orth_metric)

    # Multi-transform optimizer (separate wide & deep learning rates / weight decay)
    steps_per_epoch = (
        1
        if batch_size is None or int(batch_size) >= n_train
        else max(1, int(np.ceil(n_train / max(1, int(batch_size)))))
    )
    total_steps = max(2, int(n_epochs) * steps_per_epoch)
    warmup_steps = min(max(1, total_steps // 10), max(1, total_steps - 1))
    deep_schedule = optax.warmup_cosine_decay_schedule(
        init_value=float(deep_learning_rate) * 0.1,
        peak_value=float(deep_learning_rate),
        warmup_steps=warmup_steps,
        decay_steps=max(total_steps, warmup_steps + 1),
        end_value=float(deep_learning_rate) * 0.05,
    )
    param_labels = {
        k: jax.tree_util.tree_map(
            (lambda _, key_name=k: "wide" if key_name.startswith("wide_") else "deep"),
            v,
        )
        for k, v in variables["params"].items()
    }
    optimizer = optax.multi_transform(
        {
            "wide": optax.chain(
                optax.clip_by_global_norm(clip_grad_norm),
                optax.adam(float(wide_learning_rate)),
            ),
            "deep": optax.chain(
                optax.clip_by_global_norm(clip_grad_norm),
                optax.adamw(
                    learning_rate=deep_schedule, weight_decay=float(weight_decay)
                ),
            ),
        },
        param_labels,
    )
    opt_state = optimizer.init(variables["params"])

    def _one_update(
        vars_in,
        opt_state_in,
        X_w_b,
        X_orth_b,
        X_d_b,
        off_b,
        y_b,
        w_b,
        dropout_key,
        wide_grad_scale,
    ):
        (loss, aux), grads = jax.value_and_grad(_compute_loss, has_aux=True)(
            vars_in["params"],
            X_w_b,
            X_orth_b,
            X_d_b,
            off_b,
            y_b,
            w_b,
            dropout_key,
            True,
            project_orth=use_exact_orth,
            orth_gammas=None,
        )
        scaled_grads = {
            k: (
                jax.tree_util.tree_map(lambda g: g * wide_grad_scale, gv)
                if k.startswith("wide_")
                else gv
            )
            for k, gv in grads.items()
        }
        updates, new_opt_state = optimizer.update(
            scaled_grads, opt_state_in, vars_in["params"]
        )
        new_weights = optax.apply_updates(vars_in["params"], updates)
        return (
            {**vars_in, "params": new_weights},
            new_opt_state,
            jnp.stack([loss, aux[0], aux[1], aux[2]]),
        )

    @jax.jit
    def train_full_epoch(vars_in, opt_state_in, step_key, wide_grad_scale):
        return _one_update(
            vars_in,
            opt_state_in,
            X_wide_train_jnp,
            X_orth_train_jnp,
            X_deep_train_jnp,
            offsets_train_jnp,
            y_train_jnp,
            w_train_jnp,
            step_key,
            wide_grad_scale,
        )

    use_minibatch_scan = batch_size is not None and int(batch_size) < n_train
    if use_minibatch_scan:
        bs = max(1, int(batch_size))
        n_batches = int(np.ceil(n_train / bs))
        n_pad = n_batches * bs - n_train
        pad_idx_tail = jnp.zeros((n_pad,), dtype=jnp.int32)
        pad_mask = jnp.concatenate(
            [
                jnp.ones((n_train,), dtype=jnp.float64),
                jnp.zeros((n_pad,), dtype=jnp.float64),
            ]
        ).reshape((n_batches, bs))

        @jax.jit
        def train_epoch_scan(vars_in, opt_state_in, epoch_key, wide_grad_scale):
            perm_key, keys_key = jax.random.split(epoch_key)
            perm = jax.random.permutation(perm_key, n_train).astype(jnp.int32)
            perm_padded = jnp.concatenate([perm, pad_idx_tail]).reshape((n_batches, bs))
            step_keys = jax.random.split(keys_key, n_batches)

            def _scan_body(carry, batch_inputs):
                v_c, opt_c = carry
                b_idx, b_mask, b_key = batch_inputs
                X_w_b = {p: X_wide_train_jnp[p][b_idx] for p in param_names}
                X_orth_b = {p: X_orth_train_jnp[p][b_idx] for p in param_names}
                off_b = {p: offsets_train_jnp[p][b_idx] for p in param_names}
                X_d_b = (
                    X_deep_train_jnp[b_idx] if X_deep_train_jnp is not None else None
                )
                y_b = y_train_jnp[b_idx]
                w_b = w_train_jnp[b_idx] * b_mask
                v_n, opt_n, metrics = _one_update(
                    v_c,
                    opt_c,
                    X_w_b,
                    X_orth_b,
                    X_d_b,
                    off_b,
                    y_b,
                    w_b,
                    b_key,
                    wide_grad_scale,
                )
                return (v_n, opt_n), metrics

            (v_out, opt_out), metrics_all = jax.lax.scan(
                _scan_body, (vars_in, opt_state_in), (perm_padded, pad_mask, step_keys)
            )
            return v_out, opt_out, jnp.mean(metrics_all, axis=0)

    @jax.jit
    def eval_train_and_val(vars_in):
        gammas = _compute_train_proj_gammas(vars_in) if use_exact_orth else None
        tr_loss, (tr_nll, _, _) = _compute_loss(
            vars_in["params"],
            X_wide_train_jnp,
            None,
            X_deep_train_jnp,
            offsets_train_jnp,
            y_train_jnp,
            w_train_jnp,
            None,
            False,
            project_orth=False,
            orth_gammas=gammas,
        )
        if (
            X_wide_val_jnp is not None
            and y_val_jnp is not None
            and w_val_jnp is not None
        ):
            va_loss, (va_nll, _, _) = _compute_loss(
                vars_in["params"],
                X_wide_val_jnp,
                None,
                X_deep_val_jnp,
                offsets_val_jnp,
                y_val_jnp,
                w_val_jnp,
                None,
                False,
                project_orth=False,
                orth_gammas=gammas,
            )
            return jnp.stack([tr_loss, tr_nll, va_loss, va_nll])
        return jnp.stack([tr_loss, tr_nll, jnp.asarray(jnp.nan), jnp.asarray(jnp.nan)])

    @jax.jit
    def eval_val_only(vars_in):
        gammas = _compute_train_proj_gammas(vars_in) if use_exact_orth else None
        va_loss, (va_nll, _, _) = _compute_loss(
            vars_in["params"],
            X_wide_val_jnp,
            None,
            X_deep_val_jnp,
            offsets_val_jnp,
            y_val_jnp,
            w_val_jnp,
            None,
            False,
            project_orth=False,
            orth_gammas=gammas,
        )
        return jnp.stack([va_loss, va_nll])

    init_eval_np = np.asarray(eval_train_and_val(variables), dtype=np.float64)
    stage1_train_nll = float(init_eval_np[1])
    stage1_val_nll: float | None = (
        float(init_eval_np[3]) if X_wide_val_jnp is not None else None
    )

    history: dict[str, Any] = {
        "loss": [],
        "nll": [],
        "penalty": [],
        "orth_loss": [],
        "val_loss": [],
        "val_nll": [],
        "stage1_train_nll": stage1_train_nll,
        "stage1_val_nll": stage1_val_nll,
    }

    best_val_nll = float("inf") if stage1_val_nll is None else stage1_val_nll
    best_variables = jax.tree_util.tree_map(jnp.array, variables)
    best_epoch = 0
    patience = 0

    for epoch in range(int(n_epochs)):
        loop_key, epoch_key = jax.random.split(loop_key)
        w_scale = jnp.asarray(
            0.0 if epoch < int(freeze_wide_epochs) else 1.0, dtype=jnp.float64
        )
        if not use_minibatch_scan:
            variables, opt_state, metrics_j = train_full_epoch(
                variables, opt_state, epoch_key, w_scale
            )
        else:
            variables, opt_state, metrics_j = train_epoch_scan(
                variables, opt_state, epoch_key, w_scale
            )

        metrics_np = np.asarray(metrics_j, dtype=np.float64)
        ep_loss, ep_nll, ep_pen, ep_orth = (
            float(metrics_np[0]),
            float(metrics_np[1]),
            float(metrics_np[2]),
            float(metrics_np[3]),
        )

        history["loss"].append(ep_loss)
        history["nll"].append(ep_nll)
        history["penalty"].append(ep_pen)
        history["orth_loss"].append(ep_orth)
        if not np.isfinite(ep_loss):
            break

        if (
            X_wide_val_jnp is not None
            and y_val_jnp is not None
            and w_val_jnp is not None
        ):
            v_metrics = np.asarray(eval_val_only(variables), dtype=np.float64)
            v_loss = float(v_metrics[0])
            v_nll = float(v_metrics[1])
            history["val_loss"].append(v_loss)
            history["val_nll"].append(v_nll)
            if v_nll < best_val_nll - 1e-6:
                best_val_nll = v_nll
                best_variables = jax.tree_util.tree_map(jnp.array, variables)
                best_epoch = epoch + 1
                patience = 0
            else:
                patience += 1
                if patience >= int(early_stopping_patience):
                    if verbose:
                        print(f"[WideDeep] Early stopped at epoch {epoch + 1}")
                    break
        else:
            best_epoch = epoch + 1

        if verbose and (epoch + 1) % 20 == 0:
            msg = f"Epoch {epoch + 1:4d}/{n_epochs} | train_nll={ep_nll:.4f}"
            if history["val_nll"]:
                msg += f" | val_nll={history['val_nll'][-1]:.4f}"
            print(msg)

    if restore_best_weights and X_wide_val_jnp is not None and int(n_epochs) > 0:
        variables = best_variables

    orth_proj_betas: dict[str, np.ndarray] = {}
    if use_exact_orth and X_deep_train_jnp is not None:
        _, final_comps_tr = wd_model.apply(
            variables,
            X_wide_train_jnp,
            X_deep_train_jnp,
            training=False,
            return_components=True,
            offsets=offsets_train_jnp,
            project_orthogonal=False,
        )
        for p in eff_deep_params:
            f_raw_np = np.asarray(final_comps_tr[p]["deep_raw"], dtype=np.float64)
            orth_proj_betas[p] = _solve_weighted_proj_np(
                X_wide_train[p], f_raw_np, w_train
            )

    structured_betas = {
        p: np.asarray(variables["params"][f"wide_{p}"], dtype=np.float64)
        for p in param_names
    }
    wide_col_names = {p: list(wide_specs[p].col_names) for p in param_names}

    return WideDeepGAMLSSResult(
        family=fam,
        family_name=fam.name,
        param_names=param_names,
        formulas=formulas,
        deep_params=eff_deep_params,
        deep_features=resolved_deep_names,
        backbone=str(backbone).lower().strip(),
        model=wd_model,
        variables=variables,
        structured_betas=structured_betas,
        wide_column_names=wide_col_names,
        history=history,
        deep_mean=deep_mean,
        deep_std=deep_std,
        stage1_model=stage1_model,
        best_epoch=best_epoch,
        _param_specs=wide_specs,
        _fixed_defaults=fixed_defaults,
        _uses_data_deep_cols=uses_data_deep_cols,
        _response_name=response_name,
        _orth_proj_betas=orth_proj_betas,
    )


def predict_wide_deep_gamlss(
    result: WideDeepGAMLSSResult,
    newdata: Mapping[str, Any],
    X_deep: Any | None = None,
    *,
    return_components: bool = False,
) -> dict[str, Any]:
    """Convenience prediction entrypoint for :class:`WideDeepGAMLSSResult`."""
    if return_components:
        return result.predict_components(newdata, X_deep=X_deep)
    return result.predict_params(newdata, X_deep=X_deep)


__all__ = [
    "WideDeepGAMLSS",
    "WideDeepGAMLSSResult",
    "fit_wide_deep_gamlss",
    "predict_wide_deep_gamlss",
]
