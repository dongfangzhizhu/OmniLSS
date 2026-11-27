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

from ..algorithms.panel_batch import _build_fast_bspline_basis, _make_safe_knots
from ..distributions import resolve_family
from ..formula_parser import parse_formula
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
    ):
        params: dict[str, jnp.ndarray] = {}
        components: dict[str, dict[str, jnp.ndarray]] = {}

        shared_h = None
        if self.shared_deep_trunk and self.deep_params and X_deep is not None:
            shared_h = self.shared_trunk(X_deep, training=training)

        for p in self.param_names:
            w_p = self.wide_weights[p]
            eta_wide = jnp.asarray(X_wide[p], dtype=jnp.float64) @ w_p
            if p in self.deep_params and X_deep is not None:
                if self.shared_deep_trunk:
                    eta_deep = jnp.asarray(
                        self.deep_heads[p](shared_h).squeeze(-1), dtype=jnp.float64
                    )
                else:
                    eta_deep = jnp.asarray(
                        self.deep_nets[p](X_deep, training=training), dtype=jnp.float64
                    )
            else:
                eta_deep = jnp.zeros_like(eta_wide)

            eta_total = _safe_clip_eta_for_family(self.family, p, eta_wide + eta_deep)
            theta = self.family.link_inverses[p](eta_total)
            params[p] = theta
            components[p] = {
                "wide": eta_wide,
                "deep": eta_deep,
                "total_eta": eta_total,
                "fitted": theta,
            }

        if return_components:
            return params, components
        return params


# ---------------------------------------------------------------------------
# Structured wide design & smooth penalty builders
# ---------------------------------------------------------------------------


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


def _parse_wide_specs(
    response_name: str,
    formulas: Mapping[str, str],
    train_data: Mapping[str, np.ndarray],
    *,
    smooth_inter: int,
) -> dict[str, _WideParamSpec]:
    specs: dict[str, _WideParamSpec] = {}
    for pname, raw_fml in formulas.items():
        stripped = raw_fml.strip()
        lhs_fml = f"{response_name} {stripped}" if stripped.startswith("~") else stripped
        parsed = parse_formula(lhs_fml)

        if getattr(parsed, "offset_terms", None):
            raise ValueError(
                f"fit_wide_deep_gamlss does not support offset() terms (found in '{pname}')."
            )
        if getattr(parsed, "tensor_terms", None):
            for t_term in parsed.tensor_terms:
                check_smoother_admission(getattr(t_term, "smoother", "te"))

        col_names: list[str] = []
        cursor = 0
        if parsed.has_intercept:
            col_names.append("(Intercept)")
            cursor += 1

        lin_vars: list[str] = []
        for l_term in parsed.linear_terms:
            if l_term.variable not in train_data:
                raise KeyError(
                    f"Predictor '{l_term.variable}' for '{pname}' missing from data."
                )
            lin_vars.append(l_term.variable)
            col_names.append(l_term.variable)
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
            knots = _make_safe_knots(train_data[s_term.variable], inter=inter, degree=degree)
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
        )
    return specs


def _assemble_wide_matrix(
    data: Mapping[str, Any], spec: _WideParamSpec, n_rows: int | None = None
) -> np.ndarray:
    if n_rows is None:
        if spec.linear_vars:
            n_rows = len(data[spec.linear_vars[0]])
        elif spec.smooth_terms:
            n_rows = len(data[spec.smooth_terms[0].variable])
        else:
            first_key = next(iter(data))
            n_rows = len(data[first_key])

    cols: list[np.ndarray] = []
    if spec.has_intercept:
        cols.append(np.ones((n_rows, 1), dtype=np.float64))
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
        cols = [np.asarray(data[col], dtype=np.float64).reshape(n_samples) for col in deep_features]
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

    def _prepare_predict_inputs(
        self, newdata: Mapping[str, Any], X_deep: Any | None = None
    ) -> tuple[dict[str, jnp.ndarray], jnp.ndarray | None]:
        n_rows: int | None = None
        if self._response_name in newdata:
            n_rows = len(newdata[self._response_name])
        else:
            for spec in self._param_specs.values():
                if spec.linear_vars:
                    n_rows = len(newdata[spec.linear_vars[0]])
                    break
                if spec.smooth_terms:
                    n_rows = len(newdata[spec.smooth_terms[0].variable])
                    break
        if n_rows is None and X_deep is not None:
            n_rows = int(np.asarray(X_deep).shape[0])
        if n_rows is None:
            first_key = next(iter(newdata))
            n_rows = len(newdata[first_key])

        X_wide_jnp = {
            p: jnp.asarray(
                _assemble_wide_matrix(newdata, self._param_specs[p], n_rows=n_rows),
                dtype=jnp.float64,
            )
            for p in self.param_names
        }

        if not self.deep_params or self.deep_mean is None or self.deep_std is None:
            return X_wide_jnp, None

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
        return X_wide_jnp, jnp.asarray(deep_norm, dtype=jnp.float64)

    def predict_components(
        self, newdata: Mapping[str, Any], X_deep: Any | None = None
    ) -> dict[str, dict[str, np.ndarray]]:
        """Predict additive decomposition ``wide``, ``deep``, ``total_eta``, ``fitted`` per parameter."""
        X_w, X_d = self._prepare_predict_inputs(newdata, X_deep=X_deep)
        _, comps = self.model.apply(
            self.variables, X_w, X_d, training=False, return_components=True
        )
        return {
            p: {k: np.asarray(v, dtype=np.float64) for k, v in p_dict.items()}
            for p, p_dict in comps.items()
        }

    def predict_params(
        self, newdata: Mapping[str, Any], X_deep: Any | None = None
    ) -> dict[str, np.ndarray]:
        """Predict fitted distribution parameters on response scale."""
        X_w, X_d = self._prepare_predict_inputs(newdata, X_deep=X_deep)
        preds = self.model.apply(
            self.variables, X_w, X_d, training=False, return_components=False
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
            raise ValueError(f"Family '{self.family_name}' has no quantile function 'q'.")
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
        ll = jnp.asarray(self.family.d(x=y_arr, log=True, **call_params), dtype=jnp.float64)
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
                min(self.history["val_nll"])
                if self.history.get("val_nll")
                else s1_va
            )
            lines.append(
                f"  Train NLL      : Stage1={s1_tr:.4f} -> Final={tr_end:.4f}"
            )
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
    X_wide_val = (
        {
            p: _assemble_wide_matrix(val_data_np, wide_specs[p], n_rows=int(val_idx.size))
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
        X_deep_train_jnp = jnp.asarray((deep_tr_raw - deep_mean) / deep_std, dtype=jnp.float64)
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
            rhs = Xw.T @ eta_s1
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
    fixed_defaults_jnp = {
        k: jnp.asarray(v) for k, v in fixed_defaults.items()
    }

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
    X_orth_train_jnp = {
        p: jnp.asarray(_normalize_orth_columns(X_wide_train[p]), dtype=jnp.float64)
        for p in param_names
    }
    y_train_jnp = jnp.asarray(y_train, dtype=jnp.float64)
    w_train_jnp = jnp.asarray(w_train, dtype=jnp.float64)
    P_dict_jnp = {
        p: jnp.asarray(P_dict_np[p], dtype=jnp.float64) for p in param_names
    }

    X_wide_val_jnp = (
        {p: jnp.asarray(X_wide_val[p], dtype=jnp.float64) for p in param_names}
        if X_wide_val is not None
        else None
    )
    y_val_jnp = jnp.asarray(y_val, dtype=jnp.float64) if y_val is not None else None
    w_val_jnp = jnp.asarray(w_val, dtype=jnp.float64) if w_val is not None else None

    key = jax.random.PRNGKey(random_seed)
    init_key, loop_key = jax.random.split(key)
    X_w_sample = {p: X_wide_train_jnp[p][:2] for p in param_names}
    X_d_sample = X_deep_train_jnp[:2] if X_deep_train_jnp is not None else None
    if dropout_rate > 0 and eff_deep_params:
        init_rngs: Any = {
            "params": init_key,
            "dropout": jax.random.fold_in(init_key, 1),
        }
        variables = wd_model.init(init_rngs, X_w_sample, X_d_sample, training=True)
    else:
        variables = wd_model.init(init_key, X_w_sample, X_d_sample, training=False)

    # Inject Stage 1 warm-start wide betas
    params_init = dict(variables["params"])
    for p in param_names:
        params_init[f"wide_{p}"] = jnp.asarray(stage1_betas[p], dtype=jnp.float64)
    variables = {**variables, "params": params_init}

    smooth_scale = 0.5 / max(float(n_train), 1.0)
    eff_orth_weight = float(orth_reg_weight) if (orthogonalize_deep and eff_deep_params) else 0.0

    def _compute_loss(
        param_weights, X_w_b, X_orth_b, X_d_b, y_b, w_b, dropout_key, is_training: bool
    ):
        vars_in = {"params": param_weights}
        apply_kwargs: dict[str, Any] = {
            "training": is_training,
            "return_components": True,
        }
        if is_training and dropout_rate > 0 and eff_deep_params and dropout_key is not None:
            apply_kwargs["rngs"] = {"dropout": dropout_key}

        pred_params, comps = wd_model.apply(vars_in, X_w_b, X_d_b, **apply_kwargs)
        nll_kwargs = {**fixed_defaults_jnp, **pred_params}
        log_lik = jnp.asarray(fam.d(x=y_b, log=True, **nll_kwargs), dtype=jnp.float64)
        w_pos = jnp.maximum(w_b, 0.0)
        nll = -jnp.sum(w_pos * log_lik) / jnp.maximum(jnp.sum(w_pos), 1e-12)

        pen_quad = jnp.zeros((), dtype=jnp.float64)
        for p in param_names:
            w_vec = param_weights[f"wide_{p}"]
            pen_quad = pen_quad + smooth_scale * (w_vec @ (P_dict_jnp[p] @ w_vec))

        orth_pen = jnp.zeros((), dtype=jnp.float64)
        if eff_orth_weight > 0.0 and X_orth_b is not None:
            b_n = jnp.maximum(jnp.asarray(y_b.shape[0], dtype=jnp.float64), 1.0)
            for p in eff_deep_params:
                cross = (X_orth_b[p].T @ comps[p]["deep"]) / b_n
                orth_pen = orth_pen + jnp.mean(jnp.square(cross))
            orth_pen = eff_orth_weight * orth_pen

        total_loss = nll + pen_quad + orth_pen
        return total_loss, (nll, pen_quad, orth_pen)

    # Multi-transform optimizer (separate wide & deep learning rates / weight decay)
    steps_per_epoch = (
        1
        if batch_size is None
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
                optax.adamw(learning_rate=deep_schedule, weight_decay=float(weight_decay)),
            ),
        },
        param_labels,
    )
    opt_state = optimizer.init(variables["params"])

    @jax.jit
    def train_step(
        vars_in,
        opt_state_in,
        X_w_b,
        X_orth_b,
        X_d_b,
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
            y_b,
            w_b,
            dropout_key,
            True,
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
        return {**vars_in, "params": new_weights}, new_opt_state, loss, aux

    @jax.jit
    def eval_step(vars_in, X_w_b, X_d_b, y_b, w_b):
        loss, (nll, pen_quad, _orth) = _compute_loss(
            vars_in["params"], X_w_b, None, X_d_b, y_b, w_b, None, False
        )
        return loss, nll, pen_quad

    _, stage1_train_nll_jnp, _ = eval_step(
        variables, X_wide_train_jnp, X_deep_train_jnp, y_train_jnp, w_train_jnp
    )
    stage1_train_nll = float(stage1_train_nll_jnp)
    stage1_val_nll: float | None = None
    if X_wide_val_jnp is not None and y_val_jnp is not None and w_val_jnp is not None:
        _, stage1_val_nll_jnp, _ = eval_step(
            variables, X_wide_val_jnp, X_deep_val_jnp, y_val_jnp, w_val_jnp
        )
        stage1_val_nll = float(stage1_val_nll_jnp)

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
        if batch_size is None:
            loop_key, step_key = jax.random.split(loop_key)
            variables, opt_state, step_loss, (step_nll, step_pen, step_orth) = train_step(
                variables,
                opt_state,
                X_wide_train_jnp,
                X_orth_train_jnp,
                X_deep_train_jnp,
                y_train_jnp,
                w_train_jnp,
                step_key,
                w_scale,
            )
            ep_loss = float(step_loss)
            ep_nll = float(step_nll)
            ep_pen = float(step_pen)
            ep_orth = float(step_orth)
        else:
            perm_j = jax.random.permutation(epoch_key, n_train)
            n_batches = int(np.ceil(n_train / batch_size))
            losses_b, nlls_b, pens_b, orths_b = [], [], [], []
            for b_idx in range(n_batches):
                s_i = b_idx * batch_size
                e_i = min((b_idx + 1) * batch_size, n_train)
                slc = perm_j[s_i:e_i]
                loop_key, step_key = jax.random.split(loop_key)
                variables, opt_state, bl, (bn, bp, bo) = train_step(
                    variables,
                    opt_state,
                    {p: X_wide_train_jnp[p][slc] for p in param_names},
                    {p: X_orth_train_jnp[p][slc] for p in param_names},
                    X_deep_train_jnp[slc] if X_deep_train_jnp is not None else None,
                    y_train_jnp[slc],
                    w_train_jnp[slc],
                    step_key,
                    w_scale,
                )
                losses_b.append(float(bl))
                nlls_b.append(float(bn))
                pens_b.append(float(bp))
                orths_b.append(float(bo))
            ep_loss = float(np.mean(losses_b))
            ep_nll = float(np.mean(nlls_b))
            ep_pen = float(np.mean(pens_b))
            ep_orth = float(np.mean(orths_b))

        history["loss"].append(ep_loss)
        history["nll"].append(ep_nll)
        history["penalty"].append(ep_pen)
        history["orth_loss"].append(ep_orth)
        if not np.isfinite(ep_loss):
            break

        if X_wide_val_jnp is not None and y_val_jnp is not None and w_val_jnp is not None:
            v_loss_j, v_nll_j, _ = eval_step(
                variables, X_wide_val_jnp, X_deep_val_jnp, y_val_jnp, w_val_jnp
            )
            v_loss = float(v_loss_j)
            v_nll = float(v_nll_j)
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

    structured_betas = {
        p: np.asarray(variables["params"][f"wide_{p}"], dtype=np.float64)
        for p in param_names
    }
    wide_col_names = {
        p: list(wide_specs[p].col_names) for p in param_names
    }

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
