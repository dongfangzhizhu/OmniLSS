"""Rigby-Stasinopoulos (RS) Algorithm for GAMLSS.

This module implements the RS algorithm, which is the original and default
fitting algorithm for GAMLSS models. The algorithm alternates between
updating each distribution parameter (μ, σ, ν, τ) until convergence.

Reference:
    Rigby, R. A., & Stasinopoulos, D. M. (2005). Generalized additive models
    for location, scale and shape. Journal of the Royal Statistical Society:
    Series C (Applied Statistics), 54(3), 507-554.

The RS algorithm is based on the GLIM (Generalized Linear Interactive Modeling)
iterative procedure, extended to handle multiple distribution parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time
import warnings
from typing import Any, Dict, Optional, Sequence, Tuple

import jax.numpy as jnp
import jax
import numpy as np
from scipy import special as sp_special

from ..families import FamilyDefinition
from ..model import GAMLSSModel
from ..numerical_stability import sanitize_gradient
from ..diagnostic_warnings import evaluate_numerical_warnings
from ..family_validation import ensure_valid_likelihood_inputs
from ..controls import GLIMControl, glim_control
from .stabilized_hessian import stabilize_hessian
from ..fast_wls import solve_weighted_least_squares_cholesky
from ._model_metrics import df_fit_with_smooth_edf
from .backend_protocol import IWLSState, SolverBackend
from .warm_start_policy import FamilyHeuristicInit, WarmStartPolicy

logger = logging.getLogger(__name__)


class ConvergenceWarning(UserWarning):
    """Convergence warning for RS updates."""


_LINK_ETA_BOUNDS: dict[str, tuple[float, float]] = {
    "log": (-15.0, 15.0),
    "logit": (-15.0, 15.0),
    "identity": (-1e8, 1e8),
    "sqrt": (0.0, 1e4),
    "inverse": (1e-6, 1e6),
    "log_log": (-10.0, 10.0),
    "clog_log": (-10.0, 10.0),
    "probit": (-6.0, 6.0),
}


def _get_eta_bounds(link_name: str) -> tuple[float, float]:
    return _LINK_ETA_BOUNDS.get(link_name, (-1e8, 1e8))


_FAST_NP_FAMILIES = frozenset({"NO", "PO", "GA", "BI"})
_NP_F64_EPS = float(np.finfo(np.float64).eps)
_LOG_2PI = math.log(2.0 * math.pi)


def _sanitize_gradient_np(grad: np.ndarray, *, clip_value: float = 1e6) -> np.ndarray:
    g = np.nan_to_num(
        np.asarray(grad, dtype=np.float64),
        nan=0.0,
        posinf=clip_value,
        neginf=-clip_value,
    )
    return np.clip(g, -clip_value, clip_value)


def _eval_link_np(link_name: str, val: np.ndarray, link_fun: Any) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float64)
    if link_name == "identity":
        return arr
    if link_name == "log":
        return np.log(np.maximum(arr, _NP_F64_EPS))
    if link_name == "logit":
        clipped = np.clip(arr, _NP_F64_EPS, 1.0 - _NP_F64_EPS)
        return np.log(clipped / (1.0 - clipped))
    if link_name == "logshiftto2":
        return np.log(np.maximum(arr - 2.0, _NP_F64_EPS))
    if link_name == "inverse":
        return 1.0 / np.maximum(arr, _NP_F64_EPS)
    return np.asarray(link_fun(jnp.asarray(arr, dtype=jnp.float64)), dtype=np.float64)


def _eval_link_inv_np(link_name: str, eta: np.ndarray, link_inv_fn: Any) -> np.ndarray:
    arr = np.asarray(eta, dtype=np.float64)
    if link_name == "identity":
        return arr
    if link_name == "log":
        return np.maximum(np.exp(np.clip(arr, -700.0, 700.0)), _NP_F64_EPS)
    if link_name == "logit":
        clipped_eta = np.clip(arr, -500.0, 500.0)
        sig = 1.0 / (1.0 + np.exp(-clipped_eta))
        return np.clip(sig, _NP_F64_EPS, 1.0 - _NP_F64_EPS)
    if link_name == "logshiftto2":
        return 2.0 + np.maximum(np.exp(np.clip(arr, -700.0, 700.0)), _NP_F64_EPS)
    if link_name == "inverse":
        safe_eta = np.where(np.abs(arr) < _NP_F64_EPS, _NP_F64_EPS, arr)
        return 1.0 / safe_eta
    return np.asarray(
        link_inv_fn(jnp.asarray(arr, dtype=jnp.float64)), dtype=np.float64
    )


def _eval_link_deriv_np(
    link_name: str, eta: np.ndarray, link_deriv_fn: Any
) -> np.ndarray:
    arr = np.asarray(eta, dtype=np.float64)
    if link_name == "identity":
        return np.ones_like(arr, dtype=np.float64)
    if link_name == "log":
        return np.maximum(np.exp(np.clip(arr, -700.0, 700.0)), _NP_F64_EPS)
    if link_name == "logit":
        clipped_eta = np.clip(arr, -500.0, 500.0)
        sig = np.clip(
            1.0 / (1.0 + np.exp(-clipped_eta)), _NP_F64_EPS, 1.0 - _NP_F64_EPS
        )
        return sig * (1.0 - sig)
    if link_name == "logshiftto2":
        return np.maximum(np.exp(np.clip(arr, -700.0, 700.0)), _NP_F64_EPS)
    if link_name == "inverse":
        safe_eta = np.where(np.abs(arr) < _NP_F64_EPS, _NP_F64_EPS, arr)
        return -1.0 / np.square(safe_eta)
    return np.asarray(
        link_deriv_fn(jnp.asarray(arr, dtype=jnp.float64)), dtype=np.float64
    )


def _is_fast_builtin_family(family: FamilyDefinition) -> bool:
    return getattr(family, "name", "") in _FAST_NP_FAMILIES and type(
        family
    ).__module__.startswith("omnilss.distributions")


def _fast_np_score_hessian(
    name: str,
    parameter: str,
    y: np.ndarray,
    fitted: np.ndarray,
    context: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    if name == "NO":
        if parameter == "mu":
            mu = fitted
            sigma = np.maximum(
                np.asarray(context["sigma"], dtype=np.float64), _NP_F64_EPS
            )
            inv_s2 = 1.0 / np.square(sigma)
            return (y - mu) * inv_s2, np.broadcast_to(-inv_s2, y.shape).astype(
                np.float64
            )
        mu = np.asarray(context["mu"], dtype=np.float64)
        sigma = np.maximum(fitted, _NP_F64_EPS)
        inv_s2 = 1.0 / np.square(sigma)
        score = -1.0 / sigma + np.square(y - mu) * (inv_s2 / sigma)
        hess = np.broadcast_to(-2.0 * inv_s2, y.shape).astype(np.float64)
        return score, hess
    if name == "PO":
        mu_s = np.maximum(fitted, 1e-12)
        return y / mu_s - 1.0, -np.ones_like(y * 0.0 + mu_s, dtype=np.float64) / mu_s
    if name == "GA":
        if parameter == "mu":
            mu_s = np.maximum(fitted, _NP_F64_EPS)
            sigma_s = np.maximum(
                np.asarray(context["sigma"], dtype=np.float64), _NP_F64_EPS
            )
            inv_denom = 1.0 / (np.square(mu_s) * np.square(sigma_s))
            return (y - mu_s) * inv_denom, np.broadcast_to(-inv_denom, y.shape).astype(
                np.float64
            )
        y_s = np.maximum(y, _NP_F64_EPS)
        mu_s = np.maximum(np.asarray(context["mu"], dtype=np.float64), _NP_F64_EPS)
        sigma_s = np.maximum(fitted, _NP_F64_EPS)
        s2 = np.square(sigma_s)
        shape = 1.0 / s2
        score = (2.0 / np.power(sigma_s, 3)) * (
            (y_s / mu_s)
            - np.log(y_s)
            + np.log(mu_s)
            + np.log(s2)
            - 1.0
            + sp_special.digamma(shape)
        )
        hess = np.broadcast_to(
            (4.0 / np.square(s2))
            - (4.0 / np.power(sigma_s, 6)) * sp_special.polygamma(1, shape),
            y.shape,
        ).astype(np.float64)
        return score, hess
    # BI
    mu_s = np.clip(fitted, _NP_F64_EPS, 1.0 - _NP_F64_EPS)
    bd = context.get("bd")
    if bd is None:
        return (
            y / mu_s - (1.0 - y) / (1.0 - mu_s),
            -(y / np.square(mu_s) + (1.0 - y) / np.square(1.0 - mu_s)),
        )
    bd_arr = np.asarray(bd, dtype=np.float64)
    if np.all(bd_arr == 1.0):
        score = y / mu_s - (1.0 - y) / (1.0 - mu_s)
    else:
        score = (y - bd_arr * mu_s) / (mu_s * (1.0 - mu_s))
    hess = -bd_arr / (mu_s * (1.0 - mu_s))
    return score, np.broadcast_to(hess, y.shape).astype(np.float64)


def _fast_np_deviance_inc(name: str, param_dict: dict[str, Any]) -> np.ndarray:
    y = np.asarray(param_dict["y"], dtype=np.float64)
    if name == "NO":
        mu = np.asarray(param_dict["mu"], dtype=np.float64)
        sigma = np.maximum(
            np.asarray(param_dict["sigma"], dtype=np.float64), _NP_F64_EPS
        )
        return -2.0 * (
            -0.5 * _LOG_2PI - np.log(sigma) - 0.5 * np.square((y - mu) / sigma)
        )
    if name == "PO":
        mu = np.maximum(np.asarray(param_dict["mu"], dtype=np.float64), _NP_F64_EPS)
        return -2.0 * (y * np.log(mu) - mu - sp_special.gammaln(y + 1.0))
    if name == "GA":
        y_s = np.maximum(y, _NP_F64_EPS)
        mu_s = np.maximum(np.asarray(param_dict["mu"], dtype=np.float64), _NP_F64_EPS)
        sigma_s = np.maximum(
            np.asarray(param_dict["sigma"], dtype=np.float64), _NP_F64_EPS
        )
        s2 = np.square(sigma_s)
        shape = 1.0 / s2
        scale = mu_s * s2
        return -2.0 * (
            (shape - 1.0) * np.log(y_s)
            - y_s / scale
            - sp_special.gammaln(shape)
            - shape * np.log(scale)
        )
    # BI
    mu_s = np.clip(
        np.asarray(param_dict["mu"], dtype=np.float64), _NP_F64_EPS, 1.0 - _NP_F64_EPS
    )
    bd = param_dict.get("bd")
    if bd is None or np.all(np.asarray(bd) == 1.0):
        return -2.0 * (y * np.log(mu_s) + (1.0 - y) * np.log(1.0 - mu_s))
    bd_arr = np.asarray(bd, dtype=np.float64)
    y_c = np.round(y)
    log_comb = (
        sp_special.gammaln(bd_arr + 1.0)
        - sp_special.gammaln(y_c + 1.0)
        - sp_special.gammaln(bd_arr - y_c + 1.0)
    )
    return -2.0 * (log_comb + y_c * np.log(mu_s) + (bd_arr - y_c) * np.log(1.0 - mu_s))


def _eval_deviance_inc(
    backend: Any, family: FamilyDefinition, param_dict: dict[str, Any]
) -> np.ndarray:
    fn = getattr(backend, "compute_deviance_inc", None)
    if callable(fn):
        return fn(param_dict)
    return np.asarray(family.g_dev_inc(**param_dict), dtype=np.float64)


class NumpySolverBackend(SolverBackend):
    """Default NumPy backend for RS/IWLS operations."""

    name = "numpy"

    def __init__(self, family: FamilyDefinition) -> None:
        self._family = family
        self._use_fast_np = _is_fast_builtin_family(family)

    def compute_deviance_inc(self, param_dict: dict[str, Any]) -> np.ndarray:
        if self._use_fast_np:
            return _fast_np_deviance_inc(self._family.name, param_dict)
        return np.asarray(self._family.g_dev_inc(**param_dict), dtype=np.float64)

    def compute_score_hessian(
        self,
        *,
        parameter: str,
        y: np.ndarray,
        fitted: np.ndarray,
        context: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._use_fast_np:
            raw_score, hessian = _fast_np_score_hessian(
                self._family.name, parameter, y, fitted, context
            )
            return _sanitize_gradient_np(raw_score), hessian
        score_fn = self._family.score_functions[parameter]
        hess_fn = self._family.hessian_functions[parameter]
        param_dict = {"y": y, parameter: fitted}
        param_dict.update(context)
        score = _sanitize_gradient_np(
            np.asarray(score_fn(**param_dict), dtype=np.float64)
        )
        hessian = np.asarray(hess_fn(**param_dict), dtype=np.float64)
        return score, hessian

    def iwls_step(
        self,
        *,
        state: IWLSState,
        score: np.ndarray,
        hessian: np.ndarray,
        link_derivative: np.ndarray,
        offset: np.ndarray,
        safeguard_events: list[dict[str, object]] | None = None,
        parameter: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        iter_w, z = compute_working_weights_and_response(
            y=state.fitted,
            fitted_values=state.fitted,
            link_derivative=link_derivative,
            first_derivative=score,
            second_derivative=hessian,
            offset=offset,
            eta=state.eta,
            safeguard_events=safeguard_events,
            parameter=parameter,
        )
        return z, iter_w

    def wls_solve(
        self,
        *,
        design: np.ndarray,
        working_response: np.ndarray,
        weights: np.ndarray,
        ridge: float | None = None,
        skip_stabilize: bool = False,
    ) -> np.ndarray:
        # Phase 7.3: the caller (rs_step) may already have run
        # stabilize_hessian on the Gram for condition-number diagnostics; in
        # that case skip the duplicate Gram + stabilization here.
        if not skip_stabilize:
            sqrt_w = np.sqrt(weights)
            weighted_x = design * sqrt_w[:, None]
            gram = weighted_x.T @ weighted_x
            if ridge is None:
                stabilized = stabilize_hessian(gram)
                # Only apply the ridge when stabilization actually kicked in
                # (lambda_value > 0); otherwise keep the pure lstsq path.
                ridge = (
                    stabilized.lambda_value if stabilized.lambda_value > 0.0 else None
                )
        return solve_weighted_least_squares_cholesky(
            X=design,
            z=working_response,
            w=weights,
            ridge=ridge,
        )


class JaxSolverBackend(SolverBackend):
    """JAX-backed implementation for RS/IWLS operations."""

    name = "jax"

    def __init__(self, family: FamilyDefinition) -> None:
        self._family = family

    def compute_score_hessian(
        self,
        *,
        parameter: str,
        y: np.ndarray,
        fitted: np.ndarray,
        context: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        score_fn = self._family.score_functions[parameter]
        hess_fn = self._family.hessian_functions[parameter]
        param_dict = {"y": y, parameter: fitted}
        param_dict.update(context)
        score = np.asarray(
            sanitize_gradient(jnp.asarray(score_fn(**param_dict), dtype=jnp.float64)),
            dtype=np.float64,
        )
        hessian = np.asarray(hess_fn(**param_dict), dtype=np.float64)
        return score, hessian

    def iwls_step(
        self,
        *,
        state: IWLSState,
        score: np.ndarray,
        hessian: np.ndarray,
        link_derivative: np.ndarray,
        offset: np.ndarray,
        safeguard_events: list[dict[str, object]] | None = None,
        parameter: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        iter_w, z = compute_working_weights_and_response(
            y=state.fitted,
            fitted_values=state.fitted,
            link_derivative=link_derivative,
            first_derivative=score,
            second_derivative=hessian,
            offset=offset,
            eta=state.eta,
            safeguard_events=safeguard_events,
            parameter=parameter,
        )
        return z, iter_w

    def wls_solve(
        self,
        *,
        design: np.ndarray,
        working_response: np.ndarray,
        weights: np.ndarray,
        ridge: float | None = None,
        skip_stabilize: bool = False,
    ) -> np.ndarray:
        sqrt_w = jnp.sqrt(jnp.asarray(weights, dtype=jnp.float64))
        xw = jnp.asarray(design, dtype=jnp.float64) * sqrt_w[:, None]
        zw = jnp.asarray(working_response, dtype=jnp.float64) * sqrt_w
        if not skip_stabilize and ridge is None:
            # Mirror NumpySolverBackend: derive the stabilization ridge from
            # the weighted Gram unless the caller already stabilized it
            # (skip_stabilize=True) or supplied an explicit ridge.
            gram = np.asarray(xw.T @ xw, dtype=np.float64)
            stabilized = stabilize_hessian(gram)
            if stabilized.lambda_value > 0.0:
                ridge = float(stabilized.lambda_value)
        if ridge is not None:
            # Levenberg-style damping for the normal equations, matching the
            # NumPy backend's stabilized ridge.
            p = xw.shape[1]
            xw = jnp.concatenate(
                [xw, jnp.sqrt(jnp.asarray(ridge, dtype=jnp.float64)) * jnp.eye(p)],
                axis=0,
            )
            zw = jnp.concatenate([zw, jnp.zeros(p, dtype=jnp.float64)])
        beta, _, _, _ = jnp.linalg.lstsq(xw, zw, rcond=None)
        return np.asarray(beta, dtype=np.float64)


def _select_solver_backend(
    family: FamilyDefinition,
    n: int,
    routing_decision: Optional[Dict[str, Any]],
) -> SolverBackend:
    if isinstance(routing_decision, dict) and routing_decision.get("solver_backend"):
        backend_name = str(routing_decision["solver_backend"]).lower()
    else:
        # Phase 7.2: align the automatic backend choice with config.py's
        # device policy instead of a hard-coded 50k threshold — CPU (and
        # placeholder-infinite thresholds) always stay on NumPy RS; only
        # GPU/TPU with n above the configured crossover use the JAX backend.
        from .. import config as _cfg

        backend, _devices = _cfg._current_backend()
        if backend in ("gpu", "tpu"):
            table = _cfg.GPU_CROSSOVER_N if backend == "gpu" else _cfg.TPU_CROSSOVER_N
            threshold = _cfg._get_crossover(table, family.name)
            backend_name = "jax" if n >= threshold else "numpy"
        else:
            backend_name = "numpy"
    if backend_name == "jax":
        return JaxSolverBackend(family)
    return NumpySolverBackend(family)


@dataclass
class RSStepResult:
    """Result from a single RS algorithm step.

    Attributes
    ----------
    fitted_values : np.ndarray
        Updated fitted values for the parameter
    linear_predictor : np.ndarray
        Updated linear predictor (eta)
    coefficients : np.ndarray
        Updated regression coefficients
    working_weights : np.ndarray
        Working weights from the iteration
    working_response : np.ndarray
        Working response (adjusted dependent variable)
    deviance : float
        Deviance after this step
    converged : bool
        Whether the inner iteration converged
    iterations : int
        Number of inner iterations
    """

    fitted_values: np.ndarray
    linear_predictor: np.ndarray
    coefficients: np.ndarray
    working_weights: np.ndarray
    working_response: np.ndarray
    deviance: float
    converged: bool
    iterations: int
    step_halving_count: int
    last_condition_number: float
    last_gradient_norm: float


def compute_working_weights_and_response(
    y: np.ndarray,
    fitted_values: np.ndarray,
    link_derivative: np.ndarray,
    first_derivative: np.ndarray,
    second_derivative: np.ndarray,
    offset: np.ndarray,
    eta: np.ndarray,
    safeguard_events: list[dict[str, object]] | None = None,
    parameter: str | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute working weights and working response for IRLS.

    This implements the GLIM-style iterative reweighted least squares (IRLS)
    procedure for a single parameter.

    Parameters
    ----------
    y : np.ndarray
        Response variable
    fitted_values : np.ndarray
        Current fitted values for this parameter
    link_derivative : np.ndarray
        Derivative of link function (dη/dμ)
    first_derivative : np.ndarray
        First derivative of log-likelihood w.r.t. parameter
    second_derivative : np.ndarray
        Second derivative of log-likelihood w.r.t. parameter
    offset : np.ndarray
        Offset for this parameter
    eta : np.ndarray
        Current linear predictor

    Returns
    -------
    working_weights : np.ndarray
        Working weights for weighted least squares
    working_response : np.ndarray
        Working response (adjusted dependent variable)

    Notes
    -----
    The working weights are computed as:
        w = -(d²l/dθ²) * (dμ/dη)²

    The working response is computed as:
        z = (η - offset) + (dl/dθ) / (dη/dμ * w)

    This follows the GLIM algorithm as described in Rigby & Stasinopoulos (2005).
    """
    # Ensure second derivative is negative (for concave log-likelihood)
    floor_applied = np.sum(second_derivative >= -1e-15)
    second_derivative = np.where(second_derivative < -1e-15, second_derivative, -1e-15)
    if safeguard_events is not None and floor_applied > 0:
        safeguard_events.append(
            {
                "type": "hessian_floor",
                "parameter": parameter,
                "n_floor": int(floor_applied),
            }
        )

    # Compute working weights
    # w = -(d²l/dθ²) / (dη/dμ)²
    working_weights = -(second_derivative / (link_derivative**2))

    # Clip weights to avoid numerical issues
    working_weights = np.clip(working_weights, 1e-10, 1e10)

    # Compute working response
    # z = (η - offset) + (dl/dθ) / (dη/dμ * w)
    working_response = (eta - offset) + first_derivative / (
        link_derivative * working_weights
    )

    # Handle NaN values (can occur with mixed distributions)
    n_nan = int(np.sum(np.isnan(working_response)))
    working_response = np.where(np.isnan(working_response), 0.0, working_response)
    if safeguard_events is not None and n_nan > 0:
        safeguard_events.append(
            {
                "type": "nan_replacement",
                "parameter": parameter,
                "n_replaced": n_nan,
            }
        )

    # R's glim.fit does NOT clip the working response; a hard ±1e6 clip
    # corrupted IRLS for zero-inflated data (e.g. y=0 in Poisson made the
    # response explode and the clip then dominated the WLS solve).  Only
    # guard against non-finite values; extreme-but-finite responses are the
    # algorithm's signal, and step-halving / convergence checks handle them.
    if np.any(~np.isfinite(working_response)):
        warnings.warn(
            "non-finite working_response detected; replaced with 0.0. "
            "Model may not have converged. Consider checking data scale.",
            ConvergenceWarning,
            stacklevel=4,
        )
    working_response = np.where(np.isfinite(working_response), working_response, 0.0)

    return working_weights, working_response


def _summary_stats(values: np.ndarray) -> dict[str, float]:
    """Compact numeric summary used in smoother update diagnostics (Phase 3.4)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "min": float("nan"),
            "mean": float("nan"),
            "max": float("nan"),
            "n_nonfinite": 0,
        }
    finite = arr[np.isfinite(arr)]
    return {
        "min": float(np.min(finite)) if finite.size else float("nan"),
        "mean": float(np.mean(finite)) if finite.size else float("nan"),
        "max": float(np.max(finite)) if finite.size else float("nan"),
        "n_nonfinite": int(arr.size - finite.size),
    }


def _solve_cs_backfitting(
    X: np.ndarray,
    working_response: np.ndarray,
    W: np.ndarray,
    smooth_fits: Sequence[Any],
) -> np.ndarray:
    """Solve penalized WLS with exact Reinsch natural cubic spline backfitting for ``cs()``."""
    from ..custom_smoother import is_custom_smoother_registered
    from ..smooth_fitting import _as_square_penalty, _penalized_wls_numpy
    from ..smoothers.cs import fit_cubic_spline
    from ..smoothers.penalties import find_lambda_for_df

    w_eff = np.maximum(np.asarray(W, dtype=np.float64), 0.0)
    n_obs, n_cols = X.shape
    cs_info_list = []
    cs_col_set: set[int] = set()
    for sf in smooth_fits:
        if (sf.basis_smoother or sf.smoother) == "cs" and isinstance(
            getattr(sf, "cs_state", None), dict
        ):
            c_state = sf.cs_state
            ph_col = int(c_state.get("placeholder_col", sf.basis_columns[0]))
            fit_col = int(c_state.get("fitted_col", n_cols - 1))
            cs_col_set.add(ph_col)
            cs_col_set.add(fit_col)
            cs_info_list.append(
                (
                    sf,
                    np.asarray(c_state["x"], dtype=np.float64),
                    float(c_state.get("df", 3.0)),
                    ph_col,
                    fit_col,
                )
            )

    other_cols = [c for c in range(n_cols) if c not in cs_col_set]
    is_pure_single_cs = (
        len(cs_info_list) == 1
        and len(other_cols) == 1
        and np.allclose(X[:, other_cols[0]], 1.0)
    )

    if is_pure_single_cs:
        sf0, x0, df0, _ph0, fit_col0 = cs_info_list[0]
        if sf0.lambda_origin == "user_fixed" and sf0.lambda_ is not None:
            cs_res = fit_cubic_spline(
                x0, working_response, weights=w_eff, lambda_=float(sf0.lambda_)
            )
        else:
            cs_res = fit_cubic_spline(x0, working_response, weights=w_eff, df=df0)
        X[:, fit_col0] = cs_res.fitted_values
        coef = np.zeros(n_cols, dtype=np.float64)
        coef[fit_col0] = 1.0
        sf0.lambda_ = float(cs_res.lambda_)
        sf0.edf = float(cs_res.edf)
        sf0.cs_state["y"] = np.asarray(working_response, dtype=np.float64).tolist()
        sf0.cs_state["w"] = w_eff.tolist()
        sf0.cs_state["s"] = float(cs_res.lambda_)
        return coef

    other_pos = {c: idx for idx, c in enumerate(other_cols)}
    other_penalties = []
    for sf in smooth_fits:
        if (sf.basis_smoother or sf.smoother) == "cs":
            continue
        start, end = sf.basis_columns
        if start not in other_pos or (end - 1) not in other_pos:
            continue
        lam_eff = float(sf.lambda_)
        smoother_kind = sf.basis_smoother or sf.smoother
        if (
            sf.lambda_origin == "df_target"
            and sf.target_df is not None
            and (
                smoother_kind in {"ps", "pb", "re"}
                or is_custom_smoother_registered(str(smoother_kind))
            )
        ):
            ncols = end - start
            P_sq = _as_square_penalty(sf.penalty, ncols)
            try:
                lam_solved = float(
                    find_lambda_for_df(
                        np.asarray(X[:, start:end], dtype=np.float64),
                        np.asarray(P_sq, dtype=np.float64),
                        float(sf.target_df),
                        np.asarray(w_eff, dtype=np.float64),
                    )
                )
                if np.isfinite(lam_solved):
                    lam_eff = lam_solved
                    sf.lambda_ = lam_eff
            except Exception:
                pass
        loc_s = other_pos[start]
        loc_e = loc_s + (end - start)
        other_penalties.append(
            (loc_s, loc_e, np.asarray(sf.penalty, dtype=np.float64), lam_eff)
        )

    has_const_other = any(np.allclose(X[:, c], 1.0) for c in other_cols)
    X_other = X[:, other_cols] if other_cols else np.zeros((n_obs, 0), dtype=np.float64)
    cs_curves = [np.zeros(n_obs, dtype=np.float64) for _ in cs_info_list]
    beta_other = np.zeros(len(other_cols), dtype=np.float64)
    w_sum = max(float(np.sum(w_eff)), 1e-12)
    stored_cs_targets = [working_response.copy() for _ in cs_info_list]
    last_cs_results: list[Any] = [None for _ in cs_info_list]

    def _solve_other(target_vec: np.ndarray) -> np.ndarray:
        if not other_cols:
            return np.zeros(0, dtype=np.float64)
        if other_penalties:
            return _penalized_wls_numpy(
                np.asarray(X_other, dtype=np.float64),
                np.asarray(target_vec, dtype=np.float64),
                np.asarray(W, dtype=np.float64),
                other_penalties,
            )
        sqrt_w_o = np.sqrt(w_eff)
        beta_o, _, _, _ = np.linalg.lstsq(
            X_other * sqrt_w_o[:, None], target_vec * sqrt_w_o, rcond=None
        )
        return np.asarray(beta_o, dtype=np.float64)

    for _bf in range(15):
        r_other = working_response - sum(cs_curves)
        beta_other = _solve_other(r_other)
        eta_other = (
            X_other @ beta_other if other_cols else np.zeros(n_obs, dtype=np.float64)
        )

        max_delta = 0.0
        for j_idx, (sf_j, x_j, df_j, _ph_j, _fc_j) in enumerate(cs_info_list):
            other_cs = sum(cs_curves[k] for k in range(len(cs_curves)) if k != j_idx)
            r_j = working_response - eta_other - other_cs
            if sf_j.lambda_origin == "user_fixed" and sf_j.lambda_ is not None:
                res_j = fit_cubic_spline(
                    x_j, r_j, weights=w_eff, lambda_=float(sf_j.lambda_)
                )
            else:
                res_j = fit_cubic_spline(x_j, r_j, weights=w_eff, df=df_j)
            curve_j = np.asarray(res_j.fitted_values, dtype=np.float64)
            target_j = r_j
            if has_const_other:
                f_bar = float(np.sum(w_eff * curve_j) / w_sum)
                curve_j = curve_j - f_bar
                target_j = r_j - f_bar
            diff_j = float(np.max(np.abs(curve_j - cs_curves[j_idx])))
            if diff_j > max_delta:
                max_delta = diff_j
            cs_curves[j_idx] = curve_j
            stored_cs_targets[j_idx] = target_j
            last_cs_results[j_idx] = res_j
        if max_delta < 1e-7:
            break

    beta_other = _solve_other(working_response - sum(cs_curves))
    coef = np.zeros(n_cols, dtype=np.float64)
    if other_cols:
        coef[other_cols] = beta_other
    for j_idx, (sf_j, _x_j, _df_j, ph_j, fit_col_j) in enumerate(cs_info_list):
        res_j = last_cs_results[j_idx]
        X[:, fit_col_j] = cs_curves[j_idx]
        coef[ph_j] = 0.0
        coef[fit_col_j] = 1.0
        if res_j is not None:
            sf_j.lambda_ = float(res_j.lambda_)
            sf_j.edf = float(res_j.edf)
            sf_j.cs_state["s"] = float(res_j.lambda_)
        sf_j.cs_state["y"] = stored_cs_targets[j_idx].tolist()
        sf_j.cs_state["w"] = w_eff.tolist()
    return coef


def rs_step(
    y: np.ndarray,
    X: np.ndarray,
    fitted_values: np.ndarray,
    weights: np.ndarray,
    family: FamilyDefinition,
    parameter: str,
    other_parameters: Optional[Dict[str, np.ndarray]] = None,
    offset: Optional[np.ndarray] = None,
    max_iter: int = 1,
    tol: float = 1e-4,
    step_size: float = 1.0,
    auto_step: bool = True,
    verbose: bool = False,
    smooth_info=None,  # 新增：SmoothDesignInfo 或 None
    solver_backend: SolverBackend | None = None,
    safeguard_events: list[dict[str, object]] | None = None,
) -> RSStepResult:
    """Perform one RS algorithm step for a single parameter.

    This implements the inner loop of the RS algorithm, which updates
    one distribution parameter (μ, σ, ν, or τ) using iterative reweighted
    least squares (IRLS).

    Parameters
    ----------
    y : np.ndarray
        Response variable
    X : np.ndarray
        Design matrix for this parameter
    fitted_values : np.ndarray
        Current fitted values for this parameter
    weights : np.ndarray
        Observation weights
    family : FamilyDefinition
        Distribution family
    parameter : str
        Parameter name ("mu", "sigma", "nu", or "tau")
    other_parameters : dict, optional
        Dictionary of other parameter values (e.g., {"sigma": sigma_values})
    offset : np.ndarray, optional
        Offset for this parameter
    max_iter : int, default=1
        Maximum inner IRLS iterations.  R's glim.fit runs this loop with
        glim.control()'s cyc = 50 and stops when the absolute global-deviance
        change falls under cc = 0.001 (D2.36); rs_fit passes those values in.
        The 1 here is only the standalone-call default.
    tol : float, default=1e-4
        Convergence tolerance for deviance
    step_size : float, default=1.0
        Step size for parameter updates (0 < step_size <= 1)
    auto_step : bool, default=True
        Whether to automatically reduce step size if deviance increases
    verbose : bool, default=False
        Whether to print iteration details

    Returns
    -------
    result : RSStepResult
        Result containing updated values and convergence information

    Notes
    -----
    The RS algorithm uses a GLIM-style iterative procedure:

    1. Compute working weights and working response
    2. Fit weighted least squares
    3. Update fitted values
    4. Check convergence
    5. Repeat until convergence or max iterations

    The algorithm includes automatic step-halving if the deviance increases,
    which helps with convergence in difficult cases.

    Examples
    --------
    >>> result = rs_step(
    ...     y=y,
    ...     X=X_mu,
    ...     fitted_values=mu,
    ...     weights=w,
    ...     family=family,
    ...     parameter="mu",
    ...     other_parameters={"sigma": sigma}
    ... )
    >>> mu_new = result.fitted_values
    """
    if offset is None:
        offset = np.zeros_like(y)

    if other_parameters is None:
        other_parameters = {}

    # For families that require other parameters (like sigma for Normal),
    # provide default values if not specified
    if parameter == "mu" and "sigma" not in other_parameters:
        # Estimate sigma from residuals if not provided
        if "sigma" in family.parameters:
            residuals = y - fitted_values
            sigma_est = np.std(residuals) if np.std(residuals) > 0 else 1.0
            # Ensure sigma is not too small to avoid numerical issues
            sigma_est = max(sigma_est, 1e-6)
            other_parameters = {**other_parameters, "sigma": np.full_like(y, sigma_est)}
    elif parameter == "sigma" and "mu" not in other_parameters:
        # Use fitted_values as mu if not provided
        if "mu" in family.parameters:
            other_parameters = {**other_parameters, "mu": fitted_values.copy()}

    # Week 4 validation: enforce parameter-domain safety before updates
    _validation_inputs = {parameter: fitted_values}
    _validation_inputs.update(other_parameters)
    ensure_valid_likelihood_inputs(family, _validation_inputs)

    # Get link functions for this parameter
    link_fun = family.link_functions[parameter]
    link_inv = family.link_inverses[parameter]

    backend = solver_backend or NumpySolverBackend(family)
    link_name = family.links.get(parameter, "identity")
    link_deriv_func = family.link_derivatives[parameter]
    eta_lo, eta_hi = _get_eta_bounds(link_name)

    # Initialize
    eta = _eval_link_np(link_name, fitted_values, link_fun)
    coef_old: np.ndarray | None = None
    # Assigned in each solve branch below; on iteration > 0 it holds the
    # previous iteration's coefficients.  Initialising it here keeps the
    # damping path free of an implicit first-iteration name.
    coef: np.ndarray | None = None
    old_deviance = np.inf
    converged = False
    step_halving_count = 0
    last_condition_number = float("nan")
    last_gradient_norm = float("nan")

    # Compute INITIAL derivatives (before loop, following R's glim.fit structure)
    first_deriv, second_deriv = backend.compute_score_hessian(
        parameter=parameter,
        y=y,
        fitted=fitted_values,
        context=other_parameters,
    )

    dmu_deta = _eval_link_deriv_np(link_name, eta, link_deriv_func)
    safe_dmu_deta = np.where(
        np.abs(dmu_deta) < 1e-15,
        np.where(dmu_deta < 0.0, -1e-15, 1e-15),
        dmu_deta,
    )
    link_deriv = 1.0 / safe_dmu_deta

    # Compute INITIAL working weights and response
    working_response, working_weights = backend.iwls_step(
        state=IWLSState(
            design=X,
            eta=eta,
            fitted=fitted_values,
            observation_weights=weights,
        ),
        score=first_deriv,
        hessian=second_deriv,
        link_derivative=link_deriv,
        offset=offset,
        safeguard_events=safeguard_events,
        parameter=parameter,
    )

    for iteration in range(max_iter):
        if iteration > 0:
            coef_old = coef.copy()
        # Check for invalid values
        if np.any(np.isnan(working_weights)) or np.any(np.isnan(working_response)):
            raise ValueError(
                f"NaN values in working weights or response for parameter {parameter}"
            )
        if np.any(~np.isfinite(working_weights)) or np.any(
            ~np.isfinite(working_response)
        ):
            raise ValueError(
                f"Inf values in working weights or response for parameter {parameter}"
            )

        # Fit weighted least squares with CURRENT working weights and response
        # (which were computed from the PREVIOUS iteration's fitted values)
        W = working_weights * weights
        if (
            smooth_info is not None
            and hasattr(smooth_info, "smooth_fits")
            and smooth_info.smooth_fits
        ):
            # ── 带惩罚的加权最小二乘（P-IRLS）──
            # 从 SmoothDesignInfo 提取每个平滑项的惩罚信息；对于 df_target 平滑项
            # （ps/pb/re），在当前 IRLS 有效权重 W 下即时求解 lambda，消除 1 步滞后振荡。
            from ..custom_smoother import is_custom_smoother_registered
            from ..smooth_fitting import _as_square_penalty, _penalized_wls_numpy
            from ..smoothers.penalties import find_lambda_for_df

            w_eff = np.maximum(np.asarray(W, dtype=np.float64), 0.0)
            has_cs = any(
                (sf.basis_smoother or sf.smoother) == "cs"
                and isinstance(getattr(sf, "cs_state", None), dict)
                for sf in smooth_info.smooth_fits
            )
            if has_cs:
                coef = _solve_cs_backfitting(
                    X, working_response, W, smooth_info.smooth_fits
                )
            else:
                penalties = []
                for sf in smooth_info.smooth_fits:
                    lam_eff = float(sf.lambda_)
                    smoother_kind = sf.basis_smoother or sf.smoother
                    if (
                        sf.lambda_origin == "df_target"
                        and sf.target_df is not None
                        and (
                            smoother_kind in {"ps", "pb", "re"}
                            or is_custom_smoother_registered(str(smoother_kind))
                        )
                    ):
                        start, end = sf.basis_columns
                        ncols = end - start
                        P_sq = _as_square_penalty(sf.penalty, ncols)
                        try:
                            lam_solved = float(
                                find_lambda_for_df(
                                    np.asarray(X[:, start:end], dtype=np.float64),
                                    np.asarray(P_sq, dtype=np.float64),
                                    float(sf.target_df),
                                    np.asarray(w_eff, dtype=np.float64),
                                )
                            )
                            if np.isfinite(lam_solved):
                                lam_eff = lam_solved
                                sf.lambda_ = lam_eff
                        except Exception:
                            pass
                    penalties.append(
                        (
                            sf.basis_columns[0],
                            sf.basis_columns[1],
                            np.asarray(sf.penalty, dtype=np.float64),
                            lam_eff,
                        )
                    )
                coef = _penalized_wls_numpy(
                    np.asarray(X, dtype=np.float64),
                    np.asarray(working_response, dtype=np.float64),
                    np.asarray(W, dtype=np.float64),
                    penalties,
                )
        else:
            # ── 标准加权最小二乘（无平滑项）──
            sqrt_W = np.sqrt(W)
            WX_np = X * sqrt_W[:, None]
            gram = WX_np.T @ WX_np
            stabilized = stabilize_hessian(gram)
            last_condition_number = stabilized.condition_number
            if (safeguard_events is not None) and stabilized.lambda_value > 0.0:
                safeguard_events.append(
                    {
                        "type": "hessian_ridge",
                        "parameter": parameter,
                        "iteration": iteration,
                        "lambda": float(stabilized.lambda_value),
                    }
                )
            coef = backend.wls_solve(
                design=X,
                working_response=working_response,
                weights=W,
                ridge=(
                    stabilized.lambda_value if stabilized.lambda_value > 0.0 else None
                ),
                # Phase 7.3: Gram/stabilization already computed above.
                skip_stabilize=True,
            )

        # Update linear predictor with damped step size (and sync coef)
        eta_old = eta.copy()
        if coef_old is None and (step_size != 1.0 or auto_step):
            coef_old, _, _, _ = np.linalg.lstsq(X, eta_old - offset, rcond=None)
        if step_size != 1.0 and coef_old is not None:
            coef = step_size * coef + (1.0 - step_size) * coef_old
        eta_new = X @ coef + offset
        eta_candidate = step_size * eta_new + (1 - step_size) * eta_old
        link_name = family.links.get(parameter, "identity")
        eta_lo, eta_hi = _get_eta_bounds(link_name)
        eta_clipped = np.clip(eta_candidate, eta_lo, eta_hi)
        if np.any(eta_clipped != eta_candidate):
            n_clipped = int(np.sum(eta_clipped != eta_candidate))
            if safeguard_events is not None:
                safeguard_events.append(
                    {
                        "type": "eta_clip",
                        "parameter": parameter,
                        "iteration": iteration,
                        "n_clipped": n_clipped,
                        "total": int(len(eta_candidate)),
                    }
                )
            warnings.warn(
                f"eta clipped for parameter '{parameter}' (link='{link_name}'): {n_clipped}/{len(eta_candidate)} values out of [{eta_lo}, {eta_hi}]",
                ConvergenceWarning,
                stacklevel=3,
            )
        eta = eta_clipped

        # Update fitted values
        fitted_values = _eval_link_inv_np(link_name, eta, link_inv)

        dev_param_dict = {"y": y, parameter: fitted_values}
        dev_param_dict.update(other_parameters)
        dev_incr = _eval_deviance_inc(backend, family, dev_param_dict)
        deviance = np.sum(weights * dev_incr)

        if auto_step and deviance > old_deviance and iteration >= 1:
            for _ in range(5):
                eta = eta_old + 0.5 * (eta - eta_old)
                if coef_old is not None:
                    coef = 0.5 * (coef_old + coef)
                step_halving_count += 1
                fitted_values = _eval_link_inv_np(link_name, eta, link_inv)
                dev_param_dict = {"y": y, parameter: fitted_values}
                dev_param_dict.update(other_parameters)
                dev_incr = _eval_deviance_inc(backend, family, dev_param_dict)
                deviance = np.sum(weights * dev_incr)
                if (old_deviance - deviance) > tol:
                    break

        if verbose:
            print(f"  Inner iteration {iteration + 1}: deviance = {deviance:.6f}")

        if (
            np.isfinite(old_deviance)
            and np.isfinite(deviance)
            and abs(old_deviance - deviance) < tol
        ):
            converged = True
            break

        old_deviance = deviance

        first_deriv, second_deriv = backend.compute_score_hessian(
            parameter=parameter,
            y=y,
            fitted=fitted_values,
            context=other_parameters,
        )
        last_gradient_norm = float(np.linalg.norm(first_deriv))

        dmu_deta = _eval_link_deriv_np(link_name, eta, link_deriv_func)
        safe_dmu_deta = np.where(
            np.abs(dmu_deta) < 1e-15,
            np.where(dmu_deta < 0.0, -1e-15, 1e-15),
            dmu_deta,
        )
        link_deriv = 1.0 / safe_dmu_deta

        # Recompute working weights and response for NEXT iteration
        working_response, working_weights = backend.iwls_step(
            state=IWLSState(
                design=X,
                eta=eta,
                fitted=fitted_values,
                observation_weights=weights,
            ),
            score=first_deriv,
            hessian=second_deriv,
            link_derivative=link_deriv,
            offset=offset,
            safeguard_events=safeguard_events,
            parameter=parameter,
        )

    return RSStepResult(
        fitted_values=fitted_values,
        linear_predictor=eta,
        coefficients=coef,
        working_weights=working_weights,
        working_response=working_response,
        deviance=deviance,
        converged=converged,
        iterations=iteration + 1,
        step_halving_count=step_halving_count,
        last_condition_number=last_condition_number,
        last_gradient_norm=last_gradient_norm,
    )


def _has_converged(dev_old: float, dev_new: float, tol: float) -> bool:
    """Absolute deviance-change criterion, matching R's RS outer loop.

    R (gamlss-5.R:305) runs ``while (abs(G.dev.old-G.dev) > c.crit && iter <
    n.cyc)`` after seeding ``G.dev.old <- G.dev+1`` -- absolute-only.  R even
    documents *removing* a relative variant of this test on 2003-06-11
    (gamlss-5.R:376-377: "taken out (abs((G.dev-G.dev.old)/(0.1+abs(G.dev.old)))
    <c.crit&&iter<=n.cyc)").

    The relative branch this function used to carry misfired on exactly that
    seeded iteration: the fabricated change is 1.0, so once the *starting*
    deviance exceeds 1/rtol the relative test declares convergence before a
    single outer cycle runs.  Measured on the NBII y~x sample in D2.50:
    initial deviance 4.77e6 -> rel change 2.1e-7 < 1e-6 -> "Converged in 0
    iterations", converged=True, on a point 3 orders of magnitude from R's
    answer.  A diverged start was reported as a converged fit.
    """
    return abs(dev_old - dev_new) < tol


#: Threshold above which the eta-scale score is *reported* as evidence that the
#: deviance criterion certified a point that is not stationary (D2.24).
#:
#: This is documentation, not a gate.  The first draft of this feature did gate
#: on it -- ``converged`` was cleared above ``1e-3`` and a new termination reason
#: ``stalled_at_nonzero_gradient`` was emitted -- on the strength of a clean
#: separation between "good" families (8.3e-14 .. 9.4e-05) and "bad" ones (1.0
#: and 1.6e+09).  Measuring whether a gradient step can actually *lower the
#: deviance* at each of those points refuted it:
#:
#:     family   eta_gradient   deviance gain from a Fisher step
#:     PO           1.6e-03          1.9e-08    <- no descent
#:     WEI2         1.2e-02          2.9e-06    <- descends
#:     GG           2.6e-01          8.1e-05    <- descends
#:     LOGITNO      2.5e+00          9.1e-13    <- no descent
#:     BCPE         1.2e+00          9.0e-03    <- descends
#:     LNO          8.8e+12          4.3e+12    <- descends
#:
#: PO and WEI2 overlap by a factor of seven, so no threshold on the gradient
#: separates them: magnitude measures how far the iterate is in score units,
#: not how much objective is still reachable.  Gating on it would have
#: mislabelled a converged Poisson fit as stalled while missing nothing.
#:
#: The measurement is therefore published as a diagnostic and the caller
#: decides.  Same shape as the D2.19 parameter-floor judgement: the only
#: admissible test for "is this really the boundary" is to ask what the
#: objective does on the other side, never to compare magnitudes.
ETA_GRADIENT_TOL = 1e-3


def eta_gradient_norms(
    family: FamilyDefinition,
    y: np.ndarray,
    fitted_values: Dict[str, np.ndarray],
    linear_predictors: Dict[str, np.ndarray],
    design_matrices: Dict[str, np.ndarray],
    weights: np.ndarray,
) -> Dict[str, float]:
    """Return ``max |X' W dlogL/deta|`` per estimated parameter.

    The deviance criterion in :func:`_has_converged` is a statement about *how
    much the objective moved*, not about *where the iterate sits*.  Both
    implementations of RS can satisfy it far away from a stationary point:
    on the Box-Cox ``BCPE`` scanner sample, R stops at deviance 122.825553739
    and we stop at 94.153575 (94.115025 given 40 cycles), and at R's own
    reported optimum the eta-scale score is still ``dldm = -21.6``,
    ``sigma*dldd = -48.0``, ``dldv = -8.2`` -- with ``converged = TRUE``
    because the deviance moved by less than ``c.crit``.

    This is the quantity an IRLS step actually drives to zero, so it is the
    only honest companion to the deviance criterion.  The chain rule needs the
    link derivative at ``eta`` (``dmu/deta``), which is why the natural-scale
    ``dld`` alone is not comparable across links: for ``BCPE`` ``tau.link`` is
    ``log`` while ``nu.link`` is ``identity``.

    Kept separate from :func:`rs_step` on purpose.  ``last_gradient_norm``
    there is ``||dld||`` on the *natural* scale and is recorded *before* the
    step, so it cannot answer "is the point we are returning stationary".
    """
    norms: Dict[str, float] = {}
    use_fast_np = _is_fast_builtin_family(family)
    y_np = np.asarray(y, dtype=np.float64)
    fitted_np = {p: np.asarray(v, dtype=np.float64) for p, v in fitted_values.items()}
    for parameter in family.estimable_parameters:
        if parameter not in fitted_np or parameter not in design_matrices:
            continue
        context = {p: v for p, v in fitted_np.items() if p != parameter}
        try:
            eta = np.asarray(linear_predictors.get(parameter), dtype=np.float64)
            if use_fast_np:
                # The fast path takes the *fitted value of this parameter* plus
                # the dict of the others; passing the whole fitted dict as
                # ``fitted`` (and dropping ``context``) raises a TypeError that
                # the handler below used to swallow into a NaN norm, which made
                # every NO/PO/GA/BI fit report "gradient un-measured".
                score_h = _fast_np_score_hessian(
                    family.name,
                    parameter,
                    y_np,
                    fitted_np[parameter],
                    context,
                )
                if score_h is not None:
                    score = np.asarray(score_h[0], dtype=np.float64)
                else:
                    score = np.asarray(
                        family.score_functions[parameter](
                            y=y_np,
                            **{parameter: fitted_np[parameter]},
                            **context,
                        ),
                        dtype=np.float64,
                    )
                link_deriv = np.asarray(
                    _eval_link_deriv_np(
                        family.links[parameter],
                        eta,
                        family.link_derivatives[parameter],
                    ),
                    dtype=np.float64,
                )
            else:
                score = np.asarray(
                    family.score_functions[parameter](
                        y=y,
                        **{parameter: fitted_np[parameter]},
                        **context,
                    ),
                    dtype=np.float64,
                )
                link_deriv = np.asarray(
                    family.link_derivatives[parameter](eta), dtype=np.float64
                )
            X = np.asarray(design_matrices[parameter], dtype=np.float64)
            grad = X.T @ (weights * score * link_deriv)
        except Exception as exc:  # noqa: BLE001 - see comment
            # A family whose score cannot be re-evaluated must not make the fit
            # itself fail; report it as un-measured rather than as zero.
            #
            # This handler used to hide a broken *call* here (wrong arity, the
            # fitted dict passed where an array belonged), which NaN'd the
            # diagnostic for every NO/PO/GA/BI fit without any test noticing.
            # The broad catch stays so third-party families degrade to NaN, but
            # the fast-path families now have a finite-norm test of their own
            # (test_rs_eta_gradient_diagnostic), so this cannot silently recur.
            norms[parameter] = float("nan")
            logger.debug(
                "eta_gradient_norms: %s score not re-evaluable: %s: %s",
                parameter,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            continue
        finite = grad[np.isfinite(grad)]
        norms[parameter] = float(np.abs(finite).max()) if finite.size else float("nan")
    return norms


def rs_fit(
    formula: str,
    family: Any,
    data: Dict[str, Any],
    sigma_formula: str = "~1",
    parameter_formulas: Optional[Dict[str, str]] = None,
    weights: Optional[np.ndarray] = None,
    max_iter: int = 20,
    tol: float = 1e-4,
    rtol: float = 1e-6,
    mu_step: float = 1.0,
    sigma_step: float = 1.0,
    nu_step: float = 1.0,
    tau_step: float = 1.0,
    auto_step: bool = True,
    verbose: bool = False,
    raise_on_lambda_failure: bool = False,
    routing_decision: Optional[Dict[str, Any]] = None,
    warm_start_policy: WarmStartPolicy | None = None,
    i_control: GLIMControl | None = None,
    start_values: Optional[Dict[str, Any]] = None,
    contrasts: Any | None = None,
) -> GAMLSSModel:
    """Fit GAMLSS model using RS (Rigby-Stasinopoulos) algorithm.

    This is the main fitting function that implements the complete RS algorithm,
    which alternates between updating each distribution parameter until the
    global deviance converges.

    Parameters
    ----------
    formula : str
        Formula for μ parameter
    family : Any
        Distribution family (name or FamilyDefinition)
    data : dict
        Data dictionary
    sigma_formula : str, default="~1"
        Formula for σ parameter
    parameter_formulas : dict, optional
        Formulas for ν and τ parameters
    weights : np.ndarray, optional
        Observation weights
    max_iter : int, default=20
        Maximum number of outer iterations
    tol : float, default=1e-4
        Convergence tolerance for global deviance
    mu_step : float, default=1.0
        Step size for μ updates
    sigma_step : float, default=1.0
        Step size for σ updates
    nu_step : float, default=1.0
        Step size for ν updates
    tau_step : float, default=1.0
        Step size for τ updates
    auto_step : bool, default=True
        Whether to automatically reduce step size if deviance increases
    verbose : bool, default=False
        Whether to print iteration details

    Returns
    -------
    model : GAMLSSModel
        Fitted GAMLSS model

    Notes
    -----
    The RS algorithm proceeds as follows:

    **Outer Loop** (until convergence):
        1. Update μ (if not fixed)
        2. Update σ (if not fixed)
        3. Update ν (if not fixed)
        4. Update τ (if not fixed)
        5. Compute global deviance
        6. Check convergence

    **Inner Loop** (for each parameter):
        - Use IRLS to update the parameter
        - Iterate until parameter-specific convergence

    The algorithm is robust and typically converges in 5-10 outer iterations.

    Examples
    --------
    >>> from omnilss.algorithms import rs_fit
    >>>
    >>> # Basic usage
    >>> model = rs_fit(
    ...     formula="y ~ x1 + x2",
    ...     family="NO",
    ...     data=data
    ... )
    >>>
    >>> # With smoothing
    >>> model = rs_fit(
    ...     formula="y ~ pb(x1) + x2",
    ...     sigma_formula="~ pb(x3)",
    ...     family="NO",
    ...     data=data,
    ...     verbose=True
    ... )
    >>>
    >>> # Four-parameter distribution
    >>> model = rs_fit(
    ...     formula="y ~ x1",
    ...     sigma_formula="~ x2",
    ...     parameter_formulas={"nu": "~ x3", "tau": "~ x4"},
    ...     family="BCT",
    ...     data=data
    ... )

    References
    ----------
    Rigby, R. A., & Stasinopoulos, D. M. (2005). Generalized additive models
    for location, scale and shape. Journal of the Royal Statistical Society:
    Series C (Applied Statistics), 54(3), 507-554.
    """
    from ..distributions import resolve_family
    from ..fitting import (
        _build_design_matrix_with_smooths,
        _fixed_parameter_term,
        _initial_mu_beta,
        _initial_mu_target,
        _initial_parameter_value,
        _initial_sigma,
        _initial_sigma_fitted,
        _parse_formula_core,
        _resolve_fixed_parameter_values,
        _resolve_parameter_formulas,
        _resolve_start_values,
        _weighted_least_squares,
    )

    # Resolve family
    family = resolve_family(family)

    # Inner-loop control (D2.36): R's gamlss::glim.fit iterates each parameter
    # update inside `while (abs(olddv - dv) > cc && itn < cyc)` with
    # glim.control() defaults cc = 0.001 and cyc = 50 (live R, gamlss 5.5-0).
    # Before D2.36 this call site hardcoded max_iter=1 -- one IRLS step per
    # parameter per outer cycle -- which the docstring claimed was "matching
    # R's gamlss::glim.fit" but is not: it starves the inner loop and left the
    # Box-Cox sigma.initial = 0.1 start unusable (weights collapse, steps
    # explode), which is what blocked adopting R's family starting values in
    # D2.35.
    if i_control is None:
        i_control = glim_control()

    if verbose:
        print("=" * 70)
        print("RS Algorithm - Full Implementation")
        print("=" * 70)
        print(f"Family: {family.name}")
        print(f"Parameters: {family.parameters}")
        print(f"Max iterations: {max_iter}")
        print(f"Tolerance: {tol}")
        print(
            "RS inner-loop policy: glim.fit aligned "
            f"(cc={i_control.cc}, cyc={i_control.cyc})"
        )
        print("=" * 70)

    # Parse formulas
    response_name = _parse_formula_core(formula).response
    resolved_formulas = _resolve_parameter_formulas(
        response=response_name,
        family=family,
        mu_formula=formula,
        sigma_formula=sigma_formula,
        parameter_formulas=parameter_formulas,
    )

    # Get response variable
    y = np.asarray(data[response_name], dtype=np.float64)
    n = len(y)

    # Get weights
    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)

    # Get fixed parameter values
    fixed_parameter_values = _resolve_fixed_parameter_values(family, data, n, y)

    # D2.131: R's mu.start/sigma.start/nu.start/tau.start (parameter scale).
    # Scalars are recycled to length n, exactly as gamlss-5.R:1028 does.
    start_values = _resolve_start_values(family, start_values, n)

    # D2.136: record how each categorical term was coded so prediction can
    # rebuild exactly the same columns (see prediction._build_design_matrix...).
    factor_spec: dict[str, dict[str, Any]] = {}

    # Build design matrices for all parameters
    design_matrices = {}
    smooth_infos = {}
    predictor_labels = {}

    for parameter in family.parameters:
        if parameter in fixed_parameter_values:
            continue

        param_formula = resolved_formulas[parameter]
        _, param_X, param_labels, param_smooth_info = _build_design_matrix_with_smooths(
            param_formula,
            data,
            weights=weights,
            contrasts=contrasts,
            factor_spec=factor_spec,
        )

        design_matrices[parameter] = param_X
        smooth_infos[parameter] = param_smooth_info
        predictor_labels[parameter] = param_labels

    from ..formula_parser import evaluate_formula_offset, parse_formula

    offsets: dict[str, np.ndarray] = {
        parameter: evaluate_formula_offset(
            parse_formula(resolved_formulas[parameter]), data, n
        )
        for parameter in family.parameters
        if parameter not in fixed_parameter_values
    }

    timing_split = {"warm_start": 0.0, "core_rs": 0.0, "host_device_sync": 0.0}
    warm_start_t0 = time.perf_counter()
    warm_start = warm_start_policy or FamilyHeuristicInit()
    warm_start_kwargs = {
        "y": y,
        "parameter_names": tuple(family.estimable_parameters),
    }
    if isinstance(warm_start, FamilyHeuristicInit):
        warm_start_kwargs["family_name"] = family.name
    warm_start_result = warm_start.initialize(**warm_start_kwargs)
    solver_backend = _select_solver_backend(family, n, routing_decision)

    # Initialize parameter values
    parameter_values = {}
    coefficients = {}
    linear_predictors = {}

    # Initialize mu
    if "mu" in design_matrices:
        mu_X = design_matrices["mu"]
        mu_smooth_info = smooth_infos["mu"]
        mu_offset = offsets["mu"]
        has_mu_offset = bool(np.any(mu_offset != 0.0))
        warm_mu = warm_start_result.initial_fitted.get("mu")

        if mu_smooth_info is not None:
            if has_mu_offset:
                eta_target = np.asarray(
                    _initial_mu_target(
                        family, y, w, fixed_parameter_values=fixed_parameter_values
                    ),
                    dtype=np.float64,
                )
                beta_mu = _weighted_least_squares(
                    mu_X, eta_target - mu_offset, w, smooth_info=mu_smooth_info
                )
                mu_linear = mu_X @ beta_mu + mu_offset
            else:
                beta_mu = _weighted_least_squares(
                    mu_X, y, w, smooth_info=mu_smooth_info
                )
                mu_linear = mu_X @ beta_mu
        else:
            # D2.38: with the default (family heuristic) policy the initial
            # *fitted values* are R's per-observation ``mu.initial`` vector
            # (link-scale), not a coefficient-space compression of it.  Live
            # R hands the per-observation vector to the first ``glim.fit`` --
            # working weights/response of the first inner iteration are
            # evaluated there -- so the RS trajectory only locks onto R's
            # when our initial state matches.  Compressing the start through
            # lstsq first (the previous behaviour) put PE/ST2/GPO/NET on
            # different trajectories that ended up to 4.8e-2 rel away from
            # R's deviance.  The coefficients are still the WLS compression
            # of the same target (bookkeeping until the first rs_step
            # recomputes them from the working response).
            use_family_init = isinstance(warm_start, FamilyHeuristicInit)
            if "mu" in start_values:
                # R: mu <- mu.start; the first glim.fit receives
                # eta = mu.linkfun(mu.start) per observation (gamlss-5.R:431).
                # Same treatment as family$mu.initial -- the coefficients are
                # only the WLS bookkeeping of that vector, not the state.
                eta_target = np.asarray(
                    family.link_functions["mu"](
                        jnp.asarray(start_values["mu"], dtype=jnp.float64)
                    ),
                    dtype=np.float64,
                )
                beta_mu, _, _, _ = np.linalg.lstsq(
                    mu_X, eta_target - mu_offset, rcond=None
                )
                mu_linear = eta_target
            elif use_family_init:
                eta_target = _initial_mu_target(
                    family, y, w, fixed_parameter_values=fixed_parameter_values
                )
                if has_mu_offset:
                    beta_mu, _, _, _ = np.linalg.lstsq(
                        mu_X,
                        np.asarray(eta_target, dtype=np.float64) - mu_offset,
                        rcond=None,
                    )
                else:
                    beta_mu = _initial_mu_beta(
                        family,
                        mu_X,
                        y,
                        w,
                        fixed_parameter_values=fixed_parameter_values,
                    )
                mu_linear = np.asarray(eta_target, dtype=np.float64)
            elif warm_mu is not None:
                warm_mu = np.asarray(warm_mu, dtype=np.float64)
                if warm_mu.shape == (n,):
                    eta_warm_mu = np.asarray(
                        family.link_functions["mu"](
                            jnp.asarray(warm_mu, dtype=jnp.float64)
                        ),
                        dtype=np.float64,
                    )
                    beta_mu, _, _, _ = np.linalg.lstsq(
                        mu_X, eta_warm_mu - mu_offset, rcond=None
                    )
                    mu_linear = mu_X @ beta_mu + mu_offset
                else:
                    beta_mu = _initial_mu_beta(
                        family,
                        mu_X,
                        y,
                        w,
                        fixed_parameter_values=fixed_parameter_values,
                    )
                    mu_linear = mu_X @ beta_mu + mu_offset
            else:
                beta_mu = _initial_mu_beta(
                    family, mu_X, y, w, fixed_parameter_values=fixed_parameter_values
                )
                mu_linear = mu_X @ beta_mu + mu_offset

        mu = np.asarray(
            family.link_inverses["mu"](jnp.asarray(mu_linear, dtype=jnp.float64)),
            dtype=np.float64,
        )

        parameter_values["mu"] = mu
        coefficients["mu"] = beta_mu
        linear_predictors["mu"] = mu_linear
    else:
        # Fixed mu
        parameter_values["mu"] = fixed_parameter_values["mu"]
        linear_predictors["mu"] = np.asarray(
            family.link_functions["mu"](
                jnp.asarray(parameter_values["mu"], dtype=jnp.float64)
            ),
            dtype=np.float64,
        )

    # Initialize other parameters
    for parameter in family.parameters:
        if parameter == "mu" or parameter in fixed_parameter_values:
            continue

        param_X = design_matrices[parameter]
        param_smooth_info = smooth_infos[parameter]
        param_formula = resolved_formulas[parameter]

        # Get initial value
        if parameter == "sigma":
            initial_value = _initial_sigma(
                family,
                y,
                parameter_values["mu"],
                w,
                fixed_parameter_values=fixed_parameter_values,
            )
            # Ensure sigma is not too small to avoid numerical issues
            initial_value = max(initial_value, 1e-6)
        else:
            initial_value = _initial_parameter_value(
                family, parameter, y, parameter_values["mu"], w
            )
        # NOTE (Phase 2.1): family-aware initialisation (_initial_sigma /
        # _initial_parameter_value) is the single source of truth for non-mu
        # parameters.  The generic warm-start heuristic (mu=y_mean, sigma=y_sd,
        # others=1.0) has no family context and its sigma/nu values can be far
        # off the R initialisation (e.g. ZAGA: nu=1.0 -> logit(1.0)~36, and
        # sigma=y_sd vs R's sigma=1), which corrupted the first RS step.
        # warm_start_result is intentionally not consulted here; see NOTE above.

        # D2.38: the initial *fitted values* handed to rs_step are the
        # per-observation response-scale start vector -- R's ``sigma.initial``
        # state -- not its coefficient-space compression.  For
        # intercept-only formulas the compression is lossless and nothing
        # changes numerically; PE/PE2 carry a genuinely per-observation
        # expression, and for richer formulas R also starts from the
        # (constant) vector before the first glim.fit compresses it.
        if parameter in start_values:
            # R hands the user's per-observation vector to glim.fit as well
            # (gamlss-5.R:1061/1095/1129) -- same scale as sigma.initial.
            param_start = start_values[parameter]
        elif parameter == "sigma":
            param_start = _initial_sigma_fitted(
                family,
                y,
                parameter_values["mu"],
                w,
                fixed_parameter_values=fixed_parameter_values,
            )
        else:
            param_start = np.full(n, float(initial_value), dtype=np.float64)

        # Initialize linear predictor (per-observation, link scale)
        eta_init = np.asarray(
            family.link_functions[parameter](
                jnp.asarray(param_start, dtype=jnp.float64)
            ),
            dtype=np.float64,
        )

        param_offset = offsets[parameter]
        has_param_offset = bool(np.any(param_offset != 0.0))

        # Fit initial coefficients
        if param_smooth_info is not None:
            beta_param = _weighted_least_squares(
                param_X,
                eta_init - param_offset if has_param_offset else eta_init,
                w,
                smooth_info=param_smooth_info,
            )
            eta_param = param_X @ beta_param + param_offset
            param_link = family.links.get(parameter, "identity")
            param_value = _eval_link_inv_np(
                param_link, eta_param, family.link_inverses[parameter]
            )
            # Ensure sigma is not too small to avoid numerical issues
            if parameter == "sigma":
                param_value = np.maximum(param_value, 1e-6)
        else:
            beta_param, _, _, _ = np.linalg.lstsq(
                param_X, eta_init - param_offset, rcond=None
            )
            eta_param = eta_init
            param_value = param_start

        parameter_values[parameter] = param_value
        coefficients[parameter] = beta_param
        linear_predictors[parameter] = eta_param

    # Add fixed parameters (e.g. BI's bd denominator).
    # Fixed parameters are data, not model parameters — they have no link
    # function and are stored directly without transformation.
    for parameter, value in fixed_parameter_values.items():
        parameter_values[parameter] = value
        # Only store a linear predictor if the family actually defines a link
        # for this parameter (most fixed params like bd do not).
        if parameter in family.link_functions:
            linear_predictors[parameter] = np.asarray(
                family.link_functions[parameter](jnp.asarray(value, dtype=jnp.float64)),
                dtype=np.float64,
            )
        else:
            linear_predictors[parameter] = np.asarray(value, dtype=np.float64)

    # Compute initial global deviance.
    #
    # Fixed parameters belong here for the same reason they belong in
    # ``other_params`` above: without ``bd`` a binomial family is scored as a
    # Bernoulli on a raw count.  Kept in one dict so the inner-step-halving
    # deviance below and the per-cycle deviance here cannot drift apart.
    dev_kwargs = {"y": y, **parameter_values, **fixed_parameter_values}
    g_dev_incr = _eval_deviance_inc(solver_backend, family, dev_kwargs)
    g_dev = np.sum(w * g_dev_incr)
    g_dev_old = g_dev + 1
    timing_split["warm_start"] = float(time.perf_counter() - warm_start_t0)

    # 记录每个参数最新的 IRLS 工作向量（用于λ更新）
    last_working_weights: dict = {}
    last_working_response: dict = {}

    if verbose:
        print(f"Initial Global Deviance: {g_dev:.6f}")
        print("=" * 70)

    # Step sizes for each parameter
    step_sizes = {"mu": mu_step, "sigma": sigma_step, "nu": nu_step, "tau": tau_step}

    # Phase 2.3: structured safeguard diagnostics collected during fitting
    # (eta_clip / hessian_ridge / hessian_floor / nan_replacement / step_halving).
    safeguard_events: list[dict[str, object]] = []

    # Phase 3.4: smoother lambda-update diagnostics (design.md Property 9) —
    # old/new lambda, EDF, working-response/weight summary, solver status.
    smooth_update_diagnostics: list[dict[str, object]] = []

    # Outer loop: iterate until convergence
    iteration = 0
    converged = False
    prev_coefficients = {
        k: np.array(v, dtype=np.float64, copy=True) for k, v in coefficients.items()
    }
    deviance_history = [float(g_dev)]
    # Deliberately NOT seeded with the initial deviance: SEP3's first RS step
    # moves the deviance *up* (107.52 at the start, 141.86 after cycle 1) and
    # no cycle ever beats the starting point, so seeding here meant the
    # snapshot never fired and the fit returned inf (measured, D2.92).  The
    # fallback is about what the ITERATION achieved, not where it began.
    best_deviance = None
    best_state = None
    lambda_update_warnings: list[str] = []
    lambda_update_failed_params: set[str] = set()
    rs_step_halving_by_param: dict[str, int] = {
        p: 0 for p in family.estimable_parameters
    }
    rs_last_condition_number_by_param: dict[str, float] = {
        p: float("nan") for p in family.estimable_parameters
    }
    rs_last_gradient_norm_by_param: dict[str, float] = {
        p: float("nan") for p in family.estimable_parameters
    }

    core_rs_t0 = time.perf_counter()
    # D2.50: absolute-only, exactly R's `abs(G.dev.old-G.dev) > c.crit` -- see
    # _has_converged for why the relative branch was removed (it fired on the
    # fabricated first check whenever the starting deviance exceeded 1/rtol).
    # `rtol` is retained in the signature for API compatibility but no longer
    # participates: no caller ever passed it, and R has no relative term.
    while not _has_converged(g_dev_old, g_dev, tol) and iteration < max_iter:
        iteration += 1
        g_dev_old = g_dev
        prev_coefficients = {
            k: np.array(v, dtype=np.float64, copy=True) for k, v in coefficients.items()
        }

        if verbose:
            print(f"\nOuter Iteration {iteration}:")

        # Update each parameter in sequence
        for parameter in family.estimable_parameters:
            if parameter in fixed_parameter_values:
                continue

            # Get current values for other parameters.
            #
            # `family.parameters` deliberately excludes fixed parameters (see
            # FamilyDefinition.estimable_parameters), so before D2.22 the
            # binomial denominator `bd` was invisible to *everything* inside
            # the RS step: score, Hessian and deviance all saw a BI with no
            # `bd`, i.e. a Bernoulli.  The deviance was then
            # ``-2*(y*log(mu) + (1-y)*log(1-mu))`` with y a *count* (7/10 read
            # as 7), which both inflated the value (8566.07 against R's
            # 202.85) and pointed the IRLS step the wrong way -- the fit ran
            # away to mu = 1 - 3e-7 while still reporting ``converged=True``.
            # Fixed parameters are part of the family's likelihood and must be
            # threaded through exactly like estimated ones.
            other_params = {
                p: parameter_values[p]
                for p in family.parameters
                if p != parameter and p in parameter_values
            }
            other_params.update(
                {p: v for p, v in fixed_parameter_values.items() if p != parameter}
            )

            # Perform RS step for this parameter.  max_iter/tol are R's
            # glim.control cc/cyc (D2.36): the inner loop keeps iterating
            # while the absolute global-deviance change exceeds cc, at most
            # cyc times.
            param_smooth_info = smooth_infos.get(parameter)
            result = rs_step(
                y=y,
                X=design_matrices[parameter],
                fitted_values=parameter_values[parameter],
                weights=w,
                family=family,
                parameter=parameter,
                other_parameters=other_params,
                offset=offsets.get(parameter),
                max_iter=i_control.cyc,
                tol=i_control.cc,
                step_size=step_sizes.get(parameter, 1.0),
                auto_step=auto_step,
                verbose=False,
                smooth_info=param_smooth_info,  # 新增
                solver_backend=solver_backend,
                safeguard_events=safeguard_events,
            )

            # 记录 IRLS 工作向量，用于λ更新
            last_working_weights[parameter] = result.working_weights
            last_working_response[parameter] = result.working_response

            rs_step_halving_by_param[parameter] = rs_step_halving_by_param.get(
                parameter, 0
            ) + int(result.step_halving_count)
            rs_last_condition_number_by_param[parameter] = float(
                result.last_condition_number
            )
            rs_last_gradient_norm_by_param[parameter] = float(result.last_gradient_norm)

            # Update parameter values
            parameter_values[parameter] = result.fitted_values
            coefficients[parameter] = result.coefficients
            linear_predictors[parameter] = result.linear_predictor

            # Ensure sigma is not too small to avoid numerical issues
            if parameter == "sigma":
                parameter_values[parameter] = np.maximum(
                    parameter_values[parameter], 1e-6
                )

            if verbose:
                print(
                    f"  {parameter}: converged={result.converged}, "
                    f"iterations={result.iterations}, deviance={result.deviance:.6f}"
                )

        # Compute global deviance
        dev_kwargs = {"y": y, **parameter_values, **fixed_parameter_values}
        g_dev_incr = _eval_deviance_inc(solver_backend, family, dev_kwargs)
        g_dev = np.sum(w * g_dev_incr)
        deviance_history.append(float(g_dev))
        if np.isfinite(g_dev) and (best_deviance is None or g_dev < best_deviance):
            best_deviance = float(g_dev)
            best_state = (
                {
                    k: np.array(v, dtype=np.float64, copy=True)
                    for k, v in parameter_values.items()
                },
                {
                    k: np.array(v, dtype=np.float64, copy=True)
                    for k, v in coefficients.items()
                },
                {
                    k: np.array(v, dtype=np.float64, copy=True)
                    for k, v in linear_predictors.items()
                },
            )

        if verbose:
            print(
                f"  Global Deviance: {g_dev:.6f}, Change: {abs(g_dev_old - g_dev):.6e}"
            )

        # ── 每轮外循环后更新平滑参数 λ（Back-fitting 外层）──
        if iteration >= 1:  # 第一轮先建立合理的系数估计
            from ..smooth_fitting import SmoothDesignInfo, update_smooth_lambdas

            for param_k in family.parameters:
                if param_k in fixed_parameter_values:
                    continue
                smooth_design = smooth_infos.get(param_k)
                if (
                    smooth_design is None
                    or not hasattr(smooth_design, "smooth_fits")
                    or not smooth_design.smooth_fits
                ):
                    continue

                X_k = design_matrices[param_k]
                beta_k = np.asarray(coefficients.get(param_k, np.zeros(X_k.shape[1])))
                # 用 IRLS 工作响应（z）和完整有效权重（prior * iter）作为 λ 更新输入
                w_iter_k = last_working_weights.get(param_k)
                w_k = w * w_iter_k if w_iter_k is not None else w
                z_k = last_working_response.get(param_k, np.zeros(n))

                try:
                    old_lambdas = [
                        float(sf.lambda_) for sf in smooth_design.smooth_fits
                    ]
                    updated_fits = update_smooth_lambdas(
                        X=X_k,
                        y=z_k,  # IRLS 工作响应
                        beta=beta_k,
                        w=w_k,  # IRLS 有效工作权重 (prior * iter)
                        smooth_fits=smooth_design.smooth_fits,
                        method=None,  # 尊重每个平滑项选定的准则 (ML/GCV/REML/GAIC)
                    )
                    # Phase 3.4: record per-term smoother update diagnostics.
                    for idx, (old_sf, new_sf) in enumerate(
                        zip(smooth_design.smooth_fits, updated_fits)
                    ):
                        smooth_update_diagnostics.append(
                            {
                                "parameter": param_k,
                                "iteration": iteration,
                                "smoother": new_sf.smoother,
                                "old_lambda": old_sf.lambda_,
                                "new_lambda": new_sf.lambda_,
                                "edf": new_sf.edf,
                                "lambda_origin": new_sf.lambda_origin,
                                "working_response": _summary_stats(z_k),
                                "weights": _summary_stats(w_k),
                                "solver_status": (
                                    "preserved"
                                    if new_sf.lambda_origin
                                    in {"user_fixed", "df_target"}
                                    else "reestimated"
                                ),
                            }
                        )
                    # 更新 smooth_infos 以便下轮使用新 λ
                    smooth_infos[param_k] = SmoothDesignInfo(
                        X=smooth_design.X,
                        smooth_fits=updated_fits,
                        linear_columns=smooth_design.linear_columns,
                        has_intercept=smooth_design.has_intercept,
                    )
                    if verbose:
                        new_lambdas = [float(sf.lambda_) for sf in updated_fits]
                        print(
                            f"  lambda update ({param_k}): {old_lambdas} -> {new_lambdas}"
                        )
                except Exception as e:
                    msg = (
                        f"Lambda update failed for parameter '{param_k}': {e}. "
                        "Keeping previous lambda value."
                    )
                    lambda_update_failed_params.add(param_k)
                    lambda_update_warnings.append(msg)
                    for sf in smooth_design.smooth_fits:
                        smooth_update_diagnostics.append(
                            {
                                "parameter": param_k,
                                "iteration": iteration,
                                "smoother": sf.smoother,
                                "old_lambda": sf.lambda_,
                                "new_lambda": sf.lambda_,
                                "edf": sf.edf,
                                "lambda_origin": sf.lambda_origin,
                                "working_response": _summary_stats(z_k),
                                "weights": _summary_stats(w_k),
                                "solver_status": "failed",
                            }
                        )
                    if raise_on_lambda_failure:
                        raise ConvergenceWarning(msg) from e
                    warnings.warn(msg, UserWarning, stacklevel=2)

        # Check for increasing deviance
        if g_dev > g_dev_old + 1e-6 and iteration > 1:
            if verbose:
                print("  WARNING: Global deviance increased!")

    # Check convergence (absolute criterion, R's `abs(G.dev.old-G.dev) < c.crit`
    # at gamlss-5.R:708)
    if _has_converged(g_dev_old, g_dev, tol):
        converged = True
    # Classify the outcome so callers can tell "converged" from "diverged"
    # without re-deriving it from the deviance history.  A non-finite deviance
    # is fail-closed: it can never be reported as a converged fit even if the
    # change criterion happened to pass.
    #
    # The deviance criterion is necessary but not sufficient (D2.24): a point
    # whose deviance stopped moving can still be far from stationary.  The
    # eta-scale score that would show this is measured below and published as
    # `eta_gradient_norm`, but it deliberately does **not** gate the flag -- see
    # the note on ETA_GRADIENT_TOL for the measurement that rules that out.
    _eta_grad_norms = eta_gradient_norms(
        family=family,
        y=y,
        fitted_values=parameter_values,
        linear_predictors=linear_predictors,
        design_matrices=design_matrices,
        weights=w,
    )
    _eta_grad_measured = np.asarray(
        [v for v in _eta_grad_norms.values() if np.isfinite(v)], dtype=np.float64
    )
    _eta_grad_max = (
        float(_eta_grad_measured.max()) if _eta_grad_measured.size else float("nan")
    )
    if not np.isfinite(g_dev) and best_state is not None:
        parameter_values, coefficients, linear_predictors = best_state
        dev_kwargs = {"y": y, **parameter_values, **fixed_parameter_values}
        g_dev = float(
            np.sum(w * np.asarray(family.g_dev_inc(**dev_kwargs), dtype=np.float64))
        )
        converged = False
        termination_reason = "reverted_to_best_finite"
    elif not np.isfinite(g_dev):
        converged = False
        termination_reason = "non_finite_deviance"
    elif converged:
        termination_reason = "relative_deviance_converged"
    else:
        termination_reason = "max_iterations_reached"
    timing_split["core_rs"] = float(time.perf_counter() - core_rs_t0)
    if solver_backend.name == "jax":
        sync_t0 = time.perf_counter()
        try:
            for _param in family.estimable_parameters:
                jax.block_until_ready(jnp.asarray(parameter_values[_param]))
        except Exception:
            pass
        timing_split["host_device_sync"] = float(time.perf_counter() - sync_t0)

    if verbose:
        print("=" * 70)
        if converged:
            print(f"Converged in {iteration} iterations")
        else:
            print(f"Did not converge in {max_iter} iterations")
        print(f"Final Global Deviance: {g_dev:.6f}")
        print("=" * 70)

    # Build GAMLSSModel object
    fitted_values_jax = {
        p: jnp.asarray(parameter_values[p], dtype=jnp.float64)
        for p in family.parameters
    }
    coefficients_jax = {
        p: jnp.asarray(
            coefficients.get(p, np.array([parameter_values[p][0]])), dtype=jnp.float64
        )
        for p in family.estimable_parameters
    }
    linear_predictors_jax = {
        p: jnp.asarray(linear_predictors[p], dtype=jnp.float64)
        for p in family.parameters
    }
    design_matrices_jax = {
        p: jnp.asarray(design_matrices.get(p, np.zeros((n, 1))), dtype=jnp.float64)
        for p in family.estimable_parameters
    }

    # Build terms dictionary
    terms = {}
    for parameter in family.parameters:
        if parameter in fixed_parameter_values:
            terms[parameter] = _fixed_parameter_term(response_name, parameter)
        else:
            terms[parameter] = {
                "term_labels": predictor_labels.get(parameter, []),
                "response": response_name,
                "intercept": bool(
                    parse_formula(resolved_formulas[parameter]).has_intercept
                ),
                "formula": resolved_formulas[parameter],
            }

    # Compute residuals for diagnostics
    from ..fitting import (
        _build_rqres_callable,
        _compute_residuals,
    )

    rqres_callable = _build_rqres_callable(family)
    mu_vals = parameter_values["mu"]
    sigma_vals = parameter_values.get("sigma", None)
    if rqres_callable is not None:
        # D2.74: every fitted parameter, not just mu/sigma.  The generic
        # quantile residual evaluates the family's own CDF, which is a
        # function of all of them; passing only mu/sigma made ZIBI's CDF fall
        # back to bd = 1 / nu = 0.1 defaults, so p(y) saturated at 1 for every
        # y > 1 and all 60 residuals came back as qnorm(1-eps) = 8.126.
        residual_values = rqres_callable(
            **{"y": y, **parameter_values, **fixed_parameter_values}
        )
    else:
        residual_values = _compute_residuals(family, y, mu_vals, sigma_vals)

    # Persist actual IRLS working vectors and iterative weights
    working_vectors_jax: dict = {}
    iterative_weights_jax: dict = {}
    offsets_jax: dict = {}
    for parameter in family.parameters:
        wv = last_working_response.get(parameter, linear_predictors[parameter])
        iw = last_working_weights.get(parameter, np.ones(n, dtype=np.float64))
        working_vectors_jax[parameter] = jnp.asarray(wv, dtype=jnp.float64)
        iterative_weights_jax[parameter] = jnp.asarray(iw, dtype=jnp.float64)
        offsets_jax[parameter] = jnp.asarray(
            offsets.get(parameter, np.zeros(n, dtype=np.float64)), dtype=jnp.float64
        )

    # Compute df_fit using joint effective degrees of freedom for smooth terms
    # evaluated at total IRLS effective weights (prior_w * iter_w).
    df_fit_val, smooth_edf = df_fit_with_smooth_edf(
        coefficients=coefficients,
        estimable_parameters=family.estimable_parameters,
        design_matrices=design_matrices,
        weights=w,
        smooth_infos=smooth_infos,
        iterative_weights=last_working_weights,
    )

    _cond_vals = np.asarray(
        list(rs_last_condition_number_by_param.values()), dtype=np.float64
    )
    _grad_vals = np.asarray(
        list(rs_last_gradient_norm_by_param.values()), dtype=np.float64
    )

    _phase1_slots_seed = {
        "gradient_norm": (
            float(np.nanmax(_grad_vals))
            if (_grad_vals.size and np.isfinite(_grad_vals).any())
            else float("nan")
        ),
        "condition_number": (
            float(np.nanmax(_cond_vals))
            if (_cond_vals.size and np.isfinite(_cond_vals).any())
            else float("nan")
        ),
        "step_size_by_param": dict(step_sizes),
        "lambda_update_failed_params": tuple(sorted(lambda_update_failed_params)),
    }
    _warning_events = evaluate_numerical_warnings(_phase1_slots_seed)
    _delta_deviance = float("nan")
    if len(deviance_history) >= 2:
        _delta_deviance = float(deviance_history[-1] - deviance_history[-2])
    _beta_l2_delta = 0.0
    if family.estimable_parameters and iteration > 0:
        _deltas = []
        for _p in family.estimable_parameters:
            _cur = np.asarray(coefficients.get(_p, np.array([])), dtype=np.float64)
            _prv = np.asarray(prev_coefficients.get(_p, np.array([])), dtype=np.float64)
            if _cur.size and _cur.shape == _prv.shape:
                _deltas.append(float(np.linalg.norm(_cur - _prv)))
        if _deltas:
            _beta_l2_delta = float(max(_deltas))
    _smooth_penalty_total = 0.0
    for _p in family.estimable_parameters:
        _sinfo = smooth_infos.get(_p)
        _sfits = getattr(_sinfo, "smooth_fits", None) or []
        if not _sfits:
            continue
        _beta_p = np.asarray(coefficients.get(_p, np.array([])), dtype=np.float64)
        for _sf in _sfits:
            _lam = float(getattr(_sf, "lambda_", 0.0) or 0.0)
            if _lam <= 0.0:
                continue
            _s_col, _e_col = _sf.basis_columns
            _b_sub = _beta_p[_s_col:_e_col]
            _P_mat = np.asarray(_sf.penalty, dtype=np.float64)
            if (
                _P_mat.ndim == 2
                and _P_mat.shape[0] != _b_sub.size
                and _P_mat.shape[1] == _b_sub.size
            ):
                _P_mat = _P_mat.T @ _P_mat
            _smooth_penalty_total += _lam * float(_b_sub @ (_P_mat @ _b_sub))
    p_dev = float(g_dev + _smooth_penalty_total)
    _max_abs_score = _phase1_slots_seed["gradient_norm"]

    model = GAMLSSModel(
        par=family.parameters,
        family=family,
        df_fit=df_fit_val,
        g_dev=g_dev,
        n=n,
        y=jnp.asarray(y, dtype=jnp.float64),
        fitted_values=fitted_values_jax,
        coefficients=coefficients_jax,
        linear_predictors=linear_predictors_jax,
        working_vectors=working_vectors_jax,
        iterative_weights=iterative_weights_jax,
        offsets=offsets_jax,
        formulas=resolved_formulas,
        terms=terms,
        design_matrices=design_matrices_jax,
        weights=jnp.asarray(w, dtype=jnp.float64),
        residuals=jnp.asarray(residual_values, dtype=jnp.float64),
        rqres=rqres_callable,
        iter=iteration,
        converged=converged,
        termination_reason=termination_reason,
        type=family.type,
        parameters=family.parameters,
        call={
            "data": data,
            "formula": resolved_formulas["mu"],
            "parameter_formulas": dict(resolved_formulas),
            "method": "RS",
        },
        control={"n.cyc": max_iter},
        additional_slots={
            "method": "RS",
            # Store smooth-term metadata (knots/degree, etc.) for prediction-time basis reconstruction.
            "smooth_infos": smooth_infos,
            # D2.136: factor coding state for prediction-time rebuild.
            "factor_levels": {
                name: list(spec["levels"]) for name, spec in factor_spec.items()
            },
            "factor_contrasts": {
                name: spec["scheme"] for name, spec in factor_spec.items()
            },
            "smooth_edf": smooth_edf,
            "rs_iterations": iteration,
            "rs_converged": converged,
            "step_sizes": step_sizes,
            "auto_step": auto_step,
            "rs_policy_max_inner": int(i_control.cyc),
            "rs_policy_inner_cc": float(i_control.cc),
            "method_routing": routing_decision,
            "noObs": int(n),
            "G.deviance": g_dev,
            "P.deviance": p_dev,
            "aic": g_dev + 2.0 * df_fit_val,
            "sbc": g_dev + np.log(max(n, 1)) * df_fit_val,
            "df.residual": float(n - df_fit_val),
            "df_residual": float(n - df_fit_val),
            "converged": converged,
            "cycles": int(iteration),
            "deviance_history": tuple(float(v) for v in deviance_history),
            "lambda_update_warnings": tuple(lambda_update_warnings),
            "lambda_update_failed_params": tuple(sorted(lambda_update_failed_params)),
            "rs_step_halving_by_param": dict(rs_step_halving_by_param),
            "rs_last_condition_number_by_param": dict(
                rs_last_condition_number_by_param
            ),
            "rs_last_gradient_norm_by_param": dict(rs_last_gradient_norm_by_param),
            # D2.24: the eta-scale score at the point actually being returned.
            # `rs_last_gradient_norm_by_param` above is natural-scale and taken
            # *before* the step, so it cannot answer "is this fit stationary";
            # these two can.  `None` where the score could not be re-evaluated.
            "eta_gradient_norm_by_param": dict(_eta_grad_norms),
            "eta_gradient_norm": _eta_grad_max,
            "step_size_by_param": dict(step_sizes),
            "condition_number": _phase1_slots_seed["condition_number"],
            "gradient_norm": _phase1_slots_seed["gradient_norm"],
            "phase1_warning_events": tuple(
                (e.code, e.level, e.message) for e in _warning_events
            ),
            "delta_deviance": _delta_deviance,
            "beta_l2_delta": _beta_l2_delta,
            "max_abs_score": _max_abs_score,
            "timing_split": timing_split,
            "warm_start_policy": warm_start.name,
            "warm_start_metadata": dict(warm_start_result.metadata),
            "solver_backend": solver_backend.name,
            "safeguard_events": tuple(safeguard_events),
            "smooth_lambda_diagnostics": tuple(smooth_update_diagnostics),
        },
    )

    return model
