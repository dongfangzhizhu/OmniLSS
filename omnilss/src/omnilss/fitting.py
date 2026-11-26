"""Initial fitting helpers for staged migration of `gamlssML` and `gamlss`.

R source references:
- file: `gamlss/R/gamlssML.R`
- function: `gamlssML`
- file: `gamlss/R/gamlss-5.R`
- function: `gamlss`
- file: `gamlss/R/add.r`
- function: `additive.fit`
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
import re as _re
import warnings
from numbers import Integral
import math
from statistics import NormalDist
from typing import Any

import jax.numpy as jnp
import numpy as np

from .controls import GAMLSSControl, GLIMControl, gamlss_control, glim_control
from .distributions import resolve_family
from .families import FamilyDefinition
from ._fitting_utils import (
    _apply_method_step as _apply_method_step_shared,
    _eval_linear_term as _eval_linear_term_shared,
    _is_intercept_only_formula as _is_intercept_only_formula_shared,
    _normalize_data_mapping as _normalize_data_mapping_shared,
    _normalize_parameter_formula as _normalize_parameter_formula_shared,
    _resolve_parameter_formulas as _resolve_parameter_formulas_shared,
    _validate_fitting_inputs as _validate_fitting_inputs_shared,
    _weighted_least_squares as _weighted_least_squares_shared,
)
from ._fitting_init import (
    _initial_mu_beta as _initial_mu_beta_shared,
    _initial_mu_target as _initial_mu_target_shared,
    _initial_parameter_value as _initial_parameter_value_shared,
    _initial_sigma as _initial_sigma_shared,
    _initial_sigma_fitted as _initial_sigma_fitted_shared,
    _resolve_start_values as _resolve_start_values_shared,
)
from ._fitting_residuals import (
    _build_rqres_callable as _build_rqres_callable_shared,
    _compute_residuals as _compute_residuals_shared,
)
from .formula_parser import parse_formula as parse_full_formula
from .formula_parser import has_smooth_terms
from .model import GAMLSSModel
from .response_domain import validate_response

_STANDARD_NORMAL = NormalDist()


def _has_smooth_terms(formula: str) -> bool:
    """Check if formula contains smooth terms.

    Parameters
    ----------
    formula : str
        Formula string

    Returns
    -------
    has_smooths : bool
        True if formula contains smooth terms like pb(), ps(), cs(), etc.

    Examples
    --------
    >>> _has_smooth_terms("y ~ x1 + x2")
    False
    >>> _has_smooth_terms("y ~ pb(x1) + x2")
    True
    >>> _has_smooth_terms("y ~ x1 + ps(x2, df=5)")
    True
    """
    return has_smooth_terms(formula)


def _parse_formula(formula: str) -> tuple[str, list[str]]:
    """Deprecated shim: use omnilss.formula_parser.parse_formula internally."""
    warnings.warn(
        "fitting._parse_formula is deprecated; formula_parser.parse_formula is used internally.",
        DeprecationWarning,
        stacklevel=2,
    )
    parsed = parse_full_formula(formula)
    predictors = [term.variable for term in parsed.linear_terms]
    return parsed.response, predictors


def _parse_formula_core(formula: str):
    """Internal parser returning ParsedFormula without deprecation warnings."""
    return parse_full_formula(formula)


def _eval_linear_term(term: str, data: Mapping[str, Any], n: int) -> np.ndarray:
    return _eval_linear_term_shared(term, data, n)


_FACTOR_TERM_RE = _re.compile(r"factor\((\w+)\)")

SUPPORTED_CONTRASTS = ("contr.treatment", "contr.sum", "contr.helmert")


def _is_categorical(column, force: bool = False) -> bool:
    """A column is categorical when it is not numeric (or wrapped in factor())."""
    if force:
        return True
    return np.asarray(column).dtype.kind not in "iufc"


def _level_index(values, levels) -> np.ndarray:
    order = {level: index for index, level in enumerate(levels)}
    as_text = np.asarray(values).astype(str)
    try:
        return np.array([order[value] for value in as_text], dtype=np.int64)
    except KeyError as exc:  # pragma: no cover - defensive
        raise ValueError(
            f"value {exc.args[0]!r} is not one of the known levels"
        ) from exc


def _factor_columns(values, scheme: str, prefix: str, levels=None):
    """Dummy columns for one factor, following R's coding conventions.

    For a 3-level factor (levels 1..3) R gives:

    - contr.treatment: (1,0) for level 2, (0,1) for level 3, (0,0) for the
      baseline level 1 (the first level is dropped).
    - contr.sum: level j < k -> unit vector e_j, last level -> all -1.
    - contr.helmert: column j is -1 for levels 1..j, (j+1) for level j+1, 0
      afterwards, which is R's contr.helmert(k) row by row.

    Verified against live R 4.6.0 in
    omnilss/tests/fixtures/r_golden/contrasts_2026-11-01.json.
    """
    # levels may be supplied (prediction reuses the levels seen at fit time);
    # deriving them from the values at hand would silently collapse the
    # contrast to the levels present in one prediction batch.
    if levels is None:
        levels = np.unique(np.asarray(values).astype(str))
    levels = np.asarray(levels).astype(str)
    n_levels = len(levels)
    if n_levels < 2:
        # R: "contrasts can be applied only to factors with 2 or more levels"
        raise ValueError(
            f"factor {prefix!r} has {n_levels} level(s); at least two are "
            "required to build a contrast"
        )
    index = _level_index(values, levels)
    columns = []
    names = []
    if scheme == "contr.treatment":
        for j in range(1, n_levels):
            columns.append((index == j).astype(np.float64))
            names.append(f"{prefix}[{levels[j]}]")
    elif scheme == "contr.sum":
        for j in range(n_levels - 1):
            column = (index == j).astype(np.float64)
            column[index == n_levels - 1] = -1.0
            columns.append(column)
            names.append(f"{prefix}[{levels[j]}]")
    elif scheme == "contr.helmert":
        for j in range(n_levels - 1):
            column = np.zeros(len(index), dtype=np.float64)
            column[index <= j] = -1.0
            column[index == j + 1] = float(j + 1)
            columns.append(column)
            names.append(f"{prefix}[{levels[j + 1]}]")
    else:  # pragma: no cover - validated by _validate_contrasts
        raise ValueError(f"unsupported contrast {scheme!r}")
    return np.column_stack(columns), names


def _resolve_contrast_scheme(contrasts, variable: str) -> str:
    """Pick the coding for one factor: per-variable name, then the default key."""
    if contrasts is None:
        return "contr.treatment"
    if isinstance(contrasts, str):
        return contrasts
    return str(contrasts.get(variable, contrasts.get("default", "contr.treatment")))


def _validate_contrasts(contrasts) -> None:
    if contrasts is None:
        return
    if isinstance(contrasts, str):
        values = [contrasts]
    elif isinstance(contrasts, Mapping):
        values = list(contrasts.values())
    else:
        raise ValueError(
            "contrasts must be a coding name or a mapping of variable -> coding, "
            f"got {type(contrasts).__name__}"
        )
    unsupported = [value for value in values if str(value) not in SUPPORTED_CONTRASTS]
    if unsupported:
        raise ValueError(
            f"unsupported contrast {unsupported[0]!r}; supported: "
            f"{list(SUPPORTED_CONTRASTS)}"
        )


def _build_design_matrix(
    formula: str,
    data: Mapping[str, Any],
    contrasts: Any | None = None,
    factor_spec: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, np.ndarray, list[str]]:
    """Design matrix for one parameter formula, with categorical expansion.

    D2.134: a factor() term, or a non-numeric column named directly in the
    formula, expands into k-1 coded columns instead of raising on a string to
    float conversion.  The coding is chosen per variable by the contrasts
    argument (R's default is contr.treatment).
    """
    parsed = _parse_formula_core(formula)
    response = parsed.response
    predictors = [term.variable for term in parsed.linear_terms]
    n = len(np.asarray(data[response]))
    columns = [np.ones(n, dtype=np.float64)] if parsed.has_intercept else []
    labels = []
    for predictor in predictors:
        factor_match = _FACTOR_TERM_RE.fullmatch(predictor.strip())
        base_name = factor_match.group(1).strip() if factor_match else predictor
        raw = data.get(base_name) if base_name in data else None
        if raw is not None and (factor_match or _is_categorical(raw)):
            if len(np.asarray(raw)) != n:
                raise ValueError(f"Variable '{base_name}' has wrong length")
            scheme = _resolve_contrast_scheme(contrasts, base_name)
            block, block_labels = _factor_columns(raw, scheme, base_name)
            if factor_spec is not None:
                factor_spec[base_name] = {
                    "levels": [
                        item.item() if hasattr(item, "item") else item
                        for item in np.unique(np.asarray(raw).astype(str))
                    ],
                    "scheme": scheme,
                }
            for column_index in range(block.shape[1]):
                columns.append(block[:, column_index])
            labels.extend(block_labels)
            continue
        columns.append(_eval_linear_term(predictor, data, n))
        labels.append(predictor)
    design = np.column_stack(columns)
    return response, design, labels


def _build_design_matrix_with_smooths(
    formula: str,
    data: Mapping[str, Any],
    weights: np.ndarray | None = None,
    contrasts: Any | None = None,
    factor_spec: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, np.ndarray, list[str], Any]:
    """Build design matrix, detecting and handling smooth terms.

    This function checks if the formula contains smooth terms and uses
    the appropriate method to build the design matrix.

    Parameters
    ----------
    formula : str
        Formula string
    data : dict
        Data dictionary
    weights : np.ndarray, optional
        Observation weights

    Returns
    -------
    response : str
        Response variable name
    design : np.ndarray
        Design matrix
    labels : list[str]
        Predictor labels
    smooth_info : SmoothDesignInfo or None
        Smooth term information if present, None otherwise

    Examples
    --------
    >>> response, X, labels, smooth_info = _build_design_matrix_with_smooths(
    ...     "y ~ x1 + pb(x2, df=5)", data
    ... )
    """
    if _has_smooth_terms(formula):
        # Use smooth design builder
        from .smooth_fitting import build_smooth_design

        smooth_info = build_smooth_design(formula, data, weights)
        response = formula.split("~")[0].strip()
        return response, smooth_info.X, [], smooth_info
    else:
        # Use simple design builder
        response, design, labels = _build_design_matrix(
            formula, data, contrasts, factor_spec
        )
        return response, design, labels, None


def _normalize_parameter_formula(response: str, formula: str) -> str:
    return _normalize_parameter_formula_shared(response, formula)


def _resolve_parameter_formulas(
    response: str,
    family: FamilyDefinition,
    mu_formula: str,
    sigma_formula: str,
    parameter_formulas: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Resolve staged per-parameter formulas with early validation.

    R reference:
    - `gamlss/R/gamlss-5.R::gamlss`

    Current staged behavior:
    - Accepts explicit formulas for `mu` and `sigma`.
    - Accepts a staged `parameter_formulas` mapping for future `nu/tau` work.
    - Rejects parameters that are unknown or unsupported by the current family.
    """

    return _resolve_parameter_formulas_shared(
        response,
        family,
        mu_formula,
        sigma_formula,
        parameter_formulas,
    )


def _validate_fitting_inputs(
    formula: str,
    data: Mapping[str, Any],
    weights: Any | None = None,
    *,
    extra_formulas: Mapping[str, str] | None = None,
) -> np.ndarray | None:
    """Validate the shared fitting data contract before algorithm dispatch.

    Thin wrapper around :func:`omnilss._fitting_utils._validate_fitting_inputs`
    so that both fitting entry points expose one consistent contract.
    """

    return _validate_fitting_inputs_shared(
        formula,
        data,
        weights,
        extra_formulas=extra_formulas,
    )


def _prepare_fixed_parameter_array(
    value: Any,
    *,
    name: str,
    n_obs: int,
) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        return np.full(n_obs, float(array), dtype=np.float64)

    flat = np.ravel(array).astype(np.float64, copy=False)
    if flat.size != n_obs:
        raise ValueError(
            f"fixed parameter {name!r} must have length {n_obs} or be scalar; got length {flat.size}"
        )
    return flat


def _resolve_fixed_parameter_values(
    family: FamilyDefinition,
    data: Mapping[str, Any],
    n_obs: int,
    y: np.ndarray,
) -> dict[str, np.ndarray]:
    """Resolve the per-observation values of the family's fixed parameters.

    ``y`` (the response vector) is required because one family's default is
    data-dependent: PARETO1o fixes ``mu`` at ``rep(min(y), length(y))`` (R's
    ``mu.initial``).  The constant defaults (NET's nu/tau) live in
    ``family.fixed_parameter_defaults``; data-supplied fixed parameters
    (BI's/DBI's ``bd``) still win over both.
    """
    resolved: dict[str, np.ndarray] = {}
    defaults = family.fixed_parameter_defaults or {}
    for parameter in family.fixed_parameters or ():
        if parameter not in data:
            # D2.39: families whose fixed parameters are shape *constants*
            # (R marks them `parameters = list(..., nu=FALSE)` in the family
            # object) carry their defaults here -- NET's nu=1.5 / tau=2 come
            # from R's NET()$nu.initial / $tau.initial.  Data-supplied fixed
            # parameters (BI's bd) have no default and still raise.
            if parameter in defaults:
                default = float(defaults[parameter])
                resolved[parameter] = np.full(n_obs, default, dtype=np.float64)
                continue
            # D2.138: beta-binomial style families take their denominator at
            # construction time (ZIBB(bd=7) -> constructor_parameters={"bd": 7}),
            # exactly like R's dZIBB(bd=...).  Raising "requires bd in data"
            # ignored a value the family was already carrying.
            constructor = getattr(family, "constructor_parameters", None) or {}
            if parameter in constructor:
                resolved[parameter] = np.full(
                    n_obs, float(constructor[parameter]), dtype=np.float64
                )
                continue

            # Special case: BI family's bd parameter defaults to 1 (Bernoulli)
            if family.name == "BI" and parameter == "bd":
                resolved[parameter] = np.ones(n_obs, dtype=np.float64)
                continue

            # Special case: PARETO1o fixes mu at R's mu.initial,
            # rep(min(y), length(y)) (PARETO1_mu_fixed.R, live R verified).
            # It is *data-dependent*, which is why it cannot live in the
            # constant fixed_parameter_defaults mapping above.  The minimum
            # observation then sits exactly on the support edge, matching R.
            if family.name == "PARETO1o" and parameter == "mu":
                resolved[parameter] = np.full(n_obs, float(np.min(y)), dtype=np.float64)
                continue

            raise ValueError(
                f"family {family.name!r} requires fixed parameter {parameter!r} in data"
            )
        resolved[parameter] = _prepare_fixed_parameter_array(
            data[parameter],
            name=parameter,
            n_obs=n_obs,
        )
    # D2.237: R's dNET/pNET/qNET stop with "tau must greater or equal than nu"
    # and gamlss() therefore never enters the fit with tau < nu.  The raw kernel
    # clamps tau to nu for AD/jit safety (a Python raise inside the traced
    # density would break jit), so enforce R's domain at the fitting boundary,
    # where the fixed nu/tau actually come from.
    if family.name == "NET" and {"nu", "tau"} <= set(resolved):
        if np.any(np.asarray(resolved["tau"]) < np.asarray(resolved["nu"])):
            from .family_schema import FamilyValidationError

            raise FamilyValidationError("tau must greater or equal than nu")
    return resolved


def _fixed_parameter_formula(parameter: str) -> str:
    return f"<fixed:{parameter}>"


def _fixed_parameter_term(response: str, parameter: str) -> dict[str, Any]:
    return {
        "term_labels": [parameter],
        "response": response,
        "intercept": False,
        "formula": _fixed_parameter_formula(parameter),
        "fixed": True,
    }


def _initial_parameter_value(
    family: FamilyDefinition,
    parameter: str,
    y: np.ndarray,
    mu: np.ndarray,
    w: np.ndarray,
) -> float:
    """Construct staged starting values for non-mu parameters."""
    return _initial_parameter_value_shared(family, parameter, y, mu, w)


def _apply_fixed_overrides(family, data, fixed, start_values, y, w):
    """Turn R's mu.fix / sigma.fix / nu.fix / tau.fix into fitting state.

    R has no separate "fixed" code path: mu.fix = TRUE simply skips the mu
    submodel, so mu stays at mu.start when given and at family$mu.initial
    otherwise, and mu.coefficients comes back NULL (gamlss-5.R:310).  OmniLSS
    already estimates only family.estimable_parameters and hands
    fixed_parameter_values to every algorithm path (that is how NET's nu/tau
    and PARETO1o's mu work), so the honest implementation is to derive a
    family whose fixed set includes the requested parameters and to pass the
    frozen value through data -- the channel _resolve_fixed_parameter_values
    already reads.

    Returns (family, data); the inputs are not mutated.
    """
    from dataclasses import replace

    n_obs = len(y)
    existing = _resolve_fixed_parameter_values(family, data, n_obs, y)
    frozen: dict[str, np.ndarray] = {}

    def _as_vector(value):
        values = np.asarray(value, dtype=np.float64)
        if values.ndim == 0:
            return np.full(n_obs, float(values), dtype=np.float64)
        values = values.ravel()
        if values.shape == (1,):
            return np.full(n_obs, float(values[0]), dtype=np.float64)
        if values.shape != (n_obs,):
            raise ValueError(
                f"fixed value must be a scalar or length {n_obs}, "
                f"got shape {values.shape}"
            )
        return values

    def _initial_mu_values():
        eta = _initial_mu_target(family, y, w, fixed_parameter_values=existing)
        return np.asarray(
            family.link_inverses["mu"](jnp.asarray(eta, dtype=jnp.float64)),
            dtype=np.float64,
        )

    for parameter in family.parameters:
        if parameter not in fixed:
            continue
        if parameter in data:
            raise ValueError(
                f"data already carries a column named {parameter!r}; fixing it "
                f"through that column and through {parameter}_fix at the same "
                "time is ambiguous"
            )
        if parameter in start_values:
            # R uses mu.start as the value the fixed parameter holds.
            frozen[parameter] = _as_vector(start_values[parameter])
        elif parameter == "mu":
            frozen["mu"] = _initial_mu_values()
        elif parameter == "sigma":
            mu_values = frozen.get("mu")
            if mu_values is None:
                mu_values = _initial_mu_values()
            frozen["sigma"] = np.asarray(
                _initial_sigma_fitted(
                    family, y, mu_values, w, fixed_parameter_values=existing
                ),
                dtype=np.float64,
            )
        else:
            mu_values = frozen.get("mu")
            if mu_values is None:
                mu_values = _initial_mu_values()
            frozen[parameter] = np.full(
                n_obs,
                float(_initial_parameter_value(family, parameter, y, mu_values, w)),
                dtype=np.float64,
            )

    fixed_parameters = tuple(
        dict.fromkeys(
            list(family.fixed_parameters or ())
            + [name for name in family.parameters if name in fixed]
        )
    )
    derived = replace(family, fixed_parameters=fixed_parameters)
    new_data = dict(data)
    new_data.update(frozen)
    return derived, new_data


def _resolve_start_values(family, start_values, n_obs):
    """Normalise R's mu.start / sigma.start / nu.start / tau.start.

    Re-exported from omnilss._fitting_init so the algorithm modules keep
    importing their initial-state helpers from one place.
    """
    return _resolve_start_values_shared(family, start_values, n_obs)


def _is_intercept_only_formula(formula: str) -> bool:
    return _is_intercept_only_formula_shared(formula)


def _weighted_least_squares(
    x: np.ndarray,
    z: np.ndarray,
    w: np.ndarray,
    smooth_info: Any = None,
) -> np.ndarray:
    """Weighted least squares with optional penalty for smooth terms.

    Parameters
    ----------
    x : np.ndarray
        Design matrix
    z : np.ndarray
        Working response
    w : np.ndarray
        Weights
    smooth_info : SmoothDesignInfo, optional
        Smooth term information for penalized fitting

    Returns
    -------
    coef : np.ndarray
        Fitted coefficients
    """
    return _weighted_least_squares_shared(x, z, w, smooth_info)


def _require_method_family_capability(
    family_name: str,
    method_name: str,
    *,
    allow_experimental: bool = True,
    formulas: Mapping[str, str] | None = None,
    allow_compat_alias: bool = False,
) -> None:
    """Validate method/family support before starting an expensive fit."""

    from .family_capabilities import FamilyCapabilityError

    if str(method_name).upper() == "CG" and formulas:
        from .family_capabilities import method_route_capability_report

        report = method_route_capability_report(
            family_name,
            method_name,
            strict=not allow_experimental,
            formulas=formulas,
            allow_compat_alias=allow_compat_alias,
        )
        if not report["ok"]:
            from .family_capabilities import FamilyCapabilityError

            raise FamilyCapabilityError(str(report["message"]))
        return
    from .family_capabilities import method_route_capability_report

    # Public fitting remains an exploratory API and therefore preserves its
    # historical opt-in policy for experimental families. Production routes use
    # require_production_family_route(), which is deliberately fail-closed.
    report = method_route_capability_report(
        family_name,
        method_name,
        strict=not allow_experimental,
        allow_compat_alias=allow_compat_alias,
    )
    if report["code"] == "unknown_method":
        return
    if report["ok"]:
        return

    if method_name == "RS_JAX":
        raise FamilyCapabilityError(
            f"Family '{family_name}' is not supported by method='RS_JAX'. "
            "Use method='RS' instead."
        )
    # Surface the capability report's own reason.  The previous generic wording
    # ("feature ... is unavailable") hid the actual rejection cause, so a
    # placeholder family was reported as a missing feature rather than as a
    # placeholder that needs an explicit opt-in.
    detail = report.get("message")
    if detail:
        raise FamilyCapabilityError(str(detail))
    raise FamilyCapabilityError(
        f"Family '{family_name}' cannot use method='{method_name}' "
        f"because capability feature '{report['feature']}' is unavailable "
        "at the requested evidence tier."
    )


def _apply_method_step(
    previous_beta: np.ndarray,
    proposed_beta: np.ndarray,
    method_name: str,
) -> np.ndarray:
    """Apply coefficient damping for the inline IRLS path only.

    Notes
    -----
    - RS: full step (no damping)
    - MIXED: R-compatible ``RS(n1) -> CG(n2)`` via ``mixed_fit`` (P0-3); it is
      dispatched before this inline loop and is NOT a damped RS step.
    - CG: 50% damped fallback for the legacy inline path only.
    """

    return _apply_method_step_shared(previous_beta, proposed_beta, method_name)


def _compute_residuals(
    family: FamilyDefinition,
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray | None,
) -> jnp.ndarray:
    return _compute_residuals_shared(family, y, mu, sigma)


def _normal_quantile(probabilities: np.ndarray) -> np.ndarray:
    eps = np.finfo(np.float64).eps
    probs = np.clip(np.asarray(probabilities, dtype=np.float64), eps, 1.0 - eps)
    flattened = probs.ravel()
    quantiles = np.array(
        [_STANDARD_NORMAL.inv_cdf(float(value)) for value in flattened],
        dtype=np.float64,
    )
    return quantiles.reshape(probs.shape)


def _poisson_cdf_scalar(k: int, mu: float) -> float:
    if k < 0:
        return 0.0
    mu = max(float(mu), np.finfo(np.float64).eps)
    pmf = math.exp(-mu)
    total = pmf
    for index in range(1, k + 1):
        pmf *= mu / index
        total += pmf
    return float(min(max(total, 0.0), 1.0))


def _negative_binomial_cdf_scalar(k: int, mu: float, sigma: float) -> float:
    if k < 0:
        return 0.0
    eps = np.finfo(np.float64).eps
    mu = max(float(mu), eps)
    sigma = max(float(sigma), eps)
    size = 1.0 / sigma
    pmf = math.exp(size * math.log(size / (size + mu)))
    total = pmf
    for index in range(1, k + 1):
        pmf *= ((index - 1 + size) / index) * (mu / (size + mu))
        total += pmf
    return float(min(max(total, 0.0), 1.0))


def _geometric_cdf_scalar(k: int, mu: float) -> float:
    if k < 0:
        return 0.0
    mu = max(float(mu), np.finfo(np.float64).eps)
    ratio = mu / (1.0 + mu)
    return float(min(max(1.0 - ratio ** (k + 1), 0.0), 1.0))


def _zip_cdf_scalar(k: int, mu: float, sigma: float) -> float:
    if k < 0:
        return 0.0
    eps = np.finfo(np.float64).eps
    sigma = min(max(float(sigma), eps), 1.0 - eps)
    poisson_cdf = _poisson_cdf_scalar(k, mu)
    return float(min(max(sigma + (1.0 - sigma) * poisson_cdf, 0.0), 1.0))


def _discrete_midpoint_rqres(
    family: FamilyDefinition,
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray | None = None,
) -> np.ndarray:
    y_arr = np.asarray(y, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    sigma_arr = None if sigma is None else np.asarray(sigma, dtype=np.float64)
    midpoint = np.zeros_like(y_arr, dtype=np.float64)

    for index, value in enumerate(y_arr):
        observed = int(np.floor(value))
        mu_value = float(mu_arr[index])
        sigma_value = None if sigma_arr is None else float(sigma_arr[index])

        if family.name == "PO":
            lower = _poisson_cdf_scalar(observed - 1, mu_value)
            upper = _poisson_cdf_scalar(observed, mu_value)
        elif family.name == "BI":
            prob = min(
                max(mu_value, np.finfo(np.float64).eps), 1.0 - np.finfo(np.float64).eps
            )
            lower = 0.0 if observed <= 0 else 1.0 - prob
            upper = 1.0 - prob if observed <= 0 else 1.0
        elif family.name == "GEOM":
            lower = _geometric_cdf_scalar(observed - 1, mu_value)
            upper = _geometric_cdf_scalar(observed, mu_value)
        elif family.name == "NBI":
            lower = _negative_binomial_cdf_scalar(
                observed - 1, mu_value, float(sigma_value)
            )
            upper = _negative_binomial_cdf_scalar(
                observed, mu_value, float(sigma_value)
            )
        elif family.name == "ZIP":
            lower = _zip_cdf_scalar(observed - 1, mu_value, float(sigma_value))
            upper = _zip_cdf_scalar(observed, mu_value, float(sigma_value))
        else:
            raise NotImplementedError(
                f"rqres is not implemented for family {family.name!r}"
            )

        midpoint[index] = 0.5 * (lower + upper)

    return _normal_quantile(midpoint)


def _build_rqres_callable(family: FamilyDefinition) -> Any | None:
    return _build_rqres_callable_shared(family)


def _initial_mu_beta(
    family: FamilyDefinition,
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    fixed_parameter_values: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Construct a family-aware starting point for the mu predictor."""
    return _initial_mu_beta_shared(family, x, y, w, fixed_parameter_values)


def _initial_mu_target(
    family: FamilyDefinition,
    y: np.ndarray,
    w: np.ndarray,
    fixed_parameter_values: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Per-observation link-scale mu starting vector (R's ``mu.initial``)."""
    return _initial_mu_target_shared(family, y, w, fixed_parameter_values)


def _initial_sigma(
    family: FamilyDefinition,
    y: np.ndarray,
    mu: np.ndarray,
    w: np.ndarray,
    fixed_parameter_values: Mapping[str, np.ndarray] | None = None,
) -> float:
    """Construct a family-aware starting point for the sigma parameter."""
    return _initial_sigma_shared(family, y, mu, w, fixed_parameter_values)


def _initial_sigma_fitted(
    family: FamilyDefinition,
    y: np.ndarray,
    mu: np.ndarray,
    w: np.ndarray,
    fixed_parameter_values: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Per-observation sigma starting vector (R's ``sigma.initial`` state)."""
    return _initial_sigma_fitted_shared(family, y, mu, w, fixed_parameter_values)


def gamlss_ml(
    formula: str,
    family: Any | None = None,
    data: Mapping[str, Any] | None = None,
    weights: Any | None = None,
    sigma_formula: str = "~1",
    parameter_formulas: Mapping[str, str] | None = None,
    control: GAMLSSControl | None = None,
    i_control: GLIMControl | None = None,
) -> GAMLSSModel:
    """Staged Python port of `gamlssML` for currently supported families."""

    if data is None:
        raise ValueError("data is required")
    data = _normalize_data_mapping_shared(data)
    weights = _validate_fitting_inputs(
        formula,
        data,
        weights,
        extra_formulas={
            "sigma": sigma_formula,
            **(parameter_formulas or {}),
        },
    )
    family = resolve_family(family)
    rqres_callable = _build_rqres_callable(family)

    control = gamlss_control() if control is None else control
    i_control = glim_control() if i_control is None else i_control

    response_name = _parse_formula_core(formula).response
    resolved_formulas = _resolve_parameter_formulas(
        response=response_name,
        family=family,
        mu_formula=formula,
        sigma_formula=sigma_formula,
        parameter_formulas=parameter_formulas,
    )

    # Build design matrix with smooth support
    _, mu_x, predictor_labels, mu_smooth_info = _build_design_matrix_with_smooths(
        resolved_formulas["mu"], data, weights=weights
    )

    y = np.asarray(data[response_name], dtype=np.float64)
    fixed_parameter_values = _resolve_fixed_parameter_values(family, data, len(y), y)
    if weights is None:
        w = np.ones_like(y, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)

    # Use penalized WLS if there are smooth terms
    if mu_smooth_info is not None:
        beta_mu = _weighted_least_squares(mu_x, y, w, smooth_info=mu_smooth_info)
    else:
        beta_mu = _initial_mu_beta(
            family,
            mu_x,
            y,
            w,
            fixed_parameter_values=fixed_parameter_values,
        )

    par = tuple(family.parameters)
    mu_linear = mu_x @ beta_mu
    mu = np.asarray(family.link_inverses["mu"](mu_linear), dtype=np.float64)

    fitted_values = {"mu": jnp.asarray(mu, dtype=jnp.float64)}
    coefficients = {"mu": jnp.asarray(beta_mu, dtype=jnp.float64)}
    linear_predictors = {
        "mu": jnp.asarray(
            family.link_functions["mu"](jnp.asarray(mu, dtype=jnp.float64)),
            dtype=jnp.float64,
        )
    }
    formulas = {"mu": resolved_formulas["mu"]}
    terms = {
        "mu": {
            "term_labels": predictor_labels,
            "response": response_name,
            "intercept": bool(_parse_formula_core(resolved_formulas["mu"]).has_intercept),
            "formula": resolved_formulas["mu"],
        }
    }
    design_matrices = {"mu": jnp.asarray(mu_x, dtype=jnp.float64)}
    parameter_values: dict[str, np.ndarray] = {"mu": mu, **fixed_parameter_values}

    # Store smooth information for all parameters
    smooth_infos = {"mu": mu_smooth_info}

    for parameter in family.estimable_parameters:
        if parameter == "mu":
            continue
        parameter_formula = resolved_formulas[parameter]

        # Build design matrix with smooth support
        _, parameter_design, parameter_labels, param_smooth_info = (
            _build_design_matrix_with_smooths(parameter_formula, data, weights=weights)
        )
        smooth_infos[parameter] = param_smooth_info

        initial_value = _initial_parameter_value(family, parameter, y, mu, w)
        if parameter == "sigma":
            initial_value = _initial_sigma(
                family,
                y,
                mu,
                w,
                fixed_parameter_values=fixed_parameter_values,
            )
        eta_init = np.full(
            y.shape[0],
            float(
                np.asarray(
                    family.link_functions[parameter](
                        jnp.asarray([initial_value], dtype=jnp.float64)
                    ),
                    dtype=np.float64,
                )[0]
            ),
            dtype=np.float64,
        )

        # Use penalized WLS if there are smooth terms
        if param_smooth_info is not None:
            beta_parameter = _weighted_least_squares(
                parameter_design, eta_init, w, smooth_info=param_smooth_info
            )
            _, _, _, _ = None, None, None, None  # Dummy for compatibility
        else:
            beta_parameter, _, _, _ = np.linalg.lstsq(
                parameter_design, eta_init, rcond=None
            )

        eta_parameter = parameter_design @ beta_parameter
        parameter_vector = np.asarray(
            family.link_inverses[parameter](
                jnp.asarray(eta_parameter, dtype=jnp.float64)
            ),
            dtype=np.float64,
        )
        parameter_values[parameter] = parameter_vector
        fitted_values[parameter] = jnp.asarray(parameter_vector, dtype=jnp.float64)
        if parameter == "sigma" and _is_intercept_only_formula(parameter_formula):
            # Store the *link-scale* coefficient (consistent with the
            # non-intercept branch below): for an intercept-only model this
            # is link(sigma), e.g. log(sigma), NOT sigma itself.  Storing the
            # parameter scale here broke JOINT/L-BFGS warm starts, which
            # treated coefficients as link-scale and re-applied exp().
            coefficients[parameter] = jnp.asarray(
                [float(eta_init[0])], dtype=jnp.float64
            )
        else:
            coefficients[parameter] = jnp.asarray(beta_parameter, dtype=jnp.float64)
        linear_predictors[parameter] = jnp.asarray(eta_parameter, dtype=jnp.float64)
        formulas[parameter] = parameter_formula
        terms[parameter] = {
            "term_labels": parameter_labels,
            "response": response_name,
            "intercept": bool(_parse_formula_core(parameter_formula).has_intercept),
            "formula": parameter_formula,
        }
        design_matrices[parameter] = jnp.asarray(parameter_design, dtype=jnp.float64)

    for parameter, value in fixed_parameter_values.items():
        fitted_values[parameter] = jnp.asarray(value, dtype=jnp.float64)
        # Fixed parameters don't have link functions - they are used as-is
        linear_predictors[parameter] = jnp.asarray(value, dtype=jnp.float64)
        formulas[parameter] = _fixed_parameter_formula(parameter)
        terms[parameter] = _fixed_parameter_term(response_name, parameter)

    dev_kwargs = {"y": y, **parameter_values, **fixed_parameter_values}
    g_dev = float(np.sum(np.asarray(family.g_dev_inc(**dev_kwargs)) * w))
    deviance_history = (g_dev,)

    # Residuals are a function of the *effective* fitted values: for a family
    # with a fixed mu (PARETO1o) the fitted mu is the fixed value, not the
    # WLS compression of the mu formula that the local ``mu`` still holds.
    mu_for_residuals = fixed_parameter_values.get("mu", mu)
    # D2.74: the residual kernel needs EVERY parameter, not just mu/sigma --
    # the generic quantile residual evaluates the family's own CDF, and a CDF
    # is a function of all of them (ZIBI's bd, NET's nu/tau, ...).  The dict is
    # the same one the deviance uses, so the two cannot disagree about which
    # values were fitted.
    residual_kwargs = {
        **dev_kwargs,
        "mu": mu_for_residuals,
    }
    residual_values = (
        rqres_callable(**residual_kwargs)
        if rqres_callable is not None
        else _compute_residuals(
            family, y, mu_for_residuals, parameter_values.get("sigma")
        )
    )

    # Compute df_fit including smooth terms
    df_fit = 0.0
    smooth_edf = {}

    for parameter in family.estimable_parameters:
        # Add linear parameters
        df_fit += float(np.asarray(coefficients[parameter], dtype=np.float64).size)

        # Adjust for smooth terms
        if (
            smooth_infos.get(parameter) is not None
            and len(smooth_infos[parameter].smooth_fits) > 0
        ):
            from .smooth_fitting import compute_smooth_edf

            # Subtract nominal basis columns
            for smooth in smooth_infos[parameter].smooth_fits:
                start, end = smooth.basis_columns
                df_fit -= float(end - start)
            # Add effective df
            param_edf = compute_smooth_edf(
                design_matrices[parameter], w, smooth_infos[parameter].smooth_fits
            )
            df_fit += param_edf
            smooth_edf[parameter] = param_edf
        else:
            smooth_edf[parameter] = 0.0
    for parameter in family.fixed_parameters or ():
        smooth_edf[parameter] = 0.0

    return GAMLSSModel(
        par=par,
        family=family,
        df_fit=df_fit,
        g_dev=g_dev,
        n=len(y),
        y=jnp.asarray(y, dtype=jnp.float64),
        fitted_values=fitted_values,
        coefficients=coefficients,
        linear_predictors=linear_predictors,
        formulas=formulas,
        terms=terms,
        design_matrices=design_matrices,
        additional_slots={
            "G.deviance": g_dev,
            "P.deviance": g_dev,
            "noObs": int(len(y)),
            "df.residual": float(len(y) - df_fit),
            "aic": float(g_dev + df_fit * 2.0),
            "sbc": float(g_dev + df_fit * np.log(max(len(y), 1))),
            "method": "ML",
            "converged": True,
            "cycles": int(control.iter),
            "deviance_history": deviance_history,
            "smooth_fits": {
                p: smooth_infos[p].smooth_fits if smooth_infos.get(p) else []
                for p in par
            },
            "smooth_edf": smooth_edf,
        },
        call={
            "data": data,
            "formula": resolved_formulas["mu"],
            "parameter_formulas": dict(resolved_formulas),
        },
        control={"n.cyc": control.n_cyc, **asdict(control)},
        iter=control.iter,
        weights=jnp.asarray(w, dtype=jnp.float64),
        residuals=residual_values,
        type=family.type,
        parameters=par,
        rqres=rqres_callable,
    )


def _estimate_formula_width(formula: str) -> int | None:
    """Estimate design width from a simple mu formula string.

    Returns None when formula cannot be safely estimated (fallback to existing routing).
    """
    try:
        rhs = formula.split("~", 1)[1].strip()
    except Exception:
        return None
    if rhs in {"1", ""}:
        return 1
    if any(tok in rhs for tok in ("pb(", "ps(", "cs(", "tps(", "bs(")):
        return None
    terms = [x.strip() for x in rhs.split("+") if x.strip()]
    if not terms:
        return 1
    has_intercept = "0" not in terms and "-1" not in terms
    return len([t for t in terms if t not in {"1", "0", "-1"}]) + (
        1 if has_intercept else 0
    )


def gamlss(
    formula: str | Mapping[str, str],
    sigma_formula: str = "~1",
    family: FamilyDefinition | None = None,
    data: Mapping[str, Any] | None = None,
    weights: Any | None = None,
    parameter_formulas: Mapping[str, str] | None = None,
    method: str = "RS",
    # D2.131: R's mu.start / sigma.start / nu.start / tau.start, parameter
    # scale, scalar (recycled) or length-n.  R's own semantics, not a
    # coefficient-space seed: see _fitting_init._resolve_start_values.
    mu_start: Any | None = None,
    sigma_start: Any | None = None,
    nu_start: Any | None = None,
    tau_start: Any | None = None,
    # D2.131b: R's mu.fix / sigma.fix / nu.fix / tau.fix.  True means the
    # parameter is NOT estimated: it stays at mu.start (or the family's
    # initial value) for every iteration, exactly as gamlss-5.R skips that
    # submodel (if (family$parameter$mu == TRUE & mu.fix == FALSE)).
    mu_fix: bool = False,
    sigma_fix: bool = False,
    nu_fix: bool = False,
    tau_fix: bool = False,
    # D2.132: R's start.from -- a fitted gamlss object whose per-parameter
    # fitted values seed the next fit (gamlss-5.R:965-991).  R clears any
    # explicitly passed *.start when start.from is given, and we do the same.
    start_from: Any | None = None,
    # D2.134: R's contrasts argument -- coding for categorical predictors,
    # e.g. contrasts={"g": "contr.sum"} or contrasts="contr.sum".
    contrasts: Any | None = None,
    control: GAMLSSControl | None = None,
    i_control: GLIMControl | None = None,
    verbose: bool = False,
    strict_capabilities: bool = False,
    allow_compat_alias: bool = False,
    # New optimizer parameters
    optimizer: str = "adam",
    learning_rate: float = 0.01,
    max_iter: int | None = None,
    # D2.133: R users write gamlss(..., n.cyc=20, trace=TRUE) -- n.cyc is the
    # outer RS cycle budget (gamlss.control$n.cyc) and trace the iteration
    # printout.  Both are accepted here as aliases so an R call site ports
    # without editing; conflicting values are an error, not a silent pick.
    n_cyc: int | None = None,
    trace: bool = False,
    history_size: int = 10,
    nu_formula: str | None = None,
    tau_formula: str | None = None,
    **optimizer_kwargs,
) -> GAMLSSModel:
    """Fit a GAMLSS model.

    Parameters
    ----------
    formula : str
        Formula for the mu parameter, e.g. ``"y ~ x1 + x2"``.
    sigma_formula : str, default ``"~1"``
        Formula for the sigma parameter.
    family : FamilyDefinition or str or None
        Distribution family.  Pass a family object (e.g. ``NO()``) or a
        string name (e.g. ``"NO"``).
    data : dict or None
        Data dictionary mapping variable names to arrays.
    weights : array-like or None
        Observation weights.
    parameter_formulas : dict or None
        Formulas for additional parameters (nu, tau).
    method : str, default ``"RS"``
        Fitting algorithm selection.  One of:

        ``"RS"``
            NumPy IRLS (default).  This is the fastest CPU path, supports all
            OmniLSS distribution families, and supports smooth terms such as
            ``pb()``, ``cs()``, and ``ps()``.

        ``"RS_JAX"``
            JAX JIT-compiled IRLS.  This path currently supports the six core
            JAX families (NO, GA, PO, BI, WEI, TF) and does not support smooth
            terms.  It may be faster for large GPU/TPU workloads after
            hardware-specific crossover thresholds are configured.

        ``"auto"``
            Device-aware routing.  CPU always resolves to ``"RS"``.  GPU/TPU
            resolves to ``"RS_JAX"`` only when ``n`` is greater than or equal
            to ``config.GPU_CROSSOVER_N[family]`` or
            ``config.TPU_CROSSOVER_N[family]``; otherwise it resolves to
            ``"RS"``.  Current placeholder thresholds are ``math.inf`` until
            benchmarks establish a crossover for target hardware.

        Manual routing examples::

            # Force JAX for supported families, even on CPU, for testing.
            import omnilss.config as cfg
            cfg.FORCE_JAX = True

            # Force NumPy, even on a GPU host.
            model = gamlss("y ~ x", family="NO", data=data, method="RS")

            # Configure the current session's GPU threshold.
            cfg.set_crossover("gpu", n=50_000, family="NO")
            model = gamlss("y ~ x", family="NO", data=data, method="auto")

        ``"CG"``
            Cole-Green algorithm with full JAX Hessian cross-derivatives.

        ``"MIXED"``
            R-compatible two-stage algorithm: RS warm-up followed by
            eta-scale Cole-Green updates. Configure stages with
            ``mixed_n1`` (default 1) and ``mixed_n2`` (default 20).

        ``"HYBRID"``
            Historical automatic dispatcher selecting one of RS or L-BFGS
            from data size, family and smooth-term constraints.

        ``"joint"``
            Joint optimization with Optax (Adam/SGD/RMSprop/Adagrad).

        ``"lbfgs"``
            L-BFGS quasi-Newton method.

    control : GAMLSSControl or None
        Control parameters for the outer loop (n_cyc, c_crit).
    i_control : GLIMControl or None
        Control parameters for the inner GLIM loop.
    verbose : bool, default False
        Print detailed fitting progress.
    strict_capabilities : bool, default False
        If True, reject experimental family/method routes and allow only
        validated capability features.
    optimizer : str, default ``"adam"``
        Optimizer type for ``method="joint"``.
    learning_rate : float, default 0.01
        Learning rate for gradient-based optimizers.
    max_iter : int or None
        Maximum iterations (overrides ``control.n_cyc`` if provided).
    history_size : int, default 10
        L-BFGS history size (for ``method="lbfgs"``).
    **optimizer_kwargs
        Additional optimizer arguments.

    Returns
    -------
    GAMLSSModel
        Fitted GAMLSS model.

    Notes
    -----
    **Method selection guide**:

    - For most use cases, ``method="RS"`` (default) is the best choice.
    - ``method="RS_JAX"`` is available for GPU workloads but currently
      shows no speedup over NumPy RS on tested hardware (RTX 3060, n ≤ 500k).
      See ``docs/benchmarks/`` for details.
    - ``method="auto"`` is a forward-compatible alias that will automatically
      use JAX when a crossover point is established for your hardware.
      Override thresholds via ``omnilss.config.GPU_CROSSOVER_N``.

    **Customising auto-selection**::

        import omnilss.config as cfg
        cfg.set_crossover("gpu", n=50_000, family="NO")
        cfg.set_crossover("gpu", n=100_000)
        cfg.crossover_summary()

    Examples
    --------
    >>> model = gamlss("y ~ x", family=NO(), data=data)
    >>> model = gamlss("y ~ x", family="GA", data=data, method="RS")
    >>> model = gamlss("y ~ pb(x)", family=NO(), data=data)  # P-spline

    Raises
    ------
    omnilss.response_domain.ResponseDomainError
        If the response leaves the family's support, e.g. a negative value
        with GA.  This mirrors R's ``gamlss()``, which calls
        ``stop("response variable out of range")`` before any IRLS step
        (``gamlss-5.R:960``).  R's ``gamlssML`` performs no such check, and
        neither does :func:`gamlss_ml` here.
    """

    if data is None:
        raise ValueError("data is required")
    data = _normalize_data_mapping_shared(data)

    # Normalize multi-parameter formula dict and first-class nu_formula/tau_formula.
    dict_param_formulas: dict[str, str] = {}
    if isinstance(formula, Mapping):
        lowered = {str(k).strip().lower(): str(v) for k, v in formula.items()}
        if "mu" not in lowered:
            raise ValueError("Mapping formula must include 'mu' entry")
        extra_keys = set(lowered) - {"mu", "sigma", "nu", "tau"}
        if extra_keys:
            raise ValueError(
                f"Unknown parameter keys in formula mapping: {sorted(extra_keys)}"
            )
        if "sigma" in lowered:
            if sigma_formula != "~1" and sigma_formula.strip() != lowered["sigma"].strip():
                raise ValueError(
                    f"Conflicting sigma formulas: formula['sigma']={lowered['sigma']!r} "
                    f"vs sigma_formula={sigma_formula!r}"
                )
            sigma_formula = lowered["sigma"]
        for pname in ("nu", "tau"):
            if pname in lowered:
                dict_param_formulas[pname] = lowered[pname]
        formula = lowered["mu"]

    merged_parameter_formulas: dict[str, str] = dict(dict_param_formulas)
    for pname, pval in (("nu", nu_formula), ("tau", tau_formula)):
        if pval is not None:
            pval_str = str(pval)
            if (
                pname in dict_param_formulas
                and dict_param_formulas[pname].strip() != pval_str.strip()
            ):
                raise ValueError(
                    f"Conflicting {pname} formulas: formula[{pname!r}]="
                    f"{dict_param_formulas[pname]!r} vs {pname}_formula={pval_str!r}"
                )
            merged_parameter_formulas[pname] = pval_str
    if parameter_formulas is not None:
        for pname, pval in parameter_formulas.items():
            merged_parameter_formulas[str(pname).strip().lower()] = str(pval)
    parameter_formulas = merged_parameter_formulas or None

    # Censored (Surv) responses bypass the standard response-column contract
    # and route to the dedicated censored RS path.
    from .gamlss_cens import CensoredFamily, is_surv_formula

    if is_surv_formula(formula):
        _method = str(optimizer_kwargs.pop("algorithm", method)).upper()
        if _method != "RS":
            raise ValueError(
                "Surv(...) responses currently support method='RS' only; "
                f"got method={_method!r}"
            )
        _family = resolve_family(family)
        if not isinstance(_family, CensoredFamily):
            raise ValueError(
                "a Surv(...) response requires a censored family, e.g. "
                "family=cens('NO', 'right')"
            )
        from .algorithms.censored_rs import censored_fit

        _cycles = (
            max_iter
            if max_iter is not None
            else (control.n_cyc if control is not None else 20)
        )
        _crit = control.c_crit if control is not None else 1e-4
        return censored_fit(
            formula=formula,
            family=_family,
            data=data,
            sigma_formula=sigma_formula,
            parameter_formulas=parameter_formulas,
            weights=weights,
            max_iter=_cycles,
            tol=_crit,
            verbose=verbose,
        )

    weights = _validate_fitting_inputs(
        formula,
        data,
        weights,
        extra_formulas={
            "sigma": sigma_formula,
            **(parameter_formulas or {}),
        },
    )
    if n_cyc is not None:
        if (
            isinstance(n_cyc, (bool, np.bool_))
            or not isinstance(n_cyc, Integral)
            or n_cyc < 1
        ):
            raise ValueError("n_cyc must be a positive integer")
        if max_iter is not None and int(max_iter) != int(n_cyc):
            raise ValueError(
                f"n_cyc={n_cyc!r} conflicts with max_iter={max_iter!r}; pass one"
            )
        max_iter = int(n_cyc)
    if not isinstance(trace, (bool, np.bool_)):
        raise ValueError(f"trace should be logical True or False, got {trace!r}")
    if trace:
        # R's trace prints the outer-cycle deviance; verbose is our equivalent.
        verbose = True

    if max_iter is not None:
        if (
            isinstance(max_iter, (bool, np.bool_))
            or not isinstance(max_iter, Integral)
            or max_iter < 1
        ):
            raise ValueError("max_iter must be a positive integer")
        max_iter = int(max_iter)
        if control is not None:
            control = replace(control, n_cyc=max_iter)
    if "algorithm" in optimizer_kwargs:
        # Backward-compatible alias used by examples and benchmark scripts.
        method = optimizer_kwargs.pop("algorithm")
    method_name = str(method).upper()
    requested_method_name = method_name
    family = resolve_family(family)

    # D2.231: a fixed-parameter value passed as a keyword (R users write
    # gamlss(..., bd=10) because R's dZABI/dZIBI take bd) must travel through
    # the same channel as a data column.  It used to fall into
    # **optimizer_kwargs and be dropped, so ZABI/BI silently used the family
    # default bd=1: every y > 1 then had zero density and the fit reported an
    # infinite deviance.  Move it into a copied data dict instead.
    for _fixed_name in getattr(family, "fixed_parameters", ()) or ():
        if _fixed_name in optimizer_kwargs:
            data = dict(data)
            data[_fixed_name] = optimizer_kwargs.pop(_fixed_name)

    # R parity: `gamlss()` aborts before any IRLS step when the response
    # leaves the family's support (gamlss-5.R:960 ->
    # `if (!family$y.valid(y)) stop("response variable out of range")`).
    # Checked here so every method route (RS / CG / MIXED / RS_JAX / joint)
    # rejects the data identically instead of only the NumPy RS path.
    _response_column = _parse_formula_core(formula).response
    validate_response(getattr(family, "name", str(family)), data[_response_column])

    # R: gamlss(mu.start=..., sigma.start=..., nu.start=..., tau.start=...).
    # Only the routes whose state R also hands over (RS / CG / MIXED) accept
    # them; the JAX-traced and joint-optimiser routes have no equivalent
    # hand-off, and a silent ignore would be a lie.
    start_values: dict[str, Any] = {}
    for _name, _value in (
        ("mu", mu_start),
        ("sigma", sigma_start),
        ("nu", nu_start),
        ("tau", tau_start),
    ):
        if _value is not None:
            start_values[_name] = _value
    _validate_contrasts(contrasts)

    if start_from is not None:
        # R: if (!is.gamlss(start.from)) stop("The object in start.from is not
        # a gamlss object").  We accept the same thing we return, nothing else.
        if not hasattr(start_from, "fitted_values") or not hasattr(
            start_from, "family"
        ):
            raise ValueError(
                "start_from must be a fitted model returned by gamlss(); got "
                f"{type(start_from).__name__}"
            )
        # R only takes the parameters the previous model estimated ("mu" %in%
        # start.from$parameters) and drops the explicit *.start values.
        start_values = {
            name: np.asarray(values, dtype=np.float64)
            for name, values in dict(start_from.fitted_values).items()
            if name in family.parameters
        }
        if not start_values:
            raise ValueError(
                f"start_from model has no fitted values for family {family.name!r}"
            )

    fixed_flags = {
        "mu": mu_fix,
        "sigma": sigma_fix,
        "nu": nu_fix,
        "tau": tau_fix,
    }
    for _fixed_name, _flag in fixed_flags.items():
        # R: if (!is.logical(mu.fix)) stop("mu.fix should be logical TRUE or FALSE")
        if not isinstance(_flag, (bool, np.bool_)):
            raise ValueError(
                f"{_fixed_name}_fix should be logical True or False, got {_flag!r}"
            )
    fixed_parameters = [name for name, flag in fixed_flags.items() if flag]
    if fixed_parameters:
        # D2.244: the override is method-independent -- it rewrites the family's
        # fixed set and freezes the value in a data column, which every backend
        # (RS, CG, MIXED, JOINT, LBFGS) already resolves through
        # _resolve_fixed_parameter_values.  Restricting it to RS was a leftover
        # from when only RS read fixed parameters; R applies mu.fix/sigma.fix
        # identically for RS(), CG() and mixed() (live R: all three return
        # deviance 67.1324138595735 on the same sigma.start=0.5 sample).
        _y_fixed = np.asarray(data[_response_column], dtype=np.float64)
        _w_fixed = (
            np.ones(_y_fixed.size, dtype=np.float64)
            if weights is None
            else np.asarray(weights, dtype=np.float64)
        )
        family, data = _apply_fixed_overrides(
            family, data, frozenset(fixed_parameters), start_values, _y_fixed, _w_fixed
        )
        # A fixed parameter is no longer estimated, so its start value *is* the
        # fixed value (R uses mu.start exactly that way).
        start_values = {
            name: value
            for name, value in start_values.items()
            if name not in fixed_parameters
        }
    if start_values:
        if method_name in {"RS_JAX", "JOINT", "HYBRID"} or (
            method_name == "CG"
            and str(optimizer_kwargs.get("cg_backend", "full_hessian")).upper()
            not in {"IRLS", "IRLS_CROSS", "CG_IRLS_CROSS", "ETA", "ETA_CROSS"}
        ):
            raise ValueError(
                "start values (mu/sigma/nu/tau.start) are not supported by "
                f"method={method_name!r}; use method='RS', method='MIXED' or "
                "method='CG' with cg_backend='irls_cross'"
            )

    if method_name in {"CG", "MIXED"} and any(
        has_smooth_terms(value)
        for value in (formula, sigma_formula, *(parameter_formulas or {}).values())
    ):
        raise ValueError(
            f"method={method_name!r} does not support penalized smooth terms in "
            "its CG stage; use method='RS' or method='HYBRID'."
        )
    routing_decision: dict[str, Any] | None = None

    def _routing_confidence(decision: Any, n_obs: int) -> float | None:
        reason = getattr(decision, "reason", "")
        threshold = getattr(decision, "threshold", None)
        if reason in {"force_jax_enabled", "explicit_method_requested"}:
            return 1.0
        if reason in {
            "auto_method_disabled",
            "family_not_jax_supported",
            "cpu_backend_prefers_numpy_rs",
        }:
            return 0.95
        if threshold is None or threshold in (0, math.inf):
            return None
        if not isinstance(n_obs, int) or n_obs < 0:
            return None
        distance = abs(n_obs - int(threshold)) / max(float(threshold), 1.0)
        return max(0.5, min(0.99, 1.0 - min(distance, 1.0) * 0.5))

    # ── Device-aware RS routing ──────────────────────────────────────────────
    # ``method="RS"`` is the public default and now participates in the same
    # device-aware route selection as the forward-compatible ``method="auto"``
    # alias.  CPU and placeholder infinite thresholds still resolve to NumPy RS,
    # while configured GPU/TPU crossovers route supported families to RS_JAX.
    if method_name in {"AUTO", "RS"}:
        from . import config as _cfg

        requested_method = method_name
        try:
            _resp = _parse_formula_core(formula).response
            _n_obs = len(data[_resp])
        except Exception:
            _n_obs = 0
        _backend, _ = _cfg._current_backend()
        if _backend == "gpu":
            _table = _cfg.GPU_CROSSOVER_N
        elif _backend == "tpu":
            _table = _cfg.TPU_CROSSOVER_N
        else:
            _table = None
        _threshold = (
            _cfg._get_crossover(_table, family.name) if _table is not None else math.inf
        )
        _decision = _cfg.auto_select_method_trace(family.name, _n_obs)
        method_name = _decision.method.upper()
        _p_est = _estimate_formula_width(formula)
        if method_name == "RS_JAX" and _p_est is not None and _p_est <= 4:
            method_name = "RS"
            _decision = type(
                "Decision",
                (),
                {
                    "reason": "small_p_prefers_numpy_rs",
                    "backend": _backend,
                    "threshold": _decision.threshold,
                },
            )
        routing_decision = _cfg.build_method_routing_decision(
            requested_method=requested_method,
            selected_method=method_name,
            reason=_decision.reason,
            backend=_decision.backend,
            threshold=_decision.threshold,
            n_obs=int(_n_obs),
            family=family.name,
            confidence=_routing_confidence(_decision, int(_n_obs)),
            accelerator_available=_backend in {"gpu", "tpu"},
        )

        # Freeze v1 routing strategy: for AUTO/RS requests, avoid blind RS_JAX
        # on small design matrices where launch overhead dominates.
        if method_name == "RS_JAX":
            try:
                _, _x_mu, _ = _build_design_matrix(formula, data)
                _p_total = int(_x_mu.shape[1])
            except Exception:
                _p_total = None
            if _p_total is not None and _p_total <= 4:
                method_name = "RS"
                routing_decision = _cfg.build_method_routing_decision(
                    requested_method=requested_method,
                    selected_method=method_name,
                    reason="small_p_prefers_numpy_rs",
                    backend=_decision.backend,
                    threshold=_decision.threshold,
                    n_obs=int(_n_obs),
                    family=family.name,
                    confidence=0.95,
                    accelerator_available=_backend in {"gpu", "tpu"},
                )
                routing_decision = {**routing_decision, "p_total": _p_total}

        _cfg.validate_method_routing_decision(routing_decision)

        # v1 freeze policy: CPU-first for small design matrices (p_total <= 4),
        # even when device crossover suggests RS_JAX.
        if method_name == "RS_JAX":
            try:
                p_total = 0
                resolved_formulas = _resolve_parameter_formulas(
                    response=_resp,
                    family=family,
                    mu_formula=formula,
                    sigma_formula=sigma_formula,
                    parameter_formulas=parameter_formulas,
                )
                for _param in family.estimable_parameters:
                    _, _X_param, _ = _build_design_matrix(
                        resolved_formulas[_param], data
                    )
                    p_total += int(_X_param.shape[1])
                if p_total <= 4:
                    method_name = "RS"
                    routing_decision = _cfg.build_method_routing_decision(
                        requested_method=requested_method,
                        selected_method=method_name,
                        reason="small_p_cpu_first_policy",
                        backend=_decision.backend,
                        threshold=_decision.threshold,
                        n_obs=int(_n_obs),
                        family=family.name,
                        confidence=0.99,
                        accelerator_available=_backend in {"gpu", "tpu"},
                    )
                    _cfg.validate_method_routing_decision(routing_decision)
            except Exception:
                pass
        if verbose:
            print("OmniLSS method routing")
            print(
                f"  Requested: {requested_method} · Device: {_backend.upper()} "
                f"· n={_n_obs} · Family: {family.name}"
            )
            if _backend in {"gpu", "tpu"}:
                _threshold_text = "inf" if _threshold == math.inf else f"{_threshold:g}"
                print(
                    f"  {_backend.upper()} crossover threshold ({family.name}): "
                    f"{_threshold_text} -> selected {method_name}"
                )
            else:
                print(f"  CPU/unknown backend selected {method_name} (NumPy RS)")
            if method_name == "RS" and _backend in {"gpu", "tpu"}:
                print(
                    f'  Tip: run benchmarks and call cfg.set_crossover("{_backend}", n=...) '
                    "to enable automatic JAX acceleration"
                )

    if requested_method_name == "RS_JAX":
        import warnings

        if routing_decision is None:
            from . import config as _cfg

            _backend, _ = _cfg._current_backend()
            routing_decision = _cfg.build_method_routing_decision(
                requested_method="RS_JAX",
                selected_method="RS_JAX",
                reason="explicit_method_requested",
                backend=_backend,
                threshold=None,
                n_obs=None,
                family=family.name,
                confidence=1.0,
                accelerator_available=_backend in {"gpu", "tpu"},
            )
            _cfg.validate_method_routing_decision(routing_decision)

        warnings.warn(
            "method='RS_JAX' is deprecated as a user-facing route; use "
            "method='RS' and configure device-aware crossover thresholds instead.",
            DeprecationWarning,
            stacklevel=2,
        )

    supported_methods = {"RS", "RS_JAX", "CG", "MIXED", "HYBRID", "JOINT", "LBFGS"}
    if method_name not in supported_methods:
        raise ValueError(
            "method must be one of 'RS', 'RS_JAX', 'auto', 'CG', 'MIXED', "
            f"'HYBRID', 'joint', or 'lbfgs', got {method!r}"
        )

    # User-supplied FamilyDefinition objects are valid extension points even
    # when they are intentionally not added to the built-in capability matrix.
    # Apply the production capability gate to known families only; the family
    # object's own numerical contract remains responsible for custom families.
    from .family_capabilities import family_capability_names

    if family.name.upper() in family_capability_names():
        _require_method_family_capability(
            family.name,
            method_name,
            allow_experimental=not strict_capabilities,
            formulas={
                "mu": formula,
                "sigma": sigma_formula,
                **(parameter_formulas or {}),
            },
            allow_compat_alias=allow_compat_alias,
        )

    # Handle new optimizer methods
    if method_name in {"JOINT", "LBFGS"}:
        # Import integration functions
        from .core.gamlss_integration import fit_with_joint_optimizer, fit_with_lbfgs

        # Get initial model using RS/ML
        if verbose:
            print(f"\n{'='*70}")
            print("Step 1: Getting initial estimates with RS/ML")
            print(f"{'='*70}")

        initial_model = gamlss_ml(
            formula=formula,
            sigma_formula=sigma_formula,
            parameter_formulas=parameter_formulas,
            family=family,
            data=data,
            weights=weights,
            control=control,
            i_control=i_control,
        )

        if verbose:
            print(f"Initial deviance: {initial_model.g_dev:.6f}")
            print(f"\n{'='*70}")
            print(f"Step 2: Refining with {method_name} optimizer")
            print(f"{'='*70}")

        # Prepare design matrices
        response_name = _parse_formula_core(formula).response
        resolved_formulas = _resolve_parameter_formulas(
            response=response_name,
            family=family,
            mu_formula=formula,
            sigma_formula=sigma_formula,
            parameter_formulas=parameter_formulas,
        )

        design_matrices = {}
        for param in family.estimable_parameters:
            if param in initial_model.design_matrices:
                design_matrices[param] = np.asarray(
                    initial_model.design_matrices[param], dtype=np.float64
                )

        y = np.asarray(data[response_name], dtype=np.float64)
        n = len(y)
        fixed_parameter_values = _resolve_fixed_parameter_values(family, data, n, y)

        if weights is None:
            w = np.ones(n, dtype=np.float64)
        else:
            w = np.asarray(weights, dtype=np.float64)

        # Determine max_iter
        if max_iter is None:
            max_iter = control.n_cyc if control is not None else 1000

        # Fit with appropriate optimizer
        if method_name == "JOINT":
            return fit_with_joint_optimizer(
                initial_model=initial_model,
                family=family,
                design_matrices=design_matrices,
                y=y,
                weights=w,
                fixed_parameters=fixed_parameter_values,
                optimizer=optimizer,
                learning_rate=learning_rate,
                max_iter=max_iter,
                verbose=verbose,
                **optimizer_kwargs,
            )
        else:  # LBFGS
            return fit_with_lbfgs(
                initial_model=initial_model,
                family=family,
                design_matrices=design_matrices,
                y=y,
                weights=w,
                fixed_parameters=fixed_parameter_values,
                max_iter=max_iter,
                history_size=history_size,
                learning_rate=learning_rate,
                verbose=verbose,
                **optimizer_kwargs,
            )

    # Traditional RS/CG/MIXED methods

    # RS_JAX: fully JAX-traced RS loop (GPU/TPU ready, no smooth terms)
    if method_name == "RS_JAX":
        from .algorithms.jax_rs_integration import gamlss_rs_jax

        if max_iter is not None and control is None:
            control = replace(gamlss_control(), n_cyc=max_iter)

        return gamlss_rs_jax(
            formula=formula,
            family=family,
            data=data,
            sigma_formula=sigma_formula,
            parameter_formulas=parameter_formulas,
            weights=weights,
            control=control,
            i_control=i_control,
            verbose=verbose,
            routing_decision=routing_decision,
            contrasts=contrasts,
        )

    # For RS method, use the dedicated rs_fit function which implements the correct algorithm
    if method_name == "RS":
        from .algorithms.rs_algorithm import rs_fit

        return rs_fit(
            formula=formula,
            family=family,
            data=data,
            sigma_formula=sigma_formula,
            parameter_formulas=parameter_formulas,
            weights=weights,
            max_iter=(
                max_iter
                if max_iter is not None
                else (control.n_cyc if control is not None else 20)
            ),
            tol=control.c_crit if control is not None else 1e-4,
            verbose=verbose,
            routing_decision=routing_decision,
            i_control=i_control,
            start_values=start_values or None,
            contrasts=contrasts,
        )

    if method_name == "CG":
        cg_backend_name = str(
            optimizer_kwargs.pop("cg_backend", "full_hessian")
        ).upper()
        if cg_backend_name in {
            "IRLS",
            "IRLS_CROSS",
            "CG_IRLS_CROSS",
            "ETA",
            "ETA_CROSS",
        }:
            from .algorithms.cg_algorithm_v2 import cg_fit_v2

            return cg_fit_v2(
                formula=formula,
                sigma_formula=sigma_formula,
                parameter_formulas=(
                    dict(parameter_formulas) if parameter_formulas is not None else None
                ),
                family=family,
                data=dict(data),
                weights=weights,
                max_iter=(
                    max_iter
                    if max_iter is not None
                    else (control.n_cyc if control is not None else 20)
                ),
                tol=control.c_crit if control is not None else 1e-4,
                verbose=verbose,
                start_values=start_values or None,
                contrasts=contrasts,
            )
        if cg_backend_name not in {
            "FULL_HESSIAN",
            "CG_FULL_HESSIAN",
            "FULL",
            "HESSIAN",
        }:
            raise ValueError(
                "cg_backend must be one of 'full_hessian' or 'irls_cross' when method='CG', "
                f"got {cg_backend_name!r}"
            )

    # R-compatible MIXED: RS(n1) followed by eta-scale CG(n2), sharing the
    # complete parameter boundary state. Penalized smooths fail closed until
    # the CG stage can preserve their penalty state.
    if method_name == "MIXED":
        from .algorithms.mixed_algorithm import mixed_fit

        mixed_n1 = optimizer_kwargs.pop("mixed_n1", 1)
        mixed_n2 = optimizer_kwargs.pop(
            "mixed_n2",
            (
                max_iter
                if max_iter is not None
                else (control.n_cyc if control is not None else 20)
            ),
        )
        return mixed_fit(
            formula=formula,
            sigma_formula=sigma_formula,
            parameter_formulas=parameter_formulas,
            weights=weights,
            family=family,
            data=dict(data),
            n1=mixed_n1,
            n2=mixed_n2,
            tol=control.c_crit if control is not None else 1e-4,
            verbose=verbose,
            start_values=start_values or None,
            contrasts=contrasts,
        )

    # HYBRID retains the historical automatic single-backend dispatcher.
    if method_name == "HYBRID":
        from .algorithms.mixed_algorithm import hybrid_fit

        hybrid_model = hybrid_fit(
            formula=formula,
            sigma_formula=sigma_formula,
            parameter_formulas=parameter_formulas,
            weights=weights,
            family=family,
            data=data,
            algorithm="auto",
            max_iter=(
                max_iter
                if max_iter is not None
                else (control.n_cyc if control is not None else 20)
            ),
            tol=control.c_crit if control is not None else 1e-4,
            verbose=verbose,
        )
        hybrid_model.additional_slots = {
            **dict(hybrid_model.additional_slots),
            "method": "HYBRID",
        }
        hybrid_model.call = {
            **dict(hybrid_model.call or {}),
            "method": "HYBRID",
        }
        return hybrid_model

    # CG uses the inline implementation below
    rqres_callable = _build_rqres_callable(family)

    control = gamlss_control() if control is None else control
    if max_iter is not None:
        control = replace(control, n_cyc=max_iter)
    i_control = glim_control() if i_control is None else i_control

    # Initialize performance monitoring if verbose
    if verbose:
        from .performance import PerformanceMonitor

        monitor = PerformanceMonitor(
            use_jit=False,
            n_observations=len(data[list(data.keys())[0]]),
            family_name=family.name if hasattr(family, "name") else str(family),
        )
        monitor.start()
        print(f"\n{'='*70}")
        print(f"Fitting {monitor.family_name} model")
        print(f"{'='*70}")
        print(f"Observations: {monitor.n_observations:,}")
        print(f"Method: {method_name}")
        print(f"Max iterations: {control.n_cyc}")
        print(f"Convergence criterion: {control.c_crit}")
    else:
        monitor = None

    response_name = _parse_formula_core(formula).response
    resolved_formulas = _resolve_parameter_formulas(
        response=response_name,
        family=family,
        mu_formula=formula,
        sigma_formula=sigma_formula,
        parameter_formulas=parameter_formulas,
    )

    # Build design matrix with smooth support
    _, mu_x, predictor_labels, mu_smooth_info = _build_design_matrix_with_smooths(
        resolved_formulas["mu"], data, weights=weights
    )

    y = np.asarray(data[response_name], dtype=np.float64)
    n = len(y)
    fixed_parameter_values = _resolve_fixed_parameter_values(family, data, n, y)
    parameter_designs: dict[str, np.ndarray] = {}
    parameter_labels: dict[str, list[str]] = {}
    smooth_infos: dict[str, Any] = {"mu": mu_smooth_info}

    for parameter in family.estimable_parameters:
        if parameter == "mu":
            continue
        # Build design matrix with smooth support
        (
            _,
            parameter_designs[parameter],
            parameter_labels[parameter],
            param_smooth_info,
        ) = _build_design_matrix_with_smooths(
            resolved_formulas[parameter],
            data,
            weights=weights,
        )
        smooth_infos[parameter] = param_smooth_info
    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)

    initial = None
    if method_name != "CG":
        initial = gamlss_ml(
            formula=formula,
            sigma_formula=sigma_formula,
            parameter_formulas=parameter_formulas,
            family=family,
            data=data,
            weights=weights,
            control=control,
            i_control=i_control,
        )
        mu = np.asarray(initial.fitted_values["mu"], dtype=np.float64)
        eta_mu = np.asarray(initial.linear_predictors["mu"], dtype=np.float64)
        beta_mu = np.asarray(initial.coefficients["mu"], dtype=np.float64)
        parameter_values = {
            parameter: np.asarray(initial.fitted_values[parameter], dtype=np.float64)
            for parameter in family.parameters
            if parameter != "mu"
        }
        parameter_eta = {
            parameter: np.asarray(
                initial.linear_predictors[parameter], dtype=np.float64
            )
            for parameter in family.estimable_parameters
            if parameter != "mu"
        }
        parameter_beta = {
            parameter: np.asarray(initial.coefficients[parameter], dtype=np.float64)
            for parameter in family.estimable_parameters
            if parameter != "mu"
        }
        extra_parameter_values = {
            parameter: np.asarray(initial.fitted_values[parameter], dtype=np.float64)
            for parameter in family.parameters
            if parameter not in {"mu", "sigma"}
        }
        g_dev = float(initial.g_dev)
        deviance_history = [g_dev]
    else:
        beta_mu = np.zeros(mu_x.shape[1], dtype=np.float64)
        eta_mu = mu_x @ beta_mu
        mu = np.asarray(family.link_inverses["mu"](eta_mu), dtype=np.float64)
        parameter_values = {}
        parameter_eta = {}
        parameter_beta = {}
        extra_parameter_values = {}
        g_dev = float("nan")
        deviance_history = []
    old_g_dev = g_dev + 1.0 if np.isfinite(g_dev) else float("inf")
    iteration = 0  # Start from 0, not control.iter
    working_vectors_extra: dict[str, np.ndarray] = {}
    iterative_weights_extra: dict[str, np.ndarray] = {}

    # Initialize z_mu and w_mu in case loop doesn't execute
    z_mu = eta_mu.copy()
    w_mu = np.ones_like(eta_mu, dtype=np.float64)

    # Print initial status if verbose
    if verbose:
        print(f"\n{'='*70}")
        print("Starting iterative fitting")
        print(f"{'='*70}")
        if np.isfinite(g_dev):
            print(f"Initial deviance: {g_dev:.4f}")
        else:
            print("Initial deviance: computed inside CG backend")
        print("\nIteration progress:")

    if method_name == "CG":
        from .algorithms.rs_algorithm import rs_fit
        from .fitting_cg import fit_cg

        cg_rs_warm_start_raw = optimizer_kwargs.pop("cg_rs_warm_start_iters", 2)
        if isinstance(cg_rs_warm_start_raw, bool) or not isinstance(
            cg_rs_warm_start_raw, Integral
        ):
            raise ValueError("cg_rs_warm_start_iters must be an integer >= 0")
        cg_rs_warm_start_iters = int(cg_rs_warm_start_raw)
        if cg_rs_warm_start_iters < 0:
            raise ValueError("cg_rs_warm_start_iters must be >= 0")
        cg_start_params = None
        cg_rs_warm_start_param_count = 0
        cg_rs_warm_start_deviance = None
        if cg_rs_warm_start_iters > 0:
            rs_warm = rs_fit(
                formula=formula,
                family=family,
                data=data,
                sigma_formula=sigma_formula,
                parameter_formulas=parameter_formulas,
                weights=weights,
                max_iter=cg_rs_warm_start_iters,
                tol=control.c_crit,
                verbose=False,
                routing_decision=routing_decision,
            )
            cg_rs_warm_start_deviance = float(rs_warm.g_dev)
            cg_start_params = {
                f"beta_{parameter}": jnp.asarray(
                    rs_warm.coefficients[parameter], dtype=jnp.float64
                )
                for parameter in family.estimable_parameters
                if parameter in rs_warm.coefficients
            }
            cg_rs_warm_start_param_count = len(cg_start_params)

        cg_designs: dict[str, Any] = {"X_sigma": None, "X_nu": None, "X_tau": None}
        for parameter in family.estimable_parameters:
            if parameter == "mu":
                continue
            design = parameter_designs.get(parameter)
            if design is not None:
                cg_designs[f"X_{parameter}"] = jnp.asarray(design, dtype=jnp.float64)

        cg_result = fit_cg(
            family=family,
            y=jnp.asarray(y, dtype=jnp.float64),
            # D2.238: fixed parameters (NET nu/tau, EXP sigma) are not
            # estimated, so the CG likelihood has no beta_* for them; pass the
            # resolved values or the density is called with missing arguments.
            fixed_parameter_values=_resolve_fixed_parameter_values(
                family, data, len(y), y
            ),
            X_mu=jnp.asarray(mu_x, dtype=jnp.float64),
            X_sigma=cg_designs["X_sigma"],
            X_nu=cg_designs["X_nu"],
            X_tau=cg_designs["X_tau"],
            weights=jnp.asarray(w, dtype=jnp.float64),
            start_params=cg_start_params,
            max_iter=control.n_cyc,
            tol=control.c_crit,
            verbose=verbose,
            return_fisher=True,
        )

        beta_mu = np.asarray(cg_result.params["beta_mu"], dtype=np.float64)
        eta_mu = mu_x @ beta_mu
        mu = np.asarray(cg_result.fitted_values["mu"], dtype=np.float64)
        z_mu = eta_mu.copy()
        w_mu = np.ones_like(eta_mu, dtype=np.float64)

        for parameter in family.estimable_parameters:
            if parameter == "mu" or f"beta_{parameter}" not in cg_result.params:
                continue
            beta_param = np.asarray(
                cg_result.params[f"beta_{parameter}"], dtype=np.float64
            )
            x_param = parameter_designs.get(parameter)
            if x_param is None:
                continue
            eta_param = x_param @ beta_param
            value_param = np.asarray(
                cg_result.fitted_values[parameter], dtype=np.float64
            )
            parameter_beta[parameter] = beta_param
            parameter_eta[parameter] = eta_param
            parameter_values[parameter] = value_param
            if parameter not in {"mu", "sigma"}:
                extra_parameter_values[parameter] = value_param
            working_vectors_extra[parameter] = eta_param.copy()
            iterative_weights_extra[parameter] = np.ones_like(
                eta_param, dtype=np.float64
            )

        g_dev = float(cg_result.final_deviance)
        old_g_dev = deviance_history[-1] if deviance_history else g_dev
        iteration = int(cg_result.n_iter)
        deviance_history = [float(value) for value in cg_result.deviance_history]
        converged = bool(cg_result.converged)

    while (
        method_name != "CG"
        and abs(old_g_dev - g_dev) > control.c_crit
        and iteration < control.n_cyc
    ):
        if verbose:
            monitor.start_iteration()
        old_g_dev = g_dev

        mu_kwargs: dict[str, Any] = {"y": y, "mu": mu, **extra_parameter_values}
        if "sigma" in parameter_values:
            mu_kwargs["sigma"] = parameter_values["sigma"]
        dldm = np.asarray(family.score_functions["mu"](**mu_kwargs), dtype=np.float64)
        d2ldm2 = np.asarray(
            family.hessian_functions["mu"](**mu_kwargs), dtype=np.float64
        )

        # Enhanced numerical stability for mixed distributions (zero-inflated/altered)
        # These distributions can have zero or near-zero hessians at y=0
        eps = np.finfo(np.float64).eps

        # Replace non-finite values
        dldm = np.where(np.isfinite(dldm), dldm, 0.0)
        d2ldm2 = np.where(np.isfinite(d2ldm2), d2ldm2, -1e-10)

        # Add floor to prevent division by zero in IWLS
        # For mixed distributions, use a more conservative floor
        is_mixed = getattr(family, "type_", None) == "Mixed"
        if is_mixed:
            d2ldm2 = np.where(np.abs(d2ldm2) < 1e-8, -1e-8, d2ldm2)
        else:
            d2ldm2 = np.where(np.abs(d2ldm2) < 1e-10, -1e-10, d2ldm2)

        # Compute link derivative with safety checks
        dr_mu = np.asarray(family.link_derivatives["mu"](eta_mu), dtype=np.float64)
        dr_mu = np.where(np.isfinite(dr_mu), dr_mu, eps)
        dr_mu = np.where(np.abs(dr_mu) < eps, eps, dr_mu)

        # Compute deta/dmu with safety
        deta_dmu = 1.0 / dr_mu
        deta_dmu = np.where(np.isfinite(deta_dmu), deta_dmu, 1.0)

        # Compute weights with enhanced safety for mixed distributions
        deta_dmu_sq = np.square(deta_dmu)
        deta_dmu_sq = np.where(deta_dmu_sq < eps, eps, deta_dmu_sq)

        w_mu = -(d2ldm2 / deta_dmu_sq)
        w_mu = np.where(np.isfinite(w_mu), w_mu, 1e-10)

        # More conservative clipping for mixed distributions
        if is_mixed:
            w_mu = np.clip(w_mu, 1e-8, 1e8)
        else:
            w_mu = np.clip(w_mu, 1e-10, 1e10)
            w_mu = np.clip(w_mu, 1e-10, 1e10)

        # Compute working response with safety
        denominator = deta_dmu * w_mu
        denominator = np.where(np.abs(denominator) < eps, eps, denominator)
        z_mu = eta_mu + dldm / denominator
        z_mu = np.where(np.isfinite(z_mu), z_mu, eta_mu)

        beta_mu_proposed = _weighted_least_squares(
            mu_x, z_mu, w_mu * w, smooth_info=mu_smooth_info
        )
        beta_mu = _apply_method_step(beta_mu, beta_mu_proposed, method_name)
        eta_mu = mu_x @ beta_mu
        mu = np.asarray(family.link_inverses["mu"](eta_mu), dtype=np.float64)

        if "sigma" in family.parameters and "sigma" in parameter_values:
            sigma = parameter_values["sigma"]
            sigma_x = parameter_designs.get("sigma")
            eta_sigma = parameter_eta.get("sigma")
            beta_sigma = parameter_beta.get("sigma")
            if (
                sigma is not None
                and sigma_x is not None
                and eta_sigma is not None
                and beta_sigma is not None
                and family.name == "NBI"
            ):
                eps = np.finfo(np.float64).eps
                mean_component = np.maximum(mu, eps)
                sigma_moment = np.maximum(
                    (np.square(y - mu) - mean_component)
                    / np.maximum(np.square(mean_component), eps),
                    eps,
                )
                sigma_value = np.maximum(np.sum(w * sigma_moment) / np.sum(w), eps)
                beta_sigma_proposed = np.array([np.log(sigma_value)], dtype=np.float64)
                beta_sigma = _apply_method_step(
                    beta_sigma, beta_sigma_proposed, method_name
                )
                eta_sigma = sigma_x @ beta_sigma
                parameter_values["sigma"] = np.asarray(
                    family.link_inverses["sigma"](eta_sigma), dtype=np.float64
                )
                parameter_eta["sigma"] = eta_sigma
                parameter_beta["sigma"] = beta_sigma
                working_vectors_extra["sigma"] = eta_sigma.copy()
                iterative_weights_extra["sigma"] = np.ones_like(
                    eta_sigma, dtype=np.float64
                )
            elif (
                sigma is not None
                and sigma_x is not None
                and eta_sigma is not None
                and beta_sigma is not None
            ):
                sigma_kwargs: dict[str, Any] = {
                    "y": y,
                    "mu": mu,
                    "sigma": sigma,
                    **extra_parameter_values,
                }
                dldsigma = np.asarray(
                    family.score_functions["sigma"](**sigma_kwargs), dtype=np.float64
                )
                d2ldsigma2 = np.asarray(
                    family.hessian_functions["sigma"](**sigma_kwargs), dtype=np.float64
                )
                # For mixed distributions, hessian can be zero at y=0
                d2ldsigma2 = np.where(np.abs(d2ldsigma2) < 1e-10, -1e-10, d2ldsigma2)
                dr_sigma = np.asarray(
                    family.link_derivatives["sigma"](eta_sigma), dtype=np.float64
                )
                dr_sigma = np.where(
                    np.isfinite(dr_sigma), dr_sigma, np.finfo(np.float64).eps
                )
                dr_sigma = np.where(
                    np.abs(dr_sigma) < np.finfo(np.float64).eps,
                    np.finfo(np.float64).eps,
                    dr_sigma,
                )
                deta_dsigma = 1.0 / dr_sigma
                w_sigma = -(d2ldsigma2 / np.square(deta_dsigma))
                w_sigma = np.clip(w_sigma, 1e-10, 1e10)
                z_sigma = eta_sigma + dldsigma / (deta_dsigma * w_sigma)
                z_sigma = np.where(np.isfinite(z_sigma), z_sigma, eta_sigma)
                beta_sigma_proposed = _weighted_least_squares(
                    sigma_x, z_sigma, w_sigma * w, smooth_info=smooth_infos.get("sigma")
                )
                beta_sigma = _apply_method_step(
                    beta_sigma, beta_sigma_proposed, method_name
                )
                eta_sigma = sigma_x @ beta_sigma
                sigma = np.asarray(
                    family.link_inverses["sigma"](eta_sigma), dtype=np.float64
                )
                sigma = np.where(np.isfinite(sigma), sigma, np.finfo(np.float64).eps)
                sigma = np.maximum(sigma, np.finfo(np.float64).eps)
                parameter_values["sigma"] = sigma
                parameter_eta["sigma"] = eta_sigma
                parameter_beta["sigma"] = beta_sigma
                working_vectors_extra["sigma"] = z_sigma
                iterative_weights_extra["sigma"] = w_sigma

        for parameter in family.estimable_parameters:
            if parameter in {"mu", "sigma"}:
                continue
            x_param = parameter_designs.get(parameter)
            eta_param = parameter_eta.get(parameter)
            beta_param = parameter_beta.get(parameter)
            value_param = parameter_values.get(parameter)
            if (
                x_param is None
                or eta_param is None
                or beta_param is None
                or value_param is None
            ):
                continue
            parameter_kwargs: dict[str, Any] = {
                "y": y,
                "mu": mu,
                **extra_parameter_values,
            }
            if "sigma" in parameter_values:
                parameter_kwargs["sigma"] = parameter_values["sigma"]
            parameter_kwargs[parameter] = value_param
            score = np.asarray(
                family.score_functions[parameter](**parameter_kwargs), dtype=np.float64
            )
            hessian = np.asarray(
                family.hessian_functions[parameter](**parameter_kwargs),
                dtype=np.float64,
            )
            # For mixed distributions, hessian can be zero at y=0
            hessian = np.where(np.abs(hessian) < 1e-10, -1e-10, hessian)
            dr_param = np.asarray(
                family.link_derivatives[parameter](eta_param), dtype=np.float64
            )
            dr_param = np.where(
                np.isfinite(dr_param), dr_param, np.finfo(np.float64).eps
            )
            dr_param = np.where(
                np.abs(dr_param) < np.finfo(np.float64).eps,
                np.finfo(np.float64).eps,
                dr_param,
            )
            deta_dparam = 1.0 / dr_param
            w_param = -(hessian / np.square(deta_dparam))
            w_param = np.clip(w_param, 1e-10, 1e10)
            z_param = eta_param + score / (deta_dparam * w_param)
            z_param = np.where(np.isfinite(z_param), z_param, eta_param)
            beta_proposed = _weighted_least_squares(
                x_param, z_param, w_param * w, smooth_info=smooth_infos.get(parameter)
            )
            beta_param = _apply_method_step(beta_param, beta_proposed, method_name)
            eta_param = x_param @ beta_param
            value_param = np.asarray(
                family.link_inverses[parameter](
                    jnp.asarray(eta_param, dtype=jnp.float64)
                ),
                dtype=np.float64,
            )
            parameter_values[parameter] = value_param
            parameter_eta[parameter] = eta_param
            parameter_beta[parameter] = beta_param
            extra_parameter_values[parameter] = value_param
            working_vectors_extra[parameter] = z_param
            iterative_weights_extra[parameter] = w_param

        dev_kwargs: dict[str, Any] = {
            "y": y,
            "mu": mu,
            **extra_parameter_values,
            **fixed_parameter_values,
        }
        if "sigma" in parameter_values:
            dev_kwargs["sigma"] = parameter_values["sigma"]
        g_dev = float(np.sum(np.asarray(family.g_dev_inc(**dev_kwargs)) * w))
        iteration += 1
        deviance_history.append(g_dev)

        # Print iteration progress if verbose
        if verbose:
            monitor.finish_iteration()
            monitor.print_iteration(iteration, g_dev, converged=False)

    if method_name != "CG":
        converged = abs(old_g_dev - g_dev) <= control.c_crit

    # Classify the outcome for the first-class convergence fields.  Fail-closed:
    # a non-finite deviance can never be reported as a converged fit.
    if not np.isfinite(g_dev):
        converged = False
        termination_reason = "non_finite_deviance"
    elif converged:
        termination_reason = "relative_deviance_converged"
    else:
        termination_reason = "max_iterations_reached"

    # Print final status if verbose
    if verbose:
        monitor.finish()
        print(f"\n{'='*70}")
        if converged:
            print(f"✓ Converged after {iteration} iterations")
        else:
            print(f"⚠ Did not converge after {iteration} iterations")
        print(f"Final deviance: {g_dev:.4f}")
        print(f"{'='*70}")
        monitor.print_summary(verbose=True)

    fitted_values = {"mu": jnp.asarray(mu, dtype=jnp.float64)}
    coefficients = {"mu": jnp.asarray(beta_mu, dtype=jnp.float64)}
    linear_predictors = {"mu": jnp.asarray(eta_mu, dtype=jnp.float64)}
    working_vectors = {"mu": jnp.asarray(z_mu, dtype=jnp.float64)}
    iterative_weights = {"mu": jnp.asarray(w_mu, dtype=jnp.float64)}
    offsets = {"mu": jnp.zeros(n, dtype=jnp.float64)}
    formulas = {"mu": resolved_formulas["mu"]}
    term_map = {
        "mu": {
            "term_labels": predictor_labels,
            "response": response_name,
            "intercept": bool(_parse_formula_core(resolved_formulas["mu"]).has_intercept),
            "formula": resolved_formulas["mu"],
        }
    }
    design_matrices = {"mu": jnp.asarray(mu_x, dtype=jnp.float64)}

    if "sigma" in family.parameters and "sigma" in parameter_values:
        sigma = parameter_values["sigma"]
        beta_sigma = parameter_beta["sigma"]
        eta_sigma = parameter_eta["sigma"]
        fitted_values["sigma"] = jnp.asarray(sigma, dtype=jnp.float64)
        coefficients["sigma"] = jnp.asarray(beta_sigma, dtype=jnp.float64)
        linear_predictors["sigma"] = jnp.asarray(eta_sigma, dtype=jnp.float64)
        if "sigma" in working_vectors_extra and "sigma" in iterative_weights_extra:
            working_vectors["sigma"] = jnp.asarray(
                working_vectors_extra["sigma"], dtype=jnp.float64
            )
            iterative_weights["sigma"] = jnp.asarray(
                iterative_weights_extra["sigma"], dtype=jnp.float64
            )
        offsets["sigma"] = jnp.zeros(n, dtype=jnp.float64)
        formulas["sigma"] = resolved_formulas["sigma"]
        term_map["sigma"] = {
            "term_labels": parameter_labels.get("sigma", []),
            "response": response_name,
            "intercept": bool(_parse_formula_core(resolved_formulas["sigma"]).has_intercept),
            "formula": resolved_formulas["sigma"],
        }
        design_matrices["sigma"] = jnp.asarray(
            parameter_designs["sigma"], dtype=jnp.float64
        )

    for parameter in family.estimable_parameters:
        if parameter in {"mu", "sigma"}:
            continue
        fitted_values[parameter] = jnp.asarray(
            parameter_values[parameter], dtype=jnp.float64
        )
        coefficients[parameter] = jnp.asarray(
            parameter_beta[parameter], dtype=jnp.float64
        )
        linear_predictors[parameter] = jnp.asarray(
            parameter_eta[parameter], dtype=jnp.float64
        )
        if parameter in working_vectors_extra and parameter in iterative_weights_extra:
            working_vectors[parameter] = jnp.asarray(
                working_vectors_extra[parameter], dtype=jnp.float64
            )
            iterative_weights[parameter] = jnp.asarray(
                iterative_weights_extra[parameter], dtype=jnp.float64
            )
        offsets[parameter] = jnp.zeros(n, dtype=jnp.float64)
        formulas[parameter] = resolved_formulas[parameter]
        term_labels = parameter_labels.get(parameter, [])
        term_map[parameter] = {
            "term_labels": term_labels,
            "response": response_name,
            "intercept": bool(_parse_formula_core(resolved_formulas[parameter]).has_intercept),
            "formula": resolved_formulas[parameter],
        }
        if parameter in parameter_designs:
            design_matrices[parameter] = jnp.asarray(
                parameter_designs[parameter], dtype=jnp.float64
            )

    for parameter, value in fixed_parameter_values.items():
        fitted_values[parameter] = jnp.asarray(value, dtype=jnp.float64)
        # Fixed parameters don't have link functions - they are used as-is
        linear_predictors[parameter] = jnp.asarray(value, dtype=jnp.float64)
        offsets[parameter] = jnp.zeros(n, dtype=jnp.float64)
        formulas[parameter] = _fixed_parameter_formula(parameter)
        term_map[parameter] = _fixed_parameter_term(response_name, parameter)

    method_slots: dict[str, Any] = {}
    if method_name == "CG":
        method_slots = {
            "cg_converged": bool(converged),
            "cg_rs_warm_start_iters": int(cg_rs_warm_start_iters),
            "cg_rs_warm_start_used": bool(cg_start_params is not None),
            "cg_rs_warm_start_deviance": cg_rs_warm_start_deviance,
            "cg_rs_warm_start_param_count": int(cg_rs_warm_start_param_count),
            "cg_final_minus_warm_start_deviance": (
                None
                if cg_rs_warm_start_deviance is None
                else float(g_dev - cg_rs_warm_start_deviance)
            ),
            "cg_iterations": int(iteration),
            "cg_final_deviance": float(g_dev),
            "cg_backend": getattr(cg_result, "cg_backend", "CG_FULL_HESSIAN"),
            "cg_cross_derivatives": getattr(
                cg_result, "cross_derivatives", "full_hessian"
            ),
            "cg_line_search_steps": tuple(getattr(cg_result, "line_search_steps", ())),
            "cg_condition_number": getattr(cg_result, "condition_number", None),
            "cg_param_slices": getattr(cg_result, "param_slices", None),
        }
    # D2.139: the CG branch keeps mu in its own variable and leaves
    # parameter_values without it (it collects only the non-mu parameters), so
    # the residual kernel was called with no mu and died with KeyError.  Pass
    # mu explicitly, preferring a frozen value when the parameter is fixed --
    # the same rule the ML/RS branch follows above.
    mu_for_residuals = fixed_parameter_values.get("mu", mu)
    residual_values = (
        rqres_callable(
            **{
                "y": y,
                "mu": mu_for_residuals,
                **parameter_values,
                **fixed_parameter_values,
            }
        )
        if rqres_callable is not None
        else _compute_residuals(
            family, y, mu_for_residuals, parameter_values.get("sigma")
        )
    )

    # Compute df_fit including smooth terms
    df_fit = 0.0
    smooth_edf = {}

    for parameter in family.estimable_parameters:
        # Add linear parameters
        df_fit += float(np.asarray(coefficients[parameter], dtype=np.float64).size)

        # Adjust for smooth terms
        if (
            smooth_infos.get(parameter) is not None
            and len(smooth_infos[parameter].smooth_fits) > 0
        ):
            from .smooth_fitting import compute_smooth_edf

            # Subtract nominal basis columns
            for smooth in smooth_infos[parameter].smooth_fits:
                start, end = smooth.basis_columns
                df_fit -= float(end - start)
            # Add effective df
            param_edf = compute_smooth_edf(
                design_matrices[parameter], w, smooth_infos[parameter].smooth_fits
            )
            df_fit += param_edf
            smooth_edf[parameter] = param_edf
        else:
            smooth_edf[parameter] = 0.0
    for parameter in family.fixed_parameters or ():
        smooth_edf[parameter] = 0.0

    return GAMLSSModel(
        par=tuple(family.parameters),
        family=family,
        df_fit=df_fit,
        g_dev=g_dev,
        n=n,
        y=jnp.asarray(y, dtype=jnp.float64),
        fitted_values=fitted_values,
        coefficients=coefficients,
        linear_predictors=linear_predictors,
        working_vectors=working_vectors,
        iterative_weights=iterative_weights,
        offsets=offsets,
        formulas=formulas,
        terms=term_map,
        design_matrices=design_matrices,
        converged=bool(converged),
        termination_reason=termination_reason,
        additional_slots={
            "G.deviance": g_dev,
            "P.deviance": g_dev,
            "noObs": int(n),
            "df.residual": float(n - df_fit),
            "aic": float(g_dev + df_fit * 2.0),
            "sbc": float(g_dev + df_fit * np.log(max(n, 1))),
            "method": method_name,
            "converged": bool(converged),
            "cycles": int(iteration),
            "deviance_history": tuple(float(value) for value in deviance_history),
            "smooth_fits": {
                p: smooth_infos[p].smooth_fits if smooth_infos.get(p) else []
                for p in family.parameters
            },
            "smooth_edf": smooth_edf,
            "method_routing": routing_decision,
            **method_slots,
        },
        call={
            "data": data,
            "formula": resolved_formulas["mu"],
            "parameter_formulas": dict(resolved_formulas),
            "method": method_name,
        },
        control={
            "n.cyc": control.n_cyc,
            **asdict(control),
            **{"glim.cyc": i_control.cyc},
        },
        iter=iteration,
        weights=jnp.asarray(w, dtype=jnp.float64),
        residuals=residual_values,
        type=family.type,
        parameters=tuple(family.parameters),
        rqres=rqres_callable,
    )
