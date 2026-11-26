"""Residual and randomized quantile residual helpers extracted from fitting.py."""

from __future__ import annotations

from typing import Any

import math
import warnings

import jax.numpy as jnp
import numpy as np
from scipy.special import ndtri
from scipy.stats import binom as _scipy_binom

from .families import FamilyDefinition


def _normal_quantile(probabilities: np.ndarray) -> np.ndarray:
    eps = np.finfo(np.float64).eps
    probs = np.asarray(probabilities, dtype=np.float64)
    finite_mask = np.isfinite(probs)
    quantiles = np.full(probs.shape, np.nan, dtype=np.float64)
    if np.any(finite_mask):
        clipped = np.clip(probs[finite_mask], eps, 1.0 - eps)
        quantiles[finite_mask] = ndtri(clipped)
    return quantiles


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
    *,
    bd: np.ndarray | float | None = None,
    randomized: bool = False,
    seed: int | None = None,
) -> np.ndarray:
    y_arr = np.asarray(y, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    sigma_arr = None if sigma is None else np.asarray(sigma, dtype=np.float64)
    bd_arr = None if bd is None else np.asarray(bd, dtype=np.float64)
    lowers = np.zeros_like(y_arr, dtype=np.float64)
    uppers = np.zeros_like(y_arr, dtype=np.float64)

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
            bd_val = (
                1.0
                if bd_arr is None
                else max(float(bd_arr[index] if bd_arr.ndim > 0 else bd_arr), 1.0)
            )
            bd_int = max(int(round(bd_val)), 1)
            if bd_int <= 1:
                lower = 0.0 if observed <= 0 else 1.0 - prob
                upper = 1.0 - prob if observed <= 0 else 1.0
            else:
                lower = (
                    0.0
                    if observed <= 0
                    else float(_scipy_binom.cdf(observed - 1, bd_int, prob))
                )
                upper = float(_scipy_binom.cdf(observed, bd_int, prob))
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

        lowers[index] = min(max(lower, 0.0), 1.0)
        uppers[index] = max(lowers[index], min(max(upper, 0.0), 1.0))

    if randomized:
        probs = np.random.default_rng(seed).uniform(lowers, uppers)
    else:
        probs = 0.5 * (lowers + uppers)

    return _normal_quantile(probs)


#: Atom points for Mixed continuous-discrete distributions (R gamlss convention).
_MIXED_ATOMS: dict[str, tuple[float, ...]] = {
    "BEINF": (0.0, 1.0),
    "BEINF0": (0.0,),
    "BEZI": (0.0,),
    "BEINF1": (1.0,),
    "BEOI": (1.0,),
    "ZAGA": (0.0,),
    "ZAIG": (0.0,),
    "ZALN": (0.0,),
}


#: Families with a hand-written residual kernel.  They predate the generic
#: path below and their values are pinned by tests, so they keep their own
#: implementation; the generic path must reproduce them (see
#: omnilss/tests/test_generic_rqres.py).
_HAND_CODED_RQRES = frozenset({"PO", "BI", "GEOM", "NBI", "ZIP"})


def _cdf_is_placeholder(family: FamilyDefinition) -> bool:
    """True when the family answers its CDF with the build_ad_family stub."""
    cdf = getattr(family, "p", None)
    if cdf is None:
        return True
    return "placeholder" in getattr(cdf, "__name__", "")


def _cdf_call_args(family: FamilyDefinition, values: dict) -> list:
    """Positional CDF arguments, in the family's own parameters order.

    Same shape as the parity scanner's call assembly: the tuple order is what
    the family declares, and fixed parameters kept *out* of the tuple (BI's /
    DBI's / the zero-variant families' bd) are appended where their signatures
    put them.
    """
    declared = tuple(getattr(family, "parameters", ()) or ())
    args = [
        np.asarray(values[name], dtype=np.float64)
        for name in declared
        if name in values
    ]
    args += [
        np.asarray(value, dtype=np.float64)
        for name, value in values.items()
        if name not in declared
    ]
    return args


def _cdf_values(
    family: FamilyDefinition, q: Any, args: list, params: dict
) -> np.ndarray:
    """Evaluate the family CDF, by keyword for truncated families.

    A truncated family's CDF is R's trun.p closure, whose signature is
    fun(q, lower_tail = TRUE, log_p = FALSE, **params): passing the distribution
    parameters positionally binds them to lower_tail / log_p and the parameter
    lookup then fails ("missing family parameter 'mu'"), which is what made every
    truncated fit report NaN residuals.
    """

    if hasattr(family, "truncation_type"):
        ordered = {name: params[name] for name in family.parameters if name in params}
        if len(ordered) == len(family.parameters):
            return np.asarray(family.p(q, **ordered), dtype=np.float64)
    return np.asarray(family.p(q, *args), dtype=np.float64)


def _generic_rqres(
    family: FamilyDefinition,
    values: dict,
    *,
    randomized: bool = False,
    seed: int | None = None,
) -> np.ndarray:
    """Quantile residuals from the family's CDF across Continuous, Mixed, and Discrete families."""
    y = np.asarray(values["y"], dtype=np.float64)
    use_random = bool(values.get("randomized", randomized))
    rng_seed = values.get("seed", seed)
    params = {
        k: v
        for k, v in values.items()
        if k not in {"y", "randomized", "seed"} and v is not None
    }
    args = _cdf_call_args(family, params)
    kind = getattr(family, "type", "Continuous")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "Continuous":
            probabilities = _cdf_values(family, y, args, params)
        elif kind == "Mixed":
            upper = _cdf_values(family, y, args, params)
            lower = upper.copy()
            atoms = _MIXED_ATOMS.get(family.name, (0.0,))
            for atom in atoms:
                mask = np.isclose(y, atom, atol=1e-12, rtol=0.0)
                if not np.any(mask):
                    continue
                if atom == 0.0:
                    lower[mask] = 0.0
                else:
                    q_left = np.full_like(y, atom - 1e-12)
                    lower[mask] = _cdf_values(family, q_left, args, params)[mask]
            lower = np.minimum(lower, upper)
            if use_random:
                probabilities = np.random.default_rng(rng_seed).uniform(lower, upper)
            else:
                probabilities = 0.5 * (lower + upper)
        else:
            upper = _cdf_values(family, y, args, params)
            lower = _cdf_values(family, y - 1.0, args, params)
            lower = np.where(np.isnan(lower) & (y <= 0.0), 0.0, lower)
            lower = np.minimum(lower, upper)
            if use_random:
                probabilities = np.random.default_rng(rng_seed).uniform(lower, upper)
            else:
                probabilities = 0.5 * (lower + upper)
    return _normal_quantile(probabilities)


def _build_rqres_callable(family: FamilyDefinition) -> Any | None:
    """Return the residual kernel for family, or None when it has no CDF."""
    if family.name in _HAND_CODED_RQRES:

        def rqres(
            *,
            randomized: bool = False,
            seed: int | None = None,
            **kwargs: Any,
        ) -> jnp.ndarray:
            y = np.asarray(kwargs["y"], dtype=np.float64)
            mu = np.asarray(kwargs["mu"], dtype=np.float64)
            sigma_value = kwargs.get("sigma")
            sigma = (
                None
                if sigma_value is None
                else np.asarray(sigma_value, dtype=np.float64)
            )
            values = _discrete_midpoint_rqres(
                family,
                y=y,
                mu=mu,
                sigma=sigma,
                bd=kwargs.get("bd"),
                randomized=randomized,
                seed=seed,
            )
            return jnp.asarray(values, dtype=jnp.float64)

        return rqres

    if _cdf_is_placeholder(family):
        return None

    def generic_rqres(
        *,
        randomized: bool = False,
        seed: int | None = None,
        **kwargs: Any,
    ) -> jnp.ndarray:
        try:
            values = _generic_rqres(
                family, kwargs, randomized=randomized, seed=seed
            )
        except Exception as exc:  # pragma: no cover - defensive
            warnings.warn(
                f"rqres failed for family {family.name!r}: "
                f"{type(exc).__name__}: {exc}. Residuals are NaN.",
                RuntimeWarning,
                stacklevel=3,
            )
            values = np.full(len(np.asarray(kwargs.get("y", [0.0]))), np.nan)
        return jnp.asarray(values, dtype=jnp.float64)

    return generic_rqres


def _compute_residuals(
    family: FamilyDefinition,
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray | None,
) -> jnp.ndarray:
    if family.name == "LOGNO" and sigma is not None:
        log_y = np.log(np.maximum(y, np.finfo(np.float64).eps))
        return jnp.asarray((log_y - mu) / sigma, dtype=jnp.float64)
    if family.name == "GA" and sigma is not None and family.p is not None:
        probabilities = np.asarray(family.p(y, mu, sigma), dtype=np.float64)
        return jnp.asarray(_normal_quantile(probabilities), dtype=jnp.float64)
    if sigma is not None:
        return jnp.asarray((y - mu) / sigma, dtype=jnp.float64)
    return jnp.asarray((y - mu) / np.sqrt(np.maximum(mu, 1e-12)), dtype=jnp.float64)


__all__ = [
    "_build_rqres_callable",
    "_compute_residuals",
    "_discrete_midpoint_rqres",
    "_geometric_cdf_scalar",
    "_negative_binomial_cdf_scalar",
    "_normal_quantile",
    "_poisson_cdf_scalar",
    "_zip_cdf_scalar",
]
