"""scikit-learn compatible wrapper for OmniLSS.

Enables use in sklearn Pipelines, GridSearchCV, and cross_val_score while
preserving the OmniLSS formula/smooth/JAX backend.

Examples
--------
>>> from omnilss import OmniLSSRegressor
>>> from sklearn.pipeline import Pipeline
>>> from sklearn.preprocessing import StandardScaler
>>> import numpy as np

>>> X = np.random.randn(200, 3)
>>> y = X[:, 0] + 0.5 * X[:, 1] + np.random.randn(200)

>>> pipe = Pipeline([
...     ("scaler", StandardScaler()),
...     ("gamlss", OmniLSSRegressor(family="NO")),
... ])
>>> pipe.fit(X, y)
>>> predictions = pipe.predict(X)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

try:
    from sklearn.base import BaseEstimator, RegressorMixin
    from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False

    class BaseEstimator:  # type: ignore[no-redef]
        pass

    class RegressorMixin:  # type: ignore[no-redef]
        pass


def _require_sklearn() -> None:
    if not _SKLEARN_AVAILABLE:
        raise ImportError(
            "scikit-learn is required for OmniLSSRegressor. "
            "Install it with: pip install scikit-learn"
        )


class OmniLSSRegressor(BaseEstimator, RegressorMixin):
    """scikit-learn compatible GAMLSS regressor.

    Wraps :func:`omnilss.gamlss` in a standard scikit-learn estimator interface,
    enabling use in ``Pipeline``, ``GridSearchCV``, ``cross_val_score``, and
    ``sklearn.base.clone``.

    Parameters
    ----------
    family : str or FamilyDefinition, default="NO"
        Distribution family. Accepts string names (e.g., "NO", "GA", "NBI")
        or family instances (e.g., NO(), GA()).
    mu_formula : str, optional
        Explicit formula for ``mu`` (e.g. ``"y ~ pb(x0) + x1"`` or ``"~ pb(x0)"``).
        When None, built automatically from input features and ``mu_smoother``.
    sigma_formula : str, optional
        Formula for the ``sigma`` (scale) parameter, e.g. ``"~ x0 + x1"``.
    nu_formula : str, optional
        Formula for the ``nu`` (shape) parameter.
    tau_formula : str, optional
        Formula for the ``tau`` parameter.
    method : str, default="RS"
        Fitting method passed to :func:`omnilss.gamlss` (e.g., "RS", "CG",
        "MIXED", "auto", "RS_JAX", "joint", "lbfgs").
    algorithm : str, optional
        Deprecated compatibility alias for ``method``. When supplied alongside
        a non-default ``method``, both must agree.
    feature_names : list of str, optional
        Names for the input features. If None, extracted from DataFrame
        columns when available, or generated as ``"x0"``, ``"x1"``, etc.
    response_name : str, default="y"
        Internal name for the response variable.
    mu_smoother : str, optional
        Smoother applied to every feature when ``mu_formula`` is None,
        e.g., ``"pb"`` wraps features as ``pb(x0) + pb(x1)``.
    fit_intercept : bool, default=True
        Whether to include an intercept in the generated ``mu`` formula.
    max_iter : int, optional
        Maximum outer fitting cycles forwarded to :func:`omnilss.gamlss`.
    gamlss_kwargs : dict, optional
        Additional keyword arguments forwarded to :func:`omnilss.gamlss`.
    """

    def __init__(
        self,
        family: str | Any = "NO",
        mu_formula: str | None = None,
        sigma_formula: str | None = None,
        nu_formula: str | None = None,
        tau_formula: str | None = None,
        method: str = "RS",
        algorithm: str | None = None,
        feature_names: list[str] | None = None,
        response_name: str = "y",
        mu_smoother: str | None = None,
        fit_intercept: bool = True,
        max_iter: int | None = None,
        gamlss_kwargs: dict[str, Any] | None = None,
    ) -> None:
        _require_sklearn()
        self.family = family
        self.mu_formula = mu_formula
        self.sigma_formula = sigma_formula
        self.nu_formula = nu_formula
        self.tau_formula = tau_formula
        self.method = method
        self.algorithm = algorithm
        self.feature_names = feature_names
        self.response_name = response_name
        self.mu_smoother = mu_smoother
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.gamlss_kwargs = gamlss_kwargs

    def _resolve_feature_names(self, X_raw: Any, n_features: int) -> list[str]:
        """Extract feature names before array conversion."""
        if self.feature_names is not None:
            if len(self.feature_names) != n_features:
                raise ValueError(
                    f"feature_names has {len(self.feature_names)} elements "
                    f"but X has {n_features} columns."
                )
            return [str(name) for name in self.feature_names]
        if hasattr(X_raw, "columns"):
            cols = [str(col) for col in X_raw.columns]
            if len(cols) == n_features:
                return cols
        return [f"x{i}" for i in range(n_features)]

    def _resolve_method(self) -> str:
        if self.algorithm is not None:
            if (
                str(self.method).upper() != "RS"
                and str(self.algorithm).upper() != str(self.method).upper()
            ):
                raise ValueError(
                    f"Conflicting method={self.method!r} and algorithm={self.algorithm!r}"
                )
            return str(self.algorithm)
        return str(self.method)

    def _build_mu_formula(self, feature_names: list[str]) -> str:
        """Build the mu formula string."""
        response = self.response_name
        if self.mu_formula is not None:
            text = str(self.mu_formula).strip()
            if text.startswith("~"):
                return f"{response} {text}"
            if "~" in text:
                return text
            return f"{response} ~ {text}"

        if not feature_names:
            return f"{response} ~ 1"

        if self.mu_smoother:
            terms = " + ".join(f"{self.mu_smoother}({name})" for name in feature_names)
        else:
            terms = " + ".join(feature_names)

        if not self.fit_intercept:
            terms = f"-1 + {terms}"

        return f"{response} ~ {terms}"

    def _build_data_dict(
        self, X: np.ndarray, y: np.ndarray | None, feature_names: list[str]
    ) -> dict[str, np.ndarray]:
        """Build the data dictionary for gamlss()."""
        data: dict[str, np.ndarray] = {}
        for i, name in enumerate(feature_names):
            data[name] = np.asarray(X[:, i], dtype=np.float64)
        if y is not None:
            data[self.response_name] = np.asarray(y, dtype=np.float64)
        return data

    def fit(
        self, X: Any, y: Any, sample_weight: Any | None = None
    ) -> "OmniLSSRegressor":
        """Fit the GAMLSS model."""
        _require_sklearn()
        from .distributions import resolve_family
        from .fitting import gamlss

        X_raw = X
        X_arr, y_arr = check_X_y(X_raw, y, dtype=np.float64, ensure_2d=True)

        self.n_features_in_ = int(X_arr.shape[1])
        self.feature_names_in_ = self._resolve_feature_names(
            X_raw, self.n_features_in_
        )
        self.family_ = resolve_family(self.family)

        mu_formula = self._build_mu_formula(self.feature_names_in_)
        data = self._build_data_dict(X_arr, y_arr, self.feature_names_in_)

        fit_kwargs: dict[str, Any] = dict(self.gamlss_kwargs or {})
        if self.sigma_formula is not None:
            fit_kwargs["sigma_formula"] = self.sigma_formula
        if self.nu_formula is not None:
            fit_kwargs["nu_formula"] = self.nu_formula
        if self.tau_formula is not None:
            fit_kwargs["tau_formula"] = self.tau_formula
        if self.max_iter is not None:
            fit_kwargs["max_iter"] = self.max_iter
        if sample_weight is not None:
            w_arr = np.asarray(sample_weight, dtype=np.float64).ravel()
            if w_arr.shape != (len(y_arr),):
                raise ValueError(
                    f"sample_weight has length {w_arr.shape[0]}, expected {len(y_arr)}"
                )
            fit_kwargs["weights"] = w_arr

        self.model_ = gamlss(
            formula=mu_formula,
            family=self.family_,
            data=data,
            method=self._resolve_method(),
            **fit_kwargs,
        )
        return self

    def _newdata_from_X(self, X: Any) -> dict[str, np.ndarray]:
        check_is_fitted(self, "model_")
        X_arr = check_array(X, dtype=np.float64, ensure_2d=True)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X_arr.shape[1]} features, expected {self.n_features_in_}"
            )
        return self._build_data_dict(X_arr, None, list(self.feature_names_in_))

    def predict(self, X: Any) -> np.ndarray:
        """Predict the conditional mean (mu parameter) for new data."""
        return self.predict_mean(X)

    def predict_mean(self, X: Any) -> np.ndarray:
        """Predict the conditional mean (mu parameter) for new data."""
        _require_sklearn()
        newdata = self._newdata_from_X(X)
        return np.asarray(self.model_.predict_mean(newdata), dtype=np.float64)

    def predict_params(self, X: Any) -> dict[str, np.ndarray]:
        """Predict all estimable distribution parameters for new data."""
        _require_sklearn()
        newdata = self._newdata_from_X(X)
        params = self.model_.predict_params(newdata)
        return {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}

    def predict_dist(self, X: Any) -> dict[str, Any]:
        """Return predicted distribution metadata and parameter arrays."""
        return {
            "family": getattr(self.family_, "name", str(self.family_)),
            "params": self.predict_params(X),
        }

    def predict_distribution(self, X: Any) -> dict[str, Any]:
        """Alias for :meth:`predict_dist`."""
        return self.predict_dist(X)

    def predict_quantiles(
        self,
        X: Any,
        quantiles: tuple[float, ...] | list[float] = (0.05, 0.25, 0.5, 0.75, 0.95),
    ) -> dict[float, np.ndarray]:
        """Predict conditional quantiles for new data."""
        _require_sklearn()
        newdata = self._newdata_from_X(X)
        results = self.model_.predict_quantiles(newdata, list(quantiles))
        return {k: np.asarray(v, dtype=np.float64) for k, v in results.items()}

    def score(
        self, X: Any, y: Any, sample_weight: Any | None = None
    ) -> float:
        """Return the (weighted) mean log-likelihood on the given data."""
        _require_sklearn()
        check_is_fitted(self, "model_")
        import jax.numpy as jnp

        newdata = self._newdata_from_X(X)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if y_arr.shape[0] != len(next(iter(newdata.values()))) if newdata else False:
            raise ValueError("X and y must have the same number of samples")
        params = self.model_.predict_params(newdata)

        jax_params: dict[str, Any] = {
            k: jnp.asarray(v, dtype=jnp.float64) for k, v in params.items()
        }
        for fixed_name in getattr(self.family_, "fixed_parameters", ()) or ():
            if fixed_name not in jax_params and fixed_name in self.model_.fitted_values:
                fv = np.asarray(self.model_.fitted_values[fixed_name], dtype=np.float64)
                if fv.size > 0:
                    val = float(fv.ravel()[0]) if np.allclose(fv, fv.ravel()[0]) else fv
                    if np.ndim(val) == 0:
                        jax_params[fixed_name] = jnp.full(
                            y_arr.shape[0], val, dtype=jnp.float64
                        )
                    elif len(fv) == y_arr.shape[0]:
                        jax_params[fixed_name] = jnp.asarray(fv, dtype=jnp.float64)

        log_lik = np.asarray(
            self.family_.d(jnp.asarray(y_arr, dtype=jnp.float64), log=True, **jax_params),
            dtype=np.float64,
        )
        if sample_weight is not None:
            w_arr = np.asarray(sample_weight, dtype=np.float64).ravel()
            if w_arr.shape != (len(y_arr),):
                raise ValueError(
                    f"sample_weight has length {w_arr.shape[0]}, expected {len(y_arr)}"
                )
            return float(np.average(log_lik, weights=w_arr))
        return float(np.mean(log_lik))

    def summary(self, type: str = "vcov") -> Any:
        """Return the fitted model's :class:`SummaryResult`."""
        _require_sklearn()
        check_is_fitted(self, "model_")
        return self.model_.summary(type=type)

    def save(self, path: str | Path, *, include_training_data: bool = False) -> None:
        """Persist the fitted model using the safe ZIP+JSON format (no pickle)."""
        _require_sklearn()
        check_is_fitted(self, "model_")
        self.model_.save(path, include_training_data=include_training_data)

    @classmethod
    def load(cls, path: str | Path) -> "OmniLSSRegressor":
        """Load a fitted estimator saved by :meth:`save` (no pickle)."""
        _require_sklearn()
        from .model import GAMLSSModel

        model = GAMLSSModel.load(path)
        slots = dict(getattr(model, "additional_slots", {}) or {})
        schema = slots.get("design_matrix_schema", {}) or {}
        mu_schema = (schema.get("parameters", {}) or {}).get("mu", {}) or {}
        raw_terms = list(mu_schema.get("term_order") or [])
        feature_names: list[str] = []
        seen: set[str] = set()
        for term in raw_terms:
            m = re.match(r"^\w+\(([^,)]+)", str(term).strip())
            var = m.group(1).strip() if m else str(term).strip()
            if var and var not in {"1", "-1", "0"} and var not in seen:
                seen.add(var)
                feature_names.append(var)

        formulas = dict(getattr(model, "formulas", {}) or {})
        reg = cls(
            family=getattr(model.family, "name", str(model.family)),
            mu_formula=formulas.get("mu"),
            sigma_formula=formulas.get("sigma"),
            nu_formula=formulas.get("nu"),
            tau_formula=formulas.get("tau"),
            method=str(slots.get("method", "RS")),
        )
        reg.model_ = model
        reg.family_ = model.family
        reg.feature_names_in_ = feature_names
        reg.n_features_in_ = len(feature_names)
        return reg

    def __repr__(self) -> str:
        family_name = (
            self.family
            if isinstance(self.family, str)
            else getattr(self.family, "name", str(self.family))
        )
        return f"OmniLSSRegressor(family={family_name!r}, method={self.method!r})"


# Backward-compatible alias retained for existing callers/tests.
GAMLSSRegressor = OmniLSSRegressor

__all__ = ["GAMLSSRegressor", "OmniLSSRegressor"]
