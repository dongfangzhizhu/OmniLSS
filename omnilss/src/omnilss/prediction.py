"""预测功能模块

为 GAMLSSModel 提供预测功能，包括：
- 参数预测 (predict_params)
- 分位数预测 (predict_quantiles)
- Centile curves (centiles)

这是 GAMLSS 的核心价值：预测完整分布，而不仅仅是均值。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import re

import jax.numpy as jnp
import numpy as np
import pandas as pd


class PredictionSchemaError(ValueError):
    """Structured failure when prediction data cannot reproduce saved schema."""

    def __init__(
        self,
        message: str,
        *,
        parameter: str | None = None,
        term: str | None = None,
        reason: str | None = None,
        code: str = "prediction_schema_error",
        expected_schema: dict[str, object] | None = None,
        actual_schema: dict[str, object] | None = None,
        state_version: str | None = None,
    ) -> None:
        self.parameter = parameter
        self.term = term
        self.reason = reason or message
        self.code = code
        # Phase 3.6 (design.md Property 11): identify both expected and actual
        # schema plus the saved Smooth Model State version.
        self.expected_schema = expected_schema
        self.actual_schema = actual_schema
        self.state_version = state_version
        super().__init__(message)

    def to_dict(self) -> dict[str, object]:
        """Return a stable client-facing error envelope."""

        return {
            "code": self.code,
            "parameter": self.parameter,
            "term": self.term,
            "reason": self.reason,
            "message": str(self),
            "expected_schema": self.expected_schema,
            "actual_schema": self.actual_schema,
            "state_version": self.state_version,
        }


def _normalize_newdata(newdata: Any) -> dict[str, Any]:
    """Normalize prediction newdata (Mapping or DataFrame-like) to a plain dict."""
    if newdata is None:
        return {}
    if hasattr(newdata, "columns") and hasattr(newdata, "__getitem__"):
        return {str(col): np.asarray(newdata[col]) for col in newdata.columns}
    if isinstance(newdata, dict):
        return newdata
    if hasattr(newdata, "items"):
        return {str(k): v for k, v in newdata.items()}
    raise TypeError(
        f"newdata must be a mapping or DataFrame-like object, got {type(newdata).__name__}"
    )


def build_prediction_design_matrix(
    model: Any, param: str, newdata: Dict[str, Any]
) -> np.ndarray:
    """Build a schema-checked prediction design matrix.

    This public wrapper is used by both the default model prediction APIs and
    R-aligned legacy entry points so callers receive the same structured schema
    failures regardless of which prediction surface they use.
    """

    return _build_design_matrix_for_prediction(
        model, param, _normalize_newdata(newdata)
    )


def _schema_variables(design_schema: dict[str, object]) -> list[str]:
    """Extract the variable names expected by a saved design schema (Phase 3.6)."""
    terms = design_schema.get("term_order") or []
    variables: set[str] = set()
    for term in terms:
        smooth_match = re.match(r"^(\w+)\((.+)\)$", str(term))
        if smooth_match:
            variables.add(smooth_match.group(2).split(",")[0].strip())
        else:
            candidate = str(term).strip()
            if candidate not in {"1", "-1", "0"}:
                variables.add(candidate)
    return sorted(variables)


def _prediction_schema_error(
    message: str,
    *,
    parameter: str | None = None,
    term: str | None = None,
    reason: str | None = None,
    code: str = "prediction_schema_error",
    expected_schema: dict[str, object] | None = None,
    actual_schema: dict[str, object] | None = None,
    state_version: str | None = None,
) -> PredictionSchemaError:
    return PredictionSchemaError(
        message,
        parameter=parameter,
        term=term,
        reason=reason,
        code=code,
        expected_schema=expected_schema,
        actual_schema=actual_schema,
        state_version=state_version,
    )


def _jsonish_smooth_entry(smooth: Any) -> dict[str, Any]:
    """Normalize fitted or serialized smooth metadata to a dict."""

    if isinstance(smooth, dict):
        return dict(smooth)
    knots = getattr(smooth, "knots", None)
    cs_state = getattr(smooth, "cs_state", None)
    re_levels = getattr(smooth, "re_levels", None)
    return {
        "term_index": getattr(smooth, "term_index", None),
        "variable": getattr(smooth, "variable", getattr(smooth, "var", None)),
        "smoother": getattr(smooth, "smoother", None),
        "basis_smoother": getattr(smooth, "basis_smoother", None),
        "lambda_": getattr(smooth, "lambda_", None),
        "edf": getattr(smooth, "edf", None),
        "basis_columns": getattr(smooth, "basis_columns", None),
        "knots": np.asarray(knots, dtype=np.float64) if knots is not None else None,
        "degree": getattr(smooth, "degree", None),
        "order": getattr(smooth, "order", None),
        "cs_state": dict(cs_state) if cs_state is not None else None,
        "re_levels": list(re_levels) if re_levels is not None else None,
    }


def _smooth_entries_for_parameter(
    smooth_infos: Any, param: str
) -> list[dict[str, Any]]:
    """Return smooth entries for live SmoothDesignInfo or JSON metadata."""

    if not isinstance(smooth_infos, dict):
        return []
    param_info = smooth_infos.get(param)
    if param_info is None:
        return []
    if isinstance(param_info, list):
        return [_jsonish_smooth_entry(item) for item in param_info]
    smooth_fits = getattr(param_info, "smooth_fits", None)
    if smooth_fits is not None:
        return [_jsonish_smooth_entry(item) for item in smooth_fits]
    if isinstance(param_info, dict):
        if any(key in param_info for key in ("variable", "var", "knots")):
            return [_jsonish_smooth_entry(param_info)]
        return [_jsonish_smooth_entry(item) for item in param_info.values()]
    return []


def _split_top_level_csv(text: str) -> list[str]:
    """Split comma-separated arguments without splitting nested calls."""

    parts: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            part = "".join(current).strip()
            if part:
                parts.append(part)
            current = []
        else:
            current.append(ch)
    part = "".join(current).strip()
    if part:
        parts.append(part)
    return parts


def predict_params(
    model: Any, newdata: Dict[str, np.ndarray], which: Optional[List[str]] = None
) -> Dict[str, np.ndarray]:
    """预测分布参数

    对新数据预测所有分布参数（μ, σ, ν, τ）。

    Parameters
    ----------
    model : GAMLSSModel
        拟合的 GAMLSS 模型
    newdata : dict
        新数据，字典格式 {变量名: 值数组}
    which : list of str, optional
        要预测的参数列表，默认预测所有可估计参数

    Returns
    -------
    params : dict
        预测的参数值 {参数名: 预测值数组}

    Examples
    --------
    >>> model = gamlss("y ~ x1 + x2", family="NO", data=train_data)
    >>> newdata = {"x1": np.array([1, 2, 3]), "x2": np.array([4, 5, 6])}
    >>> params = predict_params(model, newdata)
    >>> print(params["mu"])  # 预测的 μ 值
    >>> print(params["sigma"])  # 预测的 σ 值

    Notes
    -----
    这个函数是分位数预测和 centile curves 的基础。
    """
    if which is None:
        which = list(model.family.estimable_parameters)

    newdata = _normalize_newdata(newdata)
    params = {}

    for param in which:
        if param not in model.coefficients:
            continue

        # 获取系数
        beta = np.asarray(model.coefficients[param], dtype=np.float64)

        # 构建设计矩阵
        X_new = build_prediction_design_matrix(model, param, newdata)

        # 线性预测: η = X @ β + offset
        offset = evaluate_prediction_offset(model, param, newdata, X_new.shape[0])
        eta = X_new @ beta + offset

        # 应用逆链接函数: param = g^{-1}(η)
        param_values = np.asarray(
            model.family.link_inverses[param](jnp.asarray(eta, dtype=jnp.float64)),
            dtype=np.float64,
        )

        params[param] = param_values

    # 添加固定参数
    for param in model.family.fixed_parameters or []:
        if param in newdata:
            params[param] = np.asarray(newdata[param], dtype=np.float64)

    return params


def evaluate_prediction_offset(
    model: Any, param: str, newdata: Dict[str, Any], n: int
) -> np.ndarray:
    """Evaluate fixed ``offset(...)`` terms for prediction on ``newdata``."""

    from ._fitting_utils import _eval_linear_term
    from .design_schema import ensure_model_design_schema
    from .formula_parser import parse_formula

    newdata = _normalize_newdata(newdata)
    schema = ensure_model_design_schema(model)
    design_schema = (schema.get("parameters", {}) or {}).get(param, {})
    offset_terms = list(design_schema.get("offset_terms") or [])
    if not offset_terms:
        formula = design_schema.get("formula") or (
            getattr(model, "formulas", {}) or {}
        ).get(param, "")
        if formula and "~" in formula and "offset" in formula:
            try:
                offset_terms = list(parse_formula(formula).offset_terms)
            except Exception:
                offset_terms = []
    if not offset_terms:
        return np.zeros(n, dtype=np.float64)

    offset = np.zeros(n, dtype=np.float64)
    for expr in offset_terms:
        try:
            term_val = np.asarray(_eval_linear_term(expr, newdata, n), dtype=np.float64)
        except Exception as exc:
            raise _prediction_schema_error(
                f"Failed to evaluate offset({expr}) for prediction parameter {param!r}: {exc}",
                parameter=param,
                term=f"offset({expr})",
                reason=str(exc),
                code="missing_offset_variable",
            ) from exc
        if term_val.shape != (n,) or not np.all(np.isfinite(term_val)):
            raise _prediction_schema_error(
                f"offset({expr}) evaluated to invalid values for prediction parameter {param!r}",
                parameter=param,
                term=f"offset({expr})",
                reason="invalid offset values",
                code="invalid_offset_values",
            )
        offset = offset + term_val
    return offset


def _build_design_matrix_for_prediction(
    model: Any, param: str, newdata: Dict[str, np.ndarray]
) -> np.ndarray:
    """Build a prediction design matrix without silent schema fallbacks."""

    import re

    from ._fitting_utils import _eval_linear_term
    from .design_schema import ensure_model_design_schema

    newdata = _normalize_newdata(newdata)
    if newdata:
        n = len(next(iter(newdata.values())))
    else:
        n = int(getattr(model, "n", 0))
        if n <= 0:
            raise _prediction_schema_error(
                f"Cannot infer prediction row count for parameter {param!r}",
                parameter=param,
                reason="row count cannot be inferred",
                code="missing_prediction_row_count",
            )

    additional_slots = getattr(model, "additional_slots", {}) or {}
    smooth_infos = additional_slots.get("smooth_infos", {})
    param_smooth_entries = _smooth_entries_for_parameter(smooth_infos, param)
    schema = ensure_model_design_schema(model)
    design_schema = (schema.get("parameters", {}) or {}).get(param, {})
    state_version = schema.get("version")
    formula = design_schema.get("formula") or model.formulas.get(param, "")
    if not formula or "~" not in formula:
        raise _prediction_schema_error(
            f"Missing formula schema for parameter {param!r}; cannot build prediction matrix",
            parameter=param,
            reason="missing formula schema",
            code="missing_formula_schema",
        )

    rhs = formula.split("~", 1)[1].strip()
    columns: list[np.ndarray] = []
    has_intercept = bool(
        design_schema.get("has_intercept", not ("-1" in rhs or rhs == "0"))
    )
    if has_intercept:
        columns.append(np.ones(n, dtype=np.float64))

    def split_terms(rhs_str: str):
        terms = []
        depth = 0
        current = []
        for ch in rhs_str:
            if ch in "([":
                depth += 1
                current.append(ch)
            elif ch in ")]":
                depth -= 1
                current.append(ch)
            elif ch == "+" and depth == 0:
                term = "".join(current).strip()
                if term and term not in {"1", "-1", "0"}:
                    terms.append(term)
                current = []
            else:
                current.append(ch)
        term = "".join(current).strip()
        if term and term not in {"1", "-1", "0"}:
            terms.append(term)
        return terms

    from .custom_smoother import get_custom_smoother, list_custom_smoothers

    smooth_funcs = {"pb", "ps", "cs", "re", "s", "lo", "te", "ti"} | set(
        list_custom_smoothers()
    )
    schema_terms = list(design_schema.get("term_order") or [])
    prediction_terms = schema_terms or split_terms(rhs)

    for term_str in prediction_terms:
        if re.fullmatch(r"offset\s*\((.*)\)", term_str):
            continue
        smooth_match = re.match(r"^(\w+)\((.+)\)$", term_str, re.DOTALL)
        if smooth_match and smooth_match.group(1) in smooth_funcs:
            inner = smooth_match.group(2)
            args = _split_top_level_csv(inner)
            var_name = args[0].strip() if args else ""
            smooth_info_for_var = None
            for si in param_smooth_entries:
                if si.get("variable") == var_name or si.get("var") == var_name:
                    smooth_info_for_var = si
                    break

            if smooth_info_for_var is None:
                raise _prediction_schema_error(
                    f"Missing smooth metadata for term {term_str!r} in parameter {param!r}",
                    parameter=param,
                    term=term_str,
                    reason="missing smooth metadata",
                    code="missing_smooth_metadata",
                )
            if var_name not in newdata:
                raise _prediction_schema_error(
                    f"Missing variable {var_name!r} required by smooth term {term_str!r}",
                    parameter=param,
                    term=term_str,
                    reason=f"missing variable {var_name!r}",
                    code="missing_variable",
                    expected_schema={"variables": [var_name]},
                    actual_schema={"variables": sorted(str(k) for k in newdata)},
                    state_version=state_version,
                )

            smoother_type = (
                smooth_info_for_var.get("basis_smoother")
                or smooth_info_for_var.get("smoother")
                or "pb"
            )
            if smoother_type == "s":
                smoother_type = "pb"
            custom_spec = get_custom_smoother(smoother_type)
            if (
                smoother_type not in {"pb", "ps", "re"}
                and not (smoother_type == "cs" and smooth_info_for_var.get("cs_state"))
                and custom_spec is None
            ):
                raise _prediction_schema_error(
                    f"Prediction for smoother {smoother_type!r} is not schema-safe yet",
                    parameter=param,
                    term=term_str,
                    reason="unsupported smoother",
                    code="unsupported_smoother",
                )
            try:
                if custom_spec is not None:
                    x_new = np.asarray(newdata[var_name], dtype=np.float64)
                    c_state = (smooth_info_for_var.get("cs_state") or {}).get(
                        "state"
                    ) or {}
                    basis_new = np.asarray(
                        custom_spec.predict_basis(x_new, c_state), dtype=np.float64
                    )
                elif smoother_type == "re":
                    re_levels = smooth_info_for_var.get("re_levels")
                    if not re_levels:
                        raise _prediction_schema_error(
                            f"Missing re_levels metadata for term {term_str!r} in parameter {param!r}",
                            parameter=param,
                            term=term_str,
                            reason="missing re_levels metadata",
                            code="missing_smooth_metadata",
                        )
                    raw_groups = np.asarray(newdata[var_name]).astype(str)
                    if len(raw_groups) != n:
                        raise _prediction_schema_error(
                            f"Variable {var_name!r} has length {len(raw_groups)}, expected {n}",
                            parameter=param,
                            term=term_str,
                            reason="wrong variable length",
                            code="wrong_variable_length",
                        )
                    known_levels = [str(v) for v in re_levels]
                    unknown = sorted(set(raw_groups.tolist()) - set(known_levels))
                    if unknown:
                        raise _prediction_schema_error(
                            f"Random-effect term {term_str!r} contains unseen levels {unknown!r}",
                            parameter=param,
                            term=term_str,
                            reason=f"unseen random-effect levels {unknown!r}",
                            code="unseen_re_levels",
                            expected_schema={"levels": known_levels},
                            actual_schema={"levels": sorted(set(raw_groups.tolist()))},
                            state_version=state_version,
                        )
                    basis_new = np.column_stack(
                        [(raw_groups == lvl).astype(np.float64) for lvl in known_levels]
                    )
                elif smoother_type == "cs":
                    x_new = np.asarray(newdata[var_name], dtype=np.float64)
                    # Phase 3.5: rebuild the natural cubic smoothing spline from
                    # the saved Smooth Model State (x, y, w, lambda/s) — no
                    # implicit column alignment.
                    from .smoothers.cs import fit_cubic_spline

                    cs_state = smooth_info_for_var["cs_state"]
                    xs = np.asarray(cs_state["x"], dtype=np.float64)
                    ys = np.asarray(cs_state["y"], dtype=np.float64)
                    ws = (
                        np.asarray(cs_state["w"], dtype=np.float64)
                        if cs_state.get("w") is not None
                        else None
                    )
                    s_val = float(cs_state["s"])
                    cs_rebuilt = fit_cubic_spline(xs, ys, weights=ws, lambda_=s_val)
                    # Training design = intercept + placeholder column + fitted
                    # values (recorded in the Phase 2.5 baseline); rebuild the
                    # same columns so the prediction schema matches.
                    basis_new = np.column_stack(
                        [
                            np.ones(len(x_new), dtype=np.float64),
                            np.asarray(cs_rebuilt.predict(x_new), dtype=np.float64),
                        ]
                    )
                else:
                    x_new = np.asarray(newdata[var_name], dtype=np.float64)
                    from .smoothers.bsplines import bspline_basis_numpy

                    if smooth_info_for_var.get("knots") is None:
                        raise ValueError("smooth metadata does not include knots")
                    knots = np.asarray(smooth_info_for_var["knots"], dtype=np.float64)
                    degree = int(smooth_info_for_var.get("degree") or 3)
                    basis_new = bspline_basis_numpy(x_new, knots, degree=degree)
            except PredictionSchemaError:
                raise
            except Exception as exc:
                raise _prediction_schema_error(
                    f"Failed to rebuild smooth term {term_str!r}: {exc}",
                    parameter=param,
                    term=term_str,
                    reason=str(exc),
                    code="smooth_rebuild_failed",
                ) from exc
            columns.append(basis_new)
        else:
            factor_match = re.fullmatch(r"factor\(([^)]+)\)", term_str)
            # D2.136: a plain categorical column is a factor term too -- the fit
            # records its levels, so prediction must not fall through to the
            # numeric evaluator (which would raise "could not convert string").
            predicted_var = factor_match.group(1).strip() if factor_match else term_str
            factor_levels = design_schema.get("factor_levels", {}).get(predicted_var)
            if factor_levels or factor_match:
                var_name = predicted_var
                if not factor_levels:
                    raise _prediction_schema_error(
                        f"Missing factor levels for term {term_str!r} in parameter {param!r}",
                        parameter=param,
                        term=term_str,
                        reason="missing factor levels",
                        code="missing_factor_levels",
                    )
                if var_name not in newdata:
                    raise _prediction_schema_error(
                        f"Missing variable {var_name!r} required by factor term {term_str!r}",
                        parameter=param,
                        term=term_str,
                        reason=f"missing variable {var_name!r}",
                        code="missing_variable",
                    )
                values = np.asarray(newdata[var_name])
                if len(values) != n:
                    raise _prediction_schema_error(
                        f"Variable {var_name!r} has length {len(values)}, expected {n}",
                        parameter=param,
                        term=term_str,
                        reason="wrong variable length",
                        code="wrong_variable_length",
                    )
                unknown = sorted(set(values.tolist()) - set(factor_levels))
                if unknown:
                    raise _prediction_schema_error(
                        f"Factor term {term_str!r} contains unseen levels {unknown!r}",
                        parameter=param,
                        term=term_str,
                        reason=f"unseen factor levels {unknown!r}",
                        code="unseen_factor_levels",
                    )
                # Same coding the fit used (treatment by default).
                from .fitting import _factor_columns

                scheme = design_schema.get("factor_contrasts", {}).get(
                    var_name, "contr.treatment"
                )
                block, _ = _factor_columns(
                    values, scheme, var_name, levels=factor_levels
                )
                columns.append(block)
                continue

            try:
                columns.append(_eval_linear_term(term_str, newdata, n).reshape(-1))
            except Exception as exc:
                raise _prediction_schema_error(
                    f"Failed to evaluate prediction term {term_str!r}: {exc}",
                    parameter=param,
                    term=term_str,
                    reason=str(exc),
                    code="term_evaluation_failed",
                    expected_schema={"variables": _schema_variables(design_schema)},
                    actual_schema={"variables": sorted(str(k) for k in newdata)},
                    state_version=state_version,
                ) from exc

    if not columns:
        raise _prediction_schema_error(
            f"Formula for parameter {param!r} produced no prediction columns",
            parameter=param,
            reason="no prediction columns",
            code="empty_prediction_design",
        )

    result_cols = []
    for col in columns:
        arr = np.asarray(col, dtype=np.float64)
        if arr.ndim == 1:
            if len(arr) != n:
                raise _prediction_schema_error(
                    f"Prediction column for parameter {param!r} has length {len(arr)}, expected {n}",
                    parameter=param,
                    reason="wrong prediction column length",
                    code="wrong_prediction_column_length",
                )
            result_cols.append(arr.reshape(n, 1))
        else:
            if arr.shape[0] != n:
                raise _prediction_schema_error(
                    f"Prediction matrix block for parameter {param!r} has {arr.shape[0]} rows, expected {n}",
                    parameter=param,
                    reason="wrong prediction block row count",
                    code="wrong_prediction_block_rows",
                )
            result_cols.append(arr)

    try:
        X_new = np.hstack(result_cols)
    except Exception as exc:
        raise _prediction_schema_error(
            f"Failed to assemble prediction matrix for parameter {param!r}: {exc}",
            parameter=param,
            reason=str(exc),
            code="prediction_matrix_assembly_failed",
        ) from exc

    expected_columns = design_schema.get("n_columns")
    if expected_columns is not None and X_new.shape[1] != int(expected_columns):
        raise _prediction_schema_error(
            f"Prediction design for parameter {param!r} has {X_new.shape[1]} columns, "
            f"but saved schema expects {int(expected_columns)} columns",
            parameter=param,
            reason="prediction column count does not match saved schema",
            code="schema_column_mismatch",
            expected_schema={"n_columns": int(expected_columns)},
            actual_schema={"n_columns": int(X_new.shape[1])},
            state_version=state_version,
        )

    if param in model.coefficients:
        n_coefs = len(np.asarray(model.coefficients[param]))
        if X_new.shape[1] != n_coefs:
            raise _prediction_schema_error(
                f"Prediction design for parameter {param!r} has {X_new.shape[1]} columns, "
                f"but model has {n_coefs} coefficients",
                parameter=param,
                reason="prediction column count does not match coefficients",
                code="coefficient_column_mismatch",
                expected_schema={"n_columns": int(n_coefs)},
                actual_schema={"n_columns": int(X_new.shape[1])},
                state_version=state_version,
            )

    return X_new


def predict_quantiles(
    model: Any,
    newdata: Dict[str, np.ndarray],
    quantiles: List[float] = [0.05, 0.25, 0.5, 0.75, 0.95],
) -> Dict[float, np.ndarray]:
    """预测条件分位数

    这是 GAMLSS 的核心功能：预测完整的条件分布，而不仅仅是条件均值。

    Parameters
    ----------
    model : GAMLSSModel
        拟合的 GAMLSS 模型
    newdata : dict
        新数据 {变量名: 值数组}
    quantiles : list of float, default=[0.05, 0.25, 0.5, 0.75, 0.95]
        要预测的分位数列表，取值范围 (0, 1)

    Returns
    -------
    results : dict
        {分位数: 预测值数组}

    Examples
    --------
    >>> # 拟合模型
    >>> model = gamlss("y ~ x", family="NO", data=data)
    >>>
    >>> # 预测新数据的分位数
    >>> newdata = {"x": np.array([1, 2, 3])}
    >>> quantiles = predict_quantiles(model, newdata, quantiles=[0.05, 0.5, 0.95])
    >>>
    >>> # 查看结果
    >>> print("5% quantile:", quantiles[0.05])
    >>> print("50% quantile (median):", quantiles[0.5])
    >>> print("95% quantile:", quantiles[0.95])
    >>>
    >>> # 预测区间
    >>> lower = quantiles[0.05]
    >>> upper = quantiles[0.95]
    >>> print(f"90% prediction interval: [{lower}, {upper}]")

    Notes
    -----
    这个函数使用分布的分位数函数 (q function) 来计算条件分位数。
    对于每个新观测，它首先预测分布参数，然后计算相应的分位数。

    与传统回归的区别：
    - 传统回归：只预测 E[Y|X]
    - GAMLSS：预测完整分布 F(Y|X)，可以得到任意分位数
    """
    # 验证分位数范围
    for q in quantiles:
        if not 0 < q < 1:
            raise ValueError(f"Quantiles must be in (0, 1), got {q}")

    # 预测分布参数
    params = predict_params(model, newdata)

    # 检查分布是否有分位数函数
    if not hasattr(model.family, "q") or model.family.q is None:
        raise ValueError(
            f"Family {model.family.name} does not have a quantile function (q). "
            "Cannot compute quantiles."
        )

    # 计算每个分位数
    results = {}
    for q in quantiles:
        # 使用分布的 q 函数
        # q(p, mu, sigma, ...) 返回 P(Y <= y) = p 的 y 值
        q_values = model.family.q(q, **params)
        results[q] = np.asarray(q_values, dtype=np.float64)

    return results


def centiles(
    model: Any,
    xvar: str,
    xvalues: Optional[np.ndarray] = None,
    cent: List[float] = [5, 25, 50, 75, 95],
    n_points: int = 100,
    **fixed_vars,
) -> pd.DataFrame:
    """生成 centile curves（百分位曲线）

    Centile curves 是 GAMLSS 最重要的可视化工具，展示条件分布如何随协变量变化。

    Parameters
    ----------
    model : GAMLSSModel
        拟合的 GAMLSS 模型
    xvar : str
        X 轴变量名（通常是年龄、时间等）
    xvalues : np.ndarray, optional
        X 轴的值，如果未指定则使用训练数据的范围
    cent : list of float, default=[5, 25, 50, 75, 95]
        百分位数列表（0-100）
    n_points : int, default=100
        生成的点数（当 xvalues 未指定时）
    **fixed_vars
        其他变量的固定值

    Returns
    -------
    df : pd.DataFrame
        包含 centile curves 的数据框
        列: xvar, C5, C25, C50, C75, C95, ...

    Examples
    --------
    >>> # 拟合生长曲线模型
    >>> model = gamlss("height ~ s(age)", family="NO", data=growth_data)
    >>>
    >>> # 生成 centile curves
    >>> curves = centiles(model, xvar="age", cent=[5, 50, 95])
    >>>
    >>> # 可视化
    >>> import matplotlib.pyplot as plt
    >>> plt.figure(figsize=(10, 6))
    >>> for c in [5, 50, 95]:
    >>>     plt.plot(curves["age"], curves[f"C{c}"], label=f"{c}%")
    >>> plt.xlabel("Age")
    >>> plt.ylabel("Height")
    >>> plt.title("Growth Centile Curves")
    >>> plt.legend()
    >>> plt.grid(True, alpha=0.3)
    >>> plt.show()

    >>> # 多变量情况：固定其他变量
    >>> model = gamlss("y ~ s(age) + sex", family="NO", data=data)
    >>> curves_male = centiles(model, xvar="age", sex=1)  # 男性
    >>> curves_female = centiles(model, xvar="age", sex=0)  # 女性

    Notes
    -----
    Centile curves 在以下领域广泛应用：
    - 儿童生长标准（WHO, CDC）
    - 医学参考范围
    - 环境监测标准
    - 金融风险管理

    与传统回归曲线的区别：
    - 传统回归：只有一条均值曲线
    - GAMLSS centiles：多条百分位曲线，展示完整分布
    """
    # 验证百分位数范围
    for c in cent:
        if not 0 < c < 100:
            raise ValueError(f"Centiles must be in (0, 100), got {c}")

    # 生成 X 值
    if xvalues is None:
        # 使用训练数据的范围
        if model.call is None or "data" not in model.call:
            raise ValueError(
                "Cannot determine xvalues automatically. "
                "Please provide xvalues explicitly."
            )

        x_train = model.call["data"].get(xvar)
        if x_train is None:
            raise ValueError(f"Variable {xvar} not found in training data")

        x_train = np.asarray(x_train)
        xvalues = np.linspace(np.min(x_train), np.max(x_train), n_points)

    # 构建 newdata
    newdata = {xvar: xvalues, **fixed_vars}

    # 转换百分位数为分位数
    quantiles = [c / 100 for c in cent]

    # 预测分位数
    pred_quantiles = predict_quantiles(model, newdata, quantiles)

    # 构建 DataFrame
    result = pd.DataFrame({xvar: xvalues})
    for c, q in zip(cent, quantiles):
        result[f"C{c}"] = pred_quantiles[q]

    return result


def predict_response(
    model: Any, newdata: Dict[str, np.ndarray], type: str = "response"
) -> np.ndarray:
    """预测响应变量

    Parameters
    ----------
    model : GAMLSSModel
        拟合的模型
    newdata : dict
        新数据
    type : str, default="response"
        预测类型:
        - "response": 预测响应变量的期望值 E[Y|X]
        - "link": 预测线性预测值 η
        - "terms": 预测各项的贡献

    Returns
    -------
    predictions : np.ndarray
        预测值

    Examples
    --------
    >>> model = gamlss("y ~ x", family="NO", data=data)
    >>> newdata = {"x": np.array([1, 2, 3])}
    >>>
    >>> # 预测期望值
    >>> y_pred = predict_response(model, newdata, type="response")
    >>>
    >>> # 预测线性预测值
    >>> eta_pred = predict_response(model, newdata, type="link")
    """
    if type == "response":
        # 预测 μ（对于大多数分布，E[Y] = μ）
        params = predict_params(model, newdata, which=["mu"])
        return params["mu"]

    elif type == "link":
        # 预测 η_μ（含固定 offset）
        nd = _normalize_newdata(newdata)
        beta = np.asarray(model.coefficients["mu"], dtype=np.float64)
        X_new = build_prediction_design_matrix(model, "mu", nd)
        offset = evaluate_prediction_offset(model, "mu", nd, X_new.shape[0])
        return X_new @ beta + offset

    elif type == "terms":
        raise NotImplementedError("type='terms' is not yet implemented")

    else:
        raise ValueError(f"Unknown type: {type}")


# 为 GAMLSSModel 添加方法的辅助函数
def add_prediction_methods(model_class):
    """为 GAMLSSModel 类添加预测方法

    这个函数将预测方法动态添加到 GAMLSSModel 类中。

    Parameters
    ----------
    model_class : type
        GAMLSSModel 类

    Examples
    --------
    >>> from omnilss.model import GAMLSSModel
    >>> from omnilss.prediction import add_prediction_methods
    >>> add_prediction_methods(GAMLSSModel)
    >>>
    >>> # 现在可以直接调用
    >>> model = gamlss(...)
    >>> quantiles = model.predict_quantiles(newdata, [0.05, 0.95])
    """

    def _predict_params(self, newdata, which=None):
        return predict_params(self, newdata, which)

    def _predict_quantiles(self, newdata, quantiles=[0.05, 0.25, 0.5, 0.75, 0.95]):
        return predict_quantiles(self, newdata, quantiles)

    def _centiles(
        self, xvar, xvalues=None, cent=[5, 25, 50, 75, 95], n_points=100, **fixed_vars
    ):
        return centiles(self, xvar, xvalues, cent, n_points, **fixed_vars)

    def _predict(
        self, newdata=None, type="response", what="mu", se_fit=False, terms=None
    ):
        # Preserve the historical mu-response surface for the common call
        # signature, and extend it with what/se_fit/terms (and no-newdata
        # fitted-value prediction) via the richer R-aligned predict.
        if what == "mu" and not se_fit and terms is None and newdata is not None:
            return predict_response(self, newdata, type)
        from .predict_gamlss_23_12_21 import predict as _rich_predict

        return _rich_predict(
            self, what=what, type=type, terms=terms, se_fit=se_fit, newdata=newdata
        )

    # 添加方法
    model_class.predict_params = _predict_params
    model_class.predict_quantiles = _predict_quantiles
    model_class.centiles = _centiles
    model_class.predict = _predict

    return model_class
