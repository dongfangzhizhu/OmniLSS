"""R-aligned summary interfaces.

R source reference:
- file: `gamlss/R/SUMMARY.R`
- functions: `summary.gamlss`
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import ndtr

from .model import GAMLSSModel
from .operations import coef, gaic
from .vcov_gamlss import vcov


def _require_gamlss_method(object: GAMLSSModel) -> None:
    """Validate that the object is a GAMLSSModel."""
    if not hasattr(object, "g_dev"):
        raise TypeError("object must be a GAMLSSModel")


def _normal_two_sided_pvalue(z_value: np.ndarray) -> np.ndarray:
    """Compute two-sided p-values from z-statistics."""
    z_arr = np.asarray(z_value, dtype=np.float64)
    return np.asarray(2.0 * ndtr(-np.abs(z_arr)), dtype=np.float64)


def _significance_code(pval: float) -> str:
    if not np.isfinite(pval):
        return ""
    if pval < 0.001:
        return "***"
    if pval < 0.01:
        return "**"
    if pval < 0.05:
        return "*"
    if pval < 0.1:
        return "."
    return ""


def _resolve_coefficient_names(object: GAMLSSModel, parameter: str, count: int) -> list[str]:
    """Resolve readable coefficient labels without breaking schema contracts."""
    if count <= 0:
        return []
    slots = getattr(object, "additional_slots", {}) or {}
    schema = slots.get("design_matrix_schema") if isinstance(slots, Mapping) else None
    param_schema = (
        (schema.get("parameters", {}) or {}).get(parameter, {})
        if isinstance(schema, Mapping)
        else {}
    )
    schema_names = list(param_schema.get("column_names") or [])
    smooth_infos = slots.get("smooth_infos") if isinstance(slots, Mapping) else None
    smooth_design = (
        smooth_infos.get(parameter) if isinstance(smooth_infos, Mapping) else None
    )
    smooth_fits = getattr(smooth_design, "smooth_fits", None) or []

    if not smooth_fits and len(schema_names) == count:
        return [str(n) for n in schema_names]

    names: list[str] = []
    has_intercept = bool(param_schema.get("has_intercept", True))
    if has_intercept:
        names.append("(Intercept)")
    raw_labels = list((getattr(object, "terms", {}) or {}).get(parameter, {}).get("term_labels") or [])
    names.extend(str(lbl) for lbl in raw_labels)

    if smooth_fits:
        # Build explicit names indexed by basis column range.
        col_names = [f"col{i}" for i in range(count)]
        for i, lbl in enumerate(names):
            if i < count:
                col_names[i] = lbl
        for sf in smooth_fits:
            start, end = getattr(sf, "basis_columns", (0, 0))
            smoother = getattr(sf, "smoother", "s")
            var = getattr(sf, "variable", "x")
            re_levels = getattr(sf, "re_levels", None)
            for idx, col in enumerate(range(start, min(end, count))):
                if re_levels and idx < len(re_levels):
                    col_names[col] = f"{smoother}({var})[{re_levels[idx]}]"
                else:
                    col_names[col] = f"{smoother}({var})[{idx}]"
        return col_names

    if len(names) == count:
        return names
    if count == 1 and has_intercept:
        return ["(Intercept)"]
    return [f"x{i}" for i in range(count)]


@dataclass(frozen=True)
class SummaryResult:
    """Compact summary payload for a fitted staged GAMLSS model."""

    family: str
    method: str
    nobs: int
    df_fit: float
    residual_df: float
    iteration: int
    global_deviance: float
    aic: float
    sbc: float
    converged: bool
    cycles: int
    coefficients: dict[str, dict[str, Any]]
    # Effective degrees of freedom (df_fit) and the fit's own warning strings.
    # Both were previously only reachable by reaching into additional_slots.
    edf: float = 0.0
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary representation."""
        return {
            "family": self.family,
            "method": self.method,
            "nobs": self.nobs,
            "df_fit": self.df_fit,
            "residual_df": self.residual_df,
            "iteration": self.iteration,
            "global_deviance": self.global_deviance,
            "aic": self.aic,
            "sbc": self.sbc,
            "converged": self.converged,
            "cycles": self.cycles,
            "edf": self.edf,
            "warnings": list(self.warnings),
            "coefficients": {
                param: {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in block.items()
                }
                for param, block in self.coefficients.items()
            },
        }

    def __str__(self) -> str:
        lines = [
            f"OmniLSS Summary — Family: {self.family} | Method: {self.method}",
            f"Observations: {self.nobs} | Converged: {self.converged} (cycles={self.cycles})",
            "-" * 74,
        ]
        for param, block in self.coefficients.items():
            link = block.get("link") or "identity"
            lines.append(f"Parameter '{param}' (link: {link}):")
            est = np.asarray(block["estimate"], dtype=np.float64).ravel()
            se = block.get("std_error")
            tval = block.get("t_value")
            pval = block.get("p_value")
            names = list(block.get("names") or [f"x{i}" for i in range(est.size)])
            lines.append(
                f"  {'Term':<22} {'Estimate':>11} {'Std. Error':>11} {'t value':>9} {'Pr(>|t|)':>11}"
            )
            max_rows = 12
            shown = min(est.size, max_rows)
            for idx in range(shown):
                term = names[idx] if idx < len(names) else f"x{idx}"
                if len(term) > 22:
                    term = term[:19] + "..."
                se_str = (
                    f"{float(se[idx]):11.5g}"
                    if se is not None and np.isfinite(se[idx])
                    else f"{'NA':>11}"
                )
                t_str = (
                    f"{float(tval[idx]):9.4f}"
                    if tval is not None and np.isfinite(tval[idx])
                    else f"{'NA':>9}"
                )
                if pval is not None and np.isfinite(pval[idx]):
                    p_num = float(pval[idx])
                    p_str = (
                        f"{'< 2e-16':>11}"
                        if p_num < 2e-16
                        else f"{p_num:11.4g}"
                    )
                    sig = _significance_code(p_num)
                else:
                    p_str = f"{'NA':>11}"
                    sig = ""
                lines.append(
                    f"  {term:<22} {float(est[idx]):11.5g} {se_str} {t_str} {p_str} {sig}".rstrip()
                )
            if est.size > max_rows:
                lines.append(f"  ... ({est.size - max_rows} more basis/group coefficients omitted)")
            lines.append("")

        lines.append("-" * 74)
        lines.append(
            f"Global Deviance: {self.global_deviance:.4f} | AIC: {self.aic:.4f} | SBC: {self.sbc:.4f}"
        )
        lines.append(
            f"EDF (df_fit): {self.edf:.3f} | Residual df: {self.residual_df:.3f}"
        )
        if self.warnings:
            lines.append("Warnings:")
            for w in self.warnings:
                lines.append(f"  - {w}")
        return "\n".join(lines)


def summary(
    object: GAMLSSModel,
    type: str = "vcov",
) -> SummaryResult:
    """R reference: `gamlss/R/SUMMARY.R::summary.gamlss`.

    The staged port returns structured data instead of printing directly.
    """

    _require_gamlss_method(object)
    cov_all = vcov(object, type="all") if type == "vcov" else None
    family_name = getattr(object.family, "name", str(object.family))
    method_name = str(object.additional_slots.get("method", "RS"))
    nobs = int(object.additional_slots.get("noObs", object.n))
    residual_df = float(
        object.additional_slots.get("df.residual", nobs - object.df_fit)
    )
    aic = float(object.additional_slots.get("aic", gaic(object, k=2.0)))
    sbc = float(
        object.additional_slots.get("sbc", gaic(object, k=float(np.log(max(nobs, 1)))))
    )

    coefficients: dict[str, dict[str, Any]] = {}
    cursor = 0
    links = getattr(object.family, "links", None) or {}
    for parameter in object.par:
        estimate = np.asarray(coef(object, parameter), dtype=np.float64).ravel()
        count = estimate.size
        parameter_se = None
        if cov_all is not None and count:
            parameter_se = cov_all["se"][cursor : cursor + count]
        coefficients[parameter] = {
            "names": _resolve_coefficient_names(object, parameter, count),
            "estimate": estimate,
            "std_error": parameter_se,
            "t_value": (
                None
                if parameter_se is None
                else np.divide(
                    estimate,
                    parameter_se,
                    out=np.full_like(estimate, np.nan, dtype=np.float64),
                    where=np.asarray(parameter_se) != 0,
                )
            ),
            "p_value": (
                None
                if parameter_se is None
                else _normal_two_sided_pvalue(
                    np.divide(
                        estimate,
                        parameter_se,
                        out=np.full_like(estimate, np.nan, dtype=np.float64),
                        where=np.asarray(parameter_se) != 0,
                    )
                )
            ),
            "link": links.get(parameter),
        }
        cursor += count

    convergence_status = object.convergence_status()
    slots = (
        object.additional_slots if isinstance(object.additional_slots, Mapping) else {}
    )
    warnings: list[str] = [str(item) for item in slots.get("warnings", ()) or ()]
    warnings.extend(str(item) for item in slots.get("lambda_update_warnings", ()) or ())

    return SummaryResult(
        family=family_name,
        method=method_name,
        nobs=nobs,
        df_fit=float(object.df_fit),
        residual_df=residual_df,
        iteration=int(object.iter),
        global_deviance=float(object.additional_slots.get("G.deviance", object.g_dev)),
        aic=aic,
        sbc=sbc,
        converged=(
            bool(convergence_status)
            if convergence_status is not None
            else bool(slots.get("converged", True))
        ),
        cycles=int(object.additional_slots.get("cycles", object.iter)),
        coefficients=coefficients,
        edf=float(object.df_fit),
        warnings=tuple(warnings),
    )


__all__ = [
    "SummaryResult",
    "summary",
]
