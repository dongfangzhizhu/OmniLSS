"""R-aligned model comparison summary interfaces.

R source reference:
- files:
  - `gamlss/R/stepGAIC-03-10-13..R`
  - `gamlss/R/DropAddStepGAIC-Parallel.R`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .model import GAMLSSModel
from .operations import gaic, is_gamlss
from .LR_test_12_06_2013 import _chi2_sf


@dataclass(frozen=True)
class ModelComparisonRow:
    """One row in a model-comparison table."""

    index: int
    family: str
    df_fit: float
    deviance: float
    aic: float
    sbc: float
    delta_df: float | None
    delta_deviance: float | None
    lr_p_value: float | None
    name: str | None = None
    gaic: float | None = None
    delta_gaic: float | None = None
    weight: float | None = None


@dataclass(frozen=True)
class ModelComparisonResult:
    """Structured comparison table for multiple GAMLSS models."""

    rows: tuple[ModelComparisonRow, ...]
    k: float = 2.0

    def to_dict(self) -> list[dict[str, Any]]:
        """Return comparison rows as a list of serializable dictionaries."""
        return [
            {
                "index": r.index,
                "name": r.name or f"Model {r.index} ({r.family})",
                "family": r.family,
                "df_fit": float(r.df_fit),
                "deviance": float(r.deviance),
                "aic": float(r.aic),
                "sbc": float(r.sbc),
                "gaic": float(r.gaic) if r.gaic is not None else float(r.aic),
                "delta_gaic": float(r.delta_gaic) if r.delta_gaic is not None else None,
                "weight": float(r.weight) if r.weight is not None else None,
                "delta_df": r.delta_df,
                "delta_deviance": r.delta_deviance,
                "lr_p_value": r.lr_p_value,
            }
            for r in self.rows
        ]

    def to_dataframe(self) -> Any:
        """Convert the comparison table into a ``pandas.DataFrame``."""
        import pandas as pd

        return pd.DataFrame(self.to_dict())

    def __str__(self) -> str:
        header = (
            f"GAMLSS Model Comparison (k = {self.k:g})\n"
            f"{'Idx':>3}  {'Name':<20}  {'Family':<8}  {'df':>7}  {'Deviance':>10}  "
            f"{'GAIC':>10}  {'dGAIC':>8}  {'Weight':>7}  {'LR p-val':>10}"
        )
        lines = [header, "-" * 96]
        for r in self.rows:
            nm = (r.name or f"Model {r.index}")[:20]
            g_val = r.gaic if r.gaic is not None else r.aic
            dg_str = (
                f"{r.delta_gaic:8.2f}" if r.delta_gaic is not None else f"{'--':>8}"
            )
            w_str = f"{r.weight:7.3f}" if r.weight is not None else f"{'--':>7}"
            p_str = (
                f"{r.lr_p_value:10.4g}"
                if r.lr_p_value is not None and np.isfinite(r.lr_p_value)
                else f"{'--':>10}"
            )
            lines.append(
                f"{r.index:>3}  {nm:<20}  {r.family:<8}  {r.df_fit:7.2f}  "
                f"{r.deviance:10.3f}  {g_val:10.3f}  {dg_str}  {w_str}  {p_str}"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class GAICWeightRow:
    """One row in a GAIC weight table."""

    index: int
    family: str
    criterion: float
    delta: float
    weight: float
    name: str | None = None


@dataclass(frozen=True)
class GAICWeightsResult:
    """Structured GAIC/AIC weight summary for model selection."""

    rows: tuple[GAICWeightRow, ...]
    k: float = 2.0

    def to_dict(self) -> list[dict[str, Any]]:
        """Return GAIC weight rows as a list of dictionaries."""
        return [
            {
                "index": r.index,
                "name": r.name or f"Model {r.index} ({r.family})",
                "family": r.family,
                "criterion": float(r.criterion),
                "delta": float(r.delta),
                "weight": float(r.weight),
            }
            for r in self.rows
        ]

    def to_dataframe(self) -> Any:
        """Convert the GAIC weight table into a ``pandas.DataFrame``."""
        import pandas as pd

        return pd.DataFrame(self.to_dict())

    def __str__(self) -> str:
        header = (
            f"GAIC Model Weights (k = {self.k:g})\n"
            f"{'Idx':>3}  {'Name':<20}  {'Family':<8}  {'GAIC':>10}  {'Delta':>8}  {'Weight':>8}"
        )
        lines = [header, "-" * 68]
        for r in self.rows:
            nm = (r.name or f"Model {r.index}")[:20]
            lines.append(
                f"{r.index:>3}  {nm:<20}  {r.family:<8}  "
                f"{r.criterion:10.3f}  {r.delta:8.3f}  {r.weight:8.4f}"
            )
        return "\n".join(lines)


def _require_gamlss(object: GAMLSSModel) -> None:
    if not is_gamlss(object):
        raise TypeError("This is not an gamlss object")


def compare_models(
    *models: GAMLSSModel,
    k: float = 2.0,
    names: Sequence[str] | None = None,
    sort_by: str | None = None,
) -> ModelComparisonResult:
    """Compare multiple fitted GAMLSS models on deviance, AIC, SBC, GAIC, weights, and LR tests."""

    if not models:
        raise ValueError("at least one model is required")
    for model in models:
        _require_gamlss(model)

    if names is not None and len(names) != len(models):
        raise ValueError(
            f"names length ({len(names)}) must match number of models ({len(models)})"
        )

    entries: list[dict[str, Any]] = []
    for index, model in enumerate(models, start=1):
        family_name = getattr(model.family, "name", str(model.family))
        df_fit = float(model.df_fit)
        dev = float(model.g_dev)
        aic = float(model.additional_slots.get("aic", gaic(model, k=2.0)))
        sbc = float(
            model.additional_slots.get(
                "sbc", gaic(model, k=float(np.log(max(model.n, 1))))
            )
        )
        gaic_val = aic if k == 2.0 else float(gaic(model, k=k))
        entries.append(
            {
                "index": index,
                "name": (
                    str(names[index - 1])
                    if names is not None
                    else f"Model {index} ({family_name})"
                ),
                "family": family_name,
                "df_fit": df_fit,
                "deviance": dev,
                "aic": aic,
                "sbc": sbc,
                "gaic": gaic_val,
            }
        )

    gaic_arr = np.array([e["gaic"] for e in entries], dtype=np.float64)
    delta_arr = gaic_arr - float(np.min(gaic_arr))
    raw_w = np.exp(-0.5 * delta_arr)
    denom = float(np.sum(raw_w))
    weights = raw_w / denom if denom > 0.0 else np.full_like(raw_w, np.nan)
    for entry, d_val, w_val in zip(entries, delta_arr, weights, strict=False):
        entry["delta_gaic"] = float(d_val)
        entry["weight"] = float(w_val)

    if sort_by is not None:
        valid_sort = {"gaic", "aic", "sbc", "deviance", "df_fit", "weight"}
        if sort_by not in valid_sort:
            raise ValueError(
                f"sort_by must be one of {sorted(valid_sort)}, got {sort_by!r}"
            )
        reverse = sort_by == "weight"
        entries.sort(key=lambda e: e[sort_by], reverse=reverse)

    rows: list[ModelComparisonRow] = []
    previous_entry: dict[str, Any] | None = None
    for entry in entries:
        delta_df: float | None = None
        delta_dev: float | None = None
        lr_p: float | None = None
        if previous_entry is not None:
            delta_df = entry["df_fit"] - previous_entry["df_fit"]
            delta_dev = previous_entry["deviance"] - entry["deviance"]
            if delta_df > 0 and delta_dev >= 0:
                lr_p = _chi2_sf(delta_dev, delta_df)

        rows.append(
            ModelComparisonRow(
                index=entry["index"],
                family=entry["family"],
                df_fit=entry["df_fit"],
                deviance=entry["deviance"],
                aic=entry["aic"],
                sbc=entry["sbc"],
                delta_df=delta_df,
                delta_deviance=delta_dev,
                lr_p_value=lr_p,
                name=entry["name"],
                gaic=entry["gaic"],
                delta_gaic=entry["delta_gaic"],
                weight=entry["weight"],
            )
        )
        previous_entry = entry

    return ModelComparisonResult(rows=tuple(rows), k=float(k))


def gaic_weights(
    *models: GAMLSSModel,
    k: float = 2.0,
    names: Sequence[str] | None = None,
) -> GAICWeightsResult:
    """Staged GAIC weight summary inspired by ``GAIC.weights`` patterns."""

    if not models:
        raise ValueError("at least one model is required")
    for model in models:
        _require_gamlss(model)
    if names is not None and len(names) != len(models):
        raise ValueError(
            f"names length ({len(names)}) must match number of models ({len(models)})"
        )

    criteria = np.array([float(gaic(model, k=k)) for model in models], dtype=np.float64)
    min_value = float(np.min(criteria))
    delta = criteria - min_value
    raw = np.exp(-0.5 * delta)
    denom = float(np.sum(raw))
    weights = raw / denom if denom > 0.0 else np.full_like(raw, np.nan)

    rows: list[GAICWeightRow] = []
    for index, (model, criterion, d_value, weight) in enumerate(
        zip(models, criteria, delta, weights, strict=False), start=1
    ):
        family_name = getattr(model.family, "name", str(model.family))
        rows.append(
            GAICWeightRow(
                index=index,
                family=family_name,
                criterion=float(criterion),
                delta=float(d_value),
                weight=float(weight),
                name=(
                    str(names[index - 1])
                    if names is not None
                    else f"Model {index} ({family_name})"
                ),
            )
        )
    return GAICWeightsResult(rows=tuple(rows), k=float(k))


__all__ = [
    "GAICWeightRow",
    "GAICWeightsResult",
    "ModelComparisonResult",
    "ModelComparisonRow",
    "compare_models",
    "gaic_weights",
]
