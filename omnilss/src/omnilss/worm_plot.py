"""Worm Plot diagnostics for GAMLSS models.

The worm plot is a detrended Q-Q plot that shows deviations from the
theoretical normal line. It's particularly useful for detecting local
departures from the assumed distribution.

This module provides:
- Data computation for worm plots
- Static plotting with matplotlib
- Interactive plotting with plotly
- Multiple panel worm plots for different groups

References
----------
- van Buuren, S., & Fredriks, M. (2001). Worm plot: a simple diagnostic
  device for modelling growth reference curves. Statistics in Medicine,
  20(8), 1259-1277.
- Rigby, R. A., & Stasinopoulos, D. M. (2005). Generalized additive models
  for location, scale and shape. Journal of the Royal Statistical Society:
  Series C (Applied Statistics), 54(3), 507-554.

Examples
--------
Basic worm plot:

>>> from omnilss import gamlss
>>> from omnilss.worm_plot import wp, wp_interactive
>>>
>>> # Fit model
>>> model = gamlss("y ~ x", family="NO", data=data)
>>>
>>> # Create worm plot
>>> wp(model)
>>>
>>> # Interactive version
>>> fig = wp_interactive(model)
>>> fig.show()

Multiple panel worm plot:

>>> # Split by groups
>>> wp(model, xvar=data["group"], n_inter=4)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple
import warnings

import numpy as np
from scipy.stats import norm as scipy_norm

from .model import GAMLSSModel
from .operations import residuals, is_gamlss

# =============================================================================
# Data Classes
# =============================================================================


@dataclass(frozen=True)
class WormPlotData:
    """Worm plot data for a single panel.

    Attributes
    ----------
    theoretical_quantiles : np.ndarray
        Theoretical quantiles from standard normal
    deviations : np.ndarray
        Deviations from theoretical line (sample - theoretical)
    lower_band : np.ndarray
        Lower confidence band
    upper_band : np.ndarray
        Upper confidence band
    n : int
        Number of observations
    group_label : str, optional
        Label for this group (if using multiple panels)
    """

    theoretical_quantiles: np.ndarray
    deviations: np.ndarray
    lower_band: np.ndarray
    upper_band: np.ndarray
    n: int
    group_label: Optional[str] = None
    cubic_coeffs: Optional[tuple[float, float, float, float]] = None
    outside_fraction: float = 0.0
    diagnostics: Optional[dict[str, Any]] = None


@dataclass(frozen=True)
class MultiPanelWormPlotData:
    """Worm plot data for multiple panels.

    Attributes
    ----------
    panels : list[WormPlotData]
        List of worm plot data for each panel
    n_panels : int
        Number of panels
    """

    panels: list[WormPlotData]
    n_panels: int


# =============================================================================
# Core Functions
# =============================================================================


def _require_gamlss(model: GAMLSSModel) -> None:
    """Check if object is a GAMLSS model."""
    if not is_gamlss(model):
        raise TypeError("This is not a GAMLSS object")


def _get_residuals(
    model: GAMLSSModel,
    *,
    what: str = "z-scores",
    randomized: bool = False,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Get quantile residuals from model, optionally randomized for discrete/mixed."""
    if randomized:
        from .diagnostics import quantile_residuals

        qres = quantile_residuals(model, randomized=True, seed=seed)
        res = np.asarray(qres.residuals, dtype=np.float64).ravel()
    else:
        res = np.asarray(residuals(model, what=what), dtype=np.float64).ravel()
    return res


def _resolve_xvar_for_wp(model: GAMLSSModel, xvar: Any) -> tuple[np.ndarray, str]:
    """Resolve array-like or column name xvar against model call data."""
    if isinstance(xvar, str):
        call = getattr(model, "call", None) or {}
        for key in ("data", "frame"):
            container = call.get(key)
            if container is not None:
                if (isinstance(container, dict) and xvar in container) or (
                    hasattr(container, "columns") and xvar in container.columns
                ):
                    return np.asarray(container[xvar]).ravel(), xvar
        raise KeyError(f"Variable '{xvar}' not found in model call data")
    return np.asarray(xvar).ravel(), "x"


def _interpret_worm_cubic(
    coeffs: tuple[float, float, float, float],
    outside_fraction: float,
) -> dict[str, Any]:
    """Summarize van Buuren & Fredriks (2001) cubic worm-plot diagnostics."""
    b3, b2, b1, b0 = coeffs
    issues: list[str] = []
    if abs(b0) > 0.10:
        issues.append(
            "location_bias (mean)" if b0 > 0 else "location_bias (mean, negative)"
        )
    if abs(b1) > 0.10:
        issues.append("scale_overdispersion" if b1 > 0 else "scale_underdispersion")
    if abs(b2) > 0.05:
        issues.append("skewness_positive" if b2 > 0 else "skewness_negative")
    if abs(b3) > 0.03:
        issues.append("heavy_tails" if b3 > 0 else "light_tails")
    if outside_fraction > 0.10 and not issues:
        issues.append("band_exceedance")
    return {
        "intercept": float(b0),
        "slope": float(b1),
        "quadratic": float(b2),
        "cubic": float(b3),
        "outside_fraction": float(outside_fraction),
        "issues": issues if issues else ["adequate"],
    }


def _fit_worm_cubic(
    theoretical: np.ndarray,
    deviations: np.ndarray,
) -> tuple[float, float, float, float]:
    """Fit degree-3 polynomial (b3, b2, b1, b0) matching np.polyval convention."""
    n = theoretical.size
    if n < 2 or np.ptp(theoretical) <= np.finfo(np.float64).eps:
        return (0.0, 0.0, 0.0, float(np.mean(deviations)) if n > 0 else 0.0)
    deg = min(3, n - 1)
    fitted = np.polyfit(theoretical, deviations, deg=deg)
    padded = np.zeros(4, dtype=np.float64)
    padded[4 - (deg + 1) :] = fitted
    return (float(padded[0]), float(padded[1]), float(padded[2]), float(padded[3]))


def _compute_worm_plot_data(
    residuals: np.ndarray,
    confidence_level: float = 0.95,
    group_label: Optional[str] = None,
) -> WormPlotData:
    """Compute worm plot data from residuals.

    Parameters
    ----------
    residuals : np.ndarray
        Quantile residuals (z-scores)
    confidence_level : float, default=0.95
        Confidence level for bands
    group_label : str, optional
        Label for this group

    Returns
    -------
    WormPlotData
        Worm plot data
    """
    if len(residuals) == 0:
        raise ValueError("No valid residuals available")

    # Sort residuals
    sorted_res = np.sort(residuals)
    n = len(sorted_res)

    # Compute theoretical quantiles using Filliben's approximation
    if n <= 10:
        probs = (np.arange(1, n + 1) - 0.5) / n
    else:
        probs = np.zeros(n)
        probs[0] = 1.0 - 0.5 ** (1.0 / n)
        probs[-1] = 0.5 ** (1.0 / n)
        probs[1:-1] = (np.arange(2, n) - 0.3175) / (n + 0.365)

    theoretical = scipy_norm.ppf(probs)

    # Compute deviations from theoretical line
    deviations = sorted_res - theoretical

    # Compute confidence bands
    # Standard error for order statistics
    pdf_vals = scipy_norm.pdf(theoretical)
    pdf_vals = np.maximum(pdf_vals, np.finfo(np.float64).eps)

    se = np.sqrt(probs * (1.0 - probs) / n) / pdf_vals

    # Confidence bands
    z_alpha = scipy_norm.ppf(1.0 - (1.0 - confidence_level) / 2.0)
    lower_band = -z_alpha * se
    upper_band = z_alpha * se

    cubic_coeffs = _fit_worm_cubic(theoretical, deviations)
    outside_fraction = float(
        np.mean((deviations < lower_band) | (deviations > upper_band))
    )
    diagnostics = _interpret_worm_cubic(cubic_coeffs, outside_fraction)

    return WormPlotData(
        theoretical_quantiles=theoretical,
        deviations=deviations,
        lower_band=lower_band,
        upper_band=upper_band,
        n=n,
        group_label=group_label,
        cubic_coeffs=cubic_coeffs,
        outside_fraction=outside_fraction,
        diagnostics=diagnostics,
    )


def wp_data(
    model: GAMLSSModel,
    xvar: Optional[Any] = None,
    n_inter: int = 4,
    confidence_level: float = 0.95,
    *,
    what: str = "z-scores",
    randomized: bool = False,
    seed: Optional[int] = None,
) -> WormPlotData | MultiPanelWormPlotData:
    """Compute worm plot data for GAMLSS model.

    Parameters
    ----------
    model : GAMLSSModel
        Fitted GAMLSS model
    xvar : array-like or str, optional
        Variable (or column name) for grouping into multiple panels. Both
        continuous covariates (quantile intervals) and categorical/factor
        covariates (one panel per category level) are supported.
    n_inter : int, default=4
        Number of intervals for grouping (if continuous ``xvar`` is provided)
    confidence_level : float, default=0.95
        Confidence level for bands
    what : str, default="z-scores"
        Residual type when ``randomized=False``
    randomized : bool, default=False
        Draw randomized quantile residuals for discrete/mixed families
    seed : int, optional
        RNG seed for randomized quantile residuals

    Returns
    -------
    WormPlotData or MultiPanelWormPlotData
        Worm plot data (single or multiple panels)
    """
    _require_gamlss(model)

    # Get raw residuals so xvar remains index-aligned before filtering non-finite entries
    raw_res = _get_residuals(model, what=what, randomized=randomized, seed=seed)

    # Single panel case
    if xvar is None:
        res = raw_res[np.isfinite(raw_res)]
        if res.size == 0:
            raise ValueError("No valid residuals available")
        return _compute_worm_plot_data(res, confidence_level)

    # Multiple panel case (continuous or categorical, array or column name)
    xvar_raw, xvar_name = _resolve_xvar_for_wp(model, xvar)
    if len(xvar_raw) != len(raw_res):
        raise ValueError(
            f"xvar length ({len(xvar_raw)}) does not match residuals length ({len(raw_res)})"
        )

    is_numeric = np.issubdtype(xvar_raw.dtype, np.number) or np.issubdtype(
        xvar_raw.dtype, np.bool_
    )
    if not is_numeric:
        try:
            xvar_num = np.asarray(xvar_raw, dtype=np.float64)
            is_numeric = True
        except (TypeError, ValueError):
            xvar_num = None
    else:
        xvar_num = np.asarray(xvar_raw, dtype=np.float64)

    # Categorical grouping (string/object/factor, or boolean)
    if (not is_numeric) or np.issubdtype(xvar_raw.dtype, np.bool_):
        res_finite = np.isfinite(raw_res)
        x_str = np.asarray(xvar_raw, dtype=object)
        valid_cat = np.array(
            [
                v is not None and str(v).lower() not in {"nan", "none", "<na>"}
                for v in x_str
            ],
            dtype=bool,
        )
        keep = res_finite & valid_cat
        res = raw_res[keep]
        cats = x_str[keep]
        if res.size == 0:
            raise ValueError("No valid residuals available")
        unique_levels = list(dict.fromkeys(str(v) for v in cats))
        panels = []
        cats_str = np.array([str(v) for v in cats], dtype=object)
        for level in unique_levels:
            mask = cats_str == level
            cnt = int(np.sum(mask))
            if cnt < 3:
                warnings.warn(
                    f"Panel '{level}' has fewer than 3 observations ({cnt})",
                    UserWarning,
                )
                continue
            label = f"{xvar_name}={level}" if isinstance(xvar, str) else level
            panels.append(
                _compute_worm_plot_data(res[mask], confidence_level, group_label=label)
            )
        return MultiPanelWormPlotData(panels=panels, n_panels=len(panels))

    assert xvar_num is not None
    joint_finite = np.isfinite(raw_res) & np.isfinite(xvar_num)
    res = raw_res[joint_finite]
    xvar_clean = xvar_num[joint_finite]
    if res.size == 0:
        raise ValueError("No valid residuals available")

    # Create intervals
    if n_inter < 2:
        n_inter = 2
    if n_inter > 16:
        warnings.warn("n_inter > 16 may create too many panels", UserWarning)

    # Compute quantiles for intervals (deduplicate tied breaks)
    quantiles = np.linspace(0, 1, n_inter + 1)
    breaks = np.unique(np.quantile(xvar_clean, quantiles))
    if breaks.size < 2:
        return MultiPanelWormPlotData(
            panels=[_compute_worm_plot_data(res, confidence_level, group_label="all")],
            n_panels=1,
        )
    breaks[0] = -np.inf  # Include all values
    breaks[-1] = np.inf

    # Create panels
    panels = []
    for i in range(breaks.size - 1):
        mask = (xvar_clean >= breaks[i]) & (xvar_clean < breaks[i + 1])
        if np.sum(mask) < 10:
            warnings.warn(
                f"Panel {i+1} has fewer than 10 observations ({np.sum(mask)})",
                UserWarning,
            )
            continue

        panel_res = res[mask]
        panel_label = f"[{breaks[i]:.2f}, {breaks[i+1]:.2f})"

        panel_data = _compute_worm_plot_data(
            panel_res, confidence_level, group_label=panel_label
        )
        panels.append(panel_data)

    return MultiPanelWormPlotData(panels=panels, n_panels=len(panels))


# =============================================================================
# Plotting Functions
# =============================================================================


def wp(
    model: GAMLSSModel,
    xvar: Optional[Any] = None,
    n_inter: int = 4,
    confidence_level: float = 0.95,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    show: bool = True,
    *,
    what: str = "z-scores",
    randomized: bool = False,
    seed: Optional[int] = None,
    cubic: bool = True,
) -> Any:
    """Create worm plot for GAMLSS model.

    A worm plot is a detrended Q-Q plot that shows deviations from the
    theoretical normal line. Points should lie within the confidence bands
    if the model is well-specified.

    Parameters
    ----------
    model : GAMLSSModel
        Fitted GAMLSS model
    xvar : np.ndarray, optional
        Variable for grouping (creates multiple panels)
    n_inter : int, default=4
        Number of intervals for grouping (if xvar is provided)
    confidence_level : float, default=0.95
        Confidence level for bands
    figsize : tuple, optional
        Figure size (width, height)
    title : str, optional
        Plot title
    show : bool, default=True
        Whether to display the plot

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object

    Examples
    --------
    >>> from omnilss import gamlss
    >>> from omnilss.worm_plot import wp
    >>>
    >>> model = gamlss("y ~ x", family="NO", data=data)
    >>> wp(model)
    >>>
    >>> # Multiple panels
    >>> wp(model, xvar=data["x"], n_inter=4)
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError(
            "matplotlib is required for plotting. "
            "Install it with: pip install matplotlib"
        )

    # Get data
    data = wp_data(
        model,
        xvar,
        n_inter,
        confidence_level,
        what=what,
        randomized=randomized,
        seed=seed,
    )

    # Determine layout
    if isinstance(data, WormPlotData):
        # Single panel
        n_rows, n_cols = 1, 1
        panels = [data]
    else:
        # Multiple panels
        n_panels = data.n_panels
        n_cols = min(2, n_panels)
        n_rows = (n_panels + n_cols - 1) // n_cols
        panels = data.panels

    # Create figure
    if figsize is None:
        figsize = (6 * n_cols, 4 * n_rows)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    axes = axes.ravel()

    # Plot each panel
    for idx, panel in enumerate(panels):
        ax = axes[idx]

        # Plot confidence bands
        ax.fill_between(
            panel.theoretical_quantiles,
            panel.lower_band,
            panel.upper_band,
            alpha=0.2,
            color="gray",
            label=f"{int(confidence_level*100)}% CI",
        )

        # Plot zero line
        ax.axhline(y=0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)

        # Plot deviations
        ax.plot(
            panel.theoretical_quantiles,
            panel.deviations,
            "o",
            markersize=3,
            color="blue",
            alpha=0.6,
        )

        # Plot fitted cubic polynomial trend (van Buuren & Fredriks 2001)
        if (
            cubic
            and panel.cubic_coeffs is not None
            and panel.theoretical_quantiles.size >= 2
        ):
            z_grid = np.linspace(
                float(panel.theoretical_quantiles.min()),
                float(panel.theoretical_quantiles.max()),
                100,
            )
            ax.plot(
                z_grid,
                np.polyval(panel.cubic_coeffs, z_grid),
                color="#DC2626",
                linewidth=1.3,
                label="Cubic fit",
            )

        # Labels
        ax.set_xlabel("Unit normal quantile")
        ax.set_ylabel("Deviation")

        # Title
        if panel.group_label:
            ax.set_title(f"{panel.group_label} (n={panel.n})")
        elif title:
            ax.set_title(title)
        else:
            ax.set_title(f"Worm Plot (n={panel.n})")

        # Grid
        ax.grid(True, alpha=0.3)

        # Legend
        if idx == 0:
            ax.legend(loc="best", fontsize="small")

    # Hide unused subplots
    for idx in range(len(panels), len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()

    if show:
        plt.show()

    return fig


def wp_interactive(
    model: GAMLSSModel,
    xvar: Optional[Any] = None,
    n_inter: int = 4,
    confidence_level: float = 0.95,
    title: Optional[str] = None,
    height: int = 500,
    width: Optional[int] = None,
    *,
    what: str = "z-scores",
    randomized: bool = False,
    seed: Optional[int] = None,
    cubic: bool = True,
) -> Any:
    """Create interactive worm plot using Plotly.

    Parameters
    ----------
    model : GAMLSSModel
        Fitted GAMLSS model
    xvar : np.ndarray, optional
        Variable for grouping (creates multiple panels)
    n_inter : int, default=4
        Number of intervals for grouping (if xvar is provided)
    confidence_level : float, default=0.95
        Confidence level for bands
    title : str, optional
        Plot title
    height : int, default=500
        Plot height in pixels
    width : int, optional
        Plot width in pixels

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Plotly figure object

    Examples
    --------
    >>> from omnilss import gamlss
    >>> from omnilss.worm_plot import wp_interactive
    >>>
    >>> model = gamlss("y ~ x", family="NO", data=data)
    >>> fig = wp_interactive(model)
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError(
            "plotly is required for interactive plotting. "
            "Install it with: pip install plotly"
        )

    # Get data
    data = wp_data(
        model,
        xvar,
        n_inter,
        confidence_level,
        what=what,
        randomized=randomized,
        seed=seed,
    )

    # Determine layout
    if isinstance(data, WormPlotData):
        # Single panel
        n_rows, n_cols = 1, 1
        panels = [data]
    else:
        # Multiple panels
        n_panels = data.n_panels
        n_cols = min(2, n_panels)
        n_rows = (n_panels + n_cols - 1) // n_cols
        panels = data.panels

    # Create subplots
    subplot_titles = [
        panel.group_label if panel.group_label else f"n={panel.n}" for panel in panels
    ]

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=subplot_titles,
        vertical_spacing=0.12,
        horizontal_spacing=0.1,
    )

    # Plot each panel
    for idx, panel in enumerate(panels):
        row = idx // n_cols + 1
        col = idx % n_cols + 1

        # Confidence band
        fig.add_trace(
            go.Scatter(
                x=np.concatenate(
                    [panel.theoretical_quantiles, panel.theoretical_quantiles[::-1]]
                ),
                y=np.concatenate([panel.upper_band, panel.lower_band[::-1]]),
                fill="toself",
                fillcolor="rgba(128, 128, 128, 0.2)",
                line=dict(color="rgba(255,255,255,0)"),
                name=f"{int(confidence_level*100)}% CI",
                showlegend=(idx == 0),
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )

        # Zero line
        fig.add_trace(
            go.Scatter(
                x=panel.theoretical_quantiles,
                y=np.zeros_like(panel.theoretical_quantiles),
                mode="lines",
                line=dict(color="black", dash="dash", width=1),
                name="Zero line",
                showlegend=(idx == 0),
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )

        # Deviations
        fig.add_trace(
            go.Scatter(
                x=panel.theoretical_quantiles,
                y=panel.deviations,
                mode="markers",
                marker=dict(size=5, color="blue", opacity=0.6),
                name="Deviations",
                showlegend=(idx == 0),
                hovertemplate="<b>Quantile</b>: %{x:.3f}<br>"
                + "<b>Deviation</b>: %{y:.3f}<br>"
                + "<extra></extra>",
            ),
            row=row,
            col=col,
        )

        # Cubic polynomial trend
        if (
            cubic
            and panel.cubic_coeffs is not None
            and panel.theoretical_quantiles.size >= 2
        ):
            z_grid = np.linspace(
                float(panel.theoretical_quantiles.min()),
                float(panel.theoretical_quantiles.max()),
                100,
            )
            fig.add_trace(
                go.Scatter(
                    x=z_grid,
                    y=np.polyval(panel.cubic_coeffs, z_grid),
                    mode="lines",
                    line=dict(color="#DC2626", width=1.6),
                    name="Cubic fit",
                    showlegend=(idx == 0),
                ),
                row=row,
                col=col,
            )

        # Update axes
        fig.update_xaxes(title_text="Unit normal quantile", row=row, col=col)
        fig.update_yaxes(title_text="Deviation", row=row, col=col)

    # Update layout
    if width is None:
        width = 600 * n_cols

    fig.update_layout(
        title=title if title else "Worm Plot",
        height=height * n_rows,
        width=width,
        showlegend=True,
        hovermode="closest",
    )

    return fig


# Aliases for R-style naming
worm_plot = wp
worm_plot_interactive = wp_interactive


__all__ = [
    "WormPlotData",
    "MultiPanelWormPlotData",
    "wp_data",
    "wp",
    "wp_interactive",
    "worm_plot",
    "worm_plot_interactive",
]
