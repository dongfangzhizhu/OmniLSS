"""R-aligned likelihood-ratio testing interfaces.

R source reference:
- file: `gamlss/R/LR-test-12-06-2013.R`
- functions: `LR.test`
"""

from __future__ import annotations

from dataclasses import dataclass

from scipy.special import gammaincc

from .model import GAMLSSModel
from .operations import is_gamlss


@dataclass(frozen=True)
class LRTestResult:
    """Structured likelihood-ratio test result for nested staged models."""

    chi_square: float
    df: float
    p_value: float
    null_deviance: float
    alternative_deviance: float
    null_df_fit: float
    alternative_df_fit: float

    def to_dict(self) -> dict[str, float]:
        """Serialize likelihood-ratio test result as plain floats."""
        return {
            "chi_square": float(self.chi_square),
            "df": float(self.df),
            "p_value": float(self.p_value),
            "null_deviance": float(self.null_deviance),
            "alternative_deviance": float(self.alternative_deviance),
            "null_df_fit": float(self.null_df_fit),
            "alternative_df_fit": float(self.alternative_df_fit),
        }

    def __str__(self) -> str:
        lines = [
            "Likelihood Ratio Test for Nested GAMLSS Models",
            f"  Null model       : deviance = {self.null_deviance:.4f}, df = {self.null_df_fit:.3f}",
            f"  Alternative model: deviance = {self.alternative_deviance:.4f}, df = {self.alternative_df_fit:.3f}",
            f"  Test statistic   : chi^2 = {self.chi_square:.4f}, df = {self.df:.3f}, p-value = {self.p_value:.6g}",
        ]
        return "\n".join(lines)


def _require_gamlss(object: GAMLSSModel) -> None:
    if not is_gamlss(object):
        raise TypeError("This is not an gamlss object")


def _chi2_sf(value: float, df: float) -> float:
    if df <= 0:
        return float("nan")
    if value <= 0.0:
        return 1.0
    return float(gammaincc(df / 2.0, value / 2.0))


def likelihood_ratio_test(
    null: GAMLSSModel,
    alternative: GAMLSSModel,
) -> LRTestResult:
    """R reference: `gamlss/R/LR-test-12-06-2013.R::LR.test`.

    Compares two nested GAMLSS models using ``chi^2 = D_null - D_alt`` with
    ``df = df_alt - df_null`` via regularized upper incomplete gamma ``gammaincc``.
    Allows ``<= 1e-9`` floating-point tolerance before rejecting inverted models.
    """

    _require_gamlss(null)
    _require_gamlss(alternative)

    d0 = float(null.g_dev)
    d1 = float(alternative.g_dev)
    raw_chi2 = d0 - d1
    if raw_chi2 < -1e-9:
        raise ValueError("The null model has smaller deviance than the alternative")
    chi_square = max(raw_chi2, 0.0)

    df0 = float(null.df_fit)
    df1 = float(alternative.df_fit)
    raw_df = df1 - df0
    if raw_df < -1e-9:
        raise ValueError("The difference in fitted degrees of freedom is negative")
    df = max(raw_df, 0.0)

    p_value = _chi2_sf(chi_square, df)
    return LRTestResult(
        chi_square=float(chi_square),
        df=float(df),
        p_value=float(p_value),
        null_deviance=d0,
        alternative_deviance=d1,
        null_df_fit=df0,
        alternative_df_fit=df1,
    )


# R-style exact-name alias
LR_test = likelihood_ratio_test

__all__ = [
    "LRTestResult",
    "LR_test",
    "likelihood_ratio_test",
]
