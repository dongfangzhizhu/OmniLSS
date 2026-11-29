# SPDX-License-Identifier: LicenseRef-OmniLSS-Commercial
"""Regulatory compliance, attribution, backtesting, drift, and lineage audit suite."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import hmac
import json
import math
import time
from typing import Any, Iterable

import numpy as np


def _norm_ppf(p: float) -> float:
    """Acklam rational approximation to standard normal inverse CDF."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"Probability must lie strictly in (0, 1), got {p}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
    ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


def compute_variance_attribution(
    wide_eta: np.ndarray,
    deep_eta: np.ndarray,
    *,
    y: np.ndarray | None = None,
) -> dict[str, float]:
    """Decompose total predictor variance into structured wide vs orthogonal deep shares."""
    w = np.asarray(wide_eta, dtype=np.float64).reshape(-1)
    d = np.asarray(deep_eta, dtype=np.float64).reshape(-1)
    if w.size == 0 or w.size != d.size:
        raise ValueError("wide_eta and deep_eta must be non-empty arrays of identical length")

    wide_var = float(np.var(w))
    deep_var = float(np.var(d))
    cross_cov = float(np.mean((w - np.mean(w)) * (d - np.mean(d))))
    total_var = float(np.var(w + d))
    orth_sum = wide_var + deep_var
    wide_share = float(wide_var / orth_sum) if orth_sum > 1e-18 else 0.0
    deep_share = float(deep_var / orth_sum) if orth_sum > 1e-18 else 0.0
    orthogonality_corr = (
        float(cross_cov / math.sqrt(wide_var * deep_var))
        if (wide_var > 1e-18 and deep_var > 1e-18)
        else 0.0
    )
    report: dict[str, float] = {
        "wide_var": wide_var,
        "deep_var": deep_var,
        "cross_cov": cross_cov,
        "total_var": total_var,
        "wide_share": wide_share,
        "deep_share": deep_share,
        "orthogonality_corr": orthogonality_corr,
        "is_orthogonal": bool(abs(orthogonality_corr) < 1e-6),
    }
    if y is not None:
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if y_arr.size != w.size:
            raise ValueError("y must have the same length as wide_eta and deep_eta")
        y_var = max(float(np.var(y_arr)), 1e-18)
        report["r2_total"] = float(1.0 - float(np.var(y_arr - (w + d))) / y_var)
        report["r2_wide"] = float(1.0 - float(np.var(y_arr - w)) / y_var)
    return report


def compute_factor_sensitivity(
    predict_fn: Callable[[dict[str, Any]], dict[str, Any]],
    base_data: dict[str, Any],
    features: Iterable[str],
    *,
    rel_bump: float = 0.05,
    quantiles: tuple[float, ...] = (0.95, 0.99),
) -> dict[str, dict[str, float]]:
    """Compute central finite-difference factor sensitivities for location, scale, and tail VaR."""
    base_out = predict_fn(dict(base_data))
    base_mu = np.asarray(base_out["mu"], dtype=np.float64).reshape(-1)
    base_sigma = np.asarray(
        base_out.get("sigma", np.ones_like(base_mu)), dtype=np.float64
    ).reshape(-1)

    report: dict[str, dict[str, float]] = {}
    for feat in features:
        arr = np.asarray(base_data[feat], dtype=np.float64).reshape(-1)
        step = max(
            float(np.mean(np.abs(arr))) * rel_bump,
            float(np.std(arr)) * rel_bump,
            1e-4,
        )
        data_plus = dict(base_data)
        data_minus = dict(base_data)
        data_plus[feat] = arr + step
        data_minus[feat] = arr - step
        out_plus = predict_fn(data_plus)
        out_minus = predict_fn(data_minus)

        mu_plus = np.asarray(out_plus["mu"], dtype=np.float64).reshape(-1)
        mu_minus = np.asarray(out_minus["mu"], dtype=np.float64).reshape(-1)
        sig_plus = np.asarray(
            out_plus.get("sigma", base_sigma), dtype=np.float64
        ).reshape(-1)
        sig_minus = np.asarray(
            out_minus.get("sigma", base_sigma), dtype=np.float64
        ).reshape(-1)

        entry: dict[str, float] = {
            "step": float(step),
            "mu_sensitivity": float(np.mean((mu_plus - mu_minus) / (2.0 * step))),
            "sigma_sensitivity": float(np.mean((sig_plus - sig_minus) / (2.0 * step))),
        }
        for q in quantiles:
            z_q = _norm_ppf(float(q))
            var_plus = mu_plus + z_q * sig_plus
            var_minus = mu_minus + z_q * sig_minus
            entry[f"var_{q:.2f}_sensitivity"] = float(
                np.mean((var_plus - var_minus) / (2.0 * step))
            )
        report[str(feat)] = entry
    return report


def kupiec_pof_test(exceedances: np.ndarray, alpha: float) -> dict[str, float | bool]:
    """Kupiec (1995) unconditional coverage likelihood-ratio test (exact chi2_1 p-value)."""
    exc = np.asarray(exceedances, dtype=np.float64).reshape(-1)
    if exc.size == 0:
        raise ValueError("exceedances must be non-empty")
    p0 = min(max(float(alpha), 1e-12), 1.0 - 1e-12)
    n = int(exc.size)
    x = int(np.sum(exc > 0.0))
    p_hat = float(x / n)

    ll0 = (x * math.log(p0) if x > 0 else 0.0) + (
        (n - x) * math.log(1.0 - p0) if x < n else 0.0
    )
    ll1 = (x * math.log(p_hat) if x > 0 else 0.0) + (
        (n - x) * math.log(1.0 - p_hat) if x < n else 0.0
    )
    lr_stat = max(0.0, -2.0 * (ll0 - ll1))
    p_value = float(math.erfc(math.sqrt(lr_stat / 2.0)))
    return {
        "n": float(n),
        "exceedances": float(x),
        "expected_rate": p0,
        "observed_rate": p_hat,
        "lr_stat": float(lr_stat),
        "p_value": p_value,
        "passed_95": bool(p_value >= 0.05),
    }


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    *,
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) across quantile bins of reference."""
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    cur = np.asarray(current, dtype=np.float64).reshape(-1)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("reference and current arrays must be non-empty")
    edges = np.quantile(ref, np.linspace(0.0, 1.0, max(2, int(bins)) + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Deduplicate non-increasing edges for degenerate distributions
    edges = np.unique(edges)
    if edges.size < 2:
        return 0.0
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    eps = 1e-6
    ref_prop = np.clip(ref_counts / ref.size, eps, 1.0)
    cur_prop = np.clip(cur_counts / cur.size, eps, 1.0)
    psi = float(np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop)))
    return max(0.0, psi)


def ks_two_sample_stat(
    reference: np.ndarray,
    current: np.ndarray,
) -> dict[str, float]:
    """Exact two-sample Kolmogorov-Smirnov statistic and asymptotic p-value."""
    a = np.sort(np.asarray(reference, dtype=np.float64).reshape(-1))
    b = np.sort(np.asarray(current, dtype=np.float64).reshape(-1))
    if a.size == 0 or b.size == 0:
        raise ValueError("reference and current arrays must be non-empty")
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / a.size
    cdf_b = np.searchsorted(b, grid, side="right") / b.size
    d_stat = float(np.max(np.abs(cdf_a - cdf_b)))
    en = math.sqrt((a.size * b.size) / (a.size + b.size))
    lam = (en + 0.12 + 0.11 / max(en, 1.0)) * d_stat
    if lam <= 1e-12:
        p_value = 1.0
    else:
        p_sum = 0.0
        for k in range(1, 50):
            p_sum += ((-1) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam))
        p_value = float(min(max(2.0 * p_sum, 0.0), 1.0))
    return {"ks_stat": d_stat, "p_value": p_value}


def evaluate_calibration_and_drift(
    y_true: np.ndarray,
    quantile_preds: dict[float, np.ndarray],
    *,
    reference_pit: np.ndarray | None = None,
    current_pit: np.ndarray | None = None,
    psi_amber: float = 0.1,
    psi_red: float = 0.25,
) -> dict[str, Any]:
    """Evaluate quantile calibration, pinball/CRPS, Kupiec backtests, and PIT drift."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    if y.size == 0 or not quantile_preds:
        raise ValueError("y_true and quantile_preds must be non-empty")

    per_quantile: dict[str, dict[str, Any]] = {}
    pinballs: list[float] = []
    kupiec_failures = 0
    for alpha in sorted(quantile_preds):
        a = float(alpha)
        q_hat = np.asarray(quantile_preds[alpha], dtype=np.float64).reshape(-1)
        if q_hat.size != y.size:
            raise ValueError(f"Quantile {alpha} array length mismatch: {q_hat.size} != {y.size}")
        below = (y <= q_hat).astype(np.float64)
        obs_cov = float(np.mean(below))
        diff = y - q_hat
        pb = float(np.mean(np.maximum(a * diff, (a - 1.0) * diff)))
        pinballs.append(pb)

        # Exceedance rate above q_hat has expected rate (1 - alpha)
        exc_upper = (y > q_hat).astype(np.float64)
        kupiec = kupiec_pof_test(exc_upper, 1.0 - a)
        if not kupiec["passed_95"]:
            kupiec_failures += 1

        per_quantile[f"{a:.4g}"] = {
            "expected_coverage": a,
            "observed_coverage": obs_cov,
            "coverage_error": abs(obs_cov - a),
            "pinball_loss": pb,
            "kupiec_pof": kupiec,
        }

    crps_est = float(2.0 * np.mean(pinballs))
    drift: dict[str, Any] | None = None
    status = "green"
    if reference_pit is not None and current_pit is not None:
        psi_val = compute_psi(reference_pit, current_pit)
        ks_val = ks_two_sample_stat(reference_pit, current_pit)
        drift = {"psi": psi_val, **ks_val}
        if psi_val >= psi_red or (kupiec_failures >= 2):
            status = "red"
        elif psi_val >= psi_amber or kupiec_failures >= 1:
            status = "amber"
    elif kupiec_failures >= 2:
        status = "red"
    elif kupiec_failures >= 1:
        status = "amber"

    return {
        "status": status,
        "n": int(y.size),
        "crps_estimate": crps_est,
        "mean_pinball_loss": float(np.mean(pinballs)),
        "kupiec_failures": int(kupiec_failures),
        "quantiles": per_quantile,
        "drift": drift,
    }


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def create_lineage_manifest(
    *,
    model_id: str,
    family: str,
    formula: str,
    data_fingerprints: dict[str, str],
    capability_snapshot: dict[str, Any] | None = None,
    audit_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a tamper-evident canonical SHA-256 lineage manifest for regulated models."""
    body: dict[str, Any] = {
        "schema_version": 1,
        "created_at": time.time(),
        "model_id": str(model_id),
        "family": str(family),
        "formula": str(formula),
        "data_fingerprints": {str(k): str(v) for k, v in data_fingerprints.items()},
        "capability_snapshot": dict(capability_snapshot or {}),
        "audit_metrics": dict(audit_metrics or {}),
    }
    digest = hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
    return {**body, "manifest_sha256": digest}


def verify_lineage_manifest(manifest: dict[str, Any]) -> bool:
    """Return True iff the canonical SHA-256 checksum matches the manifest body."""
    claimed = manifest.get("manifest_sha256")
    if not isinstance(claimed, str) or not claimed:
        return False
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    expected = hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
    return hmac.compare_digest(claimed, expected)


__all__ = [
    "compute_factor_sensitivity",
    "compute_psi",
    "compute_variance_attribution",
    "create_lineage_manifest",
    "evaluate_calibration_and_drift",
    "ks_two_sample_stat",
    "kupiec_pof_test",
    "verify_lineage_manifest",
]
