# SPDX-License-Identifier: GPL-3.0-or-later
"""JAX-ecosystem Bayesian bridge for fitted GAMLSS models.

Bridges exact frequentist GAMLSS / REML fits into:
1. Newton-polished Laplace Gaussian posterior approximations (with marginal log-evidence);
2. Laplace-preconditioned multi-chain pure-JAX Hamiltonian Monte Carlo (HMC) with
   Robbins-Monro step-size adaptation, split-Rhat, and bulk ESS diagnostics;
3. First-class lazy bridges to **NumPyro** (``to_numpyro_model``) and
   **BlackJAX** (``to_blackjax_logdensity``), including smooth GMRF priors
   and MAP warm-starting.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .formula_parser import evaluate_formula_offset, parse_formula
from .model import GAMLSSModel
from .prediction import _normalize_newdata, build_prediction_design_matrix
from .vcov_gamlss import (
    _extract_vcov_context,
    _flatten_coefficients,
    _require_gamlss_method,
)


def _clip_eta_for_link(link_name: str, eta: jnp.ndarray) -> jnp.ndarray:
    """Safely bound linear predictors during HMC / NUTS leapfrog proposals."""
    lname = str(link_name or "identity").lower().strip()
    if "identity" in lname:
        return jnp.clip(eta, -1e6, 1e6)
    if "probit" in lname:
        return jnp.clip(eta, -7.0, 7.0)
    if "cloglog" in lname:
        return jnp.clip(eta, -12.0, 5.0)
    if "logit" in lname or "logshiftto2" in lname or "log" in lname:
        return jnp.clip(eta, -15.0, 15.0)
    return jnp.clip(eta, -20.0, 20.0)


def _resolve_scale_vector(
    prior_scale: float | Mapping[str, float] | None,
    layout: list[tuple[str, int]],
) -> np.ndarray | None:
    if prior_scale is None:
        return None
    if isinstance(prior_scale, Mapping):
        chunks: list[np.ndarray] = []
        for param, size in layout:
            val = float(prior_scale.get(param, 10.0))
            if val <= 0.0:
                raise ValueError(f"prior_scale for '{param}' must be > 0, got {val}.")
            chunks.append(np.full(size, val, dtype=np.float64))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)

    val = float(prior_scale)
    if val <= 0.0:
        raise ValueError(f"prior_scale must be > 0, got {val}.")
    total = sum(size for _, size in layout)
    return np.full(total, val, dtype=np.float64)


def _resolve_prior_mean(
    prior_mean: np.ndarray | Mapping[str, Any] | None,
    layout: list[tuple[str, int]],
) -> np.ndarray:
    total = sum(size for _, size in layout)
    if prior_mean is None:
        return np.zeros(total, dtype=np.float64)
    if isinstance(prior_mean, Mapping):
        chunks: list[np.ndarray] = []
        for param, size in layout:
            if param in prior_mean:
                arr = np.broadcast_to(
                    np.asarray(prior_mean[param], dtype=np.float64), (size,)
                ).ravel()
            else:
                arr = np.zeros(size, dtype=np.float64)
            chunks.append(arr)
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)
    arr = np.asarray(prior_mean, dtype=np.float64).ravel()
    if arr.size != total:
        raise ValueError(f"prior_mean size {arr.size} != total coefficients {total}.")
    return arr


@dataclass
class BayesianModelSpec:
    """Exact differentiable GAMLSS log-posterior specification with GMRF priors."""

    model: GAMLSSModel
    family: Any
    layout: list[tuple[str, int]]
    param_labels: tuple[str, ...]
    rs_theta: np.ndarray
    prior_mean: np.ndarray
    prior_precision: np.ndarray
    smooth_blocks: list[tuple[int, int, np.ndarray]]
    loglik_fn: Callable[[jnp.ndarray], jnp.ndarray]
    log_prior_fn: Callable[[jnp.ndarray], jnp.ndarray]
    log_posterior_fn: Callable[[jnp.ndarray], jnp.ndarray]
    uses_normalized_loglik: bool
    prior_log_norm: float
    context: dict[str, Any] = field(repr=False, default_factory=dict)

    def unpack_flat(
        self, flat_theta: np.ndarray | jnp.ndarray
    ) -> dict[str, np.ndarray]:
        arr = np.asarray(flat_theta, dtype=np.float64).ravel()
        out: dict[str, np.ndarray] = {}
        cursor = 0
        for param, size in self.layout:
            out[param] = arr[cursor : cursor + size]
            cursor += size
        return out


def build_bayesian_spec(
    model: GAMLSSModel,
    *,
    prior_scale: float | Mapping[str, float] | None = 10.0,
    prior_mean: np.ndarray | Mapping[str, Any] | None = None,
    include_smooth_prior: bool = True,
) -> BayesianModelSpec:
    """Extract a JAX-differentiable log-posterior spec from a fitted ``GAMLSSModel``."""
    _require_gamlss_method(model)
    rs_theta, layout = _flatten_coefficients(model)
    if rs_theta.size == 0:
        raise ValueError("Model has no estimable parameters.")

    ctx = _extract_vcov_context(model, layout)
    family = ctx["family"]
    links = getattr(family, "links", None) or {}

    # Readable flattened labels
    labels: list[str] = []
    terms_map = getattr(model, "terms", None) or {}
    for param, size in layout:
        p_terms = terms_map.get(param) or {}
        t_labels = list(p_terms.get("term_labels") or [])
        if len(t_labels) == size:
            labels.extend(f"{param}:{lbl}" for lbl in t_labels)
        else:
            labels.extend(f"{param}[{j}]" for j in range(size))

    # Build symmetric prior precision matrix Q_0
    p_total = rs_theta.size
    Q0 = np.zeros((p_total, p_total), dtype=np.float64)
    scales = _resolve_scale_vector(prior_scale, layout)
    if scales is not None:
        Q0 += np.diag(1.0 / np.square(scales))

    smooth_blocks = list(ctx["smooth_blocks"]) if include_smooth_prior else []
    for s_col, e_col, pen_mat in smooth_blocks:
        Q0[s_col:e_col, s_col:e_col] += 0.5 * (pen_mat + pen_mat.T)

    Q0 = 0.5 * (Q0 + Q0.T)
    mu0 = _resolve_prior_mean(prior_mean, layout)

    eigvals = np.linalg.eigvalsh(Q0)
    pos_eigs = eigvals[eigvals > 1e-12]
    rank_q = int(pos_eigs.size)
    prior_log_norm = (
        float(-0.5 * rank_q * math.log(2.0 * math.pi) + 0.5 * np.sum(np.log(pos_eigs)))
        if rank_q > 0
        else 0.0
    )

    y_jax = jnp.asarray(ctx["y"], dtype=jnp.float64)
    w_jax = jnp.asarray(ctx["weights"], dtype=jnp.float64)
    designs_jax = {
        k: jnp.asarray(v, dtype=jnp.float64) for k, v in ctx["designs"].items()
    }
    offsets_jax = {
        k: jnp.asarray(v, dtype=jnp.float64) for k, v in ctx["offsets"].items()
    }
    fixed_jax = {
        k: jnp.asarray(v, dtype=jnp.float64) for k, v in ctx["fixed_params"].items()
    }
    Q0_jax = jnp.asarray(Q0, dtype=jnp.float64)
    mu0_jax = jnp.asarray(mu0, dtype=jnp.float64)

    def _eval_params(flat_theta: jnp.ndarray) -> dict[str, jnp.ndarray]:
        cursor = 0
        pvals: dict[str, jnp.ndarray] = dict(fixed_jax)
        for param, size in layout:
            beta = flat_theta[cursor : cursor + size]
            eta_raw = designs_jax[param] @ beta + offsets_jax[param]
            eta_safe = _clip_eta_for_link(str(links.get(param, "identity")), eta_raw)
            pvals[param] = family.link_inverses[param](eta_safe)
            cursor += size
        return pvals

    d_fn = getattr(family, "d", None)
    use_d = False
    if callable(d_fn):
        try:

            def _probe(fc):
                pv = _eval_params(fc)
                ll = jnp.asarray(d_fn(x=y_jax, log=True, **pv), dtype=jnp.float64)
                return jnp.sum(w_jax * ll)

            val, grad = jax.value_and_grad(_probe)(
                jnp.asarray(rs_theta, dtype=jnp.float64)
            )
            use_d = bool(jnp.isfinite(val) and jnp.all(jnp.isfinite(grad)))
        except Exception:
            use_d = False

    def loglik_fn(flat_theta: jnp.ndarray) -> jnp.ndarray:
        pvals = _eval_params(flat_theta)
        if use_d:
            ll = jnp.asarray(d_fn(x=y_jax, log=True, **pvals), dtype=jnp.float64)
        else:
            dev_inc = jnp.asarray(family.g_dev_inc(y=y_jax, **pvals), dtype=jnp.float64)
            ll = -0.5 * dev_inc
        total_ll = jnp.sum(w_jax * ll)
        return jnp.where(
            jnp.all(jnp.isfinite(ll)) & jnp.isfinite(total_ll), total_ll, -jnp.inf
        )

    def log_prior_fn(flat_theta: jnp.ndarray) -> jnp.ndarray:
        diff = flat_theta - mu0_jax
        return jnp.asarray(prior_log_norm, dtype=jnp.float64) - 0.5 * jnp.dot(
            diff, Q0_jax @ diff
        )

    def log_posterior_fn(flat_theta: jnp.ndarray) -> jnp.ndarray:
        ll = loglik_fn(flat_theta)
        lp = log_prior_fn(flat_theta)
        return jnp.where(jnp.isfinite(ll), ll + lp, -jnp.inf)

    return BayesianModelSpec(
        model=model,
        family=family,
        layout=layout,
        param_labels=tuple(labels),
        rs_theta=rs_theta.copy(),
        prior_mean=mu0,
        prior_precision=Q0,
        smooth_blocks=smooth_blocks,
        loglik_fn=loglik_fn,
        log_prior_fn=log_prior_fn,
        log_posterior_fn=log_posterior_fn,
        uses_normalized_loglik=use_d,
        prior_log_norm=prior_log_norm,
        context=ctx,
    )


# ---------------------------------------------------------------------------
# Prediction helper on posterior coefficient draws
# ---------------------------------------------------------------------------


def _predict_params_from_beta_draws(
    spec: BayesianModelSpec,
    param_draws: Mapping[str, np.ndarray],
    newdata: Any | None = None,
) -> dict[str, np.ndarray]:
    """Map parameter draw dict ``{param: [S, p_k]}`` to response-scale draws ``[S, n_obs]``."""
    family = spec.family
    links = getattr(family, "links", None) or {}
    ctx = spec.context

    if newdata is None:
        designs = ctx["designs"]
        offsets = ctx["offsets"]
    else:
        newdata_dict = _normalize_newdata(newdata)
        designs = {
            p: build_prediction_design_matrix(spec.model, p, newdata_dict)
            for p, _ in spec.layout
        }
        n_rows = next(iter(designs.values())).shape[0]
        offsets = {}
        formulas = getattr(spec.model, "formulas", None) or {}
        resp = next(iter(formulas.values()), "y ~ 1").split("~", 1)[0].strip() or "y"
        for p, _ in spec.layout:
            raw_fml = str(formulas.get(p, "~ 1")).strip()
            lhs_fml = f"{resp} {raw_fml}" if raw_fml.startswith("~") else raw_fml
            parsed = parse_formula(lhs_fml)
            if getattr(parsed, "offset_terms", None):
                offsets[p] = np.asarray(
                    evaluate_formula_offset(parsed, newdata_dict, n_rows),
                    dtype=np.float64,
                )
            else:
                offsets[p] = np.zeros(n_rows, dtype=np.float64)

    out: dict[str, np.ndarray] = {}
    for p, _ in spec.layout:
        b_draws = np.asarray(param_draws[p], dtype=np.float64)
        X_p = np.asarray(designs[p], dtype=np.float64)
        off_p = np.asarray(offsets[p], dtype=np.float64)
        eta_draws = b_draws @ X_p.T + off_p[None, :]
        eta_safe = _clip_eta_for_link(
            str(links.get(p, "identity")), jnp.asarray(eta_draws, dtype=jnp.float64)
        )
        theta_draws = np.asarray(family.link_inverses[p](eta_safe), dtype=np.float64)
        out[p] = theta_draws
    return out


# ---------------------------------------------------------------------------
# MAP Polish & Laplace Approximation
# ---------------------------------------------------------------------------


@dataclass
class LaplacePosterior:
    """Gaussian Laplace posterior centered at exact MAP with GMRF precision."""

    spec: BayesianModelSpec
    map_flat: np.ndarray
    cov: np.ndarray
    chol: np.ndarray
    std: np.ndarray
    mean: dict[str, np.ndarray]
    log_posterior_at_map: float
    log_evidence: float
    map_iterations: int

    def sample(self, n_samples: int = 1000, seed: int = 0) -> dict[str, np.ndarray]:
        """Draw independent multivariate Gaussian posterior samples ``{param: [S, p_k]}``."""
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((int(n_samples), self.map_flat.size))
        flat_draws = self.map_flat[None, :] + z @ self.chol.T
        out: dict[str, np.ndarray] = {}
        cursor = 0
        for param, size in self.spec.layout:
            out[param] = flat_draws[:, cursor : cursor + size]
            cursor += size
        return out

    def credible_intervals(
        self, level: float = 0.95
    ) -> dict[str, dict[str, np.ndarray]]:
        """Compute symmetric Gaussian credible intervals per parameter."""
        from scipy.special import ndtri

        alpha = (1.0 - float(level)) / 2.0
        z_val = float(ndtri(1.0 - alpha))
        out: dict[str, dict[str, np.ndarray]] = {}
        cursor = 0
        for param, size in self.spec.layout:
            m = self.mean[param]
            s = self.std[cursor : cursor + size]
            out[param] = {
                "mean": m,
                "std": s,
                "lower": m - z_val * s,
                "upper": m + z_val * s,
            }
            cursor += size
        return out

    def predict_posterior_params(
        self, newdata: Any | None = None, n_samples: int = 500, seed: int = 0
    ) -> dict[str, np.ndarray]:
        """Sample response-scale distribution parameters ``{param: [S, n_obs]}``."""
        draws = self.sample(n_samples=n_samples, seed=seed)
        return _predict_params_from_beta_draws(self.spec, draws, newdata=newdata)

    def summary(self) -> str:
        lines = [
            f"LaplacePosterior(family={self.spec.family.name}, dim={self.map_flat.size})",
            (
                f"  log_posterior(MAP)={self.log_posterior_at_map:.4f} | "
                f"log_evidence={self.log_evidence:.4f} | map_iters={self.map_iterations}"
            ),
            "  Parameters (mean +/- std):",
        ]
        for idx, lbl in enumerate(self.spec.param_labels[:12]):
            lines.append(
                f"    {lbl:<22s} {self.map_flat[idx]: .5f} +/- {self.std[idx]:.5f}"
            )
        if len(self.spec.param_labels) > 12:
            lines.append(f"    ... (+{len(self.spec.param_labels) - 12} more)")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def laplace_approximation(
    model: GAMLSSModel | BayesianModelSpec,
    *,
    prior_scale: float | Mapping[str, float] | None = 10.0,
    prior_mean: np.ndarray | Mapping[str, Any] | None = None,
    include_smooth_prior: bool = True,
    refine_map: bool = True,
    max_map_iter: int = 15,
    map_tol: float = 1e-7,
    eig_floor: float = 1e-8,
) -> LaplacePosterior:
    """Compute a Newton-polished Gaussian Laplace approximation around the MAP."""
    spec = (
        model
        if isinstance(model, BayesianModelSpec)
        else build_bayesian_spec(
            model,
            prior_scale=prior_scale,
            prior_mean=prior_mean,
            include_smooth_prior=include_smooth_prior,
        )
    )

    def neg_log_post(fc: jnp.ndarray) -> jnp.ndarray:
        return -spec.log_posterior_fn(fc)

    val_grad_fn = jax.jit(jax.value_and_grad(neg_log_post))
    hess_fn = jax.jit(jax.hessian(neg_log_post))

    theta = spec.rs_theta.copy()
    theta_j = jnp.asarray(theta, dtype=jnp.float64)
    val_j, grad_j = val_grad_fn(theta_j)
    cur_val = float(val_j)
    cur_grad = np.asarray(grad_j, dtype=np.float64)
    map_iters = 0

    if refine_map and np.isfinite(cur_val) and np.all(np.isfinite(cur_grad)):
        for it in range(int(max_map_iter)):
            if np.max(np.abs(cur_grad)) < float(map_tol):
                break
            H_np = np.asarray(
                hess_fn(jnp.asarray(theta, dtype=jnp.float64)), dtype=np.float64
            )
            H_sym = 0.5 * (H_np + H_np.T)
            if not np.all(np.isfinite(H_sym)):
                break
            evals, evecs = np.linalg.eigh(H_sym)
            evals_safe = np.maximum(evals, 1e-6)
            step = -evecs @ ((evecs.T @ cur_grad) / evals_safe)

            alpha = 1.0
            accepted = False
            for _bt in range(10):
                cand = theta + alpha * step
                v_cand, g_cand = val_grad_fn(jnp.asarray(cand, dtype=jnp.float64))
                v_c = float(v_cand)
                g_c = np.asarray(g_cand, dtype=np.float64)
                if (
                    np.isfinite(v_c)
                    and np.all(np.isfinite(g_c))
                    and v_c <= cur_val + 1e-9
                ):
                    theta = cand
                    cur_val = v_c
                    cur_grad = g_c
                    map_iters = it + 1
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

    H_map_raw = np.asarray(
        hess_fn(jnp.asarray(theta, dtype=jnp.float64)), dtype=np.float64
    )
    H_map = 0.5 * (H_map_raw + H_map_raw.T)
    H_map = np.nan_to_num(H_map, nan=1.0, posinf=1e12, neginf=-1e12)
    evals, evecs = np.linalg.eigh(H_map)
    evals_pos = np.maximum(evals, float(eig_floor))
    cov = (evecs / evals_pos[None, :]) @ evecs.T
    cov = 0.5 * (cov + cov.T)
    chol = np.linalg.cholesky(cov + 1e-12 * np.eye(cov.shape[0], dtype=np.float64))
    std = np.sqrt(np.maximum(np.diag(cov), 1e-15))

    log_post_map = float(spec.log_posterior_fn(jnp.asarray(theta, dtype=jnp.float64)))
    p_dim = theta.size
    log_evidence = float(
        log_post_map
        + 0.5 * p_dim * math.log(2.0 * math.pi)
        - 0.5 * np.sum(np.log(evals_pos))
    )

    return LaplacePosterior(
        spec=spec,
        map_flat=theta,
        cov=cov,
        chol=chol,
        std=std,
        mean=spec.unpack_flat(theta),
        log_posterior_at_map=log_post_map,
        log_evidence=log_evidence,
        map_iterations=map_iters,
    )


# ---------------------------------------------------------------------------
# Convergence Diagnostics (Split-Rhat & Bulk ESS)
# ---------------------------------------------------------------------------


def _split_rhat(chains_arr: np.ndarray) -> np.ndarray:
    """Compute Gelman-Rubin split-Rhat on shape ``[C, D, P]``."""
    c_chains, n_draws, p_dim = chains_arr.shape
    half = n_draws // 2
    if half < 2:
        return np.ones(p_dim, dtype=np.float64)
    split = np.concatenate(
        [chains_arr[:, :half, :], chains_arr[:, half : 2 * half, :]], axis=0
    )
    m = split.shape[0]
    n = split.shape[1]
    chain_means = np.mean(split, axis=1)
    grand_mean = np.mean(chain_means, axis=0)
    B = (n / max(m - 1, 1)) * np.sum((chain_means - grand_mean[None, :]) ** 2, axis=0)
    W = np.mean(np.var(split, axis=1, ddof=1), axis=0)
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    with np.errstate(divide="ignore", invalid="ignore"):
        rhat = np.where(W > 1e-14, np.sqrt(np.maximum(var_hat / W, 1.0)), 1.0)
    return np.nan_to_num(rhat, nan=1.0)


def _effective_sample_size(chains_arr: np.ndarray) -> np.ndarray:
    """Compute Geyer initial-positive-sequence ESS per parameter across ``[C, D, P]``."""
    c_chains, n_draws, p_dim = chains_arr.shape
    if n_draws < 4:
        return np.full(p_dim, float(c_chains * n_draws), dtype=np.float64)
    n_fft = 1 << (2 * n_draws - 1).bit_length()
    ess_out = np.empty(p_dim, dtype=np.float64)

    for j in range(p_dim):
        x = chains_arr[:, :, j]
        chain_vars = np.var(x, axis=1, ddof=1)
        W = float(np.mean(chain_vars))
        if W <= 1e-15:
            ess_out[j] = float(c_chains * n_draws)
            continue
        x_cent = x - np.mean(x, axis=1, keepdims=True)
        fft_x = np.fft.rfft(x_cent, n=n_fft, axis=1)
        acov = np.fft.irfft(fft_x * np.conj(fft_x), n=n_fft, axis=1)[:, :n_draws]
        norm = np.arange(n_draws, 0, -1, dtype=np.float64)[None, :]
        acov = acov / norm
        chain_means = np.mean(x, axis=1)
        B = n_draws * float(np.var(chain_means, ddof=1)) if c_chains > 1 else 0.0
        var_hat = ((n_draws - 1.0) / n_draws) * W + (1.0 / n_draws) * B
        rho_mean = 1.0 - (W - np.mean(acov, axis=0)) / max(var_hat, 1e-15)

        tau = 1.0
        max_pairs = (n_draws - 2) // 2
        for k in range(max_pairs):
            pair_sum = float(rho_mean[2 * k + 1] + rho_mean[2 * k + 2])
            if pair_sum <= 0.0:
                break
            tau += 2.0 * pair_sum
        ess_out[j] = min(
            float(c_chains * n_draws), float(c_chains * n_draws) / max(tau, 1.0)
        )
    return ess_out


# ---------------------------------------------------------------------------
# PosteriorSamples Container
# ---------------------------------------------------------------------------


@dataclass
class PosteriorSamples:
    """Unified posterior sample container for pure-JAX HMC, NumPyro, BlackJAX, and Laplace."""

    samples: dict[str, np.ndarray]
    flat_samples: np.ndarray
    log_posterior: np.ndarray
    accept_rate: float
    chain_accept_rates: np.ndarray
    rhat: dict[str, np.ndarray]
    ess: dict[str, np.ndarray]
    layout: list[tuple[str, int]]
    param_labels: tuple[str, ...]
    backend: str
    laplace: LaplacePosterior
    spec: BayesianModelSpec

    def credible_intervals(
        self, level: float = 0.95
    ) -> dict[str, dict[str, np.ndarray]]:
        """Empirical posterior mean, std, and equal-tailed credible intervals."""
        alpha = (1.0 - float(level)) / 2.0
        out: dict[str, dict[str, np.ndarray]] = {}
        for param, arr in self.samples.items():
            flat_draws = arr.reshape(-1, arr.shape[-1])
            out[param] = {
                "mean": np.mean(flat_draws, axis=0),
                "std": np.std(flat_draws, axis=0, ddof=1),
                "lower": np.quantile(flat_draws, alpha, axis=0),
                "upper": np.quantile(flat_draws, 1.0 - alpha, axis=0),
            }
        return out

    def _subsample_param_draws(
        self, max_draws: int, seed: int
    ) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        c_chains, n_draws, _ = self.flat_samples.shape
        total = c_chains * n_draws
        flat_dict = {
            p: arr.reshape(total, arr.shape[-1]) for p, arr in self.samples.items()
        }
        if total <= int(max_draws):
            return flat_dict
        idx = rng.choice(total, size=int(max_draws), replace=False)
        return {p: mat[idx] for p, mat in flat_dict.items()}

    def predict_posterior_params(
        self,
        newdata: Any | None = None,
        *,
        max_draws: int = 500,
        seed: int = 0,
    ) -> dict[str, np.ndarray]:
        """Compute posterior predictive parameter draws ``{param: [S, n_obs]}``."""
        sub_draws = self._subsample_param_draws(max_draws, seed)
        return _predict_params_from_beta_draws(self.spec, sub_draws, newdata=newdata)

    def predict_posterior_predictive(
        self,
        newdata: Any | None = None,
        *,
        max_draws: int = 500,
        n_mc_per_draw: int = 10,
        seed: int = 0,
    ) -> np.ndarray:
        """Draw posterior predictive response samples ``[S * n_mc_per_draw, n_obs]``."""
        param_draws = self.predict_posterior_params(
            newdata=newdata, max_draws=max_draws, seed=seed
        )
        q_fn = getattr(self.spec.family, "q", None)
        if q_fn is None:
            raise ValueError(
                f"Family '{self.spec.family.name}' has no quantile function 'q'."
            )
        fixed_p = {
            k: np.asarray(v, dtype=np.float64)[None, :]
            for k, v in self.spec.context["fixed_params"].items()
        }
        first_arr = next(iter(param_draws.values()))
        n_draws_s, n_new = int(first_arr.shape[0]), int(first_arr.shape[1])
        if newdata is not None and fixed_p:
            fixed_p = {
                k: np.full((1, n_new), float(v.ravel()[0]), dtype=np.float64)
                for k, v in fixed_p.items()
            }

        m_rep = max(1, int(n_mc_per_draw))
        total_s = n_draws_s * m_rep
        rng = np.random.default_rng(int(seed) + 104729)
        u_strat = (
            np.arange(m_rep, dtype=np.float64)[:, None, None]
            + rng.uniform(0.0, 1.0, size=(m_rep, n_draws_s, n_new))
        ) / float(m_rep)
        u_flat = np.clip(u_strat.reshape(total_s * n_new), 1e-12, 1.0 - 1e-12)

        flat_params: dict[str, np.ndarray] = {}
        for k, v in param_draws.items():
            rep_v = np.repeat(np.asarray(v, dtype=np.float64), m_rep, axis=0)
            flat_params[k] = rep_v.reshape(total_s * n_new)
        for k, v in fixed_p.items():
            b_v = np.broadcast_to(v, (n_draws_s, n_new))
            rep_v = np.repeat(b_v, m_rep, axis=0)
            flat_params[k] = rep_v.reshape(total_s * n_new)

        y_flat = np.asarray(q_fn(u_flat, **flat_params), dtype=np.float64)
        return y_flat.reshape(total_s, n_new)

    def predict_posterior_quantiles(
        self,
        probs: Sequence[float] = (0.1, 0.5, 0.9),
        newdata: Any | None = None,
        *,
        max_draws: int = 500,
        n_mc_per_draw: int = 10,
        method: str = "predictive",
        seed: int = 0,
    ) -> dict[float, np.ndarray]:
        """Compute posterior predictive quantiles for each ``p in probs``.

        By default (``method='predictive'``) returns marginal quantiles of the true
        posterior predictive distribution ``p(y* | y, X*)`` incorporating both
        parameter uncertainty and outcome sampling variance. Pass
        ``method='conditional_mean'`` for the posterior mean of conditional quantiles.
        """
        mode = str(method).lower().strip()
        if mode == "predictive":
            y_ppd = self.predict_posterior_predictive(
                newdata=newdata,
                max_draws=max_draws,
                n_mc_per_draw=n_mc_per_draw,
                seed=seed,
            )
            return {
                float(prob): np.asarray(
                    np.nanquantile(y_ppd, float(prob), axis=0), dtype=np.float64
                )
                for prob in probs
            }
        if mode != "conditional_mean":
            raise ValueError(
                f"Unsupported quantile method {method!r}; choose 'predictive' or 'conditional_mean'."
            )

        param_draws = self.predict_posterior_params(
            newdata=newdata, max_draws=max_draws, seed=seed
        )
        q_fn = getattr(self.spec.family, "q", None)
        if q_fn is None:
            raise ValueError(
                f"Family '{self.spec.family.name}' has no quantile function 'q'."
            )
        fixed_p = {
            k: np.asarray(v, dtype=np.float64)[None, :]
            for k, v in self.spec.context["fixed_params"].items()
        }
        n_new = next(iter(param_draws.values())).shape[1]
        if newdata is not None and fixed_p:
            # Broadcast scalar fixed params if predicting on differently sized newdata
            fixed_p = {
                k: np.full((1, n_new), float(v.ravel()[0]), dtype=np.float64)
                for k, v in fixed_p.items()
            }
        out: dict[float, np.ndarray] = {}
        for prob in probs:
            q_mat = np.asarray(
                q_fn(float(prob), **fixed_p, **param_draws), dtype=np.float64
            )
            out[float(prob)] = np.mean(q_mat, axis=0)
        return out

    def to_arviz_dict(self) -> dict[str, np.ndarray]:
        """Export posterior chains in ArviZ ``from_dict(posterior=...)`` layout."""
        return {f"beta_{p}": arr for p, arr in self.samples.items()}

    def summary(self) -> str:
        ci = self.credible_intervals(0.95)
        max_rhat = max(float(np.max(v)) for v in self.rhat.values())
        min_ess = min(float(np.min(v)) for v in self.ess.values())
        lines = [
            f"PosteriorSamples(family={self.spec.family.name}, backend={self.backend})",
            (
                f"  Chains x Draws : {self.flat_samples.shape[0]} x {self.flat_samples.shape[1]} "
                f"| accept_rate={self.accept_rate:.3f} | max_Rhat={max_rhat:.3f} | min_ESS={min_ess:.1f}"
            ),
            "  Summary (mean [2.5%, 97.5%], Rhat, ESS):",
        ]
        idx_cursor = 0
        for param, size in self.layout:
            p_ci = ci[param]
            p_rhat = self.rhat[param]
            p_ess = self.ess[param]
            for j in range(size):
                if idx_cursor >= 12:
                    break
                lbl = self.param_labels[idx_cursor]
                lines.append(
                    f"    {lbl:<20s} {p_ci['mean'][j]: .4f} [{p_ci['lower'][j]: .4f}, {p_ci['upper'][j]: .4f}] "
                    f"Rhat={p_rhat[j]:.3f} ESS={p_ess[j]:.1f}"
                )
                idx_cursor += 1
        if len(self.param_labels) > 12:
            lines.append(f"    ... (+{len(self.param_labels) - 12} more)")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _eval_log_posterior_chains(
    log_posterior_fn: Callable[[jnp.ndarray], jnp.ndarray],
    flat_chains: np.ndarray,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Vectorized chunked evaluation of ``log_posterior_fn`` over ``[C, D, P]`` draws."""
    arr = np.asarray(flat_chains, dtype=np.float64)
    c_dim, d_dim, p_dim = arr.shape
    flat_2d = arr.reshape((c_dim * d_dim, p_dim))
    if flat_2d.shape[0] == 0:
        return np.zeros((c_dim, d_dim), dtype=np.float64)
    batched_fn = jax.jit(jax.vmap(log_posterior_fn))
    chunks = []
    step = max(1, int(chunk_size))
    for start in range(0, flat_2d.shape[0], step):
        batch = jnp.asarray(flat_2d[start : start + step], dtype=jnp.float64)
        chunks.append(np.asarray(batched_fn(batch), dtype=np.float64))
    return np.concatenate(chunks, axis=0).reshape((c_dim, d_dim))


def _package_chains_to_posterior(
    flat_chains: np.ndarray,
    log_post_chains: np.ndarray,
    chain_accept_rates: np.ndarray,
    lap: LaplacePosterior,
    backend: str,
) -> PosteriorSamples:
    samples_dict: dict[str, np.ndarray] = {}
    rhat_dict: dict[str, np.ndarray] = {}
    ess_dict: dict[str, np.ndarray] = {}

    rhat_flat = _split_rhat(flat_chains)
    ess_flat = _effective_sample_size(flat_chains)

    cursor = 0
    for param, size in lap.spec.layout:
        samples_dict[param] = flat_chains[:, :, cursor : cursor + size]
        rhat_dict[param] = rhat_flat[cursor : cursor + size]
        ess_dict[param] = ess_flat[cursor : cursor + size]
        cursor += size

    return PosteriorSamples(
        samples=samples_dict,
        flat_samples=flat_chains,
        log_posterior=log_post_chains,
        accept_rate=float(np.mean(chain_accept_rates)),
        chain_accept_rates=chain_accept_rates,
        rhat=rhat_dict,
        ess=ess_dict,
        layout=lap.spec.layout,
        param_labels=lap.spec.param_labels,
        backend=backend,
        laplace=lap,
        spec=lap.spec,
    )


# ---------------------------------------------------------------------------
# Pure-JAX Preconditioned Multi-Chain HMC
# ---------------------------------------------------------------------------


def sample_hmc(
    model: GAMLSSModel | BayesianModelSpec,
    *,
    num_warmup: int = 300,
    num_draws: int = 500,
    num_chains: int = 4,
    num_leapfrog: int = 8,
    init_step_size: float = 0.25,
    target_accept: float = 0.75,
    prior_scale: float | Mapping[str, float] | None = 10.0,
    prior_mean: np.ndarray | Mapping[str, Any] | None = None,
    include_smooth_prior: bool = True,
    seed: int = 0,
    laplace: LaplacePosterior | None = None,
) -> PosteriorSamples:
    """Run Laplace-preconditioned multi-chain HMC in pure JAX (zero external deps)."""
    lap = (
        laplace
        if laplace is not None
        else laplace_approximation(
            model,
            prior_scale=prior_scale,
            prior_mean=prior_mean,
            include_smooth_prior=include_smooth_prior,
        )
    )
    spec = lap.spec
    map_j = jnp.asarray(lap.map_flat, dtype=jnp.float64)
    chol_j = jnp.asarray(lap.chol, dtype=jnp.float64)
    p_dim = lap.map_flat.size
    n_warmup = max(0, int(num_warmup))
    n_draws = max(2, int(num_draws))
    total_steps = n_warmup + n_draws
    L_steps = max(1, int(num_leapfrog))

    def whitened_val_grad(z: jnp.ndarray):
        def _target(z_vec):
            return spec.log_posterior_fn(map_j + chol_j @ z_vec)

        val, grad = jax.value_and_grad(_target)(z)
        return val, grad

    def _run_chain(chain_key: jnp.ndarray, z_init: jnp.ndarray):
        init_lp, init_grad = whitened_val_grad(z_init)
        init_log_eps = jnp.log(jnp.asarray(init_step_size, dtype=jnp.float64))

        def _hmc_step(carry, step_idx):
            z_cur, lp_cur, grad_cur, log_eps, step_key = carry
            step_key, mom_key, u_key = jax.random.split(step_key, 3)
            eps = jnp.exp(log_eps)

            r_init = jax.random.normal(mom_key, shape=(p_dim,), dtype=jnp.float64)
            r_half = r_init + 0.5 * eps * grad_cur

            def _lf_body(_i, lf_carry):
                z_lf, r_lf = lf_carry
                z_next = z_lf + eps * r_lf
                _, g_next = whitened_val_grad(z_next)
                r_next = r_lf + eps * g_next
                return z_next, r_next

            z_prop, r_mid = jax.lax.fori_loop(0, L_steps - 1, _lf_body, (z_cur, r_half))
            z_prop = z_prop + eps * r_mid
            lp_prop, grad_prop = whitened_val_grad(z_prop)
            r_prop = r_mid + 0.5 * eps * grad_prop

            kin_cur = 0.5 * jnp.sum(jnp.square(r_init))
            kin_prop = 0.5 * jnp.sum(jnp.square(r_prop))
            log_alpha = (lp_prop - kin_prop) - (lp_cur - kin_cur)
            valid = (
                jnp.isfinite(lp_prop)
                & jnp.all(jnp.isfinite(grad_prop))
                & jnp.isfinite(log_alpha)
            )
            accept_prob = jnp.where(
                valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))), 0.0
            )
            u = jax.random.uniform(u_key, dtype=jnp.float64)
            accept = valid & (u < accept_prob)

            z_next = jnp.where(accept, z_prop, z_cur)
            lp_next = jnp.where(accept, lp_prop, lp_cur)
            grad_next = jnp.where(accept, grad_prop, grad_cur)

            # Robbins-Monro step-size adaptation only during warmup
            in_warmup = step_idx < n_warmup
            adapt_rate = 0.15 / jnp.sqrt(jnp.asarray(step_idx + 1, dtype=jnp.float64))
            log_eps_new = jnp.where(
                in_warmup,
                jnp.clip(
                    log_eps + adapt_rate * (accept_prob - float(target_accept)),
                    math.log(1e-4),
                    math.log(1.5),
                ),
                log_eps,
            )
            theta_next = map_j + chol_j @ z_next
            next_carry = (z_next, lp_next, grad_next, log_eps_new, step_key)
            return next_carry, (theta_next, lp_next, accept_prob)

        _, (thetas_seq, lps_seq, probs_seq) = jax.lax.scan(
            _hmc_step,
            (z_init, init_lp, init_grad, init_log_eps, chain_key),
            jnp.arange(total_steps, dtype=jnp.int32),
        )
        return (
            thetas_seq[n_warmup:],
            lps_seq[n_warmup:],
            jnp.mean(probs_seq[n_warmup:]),
        )

    master_key = jax.random.PRNGKey(int(seed))
    init_key, chain_master = jax.random.split(master_key)
    z_inits = 0.2 * jax.random.normal(
        init_key, shape=(int(num_chains), p_dim), dtype=jnp.float64
    )
    chain_keys = jax.random.split(chain_master, int(num_chains))

    run_batched = jax.jit(jax.vmap(_run_chain, in_axes=(0, 0)))
    thetas_b, lps_b, acc_b = run_batched(chain_keys, z_inits)

    return _package_chains_to_posterior(
        flat_chains=np.asarray(thetas_b, dtype=np.float64),
        log_post_chains=np.asarray(lps_b, dtype=np.float64),
        chain_accept_rates=np.asarray(acc_b, dtype=np.float64),
        lap=lap,
        backend="jax_hmc",
    )


# ---------------------------------------------------------------------------
# First-Class NumPyro & BlackJAX Bridges
# ---------------------------------------------------------------------------


@dataclass
class BlackJAXBridge:
    """BlackJAX-compatible logdensity & Laplace inverse mass matrix bundle."""

    logdensity_fn: Callable[[jnp.ndarray], jnp.ndarray]
    initial_position: jnp.ndarray
    inverse_mass_matrix: jnp.ndarray
    whiten: bool
    laplace: LaplacePosterior
    spec: BayesianModelSpec

    def unpack_position(
        self, position: np.ndarray | jnp.ndarray
    ) -> dict[str, np.ndarray]:
        pos = np.asarray(position, dtype=np.float64).ravel()
        if self.whiten:
            pos = self.laplace.map_flat + self.laplace.chol @ pos
        return self.spec.unpack_flat(pos)

    def run_nuts(
        self,
        num_warmup: int = 400,
        num_samples: int = 800,
        num_chains: int = 4,
        seed: int = 0,
    ) -> PosteriorSamples:
        """Sample with ``blackjax.window_adaptation(blackjax.nuts, ...)``."""
        try:
            import blackjax
        except ImportError as exc:
            raise ImportError(
                "BlackJAX is required for BlackJAXBridge.run_nuts(). "
                "Install with: pip install omnilss[bayes]  "
                "(or use sample_posterior(..., backend='jax_hmc'))."
            ) from exc

        key = jax.random.PRNGKey(int(seed))
        logdensity = self.logdensity_fn
        n_chains = max(1, int(num_chains))
        chain_thetas = []
        chain_lps = []
        chain_accs = []

        for c in range(n_chains):
            key, w_key, s_key, init_key = jax.random.split(key, 4)
            jitter = 0.05 * jax.random.normal(
                init_key, shape=self.initial_position.shape, dtype=jnp.float64
            )
            init_pos = self.initial_position + jitter
            warmup = blackjax.window_adaptation(blackjax.nuts, logdensity)
            (state, params), _ = warmup.run(w_key, init_pos, num_steps=int(num_warmup))
            kernel = blackjax.nuts(logdensity, **params).step

            def _step(st, step_k):
                st_new, info = kernel(step_k, st)
                pos = st_new.position
                theta = (
                    jnp.asarray(self.laplace.map_flat, dtype=jnp.float64)
                    + jnp.asarray(self.laplace.chol, dtype=jnp.float64) @ pos
                    if self.whiten
                    else pos
                )
                acc = getattr(
                    info,
                    "acceptance_rate",
                    getattr(
                        info,
                        "acceptance_probability",
                        jnp.asarray(jnp.nan, dtype=jnp.float64),
                    ),
                )
                return st_new, (theta, logdensity(pos), acc)

            step_keys = jax.random.split(s_key, int(num_samples))
            _, (thetas_c, lps_c, accs_c) = jax.lax.scan(_step, state, step_keys)
            chain_thetas.append(np.asarray(thetas_c, dtype=np.float64))
            chain_lps.append(np.asarray(lps_c, dtype=np.float64))
            chain_accs.append(float(np.mean(np.asarray(accs_c, dtype=np.float64))))

        return _package_chains_to_posterior(
            flat_chains=np.stack(chain_thetas, axis=0),
            log_post_chains=np.stack(chain_lps, axis=0),
            chain_accept_rates=np.asarray(chain_accs, dtype=np.float64),
            lap=self.laplace,
            backend="blackjax",
        )


def to_blackjax_logdensity(
    model: GAMLSSModel | BayesianModelSpec,
    *,
    prior_scale: float | Mapping[str, float] | None = 10.0,
    prior_mean: np.ndarray | Mapping[str, Any] | None = None,
    include_smooth_prior: bool = True,
    whiten: bool = False,
    refine_map: bool = True,
) -> BlackJAXBridge:
    """Export a ``GAMLSSModel`` into a BlackJAX-ready log-density and mass matrix."""
    lap = laplace_approximation(
        model,
        prior_scale=prior_scale,
        prior_mean=prior_mean,
        include_smooth_prior=include_smooth_prior,
        refine_map=refine_map,
    )
    spec = lap.spec
    if whiten:
        map_j = jnp.asarray(lap.map_flat, dtype=jnp.float64)
        chol_j = jnp.asarray(lap.chol, dtype=jnp.float64)

        def logdensity_fn(z: jnp.ndarray) -> jnp.ndarray:
            return spec.log_posterior_fn(map_j + chol_j @ z)

        init_pos = jnp.zeros(lap.map_flat.shape, dtype=jnp.float64)
        inv_mass = jnp.ones(lap.map_flat.shape, dtype=jnp.float64)
    else:
        logdensity_fn = spec.log_posterior_fn
        init_pos = jnp.asarray(lap.map_flat, dtype=jnp.float64)
        inv_mass = jnp.asarray(lap.cov, dtype=jnp.float64)

    return BlackJAXBridge(
        logdensity_fn=logdensity_fn,
        initial_position=init_pos,
        inverse_mass_matrix=inv_mass,
        whiten=bool(whiten),
        laplace=lap,
        spec=spec,
    )


@dataclass
class NumPyroBridge:
    """NumPyro model callable & MAP initialization dictionary bridge."""

    model_fn: Callable[..., Any]
    init_params: dict[str, jnp.ndarray]
    laplace: LaplacePosterior
    spec: BayesianModelSpec

    def sample_nuts(
        self,
        num_warmup: int = 400,
        num_samples: int = 800,
        num_chains: int = 4,
        seed: int = 0,
        **nuts_kwargs: Any,
    ) -> PosteriorSamples:
        """Run NumPyro NUTS initialized at exact GAMLSS MAP parameters."""
        try:
            import numpyro  # noqa: F401
            from numpyro.infer import MCMC, NUTS, init_to_value
        except ImportError as exc:
            raise ImportError(
                "NumPyro is required for NumPyroBridge.sample_nuts(). "
                "Install with: pip install omnilss[bayes]  "
                "(or use sample_posterior(..., backend='jax_hmc'))."
            ) from exc

        kernel = NUTS(
            self.model_fn,
            init_strategy=init_to_value(values=self.init_params),
            **nuts_kwargs,
        )
        mcmc = MCMC(
            kernel,
            num_warmup=int(num_warmup),
            num_samples=int(num_samples),
            num_chains=max(1, int(num_chains)),
            progress_bar=False,
        )
        rng_key = jax.random.PRNGKey(int(seed))
        try:
            mcmc.run(rng_key, extra_fields=("accept_prob",))
        except TypeError:
            mcmc.run(rng_key)
        grouped = mcmc.get_samples(group_by_chain=True)

        chain_blocks = [
            np.asarray(grouped[f"beta_{param}"], dtype=np.float64)
            for param, _ in self.spec.layout
        ]
        flat_chains = np.concatenate(chain_blocks, axis=-1)
        c_dim, d_dim, _ = flat_chains.shape
        lps = _eval_log_posterior_chains(self.spec.log_posterior_fn, flat_chains)

        chain_accept_rates = np.full(c_dim, np.nan, dtype=np.float64)
        if hasattr(mcmc, "get_extra_fields"):
            try:
                extra = mcmc.get_extra_fields(group_by_chain=True)
            except TypeError:
                extra = mcmc.get_extra_fields()
            if isinstance(extra, Mapping):
                acc_raw = extra.get("accept_prob", extra.get("acceptance_rate"))
                if acc_raw is not None:
                    acc_np = np.asarray(acc_raw, dtype=np.float64)
                    if acc_np.ndim == 2 and acc_np.shape[0] == c_dim:
                        chain_accept_rates = np.mean(acc_np, axis=1)
                    elif acc_np.size == c_dim * d_dim:
                        chain_accept_rates = np.mean(
                            acc_np.reshape(c_dim, d_dim), axis=1
                        )

        return _package_chains_to_posterior(
            flat_chains=flat_chains,
            log_post_chains=lps,
            chain_accept_rates=chain_accept_rates,
            lap=self.laplace,
            backend="numpyro",
        )


def to_numpyro_model(
    model: GAMLSSModel | BayesianModelSpec,
    *,
    prior_scale: float | Mapping[str, float] | None = 10.0,
    prior_mean: np.ndarray | Mapping[str, Any] | None = None,
    include_smooth_prior: bool = True,
    refine_map: bool = True,
) -> NumPyroBridge:
    """Export a ``GAMLSSModel`` into a lazy NumPyro generative model + MAP warm-start."""
    lap = laplace_approximation(
        model,
        prior_scale=prior_scale,
        prior_mean=prior_mean,
        include_smooth_prior=include_smooth_prior,
        refine_map=refine_map,
    )
    spec = lap.spec
    scales = _resolve_scale_vector(prior_scale, spec.layout)
    scale_map: dict[str, jnp.ndarray] = {}
    mean_map: dict[str, jnp.ndarray] = {}
    cursor = 0
    for param, size in spec.layout:
        mean_map[param] = jnp.asarray(
            spec.prior_mean[cursor : cursor + size], dtype=jnp.float64
        )
        s_vec = (
            scales[cursor : cursor + size]
            if scales is not None
            else np.full(size, 1e3, dtype=np.float64)
        )
        scale_map[param] = jnp.asarray(s_vec, dtype=jnp.float64)
        cursor += size

    # Group smooth blocks per parameter for structured numpyro.factor priors
    ctx = spec.context
    smooth_by_param: dict[str, list[tuple[int, int, jnp.ndarray]]] = {
        param: [] for param, _ in spec.layout
    }
    param_offsets: dict[str, int] = {}
    off_c = 0
    for param, size in spec.layout:
        param_offsets[param] = off_c
        off_c += size
    for s_col, e_col, pen_mat in spec.smooth_blocks:
        for param, size in spec.layout:
            p_start = param_offsets[param]
            p_end = p_start + size
            if s_col >= p_start and e_col <= p_end:
                smooth_by_param[param].append(
                    (
                        s_col - p_start,
                        e_col - p_start,
                        jnp.asarray(pen_mat, dtype=jnp.float64),
                    )
                )
                break

    designs_jax = {
        k: jnp.asarray(v, dtype=jnp.float64) for k, v in ctx["designs"].items()
    }
    offsets_jax = {
        k: jnp.asarray(v, dtype=jnp.float64) for k, v in ctx["offsets"].items()
    }
    links = getattr(spec.family, "links", None) or {}

    def model_fn() -> None:
        try:
            import numpyro
            import numpyro.distributions as dist
        except ImportError as exc:
            raise ImportError(
                "NumPyro is required to execute the exported NumPyro model. "
                "Install with: pip install omnilss[bayes]"
            ) from exc

        sampled_blocks: list[jnp.ndarray] = []
        for param, _size in spec.layout:
            beta_p = numpyro.sample(
                f"beta_{param}",
                dist.Normal(mean_map[param], scale_map[param]).to_event(1),
            )
            sampled_blocks.append(beta_p)
            for local_s, local_e, pen_j in smooth_by_param[param]:
                b_slc = beta_p[local_s:local_e]
                numpyro.factor(
                    f"smooth_prior_{param}_{local_s}_{local_e}",
                    -0.5 * jnp.dot(b_slc, pen_j @ b_slc),
                )
            eta_p = _clip_eta_for_link(
                str(links.get(param, "identity")),
                designs_jax[param] @ beta_p + offsets_jax[param],
            )
            numpyro.deterministic(
                f"fitted_{param}", spec.family.link_inverses[param](eta_p)
            )

        flat_theta = jnp.concatenate(sampled_blocks, axis=-1)
        numpyro.factor("obs_loglik", spec.loglik_fn(flat_theta))

    init_params = {
        f"beta_{param}": jnp.asarray(val, dtype=jnp.float64)
        for param, val in lap.mean.items()
    }
    return NumPyroBridge(
        model_fn=model_fn,
        init_params=init_params,
        laplace=lap,
        spec=spec,
    )


def sample_posterior(
    model: GAMLSSModel | BayesianModelSpec,
    *,
    backend: str = "auto",
    num_warmup: int = 300,
    num_draws: int = 500,
    num_chains: int = 4,
    prior_scale: float | Mapping[str, float] | None = 10.0,
    prior_mean: np.ndarray | Mapping[str, Any] | None = None,
    include_smooth_prior: bool = True,
    seed: int = 0,
    **kwargs: Any,
) -> PosteriorSamples:
    """Unified Bayesian posterior sampling from a fitted GAMLSS model."""
    choice = str(backend).lower().strip()
    if choice == "auto":
        for mod_name, candidate in (("numpyro", "numpyro"), ("blackjax", "blackjax")):
            try:
                __import__(mod_name)
                choice = candidate
                break
            except ImportError:
                continue
        else:
            choice = "jax_hmc"

    if choice == "laplace":
        lap = laplace_approximation(
            model,
            prior_scale=prior_scale,
            prior_mean=prior_mean,
            include_smooth_prior=include_smooth_prior,
        )
        rng = np.random.default_rng(int(seed))
        z = rng.standard_normal(
            (max(1, int(num_chains)), max(2, int(num_draws)), lap.map_flat.size)
        )
        flat_chains = lap.map_flat[None, None, :] + np.einsum(
            "cdp,qp->cdq", z, lap.chol
        )
        c_dim = flat_chains.shape[0]
        lps = _eval_log_posterior_chains(lap.spec.log_posterior_fn, flat_chains)
        return _package_chains_to_posterior(
            flat_chains=flat_chains,
            log_post_chains=lps,
            chain_accept_rates=np.ones(c_dim, dtype=np.float64),
            lap=lap,
            backend="laplace",
        )

    if choice == "jax_hmc":
        return sample_hmc(
            model,
            num_warmup=num_warmup,
            num_draws=num_draws,
            num_chains=num_chains,
            prior_scale=prior_scale,
            prior_mean=prior_mean,
            include_smooth_prior=include_smooth_prior,
            seed=seed,
            **kwargs,
        )

    if choice == "numpyro":
        bridge = to_numpyro_model(
            model,
            prior_scale=prior_scale,
            prior_mean=prior_mean,
            include_smooth_prior=include_smooth_prior,
        )
        return bridge.sample_nuts(
            num_warmup=num_warmup,
            num_samples=num_draws,
            num_chains=num_chains,
            seed=seed,
            **kwargs,
        )

    if choice == "blackjax":
        bridge = to_blackjax_logdensity(
            model,
            prior_scale=prior_scale,
            prior_mean=prior_mean,
            include_smooth_prior=include_smooth_prior,
            whiten=bool(kwargs.pop("whiten", True)),
        )
        return bridge.run_nuts(
            num_warmup=num_warmup,
            num_samples=num_draws,
            num_chains=num_chains,
            seed=seed,
        )

    raise ValueError(
        f"Unsupported Bayesian backend {backend!r}; choose 'auto', 'jax_hmc', 'laplace', 'numpyro', or 'blackjax'."
    )


__all__ = [
    "BayesianModelSpec",
    "BlackJAXBridge",
    "LaplacePosterior",
    "NumPyroBridge",
    "PosteriorSamples",
    "build_bayesian_spec",
    "laplace_approximation",
    "sample_hmc",
    "sample_posterior",
    "to_blackjax_logdensity",
    "to_numpyro_model",
]
